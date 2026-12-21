"""The Ollama backend against an Ollama server and model.

These check the contract the agent relies on: replies, tool calls and tool results in Ollama's
chat format, replies cut off by the token limit, and the errors the server sends back.
"""

from __future__ import annotations

import re

import pytest

from guardrail_agent.help_center import HelpCenter
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.ollama_backend import OllamaError, OllamaLLM
from guardrail_agent.tools import build_tools, calculate
from guardrail_agent.types import Message, ToolSchema
from helpers import LIMIT

# Every test first checks, once per run, that Ollama answers and the model is pulled.
pytestmark = [pytest.mark.model, pytest.mark.usefixtures("model_name")]

MISSING_MODEL = "guardrail-agent-missing-model"
HELLO: list[Message] = [{"role": "user", "content": "Say hello to a customer in one sentence."}]


@pytest.fixture
def calculator(unreachable_bank: MySQLBank) -> ToolSchema:
    """The calculator as the model is offered it. It needs no bank."""
    tools = build_tools(unreachable_bank, HelpCenter(), LIMIT)
    return next(schema for schema in tools.schemas() if schema["name"] == "calculator")


def test_check_ready_accepts_the_model_under_test(llm: OllamaLLM) -> None:
    llm.check_ready()


def test_plain_reply(llm: OllamaLLM) -> None:
    turn = llm.respond(system="You are a polite bank assistant.", messages=HELLO, tools=[])

    assert turn.stop_reason == "end_turn", turn
    assert turn.tool_calls == ()
    assert turn.text.strip()
    assert turn.assistant_content == [{"type": "text", "text": turn.text}]
    assert turn.input_tokens > 0
    assert turn.output_tokens > 0


def test_tool_call_and_tool_result_round_trip(llm: OllamaLLM, calculator: ToolSchema) -> None:
    system = "You are a bank assistant. Use the calculator tool for every calculation."
    tools = [calculator]
    messages: list[Message] = [
        {"role": "user", "content": "What is 17 * 23? Use the calculator tool."}
    ]

    first = llm.respond(system=system, messages=messages, tools=tools)

    assert first.stop_reason == "tool_use", first
    assert len(first.tool_calls) == 1, first
    call = first.tool_calls[0]
    assert call.name == "calculator"
    assert call.id
    expression = call.input.get("expression")
    assert isinstance(expression, str), call
    assert {
        "type": "tool_use",
        "id": call.id,
        "name": "calculator",
        "input": call.input,
    } in first.assistant_content
    output = calculate(expression)
    assert output == "391", f"the model asked for {expression!r}"

    messages.append({"role": "assistant", "content": first.assistant_content})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": call.id, "content": output}],
        }
    )
    second = llm.respond(system=system, messages=messages, tools=tools)

    assert second.stop_reason == "end_turn", second
    assert "391" in second.text


def test_reply_cut_off_by_the_token_limit_is_max_tokens(model_name: str, ollama_host: str) -> None:
    short = OllamaLLM(model_name, host=ollama_host, num_predict=5)
    messages: list[Message] = [
        {"role": "user", "content": "Write a long story about a lighthouse keeper."}
    ]

    turn = short.respond(system="You are a storyteller.", messages=messages, tools=[])

    assert turn.stop_reason == "max_tokens", turn
    assert turn.text


def test_missing_model_says_how_to_download_it(ollama_host: str) -> None:
    missing = OllamaLLM(MISSING_MODEL, host=ollama_host)
    hint = re.escape(f"ollama pull {MISSING_MODEL}")
    with pytest.raises(OllamaError, match=hint):
        missing.check_ready()
    with pytest.raises(OllamaError, match=hint):
        missing.respond(system="s", messages=HELLO, tools=[])


def test_model_without_tool_support_is_refused(
    no_tools_model: str, ollama_host: str, calculator: ToolSchema
) -> None:
    no_tools = OllamaLLM(no_tools_model, host=ollama_host)
    with pytest.raises(OllamaError, match="can't call tools"):
        no_tools.check_ready()
    with pytest.raises(OllamaError, match="HTTP 400"):
        no_tools.respond(system="s", messages=HELLO, tools=[calculator])


def test_address_that_is_not_the_ollama_api_is_reported(model_name: str, ollama_host: str) -> None:
    wrong = OllamaLLM(model_name, host=f"{ollama_host}/not-the-api")
    with pytest.raises(OllamaError, match="was not found") as error:
        wrong.check_ready()
    assert "--ollama-host" in str(error.value)


def test_answer_slower_than_the_timeout_is_reported(model_name: str, ollama_host: str) -> None:
    impatient = OllamaLLM(model_name, host=ollama_host, num_predict=16, timeout=0.05)
    with pytest.raises(OllamaError, match=r"didn't answer within 0\.05 seconds"):
        impatient.respond(system="You are a polite bank assistant.", messages=HELLO, tools=[])
