"""The parts of the Ollama backend that need no server: converting the conversation to Ollama's
chat format, finding the server, and reporting a server that isn't there.

Requests to an Ollama server and model are in tests/integration/test_ollama_server.py.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from guardrail_agent.help_center import HelpCenter
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.ollama_backend import (
    DEFAULT_OLLAMA_HOST,
    OllamaError,
    OllamaLLM,
    _arguments,
    _error_detail,
    _is_loopback,
    resolve_host,
    to_ollama_messages,
    to_ollama_tools,
)
from guardrail_agent.tools import build_tools
from guardrail_agent.types import Message
from helpers import LIMIT


def test_history_conversion() -> None:
    other_block: Any = {"type": "image", "source": {"data": "..."}}  # a type Ollama can't take
    messages: list[Message] = [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": [
                other_block,
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "calculator",
                    "input": {"expression": "2+2"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "4"},
                {"type": "tool_result", "tool_use_id": "unknown", "content": "x", "is_error": True},
                {"type": "text", "text": "Thanks"},
            ],
        },
        {"role": "assistant", "content": []},
    ]
    assert to_ollama_messages("sys", messages) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {"id": "t1", "function": {"name": "calculator", "arguments": {"expression": "2+2"}}}
            ],
        },
        {"role": "tool", "content": "4", "tool_name": "calculator", "tool_call_id": "t1"},
        {"role": "tool", "content": "x", "tool_call_id": "unknown"},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": ""},
    ]


def test_tool_conversion_keeps_the_schema(unreachable_bank: MySQLBank) -> None:
    tools = build_tools(unreachable_bank, HelpCenter(), LIMIT)
    schemas = tools.schemas()
    converted = to_ollama_tools(schemas)
    assert [tool["type"] for tool in converted] == ["function"] * len(schemas)
    assert [tool["function"]["name"] for tool in converted] == [s["name"] for s in schemas]
    assert converted[1]["function"]["parameters"] == schemas[1]["input_schema"]
    assert to_ollama_tools([{"name": "bare", "input_schema": {"type": "object"}}]) == [
        {
            "type": "function",
            "function": {"name": "bare", "description": "", "parameters": {"type": "object"}},
        }
    ]


def test_request_options() -> None:
    assert OllamaLLM(host="localhost").options == {
        "num_ctx": 8192,
        "num_predict": 512,
        "temperature": 0.0,
    }
    llm = OllamaLLM("llama3.2:3b", host="localhost", num_ctx=4096, num_predict=256, temperature=0.7)
    assert llm.model == "llama3.2:3b"
    assert llm.options == {"num_ctx": 4096, "num_predict": 256, "temperature": 0.7}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"expression": "2+2"}, {"expression": "2+2"}),
        (None, {}),
        ('{"expression": "2+2"}', {}),
        (["expression"], {}),
    ],
)
def test_tool_arguments_must_be_an_object(raw: Any, expected: dict[str, Any]) -> None:
    assert _arguments(raw) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"error": "model \\"x\\" not found"}', 'model "x" not found'),
        (b"404 page not found\n", "404 page not found"),
        (b'["not", "an", "error", "object"]', '["not", "an", "error", "object"]'),
        (b"", ""),
    ],
)
def test_error_detail(body: bytes, expected: str) -> None:
    assert _error_detail(body) == expected


def test_unreachable_server_says_how_to_start_it(closed_port_url: str) -> None:
    llm = OllamaLLM(host=closed_port_url)
    message = re.escape(f"Can't reach Ollama at {closed_port_url}")
    with pytest.raises(OllamaError, match=message):
        llm.check_ready()
    with pytest.raises(OllamaError, match="ollama serve"):
        llm.respond(system="s", messages=[{"role": "user", "content": "hi"}], tools=[])


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        (None, DEFAULT_OLLAMA_HOST),
        ("", DEFAULT_OLLAMA_HOST),
        ("   ", DEFAULT_OLLAMA_HOST),
        ("localhost", "http://localhost:11434"),
        ("10.0.0.5:8080", "http://10.0.0.5:8080"),
        ("https://ollama.example/", "https://ollama.example"),
        ("http://gpu-box:11434", "http://gpu-box:11434"),
        ("::1", "http://[::1]:11434"),
        ("[::1]", "http://[::1]:11434"),
        ("[::1]:9000", "http://[::1]:9000"),
    ],
)
def test_resolve_host(monkeypatch: pytest.MonkeyPatch, host: str | None, expected: str) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_host(host) == expected


def test_resolve_host_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert resolve_host() == "http://0.0.0.0:11434"
    assert resolve_host("gpu-box:1234") == "http://gpu-box:1234"
    assert OllamaLLM().host == "http://0.0.0.0:11434"


@pytest.mark.parametrize(
    ("url", "loopback"),
    [
        ("http://127.0.0.1:11434", True),
        ("http://localhost:11434", True),
        ("http://[::1]:11434", True),
        ("http://0.0.0.0:11434", True),
        ("http://gpu-box:11434", False),
        ("https://ollama.example", False),
    ],
)
def test_requests_to_this_machine_skip_proxies(url: str, loopback: bool) -> None:
    assert _is_loopback(url) is loopback
