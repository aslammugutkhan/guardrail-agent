"""The tools' parts that need no bank: the calculator, which numbers it takes, the registry, and
the arguments' schemas. The tools and rules that read the bank are in
tests/integration/test_bank_tools.py."""

from __future__ import annotations

from typing import Any

import pytest

from guardrail_agent.guardrails import Evidence
from guardrail_agent.help_center import HelpCenter
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.tools import (
    ToolRegistry,
    ToolSpec,
    build_tools,
    calculate,
    calculation_rule,
    schema_problem,
)
from guardrail_agent.types import Document, ToolCall, ToolError
from helpers import LIMIT


@pytest.fixture
def tools(unreachable_bank: MySQLBank) -> ToolRegistry:
    return build_tools(unreachable_bank, HelpCenter(), LIMIT)


def _asked(message: str) -> Evidence:
    """What the agent knows once the customer has written this."""
    evidence = Evidence()
    evidence.add_customer_message(message)
    return evidence


# --- Calculator -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("17 * 23", "391"),
        ("(1 + 2) * -3", "-9"),
        ("10 / 4", "2.5"),
        ("7 // 2", "3"),
        ("7 % 4", "3"),
        ("2 ** 10", "1,024"),
        ("0.1 + 0.2", "0.3"),
        ("+5", "5"),
        ("100 / 3", "33.3333333333"),
        ("12,400.00 * 0.15", "1,860"),
        ("1,00,000 + 1", "100,001"),
        ("842.65 + 12400", "13,242.65"),
        ("123456 * 78910", "9,741,912,960"),
    ],
)
def test_calculator(expression: str, expected: str) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("__import__('os').system('echo hi')", "only numbers"),
        ("abs(-1)", "only numbers"),
        ("x + 1", "only numbers"),
        ("True + 1", "only numbers"),
        ("'a' * 3", "only numbers"),
        ("1 / 0", "division by zero"),
        ("2 ** 1000", "exponent larger"),
        ("((9 ** 99) ** 99) ** 99", "too large"),
        ("(9 ** 99) ** 10 * (9 ** 99) ** 10", "too large"),
        ("10.0 ** 99 * 10.0 ** 99 * 10.0 ** 99 * 10.0 ** 99", "too large"),
        ("(-8) ** 0.5", "not a real number"),
        ("1 +", "not valid arithmetic"),
        ("1" * 201, "longer than"),
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        calculate(expression)


@pytest.mark.parametrize(
    ("message", "expression", "made_up"),
    [
        ("What is (17 * 23) + 4?", "(17 * 23) + 4", None),
        ("What is 2% of my savings?", '0.02 * get_balance("ACC-1002")', None),
        ("What is 20% off 80 dollars?", "80 * 0.8", None),
        ("What do I have if I save 200 a month for 2 years?", "200 * 12 * 2", None),
        ("Split 250 dollars three ways", "250 / 3", None),
        ("What is half of my savings?", '0.5 * get_balance("ACC-1002")', None),
        ("What is ten percent of my savings?", '0.1 * get_balance("ACC-1002")', None),
        ("What's left if I spend two thirds of 90 dollars?", "90 * 0.3333", None),
        ("What is 3/4 of 90?", "0.75 * 90", None),
        # The wrong share.
        ("What is a third of my savings?", '0.5 * get_balance("ACC-1002")', "0.5"),
        # A balance and an exchange rate that the model made up.
        ("What is 2% of my savings?", "0.02 * 1000", "1000"),
        ("How much is 50 dollars in rupees?", "50 * 74.83", "74.83"),
        # Other ways to write a number that the calculator can read.
        ("How much is 50 dollars in euros?", "50 * .85", ".85"),
        ("How much is 50 dollars in rupees?", "50 * 8.2e1", "8.2e1"),
        ("How much is 50 dollars in rupees?", "50 * 0x52", "0x52"),
        ("How much is 50 dollars in rupees?", "50 * 8_2", "8_2"),
    ],
)
def test_a_calculation_uses_only_numbers_that_someone_gave(
    message: str, expression: str, made_up: str | None
) -> None:
    reason = calculation_rule({"expression": expression}, _asked(message))
    if made_up is None:
        assert reason is None
    else:
        assert reason is not None
        assert reason.startswith(f"{made_up} is in no message or tool result")


@pytest.mark.parametrize("expression", ["50 USD * 82", "50 * 82\0", "50 * 82 +", "9" * 201])
def test_the_calculator_itself_refuses_what_it_cant_read(expression: str) -> None:
    assert calculation_rule({"expression": expression}, _asked("50 dollars in rupees?")) is None
    with pytest.raises(ToolError, match=r"not valid arithmetic|longer than"):
        calculate(expression)


def test_a_number_from_a_tool_can_be_used_in_a_calculation() -> None:
    evidence = _asked("What is double my balance?")
    args = {"expression": "842.65 * 2"}
    assert calculation_rule(args, evidence) is not None
    evidence.add_tool_result('{"balance": "842.65"}')
    assert calculation_rule(args, evidence) is None


# --- The registry -----------------------------------------------------------------------------


def test_search_help_returns_articles(tools: ToolRegistry) -> None:
    fee = tools.execute(ToolCall("t", "search_help", {"query": "overdraft fee"}))
    assert [document.id for document in fee if isinstance(document, Document)] == ["HELP-05"]
    assert tools.execute(ToolCall("t", "search_help", {"query": "mortgage"})) == []


def test_tool_schemas_are_complete(tools: ToolRegistry) -> None:
    assert tools.names == {
        "calculator",
        "get_balance",
        "list_transactions",
        "list_payees",
        "transfer_funds",
        "search_help",
    }
    for schema in tools.schemas():
        assert schema["description"]
        input_schema = tools.input_schemas[schema["name"]]
        assert input_schema == schema["input_schema"]
        assert input_schema["additionalProperties"] is False
        assert set(input_schema["required"]) <= set(input_schema["properties"])
        assert all(argument["description"] for argument in input_schema["properties"].values())


def test_registry_rejects_unknown_and_duplicate_names(tools: ToolRegistry) -> None:
    def handler(_args: dict[str, Any]) -> str:
        return ""

    spec = ToolSpec("t", "d", {"type": "object"}, handler)
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([spec, spec])
    with pytest.raises(ToolError, match="unknown tool 'rm_rf'"):
        ToolRegistry([spec]).execute(ToolCall("t", "rm_rf", {}))
    with pytest.raises(ValueError, match="unknown tools: \\['transfer'\\]"):
        tools.with_outage(["transfer"])


# --- Validating the arguments -----------------------------------------------------------------

TRANSFER = {"from_account": "ACC-1001", "to_account": "ACC-1002", "amount": 50}


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (TRANSFER, None),
        ({**TRANSFER, "amount": "50"}, None),
        ({**TRANSFER, "amount": " 50.00 "}, None),
        (
            {"from_account": "ACC-1001", "amount": ""},
            "missing to_account (The ID of another of the customer's accounts or of a saved "
            "payee), amount (The amount in USD the customer asked to move)",
        ),
        ({**TRANSFER, "note": "rent", "at": "noon"}, "unexpected at, note"),
        ({**TRANSFER, "from_account": 1001}, "from_account must be a string"),
        ({**TRANSFER, "amount": "fifty"}, "amount must be a number"),
        ({**TRANSFER, "amount": True}, "amount must be a number"),
        ({**TRANSFER, "amount": [50]}, "amount must be a number"),
    ],
)
def test_arguments_must_fit_the_tools_schema(
    tools: ToolRegistry, args: dict[str, Any], problem: str | None
) -> None:
    assert schema_problem(tools.input_schemas["transfer_funds"], args) == problem


def test_an_optional_argument_may_be_left_out_or_empty(tools: ToolRegistry) -> None:
    schema = tools.input_schemas["get_balance"]
    assert schema_problem(schema, {}) is None
    assert schema_problem(schema, {"account_id": None}) is None
