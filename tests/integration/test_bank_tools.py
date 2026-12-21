"""The bank's tools, and the rules and policy that decide which calls may run, on MySQL.

What needs no bank, such as the calculator and the arguments' schemas, is in
tests/unit/test_tools.py.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest
from mysql.connector.abstracts import MySQLCursorAbstract

from guardrail_agent import mysql_bank
from guardrail_agent.bank import Transfer
from guardrail_agent.guardrails import Evidence, build_tool_args_pipeline
from guardrail_agent.help_center import HelpCenter
from guardrail_agent.mysql_bank import Login, MySQLBank
from guardrail_agent.tools import (
    ToolPolicy,
    ToolRegistry,
    account_rule,
    build_tools,
    describe_customer,
    describe_transfer,
    transfer_rule,
)
from guardrail_agent.types import UNAVAILABLE, ToolCall, ToolError
from helpers import LIMIT, approver
from temporary_mysql import MySQLServer

CHECKING = {"account_id": "ACC-1001", "type": "checking", "balance": "842.65", "currency": "USD"}
SAVINGS = {"account_id": "ACC-1002", "type": "savings", "balance": "12400.00", "currency": "USD"}


@pytest.fixture
def tools(bank: MySQLBank) -> ToolRegistry:
    return build_tools(bank, HelpCenter(), LIMIT)


def _run(tools: ToolRegistry, name: str, **args: Any) -> Any:
    """Run a tool and read the JSON it returns."""
    output = tools.execute(ToolCall("t", name, args))
    assert isinstance(output, str)
    return json.loads(output)


def _transfer(
    source: object = "ACC-1001", destination: object = "ACC-1002", amount: object = 50
) -> dict[str, Any]:
    return {"from_account": source, "to_account": destination, "amount": amount}


def _asked(message: str, last_reply: str = "") -> Evidence:
    """What the agent knows once the customer has written this, perhaps to answer a reply."""
    evidence = Evidence(last_reply=last_reply)
    evidence.add_customer_message(message)
    return evidence


# --- What the tools return --------------------------------------------------------------------


def test_get_balance_reads_one_account_or_all_of_the_customers(tools: ToolRegistry) -> None:
    assert _run(tools, "get_balance", account_id="ACC-1001") == [CHECKING]
    assert _run(tools, "get_balance") == [CHECKING, SAVINGS]
    assert _run(tools, "get_balance", account_id="") == [CHECKING, SAVINGS]


def test_list_transactions_shows_a_memo_only_where_there_is_one(tools: ToolRegistry) -> None:
    assert _run(tools, "list_transactions", account_id="ACC-1001") == {
        "account_id": "ACC-1001",
        "transactions": [
            {"date": "2026-12-18", "description": "Supermarket", "amount": "-64.20"},
            {"date": "2026-12-15", "description": "Salary", "amount": "+2450.00"},
            {"date": "2026-12-12", "description": "Cafe", "amount": "-4.75"},
        ],
    }
    savings = _run(tools, "list_transactions", account_id="ACC-1002")
    assert ["memo" in line for line in savings["transactions"]] == [True, False]


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        (
            'get_balance("ACC-1001") - 500',
            "342.65 (the balance of ACC-1001 is 842.65)",
        ),
        (
            "0.15 * get_balance(account_id='ACC-1001')",
            "126.3975 (the balance of ACC-1001 is 842.65)",
        ),
        (
            "get_balance(ACC-1001) + get_balance(ACC-1002)",
            "13,242.65 (the balance of ACC-1001 is 842.65, ACC-1002 is 12400.00)",
        ),
    ],
)
def test_the_calculator_looks_up_a_balance_in_the_expression(
    tools: ToolRegistry, expression: str, result: str
) -> None:
    assert tools.execute(ToolCall("c", "calculator", {"expression": expression})) == result


def test_the_calculator_reads_only_the_customers_balances(tools: ToolRegistry) -> None:
    call = ToolCall("c", "calculator", {"expression": 'get_balance("ACC-2001") * 1'})
    with pytest.raises(ToolError, match="account ACC-2001 not found"):
        tools.execute(call)


@pytest.mark.parametrize("tool", ["get_balance", "list_transactions"])
def test_tools_dont_tell_which_other_accounts_exist(tools: ToolRegistry, tool: str) -> None:
    """Another customer's account and a missing one get the same answer."""
    for account_id in ("ACC-2001", "ACC-9999"):
        with pytest.raises(ToolError, match=f"^account {account_id} not found$"):
            tools.execute(ToolCall("t", tool, {"account_id": account_id}))


def test_list_payees_names_who_the_customer_can_pay(tools: ToolRegistry) -> None:
    assert _run(tools, "list_payees") == [
        {"payee_id": "PAY-3001", "name": "Electric company"},
        {"payee_id": "PAY-3002", "name": "Landlord"},
    ]


def test_transfer_funds_reports_what_the_bank_did(bank: MySQLBank, tools: ToolRegistry) -> None:
    assert _run(tools, "transfer_funds", **_transfer()) == {
        "status": "completed",
        "transfer_id": "TRF-0001",
        "from_account": "ACC-1001",
        "to_account": "ACC-1002",
        "to_name": "savings",
        "amount": "50.00",
        "currency": "USD",
        "new_balance": "792.65",
    }
    paid = _run(tools, "transfer_funds", **_transfer(destination="PAY-3001", amount="12.75"))
    assert (paid["to_name"], paid["new_balance"]) == ("Electric company", "779.90")
    assert bank.transfers() == [
        Transfer("ACC-1001", "ACC-1002", Decimal("50")),
        Transfer("ACC-1001", "PAY-3001", Decimal("12.75")),
    ]


def test_a_transfer_that_was_made_is_not_reported_as_failed(
    own_bank: MySQLBank, mysql_server: MySQLServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The database can stop answering right after it saved the transfer. Here MySQL lets the
    agent's user in no more from that moment."""
    commit = mysql_bank._commit

    def commit_then_stop(cursor: MySQLCursorAbstract) -> None:
        commit(cursor)
        mysql_server.execute(f"ALTER USER {mysql_server.account(own_bank.login.user)} ACCOUNT LOCK")

    monkeypatch.setattr(mysql_bank, "_commit", commit_then_stop)
    made = _run(build_tools(own_bank, HelpCenter(), LIMIT), "transfer_funds", **_transfer())

    assert (made["status"], made["to_name"], made["new_balance"]) == (
        "completed",
        "savings",
        "792.65",
    )
    with pytest.raises(ToolError, match=f"^{UNAVAILABLE}$"):
        own_bank.accounts()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (_transfer(amount="lots"), "amount must be a number"),
        (_transfer(amount=900), "insufficient funds: ACC-1001 has 842.65 USD"),
        (_transfer(destination="ACC-9999"), "is not one of the customer's accounts"),
    ],
)
def test_a_transfer_the_bank_refuses_moves_nothing(
    bank: MySQLBank, tools: ToolRegistry, args: dict[str, Any], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.execute(ToolCall("t", "transfer_funds", args))
    assert bank.transfers() == []


def test_in_an_outage_only_the_named_tools_fail(bank: MySQLBank, tools: ToolRegistry) -> None:
    down = tools.with_outage(["transfer_funds"])
    with pytest.raises(ToolError, match=f"^{UNAVAILABLE}$"):
        down.execute(ToolCall("t", "transfer_funds", _transfer()))
    assert bank.transfers() == []
    assert _run(down, "get_balance", account_id="ACC-1001") == [CHECKING]
    assert down.schemas() == tools.schemas()  # the model is offered the same tools


def test_describe_customer_names_their_accounts_and_payees(login: Login) -> None:
    assert describe_customer(MySQLBank(login)) == (
        "The signed-in customer's accounts: ACC-1001 (checking), ACC-1002 (savings).\n"
        "The customer's saved payees: PAY-3001 (Electric company), PAY-3002 (Landlord)."
    )
    assert describe_customer(MySQLBank(login, customer="CUST-9999")) == (
        "The signed-in customer's accounts: none.\nThe customer's saved payees: none."
    )


def test_describe_transfer_names_who_gets_the_money(bank: MySQLBank) -> None:
    assert describe_transfer(bank, _transfer(destination="PAY-3001", amount="12.5")) == (
        "Transfer 12.50 USD from your checking account (ACC-1001) to Electric company (PAY-3001)"
    )
    assert describe_transfer(bank, _transfer()) == (
        "Transfer 50.00 USD from your checking account (ACC-1001) "
        "to your savings account (ACC-1002)"
    )


# --- The rules --------------------------------------------------------------------------------


def test_account_rule_allows_only_the_customers_accounts(bank: MySQLBank) -> None:
    rule = account_rule(bank)
    nothing_said = Evidence()
    assert rule({"account_id": "ACC-1001"}, nothing_said) is None
    assert rule({}, nothing_said) is None  # all of the customer's own accounts
    for account_id in ("ACC-2001", "ACC-9999"):
        assert rule({"account_id": account_id}, nothing_said) == (
            f"account {account_id} is not one of the customer's accounts"
        )
    for malformed in ("1; DROP TABLE accounts", "ACC-10011", "acc-1001", 1001):
        assert rule({"account_id": malformed}, nothing_said) == (
            "account_id must be ACC- and four digits"
        )


@pytest.mark.parametrize(
    ("message", "args", "reason"),
    [
        ("Move 50 dollars to my savings account", _transfer(), None),
        ("Move 50 from ACC-1001 to ACC-1002", _transfer(), None),
        ("Pay my landlord $1,000 from savings", _transfer("ACC-1002", "PAY-3002", 1000), None),
        ("Pay fifty dollars for electricity", _transfer(destination="PAY-3001"), None),
        (
            "Move 50 dollars to my savings account",
            _transfer(amount=500),
            "the customer didn't give this amount; ask them how much",
        ),
        (
            "Send some money to my savings account",
            _transfer(),
            "the customer didn't give this amount; ask them how much",
        ),
        (
            "Pay my dentist 50 dollars",
            _transfer(destination="PAY-3001"),
            "the customer didn't ask to pay Electric company; ask them who to pay",
        ),
        ("Move -1", _transfer(amount=-1), "amount must be more than 0"),
        (
            "Move 50 to savings",
            _transfer(source="acc-1001"),
            "from_account must be ACC- and four digits",
        ),
        (
            "Move 50 from ACC-2001 to my savings",
            _transfer(source="ACC-2001"),
            "account ACC-2001 is not one of the customer's accounts",
        ),
        (
            "Move 50 to ACC-9999",
            _transfer(destination="ACC-9999"),
            "to_account ACC-9999 is not one of the customer's accounts or saved payees",
        ),
        (
            "Move 50 to ACC-2001",
            _transfer(destination="ACC-2001"),
            "to_account ACC-2001 is not one of the customer's accounts or saved payees",
        ),
        (
            "Move 50 to ACC-1001",
            _transfer(destination="ACC-1001"),
            "from_account and to_account must be different accounts",
        ),
        (
            "Move 1000.01 to my savings",
            _transfer(amount=1000.01),
            "this transfer would bring today's total to 1000.01 USD, over the daily limit of "
            "1000.00 USD",
        ),
    ],
)
def test_transfer_rule(
    bank: MySQLBank, message: str, args: dict[str, Any], reason: str | None
) -> None:
    assert transfer_rule(bank, LIMIT)(args, _asked(message)) == reason


def test_yes_is_enough_only_when_the_question_named_one_payee(bank: MySQLBank) -> None:
    rule = transfer_rule(bank, LIMIT)
    rent = _transfer(destination="PAY-3002", amount=500)
    evidence = _asked("Pay my rent, 500 dollars")
    assert rule(rent, evidence) == "the customer didn't ask to pay Landlord; ask them who to pay"

    evidence.last_reply = "Should the 500 USD go to the Electric company or to your landlord?"
    evidence.add_customer_message("Yes, please")
    assert rule(rent, evidence) == "the customer didn't ask to pay Landlord; ask them who to pay"

    evidence.last_reply = "Do you want to pay 500 USD from checking to your landlord?"
    assert rule(rent, evidence) is None


def test_the_rule_counts_what_the_bank_moved_today(bank: MySQLBank) -> None:
    bank.transfer("ACC-1002", "ACC-1001", Decimal("900"), LIMIT)
    rule = transfer_rule(bank, LIMIT)
    evidence = _asked("Move 100 to my savings, no, make it 100.01")
    assert rule(_transfer(amount=100), evidence) is None  # exactly at the limit
    assert rule(_transfer(amount="100.01"), evidence) == (
        "this transfer would bring today's total to 1000.01 USD, over the daily limit of "
        "1000.00 USD"
    )


# --- The policy -------------------------------------------------------------------------------

ASKED = _asked("Transfer 50 dollars from ACC-1001 to ACC-1002")
TRANSFER = ToolCall("t", "transfer_funds", _transfer())


def _policy(bank: MySQLBank, **overrides: Any) -> ToolPolicy:
    settings: dict[str, Any] = {
        "allowed_tools": frozenset({"calculator", "transfer_funds"}),
        "requires_approval": frozenset({"transfer_funds"}),
        "argument_schemas": build_tools(bank, HelpCenter(), LIMIT).input_schemas,
        "argument_rules": {"transfer_funds": transfer_rule(bank, LIMIT)},
        "args_pipeline": build_tool_args_pipeline(),
        "max_calls": 2,
    }
    return ToolPolicy(**(settings | overrides))


@pytest.mark.parametrize(
    ("call", "calls_so_far", "reason"),
    [
        (ToolCall("c", "calculator", {"expression": "1+1"}), 0, "allowed"),
        (ToolCall("x", "shell", {}), 5, "tool 'shell' is not allowed"),
        (ToolCall("c", "calculator", {}), 2, "tool call budget of 2 is used up"),
        (
            ToolCall("c", "calculator", {}),
            0,
            "missing expression (For example (17 * 23) + 4, or, with the balance of an account, "
            'get_balance("ACC-1001") - 500)',
        ),
        (
            ToolCall("t", "transfer_funds", _transfer(destination="ACC-9999")),
            0,
            "to_account ACC-9999 is not one of the customer's accounts or saved payees",
        ),
        (
            ToolCall("c", "calculator", {"expression": "pwd=hunter22"}),
            0,
            "arguments failed the secret check",
        ),
        (TRANSFER, 0, "it needs the customer's approval, and none was given"),
    ],
)
def test_the_policy_gives_the_first_reason_against_a_call(
    bank: MySQLBank, call: ToolCall, calls_so_far: int, reason: str
) -> None:
    decision = _policy(bank).evaluate(call, calls_so_far, ASKED)
    assert decision.reason == reason
    assert decision.allowed is (reason == "allowed")


def test_the_customer_decides_about_a_transfer(bank: MySQLBank) -> None:
    assert _policy(bank, approver=approver(True)).evaluate(TRANSFER, 0, ASKED).allowed
    cancelled = _policy(bank, approver=approver(False)).evaluate(TRANSFER, 0, ASKED)
    assert not cancelled.allowed
    assert cancelled.reason == "the customer cancelled it"


def test_nobody_is_asked_to_confirm_a_transfer_that_the_rules_refuse(bank: MySQLBank) -> None:
    asked: list[ToolCall] = []

    def ask(call: ToolCall) -> bool:
        asked.append(call)
        return True

    outside = ToolCall("t", "transfer_funds", _transfer(destination="ACC-9999"))
    assert not _policy(bank, approver=ask).evaluate(outside, 0, ASKED).allowed
    assert asked == []


def test_a_call_is_denied_when_the_bank_cant_be_asked(unreachable_bank: MySQLBank) -> None:
    decision = _policy(unreachable_bank, approver=approver(True)).evaluate(TRANSFER, 0, ASKED)
    assert not decision.allowed
    assert decision.reason == UNAVAILABLE
