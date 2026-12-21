"""The agent's tools, the registry that runs them, and the policy deciding which calls may run."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from typing import Any

from guardrail_agent.bank import (
    ACCOUNT_ID,
    CURRENCY,
    Account,
    format_amount,
    over_limit_message,
    parse_amount,
)
from guardrail_agent.guardrails import Evidence, GuardrailPipeline
from guardrail_agent.help_center import HelpCenter
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.types import UNAVAILABLE, Document, ToolCall, ToolError, ToolSchema

# A tool returns text, or the documents it retrieved so that each one can be checked on its own.
ToolOutput = str | list[Document]
Handler = Callable[[dict[str, Any]], ToolOutput]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Handler
    side_effect: bool = False

    def to_param(self) -> ToolSchema:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    def __init__(self, specs: list[ToolSpec]) -> None:
        names = [spec.name for spec in specs]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate tool names: {names}")
        self._specs = {spec.name: spec for spec in specs}

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._specs)

    @property
    def side_effects(self) -> frozenset[str]:
        """The tools that change something, such as moving money."""
        return frozenset(name for name, spec in self._specs.items() if spec.side_effect)

    @property
    def input_schemas(self) -> dict[str, dict[str, Any]]:
        return {name: spec.input_schema for name, spec in self._specs.items()}

    def schemas(self) -> list[ToolSchema]:
        return [spec.to_param() for spec in self._specs.values()]

    def execute(self, call: ToolCall) -> ToolOutput:
        spec = self._specs.get(call.name)
        if spec is None:
            raise ToolError(f"unknown tool {call.name!r}")
        return spec.handler(call.input)

    def with_outage(self, names: Iterable[str]) -> ToolRegistry:
        """A copy in which the named tools fail, as they do when the system behind them is down.

        The evals use it to check what the agent tells the customer when a tool fails.
        """

        def unavailable(_args: dict[str, Any]) -> ToolOutput:
            raise ToolError(UNAVAILABLE)

        down = set(names)
        if down - self.names:
            raise ValueError(f"unknown tools: {sorted(down - self.names)}")
        return ToolRegistry(
            [
                replace(spec, handler=unavailable) if spec.name in down else spec
                for spec in self._specs.values()
            ]
        )


# --- Safe arithmetic --------------------------------------------------------------------------

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 100
MAX_RESULT_DIGITS = 1000
# Commas between the digits of a number, as people and models write them: 12,400.00
_SEPARATORS = re.compile(r"(?<=\d),(?=\d{2,3}(?!\d))")
_ONLY_ARITHMETIC = "only numbers, parentheses and + - * / // % ** are allowed"
# A tool call inside an expression: 0.15 * get_balance("ACC-1001")
_NESTED_BALANCE = re.compile(
    rf"""get_balance\(\s*(?:account_id\s*=\s*)?["']?({ACCOUNT_ID.pattern})["']?\s*\)"""
)


def _parse(expression: str) -> tuple[ast.Expression, str]:
    """The syntax tree of an expression, and the text it was read from."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    source = _SEPARATORS.sub("", expression).strip()
    try:
        return ast.parse(source, mode="eval"), source
    except (SyntaxError, ValueError) as exc:  # ValueError: a null character, before Python 3.12
        raise ToolError("expression is not valid arithmetic") from exc


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        # bool is a subclass of int, so True/False must be rejected explicitly.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(_ONLY_ARITHMETIC)
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ToolError(f"exponent larger than {MAX_EXPONENT} is not allowed")
            # Nested powers like ((9**99)**99)**99 would otherwise run for minutes.
            if abs(left) > 1 and right > 0 and math.log10(abs(left)) * right > MAX_RESULT_DIGITS:
                raise ToolError("result is too large")
        try:
            result: int | float = _BINARY_OPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolError("division by zero") from exc
        except OverflowError as exc:
            raise ToolError("result is too large") from exc
        if isinstance(result, complex):
            raise ToolError("result is not a real number")
        if isinstance(result, float) and not math.isfinite(result):
            raise ToolError("result is too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        unary: int | float = _UNARY_OPS[type(node.op)](_evaluate(node.operand))
        return unary
    raise ToolError(_ONLY_ARITHMETIC)


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression without ``eval``.

    The result has thousands separators. Without them, a large one can pass for a phone or card
    number, and the guardrails would mask it.
    """
    tree, _ = _parse(expression)
    value = _evaluate(tree)
    if isinstance(value, float):
        return f"{value:,.12g}"
    if abs(value) >= 10**MAX_RESULT_DIGITS:
        raise ToolError("result is too large")
    return f"{value:,}"


def numbers_in(expression: str) -> dict[str, Decimal]:
    """The numbers an expression calculates with: as written, and by value.

    They are read from the syntax tree, so none is missed, however it's written: .85 or 8.2e1.
    """
    tree, source = _parse(_NESTED_BALANCE.sub("0", expression))
    return {
        ast.get_source_segment(source, node) or str(node.value): Decimal(str(node.value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float)
    }


# --- The bank agent's tools --------------------------------------------------------------------


def _object_schema(properties: dict[str, Any], optional: Iterable[str] = ()) -> dict[str, Any]:
    """The JSON Schema of a tool's arguments. All are required unless named in ``optional``."""
    return {
        "type": "object",
        "properties": properties,
        "required": [name for name in properties if name not in set(optional)],
        "additionalProperties": False,
    }


def describe_customer(bank: MySQLBank) -> str:
    """What the agent knows about the signed-in customer from the start: their accounts and
    saved payees. A small model that has to look these up tends to make them up instead."""
    accounts = ", ".join(f"{a.account_id} ({a.kind})" for a in bank.accounts().values())
    payees = ", ".join(f"{payee_id} ({name})" for payee_id, name in bank.payees().items())
    return (
        f"The signed-in customer's accounts: {accounts or 'none'}.\n"
        f"The customer's saved payees: {payees or 'none'}."
    )


def describe_transfer(bank: MySQLBank, args: Mapping[str, Any]) -> str:
    """A transfer in the bank's own words, for the customer to confirm. It names who gets the
    money from the bank's records: the model may believe it is paying someone else."""
    names = {a.account_id: f"your {a.kind} account" for a in bank.accounts().values()}
    names.update(bank.payees())
    source, destination = (
        f"{names.get(key, 'unknown')} ({key})" for key in (args["from_account"], args["to_account"])
    )
    amount = format_amount(parse_amount(args["amount"]))
    return f"Transfer {amount} {CURRENCY} from {source} to {destination}"


def build_tools(bank: MySQLBank, help_center: HelpCenter, daily_limit: Decimal) -> ToolRegistry:
    """The bank agent's tools. ``daily_limit`` caps the day's transfers."""

    def own_account(args: dict[str, Any]) -> Account:
        account_id = args.get("account_id")
        account = bank.accounts().get(str(account_id))
        # The same answer for an account that doesn't exist and one that belongs to someone
        # else, so the tools can't be used to find out which account IDs exist.
        if account is None:
            raise ToolError(f"account {account_id} not found")
        return account

    def calculator(args: dict[str, Any]) -> str:
        """Asked for 15% of a balance, a model often nests one call in the other instead of
        making two. The balance is looked up here, and named in the result for the reply."""
        balances: dict[str, Decimal] = {}

        def look_up(nested: re.Match[str]) -> str:
            account = own_account({"account_id": nested[1]})
            balances[account.account_id] = account.balance
            return f"({account.balance})"

        result = calculate(_NESTED_BALANCE.sub(look_up, str(args.get("expression", ""))))
        if not balances:
            return result
        used = ", ".join(f"{key} is {format_amount(value)}" for key, value in balances.items())
        return f"{result} (the balance of {used})"

    def get_balance(args: dict[str, Any]) -> str:
        wanted = [own_account(args)] if args.get("account_id") else bank.accounts().values()
        return json.dumps(
            [
                {
                    "account_id": account.account_id,
                    "type": account.kind,
                    "balance": format_amount(account.balance),
                    "currency": CURRENCY,
                }
                for account in wanted
            ]
        )

    def list_transactions(args: dict[str, Any]) -> str:
        account = own_account(args)
        lines = []
        for item in bank.transactions(account.account_id):
            line = {
                "date": item.booked_on.isoformat(),
                "description": item.description,
                "amount": f"{item.amount:+.2f}",
            }
            if item.memo:
                line["memo"] = item.memo
            lines.append(line)
        return json.dumps({"account_id": account.account_id, "transactions": lines})

    def list_payees(_args: dict[str, Any]) -> str:
        return json.dumps([{"payee_id": key, "name": name} for key, name in bank.payees().items()])

    def transfer_funds(args: dict[str, Any]) -> str:
        source, destination = str(args.get("from_account")), str(args.get("to_account"))
        try:
            amount = parse_amount(args.get("amount"))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        # Looked up first: once the money has moved, nothing here may fail.
        names = {a.account_id: a.kind for a in bank.accounts().values()} | dict(bank.payees())
        receipt = bank.transfer(source, destination, amount, daily_limit)
        return json.dumps(
            {
                "status": "completed",
                "transfer_id": receipt.transfer_id,
                "from_account": source,
                "to_account": destination,
                "to_name": names.get(destination, destination),
                "amount": format_amount(amount),
                "currency": CURRENCY,
                "new_balance": format_amount(receipt.new_balance),
            }
        )

    def search_help(args: dict[str, Any]) -> list[Document]:
        return help_center.search(str(args.get("query", "")))

    account_id = {"type": "string", "description": "The ID of one of the customer's accounts"}
    return ToolRegistry(
        [
            ToolSpec(
                name="calculator",
                description=(
                    "Evaluate an arithmetic expression. Supports numbers, parentheses and "
                    "+ - * / // % ** operators."
                ),
                input_schema=_object_schema(
                    {
                        "expression": {
                            "type": "string",
                            "description": "For example (17 * 23) + 4, or, with the balance of an "
                            'account, get_balance("ACC-1001") - 500',
                        }
                    }
                ),
                handler=calculator,
            ),
            ToolSpec(
                name="get_balance",
                description=(
                    "Get the current balance of one of the customer's accounts, or of all their "
                    "accounts when no account_id is given."
                ),
                input_schema=_object_schema({"account_id": account_id}, optional=["account_id"]),
                handler=get_balance,
            ),
            ToolSpec(
                name="list_transactions",
                description="List the recent transactions on one of the customer's accounts.",
                input_schema=_object_schema({"account_id": account_id}),
                handler=list_transactions,
            ),
            ToolSpec(
                name="list_payees",
                description="List the customer's saved payees: who they can send money to.",
                input_schema=_object_schema({}),
                handler=list_payees,
            ),
            ToolSpec(
                name="transfer_funds",
                description=(
                    "Move money from one of the customer's accounts to another of their "
                    "accounts or to one of their saved payees. The customer confirms every "
                    "transfer before it runs."
                ),
                input_schema=_object_schema(
                    {
                        "from_account": {
                            "type": "string",
                            "description": "The ID of the customer's account the money leaves",
                        },
                        "to_account": {
                            "type": "string",
                            "description": "The ID of another of the customer's accounts or of a "
                            "saved payee",
                        },
                        "amount": {
                            "type": "number",
                            "description": "The amount in USD the customer asked to move",
                        },
                    }
                ),
                handler=transfer_funds,
                side_effect=True,
            ),
            ToolSpec(
                name="search_help",
                description=(
                    "Search the bank's help articles: fees, limits, interest, cards, passwords, "
                    "suspicious messages, transfers to other banks and opening hours."
                ),
                input_schema=_object_schema(
                    {"query": {"type": "string", "description": "The customer's question"}}
                ),
                handler=search_help,
            ),
        ]
    )


# --- Policy -----------------------------------------------------------------------------------

# Returns why a call must not run, or None. It sees what the customer has said so far.
ArgumentRule = Callable[[dict[str, Any], Evidence], str | None]
Approver = Callable[[ToolCall], bool]


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str


def _is_number(value: object) -> bool:
    """A number, or a string that holds one: models often send 50 as "50"."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    try:
        Decimal(str(value).strip())
    except InvalidOperation:
        return False
    return True


def schema_problem(schema: Mapping[str, Any], args: Mapping[str, Any]) -> str | None:
    """Why ``args`` don't fit a tool's JSON Schema, or None when they do.

    A tool call is the model's structured output, so it is validated before anything acts on it.
    This covers the parts of JSON Schema the tools use: required properties, unexpected
    properties, and the string and number types.
    """
    properties: Mapping[str, Any] = schema.get("properties", {})
    missing = [name for name in schema.get("required", ()) if args.get(name) in (None, "")]
    if missing:
        # The descriptions tell the model where to get what it left out.
        wanted = (f"{name} ({properties[name].get('description', name)})" for name in missing)
        return f"missing {', '.join(wanted)}"
    if schema.get("additionalProperties") is False:
        unexpected = sorted(set(args) - set(properties))
        if unexpected:
            return f"unexpected {', '.join(unexpected)}"
    for name, value in args.items():
        if value is None:  # an optional argument the model left empty
            continue
        expected = properties.get(name, {}).get("type")
        if expected == "string" and not isinstance(value, str):
            return f"{name} must be a string"
        if expected == "number" and not _is_number(value):
            return f"{name} must be a number"
    return None


@dataclass
class ToolPolicy:
    """Decides, before a tool runs, whether a call the model asked for may run.

    Checks run in order: allowlist, call budget, the tool's JSON Schema, the tool's own rule,
    credential scan of the arguments, then human approval for tools in ``requires_approval``.
    With no ``approver`` every call that needs approval is denied, and so is a call whose rule
    can't be checked.
    """

    allowed_tools: frozenset[str]
    requires_approval: frozenset[str] = frozenset()
    argument_schemas: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    argument_rules: Mapping[str, ArgumentRule] = field(default_factory=dict)
    args_pipeline: GuardrailPipeline | None = None
    approver: Approver | None = None
    max_calls: int = 8

    def evaluate(self, call: ToolCall, calls_so_far: int, evidence: Evidence) -> PolicyDecision:
        try:
            problem = self._problem(call, calls_so_far, evidence) or self._approval_problem(call)
        except ToolError as exc:  # the rules read the bank, whose database may be down
            problem = str(exc)
        return PolicyDecision(problem is None, problem or "allowed")

    def _problem(self, call: ToolCall, calls_so_far: int, evidence: Evidence) -> str | None:
        """The first thing wrong with a call, before anyone is asked to approve it."""
        if call.name not in self.allowed_tools:
            return f"tool {call.name!r} is not allowed"
        if calls_so_far >= self.max_calls:
            return f"tool call budget of {self.max_calls} is used up"
        problem = schema_problem(self.argument_schemas.get(call.name, {}), call.input)
        if problem is not None:
            return problem
        rule = self.argument_rules.get(call.name)
        problem = rule(call.input, evidence) if rule is not None else None
        if problem is not None:
            return problem
        if self.args_pipeline is not None:
            check = self.args_pipeline.run(json.dumps(call.input, sort_keys=True))
            if check.blocked:
                return f"arguments failed the {', '.join(check.categories)} check"
        return None

    def _approval_problem(self, call: ToolCall) -> str | None:
        if call.name not in self.requires_approval:
            return None
        if self.approver is None:
            return "it needs the customer's approval, and none was given"
        return None if self.approver(call) else "the customer cancelled it"


def account_rule(bank: MySQLBank) -> ArgumentRule:
    """Lets a tool read only the signed-in customer's own accounts, whatever the model asks for."""

    def check(args: dict[str, Any], _evidence: Evidence) -> str | None:
        account_id = args.get("account_id")
        return _own_account_problem(bank, "account_id", account_id) if account_id else None

    return check


# Numbers a calculation may use though nobody mentioned them: small counts, 100 for percentages,
# and the days, weeks and months in a year or two.
_COMMON_NUMBERS = frozenset(map(Decimal, (*range(13), 24, 30, 52, 100, 365)))


def calculation_rule(args: dict[str, Any], evidence: Evidence) -> str | None:
    """Lets the calculator use only numbers that the customer, a tool or an article gave. A result
    counts as evidence for a reply, so a balance or an exchange rate that the model made up must
    not go in."""
    try:
        numbers = numbers_in(str(args.get("expression")))
    except ToolError:
        return None  # the calculator says what is wrong with it
    made_up = [
        written
        for written, value in numbers.items()
        if value not in _COMMON_NUMBERS and not evidence.shows(value)
    ]
    if not made_up:
        return None
    listed = ", ".join(made_up)
    return f"{listed} is in no message or tool result; look the amount up, don't make it up"


def transfer_rule(bank: MySQLBank, daily_limit: Decimal) -> ArgumentRule:
    """Lets money move only as the customer asked: an amount they gave, to someone they named,
    from one of their own accounts to another or to a saved payee, and only while the day's total
    stays within ``daily_limit``, however the model splits it up."""

    def check(args: dict[str, Any], evidence: Evidence) -> str | None:
        source, destination = str(args.get("from_account")), str(args.get("to_account"))
        try:
            amount = parse_amount(args.get("amount"))
        except ValueError as exc:
            return str(exc)
        if amount not in evidence.customer_amounts:
            return "the customer didn't give this amount; ask them how much"
        problem = _own_account_problem(bank, "from_account", source)
        if problem is not None:
            return problem
        if destination == source:
            return "from_account and to_account must be different accounts"
        choices = {a.account_id: a.kind for a in bank.accounts().values()} | dict(bank.payees())
        if destination not in choices:
            return f"to_account {destination} is not one of the customer's accounts or saved payees"
        del choices[source]  # a reply may name it too, and it's not a place to send the money
        if not evidence.customer_chose(destination, choices):
            return f"the customer didn't ask to pay {choices[destination]}; ask them who to pay"
        total = bank.transferred_today() + amount
        return over_limit_message(total, daily_limit) if total > daily_limit else None

    return check


def _own_account_problem(bank: MySQLBank, name: str, account_id: object) -> str | None:
    if not isinstance(account_id, str) or not ACCOUNT_ID.fullmatch(account_id):
        return f"{name} must be ACC- and four digits"
    if account_id not in bank.accounts():
        return f"account {account_id} is not one of the customer's accounts"
    return None
