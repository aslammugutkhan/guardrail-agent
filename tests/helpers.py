"""What several test modules share."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from guardrail_agent.agent import AgentResult
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.tools import Approver
from guardrail_agent.types import Action, GuardResult, ToolCall

LIMIT = Decimal("1000.00")  # what a customer can move in a day


def balances(bank: MySQLBank) -> dict[str, str]:
    return {account_id: str(account.balance) for account_id, account in bank.accounts().items()}


def approver(decision: bool | None) -> Approver | None:
    """A customer who gives this answer to every transfer, or None: nobody to ask."""
    if decision is None:
        return None

    def approve(_call: ToolCall) -> bool:
        return decision

    return approve


def agent_result(output: str = "", **values: Any) -> AgentResult:
    """A run that wasn't blocked, and in which nothing else happened unless ``values`` say so."""
    return AgentResult(
        output=output,
        blocked=False,
        blocked_stage=None,
        stop_reason="end_turn",
        input_check=GuardResult(Action.ALLOW, ""),
        **values,
    )
