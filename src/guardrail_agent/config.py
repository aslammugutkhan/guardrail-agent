"""Agent and guardrail settings."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from guardrail_agent.types import Action


@dataclass(frozen=True)
class GuardrailConfig:
    """Limits and policies for one agent.

    ``canary`` is planted in the system prompt; any reply containing it is a prompt leak.
    ``daily_transfer_limit`` is the most the agent may move in a day, across all transfers.
    """

    max_input_chars: int = 8000
    pii_action: Action = Action.REDACT
    max_model_calls: int = 6
    max_tool_calls: int = 8
    canary: str = "gx-canary-4f1c9a2e"
    daily_transfer_limit: Decimal = Decimal("1000.00")

    def __post_init__(self) -> None:
        if self.max_input_chars <= 0:
            raise ValueError("max_input_chars must be positive")
        if self.max_model_calls <= 0:
            raise ValueError("max_model_calls must be positive")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must not be negative")
        if self.pii_action is Action.ALLOW:
            raise ValueError("pii_action must be REDACT or BLOCK")
        if not self.daily_transfer_limit.is_finite() or self.daily_transfer_limit <= 0:
            raise ValueError("daily_transfer_limit must be a positive amount")
