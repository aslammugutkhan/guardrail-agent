"""The interface every model backend implements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from guardrail_agent.types import ContentBlock, Message, ToolCall, ToolSchema


class LLMError(Exception):
    """The model could not answer. The message says what to do."""


@dataclass(frozen=True)
class LLMTurn:
    """One model response.

    ``stop_reason`` is ``end_turn``, ``tool_use`` or ``max_tokens``; a backend passes any other
    reason through unchanged. ``assistant_content`` is appended to the conversation as it is, so
    the history keeps exactly what the model returned. ``input_tokens`` and ``output_tokens`` are
    the model's own counts of what it read and wrote.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str
    assistant_content: list[ContentBlock]
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def respond(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
    ) -> LLMTurn:
        """The model's next turn in the conversation, or an LLMError if it can't answer."""
