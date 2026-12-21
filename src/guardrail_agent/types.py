"""Core value types: guardrail verdicts, tool calls, and the conversation format."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, TypedDict


class Action(str, Enum):
    """What a guardrail decided to do with a piece of text, from least to most severe."""

    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"

    @property
    def severity(self) -> int:
        return _SEVERITY[self]


_SEVERITY = {Action.ALLOW: 0, Action.REDACT: 1, Action.BLOCK: 2}


def most_severe(actions: Iterable[Action]) -> Action:
    """Return the most severe action, or ALLOW for an empty iterable."""
    return max(actions, key=lambda action: action.severity, default=Action.ALLOW)


@dataclass(frozen=True)
class Finding:
    """One reason a guardrail acted. ``detail`` never contains the sensitive value itself."""

    guard: str
    category: str
    action: Action
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "guard": self.guard,
            "category": self.category,
            "action": self.action.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ToolCall:
    """A tool call the model asked for."""

    id: str
    name: str
    input: dict[str, Any]


UNAVAILABLE = "this service is unavailable right now, try again later"


class ToolError(Exception):
    """A tool failed in an expected way; the message is safe to show the model."""


class OutcomeUnknownError(ToolError):
    """A tool failed in a way that leaves open whether it did its work."""


@dataclass(frozen=True)
class Document:
    """A retrieved document. ``id`` is what a reply cites, such as HELP-03."""

    id: str
    title: str
    text: str


# The conversation format. The agent keeps its history in this shape whichever model it talks
# to, and each model backend converts it to its own wire format.


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ToolUseBlock(TypedDict):
    """A tool call in an assistant message."""

    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any]


class _ToolResultFields(TypedDict):
    type: Literal["tool_result"]
    tool_use_id: str
    content: str


class ToolResultBlock(_ToolResultFields, total=False):
    """The answer to one tool call, sent back in a user message."""

    is_error: bool


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str | Sequence[ContentBlock]


class _ToolSchemaFields(TypedDict):
    name: str
    input_schema: dict[str, Any]


class ToolSchema(_ToolSchemaFields, total=False):
    """A tool definition as the model sees it: its name, what it does, and a JSON Schema."""

    description: str


@dataclass(frozen=True)
class GuardResult:
    """Outcome of running one guardrail (or a pipeline of them) over a piece of text.

    ``text`` is the text to pass on: unchanged for ALLOW, with spans replaced for REDACT.
    When the action is BLOCK the text must not be used.
    """

    action: Action
    text: str
    findings: tuple[Finding, ...] = ()

    @property
    def blocked(self) -> bool:
        return self.action is Action.BLOCK

    @property
    def categories(self) -> list[str]:
        return sorted({finding.category for finding in self.findings})

    @property
    def blocking_categories(self) -> list[str]:
        return sorted({f.category for f in self.findings if f.action is Action.BLOCK})

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "categories": self.categories,
            "findings": [finding.to_dict() for finding in self.findings],
        }
