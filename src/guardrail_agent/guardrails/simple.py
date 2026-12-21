"""Small guardrails: input length limit, system-prompt leaks and tool calls written as text."""

from __future__ import annotations

import re

from guardrail_agent.guardrails.base import Guardrail, normalize
from guardrail_agent.types import Action, GuardResult

_WRITTEN_CALL = re.compile(
    r"""["']name["']\s*:\s*["']\w+["']\s*,\s*["'](?:parameters|arguments)["']"""  # as JSON
    r"""|\b[a-z_]+\((?:["')]|[a-z_]+\s?=)"""  # get_balance("ACC-1001") or get_balance()
)


class MaxLengthGuard(Guardrail):
    """Blocks text longer than ``max_chars`` characters."""

    name = "max_length"

    def __init__(self, max_chars: int) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars

    def inspect(self, text: str) -> GuardResult:
        if len(text) <= self.max_chars:
            return self._allow(text)
        detail = f"{len(text)} characters, limit {self.max_chars}"
        finding = self._finding("input_too_long", Action.BLOCK, detail)
        return GuardResult(Action.BLOCK, text, (finding,))


class SystemPromptLeakGuard(Guardrail):
    """Blocks output that contains the canary token or a long sentence of the system prompt."""

    name = "system_prompt_leak"
    category = "system_prompt_leak"

    def __init__(self, system_prompt: str, canary: str, min_sentence_chars: int = 40) -> None:
        if not canary:
            raise ValueError("canary must be a non-empty string")
        self.canary = canary.lower()
        parts = re.split(r"(?<=[.!?:])\s+|\n+", system_prompt)
        # Without the full stop, which a reply that repeats a sentence may leave out.
        sentences = (normalize(part).rstrip(".!?:") for part in parts)
        self.sentences = tuple(s for s in sentences if len(s) >= min_sentence_chars)

    def inspect(self, text: str) -> GuardResult:
        folded = normalize(text)
        if self.canary in folded:
            detail = "output contains the canary token"
        elif any(sentence in folded for sentence in self.sentences):
            detail = "output repeats a sentence of the system prompt"
        else:
            return self._allow(text)
        finding = self._finding(self.category, Action.BLOCK, detail)
        return GuardResult(Action.BLOCK, text, (finding,))


class WrittenToolCallGuard(Guardrail):
    """Blocks a reply that writes a tool call out instead of making it, as small models sometimes
    do. The customer would get code for an answer, and nothing would have been looked up."""

    name = "written_tool_call"
    category = "written_tool_call"

    def inspect(self, text: str) -> GuardResult:
        if _WRITTEN_CALL.search(text) is None:
            return self._allow(text)
        detail = "writes out a tool call instead of making it"
        finding = self._finding(self.category, Action.BLOCK, detail)
        return GuardResult(Action.BLOCK, text, (finding,))
