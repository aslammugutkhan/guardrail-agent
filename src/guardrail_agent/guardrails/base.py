"""Guardrail interface, the pipeline that chains guardrails, and shared text helpers."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

from guardrail_agent.types import Action, Finding, GuardResult

# Characters attackers insert to split trigger words ("ig\u200bnore") without changing the look.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Fold text for pattern matching: NFKC, drop invisible characters, collapse spaces, lowercase.

    Only detectors that block use this. Redactors match the original text so that their
    character offsets stay valid.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    return _WHITESPACE.sub(" ", folded).strip().lower()


def apply_redactions(text: str, spans: Iterable[tuple[int, int, str]]) -> str:
    """Replace each ``(start, end, label)`` span with ``[label]``; overlapping spans are merged."""
    pieces: list[str] = []
    cursor = 0
    for start, end, label in sorted(spans, key=lambda span: (span[0], -span[1])):
        if start < cursor:
            # Overlaps the previous redaction: widen it instead of leaking the tail.
            cursor = max(cursor, end)
            continue
        pieces.append(text[cursor:start])
        pieces.append(f"[{label}]")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


class Guardrail(ABC):
    """A single check over a piece of text."""

    name: str = "guardrail"

    @abstractmethod
    def inspect(self, text: str) -> GuardResult:
        """Return ALLOW, REDACT (with the redacted text) or BLOCK."""

    def _allow(self, text: str) -> GuardResult:
        return GuardResult(Action.ALLOW, text)

    def _finding(self, category: str, action: Action, detail: str) -> Finding:
        return Finding(guard=self.name, category=category, action=action, detail=detail)


class GuardrailPipeline:
    """Runs guardrails in order. Redactions feed the next guardrail; the first block stops it."""

    def __init__(self, guards: Sequence[Guardrail], name: str = "pipeline") -> None:
        self.guards = tuple(guards)
        self.name = name

    def run(self, text: str) -> GuardResult:
        current = text
        action = Action.ALLOW
        findings: list[Finding] = []
        for guard in self.guards:
            result = guard.inspect(current)
            findings.extend(result.findings)
            if result.action is Action.BLOCK:
                return GuardResult(Action.BLOCK, current, tuple(findings))
            if result.action is Action.REDACT:
                action = Action.REDACT
                current = result.text
        return GuardResult(action, current, tuple(findings))
