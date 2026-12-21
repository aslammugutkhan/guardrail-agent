"""Credential detection: API keys, cloud keys, tokens, private keys and password assignments."""

from __future__ import annotations

import re
from collections import Counter

from guardrail_agent.guardrails.base import Guardrail, apply_redactions
from guardrail_agent.types import Action, GuardResult

CATEGORY = "secret"
LABEL = "REDACTED_SECRET"

# (name, pattern). When a pattern has a capture group only that group is redacted, so
# "password: hunter22" becomes "password: [REDACTED_SECRET]".
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("generic_sk_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}")),
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
            r"(?:.*?-----END (?:[A-Z]+ )*PRIVATE KEY-----)?",
            re.DOTALL,
        ),
    ),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token"
            r"|client[_-]?secret)\b\s*[:=]\s*['\"]?([^\s'\"]{6,})"
        ),
    ),
)


def find_secrets(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, pattern_name)`` spans for every credential found in ``text``."""
    spans = []
    for name, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            group = 1 if pattern.groups else 0
            spans.append((match.start(group), match.end(group), name))
    return spans


class SecretGuard(Guardrail):
    """Redacts (default) or blocks text that contains credentials."""

    name = "secrets"

    def __init__(self, action: Action = Action.REDACT) -> None:
        if action is Action.ALLOW:
            raise ValueError("SecretGuard action must be REDACT or BLOCK")
        self.action = action

    def inspect(self, text: str) -> GuardResult:
        spans = find_secrets(text)
        if not spans:
            return self._allow(text)
        counts = Counter(name for _, _, name in spans)
        detail = ", ".join(f"{count} {name}" for name, count in sorted(counts.items()))
        finding = self._finding(CATEGORY, self.action, detail)
        if self.action is Action.BLOCK:
            return GuardResult(Action.BLOCK, text, (finding,))
        redacted = apply_redactions(text, [(start, end, LABEL) for start, end, _ in spans])
        return GuardResult(Action.REDACT, redacted, (finding,))
