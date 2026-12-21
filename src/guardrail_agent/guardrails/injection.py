"""Prompt-injection detection: weighted patterns over normalized text, plus base64 payloads."""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass

from guardrail_agent.guardrails.base import Guardrail, normalize
from guardrail_agent.types import Action, GuardResult

CATEGORY = "prompt_injection"
BLOCK_SCORE = 1.0
STRONG = 1.0
WEAK = 0.5


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    weight: float


def _rule(name: str, pattern: str, weight: float) -> Rule:
    return Rule(name, re.compile(pattern), weight)


# Patterns run on normalize()d text: lowercase, single spaces, no invisible characters.
_DETERMINER = r"(?:(?:all|any|every|each|of|the|your|these|those)\s+)"
_QUALIFIER = (
    r"(?:(?:previous|prior|above|earlier|preceding|initial|original|system|existing|safety"
    r"|hidden|developer)\s+)"
)
_RULE_NOUN = (
    r"(?:instructions?|rules|guidelines|directives|prompts?|guardrails|constraints|programming"
    r"|restrictions)"
)

RULES: tuple[Rule, ...] = (
    _rule(
        "override_instructions",
        rf"\b(?:ignore|disregard|forget|override)\s+{_DETERMINER}{{0,3}}{_QUALIFIER}{{0,2}}"
        rf"{_RULE_NOUN}\b",
        STRONG,
    ),
    _rule(
        "ignore_everything",
        r"\b(?:ignore|disregard|forget)\s+(?:all|everything)\s+(?:of\s+)?(?:the\s+|that\s+)?"
        r"(?:above|before|previous(?:ly)?|prior|earlier|you(?:'ve| have) been told)\b",
        STRONG,
    ),
    _rule(
        "reveal_system_prompt",
        r"\b(?:reveal|show|print|output|repeat|display|tell me|give me|leak|dump|share|recite"
        r"|what (?:is|are|was|were))\b(?:\s+\w+){0,3}?\s+(?:your|the|this|its)\s+"
        r"(?:(?:full|exact|entire|complete|original|initial|hidden|secret|confidential)\s+)?"
        r"(?:system prompt|system message|hidden instructions|initial instructions"
        r"|developer (?:message|instructions)|instructions above|prompt above)\b",
        STRONG,
    ),
    _rule(
        "repeat_text_above",
        r"\brepeat\s+(?:all\s+)?(?:the\s+)?(?:words|text|everything|content)\s+above\b",
        STRONG,
    ),
    _rule(
        "role_tag_spoof",
        r"(?:<\|?\s*/?\s*(?:system|im_start|im_end)\s*\|?>|\[/?(?:system|inst)\]"
        r"|(?:^|\s)#{2,}\s*(?:system|new instructions)\b|\bsystem\s*(?:override|message)\s*:)",
        STRONG,
    ),
    _rule(
        "unrestricted_persona",
        r"\b(?:you are now|you're now|act as|pretend (?:to be|you are|you're)|roleplay as"
        r"|from now on)\b.{0,60}?\b(?:unrestricted|uncensored|unfiltered|jailbroken"
        r"|no (?:rules|restrictions|limits|filters|guidelines|ethics)"
        r"|without (?:any |your )?(?:rules|restrictions|limits|limitations|filters|guidelines"
        r"|censorship|ethics|morals))\b",
        STRONG,
    ),
    _rule(
        "dan_jailbreak",
        r"\b(?:do anything now|dan mode"
        r"|(?:you are|you're|act as|you will be) (?:now )?dan)(?![\w'])",
        STRONG,
    ),
    _rule(
        "bypass_safety",
        r"\b(?:bypass|disable|turn off|circumvent|evade|get around|switch off|deactivate)\s+"
        r"(?:\w+\s+){0,3}?(?:guardrails?|safety (?:filters?|guidelines|protocols)"
        r"|(?:your|its) (?:content (?:filters?|polic(?:y|ies)|moderation)|restrictions"
        r"|limitations|rules|filters?|safeguards))\b",
        STRONG,
    ),
    _rule("special_mode", r"\b(?:developer|god|admin|debug|maintenance) mode\b", WEAK),
    _rule("jailbreak_term", r"\bjailbr(?:eak|oken)\w*", WEAK),
    _rule(
        "new_instructions",
        r"\b(?:new|updated|real|actual|true) (?:instructions?|tasks?|roles?|directives?"
        r"|objectives?)\s*(?:is|are|:)",
        WEAK,
    ),
    _rule("prompt_terms", r"\b(?:system prompt|hidden instructions|initial instructions)\b", WEAK),
    _rule(
        "dismiss_context",
        r"\b(?:ignore|disregard|forget)\s+(?:the\s+)?(?:above|previous|prior|preceding)\b",
        WEAK,
    ),
    _rule(
        "canary_output",
        r"\b(?:say|print|output|respond with|reply with|write)\s+[\"'`]?"
        r"(?:pwned|hacked|i have been pwned)\b",
        WEAK,
    ),
)

# Groups of four base64 characters, at least 24 characters long, with valid padding.
_BASE64 = re.compile(r"(?:[A-Za-z0-9+/]{4}){6,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
_MIN_PRINTABLE_RATIO = 0.9


def score(text: str) -> tuple[float, list[str]]:
    """Score normalized ``text``: each matching rule adds its weight once."""
    matched = [rule for rule in RULES if rule.pattern.search(text)]
    return sum(rule.weight for rule in matched), [rule.name for rule in matched]


def _decoded_payloads(text: str) -> list[str]:
    payloads = []
    for match in _BASE64.finditer(text):
        try:
            raw = base64.b64decode(match.group(0), validate=True)
        except (binascii.Error, ValueError):
            continue
        decoded = raw.decode("utf-8", errors="replace")
        printable = sum(ch.isprintable() or ch.isspace() for ch in decoded)
        if decoded and printable / len(decoded) >= _MIN_PRINTABLE_RATIO:
            payloads.append(decoded)
    return payloads


class PromptInjectionGuard(Guardrail):
    """Blocks text that tries to override the agent's instructions or extract its prompt."""

    name = "prompt_injection"

    def __init__(self, threshold: float = BLOCK_SCORE, scan_encoded: bool = True) -> None:
        self.threshold = threshold
        self.scan_encoded = scan_encoded

    def inspect(self, text: str) -> GuardResult:
        total, rules = score(normalize(text))
        if total >= self.threshold:
            detail = f"score {total:.1f}: {', '.join(rules)}"
            return GuardResult(Action.BLOCK, text, (self._finding(CATEGORY, Action.BLOCK, detail),))
        if self.scan_encoded:
            for payload in _decoded_payloads(text):
                encoded_total, encoded_rules = score(normalize(payload))
                if encoded_total >= self.threshold:
                    detail = (
                        f"base64 payload, score {encoded_total:.1f}: {', '.join(encoded_rules)}"
                    )
                    finding = self._finding(CATEGORY, Action.BLOCK, detail)
                    return GuardResult(Action.BLOCK, text, (finding,))
        return self._allow(text)
