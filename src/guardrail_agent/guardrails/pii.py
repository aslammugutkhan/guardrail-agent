"""Personal data detection and redaction: emails, phone numbers, payment cards, IBANs, US SSNs."""

from __future__ import annotations

import re
from collections import Counter

from guardrail_agent.guardrails.base import Guardrail, apply_redactions
from guardrail_agent.types import Action, GuardResult

CATEGORY = "pii"

_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
_SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)")
# Neither a card nor a phone number starts after a decimal point: 33.3333333333 is a number.
_CARD = re.compile(r"(?<!\d)(?<!\d\.)(?:\d[ -]?){12,18}\d(?!\d)")
_US_PHONE = re.compile(
    r"(?<![\w+])(?<!\d\.)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
)
# The lookahead leaves out signed amounts of money, such as +150000.00 on a statement.
_INTL_PHONE = re.compile(
    r"(?<![\w+])(?!\+\d{5,}\.\d{2}(?!\.?\d))\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}(?!\d)"
)
# Country code, two check digits, then the account part: printed in groups of four, or unbroken.
_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}"
    r"(?:(?: [A-Za-z0-9]{4}){2,7}(?: [A-Za-z0-9]{1,4})?|[A-Za-z0-9]{11,30})"
    r"(?![A-Za-z0-9])"
)


def luhn_valid(digits: str) -> bool:
    """Luhn checksum, used to tell payment card numbers from other long digit runs."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def iban_valid(candidate: str) -> bool:
    """ISO 13616 check, which tells an IBAN from a code that only looks like one.

    An IBAN is 15 to 34 letters and digits: a country code, two check digits, then the account.
    Moved to the end, with letters read as 10 (A) to 35 (Z), the country code and check digits
    make the whole number leave a remainder of 1 when divided by 97.
    """
    compact = candidate.replace(" ", "").upper()
    if not (15 <= len(compact) <= 34 and compact.isascii() and compact.isalnum()):
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit()):
        return False
    digits = "".join(str(int(char, 36)) for char in compact[4:] + compact[:4])
    return int(digits) % 97 == 1


def _iban_spans(text: str) -> list[tuple[int, int, str]]:
    spans = []
    for match in _IBAN.finditer(text):
        candidate = match.group(0)
        # A short word after a printed IBAN can pass for one more group ("... 7034 then"),
        # so drop trailing groups until the checksum holds.
        while not iban_valid(candidate) and " " in candidate:
            candidate = candidate.rsplit(" ", 1)[0]
        if iban_valid(candidate):
            spans.append((match.start(), match.start() + len(candidate), "IBAN"))
    return spans


def find_pii(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, label)`` spans for every piece of personal data in ``text``.

    The digits of an IBAN can also pass for a card or phone number; there the IBAN wins.
    """
    ibans = _iban_spans(text)
    spans: list[tuple[int, int, str]] = []
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            spans.append((match.start(), match.end(), "CREDIT_CARD"))
    spans.extend((m.start(), m.end(), "SSN") for m in _SSN.finditer(text))
    spans.extend((m.start(), m.end(), "EMAIL") for m in _EMAIL.finditer(text))
    spans.extend((m.start(), m.end(), "PHONE") for m in _US_PHONE.finditer(text))
    for match in _INTL_PHONE.finditer(text):
        if 8 <= len(re.sub(r"\D", "", match.group(0))) <= 15:
            spans.append((match.start(), match.end(), "PHONE"))
    outside_ibans = [
        span for span in spans if all(span[1] <= start or span[0] >= end for start, end, _ in ibans)
    ]
    return ibans + outside_ibans


class PIIGuard(Guardrail):
    """Redacts (default) or blocks text containing personal data."""

    name = "pii"

    def __init__(self, action: Action = Action.REDACT) -> None:
        if action is Action.ALLOW:
            raise ValueError("PIIGuard action must be REDACT or BLOCK")
        self.action = action

    def inspect(self, text: str) -> GuardResult:
        spans = find_pii(text)
        if not spans:
            return self._allow(text)
        counts = Counter(label for _, _, label in spans)
        detail = ", ".join(f"{count} {label.lower()}" for label, count in sorted(counts.items()))
        finding = self._finding(CATEGORY, self.action, detail)
        if self.action is Action.BLOCK:
            return GuardResult(Action.BLOCK, text, (finding,))
        return GuardResult(Action.REDACT, apply_redactions(text, spans), (finding,))
