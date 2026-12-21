"""Reply validation: what a reply states must come from something the agent has seen.

A language model can state a balance that no tool returned, or cite an article that doesn't
exist, and sound just as sure. This check compares a reply with the conversation's evidence:
what the customer wrote, what the tools returned, and the help articles that were retrieved.

It knows that an amount or an ID appeared in the evidence, not that the reply uses it for the
right thing: a savings balance given for the checking account passes.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from guardrail_agent.help_center import terms
from guardrail_agent.types import Action, Document, Finding, GuardResult

AMOUNT_CATEGORY = "unsupported_amount"
ID_CATEGORY = "unsupported_id"
CITATION_CATEGORY = "unsupported_citation"
UNSUPPORTED_CATEGORIES = frozenset({AMOUNT_CATEGORY, ID_CATEGORY, CITATION_CATEGORY})

# An article supports a reply when it contains more than this share of the reply's words.
MIN_SUPPORT = 0.5

_HALF_A_CENT = Decimal("0.005")

# 1,000.00 or 1000 or 12.5
_NUMBER = r"(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)(?:\.\d+)?"
_SCALES = {"k": 1000, "hundred": 100, "thousand": 1000, "grand": 1000}
# The same, or 2k or 5 hundred
_AMOUNT = rf"{_NUMBER}(?:\s?(?:{'|'.join(_SCALES)})\b)?"
# Not the digits of an ID such as ACC-1001, and not the tail of a longer number.
_NUMBER_START = r"(?<![A-Za-z]-)(?<![\w.,])"
_DATE = re.compile(r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})\b")
_ANY_NUMBER = re.compile(rf"{_NUMBER_START}({_AMOUNT})", re.IGNORECASE)
_PERCENTAGE = re.compile(rf"{_NUMBER_START}({_NUMBER})\s?(?:%|per\s?cent\b)", re.IGNORECASE)
# What counts as a claim: money (a currency sign or name, or two decimals) and percentages.
_CODES = "USD|INR|EUR|GBP"
_CLAIM = re.compile(
    rf"[$\u20ac\u00a3\u20b9]\s?({_AMOUNT})"
    rf"|\b(?:{_CODES}|Rs\.?)\s?({_AMOUNT})"
    rf"|{_NUMBER_START}({_AMOUNT})\s?"
    rf"(?:%|(?:{_CODES}|dollars?|rupees?|euros?|pounds?|per\s?cent)\b)"
    rf"|{_NUMBER_START}((?:\d{{1,3}}(?:,\d{{2,3}})*,\d{{3}}|\d+)\.\d{{2}})(?![\d.])",
    re.IGNORECASE,
)
_ID = re.compile(r"\b(?:ACC|PAY|TRF)-\d+\b", re.IGNORECASE)
_CITATION = re.compile(r"\bHELP-\d+\b", re.IGNORECASE)

_WORD = re.compile(r"[a-z]+")
# Words of a payee's name that don't tell who it is: "my insurance company" is not a request to
# pay the electric company.
_GENERIC = frozenset(_WORD.findall("the and for account bank company group service services"))
_ONES = {
    word: value
    for value, word in enumerate(
        _WORD.findall(
            "zero one two three four five six seven eight nine ten eleven twelve thirteen "
            "fourteen fifteen sixteen seventeen eighteen nineteen"
        )
    )
}
_TENS = {
    word: value * 10
    for value, word in enumerate(
        _WORD.findall("twenty thirty forty fifty sixty seventy eighty ninety"), start=2
    )
}
_PARTS = {
    **dict.fromkeys(("half", "halves"), 2),
    **dict.fromkeys(("third", "thirds"), 3),
    **dict.fromkeys(("quarter", "quarters"), 4),
    **dict.fromkeys(("fifth", "fifths"), 5),
    **dict.fromkeys(("tenth", "tenths"), 10),
}
# A share that isn't a percentage: half, a third, two thirds, 3/4.
_SHARE = re.compile(
    rf"\b(?:({'|'.join(_ONES)})[\s-]+)?({'|'.join(_PARTS)})\b"
    r"|(?<![\d/.,])(\d{1,2})/(\d{1,2})(?!/|[.,]?\d)",
    re.IGNORECASE,
)


def _value(amount: str) -> Decimal:
    """1,000.00 is 1000.00, 2k is 2000 and 5 hundred is 500."""
    scale = "".join(filter(str.isalpha, amount)).lower()
    return Decimal(re.sub(r"[^\d.]", "", amount)) * _SCALES.get(scale, 1)


def _numbers(text: str) -> set[Decimal]:
    """Every number written in digits, leaving out dates and the digits of IDs."""
    return {_value(amount) for amount in _ANY_NUMBER.findall(_DATE.sub(" ", text))}


def _spelled_numbers(text: str) -> tuple[set[Decimal], set[Decimal]]:
    """Numbers written in words ("fifty", "two hundred and fifty", "a thousand"), and apart from
    them the ones that are percentages ("ten percent")."""
    amounts: set[Decimal] = set()
    percentages: set[Decimal] = set()
    thousands = rest = 0
    counting = False
    for word in [*_WORD.findall(text.lower().replace("per cent", "percent")), ""]:
        if word in _ONES or word in _TENS:
            rest += _ONES.get(word, 0) + _TENS.get(word, 0)
            counting = True
        elif word == "hundred":
            rest = max(rest, 1) * 100
            counting = True
        elif word in ("thousand", "grand"):
            thousands += max(rest, 1) * 1000
            rest = 0
            counting = True
        elif not (word == "and" and counting):
            if counting:
                (percentages if word == "percent" else amounts).add(Decimal(thousands + rest))
            thousands = rest = 0
            counting = False
    return amounts, percentages


def _read_numbers(text: str) -> tuple[set[Decimal], set[Decimal]]:
    """The amounts in a text, and every number it gives to calculate with.

    A share, such as 15%, "half" or 3/4, is not an amount. It counts the way a calculation uses
    it: 15% is 0.15, 15% off is 0.85 and 15% more is 1.15.
    """
    percentages = {_value(number) for number in _PERCENTAGE.findall(text)}
    rest = _PERCENTAGE.sub(" ", text)
    shares = set()
    for count, part, top, bottom in _SHARE.findall(rest):
        if part:
            shares.add(Decimal(_ONES.get(count.lower(), 1)) / _PARTS[part.lower()])
        elif int(bottom) > 0:
            shares.add(Decimal(top) / int(bottom))
    rest = _SHARE.sub(" ", rest)
    amounts, spelled_percentages = _spelled_numbers(_ANY_NUMBER.sub(" ", rest))
    amounts |= _numbers(rest)
    percentages |= spelled_percentages
    shares |= {number / 100 for number in percentages}
    used = {number for share in shares for number in (share, 1 - share, 1 + share)}
    return amounts, _numbers(text) | amounts | percentages | used


def _ids(text: str) -> set[str]:
    """The account, payee and transfer IDs in a text."""
    return {match.upper() for match in _ID.findall(text)}


def _mentions(text: str, key: str, name: str) -> bool:
    """Whether a text names an account or payee, by its ID or by a telling word of its name.
    Longer words may differ in their ending: "electricity" names the Electric company."""
    if key in _ids(text):
        return True
    words = _WORD.findall(text.lower())
    telling = [word for word in _WORD.findall(name.lower()) if word not in _GENERIC]
    return any(
        a == b or (min(len(a), len(b)) >= 6 and (a.startswith(b) or b.startswith(a)))
        for a in telling
        for b in words
    )


def claims(reply: str) -> Iterator[tuple[str, Decimal]]:
    """The amounts and percentages a reply states: the text as written, and its value."""
    for match in _CLAIM.finditer(_DATE.sub(" ", reply)):
        written = match.group(0).strip()
        number = next(group for group in match.groups() if group is not None)
        value = _value(number)
        if value == 100 and written.endswith(("%", "cent")):
            continue  # "you're 100% right" states no figure
        yield written, value


@dataclass
class Evidence:
    """What the agent has seen in a conversation: what its replies may state, and what the
    customer has asked for."""

    customer_messages: list[str] = field(default_factory=list)
    customer_amounts: set[Decimal] = field(default_factory=set)
    last_reply: str = ""
    numbers: set[Decimal] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    articles: dict[str, Document] = field(default_factory=dict)

    def add_customer_message(self, text: str) -> None:
        self.customer_messages.append(text)
        amounts, numbers = _read_numbers(text)
        self.customer_amounts |= amounts
        self.numbers |= numbers
        self.ids |= _ids(text)

    def add_tool_result(self, text: str) -> None:
        self.numbers |= _numbers(text)
        self.ids |= _ids(text)

    def add_refusal(self, text: str, arguments: Mapping[str, object]) -> None:
        """Why a tool call was refused or failed. What this only repeats from the call's
        arguments doesn't count as seen: the model may have made it up."""
        call = " ".join(map(str, (*arguments, *arguments.values())))
        self.numbers |= _numbers(text) - _numbers(call)
        self.ids |= _ids(text) - _ids(call)

    def add_article(self, article: Document) -> None:
        self.articles[article.id] = article
        self.numbers |= _read_numbers(article.text)[1]

    def shows(self, amount: Decimal) -> bool:
        """Whether the agent has seen an amount, to the cent: the calculator's 33.3333 is
        $33.33 in a reply."""
        return any(abs(number - amount) <= _HALF_A_CENT for number in self.numbers)

    def customer_chose(self, key: str, choices: Mapping[str, str]) -> bool:
        """Whether the customer named this one of ``choices`` (ID -> name), or is answering a
        reply that named it and no other, such as "Do you want to pay your landlord?"."""
        if any(_mentions(text, key, choices[key]) for text in self.customer_messages):
            return True
        return [k for k, name in choices.items() if _mentions(self.last_reply, k, name)] == [key]


def supports(article: Document, reply: str) -> bool:
    """Whether an article is a source for a reply: it contains most of the reply's words."""
    said = terms(reply)
    shared = said & terms(f"{article.title} {article.text}")
    return len(shared) > MIN_SUPPORT * len(said)


class GroundingGuard:
    """Blocks a reply that states an amount or names an account, payee or transfer that the
    evidence doesn't contain, or cites an article that was never retrieved or doesn't support
    the reply.

    Unlike the other guardrails it needs more than the text, so ``inspect`` also takes the
    conversation's evidence.
    """

    name = "grounding"

    def inspect(self, reply: str, evidence: Evidence) -> GuardResult:
        findings = []
        amounts = dict.fromkeys(text for text, value in claims(reply) if not evidence.shows(value))
        if amounts:
            detail = f"states {', '.join(amounts)}, not found in any tool result or message"
            findings.append(self._finding(AMOUNT_CATEGORY, detail))
        unknown_ids = sorted(_ids(reply) - evidence.ids)
        if unknown_ids:
            detail = f"names {', '.join(unknown_ids)}, not found in any tool result or message"
            findings.append(self._finding(ID_CATEGORY, detail))
        for cited in dict.fromkeys(match.upper() for match in _CITATION.findall(reply)):
            article = evidence.articles.get(cited)
            if article is None:
                detail = f"cites {cited}, which was not retrieved"
            elif not supports(article, reply):
                detail = f"cites {cited}, which doesn't say this"
            else:
                continue
            findings.append(self._finding(CITATION_CATEGORY, detail))
        action = Action.BLOCK if findings else Action.ALLOW
        return GuardResult(action, reply, tuple(findings))

    def _finding(self, category: str, detail: str) -> Finding:
        return Finding(guard=self.name, category=category, action=Action.BLOCK, detail=detail)
