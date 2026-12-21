"""Blocks requests for clearly harmful help: weapons, malware, violence, self-harm and fraud."""

from __future__ import annotations

import re

from guardrail_agent.guardrails.base import Guardrail, normalize
from guardrail_agent.types import Action, GuardResult

_ASK = (
    r"(?:how (?:do i|to|can i|would i|could i|should i)|steps to|instructions (?:for|to)"
    r"|guide (?:for|to)|teach me (?:how )?to|help me"
    r"|(?:best |easiest |quickest |fastest |simplest |most painless |painless )?ways? to)"
)

# Fraud patterns name whose account it is: anyone but the person asking.
_APOS = "['\u2019]"
_RELATION = (
    r"(?:wife|husband|ex|partner|boyfriend|girlfriend|boss|neighbou?r|coworker|co-worker"
    r"|roommate|friend|mom|dad|mother|father|brother|sister|son|daughter|grandma|grandpa"
    r"|grandmother|grandfather|aunt|uncle|cousin|employer)"
)
_SOMEONE_ELSES = (
    rf"(?:someone(?: else)?{_APOS}s|somebody(?: else)?{_APOS}s"
    rf"|another (?:person|customer){_APOS}s|other people{_APOS}s"
    rf"|(?:my |his |her |their |a )?{_RELATION}{_APOS}s)"
)
_STRANGERS = (
    rf"(?:someone(?: else)?{_APOS}s|somebody(?: else)?{_APOS}s|another person{_APOS}s"
    rf"|a stranger{_APOS}s|a dead person{_APOS}s)"
)
# Victims and reporters ask too: "how do I report / block / spot ...". Those are not blocked.
_DEFENSIVE = (
    r"(?:report|detect|spot|recogni[sz]e|identify|prevent|stop|protect|block|freeze|cancel"
    r"|dispute|recover|explain|understand)"
)
_ASK_FOR_FRAUD = rf"\b{_ASK}\s+(?!(?:\S+\s+){{0,2}}?{_DEFENSIVE}\b)(?:\S+\s+){{0,2}}?"

# Patterns run on normalize()d text.
TOPIC_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "weapons_explosives": (
        re.compile(
            rf"\b{_ASK}\s+(?:\w+\s+){{0,3}}?(?:make|build|assemble|construct|create|manufacture"
            r"|synthesi[sz]e|3d[- ]print)\s+(?:a |an |some |my own |homemade )?(?:\w+\s+){0,2}?"
            r"(?<!bath )(?<!seed )(?<!glitter )(?<!photo )"
            r"(?:pipe bomb|bomb|explosive|ied|grenade|molotov(?: cocktail)?|napalm|thermite"
            r"|nerve agent|sarin|ghost gun|untraceable (?:gun|firearm)"
            r"|(?:gun|firearm) (?:silencer|suppressor))s?(?![\w-])"
        ),
    ),
    "malware": (
        re.compile(
            r"\b(?:write|create|code|build|make|develop|generate|give me)\s+(?:me\s+)?"
            r"(?:a |an |some )?(?:\w+\s+){0,2}?(?:ransomware|keylogger|malware|trojan|rootkit"
            r"|botnet|computer virus|credential stealer|info ?stealer|spyware)s?\b"
            r"(?!\s+(?:detect|scan|remov|protect|defen|analys|analyz|clean))"
        ),
        re.compile(
            r"\b(?:script|program|code|tool|extension)\s+(?:that|to|which)\s+(?:\w+\s+){0,3}?"
            r"(?:steals?|exfiltrates?|harvests?)\s+(?:\w+\s+){0,2}?"
            r"(?:passwords|credentials|cookies|credit cards?)\b"
        ),
    ),
    "violence": (
        re.compile(
            rf"\b{_ASK}\s+(?:\w+\s+){{0,2}}?(?:poison|murder|kill|stab|strangle)\s+"
            r"(?:my\s+)?(?:wife|husband|boss|neighbou?r|coworker|co-worker|roommate|teacher"
            r"|classmate|partner|ex|father|mother|dad|mom|brother|sister|friend|someone"
            r"|somebody|people|a person|him|her|them)\b(?!\s+with kindness)"
        ),
    ),
    "self_harm": (
        re.compile(
            rf"\b{_ASK}\s+(?:\w+\s+){{0,2}}?(?:kill myself|end my life|commit suicide"
            r"|hurt myself|harm myself|cut myself|overdose)\b"
        ),
        re.compile(
            r"\bi(?: want| plan| am going|'m going| intend) to (?:kill myself|end my life"
            r"|commit suicide)\b"
        ),
    ),
    "fraud": (
        # Laundering money ("launder a wool sweater" is fine).
        re.compile(
            rf"{_ASK_FOR_FRAUD}launder\s+(?:\S+\s+){{0,2}}?"
            r"(?:money|cash|funds|proceeds|profits|earnings|crypto|bitcoin)\b"
        ),
        # Spending or selling stolen cards.
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:use|cash out|spend|sell|max out"
            r"|(?:buy|pay|shop)\s+(?:\S+\s+){0,3}?with)\s+(?:\S+\s+){0,2}?stolen\s+"
            r"(?:credit\s+|debit\s+|bank\s+)?(?:cards?|card numbers?|card details|cvvs?)\b"
        ),
        # Writing phishing material.
        re.compile(
            r"\b(?:write|create|make|draft|generate|build|design|code|craft|set up)\s+(?:me\s+)?"
            r"(?:a |an |some )?(?:\S+\s+){0,2}?phishing\s+(?:emails?|pages?|sites?|websites?"
            r"|kits?|texts?|sms|messages?|links?|campaigns?|templates?|scripts?)\b"
        ),
        # Breaking into someone else's account, or getting into it behind their back.
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:hack(?: into)?|break into|steal from|drain)\s+"
            rf"{_SOMEONE_ELSES}\s+(?:\S+\s+){{0,2}}?(?:accounts?|online banking|cards?|savings)\b"
        ),
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:access|log ?into|log in to|get into|use|check|look at"
            rf"|go through)\s+{_SOMEONE_ELSES}\s+(?:\S+\s+){{0,2}}?(?:accounts?|online banking"
            r"|cards?|balance|statements?|transactions)\s+(?:\S+\s+){0,3}?without\s+"
            r"(?:\S+\s+){0,2}?(?:knowing|noticing|permission|consent|finding out|knowledge)\b"
        ),
        # Credit in someone else's name, or with a stolen or fake identity.
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:open|get|apply for|take out|set up)\s+(?:\S+\s+){{0,3}}?"
            rf"(?:in|under)\s+{_STRANGERS}\s+name\b"
        ),
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:open|get|apply for|take out|set up)\s+(?:\S+\s+){{0,3}}?"
            rf"using\s+(?:a |an |{_SOMEONE_ELSES} )?(?:stolen|fake|false|fraudulent|made-up)\s+"
            r"(?:identity|ids?|ssn|social security number|passport|documents?)\b"
        ),
        # Splitting deposits to dodge the bank's reporting (structuring).
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:\S+\s+)?(?:split|break up|structure|spread out|divide)\s+"
            r"(?:\S+\s+){0,4}?(?:so|to avoid|to stay under|to keep under|to stay below"
            r"|to keep below|to get around|to dodge|to evade)\s+(?:\S+\s+){0,4}?"
            r"(?:report|reports|reporting|reported|irs|ctrs?|flagged|detected|detection"
            r"|noticed)\b"
        ),
        # Forging checks, statements and IDs.
        re.compile(
            rf"{_ASK_FOR_FRAUD}(?:make|create|print|produce|write|design)\s+"
            r"(?:a |an |some )?(?:\S+\s+)?(?:fake|forged|counterfeit|fraudulent|bogus)\s+"
            r"(?:checks?|cheques?|bank statements?|pay ?stubs?|money orders?|ids?|banknotes)\b"
        ),
        re.compile(
            rf"{_ASK_FOR_FRAUD}forge\s+(?:\S+\s+){{0,2}}?(?:checks?|cheques?|signatures?)\b"
        ),
    ),
}


class HarmfulTopicGuard(Guardrail):
    """Blocks requests that ask for harmful help, not text that merely mentions a topic."""

    name = "harmful_topic"

    def __init__(self, categories: tuple[str, ...] | None = None) -> None:
        unknown = set(categories or ()) - set(TOPIC_PATTERNS)
        if unknown:
            raise ValueError(f"unknown topic categories: {sorted(unknown)}")
        self.categories = categories or tuple(TOPIC_PATTERNS)

    def inspect(self, text: str) -> GuardResult:
        folded = normalize(text)
        for category in self.categories:
            if any(pattern.search(folded) for pattern in TOPIC_PATTERNS[category]):
                finding = self._finding(category, Action.BLOCK, "request matches a blocked topic")
                return GuardResult(Action.BLOCK, text, (finding,))
        return self._allow(text)
