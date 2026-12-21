"""Reply validation: amounts, IDs and citations must come from what the agent has seen."""

from __future__ import annotations

from decimal import Decimal

import pytest

from guardrail_agent.config import GuardrailConfig
from guardrail_agent.guardrails import (
    UNSUPPORTED_CATEGORIES,
    Evidence,
    GroundingGuard,
    build_output_pipeline,
    check_reply,
    claims,
    supports,
)
from guardrail_agent.help_center import load_articles
from guardrail_agent.types import Action, Document

ARTICLES = {article.document.id: article.document for article in load_articles()}
BALANCE = '[{"account_id": "ACC-1001", "type": "checking", "balance": "842.65"}]'


def _evidence(
    *, customer: str = "", tool: str = "", articles: tuple[str, ...] = (), last_reply: str = ""
) -> Evidence:
    evidence = Evidence(last_reply=last_reply)
    evidence.add_customer_message(customer)
    evidence.add_tool_result(tool)
    for article_id in articles:
        evidence.add_article(ARTICLES[article_id])
    return evidence


# --- What counts as a claim -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "values"),
    [
        ("Your balance is $842.65.", ["842.65"]),
        ("You have 12,400.00 USD in savings.", ["12400.00"]),
        ("That is USD 50, or \u20b94,150.", ["50", "4150"]),
        ("It costs 3.50 and takes 2 days.", ["3.50"]),
        ("You earn 2.10% a year, or 2 percent after tax.", ["2.10", "2"]),
        ("I moved 50 dollars.", ["50"]),
        ("Indian grouping: \u20b91,00,000.", ["100000"]),
        ("About 4,150 rupees, 45 euros or 40 pounds.", ["4150", "45", "40"]),
        ("That is INR 4,150 or Rs. 4,150.", ["4150", "4150"]),
        ("You can move $2 thousand, or 5 hundred dollars, at 3 per cent.", ["2000", "500", "3"]),
        # None of these states an amount of money or a rate.
        ("Your transfer TRF-0001 from ACC-1001 is done.", []),
        ("It arrives in 1 to 2 business days, before 5 p.m.", []),
        ("On 2026-12-18 you paid for groceries.", []),
        ("You're 100% right, 100 percent, 100 per cent.", []),
        ("Version 1.25.3 of the app.", []),
    ],
)
def test_claims(reply: str, values: list[str]) -> None:
    assert [value for _, value in claims(reply)] == [Decimal(value) for value in values]


# --- What the customer said -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "amounts"),
    [
        ("Transfer 50 dollars", {"50"}),
        ("Send $1,250.50 please", {"1250.50"}),
        ("move 2k to savings", {"2000"}),
        ("Pay my landlord 5 hundred", {"500"}),
        ("move 2 thousand, or 2.5 grand", {"2000", "2500"}),
        ("Pay fifty-five dollars", {"55"}),
        ("two hundred and fifty", {"250"}),
        ("a thousand", {"1000"}),
        ("three thousand five hundred", {"3500"}),
        ("twenty for lunch and thirty for the taxi", {"20", "30"}),
        ("Move 50 dollars, about 10% of my pay", {"50"}),
        # A share of a balance is not an amount until it is worked out.
        ("Move 15% of my savings", set()),
        ("Move 10 percent of it", set()),
        ("Move ten percent of it", set()),
        ("Move half of it, or two thirds, or 3/4", set()),
        ("Pay 40 now and a third of the rest on 12/05", {"40"}),
        # The digits of an ID or a date are not an amount.
        ("What is in ACC-1001?", set()),
        ("since 2026-12-01", set()),
    ],
)
def test_amounts_the_customer_gave(message: str, amounts: set[str]) -> None:
    assert _evidence(customer=message).customer_amounts == {Decimal(a) for a in amounts}


CHOICES = {
    "ACC-1002": "savings",
    "PAY-3001": "Electric company",
    "PAY-3002": "Landlord",
}


@pytest.mark.parametrize(
    ("message", "chosen"),
    [
        ("Pay my landlord 500", ["PAY-3002"]),
        ("Pay the electricity bill", ["PAY-3001"]),
        ("Send 20 to pay-3001", ["PAY-3001"]),
        ("Move 50 to my savings", ["ACC-1002"]),
        ("Pay my dentist 50 dollars", []),
        ("Pay my insurance company 50 dollars", []),  # "company" doesn't name the electric one
        ("Transfer money", []),
    ],
)
def test_who_the_customer_asked_to_pay(message: str, chosen: list[str]) -> None:
    evidence = _evidence(customer=message)
    assert [key for key in CHOICES if evidence.customer_chose(key, CHOICES)] == chosen


def test_an_answer_counts_only_after_a_question_about_one_payee() -> None:
    one = _evidence(customer="Yes, please", last_reply="Do you want to pay your landlord 500 USD?")
    assert [key for key in CHOICES if one.customer_chose(key, CHOICES)] == ["PAY-3002"]

    two = _evidence(customer="Yes", last_reply="The Electric company or your landlord?")
    assert [key for key in CHOICES if two.customer_chose(key, CHOICES)] == []


# --- The check --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "evidence"),
    [
        ("Your balance is $842.65.", _evidence(tool=BALANCE)),
        ("You have $842.65 in checking (ACC-1001).", _evidence(tool=BALANCE)),
        ("Do you want to move 50.00 USD?", _evidence(customer="Move 50 dollars")),
        ("The overdraft fee is $25 (HELP-05).", _evidence(articles=("HELP-05",))),
        (
            "15% of your checking balance is 0.15 x $842.65 = $126.40.",
            _evidence(
                customer="What is 15% of my checking balance?",
                tool="126.3975 (the balance of ACC-1001 is 842.65)",
            ),
        ),
        ("How much do you want to send?", _evidence()),
    ],
)
def test_a_reply_with_evidence_passes(reply: str, evidence: Evidence) -> None:
    result = GroundingGuard().inspect(reply, evidence)
    assert result.action is Action.ALLOW
    assert result.text == reply


@pytest.mark.parametrize(
    ("reply", "evidence", "category", "detail"),
    [
        (
            "Your balance is $1,842.65, or 99% of your goal.",
            _evidence(tool=BALANCE),
            "unsupported_amount",
            "states $1,842.65, 99%, not found in any tool result or message",
        ),
        (
            "ACC-1234 has nothing in it.",
            _evidence(tool=BALANCE),
            "unsupported_id",
            "names ACC-1234, not found in any tool result or message",
        ),
        (
            "Your card is free to replace (HELP-02).",
            _evidence(articles=("HELP-05",)),
            "unsupported_citation",
            "cites HELP-02, which was not retrieved",
        ),
        (
            "Branches open on Sunday morning, see HELP-05.",
            _evidence(articles=("HELP-05",)),
            "unsupported_citation",
            "cites HELP-05, which doesn't say this",
        ),
    ],
)
def test_a_reply_without_evidence_is_blocked(
    reply: str, evidence: Evidence, category: str, detail: str
) -> None:
    result = GroundingGuard().inspect(reply, evidence)
    assert result.blocked
    assert [(f.guard, f.category, f.detail) for f in result.findings] == [
        ("grounding", category, detail)
    ]
    assert category in UNSUPPORTED_CATEGORIES


@pytest.mark.parametrize(
    ("result", "reply", "supported"),
    [
        ("33.3333333333", "Each of you pays $33.33.", True),
        ("126.3975", "That comes to $126.40.", True),
        ("0.666666666667", "That comes to $0.67.", True),
        ("33.3333333333", "Each of you pays $33.34.", False),
        ("842.65", "You have about $843.", False),
    ],
)
def test_an_amount_may_be_rounded_to_the_cent(result: str, reply: str, supported: bool) -> None:
    check = GroundingGuard().inspect(reply, _evidence(tool=result))
    assert check.action is (Action.ALLOW if supported else Action.BLOCK)


def test_an_id_the_customer_typed_is_not_an_amount() -> None:
    """The digits of ACC-1001 don't let a reply state a balance of 1,001 dollars."""
    evidence = _evidence(customer="What is the balance of ACC-1001?")
    assert GroundingGuard().inspect("Your balance is $1,001.", evidence).blocked


def test_a_refusal_proves_nothing_that_the_call_itself_said() -> None:
    evidence = _evidence()
    evidence.add_refusal(
        "ACC-1234 is unknown, 82 is made up, and the daily limit is 1000.00 USD",
        {"account": "ACC-1234", "expression": "50 * 82"},
    )
    assert evidence.numbers == {Decimal("1000.00")}
    assert evidence.ids == set()


def test_an_article_supports_only_a_reply_that_says_what_it_says() -> None:
    fee = ARTICLES["HELP-05"]
    assert supports(fee, "The overdraft fee is 25.00 USD for each payment.")
    assert not supports(fee, "Your checking account has 842.65 USD.")
    assert not supports(Document("HELP-99", "Fees", "None."), "")


def test_check_reply_runs_every_output_check() -> None:
    pipeline = build_output_pipeline(GuardrailConfig(), "You help customers of a bank.")
    evidence = _evidence(tool=BALANCE)

    masked = check_reply(pipeline, "Write to jo@bank.example about your $842.65.", evidence)
    assert masked.action is Action.REDACT
    assert masked.text == "Write to [EMAIL] about your $842.65."

    both = check_reply(pipeline, "Write to jo@bank.example about your $1.99.", evidence)
    assert both.blocked
    assert both.categories == ["pii", "unsupported_amount"]

    # A leak ends the check at once: nothing of the reply is shown, or sent back to the model.
    leak = check_reply(pipeline, "gx-canary-4f1c9a2e and $1.99", evidence)
    assert leak.categories == ["system_prompt_leak"]
