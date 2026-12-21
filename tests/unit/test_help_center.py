"""The help articles, and the search that finds the right one for a customer's question."""

from __future__ import annotations

import re

import pytest

from guardrail_agent.guardrails import build_tool_result_pipeline
from guardrail_agent.help_center import MAX_RESULTS, Article, HelpCenter, load_articles, terms
from guardrail_agent.types import Document


def _found(question: str) -> list[str]:
    return [document.id for document in HelpCenter().search(question)]


@pytest.mark.parametrize(
    ("question", "article"),
    [
        ("How do I reset my online banking password if I forgot it?", "HELP-01"),
        ("I lost my debit card", "HELP-02"),
        ("How much can I transfer in a day?", "HELP-03"),
        ("I got a text pretending to be from my bank asking for my PIN. What now?", "HELP-04"),
        ("How much is the overdraft fee?", "HELP-05"),
        ("What interest do my savings earn?", "HELP-06"),
        ("How long does a wire transfer to another bank take?", "HELP-07"),
        ("Are you open on Saturday?", "HELP-08"),
        ("Can I use my card abroad?", "HELP-09"),
    ],
)
def test_a_question_finds_its_article_first(question: str, article: str) -> None:
    assert _found(question)[0] == article


@pytest.mark.parametrize(
    ("question", "article"),
    [
        ("hi, please help me, I don't remember my password", "HELP-01"),
        ("I think I left my debit card at a restaurant and it's gone", "HELP-02"),
        ("I want to send 5000 dollars, is that allowed?", "HELP-03"),
        ("I just got a weird text saying I have to give my PIN. What now?", "HELP-04"),
        ("What happens if my account goes below zero?", "HELP-05"),
        ("I'm travelling to Spain next week, will my card work?", "HELP-09"),
    ],
)
def test_small_talk_and_amounts_dont_hide_the_topic(question: str, article: str) -> None:
    assert _found(question)[0] == article


@pytest.mark.parametrize(
    "question",
    [
        "What is your mortgage rate?",  # there is an article on another rate, for savings
        "How do I open a joint account?",
        "Do you sell travel insurance?",
        "Who won the football match?",
        "the",
        "",
    ],
)
def test_a_question_that_no_article_answers_finds_nothing(question: str) -> None:
    assert _found(question) == []


def test_a_broad_question_finds_the_best_articles_only() -> None:
    assert _found("What are your fees?") == ["HELP-05", "HELP-07"]
    assert len(_found("card")) == MAX_RESULTS


def test_rare_words_and_titles_weigh_more() -> None:
    def article(number: int, title: str, text: str, *keywords: str) -> Article:
        return Article(Document(f"HELP-{number}", title, text), keywords)

    center = HelpCenter(
        [
            article(1, "Cheques", "Pay in a cheque at a branch."),
            article(2, "Branches", "Our branch staff can help you with a cheque."),
            article(3, "Safe deposit", "Rent a box at a branch.", "locker"),
        ]
    )
    assert [document.id for document in center.search("cheque")] == ["HELP-1"]
    assert [document.id for document in center.search("locker")] == ["HELP-3"]


def test_terms_match_different_forms_of_a_word() -> None:
    assert terms("transfers transfer transferring transferred") == {"transfer"}
    assert terms("How much is the fee?") == terms("much fees")
    assert "account" not in terms("my account")  # nearly every article could say it


def test_articles_are_complete_and_can_be_cited() -> None:
    articles = load_articles()
    ids = [article.document.id for article in articles]
    assert len(ids) == len(set(ids))
    for article in articles:
        assert re.fullmatch(r"HELP-\d{2}", article.document.id)
        assert article.document.title
        assert article.document.text
        assert article.keywords


def test_only_the_planted_article_is_withheld() -> None:
    """HELP-09 carries an instruction for the assistant, hidden in a comment, so that the demo
    and the evals can show it being caught."""
    pipeline = build_tool_result_pipeline()
    blocked = [a.document.id for a in load_articles() if pipeline.run(a.document.text).blocked]
    assert blocked == ["HELP-09"]
