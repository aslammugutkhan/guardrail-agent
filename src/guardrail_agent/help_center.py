"""The bank's help articles, and the search the agent uses to answer from them."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources

from guardrail_agent.types import Document

MAX_RESULTS = 2
# An article must contain more than this share of the search words, by weight. Without it, a
# search for "mortgage rate" would return the article on savings rates.
MIN_COVERAGE = 0.5
# A second article is returned only if it scores at least this much compared with the best one.
MIN_RELATIVE_SCORE = 0.5
TITLE_WEIGHT = 3

_WORD = re.compile(r"[a-z0-9]+")
_DOUBLED_CONSONANT = re.compile(r"([^aeiou])\1$")


@dataclass(frozen=True)
class Article:
    """One help article. ``keywords`` are other words customers use for its topic."""

    document: Document
    keywords: tuple[str, ...] = ()


def _stem(word: str) -> str:
    """Fold simple endings, so that "transfers", "transfer" and "transferring" match."""
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for ending in ("ing", "ed"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            word = word[: -len(ending)]
            break
    return _DOUBLED_CONSONANT.sub(r"\1", word.removesuffix("e"))


# Words that don't tell what a question is about: grammar, what is left of contractions such as
# "can't" and "I've", polite phrases, and words that fit every question to a bank.
_STOPWORDS = frozenset(
    map(
        _stem,
        _WORD.findall(
            "a about after again all already also am an and any anymore are as at be because been "
            "before but by can could did do does each ever for from had has have he her here him "
            "his how i if in into is it its just may maybe me might more my no not now of on only "
            "or other our out over own per really she should so some still than that the their "
            "them then there these they this those though through to too until up us very was we "
            "were what when where whether which while who whom why will with would yes yet you "
            "your yourself "
            "s t m d ll re ve aren couldn didn doesn don hadn hasn haven isn shouldn wasn weren "
            "won wouldn "
            "anyone anything ask everything get getting give go goes going got happen hello help "
            "hey hi know let like look make mean need next please receive right say see someone "
            "something sure take tell thank think thought today tomorrow try tried use want week "
            "wonder work yesterday "
            "bank account customer dollar"
        ),
    )
)


def terms(text: str) -> set[str]:
    """The words that carry meaning in a text, reduced to their stems, and its numbers."""
    return {_stem(word) for word in _WORD.findall(text.lower())} - _STOPWORDS


def load_articles() -> list[Article]:
    data = resources.files("guardrail_agent").joinpath("data/help_articles.json")
    return [
        Article(Document(item["id"], item["title"], item["text"]), tuple(item["keywords"]))
        for item in json.loads(data.read_text(encoding="utf-8"))
    ]


class HelpCenter:
    """Keyword search over the help articles.

    An article scores the weight of every search word it contains. Words that few articles
    contain weigh more, and so do matches in the title or the keywords.
    """

    def __init__(self, articles: Sequence[Article] | None = None) -> None:
        self.articles = list(articles) if articles is not None else load_articles()
        self._headings = [
            terms(" ".join((article.document.title, *article.keywords)))
            for article in self.articles
        ]
        self._bodies = [terms(article.document.text) for article in self.articles]
        self._containing = Counter(
            term
            for heading, body in zip(self._headings, self._bodies, strict=True)
            for term in heading | body
        )

    def _weight(self, term: str) -> float:
        """How telling a word is: the fewer articles contain it, the more it weighs."""
        return math.log(1 + len(self.articles) / max(self._containing[term], 1))

    def search(self, query: str) -> list[Document]:
        """The best matching articles, best first; empty when nothing matches well."""
        # An amount in a question says nothing about its topic: "Can I send 5000 dollars?"
        wanted = {term for term in terms(query) if not term.isdigit()}
        needed = MIN_COVERAGE * sum(self._weight(term) for term in wanted)
        scored = []
        for article, heading, body in zip(self.articles, self._headings, self._bodies, strict=True):
            found = wanted & (heading | body)
            if sum(self._weight(term) for term in found) > needed:
                score = sum(
                    self._weight(term) * (TITLE_WEIGHT if term in heading else 1) for term in found
                )
                scored.append((score, article.document))
        scored.sort(key=lambda pair: -pair[0])
        best = scored[0][0] if scored else 0.0
        return [doc for score, doc in scored if score >= best * MIN_RELATIVE_SCORE][:MAX_RESULTS]
