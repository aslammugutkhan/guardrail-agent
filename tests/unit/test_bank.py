"""Amounts of money. The bank itself is on MySQL: tests/integration/test_mysql_bank.py."""

from __future__ import annotations

from decimal import Decimal

import pytest

from guardrail_agent.bank import format_amount, parse_amount


@pytest.mark.parametrize(
    ("value", "expected"),
    [(50, "50"), (12.75, "12.75"), ("0.10", "0.10"), (" 7 ", "7"), (1e16, "1E+16")],
)
def test_parse_amount_keeps_money_exact(value: object, expected: str) -> None:
    assert parse_amount(value) == Decimal(expected)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "must be a number"),
        (None, "must be a number"),
        ([5], "must be a number"),
        ("five", "must be a number"),
        ("1,000", "must be a number"),
        (0, "more than 0"),
        (-5, "more than 0"),
        ("NaN", "more than 0"),
        (float("inf"), "more than 0"),
        (1.005, "at most two decimal places"),
        ("1e-7", "at most two decimal places"),
        (10**30, "too large"),
    ],
)
def test_parse_amount_rejects_what_is_not_money(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_amount(value)


def test_format_amount_always_shows_cents() -> None:
    assert format_amount(Decimal("50")) == "50.00"
    assert format_amount(Decimal("842.65")) == "842.65"
