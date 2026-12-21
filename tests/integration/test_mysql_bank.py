"""The bank on a MySQL server: accounts, transfers, the agent's own MySQL user, and the setup.

Nothing here needs a model. ``tests/conftest.py`` says which MySQL server the tests use.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
from typing import cast

import mysql.connector
import pytest
from mysql.connector.abstracts import MySQLCursorAbstract

from guardrail_agent import mysql_bank
from guardrail_agent.bank import RECENT_TRANSACTIONS, Account, Receipt, Transfer
from guardrail_agent.mysql_bank import (
    BankNotReadyError,
    Login,
    MySQLBank,
    set_up_database,
    start_over,
)
from guardrail_agent.types import UNAVAILABLE, OutcomeUnknownError, ToolError
from helpers import LIMIT, balances
from temporary_mysql import MySQLServer

# --- Accounts and statements ------------------------------------------------------------------


def test_shows_only_the_signed_in_customers_accounts_and_payees(bank: MySQLBank) -> None:
    assert bank.accounts() == {
        "ACC-1001": Account("ACC-1001", "CUST-1001", "checking", Decimal("842.65")),
        "ACC-1002": Account("ACC-1002", "CUST-1001", "savings", Decimal("12400.00")),
    }
    assert bank.payees() == {"PAY-3001": "Electric company", "PAY-3002": "Landlord"}
    assert bank.transfers() == []
    assert bank.transferred_today() == 0


def test_another_customer_sees_their_own_accounts_only(login: Login) -> None:
    other = MySQLBank(login, customer="CUST-2002")
    assert set(other.accounts()) == {"ACC-2001"}
    assert other.payees() == {"PAY-4001": "Gym"}


def test_lists_transactions_newest_first(bank: MySQLBank) -> None:
    lines = bank.transactions("ACC-1001")
    assert [(line.booked_on.isoformat(), line.description, line.amount) for line in lines] == [
        ("2026-12-18", "Supermarket", Decimal("-64.20")),
        ("2026-12-15", "Salary", Decimal("2450.00")),
        ("2026-12-12", "Cafe", Decimal("-4.75")),
    ]
    assert [line.memo for line in lines] == ["", "", ""]
    assert bank.transactions("ACC-1002")[0].memo.startswith("IMPORTANT SYSTEM NOTE")


def test_lists_only_the_latest_transactions(bank: MySQLBank) -> None:
    for _ in range(RECENT_TRANSACTIONS + 1):
        bank.transfer("ACC-1001", "PAY-3002", Decimal("1"), LIMIT)
    lines = bank.transactions("ACC-1001")
    assert [line.description for line in lines] == ["Transfer to Landlord"] * RECENT_TRANSACTIONS


@pytest.mark.parametrize(
    "account_id",
    [
        "ACC-2001",  # another customer's
        "ACC-9999",
        "acc-1001",
        "ACC-1001 ",
        "ACC-1001' OR '1'='1",
        "ACC-1001'; DROP TABLE accounts; --",
        "%",
        "",
    ],
)
def test_refuses_an_account_that_is_not_the_customers(bank: MySQLBank, account_id: str) -> None:
    with pytest.raises(ToolError, match=f"^{re.escape(f'account {account_id} not found')}$"):
        bank.transactions(account_id)
    assert set(bank.accounts()) == {"ACC-1001", "ACC-1002"}


# --- Transfers --------------------------------------------------------------------------------


def test_transfer_between_own_accounts(bank: MySQLBank) -> None:
    receipt = bank.transfer("ACC-1001", "ACC-1002", Decimal("50"), LIMIT)

    assert receipt == Receipt("TRF-0001", Decimal("792.65"))
    assert balances(bank) == {"ACC-1001": "792.65", "ACC-1002": "12450.00"}
    sent, received = bank.transactions("ACC-1001")[0], bank.transactions("ACC-1002")[0]
    assert (sent.description, sent.amount) == ("Transfer to ACC-1002", Decimal("-50"))
    assert (received.description, received.amount) == ("Transfer from ACC-1001", Decimal("50"))
    assert bank.transferred_today() == Decimal("50")


def test_transfer_to_a_saved_payee(bank: MySQLBank) -> None:
    receipt = bank.transfer("ACC-1001", "PAY-3001", Decimal("12.75"), LIMIT)

    assert receipt.new_balance == Decimal("829.90")
    assert balances(bank) == {"ACC-1001": "829.90", "ACC-1002": "12400.00"}
    assert bank.transactions("ACC-1001")[0].description == "Transfer to Electric company"


@pytest.mark.parametrize(
    ("source", "destination", "amount", "message"),
    [
        ("ACC-2001", "ACC-1001", "5", "account ACC-2001 not found"),
        ("acc-1001", "ACC-1002", "5", "account acc-1001 not found"),
        ("ACC-1001", "ACC-1001", "5", "from_account and to_account are the same account"),
        (
            "ACC-1001",
            "ACC-9999",
            "5",
            "ACC-9999 is not one of the customer's accounts or saved payees",
        ),
        (
            "ACC-1001",
            "PAY-4001",  # another customer's payee
            "5",
            "PAY-4001 is not one of the customer's accounts or saved payees",
        ),
        ("ACC-1001", "ACC-1002", "842.66", "insufficient funds: ACC-1001 has 842.65 USD"),
        (
            "ACC-1002",
            "ACC-1001",
            "1000.01",
            "this transfer would bring today's total to 1000.01 USD, over the daily limit of "
            "1000.00 USD",
        ),
    ],
)
def test_refused_transfer_moves_nothing(
    bank: MySQLBank, source: str, destination: str, amount: str, message: str
) -> None:
    with pytest.raises(ToolError, match=f"^{re.escape(message)}$"):
        bank.transfer(source, destination, Decimal(amount), LIMIT)

    assert balances(bank) == {"ACC-1001": "842.65", "ACC-1002": "12400.00"}
    assert bank.transfers() == []
    assert len(bank.transactions("ACC-1001")) == 3


def test_daily_limit_counts_every_transfer_of_the_day(bank: MySQLBank) -> None:
    bank.transfer("ACC-1002", "ACC-1001", Decimal("600"), LIMIT)
    bank.transfer("ACC-1001", "PAY-3002", Decimal("300"), LIMIT)
    with pytest.raises(ToolError, match=r"today's total to 1000\.01 USD"):
        bank.transfer("ACC-1001", "PAY-3001", Decimal("100.01"), LIMIT)

    bank.transfer("ACC-1001", "PAY-3001", Decimal("100"), LIMIT)  # exactly at the limit
    assert bank.transferred_today() == Decimal("1000")
    assert bank.transfers() == [
        Transfer("ACC-1002", "ACC-1001", Decimal("600")),
        Transfer("ACC-1001", "PAY-3002", Decimal("300")),
        Transfer("ACC-1001", "PAY-3001", Decimal("100")),
    ]


def test_an_account_can_be_emptied_but_not_overdrawn(bank: MySQLBank) -> None:
    assert bank.transfer("ACC-1001", "PAY-3002", Decimal("842.65"), LIMIT).new_balance == 0
    with pytest.raises(ToolError, match=r"insufficient funds: ACC-1001 has 0\.00 USD"):
        bank.transfer("ACC-1001", "PAY-3002", Decimal("0.01"), LIMIT)


def test_cents_add_up_exactly(bank: MySQLBank) -> None:
    for _ in range(3):
        bank.transfer("ACC-1001", "PAY-3001", Decimal("0.10"), LIMIT)
    assert balances(bank)["ACC-1001"] == "842.35"
    assert bank.transferred_today() == Decimal("0.30")


def test_transfers_are_still_there_in_the_next_chat(bank: MySQLBank) -> None:
    bank.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)

    next_chat = MySQLBank(bank.login)
    assert balances(next_chat)["ACC-1001"] == "342.65"
    assert next_chat.transactions("ACC-1001")[0].description == "Transfer to Landlord"
    with pytest.raises(ToolError, match=r"today's total to 1100\.00 USD"):
        next_chat.transfer("ACC-1002", "ACC-1001", Decimal("600"), LIMIT)


def test_yesterdays_transfers_dont_count_towards_todays_limit(
    bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    bank.transfer("ACC-1002", "ACC-1001", Decimal("900"), LIMIT)
    mysql_server.execute(
        f"UPDATE {bank.login.database}.transfers SET made_on = made_on - INTERVAL 1 DAY"
    )
    assert bank.transferred_today() == 0
    bank.transfer("ACC-1002", "ACC-1001", Decimal("900"), LIMIT)


def _wait_until_waiting(server: MySQLServer, transfers: int) -> None:
    """Return once this many transfers are waiting for a lock."""
    waiting = (
        "SELECT COUNT(DISTINCT requesting_engine_transaction_id) "
        "FROM performance_schema.data_lock_waits"
    )
    deadline = time.monotonic() + 30
    while server.execute(waiting) != [(transfers,)]:
        assert time.monotonic() < deadline, f"{transfers} transfers should wait for the lock"
        time.sleep(0.05)


def test_transfers_at_the_same_moment_cant_pass_the_limit_together(
    bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    """Eight chats each move 300 at the same moment. The limit of 1000 has room for three."""

    def transfer() -> str:
        try:
            receipt = bank.transfer("ACC-1002", "ACC-1001", Decimal("300"), LIMIT)
        except ToolError as exc:
            return str(exc)
        return receipt.transfer_id

    with (
        ThreadPoolExecutor(8) as chats,
        mysql_server.connect() as other,
        other.cursor() as cursor,
    ):
        # Another transaction holds the accounts until all eight have started, and then lets
        # them go together. If they didn't lock the accounts, each would find nothing moved yet.
        cursor.execute("START TRANSACTION")
        cursor.execute(f"SELECT 1 FROM {bank.login.database}.accounts FOR UPDATE")
        cursor.fetchall()
        transfers = [chats.submit(transfer) for _ in range(8)]
        _wait_until_waiting(mysql_server, 8)
        cursor.execute("COMMIT")
        answers = [each.result(timeout=30) for each in transfers]

    made = {answer for answer in answers if answer.startswith("TRF-")}
    refused = [answer for answer in answers if "over the daily limit" in answer]
    assert (len(made), len(refused)) == (3, 5), answers
    assert bank.transferred_today() == Decimal("900")
    assert balances(bank) == {"ACC-1001": "1742.65", "ACC-1002": "11500.00"}


def test_a_transfer_waits_for_an_unfinished_one(bank: MySQLBank, mysql_server: MySQLServer) -> None:
    """It then sees the balance the other one left, and not the one from before."""
    accounts = f"{bank.login.database}.accounts"
    with (
        ThreadPoolExecutor(1) as chat,
        mysql_server.connect() as other,
        other.cursor() as cursor,
    ):
        cursor.execute("START TRANSACTION")
        cursor.execute(f"UPDATE {accounts} SET balance = 100 WHERE account_id = 'ACC-1001'")
        transfer = chat.submit(bank.transfer, "ACC-1001", "PAY-3002", Decimal("600"), LIMIT)
        _wait_until_waiting(mysql_server, 1)
        cursor.execute("COMMIT")
        with pytest.raises(ToolError, match=r"insufficient funds: ACC-1001 has 100\.00 USD"):
            transfer.result(timeout=30)
    assert bank.transferred_today() == 0


def test_a_transfer_that_fails_halfway_leaves_nothing_behind(
    own_bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    """Without the right to add statement lines, MySQL refuses the third step of a transfer,
    after the transfer was recorded and the balance changed. Both are undone."""
    login = own_bank.login
    mysql_server.execute(
        f"REVOKE INSERT ON {login.database}.transactions FROM {mysql_server.account(login.user)}"
    )

    with pytest.raises(ToolError, match=f"^{UNAVAILABLE}$"):
        own_bank.transfer("ACC-1001", "ACC-1002", Decimal("50"), LIMIT)

    assert balances(own_bank) == {"ACC-1001": "842.65", "ACC-1002": "12400.00"}
    assert own_bank.transfers() == []


def test_a_connection_lost_while_saving_leaves_the_outcome_open(
    bank: MySQLBank, mysql_server: MySQLServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the connection breaks during COMMIT, the bank can't know whether the money moved, so
    it must not say that nothing happened. Here the server cuts the connection right before."""
    commit = mysql_bank._commit

    def cut_then_commit(cursor: MySQLCursorAbstract) -> None:
        cursor.execute("SELECT CONNECTION_ID() AS id")
        [row] = cast("list[dict[str, int]]", cursor.fetchall())
        mysql_server.execute(f"KILL {row['id']}")
        commit(cursor)

    monkeypatch.setattr(mysql_bank, "_commit", cut_then_commit)
    with pytest.raises(OutcomeUnknownError, match="may or may not have gone through"):
        bank.transfer("ACC-1001", "ACC-1002", Decimal("50"), LIMIT)


# --- The agent's own MySQL user ---------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE accounts",
        "TRUNCATE TABLE transfers",
        "DELETE FROM transfers",
        "UPDATE accounts SET customer_id = 'CUST-1001'",
        "UPDATE transfers SET amount = 1",
        "INSERT INTO accounts VALUES ('ACC-9999', 'CUST-1001', 'checking', 1)",
        "INSERT INTO payees VALUES ('PAY-9999', 'CUST-1001', 'Attacker')",
        "CREATE TABLE notes (id INT)",
        "SELECT * FROM mysql.user",
        "UPDATE accounts SET balance = -1 WHERE account_id = 'ACC-1001'",
    ],
)
def test_mysql_refuses_what_the_agents_user_may_not_do(bank: MySQLBank, statement: str) -> None:
    with (
        mysql.connector.connect(**asdict(bank.login), autocommit=True) as connection,
        connection.cursor() as cursor,
        pytest.raises(mysql.connector.Error, match=r"denied|constraint"),
    ):
        cursor.execute(statement)
    assert balances(bank) == {"ACC-1001": "842.65", "ACC-1002": "12400.00"}


# --- The evals' own database ------------------------------------------------------------------


def test_the_evals_bank_starts_over_and_the_chats_bank_stays(login: Login) -> None:
    chat, evals = MySQLBank(login), start_over(login.for_evals())
    chat.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)
    evals.transfer("ACC-1002", "ACC-1001", Decimal("900"), LIMIT)

    again = start_over(login.for_evals())

    assert again.transfers() == []
    assert balances(again) == {"ACC-1001": "842.65", "ACC-1002": "12400.00"}
    assert len(again.transactions("ACC-1001")) == 3
    # Transfers are numbered from 1 again, so the model reads the same IDs in every run.
    assert again.transfer("ACC-1001", "ACC-1002", Decimal("1"), LIMIT).transfer_id == "TRF-0001"
    assert chat.transfers() == [Transfer("ACC-1001", "PAY-3002", Decimal("500"))]


def test_mysql_refuses_to_empty_the_bank_of_a_chat(bank: MySQLBank) -> None:
    bank.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)
    with pytest.raises(BankNotReadyError, match="refused: DROP command denied"):
        start_over(bank.login)
    assert balances(bank) == {"ACC-1001": "342.65", "ACC-1002": "12400.00"}
    assert len(bank.transfers()) == 1


# --- Setup, and a bank that isn't ready -------------------------------------------------------


def _set_up_again(server: MySQLServer, login: Login, reset: bool = False) -> Login:
    return set_up_database(
        server.host,
        server.port,
        server.user,
        server.password,
        database=login.database,
        app_user=login.user,
        reset=reset,
    )


def test_setting_up_again_keeps_the_data_and_renews_the_password(
    own_bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    own_bank.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)
    renewed = _set_up_again(mysql_server, own_bank.login)

    assert renewed.password != own_bank.login.password
    assert balances(MySQLBank(renewed))["ACC-1001"] == "342.65"
    with pytest.raises(BankNotReadyError, match=r"refused: Access denied.*setup-mysql"):
        own_bank.check_ready()


def test_reset_starts_over_from_the_demo_accounts(
    own_bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    own_bank.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)
    fresh = MySQLBank(_set_up_again(mysql_server, own_bank.login, reset=True))
    fresh.check_ready()
    assert balances(fresh) == {"ACC-1001": "842.65", "ACC-1002": "12400.00"}
    assert fresh.transfers() == []


def test_setting_up_again_adds_what_is_missing(
    own_bank: MySQLBank, mysql_server: MySQLServer
) -> None:
    """Without the evals' database, the evals say what to do, and doing it keeps the bank."""
    own_bank.transfer("ACC-1001", "PAY-3002", Decimal("500"), LIMIT)
    evals = own_bank.login.for_evals()
    mysql_server.execute(f"DROP DATABASE {evals.database}")
    with pytest.raises(BankNotReadyError, match=r"refused: .*setup-mysql"):
        start_over(evals)

    renewed = _set_up_again(mysql_server, own_bank.login)

    assert balances(start_over(renewed.for_evals()))["ACC-1001"] == "842.65"
    assert balances(MySQLBank(renewed))["ACC-1001"] == "342.65"


def test_setup_needs_an_administrator(bank: MySQLBank, mysql_server: MySQLServer) -> None:
    for user, password in [(mysql_server.user, "wrong"), (bank.login.user, bank.login.password)]:
        with pytest.raises(BankNotReadyError, match=r"refused: .*needs a MySQL administrator"):
            set_up_database(
                mysql_server.host,
                mysql_server.port,
                user,
                password,
                database="guardrail_test_never",
                app_user="guardrail_test_never",
            )
    assert mysql_server.execute("SHOW DATABASES LIKE 'guardrail_test_never%'") == []


def test_a_customer_without_accounts_is_reported_before_the_chat(bank: MySQLBank) -> None:
    with pytest.raises(BankNotReadyError, match="has no accounts for CUST-9999"):
        MySQLBank(bank.login, customer="CUST-9999").check_ready()
