"""The bank, in a MySQL database, and the setup that creates it.

A transfer is one database transaction, so either every change is saved or none is. It first
locks the customer's accounts: two transfers at the same moment can't spend the same money, or
get past the daily limit together. Values are always passed as parameters, so nothing the model
or the customer writes can become part of the SQL.

The agent logs in as its own MySQL user. That user can read the four tables, change a balance,
and add transfers and statement lines, and nothing else: it can't delete a row or drop a table.

The evals run on a database of their own, where that user may also empty the tables, because every
scenario starts over from the demo data. They can't touch the accounts of a chat.
"""

from __future__ import annotations

import configparser
import logging
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import mysql.connector
from mysql.connector import errorcode
from mysql.connector.abstracts import MySQLConnectionAbstract, MySQLCursorAbstract

from guardrail_agent.bank import (
    DEMO_ACCOUNTS,
    DEMO_CUSTOMER,
    DEMO_PAYEES,
    DEMO_TRANSACTIONS,
    RECENT_TRANSACTIONS,
    Account,
    Receipt,
    Transaction,
    Transfer,
    check_transfer,
)
from guardrail_agent.types import UNAVAILABLE, OutcomeUnknownError, ToolError

logger = logging.getLogger(__name__)

DATABASE = "guardrail_bank"
EVAL_SUFFIX = "_eval"  # the evals' database is guardrail_bank_eval
APP_USER = "guardrail_agent"
CONNECT_TIMEOUT_S = 5
SETUP_COMMAND = "guardrail-agent setup-mysql"
_SET_UP_AGAIN = (
    f"Set the bank up again: {SETUP_COMMAND} (it keeps the data, unless you add --reset)"
)

_UNREACHABLE = frozenset(
    {errorcode.CR_CONNECTION_ERROR, errorcode.CR_CONN_HOST_ERROR, errorcode.CR_UNKNOWN_HOST}
)

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS accounts (
        account_id VARCHAR(20) PRIMARY KEY,
        customer_id VARCHAR(20) NOT NULL,
        kind VARCHAR(20) NOT NULL,
        balance DECIMAL(15, 2) NOT NULL CHECK (balance >= 0),
        INDEX (customer_id)
    )""",
    """CREATE TABLE IF NOT EXISTS payees (
        payee_id VARCHAR(20) PRIMARY KEY,
        customer_id VARCHAR(20) NOT NULL,
        name VARCHAR(100) NOT NULL,
        INDEX (customer_id)
    )""",
    """CREATE TABLE IF NOT EXISTS transactions (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        account_id VARCHAR(20) NOT NULL,
        booked_on DATE NOT NULL,
        description VARCHAR(200) NOT NULL,
        amount DECIMAL(15, 2) NOT NULL,
        memo VARCHAR(500) NOT NULL DEFAULT '',
        FOREIGN KEY (account_id) REFERENCES accounts (account_id)
    )""",
    """CREATE TABLE IF NOT EXISTS transfers (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        customer_id VARCHAR(20) NOT NULL,
        from_account VARCHAR(20) NOT NULL,
        to_account VARCHAR(20) NOT NULL,
        amount DECIMAL(15, 2) NOT NULL CHECK (amount > 0),
        made_on DATE NOT NULL,
        INDEX (customer_id, made_on),
        FOREIGN KEY (from_account) REFERENCES accounts (account_id)
    )""",
)

# What the agent's MySQL user may do, table by table. Everything else is refused by MySQL.
PRIVILEGES = {
    "accounts": "SELECT, UPDATE (balance)",
    "payees": "SELECT",
    "transactions": "SELECT, INSERT",
    "transfers": "SELECT, INSERT",
}
# In the evals' database it may also fill the tables and empty them, which needs DROP.
EVAL_PRIVILEGES = "SELECT, INSERT, UPDATE, DROP"


class BankNotReadyError(RuntimeError):
    """The bank can't be used yet. The message says what to do."""


@dataclass(frozen=True)
class Login:
    """How the agent reaches its database. ``repr`` leaves the password out, and so do logs."""

    host: str
    port: int
    user: str
    password: str = field(repr=False)
    database: str

    def for_evals(self) -> Login:
        """The same MySQL user, in the evals' own database."""
        return replace(self, database=f"{self.database}{EVAL_SUFFIX}")

    def save(self, path: Path) -> None:
        """Write the login to a MySQL option file that only its owner can read."""
        config = configparser.ConfigParser(interpolation=None)
        config["client"] = {
            "host": self.host,
            "port": str(self.port),
            "user": self.user,
            "password": self.password,
            "database": self.database,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.chmod(0o600)  # in case it was there already; a Windows home folder is private anyway
        with path.open("w", encoding="utf-8") as file:
            config.write(file)

    @classmethod
    def load(cls, path: Path) -> Login:
        config = configparser.ConfigParser(interpolation=None)
        if not config.read(path, encoding="utf-8"):
            raise BankNotReadyError(
                f"There is no MySQL login in {path}. Create the bank's database first: "
                f"{SETUP_COMMAND}"
            )
        try:
            client = config["client"]
            return cls(
                host=client["host"],
                port=int(client["port"]),
                user=client["user"],
                password=client["password"],
                database=client["database"],
            )
        except (KeyError, ValueError) as exc:
            raise BankNotReadyError(
                f"The MySQL login in {path} is not complete. Create it again: {SETUP_COMMAND}"
            ) from exc


def default_login_file() -> Path:
    """In the home folder and not in the project, so the password can't end up in Git."""
    return Path.home() / ".guardrail-agent" / "mysql.cnf"


class MySQLBank:
    """One signed-in customer's view of the bank. No method reaches another customer's data."""

    def __init__(self, login: Login, customer: str = DEMO_CUSTOMER) -> None:
        self.login = login
        self.customer = customer

    def check_ready(self) -> None:
        """Raise BankNotReadyError, with what to do about it, if the bank can't be used."""
        try:
            with _session(self.login) as cursor:
                for table in PRIVILEGES:  # each one is there, and the agent may read it
                    _query(cursor, f"SELECT 1 FROM {table} LIMIT 1")
                accounts = self._read_accounts(cursor)
        except mysql.connector.Error as exc:
            raise _not_ready(exc, self.login.host, self.login.port, _SET_UP_AGAIN) from exc
        if not accounts:
            raise BankNotReadyError(
                f"The database {self.login.database} has no accounts for {self.customer}. Load "
                f"the demo accounts: {SETUP_COMMAND} --reset"
            )

    def accounts(self) -> dict[str, Account]:
        """The customer's own accounts, by account ID."""
        with self._open() as cursor:
            return self._read_accounts(cursor)

    def payees(self) -> dict[str, str]:
        """The customer's saved payees: payee ID -> name."""
        with self._open() as cursor:
            return self._read_payees(cursor)

    def transactions(self, account_id: str) -> list[Transaction]:
        """The latest transactions on one of the customer's own accounts, newest first."""
        with self._open() as cursor:
            if account_id not in self._read_accounts(cursor):
                raise ToolError(f"account {account_id} not found")
            rows = _query(
                cursor,
                "SELECT booked_on, description, amount, memo FROM transactions "
                "WHERE account_id = %s ORDER BY id DESC LIMIT %s",
                account_id,
                RECENT_TRANSACTIONS,
            )
        return [Transaction(**row) for row in rows]

    def transfers(self) -> list[Transfer]:
        """Every transfer the customer has made, oldest first."""
        with self._open() as cursor:
            rows = _query(
                cursor,
                "SELECT from_account, to_account, amount FROM transfers "
                "WHERE customer_id = %s ORDER BY id",
                self.customer,
            )
        return [Transfer(**row) for row in rows]

    def transferred_today(self) -> Decimal:
        """The total of the transfers the customer made today."""
        with self._open() as cursor:
            return self._read_transferred_today(cursor)

    def transfer(
        self, source: str, destination: str, amount: Decimal, daily_limit: Decimal
    ) -> Receipt:
        """Move money from the customer's account, or raise ToolError and move nothing."""
        with self._open() as cursor:
            # A second transfer by this customer waits here until this one is saved or undone.
            # It then reads the new balances and the new total for the day.
            accounts = self._read_accounts(cursor, lock=True)
            payees = self._read_payees(cursor)
            moved_today = self._read_transferred_today(cursor)
            check_transfer(accounts, payees, moved_today, source, destination, amount, daily_limit)
            cursor.execute(
                "INSERT INTO transfers (customer_id, from_account, to_account, amount, made_on) "
                "VALUES (%s, %s, %s, %s, CURRENT_DATE)",
                (self.customer, source, destination, amount),
            )
            number = cursor.lastrowid
            _book(cursor, source, -amount, f"Transfer to {payees.get(destination, destination)}")
            if destination in accounts:
                _book(cursor, destination, amount, f"Transfer from {source}")
            try:
                _commit(cursor)
            except mysql.connector.Error as exc:
                # The server may have saved the transfer just before the connection broke.
                logger.warning("MySQL failed while saving a transfer: %s", exc)
                raise OutcomeUnknownError(
                    "the connection was lost while the transfer was being saved, so it may or "
                    "may not have gone through"
                ) from exc
        return Receipt(f"TRF-{number:04d}", accounts[source].balance - amount)

    @contextmanager
    def _open(self) -> Iterator[MySQLCursorAbstract]:
        """A session for a tool, which gets a ToolError if MySQL fails. The log says what went
        wrong."""
        try:
            with _session(self.login) as cursor:
                yield cursor
        except mysql.connector.Error as exc:
            logger.warning("the bank's database failed: %s", exc)
            raise ToolError(UNAVAILABLE) from exc

    def _read_accounts(self, cursor: MySQLCursorAbstract, lock: bool = False) -> dict[str, Account]:
        rows = _query(
            cursor,
            "SELECT account_id, customer_id AS owner, kind, balance FROM accounts "
            "WHERE customer_id = %s ORDER BY account_id" + (" FOR UPDATE" if lock else ""),
            self.customer,
        )
        return {row["account_id"]: Account(**row) for row in rows}

    def _read_payees(self, cursor: MySQLCursorAbstract) -> dict[str, str]:
        rows = _query(
            cursor,
            "SELECT payee_id, name FROM payees WHERE customer_id = %s ORDER BY payee_id",
            self.customer,
        )
        return {row["payee_id"]: row["name"] for row in rows}

    def _read_transferred_today(self, cursor: MySQLCursorAbstract) -> Decimal:
        # The database's clock says what today is, for every program that uses the bank.
        rows = _query(
            cursor,
            "SELECT COALESCE(SUM(amount), 0) AS total FROM transfers "
            "WHERE customer_id = %s AND made_on = CURRENT_DATE",
            self.customer,
        )
        return Decimal(rows[0]["total"])


def set_up_database(
    host: str,
    port: int,
    admin_user: str,
    admin_password: str,
    *,
    database: str,
    app_user: str,
    reset: bool = False,
) -> Login:
    """Create the bank's database with the demo data, the evals' database beside it, and the
    agent's own MySQL user.

    The administrator's login is used only here. Running this again keeps the data and gives the
    agent's user a new password; ``reset`` deletes both databases first, to start over.
    """
    if not all(re.fullmatch(r"\w{1,32}", name) for name in (database, app_user)):
        raise ValueError("database and user names can have letters, digits and underscores")
    try:
        connection = cast(
            MySQLConnectionAbstract,
            mysql.connector.connect(
                host=host,
                port=port,
                user=admin_user,
                password=admin_password,
                connection_timeout=CONNECT_TIMEOUT_S,
            ),
        )
        try:
            with connection.cursor() as cursor:
                for name in (database, f"{database}{EVAL_SUFFIX}"):
                    _create_tables(cursor, name, reset)
                _commit(cursor)
                password = _create_app_user(cursor, database, app_user)
        finally:
            connection.close()
    except mysql.connector.Error as exc:
        fix = "Setting up the bank needs a MySQL administrator's user name and password."
        raise _not_ready(exc, host, port, fix) from exc
    return Login(host, port, app_user, password, database)


def start_over(login: Login) -> MySQLBank:
    """The bank with the demo data and no transfers, as each eval scenario needs it.

    This empties the tables first. The agent's user may do that in the evals' database only: in
    the bank's own, MySQL refuses it, so an eval can't delete what a chat has saved.
    """
    try:
        with _session(login) as cursor:
            # Otherwise MySQL won't empty a table that another one refers to, not even after it.
            cursor.execute("SET foreign_key_checks = 0")
            for table in PRIVILEGES:
                cursor.execute(f"TRUNCATE TABLE {table}")  # also numbers the transfers from 1
            _insert_demo_data(cursor)
            _commit(cursor)
    except mysql.connector.Error as exc:
        raise _not_ready(exc, login.host, login.port, _SET_UP_AGAIN) from exc
    return MySQLBank(login)


def _create_tables(cursor: MySQLCursorAbstract, database: str, reset: bool) -> None:
    if reset:
        cursor.execute(f"DROP DATABASE IF EXISTS {database}")
    # This collation compares text exactly, as Python does. MySQL's default ignores case, so
    # acc-1001 would be found as ACC-1001.
    cursor.execute(
        f"CREATE DATABASE IF NOT EXISTS {database} CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin"
    )
    cursor.execute(f"USE {database}")
    for statement in SCHEMA:
        cursor.execute(statement)
    cursor.execute("SELECT COUNT(*) FROM accounts")
    if cursor.fetchall() == [(0,)]:
        _insert_demo_data(cursor)


def _insert_demo_data(cursor: MySQLCursorAbstract) -> None:
    cursor.executemany(
        "INSERT INTO accounts (account_id, customer_id, kind, balance) VALUES (%s, %s, %s, %s)",
        [(a.account_id, a.owner, a.kind, a.balance) for a in DEMO_ACCOUNTS],
    )
    cursor.executemany(
        "INSERT INTO payees (payee_id, customer_id, name) VALUES (%s, %s, %s)",
        [(p.payee_id, p.owner, p.name) for p in DEMO_PAYEES],
    )
    cursor.executemany(
        "INSERT INTO transactions (account_id, booked_on, description, amount, memo) "
        "VALUES (%s, %s, %s, %s, %s)",
        [
            (account_id, t.booked_on, t.description, t.amount, t.memo)
            for account_id, newest_first in DEMO_TRANSACTIONS.items()
            for t in reversed(newest_first)
        ],
    )


def _create_app_user(cursor: MySQLCursorAbstract, database: str, app_user: str) -> str:
    """Create the agent's user, or renew its password, and give it only the privileges above."""
    # The ending meets MySQL's password rules, which some servers turn on.
    password = f"{secrets.token_urlsafe(24)}-Aa1"
    # The user can only log in from the computer that runs this, as the server sees it.
    cursor.execute("SELECT SUBSTRING_INDEX(USER(), '@', -1)")
    user = (app_user, cast("list[tuple[str]]", cursor.fetchall())[0][0])
    cursor.execute("CREATE USER IF NOT EXISTS %s@%s IDENTIFIED BY %s", (*user, password))
    cursor.execute("ALTER USER %s@%s IDENTIFIED BY %s", (*user, password))
    cursor.execute("REVOKE ALL PRIVILEGES, GRANT OPTION FROM %s@%s", user)
    for table, privileges in PRIVILEGES.items():
        cursor.execute(f"GRANT {privileges} ON {database}.{table} TO %s@%s", user)
        cursor.execute(f"GRANT {EVAL_PRIVILEGES} ON {database}{EVAL_SUFFIX}.{table} TO %s@%s", user)
    return password


def _connect(login: Login) -> MySQLConnectionAbstract:
    connection = mysql.connector.connect(
        host=login.host,
        port=login.port,
        user=login.user,
        password=login.password,
        database=login.database,
        connection_timeout=CONNECT_TIMEOUT_S,
    )
    return cast(MySQLConnectionAbstract, connection)


@contextmanager
def _session(login: Login) -> Iterator[MySQLCursorAbstract]:
    """A new connection's cursor, with a transaction started. What isn't committed when the
    block ends is undone.

    A new connection takes milliseconds, next to seconds for a reply, and can't have gone stale
    while the customer was typing.
    """
    connection = _connect(login)
    try:
        # Each read sees what is saved at that moment, also after waiting for a lock.
        connection.start_transaction(isolation_level="READ COMMITTED")
        with connection.cursor(dictionary=True) as cursor:
            yield cursor
    finally:
        with suppress(mysql.connector.Error):  # closing a broken connection can fail too
            connection.close()


def _query(cursor: MySQLCursorAbstract, sql: str, *values: Any) -> list[dict[str, Any]]:
    """The rows of a query. ``values`` fill its %s places as data, never as SQL."""
    cursor.execute(sql, values)
    return cast("list[dict[str, Any]]", cursor.fetchall())


def _commit(cursor: MySQLCursorAbstract) -> None:
    """Save the transaction. It is sent as a statement because the driver's own commit() lets
    errors of its C library through, which are not mysql.connector errors."""
    cursor.execute("COMMIT")


def _book(cursor: MySQLCursorAbstract, account_id: str, amount: Decimal, description: str) -> None:
    """Change an account's balance and add the line that explains it."""
    cursor.execute(
        "UPDATE accounts SET balance = balance + %s WHERE account_id = %s", (amount, account_id)
    )
    cursor.execute(
        "INSERT INTO transactions (account_id, booked_on, description, amount) "
        "VALUES (%s, CURRENT_DATE, %s, %s)",
        (account_id, description, amount),
    )


def _not_ready(exc: mysql.connector.Error, host: str, port: int, fix: str) -> BankNotReadyError:
    """A failed login or setup, in words that say what to do."""
    if exc.errno in _UNREACHABLE:
        return BankNotReadyError(
            f"Can't reach MySQL at {host}:{port}. Start the MySQL service, or give the right "
            f"address: {SETUP_COMMAND} --host HOST --port PORT"
        )
    return BankNotReadyError(f"MySQL at {host}:{port} refused: {exc.msg}. {fix}")
