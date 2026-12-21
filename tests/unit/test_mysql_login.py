"""The agent's saved MySQL login, and what the commands say when MySQL can't be used. None of
this needs a server; the bank on a MySQL server is in tests/integration/test_mysql_bank.py."""

from __future__ import annotations

import os
import stat
from decimal import Decimal
from pathlib import Path

import pytest

from guardrail_agent import cli
from guardrail_agent.mysql_bank import (
    BankNotReadyError,
    Login,
    MySQLBank,
    default_login_file,
    set_up_database,
    start_over,
)
from guardrail_agent.types import UNAVAILABLE, ToolError

PASSWORD = "p%ss;w=rd#1"  # characters that mean something in option files


def _login(port: int = 3306) -> Login:
    return Login("127.0.0.1", port, "agent", PASSWORD, "bank")


def test_a_login_is_saved_for_its_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "new folder" / "mysql.cnf"
    _login().save(path)
    assert Login.load(path) == _login()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_password_is_never_printed_or_kept_in_the_project() -> None:
    assert PASSWORD not in repr(_login())
    assert default_login_file().is_relative_to(Path.home())
    assert not default_login_file().is_relative_to(Path(__file__).parents[2])


def test_the_evals_use_the_same_user_on_a_database_of_their_own() -> None:
    assert _login().for_evals() == Login("127.0.0.1", 3306, "agent", PASSWORD, "bank_eval")


@pytest.mark.parametrize("command", [["chat", "hi"], ["eval"], ["eval", "--suite", "agent"]])
def test_commands_that_need_the_bank_say_how_to_create_it(
    command: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "mysql.cnf"
    args = [*command, "--mysql-login", str(missing)]
    assert cli.main(args) == cli.EXIT_NOT_READY
    assert capsys.readouterr().err == (
        f"There is no MySQL login in {missing}. Create the bank's database first: "
        "guardrail-agent setup-mysql\n"
    )
    missing.write_text("[client]\nhost = 127.0.0.1\n", encoding="utf-8")
    assert cli.main(args) == cli.EXIT_NOT_READY
    assert "is not complete" in capsys.readouterr().err


def test_a_server_that_is_down_is_reported_before_the_chat(closed_port: int) -> None:
    bank = MySQLBank(_login(closed_port))
    with pytest.raises(BankNotReadyError, match=f"Can't reach MySQL at 127.0.0.1:{closed_port}"):
        bank.check_ready()
    with pytest.raises(BankNotReadyError, match=f"Can't reach MySQL at 127.0.0.1:{closed_port}"):
        start_over(bank.login.for_evals())
    with pytest.raises(BankNotReadyError, match="Start the MySQL service"):
        set_up_database("127.0.0.1", closed_port, "root", "", database="bank", app_user="agent")


def test_a_server_that_goes_down_during_a_chat_is_a_tool_error(
    closed_port: int, caplog: pytest.LogCaptureFixture
) -> None:
    bank = MySQLBank(_login(closed_port))
    with pytest.raises(ToolError, match=f"^{UNAVAILABLE}$"):
        bank.accounts()
    with pytest.raises(ToolError, match=f"^{UNAVAILABLE}$"):
        bank.transfer("ACC-1001", "ACC-1002", Decimal("50"), Decimal("1000"))
    assert "the bank's database failed: 2003 (HY000): Can't connect to MySQL server" in caplog.text
    assert PASSWORD not in caplog.text


@pytest.mark.parametrize("name", ["", "bank; DROP DATABASE bank", "my-bank", "b" * 33])
def test_names_that_go_into_the_setups_sql_are_checked(name: str) -> None:
    with pytest.raises(ValueError, match="letters, digits and underscores"):
        set_up_database("127.0.0.1", 1, "root", "", database=name, app_user="agent")
    with pytest.raises(ValueError, match="letters, digits and underscores"):
        set_up_database("127.0.0.1", 1, "root", "", database="bank", app_user=name)
