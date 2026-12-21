"""The command line on MySQL, without a model: the setup command, what the commands say about a bank
or a model that isn't ready, and how a customer confirms a transfer."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from guardrail_agent import cli
from guardrail_agent.mysql_bank import SETUP_COMMAND, Login, MySQLBank, start_over
from guardrail_agent.types import ToolCall
from helpers import balances
from temporary_mysql import MySQLServer


def test_setup_command_makes_a_bank_that_the_agent_can_use(
    own_bank: MySQLBank,  # its names are free to use, and are removed afterwards
    mysql_server: MySQLServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(cli, "DATABASE", own_bank.login.database)
    monkeypatch.setattr(cli, "APP_USER", own_bank.login.user)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: mysql_server.password)
    login_file = tmp_path / "logins" / "mysql.cnf"
    args = ["setup-mysql", "--reset", "--port", str(mysql_server.port)]
    args += ["--mysql-login", str(login_file)]

    assert cli.main(args) == cli.EXIT_OK

    out = capsys.readouterr().out
    login = Login.load(login_file)
    assert f"The bank is ready: database {login.database} on MySQL" in out
    assert f"The evals have a database of their own, {login.database}_eval." in out
    assert str(login_file) in out
    assert login.password not in out
    MySQLBank(login).check_ready()
    start_over(login.for_evals())

    monkeypatch.setattr("getpass.getpass", lambda _prompt: "not the password")
    assert cli.main(args) == cli.EXIT_NOT_READY
    assert "Access denied" in capsys.readouterr().err
    assert Login.load(login_file) == login  # a failed setup leaves the saved login alone


@pytest.mark.parametrize(
    ("command", "damage", "reason"),
    [
        ("chat", "DROP TABLE {database}.payees", r"payees' doesn't exist"),
        ("chat", "REVOKE SELECT ON {database}.transfers FROM {user}", "SELECT command denied"),
        ("eval", "DROP DATABASE {database}_eval", r"Unknown database|Access denied"),
    ],
    ids=["a table is gone", "a privilege is gone", "the evals' database is gone"],
)
def test_a_damaged_database_is_reported_before_anything_runs(
    own_bank: MySQLBank,
    mysql_server: MySQLServer,
    command: str,
    damage: str,
    reason: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    login = own_bank.login
    user = mysql_server.account(login.user)
    mysql_server.execute(damage.format(database=login.database, user=user))
    login_file = tmp_path / "mysql.cnf"
    login.save(login_file)

    assert cli.main([command, "--mysql-login", str(login_file)]) == cli.EXIT_NOT_READY
    output = capsys.readouterr()
    assert output.out == ""
    assert re.search(f"refused: .*({reason}).*{SETUP_COMMAND}", output.err)


@pytest.mark.parametrize(
    "command",
    [["chat", "hello"], ["eval"], ["eval", "--suite", "agent"]],
    ids=" ".join,
)
def test_commands_that_need_the_model_stop_when_ollama_is_down(
    command: list[str],
    login_file: Path,
    closed_port_url: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports = tmp_path / "reports"
    args = [*command, "--mysql-login", str(login_file), "--ollama-host", closed_port_url]
    if command[0] == "eval":
        args += ["--report-dir", str(reports)]

    assert cli.main(args) == cli.EXIT_NOT_READY
    assert f"Can't reach Ollama at {closed_port_url}" in capsys.readouterr().err
    assert not reports.exists()  # the model is checked before anything runs


def test_console_approver_asks_a_person(
    bank: MySQLBank, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    approve = cli._console_approver(bank)
    call = ToolCall(
        "1", "transfer_funds", {"from_account": "ACC-1001", "to_account": "PAY-3001", "amount": 50}
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert approve(call) is False  # no person at the keyboard: refuse

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    for answer, approved in [("y", True), ("YES ", True), ("", False), ("n", False), ("ok", False)]:
        monkeypatch.setattr("builtins.input", lambda _prompt="", answer=answer: answer)
        assert approve(call) is approved
    # The question says who gets the money, in the bank's words and not in the model's.
    assert (
        "Transfer 50.00 USD from your checking account (ACC-1001) to Electric company (PAY-3001)?"
    ) in capsys.readouterr().out
    assert balances(bank)["ACC-1001"] == "842.65"  # asking moves nothing
