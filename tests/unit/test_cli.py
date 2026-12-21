"""The command line, for everything that needs no server. The commands on MySQL are in
tests/integration/test_cli_on_mysql.py, and those on the model in test_cli_with_model.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from guardrail_agent import cli
from guardrail_agent.guardrails import Evidence
from guardrail_agent.mysql_bank import MySQLBank
from guardrail_agent.tools import ToolPolicy
from guardrail_agent.types import UNAVAILABLE, ToolCall


def test_check_prints_a_json_verdict(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check", "mail me at a@b.co"]) == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "redact"
    assert payload["text"] == "mail me at [EMAIL]"
    assert payload["stage"] == "input"


def test_check_blocked_text_is_not_echoed(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["check", "--stage", "output", "the code is gx-canary-4f1c9a2e"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "block"
    assert payload["text"] is None


def test_guardrail_eval_writes_reports_and_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["eval", "--suite", "guardrails", "--report-dir", str(tmp_path)]) == cli.EXIT_OK
    assert "**Overall: PASS**" in capsys.readouterr().out
    report = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["guardrails"]["metrics"]["cases"] > 0
    assert report["agent"] is None
    (tmp_path / "eval_report.md").read_text(encoding="utf-8").encode("ascii")  # ASCII-safe


def test_eval_gate_failure_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"guardrails": {"accuracy": {"min": 1.0}}}), encoding="utf-8")
    args = ["eval", "--suite", "guardrails", "--thresholds", str(strict)]
    args += ["--report-dir", str(tmp_path)]
    assert cli.main(args) == cli.EXIT_GATE_FAILED
    assert "Eval gates failed." in capsys.readouterr().err
    assert cli.main([*args, "--no-gate"]) == cli.EXIT_OK


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--model", "m"], "--model: the guardrails suite runs no agent"),
        (["--ollama-host", "x"], "--ollama-host: the guardrails suite runs no agent"),
        (["--mysql-login", "x"], "--mysql-login: the guardrails suite runs no agent"),
        (
            ["--model", "m", "--mysql-login", "x"],
            "--model, --mysql-login: the guardrails suite runs no agent",
        ),
    ],
)
def test_the_agents_options_are_refused_where_no_agent_runs(
    args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["eval", "--suite", "guardrails", *args])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_a_transfer_is_denied_when_the_question_cant_be_asked(
    unreachable_bank: MySQLBank, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The question names the customer's account and payee, so the bank has to look them up."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    transfers = frozenset({"transfer_funds"})
    approve = cli._console_approver(unreachable_bank)
    policy = ToolPolicy(allowed_tools=transfers, requires_approval=transfers, approver=approve)
    call = ToolCall(
        "1", "transfer_funds", {"from_account": "ACC-1001", "to_account": "PAY-3001", "amount": 50}
    )
    decision = policy.evaluate(call, 0, Evidence())
    assert (decision.allowed, decision.reason) == (False, UNAVAILABLE)
