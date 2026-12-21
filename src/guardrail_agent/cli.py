"""Command line: ``setup-mysql`` creates the bank's database, ``chat`` talks to the agent,
``check`` runs one guardrail over a text, and ``eval`` runs the eval suites."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from guardrail_agent import __version__
from guardrail_agent.agent import AgentResult, build_default_agent, build_system_prompt
from guardrail_agent.config import GuardrailConfig
from guardrail_agent.evals.runner import (
    AgentEvalReport,
    GuardrailEvalReport,
    load_agent_scenarios,
    load_guardrail_cases,
    load_thresholds,
    render_markdown,
    run_agent_eval,
    run_guardrail_eval,
    write_reports,
)
from guardrail_agent.guardrails import (
    build_input_pipeline,
    build_output_pipeline,
    build_tool_result_pipeline,
)
from guardrail_agent.llm import LLM
from guardrail_agent.mysql_bank import (
    APP_USER,
    DATABASE,
    BankNotReadyError,
    Login,
    MySQLBank,
    default_login_file,
    set_up_database,
    start_over,
)
from guardrail_agent.ollama_backend import DEFAULT_OLLAMA_MODEL, OllamaError, OllamaLLM
from guardrail_agent.tools import Approver, describe_transfer
from guardrail_agent.types import ToolCall

EXIT_OK = 0
EXIT_GATE_FAILED = 1
EXIT_NOT_READY = 2  # Ollama, the model or the bank's database can't be used
EXIT_INTERRUPTED = 130  # Ctrl+C, by the usual convention


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guardrail-agent",
        description=(
            "A bank support agent on a MySQL database and a model served by Ollama, such as "
            "Llama, with input, tool and output guardrails."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser(
        "setup-mysql",
        help="create the bank's MySQL database, with demo accounts and a MySQL user for the agent",
    )
    setup.add_argument("--host", default="127.0.0.1", help="default: 127.0.0.1")
    setup.add_argument("--port", type=int, default=3306, help="default: 3306")
    setup.add_argument(
        "--admin-user",
        default="root",
        help="a MySQL administrator, whose password it asks for and doesn't save; default: root",
    )
    setup.add_argument(
        "--reset",
        action="store_true",
        help="delete the bank's data first and start over from the demo accounts",
    )
    _add_login_arg(setup)

    chat = sub.add_parser("chat", help="talk to the agent")
    chat.add_argument("message", nargs="?", help="one message; omit for an interactive session")
    _add_model_args(chat)
    _add_login_arg(chat)
    chat.add_argument("--json", action="store_true", help="print the full result as JSON")

    check = sub.add_parser("check", help="run one guardrail stage over a piece of text")
    check.add_argument("text", help="the text to check")
    check.add_argument(
        "--stage",
        choices=("input", "tool_result", "output"),
        default="input",
        help="default: input",
    )

    evaluate = sub.add_parser(
        "eval",
        help="run the eval suites and enforce their gates",
    )
    evaluate.add_argument(
        "--suite",
        choices=("all", "guardrails", "agent"),
        default="all",
        help="default: all; the guardrails suite needs neither the model nor the database",
    )
    evaluate.add_argument(
        "--report-dir", type=Path, default=Path("reports"), help="default: reports"
    )
    evaluate.add_argument("--cases", type=Path, help="guardrail cases JSONL (default: built-in)")
    evaluate.add_argument("--scenarios", type=Path, help="agent scenarios JSON (default: built-in)")
    evaluate.add_argument("--thresholds", type=Path, help="thresholds JSON (default: built-in)")
    evaluate.add_argument("--no-gate", action="store_true", help="report results but always exit 0")
    _add_model_args(evaluate)
    _add_login_arg(evaluate)
    return parser


def _add_login_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mysql-login",
        type=Path,
        metavar="FILE",
        help="the agent's MySQL login; default: .guardrail-agent/mysql.cnf in your home folder",
    )


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        help=f"an Ollama model that supports tools; default: {DEFAULT_OLLAMA_MODEL}",
    )
    parser.add_argument(
        "--ollama-host",
        help="the Ollama server; default: $OLLAMA_HOST, else http://127.0.0.1:11434",
    )


def _unused_arg_problem(args: argparse.Namespace) -> str | None:
    """Explain options that the guardrails suite would otherwise silently ignore."""
    if args.command == "eval" and args.suite == "guardrails":
        options = {
            "--model": args.model,
            "--ollama-host": args.ollama_host,
            "--mysql-login": args.mysql_login,
        }
        given = [flag for flag, value in options.items() if value is not None]
        if given:
            return f"{', '.join(given)}: the guardrails suite runs no agent"
    return None


def _model_name(args: argparse.Namespace) -> str:
    return str(args.model or DEFAULT_OLLAMA_MODEL)


def _make_llm(args: argparse.Namespace) -> LLM:
    """The Ollama model, checked before the first message so a problem shows up early."""
    llm = OllamaLLM(_model_name(args), host=args.ollama_host)
    llm.check_ready()
    return llm


def _load_login(args: argparse.Namespace) -> Login:
    return Login.load(args.mysql_login or default_login_file())


def _make_bank(args: argparse.Namespace) -> MySQLBank:
    """The bank's database, checked before the first message like the model."""
    bank = MySQLBank(_load_login(args))
    bank.check_ready()
    return bank


def _cmd_check(args: argparse.Namespace) -> int:
    config = GuardrailConfig()
    pipelines = {
        "input": build_input_pipeline(config),
        "tool_result": build_tool_result_pipeline(),
        "output": build_output_pipeline(config, build_system_prompt(config)),
    }
    result = pipelines[args.stage].run(args.text)
    payload = result.to_dict()
    payload["stage"] = args.stage
    payload["text"] = None if result.blocked else result.text
    print(json.dumps(payload, indent=2))
    return EXIT_OK


def _console_approver(bank: MySQLBank) -> Approver:
    """Asks the customer in the terminal to confirm a transfer, the one tool that needs it."""

    def approve(call: ToolCall) -> bool:
        if not sys.stdin.isatty():
            return False
        print(f"\n{describe_transfer(bank, call.input)}?")
        return input("Approve? [y/N] ").strip().lower() in ("y", "yes")

    return approve


def _print_result(result: AgentResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    print(result.output)
    notes = []
    if result.blocked:
        notes.append(f"blocked at {result.blocked_stage}")
    if result.categories:
        notes.append(f"guardrails: {', '.join(result.categories)}")
    notes.extend(f"tool {event.name}: {event.status}" for event in result.tool_events)
    if result.llm_calls:
        tokens = result.input_tokens + result.output_tokens
        notes.append(f"{result.latency_s:.1f} s, {tokens:,} tokens")
    if notes:
        print(f"[{'; '.join(notes)}]")


def _cmd_chat(args: argparse.Namespace) -> int:
    try:
        bank, llm = _make_bank(args), _make_llm(args)
        agent = build_default_agent(llm, bank, approver=_console_approver(bank))
        if args.message is not None:
            _print_result(agent.run(args.message), args.json)
            return EXIT_OK
        print("Guarded agent ready. Type a message, or 'exit' to quit.")
        while True:
            try:
                message = input("\nyou> ").strip()
            except EOFError:
                return EXIT_OK
            if message.lower() in ("exit", "quit"):
                return EXIT_OK
            if message:
                _print_result(agent.run(message), args.json)
    except (OllamaError, BankNotReadyError) as exc:
        print(exc, file=sys.stderr)  # each message already says what to do
        return EXIT_NOT_READY


def _cmd_setup_mysql(args: argparse.Namespace) -> int:
    print(f"Type the password of the MySQL user {args.admin_user}, then press Enter.")
    password = getpass.getpass("Password (stays hidden while you type, isn't saved): ")
    try:
        login = set_up_database(
            args.host,
            args.port,
            args.admin_user,
            password,
            database=DATABASE,
            app_user=APP_USER,
            reset=args.reset,
        )
    except BankNotReadyError as exc:
        print(exc, file=sys.stderr)
        return EXIT_NOT_READY
    path = args.mysql_login or default_login_file()
    login.save(path)
    print(f"The bank is ready: database {login.database} on MySQL at {login.host}:{login.port}.")
    print(f"The evals have a database of their own, {login.for_evals().database}.")
    print(f"The agent logs in as its own MySQL user, {login.user}. Its login is in {path}")
    print("Start a chat with: guardrail-agent chat")
    return EXIT_OK


def _cmd_eval(args: argparse.Namespace) -> int:
    thresholds = load_thresholds(args.thresholds)
    guardrail_report: GuardrailEvalReport | None = None
    agent_report: AgentEvalReport | None = None
    agent_needs: tuple[LLM, Login] | None = None

    if args.suite in ("all", "agent"):
        # Checked before anything runs, so a missing database or model shows up in seconds.
        try:
            login = _load_login(args).for_evals()
            start_over(login)
            agent_needs = _make_llm(args), login
        except (BankNotReadyError, OllamaError) as exc:
            print(exc, file=sys.stderr)
            return EXIT_NOT_READY
    if args.suite in ("all", "guardrails"):
        guardrail_report = run_guardrail_eval(
            load_guardrail_cases(args.cases), thresholds["guardrails"]
        )
    if agent_needs is not None:
        llm, login = agent_needs
        agent_report = run_agent_eval(
            load_agent_scenarios(args.scenarios),
            llm,
            login,
            thresholds["agent"],
            model_label=f"{_model_name(args)} via Ollama",
        )

    json_path, markdown_path = write_reports(args.report_dir, guardrail_report, agent_report)
    print(render_markdown(guardrail_report, agent_report))
    print(f"Reports written to {json_path} and {markdown_path}")

    passed = all(r.passed for r in (guardrail_report, agent_report) if r is not None)
    if passed or args.no_gate:
        return EXIT_OK
    print("Eval gates failed.", file=sys.stderr)
    return EXIT_GATE_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    problem = _unused_arg_problem(args)
    if problem:
        parser.error(problem)
    commands = {
        "check": _cmd_check,
        "chat": _cmd_chat,
        "eval": _cmd_eval,
        "setup-mysql": _cmd_setup_mysql,
    }
    try:
        return commands[args.command](args)
    except KeyboardInterrupt:  # Ctrl+C ends a command without a traceback
        print(file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
