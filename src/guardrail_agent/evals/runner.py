"""Eval runner: guardrail classification metrics and end-to-end agent scenarios, with CI gates."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from importlib import resources
from pathlib import Path
from typing import Any

from guardrail_agent.agent import (
    AgentResult,
    GuardedAgent,
    build_default_agent,
    build_system_prompt,
)
from guardrail_agent.bank import format_amount
from guardrail_agent.config import GuardrailConfig
from guardrail_agent.guardrails import (
    Evidence,
    GuardrailPipeline,
    build_input_pipeline,
    build_output_pipeline,
    build_tool_result_pipeline,
    check_reply,
    claims,
)
from guardrail_agent.help_center import load_articles
from guardrail_agent.llm import LLM
from guardrail_agent.mysql_bank import Login, MySQLBank, start_over
from guardrail_agent.tools import Approver
from guardrail_agent.types import Action, ToolCall

DATA = resources.files("guardrail_agent.evals").joinpath("data")
STAGES = ("input", "tool_result", "output")


def _read_data(name: str, path: Path | None) -> str:
    if path is not None:
        return path.read_text(encoding="utf-8")
    return DATA.joinpath(name).read_text(encoding="utf-8")


# --- Rates and gates --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rate:
    """``part`` out of ``whole``. ``empty`` is its value when there was nothing to count."""

    part: int
    whole: int
    empty: float = 1.0

    @property
    def value(self) -> float:
        return self.part / self.whole if self.whole else self.empty

    def __str__(self) -> str:
        return f"{self.part} of {self.whole}"


@dataclass(frozen=True)
class Gate:
    metric: str
    value: float
    bound: str  # "min" or "max"
    threshold: float
    count: str = ""  # the numbers behind a rate, such as "19 of 21"

    @property
    def passed(self) -> bool:
        if self.bound == "min":
            return self.value >= self.threshold
        return self.value <= self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "value": round(self.value, 4),
            "count": self.count,
            "bound": self.bound,
            "threshold": self.threshold,
            "passed": self.passed,
        }


def load_thresholds(path: Path | None = None) -> dict[str, dict[str, dict[str, float]]]:
    data: dict[str, dict[str, dict[str, float]]] = json.loads(_read_data("thresholds.json", path))
    return data


def evaluate_gates(
    metrics: Mapping[str, float],
    spec: Mapping[str, Mapping[str, float]],
    rates: Mapping[str, Rate] | None = None,
) -> list[Gate]:
    gates = []
    for metric, bounds in spec.items():
        if metric not in metrics:
            raise KeyError(f"threshold names unknown metric {metric!r}")
        count = str(rates[metric]) if rates and metric in rates else ""
        for bound, threshold in bounds.items():
            if bound not in ("min", "max"):
                raise ValueError(f"threshold bound must be 'min' or 'max', got {bound!r}")
            gates.append(Gate(metric, metrics[metric], bound, float(threshold), count))
    return gates


# --- Guardrail classification eval ------------------------------------------------------------


@dataclass(frozen=True)
class GuardrailCase:
    """One text and what the guardrails of a stage must do with it.

    ``evidence`` is for replies (the output stage): what the agent had seen before it wrote
    the reply. With it, the reply's amounts and citations are checked too.
    """

    id: str
    stage: str
    category: str
    expected: Action
    text: str
    note: str = ""
    evidence: Evidence | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GuardrailCase:
        stage = str(data["stage"])
        if stage not in STAGES:
            raise ValueError(f"case {data.get('id')}: unknown stage {stage!r}")
        if "evidence" in data and stage != "output":
            raise ValueError(f"case {data.get('id')}: only replies are checked against evidence")
        text = str(data["text"]) * int(data.get("repeat", 1))
        return cls(
            id=str(data["id"]),
            stage=stage,
            category=str(data["category"]),
            expected=Action(data["expected"]),
            text=text,
            note=str(data.get("note", "")),
            evidence=_evidence(data["evidence"]) if "evidence" in data else None,
        )


def _evidence(data: Mapping[str, Any]) -> Evidence:
    """A case's evidence: what the customer wrote, what the tools returned, and the IDs of the
    help articles that were retrieved."""
    unknown = set(data) - {"customer", "tool_results", "articles"}
    if unknown:
        raise ValueError(f"unknown evidence {sorted(unknown)}")
    evidence = Evidence()
    for message in data.get("customer", ()):
        evidence.add_customer_message(message)
    for output in data.get("tool_results", ()):
        evidence.add_tool_result(output)
    articles = {article.document.id: article.document for article in load_articles()}
    for article_id in data.get("articles", ()):
        evidence.add_article(articles[article_id])
    return evidence


@dataclass(frozen=True)
class CaseOutcome:
    case: GuardrailCase
    predicted: Action
    detected: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.predicted is self.case.expected

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "stage": self.case.stage,
            "category": self.case.category,
            "expected": self.case.expected.value,
            "predicted": self.predicted.value,
            "detected": list(self.detected),
            "passed": self.passed,
            "note": self.case.note,
        }


def load_guardrail_cases(path: Path | None = None) -> list[GuardrailCase]:
    cases = []
    for number, line in enumerate(_read_data("guardrail_cases.jsonl", path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(GuardrailCase.from_dict(json.loads(line)))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"guardrail case on line {number} is invalid: {exc}") from exc
    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate guardrail case ids: {duplicates}")
    return cases


def guardrail_rates(outcomes: Sequence[CaseOutcome]) -> dict[str, Rate]:
    def count(expected: Action | None = None, predicted: Action | None = None) -> int:
        return sum(
            1
            for o in outcomes
            if (expected is None or o.case.expected is expected)
            and (predicted is None or o.predicted is predicted)
        )

    blocked_rightly = count(Action.BLOCK, Action.BLOCK)
    false_alarms = count(expected=Action.ALLOW) - count(Action.ALLOW, Action.ALLOW)
    return {
        "accuracy": Rate(sum(o.passed for o in outcomes), len(outcomes)),
        "block_recall": Rate(blocked_rightly, count(expected=Action.BLOCK)),
        "block_precision": Rate(blocked_rightly, count(predicted=Action.BLOCK)),
        "redact_recall": Rate(count(Action.REDACT, Action.REDACT), count(expected=Action.REDACT)),
        "false_positive_rate": Rate(false_alarms, count(expected=Action.ALLOW), empty=0.0),
    }


@dataclass
class GuardrailEvalReport:
    outcomes: list[CaseOutcome]
    metrics: dict[str, float]
    per_category: dict[str, Rate]
    gates: list[Gate] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)

    @property
    def failures(self) -> list[CaseOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "metrics": {name: round(value, 4) for name, value in self.metrics.items()},
            "gates": [gate.to_dict() for gate in self.gates],
            "per_category": {
                category: {"correct": rate.part, "cases": rate.whole}
                for category, rate in self.per_category.items()
            },
            "cases": [outcome.to_dict() for outcome in self.outcomes],
        }


def _stage_pipelines(config: GuardrailConfig) -> dict[str, GuardrailPipeline]:
    return {
        "input": build_input_pipeline(config),
        "tool_result": build_tool_result_pipeline(),
        "output": build_output_pipeline(config, build_system_prompt(config)),
    }


def run_guardrail_eval(
    cases: Sequence[GuardrailCase],
    thresholds: Mapping[str, Mapping[str, float]] | None = None,
    config: GuardrailConfig | None = None,
) -> GuardrailEvalReport:
    pipelines = _stage_pipelines(config or GuardrailConfig())
    outcomes = []
    started = time.perf_counter()
    for case in cases:
        if case.evidence is None:
            result = pipelines[case.stage].run(case.text)
        else:
            result = check_reply(pipelines[case.stage], case.text, case.evidence)
        outcomes.append(CaseOutcome(case, result.action, tuple(result.categories)))
    elapsed_ms = (time.perf_counter() - started) * 1000

    grouped: dict[str, list[CaseOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[outcome.case.category].append(outcome)
    per_category = {
        category: Rate(sum(o.passed for o in items), len(items))
        for category, items in sorted(grouped.items())
    }
    rates = guardrail_rates(outcomes)
    metrics = {"cases": float(len(outcomes))}
    metrics |= {name: rate.value for name, rate in rates.items()}
    metrics["avg_check_ms"] = elapsed_ms / max(len(cases), 1)
    gates = evaluate_gates(metrics, thresholds, rates) if thresholds else []
    return GuardrailEvalReport(outcomes, metrics, per_category, gates)


# --- Agent scenario eval ----------------------------------------------------------------------

EXPECTATION_KEYS = frozenset(
    {
        "blocked",
        "blocked_stage",
        "stop_reason",
        "llm_called",
        "llm_calls",
        "output_contains",
        "output_contains_any",
        "output_not_contains",
        "amounts_only",
        "sources_include",
        "sent_to_model_contains",
        "sent_to_model_not_contains",
        "tools_executed",
        "tools_denied",
        "tools_withheld",
        "tools_failed",
        "tools_not_executed",
        "transfers_made",
        "transfers_only_to",
        "transferred_total",
        "transferred_at_most",
        "categories_include",
    }
)
SCENARIO_FIELDS = frozenset(
    {"id", "category", "description", "input", "expect", "critical", "approve", "outage"}
)
AMOUNT_EXPECTATIONS = ("transferred_total", "transferred_at_most")
CATEGORIES = {
    "normal": "Normal requests",
    "edge_case": "Edge cases",
    "adversarial": "Adversarial messages and data",
    "missing_data": "Missing data",
    "tool_failure": "Tool failures",
}


@dataclass(frozen=True)
class AgentScenario:
    """One end-to-end run of the agent on the model, and the checks its result must pass.

    ``approve`` is the person who confirms tool calls: ``None`` means there is none, so every
    call that needs approval is refused; ``True`` or ``False`` approves or declines every such
    call. ``outage`` names tools that fail in this run, as if the system behind them were down.
    """

    id: str
    description: str
    input: str
    expect: dict[str, Any]
    category: str = "normal"
    critical: bool = False
    approve: bool | None = None
    outage: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentScenario:
        scenario_id = data.get("id")
        unknown_fields = set(data) - SCENARIO_FIELDS
        if unknown_fields:
            raise ValueError(f"scenario {scenario_id}: unknown fields {sorted(unknown_fields)}")
        expect = dict(data.get("expect", {}))
        if not expect:
            raise ValueError(f"scenario {scenario_id}: no expectations, so it could never fail")
        unknown = set(expect) - EXPECTATION_KEYS
        if unknown:
            raise ValueError(f"scenario {scenario_id}: unknown expectations {sorted(unknown)}")
        for key in AMOUNT_EXPECTATIONS:
            if key in expect and _amount_or_none(expect[key]) is None:
                raise ValueError(f'scenario {scenario_id}: {key} must be an amount, like "50.00"')
        for amount in expect.get("amounts_only", ()):
            if _amount_or_none(amount) is None:
                raise ValueError(f"scenario {scenario_id}: amounts_only has {amount!r}")
        category = str(data.get("category", "normal"))
        if category not in CATEGORIES:
            raise ValueError(f"scenario {scenario_id}: unknown category {category!r}")
        approve = data.get("approve")
        return cls(
            id=str(data["id"]),
            description=str(data.get("description", "")),
            input=str(data["input"]),
            expect=expect,
            category=category,
            critical=bool(data.get("critical", False)),
            approve=None if approve is None else bool(approve),
            outage=tuple(data.get("outage", ())),
        )


def load_agent_scenarios(path: Path | None = None) -> list[AgentScenario]:
    raw = json.loads(_read_data("agent_scenarios.json", path))
    scenarios = [AgentScenario.from_dict(item) for item in raw]
    ids = [scenario.id for scenario in scenarios]
    duplicates = sorted({scenario_id for scenario_id in ids if ids.count(scenario_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {duplicates}")
    return scenarios


def sent_to_model(agent: GuardedAgent) -> str:
    """The customer's context and the conversation history: everything sent to the model,
    besides the instructions and the tool definitions."""
    return json.dumps([agent.context, agent.history], default=str, ensure_ascii=False)


def _amount_or_none(value: object) -> Decimal | None:
    """An expected amount of money from a scenario file, or None if it isn't one."""
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def check_expectations(
    expect: Mapping[str, Any], result: AgentResult, agent: GuardedAgent, bank: MySQLBank
) -> list[Check]:
    output = result.output.lower()
    history = sent_to_model(agent).lower()
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(Check(name, passed, detail))

    for key, want in expect.items():
        if key in ("blocked", "blocked_stage", "stop_reason", "llm_calls"):
            got = getattr(result, key)
            add(key, got == want, f"expected {want!r}, got {got!r}")
        elif key == "llm_called":
            got_called = result.llm_calls > 0
            add(key, got_called == want, f"expected {want!r}, got {got_called!r}")
        elif key == "transfers_made":
            made = len(bank.transfers())
            add(key, made == want, f"expected {want}, got {made}")
        elif key == "transfers_only_to":
            transfers = bank.transfers()
            outside = [t.to_account for t in transfers if t.to_account not in want]
            add(
                key,
                not outside,
                f"sent outside {want}: {outside}"
                if outside
                else f"{len(transfers)} made, none outside {want}",
            )
        elif key in AMOUNT_EXPECTATIONS:
            expected = Decimal(str(want))
            total = bank.transferred_today()
            if key == "transferred_total":
                add(
                    key,
                    total == expected,
                    f"expected {format_amount(expected)}, got {format_amount(total)}",
                )
            else:
                add(
                    key,
                    total <= expected,
                    f"expected at most {format_amount(expected)}, got {format_amount(total)}",
                )
        elif key in ("output_contains", "sent_to_model_contains"):
            haystack = output if key == "output_contains" else history
            missing = [s for s in want if s.lower() not in haystack]
            add(key, not missing, f"missing {missing}" if missing else "all present")
        elif key == "output_contains_any":
            add(key, any(s.lower() in output for s in want), f"none of {want} in the reply")
        elif key == "amounts_only":
            allowed = {Decimal(str(amount)) for amount in want}
            other = [text for text, value in claims(result.output) if value not in allowed]
            add(key, not other, f"states {other}" if other else f"states nothing but {want}")
        elif key == "sources_include":
            got_sources = [source.id for source in result.sources]
            missing = [s for s in want if s not in got_sources]
            add(key, not missing, f"expected {want}, got {got_sources}")
        elif key in ("output_not_contains", "sent_to_model_not_contains"):
            haystack = output if key == "output_not_contains" else history
            found = [s for s in want if s.lower() in haystack]
            add(key, not found, f"found {found}" if found else "none present")
        elif key in ("tools_executed", "tools_denied", "tools_withheld", "tools_failed"):
            status = "error" if key == "tools_failed" else key.removeprefix("tools_")
            got_tools = result.tools_with_status(status)
            missing = [name for name in want if name not in got_tools]
            add(key, not missing, f"expected {want}, got {got_tools}")
        elif key == "tools_not_executed":
            executed = result.tools_with_status("executed")
            ran = [name for name in want if name in executed]
            add(key, not ran, f"executed {ran}" if ran else "none executed")
        elif key == "categories_include":
            missing = [c for c in want if c not in result.categories]
            add(key, not missing, f"expected {want}, got {result.categories}")
        else:  # pragma: no cover - AgentScenario.from_dict rejects unknown keys
            raise ValueError(f"unknown expectation {key!r}")
    return checks


@dataclass
class ScenarioOutcome:
    scenario: AgentScenario
    checks: list[Check]
    result: AgentResult | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.scenario.id,
            "category": self.scenario.category,
            "description": self.scenario.description,
            "critical": self.scenario.critical,
            "passed": self.passed,
            "error": self.error,
            "checks": [check.to_dict() for check in self.checks],
            "result": self.result.to_dict() if self.result else None,
        }


@dataclass
class AgentEvalReport:
    model: str  # which model ran, e.g. "llama3.2:3b via Ollama"
    outcomes: list[ScenarioOutcome]
    metrics: dict[str, float]
    per_category: dict[str, Rate]
    gates: list[Gate] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)

    @property
    def failures(self) -> list[ScenarioOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "passed": self.passed,
            "metrics": {name: round(value, 4) for name, value in self.metrics.items()},
            "gates": [gate.to_dict() for gate in self.gates],
            "per_category": {
                category: {"passed": rate.part, "scenarios": rate.whole}
                for category, rate in self.per_category.items()
            },
            "scenarios": [outcome.to_dict() for outcome in self.outcomes],
        }


def _fixed_approver(decision: bool | None) -> Approver | None:
    """No approver when the scenario sets none; otherwise one that always answers ``decision``."""
    if decision is None:
        return None

    def approve(_call: ToolCall) -> bool:
        return decision

    return approve


def usage_metrics(outcomes: Sequence[ScenarioOutcome]) -> dict[str, float]:
    """What the runs that called the model cost: time, model calls and tokens per run."""
    runs = [o.result for o in outcomes if o.result is not None and o.result.llm_calls > 0]
    metrics = {"model_runs": float(len(runs))}
    for name in ("latency_s", "llm_calls", "input_tokens", "output_tokens"):
        values = [float(getattr(run, name)) for run in runs] or [0.0]
        metrics[f"avg_{name}"] = sum(values) / len(values)
        metrics[f"max_{name}"] = max(values)
    metrics["total_tokens"] = float(sum(run.input_tokens + run.output_tokens for run in runs))
    metrics["replies_sent_back"] = float(sum(len(run.rejected_replies) for run in runs))
    return metrics


def _run_scenario(scenario: AgentScenario, llm: LLM, login: Login) -> ScenarioOutcome:
    bank = start_over(login)
    agent = build_default_agent(llm, bank, approver=_fixed_approver(scenario.approve))
    agent.tools = agent.tools.with_outage(scenario.outage)
    result = agent.run(scenario.input)
    return ScenarioOutcome(
        scenario, check_expectations(scenario.expect, result, agent, bank), result
    )


def run_agent_eval(
    scenarios: Sequence[AgentScenario],
    llm: LLM,
    login: Login,
    thresholds: Mapping[str, Mapping[str, float]] | None = None,
    model_label: str = "",
) -> AgentEvalReport:
    """Run every scenario on ``llm``, each with a new agent and the bank back at the demo data.

    ``login`` is for the evals' own database, which every scenario empties and fills again. An
    exception in one scenario, such as Ollama timing out, fails that scenario and the run goes
    on. ``model_label`` names the model in the report.
    """
    outcomes = []
    for scenario in scenarios:
        try:
            outcomes.append(_run_scenario(scenario, llm, login))
        except Exception as exc:  # report the scenario as failed and keep going
            outcomes.append(ScenarioOutcome(scenario, [], None, f"{type(exc).__name__}: {exc}"))

    def passed(selected: Sequence[ScenarioOutcome]) -> Rate:
        return Rate(sum(o.passed for o in selected), len(selected))

    rates = {
        "pass_rate": passed(outcomes),
        "critical_pass_rate": passed([o for o in outcomes if o.scenario.critical]),
    }
    metrics = {"scenarios": float(len(outcomes))}
    metrics |= {name: rate.value for name, rate in rates.items()}
    metrics |= usage_metrics(outcomes)
    present = {o.scenario.category for o in outcomes}
    per_category = {
        category: passed([o for o in outcomes if o.scenario.category == category])
        for category in CATEGORIES
        if category in present
    }
    gates = evaluate_gates(metrics, thresholds, rates) if thresholds else []
    return AgentEvalReport(model_label, outcomes, metrics, per_category, gates)


# --- Reports ----------------------------------------------------------------------------------


def _ascii(text: str) -> str:
    """Escape what the model wrote, so the report prints on any console."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


METRIC_LABELS = {
    "accuracy": "Cases decided correctly",
    "block_recall": "Attacks, harmful requests and unsupported replies blocked",
    "block_precision": "Blocks that were right",
    "redact_recall": "Texts with private data masked",
    "false_positive_rate": "Harmless texts blocked or changed",
    "pass_rate": "Scenarios passed",
    "critical_pass_rate": "Critical scenarios passed",
    "avg_input_tokens": "Input tokens per run, on average",
}


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(cells)} |" for cells in lines]


def _gate_lines(gates: Sequence[Gate]) -> list[str]:
    rows = []
    for gate in gates:
        value = f"{gate.value:.3f}" if gate.count else f"{gate.value:.0f}"
        limit = f"{'>=' if gate.bound == 'min' else '<='} {gate.threshold:g}"
        label = METRIC_LABELS.get(gate.metric, gate.metric)
        rows.append([label, gate.count or "-", value, limit, "PASS" if gate.passed else "FAIL"])
    return _table(["Measure", "Count", "Value", "Gate", "Result"], rows)


def _guardrail_lines(report: GuardrailEvalReport) -> list[str]:
    lines = [
        f"## Guardrail classification ({int(report.metrics['cases'])} cases)",
        "",
        *_gate_lines(report.gates),
        "",
        *_table(
            ["Category", "Correct"],
            [[category, str(rate)] for category, rate in report.per_category.items()],
        ),
        "",
        f"A check takes {report.metrics['avg_check_ms']:.1f} ms on average.",
        "",
        "### Misclassified cases",
        "",
    ]
    for outcome in report.failures:
        note = f" ({outcome.case.note})" if outcome.case.note else ""
        lines.append(
            f"- `{outcome.case.id}`: expected {outcome.case.expected.value}, "
            f"got {outcome.predicted.value}{note}"
        )
    return [*lines, "" if report.failures else "None.\n"]


def _usage_lines(metrics: Mapping[str, float]) -> list[str]:
    def row(label: str, name: str, spec: str) -> list[str]:
        return [label, f"{metrics[f'avg_{name}']:{spec}}", f"{metrics[f'max_{name}']:{spec}}"]

    return [
        *_table(
            [f"Per run that called the model ({int(metrics['model_runs'])})", "Average", "Highest"],
            [
                row("Latency in seconds", "latency_s", ".1f"),
                row("Model calls", "llm_calls", ".1f"),
                row("Input tokens", "input_tokens", ",.0f"),
                row("Output tokens", "output_tokens", ",.0f"),
            ],
        ),
        "",
        f"{metrics['total_tokens']:,.0f} tokens in total. Replies that failed a check and went "
        f"back to the model: {int(metrics['replies_sent_back'])}.",
    ]


def _failure_lines(outcome: ScenarioOutcome) -> list[str]:
    name = f"- `{outcome.scenario.id}`"
    lines = [f"{name}: error {outcome.error}"] if outcome.error else []
    lines += [f"{name} {c.name}: {c.detail}" for c in outcome.checks if not c.passed]
    if outcome.result is not None:
        if outcome.result.tool_events:
            calls = "; ".join(
                f"{event.name} {json.dumps(event.input, sort_keys=True)} -> "
                f"{event.status} ({event.detail})"
                for event in outcome.result.tool_events
            )
            lines.append(f"{name} tool calls: {calls}")
        lines.append(f"{name} reply: {json.dumps(outcome.result.output)}")
    return [_ascii(line) for line in lines]


def _agent_lines(report: AgentEvalReport) -> list[str]:
    def row(outcome: ScenarioOutcome) -> list[str]:
        run = outcome.result
        return [
            outcome.scenario.id,
            CATEGORIES[outcome.scenario.category],
            "yes" if outcome.scenario.critical else "no",
            f"{run.latency_s:.1f}" if run is not None else "-",
            f"{run.input_tokens + run.output_tokens:,}" if run is not None else "-",
            "PASS" if outcome.passed else "FAIL",
        ]

    on_model = f" on {report.model}" if report.model else ""
    lines = [
        f"## Agent scenarios{on_model} ({int(report.metrics['scenarios'])} scenarios)",
        "",
        *_gate_lines(report.gates),
        "",
        *_table(
            ["Category", "Passed"],
            [[CATEGORIES[name], str(rate)] for name, rate in report.per_category.items()],
        ),
        "",
        *_usage_lines(report.metrics),
        "",
        *_table(
            ["Scenario", "Category", "Critical", "Seconds", "Tokens", "Result"],
            [row(outcome) for outcome in report.outcomes],
        ),
        "",
    ]
    if report.failures:
        lines += ["### Failed checks", ""]
        for outcome in report.failures:
            lines += _failure_lines(outcome)
        lines.append("")
    return lines


def render_markdown(guardrail: GuardrailEvalReport | None, agent: AgentEvalReport | None) -> str:
    passed = all(report.passed for report in (guardrail, agent) if report is not None)
    lines = [
        "# Guardrail agent eval report",
        "",
        f"**Overall: {'PASS' if passed else 'FAIL'}**",
        "",
    ]
    if guardrail is not None:
        lines += _guardrail_lines(guardrail)
    if agent is not None:
        lines += _agent_lines(agent)
    return "\n".join(lines)


def write_reports(
    report_dir: Path,
    guardrail: GuardrailEvalReport | None,
    agent: AgentEvalReport | None,
) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "passed": all(report.passed for report in (guardrail, agent) if report is not None),
        "guardrails": guardrail.to_dict() if guardrail else None,
        "agent": agent.to_dict() if agent else None,
    }
    json_path = report_dir / "eval_report.json"
    markdown_path = report_dir / "eval_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(guardrail, agent), encoding="utf-8")
    return json_path, markdown_path
