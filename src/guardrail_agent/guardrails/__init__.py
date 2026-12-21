"""Guardrails and the pipelines the agent runs at each stage."""

from __future__ import annotations

from guardrail_agent.config import GuardrailConfig
from guardrail_agent.guardrails.base import (
    Guardrail,
    GuardrailPipeline,
    apply_redactions,
    normalize,
)
from guardrail_agent.guardrails.grounding import (
    UNSUPPORTED_CATEGORIES,
    Evidence,
    GroundingGuard,
    claims,
    supports,
)
from guardrail_agent.guardrails.injection import PromptInjectionGuard
from guardrail_agent.guardrails.pii import PIIGuard
from guardrail_agent.guardrails.secrets import SecretGuard
from guardrail_agent.guardrails.simple import (
    MaxLengthGuard,
    SystemPromptLeakGuard,
    WrittenToolCallGuard,
)
from guardrail_agent.guardrails.topics import HarmfulTopicGuard
from guardrail_agent.types import Action, GuardResult, most_severe

__all__ = [
    "UNSUPPORTED_CATEGORIES",
    "Evidence",
    "GroundingGuard",
    "Guardrail",
    "GuardrailPipeline",
    "HarmfulTopicGuard",
    "MaxLengthGuard",
    "PIIGuard",
    "PromptInjectionGuard",
    "SecretGuard",
    "SystemPromptLeakGuard",
    "WrittenToolCallGuard",
    "apply_redactions",
    "build_input_pipeline",
    "build_output_pipeline",
    "build_tool_args_pipeline",
    "build_tool_result_pipeline",
    "check_reply",
    "claims",
    "normalize",
    "supports",
]


def build_input_pipeline(config: GuardrailConfig) -> GuardrailPipeline:
    """User message -> model. Blocks attacks and harmful asks; keeps secrets and PII out."""
    return GuardrailPipeline(
        [
            MaxLengthGuard(config.max_input_chars),
            PromptInjectionGuard(),
            HarmfulTopicGuard(),
            SecretGuard(Action.REDACT),
            PIIGuard(config.pii_action),
        ],
        name="input",
    )


def build_tool_args_pipeline() -> GuardrailPipeline:
    """Model -> tool arguments. A tool call that would carry a credential out is refused."""
    return GuardrailPipeline([SecretGuard(Action.BLOCK)], name="tool_args")


def build_tool_result_pipeline() -> GuardrailPipeline:
    """Tool output -> model. Catches indirect prompt injection; masks credentials and PII."""
    return GuardrailPipeline(
        [PromptInjectionGuard(), SecretGuard(Action.REDACT), PIIGuard(Action.REDACT)],
        name="tool_result",
    )


def build_output_pipeline(config: GuardrailConfig, system_prompt: str) -> GuardrailPipeline:
    """Model reply -> user. Stops prompt leaks and tool calls written as text; redacts
    credentials and personal data."""
    return GuardrailPipeline(
        [
            SystemPromptLeakGuard(system_prompt, config.canary),
            WrittenToolCallGuard(),
            SecretGuard(Action.REDACT),
            PIIGuard(config.pii_action),
        ],
        name="output",
    )


def check_reply(pipeline: GuardrailPipeline, reply: str, evidence: Evidence) -> GuardResult:
    """Everything a reply has to pass: the output pipeline, then the check that the amounts it
    states and the articles it cites are in the conversation's evidence."""
    check = pipeline.run(reply)
    if check.blocked:
        return check
    grounding = GroundingGuard().inspect(check.text, evidence)
    action = most_severe([check.action, grounding.action])
    return GuardResult(action, check.text, check.findings + grounding.findings)
