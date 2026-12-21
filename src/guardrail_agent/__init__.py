"""A bank support agent on a model served by Ollama, with input, tool and output guardrails."""

from __future__ import annotations

from guardrail_agent.agent import AgentResult, GuardedAgent, ToolEvent, build_default_agent
from guardrail_agent.config import GuardrailConfig
from guardrail_agent.llm import LLM, LLMError, LLMTurn
from guardrail_agent.mysql_bank import Login, MySQLBank
from guardrail_agent.ollama_backend import OllamaError, OllamaLLM
from guardrail_agent.types import Action, Finding, GuardResult, ToolCall

__version__ = "0.8.0"

__all__ = [
    "LLM",
    "Action",
    "AgentResult",
    "Finding",
    "GuardResult",
    "GuardedAgent",
    "GuardrailConfig",
    "LLMError",
    "LLMTurn",
    "Login",
    "MySQLBank",
    "OllamaError",
    "OllamaLLM",
    "ToolCall",
    "ToolEvent",
    "__version__",
    "build_default_agent",
]
