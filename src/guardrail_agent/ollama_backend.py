"""Run the agent on a model served by Ollama, such as Llama 3.2, using only the standard library.

The agent keeps its conversation as messages made of text, tool_use and tool_result blocks (see
``types.py``). This backend converts that history to Ollama's chat format on every request and
converts each reply back, so the guardrails, the tool policy and the evals stay independent of
the model.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from guardrail_agent.llm import LLMError, LLMTurn
from guardrail_agent.types import ContentBlock, Message, ToolCall, ToolSchema

DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_HOST = f"http://127.0.0.1:{DEFAULT_OLLAMA_PORT}"
# Without a GPU of at least 23 GiB (on a laptop CPU, for example), Ollama picks a 4096-token
# context and cuts longer prompts to fit, so the context size is always set explicitly.
DEFAULT_NUM_CTX = 8192
# Replies are far shorter. The limit ends one in which a small model keeps repeating itself, which
# would otherwise take minutes on a CPU.
DEFAULT_NUM_PREDICT = 512
DEFAULT_TIMEOUT = 300.0


class OllamaError(LLMError):
    """Ollama could not be reached or answered with an error. The message says what to do."""


def resolve_host(host: str | None = None) -> str:
    """The server URL: ``host``, else ``$OLLAMA_HOST``, else http://127.0.0.1:11434.

    As in Ollama's own client, a value without a scheme gets ``http://``, and then a value
    without a port gets 11434.
    """
    raw = host if host is not None else os.environ.get("OLLAMA_HOST", "")
    raw = raw.strip().rstrip("/")
    if not raw:
        return DEFAULT_OLLAMA_HOST
    if "://" in raw:
        return raw
    if raw.count(":") > 1 and not raw.startswith("["):  # a bare IPv6 address such as ::1
        raw = f"[{raw}]"
    if not raw.rsplit("]", 1)[-1].partition(":")[2]:
        raw = f"{raw}:{DEFAULT_OLLAMA_PORT}"
    return f"http://{raw}"


def _is_loopback(url: str) -> bool:
    hostname = urllib.parse.urlsplit(url).hostname or ""
    return hostname in ("localhost", "::1", "0.0.0.0") or hostname.startswith("127.")


def _get(data: Any, key: str) -> Any:
    """``data[key]``, or None when the key is missing or ``data`` isn't a dict."""
    return data.get(key) if isinstance(data, Mapping) else None


def to_ollama_messages(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Convert the agent's history to Ollama chat messages, with the system prompt first.

    ``tool_use`` blocks become ``tool_calls`` on the assistant message, and each ``tool_result``
    block becomes a ``tool`` message. Blocks of any other type are left out.
    """
    converted: list[dict[str, Any]] = [{"role": "system", "content": system}]
    tool_names: dict[str, str] = {}
    for message in messages:
        role = message["role"]
        content = message["content"]
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content:
            kind = _get(block, "type")
            if kind == "text":
                texts.append(str(_get(block, "text") or ""))
            elif kind == "tool_use":
                call_id, name = str(_get(block, "id")), str(_get(block, "name"))
                tool_names[call_id] = name
                arguments = dict(_get(block, "input") or {})
                tool_calls.append(
                    {"id": call_id, "function": {"name": name, "arguments": arguments}}
                )
            elif kind == "tool_result":
                call_id = str(_get(block, "tool_use_id"))
                tool_message = {
                    "role": "tool",
                    "content": str(_get(block, "content") or ""),
                    "tool_call_id": call_id,
                }
                if call_id in tool_names:
                    tool_message["tool_name"] = tool_names[call_id]
                converted.append(tool_message)
        if texts or tool_calls or role == "assistant":
            entry: dict[str, Any] = {"role": role, "content": "".join(texts)}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            converted.append(entry)
    return converted


def to_ollama_tools(tools: Iterable[ToolSchema]) -> list[dict[str, Any]]:
    """Convert the agent's tool definitions to Ollama's function tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def _arguments(raw: Any) -> dict[str, Any]:
    """Tool arguments as a dict.

    Ollama sends a JSON object. Anything else becomes ``{}``, which the tool policy and the
    tools then reject.
    """
    return dict(raw) if isinstance(raw, Mapping) else {}


def _error_detail(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text[:300]
    if isinstance(data, dict) and "error" in data:
        return str(data["error"])
    return text[:300]


class OllamaLLM:
    """A model served by Ollama (default: Llama 3.2 3B).

    ``temperature`` defaults to 0, so a run repeats on the same machine; results can still
    differ a little between machines.
    """

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        host: str | None = None,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
        temperature: float = 0.0,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.host = resolve_host(host)
        self.options: dict[str, Any] = {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": temperature,
        }
        self.timeout = timeout
        self._replies = 0
        # Like Ollama's own client, never send requests for this machine through a proxy.
        handlers = [urllib.request.ProxyHandler({})] if _is_loopback(self.host) else []
        self._opener = urllib.request.build_opener(*handlers)

    def check_ready(self) -> None:
        """Fail early with a fix if Ollama is down, or the model is missing or can't use tools."""
        # First a request without a body. For a path it doesn't serve, Ollama answers 404 and closes
        # the connection without reading the request body. Python sends a body after the headers,
        # so it can reach the closed connection, which then resets; on Windows the reset can throw
        # away the 404 before it is read. Without a body, a wrong address always gets the 404.
        self._request("/api/version")
        info = self._request("/api/show", {"model": self.model})
        capabilities = info.get("capabilities")
        if isinstance(capabilities, list) and "tools" not in capabilities:
            raise OllamaError(
                f"Model '{self.model}' can't call tools, and this agent needs them. "
                f"Use a model with tool support, such as {DEFAULT_OLLAMA_MODEL}."
            )

    def respond(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
    ) -> LLMTurn:
        data = self._request(
            "/api/chat",
            {
                "model": self.model,
                "messages": to_ollama_messages(system, messages),
                "tools": to_ollama_tools(tools),
                "stream": False,
                "options": dict(self.options),
            },
        )
        self._replies += 1
        return self._to_turn(data)

    def _to_turn(self, data: Mapping[str, Any]) -> LLMTurn:
        message = data.get("message")
        if not isinstance(message, Mapping):
            raise OllamaError("Ollama's reply had no message in it.")
        text = str(message.get("content") or "")
        content: list[ContentBlock] = []
        if text:
            content.append({"type": "text", "text": text})
        calls: list[ToolCall] = []
        for position, raw in enumerate(message.get("tool_calls") or ()):
            function = _get(raw, "function")
            if not isinstance(function, Mapping):
                continue
            # Recent Ollama versions send an id; older ones don't, so make a unique one.
            call_id = str(raw.get("id") or f"call_{self._replies}_{position}")
            name = str(function.get("name") or "")
            arguments = _arguments(function.get("arguments"))
            calls.append(ToolCall(call_id, name, arguments))
            content.append({"type": "tool_use", "id": call_id, "name": name, "input": arguments})

        done_reason = str(data.get("done_reason") or "stop")
        if done_reason == "stop":
            stop_reason = "tool_use" if calls else "end_turn"
        elif done_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = done_reason
        return LLMTurn(
            text,
            tuple(calls),
            stop_reason,
            content,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
        )

    def _request(self, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """GET ``path``, or POST ``body`` to it as JSON, and return the JSON reply."""
        if body is None:
            request = urllib.request.Request(f"{self.host}{path}", method="GET")
        else:
            request = urllib.request.Request(
                f"{self.host}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = _error_detail(exc.read()) or str(exc.reason)
            if exc.code == 404 and "model" in detail.lower():
                raise OllamaError(
                    f"Ollama says: {detail}. If the model isn't downloaded yet, run: "
                    f"ollama pull {self.model}"
                ) from exc
            if exc.code == 404:
                raise OllamaError(
                    f"{self.host}{path} was not found ({detail}). Check that the address in "
                    "--ollama-host or OLLAMA_HOST is an Ollama server."
                ) from exc
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Can't reach Ollama at {self.host} ({exc.reason}). Start it with "
                "`ollama serve`, or give its address with --ollama-host."
            ) from exc
        except TimeoutError as exc:
            raise OllamaError(f"Ollama didn't answer within {self.timeout:g} seconds.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise OllamaError(f"The connection to Ollama at {self.host} failed: {exc!r}") from exc

        try:
            data: object = json.loads(raw)
        except ValueError as exc:
            raise OllamaError(f"Ollama at {self.host} sent a reply that isn't JSON.") from exc
        if not isinstance(data, dict):
            raise OllamaError(f"Ollama at {self.host} sent an unexpected reply.")
        if "error" in data:
            raise OllamaError(f"Ollama error: {data['error']}")
        return data
