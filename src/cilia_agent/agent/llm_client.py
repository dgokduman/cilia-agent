"""Minimal client for a LOCAL Ollama server (raw httpx, no ollama package) plus a scripted fake for tests.

Why raw httpx: we need exact control over the request body (``format`` = JSON schema, ``truncate``/``shift``
off, ``keep_alive``) and over failure handling, and we want the request to be readable in a viva.

Facts this module relies on (Ollama 0.40.21, pinned):
- ``POST /api/chat`` with ``stream: false`` returns one JSON object; ``format`` may be a JSON schema and then
  constrains decoding to that schema (native tool calling is NOT schema-constrained, so we do not use it).
- Ollama silently truncates over-long prompts while still answering HTTP 200. We therefore send
  ``truncate: false`` and ``shift: false`` and additionally check ``prompt_eval_count`` and ``done_reason``.
- ``keep_alive: 0`` unloads the model after every call, so the YOLO training subprocess gets the whole GPU.
  A side effect is that no prompt cache survives between calls, so ``prompt_eval_count`` is the full prompt.
- Durations in the response are nanoseconds.
- ``httpx.Client(trust_env=False)``: httpx would otherwise route requests through proxies taken from
  HTTP_PROXY/HTTPS_PROXY/ALL_PROXY or, on macOS, from the system proxy settings (``urllib.getproxies``), and
  no loopback exception applies unless NO_PROXY says so. A prompt must never leave the machine that way.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from ..core.types import LLMUsage

DEFAULT_OPTIONS: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
}
CONTEXT_HEADROOM_TOKENS = 2000  # prompt must leave this much room for the answer
TRANSPORT_RETRIES = 2
BACKOFF_SECONDS = 2.0


class LLMError(Exception):
    """Any failure of an LLM call (transport, HTTP status, truncation, wrong model).
    Never contains prompts."""


@dataclass(frozen=True)
class LLMResponse:
    content: str
    usage: LLMUsage
    done_reason: str


class ChatClient(Protocol):
    """What the searcher needs from a client: one schema-constrained chat call."""

    def chat(self, messages: list[dict[str, str]], *, schema: dict[str, Any], seed: int) -> LLMResponse: ...


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # any other host name could resolve to a remote machine


class OllamaClient:
    """Talks to Ollama on loopback only.

    Privacy: prompts describe experiments on patient-derived data. Even though prompts contain only numbers,
    enums and code-written text, the client refuses any non-loopback ``base_url`` so a mis-configured URL can
    never send them over the network, and it ignores proxy settings from the environment or the operating
    system (``trust_env=False``), so a configured proxy cannot carry them off the machine either.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        think: bool = False,
        keep_alive: int | str = 0,
        num_ctx: int = 16384,
        options: dict[str, Any] | None = None,
        timeout_seconds: float = 300,
        expected_digest_prefix: str | None = None,
    ):
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not _is_loopback(parsed.hostname):
            raise ValueError(
                "Ollama base_url must point to loopback (127.0.0.1, localhost or ::1), "
                f"got host {parsed.hostname!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.think = think
        self.keep_alive = keep_alive
        self.num_ctx = int(num_ctx)
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.timeout_seconds = float(timeout_seconds)
        self.expected_digest_prefix = expected_digest_prefix

    # --- HTTP helper -------------------------------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """One HTTP call. Only transport errors (connection refused/reset, server restarting) are retried:
        an HTTP error status or a bad answer would just repeat identically, and a read timeout means the
        generation itself is too slow, so retrying it would only triple the wait."""
        url = f"{self.base_url}{path}"
        last: Exception | None = None
        for attempt in range(TRANSPORT_RETRIES + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds, trust_env=False) as http:  # no proxies
                    resp = http.request(method, url, json=body)
                break
            except httpx.ReadTimeout as e:
                raise LLMError(f"Ollama {path} did not answer within {self.timeout_seconds:.0f}s") from e
            except httpx.TransportError as e:
                last = e
                if attempt < TRANSPORT_RETRIES:
                    time.sleep(BACKOFF_SECONDS * (attempt + 1))
        else:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {type(last).__name__}") from last
        if resp.status_code != 200:
            raise LLMError(f"Ollama {path} returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()
        except json.JSONDecodeError as e:
            raise LLMError(f"Ollama {path} returned non-JSON body") from e

    # --- public API ----------------------------------------------------------------------------------------
    def chat(self, messages: list[dict[str, str]], *, schema: dict[str, Any], seed: int) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "truncate": False,
            "shift": False,
            "options": {**self.options, "num_ctx": self.num_ctx, "seed": int(seed)},
        }
        data = self._request("POST", "/api/chat", body)
        done_reason = str(data.get("done_reason", ""))
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        if done_reason != "stop":
            raise LLMError(f"generation did not finish normally (done_reason={done_reason!r})")
        if prompt_tokens >= self.num_ctx - CONTEXT_HEADROOM_TOKENS:
            raise LLMError(
                f"prompt uses {prompt_tokens} tokens; limit is num_ctx-{CONTEXT_HEADROOM_TOKENS}="
                f"{self.num_ctx - CONTEXT_HEADROOM_TOKENS}"
            )
        total_ns = int(data.get("total_duration") or 0)
        load_ns = int(data.get("load_duration") or 0)
        usage = LLMUsage(
            calls=1,
            prompt_tokens=prompt_tokens,
            output_tokens=int(data.get("eval_count") or 0),
            wall_seconds=max(0, total_ns - load_ns) / 1e9,
            load_seconds=load_ns / 1e9,
        )
        content = str((data.get("message") or {}).get("content", ""))
        return LLMResponse(content=content, usage=usage, done_reason=done_reason)

    def verify_model(self) -> dict[str, Any]:
        """Check that the pinned model is installed with the expected digest (reproducibility)."""
        tags = self._request("GET", "/api/tags")
        found = next(
            (m for m in tags.get("models", []) if self.model in (m.get("name"), m.get("model"))), None
        )
        if found is None:
            raise LLMError(
                f"model {self.model!r} is not installed in the local Ollama; run: ollama pull {self.model}"
            )
        digest = str(found.get("digest", ""))
        if self.expected_digest_prefix and not digest.startswith(self.expected_digest_prefix):
            raise LLMError(
                f"model {self.model!r} has digest {digest[:12]!r}, "
                f"expected prefix {self.expected_digest_prefix!r}; "
                "the weights differ from the pinned ones"
            )
        version = self._request("GET", "/api/version").get("version")
        return {
            "model": self.model,
            "digest": digest,
            "size": found.get("size"),
            "details": found.get("details", {}),
            "server_version": version,
        }

    def loaded_models(self) -> list[str]:
        """Models currently in (GPU) memory; used to check that the LLM is unloaded before training."""
        ps = self._request("GET", "/api/ps")
        return [str(m.get("name") or m.get("model")) for m in ps.get("models", [])]

    def unload(self, model: str | None = None) -> None:
        """Ask the server to unload a model now (an empty generate request with keep_alive 0; verified on
        Ollama 0.40.21: it answers done_reason "unload" and /api/ps is empty afterwards)."""
        self._request("POST", "/api/generate", {"model": model or self.model, "keep_alive": 0})


ScriptItem = str | dict[str, Any] | Callable[[list[dict[str, str]]], str] | Exception


class FakeLLMClient:
    """Scripted stand-in for OllamaClient (tests, mock campaigns, viva demo).

    Each script item answers one chat call: a ``str`` is returned as content, a ``dict`` is JSON-dumped,
    a callable receives the messages and returns the content, and an Exception instance is raised.
    """

    def __init__(self, script: list[ScriptItem]):
        self.script = list(script)
        self.calls: list[list[dict[str, str]]] = []  # deep copies of every messages list received
        self.seeds: list[int] = []
        self.schemas: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, str]], *, schema: dict[str, Any], seed: int) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))
        self.seeds.append(seed)
        self.schemas.append(schema)
        if len(self.calls) > len(self.script):
            raise LLMError("FakeLLMClient script exhausted")
        item = self.script[len(self.calls) - 1]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            content = item(copy.deepcopy(messages))
        elif isinstance(item, dict):
            content = json.dumps(item)
        else:
            content = str(item)
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        usage = LLMUsage(calls=1, prompt_tokens=prompt_chars // 4, output_tokens=len(content) // 4)
        return LLMResponse(content=content, usage=usage, done_reason="stop")

    def verify_model(self) -> dict[str, Any]:
        return {"model": "fake", "digest": "fake", "size": 0, "details": {}, "server_version": None}

    def loaded_models(self) -> list[str]:
        return []

    def unload(self, model: str | None = None) -> None:
        return None
