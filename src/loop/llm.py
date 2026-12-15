"""LLM seats for evals: native Anthropic, native OpenAI Responses, and a LiteLLM fallback.

Each route keeps the provider's own message list and replays model output verbatim
(thinking signatures, encrypted reasoning), appending only. Prompts carry no wall-clock
time, deadline, token or trial id, so the static prefix stays cacheable across trials.
Every model call is appended to `<trial_dir>/seats/<seat_id>/calls.jsonl`.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from loop.core import POLL_SEC, ActionPort, ActionSpec, EnvContext, ObsBatch, SeatRunner

SYSTEM = (
    "You occupy one seat in a multi-agent environment run by a referee. Each user message "
    "lists the new events visible to your seat as JSON lines, oldest first. You act only by "
    "calling a tool, one action per message. If a call is rejected, read the error code, fix "
    "the call and try again."
)
NUDGE = "You did not call a tool. Call exactly one tool now to take your action."
ROUTES = ("anthropic", "openai", "litellm")
MAX_TOKENS = 16000
MAX_RETRIES = 4
HTTP_TIMEOUT_SEC = 600.0  # used when the environment sets no deadline
MIN_TIMEOUT_SEC = 0.1
EPHEMERAL = {"type": "ephemeral"}


@dataclass(frozen=True)
class _Call:
    """A provider-neutral view of one tool call; `args` is None if it was not valid JSON."""

    id: str
    name: str
    args: dict[str, Any] | None


def _loads(arguments: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def render_prompt(obs: ObsBatch, specs: list[ActionSpec]) -> str:
    """Render a seat's new events. Excludes `ts`, deadline, token and any trial identity."""
    lines = [f"You are {obs.seat_id}. New events:"]
    for event in obs.events:
        row = {k: v for k, v in event.to_dict().items() if k not in ("ts", "v")}
        lines.append(json.dumps(row, sort_keys=True))
    lines.append("Act now by calling one of: " + ", ".join(s.name for s in specs) + ".")
    return "\n".join(lines)


# ------------------------------------------------------------------- the routes
# Each chat owns a provider-native history and exposes the same three operations:
#   user(text) / result(call, text, is_error) append to the history;
#   complete(specs, timeout) sends it and returns (request, response, tool calls).


async def _post(client: httpx.AsyncClient, url: str, headers: dict[str, str],
                body: dict[str, Any], timeout: float | None) -> dict[str, Any]:
    resp = await client.post(url, headers=headers, json=body,
                             timeout=HTTP_TIMEOUT_SEC if timeout is None else timeout)
    resp.raise_for_status()
    return resp.json()


class _AnthropicChat:
    """POST /v1/messages. Assistant content (thinking, signatures) is replayed untouched."""

    def __init__(self, model: str, client: httpx.AsyncClient, api_key: str | None,
                 thinking_budget: int | None) -> None:
        self.model, self.client, self.thinking_budget = model, client, thinking_budget
        self.headers = {"x-api-key": api_key or os.environ["ANTHROPIC_API_KEY"],
                        "anthropic-version": "2023-06-01"}
        self.messages: list[dict[str, Any]] = []

    def user(self, text: str) -> None:
        self._user_block({"type": "text", "text": text})

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        block = {"type": "tool_result", "tool_use_id": call.id, "content": text}
        self._user_block({**block, "is_error": True} if is_error else block)

    def _user_block(self, block: dict[str, Any]) -> None:
        # Tool results and the text that follows them must share one (still unsent) user turn.
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"].append(block)
        else:
            self.messages.append({"role": "user", "content": [block]})

    async def complete(self, specs: list[ActionSpec], timeout: float | None) -> tuple:
        # Two cache breakpoints: the static tools+system prefix, and the end of the history.
        last = copy.deepcopy(self.messages[-1])
        last["content"][-1]["cache_control"] = EPHEMERAL
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS + (self.thinking_budget or 0),
            "system": [{"type": "text", "text": SYSTEM, "cache_control": EPHEMERAL}],
            "tools": [{"name": s.name, "description": s.description,
                       "input_schema": s.json_schema} for s in specs],
            "messages": [*self.messages[:-1], last],
        }
        if self.thinking_budget:  # tool_choice is never forced: it is illegal with thinking
            body["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
        resp = await _post(self.client, "https://api.anthropic.com/v1/messages", self.headers,
                           body, timeout)
        if resp.get("stop_reason") == "refusal":
            raise RuntimeError(f"model refused: {resp.get('stop_details')}")
        self.messages.append({"role": "assistant", "content": resp["content"]})
        calls = [_Call(b["id"], b["name"], b["input"]) for b in resp["content"]
                 if b["type"] == "tool_use"]
        return body, resp, calls


class _OpenAIChat:
    """POST /v1/responses, stateless: every `response.output` item is replayed verbatim."""

    def __init__(self, model: str, client: httpx.AsyncClient, api_key: str | None) -> None:
        self.model, self.client = model, client
        self.headers = {"authorization": f"Bearer {api_key or os.environ['OPENAI_API_KEY']}"}
        self.input: list[dict[str, Any]] = []

    def user(self, text: str) -> None:
        self.input.append({"role": "user", "content": text})

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        self.input.append({"type": "function_call_output", "call_id": call.id,
                           "output": f"error: {text}" if is_error else text})

    async def complete(self, specs: list[ActionSpec], timeout: float | None) -> tuple:
        body = {
            "model": self.model,
            "instructions": SYSTEM,
            "tools": [{"type": "function", "name": s.name, "description": s.description,
                       "parameters": s.json_schema} for s in specs],
            "input": list(self.input),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        resp = await _post(self.client, "https://api.openai.com/v1/responses", self.headers,
                           body, timeout)
        self.input.extend(resp["output"])
        calls = [_Call(item["call_id"], item["name"], _loads(item["arguments"]))
                 for item in resp["output"] if item["type"] == "function_call"]
        return body, resp, calls


class _LiteLLMChat:
    """`litellm.acompletion` with nothing dropped, nothing rewritten and no hidden retries."""

    def __init__(self, model: str, api_key: str | None, thinking_budget: int | None) -> None:
        self.model, self.api_key, self.thinking_budget = model, api_key, thinking_budget
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call.id,
                              "content": f"error: {text}" if is_error else text})

    async def complete(self, specs: list[ActionSpec], timeout: float | None) -> tuple:
        import litellm  # heavy, and only this route needs it

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(self.messages),
            "tools": [{"type": "function", "function": {
                "name": s.name, "description": s.description, "parameters": s.json_schema,
            }} for s in specs],
            "drop_params": False, "modify_params": False, "num_retries": 0,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        if self.thinking_budget:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
        secret = {"api_key": self.api_key} if self.api_key else {}
        resp = await litellm.acompletion(**kwargs, **secret)
        message = resp.choices[0].message.model_dump()
        self.messages.append(message)
        calls = [_Call(c["id"], c["function"]["name"], _loads(c["function"]["arguments"]))
                 for c in message.get("tool_calls") or []]
        return kwargs, resp.model_dump(), calls


# ----------------------------------------------------------- deadline + retries


class _Budget:
    """Time left of `ObsBatch.deadline_s`; time slept for `Retry-After` is not charged."""

    def __init__(self, deadline_s: float | None) -> None:
        self.deadline_s, self.started, self.slept = deadline_s, time.monotonic(), 0.0

    def remaining(self) -> float | None:
        if self.deadline_s is None:
            return None
        used = time.monotonic() - self.started - self.slept
        return max(self.deadline_s - used, MIN_TIMEOUT_SEC)

    async def sleep(self, seconds: float) -> None:
        before = time.monotonic()
        await asyncio.sleep(seconds)
        self.slept += time.monotonic() - before


def _retry_delay(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying `exc`, or None if it is not a 429/5xx."""
    resp = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(resp, "status_code", None)
    if status is None or (status != 429 and status < 500):
        return None
    try:
        return float(getattr(resp, "headers", {}).get("retry-after"))
    except (TypeError, ValueError):
        return float(2**attempt)


async def _with_retry(send: Callable[[float | None], Awaitable[tuple]], budget: _Budget) -> tuple:
    """The single retry loop shared by all three routes."""
    for attempt in range(MAX_RETRIES):
        try:
            return await send(budget.remaining())
        except Exception as exc:
            delay = _retry_delay(exc, attempt)
            if delay is None:
                raise
            await budget.sleep(delay)
    return await send(budget.remaining())


# ------------------------------------------------------------------ the seat


def _describe(status: str, code: str | None, detail: str) -> str:
    return json.dumps({"status": status, "code": code, "detail": detail})


async def _decide(chat: Any, obs: ObsBatch, port: ActionPort, log: Path, max_turns: int) -> bool:
    """One decision point: talk to the model until the port accepts an action."""
    specs = port.action_specs(obs.seat_id)
    chat.user(render_prompt(obs, specs))
    budget = _Budget(obs.deadline_s)
    for _ in range(max_turns):
        request, response, calls = await _with_retry(
            lambda timeout: chat.complete(specs, timeout), budget)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"request": request, "response": response}, default=str) + "\n")
        accepted = False
        for call in calls:  # every tool call gets a result, even after one is accepted
            if call.args is None:
                chat.result(call, _describe("rejected", "invalid_json", ""), True)
                continue
            ack = await port.act(obs.seat_id, obs.action_token or "", call.name, call.args)
            chat.result(call, _describe(ack.status, ack.code, ack.detail),
                        ack.status != "accepted")
            accepted = accepted or ack.status == "accepted"
        if accepted:
            return True
        if not calls:
            chat.user(NUDGE)
    return False


def make_llm_seat(model: str, *, trial_dir: Path, transport: httpx.AsyncBaseTransport | None = None,
                  api_key: str | None = None, thinking_budget: int | None = None,
                  max_turns: int = 8) -> SeatRunner:
    """Build a seat runner for `anthropic/<m>`, `openai/<m>` or `litellm/<m>`.

    `max_turns` bounds model calls per decision point; a seat that exhausts it stops acting.
    """
    route, _, name = model.partition("/")
    if route not in ROUTES or not name:
        raise ValueError(f"model must be <{'|'.join(ROUTES)}>/<name>, got {model!r}")
    if route == "openai" and thinking_budget:
        raise ValueError("thinking_budget is not supported on the openai route")

    async def runner(seat_id: str, port: ActionPort, _ctx: EnvContext) -> None:
        log = Path(trial_dir) / "seats" / seat_id / "calls.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(transport=transport) as client:
            if route == "anthropic":
                chat: Any = _AnthropicChat(name, client, api_key, thinking_budget)
            elif route == "openai":
                chat = _OpenAIChat(name, client, api_key)
            else:
                chat = _LiteLLMChat(name, api_key, thinking_budget)
            cursor = 0
            while True:
                obs = await port.observe(seat_id, cursor)
                cursor = obs.cursor
                if obs.done:
                    return
                if not obs.action_token:
                    await asyncio.sleep(POLL_SEC)
                elif not await _decide(chat, obs, port, log, max_turns):
                    return

    return runner
