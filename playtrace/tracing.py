"""Every Sentry call the agent makes lives in this file.

Span shapes follow Sentry's manual-instrumentation guide for Python SDK 3.x:
https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/

    playtest <game>                       (playtrace.session)   one playtest run
    ├── browser.open                      (browser)
    └── invoke_agent playtrace            (gen_ai.invoke_agent)
        ├── claude -p                     (cli.call)            one start of the model CLI
        │   ├── cli.boot                  (cli)                 process start -> CLI ready
        │   │   cli.hook SessionStart     (cli.hook)            start-up hooks the CLI ran
        │   ├── chat <model>              (gen_ai.chat)         one model request
        │   ├── execute_tool <cli tool>   (gen_ai.execute_tool) a tool of the CLI itself, if the model used one
        │   ├── chat <model>              (gen_ai.chat)         ... which costs a second request
        │   └── cli.exit                  (cli)                 reply received -> process gone
        ├── execute_tool press            (gen_ai.execute_tool) one of the agent's tools
        │   ├── browser.act               (browser)
        │   └── browser.observe           (browser)
        └── ...

The model is reached through a command line program, so nothing here is
automatic instrumentation: the token counts are copied from the CLI's own
JSON result into the documented `gen_ai.usage.*` attributes.
"""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any, Iterator

import sentry_sdk
import sentry_sdk.ai

AGENT_NAME = "playtrace"

# Sentry stores span attributes as primitives; long strings are cut by the
# backend, so cut them here where the limit is visible and recorded.
MAX_ATTR_CHARS = 8000


def init(*, release: str, environment: str, dsn: str | None = None) -> bool:
    """Start the SDK. Without a DSN every span below becomes a no-op."""
    dsn = dsn or os.environ.get("SENTRY_DSN")
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,  # every agent run is kept: runs are few and each one matters
        release=release,
        environment=environment,
        # Only affects automatic integrations. The attributes set by hand in
        # this file are sent as written, so the choice of what to record is ours.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return True


def flush() -> None:
    if sentry_sdk.is_initialized():
        sentry_sdk.flush(timeout=15)


def _clip(text: str) -> str:
    if len(text) <= MAX_ATTR_CHARS:
        return text
    return text[: MAX_ATTR_CHARS - 40] + f"...[cut, {len(text)} chars in full]"


def _json(value: Any) -> str:
    return _clip(json.dumps(value, ensure_ascii=False))


def _messages_json(messages: list[dict]) -> str:
    """Messages as a JSON string that stays valid JSON however long the session gets.

    Long text parts are shortened first; if that is not enough, the oldest
    turns after the task are left out and replaced by a marker. The first user
    message is always kept: Sentry titles the conversation with it.
    """

    def shorten(message: dict, limit: int) -> dict:
        parts = []
        for part in message.get("parts", []):
            content = part.get("content")
            if isinstance(content, str) and len(content) > limit:
                part = {**part, "content": content[:limit] + f"...[{len(content)} chars]"}
            parts.append(part)
        return {**message, "parts": parts}

    out = [shorten(m, 1500) for m in messages]
    text = json.dumps(out, ensure_ascii=False)
    left_out = 0
    while len(text) > MAX_ATTR_CHARS and len(out) > 3:
        del out[1]
        left_out += 1
        marker = text_message("user", f"[{left_out} earlier messages were sent to the model but are not recorded here]")
        text = json.dumps([out[0], marker, *out[1:]], ensure_ascii=False)
    return text


def text_message(role: str, text: str) -> dict:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


class Run:
    """Attributes shared by every span of one playtest run."""

    def __init__(self, *, run_id: str, game: str, variant: str, harness: str, replay: bool, conversation_id: str):
        self.base = {
            "playtrace.run_id": run_id,
            "playtrace.game": game,
            "playtrace.variant": variant,
            "playtrace.harness": harness,
            "playtrace.replay": replay,
        }
        self.conversation_id = conversation_id

    # -- session ---------------------------------------------------------

    @contextlib.contextmanager
    def session(self, url: str) -> Iterator[Any]:
        sentry_sdk.new_trace()
        # One playtest is one conversation: the Conversations view then replays
        # the whole session as observation -> action -> tool result.
        sentry_sdk.ai.set_conversation_id(self.conversation_id)
        sentry_sdk.set_user({"id": "playtrace-runner"})
        with sentry_sdk.start_span(
            name=f"playtest {self.base['playtrace.game']}",
            attributes={"sentry.op": "playtrace.session", "url.full": url, **self.base},
        ) as span:
            yield span

    @contextlib.contextmanager
    def plain(self, name: str, op: str, **attrs: Any) -> Iterator[Any]:
        with sentry_sdk.start_span(name=name, attributes={"sentry.op": op, **self.base, **attrs}) as span:
            yield span

    # -- agent -----------------------------------------------------------

    @contextlib.contextmanager
    def agent(self, *, model: str, task: str, tools: list[dict]) -> Iterator[Any]:
        with sentry_sdk.start_span(
            name=f"invoke_agent {AGENT_NAME}",
            attributes={
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.request.model": model,
                "gen_ai.conversation.id": self.conversation_id,
                "gen_ai.input.messages": _json([text_message("user", task)]),
                "gen_ai.tool.definitions": _json(tools),
                **self.base,
            },
        ) as span:
            yield span

    def finish_agent(self, span: Any, *, report: str, totals: dict) -> None:
        span.set_attribute("gen_ai.output.messages", _json([text_message("assistant", report)]))
        for key, value in totals.items():
            span.set_attribute(key, value)

    # -- model call ------------------------------------------------------

    @contextlib.contextmanager
    def model_call(self, *, command: str, step: int, phase: str, prompt_stats: dict, attempt: int = 1) -> Iterator[Any]:
        """Wraps one start of the model CLI. What happened inside is added by finish_model_call."""
        attributes = {
            "sentry.op": "cli.call",
            "playtrace.step": step,
            "playtrace.phase": phase,
            "playtrace.attempt": attempt,
            **{f"playtrace.prompt.{k}": v for k, v in prompt_stats.items()},
            **self.base,
        }
        with sentry_sdk.start_span(name=command, attributes=attributes) as span:
            yield span

    def _child(self, parent: Any, name: str, op: str, start: float, end: float, **attrs: Any) -> Any:
        span = sentry_sdk.start_span(
            name=name,
            attributes={"sentry.op": op, **self.base, **attrs},
            parent_span=parent,
            active=False,
            start_timestamp=start,
        )
        span.end(end_timestamp=max(end, start))
        return span

    def finish_model_call(
        self,
        span: Any,
        result: Any,
        *,
        provider: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
        step: int,
        phase: str,
        prompt_stats: dict,
        action: dict | None,
        error: str | None,
    ) -> None:
        """Lay out one CLI call as spans. `result` is a models.ModelResult.

        The CLI only reports after it has finished, so the spans inside the call
        are written afterwards with the start and end times that were measured
        from its event stream while it ran.
        """
        self._child(span, "cli.boot", "cli", result.started, result.ready)
        for side in result.sides:
            if side.kind == "hook":
                self._child(span, f"cli.hook {side.name}", "cli.hook", side.start, side.end)

        last = len(result.requests) - 1
        for index, request in enumerate(result.requests):
            usage = request.usage
            attributes = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider,
                "gen_ai.request.model": result.model,
                "gen_ai.response.model": result.model,
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.conversation.id": self.conversation_id,
                "gen_ai.system_instructions": _clip(system),
                "gen_ai.tool.definitions": _json(tools),
                "playtrace.step": step,
                "playtrace.phase": phase,
                "playtrace.request_in_call": index + 1,
                "playtrace.requests_in_call": len(result.requests),
                "playtrace.usage_exact": request.usage_exact,
                # Sentry wants input_tokens to be the TOTAL, cache included; the
                # CLI reports the three parts separately. Adding them is the one
                # place where a mistake makes the cost in Sentry wrong or negative.
                "gen_ai.usage.input_tokens": usage.input_total,
                "gen_ai.usage.output_tokens": usage.output,
                "gen_ai.usage.total_tokens": usage.input_total + usage.output,
                "gen_ai.usage.cache_read.input_tokens": usage.cache_read,
                "gen_ai.usage.cache_creation.input_tokens": usage.cache_write,
                "playtrace.input_tokens.fresh": usage.input_fresh,
                **{f"playtrace.prompt.{k}": v for k, v in prompt_stats.items()},
            }
            if usage.reasoning:
                attributes["gen_ai.usage.reasoning.output_tokens"] = usage.reasoning
            if request.response_id:
                attributes["gen_ai.response.id"] = request.response_id

            sent = list(messages)
            if index > 0:
                sent.append(text_message("user", "[the CLI ran its own tools and asked the model again]"))
            attributes["gen_ai.input.messages"] = _messages_json(sent)

            parts: list[dict] = []
            failed = None
            if index < last:
                # The model asked for a tool that belongs to the CLI, not to this agent.
                for use in request.tool_uses:
                    parts.append({"type": "tool_call", "id": use["id"], "name": use["name"], "arguments": use["input"]})
                attributes["gen_ai.response.finish_reasons"] = json.dumps(["tool_use"])
            else:
                if action is not None:
                    if action.get("thought"):
                        parts.append({"type": "text", "content": str(action["thought"])})
                    parts.append(
                        {"type": "tool_call", "id": action["id"], "name": action["tool"], "arguments": action.get("args", {})}
                    )
                else:
                    parts.append({"type": "text", "content": result.text})
                    failed = error
                if result.stop_reason:
                    attributes["gen_ai.response.finish_reasons"] = json.dumps([result.stop_reason])
            if not parts:
                parts.append({"type": "text", "content": request.text})
            attributes["gen_ai.output.messages"] = _json([{"role": "assistant", "parts": parts}])

            chat = sentry_sdk.start_span(
                name=f"chat {result.model}",
                attributes={"sentry.op": "gen_ai.chat", **self.base, **attributes},
                parent_span=span,
                active=False,
                start_timestamp=request.start,
            )
            if failed:
                chat.status = "error"
                chat.set_attribute("error.type", failed)
            chat.end(end_timestamp=max(request.end, request.start))

        for side in result.sides:
            if side.kind == "tool":
                tool = sentry_sdk.start_span(
                    name=f"execute_tool {side.name}",
                    attributes={
                        "sentry.op": "gen_ai.execute_tool",
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.agent.name": AGENT_NAME,
                        "gen_ai.conversation.id": self.conversation_id,
                        "gen_ai.tool.name": side.name,
                        "gen_ai.tool.call.arguments": _clip(side.detail),
                        "playtrace.tool_owner": "cli",  # not one of the agent's five tools
                        "playtrace.step": step,
                        **self.base,
                    },
                    parent_span=span,
                    active=False,
                    start_timestamp=side.start,
                )
                if side.is_error:
                    tool.status = "error"
                    tool.set_attribute("error.type", "cli_tool_failed")
                tool.end(end_timestamp=max(side.end, side.start))

        self._child(span, "cli.exit", "cli", result.replied, result.ended)

        # What the CLI itself says about the call, beside Sentry's own numbers.
        span.set_attribute("gen_ai.request.model", result.model)
        span.set_attribute("playtrace.cli.cost_usd", result.cost_usd)
        span.set_attribute("playtrace.cli.requests", len(result.requests))
        span.set_attribute("playtrace.cli.wall_ms", round(result.wall_s * 1000))
        span.set_attribute("playtrace.cli.boot_ms", round(result.boot_s * 1000))
        span.set_attribute("playtrace.cli.overhead_ms", round(result.overhead_s * 1000))
        span.set_attribute("playtrace.cli.hooks", sum(1 for s in result.sides if s.kind == "hook"))
        span.set_attribute("playtrace.cli.own_tool_calls", sum(1 for s in result.sides if s.kind == "tool"))
        span.set_attribute("playtrace.cli.input_tokens", result.usage.input_total)
        span.set_attribute("playtrace.cli.output_tokens", result.usage.output)
        # A second model the CLI called by itself (seen only in its usage report).
        # It gets a span so the Models view shows it; when it ran is not known,
        # so the span has no length and says so.
        for name, aux in result.aux_models.items():
            self._child(
                span,
                f"chat {name}",
                "gen_ai.chat",
                result.replied,
                result.replied,
                **{
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": provider,
                    "gen_ai.request.model": name,
                    "gen_ai.response.model": name,
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.usage.input_tokens": aux["input"],
                    "gen_ai.usage.output_tokens": aux["output"],
                    "gen_ai.usage.total_tokens": aux["input"] + aux["output"],
                    "playtrace.cli_internal": True,
                    "playtrace.timing_known": False,
                    "playtrace.step": step,
                },
            )
            span.set_attribute("playtrace.cli.aux_model", name)
            span.set_attribute("playtrace.cli.aux_tokens", aux["input"] + aux["output"])
        if error:
            span.status = "error"
            span.set_attribute("error.type", error)

    # -- tool call -------------------------------------------------------

    @contextlib.contextmanager
    def tool(self, *, name: str, description: str, args: dict, call_id: str, step: int) -> Iterator[Any]:
        with sentry_sdk.start_span(
            name=f"execute_tool {name}",
            attributes={
                "sentry.op": "gen_ai.execute_tool",
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.conversation.id": self.conversation_id,
                "gen_ai.tool.name": name,
                "gen_ai.tool.description": description,
                "gen_ai.tool.call.arguments": _json(args),
                "gen_ai.tool.call.id": call_id,
                "playtrace.step": step,
                **self.base,
            },
        ) as span:
            yield span

    def finish_tool(self, span: Any, *, result: str, changed: bool | None, error: str | None) -> None:
        span.set_attribute("gen_ai.tool.call.result", _clip(result))
        if changed is not None:
            # Did the game look or read any different after the tool ran?
            # A run of `false` here is an agent pushing against a wall.
            span.set_attribute("playtrace.state_changed", changed)
        if error:
            span.status = "error"
            span.set_attribute("error.type", error)
            span.set_attribute("sentry.status.message", _clip(result))


def capture(exc: BaseException) -> None:
    if sentry_sdk.is_initialized():
        sentry_sdk.capture_exception(exc)
