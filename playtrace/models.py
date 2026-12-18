"""Model backends.

There is no API key in this project. A model is reached by starting a command
line program that is already signed in (`claude -p`) and reading the JSON it
prints. Each call is one process: start, one request, exit.

`ReplayBackend` returns replies recorded from an earlier real run, so the whole
agent (browser, tools, tracing) can be exercised without any model access.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field


@dataclass
class Usage:
    input_fresh: int = 0  # input tokens that were neither read from nor written to cache
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    reasoning: int = 0

    @property
    def input_total(self) -> int:
        return self.input_fresh + self.cache_read + self.cache_write

    def to_dict(self) -> dict:
        return {
            "input_fresh": self.input_fresh,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "output": self.output,
            "reasoning": self.reasoning,
            "input_total": self.input_total,
        }


@dataclass
class Request:
    """One request the CLI sent to the model. A single CLI call can hold several."""

    usage: Usage
    start: float  # epoch seconds, measured here from the CLI's event stream
    end: float
    response_id: str = ""
    text: str = ""
    tool_uses: list[dict] = field(default_factory=list)  # tools of the CLI itself that the model asked for
    usage_exact: bool = True  # False when the CLI gave only a total for several requests

    def to_dict(self) -> dict:
        return {
            "usage": self.usage.to_dict(),
            "offset_s": 0.0,
            "duration_s": round(self.end - self.start, 3),
            "response_id": self.response_id,
            "text": self.text,
            "tool_uses": self.tool_uses,
            "usage_exact": self.usage_exact,
        }


@dataclass
class Side:
    """Something the CLI did around the request: a start-up hook, or one of its own tools."""

    kind: str  # "hook" | "tool"
    name: str
    start: float
    end: float
    detail: str = ""
    is_error: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "duration_s": round(self.end - self.start, 3),
            "detail": self.detail,
            "is_error": self.is_error,
        }


@dataclass
class ModelResult:
    text: str
    model: str
    usage: Usage  # total over all requests of this call
    requests: list[Request] = field(default_factory=list)
    sides: list[Side] = field(default_factory=list)
    stop_reason: str = ""
    cost_usd: float = 0.0  # as reported by the CLI (list price)
    wall_s: float = 0.0  # whole process, measured here
    started: float = 0.0
    ready: float = 0.0  # CLI finished starting up
    replied: float = 0.0  # final result received
    ended: float = 0.0  # process gone
    # Other models the CLI called on its own during this call: name -> {input, output, cost_usd}
    aux_models: dict[str, dict] = field(default_factory=dict)
    is_error: bool = False

    @property
    def boot_s(self) -> float:
        return self.ready - self.started

    @property
    def overhead_s(self) -> float:
        """Wall time of the call that was not spent waiting for the model."""
        return self.wall_s - sum(r.end - r.start for r in self.requests)

    def to_dict(self) -> dict:
        requests = []
        for request in self.requests:
            item = request.to_dict()
            item["offset_s"] = round(request.start - self.started, 3)
            requests.append(item)
        sides = []
        for side in self.sides:
            item = side.to_dict()
            item["offset_s"] = round(side.start - self.started, 3)
            sides.append(item)
        return {
            "text": self.text,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "requests": requests,
            "sides": sides,
            "stop_reason": self.stop_reason,
            "cost_usd": self.cost_usd,
            "wall_s": round(self.wall_s, 3),
            "boot_s": round(self.boot_s, 3),
            "exit_s": round(self.ended - self.replied, 3),
            "overhead_s": round(self.overhead_s, 3),
            "aux_models": self.aux_models,
            "is_error": self.is_error,
        }


class ModelError(RuntimeError):
    pass


# Content blocks passed to a backend: {"type": "text", "text": ...} or
# {"type": "image", "png": bytes}.


class ClaudeCLI:
    """`claude -p` (Claude Code in print mode) as a model endpoint.

    harness="default": the CLI as it comes. Claude Code's own system prompt,
        tool definitions, user settings, skills and MCP servers ride along with
        every request.
    harness="lean": the CLI told to send only what the agent wrote.
    """

    provider = "anthropic"
    command_name = "claude -p"

    def __init__(self, model: str = "claude-opus-5-5", harness: str = "default", timeout_s: int = 180, schema: dict | None = None):
        exe = shutil.which("claude")
        if not exe:
            raise ModelError("`claude` was not found on PATH. Install Claude Code and sign in, or use --replay.")
        self.exe = exe
        self.requested_model = model
        self.harness = harness
        self.timeout_s = timeout_s
        # With a schema the CLI gives the model one real tool to answer through
        # (StructuredOutput) and returns the checked object.
        self.schema = schema
        self.cwd = tempfile.mkdtemp(prefix="playtrace-cli-")  # empty folder: no project files to pick up
        self.prompt_dir = tempfile.mkdtemp(prefix="playtrace-prompt-")
        self.model = _resolve_alias(model)

    def command(self, system: str) -> list[str]:
        # The system prompt goes through a file: it is long and has line breaks.
        system_file = os.path.join(self.prompt_dir, "system.txt")
        with open(system_file, "w", encoding="utf-8") as handle:
            handle.write(system)
        cmd = [
            self.exe,
            "-p",
            "--model",
            self.requested_model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
        ]
        if self.harness == "lean":
            cmd += [
                "--system-prompt-file",
                system_file,
                "--tools",
                "",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--setting-sources",
                "",
            ]
        else:
            cmd += ["--append-system-prompt-file", system_file]
        if self.schema:
            cmd += ["--json-schema", json.dumps(self.schema, separators=(",", ":"))]
        return cmd

    def complete(self, system: str, blocks: list[dict]) -> ModelResult:
        content = []
        for block in blocks:
            if block["type"] == "image":
                data = base64.b64encode(block["png"]).decode("ascii")
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
            else:
                content.append({"type": "text", "text": block["text"]})
        stdin_line = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"

        env = dict(os.environ)
        if self.harness == "lean":
            env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

        errors = open(os.path.join(self.prompt_dir, "stderr.txt"), "w+", encoding="utf-8", errors="replace")
        started = time.time()
        proc = subprocess.Popen(
            self.command(system),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            cwd=self.cwd,
            env=env,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin and proc.stdout

        # The CLI prints its start-up events before it reads stdin, and a
        # screenshot is larger than a pipe buffer: writing from this thread
        # while nobody reads stdout would block both sides for good.
        def feed() -> None:
            try:
                proc.stdin.write(stdin_line)
                proc.stdin.close()
            except OSError:
                pass

        threading.Thread(target=feed, daemon=True).start()
        watchdog = threading.Timer(self.timeout_s, _kill_tree, args=(proc,))
        watchdog.start()

        ready_at = reply_at = None
        final: dict = {}
        model = self.model
        messages: dict[str, dict] = {}  # message id -> {first, last, text, tool_uses}
        order: list[str] = []
        hooks: dict[str, Side] = {}
        tools: dict[str, Side] = {}
        raw_log = None
        if os.environ.get("PLAYTRACE_CLI_LOG"):
            os.makedirs(os.environ["PLAYTRACE_CLI_LOG"], exist_ok=True)
            raw_log = open(os.path.join(os.environ["PLAYTRACE_CLI_LOG"], f"{int(started * 1000)}.jsonl"), "w", encoding="utf-8")
        for line in proc.stdout:
            now = time.time()
            if raw_log:
                raw_log.write(f"{now:.3f}\t{line}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind, subtype = event.get("type"), event.get("subtype")
            if kind == "system" and subtype == "hook_started":
                hooks[event.get("hook_id", "")] = Side("hook", str(event.get("hook_event", "hook")), now, now)
            elif kind == "system" and subtype == "hook_response":
                hook = hooks.get(event.get("hook_id", ""))
                if hook:
                    hook.end = now
            elif kind == "system" and subtype == "init" and ready_at is None:
                ready_at = now
                model = event.get("model") or model
            elif kind == "assistant":
                message = event.get("message", {})
                model = message.get("model") or model
                mid = message.get("id", "")
                if mid not in messages:
                    messages[mid] = {"first": now, "last": now, "text": "", "tool_uses": []}
                    order.append(mid)
                entry = messages[mid]
                entry["last"] = now
                for block in message.get("content", []):
                    if block.get("type") == "text":
                        entry["text"] += block.get("text", "")
                    elif block.get("type") == "tool_use" and block.get("name") == "StructuredOutput":
                        entry["text"] += json.dumps(block.get("input", {}), ensure_ascii=False)  # the answer itself
                    elif block.get("type") == "tool_use":
                        entry["tool_uses"].append({"id": block.get("id", ""), "name": block.get("name", ""), "input": block.get("input", {})})
                        tools[block.get("id", "")] = Side(
                            "tool", str(block.get("name", "")), now, now, detail=json.dumps(block.get("input", {}))[:300]
                        )
            elif kind == "user":
                for block in (event.get("message", {}) or {}).get("content", []) or []:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        side = tools.get(block.get("tool_use_id", ""))
                        if side:
                            side.end = now
                            side.is_error = bool(block.get("is_error"))
            elif kind == "result":
                final = event
                reply_at = now
        if raw_log:
            raw_log.close()
        proc.wait(timeout=30)
        watchdog.cancel()
        ended = time.time()
        if not final:
            errors.seek(0)
            detail = errors.read()[:400]
            errors.close()
            if ended - started >= self.timeout_s:
                raise ModelError(f"claude CLI gave no result within {self.timeout_s}s and was stopped")
            raise ModelError("claude CLI printed no result event: " + detail)
        errors.close()

        def usage_of(raw: dict) -> Usage:
            return Usage(
                input_fresh=int(raw.get("input_tokens", 0)),
                cache_read=int(raw.get("cache_read_input_tokens", 0)),
                cache_write=int(raw.get("cache_creation_input_tokens", 0)),
                output=int(raw.get("output_tokens", 0)),
                reasoning=int((raw.get("output_tokens_details") or {}).get("thinking_tokens", 0)),
            )

        total = usage_of(final.get("usage", {}))
        ready_at = ready_at or started
        reply_at = reply_at or ended

        # One request per model message. The CLI lists per-request usage in
        # `iterations`, but when the model first reached for one of the CLI's
        # own tools, the list holds only the requests after that. The total is
        # always complete, so a single missing request is total minus the rest.
        iterations = [i for i in (final.get("usage", {}).get("iterations") or []) if i.get("type", "message") == "message"]
        listed = [usage_of(i) for i in iterations][-len(order) :] if order else []
        missing = len(order) - len(listed)
        rest = Usage(
            input_fresh=total.input_fresh - sum(u.input_fresh for u in listed),
            cache_read=total.cache_read - sum(u.cache_read for u in listed),
            cache_write=total.cache_write - sum(u.cache_write for u in listed),
            output=total.output - sum(u.output for u in listed),
        )
        per_request = [Usage() for _ in range(max(missing - 1, 0))] + ([rest] if missing > 0 else []) + listed
        exact = missing <= 1 and min(rest.input_fresh, rest.cache_read, rest.cache_write, rest.output) >= 0
        requests: list[Request] = []
        cursor = ready_at
        for index, mid in enumerate(order):
            entry = messages[mid]
            end = entry["last"] if index < len(order) - 1 else reply_at
            requests.append(
                Request(
                    usage=per_request[index],
                    start=cursor,
                    end=end,
                    response_id=mid,
                    text=entry["text"],
                    tool_uses=entry["tool_uses"],
                    usage_exact=exact,
                )
            )
            ends = [tools[t["id"]].end for t in entry["tool_uses"] if t["id"] in tools]
            cursor = max(ends) if ends else end
        if len(requests) == 1:
            requests[0].usage.reasoning = total.reasoning  # thinking tokens are reported for the whole call only
        if not requests:
            requests = [Request(usage=total, start=ready_at, end=reply_at)]

        aux = {
            name: {
                "input": int(u.get("inputTokens", 0)) + int(u.get("cacheReadInputTokens", 0)) + int(u.get("cacheCreationInputTokens", 0)),
                "output": int(u.get("outputTokens", 0)),
                "cost_usd": float(u.get("costUSD", 0.0)),
            }
            for name, u in (final.get("modelUsage") or {}).items()
            if name != model
        }
        return ModelResult(
            text=(
                json.dumps(final["structured_output"], ensure_ascii=False)
                if final.get("structured_output") is not None
                else final.get("result") or requests[-1].text
            ),
            model=model,
            usage=total,
            requests=requests,
            sides=[*hooks.values(), *tools.values()],
            stop_reason=final.get("stop_reason") or "",
            cost_usd=float(final.get("total_cost_usd") or 0.0),
            wall_s=ended - started,
            started=started,
            ready=ready_at,
            replied=reply_at,
            ended=ended,
            aux_models=aux,
            is_error=bool(final.get("is_error")),
        )


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop the CLI and the process it started, by process id."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        proc.kill()


def _resolve_alias(alias: str) -> str:
    """Best guess at the concrete model name until the first reply reports the real one."""
    return {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5"}.get(alias, alias)


class ReplayBackend:
    """Replays the model replies of a recorded run, in order.

    Token counts, model name and the shape of each call are the recorded ones.
    Durations are the recorded ones divided by `speed`, laid out from the
    current time, and every span of a replayed run carries
    `playtrace.replay = true`.
    """

    def __init__(self, recording: dict, speed: float = 20.0):
        self.calls = [s["model"] for s in recording["steps"] if s.get("model")]
        if recording.get("report_call"):
            self.calls.append(recording["report_call"])
        self.model = self.calls[0]["model"] if self.calls else "replay"
        self.provider = recording.get("provider", "anthropic")
        self.command_name = recording.get("command_name", "claude -p")
        self.speed = speed
        self.index = 0

    def complete(self, system: str, blocks: list[dict]) -> ModelResult:
        if self.index >= len(self.calls):
            raise ModelError("the recording has no more model replies")
        rec = self.calls[self.index]
        self.index += 1
        start = time.time()
        wall = rec["wall_s"] / self.speed
        time.sleep(wall)

        def usage_of(u: dict) -> Usage:
            return Usage(u["input_fresh"], u["cache_read"], u["cache_write"], u["output"], u.get("reasoning", 0))

        requests = [
            Request(
                usage=usage_of(r["usage"]),
                start=start + r["offset_s"] / self.speed,
                end=start + (r["offset_s"] + r["duration_s"]) / self.speed,
                response_id=r.get("response_id", ""),
                text=r.get("text", ""),
                tool_uses=r.get("tool_uses", []),
                usage_exact=r.get("usage_exact", True),
            )
            for r in rec["requests"]
        ]
        sides = [
            Side(
                s["kind"],
                s["name"],
                start + s["offset_s"] / self.speed,
                start + (s["offset_s"] + s["duration_s"]) / self.speed,
                s.get("detail", ""),
                s.get("is_error", False),
            )
            for s in rec.get("sides", [])
        ]
        return ModelResult(
            text=rec["text"],
            model=rec["model"],
            usage=usage_of(rec["usage"]),
            requests=requests,
            sides=sides,
            stop_reason=rec.get("stop_reason", ""),
            cost_usd=rec.get("cost_usd", 0.0),
            wall_s=wall,
            started=start,
            ready=start + rec["boot_s"] / self.speed,
            replied=start + wall - rec["exit_s"] / self.speed,
            ended=start + wall,
            aux_models=rec.get("aux_models", {}),
        )
