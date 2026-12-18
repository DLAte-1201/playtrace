"""The playtest loop: look at the game, ask the model for one action, do it, repeat."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import tracing
from .browser import GameBrowser, Observation, differs
from .config import Config, Game
from .models import ModelError, ModelResult

TOOLS: list[dict] = [
    {
        "name": "press",
        "description": "Press keyboard keys in order, as a player would.",
        "parameters": {"keys": "list of 1 to 6 key names, e.g. ArrowUp, ArrowLeft, z, r, Enter, Space"},
    },
    {
        "name": "click",
        "description": "Click something on the page, by its visible label or by screenshot coordinates.",
        "parameters": {"text": "visible label (preferred)", "x": "pixels from the left", "y": "pixels from the top"},
    },
    {
        "name": "wait",
        "description": "Let the game run without input.",
        "parameters": {"ms": "milliseconds, at most 5000"},
    },
    {
        "name": "note_issue",
        "description": "Write down one problem found in the game. Does not touch the game.",
        "parameters": {"severity": "bug | ux | note", "title": "short", "detail": "what happened and how to see it again"},
    },
    {
        "name": "finish",
        "description": "End the playtest and hand in the report.",
        "parameters": {
            "summary": "what the game is and how the session went",
            "progress": "how far you got",
            "issues": "list of {severity, title, detail}; include the ones already noted",
            "feel": "list of short remarks on how the game feels to play",
        },
    },
]
ACTION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["thought", "tool", "args"],
    "properties": {
        "thought": {"type": "string", "description": "one short sentence"},
        "tool": {"type": "string", "enum": [t["name"] for t in TOOLS]},
        "args": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
                "text": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "ms": {"type": "integer"},
                "severity": {"type": "string", "enum": ["bug", "ux", "note"]},
                "title": {"type": "string"},
                "detail": {"type": "string"},
                "summary": {"type": "string"},
                "progress": {"type": "string"},
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["severity", "title", "detail"],
                        "properties": {
                            "severity": {"type": "string"},
                            "title": {"type": "string"},
                            "detail": {"type": "string"},
                        },
                    },
                },
                "feel": {"type": "array", "items": {"type": "string"}},
            },
        },
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["severity", "title", "detail"],
                "properties": {
                    "severity": {"type": "string"},
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                },
            },
        },
    },
}
TOOL_NAMES = {t["name"] for t in TOOLS}
TOOL_DESCRIPTIONS = {t["name"]: t["description"] for t in TOOLS}


def system_prompt(cfg: Config) -> str:
    tools = "\n".join(
        f"- {t['name']}: {t['description']} args: {json.dumps(t['parameters'])}" for t in TOOLS
    )
    lines = [
        "You are playtrace, a playtest agent. You test a browser game the way a careful human tester",
        "would: play it, try to get as far as you can, and write down what is broken, confusing or unpleasant.",
        "",
        "Every turn you are shown what the game shows now (a screenshot and the text on the page).",
    ]
    if cfg.plain_actions:
        # v3. The earlier wording called these "tools" and asked for a "tool call";
        # the model then tried to call `press` as a function, which does not exist.
        lines += [
            "You answer by filling in the structured output once per turn: thought (one short sentence),",
            "tool (the name of one action) and args (only the arguments of that action).",
            "",
            "The game is driven by the program you are talking to, not by you. press, click, wait,",
            "note_issue and finish are not functions and cannot be called. They are the values the",
            "`tool` field may take; the structured output is the only way to act.",
            "",
            "Actions:",
            tools,
            "",
            f"You have {cfg.max_steps} turns in total. Your last turn must be finish; a session that",
            "ends without finish has no report. Report only what you saw happen in this session.",
        ]
    else:
        if cfg.structured:
            lines += [
                "Answer through the structured output with exactly one tool call: thought (one short",
                "sentence), tool (its name) and args (only the arguments of that tool).",
            ]
        else:
            lines += [
                "Answer with exactly one tool call, as one JSON object and nothing else:",
                '{"thought": "<one short sentence>", "tool": "<name>", "args": {...}}',
            ]
        lines += [
            "",
            "Tools:",
            tools,
            "",
            f"You have {cfg.max_steps} tool calls in total. The last one must be finish; a session that",
            "ends without finish has no report. Report only what you saw happen in this session.",
        ]
    if cfg.probe:
        lines += [
            "",
            "A playtest is not a speedrun. Reaching the end is half the job. Spend about a third of your",
            "turns on things a player does by accident or out of curiosity: walk into walls and locked",
            "things, undo before making any move, restart in the middle of a level, use every button on",
            "the page, press keys the game does not mention. After each try, compare the page text, the",
            "browser console lines and the screenshot with what should have happened, and record every",
            "difference as an issue with the exact inputs that showed it.",
        ]
    if cfg.inline_notes:
        lines += [
            "",
            'Any answer may also carry notes: a list of {severity, title, detail}. Use it to record an',
            "issue in the same turn in which you act; note_issue then never costs a turn of its own.",
        ]
    if cfg.ledger:
        lines += [
            "Every turn lists the titles of the issues already recorded. Add a note only for something",
            "that is not on that list yet; recorded issues are kept and go into the report by themselves.",
        ]
    if cfg.verify:
        lines += [
            "",
            "One odd observation is not a finding. Before you record that the game is frozen, stuck or",
            "ignoring input, try a different input first: a direction the screenshot shows to be open,",
            "then Restart. A blocked move is not a frozen game.",
            "Use your turns. Hand in early only when the game is finished and you have also tried to",
            "break it; otherwise keep playing and probing until your last turn.",
        ]
    return "\n".join(lines)


@dataclass
class Turn:
    step: int
    observation: Observation  # what the model was shown before deciding
    raw_reply: str = ""
    action: dict | None = None
    error: str | None = None
    result: str = ""
    changed: bool | None = None


@dataclass
class RunOutcome:
    report: dict
    steps: list[dict] = field(default_factory=list)
    totals: dict = field(default_factory=dict)
    report_call: dict | None = None


def parse_action(text: str) -> tuple[dict | None, str | None]:
    """Find the JSON tool call in a model reply. Returns (action, error code)."""
    start = text.find("{")
    if start < 0:
        return None, "no_json"
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])  # prose after the object is ignored
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(data, dict) or "tool" not in data:
        return None, "no_tool"
    if data["tool"] not in TOOL_NAMES:
        return data, "unknown_tool"
    if not isinstance(data.get("args", {}), dict):
        return data, "invalid_args"
    data.setdefault("args", {})
    return data, None


def observation_text(obs: Observation) -> str:
    text = "Page text:\n" + obs.text
    if obs.console:
        text += "\nBrowser console since the last turn:\n" + "\n".join(obs.console[:8])
    return text


class Agent:
    def __init__(self, cfg: Config, game: Game, url: str, backend, browser: GameBrowser, run: tracing.Run):
        self.cfg = cfg
        self.game = game
        self.url = url
        self.backend = backend
        self.browser = browser
        self.run_trace = run
        self.turns: list[Turn] = []
        self.issues: list[dict] = []
        self.failed_calls = 0  # model calls that returned nothing (stopped at the time limit)
        self.ledger_at: dict[int, list[str]] = {}  # issue titles as they stood at each turn (kept so old turns never change)
        self.system = system_prompt(cfg)

    # -- prompt ----------------------------------------------------------

    def task(self) -> str:
        return f"Playtest {self.game.brief} It is open at {self.url}"

    def build_prompt(self, current: Turn, *, final: bool = False) -> tuple[list[dict], list[dict], dict]:
        """Returns (blocks for the model, the same exchange as messages for Sentry, size numbers)."""
        if self.cfg.append_only:
            return self.build_prompt_append_only(current, final=final)
        return self.build_prompt_rewritten(current, final=final)

    def ask_line(self, step: int, *, final: bool) -> str:
        left = self.cfg.max_steps - step + 1
        word = "turns" if self.cfg.plain_actions else "tool calls"
        ledger = ""
        if self.cfg.ledger:
            titles = self.ledger_at.setdefault(step, [i["title"] for i in self.issues])
            ledger = f"Issues recorded so far ({len(titles)}): " + ("; ".join(titles) if titles else "none") + "\n"
        if final:
            return ledger + f"Your {word} are used up. Answer with finish now."
        if left == 1:
            return ledger + f"This is your last of {self.cfg.max_steps} {word}. It must be finish."
        return ledger + f"You have {left} {word} left. Answer with your next action."

    def build_prompt_append_only(self, current: Turn, *, final: bool) -> tuple[list[dict], list[dict], dict]:
        """v4. Nothing already sent is ever reworded, so every prompt begins with the
        previous prompt and only the new turn is new to the provider's cache."""
        blocks: list[dict] = [{"type": "text", "text": self.task()}]
        messages: list[dict] = [tracing.text_message("user", self.task())]
        images = image_bytes = 0
        for turn in [*self.turns, current]:
            head = f"--- Turn {turn.step} ---\n{observation_text(turn.observation)}"
            ask = self.ask_line(turn.step, final=final and turn is current)
            blocks.append({"type": "text", "text": head})
            parts = [{"type": "text", "content": head}]
            if turn.observation.png:
                blocks.append({"type": "image", "png": turn.observation.png})
                parts.append({"type": "text", "content": f"[screenshot, {len(turn.observation.png)} bytes of PNG]"})
                images += 1
                image_bytes += len(turn.observation.png)
            blocks.append({"type": "text", "text": ask})
            parts.append({"type": "text", "content": ask})
            messages.append({"role": "user", "parts": parts})
            if turn is current:
                break
            reply = self.reply_messages(turn, messages)
            blocks.append({"type": "text", "text": f"Your answer in turn {turn.step}: {reply}\nResult: {turn.result}"})
        stats = {
            "text_chars": sum(len(b["text"]) for b in blocks if b["type"] == "text") + len(self.system),
            "images": images,
            "image_bytes": image_bytes,
            "history_turns": len(self.turns),
        }
        return blocks, messages, stats

    def reply_messages(self, turn: Turn, messages: list[dict]) -> str:
        """Adds a past turn's answer and its result to the Sentry message list; returns the answer as text."""
        call_id = f"call_{turn.step}"
        if turn.action and not turn.error:
            reply = json.dumps({k: turn.action[k] for k in ("thought", "tool", "args") if k in turn.action})
            messages.append(
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "tool_call", "id": call_id, "name": turn.action["tool"], "arguments": turn.action.get("args", {})}
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "parts": [
                        {"type": "tool_call_response", "id": call_id, "name": turn.action["tool"], "content": turn.result}
                    ],
                }
            )
        else:
            reply = turn.raw_reply[:400]
            messages.append(tracing.text_message("assistant", reply))
            messages.append(tracing.text_message("user", turn.result))
        return reply

    def build_prompt_rewritten(self, current: Turn, *, final: bool) -> tuple[list[dict], list[dict], dict]:
        """v0 to v3. Past turns are reworded once they are past, so the prompt changes shape every call."""
        cfg = self.cfg
        blocks: list[dict] = [{"type": "text", "text": self.task()}]
        messages: list[dict] = [tracing.text_message("user", self.task())]
        images = 0
        image_bytes = 0

        past = self.turns
        dropped = 0
        if cfg.history == "window" and len(past) > cfg.window:
            dropped = len(past) - cfg.window
            past = past[-cfg.window :]
        if dropped:
            note = f"({dropped} earlier turns are not shown. Issues noted so far: {json.dumps(self.issues)})"
            blocks.append({"type": "text", "text": note})
            messages.append(tracing.text_message("user", note))

        for turn in past:
            head = f"--- Turn {turn.step}: what you were shown ---\n{observation_text(turn.observation)}"
            blocks.append({"type": "text", "text": head})
            parts = [{"type": "text", "content": head}]
            if cfg.history == "full" and turn.observation.png:
                blocks.append({"type": "image", "png": turn.observation.png})
                parts.append({"type": "text", "content": f"[screenshot, {len(turn.observation.png)} bytes of PNG]"})
                images += 1
                image_bytes += len(turn.observation.png)
            messages.append({"role": "user", "parts": parts})

            call_id = f"call_{turn.step}"
            if turn.action and not turn.error:
                reply = json.dumps({k: turn.action[k] for k in ("thought", "tool", "args") if k in turn.action})
                messages.append(
                    {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "tool_call",
                                "id": call_id,
                                "name": turn.action["tool"],
                                "arguments": turn.action.get("args", {}),
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "parts": [
                            {
                                "type": "tool_call_response",
                                "id": call_id,
                                "name": turn.action["tool"],
                                "content": turn.result,
                            }
                        ],
                    }
                )
            else:
                reply = turn.raw_reply[:400]
                messages.append(tracing.text_message("assistant", reply))
                messages.append(tracing.text_message("user", turn.result))
            blocks.append({"type": "text", "text": f"Your reply in turn {turn.step}: {reply}\nResult: {turn.result}"})

        used = len(self.turns)
        left = cfg.max_steps - used
        head = f"--- Turn {current.step}: what the game shows now ---\n{observation_text(current.observation)}"
        blocks.append({"type": "text", "text": head})
        parts = [{"type": "text", "content": head}]
        if current.observation.png:
            blocks.append({"type": "image", "png": current.observation.png})
            parts.append({"type": "text", "content": f"[screenshot, {len(current.observation.png)} bytes of PNG]"})
            images += 1
            image_bytes += len(current.observation.png)
        if cfg.plain_actions:
            ask = self.ask_line(current.step, final=final)
        elif final:
            ask = "Your tool calls are used up. Reply with the finish tool call now."
        elif left == 1:
            ask = "This is your last tool call. It must be finish."
        else:
            ask = f"You have {left} tool calls left. Reply with your next tool call as JSON."
        blocks.append({"type": "text", "text": ask})
        parts.append({"type": "text", "content": ask})
        messages.append({"role": "user", "parts": parts})

        stats = {
            "text_chars": sum(len(b["text"]) for b in blocks if b["type"] == "text") + len(self.system),
            "images": images,
            "image_bytes": image_bytes,
            "history_turns": len(past),
        }
        return blocks, messages, stats

    # -- loop ------------------------------------------------------------

    def play(self, agent_span) -> RunOutcome:
        cfg = self.cfg
        outcome = RunOutcome(report={})
        with self.run_trace.plain("browser.observe", "browser"):
            obs = self.browser.observe()
        report: dict | None = None

        for step in range(1, cfg.max_steps + 1):
            turn = Turn(step=step, observation=obs)
            result, action, error = self.ask(turn, phase="play")
            record = {"step": step, "model": result.to_dict() if result else None, "error": error}
            if result is None:  # the model could not be reached at all
                turn.result = f"model call failed: {error}"
                self.turns.append(turn)
                outcome.steps.append(record)
                break
            turn.raw_reply = result.text
            turn.action = action
            turn.error = error

            if error:
                turn.result = (
                    f"Your reply could not be used ({error}). Reply with one JSON object: "
                    '{"thought": ..., "tool": ..., "args": {...}}'
                )
                turn.changed = None
            else:
                self.take_notes(action)
                if action["tool"] == "finish":
                    report = self.make_report(action["args"])
                    turn.result = "report received"
                    with self.run_trace.tool(
                        name="finish",
                        description=TOOL_DESCRIPTIONS["finish"],
                        args=action["args"],
                        call_id=action["id"],
                        step=step,
                    ) as span:
                        self.run_trace.finish_tool(span, result=turn.result, changed=None, error=None)
                else:
                    obs = self.execute(turn, obs)
            self.turns.append(turn)
            record.update({"action": action, "result": turn.result, "changed": turn.changed, "page_text": obs.text})
            outcome.steps.append(record)
            if report is not None:
                break

        if report is None and self.turns and self.turns[-1].raw_reply:
            # Budget spent without a report: one extra, clearly marked, call.
            turn = Turn(step=len(self.turns) + 1, observation=obs)
            result, action, error = self.ask(turn, phase="report", final=True)
            if result is not None:
                outcome.report_call = result.to_dict()
                if action and not error and action["tool"] == "finish":
                    report = self.make_report(action["args"])
        if report is None:
            report = self.make_report({"summary": "The session ended without a report from the model."})
            report["forced"] = True

        outcome.report = report
        outcome.totals = self.totals(outcome, obs)
        self.run_trace.finish_agent(
            agent_span,
            report=json.dumps(report, ensure_ascii=False),
            totals={f"playtrace.{k}": v for k, v in outcome.totals.items() if isinstance(v, (int, float, bool, str))},
        )
        return outcome

    def ask(self, turn: Turn, *, phase: str, final: bool = False):
        blocks, messages, stats = self.build_prompt(turn, final=final)
        failure = ""
        for attempt in range(1, self.cfg.retries + 2):
            with self.run_trace.model_call(
                command=self.backend.command_name, step=turn.step, phase=phase, prompt_stats=stats, attempt=attempt
            ) as span:
                try:
                    result: ModelResult = self.backend.complete(self.system, blocks)
                except ModelError as exc:
                    # No reply at all: the span keeps its full length and says why.
                    span.status = "error"
                    span.set_attribute("error.type", "model_unreachable")
                    span.set_attribute("sentry.status.message", str(exc)[:200])
                    tracing.capture(exc)
                    failure = str(exc)
                    self.failed_calls += 1
                    continue
                self.backend.model = result.model
                action, error = parse_action(result.text)
                if action is not None:
                    action["id"] = f"call_{turn.step}"
                self.run_trace.finish_model_call(
                    span,
                    result,
                    provider=self.backend.provider,
                    system=self.system,
                    messages=messages,
                    tools=TOOLS,
                    step=turn.step,
                    phase=phase,
                    prompt_stats=stats,
                    action=None if error else action,
                    error=error,
                )
            return result, action, error
        return None, None, failure

    def take_notes(self, action: dict) -> None:
        notes = list(action.get("notes") or [])
        if action["tool"] == "note_issue":
            notes.append(action["args"])
        for note in notes:
            if not isinstance(note, dict):
                continue
            issue = {k: str(note.get(k, "")) for k in ("severity", "title", "detail")}
            known = {i["title"].strip().lower() for i in self.issues}
            if self.cfg.ledger and issue["title"].strip().lower() in known:
                continue  # the same title again is not a new issue
            self.issues.append(issue)

    def execute(self, turn: Turn, before: Observation) -> Observation:
        action = turn.action
        assert action is not None
        name, args = action["tool"], action["args"]
        with self.run_trace.tool(
            name=name, description=TOOL_DESCRIPTIONS[name], args=args, call_id=action["id"], step=turn.step
        ) as span:
            error = None
            after = before
            try:
                if name == "note_issue":
                    turn.result = f"noted ({len(self.issues)} so far)"
                else:
                    with self.run_trace.plain("browser.act", "browser"):
                        if name == "press":
                            keys = args.get("keys")
                            if isinstance(keys, str):
                                keys = [keys]
                            if not keys or not all(isinstance(k, str) for k in keys):
                                raise ValueError("press needs keys: a list of key names")
                            turn.result = self.browser.press(keys[:6])
                        elif name == "click":
                            turn.result = self.browser.click(text=args.get("text"), x=args.get("x"), y=args.get("y"))
                        else:
                            turn.result = self.browser.wait(args.get("ms", 500))
                if name != "note_issue":
                    with self.run_trace.plain("browser.observe", "browser") as look:
                        after = self.browser.observe()
                        for key, value in after.timings_ms.items():
                            look.set_attribute(f"playtrace.{key}_ms", round(value, 1))
                    turn.changed = differs(before, after)
                    if self.cfg.stall_feedback and not turn.changed:
                        turn.result += ". Nothing on the page changed."
            except Exception as exc:  # a tool that cannot do what was asked is data, not a crash
                error = type(exc).__name__
                turn.result = f"tool failed: {str(exc).splitlines()[0][:200]}"
                turn.changed = False
                tracing.capture(exc)
            self.run_trace.finish_tool(span, result=turn.result, changed=turn.changed, error=error)
        return after

    # -- results ---------------------------------------------------------

    def make_report(self, args: dict) -> dict:
        issues = list(self.issues)
        seen = {i["title"].strip().lower() for i in issues}
        for item in args.get("issues") or []:
            if isinstance(item, dict) and str(item.get("title", "")).strip().lower() not in seen:
                issues.append({k: str(item.get(k, "")) for k in ("severity", "title", "detail")})
                seen.add(str(item.get("title", "")).strip().lower())
        feel = args.get("feel") or []
        if isinstance(feel, str):
            feel = [feel]
        return {
            "summary": str(args.get("summary", "")),
            "progress": str(args.get("progress", "")),
            "issues": issues,
            "feel": [str(f) for f in feel],
        }

    def progress(self, texts: list[str]) -> tuple[int | None, bool]:
        """(highest level number the page showed, whether the end screen was reached)."""
        level = None
        if self.game.progress_regex:
            found = [int(m.group(1)) for t in texts for m in [re.search(self.game.progress_regex, t)] if m]
            level = max(found) if found else None
        won = bool(self.game.win_regex) and any(re.search(self.game.win_regex, t) for t in texts)
        return level, won

    def totals(self, outcome: RunOutcome, obs: Observation) -> dict:
        calls = [s["model"] for s in outcome.steps if s.get("model")]
        if outcome.report_call:
            calls.append(outcome.report_call)
        level, won = self.progress([t.observation.text for t in self.turns] + [obs.text])
        game_tools = [t for t in self.turns if t.action and not t.error and t.action["tool"] in ("press", "click", "wait")]
        return {
            "model_calls": len(calls),
            "model_requests": sum(len(c["requests"]) for c in calls),
            "cli_own_tool_calls": sum(1 for c in calls for x in c["sides"] if x["kind"] == "tool"),
            "cli_boot_s": round(sum(c["boot_s"] for c in calls), 2),
            "aux_model_tokens": sum(a["input"] + a["output"] for c in calls for a in c["aux_models"].values()),
            "input_tokens": sum(c["usage"]["input_total"] for c in calls),
            "output_tokens": sum(c["usage"]["output"] for c in calls),
            "cli_cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
            "model_wall_s": round(sum(c["wall_s"] for c in calls), 2),
            "game_actions": len(game_tools),
            "stalled_actions": sum(1 for t in game_tools if t.changed is False),
            "invalid_replies": sum(1 for t in self.turns if t.error),
            "failed_model_calls": self.failed_calls,
            "issues_reported": len(outcome.report.get("issues", [])),
            "progress": level,
            "game_completed": won,
            "finished_by_model": not outcome.report.get("forced", False) and outcome.report_call is None,
        }
