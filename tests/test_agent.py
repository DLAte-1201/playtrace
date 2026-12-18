"""The loop, without a model: scripted replies against the bundled game."""

import json
from pathlib import Path

from helpers import ScriptedBackend

from playtrace.agent import parse_action, system_prompt
from playtrace.cli import run_once
from playtrace.config import GAMES, variant
from playtrace.models import ReplayBackend, Usage


def call(tool, **args):
    return json.dumps({"thought": "t", "tool": tool, "args": args})


def test_parse_action_accepts_plain_and_fenced_json():
    action, error = parse_action('{"thought": "go", "tool": "press", "args": {"keys": ["ArrowUp"]}}')
    assert error is None and action["tool"] == "press"
    action, error = parse_action('```json\n{"tool": "wait", "args": {"ms": 100}}\n```')
    assert error is None and action["args"] == {"ms": 100}


def test_parse_action_takes_the_first_object_when_prose_follows():
    action, error = parse_action('{"tool": "wait", "args": {}} and then {"oops"')
    assert error is None and action["tool"] == "wait"


def test_parse_action_names_what_is_wrong():
    assert parse_action("I will press up.")[1] == "no_json"
    assert parse_action('{"tool": "press", "args": ')[1] == "invalid_json"
    assert parse_action('{"thought": "x"}')[1] == "no_tool"
    assert parse_action('{"tool": "teleport", "args": {}}')[1] == "unknown_tool"
    assert parse_action('{"tool": "press", "args": "ArrowUp"}')[1] == "invalid_args"


def test_usage_total_includes_cache():
    usage = Usage(input_fresh=4, cache_read=69828, cache_write=35064, output=541)
    assert usage.input_total == 104896


def test_system_prompt_states_the_budget_and_every_tool():
    prompt = system_prompt(variant("v0", max_steps=7))
    assert "7 tool calls" in prompt
    for tool in ("press", "click", "wait", "note_issue", "finish"):
        assert f"- {tool}:" in prompt


def test_full_session_counts_stalls_bad_replies_and_issues(tmp_path: Path):
    backend = ScriptedBackend(
        [
            call("press", keys=["ArrowUp"]),  # wall: in the faulty build the counter moves, so the page changes
            "Let me think about this.",  # not a tool call
            call("press", keys=["z", "ArrowRight"]),  # works
            call("click", text="No such button"),  # tool error
            call("note_issue", severity="bug", title="Counter counts bumps", detail="pressed up at a wall"),
            call("finish", summary="s", progress="room 1", issues=[{"severity": "ux", "title": "Other", "detail": "d"}], feel=["calm"]),
        ],
        two_requests_on={1},
    )
    record = run_once(variant("v0", max_steps=8), GAMES["lampwick"], backend=backend, out_dir=tmp_path)
    totals = record["totals"]
    assert totals["model_calls"] == 6
    assert totals["model_requests"] == 7  # call 1 held two requests
    assert totals["cli_own_tool_calls"] == 1
    assert totals["invalid_replies"] == 1
    assert totals["game_actions"] == 3
    assert totals["stalled_actions"] == 1  # the failed click
    assert totals["finished_by_model"] is True
    assert [i["title"] for i in record["report"]["issues"]] == ["Counter counts bumps", "Other"]
    assert totals["progress"] == 1 and totals["game_completed"] is False
    assert (tmp_path / record["run_id"] / "report.md").read_text(encoding="utf-8").startswith("# Playtest report")


def test_session_without_finish_gets_one_marked_report_call(tmp_path: Path):
    backend = ScriptedBackend([call("press", keys=["ArrowRight"]), call("press", keys=["ArrowRight"]), call("finish", summary="late")])
    record = run_once(variant("v0", max_steps=2), GAMES["lampwick"], backend=backend, out_dir=tmp_path)
    assert record["report_call"] is not None
    assert record["report"]["summary"] == "late"
    assert record["totals"]["finished_by_model"] is False
    assert record["totals"]["model_calls"] == 3


def test_replay_reproduces_a_recorded_session(tmp_path: Path):
    backend = ScriptedBackend(
        [call("press", keys=["ArrowRight", "ArrowRight"]), call("press", keys=["ArrowDown", "ArrowDown"]), call("finish", summary="got the key")],
        two_requests_on={2},
    )
    first = run_once(variant("v0", max_steps=4), GAMES["lampwick"], backend=backend, out_dir=tmp_path)
    recording = json.loads((tmp_path / first["run_id"] / "run.json").read_text(encoding="utf-8"))
    again = run_once(variant("v0", max_steps=4), GAMES["lampwick"], backend=ReplayBackend(recording, speed=1000), out_dir=tmp_path, replay=True)
    assert [s["page_text"] for s in again["steps"]] == [s["page_text"] for s in first["steps"]]
    for key in ("model_calls", "model_requests", "input_tokens", "output_tokens", "cli_own_tool_calls"):
        assert again["totals"][key] == first["totals"][key]
    assert "Key in hand" in again["steps"][1]["page_text"]


def test_the_shipped_recording_of_a_real_run_replays_exactly(tmp_path: Path, monkeypatch):
    """The reviewer path in README.md: a real recorded session, replayed without a model."""
    from playtrace import cli
    from playtrace.cli import main

    monkeypatch.setattr(cli, "load_env", lambda: None)  # never send test spans anywhere

    recording = Path(__file__).resolve().parent.parent / "recordings" / "lampwick_v6_opus.json"
    assert main(["replay", str(recording), "--out", str(tmp_path), "--speed", "1000"]) == 0
    (run_dir,) = list(tmp_path.iterdir())
    again = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    original = json.loads(recording.read_text(encoding="utf-8"))
    assert again["replay"] is True
    for key in ("model_calls", "input_tokens", "output_tokens", "game_completed", "progress"):
        assert again["totals"][key] == original["totals"][key]
