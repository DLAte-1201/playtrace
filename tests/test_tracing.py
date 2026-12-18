"""What is actually sent to Sentry, checked against Sentry's manual-instrumentation rules.

The SDK is started with a transport that keeps envelopes in memory, a scripted
session is played, and the spans are read back out of the envelopes.
"""

import json
from pathlib import Path

import pytest
import sentry_sdk
from helpers import ScriptedBackend
from sentry_sdk.transport import Transport

from playtrace import tracing
from playtrace.cli import run_once
from playtrace.config import GAMES, variant


class Memory(Transport):
    envelopes = []

    def capture_envelope(self, envelope):
        Memory.envelopes.append(envelope)


def value(attribute):
    return attribute["value"] if isinstance(attribute, dict) and "value" in attribute else attribute


@pytest.fixture()
def spans(tmp_path: Path, monkeypatch):
    Memory.envelopes = []
    monkeypatch.setenv("SENTRY_DSN", "https://public@o0.ingest.sentry.io/0")
    real_init = sentry_sdk.init
    monkeypatch.setattr(sentry_sdk, "init", lambda **kw: real_init(transport=Memory, **kw))

    def reply(tool, **args):
        return json.dumps({"thought": "why", "tool": tool, "args": args})

    backend = ScriptedBackend(
        [
            reply("press", keys=["ArrowRight"]),
            "no json here",
            reply("click", text="No such button"),
            reply("finish", summary="done", issues=[], feel=[]),
        ],
        two_requests_on={1},
    )
    record = run_once(variant("v0", max_steps=5), GAMES["lampwick"], backend=backend, out_dir=tmp_path)
    tracing.flush()
    found = []
    for envelope in Memory.envelopes:
        for item in envelope.items:
            payload = item.payload.json if item.payload.json is not None else json.loads(item.payload.get_bytes())
            if isinstance(payload, dict) and "items" in payload:
                found += [i for i in payload["items"] if "span_id" in i]
    sentry_sdk.get_client().close()
    assert found, "no spans were sent"
    for span in found:
        span["attrs"] = {k: value(v) for k, v in span.get("attributes", {}).items()}
    return record, found


def by_op(spans, op):
    return [s for s in spans if s["attrs"].get("sentry.op") == op]


def test_one_trace_one_agent_span(spans):
    record, found = spans
    assert {s["trace_id"] for s in found} == {record["trace_id"]}
    (agent,) = by_op(found, "gen_ai.invoke_agent")
    assert agent["name"] == "invoke_agent playtrace"
    assert agent["attrs"]["gen_ai.operation.name"] == "invoke_agent"
    assert agent["attrs"]["gen_ai.agent.name"] == "playtrace"
    assert json.loads(agent["attrs"]["gen_ai.input.messages"])[0]["role"] == "user"


def test_chat_spans_follow_the_conventions(spans):
    record, found = spans
    chats = by_op(found, "gen_ai.chat")
    assert len(chats) == record["totals"]["model_requests"] == 5
    for chat in chats:
        a = chat["attrs"]
        assert chat["name"] == "chat claude-sonnet-5-5"
        assert a["gen_ai.operation.name"] == "chat"
        assert a["gen_ai.provider.name"] == "anthropic"
        assert a["gen_ai.request.model"] == a["gen_ai.response.model"] == "claude-sonnet-5-5"
        assert a["gen_ai.agent.name"] == "playtrace"
        assert a["gen_ai.conversation.id"] == record["run_id"]
        # input_tokens is the total: cache read and cache write are parts of it
        assert a["gen_ai.usage.input_tokens"] >= a["gen_ai.usage.cache_read.input_tokens"] + a["gen_ai.usage.cache_creation.input_tokens"]
        assert a["gen_ai.usage.total_tokens"] == a["gen_ai.usage.input_tokens"] + a["gen_ai.usage.output_tokens"]
        messages = json.loads(a["gen_ai.input.messages"])
        assert messages[0]["role"] == "user" and "Playtest" in messages[0]["parts"][0]["content"]
        json.loads(a["gen_ai.output.messages"])
        json.loads(a["gen_ai.tool.definitions"])
        assert chat["end_timestamp"] >= chat["start_timestamp"]


def test_tokens_in_sentry_equal_tokens_reported_by_the_cli(spans):
    record, found = spans
    chats = by_op(found, "gen_ai.chat")
    assert sum(c["attrs"]["gen_ai.usage.input_tokens"] for c in chats) == record["totals"]["input_tokens"]
    assert sum(c["attrs"]["gen_ai.usage.output_tokens"] for c in chats) == record["totals"]["output_tokens"]


def test_the_cli_own_tool_attempt_is_visible_as_a_failed_tool_span(spans):
    _, found = spans
    own = [s for s in by_op(found, "gen_ai.execute_tool") if s["attrs"].get("playtrace.tool_owner") == "cli"]
    assert len(own) == 1
    assert own[0]["status"] == "error"
    assert own[0]["attrs"]["gen_ai.tool.name"] == "press"
    wrapper = [s for s in by_op(found, "cli.call") if s["attrs"]["playtrace.cli.requests"] == 2]
    assert len(wrapper) == 1 and own[0]["parent_span_id"] == wrapper[0]["span_id"]


def test_tool_spans_and_failures(spans):
    _, found = spans
    tools = [s for s in by_op(found, "gen_ai.execute_tool") if "playtrace.tool_owner" not in s["attrs"]]
    assert [t["attrs"]["gen_ai.tool.name"] for t in sorted(tools, key=lambda s: s["start_timestamp"])] == ["press", "click", "finish"]
    press, click, _ = sorted(tools, key=lambda s: s["start_timestamp"])
    assert press["name"] == "execute_tool press"
    assert json.loads(press["attrs"]["gen_ai.tool.call.arguments"]) == {"keys": ["ArrowRight"]}
    assert press["attrs"]["playtrace.state_changed"] is True
    assert click["status"] == "error" and click["attrs"]["error.type"] == "LookupError"
    assert click["attrs"]["playtrace.state_changed"] is False


def test_a_reply_that_is_not_a_tool_call_marks_the_chat_span(spans):
    _, found = spans
    bad = [c for c in by_op(found, "gen_ai.chat") if c["status"] == "error"]
    assert len(bad) == 1 and bad[0]["attrs"]["error.type"] == "no_json"


def test_long_sessions_keep_input_messages_valid_json():
    messages = [tracing.text_message("user", "Playtest the game")]
    for turn in range(60):
        messages.append(tracing.text_message("user", f"turn {turn} " + "x" * 900))
        messages.append(tracing.text_message("assistant", "y" * 200))
    text = tracing._messages_json(messages)
    parsed = json.loads(text)
    assert len(text) <= tracing.MAX_ATTR_CHARS
    assert parsed[0]["parts"][0]["content"] == "Playtest the game"
    assert "not recorded here" in parsed[1]["parts"][0]["content"]
