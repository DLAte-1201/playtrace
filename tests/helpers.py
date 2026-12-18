"""A stand-in model for tests: replies come from a list, no process is started."""

import time

from playtrace.models import ModelResult, Request, Side, Usage


class ScriptedBackend:
    provider = "anthropic"
    command_name = "claude -p"
    model = "claude-sonnet-5-5"

    def __init__(self, replies, two_requests_on=()):
        self.replies = list(replies)
        self.two_requests_on = set(two_requests_on)  # call numbers where the CLI's own tool is tried first
        self.calls = 0

    def complete(self, system, blocks):
        self.calls += 1
        text = self.replies.pop(0)
        t = time.time()
        if self.calls in self.two_requests_on:
            requests = [
                Request(Usage(2, 17000, 35000, 40), t + 0.01, t + 0.02, "msg_a", "", [{"id": "tu_1", "name": "press", "input": {}}]),
                Request(Usage(2, 52000, 400, 60), t + 0.03, t + 0.04, "msg_b", text),
            ]
            sides = [Side("hook", "SessionStart", t, t + 0.005), Side("tool", "press", t + 0.02, t + 0.03, "{}", True)]
        else:
            requests = [Request(Usage(2, 500, 100, 60), t + 0.01, t + 0.04, "msg_a", text)]
            sides = []
        total = Usage(
            sum(r.usage.input_fresh for r in requests),
            sum(r.usage.cache_read for r in requests),
            sum(r.usage.cache_write for r in requests),
            sum(r.usage.output for r in requests),
        )
        return ModelResult(
            text=text,
            model=self.model,
            usage=total,
            requests=requests,
            sides=sides,
            stop_reason="end_turn",
            cost_usd=0.01,
            wall_s=0.05,
            started=t,
            ready=t + 0.01,
            replied=t + 0.04,
            ended=t + 0.05,
        )
