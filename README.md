# playtrace

A playtest agent for browser games, traced end to end with Sentry Agent Tracing.

playtrace opens a game in a headless Chromium, shows a model the screenshot and
the page text, asks it for one action (press keys, click, wait, note an issue,
finish), does that action, and repeats. At the end it writes a bug and feel
report. Every model call, every game action and every token count goes to
Sentry as `gen_ai.*` spans, so a playtest can be read in Sentry as a trace, as
an agent run and as a conversation.

The model is reached through the Claude Code command line program in print mode
(`claude -p`), which is already signed in on the machine. There is no API key
in this project. Because the model is behind a CLI, nothing is instrumented
automatically: the spans are written by hand following Sentry's
[manual instrumentation guide](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/),
and the token counts are copied from the CLI's own JSON result.

The repository ships its own test game, **Lampwick**, a three-room grid puzzle
with three defects switched on (`games/lampwick/KNOWN_BUGS.md`). A report can
therefore be scored: did the agent find the defects that are really there?

## Five-minute path for a reviewer

Requirements: Python 3.11 or newer.

```
pip install -r requirements.txt
python -m playwright install chromium
python -m pytest -q
```

The tests need no model and no Sentry account. They play scripted sessions
against Lampwick, check that each seeded defect is real, and check the spans
that would be sent to Sentry against the manual-instrumentation rules (span
ops, `gen_ai.usage.*` totals, tool spans, failed tool spans).

**Replay a real session into your own Sentry, without any model access.**
`recordings/` holds a session that was recorded from a real run (model
`claude-opus-5-5`, agent version v6). The replay drives the real game in a
real browser, feeds the recorded model replies back in order, and sends the
whole trace to the DSN you give it. Token counts, model name and the shape of
every call are the recorded ones; durations are the recorded ones divided by
`--speed`; every span carries `playtrace.replay = true` and the environment is
`replay`.

```
set SENTRY_DSN=https://<key>@<org>.ingest.sentry.io/<project>     (PowerShell: $env:SENTRY_DSN="...")
python -m playtrace replay recordings/lampwick_v6_opus.json --speed 5
```

Then open **Explore > Agents** in Sentry, pick the `replay` environment, and
open the conversation or the trace. Without `SENTRY_DSN` the replay still runs
and only checks that the game answered exactly as in the recording.

**A live run** needs Claude Code installed and signed in:

```
python -m playtrace run --game lampwick --variant v6
python -m playtrace run --url https://example.com/your-game/ --variant v6
```

The `--game bellwater` preset opens [Bellwater: Last Crossing](https://hardcoalgames.com/bellwater/),
with 24 crossings across four chapters. The Crossings menu shows progress as
`n of 24 lights lit`. Clearing all 24 crossings shows
“Every light in Bellwater is burning. The harbor is safe.”

Each run writes `runs/<run_id>/run.json` (everything, including per-call usage),
`report.md` (the playtest report) and one screenshot per turn.
`python scripts/score_lampwick.py runs/*/run.json` says which seeded defects a
report names.

## What is sent to Sentry

```
playtest <game>                       playtrace.session      one playtest run, one trace
├── browser.open                      browser
└── invoke_agent playtrace            gen_ai.invoke_agent    the whole agent run, report as output
    ├── claude -p                     cli.call               one start of the model CLI
    │   ├── cli.boot                  cli                    process start until the CLI is ready
    │   ├── cli.hook SessionStart     cli.hook               start-up hooks the CLI ran (v0 only)
    │   ├── chat <model>              gen_ai.chat            one model request, with gen_ai.usage.*
    │   ├── execute_tool <name>       gen_ai.execute_tool    a tool of the CLI itself, if the model reached for one
    │   └── cli.exit                  cli                    reply received until the process is gone
    ├── execute_tool press            gen_ai.execute_tool    one of the agent's own actions
    │   ├── browser.act               browser
    │   └── browser.observe           browser
    └── ...
```

All Sentry calls are in `playtrace/tracing.py`:

| Sentry feature | Where |
|---|---|
| `sentry_sdk.init`, one trace per run (`new_trace`) | `tracing.init`, `Run.session` |
| `gen_ai.invoke_agent` span with input, output and tool definitions | `Run.agent`, `Run.finish_agent` |
| `gen_ai.chat` spans with `gen_ai.usage.input_tokens` (cache included), `output_tokens`, `cache_read`, `cache_creation`, `reasoning` | `Run.finish_model_call` |
| `gen_ai.execute_tool` spans with arguments, result and error status | `Run.tool`, `Run.finish_tool` |
| Failed tool calls the CLI attempted on its own, marked `playtrace.tool_owner = cli` | `Run.finish_model_call` |
| Conversations: `gen_ai.conversation.id` and `sentry_sdk.ai.set_conversation_id` | `Run.session` and every gen_ai span |
| Exceptions from tools and from the CLI | `tracing.capture` |

The CLI reports only after it exits, so the spans inside a call are laid out
afterwards from the times at which its `stream-json` events arrived
(`models.ClaudeCLI.complete`).

## What the traces showed, and the versions that followed

Each version is a fix for something seen in Sentry. All versions stay in
`playtrace/config.py` so every measurement can be repeated
(`--variant v0` ... `--variant v6`).

| version | change | what in the traces led to it |
|---|---|---|
| v0 | the agent as first written: `claude -p` as installed, ordinary chat loop | |
| v1 | CLI started lean: own system prompt only, no CLI tools, settings, skills, MCP servers or hooks | each `cli.call` carried about 85,000 input tokens (about 58,000 per `chat` span) for a prompt of a few thousand characters; every `cli.call` spent about 6.7 s in `cli.boot` with six `cli.hook SessionStart` children; 16 of 34 calls held two `chat` spans because the model reached for a tool of the CLI |
| v2 | answers through the CLI's schema-checked output; a silent call is stopped after 45 s and tried once more | v1 `chat` spans marked `no_json`, and two `cli.call` spans that ran 180 s with no reply |
| v3 | the system prompt stops calling the actions "tools" | v2 traces full of failed `execute_tool press` spans owned by the CLI: the model tried to call `press` as a function, which cost a second request each time |
| v4 | append-only prompt, so each call's prompt starts with the previous one | `gen_ai.usage.cache_read.input_tokens` was 17 % of input in v3: every call paid to write the cache again |
| v5 | the brief asks for deliberate attempts to break the game; a no-change action is said in words; any answer can carry issue notes | v4 runs finished the game and reported none of Lampwick's three defects |
| v6 | issues already recorded are shown every turn; a "frozen game" finding must be checked with a second input; no early hand-in | one v5 report listed 21 issues, 10 of them the same undo TypeError under different titles; the other v5 run handed in after 5 of 16 turns on a "game freezes" finding that was not true |

## Measured before and after

Final comparison on Lampwick (defects on), a 16-turn budget, model
`claude-opus-5-5` through `claude -p` 2.1.336, three runs per version, all on
2026-12-18. Token, time and cost numbers are read back out of Sentry
(`scripts/sentry_numbers.py` and Explore aggregates over the spans); the defect
count comes from the reports.

| per run | v0 (as first written) | v6 (after the fixes) |
|---|---|---|
| input tokens (mean) | 907,502 | 200,179 |
| share of input read from the prompt cache | 34.5 % | 87.2 % |
| CLI list-price cost (mean) | $4.94 | $0.38 |
| `invoke_agent` span, mean / median | 345.4 s / 195.4 s | 126.0 s / 127.5 s |
| `cli.boot` per call, p50 | 6.56 s (44 calls) | 1.14 s (48 calls) |
| slowest `cli.exit` (reply received until process gone) | 280.7 s | 4.0 s |
| `cli.hook SessionStart` spans | 88 | 0 |
| calls to a second model the CLI made on its own (claude-haiku-5-5), all 3 runs | 44 calls, 136,158 input tokens | 0 |
| Lampwick defects named in the report | 1 of 3 in every run | 2 of 3 in every run |

The model's own request time was the same in both (`gen_ai.chat` p50 3.9 s in
v0, 4.5 s in v6); the difference is what the harness sent and did around it.

The ladder from v0 to v6 was measured earlier the same day on
`claude-sonnet-5-5`, with 12 turns on Bellwater and 16 turns on Lampwick.
The Bellwater measurements are from the original three-level build.

Means per run:

| step | game | runs | input tokens | model requests / CLI calls | CLI-owned tool calls | CLI cost | run time | Lampwick defects named |
|---|---|---|---|---|---|---|---|---|
| v0 | Bellwater | 3 | 966,912 | 16.7 / 11.3 | 5.3 | $1.86 | 144.5 s | |
| v1 | Bellwater | 3 | 35,779 | 4.3 / 4.3 | 0 | $0.15 | 139.4 s (two runs hung 180 s) | |
| v2 | Bellwater | 3 | 102,762 | 14.0 / 9.0 | 5.0 | $0.28 | 51.8 s | |
| v3 | Bellwater | 3 | 80,076 | 9.7 / 9.7 | 0 | $0.30 | 45.2 s | |
| v4 | Bellwater | 3 | 81,120 | 10.0 / 9.7 | 0.3 | $0.10 | 44.8 s | |
| v4 | Lampwick | 2 | 114,154 | 12.0 / 12.0 | 0 | $0.12 | 58.8 s | 0, 0 |
| v5 | Lampwick | 2 | 111,068 | 10.5 / 10.0 | 0 | $0.11 | 56.0 s | 3, 3 |
| v6 | Lampwick | 3 | 154,756 | 14.3 / 13.3 | 0.7 | $0.14 | 65.0 s | 2, 3, 2 |

## Limits

- The model is reached through a CLI, so spans are written by hand. Request
  start and end inside a call are the arrival times of the CLI's stream
  events, not the provider's own timings.
- Cost is the CLI's own list-price estimate (`total_cost_usd`) and Sentry's
  estimate from the token counts; the runs were made on a subscription, so no
  money was charged per call.
- Each version was measured on a handful of runs; the numbers show large
  effects, not small ones.
- Lampwick's defect score is a keyword match on the report
  (`scripts/score_lampwick.py`); the reports are short enough to read as well.

## Licence

MIT, Copyright (c) 2026 ReSeorch.AI. See `LICENSE`.
