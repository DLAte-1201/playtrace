"""Command line entry: `python -m playtrace run ...` and `python -m playtrace replay ...`."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

from . import tracing
from .agent import ACTION_SCHEMA, TOOLS, Agent
from .browser import GameBrowser
from .config import GAMES, VARIANTS, Config, Game, variant
from .models import ClaudeCLI, ReplayBackend

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Read KEY=VALUE lines from .env (current folder or repo folder) without overriding the real environment."""
    for folder in (Path.cwd(), ROOT):
        path = folder / ".env"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep the run output readable
        pass


def serve_bundled_game(name: str) -> tuple[http.server.ThreadingHTTPServer, str]:
    folder = ROOT / "games" / name
    handler = functools.partial(_Quiet, directory=str(folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def run_once(
    cfg: Config,
    game: Game,
    *,
    backend,
    out_dir: Path,
    replay: bool = False,
    video: bool = False,
    url_suffix: str = "",
) -> dict:
    run_id = f"pt_{time.strftime('%Y%m%d_%H%M%S')}_{cfg.variant}_{secrets.token_hex(2)}"
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    server = None
    url = game.url
    if not url.startswith("http"):
        server, url = serve_bundled_game(url)
    url += url_suffix

    traced = tracing.init(release=cfg.release, environment="replay" if replay else "playtest")
    run = tracing.Run(
        run_id=run_id, game=game.name, variant=cfg.variant, harness=cfg.harness, replay=replay, conversation_id=run_id
    )
    browser = GameBrowser(image_scale=cfg.image_scale, video_dir=str(run_dir) if video else None)
    started = time.time()
    trace_id = ""
    try:
        with run.session(url) as root:
            trace_id = getattr(root, "trace_id", "") or ""
            with run.plain("browser.open", "browser"):
                browser.open(url)
            agent = Agent(cfg, game, url, backend, browser, run)
            with run.agent(model=backend.model, task=agent.task(), tools=TOOLS) as agent_span:
                outcome = agent.play(agent_span)
            for turn in agent.turns:
                if turn.observation.png:
                    (run_dir / f"step_{turn.step:02d}.png").write_bytes(turn.observation.png)
    finally:
        video_path = browser.close()
        if server:
            server.shutdown()
        tracing.flush()

    record = {
        "run_id": run_id,
        "trace_id": trace_id,
        "traced": traced,
        "replay": replay,
        "game": game.name,
        "url": url,
        "config": cfg.to_dict(),
        "provider": backend.provider,
        "command_name": backend.command_name,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "wall_s": round(time.time() - started, 2),
        "totals": outcome.totals,
        "report": outcome.report,
        "steps": outcome.steps,
        "report_call": outcome.report_call,
        "video": os.path.basename(video_path) if video_path else None,
    }
    (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    (run_dir / "report.md").write_text(report_markdown(record), encoding="utf-8")
    return record


def report_markdown(record: dict) -> str:
    report, totals = record["report"], record["totals"]
    lines = [
        f"# Playtest report: {record['game']}",
        "",
        f"Run `{record['run_id']}`, agent version {record['config']['variant']}, trace `{record['trace_id'] or 'not traced'}`.",
        "",
        "## Summary",
        report.get("summary", ""),
        "",
        "## Progress",
        report.get("progress", "") or "not stated",
        "",
        "## Issues",
    ]
    for issue in report.get("issues", []) or [{"severity": "", "title": "none reported", "detail": ""}]:
        lines.append(f"- **{issue['severity']}** {issue['title']}: {issue['detail']}".replace("****", "").strip())
    lines += ["", "## Feel"] + [f"- {item}" for item in report.get("feel", [])]
    lines += [
        "",
        "## Session numbers",
        f"- model calls: {totals['model_calls']}, input tokens: {totals['input_tokens']}, output tokens: {totals['output_tokens']}",
        f"- game actions: {totals['game_actions']}, of which changed nothing: {totals['stalled_actions']}",
        f"- replies that could not be used: {totals['invalid_replies']}",
        "",
    ]
    return "\n".join(lines)


def summary_line(record: dict) -> str:
    t = record["totals"]
    return (
        f"{record['run_id']}  calls={t['model_calls']}  requests={t['model_requests']}  in={t['input_tokens']}  out={t['output_tokens']}  "
        f"cli_cost=${t['cli_cost_usd']:.4f}  model_wall={t['model_wall_s']}s  actions={t['game_actions']}  "
        f"stalled={t['stalled_actions']}  invalid={t['invalid_replies']}  progress={t['progress']}  completed={t['game_completed']}  "
        f"issues={t['issues_reported']}  trace={record['trace_id']}"
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="playtrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="play a game with a live model and trace it")
    run_p.add_argument("--game", choices=sorted(GAMES), default="lampwick")
    run_p.add_argument("--url", help="test any other game: its address")
    run_p.add_argument("--variant", choices=sorted(VARIANTS), default=sorted(VARIANTS)[-1])
    run_p.add_argument("--steps", type=int, help="tool call budget (default: the variant's)")
    run_p.add_argument("--model", help="model name or alias passed to the CLI")
    run_p.add_argument("--runs", type=int, default=1)
    run_p.add_argument("--out", default=str(ROOT / "runs"))
    run_p.add_argument("--video", action="store_true", help="record the game page as a webm")
    run_p.add_argument("--url-suffix", default="", help="appended to the game address, e.g. ?bugs=0")

    rep_p = sub.add_parser("replay", help="re-run a recorded session without a model")
    rep_p.add_argument("recording", help="a run.json from an earlier run")
    rep_p.add_argument("--out", default=str(ROOT / "runs"))
    rep_p.add_argument("--speed", type=float, default=20.0, help="recorded model time is divided by this")
    rep_p.add_argument("--video", action="store_true")

    args = parser.parse_args(argv)
    load_env()

    if args.command == "run":
        overrides = {}
        if args.steps:
            overrides["max_steps"] = args.steps
        if args.model:
            overrides["model"] = args.model
        cfg = variant(args.variant, **overrides)
        if args.url:
            game = Game(name="custom", url=args.url, brief=f"the browser game at {args.url}.")
        else:
            game = GAMES[args.game]
        for _ in range(args.runs):
            backend = ClaudeCLI(
                model=cfg.model,
                harness=cfg.harness,
                timeout_s=cfg.call_timeout_s,
                schema=ACTION_SCHEMA if cfg.structured else None,
            )
            record = run_once(cfg, game, backend=backend, out_dir=Path(args.out), video=args.video, url_suffix=args.url_suffix)
            print(summary_line(record))
        return 0

    recording = json.loads(Path(args.recording).read_text(encoding="utf-8"))
    cfg = Config(**recording["config"])
    game = GAMES.get(recording["game"]) or Game(name=recording["game"], url=recording["url"], brief="")
    backend = ReplayBackend(recording, speed=args.speed)
    suffix = recording["url"].split("/", 3)[-1] if game.url == "lampwick" else ""
    record = run_once(cfg, game, backend=backend, out_dir=Path(args.out), replay=True, video=args.video, url_suffix=suffix)
    print(summary_line(record))
    same = [s.get("page_text") for s in record["steps"]] == [s.get("page_text") for s in recording["steps"]]
    print("game responded exactly as in the recording:", same)
    return 0 if same else 1
