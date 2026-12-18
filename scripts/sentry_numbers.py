"""Read the before/after numbers back out of Sentry, not out of local files.

Every number in the comparison table is an aggregate over spans that playtrace
sent to Sentry, fetched through Sentry's Events API (dataset=spans). Runs are
told apart by the `playtrace.run_id` attribute and versions by `playtrace.variant`.

usage:
    set SENTRY_AUTH_TOKEN, SENTRY_ORG and SENTRY_PROJECT_ID (in .env or the environment)
    python scripts/sentry_numbers.py [--game lampwick] [--model claude-opus-5-5] [--period 30d] [--json out.json]

The token needs the `org:read` and `project:read` scopes.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

Fetch = Callable[[str], dict]  # path with query string -> decoded JSON body

# (name, span filter, fields). Everything is grouped by run.
QUERIES = {
    "chat": (
        "span.op:gen_ai.chat",
        [
            "playtrace.run_id",
            "playtrace.variant",
            "playtrace.game",
            "gen_ai.request.model",
            "count()",
            "sum(gen_ai.usage.input_tokens)",
            "sum(gen_ai.usage.output_tokens)",
            "sum(gen_ai.usage.cache_read.input_tokens)",
        ],
    ),
    "cli_call": (
        "span.op:cli.call",
        [
            "playtrace.run_id",
            "count()",
            "sum(span.duration)",
            "sum(tags[playtrace.cli.cost_usd,number])",
            "sum(tags[playtrace.cli.boot_ms,number])",
        ],
    ),
    "cli_tool": (
        "span.op:gen_ai.execute_tool playtrace.tool_owner:cli",
        ["playtrace.run_id", "count()"],
    ),
    "agent_tool": (
        "span.op:gen_ai.execute_tool !playtrace.tool_owner:cli",
        ["playtrace.run_id", "count()"],
    ),
    "agent": (
        "span.op:gen_ai.invoke_agent",
        ["playtrace.run_id", "sum(span.duration)"],
    ),
}


def token_fetch(base: str, token: str) -> Fetch:
    def fetch(path: str) -> dict:
        request = urllib.request.Request(base.rstrip("/") + path, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    return fetch


def query(fetch: Fetch, org: str, project: str, span_filter: str, fields: list[str], period: str, extra: str) -> list[dict]:
    params = [
        ("dataset", "spans"),
        ("statsPeriod", period),
        ("per_page", "100"),
        ("project", project),
        ("environment", "playtest"),
        ("query", f"{span_filter} {extra}".strip()),
    ] + [("field", f) for f in fields]
    body = fetch(f"/api/0/organizations/{org}/events/?" + urllib.parse.urlencode(params))
    return body["data"]


def collect(fetch: Fetch, org: str, project: str, *, period: str = "30d", game: str = "", model: str = "") -> dict:
    """Per-run numbers, as Sentry aggregates them."""
    extra = " ".join(x for x in (f"playtrace.game:{game}" if game else "",) if x)
    rows = {name: query(fetch, org, project, f, fields, period, extra) for name, (f, fields) in QUERIES.items()}
    runs: dict[str, dict] = {}
    for row in rows["chat"]:
        if model and row["gen_ai.request.model"] != model:
            continue
        run = runs.setdefault(row["playtrace.run_id"], {"run_id": row["playtrace.run_id"], "models": []})
        run.update(variant=row["playtrace.variant"], game=row["playtrace.game"])
        run["models"].append(row["gen_ai.request.model"])
        run["model_requests"] = run.get("model_requests", 0) + row["count()"]
        run["input_tokens"] = run.get("input_tokens", 0) + (row["sum(gen_ai.usage.input_tokens)"] or 0)
        run["output_tokens"] = run.get("output_tokens", 0) + (row["sum(gen_ai.usage.output_tokens)"] or 0)
        run["cache_read_tokens"] = run.get("cache_read_tokens", 0) + (row["sum(gen_ai.usage.cache_read.input_tokens)"] or 0)
    for row in rows["cli_call"]:
        run = runs.get(row["playtrace.run_id"])
        if run is not None:
            run["cli_calls"] = row["count()"]
            run["cli_time_s"] = round(row["sum(span.duration)"] / 1000, 2)
            run["cli_cost_usd"] = round(row["sum(tags[playtrace.cli.cost_usd,number])"] or 0, 4)
            run["cli_boot_s"] = round((row["sum(tags[playtrace.cli.boot_ms,number])"] or 0) / 1000, 2)
    for name, key in (("cli_tool", "failed_cli_tool_calls"), ("agent_tool", "agent_tool_calls")):
        for row in rows[name]:
            run = runs.get(row["playtrace.run_id"])
            if run is not None:
                run[key] = row["count()"]
    for row in rows["agent"]:
        run = runs.get(row["playtrace.run_id"])
        if run is not None:
            run["agent_time_s"] = round(row["sum(span.duration)"] / 1000, 2)
    for run in runs.values():
        run.setdefault("failed_cli_tool_calls", 0)
        run["models"] = sorted(set(run["models"]))
    return {"runs": sorted(runs.values(), key=lambda r: r["run_id"]), "raw": rows}


METRICS = [
    "input_tokens",
    "output_tokens",
    "model_requests",
    "cli_calls",
    "cli_time_s",
    "cli_boot_s",
    "cli_cost_usd",
    "failed_cli_tool_calls",
    "agent_tool_calls",
    "agent_time_s",
]


def by_variant(runs: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for variant in sorted({r["variant"] for r in runs}):
        group = [r for r in runs if r["variant"] == variant]
        out[variant] = {"runs": len(group), "run_ids": [r["run_id"] for r in group]}
        for metric in METRICS:
            values = [r[metric] for r in group if metric in r]
            if values:
                out[variant][metric] = {
                    "mean": round(statistics.fmean(values), 2),
                    "min": min(values),
                    "max": max(values),
                }
    return out


def load_env() -> None:
    for folder in (Path.cwd(), Path(__file__).resolve().parent.parent):
        path = folder / ".env"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--period", default="30d")
    parser.add_argument("--json", help="also write the per-run rows and the raw API rows here")
    args = parser.parse_args()
    load_env()
    for key in ("SENTRY_AUTH_TOKEN", "SENTRY_ORG", "SENTRY_PROJECT_ID"):
        if not os.environ.get(key):
            print(f"{key} is not set", file=sys.stderr)
            return 2
    fetch = token_fetch(os.environ.get("SENTRY_API_BASE", "https://sentry.io"), os.environ["SENTRY_AUTH_TOKEN"])
    data = collect(fetch, os.environ["SENTRY_ORG"], os.environ["SENTRY_PROJECT_ID"], period=args.period, game=args.game, model=args.model)
    table = by_variant(data["runs"])
    for variant, numbers in table.items():
        cells = [f"{variant} (n={numbers['runs']})"]
        for metric in METRICS:
            if metric in numbers:
                cells.append(f"{metric}={numbers[metric]['mean']}")
        print("  ".join(cells))
    if args.json:
        Path(args.json).write_text(json.dumps({"by_variant": table, **data}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
