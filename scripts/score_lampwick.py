"""Which of Lampwick's three seeded defects does a playtest report name?

usage: python scripts/score_lampwick.py runs/<run_id>/run.json [...]

The check is a keyword match on the issues of the report (title + detail), so it
can be fooled; the reports are short enough to read as well.
"""

import json
import re
import sys

DEFECTS = {
    "counter": lambda t: re.search(r"step|counter|count", t) and re.search(r"wall|block|bump|locked|without moving|did not move|didn't move", t),
    "restart": lambda t: re.search(r"restart|\br\b", t) and re.search(r"key", t),
    "undo": lambda t: re.search(r"undo|\bz\b", t) and re.search(r"error|exception|typeerror|crash|console|uncaught", t),
}


def score(report: dict) -> dict:
    texts = [(i.get("title", "") + " " + i.get("detail", "")).lower() for i in report.get("issues", [])]
    return {name: any(bool(test(t)) for t in texts) for name, test in DEFECTS.items()}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        record = json.load(open(path, encoding="utf-8"))
        found = score(record["report"])
        print(record["run_id"], record["config"]["variant"], f"{sum(found.values())}/3", found)
