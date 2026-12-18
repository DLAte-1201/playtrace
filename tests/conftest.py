import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Tests never send anything to Sentry and never start a model.
os.environ.pop("SENTRY_DSN", None)


@pytest.fixture(scope="session")
def lampwick_url():
    from playtrace.cli import serve_bundled_game

    server, url = serve_bundled_game("lampwick")
    yield url
    server.shutdown()
