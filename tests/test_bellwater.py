"""Bellwater's English HUD and Crossings menu text, without a network or browser."""

import re

import pytest

from playtrace.config import GAMES


@pytest.mark.parametrize(
    ("win_text", "menu_text", "progress", "completed"),
    [
        pytest.param("", "0 of 24 lights lit", 0, False, id="start"),
        pytest.param(
            "Light delivered in 7 moves. That is the shortest crossing there is.",
            "1 of 24 lights lit",
            1,
            False,
            id="level",
        ),
        pytest.param(
            "Light delivered in 20 moves. That is the shortest crossing there is. "
            "Chapter complete. The bell rings over Harbor Mouth.",
            "6 of 24 lights lit",
            6,
            False,
            id="chapter",
        ),
        pytest.param(
            "Light delivered in 24 moves. That is the shortest crossing there is.",
            "23 of 24 lights lit",
            23,
            False,
            id="penultimate",
        ),
        pytest.param(
            "Light delivered in 28 moves. That is the shortest crossing there is. "
            "Every light in Bellwater is burning. The harbor is safe.",
            "24 of 24 lights lit",
            24,
            True,
            id="end",
        ),
    ],
)
def test_bellwater_preset(win_text: str, menu_text: str, progress: int, completed: bool):
    game = GAMES["bellwater"]
    assert game.progress_regex is not None
    assert game.win_regex is not None

    match = re.search(game.progress_regex, menu_text)
    assert match is not None
    assert int(match.group(1)) == progress
    assert re.search(game.progress_regex, win_text) is None
    assert re.search(game.win_regex, menu_text) is None
    assert bool(re.search(game.win_regex, win_text)) is completed
