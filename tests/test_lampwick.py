"""The bundled game: it can be finished, and its three seeded defects are real."""

import pytest

from playtrace.browser import GameBrowser, differs

ROOM1 = ["ArrowRight", "ArrowRight", "ArrowDown", "ArrowDown", "ArrowUp", "ArrowUp", "ArrowLeft", "ArrowLeft"] + [
    "ArrowDown"
] * 4 + ["ArrowRight"] * 6
ROOM2 = (
    ["ArrowDown"] * 4 + ["ArrowRight"] * 2 + ["ArrowUp"] * 4 + ["ArrowRight"] * 2 + ["ArrowDown"] * 4
    + ["ArrowRight"] * 2 + ["ArrowUp"] * 4
)
ROOM3 = ["ArrowLeft", "ArrowUp", "ArrowUp", "ArrowRight", "ArrowRight", "ArrowUp", "ArrowUp"] + ["ArrowLeft"] * 6


@pytest.fixture()
def game(lampwick_url):
    """Opens one build at a time; the previous browser is closed first."""
    state = {"browser": None}

    def open_build(suffix=""):
        if state["browser"]:
            state["browser"].close()
        state["browser"] = GameBrowser(settle_ms=0)
        state["browser"].open(lampwick_url + suffix)
        return state["browser"]

    yield open_build
    if state["browser"]:
        state["browser"].close()


def press(browser, keys):
    for start in range(0, len(keys), 6):
        browser.press(keys[start : start + 6])


def test_all_three_rooms_can_be_finished(game):
    browser = game("?bugs=0")
    press(browser, ROOM1)
    assert "Room 2 / 3" in browser.observe().text
    press(browser, ROOM2)
    assert "Room 3 / 3" in browser.observe().text
    press(browser, ROOM3)
    assert "The end" in browser.observe().text


def test_defect_counter(game):
    for suffix, expected in (("", "1 steps"), ("?bugs=0", "0 steps")):
        browser = game(suffix)
        browser.press(["ArrowUp"])  # a wall
        assert expected in browser.observe().text


def test_defect_restart_keeps_key(game):
    for suffix, expected in (("", "Key in hand"), ("?bugs=0", "Find the key")):
        browser = game(suffix)
        press(browser, ROOM1[:4])
        assert "Key in hand" in browser.observe().text
        browser.press(["r"])
        assert expected in browser.observe().text


def test_defect_undo_throws(game):
    faulty = game("")
    faulty.press(["z"])
    assert any("TypeError" in line for line in faulty.observe().console)
    clean = game("?bugs=0")
    clean.press(["z"])
    assert clean.observe().console == []


def test_change_detection(game):
    browser = game("?bugs=0")
    before = browser.observe()
    browser.press(["ArrowUp"])  # blocked, clean build: nothing changes
    assert not differs(before, browser.observe())
    browser.press(["ArrowRight"])
    assert differs(before, browser.observe())
