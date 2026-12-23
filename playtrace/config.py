"""Run settings, the versions of the agent that were measured, and the games."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Config:
    variant: str
    release: str
    model: str = "claude-opus-5-5"
    max_steps: int = 12
    # How the CLI is started: "default" (as installed) or "lean" (only our prompt).
    harness: str = "default"
    # What earlier turns the model is shown again:
    #   "full"   every earlier observation with its screenshot
    #   "text"   every earlier observation as text, only the newest screenshot
    #   "window" the newest `window` turns as text, only the newest screenshot
    history: str = "full"
    window: int = 4
    # Screenshot size as sent to the model (1.0 = the page as rendered).
    image_scale: float = 1.0
    # Ask the CLI for a schema-checked answer instead of free text that should be JSON.
    structured: bool = False
    # Describe press/click/... as values of a field, not as tools the model could call.
    plain_actions: bool = False
    # Build the prompt so that each call's prompt starts with the previous call's
    # prompt, block for block, which lets the provider's prompt cache be read.
    append_only: bool = False
    # Tell the model that finishing the game is half the job and what a tester tries on purpose.
    probe: bool = False
    # Show the issues recorded so far every turn and ask only for new ones.
    ledger: bool = False
    # Ask for a second, different input before the game is called frozen, and for all turns to be used.
    verify: bool = False
    # Seconds one model call may take before it is stopped, and how often it is tried again.
    call_timeout_s: int = 180
    retries: int = 0
    # Tell the model, in words, when an action left the game unchanged.
    stall_feedback: bool = False
    # Let any tool call carry issue notes instead of spending a call on note_issue.
    inline_notes: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# v0 is the agent as first written: the CLI as installed and an ordinary chat
# loop that sends everything it has seen so far. Later versions are added by
# the fixes that the traces led to; see README.md for what each one changed.
VARIANTS: dict[str, Config] = {
    "v0": Config(variant="v0", release="playtrace@0.1.0"),
    # v1: the CLI is started with only the agent's own system prompt: no CLI
    # tools, no settings, no skills, no MCP servers, no start-up hooks.
    "v1": Config(variant="v1", release="playtrace@0.2.0", harness="lean"),
    # v2: v1, plus the answer goes through the CLI's schema-checked output, and
    # a call that goes silent is stopped after 45 s and tried once more.
    "v2": Config(variant="v2", release="playtrace@0.3.0", harness="lean", structured=True, call_timeout_s=45, retries=1),
    # v3: v2, plus the system prompt no longer calls press/click/... "tools".
    "v3": Config(
        variant="v3", release="playtrace@0.4.0", harness="lean", structured=True, call_timeout_s=45, retries=1,
        plain_actions=True,
    ),
    # v4: v3, plus an append-only prompt.
    "v4": Config(
        variant="v4", release="playtrace@0.5.0", harness="lean", structured=True, call_timeout_s=45, retries=1,
        plain_actions=True, append_only=True,
    ),
    # v5: v4, plus the brief asks for deliberate attempts to break the game, says
    # so when an action changed nothing, and lets any answer carry issue notes.
    "v5": Config(
        variant="v5", release="playtrace@0.6.0", harness="lean", structured=True, call_timeout_s=45, retries=1,
        plain_actions=True, append_only=True, probe=True, stall_feedback=True, inline_notes=True,
    ),
    # v6: v5, plus the model is shown the issues it has already recorded (it kept
    # writing the same ones again), must check a "the game is frozen" finding with
    # a second input before reporting it, and is told not to hand in early.
    "v6": Config(
        variant="v6", release="playtrace@0.7.0", harness="lean", structured=True, call_timeout_s=45, retries=1,
        plain_actions=True, append_only=True, probe=True, stall_feedback=True, inline_notes=True,
        ledger=True, verify=True,
    ),
}


def variant(name: str, **overrides) -> Config:
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; known: {', '.join(VARIANTS)}")
    return replace(VARIANTS[name], **overrides) if overrides else VARIANTS[name]


@dataclass(frozen=True)
class Game:
    name: str
    url: str
    brief: str
    # Reads "how far did the run get" off the page text: first group is a number.
    progress_regex: str | None = None
    # Text the page shows once the whole game is finished.
    win_regex: str | None = None


GAMES: dict[str, Game] = {
    "bellwater": Game(
        name="bellwater",
        url="https://hardcoalgames.com/bellwater/",
        brief=(
            "Bellwater: Last Crossing, a browser puzzle game with 24 crossings in four chapters. "
            "Carry lanterns to lighthouses and check the Crossings menu for the total lights lit. "
            "Finish all 24 crossings to reach “Every light in Bellwater is burning. The harbor is safe.”"
        ),
        progress_regex=r"\b(\d+)\s+of\s+24\s+lights\s+lit\b",
        win_regex=r"\bEvery light in Bellwater is burning\.\s+The harbor is safe\.",
    ),
    "lampwick": Game(
        name="lampwick",
        url="lampwick",  # served from games/lampwick by the runner
        brief="Lampwick, a small grid puzzle game with three rooms.",
        progress_regex=r"Room\s+(\d+)\s*/\s*3",
        win_regex=r"The end\.",
    ),
}
