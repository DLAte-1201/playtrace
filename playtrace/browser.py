"""The game under test, driven through a headless Chromium (Playwright)."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

KEY_ALIASES = {
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "space": "Space",
    "enter": "Enter",
    "escape": "Escape",
    "esc": "Escape",
}


@dataclass
class Observation:
    text: str  # what the page says in words
    console: list[str]  # errors the page logged since the last look
    png: bytes | None  # what the page shows, as sent to the model
    thumb: Image.Image  # 96x72 greyscale copy, used only to tell "changed" from "same"
    timings_ms: dict[str, float] = field(default_factory=dict)


# Games animate while idle (water shimmer, blinking cursors). On the test game
# idle frames differ by at most 4 grey levels in the thumbnail and one move
# differs by more than 100, so a wide margin separates the two.
CHANGE_THRESHOLD = 24


def differs(before: Observation, after: Observation) -> bool:
    """Did the game visibly or textually change between two observations?"""
    if before.text != after.text:
        return True
    return ImageChops.difference(before.thumb, after.thumb).getextrema()[1] > CHANGE_THRESHOLD


class GameBrowser:
    def __init__(
        self,
        *,
        headless: bool = True,
        width: int = 960,
        height: int = 720,
        image_scale: float = 1.0,
        settle_ms: int = 350,
        video_dir: str | None = None,
    ):
        self.image_scale = image_scale
        self.settle_ms = settle_ms
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=headless, args=["--mute-audio", "--disable-gpu"])
        options: dict = {"viewport": {"width": width, "height": height}}
        if video_dir:
            options["record_video_dir"] = video_dir
            options["record_video_size"] = {"width": width, "height": height}
        self._context = self._browser.new_context(**options)
        self.page = self._context.new_page()
        self._console: list[str] = []
        self.page.on("console", self._on_console)
        self.page.on("pageerror", self._on_page_error)

    def _on_page_error(self, exc) -> None:
        name = getattr(exc, "name", "") or "Error"
        message = getattr(exc, "message", "") or str(exc)
        self._console.append(f"uncaught {name}: {message[:300]}")

    def _on_console(self, message) -> None:
        if message.type in ("error", "warning"):
            self._console.append(f"{message.type}: {message.text[:300]}")

    # -- lifecycle -------------------------------------------------------

    def open(self, url: str) -> None:
        self.page.goto(url, wait_until="domcontentloaded", timeout=45000)
        self.page.wait_for_timeout(1500)

    def close(self) -> str | None:
        video = self.page.video
        self._context.close()
        path = video.path() if video else None
        self._browser.close()
        self._pw.stop()
        return path

    # -- looking ---------------------------------------------------------

    def observe(self, *, screenshot: bool = True) -> Observation:
        t0 = time.perf_counter()
        text = self.page.evaluate("document.body.innerText") or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text).strip()[:1500]
        t1 = time.perf_counter()
        raw = self.page.screenshot(type="png")
        t2 = time.perf_counter()
        thumb = Image.open(io.BytesIO(raw)).convert("L").resize((96, 72), Image.BILINEAR)
        png = self._scaled(raw) if screenshot else None
        console, self._console = self._console, []
        return Observation(
            text=text,
            console=console,
            png=png,
            thumb=thumb,
            timings_ms={"read_text": (t1 - t0) * 1000, "screenshot": (t2 - t1) * 1000},
        )

    def _scaled(self, png: bytes) -> bytes:
        if self.image_scale >= 0.999:
            return png
        image = Image.open(io.BytesIO(png)).convert("RGB")
        size = (max(1, round(image.width * self.image_scale)), max(1, round(image.height * self.image_scale)))
        out = io.BytesIO()
        image.resize(size, Image.LANCZOS).save(out, format="PNG", optimize=True)
        return out.getvalue()

    # -- acting ----------------------------------------------------------

    def press(self, keys: list[str]) -> str:
        pressed = []
        for key in keys:
            name = KEY_ALIASES.get(key.lower(), key)
            if len(name) == 1:
                name = name.lower()
            self.page.keyboard.press(name)
            pressed.append(name)
            self.page.wait_for_timeout(120)
        self.page.wait_for_timeout(self.settle_ms)
        return "pressed " + " ".join(pressed)

    def click(self, *, text: str | None = None, x: float | None = None, y: float | None = None) -> str:
        if text:
            target = self.page.get_by_role("button", name=text, exact=True)
            if target.count() == 0:
                target = self.page.get_by_text(text, exact=True)
            if target.count() == 0:
                target = self.page.get_by_text(text)
            if target.count() == 0:
                raise LookupError(f"nothing on the page is labelled {text!r}")
            target.first.click(timeout=4000)
            self.page.wait_for_timeout(self.settle_ms)
            return f"clicked {text!r}"
        if x is None or y is None:
            raise ValueError("click needs either text or x and y")
        # The model sees a scaled picture; give the click back in page pixels.
        self.page.mouse.click(x / self.image_scale, y / self.image_scale)
        self.page.wait_for_timeout(self.settle_ms)
        return f"clicked at ({x:.0f}, {y:.0f})"

    def wait(self, ms: int) -> str:
        ms = max(0, min(int(ms), 5000))
        self.page.wait_for_timeout(ms)
        return f"waited {ms} ms"
