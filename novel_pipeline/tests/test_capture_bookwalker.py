#!/usr/bin/env python3
"""Unit tests for novel/capture_bookwalker.py end-of-book popup and loop protection."""

from __future__ import annotations

import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

NOVEL_DIR = Path(__file__).resolve().parent.parent.parent
if str(NOVEL_DIR) not in sys.path:
    sys.path.insert(0, str(NOVEL_DIR))

try:
    import playwright.sync_api  # noqa: F401
except ModuleNotFoundError:
    _pw_mod = types.ModuleType("playwright")
    _pw_sync = types.ModuleType("playwright.sync_api")

    class _StubPlaywrightError(Exception):
        pass

    _pw_sync.Browser = object  # type: ignore[attr-defined]
    _pw_sync.Page = object  # type: ignore[attr-defined]
    _pw_sync.Error = _StubPlaywrightError  # type: ignore[attr-defined]
    _pw_sync.sync_playwright = None  # type: ignore[attr-defined]
    _pw_mod.sync_api = _pw_sync  # type: ignore[attr-defined]
    sys.modules["playwright"] = _pw_mod
    sys.modules["playwright.sync_api"] = _pw_sync

import capture_bookwalker as cb  # noqa: E402


class _FakeKeyboard:
    def __init__(self, on_press) -> None:
        self._on_press = on_press
        self.pressed: list[str] = []

    def press(self, key: str) -> None:
        self.pressed.append(key)
        self._on_press(key)


class _FakeElementHandle:
    def __init__(self, visible: bool) -> None:
        self._visible = visible
        self.disposed = False

    def evaluate(self, _script: str) -> bool:
        return self._visible

    def dispose(self) -> None:
        self.disposed = True


class _FakeFrame:
    def __init__(
        self,
        popup_visible: bool = False,
        frame_el_visible: bool = True,
        raise_on_eval: bool = False,
    ) -> None:
        self._popup_visible = popup_visible
        self._frame_el = _FakeElementHandle(frame_el_visible)
        self._raise_on_eval = raise_on_eval
        self.eval_calls = 0

    def frame_element(self) -> _FakeElementHandle:
        return self._frame_el

    def evaluate(self, _script: str, _arg=None) -> bool:
        self.eval_calls += 1
        if self._raise_on_eval:
            raise cb.PlaywrightError("frame detached")
        return self._popup_visible


class _FakePage:
    """Simulated Playwright Page cycling through a list of (image_bytes, has_popup) states."""

    def __init__(self, states: list[tuple[bytes, bool]]) -> None:
        self._states = states
        self._pos = 0
        self.keyboard = _FakeKeyboard(self._advance)
        self.main_frame = self
        self.frames = [self]
        self._listeners: dict[str, list] = {}

    def _advance(self, key: str) -> None:
        if key == "ArrowLeft" and self._pos + 1 < len(self._states):
            self._pos += 1

    def on(self, event: str, handler) -> None:
        self._listeners.setdefault(event, []).append(handler)

    def remove_listener(self, event: str, handler) -> None:
        if event in self._listeners and handler in self._listeners[event]:
            self._listeners[event].remove(handler)

    def screenshot(self, full_page: bool = False) -> bytes:
        del full_page
        return self._states[self._pos][0]

    def evaluate(self, script: str, arg=None) -> bool:
        if arg is not None and "markerGroups" in script:
            return self._states[self._pos][1]
        # _is_reader_loading check
        return False


class _RightFakePage(_FakePage):
    """Fake Page that advances on ArrowRight presses instead of ArrowLeft."""

    def _advance(self, key: str) -> None:
        if key == "ArrowRight" and self._pos + 1 < len(self._states):
            self._pos += 1


class _FakeTargetPage:
    """Fake Playwright Page for find_target_page tab-selection tests."""

    def __init__(
        self,
        url: str,
        title: str = "",
        focus: bool = False,
        visible: bool = False,
        error_on_title: bool = False,
        error_on_eval: bool = False,
    ) -> None:
        self.url = url
        self._title = title
        self._focus = focus
        self._visible = visible
        self._error_on_title = error_on_title
        self._error_on_eval = error_on_eval
        self.brought_to_front = False

    def title(self) -> str:
        if self._error_on_title:
            raise cb.PlaywrightError("detached")
        return self._title

    def evaluate(self, script: str, arg=None):
        del script, arg
        if self._error_on_eval:
            raise cb.PlaywrightError("detached")
        return {"focus": self._focus, "visible": self._visible}

    def bring_to_front(self) -> None:
        self.brought_to_front = True


class _FakeContext:
    def __init__(self, pages: list) -> None:
        self.pages = list(pages)


class _FakeBrowser:
    def __init__(self, contexts: list) -> None:
        self.contexts = contexts


class TestEndPopupDetection(unittest.TestCase):
    def test_ignores_hidden_child_iframe_and_disposes_handle(self) -> None:
        main_frame = _FakeFrame(popup_visible=False)
        hidden_child = _FakeFrame(popup_visible=True, frame_el_visible=False)
        page = types.SimpleNamespace(main_frame=main_frame, frames=[main_frame, hidden_child])

        self.assertFalse(cb._is_end_popup_visible(page))
        self.assertTrue(hidden_child._frame_el.disposed)
        self.assertEqual(hidden_child.eval_calls, 0)

    def test_detects_visible_child_iframe_and_disposes_handle(self) -> None:
        main_frame = _FakeFrame(popup_visible=False)
        visible_child = _FakeFrame(popup_visible=True, frame_el_visible=True)
        page = types.SimpleNamespace(main_frame=main_frame, frames=[main_frame, visible_child])

        self.assertTrue(cb._is_end_popup_visible(page))
        self.assertTrue(visible_child._frame_el.disposed)
        self.assertEqual(visible_child.eval_calls, 1)

    def test_handles_detached_frame_error_gracefully(self) -> None:
        main_frame = _FakeFrame(popup_visible=False, raise_on_eval=True)
        visible_child = _FakeFrame(popup_visible=True, frame_el_visible=True)
        page = types.SimpleNamespace(main_frame=main_frame, frames=[main_frame, visible_child])

        self.assertTrue(cb._is_end_popup_visible(page))


class TestCaptureLoopTermination(unittest.TestCase):
    def test_stops_immediately_when_end_popup_appears_without_saving_popup(self) -> None:
        states = [
            (b"page-1", False),
            (b"page-2-colophon", False),
            (b"page-2-with-popup", True),
            (b"page-2-colophon", False),
            (b"page-2-with-popup", True),
        ]
        page = _FakePage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
            )
            files = sorted(p.name for p in out_dir.glob("*.png"))
            self.assertEqual(saved, 2)
            self.assertEqual(files, ["001.png", "002.png"])
            self.assertEqual((out_dir / "002.png").read_bytes(), b"page-2-colophon")
            self.assertEqual(len(page.keyboard.pressed), 2)

    def test_stops_on_two_step_oscillation_when_dom_popup_undetected(self) -> None:
        # Simulate last page <-> undetected popup alternating forever
        states = [
            (b"page-1", False),
            (b"last-page", False),
            (b"undetected-popup", False),
            (b"last-page", False),
            (b"undetected-popup", False),
            (b"last-page", False),
        ]
        page = _FakePage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
            )
            files = sorted(p.name for p in out_dir.glob("*.png"))
            # Saves page-1, last-page, undetected-popup, then stops upon seeing last-page again
            self.assertEqual(saved, 3)
            self.assertEqual(files, ["001.png", "002.png", "003.png"])
            self.assertEqual(len(page.keyboard.pressed), 3)

    def test_stops_on_oscillation_with_rotating_popup_banner(self) -> None:
        # Popup hash changes each time due to rotating banner, but last-page hash repeats
        states = [
            (b"page-1", False),
            (b"last-page", False),
            (b"popup-banner-v1", False),
            (b"last-page", False),
            (b"popup-banner-v2", False),
            (b"last-page", False),
        ]
        page = _FakePage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
            )
            self.assertEqual(saved, 3)
            self.assertEqual(len(page.keyboard.pressed), 3)

    def test_stops_on_consecutive_duplicate_frame(self) -> None:
        states = [
            (b"page-1", False),
            (b"page-2", False),
            (b"page-2", False),
        ]
        page = _FakePage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
            )
            files = sorted(p.name for p in out_dir.glob("*.png"))
            self.assertEqual(saved, 2)
            self.assertEqual(files, ["001.png", "002.png"])


class TestResolveTurnKey(unittest.TestCase):
    def test_left_and_right_mapping(self) -> None:
        self.assertEqual(cb.resolve_turn_key("left"), "ArrowLeft")
        self.assertEqual(cb.resolve_turn_key("right"), "ArrowRight")

    def test_case_insensitive_and_whitespace(self) -> None:
        self.assertEqual(cb.resolve_turn_key("LEFT"), "ArrowLeft")
        self.assertEqual(cb.resolve_turn_key("Right"), "ArrowRight")
        self.assertEqual(cb.resolve_turn_key("  rIgHt  "), "ArrowRight")

    def test_invalid_raises_value_error(self) -> None:
        for bad in ("up", "down", "", "  ", "pageup", None):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                cb.resolve_turn_key(bad)


class TestCaptureLoopDirection(unittest.TestCase):
    def test_direction_right_presses_arrow_right(self) -> None:
        states = [
            (b"page-1", False),
            (b"page-2", False),
            (b"page-2", False),  # duplicate -> stop
        ]
        page = _RightFakePage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
                direction="right",
            )
            files = sorted(p.name for p in out_dir.glob("*.png"))
            self.assertEqual(saved, 2)
            self.assertEqual(files, ["001.png", "002.png"])
            self.assertEqual((out_dir / "002.png").read_bytes(), b"page-2")
            # Every press must be ArrowRight and pages must advance accordingly.
            self.assertEqual(page.keyboard.pressed, ["ArrowRight", "ArrowRight"])

    def test_capture_loop_rejects_invalid_direction(self) -> None:
        page = _RightFakePage([(b"page-1", False)])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cb.capture_loop(
                    page=page,
                    output_dir=Path(tmp),
                    stop_event=threading.Event(),
                    direction="sideways",
                )


class TestCaptureLoopCheckEndPopupDisabled(unittest.TestCase):
    def test_end_popup_dom_ignored_and_stops_on_duplicate_frame(self) -> None:
        # Popup DOM markers are always True, but with check_end_popup=False
        # the loop must keep paging until the duplicate-frame guard fires.
        states = [
            (b"page-1", True),
            (b"page-2", True),
            (b"page-3", True),
            (b"page-3", True),  # duplicate -> stop
        ]

        class PopupAlwaysPage(_RightFakePage):
            def evaluate(self, script: str, arg=None) -> bool:
                if arg is not None and "markerGroups" in script:
                    return True  # DOM popup always present
                return False

        page = PopupAlwaysPage(states)
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = cb.capture_loop(
                page=page,
                output_dir=out_dir,
                stop_event=stop_event,
                wait_seconds=0.0,
                load_timeout=1.0,
                poll_interval=0.01,
                stable_checks=1,
                end_confirm_wait=0.05,
                direction="right",
                check_end_popup=False,
            )
            files = sorted(p.name for p in out_dir.glob("*.png"))
            self.assertEqual(saved, 3)
            self.assertEqual(files, ["001.png", "002.png", "003.png"])
            self.assertEqual((out_dir / "003.png").read_bytes(), b"page-3")
            # Loop continued past what would have been an immediate end-popup stop.
            self.assertEqual(page.keyboard.pressed, ["ArrowRight"] * 3)


class TestFindTargetPage(unittest.TestCase):
    def test_skips_internal_scheme_tabs(self) -> None:
        devtools = _FakeTargetPage("devtools://devtools/bundled/inspector.html")
        chrome_internal = _FakeTargetPage("chrome://settings", error_on_eval=True, error_on_title=True)
        reader = _FakeTargetPage(
            "https://viewer.bookwalker.jp/03/19/viewer.html?cid=1",
            title="Reader",
            focus=True,
            visible=True,
        )
        browser = _FakeBrowser([_FakeContext([devtools, chrome_internal, reader])])

        self.assertIs(cb.find_target_page(browser), reader)

    def test_prioritizes_focused_visible_web_tab_over_background_bookwalker(self) -> None:
        bw_reader = _FakeTargetPage(
            "https://viewer.bookwalker.jp/03/19/viewer.html?cid=9",
            title="BOOK☆WALKER reader",
            focus=False,
            visible=False,
        )
        amazon_reader = _FakeTargetPage(
            "https://read.amazon.com/book/B08XYZ",
            title="Kindle-ish Reader",
            focus=True,
            visible=True,
        )
        browser = _FakeBrowser([_FakeContext([bw_reader, amazon_reader])])

        # No filters: the active arbitrary web tab wins over background BookWalker.
        self.assertIs(cb.find_target_page(browser), amazon_reader)
        # find_bookwalker_page alias behaves identically to unfiltered find_target_page.
        self.assertIs(cb.find_bookwalker_page(browser), amazon_reader)

    def test_exact_target_url_match_with_trailing_slash_normalization(self) -> None:
        bw = _FakeTargetPage(
            "https://viewer.bookwalker.jp/03/19/viewer.html?cid=1",
            title="BW reader",
            focus=True,
            visible=True,
        )
        exact = _FakeTargetPage(
            "https://read.amazon.com/book/B08XYZ",
            title="Amazon reader",
            focus=False,
            visible=False,
        )
        browser = _FakeBrowser([_FakeContext([bw, exact])])

        # Exact URL match wins even though another tab is focused/visible.
        picked = cb.find_target_page(browser, target_url="https://read.amazon.com/book/B08XYZ/")
        self.assertIs(picked, exact)
        # Normalization: trailing slash differences and case are ignored.
        picked2 = cb.find_target_page(browser, target_url="HTTPS://Read.Amazon.com/book/B08XYZ")
        self.assertIs(picked2, exact)
        # URL that matches nothing exact falls back to focus/visibility scoring.
        picked3 = cb.find_target_page(browser, target_url="https://example.com/none")
        self.assertIs(picked3, bw)

    def test_url_contains_case_insensitive_on_url_or_title(self) -> None:
        amazon = _FakeTargetPage(
            "https://read.amazon.com/book/B08XYZ",
            title="Some Title",
            focus=False,
            visible=False,
        )
        bw = _FakeTargetPage(
            "https://viewer.bookwalker.jp/03/19/viewer.html?cid=2",
            title="BOOK☆WALKER 読書",
            focus=True,
            visible=True,
        )
        browser = _FakeBrowser([_FakeContext([amazon, bw])])

        # Substring matches URL, case-insensitive.
        self.assertIs(cb.find_target_page(browser, url_contains="READ.AMAZON"), amazon)
        # Substring matches title, case-insensitive.
        self.assertIs(cb.find_target_page(browser, url_contains="book☆walker"), bw)
        # No match anywhere falls back to focus/visibility scoring.
        self.assertIs(cb.find_target_page(browser, url_contains="zzz-no-match"), bw)

    def test_returns_none_when_no_pages(self) -> None:
        self.assertIsNone(cb.find_target_page(_FakeBrowser([])))


if __name__ == "__main__":
    unittest.main()
