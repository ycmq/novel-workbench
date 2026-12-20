#!/usr/bin/env python3
"""Capture web reader pages via Playwright CDP and advance with configurable page-turn keys.

Works with any web reader/site (BookWalker and other viewers). The turn direction
(left/right) and target tab selection are configurable via CLI arguments.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from playwright.sync_api import Browser, Error as PlaywrightError, Page, sync_playwright

CDP_URL = "http://localhost:9222"
OUTPUT_DIR = Path("./output")
PAGE_WAIT_SECONDS = 1.0
LOAD_TIMEOUT_SECONDS = 15.0
POLL_INTERVAL_SECONDS = 0.35
STABLE_CHECKS = 2
END_CONFIRM_WAIT_SECONDS = 3.0
RECENT_HASH_WINDOW = 4
TRACKED_RESOURCE_TYPES = {"image", "fetch", "xhr", "media"}
READER_URL_MARKERS = (
    "viewer.bookwalker",
    "viewer-trial.bookwalker",
    "viewer.html",
    "viewer",
    "reader",
)
STORE_KEYWORD = "bookwalker"
DIRECTION_KEY_MAP = {"left": "ArrowLeft", "right": "ArrowRight"}
_INTERNAL_TAB_PREFIXES = (
    "devtools://",
    "chrome-extension://",
    "edge://",
    "chrome://",
)

def resolve_turn_key(direction: str) -> str:
    """Map a turn direction ('left' or 'right', case-insensitive) to a keyboard key."""
    normalized = (direction or "").strip().lower()
    try:
        return DIRECTION_KEY_MAP[normalized]
    except KeyError:
        raise ValueError(
            f"Invalid direction: {direction!r} (expected 'left' or 'right')"
        ) from None


def _normalize_url(url: str) -> str:
    """Normalize a URL for comparison (strip whitespace, lowercase, drop trailing '/')."""
    normalized = (url or "").strip().lower()
    return normalized.rstrip("/")


END_POPUP_MARKER_GROUPS: tuple[tuple[str, ...], ...] = (
    # BookWalker JP completion popup ("...を読み終えました" modal)
    ("を読み終えました", "閉じる"),
    ("を読み終えました", "読書に戻る"),
    ("を読み終えました", "評価をつける"),
    ("を読み終えました", "シリーズ予約"),
    ("を読み終えました", "レーベルをフォロー"),
    ("を読み終えました", "読書メーター"),
    ("読書に戻る", "閉じる"),
    ("読書に戻る", "評価をつける"),
    ("評価をつける", "読書メーターで感想を書く"),
    ("シリーズ予約", "レーベルをフォロー"),
    # BookWalker JP trial / preview end popup
    ("試し読みはここまで", "閉じる"),
    ("試し読みはここまで", "購入"),
    ("試し読み終了", "閉じる"),
    ("続きを購入", "閉じる"),
    ("この本を購入", "閉じる"),
    # BookWalker Global (English) completion / preview end popup
    ("finished reading", "return to reading"),
    ("finished reading", "back to reading"),
    ("finished reading", "rate this"),
    ("finished reading", "close"),
    ("end of preview", "close"),
)

_FRAME_ELEMENT_VISIBLE_JS = """(el) => {
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    for (let cur = el; cur && cur.nodeType === 1; cur = cur.parentElement) {
        const style = window.getComputedStyle(cur);
        if (!style) continue;
        if (style.display === 'none' || style.visibility === 'hidden') return false;
        if (parseFloat(style.opacity || '1') <= 0.05) return false;
    }
    return true;
}"""

_END_POPUP_CHECK_JS = """(markerGroups) => {
    const root = document.body || document.documentElement;
    if (!root) return false;
    const rawText = (root.textContent || '').toLowerCase();
    const fullTextSpaced = rawText.replace(/\\s+/g, ' ');
    const fullTextCompact = rawText.replace(/\\s+/g, '');
    const hasInFull = (marker) =>
        fullTextSpaced.includes(marker) || fullTextCompact.includes(marker);
    const candidateGroups = markerGroups.filter((group) =>
        group.every(hasInFull)
    );
    if (candidateGroups.length === 0) return false;

    const visCache = new Map();
    const isElVisible = (el) => {
        if (!el || el.nodeType !== 1) return false;
        if (visCache.has(el)) return visCache.get(el);
        const style = window.getComputedStyle(el);
        if (
            !style ||
            style.display === 'none' ||
            style.visibility === 'hidden' ||
            parseFloat(style.opacity || '1') <= 0.05
        ) {
            visCache.set(el, false);
            return false;
        }
        const parent = el.parentElement;
        const parentOk = parent ? isElVisible(parent) : true;
        visCache.set(el, parentOk);
        return parentOk;
    };

    const visibleParts = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node = walker.nextNode();
    while (node) {
        const text = (node.nodeValue || '').trim();
        if (text) {
            const el = node.parentElement;
            if (el && isElVisible(el)) {
                const rect = el.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    visibleParts.push(text);
                }
            }
        }
        node = walker.nextNode();
    }
    for (const input of root.querySelectorAll('input[type="button"], input[type="submit"]')) {
        const val = (input.value || '').trim();
        if (val && isElVisible(input)) {
            const rect = input.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                visibleParts.push(val);
            }
        }
    }
    const visibleTextSpaced = visibleParts.join(' ').replace(/\\s+/g, ' ').toLowerCase();
    const visibleTextCompact = visibleParts.join('').replace(/\\s+/g, '').toLowerCase();
    const hasInVisible = (marker) =>
        visibleTextSpaced.includes(marker) || visibleTextCompact.includes(marker);
    return candidateGroups.some((group) =>
        group.every(hasInVisible)
    );
}"""


class _NetworkActivityTracker:
    """Track in-flight image/API network requests on a Playwright Page."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: set[int] = set()

    def _on_request(self, req: Any) -> None:
        if getattr(req, "resource_type", "") in TRACKED_RESOURCE_TYPES:
            with self._lock:
                self._inflight.add(id(req))

    def _on_request_done(self, req: Any) -> None:
        with self._lock:
            self._inflight.discard(id(req))

    def attach(self, page: Page) -> None:
        """Register Playwright request lifecycle listeners on `page`."""
        page.on("request", self._on_request)
        page.on("requestfinished", self._on_request_done)
        page.on("requestfailed", self._on_request_done)

    def detach(self, page: Page) -> None:
        """Remove Playwright request lifecycle listeners from `page`."""
        for event, handler in (
            ("request", self._on_request),
            ("requestfinished", self._on_request_done),
            ("requestfailed", self._on_request_done),
        ):
            try:
                page.remove_listener(event, handler)
            except Exception:
                pass
        with self._lock:
            self._inflight.clear()

    @property
    def inflight_count(self) -> int:
        with self._lock:
            return len(self._inflight)


def _is_reader_loading(page: Page) -> bool:
    """Return True if visible images are incomplete or loading/spinner elements are visible."""
    try:
        return bool(
            page.evaluate(
                """() => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        if (!style || style.display === 'none' || style.visibility === 'hidden') return false;
                        if (parseFloat(style.opacity || '1') <= 0.05) return false;
                        const rect = el.getBoundingClientRect();
                        return rect.width > 0 && rect.height > 0;
                    };
                    for (const img of document.querySelectorAll('img')) {
                        if (!isVisible(img)) continue;
                        if (!img.complete || img.naturalWidth === 0) return true;
                    }
                    const selectors = '[aria-busy="true"], [class*="loading" i], [id*="loading" i], [class*="spinner" i], [class*="loader" i]';
                    for (const el of document.querySelectorAll(selectors)) {
                        if (isVisible(el)) return true;
                    }
                    return false;
                }"""
            )
        )
    except PlaywrightError:
        return False


def _is_frame_element_visible(frame: Any) -> bool:
    """Return True if a child iframe element itself is visible in its parent frame."""
    try:
        frame_el = frame.frame_element()
    except PlaywrightError:
        return False
    try:
        return bool(frame_el.evaluate(_FRAME_ELEMENT_VISIBLE_JS))
    except PlaywrightError:
        return False
    finally:
        try:
            frame_el.dispose()
        except Exception:
            pass


def _is_end_popup_visible(page: Page) -> bool:
    """Return True if BookWalker's end-of-book or end-of-trial popup is visible."""
    raw_frames = getattr(page, "frames", None)
    frames = list(raw_frames) if raw_frames else [page]
    main_frame = getattr(page, "main_frame", None)
    marker_groups = [list(group) for group in END_POPUP_MARKER_GROUPS]

    for frame in frames:
        if main_frame is not None and frame is not main_frame and frame is not page:
            if not _is_frame_element_visible(frame):
                continue
        try:
            if bool(frame.evaluate(_END_POPUP_CHECK_JS, marker_groups)):
                return True
        except PlaywrightError:
            continue
    return False


def _get_page_state(page: Page) -> tuple[str, str, bool, bool]:
    """Return lowercase (url, title, has_focus, is_visible) for a page."""
    url = (page.url or "").lower()
    title = ""
    has_focus = False
    is_visible = False

    try:
        title = (page.title() or "").lower()
    except PlaywrightError:
        pass

    try:
        state = page.evaluate(
            "() => ({ focus: document.hasFocus(), visible: document.visibilityState === 'visible' })"
        )
        has_focus = bool(state.get("focus"))
        is_visible = bool(state.get("visible"))
    except PlaywrightError:
        pass

    return url, title, has_focus, is_visible


def _is_viewer_url(url: str) -> bool:
    """Check whether URL points to a BookWalker reader page."""
    return any(marker in url for marker in READER_URL_MARKERS)


def _is_store_page(url: str, title: str) -> bool:
    """Check whether URL or title belongs to BookWalker store/bookshelf."""
    return STORE_KEYWORD in url or STORE_KEYWORD in title


def find_target_page(
    browser: Browser,
    target_url: str = "",
    url_contains: str = "",
) -> Optional[Page]:
    """
    Locate the best target reader tab across all browser contexts.

    Selection rules:
      - Tabs with internal schemes (devtools://, chrome-extension://, edge://,
        chrome://) are skipped unless they are the only tabs.
      - If `target_url` is given, an exact URL match (normalized trailing '/') wins.
      - If `url_contains` is given, a case-insensitive match in URL or title wins.
      - Otherwise the user's active web tab wins: (has_focus, is_visible,
        is_http_url, is_viewer_url), so any real web tab can be captured.
    """
    pages = [page for context in browser.contexts for page in context.pages]
    if not pages:
        return None

    target_norm = _normalize_url(target_url)
    contains_norm = (url_contains or "").strip().lower()

    candidates = []
    for page in pages:
        url, title, has_focus, is_visible = _get_page_state(page)
        candidates.append((page, url, title, has_focus, is_visible))

    web_candidates = [c for c in candidates if not c[1].startswith(_INTERNAL_TAB_PREFIXES)]
    if not web_candidates:
        web_candidates = candidates

    best_page: Optional[Page] = None
    best_score: Optional[tuple] = None

    for page, url, title, has_focus, is_visible in web_candidates:
        is_http = url.startswith("http")
        if target_norm:
            score = (
                url.rstrip("/") == target_norm,
                has_focus,
                is_visible,
                is_http,
                _is_viewer_url(url),
            )
        elif contains_norm:
            score = (
                contains_norm in url or contains_norm in title,
                has_focus,
                is_visible,
                is_http,
                _is_viewer_url(url),
            )
        else:
            score = (has_focus, is_visible, is_http, _is_viewer_url(url))
        if best_score is None or score > best_score:
            best_page = page
            best_score = score

    return best_page


def find_bookwalker_page(browser: Browser) -> Optional[Page]:
    """Locate the active reader tab across all browser contexts (BookWalker-compatible wrapper)."""
    return find_target_page(browser)


def focus_reader_page(page: Page) -> None:
    """Bring the target reader tab to front and ensure window focus."""
    page.bring_to_front()
    try:
        page.evaluate("() => window.focus()")
    except PlaywrightError:
        pass


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for screenshot bytes."""
    return hashlib.sha256(data).hexdigest()


def _wait_for_ready_screenshot(
    page: Page,
    prev_hash: Optional[str],
    stop_event: threading.Event,
    net_tracker: Optional[_NetworkActivityTracker] = None,
    load_timeout: float = LOAD_TIMEOUT_SECONDS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    stable_checks: int = STABLE_CHECKS,
    end_confirm_wait: float = END_CONFIRM_WAIT_SECONDS,
    check_end_popup: bool = True,
) -> tuple[bytes, str, Optional[str]]:
    """
    Wait until the current page finishes loading and stabilizes visually.

    Returns (image_bytes, sha256_hash, stop_reason), where stop_reason is:
      - None: ready to save and continue
      - "end_popup": reader end-of-book/trial popup is visible (if check_end_popup)
      - "duplicate": frame remained identical to prev_hash after end_confirm_wait
    """
    start = time.monotonic()
    deadline = start + max(0.1, load_timeout)
    last_hash: Optional[str] = None
    stable_count = 0
    idle_unchanged_since: Optional[float] = None
    img_bytes = b""
    current_hash = ""
    required_stable = max(1, int(stable_checks))
    interval = max(0.05, float(poll_interval))

    while not stop_event.is_set():
        img_bytes = page.screenshot(full_page=False)
        current_hash = compute_sha256(img_bytes)
        now = time.monotonic()

        if check_end_popup and _is_end_popup_visible(page):
            return img_bytes, current_hash, "end_popup"

        is_loading = _is_reader_loading(page)
        inflight = net_tracker.inflight_count if net_tracker is not None else 0
        busy = is_loading or inflight > 0

        if prev_hash is not None and current_hash == prev_hash:
            stable_count = 0
            last_hash = current_hash
            if busy:
                idle_unchanged_since = None
            else:
                if idle_unchanged_since is None:
                    idle_unchanged_since = now
                if now - idle_unchanged_since >= end_confirm_wait:
                    return img_bytes, current_hash, "duplicate"
        else:
            idle_unchanged_since = None
            if busy:
                stable_count = 0
                last_hash = current_hash
            else:
                if current_hash == last_hash:
                    stable_count += 1
                else:
                    last_hash = current_hash
                    stable_count = 1
                if stable_count >= required_stable:
                    return img_bytes, current_hash, None

        if now >= deadline:
            print(
                f"[警告] 等待页面加载稳定超时 ({load_timeout:.1f}s)，按当前画面继续处理。",
                file=sys.stderr,
            )
            stop_reason = "duplicate" if (prev_hash is not None and current_hash == prev_hash) else None
            return img_bytes, current_hash, stop_reason

        remaining = max(0.05, deadline - time.monotonic())
        if stop_event.wait(min(interval, remaining)):
            break

    stop_reason = "duplicate" if (prev_hash is not None and current_hash == prev_hash) else None
    return img_bytes, current_hash, stop_reason


def capture_loop(
    page: Page,
    output_dir: Path,
    stop_event: threading.Event,
    wait_seconds: float = PAGE_WAIT_SECONDS,
    load_timeout: float = LOAD_TIMEOUT_SECONDS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    stable_checks: int = STABLE_CHECKS,
    end_confirm_wait: float = END_CONFIRM_WAIT_SECONDS,
    cycle_window: int = RECENT_HASH_WINDOW,
    direction: str = "left",
    check_end_popup: bool = True,
) -> int:
    """Capture sequential viewport screenshots until end-of-book popup, duplicate/cycle, or interruption."""
    output_dir.mkdir(parents=True, exist_ok=True)
    turn_key = resolve_turn_key(direction)
    prev_hash: Optional[str] = None
    recent_hashes: deque[str] = deque(maxlen=max(1, int(cycle_window)))
    saved_count = 0
    index = 1

    tracker = _NetworkActivityTracker()
    tracker.attach(page)
    try:
        while not stop_event.is_set():
            image_bytes, current_hash, stop_reason = _wait_for_ready_screenshot(
                page=page,
                prev_hash=prev_hash,
                stop_event=stop_event,
                net_tracker=tracker,
                load_timeout=load_timeout,
                poll_interval=poll_interval,
                stable_checks=stable_checks,
                end_confirm_wait=end_confirm_wait,
                check_end_popup=check_end_popup,
            )
            if stop_event.is_set():
                break

            if stop_reason == "end_popup":
                print(
                    f"[{index:03d}] 检测到读完/结束弹窗，"
                    "已确认到达末页并自动停止。"
                )
                break

            if stop_reason == "duplicate":
                print(
                    f"[{index:03d}] 画面哈希持续与上一页相同 ({current_hash[:12]}...)，"
                    "已确认到达末页并自动停止。"
                )
                break

            if current_hash in recent_hashes:
                print(
                    f"[{index:03d}] 画面哈希与最近已保存的页面重复 ({current_hash[:12]}...)，"
                    "检测到末页循环翻页并自动停止。"
                )
                break

            output_path = output_dir / f"{index:03d}.png"
            output_path.write_bytes(image_bytes)
            saved_count += 1
            prev_hash = current_hash
            recent_hashes.append(current_hash)
            print(f"[{index:03d}] 已保存 {output_path} (sha256={current_hash[:12]}...)")

            if stop_event.is_set():
                break

            page.keyboard.press(turn_key)
            if wait_seconds > 0 and stop_event.wait(wait_seconds):
                break

            index += 1
    finally:
        tracker.detach(page)

    return saved_count


def _install_sigint_handler(stop_event: threading.Event) -> None:
    """Handle Ctrl+C (and Ctrl+Break on Windows) cleanly on first press and allow forced interrupt on second."""
    default_handler = signal.getsignal(signal.SIGINT)
    sigbreak = getattr(signal, "SIGBREAK", None)
    default_sigbreak = signal.getsignal(sigbreak) if sigbreak is not None else None

    def _on_signal(signum: int, frame: object) -> None:
        if not stop_event.is_set():
            print("\n收到中断信号 (Ctrl+C)，正在安全停止...")
            stop_event.set()
            return
        fallback = default_sigbreak if (sigbreak is not None and signum == sigbreak) else default_handler
        if callable(fallback):
            fallback(signum, frame)
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _on_signal)
    if sigbreak is not None:
        signal.signal(sigbreak, _on_signal)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for capture_bookwalker."""
    parser = argparse.ArgumentParser(
        description="Capture web reader pages via Playwright CDP (any reader site)."
    )
    parser.add_argument("--cdp-url", default=CDP_URL, help="Chrome CDP URL")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Output screenshot folder")
    parser.add_argument(
        "--wait",
        type=float,
        default=PAGE_WAIT_SECONDS,
        help="Minimum wait seconds after turning each page",
    )
    parser.add_argument(
        "--load-timeout",
        type=float,
        default=LOAD_TIMEOUT_SECONDS,
        help="Max seconds to wait for a page image to load and stabilize",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=POLL_INTERVAL_SECONDS,
        help="Polling interval seconds while checking page load stability",
    )
    parser.add_argument(
        "--stable-checks",
        type=int,
        default=STABLE_CHECKS,
        help="Consecutive identical idle frames required before saving",
    )
    parser.add_argument(
        "--end-confirm-wait",
        type=float,
        default=END_CONFIRM_WAIT_SECONDS,
        help="Idle seconds with unchanged frame required to confirm end-of-book",
    )
    parser.add_argument(
        "--direction",
        choices=["left", "right"],
        default="left",
        help="Page turn direction (ArrowLeft or ArrowRight)",
    )
    parser.add_argument(
        "--target-url",
        default="",
        help="Exact tab URL to capture (optional)",
    )
    parser.add_argument(
        "--url-contains",
        default="",
        help="Case-insensitive URL/title substring filter to pick a tab (optional)",
    )
    parser.add_argument(
        "--no-end-popup-check",
        action="store_true",
        help="Disable DOM end-of-book popup detection",
    )
    return parser.parse_args()


def main() -> int:
    """Connect to an open CDP browser, select the target reader tab, and capture pages."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    stop_event = threading.Event()
    _install_sigint_handler(stop_event)

    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.connect_over_cdp(args.cdp_url)
            except PlaywrightError as exc:
                print(
                    f"无法连接到 {args.cdp_url}，请先使用 --remote-debugging-port=9222 "
                    f"启动浏览器。\n详细错误: {exc}",
                    file=sys.stderr,
                )
                return 1

            page = find_target_page(
                browser,
                target_url=args.target_url,
                url_contains=args.url_contains,
            )
            if page is None:
                print("未在浏览器中找到任何打开的标签页。", file=sys.stderr)
                return 1

            turn_key = resolve_turn_key(args.direction)
            focus_reader_page(page)
            print(f"已连接目标标签页: {page.url}")
            print(f"翻页方向: {args.direction} (按键 {turn_key})")
            print("开始截图循环 (按 Ctrl+C 可随时安全中断)...")

            saved = capture_loop(
                page,
                output_dir,
                stop_event,
                wait_seconds=args.wait,
                load_timeout=args.load_timeout,
                poll_interval=args.poll_interval,
                stable_checks=args.stable_checks,
                end_confirm_wait=args.end_confirm_wait,
                direction=args.direction,
                check_end_popup=not args.no_end_popup_check,
            )
            print(f"完成，共保存 {saved} 页截图到 {output_dir.resolve()}。")
            return 0
    except KeyboardInterrupt:
        print("\n已安全中断。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
