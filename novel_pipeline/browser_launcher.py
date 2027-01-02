#!/usr/bin/env python3
"""
Zero-dependency browser discovery, CDP status inspection, debug-browser launcher,
and default-browser URL opener for the BookWalker Novel Pipeline Web GUI.

Supports Linux, macOS, Windows, and WSL2 (including both WSLg Linux/Playwright
Chromium and Windows host Chrome/Edge executables).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any


READER_URL_MARKERS = (
    "viewer.bookwalker",
    "viewer-trial.bookwalker",
    "viewer.html",
    "viewer",
    "reader",
)
STORE_KEYWORD = "bookwalker"
LOCAL_CDP_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WIN_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_PLAYWRIGHT_REV_RE = re.compile(r"chromium-(\d+)")
DEFAULT_BROWSER_STATE_FILE = Path(__file__).resolve().parent / ".browser_state.json"
_BROWSER_NAME_MARKERS = ("chromium", "chrome", "msedge", "edge", "brave")


def is_wsl() -> bool:
    """Return True when running inside Windows Subsystem for Linux (WSL)."""
    if sys.platform != "linux":
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    release = platform.release().lower()
    if "microsoft" in release or "wsl" in release:
        return True
    try:
        proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in proc_version or "wsl" in proc_version
    except OSError:
        return False


def has_linux_gui_display() -> bool:
    """Return True if a Linux X11 or Wayland display environment is active."""
    return bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))


def detect_headless_capabilities() -> dict[str, Any]:
    """Probe headless Linux server status and available virtual-display helpers."""
    wsl = is_wsl()
    linux_gui = has_linux_gui_display()
    is_headless_linux = sys.platform == "linux" and not wsl and not linux_gui
    xvfb_path = shutil.which("xvfb-run") or ""
    x11vnc_path = shutil.which("x11vnc") or ""
    novnc_path = shutil.which("novnc_proxy") or shutil.which("websockify") or ""
    return {
        "platform": sys.platform,
        "is_wsl": wsl,
        "has_linux_gui": linux_gui,
        "is_headless_linux": is_headless_linux,
        "has_xvfb": bool(xvfb_path),
        "xvfb_path": xvfb_path,
        "has_x11vnc": bool(x11vnc_path),
        "has_novnc": bool(novnc_path),
    }


def parse_window_size(window_size: str = "1600,1200") -> tuple[int, int]:
    """Parse 'WxH' or 'W,H' window dimensions into clamped (width, height)."""
    raw = str(window_size or "1600,1200").strip()
    m = re.match(r"^\s*(\d{3,4})\s*[,xX×]\s*(\d{3,4})\s*$", raw)
    if not m:
        raise ValueError(f"Invalid window_size {window_size!r} (expected e.g. '1600,1200' or '1600x1200')")
    w = max(320, min(4096, int(m.group(1))))
    h = max(320, min(4096, int(m.group(2))))
    return w, h


def resolve_launch_mode(
    headless_mode: str = "auto",
    is_windows_exe: bool = False,
) -> str:
    """
    Resolve requested browser display mode ('auto'|'headed'|'xvfb'|'headless') into
    a concrete launch mode ('headed'|'xvfb'|'headless').
    """
    mode = (headless_mode or "auto").strip().lower()
    if mode not in ("auto", "headed", "xvfb", "headless"):
        raise ValueError(f"Unsupported headless_mode: {headless_mode!r}")

    if mode == "headed":
        return "headed"
    if mode == "headless":
        return "headless"
    if mode == "xvfb":
        if is_windows_exe or sys.platform != "linux":
            raise ValueError("Xvfb virtual display mode is only supported for Linux browsers.")
        if not shutil.which("xvfb-run"):
            raise ValueError(
                "xvfb-run is not installed on this server. Install it (e.g. sudo apt install xvfb) "
                "or switch to Headless (--headless=new) mode."
            )
        return "xvfb"

    # mode == "auto"
    if not is_windows_exe and sys.platform == "linux" and not is_wsl() and not has_linux_gui_display():
        return "headless"
    return "headed"


def parse_cdp_url(cdp_url: str) -> tuple[str, str, int, bool]:
    """
    Parse and validate a Chrome DevTools Protocol HTTP URL.

    Returns (normalized_base_url, host, port, is_local).
    Raises ValueError on malformed URLs or invalid ports.
    """
    raw = (cdp_url or "").strip() or "http://localhost:9222"
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported CDP URL scheme: {parsed.scheme!r} (expected http or https)")
    host = parsed.hostname
    if not host:
        raise ValueError(f"Invalid CDP URL (missing host): {cdp_url!r}")
    try:
        port = parsed.port if parsed.port is not None else 9222
    except ValueError as exc:
        raise ValueError(f"Invalid CDP port in URL {cdp_url!r}: {exc}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"CDP port out of range (1-65535): {port}")

    host_fmt = f"[{host}]" if ":" in host else host
    base_url = f"{parsed.scheme}://{host_fmt}:{port}"
    is_local = host.lower() in LOCAL_CDP_HOSTS
    return base_url, host, port, is_local


def validate_target_url(target_url: str) -> str:
    """Validate an optional HTTP(S) target URL for browser launch / tab creation."""
    raw = (target_url or "").strip()
    if not raw:
        return ""
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError("Target URL must not contain control characters.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Target URL must be a valid http:// or https:// URL: {target_url!r}")
    return raw


def _playwright_revision_key(path: Path) -> tuple[int, str]:
    match = _PLAYWRIGHT_REV_RE.search(str(path))
    rev = int(match.group(1)) if match else 0
    return (rev, str(path))


def _find_playwright_chromium(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Locate Playwright-managed Chromium binaries without spawning Playwright."""
    roots: list[Path] = []
    if cache_dir is not None:
        roots.append(cache_dir)
    else:
        env_dir = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
        if env_dir and env_dir != "0":
            roots.append(Path(env_dir).expanduser())
        home = Path.home()
        if sys.platform == "darwin":
            roots.append(home / "Library" / "Caches" / "ms-playwright")
        elif sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                roots.append(Path(local_app) / "ms-playwright")
            roots.append(home / "AppData" / "Local" / "ms-playwright")
        else:
            roots.append(home / ".cache" / "ms-playwright")

    patterns = (
        "chromium-*/chrome-linux64/chrome",
        "chromium-*/chrome-linux/chrome",
        "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium",
        "chromium-*/chrome-win*/chrome.exe",
    )

    found_paths: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for cand in root.glob(pat):
                if cand.is_file():
                    found_paths.append(cand)

    found_paths.sort(key=_playwright_revision_key, reverse=True)
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in found_paths:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        match = _PLAYWRIGHT_REV_RE.search(str(p))
        rev_suffix = f" r{match.group(1)}" if match else ""
        is_win = p.name.lower().endswith(".exe")
        results.append({
            "id": f"playwright-chromium{('-' + match.group(1)) if match else ''}",
            "label": f"Playwright Chromium{rev_suffix}",
            "path": str(p),
            "is_windows_exe": is_win,
            "source": "playwright",
        })
    return results


def _find_linux_browsers() -> list[dict[str, Any]]:
    specs = (
        ("linux-chrome", "Google Chrome (Linux)", ("google-chrome", "google-chrome-stable")),
        ("linux-edge", "Microsoft Edge (Linux)", ("microsoft-edge", "microsoft-edge-stable")),
        ("linux-chromium", "Chromium (Linux)", ("chromium", "chromium-browser")),
        ("linux-brave", "Brave Browser (Linux)", ("brave-browser", "brave")),
    )
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bid, label, names in specs:
        for name in names:
            found = shutil.which(name)
            if not found:
                continue
            key = str(Path(found).resolve())
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "id": bid,
                "label": label,
                "path": found,
                "is_windows_exe": False,
                "source": "system",
            })
            break
    return results


def _find_macos_browsers() -> list[dict[str, Any]]:
    specs = (
        ("macos-chrome", "Google Chrome", Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")),
        ("macos-edge", "Microsoft Edge", Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")),
        ("macos-chromium", "Chromium", Path("/Applications/Chromium.app/Contents/MacOS/Chromium")),
        ("macos-brave", "Brave Browser", Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")),
    )
    results: list[dict[str, Any]] = []
    for bid, label, path in specs:
        if path.is_file():
            results.append({
                "id": bid,
                "label": label,
                "path": str(path),
                "is_windows_exe": False,
                "source": "system",
            })
    return results


def _find_windows_browsers(wsl_mode: bool = False) -> list[dict[str, Any]]:
    candidates: list[tuple[str, str, Path]] = []
    if wsl_mode:
        c_root = Path("/mnt/c")
        if not c_root.is_dir():
            return []
        candidates.extend([
            ("win-chrome", "Google Chrome (Windows)", c_root / "Program Files/Google/Chrome/Application/chrome.exe"),
            ("win-chrome-x86", "Google Chrome x86 (Windows)", c_root / "Program Files (x86)/Google/Chrome/Application/chrome.exe"),
            ("win-edge-x86", "Microsoft Edge (Windows)", c_root / "Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
            ("win-edge", "Microsoft Edge (Windows)", c_root / "Program Files/Microsoft/Edge/Application/msedge.exe"),
            ("win-brave", "Brave Browser (Windows)", c_root / "Program Files/BraveSoftware/Brave-Browser/Application/brave.exe"),
        ])
        users_dir = c_root / "Users"
        if users_dir.is_dir():
            skip_users = {"default", "default user", "public", "all users"}
            try:
                for user_dir in sorted(users_dir.iterdir()):
                    if not user_dir.is_dir() or user_dir.name.lower() in skip_users:
                        continue
                    user_chrome = user_dir / "AppData/Local/Google/Chrome/Application/chrome.exe"
                    if user_chrome.is_file():
                        candidates.append(
                            (f"win-chrome-{user_dir.name.lower()}", f"Google Chrome (Windows · {user_dir.name})", user_chrome)
                        )
            except OSError:
                pass
    else:
        prog_files = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_specs = (
            ("win-chrome", "Google Chrome", Path("Google/Chrome/Application/chrome.exe")),
            ("win-edge", "Microsoft Edge", Path("Microsoft/Edge/Application/msedge.exe")),
            ("win-brave", "Brave Browser", Path("BraveSoftware/Brave-Browser/Application/brave.exe")),
        )
        for bid, label, rel in rel_specs:
            for base in prog_files:
                if not base:
                    continue
                candidates.append((bid, label, Path(base) / rel))

    results: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    for bid, label, p in candidates:
        if not p.is_file():
            continue
        norm = str(p).lower()
        if norm in seen_paths:
            continue
        seen_paths.add(norm)
        unique_id = bid
        idx = 2
        while unique_id in seen_ids:
            unique_id = f"{bid}-{idx}"
            idx += 1
        seen_ids.add(unique_id)
        results.append({
            "id": unique_id,
            "label": label,
            "path": str(p),
            "is_windows_exe": True,
            "source": "windows_host" if wsl_mode else "system",
        })
    return results


def detect_browsers(playwright_cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """
    Detect installed Chromium-based browsers suitable for CDP remote debugging.

    Ordering prioritizes browsers most likely to connect reliably to localhost CDP
    in the current OS/WSL environment.
    """
    wsl = is_wsl()
    pw = _find_playwright_chromium(playwright_cache_dir)

    ordered: list[dict[str, Any]] = []
    if sys.platform == "win32":
        ordered.extend(_find_windows_browsers(wsl_mode=False))
        ordered.extend(pw)
    elif sys.platform == "darwin":
        ordered.extend(_find_macos_browsers())
        ordered.extend(pw)
    elif wsl:
        linux_sys = _find_linux_browsers()
        win_host = _find_windows_browsers(wsl_mode=True)
        if has_linux_gui_display():
            ordered.extend(linux_sys)
            ordered.extend(pw)
            ordered.extend(win_host)
        else:
            ordered.extend(win_host)
            ordered.extend(linux_sys)
            ordered.extend(pw)
    else:
        ordered.extend(_find_linux_browsers())
        ordered.extend(pw)

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in ordered:
        key = item["path"].lower() if item.get("is_windows_exe") else str(Path(item["path"]).resolve())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _windows_to_wsl_path(win_path: str) -> Path | None:
    """Convert a Windows drive path like C:\\Foo\\bar.exe to /mnt/c/Foo/bar.exe on WSL."""
    if not _WIN_DRIVE_PATH_RE.match(win_path):
        return None
    wslpath_bin = shutil.which("wslpath")
    if wslpath_bin:
        try:
            res = subprocess.run(
                [wslpath_bin, "-u", win_path],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            out = (res.stdout or "").strip()
            if res.returncode == 0 and out:
                return Path(out)
        except Exception:
            pass
    drive = win_path[0].lower()
    rest = win_path[2:].replace("\\", "/").lstrip("/")
    return Path(f"/mnt/{drive}/{rest}")


def resolve_browser_executable(
    browser_choice: str = "auto",
    custom_path: str = "",
    detected: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve the requested browser choice into an executable descriptor dict."""
    choice = (browser_choice or "auto").strip()
    browsers = detected if detected is not None else detect_browsers()

    if choice == "custom":
        raw = (custom_path or "").strip().strip('"').strip("'")
        if not raw:
            raise ValueError("Custom browser path is empty.")
        cand = Path(raw).expanduser()
        if not cand.is_file() and is_wsl() and _WIN_DRIVE_PATH_RE.match(raw):
            converted = _windows_to_wsl_path(raw)
            if converted is not None:
                cand = converted
        if not cand.is_file():
            # Also try PATH lookup for bare executable names (e.g. "google-chrome")
            looked_up = shutil.which(raw)
            if looked_up:
                cand = Path(looked_up)
            else:
                raise ValueError(f"Browser executable not found: {raw}")
        return {
            "id": "custom",
            "label": cand.name,
            "path": str(cand),
            "is_windows_exe": str(cand).lower().endswith(".exe"),
            "source": "custom",
        }

    if choice in ("", "auto"):
        if not browsers:
            raise ValueError(
                "No Chromium/Chrome/Edge browser detected. Please select 'Custom' and specify the browser executable path."
            )
        return browsers[0]

    for b in browsers:
        if b["id"] == choice or b["path"] == choice:
            return b

    # Fallback: treat choice as an explicit path if it exists on disk
    cand = Path(choice).expanduser()
    if cand.is_file():
        return {
            "id": "custom",
            "label": cand.name,
            "path": str(cand),
            "is_windows_exe": str(cand).lower().endswith(".exe"),
            "source": "custom",
        }

    raise ValueError(f"Selected browser not available: {choice}")


def _wsl_to_windows_path(linux_path: Path) -> str | None:
    wslpath_bin = shutil.which("wslpath")
    if not wslpath_bin:
        return None
    try:
        res = subprocess.run(
            [wslpath_bin, "-w", str(linux_path)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        out = (res.stdout or "").strip()
        if res.returncode == 0 and out:
            return out
    except Exception:
        pass
    return None


def _get_wsl_windows_localappdata() -> str | None:
    cmd_bin = shutil.which("cmd.exe") or ("/mnt/c/Windows/System32/cmd.exe" if Path("/mnt/c/Windows/System32/cmd.exe").is_file() else None)
    if not cmd_bin:
        return None
    try:
        res = subprocess.run(
            [cmd_bin, "/c", "echo", "%LOCALAPPDATA%"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        out = (res.stdout or "").strip().splitlines()
        if res.returncode == 0 and out:
            val = out[0].strip()
            if _WIN_DRIVE_PATH_RE.match(val):
                return val
    except Exception:
        pass
    return None


def resolve_profile_dir_for_browser(
    profile_dir: str,
    is_windows_exe: bool,
    default_profile_dir: Path,
    base_dir: Path | None = None,
) -> str:
    """
    Resolve a persistent --user-data-dir path compatible with the target browser.

    When launching a Windows .exe from WSL2, prefers a Windows-native path so
    Chrome/Edge avoids SQLite locking issues over \\\\wsl.localhost UNC mounts.
    """
    raw = (profile_dir or "").strip()
    anchor = base_dir or default_profile_dir.parent

    if is_windows_exe and is_wsl():
        if raw:
            if _WIN_DRIVE_PATH_RE.match(raw) or raw.startswith("\\\\"):
                return raw
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = (anchor / p).resolve()
            p.mkdir(parents=True, exist_ok=True)
            return _wsl_to_windows_path(p) or str(p)

        local_appdata = _get_wsl_windows_localappdata()
        if local_appdata:
            return f"{local_appdata.rstrip(chr(92))}\\BookWalkerCDPProfile"
        default_profile_dir.mkdir(parents=True, exist_ok=True)
        return _wsl_to_windows_path(default_profile_dir) or str(default_profile_dir)

    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (anchor / p).resolve()
    else:
        p = default_profile_dir.resolve()
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_reader_url(url: str) -> bool:
    low = (url or "").lower()
    return any(marker in low for marker in READER_URL_MARKERS)


def _is_bookwalker_tab(url: str, title: str) -> bool:
    return STORE_KEYWORD in (url or "").lower() or STORE_KEYWORD in (title or "").lower()


def check_cdp_status(
    cdp_url: str,
    timeout: float = 1.5,
    profile_dir: str = "",
    state_file: Path | None = None,
) -> dict[str, Any]:
    """Query CDP /json/version and /json/list to report readiness and open page tabs."""
    base_url, host, port, is_local = parse_cdp_url(cdp_url)
    opener = _no_proxy_opener()

    local_pids = (
        find_browser_pids_for_port(port, profile_dir=profile_dir, state_file=state_file)
        if is_local
        else []
    )

    try:
        req = urllib.request.Request(f"{base_url}/json/version", method="GET")
        with opener.open(req, timeout=timeout) as resp:
            version_data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        state_entry = _load_browser_state(state_file).get(str(port)) if is_local else None
        wsl_win_unreachable = bool(
            is_local
            and local_pids
            and is_wsl()
            and isinstance(state_entry, dict)
            and state_entry.get("is_windows_exe")
        )
        return {
            "ok": False,
            "cdp_url": base_url,
            "host": host,
            "port": port,
            "is_local": is_local,
            "browser": "",
            "tabs": [],
            "reader_tab_count": 0,
            "bookwalker_tab_count": 0,
            "local_pids": local_pids,
            "wsl_windows_browser_unreachable": wsl_win_unreachable,
            "error": str(exc),
        }

    tabs: list[dict[str, Any]] = []
    try:
        req_list = urllib.request.Request(f"{base_url}/json/list", method="GET")
        with opener.open(req_list, timeout=timeout) as resp:
            raw_targets = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(raw_targets, list):
            for item in raw_targets:
                if not isinstance(item, dict):
                    continue
                if item.get("type") not in (None, "page"):
                    continue
                url = str(item.get("url") or "")
                if url.lower().startswith("devtools://"):
                    continue
                title = str(item.get("title") or "")
                is_reader = _is_reader_url(url)
                is_bw = _is_bookwalker_tab(url, title)
                tabs.append({
                    "id": str(item.get("id") or ""),
                    "title": title,
                    "url": url,
                    "is_reader": is_reader,
                    "is_bookwalker": is_bw,
                })
    except Exception:
        pass

    return {
        "ok": True,
        "cdp_url": base_url,
        "host": host,
        "port": port,
        "is_local": is_local,
        "browser": str(version_data.get("Browser") or "") if isinstance(version_data, dict) else "",
        "tabs": tabs,
        "reader_tab_count": sum(1 for t in tabs if t["is_reader"]),
        "bookwalker_tab_count": sum(1 for t in tabs if t["is_bookwalker"]),
        "local_pids": local_pids,
        "error": "",
    }


def _load_browser_state(state_file: Path | None = None) -> dict[str, Any]:
    """Load the persistent launched-browser state file, tolerating corruption."""
    path = state_file or DEFAULT_BROWSER_STATE_FILE
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_browser_state(state_file: Path | None, data: dict[str, Any]) -> None:
    """Persist the browser state dict as JSON, ignoring write failures."""
    path = state_file or DEFAULT_BROWSER_STATE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def _record_browser_launch(
    port: int,
    pid: int,
    cdp_url: str,
    browser_path: str = "",
    profile_dir: str = "",
    is_windows_exe: bool = False,
    state_file: Path | None = None,
) -> None:
    """Record a freshly launched debug browser keyed by port string."""
    data = _load_browser_state(state_file)
    data[str(port)] = {
        "pid": pid,
        "cdp_url": cdp_url,
        "port": port,
        "browser_path": browser_path,
        "profile_dir": profile_dir,
        "is_windows_exe": bool(is_windows_exe),
        "launched_at": time.time(),
    }
    _save_browser_state(state_file, data)


def _clear_browser_state(port: int, state_file: Path | None = None) -> None:
    """Remove the state entry for a port (no-op when absent)."""
    data = _load_browser_state(state_file)
    key = str(port)
    if key in data:
        data.pop(key, None)
        _save_browser_state(state_file, data)


def _looks_like_browser_cmdline(argv: list[str]) -> bool:
    """Heuristic: does this cmdline look like a Chromium/Chrome/Edge/Brave process?"""
    if not argv:
        return False
    joined = " ".join(argv).lower()
    if any(m in joined for m in _BROWSER_NAME_MARKERS):
        return True
    return any(
        a.startswith(("--remote-debugging-port", "--user-data-dir")) for a in argv
    )


def find_browser_pids_for_port(
    port: int,
    profile_dir: str = "",
    state_file: Path | None = None,
    proc_root: Path = Path("/proc"),
) -> list[int]:
    """
    Discover live Linux/WSL browser PIDs serving the CDP `port`.

    Scans /proc cmdlines for matching --remote-debugging-port / --user-data-dir
    flags and includes a tracked PID from the persisted state file when it is
    still alive and still looks like a browser process (PID-reuse safe).
    """
    found: set[int] = set()
    port_flag = f"--remote-debugging-port={port}"
    port_flag_sep = str(port)
    profile_arg = ""
    if profile_dir:
        try:
            profile_arg = str(Path(profile_dir).resolve())
        except OSError:
            profile_arg = str(profile_dir)
    profile_flag = f"--user-data-dir={profile_arg}" if profile_arg else ""

    if proc_root.is_dir():
        self_pid = os.getpid()
        parent_pid = os.getppid()
        try:
            proc_entries = sorted(os.listdir(proc_root))
        except OSError:
            proc_entries = []
        for entry in proc_entries:
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid in (self_pid, parent_pid):
                continue
            try:
                raw = (proc_root / entry / "cmdline").read_bytes()
            except OSError:
                continue
            argv = [a for a in raw.decode("utf-8", errors="replace").split("\x00") if a]
            if not argv:
                continue
            port_match = port_flag in argv
            if not port_match:
                for i in range(len(argv) - 1):
                    if argv[i] == "--remote-debugging-port" and argv[i + 1] == port_flag_sep:
                        port_match = True
                        break
            if port_match:
                found.add(pid)
                continue
            if profile_arg and _looks_like_browser_cmdline(argv):
                if profile_flag in argv:
                    found.add(pid)
                    continue
                for i in range(len(argv) - 1):
                    if argv[i] == "--user-data-dir" and argv[i + 1] == profile_arg:
                        found.add(pid)
                        break

    # Include tracked PID from persisted state (with PID-reuse guard).
    state = _load_browser_state(state_file)
    entry = state.get(str(port))
    if isinstance(entry, dict):
        try:
            tracked_pid = int(entry.get("pid") or 0)
        except (TypeError, ValueError):
            tracked_pid = 0
        if tracked_pid > 0 and tracked_pid not in (os.getpid(), os.getppid()):
            try:
                os.kill(tracked_pid, 0)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            else:
                looks_browser = True
                if proc_root.is_dir():
                    try:
                        cmdline = (proc_root / str(tracked_pid) / "cmdline").read_bytes().decode(
                            "utf-8", errors="replace"
                        )
                    except OSError:
                        looks_browser = False
                    else:
                        low = cmdline.lower()
                        looks_browser = (
                            any(m in low for m in _BROWSER_NAME_MARKERS)
                            or "--remote-debugging-port" in cmdline
                            or "--user-data-dir" in cmdline
                        )
                if looks_browser:
                    found.add(tracked_pid)

    return sorted(found)


def _ws_pack_frame(payload: bytes, opcode: int = 0x01) -> bytes:
    """Pack a single FIN=1 client-masked RFC 6455 WebSocket frame."""
    mask = os.urandom(4)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    n = len(payload)
    first = 0x80 | (opcode & 0x0F)
    if n < 126:
        return struct.pack("!BB", first, 0x80 | n) + mask + masked
    if n < 65536:
        return struct.pack("!BBH", first, 0x80 | 126, n) + mask + masked
    return struct.pack("!BBQ", first, 0x80 | 127, n) + mask + masked


def _ws_read_exact(sock: socket.socket, n: int, buf: bytearray, deadline: float) -> bytes:
    """Read exactly n bytes from buf + sock before deadline."""
    while len(buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out reading WebSocket frame")
        sock.settimeout(remaining)
        chunk = sock.recv(max(4096, n - len(buf)))
        if not chunk:
            raise EOFError("WebSocket closed before frame completed")
        buf.extend(chunk)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _ws_read_text_message(
    sock: socket.socket,
    buf: bytearray,
    deadline: float,
    max_bytes: int = 24 * 1024 * 1024,
) -> str | None:
    """Read one complete RFC 6455 text message (handling continuations and pings)."""
    fragments: list[bytes] = []
    total_len = 0
    while True:
        hdr = _ws_read_exact(sock, 2, buf, deadline)
        fin = bool(hdr[0] & 0x80)
        opcode = hdr[0] & 0x0F
        masked = bool(hdr[1] & 0x80)
        length = hdr[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", _ws_read_exact(sock, 2, buf, deadline))[0]
        elif length == 127:
            length = struct.unpack("!Q", _ws_read_exact(sock, 8, buf, deadline))[0]
        if length > max_bytes or (total_len + length) > max_bytes:
            raise ValueError("CDP WebSocket message exceeds safety size limit")
        mask_key = _ws_read_exact(sock, 4, buf, deadline) if masked else b""
        payload = _ws_read_exact(sock, length, buf, deadline) if length else b""
        if masked and payload:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

        if opcode == 0x08:  # Close
            return None
        if opcode == 0x09:  # Ping -> Pong
            try:
                sock.sendall(_ws_pack_frame(payload, opcode=0x0A))
            except OSError:
                pass
            continue
        if opcode == 0x0A:  # Pong
            continue
        if opcode in (0x00, 0x01, 0x02):
            fragments.append(payload)
            total_len += len(payload)
            if fin:
                return b"".join(fragments).decode("utf-8", errors="replace")


def _call_cdp_ws_commands(
    ws_url: str,
    commands: list[tuple[str, dict[str, Any] | None]],
    timeout: float = 6.0,
) -> list[dict[str, Any]]:
    """
    Execute one or more CDP commands sequentially over a single pure-stdlib
    RFC 6455 WebSocket connection and return each command's `result` dict.
    """
    parsed = urllib.parse.urlparse(ws_url)
    if parsed.scheme not in ("ws", "wss"):
        raise ValueError(f"Unsupported WebSocket scheme: {ws_url!r}")
    if parsed.scheme == "wss":
        raise ValueError("wss:// CDP endpoints are not supported by the stdlib client")
    host = parsed.hostname or "localhost"
    port = parsed.port or 80
    path = parsed.path or "/"
    if parsed.query:
        path += f"?{parsed.query}"

    sock = None
    deadline = time.monotonic() + max(0.5, timeout)
    try:
        sock = socket.create_connection((host, port), timeout=max(0.5, timeout))
        sock.settimeout(max(0.5, timeout))

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(handshake.encode("ascii"))

        raw_hdr = b""
        while b"\r\n\r\n" not in raw_hdr:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for CDP WebSocket handshake")
            sock.settimeout(remaining)
            chunk = sock.recv(4096)
            if not chunk:
                raise EOFError("CDP WebSocket closed during handshake")
            raw_hdr += chunk
        header, _, remainder = raw_hdr.partition(b"\r\n\r\n")
        status_line = header.splitlines()[0] if header else b""
        if b"101" not in status_line:
            raise RuntimeError(f"CDP WebSocket upgrade failed: {status_line.decode('ascii', errors='replace')}")

        buf = bytearray(remainder)
        results: list[dict[str, Any]] = []
        for req_id, (method, params) in enumerate(commands, start=1):
            body = {"id": req_id, "method": method}
            if params:
                body["params"] = params
            sock.sendall(_ws_pack_frame(json.dumps(body).encode("utf-8"), opcode=0x01))

            while True:
                msg_text = _ws_read_text_message(sock, buf, deadline)
                if msg_text is None:
                    raise EOFError("CDP WebSocket closed while awaiting command response")
                try:
                    msg = json.loads(msg_text)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == req_id:
                    if "error" in msg:
                        err = msg["error"]
                        err_msg = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(f"CDP {method} failed: {err_msg}")
                    res = msg.get("result")
                    results.append(res if isinstance(res, dict) else {})
                    break

        try:
            sock.sendall(_ws_pack_frame(b"", opcode=0x08))
        except OSError:
            pass
        return results
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def resolve_cdp_page_target(
    cdp_url: str,
    target_url: str = "",
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Select the target page tab from CDP /json/list and return its metadata + ws_url."""
    base_url, _, _, _ = parse_cdp_url(cdp_url)
    opener = _no_proxy_opener()
    req = urllib.request.Request(f"{base_url}/json/list", method="GET")
    with opener.open(req, timeout=timeout) as resp:
        raw_targets = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(raw_targets, list):
        raise RuntimeError("Invalid CDP /json/list payload")

    pages: list[dict[str, Any]] = []
    for item in raw_targets:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in (None, "page"):
            continue
        url = str(item.get("url") or "")
        if url.lower().startswith(("devtools://", "chrome-extension://", "chrome://", "edge://")):
            continue
        ws_url = str(item.get("webSocketDebuggerUrl") or "")
        if not ws_url:
            continue
        pages.append({
            "id": str(item.get("id") or ""),
            "title": str(item.get("title") or ""),
            "url": url,
            "ws_url": ws_url,
            "is_reader": any(m in url.lower() for m in READER_URL_MARKERS),
        })

    if not pages:
        raise RuntimeError("No inspectable browser page tab found on CDP endpoint")

    needle = (target_url or "").strip().lower()
    if needle:
        for p in pages:
            if p["url"].lower() == needle or p["title"].lower() == needle:
                return p
        for p in pages:
            if needle in p["url"].lower() or needle in p["title"].lower():
                return p

    for p in pages:
        if p["is_reader"]:
            return p
    return pages[0]


_CDP_KEY_MAP: dict[str, tuple[str, int, str]] = {
    "enter": ("Enter", 13, "\r"),
    "tab": ("Tab", 9, ""),
    "backspace": ("Backspace", 8, ""),
    "escape": ("Escape", 27, ""),
    "arrowleft": ("ArrowLeft", 37, ""),
    "arrowup": ("ArrowUp", 38, ""),
    "arrowright": ("ArrowRight", 39, ""),
    "arrowdown": ("ArrowDown", 40, ""),
    "pageup": ("PageUp", 33, ""),
    "pagedown": ("PageDown", 34, ""),
    "space": ("Space", 32, " "),
}


def capture_cdp_tab_screenshot(
    cdp_url: str,
    target_url: str = "",
    quality: int = 75,
    timeout: float = 6.0,
) -> dict[str, Any]:
    """Capture a live JPEG viewport screenshot of the active/selected CDP page tab."""
    target = resolve_cdp_page_target(cdp_url, target_url=target_url, timeout=min(timeout, 2.5))
    q = max(30, min(95, int(quality or 75)))
    eval_expr = "JSON.stringify({w: window.innerWidth||0, h: window.innerHeight||0, url: location.href||'', title: document.title||''})"
    results = _call_cdp_ws_commands(
        target["ws_url"],
        [
            ("Runtime.evaluate", {"expression": eval_expr, "returnByValue": True}),
            ("Page.captureScreenshot", {"format": "jpeg", "quality": q}),
        ],
        timeout=timeout,
    )
    meta = {"w": 0, "h": 0, "url": target["url"], "title": target["title"]}
    try:
        val = results[0].get("result", {}).get("value")
        if isinstance(val, str) and val:
            parsed_meta = json.loads(val)
            if isinstance(parsed_meta, dict):
                meta.update(parsed_meta)
    except Exception:
        pass
    data_b64 = str(results[1].get("data") or "")
    if not data_b64:
        raise RuntimeError("CDP Page.captureScreenshot returned empty image")
    return {
        "ok": True,
        "mime": "image/jpeg",
        "data_b64": data_b64,
        "viewport_w": int(meta.get("w") or 0),
        "viewport_h": int(meta.get("h") or 0),
        "title": str(meta.get("title") or target["title"]),
        "url": str(meta.get("url") or target["url"]),
        "tab_id": target["id"],
    }


def send_cdp_tab_action(
    cdp_url: str,
    action: str,
    target_url: str = "",
    x: float = 0.0,
    y: float = 0.0,
    text: str = "",
    key: str = "",
    url: str = "",
    delta_y: float = 0.0,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Send a remote interactive action (click, type, key, scroll, navigate, reload, back) to a CDP tab."""
    act = (action or "").strip().lower()
    target = resolve_cdp_page_target(cdp_url, target_url=target_url, timeout=min(timeout, 2.5))
    cmds: list[tuple[str, dict[str, Any] | None]] = []

    if act == "click":
        px = max(0.0, float(x))
        py = max(0.0, float(y))
        cmds = [
            ("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py}),
            ("Input.dispatchMouseEvent", {"type": "mousePressed", "x": px, "y": py, "button": "left", "clickCount": 1}),
            ("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": px, "y": py, "button": "left", "clickCount": 1}),
        ]
    elif act == "type":
        if not text:
            raise ValueError("Text cannot be empty for 'type' action")
        cmds = [("Input.insertText", {"text": str(text)})]
    elif act == "key":
        k_norm = (key or "").strip().lower()
        if k_norm not in _CDP_KEY_MAP:
            raise ValueError(f"Unsupported key: {key!r}")
        code, vk, txt = _CDP_KEY_MAP[k_norm]
        key_name = " " if k_norm == "space" else code
        down_params: dict[str, Any] = {
            "type": "rawKeyDown",
            "key": key_name,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        if txt:
            down_params["text"] = txt
        up_params = {
            "type": "keyUp",
            "key": key_name,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        cmds = [("Input.dispatchKeyEvent", down_params), ("Input.dispatchKeyEvent", up_params)]
    elif act == "scroll":
        cmds = [(
            "Input.dispatchMouseEvent",
            {"type": "mouseWheel", "x": max(0.0, float(x)), "y": max(0.0, float(y)), "deltaX": 0, "deltaY": float(delta_y or 400)},
        )]
    elif act == "navigate":
        clean = validate_target_url(url)
        if not clean:
            raise ValueError("Navigation URL cannot be empty")
        cmds = [("Page.navigate", {"url": clean})]
    elif act == "reload":
        cmds = [("Page.reload", {})]
    elif act == "back":
        cmds = [("Runtime.evaluate", {"expression": "window.history.back()"})]
    else:
        raise ValueError(f"Unsupported CDP interact action: {action!r}")

    _call_cdp_ws_commands(target["ws_url"], cmds, timeout=timeout)
    return {"ok": True, "action": act, "tab_id": target["id"], "url": target["url"]}


def _send_cdp_ws_command(ws_url: str, method: str, timeout: float = 2.0) -> bool:
    """
    Minimal pure-stdlib RFC 6455 WebSocket client: perform the HTTP Upgrade
    handshake, send one masked text frame with a CDP command, wait briefly
    for a response or EOF, and close the socket cleanly.
    """
    parsed = urllib.parse.urlparse(ws_url)
    if parsed.scheme not in ("ws", "wss"):
        return False
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path += f"?{parsed.query}"

    sock = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(handshake.encode("ascii"))

        # Wait for the upgrade response headers (or EOF / failure).
        buf = b""
        deadline = time.monotonic() + timeout
        while b"\r\n\r\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            sock.settimeout(remaining)
            try:
                chunk = sock.recv(4096)
            except OSError:
                return False
            if not chunk:
                return False
            buf += chunk
        header, _, remainder = buf.partition(b"\r\n\r\n")
        if b"101" not in header.splitlines()[0]:
            return False

        # Send a single masked text frame with the CDP command.
        payload = json.dumps({"id": 1, "method": method}).encode("utf-8")
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        n = len(payload)
        if n < 126:
            frame = struct.pack("!BB", 0x81, 0x80 | n) + mask + masked
        elif n < 65536:
            frame = struct.pack("!BBH", 0x81, 0x80 | 126, n) + mask + masked
        else:
            frame = struct.pack("!BBQ", 0x81, 0x80 | 127, n) + mask + masked
        sock.sendall(frame)

        # Wait briefly for any response or remote close; success = command sent.
        try:
            sock.settimeout(min(timeout, 1.0))
            sock.recv(4096)
        except OSError:
            pass

        # Clean close (best-effort).
        try:
            sock.sendall(struct.pack("!BB", 0x88, 0x80) + os.urandom(4))
        except OSError:
            pass
        return True
    except OSError:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def close_cdp_browser_via_protocol(cdp_url: str, timeout: float = 2.0) -> bool:
    """
    Gracefully close a CDP browser via Browser.close over WebSocket, falling
    back to per-target GET /json/close/{id} when the WebSocket path fails.
    """
    base_url, _, _, _ = parse_cdp_url(cdp_url)
    opener = _no_proxy_opener()

    ws_url = ""
    try:
        req = urllib.request.Request(f"{base_url}/json/version", method="GET")
        with opener.open(req, timeout=timeout) as resp:
            version_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(version_data, dict):
            ws_url = str(version_data.get("webSocketDebuggerUrl") or "")
    except Exception:
        pass

    if ws_url and _send_cdp_ws_command(ws_url, "Browser.close", timeout=timeout):
        return True

    # Fallback: close each page target via HTTP endpoint.
    closed_any = False
    try:
        req_list = urllib.request.Request(f"{base_url}/json/list", method="GET")
        with opener.open(req_list, timeout=timeout) as resp:
            raw_targets = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(raw_targets, list):
            for item in raw_targets:
                if not isinstance(item, dict):
                    continue
                if item.get("type") not in (None, "page"):
                    continue
                url = str(item.get("url") or "")
                if url.lower().startswith("devtools://"):
                    continue
                tab_id = str(item.get("id") or "")
                if not tab_id:
                    continue
                try:
                    req_close = urllib.request.Request(
                        f"{base_url}/json/close/{tab_id}", method="GET"
                    )
                    with opener.open(req_close, timeout=timeout) as resp:
                        resp.read()
                    closed_any = True
                except Exception:
                    pass
    except Exception:
        pass

    return closed_any


def _terminate_pid(pid: int, force: bool = False) -> bool:
    """Terminate a local process cross-platform (taskkill tree on Windows, signals on POSIX)."""
    if sys.platform == "win32":
        taskkill = shutil.which("taskkill")
        if taskkill:
            cmd = [taskkill, "/PID", str(pid), "/T"]
            if force:
                cmd.append("/F")
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                if res.returncode == 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False

    sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
    try:
        os.kill(pid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def close_debug_browser(
    cdp_url: str = "http://localhost:9222",
    profile_dir: str = "",
    force: bool = False,
    state_file: Path | None = None,
    wait_exit_seconds: float = 2.5,
) -> dict[str, Any]:
    """
    Close a launched debug browser: graceful CDP Browser.close first, then
    SIGTERM/SIGKILL cleanup of leftover local/WSL browser processes so nothing
    survives a closed/restarted Web GUI.
    """
    base_url, host, port, is_local = parse_cdp_url(cdp_url)
    effective_state = state_file if state_file is not None else DEFAULT_BROWSER_STATE_FILE

    if not profile_dir:
        entry = _load_browser_state(effective_state).get(str(port))
        if isinstance(entry, dict):
            profile_dir = str(entry.get("profile_dir") or "")

    initial_status = check_cdp_status(base_url, timeout=0.8)
    local_pids = find_browser_pids_for_port(port, profile_dir=profile_dir, state_file=effective_state) if is_local else []

    cdp_online = bool(initial_status.get("ok"))
    if not is_local and not cdp_online:
        raise ValueError(
            f"Cannot kill processes on remote CDP host {host!r}; "
            "close the browser manually or use a local CDP URL."
        )

    if not cdp_online and not local_pids:
        _clear_browser_state(port, effective_state)
        return {
            "ok": True,
            "already_closed": True,
            "closed_via": "none",
            "cdp_closed": False,
            "killed_pids": [],
            "remaining_pids": [],
            "cdp_offline": True,
            "cdp_url": base_url,
            "port": port,
            "status": initial_status,
        }

    killed_pids: list[int] = []
    closed_via = "none"
    cdp_closed = False
    used_sigterm = False
    used_sigkill = False

    # Step A: graceful CDP shutdown.
    if cdp_online and not force:
        cdp_closed = close_cdp_browser_via_protocol(base_url)
        if cdp_closed:
            closed_via = "cdp"
        deadline = time.monotonic() + max(0.0, wait_exit_seconds)
        while time.monotonic() < deadline:
            status = check_cdp_status(base_url, timeout=0.8)
            if status.get("ok"):
                time.sleep(0.25)
                continue
            if not is_local:
                break
            if not find_browser_pids_for_port(port, profile_dir=profile_dir, state_file=effective_state):
                break
            time.sleep(0.25)

    # Step B: local signal cleanup for leftover WSL/Linux/Windows browser processes.
    if is_local:
        remaining = find_browser_pids_for_port(port, profile_dir=profile_dir, state_file=effective_state)
        if remaining:
            for pid in remaining:
                if _terminate_pid(pid, force=False):
                    used_sigterm = True
                    killed_pids.append(pid)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                remaining = find_browser_pids_for_port(
                    port, profile_dir=profile_dir, state_file=effective_state
                )
                if not remaining:
                    break
                time.sleep(0.15)
        if remaining or force:
            for pid in remaining:
                if _terminate_pid(pid, force=True):
                    used_sigkill = True
                    if pid not in killed_pids:
                        killed_pids.append(pid)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                remaining = find_browser_pids_for_port(
                    port, profile_dir=profile_dir, state_file=effective_state
                )
                if not remaining:
                    break
                time.sleep(0.15)
        if cdp_closed and used_sigkill:
            closed_via = "cdp+sigkill"
        elif cdp_closed and used_sigterm:
            closed_via = "cdp+sigterm"
        elif cdp_closed:
            closed_via = "cdp"
        elif used_sigkill:
            closed_via = "sigkill"
        elif used_sigterm:
            closed_via = "sigterm"
        else:
            closed_via = "none"

    status = check_cdp_status(base_url, timeout=0.8)
    remaining_pids = find_browser_pids_for_port(
        port, profile_dir=profile_dir, state_file=effective_state
    ) if is_local else []

    if not status.get("ok") and not remaining_pids:
        _clear_browser_state(port, effective_state)

    return {
        "ok": True,
        "already_closed": False,
        "closed_via": closed_via,
        "cdp_closed": cdp_closed,
        "killed_pids": killed_pids,
        "remaining_pids": remaining_pids,
        "cdp_offline": not bool(status.get("ok")),
        "cdp_url": base_url,
        "port": port,
        "status": status,
    }


def open_cdp_tab(cdp_url: str, target_url: str, timeout: float = 2.0) -> dict[str, Any]:
    """Open a new tab in an already-running CDP browser using PUT (fallback GET) /json/new."""
    base_url, _, _, _ = parse_cdp_url(cdp_url)
    clean_url = validate_target_url(target_url)
    if not clean_url:
        return {"ok": False, "error": "Target URL is empty."}

    encoded = urllib.parse.quote(clean_url, safe=":/?&=%#+-_.~")
    endpoint = f"{base_url}/json/new?{encoded}"
    opener = _no_proxy_opener()

    last_err = ""
    for method in ("PUT", "GET"):
        try:
            req = urllib.request.Request(endpoint, method=method)
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw.strip() else {}
                return {"ok": True, "tab": data}
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
            code = exc.code
            exc.close()
            if code == 405 and method == "PUT":
                continue
            break
        except Exception as exc:
            last_err = str(exc)
            break
    return {"ok": False, "error": last_err}


def build_debug_browser_command(
    exe_path: str,
    port: int,
    profile_dir: str,
    target_url: str = "",
    headless_mode: str = "headed",
    window_size: str = "1600,1200",
    xvfb_bin: str = "",
    is_windows_exe: bool = False,
) -> list[str]:
    """Build safe subprocess argv list for launching a Chromium-family debug browser."""
    mode = (headless_mode or "headed").strip().lower()
    cmd = [
        exe_path,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if (
        mode == "headed"
        and sys.platform == "linux"
        and not is_windows_exe
        and os.environ.get("WAYLAND_DISPLAY")
        and not os.environ.get("DISPLAY")
    ):
        cmd.append("--ozone-platform-hint=auto")
    if mode in ("headless", "xvfb"):
        w, h = parse_window_size(window_size)
        cmd.append(f"--window-size={w},{h}")
        if mode == "headless":
            cmd.append("--headless=new")
            if sys.platform == "linux":
                cmd.append("--disable-gpu")
    if target_url:
        cmd.append(target_url)

    if mode == "xvfb":
        w, h = parse_window_size(window_size)
        xvfb = xvfb_bin or shutil.which("xvfb-run") or "xvfb-run"
        return [xvfb, "-a", "-s", f"-screen 0 {w}x{h}x24", *cmd]
    return cmd


def launch_debug_browser(
    cdp_url: str = "http://localhost:9222",
    target_url: str = "",
    browser_choice: str = "auto",
    custom_path: str = "",
    profile_dir: str = "",
    default_profile_dir: Path | None = None,
    wait_ready_seconds: float = 4.0,
    state_file: Path | None = None,
    headless_mode: str = "auto",
    window_size: str = "1600,1200",
) -> dict[str, Any]:
    """
    Launch a detached Chromium-family browser with CDP remote debugging enabled.

    If CDP is already reachable on `cdp_url`, avoids spawning a conflicting process
    and instead opens `target_url` as a new tab when provided. The spawned PID and
    profile are recorded in a persistent state file for later close/cleanup.
    """
    base_url, host, port, is_local = parse_cdp_url(cdp_url)
    clean_url = validate_target_url(target_url)

    # 1. Check if CDP is already listening on this endpoint
    existing = check_cdp_status(base_url, timeout=0.8)
    if existing["ok"]:
        tab_opened = False
        tab_error = ""
        if clean_url:
            res = open_cdp_tab(base_url, clean_url, timeout=2.0)
            tab_opened = bool(res.get("ok"))
            tab_error = str(res.get("error") or "")
            existing = check_cdp_status(base_url, timeout=1.0)
        return {
            "ok": True,
            "already_running": True,
            "tab_opened": tab_opened,
            "tab_error": tab_error,
            "cdp_ready": True,
            "cdp_url": base_url,
            "port": port,
            "browser_path": "",
            "browser_label": existing.get("browser") or "",
            "profile_dir": "",
            "launch_mode": "existing",
            "status": existing,
        }

    if not is_local:
        raise ValueError(
            f"Cannot launch a local browser for remote CDP host {host!r}. "
            "Use http://localhost:<port> or start the remote browser manually."
        )

    browser_info = resolve_browser_executable(browser_choice, custom_path=custom_path)
    is_win_exe = bool(browser_info.get("is_windows_exe"))
    resolved_mode = resolve_launch_mode(headless_mode, is_windows_exe=is_win_exe)
    default_dir = default_profile_dir or (Path(__file__).resolve().parent / ".browser_profile")
    resolved_profile = resolve_profile_dir_for_browser(
        profile_dir=profile_dir,
        is_windows_exe=is_win_exe,
        default_profile_dir=default_dir,
        base_dir=default_dir.parent,
    )

    cmd = build_debug_browser_command(
        exe_path=browser_info["path"],
        port=port,
        profile_dir=resolved_profile,
        target_url=clean_url,
        headless_mode=resolved_mode,
        window_size=window_size,
        is_windows_exe=is_win_exe,
    )

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)

    _record_browser_launch(
        port=port,
        pid=proc.pid,
        cdp_url=base_url,
        browser_path=browser_info["path"],
        profile_dir=resolved_profile,
        is_windows_exe=is_win_exe,
        state_file=state_file,
    )

    # Poll briefly until CDP endpoint becomes reachable
    deadline = time.monotonic() + max(0.0, wait_ready_seconds)
    status = check_cdp_status(base_url, timeout=0.6)
    while not status["ok"] and time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None and rc != 0:
            raise RuntimeError(
                f"Browser process exited immediately with code {rc}: {browser_info['path']}"
            )
        time.sleep(0.25)
        status = check_cdp_status(base_url, timeout=0.6)

    return {
        "ok": True,
        "already_running": False,
        "tab_opened": bool(clean_url),
        "tab_error": "",
        "pid": proc.pid,
        "cdp_ready": bool(status["ok"]),
        "cdp_url": base_url,
        "port": port,
        "browser_path": browser_info["path"],
        "browser_label": browser_info["label"],
        "is_windows_exe": is_win_exe,
        "profile_dir": resolved_profile,
        "launch_mode": resolved_mode,
        "status": status,
    }


def open_url_in_default_browser(url: str) -> bool:
    """
    Open an HTTP(S) URL in the user's default desktop browser.

    Handles WSL2 gracefully by preferring wslview / Windows explorer.exe before
    falling back to xdg-open / Python's webbrowser module.
    """
    clean_url = validate_target_url(url)
    if not clean_url:
        return False

    if is_wsl():
        wsl_openers: list[list[str]] = []
        wslview = shutil.which("wslview")
        if wslview:
            wsl_openers.append([wslview, clean_url])
        explorer = shutil.which("explorer.exe") or (
            "/mnt/c/Windows/explorer.exe" if Path("/mnt/c/Windows/explorer.exe").is_file() else None
        )
        if explorer:
            wsl_openers.append([explorer, clean_url])
        xdg = shutil.which("xdg-open")
        if xdg and has_linux_gui_display():
            wsl_openers.append([xdg, clean_url])

        for cmd in wsl_openers:
            try:
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True
            except OSError:
                continue

    try:
        return bool(webbrowser.open(clean_url, new=2))
    except Exception:
        return False
