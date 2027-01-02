#!/usr/bin/env python3
"""Unit tests for browser_launcher.py and gui_app.py browser integration."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import browser_launcher as bl  # noqa: E402
import gui_app  # noqa: E402


class _FakeHttpResponse:
    def __init__(self, payload: object, status: int = 200):
        self._bytes = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestUrlAndCdpParsing(unittest.TestCase):
    def test_parse_cdp_url_valid_variants(self):
        self.assertEqual(
            bl.parse_cdp_url("http://localhost:9222/"),
            ("http://localhost:9222", "localhost", 9222, True),
        )
        self.assertEqual(
            bl.parse_cdp_url("127.0.0.1:9333"),
            ("http://127.0.0.1:9333", "127.0.0.1", 9333, True),
        )
        self.assertEqual(
            bl.parse_cdp_url("http://localhost"),
            ("http://localhost:9222", "localhost", 9222, True),
        )
        self.assertEqual(
            bl.parse_cdp_url("http://[::1]:9222"),
            ("http://[::1]:9222", "::1", 9222, True),
        )
        self.assertEqual(
            bl.parse_cdp_url("http://192.168.1.50:9222"),
            ("http://192.168.1.50:9222", "192.168.1.50", 9222, False),
        )

    def test_parse_cdp_url_invalid(self):
        with self.assertRaises(ValueError):
            bl.parse_cdp_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            bl.parse_cdp_url("http://localhost:70000")
        with self.assertRaises(ValueError):
            bl.parse_cdp_url("http://:9222")

    def test_validate_target_url(self):
        self.assertEqual(bl.validate_target_url(""), "")
        self.assertEqual(bl.validate_target_url("  https://bookwalker.jp/  "), "https://bookwalker.jp/")
        with self.assertRaises(ValueError):
            bl.validate_target_url("javascript:alert(1)")
        with self.assertRaises(ValueError):
            bl.validate_target_url("file:///tmp/test.html")
        with self.assertRaises(ValueError):
            bl.validate_target_url("https://bookwalker.jp/\n--evil")


class TestBrowserDetectionAndResolution(unittest.TestCase):
    def test_find_playwright_chromium_picks_newest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_bin = root / "chromium-1100" / "chrome-linux64" / "chrome"
            new_bin = root / "chromium-1255" / "chrome-linux64" / "chrome"
            old_bin.parent.mkdir(parents=True)
            new_bin.parent.mkdir(parents=True)
            old_bin.write_text("", encoding="utf-8")
            new_bin.write_text("", encoding="utf-8")

            found = bl._find_playwright_chromium(cache_dir=root)
            self.assertEqual(len(found), 2)
            self.assertEqual(found[0]["id"], "playwright-chromium-1255")
            self.assertEqual(found[1]["id"], "playwright-chromium-1100")

    def test_detect_browsers_wsl_ordering(self):
        pw_item = {"id": "playwright-chromium-1255", "label": "PW", "path": "/pw/chrome", "is_windows_exe": False, "source": "playwright"}
        win_item = {"id": "win-chrome", "label": "Win Chrome", "path": "/mnt/c/chrome.exe", "is_windows_exe": True, "source": "windows_host"}

        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(bl, "is_wsl", return_value=True), \
             mock.patch.object(bl, "_find_linux_browsers", return_value=[]), \
             mock.patch.object(bl, "_find_playwright_chromium", return_value=[pw_item]), \
             mock.patch.object(bl, "_find_windows_browsers", return_value=[win_item]):
            with mock.patch.object(bl, "has_linux_gui_display", return_value=True):
                res_gui = bl.detect_browsers()
                self.assertEqual([b["id"] for b in res_gui], ["playwright-chromium-1255", "win-chrome"])
            with mock.patch.object(bl, "has_linux_gui_display", return_value=False):
                res_headless = bl.detect_browsers()
                self.assertEqual([b["id"] for b in res_headless], ["win-chrome", "playwright-chromium-1255"])

    def test_resolve_browser_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_exe = Path(tmp) / "my_chrome.exe"
            fake_exe.write_text("", encoding="utf-8")
            detected = [
                {"id": "pw", "label": "PW", "path": "/pw/chrome", "is_windows_exe": False, "source": "playwright"},
                {"id": "win", "label": "Win", "path": str(fake_exe), "is_windows_exe": True, "source": "windows_host"},
            ]

            self.assertEqual(bl.resolve_browser_executable("auto", detected=detected)["id"], "pw")
            self.assertEqual(bl.resolve_browser_executable("win", detected=detected)["id"], "win")
            custom = bl.resolve_browser_executable("custom", custom_path=str(fake_exe), detected=detected)
            self.assertTrue(custom["is_windows_exe"])
            self.assertEqual(custom["path"], str(fake_exe))

            with mock.patch.object(bl, "is_wsl", return_value=True), \
                 mock.patch.object(bl, "_windows_to_wsl_path", return_value=fake_exe):
                win_custom = bl.resolve_browser_executable(
                    "custom", custom_path=r'"C:\Program Files\Google\Chrome\Application\chrome.exe"', detected=detected
                )
                self.assertEqual(win_custom["path"], str(fake_exe))
                self.assertTrue(win_custom["is_windows_exe"])

            with self.assertRaises(ValueError):
                bl.resolve_browser_executable("custom", custom_path="", detected=detected)
            with self.assertRaises(ValueError):
                bl.resolve_browser_executable("custom", custom_path="/nonexistent/browser", detected=detected)
            with self.assertRaises(ValueError):
                bl.resolve_browser_executable("auto", detected=[])

    def test_resolve_profile_dir_for_browser_linux_and_wsl_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            default_dir = base / ".browser_profile"

            # Native / Linux path
            linux_prof = bl.resolve_profile_dir_for_browser("", is_windows_exe=False, default_profile_dir=default_dir)
            self.assertEqual(Path(linux_prof), default_dir.resolve())
            self.assertTrue(default_dir.is_dir())

            # WSL -> Windows .exe with explicit Windows path
            with mock.patch.object(bl, "is_wsl", return_value=True):
                win_explicit = bl.resolve_profile_dir_for_browser(
                    r"C:\Temp\BWProfile", is_windows_exe=True, default_profile_dir=default_dir
                )
                self.assertEqual(win_explicit, r"C:\Temp\BWProfile")

                with mock.patch.object(bl, "_get_wsl_windows_localappdata", return_value=r"C:\Users\Alice\AppData\Local"):
                    win_default = bl.resolve_profile_dir_for_browser("", is_windows_exe=True, default_profile_dir=default_dir)
                    self.assertEqual(win_default, r"C:\Users\Alice\AppData\Local\BookWalkerCDPProfile")

                with mock.patch.object(bl, "_get_wsl_windows_localappdata", return_value=None), \
                     mock.patch.object(bl, "_wsl_to_windows_path", return_value=r"\\wsl.localhost\Ubuntu\profile"):
                    win_fallback = bl.resolve_profile_dir_for_browser("", is_windows_exe=True, default_profile_dir=default_dir)
                    self.assertEqual(win_fallback, r"\\wsl.localhost\Ubuntu\profile")


class TestCdpInspectionAndLaunch(unittest.TestCase):
    def test_check_cdp_status_online_filters_and_classifies_tabs(self):
        fake_opener = mock.MagicMock()

        def _fake_open(req, timeout=1.5):
            if req.full_url.endswith("/json/version"):
                return _FakeHttpResponse({"Browser": "Chrome/135.0.0.0"})
            if req.full_url.endswith("/json/list"):
                return _FakeHttpResponse([
                    {"id": "1", "type": "page", "title": "Reader", "url": "https://viewer.bookwalker.jp/03/19/viewer.html?cid=123"},
                    {"id": "2", "type": "page", "title": "BOOK☆WALKER Store", "url": "https://bookwalker.jp/top/"},
                    {"id": "3", "type": "page", "title": "DevTools", "url": "devtools://devtools/bundled/inspector.html"},
                    {"id": "4", "type": "service_worker", "title": "SW", "url": "https://bookwalker.jp/sw.js"},
                ])
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        fake_opener.open.side_effect = _fake_open
        with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener):
            st = bl.check_cdp_status("http://localhost:9222")

        self.assertTrue(st["ok"])
        self.assertEqual(st["browser"], "Chrome/135.0.0.0")
        self.assertEqual(len(st["tabs"]), 2)
        self.assertEqual(st["reader_tab_count"], 1)
        self.assertEqual(st["bookwalker_tab_count"], 2)
        self.assertTrue(st["tabs"][0]["is_reader"])
        self.assertFalse(st["tabs"][1]["is_reader"])

    def test_open_cdp_tab_put_fallback_to_get_on_405(self):
        fake_opener = mock.MagicMock()
        calls: list[str] = []

        def _fake_open(req, timeout=2.0):
            calls.append(req.get_method())
            if req.get_method() == "PUT":
                raise urllib.error.HTTPError(req.full_url, 405, "Method Not Allowed", {}, io.BytesIO(b""))
            return _FakeHttpResponse({"id": "newtab-1"})

        fake_opener.open.side_effect = _fake_open
        with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener):
            res = bl.open_cdp_tab("http://localhost:9222", "https://bookwalker.jp/")

        self.assertTrue(res["ok"])
        self.assertEqual(calls, ["PUT", "GET"])

    def test_launch_debug_browser_when_already_running_opens_tab(self):
        ready_status = {"ok": True, "cdp_url": "http://localhost:9222", "browser": "Chrome/135", "tabs": [], "reader_tab_count": 0, "bookwalker_tab_count": 0}
        with mock.patch.object(bl, "check_cdp_status", return_value=ready_status), \
             mock.patch.object(bl, "open_cdp_tab", return_value={"ok": True}) as mock_tab, \
             mock.patch.object(bl.subprocess, "Popen") as mock_popen:
            res = bl.launch_debug_browser("http://localhost:9222", "https://bookwalker.jp/")

        self.assertTrue(res["ok"])
        self.assertTrue(res["already_running"])
        self.assertTrue(res["tab_opened"])
        mock_tab.assert_called_once()
        mock_popen.assert_not_called()

    def test_launch_debug_browser_cold_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_chrome = tmp_path / "chrome"
            fake_chrome.write_text("", encoding="utf-8")
            fake_proc = mock.MagicMock()
            fake_proc.pid = 4242
            fake_proc.poll.return_value = None

            offline = {"ok": False, "cdp_url": "http://localhost:9222", "tabs": [], "error": "refused"}
            online = {"ok": True, "cdp_url": "http://localhost:9222", "browser": "Chrome/135", "tabs": [], "reader_tab_count": 0, "bookwalker_tab_count": 0}

            with mock.patch.object(bl, "check_cdp_status", side_effect=[offline, online]), \
                 mock.patch.object(bl, "resolve_browser_executable", return_value={
                     "id": "pw", "label": "Playwright Chromium", "path": str(fake_chrome), "is_windows_exe": False, "source": "playwright"
                 }), \
                 mock.patch.object(bl.subprocess, "Popen", return_value=fake_proc) as mock_popen:
                res = bl.launch_debug_browser(
                    cdp_url="http://localhost:9222",
                    target_url="https://bookwalker.jp/",
                    default_profile_dir=tmp_path / ".browser_profile",
                    state_file=tmp_path / ".browser_state.json",
                    wait_ready_seconds=1.0,
                )

            self.assertTrue(res["ok"])
            self.assertFalse(res["already_running"])
            self.assertTrue(res["cdp_ready"])
            self.assertEqual(res["pid"], 4242)
            argv = mock_popen.call_args.args[0]
            self.assertEqual(argv[0], str(fake_chrome))
            self.assertIn("--remote-debugging-port=9222", argv)
            self.assertTrue(any(a.startswith("--user-data-dir=") for a in argv))
            self.assertEqual(argv[-1], "https://bookwalker.jp/")

    def test_wayland_only_wslg_adds_ozone_platform_hint(self):
        with mock.patch.dict(bl.os.environ, {"WAYLAND_DISPLAY": "wayland-0"}, clear=False):
            env_without_display = dict(bl.os.environ)
            env_without_display.pop("DISPLAY", None)
            with mock.patch.dict(bl.os.environ, env_without_display, clear=True), \
                 mock.patch.object(bl.sys, "platform", "linux"):
                cmd_linux = bl.build_debug_browser_command(
                    "/usr/bin/chrome", 9222, "/tmp/prof", headless_mode="headed", is_windows_exe=False
                )
                self.assertIn("--ozone-platform-hint=auto", cmd_linux)
                cmd_win = bl.build_debug_browser_command(
                    "/mnt/c/brave.exe", 9222, r"C:\prof", headless_mode="headed", is_windows_exe=True
                )
                self.assertNotIn("--ozone-platform-hint=auto", cmd_win)

    def test_check_cdp_status_flags_wsl_windows_browser_unreachable(self):
        with tempfile.TemporaryDirectory() as tmp:
            sf = Path(tmp) / ".browser_state.json"
            bl._record_browser_launch(
                port=9222,
                pid=99999,
                cdp_url="http://localhost:9222",
                browser_path="/mnt/c/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe",
                profile_dir=r"C:\Users\u\AppData\Local\BookWalkerCDPProfile",
                is_windows_exe=True,
                state_file=sf,
            )
            fake_opener = mock.MagicMock()
            fake_opener.open.side_effect = OSError("Connection refused")
            with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener), \
                 mock.patch.object(bl, "find_browser_pids_for_port", return_value=[99999]), \
                 mock.patch.object(bl, "is_wsl", return_value=True):
                st = bl.check_cdp_status("http://localhost:9222", state_file=sf)
            self.assertFalse(st["ok"])
            self.assertTrue(st["wsl_windows_browser_unreachable"])

    def test_launch_debug_browser_rejects_remote_host(self):
        offline = {"ok": False, "cdp_url": "http://192.168.1.9:9222", "tabs": [], "error": "refused"}
        with mock.patch.object(bl, "check_cdp_status", return_value=offline):
            with self.assertRaises(ValueError):
                bl.launch_debug_browser("http://192.168.1.9:9222")

    def test_open_url_in_default_browser(self):
        with self.assertRaises(ValueError):
            bl.open_url_in_default_browser("file:///etc/passwd")

        with mock.patch.object(bl, "is_wsl", return_value=False), \
             mock.patch.object(bl.webbrowser, "open", return_value=True) as mock_wb:
            self.assertTrue(bl.open_url_in_default_browser("http://127.0.0.1:7860"))
            mock_wb.assert_called_once_with("http://127.0.0.1:7860", new=2)

        with mock.patch.object(bl, "is_wsl", return_value=True), \
             mock.patch.object(bl.shutil, "which", side_effect=lambda name: "/usr/bin/wslview" if name == "wslview" else None), \
             mock.patch.object(bl.subprocess, "Popen") as mock_popen:
            self.assertTrue(bl.open_url_in_default_browser("http://127.0.0.1:7860"))
            mock_popen.assert_called_once()
            self.assertEqual(mock_popen.call_args.args[0], ["/usr/bin/wslview", "http://127.0.0.1:7860"])


def _write_proc_entry(root: Path, pid: int, argv: list[str]) -> None:
    """Create a fake /proc/<pid>/cmdline file with NUL-separated argv."""
    entry = root / str(pid)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "cmdline").write_bytes("\x00".join(argv).encode("utf-8") + b"\x00")


class TestBrowserStatePersistence(unittest.TestCase):
    def test_record_load_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / ".browser_state.json"

            bl._record_browser_launch(
                port=9222,
                pid=4242,
                cdp_url="http://localhost:9222",
                browser_path="/pw/chrome",
                profile_dir=str(Path(tmp) / "profile"),
                is_windows_exe=False,
                state_file=state_file,
            )
            self.assertTrue(state_file.is_file())

            data = bl._load_browser_state(state_file)
            entry = data["9222"]
            self.assertEqual(entry["pid"], 4242)
            self.assertEqual(entry["cdp_url"], "http://localhost:9222")
            self.assertEqual(entry["port"], 9222)
            self.assertEqual(entry["browser_path"], "/pw/chrome")
            self.assertEqual(entry["profile_dir"], str(Path(tmp) / "profile"))
            self.assertFalse(entry["is_windows_exe"])

            # Multiple ports are kept independently.
            bl._record_browser_launch(port=9333, pid=5555, cdp_url="http://localhost:9333", state_file=state_file)
            data = bl._load_browser_state(state_file)
            self.assertIn("9222", data)
            self.assertEqual(data["9333"]["pid"], 5555)

            bl._clear_browser_state(9222, state_file)
            data = bl._load_browser_state(state_file)
            self.assertNotIn("9222", data)
            self.assertIn("9333", data)

            # Clearing an absent port is a no-op.
            bl._clear_browser_state(9999, state_file)
            self.assertIn("9333", bl._load_browser_state(state_file))

    def test_missing_and_corrupted_state_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / ".browser_state.json"

            # Missing file -> empty state.
            self.assertEqual(bl._load_browser_state(state_file), {})

            # Corrupted JSON -> empty state, and record still works afterwards.
            state_file.write_text("{not valid json!!", encoding="utf-8")
            self.assertEqual(bl._load_browser_state(state_file), {})

            bl._record_browser_launch(port=9222, pid=777, cdp_url="http://localhost:9222", state_file=state_file)
            self.assertEqual(bl._load_browser_state(state_file)["9222"]["pid"], 777)

            # JSON of the wrong top-level type -> empty state.
            state_file.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(bl._load_browser_state(state_file), {})


class TestFindBrowserPidsForPort(unittest.TestCase):
    def test_scans_mocked_proc_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_dir = str(root / "profile")

            self_pid = os.getpid()
            parent_pid = os.getppid()
            browser_pid = 1001
            child_pid = 1002
            other_port_pid = 1003
            non_browser_pid = 1004
            self_pid_entry = self_pid

            # Main browser process: --remote-debugging-port=9222 single-arg form.
            _write_proc_entry(root, browser_pid, [
                "/opt/chrome-linux64/chrome",
                "--remote-debugging-port=9222",
                f"--user-data-dir={profile_dir}",
            ])
            # Renderer child: separated --remote-debugging-port 9222 form.
            _write_proc_entry(root, child_pid, [
                "/opt/chrome-linux64/chrome",
                "--type=renderer",
                "--remote-debugging-port",
                "9222",
            ])
            # Browser on another port (must be ignored).
            _write_proc_entry(root, other_port_pid, [
                "/opt/chrome-linux64/chrome",
                "--remote-debugging-port=9333",
            ])
            # Non-browser process with matching flags in cmdline but no browser marker.
            _write_proc_entry(root, non_browser_pid, [
                "bash",
                "--remote-debugging-port=9444",
            ])
            # Entry whose PID equals the scanning process (must be skipped).
            _write_proc_entry(root, self_pid_entry, [
                "/opt/chrome-linux64/chrome",
                "--remote-debugging-port=9222",
            ])
            # Non-numeric entry (must be skipped).
            (root / "self").mkdir()

            pids = bl.find_browser_pids_for_port(9222, proc_root=root)

            self.assertIn(browser_pid, pids)
            self.assertIn(child_pid, pids)
            self.assertNotIn(other_port_pid, pids)
            self.assertNotIn(non_browser_pid, pids)
            self.assertNotIn(self_pid_entry, pids)
            self.assertNotIn(self_pid, pids)
            self.assertNotIn(parent_pid, pids)
            self.assertEqual(pids, sorted(set(pids)))

    def test_tracked_pid_reuse_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_file = Path(tmp) / ".browser_state.json"

            # Tracked PID entry pointing at a live process.
            bl._record_browser_launch(
                port=9222,
                pid=2001,
                cdp_url="http://localhost:9222",
                state_file=state_file,
            )

            with mock.patch.object(bl.os, "kill", autospec=True) as mock_kill:
                # Tracked PID alive and looks like a browser -> included.
                _write_proc_entry(root, 2001, ["/opt/chrome-linux64/chrome", "--remote-debugging-port=9222"])
                self.assertIn(2001, bl.find_browser_pids_for_port(9222, state_file=state_file, proc_root=root))

                # PID reused by a non-browser process -> excluded.
                _write_proc_entry(root, 2001, ["sleep", "300"])
                self.assertNotIn(2001, bl.find_browser_pids_for_port(9222, state_file=state_file, proc_root=root))

                # Tracked PID dead (kill raises ProcessLookupError) -> excluded.
                _write_proc_entry(root, 2001, ["/opt/chrome-linux64/chrome"])
                mock_kill.side_effect = ProcessLookupError(2001)
                self.assertNotIn(2001, bl.find_browser_pids_for_port(9222, state_file=state_file, proc_root=root))

                # Empty proc_root (no numeric entries, cmdline unreadable) must not
                # raise UnboundLocalError; tracked PID is safely excluded.
                mock_kill.side_effect = None
                with tempfile.TemporaryDirectory() as empty_root_dir:
                    empty_root = Path(empty_root_dir)
                    try:
                        pids = bl.find_browser_pids_for_port(
                            9222, state_file=state_file, proc_root=empty_root
                        )
                    except UnboundLocalError:
                        self.fail("find_browser_pids_for_port raised UnboundLocalError on empty proc_root")
                    self.assertNotIn(2001, pids)


class TestCloseCdpBrowserViaProtocol(unittest.TestCase):
    def test_websocket_success_path(self):
        fake_opener = mock.MagicMock()

        def _fake_open(req, timeout=2.0):
            if req.full_url.endswith("/json/version"):
                return _FakeHttpResponse({
                    "Browser": "Chrome/135.0.0.0",
                    "webSocketDebuggerUrl": "ws://localhost:9222/devtools/browser/abc",
                })
            raise AssertionError(f"Should not reach fallback: {req.full_url}")

        fake_opener.open.side_effect = _fake_open
        with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener), \
             mock.patch.object(bl, "_send_cdp_ws_command", return_value=True) as mock_ws:
            result = bl.close_cdp_browser_via_protocol("http://localhost:9222")

        self.assertTrue(result)
        mock_ws.assert_called_once()
        self.assertEqual(mock_ws.call_args.args[0], "ws://localhost:9222/devtools/browser/abc")
        self.assertEqual(mock_ws.call_args.args[1], "Browser.close")

    def test_fallback_to_http_json_close_when_ws_fails(self):
        fake_opener = mock.MagicMock()
        opened_urls: list[str] = []

        def _fake_open(req, timeout=2.0):
            url = req.full_url
            opened_urls.append(url)
            if url.endswith("/json/version"):
                return _FakeHttpResponse({
                    "Browser": "Chrome/135.0.0.0",
                    "webSocketDebuggerUrl": "ws://localhost:9222/devtools/browser/abc",
                })
            if url.endswith("/json/list"):
                return _FakeHttpResponse([
                    {"id": "tab-1", "type": "page", "title": "Reader", "url": "https://viewer.bookwalker.jp/v.html"},
                    {"id": "tab-2", "type": "page", "title": "DevTools", "url": "devtools://devtools/x.html"},
                    {"id": "sw-1", "type": "service_worker", "title": "SW", "url": "https://bookwalker.jp/sw.js"},
                ])
            return _FakeHttpResponse("Target closed")

        fake_opener.open.side_effect = _fake_open
        with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener), \
             mock.patch.object(bl, "_send_cdp_ws_command", return_value=False) as mock_ws:
            result = bl.close_cdp_browser_via_protocol("http://localhost:9222")

        self.assertTrue(result)
        mock_ws.assert_called_once()
        # Only the page target (tab-1) is closed; devtools and service workers skipped.
        self.assertIn("http://localhost:9222/json/close/tab-1", opened_urls)
        self.assertNotIn("http://localhost:9222/json/close/tab-2", opened_urls)
        self.assertNotIn("http://localhost:9222/json/close/sw-1", opened_urls)

    def test_returns_false_when_all_paths_fail(self):
        fake_opener = mock.MagicMock()

        def _fake_open(req, timeout=2.0):
            if req.full_url.endswith("/json/version"):
                return _FakeHttpResponse({"Browser": "Chrome/135", "webSocketDebuggerUrl": ""})
            if req.full_url.endswith("/json/list"):
                return _FakeHttpResponse([])
            raise AssertionError(req.full_url)

        fake_opener.open.side_effect = _fake_open
        with mock.patch.object(bl, "_no_proxy_opener", return_value=fake_opener), \
             mock.patch.object(bl, "_send_cdp_ws_command", return_value=False):
            self.assertFalse(bl.close_cdp_browser_via_protocol("http://localhost:9222"))


class TestCloseDebugBrowser(unittest.TestCase):
    def test_already_closed_clears_stale_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / ".browser_state.json"
            bl._record_browser_launch(port=9222, pid=4242, cdp_url="http://localhost:9222", state_file=state_file)

            offline = {"ok": False, "cdp_url": "http://localhost:9222", "tabs": []}
            with mock.patch.object(bl, "check_cdp_status", return_value=offline), \
                 mock.patch.object(bl, "find_browser_pids_for_port", return_value=[]), \
                 mock.patch.object(bl, "close_cdp_browser_via_protocol") as mock_close, \
                 mock.patch.object(bl.os, "kill") as mock_kill:
                res = bl.close_debug_browser(
                    cdp_url="http://localhost:9222",
                    state_file=state_file,
                    wait_exit_seconds=0.0,
                )

            self.assertTrue(res["ok"])
            self.assertTrue(res["already_closed"])
            self.assertEqual(res["closed_via"], "none")
            mock_close.assert_not_called()
            mock_kill.assert_not_called()
            # Stale state was cleared.
            self.assertNotIn("9222", bl._load_browser_state(state_file))

    def test_graceful_cdp_close_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / ".browser_state.json"
            offline = {"ok": False, "cdp_url": "http://localhost:9222", "tabs": []}
            online = {"ok": True, "cdp_url": "http://localhost:9222", "browser": "Chrome/135", "tabs": []}

            with mock.patch.object(bl, "check_cdp_status", side_effect=[online, offline]), \
                 mock.patch.object(bl, "find_browser_pids_for_port", return_value=[]), \
                 mock.patch.object(bl, "close_cdp_browser_via_protocol", return_value=True) as mock_close, \
                 mock.patch.object(bl.os, "kill") as mock_kill:
                res = bl.close_debug_browser(
                    cdp_url="http://localhost:9222",
                    state_file=state_file,
                    wait_exit_seconds=0.0,
                )

            self.assertTrue(res["ok"])
            self.assertFalse(res["already_closed"])
            self.assertEqual(res["closed_via"], "cdp")
            self.assertTrue(res["cdp_closed"])
            self.assertTrue(res["cdp_offline"])
            mock_close.assert_called_once()
            # No signal cleanup needed.
            mock_kill.assert_not_called()
            self.assertEqual(res["killed_pids"], [])
            self.assertNotIn("9222", bl._load_browser_state(state_file))

    def test_wsl_orphan_process_signal_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / ".browser_state.json"
            offline = {"ok": False, "cdp_url": "http://localhost:9222", "tabs": []}

            kill_calls: list[tuple[int, int]] = []

            def _fake_kill(pid: int, sig: int) -> None:
                kill_calls.append((pid, sig))

            # PID stays alive after SIGTERM; exits only once SIGKILL is recorded.
            def _fake_find(*args, **kwargs) -> list[int]:
                return [] if (3001, bl.signal.SIGKILL) in kill_calls else [3001]

            # Fake clock advanced by the mocked sleep so wait loops exit instantly.
            fake_now = [1000.0]

            def _fake_monotonic() -> float:
                return fake_now[0]

            def _fake_sleep(seconds: float) -> None:
                fake_now[0] += seconds

            with mock.patch.object(bl, "check_cdp_status", return_value=offline), \
                 mock.patch.object(bl, "find_browser_pids_for_port", side_effect=_fake_find), \
                 mock.patch.object(bl, "close_cdp_browser_via_protocol") as mock_close, \
                 mock.patch.object(bl.os, "kill", side_effect=_fake_kill), \
                 mock.patch.object(bl.time, "monotonic", side_effect=_fake_monotonic), \
                 mock.patch.object(bl.time, "sleep", side_effect=_fake_sleep):
                res = bl.close_debug_browser(
                    cdp_url="http://localhost:9222",
                    state_file=state_file,
                    wait_exit_seconds=0.0,
                    force=True,
                )

            self.assertTrue(res["ok"])
            self.assertFalse(res["already_closed"])
            # CDP already offline -> no graceful protocol close attempted.
            mock_close.assert_not_called()
            # SIGTERM then SIGKILL escalation on the orphan PID.
            self.assertIn((3001, bl.signal.SIGTERM), kill_calls)
            self.assertIn((3001, bl.signal.SIGKILL), kill_calls)
            self.assertIn(3001, res["killed_pids"])
            self.assertEqual(res["closed_via"], "sigkill")
            self.assertTrue(res["cdp_offline"])
            # State cleared after everything went away.
            self.assertNotIn("9222", bl._load_browser_state(state_file))

    def test_remote_offline_host_raises_value_error(self):
        offline = {"ok": False, "cdp_url": "http://192.168.1.9:9222", "tabs": []}
        with mock.patch.object(bl, "check_cdp_status", return_value=offline), \
             mock.patch.object(bl, "close_cdp_browser_via_protocol") as mock_close, \
             mock.patch.object(bl.os, "kill") as mock_kill:
            with self.assertRaises(ValueError):
                bl.close_debug_browser("http://192.168.1.9:9222")
        mock_close.assert_not_called()
        mock_kill.assert_not_called()


class TestGuiBrowserEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), gui_app.PipelineRequestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str) -> tuple[int, bytes]:
        url = f"http://127.0.0.1:{self.port}{path}"
        try:
            with self.opener.open(url, timeout=3.0) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            code = exc.code
            exc.close()
            return code, body

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=3.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = json.loads(exc.read().decode("utf-8"))
            code = exc.code
            exc.close()
            return code, body

    def test_allowed_settings_and_html_controls(self):
        for key in ("cap_browser_url", "cap_browser_choice", "cap_browser_custom_path", "cap_browser_profile"):
            self.assertIn(key, gui_app.ALLOWED_SETTING_KEYS)

        code, body = self._get("/")
        self.assertEqual(code, 200)
        html_text = body.decode("utf-8")
        for token in ("btnLaunchBrowser", "btnCheckCdp", "cap_browser_choice", "cap_browser_url", "cdpStatusBox"):
            self.assertIn(token, html_text)

    def test_allowed_keys_include_direction_and_target_url(self):
        self.assertIn("cap_direction", gui_app.ALLOWED_SETTING_KEYS)
        self.assertIn("cap_target_url", gui_app.ALLOWED_SETTING_KEYS)

    def test_html_contains_direction_target_and_close_controls(self):
        code, body = self._get("/")
        self.assertEqual(code, 200)
        html_text = body.decode("utf-8")
        for token in ("cap_direction", "cap_target_url", "btnCloseBrowser"):
            self.assertIn(token, html_text)

    def test_build_command_for_capture_passes_direction_and_url_filters(self):
        base_params = {"output_dir": "../output", "cdp_url": "http://localhost:9222"}

        cmd_http, _ = gui_app.build_command_for_action(
            "capture",
            {**base_params, "direction": "right", "target_url": "https://read.amazon.com/book/B08XYZ"},
        )
        self.assertIn("--direction", cmd_http)
        self.assertEqual(cmd_http[cmd_http.index("--direction") + 1], "right")
        self.assertIn("--target-url", cmd_http)
        self.assertEqual(cmd_http[cmd_http.index("--target-url") + 1], "https://read.amazon.com/book/B08XYZ")
        self.assertNotIn("--url-contains", cmd_http)

        cmd_contains, _ = gui_app.build_command_for_action(
            "capture",
            {**base_params, "direction": "left", "target_url": "bookwalker"},
        )
        self.assertIn("--url-contains", cmd_contains)
        self.assertEqual(cmd_contains[cmd_contains.index("--url-contains") + 1], "bookwalker")
        self.assertNotIn("--target-url", cmd_contains)

        cmd_default, _ = gui_app.build_command_for_action("capture", {**base_params})
        self.assertEqual(cmd_default[cmd_default.index("--direction") + 1], "left")
        self.assertNotIn("--target-url", cmd_default)
        self.assertNotIn("--url-contains", cmd_default)

        with self.assertRaises(ValueError):
            gui_app.build_command_for_action(
                "capture", {**base_params, "direction": "sideways"}
            )

    def test_browser_status_endpoint_forwards_profile_dir(self):
        with mock.patch.object(
            gui_app.browser_launcher,
            "check_cdp_status",
            return_value={"ok": True, "cdp_url": "http://localhost:9222", "tabs": [], "reader_tab_count": 0},
        ) as mock_status:
            code, body = self._get(
                "/api/browser/status?cdp_url=http%3A%2F%2Flocalhost%3A9222&profile_dir=%2Ftmp%2Fprof"
            )
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body.decode("utf-8"))["ok"])
        mock_status.assert_called_once()
        self.assertEqual(mock_status.call_args.kwargs.get("profile_dir"), "/tmp/prof")

    def test_browser_close_endpoint(self):
        fake_res = {"ok": True, "already_closed": False, "closed_via": "cdp", "killed_pids": []}
        with mock.patch.object(gui_app.browser_launcher, "close_debug_browser", return_value=fake_res) as mock_close:
            code, data = self._post_json("/api/browser/close", {
                "cdp_url": "http://localhost:9222",
                "profile_dir": "/tmp/prof",
            })
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["closed_via"], "cdp")
        mock_close.assert_called_once()

        with mock.patch.object(gui_app.browser_launcher, "close_debug_browser", side_effect=ValueError("boom")):
            code_err, data_err = self._post_json("/api/browser/close", {"cdp_url": "bad"})
        self.assertEqual(code_err, 400)
        self.assertIn("boom", data_err["error"])

    def test_browser_list_endpoint(self):
        with mock.patch.object(gui_app.browser_launcher, "detect_browsers", return_value=[{"id": "pw", "label": "PW", "path": "/pw/chrome", "is_windows_exe": False, "source": "playwright"}]):
            code, body = self._get("/api/browser/list")
        self.assertEqual(code, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["browsers"]), 1)
        self.assertEqual(data["browsers"][0]["id"], "pw")

    def test_browser_status_endpoint(self):
        with mock.patch.object(gui_app.browser_launcher, "check_cdp_status", return_value={"ok": True, "cdp_url": "http://localhost:9222", "tabs": [], "reader_tab_count": 0}):
            code, body = self._get("/api/browser/status?cdp_url=http%3A%2F%2Flocalhost%3A9222")
        self.assertEqual(code, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])

        code_bad, body_bad = self._get("/api/browser/status?cdp_url=file%3A%2F%2F%2Fetc%2Fpasswd")
        self.assertEqual(code_bad, 400)
        self.assertFalse(json.loads(body_bad.decode("utf-8"))["ok"])

    def test_browser_launch_endpoint(self):
        fake_res = {"ok": True, "already_running": False, "cdp_ready": True, "browser_label": "PW"}
        with mock.patch.object(gui_app.browser_launcher, "launch_debug_browser", return_value=fake_res) as mock_launch:
            code, data = self._post_json("/api/browser/launch", {
                "cdp_url": "http://localhost:9222",
                "target_url": "https://bookwalker.jp/",
                "browser_choice": "auto",
            })
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        mock_launch.assert_called_once()

        with mock.patch.object(gui_app.browser_launcher, "launch_debug_browser", side_effect=ValueError("bad url")):
            code_err, data_err = self._post_json("/api/browser/launch", {"cdp_url": "bad"})
        self.assertEqual(code_err, 400)
        self.assertIn("bad url", data_err["error"])


class TestHeadlessCaptureAndUpload(unittest.TestCase):
    def test_parse_window_size_and_resolve_launch_mode(self):
        self.assertEqual(bl.parse_window_size("1600,1200"), (1600, 1200))
        self.assertEqual(bl.parse_window_size("1280x960"), (1280, 960))
        with self.assertRaises(ValueError):
            bl.parse_window_size("invalid")

        with mock.patch.object(bl.sys, "platform", "linux"), \
             mock.patch.object(bl, "is_wsl", return_value=False), \
             mock.patch.object(bl, "has_linux_gui_display", return_value=False):
            self.assertEqual(bl.resolve_launch_mode("auto"), "headless")

        with mock.patch.object(bl.sys, "platform", "linux"), \
             mock.patch.object(bl, "is_wsl", return_value=False), \
             mock.patch.object(bl, "has_linux_gui_display", return_value=True):
            self.assertEqual(bl.resolve_launch_mode("auto"), "headed")

        with mock.patch.object(bl.sys, "platform", "linux"), \
             mock.patch.object(bl.shutil, "which", return_value="/usr/bin/xvfb-run"):
            self.assertEqual(bl.resolve_launch_mode("xvfb"), "xvfb")

        with mock.patch.object(bl.sys, "platform", "linux"), \
             mock.patch.object(bl.shutil, "which", return_value=None):
            with self.assertRaises(ValueError):
                bl.resolve_launch_mode("xvfb")

    def test_build_debug_browser_command_headless_and_xvfb(self):
        cmd_hl = bl.build_debug_browser_command(
            "/usr/bin/chrome", 9222, "/tmp/prof", "https://example.com",
            headless_mode="headless", window_size="1440x1080",
        )
        self.assertEqual(cmd_hl[0], "/usr/bin/chrome")
        self.assertIn("--headless=new", cmd_hl)
        self.assertIn("--window-size=1440,1080", cmd_hl)
        self.assertEqual(cmd_hl[-1], "https://example.com")

        cmd_xvfb = bl.build_debug_browser_command(
            "/usr/bin/chrome", 9222, "/tmp/prof", "https://example.com",
            headless_mode="xvfb", window_size="1600,1200", xvfb_bin="/usr/bin/xvfb-run",
        )
        self.assertEqual(cmd_xvfb[:4], ["/usr/bin/xvfb-run", "-a", "-s", "-screen 0 1600x1200x24"])
        self.assertIn("/usr/bin/chrome", cmd_xvfb)
        self.assertNotIn("--headless=new", cmd_xvfb)

    def test_ws_read_text_message_extended_and_fragmented(self):
        import socket
        import struct
        import time

        s1, s2 = socket.socketpair()
        try:
            # Build an unmasked server text frame > 125 bytes (16-bit extended length) + fragmented continuation
            part1 = ("A" * 200).encode("utf-8")
            part2 = ("B" * 50).encode("utf-8")
            frame1 = struct.pack("!BBH", 0x01, 126, len(part1)) + part1  # FIN=0, opcode=1
            frame2 = struct.pack("!BB", 0x80, len(part2)) + part2        # FIN=1, opcode=0
            s1.sendall(frame1 + frame2)
            buf = bytearray()
            msg = bl._ws_read_text_message(s2, buf, time.monotonic() + 2.0)
            self.assertEqual(msg, "A" * 200 + "B" * 50)
        finally:
            s1.close()
            s2.close()

    def test_capture_and_interact_cdp_helpers(self):
        fake_target = {"id": "t1", "title": "Reader", "url": "https://viewer.bookwalker.jp/1", "ws_url": "ws://127.0.0.1:9222/devtools/page/t1"}
        with mock.patch.object(bl, "resolve_cdp_page_target", return_value=fake_target), \
             mock.patch.object(bl, "_call_cdp_ws_commands", return_value=[
                 {"result": {"value": '{"w": 1600, "h": 1200, "url": "https://viewer.bookwalker.jp/1", "title": "Reader"}'}},
                 {"data": "ZmFrZWpwZWc="},
             ]):
            shot = bl.capture_cdp_tab_screenshot("http://localhost:9222")
        self.assertTrue(shot["ok"])
        self.assertEqual(shot["viewport_w"], 1600)
        self.assertEqual(shot["data_b64"], "ZmFrZWpwZWc=")

        with mock.patch.object(bl, "resolve_cdp_page_target", return_value=fake_target), \
             mock.patch.object(bl, "_call_cdp_ws_commands", return_value=[{}, {}, {}]) as mock_ws:
            res = bl.send_cdp_tab_action("http://localhost:9222", action="click", x=400, y=300)
        self.assertTrue(res["ok"])
        self.assertEqual(len(mock_ws.call_args.args[1]), 3)

        with mock.patch.object(bl, "resolve_cdp_page_target", return_value=fake_target):
            with self.assertRaises(ValueError):
                bl.send_cdp_tab_action("http://localhost:9222", action="invalid_action")
            with self.assertRaises(ValueError):
                bl.send_cdp_tab_action("http://localhost:9222", action="key", key="NoSuchKey")

    def test_import_uploaded_images_and_zip_cbz_security(self):
        import base64
        import io
        import zipfile

        png_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
        jpg_bytes = b"\xff\xd8\xff\xe0FAKEJPG"
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("vol1/001.png", png_bytes)
            zf.writestr("vol1/002.jpg", jpg_bytes)
            zf.writestr("../evil.png", png_bytes)  # Zip-Slip must be ignored
            zf.writestr("vol1/not_an_image.png", b"PLAIN_TEXT_NOT_PNG")
            zf.writestr("__MACOSX/._001.png", png_bytes)
        zip_b64 = base64.b64encode(zbuf.getvalue()).decode("ascii")
        png_b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pipe = root / "novel_pipeline"
            pipe.mkdir()
            orig_resolve = gui_app.resolve_safe_path

            def _res(raw_path: str, base_dir: Path | None = None) -> Path:
                return orig_resolve(raw_path, base_dir=pipe if base_dir is None else base_dir)

            with mock.patch.object(gui_app, "ROOT_DIR", root), \
                 mock.patch.object(gui_app, "PIPELINE_DIR", pipe), \
                 mock.patch.object(gui_app, "resolve_safe_path", side_effect=_res):
                res = gui_app.import_uploaded_images(
                    "../output",
                    [
                        {"name": "chapter1.cbz", "data_b64": zip_b64},
                        {"name": "003.png", "data_b64": png_b64},
                    ],
                    overwrite=False,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["saved_count"], 3)
                self.assertEqual(res["skipped_count"], 1)  # not_an_image.png
                out_dir = root / "output"
                self.assertTrue((out_dir / "001.png").is_file())
                self.assertTrue((out_dir / "002.jpg").is_file())
                self.assertTrue((out_dir / "003.png").is_file())
                self.assertFalse((root / "evil.png").exists())

                # Second upload with overwrite=False skips existing
                res2 = gui_app.import_uploaded_images(
                    "../output",
                    [{"name": "003.png", "data_b64": png_b64}],
                    overwrite=False,
                )
                self.assertEqual(res2["saved_count"], 0)
                self.assertEqual(res2["skipped_count"], 1)

    def test_gui_html_contains_headless_controls_and_routes(self):
        for marker in (
            'id="cap_headless_mode"',
            'id="cap_window_size"',
            'id="headlessGuideDetails"',
            'id="cdpLiveImg"',
            'id="capUploadDropzone"',
            "/api/browser/screenshot",
            "/api/browser/interact",
            "/api/images/upload",
        ):
            self.assertIn(marker, gui_app.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
