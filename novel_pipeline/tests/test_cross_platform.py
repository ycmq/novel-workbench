#!/usr/bin/env python3
"""Cross-platform (Windows / Linux / WSL) compatibility unit tests."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
NOVEL_DIR = PIPELINE_DIR.parent
for _p in (str(PIPELINE_DIR), str(NOVEL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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

import browser_launcher as bl  # noqa: E402
import capture_bookwalker as cb  # noqa: E402
import gui_app  # noqa: E402


class TestCrossPlatformGuiApp(unittest.TestCase):
    def test_discover_venv_python_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "novel"
            win_py = root / "venv" / "Scripts" / "python.exe"
            win_py.parent.mkdir(parents=True)
            win_py.write_text("", encoding="utf-8")
            with mock.patch.object(gui_app.sys, "platform", "win32"):
                self.assertEqual(gui_app._discover_venv_python(root), win_py)

    def test_discover_venv_python_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "novel"
            lin_py = root / "venv" / "bin" / "python"
            lin_py.parent.mkdir(parents=True)
            lin_py.write_text("", encoding="utf-8")
            with mock.patch.object(gui_app.sys, "platform", "linux"):
                self.assertEqual(gui_app._discover_venv_python(root), lin_py)

    def test_to_pipeline_rel_normalizes_backslashes(self):
        sample = gui_app.PIPELINE_DIR / "series" / "Gate" / "vol1" / "work"
        with mock.patch.object(gui_app.os.path, "relpath", return_value=r"series\Gate\vol1\work"):
            self.assertEqual(gui_app.to_pipeline_rel(sample), "series/Gate/vol1/work")

    def test_job_manager_start_sets_new_process_group_on_windows(self):
        mgr = gui_app.JobManager()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = 0
        fake_proc.stdout = []
        fake_proc.wait.return_value = 0

        with (
            mock.patch.object(gui_app.sys, "platform", "win32"),
            mock.patch.object(gui_app.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True),
            mock.patch.object(gui_app.subprocess, "Popen", return_value=fake_proc) as mock_popen,
            mock.patch.object(gui_app.threading, "Thread"),
        ):
            mgr.start("test", [sys.executable, "-c", "pass"], gui_app.PIPELINE_DIR)

        self.assertEqual(mock_popen.call_args.kwargs.get("creationflags"), 512)

    def test_job_manager_stop_sends_ctrl_break_on_windows(self):
        mgr = gui_app.JobManager()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        mgr._proc = fake_proc
        mgr.status = "running"

        with (
            mock.patch.object(gui_app.sys, "platform", "win32"),
            mock.patch.object(gui_app.signal, "CTRL_BREAK_EVENT", 1, create=True),
            mock.patch.object(gui_app.threading, "Thread"),
        ):
            ok = mgr.stop()

        self.assertTrue(ok)
        fake_proc.send_signal.assert_called_once_with(1)
        fake_proc.terminate.assert_not_called()

    def test_job_manager_stop_falls_back_to_terminate_on_windows_value_error(self):
        mgr = gui_app.JobManager()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.send_signal.side_effect = ValueError("Unsupported signal")
        mgr._proc = fake_proc
        mgr.status = "running"

        with (
            mock.patch.object(gui_app.sys, "platform", "win32"),
            mock.patch.object(gui_app.signal, "CTRL_BREAK_EVENT", 1, create=True),
            mock.patch.object(gui_app.threading, "Thread"),
        ):
            ok = mgr.stop()

        self.assertTrue(ok)
        fake_proc.terminate.assert_called_once()

    def test_job_manager_stop_sends_sigint_on_linux(self):
        mgr = gui_app.JobManager()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        mgr._proc = fake_proc
        mgr.status = "running"

        with (
            mock.patch.object(gui_app.sys, "platform", "linux"),
            mock.patch.object(gui_app.threading, "Thread"),
        ):
            ok = mgr.stop()

        self.assertTrue(ok)
        fake_proc.send_signal.assert_called_once_with(signal.SIGINT)


class TestCrossPlatformBrowserLauncher(unittest.TestCase):
    def test_close_debug_browser_windows_uses_taskkill_without_sigkill(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            run_calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                run_calls.append(list(cmd))
                return mock.MagicMock(returncode=0)

            def fake_find_pids(port, profile_dir="", state_file=None):
                return [] if any("/F" in c for c in run_calls) else [4242]

            sig_stub = mock.Mock(spec=["SIGTERM"])
            sig_stub.SIGTERM = signal.SIGTERM

            with (
                mock.patch.object(bl.sys, "platform", "win32"),
                mock.patch.object(bl, "signal", sig_stub),
                mock.patch.object(bl, "check_cdp_status", return_value={"ok": False}),
                mock.patch.object(bl, "find_browser_pids_for_port", side_effect=fake_find_pids),
                mock.patch.object(bl.shutil, "which", return_value=r"C:\Windows\System32\taskkill.exe"),
                mock.patch.object(bl.subprocess, "run", side_effect=fake_run),
                mock.patch.object(bl.time, "sleep"),
                mock.patch.object(bl.time, "monotonic", side_effect=[0.0, 2.0, 2.1, 3.0, 3.1]),
            ):
                res = bl.close_debug_browser(
                    "http://127.0.0.1:9222",
                    state_file=state_file,
                    wait_exit_seconds=0.0,
                )

            self.assertTrue(res["ok"])
            self.assertIn([r"C:\Windows\System32\taskkill.exe", "/PID", "4242", "/T"], run_calls)
            self.assertIn([r"C:\Windows\System32\taskkill.exe", "/PID", "4242", "/T", "/F"], run_calls)

    def test_terminate_pid_windows_falls_back_to_sigterm_when_taskkill_missing(self):
        with (
            mock.patch.object(bl.sys, "platform", "win32"),
            mock.patch.object(bl.shutil, "which", return_value=None),
            mock.patch.object(bl.os, "kill") as mock_kill,
        ):
            self.assertTrue(bl._terminate_pid(9001, force=True))
            mock_kill.assert_called_once_with(9001, bl.signal.SIGTERM)


class TestCrossPlatformCaptureSignals(unittest.TestCase):
    def test_install_sigint_handler_registers_sigbreak_when_present(self):
        stop_event = threading.Event()
        registered: dict[int, object] = {}

        def fake_signal(sig, handler):
            registered[sig] = handler
            return None

        with (
            mock.patch.object(cb.signal, "SIGBREAK", 21, create=True),
            mock.patch.object(cb.signal, "getsignal", return_value=None),
            mock.patch.object(cb.signal, "signal", side_effect=fake_signal),
        ):
            cb._install_sigint_handler(stop_event)

        self.assertIn(cb.signal.SIGINT, registered)
        self.assertIn(21, registered)
        handler = registered[21]
        assert callable(handler)
        handler(21, None)
        self.assertTrue(stop_event.is_set())


class TestEnglishI18nAndPlaceholders(unittest.TestCase):
    def _extract_i18n_en_block(self) -> str:
        import re

        m = re.search(r"const I18N = \{.*?\n  en: \{(.*?)\n  \}\n\};", gui_app.HTML_PAGE, re.S)
        self.assertIsNotNone(m, "Could not locate I18N.en block in HTML_PAGE")
        assert m is not None
        return m.group(1)

    def test_i18n_en_block_contains_no_cjk(self):
        import re

        en_block = self._extract_i18n_en_block()
        cjk_lines = [line.strip() for line in en_block.splitlines() if re.search(r"[\u4e00-\u9fff]", line)]
        self.assertEqual(cjk_lines, [], f"Found CJK characters in I18N.en: {cjk_lines}")

    def test_ocr_title_removes_qwen_everywhere(self):
        import re

        self.assertIn('<h2 data-i18n="ocrTitle">本地批量 OCR 提取 (llama.cpp / vLLM)</h2>', gui_app.HTML_PAGE)
        self.assertIn('ocrTitle: "Local Batch OCR (llama.cpp / vLLM)"', gui_app.HTML_PAGE)
        self.assertIn('ocrTitle: "本地批量 OCR 提取 (llama.cpp / vLLM)"', gui_app.HTML_PAGE)
        ocr_matches = re.findall(r"ocrTitle.*", gui_app.HTML_PAGE)
        for line in ocr_matches:
            self.assertNotIn("qwen", line.lower())

    def test_removed_specific_book_and_series_placeholders(self):
        for forbidden in ("GATE 奇幻自卫队", "万能鉴定士", "gate_vol2", "gate_s2", "平安夜"):
            self.assertNotIn(forbidden, gui_app.HTML_PAGE, f"Forbidden placeholder still present: {forbidden}")

    def test_qwen_preset_button_removed(self):
        self.assertNotIn("btnQwen100kPreset", gui_app.HTML_PAGE)
        self.assertNotIn("applyLocalQwen100kPreset", gui_app.HTML_PAGE)

    def test_html_cjk_options_and_placeholders_have_i18n(self):
        from html.parser import HTMLParser
        import re

        cjk = re.compile(r"[\u4e00-\u9fff]")
        html_body = gui_app.HTML_PAGE.split("<script>")[0]
        issues: list[str] = []

        class _Checker(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.stack: list[tuple[str, dict[str, str | None]]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                d = dict(attrs)
                self.stack.append((tag, d))
                ph = d.get("placeholder") or ""
                if tag == "input" and cjk.search(ph) and "data-i18n-ph" not in d:
                    issues.append(f"input#{d.get('id')} placeholder={ph!r}")

            def handle_endtag(self, tag: str) -> None:
                if self.stack:
                    self.stack.pop()

            def handle_data(self, data: str) -> None:
                if not cjk.search(data):
                    return
                if self.stack and self.stack[-1][0] == "option":
                    d = self.stack[-1][1]
                    if "data-i18n" not in d:
                        issues.append(f"option text={data.strip()!r}")

        _Checker().feed(html_body)
        self.assertEqual(issues, [], f"Untranslated HTML nodes found: {issues}")


if __name__ == "__main__":
    unittest.main()
