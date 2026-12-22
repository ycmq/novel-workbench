#!/usr/bin/env python3
"""Unit tests for shared series glossary paths and project dictionary inheritance in gui_app.py."""

from __future__ import annotations

import json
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

import gui_app  # noqa: E402


class TestProjectDictSharing(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root_dir = Path(self._tmp.name).resolve()
        self.pipeline_dir = self.root_dir / "novel_pipeline"
        self.pipeline_dir.mkdir(parents=True, exist_ok=True)
        self.projects_file = self.pipeline_dir / "projects.json"

        orig_resolve = gui_app.resolve_safe_path

        def _resolve_in_tmp(raw_path: str, base_dir: Path | None = None) -> Path:
            return orig_resolve(raw_path, base_dir=self.pipeline_dir if base_dir is None else base_dir)

        self._patches = [
            mock.patch.object(gui_app, "ROOT_DIR", self.root_dir),
            mock.patch.object(gui_app, "PIPELINE_DIR", self.pipeline_dir),
            mock.patch.object(gui_app, "PROJECTS_FILE", self.projects_file),
            mock.patch.object(gui_app, "resolve_safe_path", side_effect=_resolve_in_tmp),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_resolve_project_dict_path_default_and_custom(self):
        default_proj = {"galtransl_dir": "galtransl_project_v1"}
        self.assertEqual(
            gui_app.resolve_project_dict_path(default_proj),
            (self.pipeline_dir / "galtransl_project_v1" / "项目GPT字典.txt").resolve(),
        )

        shared_proj = {
            "galtransl_dir": "galtransl_project_v2",
            "dict_file": "galtransl_project_series/系列GPT字典.txt",
        }
        self.assertEqual(
            gui_app.resolve_project_dict_path(shared_proj),
            (self.pipeline_dir / "galtransl_project_series" / "系列GPT字典.txt").resolve(),
        )

    def test_count_glossary_entries_ignores_comments_and_blanks(self):
        dict_path = self.pipeline_dir / "sample_dict.txt"
        dict_path.write_text(
            "# comment\n"
            "// another comment\n"
            "----------↓人名↓----------\n"
            "伊丹耀司\t伊丹耀司\t男主\n"
            "ロゥリィ\t萝莉\t亚神\n"
            "malformed_without_tab\n"
            "\n"
            "レレイ\t蕾莱\n",
            encoding="utf-8",
        )
        self.assertEqual(gui_app.count_glossary_entries(dict_path), 3)

    def test_inherit_glossary_copies_when_empty_and_merges_without_overwriting(self):
        src = self.pipeline_dir / "src_dict.txt"
        src.write_text(
            "# Header\n"
            "----------↓人名↓----------\n"
            "伊丹耀司\t伊丹耀司\t男主\n"
            "ロゥリィ\t萝莉\t亚神\n"
            "テュカ\t杜嘉\t精灵\n",
            encoding="utf-8",
        )

        # 1. Copy verbatim when target does not exist
        dst_new = self.pipeline_dir / "vol2" / "项目GPT字典.txt"
        res_copy = gui_app.inherit_glossary_file(src, dst_new, source_label="Vol 1")
        self.assertEqual(res_copy, {"action": "copied", "added": 3})
        self.assertEqual(dst_new.read_text(encoding="utf-8"), src.read_text(encoding="utf-8"))

        # 2. Merge only missing jp keys when target already has custom translations
        dst_existing = self.pipeline_dir / "vol3" / "项目GPT字典.txt"
        dst_existing.parent.mkdir(parents=True, exist_ok=True)
        dst_existing.write_text("ロゥリィ\t萝莉·麦丘利\t自定义译名\n", encoding="utf-8")

        res_merge = gui_app.inherit_glossary_file(src, dst_existing, source_label="Vol 1")
        self.assertEqual(res_merge, {"action": "merged", "added": 2})
        merged_text = dst_existing.read_text(encoding="utf-8")
        self.assertIn("ロゥリィ\t萝莉·麦丘利\t自定义译名", merged_text)
        self.assertNotIn("ロゥリィ\t萝莉\t亚神", merged_text)
        self.assertIn("伊丹耀司\t伊丹耀司\t男主", merged_text)
        self.assertIn("テュカ\t杜嘉\t精灵", merged_text)
        self.assertIn("# Inherited from Vol 1", merged_text)

        # 3. No-op when source and destination are the same file
        res_same = gui_app.inherit_glossary_file(src, src, source_label="Self")
        self.assertEqual(res_same, {"action": "same_file", "added": 0})

    def test_compute_project_stats_uses_shared_dict_file(self):
        shared_dict = self.pipeline_dir / "shared" / "series_dict.txt"
        shared_dict.parent.mkdir(parents=True, exist_ok=True)
        shared_dict.write_text("伊丹\t伊丹\t主角\n栗林\t栗林\t队员\n", encoding="utf-8")

        proj = {
            "id": "vol6",
            "name": "Vol 6",
            "images_dir": "../output_vol6",
            "work_dir": "work_vol6",
            "galtransl_dir": "galtransl_project_vol6",
            "dict_file": "shared/series_dict.txt",
        }
        enriched = gui_app.compute_project_stats(proj)
        stats = enriched["stats"]
        self.assertTrue(stats["dict_exists"])
        self.assertTrue(stats["dict_shared"])
        self.assertEqual(stats["dict_entries"], 2)
        self.assertEqual(stats["dict_resolved"], "shared/series_dict.txt")

    def test_api_projects_shared_and_inherited_dict_and_html_controls(self):
        # Seed vol1 with a populated dictionary
        vol1_dict = self.pipeline_dir / "galtransl_project_vol1" / "项目GPT字典.txt"
        vol1_dict.parent.mkdir(parents=True, exist_ok=True)
        vol1_dict.write_text("伊丹\t伊丹\t主角\n蕾莱\t蕾莱\t法师\n", encoding="utf-8")
        gui_app.save_projects_store({
            "active_id": "vol1",
            "projects": [{
                "id": "vol1",
                "name": "Series Vol 1",
                "author": "Author",
                "images_dir": "../output_vol1",
                "work_dir": "work_vol1",
                "galtransl_dir": "galtransl_project_vol1",
                "dict_file": "",
                "cover": "",
            }],
        })

        server = ThreadingHTTPServer(("127.0.0.1", 0), gui_app.PipelineRequestHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def post_json(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=3.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        try:
            # Verify HTML includes new controls
            with opener.open(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
                html = resp.read().decode("utf-8")
            for elem_id in ("proj_dict_file", "proj_dict_pick", "proj_inherit_dict"):
                self.assertIn(elem_id, html)

            # Create vol2 inheriting from vol1
            code, res2 = post_json("/api/projects", {
                "id": "vol2",
                "name": "Series Vol 2",
                "images_dir": "../output_vol2",
                "work_dir": "work_vol2",
                "galtransl_dir": "galtransl_project_vol2",
                "dict_file": "",
                "inherit_dict_from": "vol1",
            })
            self.assertEqual(code, 200)
            self.assertEqual(res2["init_result"]["dict_inherit"], {"action": "copied", "added": 2})
            self.assertEqual(res2["project"]["stats"]["dict_entries"], 2)
            self.assertFalse(res2["project"]["stats"]["dict_shared"])

            # Create vol3 sharing vol1's dictionary directly
            code, res3 = post_json("/api/projects", {
                "id": "vol3",
                "name": "Series Vol 3",
                "images_dir": "../output_vol3",
                "work_dir": "work_vol3",
                "galtransl_dir": "galtransl_project_vol3",
                "dict_file": "galtransl_project_vol1/项目GPT字典.txt",
            })
            self.assertEqual(code, 200)
            self.assertEqual(res3["project"]["dict_file"], "galtransl_project_vol1/项目GPT字典.txt")
            self.assertTrue(res3["project"]["stats"]["dict_shared"])
            self.assertEqual(res3["project"]["stats"]["dict_entries"], 2)

            # Verify series HTML controls exist
            for elem_id in ("proj_series", "proj_series_pick", "proj_series_dir"):
                self.assertIn(elem_id, html)

            # Create a nested series volume with automatic series_dir paths and explicit author
            code, res_s1 = post_json("/api/projects", {
                "series": "GATE S2",
                "series_dir": "series/gate_s2",
                "id": "vol6",
                "name": "GATE S2 Vol 6",
                "author": "柳内巧",
                "inherit_dict_from": "vol1",
            })
            self.assertEqual(code, 200)
            proj_s1 = res_s1["project"]
            self.assertEqual(proj_s1["series"], "GATE S2")
            self.assertEqual(proj_s1["series_dir"], "series/gate_s2")
            self.assertEqual(proj_s1["author"], "柳内巧")
            self.assertEqual(proj_s1["work_dir"], "series/gate_s2/vol6/work")
            self.assertEqual(proj_s1["galtransl_dir"], "series/gate_s2/vol6/translation")
            self.assertEqual(proj_s1["images_dir"], "series/gate_s2/vol6/images")
            self.assertEqual(proj_s1["dict_file"], "series/gate_s2/系列GPT字典.txt")
            self.assertTrue((self.pipeline_dir / "series/gate_s2/vol6/translation/input").is_dir())
            self.assertTrue((self.pipeline_dir / "series/gate_s2/vol6/translation/output").is_dir())
            self.assertFalse((self.pipeline_dir / "series/gate_s2/vol6/galtransl_project").exists())
            self.assertEqual(proj_s1["stats"]["input_subdir"], "input")
            self.assertEqual(proj_s1["stats"]["output_subdir"], "output")
            self.assertTrue(proj_s1["stats"]["dict_shared"])
            self.assertEqual(proj_s1["stats"]["dict_entries"], 2)

            # Create a second volume in the same series with Unknown/omitted author -> reuses series author
            code, res_s2 = post_json("/api/projects", {
                "series": "GATE S2",
                "series_dir": "series/gate_s2",
                "id": "vol7",
                "name": "GATE S2 Vol 7",
                "author": "Unknown",
            })
            self.assertEqual(code, 200)
            proj_s2 = res_s2["project"]
            self.assertEqual(proj_s2["author"], "柳内巧")
            self.assertEqual(proj_s2["dict_file"], "series/gate_s2/系列GPT字典.txt")
            self.assertEqual(proj_s2["work_dir"], "series/gate_s2/vol7/work")
            self.assertEqual(proj_s2["stats"]["dict_entries"], 2)

            # Scanning a newly discovered volume in the same series reuses series author
            (self.pipeline_dir / "series" / "gate_s2" / "vol9" / "work").mkdir(parents=True, exist_ok=True)
            code, scan_res = post_json("/api/projects/scan", {})
            self.assertEqual(code, 200)
            vol9 = next((p for p in scan_res["projects"] if p["work_dir"] == "series/gate_s2/vol9/work"), None)
            self.assertIsNotNone(vol9)
            self.assertEqual(vol9["author"], "柳内巧")

            # Explicit custom author overrides series author
            code, res_s3 = post_json("/api/projects", {
                "series": "GATE S2",
                "series_dir": "series/gate_s2",
                "id": "vol8",
                "name": "GATE S2 Vol 8",
                "author": "特邀作者",
            })
            self.assertEqual(code, 200)
            self.assertEqual(res_s3["project"]["author"], "特邀作者")

            self.assertIn("maybeFillSeriesAuthor", html)
            self.assertIn("markProjPathEdited('author')", html)
        finally:
            server.shutdown()
            server.server_close()

    def test_build_series_default_paths_and_nested_discovery(self):
        nested = gui_app.build_series_default_paths("vol1", "series/gate_s2")
        self.assertEqual(nested, {
            "images_dir": "series/gate_s2/vol1/images",
            "work_dir": "series/gate_s2/vol1/work",
            "galtransl_dir": "series/gate_s2/vol1/translation",
            "dict_file": "series/gate_s2/系列GPT字典.txt",
        })

        flat = gui_app.build_series_default_paths("vol1", "")
        self.assertEqual(flat, {
            "images_dir": "../output_vol1",
            "work_dir": "work_vol1",
            "galtransl_dir": "translation_vol1",
            "dict_file": "",
        })

        # Create a nested series volume on disk and verify discover_existing_projects defaults to translation/
        sdir = self.pipeline_dir / "series" / "my_series"
        vwork = sdir / "vol1" / "work"
        vwork.mkdir(parents=True, exist_ok=True)
        (sdir / "系列GPT字典.txt").write_text("勇者\t勇者\t主角\n", encoding="utf-8")

        # Also create a legacy nested volume with an existing galtransl_project/gt_input to verify backward compat
        legacy_vol = sdir / "vol_legacy"
        (legacy_vol / "work").mkdir(parents=True, exist_ok=True)
        (legacy_vol / "galtransl_project" / "gt_input").mkdir(parents=True, exist_ok=True)
        (legacy_vol / "galtransl_project" / "gt_input" / "part_001.json").write_text("[]", encoding="utf-8")

        discovered = gui_app.discover_existing_projects()
        match = next((p for p in discovered if p.get("work_dir") == "series/my_series/vol1/work"), None)
        self.assertIsNotNone(match)
        self.assertEqual(match["series"], "my_series")
        self.assertEqual(match["galtransl_dir"], "series/my_series/vol1/translation")
        self.assertEqual(match["dict_file"], "series/my_series/系列GPT字典.txt")

        legacy_match = next((p for p in discovered if p.get("work_dir") == "series/my_series/vol_legacy/work"), None)
        self.assertIsNotNone(legacy_match)
        self.assertEqual(legacy_match["galtransl_dir"], "series/my_series/vol_legacy/galtransl_project")
        legacy_stats = gui_app.compute_project_stats(legacy_match)["stats"]
        self.assertEqual(legacy_stats["input_subdir"], "gt_input")
        self.assertEqual(legacy_stats["output_subdir"], "gt_output")
        self.assertEqual(legacy_stats["gt_input_count"], 1)

    def test_resolve_series_author_matches_dir_and_name(self):
        projects = [
            {"id": "v1", "series": "GATE S2", "series_dir": "series/gate_s2", "author": "Unknown"},
            {"id": "v2", "series": "GATE S2", "series_dir": "series/gate_s2", "author": "柳内巧"},
            {"id": "v3", "series": "Other", "series_dir": "", "author": "甲作者"},
        ]
        self.assertEqual(
            gui_app.resolve_series_author(projects, series="GATE S2", series_dir="series/gate_s2"),
            "柳内巧",
        )
        self.assertEqual(
            gui_app.resolve_series_author(projects, series="other", series_dir=""),
            "甲作者",
        )
        self.assertEqual(
            gui_app.resolve_series_author(projects, series="GATE S2", series_dir="series/gate_s2", exclude_id="v2"),
            "",
        )


if __name__ == "__main__":
    unittest.main()
