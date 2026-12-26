import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402


class TestTxtAssetDiscovery(unittest.TestCase):
    def _patch_dirs(self, root_dir: Path, pipeline_dir: Path):
        return mock.patch.multiple(
            gui_app,
            ROOT_DIR=root_dir,
            PIPELINE_DIR=pipeline_dir,
            PROJECTS_FILE=pipeline_dir / "projects.json",
        )

    def test_discovers_all_series_books_and_filters_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = root / "novel_pipeline"
            pipe.mkdir()

            # Noise files that must NEVER appear in txt_files
            (root / "requirements.txt").write_text("requests\n", encoding="utf-8")
            (pipe / "galtransl_project").mkdir()
            (pipe / "galtransl_project" / "项目GPT字典.txt").write_text("a\tb\n", encoding="utf-8")

            # Series with unregistered volumes + non-numeric dir name (nippon1)
            for vol, book in [("nippon1", "日本国召唤1"), ("3", "日本国召唤3"), ("6", "日本国召唤6")]:
                w = pipe / "series" / "日本国召唤" / vol / "work"
                w.mkdir(parents=True)
                (w / "book_jp_clean.txt").write_text("jp\n", encoding="utf-8")
                (w / f"{book}.txt").write_text("zh\n", encoding="utf-8")
                (w / f"{book}_reviewed.txt").write_text("zh rev\n", encoding="utf-8")
                (w / f"{book}_bilingual.txt").write_text("bi\n", encoding="utf-8")
                (w / f"{book}.epub").write_bytes(b"PK")
            (pipe / "series" / "日本国召唤" / "系列GPT字典.txt").write_text("x\ty\n", encoding="utf-8")

            # Series with suffixed work_* dir (e.g. GateS2_1/work_gate_s2-1)
            gw = pipe / "series" / "Gate" / "GateS2_1" / "work_gate_s2-1"
            gw.mkdir(parents=True)
            (gw / "Gate S2 1.txt").write_text("gate\n", encoding="utf-8")
            (gw / "Gate S2 1_reviewed.txt").write_text("gate rev\n", encoding="utf-8")
            (gw / "book_jp_clean_reviewed.txt").write_text("bad rev\n", encoding="utf-8")

            # Legacy top-level work dir
            lw = pipe / "work"
            lw.mkdir()
            (lw / "Legacy Book.txt").write_text("legacy\n", encoding="utf-8")
            (lw / "book_annotated.txt").write_text("## Ch1\n", encoding="utf-8")

            # Register ONLY volume 6 in projects.json to verify unregistered books are still discovered
            (pipe / "projects.json").write_text(
                '{"active_id":"6","projects":[{"id":"6","name":"日本国召唤6","author":"みのろう",'
                '"series":"日本国召唤","series_dir":"series/日本国召唤","images_dir":"series/日本国召唤/6/images",'
                '"work_dir":"series/日本国召唤/6/work","galtransl_dir":"series/日本国召唤/6/translation","cover":""}]}',
                encoding="utf-8",
            )

            with self._patch_dirs(root, pipe):
                assets = gui_app.discover_workspace_assets()

            txt_files = assets["txt_files"]
            names = [f["name"] for f in txt_files]
            paths = [f["path"] for f in txt_files]

            # Noise excluded
            self.assertNotIn("requirements.txt", names)
            self.assertNotIn("项目GPT字典.txt", names)
            self.assertNotIn("系列GPT字典.txt", names)

            # Unregistered series volumes & suffixed work_* dirs discovered
            self.assertIn("series/日本国召唤/nippon1/work/日本国召唤1_reviewed.txt", paths)
            self.assertIn("series/日本国召唤/3/work/日本国召唤3_reviewed.txt", paths)
            self.assertIn("series/日本国召唤/6/work/日本国召唤6_reviewed.txt", paths)
            self.assertIn("series/Gate/GateS2_1/work_gate_s2-1/Gate S2 1_reviewed.txt", paths)
            self.assertIn("work/Legacy Book.txt", paths)

            # EPUBs from unregistered volumes also discovered
            epub_paths = [f["path"] for f in assets["epub_files"]]
            self.assertIn("series/日本国召唤/3/work/日本国召唤3.epub", epub_paths)
            self.assertIn("series/日本国召唤/nippon1/work/日本国召唤1.epub", epub_paths)

            # Role classification & primary flags
            by_path = {f["path"]: f for f in txt_files}
            self.assertEqual(by_path["series/日本国召唤/6/work/日本国召唤6_reviewed.txt"]["role"], "reviewed")
            self.assertTrue(by_path["series/日本国召唤/6/work/日本国召唤6_reviewed.txt"]["is_primary"])
            self.assertEqual(by_path["series/日本国召唤/6/work/日本国召唤6.txt"]["role"], "translated")
            self.assertTrue(by_path["series/日本国召唤/6/work/日本国召唤6.txt"]["is_primary"])
            self.assertEqual(by_path["series/日本国召唤/6/work/日本国召唤6_bilingual.txt"]["role"], "bilingual")
            self.assertFalse(by_path["series/日本国召唤/6/work/日本国召唤6_bilingual.txt"]["is_primary"])
            self.assertEqual(by_path["series/日本国召唤/6/work/book_jp_clean.txt"]["role"], "source")
            self.assertFalse(by_path["series/日本国召唤/6/work/book_jp_clean.txt"]["is_primary"])
            self.assertEqual(by_path["series/Gate/GateS2_1/work_gate_s2-1/book_jp_clean_reviewed.txt"]["role"], "source")
            self.assertFalse(by_path["series/Gate/GateS2_1/work_gate_s2-1/book_jp_clean_reviewed.txt"]["is_primary"])
            self.assertEqual(by_path["work/book_annotated.txt"]["role"], "annotated")
            self.assertTrue(by_path["work/book_annotated.txt"]["is_primary"])

            # Natural ordering inside 日本国召唤 puts volume 1 (nippon1) before 3 and 6, and reviewed before translated
            jp_primary = [
                f["name"]
                for f in txt_files
                if f["group"] == "日本国召唤" and f["is_primary"]
            ]
            self.assertEqual(
                jp_primary,
                [
                    "日本国召唤1_reviewed.txt",
                    "日本国召唤1.txt",
                    "日本国召唤3_reviewed.txt",
                    "日本国召唤3.txt",
                    "日本国召唤6_reviewed.txt",
                    "日本国召唤6.txt",
                ],
            )

    def test_discover_existing_projects_finds_suffixed_series_work_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = root / "novel_pipeline"
            gw = pipe / "series" / "Gate" / "GateS2_1" / "work_gate_s2-1"
            gw.mkdir(parents=True)
            (pipe / "series" / "Gate" / "GateS2_1" / "galtransl_project_gate_s2-1").mkdir()
            (gw / "Gate S2 1.txt").write_text("hello\n", encoding="utf-8")
            (gw / "Gate S2 1_reviewed.txt").write_text("hello rev\n", encoding="utf-8")

            with self._patch_dirs(root, pipe):
                discovered = gui_app.discover_existing_projects()

            gate_proj = next((p for p in discovered if p.get("series") == "Gate"), None)
            self.assertIsNotNone(gate_proj)
            self.assertEqual(gate_proj["name"], "Gate S2 1")
            self.assertEqual(gate_proj["work_dir"], "series/Gate/GateS2_1/work_gate_s2-1")
            self.assertEqual(gate_proj["galtransl_dir"], "series/Gate/GateS2_1/galtransl_project_gate_s2-1")

    def test_html_contains_grouped_txt_picker_wiring(self):
        html_src = gui_app.HTML_PAGE
        self.assertIn("function renderTxtPickers(", html_src)
        self.assertIn("<optgroup label=", html_src)
        self.assertIn("txtGroupActive", html_src)
        self.assertIn("txtRoleReviewed", html_src)
        self.assertIn("renderTxtPickers(latestAssets, proj);", html_src)


if __name__ == "__main__":
    unittest.main()
