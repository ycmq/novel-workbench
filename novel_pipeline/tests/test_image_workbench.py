#!/usr/bin/env python3
"""Unit tests for Image Workbench & interactive cropper helpers/routes in gui_app.py."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402

PNG_HEADER = b"\x89PNG\r\n\x1a\n"


class TestImageWorkbench(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root_dir = Path(self._tmp.name).resolve()
        self.pipeline_dir = self.root_dir / "novel_pipeline"
        self.pipeline_dir.mkdir(parents=True, exist_ok=True)

        orig_resolve = gui_app.resolve_safe_path

        def _resolve_in_tmp(raw_path: str, base_dir: Path | None = None) -> Path:
            return orig_resolve(raw_path, base_dir=self.pipeline_dir if base_dir is None else base_dir)

        self._patches = [
            mock.patch.object(gui_app, "ROOT_DIR", self.root_dir),
            mock.patch.object(gui_app, "PIPELINE_DIR", self.pipeline_dir),
            mock.patch.object(gui_app, "resolve_safe_path", side_effect=_resolve_in_tmp),
        ]
        for p in self._patches:
            p.start()

        self.images_dir = self.pipeline_dir / "images"
        self.work_dir = self.pipeline_dir / "work"
        self.illust_dir = self.work_dir / "illustrations"
        self.images_dir.mkdir(parents=True)
        self.illust_dir.mkdir(parents=True)

        (self.images_dir / "001.png").write_bytes(PNG_HEADER + b"001")
        (self.images_dir / "002.png").write_bytes(PNG_HEADER + b"002")
        (self.images_dir / "014.png").write_bytes(PNG_HEADER + b"014")
        (self.illust_dir / "014_illust1.png").write_bytes(PNG_HEADER + b"014crop")

        manifest = {
            "illustrations": [
                {"after_para_index": -1, "page": "001.png"},
                {
                    "after_para_index": 5,
                    "page": "014_illust1.png",
                    "source_page": "014.png",
                    "bbox": [194, 37, 490, 912],
                },
            ]
        }
        (self.work_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        self.txt_path = self.work_dir / "book.txt"
        self.txt_path.write_text(
            "【插画：001.png】\n\n第一段正文。\n\n【插画：014_illust1.png】\n\n第二段正文。\n",
            encoding="utf-8",
        )

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_list_workbench_images(self):
        data = gui_app.list_workbench_images("images", "work", "work/book.txt")
        self.assertEqual([s["name"] for s in data["screenshots"]], ["001.png", "002.png", "014.png"])
        self.assertTrue(data["screenshots"][0]["in_txt"])
        self.assertFalse(data["screenshots"][1]["in_txt"])
        self.assertEqual(data["screenshots"][2]["cropped_files"], ["014_illust1.png"])
        self.assertTrue(data["screenshots"][2]["in_txt"])

        self.assertEqual([c["name"] for c in data["cropped"]], ["014_illust1.png"])
        self.assertEqual(data["cropped"][0]["source_page"], "014.png")
        self.assertEqual(data["cropped"][0]["bbox"], [194, 37, 490, 912])
        self.assertTrue(data["cropped"][0]["in_txt"])

        self.assertEqual(len(data["txt_placements"]), 2)
        self.assertEqual(data["txt_placements"][1]["line_no"], 5)
        self.assertTrue(data["txt_placements"][1]["is_cropped"])
        self.assertEqual(data["txt_placements"][1]["prev_snippet"], "第一段正文。")
        self.assertEqual(data["txt_placements"][1]["next_snippet"], "第二段正文。")

    def test_crop_and_save_canvas_fallback_and_security(self):
        fake_png = PNG_HEADER + b"CROPPED_BYTES"
        data_url = "data:image/png;base64," + base64.b64encode(fake_png).decode("ascii")
        with mock.patch.object(gui_app, "HAS_PIL", False):
            res = gui_app.crop_and_save_illustration(
                source_path_raw="images/002.png",
                illustrations_dir_raw="work/illustrations",
                output_name="002_illust1",
                bbox=[100, 100, 900, 900],
                cropped_data_url=data_url,
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["name"], "002_illust1.png")
        self.assertEqual(res["method"], "canvas")
        self.assertEqual((self.illust_dir / "002_illust1.png").read_bytes(), fake_png)

        # Path traversal & unsafe output names must be rejected
        with self.assertRaises(ValueError):
            gui_app.crop_and_save_illustration(
                source_path_raw="../../etc/passwd",
                illustrations_dir_raw="work/illustrations",
                output_name="bad.png",
                cropped_data_url=data_url,
            )
        with self.assertRaises(ValueError):
            gui_app.crop_and_save_illustration(
                source_path_raw="images/002.png",
                illustrations_dir_raw="work/illustrations",
                output_name="../escape.png",
                cropped_data_url=data_url,
            )

    def test_crop_and_save_pillow_path(self):
        class _FakeCropped:
            mode = "RGB"

            def save(self, dest, format="PNG"):
                Path(dest).write_bytes(PNG_HEADER + b"PIL_OUT")

        class _FakeImage:
            size = (1000, 1500)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def crop(self, box):
                self.box = box
                return _FakeCropped()

        fake_pil = mock.MagicMock()
        fake_pil.open.return_value = _FakeImage()

        with mock.patch.object(gui_app, "HAS_PIL", True), mock.patch.object(
            gui_app, "PILImage", fake_pil
        ):
            res = gui_app.crop_and_save_illustration(
                source_path_raw="images/002.png",
                illustrations_dir_raw="work/illustrations",
                output_name="002_pil.png",
                bbox=[100, 200, 500, 800],
            )
        self.assertEqual(res["method"], "pillow")
        self.assertEqual(res["width"], 400)
        self.assertEqual(res["height"], 900)
        self.assertEqual((self.illust_dir / "002_pil.png").read_bytes(), PNG_HEADER + b"PIL_OUT")

    def test_delete_cropped_illustration_safety(self):
        with self.assertRaises(ValueError):
            gui_app.delete_cropped_illustration("work/illustrations", "../images/001.png")
        res = gui_app.delete_cropped_illustration("work/illustrations", "014_illust1.png")
        self.assertTrue(res["ok"])
        self.assertFalse((self.illust_dir / "014_illust1.png").exists())

    def test_edit_txt_illustrations_insert_replace_remove(self):
        # 1. Insert at top
        res = gui_app.edit_txt_illustrations("work/book.txt", action="insert", page="002.png", position="top")
        self.assertEqual(res["line_no"], 1)
        lines = self.txt_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "【插画：002.png】")

        # 2. Insert after query
        res2 = gui_app.edit_txt_illustrations(
            "work/book.txt", action="insert", page="003.png", position="after_query", query="第一段正文"
        )
        lines = self.txt_path.read_text(encoding="utf-8").splitlines()
        self.assertIn("【插画：003.png】", lines)
        q_idx = next(i for i, ln in enumerate(lines) if "第一段正文" in ln)
        self.assertEqual(lines[q_idx + 2], "【插画：003.png】")
        self.assertEqual(res2["line_no"], q_idx + 3)

        # 3. Replace existing tag
        gui_app.edit_txt_illustrations(
            "work/book.txt", action="replace", page="002_illust1.png", line_no=1
        )
        lines = self.txt_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "【插画：002_illust1.png】")

        # 4. Remove tag
        gui_app.edit_txt_illustrations("work/book.txt", action="remove", line_no=1)
        lines = self.txt_path.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("【插画：002_illust1.png】", lines)

        # 5. Reject removing non-illustration line
        non_tag_line = next(i + 1 for i, ln in enumerate(lines) if "第一段正文" in ln)
        with self.assertRaises(ValueError):
            gui_app.edit_txt_illustrations("work/book.txt", action="remove", line_no=non_tag_line)

    def test_html_contains_image_workbench_and_cropper(self):
        self.assertIn('data-tab="tab-images"', gui_app.HTML_PAGE)
        self.assertIn('id="wbCropCanvas"', gui_app.HTML_PAGE)
        self.assertIn("/api/images/crop", gui_app.HTML_PAGE)
        self.assertIn("/api/images/txt_action", gui_app.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
