import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import ocr_extract
import text_to_galtransl
import txt_to_epub


class TestInlineIllustrations(unittest.TestCase):
    def test_is_pure_illustration_text(self):
        self.assertTrue(ocr_extract.is_pure_illustration_text("[ILLUSTRATION]"))
        self.assertTrue(ocr_extract.is_pure_illustration_text("  [ILLUSTRATION: 100, 50, 900, 950]  "))
        self.assertTrue(ocr_extract.is_pure_illustration_text("[ILLUSTRATION]\n[ILLUSTRATION: 0,0,500,1000]"))
        self.assertFalse(ocr_extract.is_pure_illustration_text(""))
        self.assertFalse(
            ocr_extract.is_pure_illustration_text(
                "[ILLUSTRATION: 180, 130, 960, 915]\n「ワァ――ッ化け物だ!!」"
            )
        )
        self.assertFalse(
            ocr_extract.is_pure_illustration_text("第3章 反撃\n[ILLUSTRATION: 160, 0, 500, 1000]")
        )

    def test_normalize_bbox_and_split_line(self):
        self.assertEqual(text_to_galtransl.normalize_bbox((180, 130, 960, 915)), [180, 130, 960, 915])
        self.assertEqual(text_to_galtransl.normalize_bbox((0.18, 0.13, 0.96, 0.915)), [180, 130, 960, 915])
        self.assertIsNone(text_to_galtransl.normalize_bbox((500, 100, 400, 900)))
        self.assertIsNone(text_to_galtransl.normalize_bbox((100, 100, 110, 900)))

        toks = text_to_galtransl.split_line_with_illustration_tags("【ILLUSTRATION：[100，200，800，900]】")
        self.assertEqual(toks, [{"type": "illustration", "bbox": [100, 200, 800, 900]}])

        mixed = text_to_galtransl.split_line_with_illustration_tags(
            "「台詞」[ILLUSTRATION: 100, 100, 500, 800]続き"
        )
        self.assertEqual(
            mixed,
            [
                {"type": "text", "text": "「台詞」"},
                {"type": "illustration", "bbox": [100, 100, 500, 800]},
                {"type": "text", "text": "続き"},
            ],
        )

    def test_merge_inline_illustrations_preserves_order_and_blocks_cross_merge(self):
        pages = [
            {
                "page": "page_0020.png",
                "text": "　空から光の槍が降ってくる。",
                "is_illustration": False,
            },
            {
                # Single-page mixed: illustration on right, dialogue on left
                "page": "page_0021.png",
                "text": "[ILLUSTRATION: 180, 130, 960, 915]\n「ワァ――ッ化け物だ!!」",
                "is_illustration": False,
            },
            {
                # Double-page mixed: text -> inline illustration -> text (must NOT merge across illustration)
                "page": "page_0151.png",
                "text": "　大地が揺れ\n[ILLUSTRATION: 190, 40, 490, 915]\n「ろ……ロウリア兵が消し飛んだ!!」",
                "is_illustration": False,
            },
            {
                # Chapter title page with art
                "page": "page_0160.png",
                "text": "第3章 反撃\n[ILLUSTRATION: 160, 0, 500, 1000]",
                "is_illustration": False,
            },
            {
                # Pure illustration page with bbox (e.g., blank right half + map left half)
                "page": "page_0161.png",
                "text": "[ILLUSTRATION: 160, 0, 500, 1000]",
                "is_illustration": True,
            },
        ]

        paras, illusts, _ = text_to_galtransl.merge_pages_into_paragraphs(pages)
        self.assertEqual(
            [p["text"] for p in paras],
            [
                "空から光の槍が降ってくる。",
                "「ワァ――ッ化け物だ!!」",
                "大地が揺れ",
                "「ろ……ロウリア兵が消し飛んだ!!」",
                "第3章 反撃",
            ],
        )
        self.assertEqual(
            illusts,
            [
                {"after_para_index": 0, "page": "page_0021.png", "bbox": [180, 130, 960, 915]},
                {"after_para_index": 2, "page": "page_0151.png", "bbox": [190, 40, 490, 915]},
                {"after_para_index": 4, "page": "page_0160.png", "bbox": [160, 0, 500, 1000]},
                {"after_para_index": 4, "page": "page_0161.png", "bbox": [160, 0, 500, 1000]},
            ],
        )

    def test_compute_crop_pixel_box(self):
        # Standard mapping
        self.assertEqual(
            text_to_galtransl.compute_crop_pixel_box(1000, 2000, [100, 200, 500, 800]),
            (100, 400, 500, 1600),
        )
        # With OCR crop margins (10% top/bottom removed before VLM saw the image)
        self.assertEqual(
            text_to_galtransl.compute_crop_pixel_box(
                1000, 1000, [0, 0, 500, 1000], crop_margins=(0.1, 0.1, 0.0, 0.0)
            ),
            (0, 100, 500, 900),
        )
        # Near full-page box (>= 96% area) should return None (keep original)
        self.assertIsNone(
            text_to_galtransl.compute_crop_pixel_box(1000, 1000, [0, 0, 990, 990])
        )
        # Tiny box (< 32px) should return None
        self.assertIsNone(
            text_to_galtransl.compute_crop_pixel_box(100, 100, [0, 0, 200, 200])
        )

    def test_materialize_cropped_illustrations_fallback_without_pil(self):
        illusts = [{"after_para_index": 0, "page": "page_0021.png", "bbox": [180, 130, 960, 915]}]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(text_to_galtransl, "HAS_PIL", False):
                out, count = text_to_galtransl.materialize_cropped_illustrations(
                    illusts, images_dir=tmp_path, output_dir=tmp_path / "illustrations"
                )
        self.assertEqual(count, 0)
        self.assertEqual(out[0]["page"], "page_0021.png")

    def test_materialize_cropped_illustrations_with_mock_pil(self):
        illusts = [
            {"after_para_index": 0, "page": "page_0021.png", "bbox": [180, 130, 960, 915]},
            {"after_para_index": 1, "page": "page_0022.png"},
        ]

        class _FakeCropped:
            def __init__(self, box):
                self.box = box

            def save(self, dest, format="PNG"):
                Path(dest).write_bytes(b"\x89PNG\r\n\x1a\nFAKE")

        class _FakeImage:
            size = (1000, 1500)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def crop(self, box):
                return _FakeCropped(box)

        fake_pil_image = mock.MagicMock()
        fake_pil_image.open.return_value = _FakeImage()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "imgs"
            images_dir.mkdir()
            (images_dir / "page_0021.png").write_bytes(b"orig")
            out_dir = tmp_path / "work" / "illustrations"

            with mock.patch.object(text_to_galtransl, "HAS_PIL", True), mock.patch.object(
                text_to_galtransl, "Image", fake_pil_image, create=True
            ):
                out, count = text_to_galtransl.materialize_cropped_illustrations(
                    illusts, images_dir=images_dir, output_dir=out_dir
                )

            self.assertEqual(count, 1)
            self.assertEqual(out[0]["page"], "page_0021_illust1.png")
            self.assertEqual(out[0]["source_page"], "page_0021.png")
            self.assertTrue((out_dir / "page_0021_illust1.png").is_file())
            self.assertEqual(out[1]["page"], "page_0022.png")

    def test_txt_to_epub_resolves_cropped_and_original_illustrations(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "screenshots"
            illust_dir = tmp_path / "work" / "illustrations"
            images_dir.mkdir(parents=True)
            illust_dir.mkdir(parents=True)

            (images_dir / "page_0001.png").write_bytes(b"\x89PNG\r\n\x1a\nCOVER")
            (images_dir / "page_0010.png").write_bytes(b"\x89PNG\r\n\x1a\nFULL")
            (illust_dir / "page_0021_illust1.png").write_bytes(b"\x89PNG\r\n\x1a\nCROP")

            # Path traversal must be rejected
            self.assertIsNone(
                txt_to_epub.resolve_illustration_path("../page_0001.png", illust_dir, images_dir)
            )
            self.assertEqual(
                txt_to_epub.resolve_illustration_path("page_0021_illust1.png", illust_dir, images_dir),
                illust_dir / "page_0021_illust1.png",
            )
            self.assertEqual(
                txt_to_epub.resolve_illustration_path("page_0010.png", illust_dir, images_dir),
                images_dir / "page_0010.png",
            )

            raw_txt = (
                "## 第一章\n\n"
                "　　第一段正文。\n\n"
                "【插画：page_0021_illust1.png】\n\n"
                "「哇——怪物啊!!」\n\n"
                "【插画：page_0010.png】\n"
            )
            chapters, _ = txt_to_epub.parse_txt_into_chapters(raw_txt, title="测试小说", auto_toc=False)
            epub_path = tmp_path / "work" / "test.epub"
            txt_to_epub.build_epub(
                epub_path,
                title="测试小说",
                author="Tester",
                chapters=chapters,
                images_dir=images_dir,
                cover_path=images_dir / "page_0001.png",
                illustrations_dir=illust_dir,
            )

            with zipfile.ZipFile(epub_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("OEBPS/images/page_0001.png", names)
                self.assertIn("OEBPS/images/page_0021_illust1.png", names)
                self.assertIn("OEBPS/images/page_0010.png", names)
                chap_xml = zf.read("OEBPS/chap_001.xhtml").decode("utf-8")
                self.assertIn('src="images/page_0021_illust1.png"', chap_xml)
                self.assertIn('src="images/page_0010.png"', chap_xml)


if __name__ == "__main__":
    unittest.main()
