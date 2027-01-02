#!/usr/bin/env python3
"""Unit tests for the standalone Python Manga localization pipeline and GUI integration."""

from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gemini_batch_translate  # noqa: E402
import gui_app  # noqa: E402
import manga_core  # noqa: E402
import manga_export  # noqa: E402
import manga_pipeline  # noqa: E402

try:
    from PIL import Image as PILImage

    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


def _make_minimal_png(width: int = 800, height: int = 1200) -> bytes:
    """Create a valid minimal 1-color PNG byte stream using pure stdlib (no Pillow required)."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        body = ctype + data
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    # Build tiny compressed scanlines (white rows) — for small synthetic sizes or minimal 4x4 if huge
    row = b"\x00" + b"\xff\xff\xff" * width
    # Compress row * height (zlib compresses uniform bytes to ~300 bytes even for 800x1200)
    idat = _chunk(b"IDAT", zlib.compress(row * height, level=1))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


class MangaCoreTests(unittest.TestCase):
    def test_probe_manga_capabilities_structure(self):
        caps = manga_core.probe_manga_capabilities()
        for key in (
            "standalone",
            "models_dir",
            "packages",
            "cuda_available",
            "models",
            "detectors",
            "ocr_engines",
            "inpaint_backends",
            "recommended_detector",
            "recommended_inpaint",
            "fonts",
        ):
            self.assertIn(key, caps)
        self.assertTrue(caps["standalone"])
        self.assertNotIn("ComfyUI-MangaOCR", caps["models_dir"])
        self.assertIn("PIL", caps["packages"])
        self.assertIn("rtdetr", caps["detectors"])
        self.assertIn("lama", caps["inpaint_backends"])
        self.assertIsInstance(caps["fonts"], list)
        self.assertTrue(Path(caps["models_dir"]).name)

    def test_sort_bubbles_reading_order_rtl_and_ltr(self):
        bubbles = [
            {"id": 1, "box": [50, 100, 150, 200]},   # top-left
            {"id": 2, "box": [500, 110, 600, 210]},  # top-right
            {"id": 3, "box": [500, 600, 600, 700]},  # bottom-right
            {"id": 4, "box": [50, 610, 150, 710]},   # bottom-left
        ]
        rtl = manga_core.sort_bubbles_reading_order(bubbles, "rtl")
        self.assertEqual([b["box"][0] for b in rtl], [500, 50, 500, 50])

        ltr = manga_core.sort_bubbles_reading_order(bubbles, "ltr")
        self.assertEqual([b["box"][0] for b in ltr], [50, 500, 50, 500])

    def test_standalone_helpers_have_zero_comfy_dependency(self):
        self.assertFalse(hasattr(manga_core, "load_comfy_manga_module"))
        self.assertFalse(hasattr(manga_core, "find_comfy_manga_ocr_dir"))
        self.assertEqual(manga_core.parse_include_classes("bubble, text_free"), {"bubble", "text_free"})
        self.assertTrue(manga_core.is_thin_margin_text(0, 0, 15, 400, 1000, 1500, "text_free"))
        self.assertFalse(manga_core.is_thin_margin_text(0, 0, 15, 400, 1000, 1500, "bubble"))

    @unittest.skipUnless(HAS_PIL, "Requires Pillow")
    def test_pil_bubble_fill_and_typeset_end_to_end(self):
        im = PILImage.new("RGB", (400, 600), (245, 245, 245))
        # Draw a dark dot inside bubble to simulate text
        for x in range(120, 160):
            for y in range(120, 140):
                im.putpixel((x, y), (20, 20, 20))
        bubbles = [
            {
                "id": 1,
                "box": [80, 80, 240, 260],
                "class_name": "bubble",
                "text": "テスト",
                "translated_text": "测试气泡台词！",
                "orientation": "auto",
            }
        ]
        mask = manga_core.generate_box_mask_pil(im.size[0], im.size[1], [b["box"] for b in bubbles], dilate=4)
        self.assertEqual(mask.size, (400, 600))
        # Verify clip_mask_to_boxes_pil strips all mask pixels outside detected bboxes
        full_white = PILImage.new("L", (400, 600), 255)
        clipped = manga_core.clip_mask_to_boxes_pil(full_white, [b["box"] for b in bubbles])
        self.assertEqual(clipped.getpixel((10, 10)), 0)     # outside bbox -> strictly 0
        self.assertEqual(clipped.getpixel((390, 590)), 0)   # outside bbox -> strictly 0
        self.assertEqual(clipped.getpixel((140, 150)), 255) # inside bbox -> preserved
        empty_clipped = manga_core.clip_mask_to_boxes_pil(full_white, [])
        self.assertIsNone(empty_clipped.getbbox())          # 0 bboxes -> all-black mask
        cleaned, used = manga_core.inpaint_image(im, mask, bubbles, backend="bubble_fill")
        self.assertEqual(used, "bubble_fill")
        self.assertEqual(cleaned.size, (400, 600))
        # Center of bubble should now be bright near background
        px = cleaned.getpixel((140, 130))
        self.assertGreater(sum(px), 600)

        typeset = manga_core.typeset_page_pil(
            cleaned,
            bubbles,
            orientation="auto",
            auto_contrast=True,
            preserve_text_color=True,
        )
        self.assertEqual(typeset.size, (400, 600))


class MangaPipelineTests(unittest.TestCase):
    def test_galtransl_export_import_respects_locked_bubbles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt_in = root / "gt_in"
            gt_out = root / "gt_out"
            store = {
                "version": 1,
                "pages": {
                    "001.png": {
                        "page": "001.png",
                        "width": 800,
                        "height": 1200,
                        "bubbles": [
                            {"id": 1, "box": [10, 10, 100, 100], "text": "おはよう", "translated_text": "", "locked": False},
                            {"id": 2, "box": [200, 10, 300, 100], "text": "さようなら", "translated_text": "人工精修译文", "locked": True},
                        ],
                    }
                },
            }
            exp = manga_pipeline.export_bubbles_to_galtransl(store, gt_in)
            self.assertEqual(exp["files"], 1)
            self.assertEqual(exp["bubbles"], 2)

            in_file = gt_in / "manga_001.json"
            self.assertTrue(in_file.is_file())
            items = json.loads(in_file.read_text(encoding="utf-8"))
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["manga_meta"]["page"], "001.png")
            self.assertEqual(items[0]["manga_meta"]["bubble_id"], 1)

            # Simulate translated output in gt_out
            gt_out.mkdir(parents=True, exist_ok=True)
            out_items = [
                {**items[0], "message": "早上好"},
                {**items[1], "message": "机器译文不应覆盖锁定气泡"},
            ]
            (gt_out / "manga_001.json").write_text(json.dumps(out_items, ensure_ascii=False), encoding="utf-8")

            imp = manga_pipeline.import_translations_from_galtransl(store, gt_out)
            self.assertEqual(imp["updated_bubbles"], 1)
            self.assertEqual(imp["skipped_locked"], 1)
            b1, b2 = store["pages"]["001.png"]["bubbles"]
            self.assertEqual(b1["translated_text"], "早上好")
            self.assertEqual(b2["translated_text"], "人工精修译文")

    def test_save_page_mask_data_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            png_bytes = _make_minimal_png(32, 32)
            data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
            target = work_dir / "manga_masks" / "page_01_mask.png"
            out_path = manga_pipeline.save_page_mask_data_url(target, data_url, expected_size=(32, 32))
            self.assertTrue(out_path.is_file())
            self.assertEqual(out_path.name, "page_01_mask.png")
            self.assertTrue(out_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    @unittest.skipUnless(HAS_PIL, "Requires Pillow")
    def test_save_page_mask_data_url_preserves_black_background_on_opaque_rgba(self):
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            # Simulate HTML5 canvas.toDataURL('image/png'): opaque black RGBA with a small white stroke
            im = PILImage.new("RGBA", (64, 64), (0, 0, 0, 255))
            for x in range(10, 20):
                for y in range(10, 20):
                    im.putpixel((x, y), (255, 255, 255, 255))
            buf = _io.BytesIO()
            im.save(buf, format="PNG")
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            out_path = manga_pipeline.save_page_mask_data_url(
                work_dir / "manga_masks" / "038_mask.png", data_url, expected_size=(64, 64)
            )
            with PILImage.open(out_path) as saved:
                self.assertEqual(saved.mode, "L")
                self.assertEqual(saved.getpixel((0, 0)), 0)      # background MUST stay black (0)
                self.assertEqual(saved.getpixel((15, 15)), 255)  # painted stroke MUST stay white (255)
                self.assertEqual(saved.getpixel((60, 60)), 0)    # unmasked corner MUST stay black (0)

            # Also verify transparent RGBA canvas with white stroke
            im_tr = PILImage.new("RGBA", (64, 64), (0, 0, 0, 0))
            for x in range(25, 35):
                for y in range(25, 35):
                    im_tr.putpixel((x, y), (255, 255, 255, 255))
            buf2 = _io.BytesIO()
            im_tr.save(buf2, format="PNG")
            data_url2 = "data:image/png;base64," + base64.b64encode(buf2.getvalue()).decode("ascii")
            out_path2 = manga_pipeline.save_page_mask_data_url(
                work_dir / "manga_masks" / "039_mask.png", data_url2, expected_size=(64, 64)
            )
            with PILImage.open(out_path2) as saved2:
                self.assertEqual(saved2.getpixel((0, 0)), 0)
                self.assertEqual(saved2.getpixel((30, 30)), 255)

    def test_quick_translate_page_respects_lock_and_targets_bubble(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            store = {
                "version": 1,
                "pages": {
                    "001.png": {
                        "page": "001.png",
                        "bubbles": [
                            {"id": 1, "box": [10, 10, 100, 100], "text": "こんにちは", "translated_text": "", "locked": False},
                            {"id": 2, "box": [200, 10, 300, 100], "text": "ありがとう", "translated_text": "锁定文本", "locked": True},
                        ],
                    }
                },
            }
            cp_path = manga_pipeline.checkpoint_path_for(work_dir)
            manga_pipeline.save_manga_checkpoint(cp_path, store)

            fake_resp = json.dumps({
                "choices": [
                    {"message": {"content": json.dumps([{"id": 1, "trans": "你好！"}], ensure_ascii=False)}}
                ]
            }).encode("utf-8")

            class _FakeHTTPResp:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return fake_resp

            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp()):
                res = manga_pipeline.quick_translate_page(
                    work_dir=work_dir,
                    page_name="001.png",
                    provider="local",
                    local_api_base="http://127.0.0.1:8080/v1",
                    local_model="test-llm",
                )
            self.assertEqual(res["updated"], 1)
            reloaded = manga_pipeline.load_manga_checkpoint(cp_path)
            self.assertEqual(reloaded["pages"]["001.png"]["bubbles"][0]["translated_text"], "你好！")
            self.assertEqual(reloaded["pages"]["001.png"]["bubbles"][1]["translated_text"], "锁定文本")

    @unittest.skipUnless(HAS_PIL, "Requires Pillow")
    def test_single_page_inpaint_and_typeset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            work_dir = root / "work"
            img_dir.mkdir()
            PILImage.new("RGB", (300, 400), (250, 250, 250)).save(img_dir / "001.png")
            manga_pipeline.save_manga_checkpoint(
                manga_pipeline.checkpoint_path_for(work_dir),
                {
                    "version": 1,
                    "pages": {
                        "001.png": {
                            "page": "001.png",
                            "width": 300,
                            "height": 400,
                            "bubbles": [
                                {
                                    "id": 1,
                                    "box": [40, 40, 200, 180],
                                    "text": "こんにちは",
                                    "translated_text": "你好世界",
                                }
                            ],
                        }
                    },
                },
            )
            inp = manga_pipeline.inpaint_single_page(img_dir, work_dir, "001.png", backend="bubble_fill")
            self.assertTrue(Path(inp["clean_path"]).is_file())
            ts = manga_pipeline.typeset_single_page(img_dir, work_dir, "001.png")
            self.assertTrue(Path(ts["typeset_path"]).is_file())
            self.assertEqual(ts["bubble_count"], 1)

    def test_detect_page_ctd_does_not_double_batch_4d_letterbox_tensor(self):
        class _FakeArray:
            def __init__(self, ndim):
                self.ndim = ndim
                self.shape = (1, 3, 1024, 1024) if ndim == 4 else (3, 1024, 1024)

            def __getitem__(self, item):
                raise AssertionError("4D _letterbox_rgb output must not be indexed with [None, ...]")

        class _FakeInput:
            name = "images"

        captured = {}

        class _FakeSession:
            def get_inputs(self):
                return [_FakeInput()]

            def run(self, _out, feed):
                captured.update(feed)
                return []

        class _FakeCtdMod:
            @staticmethod
            def get_ctd_session(**_kw):
                return _FakeSession()

            @staticmethod
            def _letterbox_rgb(_page, input_size=1024):
                return _FakeArray(4), 1.0, 64, 64

            @staticmethod
            def _postprocess_ctd_outputs(**_kw):
                return [[10, 10, 40, 40]], [[0.0] * 64 for _ in range(64)]

        class _FakeImg:
            size = (64, 64)

            def convert(self, _m):
                return self

        class _FakeNp:
            uint8 = "uint8"

            @staticmethod
            def clip(x, _a, _b):
                return x

        class _FakeMaskArr(list):
            def astype(self, _t):
                return self

        # Only run when PIL & numpy can be mocked cleanly
        fake_np = mock.MagicMock()
        fake_np.clip.return_value = mock.MagicMock(
            __mul__=lambda self, other: mock.MagicMock(astype=lambda _t: "u8")
        )
        fake_pil_mod = mock.MagicMock()
        fake_pil_mod.Image.fromarray.return_value = "FAKE_MASK_PIL"
        with mock.patch.object(manga_core, "get_ctd_session", return_value=_FakeSession()), \
             mock.patch.object(manga_core, "letterbox_rgb", return_value=(_FakeArray(4), 1.0, 64, 64)), \
             mock.patch.object(manga_core, "postprocess_ctd_outputs", return_value=([[10, 10, 40, 40]], [[0.0] * 64 for _ in range(64)])), \
             mock.patch.dict(sys.modules, {"numpy": fake_np, "PIL": fake_pil_mod, "PIL.Image": fake_pil_mod.Image}):
            dets, mask = manga_pipeline.detect_page_ctd(_FakeImg())
        self.assertEqual(captured["images"].ndim, 4)
        self.assertEqual(len(dets), 1)
        self.assertEqual(mask, "FAKE_MASK_PIL")

    def test_parse_vlm_ocr_batch_output_handles_all_formats(self):
        self.assertEqual(
            manga_pipeline._parse_vlm_ocr_batch_output('["某日都内――", "こんにちは"]', 2),
            ["某日都内――", "こんにちは"],
        )
        self.assertEqual(
            manga_pipeline._parse_vlm_ocr_batch_output('<think>hmm</think>{"bubbles": ["某日都内――"]}', 1),
            ["某日都内――"],
        )
        self.assertEqual(
            manga_pipeline._parse_vlm_ocr_batch_output("1. 某日都内――\n2. ありがとう", 2),
            ["某日都内――", "ありがとう"],
        )
        self.assertEqual(
            manga_pipeline._parse_vlm_ocr_batch_output("某日都内――", 1),
            ["某日都内――"],
        )


class MangaTranslationModeTests(unittest.TestCase):
    def test_normalize_content_mode_and_instruction(self):
        self.assertEqual(gemini_batch_translate.normalize_content_mode("manga"), "manga")
        self.assertEqual(gemini_batch_translate.normalize_content_mode("comic"), "manga")
        zh_inst = gemini_batch_translate.get_translation_system_instruction("zh-CN", "ja", content_mode="manga")
        self.assertIn("漫画气泡", zh_inst)
        en_inst = gemini_batch_translate.get_translation_system_instruction("en", "ja", content_mode="manga")
        self.assertIn("speech bubbles", en_inst)

    def test_auto_content_mode_detects_manga_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt_in = root / "in"
            gt_out = root / "out"
            gt_in.mkdir()
            gt_out.mkdir()
            (gt_in / "manga_001.json").write_text(
                json.dumps(
                    [{"message": "なんだと！？", "manga_meta": {"page": "001.png", "bubble_id": 1}}],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            reqs, meta = gemini_batch_translate.build_batch_requests(
                gt_input_dir=gt_in,
                gt_output_dir=gt_out,
                glossary="",
                model="gemini-4-helium",
                thinking_level="low",
                chunk_size=20,
                context_num=2,
                limit_files=0,
                force=True,
                content_mode="auto",
            )
            self.assertEqual(meta["content_mode"], "manga")
            self.assertEqual(len(reqs), 1)


class MangaExportTests(unittest.TestCase):
    def test_cbz_and_fixed_layout_epub_and_folder_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages_dir = root / "pages"
            pages_dir.mkdir()
            png_bytes = _make_minimal_png(64, 96)
            (pages_dir / "001.png").write_bytes(png_bytes)
            (pages_dir / "002.png").write_bytes(png_bytes)

            # 1. CBZ + ComicInfo.xml
            cbz_path = root / "out" / "vol1.cbz"
            res_cbz = manga_export.export_manga_cbz(
                pages_dir,
                cbz_path,
                title="测试漫画",
                author="AuthorA",
                series="TestSeries",
                lang="zh-CN",
                direction="rtl",
            )
            self.assertEqual(res_cbz["pages"], 2)
            self.assertTrue(cbz_path.is_file())
            with zipfile.ZipFile(cbz_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("ComicInfo.xml", names)
                self.assertIn("0001.png", names)
                self.assertIn("0002.png", names)
                ci_root = ET.fromstring(zf.read("ComicInfo.xml"))
                self.assertEqual(ci_root.findtext("Manga"), "YesAndRightToLeft")
                self.assertEqual(ci_root.findtext("PageCount"), "2")
                first_page = ci_root.find("Pages/Page")
                self.assertEqual(first_page.attrib.get("ImageWidth"), "64")
                self.assertEqual(first_page.attrib.get("ImageHeight"), "96")

            # 2. Fixed-Layout EPUB 3 (RTL)
            epub_path = root / "out" / "vol1_manga.epub"
            res_epub = manga_export.export_manga_fixed_epub(
                pages_dir,
                epub_path,
                title="测试漫画",
                author="AuthorA",
                lang="zh-CN",
                direction="rtl",
            )
            self.assertEqual(res_epub["layout"], "pre-paginated")
            self.assertEqual(res_epub["direction"], "rtl")
            with zipfile.ZipFile(epub_path, "r") as zf:
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "mimetype")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn("pre-paginated", opf)
                self.assertIn('page-progression-direction="rtl"', opf)
                ET.fromstring(opf.encode("utf-8"))
                p1 = zf.read("OEBPS/Text/page_0001.xhtml").decode("utf-8")
                self.assertIn("width=64, height=96", p1)
                ET.fromstring(p1.encode("utf-8"))
                ET.fromstring(zf.read("OEBPS/nav.xhtml"))
                ET.fromstring(zf.read("OEBPS/toc.ncx"))

            # 3. Folder export
            folder_out = root / "out" / "imgs"
            res_folder = manga_export.export_manga_folder(pages_dir, folder_out)
            self.assertEqual(res_folder["pages"], 2)
            self.assertTrue((folder_out / "0001.png").is_file())
            self.assertTrue((folder_out / "0002.png").is_file())


class MangaGuiIntegrationTests(unittest.TestCase):
    def test_build_command_for_manga_actions(self):
        cmd_det, _ = gui_app.build_command_for_action(
            "manga_detect_ocr",
            {"input_dir": "../output", "work_dir": "work", "detector": "hybrid", "ocr_engine": "vlm_batch"},
        )
        self.assertIn("detect-ocr", cmd_det)
        self.assertIn("--detector", cmd_det)
        self.assertIn("hybrid", cmd_det)

        cmd_exp, _ = gui_app.build_command_for_action(
            "manga_export",
            {"work_dir": "work", "format": "epub", "direction": "rtl", "title": "MyManga"},
        )
        self.assertIn("manga_export.py", " ".join(cmd_exp))
        self.assertIn("epub", cmd_exp)

        cmd_tr, _ = gui_app.build_command_for_action(
            "gemini_batch",
            {"mode": "run", "content_mode": "manga", "provider": "local"},
        )
        self.assertIn("--content-mode", cmd_tr)
        self.assertIn("manga", cmd_tr)

    def test_html_contains_manga_mode_and_bubble_studio_markers(self):
        html_src = gui_app.HTML_PAGE
        for marker in (
            'id="btnModeManga"',
            'id="tab-manga-detect"',
            'id="tab-manga-export"',
            'id="wbModeMangaBtn"',
            'id="wbMangaWorkspace"',
            'id="mbStageCanvas"',
            'id="mbToolBrush"',
            'id="mbToolEraser"',
            'id="mbLayerSplit"',
            "/api/manga/capabilities",
            "/api/manga/pages",
            "/api/manga/update_page",
            "/api/manga/inpaint_page",
            "/api/manga/render_page",
            "/api/manga/quick_ocr",
            "/api/manga/quick_translate",
        ):
            self.assertIn(marker, html_src)

    def test_update_and_list_manga_workbench_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            work_dir = root / "work"
            img_dir.mkdir()
            work_dir.mkdir()
            (img_dir / "001.png").write_bytes(_make_minimal_png(64, 96))

            with mock.patch.object(gui_app, "ROOT_DIR", root), mock.patch.object(gui_app, "PIPELINE_DIR", root):
                png_b64 = base64.b64encode(_make_minimal_png(64, 96)).decode("ascii")
                upd = gui_app.update_manga_page_data({
                    "work_dir": str(work_dir),
                    "page": "001.png",
                    "width": 64,
                    "height": 96,
                    "bubbles": [
                        {"id": 1, "box": [5, 5, 50, 50], "text": "あ", "translated_text": "啊", "locked": True}
                    ],
                    "mask_data_url": f"data:image/png;base64,{png_b64}",
                })
                self.assertTrue(upd["ok"])
                self.assertEqual(len(upd["bubbles"]), 1)
                self.assertTrue(upd["mask_path"].endswith("001_mask.png"))

                listed = gui_app.list_manga_workbench_pages(str(img_dir), str(work_dir))
                self.assertEqual(listed["total_pages"], 1)
                self.assertEqual(listed["total_bubbles"], 1)
                self.assertEqual(listed["translated_bubbles"], 1)
                self.assertTrue(listed["pages"][0]["mask_path"].endswith("001_mask.png"))

                # Verify auto-import from gt_output fills empty unlocked bubble without overwriting locked one
                gt_out = root / "translation" / "output"
                gt_out.mkdir(parents=True, exist_ok=True)
                gui_app.update_manga_page_data({
                    "work_dir": str(work_dir),
                    "page": "001.png",
                    "bubbles": [
                        {"id": 1, "box": [5, 5, 50, 50], "text": "あ", "translated_text": "锁定保留", "locked": True},
                        {"id": 2, "box": [10, 55, 50, 90], "text": "い", "translated_text": "", "locked": False},
                    ],
                })
                (gt_out / "manga_001.json").write_text(
                    json.dumps([
                        {"message": "不应覆盖", "manga_meta": {"page": "001.png", "bubble_id": 1}},
                        {"message": "自动导入译文", "manga_meta": {"page": "001.png", "bubble_id": 2}},
                    ], ensure_ascii=False),
                    encoding="utf-8",
                )
                listed2 = gui_app.list_manga_workbench_pages(str(img_dir), str(work_dir), str(gt_out))
                self.assertEqual(listed2["auto_imported"], 1)
                bs = listed2["pages"][0]["bubbles"]
                self.assertEqual(bs[0]["translated_text"], "锁定保留")
                self.assertEqual(bs[1]["translated_text"], "自动导入译文")

    def test_deleting_bubble_clips_auto_mask_but_preserves_manual_mask(self):
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow required for mask pixel assertions")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            work_dir = root / "work"
            mask_dir = work_dir / "manga_masks"
            img_dir.mkdir()
            mask_dir.mkdir(parents=True)

            Image.new("RGB", (100, 100), (240, 240, 240)).save(img_dir / "001.png")
            mask_path = mask_dir / "001_mask.png"
            mask = Image.new("L", (100, 100), 0)
            draw = ImageDraw.Draw(mask)
            draw.rectangle([10, 10, 40, 40], fill=255)  # box 1
            draw.rectangle([60, 60, 90, 90], fill=255)  # box 2 (will be deleted)
            mask.save(mask_path)

            with mock.patch.object(gui_app, "ROOT_DIR", root), mock.patch.object(gui_app, "PIPELINE_DIR", root):
                # 1. Deleting box 2 (auto mask, mask_manual=False) clears box 2 mask pixels on save
                upd = gui_app.update_manga_page_data({
                    "work_dir": str(work_dir),
                    "page": "001.png",
                    "width": 100,
                    "height": 100,
                    "bubbles": [{"id": 1, "box": [10, 10, 40, 40], "text": "a", "translated_text": "A"}],
                    "mask_manual": False,
                })
                self.assertTrue(upd["ok"])
                with Image.open(mask_path) as m_after:
                    self.assertEqual(m_after.getpixel((25, 25)), 255)
                    self.assertEqual(m_after.getpixel((75, 75)), 0)

                # 2. Deleting all boxes leaves an empty mask and inpaint_single_page is noop
                gui_app.update_manga_page_data({
                    "work_dir": str(work_dir),
                    "page": "001.png",
                    "bubbles": [],
                    "mask_manual": False,
                })
                res = manga_pipeline.inpaint_single_page(img_dir, work_dir, "001.png", backend="bubble_fill")
                self.assertEqual(res["backend"], "noop")
                with Image.open(mask_path) as m_empty:
                    self.assertIsNone(m_empty.getbbox())

                # 3. Manual mask (mask_manual=True) preserves strokes outside boxes
                manual_mask = Image.new("L", (100, 100), 0)
                ImageDraw.Draw(manual_mask).rectangle([60, 60, 90, 90], fill=255)
                manual_mask.save(mask_path)
                gui_app.update_manga_page_data({
                    "work_dir": str(work_dir),
                    "page": "001.png",
                    "bubbles": [],
                    "mask_manual": True,
                })
                with Image.open(mask_path) as m_manual:
                    self.assertEqual(m_manual.getpixel((75, 75)), 255)


if __name__ == "__main__":
    unittest.main()
