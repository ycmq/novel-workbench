import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402
import txt_to_epub  # noqa: E402

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _make_noisy_png(path: Path, size: tuple[int, int] = (1600, 1200), mode: str = "RGB"):
    """Create a realistic photographic-like PNG (smooth gradients + organic grain) that PNG stores large and JPEG shrinks dramatically."""
    from PIL import ImageFilter
    import random

    w, h = size
    rng = random.Random(42 if mode == "RGB" else 99)
    # Generate coarse random color field and upscale smoothly, then add subtle grain
    cw, ch = max(16, w // 16), max(16, h // 16)
    coarse = bytes(rng.randrange(256) for _ in range(cw * ch * 3))
    base = Image.frombytes("RGB", (cw, ch), coarse).resize((w, h), Image.Resampling.BICUBIC)
    base = base.filter(ImageFilter.GaussianBlur(radius=2))
    if mode == "RGBA":
        rgba = base.convert("RGBA")
        alpha = Image.new("L", (w, h), 220)
        rgba.putalpha(alpha)
        rgba.save(path, format="PNG", compress_level=6)
    else:
        base.save(path, format="PNG", compress_level=6)


class TestEpubImageCompression(unittest.TestCase):
    def test_off_mode_and_unreadable_fallback_keep_original_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fake.png"
            raw = b"\x89PNG\r\n\x1a\nFAKE_PAYLOAD"
            p.write_bytes(raw)

            name, mime, payload, orig_sz, compressed, warn = txt_to_epub.compress_image_for_epub(
                p, mode="off"
            )
            self.assertEqual(name, "fake.png")
            self.assertEqual(mime, "image/png")
            self.assertEqual(payload, raw)
            self.assertEqual(orig_sz, len(raw))
            self.assertFalse(compressed)
            self.assertIsNone(warn)

            # Invalid PNG bytes in jpeg mode must not crash; gracefully keep original
            name2, mime2, payload2, _, compressed2, _ = txt_to_epub.compress_image_for_epub(
                p, mode="jpeg", quality=85, max_dim=1600
            )
            self.assertEqual(name2, "fake.png")
            self.assertEqual(mime2, "image/png")
            self.assertEqual(payload2, raw)
            self.assertFalse(compressed2)

    @unittest.skipUnless(HAS_PIL, "Pillow is required for real PNG compression tests")
    def test_jpeg_compression_shrinks_png_and_updates_epub_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "images"
            images_dir.mkdir()
            cover = images_dir / "001.png"
            illust = images_dir / "002_illust1.png"
            _make_noisy_png(cover, size=(1200, 1800), mode="RGB")
            _make_noisy_png(illust, size=(2000, 1400), mode="RGBA")

            raw_total = cover.stat().st_size + illust.stat().st_size

            raw_txt = (
                "【插画：001.png】\n\n"
                "## 第一章\n\n"
                "　　测试段落。\n\n"
                "【插画：002_illust1.png】\n"
            )
            chapters, _ = txt_to_epub.parse_txt_into_chapters(raw_txt, title="压缩测试", auto_toc=False)
            epub_path = tmp_path / "out.epub"
            stats = txt_to_epub.build_epub(
                epub_path,
                title="压缩测试",
                author="Tester",
                chapters=chapters,
                images_dir=images_dir,
                cover_path=cover,
                image_compress="jpeg",
                image_quality=85,
                image_max_dim=1200,
            )

            self.assertEqual(stats["total_images"], 2)
            self.assertEqual(stats["compressed_images"], 2)
            self.assertLess(stats["final_bytes"], raw_total * 0.5)

            with zipfile.ZipFile(epub_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("OEBPS/images/001.jpg", names)
                self.assertIn("OEBPS/images/002_illust1.jpg", names)
                self.assertNotIn("OEBPS/images/001.png", names)
                self.assertNotIn("OEBPS/images/002_illust1.png", names)

                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn('href="images/001.jpg" media-type="image/jpeg" properties="cover-image"', opf)
                self.assertIn('href="images/002_illust1.jpg" media-type="image/jpeg"', opf)

                cover_xhtml = zf.read("OEBPS/cover.xhtml").decode("utf-8")
                self.assertIn('src="images/001.jpg"', cover_xhtml)

                # Cover 001.png must NOT be duplicated in chapter body even though cover became 001.jpg
                chap_xhtml = zf.read("OEBPS/chap_001.xhtml").decode("utf-8")
                self.assertNotIn("001.jpg", chap_xhtml)
                self.assertNotIn("001.png", chap_xhtml)
                self.assertIn('src="images/002_illust1.jpg"', chap_xhtml)

                # Verify downscale respected max_dim=1200 and alpha was composited to RGB
                with Image.open(io.BytesIO(zf.read("OEBPS/images/002_illust1.jpg"))) as out_im:
                    self.assertEqual(out_im.format, "JPEG")
                    self.assertEqual(out_im.mode, "RGB")
                    self.assertLessEqual(max(out_im.size), 1200)

    @unittest.skipUnless(HAS_PIL, "Pillow is required for real PNG compression tests")
    def test_png_mode_optimizes_and_resizes_while_keeping_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wide.png"
            _make_noisy_png(p, size=(1800, 1200), mode="RGB")

            name, mime, payload, orig_sz, compressed, warn = txt_to_epub.compress_image_for_epub(
                p, mode="png", max_dim=900
            )
            self.assertEqual(name, "wide.png")
            self.assertEqual(mime, "image/png")
            self.assertTrue(compressed)
            self.assertIsNone(warn)
            self.assertLess(len(payload), orig_sz)
            with Image.open(io.BytesIO(payload)) as out_im:
                self.assertEqual(out_im.format, "PNG")
                self.assertLessEqual(max(out_im.size), 900)

    def test_gui_command_and_settings_wiring(self):
        cmd_epub, _ = gui_app.build_command_for_action(
            "txt_to_epub",
            {
                "input_txt": "work/book.txt",
                "image_compress": "jpeg",
                "image_quality": 82,
                "image_max_dim": 1400,
            },
        )
        self.assertIn("--image-compress", cmd_epub)
        self.assertEqual(cmd_epub[cmd_epub.index("--image-compress") + 1], "jpeg")
        self.assertIn("--image-quality", cmd_epub)
        self.assertEqual(cmd_epub[cmd_epub.index("--image-quality") + 1], "82")
        self.assertIn("--image-max-dim", cmd_epub)
        self.assertEqual(cmd_epub[cmd_epub.index("--image-max-dim") + 1], "1400")

        cmd_rec, _ = gui_app.build_command_for_action(
            "from_galtransl",
            {"image_compress": "png", "image_max_dim": 1600},
        )
        self.assertIn("--image-compress", cmd_rec)
        self.assertEqual(cmd_rec[cmd_rec.index("--image-compress") + 1], "png")
        self.assertIn("--image-max-dim", cmd_rec)

        for key in ("rec_img_compress", "ep_img_compress", "ep_img_quality", "ep_img_max_dim"):
            self.assertIn(key, gui_app.ALLOWED_SETTING_KEYS)
            self.assertIn(key, gui_app.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
