#!/usr/bin/env python3
"""
Standalone Manga Packaging & Export Utilities.

Exports translated/typeset manga pages into:
  1. CBZ archive with ComicInfo.xml (Komga / Kavita / Mihon / Tachiyomi compatible)
  2. Fixed-Layout EPUB 3 (rendition:layout="pre-paginated", RTL/LTR page-progression-direction)
  3. Clean numbered image folder (optionally JPEG-compressed / resized)

Pure-Python stdlib core with optional Pillow acceleration for image compression
and resizing; works out-of-the-box even without Pillow installed.
"""

from __future__ import annotations

import argparse
import html
import io
import os
import re
import struct
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .manga_core import IMAGE_EXTS, natural_key
except ImportError:
    from manga_core import IMAGE_EXTS, natural_key


_MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def list_export_images(pages_dir: Path) -> list[Path]:
    if not pages_dir.is_dir():
        return []
    return sorted(
        [p for p in pages_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_key(p.name),
    )


def _probe_dimensions_stdlib(data: bytes) -> tuple[int, int] | None:
    """Parse image width & height from PNG, JPEG, GIF, or WebP headers without Pillow."""
    n = len(data)
    if n >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    if n >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        if w > 0 and h > 0:
            return int(w), int(h)
    if n >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return w, h
        if chunk == b"VP8 " and n >= 30:
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return int(w), int(h)
        if chunk == b"VP8L" and n >= 25:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return int(w), int(h)
    if n >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 3 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                break
            i += seg_len
    return None


def prepare_page_bytes(
    src_path: Path,
    *,
    image_compress: bool = False,
    image_quality: int = 88,
    image_max_dim: int = 0,
) -> tuple[bytes, str, int, int]:
    """
    Read and optionally recompress/resize a manga page.

    Returns (raw_bytes, ext_with_dot, width, height).
    Falls back cleanly to raw bytes + header dimension probing if Pillow is absent.
    """
    ext = src_path.suffix.lower() or ".png"
    raw = src_path.read_bytes()

    pil_image_mod = None
    try:
        from PIL import Image as _PILImage

        pil_image_mod = _PILImage
    except ImportError:
        pil_image_mod = None

    if pil_image_mod is not None:
        try:
            with pil_image_mod.open(io.BytesIO(raw)) as im:
                im.load()
                w, h = im.size
                resized = False
                if int(image_max_dim or 0) > 0 and max(w, h) > int(image_max_dim):
                    scale = float(image_max_dim) / float(max(w, h))
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    resampler = getattr(pil_image_mod, "Resampling", pil_image_mod).LANCZOS
                    im = im.resize((nw, nh), resampler)
                    w, h = im.size
                    resized = True
                if image_compress or resized:
                    buf = io.BytesIO()
                    if image_compress or ext in (".jpg", ".jpeg", ".bmp"):
                        rgb = im.convert("RGB")
                        q = max(40, min(98, int(image_quality or 88)))
                        rgb.save(buf, format="JPEG", quality=q, optimize=True)
                        return buf.getvalue(), ".jpg", w, h
                    if ext == ".webp":
                        q = max(40, min(98, int(image_quality or 88)))
                        im.save(buf, format="WEBP", quality=q)
                        return buf.getvalue(), ".webp", w, h
                    im.save(buf, format="PNG", optimize=True)
                    return buf.getvalue(), ".png", w, h
                return raw, (".jpg" if ext == ".jpeg" else ext), w, h
        except Exception:
            pass

    dims = _probe_dimensions_stdlib(raw)
    w, h = dims if dims else (1200, 1800)
    return raw, (".jpg" if ext == ".jpeg" else ext), w, h


def _xml_escape(text: str) -> str:
    return html.escape(str(text or ""), quote=True)


def _normalize_lang_iso(lang: str) -> str:
    val = str(lang or "zh-CN").strip()
    if not val:
        return "zh"
    return val.split("-")[0].lower()


def build_comicinfo_xml(
    *,
    title: str,
    author: str = "",
    series: str = "",
    lang: str = "zh-CN",
    direction: str = "rtl",
    page_infos: list[tuple[int, int]],
) -> str:
    """Build and XML-validate a ComicInfo.xml payload."""
    is_rtl = str(direction or "rtl").strip().lower() != "ltr"
    manga_flag = "YesAndRightToLeft" if is_rtl else "No"
    lang_iso = _normalize_lang_iso(lang)

    page_lines: list[str] = []
    for idx, (w, h) in enumerate(page_infos):
        attrs = [f'Image="{idx}"']
        if idx == 0:
            attrs.append('Type="FrontCover"')
        if w > 0 and h > 0:
            attrs.append(f'ImageWidth="{w}"')
            attrs.append(f'ImageHeight="{h}"')
        page_lines.append(f'    <Page {" ".join(attrs)} />')

    xml_str = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">\n'
        f"  <Title>{_xml_escape(title)}</Title>\n"
        f"  <Series>{_xml_escape(series or title)}</Series>\n"
        + (f"  <Writer>{_xml_escape(author)}</Writer>\n" if author else "")
        + f"  <LanguageISO>{_xml_escape(lang_iso)}</LanguageISO>\n"
        + f"  <PageCount>{len(page_infos)}</PageCount>\n"
        + f"  <Manga>{manga_flag}</Manga>\n"
        + "  <Pages>\n"
        + ("\n".join(page_lines) + "\n" if page_lines else "")
        + "  </Pages>\n"
        + "</ComicInfo>\n"
    )
    ET.fromstring(xml_str.encode("utf-8"))
    return xml_str


def export_manga_cbz(
    pages_dir: Path,
    out_cbz: Path,
    *,
    title: str = "Manga",
    author: str = "",
    series: str = "",
    lang: str = "zh-CN",
    direction: str = "rtl",
    image_compress: bool = False,
    image_quality: int = 88,
    image_max_dim: int = 0,
) -> dict[str, Any]:
    """Package manga pages into a CBZ archive with ComicInfo.xml."""
    images = list_export_images(pages_dir)
    if not images:
        raise FileNotFoundError(f"No manga page images found in {pages_dir}")

    out_cbz.parent.mkdir(parents=True, exist_ok=True)
    tmp_cbz = out_cbz.with_suffix(out_cbz.suffix + ".tmp")

    page_infos: list[tuple[int, int]] = []
    width_digits = max(4, len(str(len(images))))
    with zipfile.ZipFile(tmp_cbz, "w") as zf:
        for idx, img_path in enumerate(images, start=1):
            raw, ext, w, h = prepare_page_bytes(
                img_path,
                image_compress=image_compress,
                image_quality=image_quality,
                image_max_dim=image_max_dim,
            )
            page_infos.append((w, h))
            arc_name = f"{idx:0{width_digits}d}{ext}"
            zf.writestr(arc_name, raw, compress_type=zipfile.ZIP_STORED)

        comicinfo = build_comicinfo_xml(
            title=title or out_cbz.stem,
            author=author,
            series=series or title or out_cbz.stem,
            lang=lang,
            direction=direction,
            page_infos=page_infos,
        )
        zf.writestr("ComicInfo.xml", comicinfo.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

    os.replace(tmp_cbz, out_cbz)
    return {
        "format": "cbz",
        "output_path": str(out_cbz),
        "pages": len(images),
        "bytes": out_cbz.stat().st_size,
        "direction": "ltr" if str(direction).lower() == "ltr" else "rtl",
    }


def export_manga_fixed_epub(
    pages_dir: Path,
    out_epub: Path,
    *,
    title: str = "Manga",
    author: str = "",
    lang: str = "zh-CN",
    direction: str = "rtl",
    cover_path: Path | None = None,
    image_compress: bool = False,
    image_quality: int = 88,
    image_max_dim: int = 0,
) -> dict[str, Any]:
    """Build an EPUB 3 Pre-Paginated (Fixed-Layout) manga ebook with RTL/LTR support."""
    images = list_export_images(pages_dir)
    if not images:
        raise FileNotFoundError(f"No manga page images found in {pages_dir}")

    norm_dir = "ltr" if str(direction or "rtl").strip().lower() == "ltr" else "rtl"
    book_title = title.strip() or out_epub.stem
    book_lang = (lang or "zh-CN").strip() or "zh-CN"
    book_uuid = f"urn:uuid:{uuid.uuid4()}"
    modified_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    prepared_pages: list[dict[str, Any]] = []
    width_digits = max(4, len(str(len(images))))
    for idx, img_path in enumerate(images, start=1):
        raw, ext, w, h = prepare_page_bytes(
            img_path,
            image_compress=image_compress,
            image_quality=image_quality,
            image_max_dim=image_max_dim,
        )
        prepared_pages.append(
            {
                "index": idx,
                "img_id": f"img_{idx:0{width_digits}d}",
                "img_href": f"Images/page_{idx:0{width_digits}d}{ext}",
                "page_id": f"page_{idx:0{width_digits}d}",
                "page_href": f"Text/page_{idx:0{width_digits}d}.xhtml",
                "media_type": _MIME_MAP.get(ext, "image/png"),
                "raw": raw,
                "width": max(1, int(w)),
                "height": max(1, int(h)),
                "label": f"Page {idx}",
            }
        )

    cover_item = prepared_pages[0]
    extra_cover_entry: dict[str, Any] | None = None
    if cover_path is not None and cover_path.is_file():
        c_raw, c_ext, c_w, c_h = prepare_page_bytes(
            cover_path,
            image_compress=image_compress,
            image_quality=image_quality,
            image_max_dim=image_max_dim,
        )
        extra_cover_entry = {
            "img_id": "cover_image",
            "img_href": f"Images/cover{c_ext}",
            "media_type": _MIME_MAP.get(c_ext, "image/jpeg"),
            "raw": c_raw,
            "width": max(1, int(c_w)),
            "height": max(1, int(c_h)),
        }

    fixed_css = (
        "@charset \"utf-8\";\n"
        "html, body {\n"
        "  margin: 0;\n"
        "  padding: 0;\n"
        "  width: 100%;\n"
        "  height: 100%;\n"
        "  overflow: hidden;\n"
        "  background: #000000;\n"
        "}\n"
        "svg {\n"
        "  display: block;\n"
        "  width: 100%;\n"
        "  height: 100%;\n"
        "}\n"
    )

    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    ET.fromstring(container_xml.encode("utf-8"))

    manifest_lines = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="fixed_css" href="Styles/fixed.css" media-type="text/css"/>',
    ]
    if extra_cover_entry is not None:
        manifest_lines.append(
            f'    <item id="{extra_cover_entry["img_id"]}" href="{extra_cover_entry["img_href"]}" '
            f'media-type="{extra_cover_entry["media_type"]}" properties="cover-image"/>'
        )

    spine_lines: list[str] = []
    page_xhtml_map: dict[str, str] = {}
    for idx, pg in enumerate(prepared_pages):
        img_props = ""
        if extra_cover_entry is None and idx == 0:
            img_props = ' properties="cover-image"'
        manifest_lines.append(
            f'    <item id="{pg["img_id"]}" href="{pg["img_href"]}" '
            f'media-type="{pg["media_type"]}"{img_props}/>'
        )
        manifest_lines.append(
            f'    <item id="{pg["page_id"]}" href="{pg["page_href"]}" '
            f'media-type="application/xhtml+xml" properties="svg"/>'
        )
        if idx == 0:
            spread_prop = "rendition:page-spread-center"
        else:
            if norm_dir == "rtl":
                spread_prop = "page-spread-right" if (idx % 2 == 1) else "page-spread-left"
            else:
                spread_prop = "page-spread-left" if (idx % 2 == 1) else "page-spread-right"
        spine_lines.append(
            f'    <itemref idref="{pg["page_id"]}" properties="{spread_prop}"/>'
        )

        w, h = pg["width"], pg["height"]
        xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{_xml_escape(book_lang)}">\n'
            "<head>\n"
            '  <meta charset="utf-8"/>\n'
            f"  <title>{_xml_escape(book_title)} - {pg['label']}</title>\n"
            f'  <meta name="viewport" content="width={w}, height={h}"/>\n'
            '  <link rel="stylesheet" type="text/css" href="../Styles/fixed.css"/>\n'
            "</head>\n"
            "<body>\n"
            f'  <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'version="1.1" width="100%" height="100%" viewBox="0 0 {w} {h}">\n'
            f'    <image width="{w}" height="{h}" xlink:href="../{pg["img_href"]}"/>\n'
            "  </svg>\n"
            "</body>\n"
            "</html>\n"
        )
        ET.fromstring(xhtml.encode("utf-8"))
        page_xhtml_map[f"OEBPS/{pg['page_href']}"] = xhtml

    cover_meta_id = extra_cover_entry["img_id"] if extra_cover_entry is not None else cover_item["img_id"]
    author_xml = f"    <dc:creator>{_xml_escape(author)}</dc:creator>\n" if author else ""
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="BookId" '
        'prefix="rendition: http://www.idpf.org/vocab/rendition/#">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="BookId">{book_uuid}</dc:identifier>\n'
        f"    <dc:title>{_xml_escape(book_title)}</dc:title>\n"
        f"{author_xml}"
        f"    <dc:language>{_xml_escape(book_lang)}</dc:language>\n"
        f'    <meta property="dcterms:modified">{modified_iso}</meta>\n'
        '    <meta property="rendition:layout">pre-paginated</meta>\n'
        '    <meta property="rendition:orientation">auto</meta>\n'
        '    <meta property="rendition:spread">landscape</meta>\n'
        '    <meta name="fixed-layout" content="true"/>\n'
        f'    <meta name="cover" content="{cover_meta_id}"/>\n'
        "  </metadata>\n"
        "  <manifest>\n"
        + "\n".join(manifest_lines)
        + "\n  </manifest>\n"
        + f'  <spine toc="ncx" page-progression-direction="{norm_dir}">\n'
        + "\n".join(spine_lines)
        + "\n  </spine>\n"
        + "</package>\n"
    )
    ET.fromstring(content_opf.encode("utf-8"))

    nav_items = [
        f'      <li><a href="{prepared_pages[0]["page_href"]}">{_xml_escape(book_title)}</a></li>'
    ]
    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{_xml_escape(book_lang)}">\n'
        "<head>\n"
        '  <meta charset="utf-8"/>\n'
        f"  <title>{_xml_escape(book_title)}</title>\n"
        "</head>\n"
        "<body>\n"
        '  <nav epub:type="toc" id="toc">\n'
        f"    <h1>{_xml_escape(book_title)}</h1>\n"
        "    <ol>\n"
        + "\n".join(nav_items)
        + "\n    </ol>\n"
        "  </nav>\n"
        "</body>\n"
        "</html>\n"
    )
    ET.fromstring(nav_xhtml.encode("utf-8"))

    toc_ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        f'    <meta name="dtb:uid" content="{book_uuid}"/>\n'
        '    <meta name="dtb:depth" content="1"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        "  </head>\n"
        f"  <docTitle><text>{_xml_escape(book_title)}</text></docTitle>\n"
        "  <navMap>\n"
        '    <navPoint id="navPoint-1" playOrder="1">\n'
        f"      <navLabel><text>{_xml_escape(book_title)}</text></navLabel>\n"
        f'      <content src="{prepared_pages[0]["page_href"]}"/>\n'
        "    </navPoint>\n"
        "  </navMap>\n"
        "</ncx>\n"
    )
    ET.fromstring(toc_ncx.encode("utf-8"))

    out_epub.parent.mkdir(parents=True, exist_ok=True)
    tmp_epub = out_epub.with_suffix(out_epub.suffix + ".tmp")
    with zipfile.ZipFile(tmp_epub, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", content_opf.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/Styles/fixed.css", fixed_css.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        if extra_cover_entry is not None:
            zf.writestr(
                f"OEBPS/{extra_cover_entry['img_href']}",
                extra_cover_entry["raw"],
                compress_type=zipfile.ZIP_STORED,
            )
        for pg in prepared_pages:
            zf.writestr(f"OEBPS/{pg['img_href']}", pg["raw"], compress_type=zipfile.ZIP_STORED)
        for arc_path, xhtml_str in page_xhtml_map.items():
            zf.writestr(arc_path, xhtml_str.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

    os.replace(tmp_epub, out_epub)
    return {
        "format": "epub",
        "output_path": str(out_epub),
        "pages": len(prepared_pages),
        "bytes": out_epub.stat().st_size,
        "direction": norm_dir,
        "layout": "pre-paginated",
    }


def export_manga_folder(
    pages_dir: Path,
    out_dir: Path,
    *,
    image_compress: bool = False,
    image_quality: int = 88,
    image_max_dim: int = 0,
) -> dict[str, Any]:
    """Export numbered (and optionally compressed/resized) manga images to a folder."""
    images = list_export_images(pages_dir)
    if not images:
        raise FileNotFoundError(f"No manga page images found in {pages_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    width_digits = max(4, len(str(len(images))))
    total_bytes = 0
    for idx, img_path in enumerate(images, start=1):
        raw, ext, _, _ = prepare_page_bytes(
            img_path,
            image_compress=image_compress,
            image_quality=image_quality,
            image_max_dim=image_max_dim,
        )
        dst = out_dir / f"{idx:0{width_digits}d}{ext}"
        dst.write_bytes(raw)
        total_bytes += len(raw)

    return {
        "format": "folder",
        "output_path": str(out_dir),
        "pages": len(images),
        "bytes": total_bytes,
    }


def _safe_stem(name: str, fallback: str = "manga") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", str(name or "").strip()).strip(". ")
    return cleaned or fallback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export translated manga pages to CBZ / Fixed-Layout EPUB 3 / Image Folder.")
    parser.add_argument("--input-dir", default="", help="Directory containing typeset manga page images")
    parser.add_argument("--work-dir", default="", help="Project work directory (defaults input to <work-dir>/manga_typeset)")
    parser.add_argument("--format", choices=["cbz", "epub", "folder", "all"], default="cbz")
    parser.add_argument("--output", default="", help="Output file or directory path (optional)")
    parser.add_argument("--title", default="")
    parser.add_argument("--author", default="")
    parser.add_argument("--series", default="")
    parser.add_argument("--lang", default="zh-CN")
    parser.add_argument("--direction", choices=["rtl", "ltr"], default="rtl")
    parser.add_argument("--cover", default="", help="Optional cover image path for EPUB")
    parser.add_argument("--image-compress", action="store_true")
    parser.add_argument("--image-quality", type=int, default=88)
    parser.add_argument("--image-max-dim", type=int, default=0)
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir).resolve() if args.work_dir else None
    if args.input_dir:
        pages_dir = Path(args.input_dir).resolve()
    elif work_dir is not None:
        pages_dir = work_dir / "manga_typeset"
    else:
        print("[ERROR] Either --input-dir or --work-dir is required.", file=sys.stderr)
        return 2

    if not pages_dir.is_dir():
        print(f"[ERROR] Input pages directory not found: {pages_dir}", file=sys.stderr)
        return 2

    title = args.title.strip() or (work_dir.name if work_dir else pages_dir.name)
    stem = _safe_stem(title, "manga")
    default_out_root = (work_dir / "output") if work_dir else pages_dir.parent
    cover_path = Path(args.cover).resolve() if args.cover else None

    formats = ["cbz", "epub", "folder"] if args.format == "all" else [args.format]
    results: list[dict[str, Any]] = []
    for fmt in formats:
        if fmt == "cbz":
            if args.output and args.format == "cbz":
                out_path = Path(args.output).resolve()
                if out_path.suffix.lower() != ".cbz":
                    out_path = out_path / f"{stem}.cbz"
            else:
                out_path = default_out_root / f"{stem}.cbz"
            res = export_manga_cbz(
                pages_dir,
                out_path,
                title=title,
                author=args.author,
                series=args.series or title,
                lang=args.lang,
                direction=args.direction,
                image_compress=args.image_compress,
                image_quality=args.image_quality,
                image_max_dim=args.image_max_dim,
            )
            results.append(res)
            print(f"[EXPORT][CBZ] {res['output_path']} ({res['pages']} pages, {res['bytes']} bytes)")
        elif fmt == "epub":
            if args.output and args.format == "epub":
                out_path = Path(args.output).resolve()
                if out_path.suffix.lower() != ".epub":
                    out_path = out_path / f"{stem}_manga.epub"
            else:
                out_path = default_out_root / f"{stem}_manga.epub"
            res = export_manga_fixed_epub(
                pages_dir,
                out_path,
                title=title,
                author=args.author,
                lang=args.lang,
                direction=args.direction,
                cover_path=cover_path,
                image_compress=args.image_compress,
                image_quality=args.image_quality,
                image_max_dim=args.image_max_dim,
            )
            results.append(res)
            print(f"[EXPORT][EPUB] {res['output_path']} ({res['pages']} pages, {res['bytes']} bytes, {res['direction']})")
        elif fmt == "folder":
            if args.output and args.format == "folder":
                out_dir = Path(args.output).resolve()
            else:
                out_dir = default_out_root / f"{stem}_images"
            res = export_manga_folder(
                pages_dir,
                out_dir,
                image_compress=args.image_compress,
                image_quality=args.image_quality,
                image_max_dim=args.image_max_dim,
            )
            results.append(res)
            print(f"[EXPORT][FOLDER] {res['output_path']} ({res['pages']} pages, {res['bytes']} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
