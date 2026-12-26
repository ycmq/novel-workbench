#!/usr/bin/env python3
"""
Standalone Chinese TXT -> Strict EPUB 3 converter (Google Play Books / EPUBCheck compatible).

Features:
  - Edit & proofread your Chinese .txt freely, then regenerate EPUB in 1 second.
  - Automatic TOC-to-chapter mapping:
      1. Explicit headings: lines starting with `# ` or `## ` ALWAYS start a new chapter.
      2. Printed TOC matching: reads the book's leading "目录" block and matches those
         titles in the body (including minor punctuation glitches like trailing 」).
      3. Standard chapter regex (第一章 / 序章 / 尾声 / 后记 / 番外 etc.) and optional
         short-heading detection for novels without "第X章" prefixes.
  - `--inspect` / `--annotate` helper mode: reports matched & unmatched TOC titles and
    can output a `# `-annotated TXT so you can fix any missed chapter headings in seconds.
  - Automatic cover from the first image in `--images-dir` (or explicit `--cover`),
    strict EPUB 3 `dcterms:modified`, `nav.xhtml` + `toc.ncx`, and XML self-validation.
"""

import argparse
import datetime
import html
import io
import mimetypes
import re
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


DIALOGUE_START_CHARS = ("「", "『", "“", "‘", "（", "(", "—", "─", "―", "…")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
ILLUST_TAG_RE = re.compile(r"^【插画[：:]\s*([^】]+?)\s*】$")
MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
STD_CHAPTER_RE = re.compile(
    r"^(第[一二三四五六七八九十百千万零〇兩两0-9０-９]+[章話话节節卷回幕部篇].{0,30}"
    r"|(?:序章|序幕|楔子|引子|前言|终章|尾声|结局|后记|番外|间章|幕间|プロローグ|エピローグ)(?:[\s　：:].{0,25})?)$"
)
END_PUNCT_RE = re.compile(r"[。！？!?：:；;，,、…—─―」』”’）\)]$")
HAS_WORD_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9]")
DECORATIVE_PREFIX_RE = re.compile(r"^[\*＊◇◆☆★■□●○※•·~～=\-─―]+")
_TIME_TOKEN = (
    r"(?:(?:凌晨|早上|清晨|上午|中午|下午|傍晚|晚上|深夜|午夜|次日|翌日|同日|当天|数日后|数小时后|几天后)?"
    r"(?:[零〇一二三四五六七八九十百千万两兩0-9０-９]+[年月日天号號时時点點分秒])+"
    r"|[0-9０-９]{1,2}[:：][0-9０-９]{2}(?:[:：][0-9０-９]{2})?)"
)
PURE_TIME_DATE_RE = re.compile(rf"^{_TIME_TOKEN}(?:[\s\u3000/／\-－—]+{_TIME_TOKEN})*$")
XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def sanitize_filename(name: str) -> str:
    cleaned = INVALID_FILENAME_RE.sub("_", name).strip().strip(".")
    return cleaned or "book_zh"


def xml_clean(text: str) -> str:
    return XML_ILLEGAL_RE.sub("", text)


def normalize_heading_key(text: str) -> str:
    """Normalize a heading for tolerant matching (strip spaces & stray trailing brackets)."""
    s = re.sub(r"[\s\u3000]+", "", text)
    s = s.strip("「」『』“”‘’[]【】()（）·•・。！？!?：:")
    return s.lower()


def extract_printed_toc(lines: list[str]) -> tuple[int, int, list[str]]:
    """
    Look in the first 80 non-empty lines for a printed '目录' / '目次' block.
    Returns (toc_start_idx, toc_end_idx_exclusive, toc_titles).
    If no printed TOC is found, returns (-1, -1, []).
    """
    toc_start = -1
    for i, raw in enumerate(lines[:80]):
        s = raw.strip()
        if s in ("目录", "目次", "CONTENTS", "Contents"):
            toc_start = i
            break
    if toc_start == -1:
        return (-1, -1, [])

    toc_titles: list[str] = []
    seen_keys: set[str] = set()
    toc_end = toc_start + 1

    for i in range(toc_start + 1, min(len(lines), toc_start + 120)):
        s = lines[i].strip()
        if not s:
            continue
        if ILLUST_TAG_RE.match(s):
            toc_end = i
            break
        if MD_HEADING_RE.match(s):
            toc_end = i
            break
        # A real narrative sentence or dialogue marks the end of the printed TOC
        if s.startswith(DIALOGUE_START_CHARS) or ("。" in s) or len(s) > 85:
            toc_end = i
            break

        # If this line repeats an already-seen TOC title, the body's first chapter has started!
        k_whole = normalize_heading_key(s)
        if k_whole and k_whole in seen_keys:
            toc_end = i
            break

        # Handle space-separated multi-title TOC lines (common when OCR joins short TOC rows)
        parts = [p.strip() for p in re.split(r"[\s\u3000]+", s) if p.strip()]
        if len(parts) >= 3 and all(len(p) <= 18 for p in parts):
            # Check if first token repeats an earlier title
            if normalize_heading_key(parts[0]) in seen_keys:
                toc_end = i
                break
            for p in parts:
                kp = normalize_heading_key(p)
                if kp and kp not in seen_keys:
                    toc_titles.append(p)
                    seen_keys.add(kp)
        else:
            if k_whole and k_whole not in seen_keys:
                toc_titles.append(s)
                seen_keys.add(k_whole)

        toc_end = i + 1

    return (toc_start, toc_end, toc_titles)


def is_short_standalone_heading(s: str) -> bool:
    """Heuristic for novels whose chapter titles are short standalone phrases without '第X章'."""
    if not s or len(s) > 16:
        return False
    if s.startswith(DIALOGUE_START_CHARS) or ILLUST_TAG_RE.match(s):
        return False
    if END_PUNCT_RE.search(s):
        return False
    # Exclude sentences containing internal commas/periods
    if any(ch in s for ch in ("。", "，", "、", "！", "？")):
        return False
    if not HAS_WORD_CHAR_RE.search(s):
        return False
    if DECORATIVE_PREFIX_RE.match(s):
        return False
    if PURE_TIME_DATE_RE.match(s):
        return False
    return True


def parse_txt_into_chapters(
    raw_text: str,
    title: str,
    auto_toc: bool = True,
    detect_short_headings: bool = False,
    custom_regex: str = "",
    drop_printed_toc: bool = False,
) -> tuple[list[dict], dict]:
    """
    Parse TXT into ordered chapters:
      [{"title": str, "level": int, "elements": [{"type": "para"|"illustration", ...}], "line_no": int}]
    Also returns a diagnostic report dict (printed TOC titles, matched, unmatched).
    """
    raw_text = xml_clean(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    non_empty_lines: list[tuple[int, str]] = [
        (lineno, line.strip())
        for lineno, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip()
    ]
    plain_lines = [s for _, s in non_empty_lines]

    toc_start, toc_end, toc_titles = (-1, -1, [])
    if auto_toc:
        toc_start, toc_end, toc_titles = extract_printed_toc(plain_lines)

    toc_key_to_title: dict[str, str] = {}
    for t in toc_titles:
        k = normalize_heading_key(t)
        if k:
            toc_key_to_title[k] = t

    custom_pat = re.compile(custom_regex) if custom_regex else None
    matched_toc_keys: set[str] = set()
    detected_headings: list[tuple[int, str, str]] = []  # (orig_lineno, title, source)

    chapters: list[dict] = []
    current_chapter: dict | None = None
    leading_illusts: list[dict] = []

    def ensure_chapter(ch_title: str, level: int, lineno: int, source: str = "default"):
        nonlocal current_chapter
        current_chapter = {
            "title": ch_title,
            "level": level,
            "line_no": lineno,
            "source": source,
            "elements": [],
        }
        chapters.append(current_chapter)

    for idx, (lineno, s) in enumerate(non_empty_lines):
        # Handle printed TOC lines
        if toc_start != -1 and toc_start <= idx < toc_end:
            if drop_printed_toc:
                continue
            if current_chapter is None:
                ensure_chapter("目录", 1, lineno, "printed_toc_block")
            if s not in ("目录", "目次"):
                current_chapter["elements"].append({"type": "para", "raw_text": s})
            continue

        # Handle illustration tags
        m_ill = ILLUST_TAG_RE.match(s)
        if m_ill:
            ill_el = {
                "type": "illustration",
                "page": m_ill.group(1).strip(),
                "line_no": lineno,
                "is_leading": (current_chapter is None and not chapters),
            }
            if current_chapter is None:
                leading_illusts.append(ill_el)
            else:
                current_chapter["elements"].append(ill_el)
            continue

        # 1. Explicit Markdown heading (# / ## / ###)
        m_md = MD_HEADING_RE.match(s)
        if m_md:
            lvl = len(m_md.group(1))
            htitle = m_md.group(2).strip()
            hk = normalize_heading_key(htitle)
            if hk in toc_key_to_title:
                matched_toc_keys.add(hk)
            detected_headings.append((lineno, htitle, "explicit_md"))
            ensure_chapter(htitle, lvl, lineno, "explicit_md")
            continue

        # 2. Automatic heading detection (only after printed TOC if present)
        heading_hit: tuple[str, str] | None = None
        if auto_toc and idx >= max(0, toc_end):
            k = normalize_heading_key(s)
            if k and k in toc_key_to_title and len(s) <= 30 and not s.startswith(DIALOGUE_START_CHARS):
                matched_toc_keys.add(k)
                heading_hit = (toc_key_to_title[k], "printed_toc")
            elif custom_pat and custom_pat.match(s):
                heading_hit = (s, "custom_regex")
            elif STD_CHAPTER_RE.match(s):
                heading_hit = (s, "std_regex")
            elif detect_short_headings and is_short_standalone_heading(s):
                heading_hit = (s, "short_heading")

        if heading_hit:
            htitle, hsrc = heading_hit
            detected_headings.append((lineno, htitle, hsrc))
            ensure_chapter(htitle, 1, lineno, hsrc)
            continue

        # Regular paragraph
        if current_chapter is None:
            ensure_chapter(title, 1, lineno, "fallback_title")
        current_chapter["elements"].append({"type": "para", "raw_text": s})

    # Attach any leading illustrations before the first chapter heading
    if leading_illusts:
        if not chapters:
            ensure_chapter(title, 1, 1, "fallback_title")
            chapters[0]["elements"] = leading_illusts + chapters[0]["elements"]
        elif len(leading_illusts) > 1:
            chapters.insert(0, {
                "title": "插画",
                "level": 1,
                "line_no": leading_illusts[0].get("line_no", 1),
                "source": "frontispiece",
                "hide_heading": True,
                "elements": leading_illusts,
            })
        else:
            chapters[0]["elements"] = leading_illusts + chapters[0]["elements"]

    # Split only extraordinarily huge chapters (> ~450 KB UTF-8) for Play Books safety
    safe_chapters: list[dict] = []
    max_chars_per_xhtml = 150000
    for ch in chapters:
        total_chars = sum(len(e.get("raw_text", "")) for e in ch["elements"])
        if total_chars <= max_chars_per_xhtml:
            safe_chapters.append(ch)
            continue
        part_idx = 1
        buf: list[dict] = []
        buf_chars = 0
        for el in ch["elements"]:
            el_len = len(el.get("raw_text", ""))
            if buf and buf_chars + el_len > max_chars_per_xhtml:
                safe_chapters.append({
                    "title": ch["title"] if part_idx == 1 else f"{ch['title']}（续{part_idx}）",
                    "level": ch["level"],
                    "line_no": ch["line_no"],
                    "source": ch.get("source", "default"),
                    "hide_heading": bool(ch.get("hide_heading")),
                    "elements": buf,
                    "is_continuation": part_idx > 1,
                })
                part_idx += 1
                buf = []
                buf_chars = 0
            buf.append(el)
            buf_chars += el_len
        if buf:
            safe_chapters.append({
                "title": ch["title"] if part_idx == 1 else f"{ch['title']}（续{part_idx}）",
                "level": ch["level"],
                "line_no": ch["line_no"],
                "source": ch.get("source", "default"),
                "hide_heading": bool(ch.get("hide_heading")),
                "elements": buf,
                "is_continuation": part_idx > 1,
            })

    unmatched_toc = [t for t in toc_titles if normalize_heading_key(t) not in matched_toc_keys]
    report = {
        "toc_titles": toc_titles,
        "matched_count": len(matched_toc_keys),
        "unmatched_toc": unmatched_toc,
        "detected_headings": detected_headings,
    }
    return safe_chapters, report


def write_annotated_txt(raw_text: str, detected_headings: list[tuple[int, str, str]], out_path: Path):
    """Write a copy of the TXT with detected headings prefixed with `## ` for easy manual editing."""
    heading_by_line = {lineno: (htitle, hsrc) for lineno, htitle, hsrc in detected_headings}
    out_lines = []
    for lineno, line in enumerate(raw_text.replace("\r\n", "\n").replace("\r", "\n").splitlines(), start=1):
        if lineno in heading_by_line:
            htitle, hsrc = heading_by_line[lineno]
            if hsrc != "explicit_md":
                out_lines.append(f"## {htitle}")
                continue
        out_lines.append(line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def find_cover_image(cover_arg: str, images_dir: Path | None) -> Path | None:
    def _first_image_in_dir(d: Path) -> Path | None:
        if not d or not d.is_dir():
            return None
        imgs = sorted(
            [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_key(p.name),
        )
        return imgs[0] if imgs else None

    if cover_arg:
        root_dir = Path(__file__).resolve().parent.parent
        candidates = [
            Path(cover_arg),
            root_dir / cover_arg,
        ]
        if images_dir:
            candidates.append(images_dir / cover_arg)
            candidates.append(images_dir / Path(cover_arg).name)

        for cand in candidates:
            if cand.is_file():
                return cand
            if cand.is_dir():
                first = _first_image_in_dir(cand)
                if first:
                    return first

        print(f"[WARN] Specified cover image not found: {cover_arg}; falling back to first image in images_dir.", file=sys.stderr)

    return _first_image_in_dir(images_dir) if images_dir else None


def validate_xml(content: str, label: str):
    try:
        ET.fromstring(content.encode("utf-8"))
    except ET.ParseError as e:
        raise ValueError(f"Generated invalid XML in {label}: {e}") from e


def resolve_illustration_path(
    page: str,
    illustrations_dir: Path | None,
    images_dir: Path | None,
) -> Path | None:
    """Safely locate an illustration file in illustrations_dir (cropped) first, then images_dir."""
    if not page or "/" in page or "\\" in page or ".." in page:
        return None
    for base_dir in (illustrations_dir, images_dir):
        if base_dir is None:
            continue
        cand = base_dir / page
        if cand.is_file():
            return cand
    return None


IMAGE_COMPRESS_MODES = ("jpeg", "png", "off")


def _format_size_mb(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def compress_image_for_epub(
    img_path: Path,
    mode: str = "jpeg",
    quality: int = 85,
    max_dim: int = 1600,
) -> tuple[str, str, bytes, int, bool, str | None]:
    """
    Prepare an image for EPUB embedding, optionally compressing PNG/oversized images.

    Returns (embedded_filename, mime_type, payload_bytes, orig_size, was_compressed, warn_code).
    Original files on disk are never modified.
    """
    raw_bytes = img_path.read_bytes()
    orig_size = len(raw_bytes)
    orig_mime, _ = mimetypes.guess_type(str(img_path))
    orig_mime = orig_mime or "image/png"

    norm_mode = str(mode or "jpeg").strip().lower()
    if norm_mode in ("off", "none", "false", "0"):
        return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)
    if norm_mode not in ("jpeg", "png"):
        norm_mode = "jpeg"

    suf = img_path.suffix.lower()
    if suf == ".gif":
        return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)
    if norm_mode == "png" and suf != ".png":
        return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)

    try:
        from PIL import Image, ImageOps
    except ImportError:
        return (img_path.name, orig_mime, raw_bytes, orig_size, False, "pillow_missing")

    try:
        max_edge = max(0, int(max_dim or 0))
    except (TypeError, ValueError):
        max_edge = 1600
    try:
        q = max(40, min(98, int(quality)))
    except (TypeError, ValueError):
        q = 85

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            im = ImageOps.exif_transpose(opened)
            orig_w, orig_h = im.size
            needs_resize = bool(max_edge > 0 and max(orig_w, orig_h) > max_edge)
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

            if norm_mode == "jpeg":
                has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
                if has_alpha:
                    rgba = im.convert("RGBA")
                    work_im = Image.new("RGB", rgba.size, (255, 255, 255))
                    work_im.paste(rgba, mask=rgba.getchannel("A"))
                elif im.mode == "L":
                    work_im = im.copy()
                else:
                    work_im = im.convert("RGB")

                if needs_resize:
                    work_im.thumbnail((max_edge, max_edge), resample)

                buf = io.BytesIO()
                work_im.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
                out_bytes = buf.getvalue()
                if out_bytes and len(out_bytes) < orig_size:
                    return (f"{img_path.stem}.jpg", "image/jpeg", out_bytes, orig_size, True, None)
                return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)

            # norm_mode == "png"
            work_im = im.copy()
            if needs_resize:
                work_im.thumbnail((max_edge, max_edge), resample)
            buf = io.BytesIO()
            work_im.save(buf, format="PNG", optimize=True, compress_level=9)
            out_bytes = buf.getvalue()
            if out_bytes and len(out_bytes) < orig_size:
                return (img_path.name, "image/png", out_bytes, orig_size, True, None)
            return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)
    except Exception:
        return (img_path.name, orig_mime, raw_bytes, orig_size, False, None)


def build_epub(
    epub_path: Path,
    title: str,
    author: str,
    chapters: list[dict],
    images_dir: Path | None,
    cover_path: Path | None,
    illustrations_dir: Path | None = None,
    lang: str = "zh-CN",
    image_compress: str = "jpeg",
    image_quality: int = 85,
    image_max_dim: int = 1600,
):
    book_id = f"urn:uuid:{uuid.uuid4()}"
    modified_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_title = xml_clean(title)
    safe_author = xml_clean(author)
    safe_lang = html.escape(str(lang or "zh-CN").strip() or "zh-CN")
    epub_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_items: list[str] = []
    spine_items: list[str] = []
    nav_li_items: list[str] = []
    ncx_navpoints: list[str] = []
    xhtml_files: list[tuple[str, str]] = []
    embedded_images: dict[str, tuple[str, str, bytes]] = {}
    registered_by_source: dict[Path, tuple[str, str]] = {}
    img_stats = {
        "total_images": 0,
        "compressed_images": 0,
        "orig_bytes": 0,
        "final_bytes": 0,
        "pillow_missing": False,
        "mode": str(image_compress or "jpeg").strip().lower(),
        "quality": image_quality,
        "max_dim": image_max_dim,
    }

    def _unique_embedded_name(candidate: str) -> str:
        if candidate not in embedded_images:
            return candidate
        stem = Path(candidate).stem
        suffix = Path(candidate).suffix
        idx = 2
        while f"{stem}_{idx}{suffix}" in embedded_images:
            idx += 1
        return f"{stem}_{idx}{suffix}"

    def register_image(img_path: Path, is_cover: bool = False) -> tuple[str, str]:
        resolved = img_path.resolve()
        if resolved in registered_by_source:
            return registered_by_source[resolved]
        cand_name, mime, payload, orig_size, was_compressed, warn_code = compress_image_for_epub(
            img_path,
            mode=image_compress,
            quality=image_quality,
            max_dim=image_max_dim,
        )
        if warn_code == "pillow_missing":
            img_stats["pillow_missing"] = True
        final_name = _unique_embedded_name(cand_name)
        img_id = "cover-image" if is_cover else f"img_{len(embedded_images) + 1}"
        embedded_images[final_name] = (img_id, mime, payload)
        registered_by_source[resolved] = (img_id, final_name)
        img_stats["total_images"] += 1
        if was_compressed:
            img_stats["compressed_images"] += 1
        img_stats["orig_bytes"] += orig_size
        img_stats["final_bytes"] += len(payload)
        return (img_id, final_name)

    cover_meta_tag = ""
    cover_source_name: str | None = None
    cover_filename: str | None = None
    if cover_path and cover_path.is_file():
        cover_source_name = cover_path.name
        _, cover_filename = register_image(cover_path, is_cover=True)
        cover_meta_tag = '    <meta name="cover" content="cover-image"/>'
        cover_xhtml = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{safe_lang}" lang="{safe_lang}">
<head>
  <meta charset="utf-8"/>
  <title>封面</title>
  <link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body class="cover-page">
  <div class="cover-wrap">
    <img src="images/{html.escape(cover_filename)}" alt="{html.escape(safe_title)}"/>
  </div>
</body>
</html>
"""
        validate_xml(cover_xhtml, "OEBPS/cover.xhtml")
        xhtml_files.append(("cover.xhtml", cover_xhtml))
        manifest_items.append('    <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>')
        spine_items.append('    <itemref idref="cover"/>')

    # Map normalized chapter titles to hrefs so the printed "目录" page becomes clickable
    chapter_href_by_key: dict[str, str] = {}
    for ch_idx, ch in enumerate(chapters, start=1):
        if ch.get("is_continuation") or ch.get("hide_heading"):
            continue
        ch_title_clean = xml_clean(ch["title"])
        if ch_title_clean in ("目录", "目次"):
            continue
        k = normalize_heading_key(ch_title_clean)
        if k and k not in chapter_href_by_key:
            chapter_href_by_key[k] = f"chap_{ch_idx:03d}.xhtml"

    play_order = 1
    for ch_idx, ch in enumerate(chapters, start=1):
        ch_id = f"chap_{ch_idx:03d}"
        ch_href = f"{ch_id}.xhtml"
        ch_title = xml_clean(ch["title"])
        is_cont = bool(ch.get("is_continuation"))
        hide_heading = bool(ch.get("hide_heading"))
        is_toc_chapter = ch_title in ("目录", "目次")

        body_parts = []

        def _render_element(el: dict):
            if el["type"] == "illustration":
                page = el["page"]
                # Never render the cover image inside a body chapter below a heading
                if cover_source_name and page == cover_source_name:
                    return
                img_path = resolve_illustration_path(page, illustrations_dir, images_dir)
                if img_path is not None:
                    _, embedded_name = register_image(img_path, is_cover=False)
                    body_parts.append(
                        f'  <div class="illust"><img src="images/{html.escape(embedded_name)}" alt="{html.escape(embedded_name)}"/></div>'
                    )
                else:
                    body_parts.append(f'  <p class="illust-note">【插画：{html.escape(page)}】</p>')
            else:
                raw = xml_clean(el["raw_text"]).lstrip("\u3000 \t")
                if not raw:
                    return
                if is_toc_chapter:
                    k_whole = normalize_heading_key(raw)
                    if k_whole and k_whole in chapter_href_by_key:
                        href = chapter_href_by_key[k_whole]
                        body_parts.append(
                            f'  <p class="toc-item"><a href="{html.escape(href)}">{html.escape(raw)}</a></p>'
                        )
                        return
                    tokens = [tok.strip() for tok in re.split(r"[\s\u3000]+", raw) if tok.strip()]
                    if len(tokens) >= 2 and all(len(tok) <= 20 for tok in tokens):
                        for tok in tokens:
                            kt = normalize_heading_key(tok)
                            if kt in chapter_href_by_key:
                                href = chapter_href_by_key[kt]
                                body_parts.append(
                                    f'  <p class="toc-item"><a href="{html.escape(href)}">{html.escape(tok)}</a></p>'
                                )
                            else:
                                body_parts.append(f'  <p class="toc-item">{html.escape(tok)}</p>')
                        return
                    body_parts.append(f'  <p class="toc-item">{html.escape(raw)}</p>')
                else:
                    cls = "dialogue" if raw.startswith(DIALOGUE_START_CHARS) else "body"
                    body_parts.append(f'  <p class="{cls}">{html.escape(raw)}</p>')

        leading_els = [e for e in ch["elements"] if e.get("is_leading")]
        rest_els = [e for e in ch["elements"] if not e.get("is_leading")]
        for el in leading_els:
            _render_element(el)
        if not is_cont and not hide_heading:
            h_tag = "h1" if ch.get("level", 1) == 1 else "h2"
            body_parts.append(f"  <{h_tag}>{html.escape(ch_title)}</{h_tag}>")
        for el in rest_els:
            _render_element(el)

        if hide_heading and not body_parts:
            continue

        ch_xhtml = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{safe_lang}" lang="{safe_lang}">
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(ch_title)}</title>
  <link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body>
{chr(10).join(body_parts)}
</body>
</html>
"""
        validate_xml(ch_xhtml, f"OEBPS/{ch_href}")
        xhtml_files.append((ch_href, ch_xhtml))
        manifest_items.append(f'    <item id="{ch_id}" href="{ch_href}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'    <itemref idref="{ch_id}"/>')

        if not is_cont:
            nav_li_items.append(f'      <li><a href="{ch_href}">{html.escape(ch_title)}</a></li>')
            ncx_navpoints.append(
                f"""    <navPoint id="navPoint-{play_order}" playOrder="{play_order}">
      <navLabel><text>{html.escape(ch_title)}</text></navLabel>
      <content src="{ch_href}"/>
    </navPoint>"""
            )
            play_order += 1

    for fname, (img_id, mime, _) in embedded_images.items():
        extra_prop = ' properties="cover-image"' if img_id == "cover-image" else ""
        manifest_items.append(
            f'    <item id="{img_id}" href="images/{html.escape(fname)}" media-type="{mime}"{extra_prop}/>'
        )

    css = """body { font-family: serif; line-height: 1.85; margin: 1.2em; }
body.cover-page { margin: 0; padding: 0; text-align: center; }
div.cover-wrap { text-align: center; margin: 0; padding: 0; }
div.cover-wrap img { max-width: 100%; max-height: 100%; height: auto; }
h1, h2 { text-align: center; margin: 1.2em 0 1.5em 0; font-weight: bold; }
h1 { font-size: 1.4em; }
h2 { font-size: 1.25em; }
p.body { text-indent: 2em; margin: 0.45em 0; }
p.dialogue { text-indent: 0; margin: 0.45em 0; }
p.toc-item { text-indent: 0; margin: 0.4em 1.5em; }
p.toc-item a { text-decoration: none; color: inherit; }
p.illust-note { text-align: center; color: #666; margin: 1em 0; }
div.illust { text-align: center; margin: 1.2em 0; }
div.illust img { max-width: 100%; height: auto; }
"""

    nav_xhtml = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{safe_lang}" lang="{safe_lang}">
<head>
  <meta charset="utf-8"/>
  <title>目录</title>
</head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>目录</h1>
    <ol>
{chr(10).join(nav_li_items)}
    </ol>
  </nav>
</body>
</html>
"""
    validate_xml(nav_xhtml, "OEBPS/nav.xhtml")

    toc_ncx = f"""<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head>
    <meta name="dtb:uid" content="{book_id}"/>
    <meta name="dtb:depth" content="1"/>
    <meta name="dtb:totalPageCount" content="0"/>
    <meta name="dtb:maxPageNumber" content="0"/>
  </head>
  <docTitle><text>{html.escape(safe_title)}</text></docTitle>
  <navMap>
{chr(10).join(ncx_navpoints)}
  </navMap>
</ncx>
"""
    validate_xml(toc_ncx, "OEBPS/toc.ncx")

    guide_block = ""
    if cover_filename:
        guide_block = """  <guide>
    <reference type="cover" title="封面" href="cover.xhtml"/>
  </guide>"""

    opf = f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="BookId" xml:lang="{safe_lang}">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="BookId">{book_id}</dc:identifier>
    <dc:title>{html.escape(safe_title)}</dc:title>
    <dc:creator>{html.escape(safe_author)}</dc:creator>
    <dc:language>{safe_lang}</dc:language>
    <meta property="dcterms:modified">{modified_utc}</meta>
{cover_meta_tag}
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="css" href="style.css" media-type="text/css"/>
{chr(10).join(manifest_items)}
  </manifest>
  <spine toc="ncx">
{chr(10).join(spine_items)}
  </spine>
{guide_block}
</package>
"""
    validate_xml(opf, "OEBPS/content.opf")

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""
    validate_xml(container_xml, "META-INF/container.xml")

    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/style.css", css, compress_type=zipfile.ZIP_DEFLATED)
        for href, xhtml in xhtml_files:
            zf.writestr(f"OEBPS/{href}", xhtml, compress_type=zipfile.ZIP_DEFLATED)
        for fname, (_, mime, payload) in embedded_images.items():
            ctype = zipfile.ZIP_STORED if mime == "image/jpeg" else zipfile.ZIP_DEFLATED
            zf.writestr(f"OEBPS/images/{fname}", payload, compress_type=ctype)

    if img_stats["pillow_missing"]:
        print(
            "[WARN] Pillow (PIL) is not installed in the current Python environment; skipping EPUB image compression.",
            file=sys.stderr,
        )
    elif img_stats["total_images"] > 0 and img_stats["compressed_images"] > 0:
        orig_b = img_stats["orig_bytes"]
        final_b = img_stats["final_bytes"]
        pct = ((orig_b - final_b) / orig_b * 100.0) if orig_b > 0 else 0.0
        dim_label = f"max={img_stats['max_dim']}px" if int(img_stats["max_dim"] or 0) > 0 else "orig-res"
        q_label = f", q={img_stats['quality']}" if img_stats["mode"] == "jpeg" else ""
        print(
            f"[IMG] Compressed {img_stats['compressed_images']}/{img_stats['total_images']} images "
            f"({img_stats['mode']}{q_label}, {dim_label}): "
            f"{_format_size_mb(orig_b)} -> {_format_size_mb(final_b)} (-{pct:.1f}%)"
        )
    return img_stats


def main():
    parser = argparse.ArgumentParser(
        description="Standalone TXT -> EPUB 3 converter with automatic TOC-to-chapter mapping."
    )
    parser.add_argument("input_txt", help="Input .txt file")
    parser.add_argument("--output", default="", help="Output .epub path or directory (defaults to <title>.epub next to input_txt)")
    parser.add_argument("--title", default="", help="Book title (defaults to input TXT filename stem)")
    parser.add_argument("--author", default="Unknown", help="Author name for EPUB metadata")
    parser.add_argument("--lang", default="zh-CN", help="EPUB language code (BCP 47, default: zh-CN)")
    parser.add_argument("--images-dir", default="", help="Screenshots directory for cover (first image) & embedded illustrations")
    parser.add_argument("--illustrations-dir", default="", help="Optional cropped illustrations directory (defaults to <input_txt_dir>/illustrations)")
    parser.add_argument("--cover", default="", help="Explicit cover image path (overrides first image in --images-dir)")
    parser.add_argument(
        "--image-compress",
        choices=list(IMAGE_COMPRESS_MODES),
        default="jpeg",
        help="Compress embedded PNG/illustration images inside EPUB: 'jpeg' (recommended, ~90%% smaller), 'png' (lossless/resized PNG), or 'off' (raw original)",
    )
    parser.add_argument("--image-quality", type=int, default=85, help="JPEG quality when --image-compress=jpeg (40-98, default: 85)")
    parser.add_argument("--image-max-dim", type=int, default=1600, help="Max image width/height in pixels for EPUB compression (0=keep original, default: 1600)")
    parser.add_argument("--no-auto-toc", action="store_true", help="Disable automatic printed-TOC matching (only split on # / ## headings)")
    parser.add_argument("--detect-short-headings", action="store_true", help="Also treat standalone short lines without ending punctuation (<=16 chars) as chapter headings")
    parser.add_argument("--chapter-regex", default="", help="Optional custom regex for chapter headings")
    parser.add_argument("--drop-printed-toc", action="store_true", help="Remove the printed '目录' text block from body (EPUB already has clickable TOC)")
    parser.add_argument("--annotate", default="", help="Write a copy of TXT with detected headings marked as `## Title` (e.g. work/book_annotated.txt) for easy manual editing")
    parser.add_argument("--inspect", action="store_true", help="Only print detected chapters & unmatched TOC titles without building EPUB")
    args = parser.parse_args()

    in_path = Path(args.input_txt)
    if not in_path.is_file():
        print(f"[ERROR] Input TXT not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    title = args.title.strip() or in_path.stem
    raw_text = in_path.read_text(encoding="utf-8")

    chapters, report = parse_txt_into_chapters(
        raw_text=raw_text,
        title=title,
        auto_toc=not args.no_auto_toc,
        detect_short_headings=args.detect_short_headings,
        custom_regex=args.chapter_regex,
        drop_printed_toc=args.drop_printed_toc,
    )

    print(f"[TOC] Detected {len(chapters)} chapters ({len(report['detected_headings'])} headings matched):")
    for idx, ch in enumerate(chapters, start=1):
        print(f"  {idx:02d}. [L{ch['line_no']:4d}] {ch['title']} ({len(ch['elements'])} blocks)")

    if report["toc_titles"]:
        print(f"[TOC] Printed TOC items found: {len(report['toc_titles'])} | Matched in body: {report['matched_count']}")
        if report["unmatched_toc"]:
            print("[WARN] 以下印刷目录项在正文中未自动匹配到（可能是译名略有差异或 OCR 漏标题，可在 TXT 中手动加 `## 标题`）：")
            print("  " + " | ".join(report["unmatched_toc"]))

    if args.annotate:
        ann_path = Path(args.annotate)
        write_annotated_txt(raw_text, report["detected_headings"], ann_path)
        print(f"[DONE] Annotated TXT saved to: {ann_path} (edit `## ` headings then run txt_to_epub.py on it)")

    if args.inspect:
        return

    safe_title = sanitize_filename(title)
    if not args.output:
        epub_path = in_path.parent / f"{safe_title}.epub"
    else:
        p = Path(args.output)
        if args.output.endswith(("/", "\\")) or p.is_dir() or not p.suffix:
            epub_path = p / f"{safe_title}.epub"
        else:
            epub_path = p

    images_dir = Path(args.images_dir) if args.images_dir else None
    illustrations_dir = Path(args.illustrations_dir) if args.illustrations_dir else (in_path.parent / "illustrations")
    if not illustrations_dir.is_dir():
        illustrations_dir = None
    cover_path = find_cover_image(args.cover, images_dir)
    build_epub(
        epub_path,
        title,
        args.author,
        chapters,
        images_dir,
        cover_path,
        illustrations_dir=illustrations_dir,
        lang=args.lang,
        image_compress=args.image_compress,
        image_quality=args.image_quality,
        image_max_dim=args.image_max_dim,
    )
    cover_info = cover_path.name if cover_path else "None"
    print(f"[DONE] Exported EPUB 3: {epub_path} ({len(chapters)} chapters, cover={cover_info})")


if __name__ == "__main__":
    main()
