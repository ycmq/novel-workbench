#!/usr/bin/env python3
"""
Stage 3 (Post-translation): Reconstruct readable Simplified Chinese TXT, optional
bilingual TXT, and a strict EPUB 3 (Google Play Books / EPUBCheck compatible) from
GalTransl translated JSON output files.
"""

import argparse
import datetime
import html
import json
import mimetypes
import re
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


DIALOGUE_START_CHARS = ("「", "『", "“", "‘", "（", "(", "—", "─", "―", "…", "#")
CN_QUOTE_MAP = str.maketrans({
    "「": "“",
    "」": "”",
    "『": "‘",
    "』": "’",
})
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
# XML 1.0 illegal control characters (causes Google Play Books / XML parsers to fail)
XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def sanitize_filename(name: str) -> str:
    cleaned = INVALID_FILENAME_RE.sub("_", name).strip().strip(".")
    return cleaned or "book_zh"


def xml_clean(text: str) -> str:
    return XML_ILLEGAL_RE.sub("", text)


def format_paragraph(text: str, indent: bool, quote_style: str) -> str:
    text = xml_clean(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    if quote_style == "cn":
        text = text.translate(CN_QUOTE_MAP)

    clean = text.lstrip("\u3000 \t")
    if not clean:
        return ""

    if indent and not clean.startswith(DIALOGUE_START_CHARS):
        return "\u3000\u3000" + clean
    return clean


def load_ordered_json_files(gt_output_dir: Path, manifest: dict | None) -> list[Path]:
    if manifest and manifest.get("files"):
        ordered = []
        for entry in manifest["files"]:
            p = gt_output_dir / entry["filename"]
            if p.exists():
                ordered.append(p)
            else:
                print(f"[WARN] Missing translated file listed in manifest: {p}", file=sys.stderr)
        if ordered:
            return ordered

    return sorted(
        [p for p in gt_output_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"],
        key=lambda p: natural_key(p.name),
    )


def extract_message(item: dict) -> str:
    msg = item.get("message")
    if msg is None:
        msg = item.get("post_zh_preview") or item.get("pre_zh") or ""
    msg = str(msg)
    name = item.get("name")
    if name:
        return f"{name}：{msg}"
    return msg


def find_cover_image(cover_arg: str, images_dir: Path | None) -> Path | None:
    if cover_arg:
        p = Path(cover_arg)
        if p.is_file():
            return p
        if images_dir and (images_dir / cover_arg).is_file():
            return images_dir / cover_arg
        print(f"[WARN] Specified cover image not found: {cover_arg}", file=sys.stderr)
        return None

    if images_dir and images_dir.is_dir():
        imgs = sorted(
            [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_key(p.name),
        )
        if imgs:
            return imgs[0]
    return None


def resolve_output_path(arg_val: str, default_dir: Path, title: str, ext: str) -> Path:
    """
    If arg_val is 'auto' or an existing directory (or ends with '/'), build
    `<dir>/<safe_title><ext>`. Otherwise treat arg_val as an explicit file path.
    """
    safe_title = sanitize_filename(title)
    if not arg_val or arg_val.lower() == "auto":
        return default_dir / f"{safe_title}{ext}"

    p = Path(arg_val)
    if arg_val.endswith(("/", "\\")) or p.is_dir() or not p.suffix:
        return p / f"{safe_title}{ext}"
    return p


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


def build_epub(
    epub_path: Path,
    title: str,
    author: str,
    sections: list[dict],
    images_dir: Path | None,
    cover_path: Path | None,
    illustrations_dir: Path | None = None,
    lang: str = "zh-CN",
):
    """
    Build a strict, EPUBCheck & Google Play Books compatible EPUB 3:
      - Required <meta property="dcterms:modified"> UTC timestamp
      - Proper EPUB 3 cover-image property + EPUB 2 <meta name="cover"> + cover.xhtml
      - Multi-file XHTML chapters (avoids single huge XHTML causing Play Books processing hang)
      - EPUB 3 nav.xhtml + EPUB 2 toc.ncx fallback
      - XML 1.0 control-char stripping & self-validation via ElementTree
    """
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
    xhtml_files: list[tuple[str, str]] = []  # (href, content)
    embedded_images: dict[str, tuple[str, str, Path]] = {}  # filename -> (id, mime, path)

    def register_image(img_path: Path, is_cover: bool = False) -> str:
        name = img_path.name
        if name in embedded_images:
            return embedded_images[name][0]
        mime, _ = mimetypes.guess_type(str(img_path))
        mime = mime or "image/png"
        img_id = "cover-image" if is_cover else f"img_{len(embedded_images) + 1}"
        embedded_images[name] = (img_id, mime, img_path)
        return img_id

    # 1. Cover page (uses first image in images_dir by default)
    cover_meta_tag = ""
    cover_filename: str | None = None
    if cover_path and cover_path.is_file():
        cover_filename = cover_path.name
        register_image(cover_path, is_cover=True)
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

    # 2. Split body into clean per-section XHTML files (avoids Play Books large-XHTML hang)
    play_order = 1
    for sec_idx, sec in enumerate(sections, start=1):
        sec_id = f"sec_{sec_idx:03d}"
        sec_href = f"{sec_id}.xhtml"
        sec_title = sec.get("title") or (safe_title if sec_idx == 1 else f"第 {sec_idx} 部分")

        body_parts = []
        if sec_idx == 1:
            body_parts.append(f"  <h1>{html.escape(safe_title)}</h1>")

        for el in sec["elements"]:
            if el["type"] == "illustration":
                page = el["page"]
                # Skip duplicating the cover image at the very start of section 1
                if sec_idx == 1 and cover_filename and page == cover_filename and el.get("is_leading"):
                    continue
                img_path = resolve_illustration_path(page, illustrations_dir, images_dir)
                if img_path is not None:
                    register_image(img_path, is_cover=False)
                    body_parts.append(
                        f'  <div class="illust"><img src="images/{html.escape(img_path.name)}" alt="{html.escape(img_path.name)}"/></div>'
                    )
                else:
                    body_parts.append(f'  <p class="illust-note">【插画：{html.escape(page)}】</p>')
            else:
                raw = xml_clean(el["raw_text"])
                cls = "dialogue" if raw.startswith(DIALOGUE_START_CHARS) else "body"
                body_parts.append(f'  <p class="{cls}">{html.escape(raw)}</p>')

        sec_xhtml = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{safe_lang}" lang="{safe_lang}">
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(sec_title)}</title>
  <link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body>
{chr(10).join(body_parts)}
</body>
</html>
"""
        validate_xml(sec_xhtml, f"OEBPS/{sec_href}")
        xhtml_files.append((sec_href, sec_xhtml))
        manifest_items.append(f'    <item id="{sec_id}" href="{sec_href}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'    <itemref idref="{sec_id}"/>')
        nav_li_items.append(f'      <li><a href="{sec_href}">{html.escape(sec_title)}</a></li>')
        ncx_navpoints.append(
            f"""    <navPoint id="navPoint-{play_order}" playOrder="{play_order}">
      <navLabel><text>{html.escape(sec_title)}</text></navLabel>
      <content src="{sec_href}"/>
    </navPoint>"""
        )
        play_order += 1

    # Add images to manifest (cover-image gets properties="cover-image")
    for fname, (img_id, mime, _) in embedded_images.items():
        extra_prop = ' properties="cover-image"' if img_id == "cover-image" else ""
        manifest_items.append(
            f'    <item id="{img_id}" href="images/{html.escape(fname)}" media-type="{mime}"{extra_prop}/>'
        )

    css = """body { font-family: serif; line-height: 1.8; margin: 1.2em; }
body.cover-page { margin: 0; padding: 0; text-align: center; }
div.cover-wrap { text-align: center; margin: 0; padding: 0; }
div.cover-wrap img { max-width: 100%; max-height: 100%; height: auto; }
h1 { text-align: center; margin-bottom: 1.5em; }
p.body { text-indent: 2em; margin: 0.45em 0; }
p.dialogue { text-indent: 0; margin: 0.45em 0; }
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
        # mimetype MUST be first and stored uncompressed per EPUB spec
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/style.css", css, compress_type=zipfile.ZIP_DEFLATED)
        for href, xhtml in xhtml_files:
            zf.writestr(f"OEBPS/{href}", xhtml, compress_type=zipfile.ZIP_DEFLATED)
        for fname, (_, _, img_path) in embedded_images.items():
            zf.write(img_path, arcname=f"OEBPS/images/{fname}", compress_type=zipfile.ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct readable Simplified Chinese TXT and Google Play Books compatible EPUB 3 from GalTransl JSON output."
    )
    parser.add_argument("--gt-output-dir", default="translation/output", help="Directory containing translated JSON files")
    parser.add_argument("--output", default="auto", help="Output Chinese TXT path, directory, or 'auto' (uses work/<title>.txt)")
    parser.add_argument("--manifest", default="work/manifest.json", help="Optional manifest.json from text_to_galtransl.py (for ordering & illustrations)")
    parser.add_argument("--gt-input-dir", default="", help="Optional original gt_input dir to also export bilingual TXT")
    parser.add_argument("--bilingual-output", default="", help="Output path, directory, or 'auto' for bilingual TXT (requires --gt-input-dir)")
    parser.add_argument("--no-indent", action="store_true", help="Do not add two full-width spaces (　　) to narrative paragraphs")
    parser.add_argument("--no-blank-line", action="store_true", help="Do not insert blank lines between paragraphs")
    parser.add_argument("--quote-style", choices=["keep", "cn"], default="keep", help="Keep Japanese 「」『』 quotes or convert to Chinese “”‘’")
    parser.add_argument("--epub", default="", help="Export EPUB 3: pass 'auto', a directory (e.g. 'work/'), or explicit .epub path; 'auto'/dir uses <title>.epub")
    parser.add_argument("--title", default="translated_book", help="Book title (also used as default filename for TXT & EPUB)")
    parser.add_argument("--author", default="Unknown", help="Author name for EPUB metadata")
    parser.add_argument("--lang", default="zh-CN", help="Target/EPUB language code (BCP 47, default: zh-CN)")
    parser.add_argument("--images-dir", default="", help="Original screenshots directory (used for cover & embedded illustrations)")
    parser.add_argument("--cover", default="", help="Explicit cover image path (defaults to the first image in --images-dir)")
    parser.add_argument(
        "--image-compress",
        choices=["jpeg", "png", "off"],
        default="jpeg",
        help="Compress embedded PNG/illustration images inside EPUB: 'jpeg' (recommended), 'png' (optimize PNG), or 'off' (raw)",
    )
    parser.add_argument("--image-quality", type=int, default=85, help="JPEG quality when --image-compress=jpeg (40-98, default: 85)")
    parser.add_argument("--image-max-dim", type=int, default=1600, help="Max image width/height in pixels for EPUB compression (0=keep original, default: 1600)")
    args = parser.parse_args()

    gt_output_dir = Path(args.gt_output_dir)
    if not gt_output_dir.is_dir():
        print(f"[ERROR] GalTransl output directory not found: {gt_output_dir}", file=sys.stderr)
        sys.exit(1)

    manifest = None
    manifest_path = Path(args.manifest) if args.manifest else None
    if manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    json_files = load_ordered_json_files(gt_output_dir, manifest)
    if not json_files:
        print(f"[ERROR] No translated .json files found in {gt_output_dir}", file=sys.stderr)
        sys.exit(1)

    # Map illustration placements by global paragraph index
    illust_after: dict[int, list[str]] = {}
    if manifest and manifest.get("illustrations"):
        for ill in manifest["illustrations"]:
            idx = int(ill.get("after_para_index", -1))
            illust_after.setdefault(idx, []).append(ill["page"])

    all_elements: list[dict] = []
    sections: list[dict] = []
    bilingual_pairs: list[tuple[str, str]] = []
    untranslated_files: list[tuple[str, float]] = []
    gt_input_dir = Path(args.gt_input_dir) if args.gt_input_dir else None

    leading_illusts = [
        {"type": "illustration", "page": page, "is_leading": True}
        for page in illust_after.get(-1, [])
    ]
    all_elements.extend(leading_illusts)

    global_para_idx = 0
    for file_idx, jf in enumerate(json_files, start=1):
        zh_items = json.loads(jf.read_text(encoding="utf-8"))
        jp_items = None
        if gt_input_dir and (gt_input_dir / jf.name).is_file():
            jp_items = json.loads((gt_input_dir / jf.name).read_text(encoding="utf-8"))

        # Untranslated Japanese check (skip when target language is Japanese)
        if not (args.lang or "").strip().lower().startswith("ja"):
            joined_text = "".join(extract_message(x) for x in zh_items)
            kana_ratio = len(KANA_RE.findall(joined_text)) / max(1, len(joined_text))
            if kana_ratio > 0.15:
                untranslated_files.append((jf.name, kana_ratio))

        sec_elements: list[dict] = list(leading_illusts) if file_idx == 1 else []
        for i, item in enumerate(zh_items):
            raw_zh = extract_message(item)
            formatted = format_paragraph(
                raw_zh,
                indent=not args.no_indent,
                quote_style=args.quote_style,
            )
            if formatted:
                clean_for_epub = (
                    xml_clean(raw_zh).translate(CN_QUOTE_MAP).strip()
                    if args.quote_style == "cn"
                    else xml_clean(raw_zh).strip()
                )
                el = {
                    "type": "para",
                    "text": formatted,
                    "raw_text": clean_for_epub.lstrip("\u3000 \t"),
                }
                all_elements.append(el)
                sec_elements.append(el)
                if jp_items is not None and i < len(jp_items):
                    bilingual_pairs.append((extract_message(jp_items[i]).strip(), formatted))

            for page in illust_after.get(global_para_idx, []):
                ill_el = {"type": "illustration", "page": page, "is_leading": False}
                all_elements.append(ill_el)
                sec_elements.append(ill_el)
            global_para_idx += 1

        sections.append({
            "title": f"第 {file_idx} 部分",
            "elements": sec_elements,
        })

    if untranslated_files:
        print("\n[WARN] 检测到以下 gt_output 文件仍包含大量日文假名（可能未翻译或放错了 gt_input 原文）：", file=sys.stderr)
        for fname, ratio in untranslated_files:
            print(f"  - {fname}: 假名占比 {ratio:.1%}", file=sys.stderr)
        print("", file=sys.stderr)

    # Resolve output paths using --title automatically when set to 'auto' or a directory
    manifest_dir = Path(args.manifest).parent if args.manifest else Path("work")
    default_work_dir = manifest_dir if str(manifest_dir) not in ("", ".") else Path("work")
    out_path = resolve_output_path(args.output, default_work_dir, args.title, ".txt")

    sep = "\n\n" if not args.no_blank_line else "\n"
    txt_blocks = []
    for el in all_elements:
        if el["type"] == "illustration":
            txt_blocks.append(f"【插画：{el['page']}】")
        else:
            txt_blocks.append(el["text"])

    txt_content = sep.join(txt_blocks) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt_content, encoding="utf-8")
    print(f"[DONE] Reconstructed Chinese TXT: {out_path} ({global_para_idx} paragraphs, {len(json_files)} JSON files)")

    if args.bilingual_output and bilingual_pairs:
        bi_path = resolve_output_path(args.bilingual_output, out_path.parent, f"{args.title}_bilingual", ".txt")
        bi_path.parent.mkdir(parents=True, exist_ok=True)
        bi_blocks = [f"JP: {jp}\nZH: {zh}" for jp, zh in bilingual_pairs]
        bi_path.write_text("\n\n".join(bi_blocks) + "\n", encoding="utf-8")
        print(f"[DONE] Bilingual TXT: {bi_path}")

    if args.epub:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import txt_to_epub

        epub_path = resolve_output_path(args.epub, out_path.parent, args.title, ".epub")
        images_dir = Path(args.images_dir) if args.images_dir else None
        illustrations_dir: Path | None = None
        if manifest and manifest.get("illustrations_dir"):
            cand_dir = Path(str(manifest["illustrations_dir"]))
            if cand_dir.is_dir():
                illustrations_dir = cand_dir
        if illustrations_dir is None and (default_work_dir / "illustrations").is_dir():
            illustrations_dir = default_work_dir / "illustrations"
        cover_path = txt_to_epub.find_cover_image(args.cover, images_dir)
        bi_text_for_toc = (
            "\n\n".join(f"JP: {jp}\nZH: {zh}" for jp, zh in bilingual_pairs) + "\n"
            if bilingual_pairs
            else ""
        )
        chapters, report = txt_to_epub.parse_txt_into_chapters(
            raw_text=txt_content,
            title=args.title,
            auto_toc=True,
            detect_short_headings=False,
            drop_printed_toc=False,
            bilingual_text=bi_text_for_toc,
        )
        txt_to_epub.build_epub(
            epub_path,
            args.title,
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
        print(
            f"[DONE] Exported EPUB 3: {epub_path} "
            f"({len(chapters)} chapters, matched_toc={report['matched_count']}/{len(report['toc_titles'])}, cover={cover_info})"
        )


if __name__ == "__main__":
    main()
