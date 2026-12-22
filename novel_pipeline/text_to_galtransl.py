#!/usr/bin/env python3
"""
Stage 2: Clean OCR output, merge both intra-page and cross-page broken lines into
complete logical paragraphs, split glued dialogue+narration lines (to prevent
GalTransl's dialogue-quote wrapper from producing 「“...”narration」), and export:
  1. Full clean Japanese TXT (for glossary / GPT-dict extraction)
  2. GalTransl native JSON files ([{"message": "..."}, ...])
  3. manifest.json & merge_audit.log
"""

import argparse
import json
import re
import sys
from pathlib import Path

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# Characters that indicate a sentence/dialogue line is complete
SENTENCE_END_CHARS = ("。", "」", "』", "！", "？", "…", "!", "?")

# Characters that indicate a new paragraph or dialogue start
NEW_PARA_START_CHARS = ("\u3000", "「", "『")

# Particles / punctuation that typically follow an inline quoted term inside narration
# (e.g. 「ナイキ」という言葉 / 「ばか」と言った), so we must NOT split after 」 here
INLINE_QUOTE_FOLLOW_CHARS = set("とっのをがはにでもやか、。！？!?)）」』・…—─―")

# Isolated page number lines like "12", "- 12 -", "— 12 —", "０１２"
PAGE_NUM_LINE_RE = re.compile(r"^[\s\-—―_=・·]*[0-9０-９]{1,4}[\s\-—―_=・·]*$")

# Inline or full-line illustration tags:
#   [ILLUSTRATION]
#   [ILLUSTRATION: 180, 130, 960, 915]
#   [ILLUSTRATION: [180, 130, 960, 915]]
ILLUST_TAG_INLINE_RE = re.compile(
    r"[\[\【]\s*ILLUSTRATION(?:\s*[:：]\s*[\[\(]?\s*"
    r"(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)"
    r"\s*[\]\)]?)?\s*[\]\】]",
    flags=re.IGNORECASE,
)


def normalize_bbox(coords: tuple[float, float, float, float]) -> list[int] | None:
    """Normalize (x1, y1, x2, y2) to 0..1000 integer bounds, or return None if invalid."""
    vals = [float(v) for v in coords]
    if max(vals) <= 1.0 and max(vals) > 0.0:
        vals = [v * 1000.0 for v in vals]
    x1, y1, x2, y2 = [max(0, min(1000, int(round(v)))) for v in vals]
    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return None
    return [x1, y1, x2, y2]


def split_line_with_illustration_tags(line: str) -> list[dict]:
    """
    Split a single OCR line into ordered text and illustration tokens.
    Returns items of {"type": "text", "text": str} or {"type": "illustration", "bbox": list[int] | None}.
    """
    matches = list(ILLUST_TAG_INLINE_RE.finditer(line))
    if not matches:
        return [{"type": "text", "text": line}]

    tokens: list[dict] = []
    pos = 0
    for m in matches:
        before = line[pos : m.start()].rstrip()
        if before.strip():
            tokens.append({"type": "text", "text": before})
        bbox = None
        if m.group(1) is not None:
            bbox = normalize_bbox((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
        tokens.append({"type": "illustration", "bbox": bbox})
        pos = m.end()
    after = line[pos:].rstrip()
    if after.strip():
        tokens.append({"type": "text", "text": after})
    return tokens


def load_ocr_metadata(input_path: Path) -> dict:
    """Return the 'meta' dict from ocr_pages.json if present, else {}."""
    if not input_path.is_file() or input_path.suffix.lower() == ".txt":
        return {}
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(raw, dict) and isinstance(raw.get("meta"), dict):
        return raw["meta"]
    return {}


def compute_crop_pixel_box(
    img_w: int,
    img_h: int,
    bbox: list[int],
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> tuple[int, int, int, int] | None:
    """
    Map normalized 0..1000 bbox [x1, y1, x2, y2] into pixel coordinates on the original image,
    accounting for any OCR-stage crop_margins (top, bottom, left, right).
    Returns None if the resulting box is too small or covers >= 96% of the full image.
    """
    if img_w <= 0 or img_h <= 0 or len(bbox) != 4:
        return None
    top, bottom, left, right = crop_margins
    roi_x1 = int(img_w * left)
    roi_y1 = int(img_h * top)
    roi_x2 = int(img_w * (1.0 - right))
    roi_y2 = int(img_h * (1.0 - bottom))
    roi_w = roi_x2 - roi_x1
    roi_h = roi_y2 - roi_y1
    if roi_w <= 0 or roi_h <= 0:
        return None

    x1, y1, x2, y2 = bbox
    px1 = max(0, min(img_w, roi_x1 + int(round(roi_w * (x1 / 1000.0)))))
    py1 = max(0, min(img_h, roi_y1 + int(round(roi_h * (y1 / 1000.0)))))
    px2 = max(0, min(img_w, roi_x1 + int(round(roi_w * (x2 / 1000.0)))))
    py2 = max(0, min(img_h, roi_y1 + int(round(roi_h * (y2 / 1000.0)))))

    box_w = px2 - px1
    box_h = py2 - py1
    if box_w < 32 or box_h < 32:
        return None
    if (box_w * box_h) / float(img_w * img_h) >= 0.96:
        return None
    return (px1, py1, px2, py2)


def materialize_cropped_illustrations(
    illustrations: list[dict],
    images_dir: Path | None,
    output_dir: Path,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> tuple[list[dict], int]:
    """
    Crop illustrations that have a valid bbox from source screenshots in `images_dir`
    into `output_dir`, returning updated illustration records and the number of cropped files.
    Gracefully falls back to the original page filename when Pillow is unavailable or
    the bbox is missing/invalid/full-page.
    """
    if not illustrations:
        return [], 0

    has_any_bbox = any(ill.get("bbox") for ill in illustrations)
    if has_any_bbox and not HAS_PIL:
        print(
            "[WARN] Pillow (PIL) is not installed; skipping illustration bbox cropping and "
            "falling back to full page images. Install with: pip install pillow",
            file=sys.stderr,
        )
        return [dict(ill) for ill in illustrations], 0

    per_page_counter: dict[str, int] = {}
    result: list[dict] = []
    cropped_count = 0

    for ill in illustrations:
        rec = dict(ill)
        bbox = rec.get("bbox")
        page = rec["page"]
        if not bbox or not images_dir or not HAS_PIL:
            result.append(rec)
            continue

        src_path = images_dir / page
        if not src_path.is_file():
            result.append(rec)
            continue

        try:
            with Image.open(src_path) as img:
                w, h = img.size
                px_box = compute_crop_pixel_box(w, h, bbox, crop_margins=crop_margins)
                if px_box is None:
                    result.append(rec)
                    continue
                cropped = img.crop(px_box)
                output_dir.mkdir(parents=True, exist_ok=True)
                idx = per_page_counter.get(page, 0) + 1
                per_page_counter[page] = idx
                crop_name = f"{Path(page).stem}_illust{idx}.png"
                cropped.save(output_dir / crop_name, format="PNG")
                rec["source_page"] = page
                rec["page"] = crop_name
                cropped_count += 1
        except Exception as exc:
            print(f"[WARN] Failed to crop illustration from {page}: {exc}", file=sys.stderr)

        result.append(rec)

    return result, cropped_count


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def collect_ocr_input_warnings(input_path: Path) -> list[str]:
    """Inspect ocr_pages.json for missing, failed, empty, or quality-flagged pages."""
    if not input_path.is_file() or input_path.suffix.lower() != ".json":
        return []
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not (isinstance(raw, dict) and isinstance(raw.get("pages"), dict)):
        return []

    pages_map = raw["pages"]
    order = raw.get("meta", {}).get("page_order")
    if not isinstance(order, list) or not order:
        order = sorted(pages_map.keys(), key=natural_key)

    warnings: list[str] = []
    for name in order:
        entry = pages_map.get(name)
        if not isinstance(entry, dict):
            warnings.append(f"[WARN:OCR] {name} is listed in page_order but missing from pages")
            continue
        status = str(entry.get("status") or "ok")
        text = str(entry.get("text") or "")
        is_illust = bool(entry.get("is_illustration")) or text.strip() == "[ILLUSTRATION]"
        issues = entry.get("issues") if isinstance(entry.get("issues"), list) else []
        if status != "ok":
            reason = str(entry.get("error") or "")
            if not reason and issues:
                reason = "; ".join(
                    f"[{iss.get('category', 'ocr')}:{iss.get('code', 'issue')}] {iss.get('detail', '')}"
                    for iss in issues
                    if isinstance(iss, dict)
                )
            warnings.append(f"[WARN:OCR] {name} (status={status}): {reason or 'OCR failed'}")
        elif not is_illust and not text.strip():
            warnings.append(f"[WARN:OCR] {name} (status=ok): empty OCR text on non-illustration page")
        elif issues:
            reason = "; ".join(
                f"[{iss.get('category', 'ocr')}:{iss.get('code', 'issue')}] {iss.get('detail', '')}"
                for iss in issues
                if isinstance(iss, dict)
            )
            warnings.append(f"[WARN:OCR] {name} has recorded OCR issues: {reason}")
    return warnings


def load_ocr_pages(input_path: Path) -> list[dict]:
    """Load ordered page dicts from ocr_pages.json, a single .txt file, or a folder of .txt files."""
    if input_path.is_dir():
        txt_files = sorted(
            [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
            key=lambda p: natural_key(p.name),
        )
        pages = []
        for p in txt_files:
            text = p.read_text(encoding="utf-8")
            is_illust = text.strip() == "[ILLUSTRATION]"
            pages.append({"page": p.name, "text": text, "is_illustration": is_illust})
        return pages

    if input_path.suffix.lower() == ".txt":
        text = input_path.read_text(encoding="utf-8")
        return [{"page": input_path.name, "text": text, "is_illustration": False}]

    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "pages" in raw and isinstance(raw["pages"], dict):
        order = raw.get("meta", {}).get("page_order")
        if not order:
            order = sorted(raw["pages"].keys(), key=natural_key)
        pages = []
        for name in order:
            entry = raw["pages"].get(name)
            if not entry:
                continue
            text = entry.get("text", "")
            is_illust = bool(entry.get("is_illustration")) or text.strip() == "[ILLUSTRATION]"
            pages.append({"page": name, "text": text, "is_illustration": is_illust})
        return pages

    if isinstance(raw, dict):
        return [
            {
                "page": k,
                "text": str(v),
                "is_illustration": str(v).strip() == "[ILLUSTRATION]",
            }
            for k, v in sorted(raw.items(), key=lambda kv: natural_key(kv[0]))
        ]

    if isinstance(raw, list):
        return raw

    raise ValueError(f"Unsupported OCR input format in {input_path}")


def clean_page_lines(text: str, drop_page_numbers: bool = True) -> list[str]:
    """Normalize line endings and return non-empty lines while preserving leading full-width spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if drop_page_numbers and PAGE_NUM_LINE_RE.match(line.strip()):
            continue
        lines.append(line)
    return lines


def get_unclosed_quote_pair(text: str) -> tuple[str, str] | None:
    """
    Check whether the trailing open quote in `text` is unclosed.
    Uses last-occurrence position (rfind) instead of global count so an earlier
    OCR typo cannot poison later text.
    """
    last_open_c = text.rfind("「")
    last_close_c = text.rfind("」")
    if last_open_c > last_close_c:
        return ("「", "」")

    last_open_d = text.rfind("『")
    last_close_d = text.rfind("』")
    if last_open_d > last_close_d:
        return ("『", "』")

    return None


def has_matching_close_ahead(
    upcoming_lines: list[str],
    open_q: str,
    close_q: str,
    lookahead: int = 5,
) -> bool:
    """
    Bounded lookahead to confirm an unclosed quote is genuinely multi-line rather
    than a missing closing quote from OCR.
    Returns True only if `close_q` appears within the next `lookahead` lines
    BEFORE hitting a new paragraph indent (\u3000) or a new `open_q`.
    """
    for line in upcoming_lines[:lookahead]:
        if line is None:  # Illustration / hard boundary
            return False
        s = line.lstrip(" \t")
        if not s:
            return False
        if s.startswith("\u3000") or s.startswith(open_q):
            return False
        pos_close = s.find(close_q)
        pos_open = s.find(open_q)
        if pos_close != -1 and (pos_open == -1 or pos_close < pos_open):
            return True
        if pos_open != -1:
            return False
    return False


def should_merge_lines(
    prev_line: str,
    next_line: str,
    upcoming_lines: list[str],
    merged_count: int,
    max_merge_lines: int,
) -> tuple[bool, str]:
    """
    Determine whether prev_line and next_line belong to the same logical paragraph.
    Returns (should_merge, reason).
    """
    prev_trimmed = prev_line.rstrip()
    if not prev_trimmed or not next_line:
        return (False, "")

    if max_merge_lines > 0 and merged_count >= max_merge_lines:
        return (False, "max_merge_lines_reached")

    next_lstrip_ascii = next_line.lstrip(" \t")
    if not next_lstrip_ascii:
        return (False, "")

    # Hard paragraph boundaries: never merge into a full-width indented line or a new opening quote
    if next_lstrip_ascii.startswith(NEW_PARA_START_CHARS):
        return (False, "")

    # Case 1: Previous line does not end with sentence-ending punctuation -> broken sentence/word
    if not prev_trimmed.endswith(SENTENCE_END_CHARS):
        return (True, "no_sentence_end")

    # Case 2: Previous line ended with 。/！/？ etc., but has an unclosed quote.
    # Only merge if bounded lookahead confirms a matching closing quote appears soon
    # (prevents a single OCR-dropped 」 from swallowing the entire rest of the book!).
    unclosed = get_unclosed_quote_pair(prev_trimmed)
    if unclosed is not None:
        open_q, close_q = unclosed
        if has_matching_close_ahead(upcoming_lines, open_q, close_q, lookahead=5):
            return (True, f"unclosed_quote:{open_q}{close_q}")
        return (False, f"orphan_open_quote:{open_q}")

    return (False, "")


def split_glued_dialogue_narration(para: str) -> list[str]:
    """
    Split glued dialogue + narration lines so GalTransl's dialogue-quote recovery
    does not wrap narration inside 「...」 (causing 「“...”narration」).

    Handles:
      - 「台词」旁白... -> ["「台词」", "旁白..."] (only when char after 」 is not a quote particle like と/の/を/、/。)
      - 旁白。「台词」... -> ["旁白。", "「台词」..."]
    Preserves inline quotes like: 彼は「ばか」と言った。 / 「ナイキ」という言葉
    """
    results: list[str] = []
    remaining = para.strip()

    while remaining:
        # Case 1: Starts with 「...」 or 『...』 followed immediately by narration
        # Note: Japanese uses 『』 (not 「」) for nested quotes inside 「」, so the
        # first matching close_q closes the opening quote even if OCR inserted a stray 「.
        if remaining[0] in ("「", "『"):
            open_q = remaining[0]
            close_q = "」" if open_q == "「" else "』"
            close_idx = remaining.find(close_q, 1)

            if close_idx != -1 and close_idx < len(remaining) - 1:
                rest = remaining[close_idx + 1 :].lstrip("\u3000 \t")
                if rest and rest[0] not in INLINE_QUOTE_FOLLOW_CHARS:
                    results.append(remaining[: close_idx + 1].strip())
                    remaining = rest
                    continue

        # Case 2: Narration ending with 。/！/？ immediately followed by 「/『
        split_pos = -1
        depth_corner = 0
        depth_double = 0
        for i, ch in enumerate(remaining):
            if ch == "「":
                if depth_corner == 0 and depth_double == 0 and i > 0 and remaining[i - 1] in ("。", "！", "？", "!", "?"):
                    split_pos = i
                    break
                depth_corner += 1
            elif ch == "」":
                depth_corner = max(0, depth_corner - 1)
            elif ch == "『":
                if depth_corner == 0 and depth_double == 0 and i > 0 and remaining[i - 1] in ("。", "！", "？", "!", "?"):
                    split_pos = i
                    break
                depth_double += 1
            elif ch == "』":
                depth_double = max(0, depth_double - 1)

        if split_pos != -1:
            head = remaining[:split_pos].strip()
            tail = remaining[split_pos:].strip()
            if head:
                results.append(head)
            remaining = tail
            continue

        results.append(remaining)
        break

    return results


def merge_pages_into_paragraphs(
    pages: list[dict],
    drop_page_numbers: bool = True,
    strip_leading_indent: bool = True,
    merge_intra_page: bool = True,
    split_inline_dialogue: bool = True,
    max_merge_lines: int = 12,
) -> tuple[list[dict], list[dict], list[str]]:
    """
    Returns:
      - paragraphs: list of {"text": str, "source_pages": [str, ...]}
      - illustrations: list of {"after_para_index": int, "page": str}
      - merge_logs: audit log lines for every merge/split/warning
    """
    # Flatten into a stream of line tokens (with None sentinel for illustrations)
    # so we can do bounded lookahead across page boundaries cleanly.
    stream: list[dict] = []
    for page_obj in pages:
        page_name = page_obj["page"]
        page_text = page_obj.get("text", "")
        if page_obj.get("is_illustration"):
            found_any = False
            for raw_line in clean_page_lines(page_text, drop_page_numbers=False):
                for tok in split_line_with_illustration_tags(raw_line):
                    if tok["type"] == "illustration":
                        stream.append({
                            "type": "illustration",
                            "page": page_name,
                            "bbox": tok["bbox"],
                            "line": None,
                        })
                        found_any = True
            if not found_any:
                stream.append({
                    "type": "illustration",
                    "page": page_name,
                    "bbox": None,
                    "line": None,
                })
            continue
        lines = clean_page_lines(page_text, drop_page_numbers=drop_page_numbers)
        emitted_text_on_page = False
        for line in lines:
            for tok in split_line_with_illustration_tags(line):
                if tok["type"] == "illustration":
                    stream.append({
                        "type": "illustration",
                        "page": page_name,
                        "bbox": tok["bbox"],
                        "line": None,
                    })
                else:
                    stream.append({
                        "type": "line",
                        "page": page_name,
                        "line": tok["text"],
                        "is_page_first": not emitted_text_on_page,
                    })
                    emitted_text_on_page = True

    raw_paragraphs: list[dict] = []
    illustrations: list[dict] = []
    merge_logs: list[str] = []

    prev_page_name: str | None = None
    prev_was_illustration = False

    for idx, token in enumerate(stream):
        page_name = token["page"]
        if token["type"] == "illustration":
            ill_entry: dict = {
                "after_raw_index": len(raw_paragraphs) - 1,
                "page": page_name,
            }
            if token.get("bbox") is not None:
                ill_entry["bbox"] = token["bbox"]
            illustrations.append(ill_entry)
            prev_was_illustration = True
            prev_page_name = page_name
            continue

        next_raw = token["line"]
        is_cross_page = token["is_page_first"]
        can_merge = bool(raw_paragraphs) and not prev_was_illustration

        if can_merge and (is_cross_page or merge_intra_page):
            prev_entry = raw_paragraphs[-1]
            prev_raw = prev_entry["raw_text"]
            upcoming = [t["line"] for t in stream[idx : idx + 6]]
            do_merge, reason = should_merge_lines(
                prev_raw,
                next_raw,
                upcoming_lines=upcoming,
                merged_count=prev_entry["merged_count"],
                max_merge_lines=max_merge_lines,
            )
            if do_merge:
                merged_raw = prev_raw.rstrip() + next_raw.lstrip()
                kind = "CROSS-PAGE" if is_cross_page else "INTRA-PAGE"
                src_label = f"{prev_page_name} -> {page_name}" if is_cross_page else page_name
                merge_logs.append(
                    f"[MERGE:{kind}:{reason}] {src_label}\n"
                    f"  PREV: {prev_raw}\n"
                    f"  NEXT: {next_raw}\n"
                    f"  JOIN: {merged_raw}\n"
                )
                prev_entry["raw_text"] = merged_raw
                prev_entry["merged_count"] += 1
                if page_name not in prev_entry["source_pages"]:
                    prev_entry["source_pages"].append(page_name)
                prev_was_illustration = False
                prev_page_name = page_name
                continue
            elif reason.startswith("orphan_open_quote") or reason == "max_merge_lines_reached":
                merge_logs.append(
                    f"[WARN:{reason}] {page_name} (stopped runaway merge)\n"
                    f"  PREV: {prev_raw}\n"
                    f"  NEXT: {next_raw}\n"
                )

        raw_paragraphs.append({
            "raw_text": next_raw,
            "source_pages": [page_name],
            "merged_count": 1,
        })
        prev_was_illustration = False
        prev_page_name = page_name

    # Post-process paragraphs and remap illustration anchors
    final_paragraphs: list[dict] = []
    raw_to_final_end: dict[int, int] = {-1: -1}

    for raw_idx, p in enumerate(raw_paragraphs):
        txt = p["raw_text"]
        if strip_leading_indent:
            txt = txt.lstrip("\u3000 \t")
        txt = txt.rstrip()
        if not txt:
            raw_to_final_end[raw_idx] = len(final_paragraphs) - 1
            continue

        pieces = split_glued_dialogue_narration(txt) if split_inline_dialogue else [txt]
        if len(pieces) > 1:
            merge_logs.append(
                f"[SPLIT:DIALOGUE] {','.join(p['source_pages'])}\n"
                f"  ORIG: {txt}\n"
                + "".join(f"  PART: {pc}\n" for pc in pieces)
            )
        for pc in pieces:
            if pc:
                final_paragraphs.append({
                    "text": pc,
                    "source_pages": p["source_pages"],
                })
        raw_to_final_end[raw_idx] = len(final_paragraphs) - 1

    final_illustrations: list[dict] = []
    for ill in illustrations:
        rec: dict = {
            "after_para_index": raw_to_final_end.get(ill["after_raw_index"], -1),
            "page": ill["page"],
        }
        if ill.get("bbox") is not None:
            rec["bbox"] = ill["bbox"]
        final_illustrations.append(rec)

    return final_paragraphs, final_illustrations, merge_logs


def split_paragraphs(
    paragraphs: list[dict],
    max_paras_per_file: int,
    chapter_regex: str,
) -> list[list[tuple[int, dict]]]:
    """Split indexed paragraphs into chunks by chapter regex and/or max_paras_per_file."""
    indexed = list(enumerate(paragraphs))
    if not indexed:
        return []

    raw_groups: list[list[tuple[int, dict]]] = []
    if chapter_regex:
        pat = re.compile(chapter_regex)
        cur: list[tuple[int, dict]] = []
        for idx, p in indexed:
            if cur and pat.search(p["text"]):
                raw_groups.append(cur)
                cur = []
            cur.append((idx, p))
        if cur:
            raw_groups.append(cur)
    else:
        raw_groups = [indexed]

    if max_paras_per_file <= 0:
        return raw_groups

    chunks: list[list[tuple[int, dict]]] = []
    for grp in raw_groups:
        for i in range(0, len(grp), max_paras_per_file):
            chunks.append(grp[i : i + max_paras_per_file])
    return chunks


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: Merge intra-page & cross-page lines, split glued dialogue/narration, and export JP TXT + GalTransl JSONs."
    )
    parser.add_argument("--input", default="work/ocr_pages.json", help="Path to ocr_pages.json, a raw .txt file, or a folder of page .txt files")
    parser.add_argument("--jp-txt", default="work/book_jp_clean.txt", help="Output clean full-book Japanese TXT (for glossary extraction)")
    parser.add_argument("--gt-input-dir", default="galtransl_project/gt_input", help="Output directory for GalTransl native JSON files")
    parser.add_argument("--manifest", default="work/manifest.json", help="Output manifest JSON for reconstruction")
    parser.add_argument("--merge-log", default="work/merge_audit.log", help="Output audit log of all merges, warnings, and dialogue splits")
    parser.add_argument("--max-paras", type=int, default=150, help="Max paragraphs per GalTransl JSON file (0 = single file)")
    parser.add_argument("--max-merge-lines", type=int, default=12, help="Safety cap on how many raw lines can be merged into one paragraph")
    parser.add_argument("--chapter-regex", default="", help="Optional regex to split files on chapter headings")
    parser.add_argument("--cross-page-only", action="store_true", help="Only merge across page boundaries (disable intra-page hard-break merging)")
    parser.add_argument("--no-split-inline-dialogue", action="store_true", help="Do not split glued 「dialogue」+narration into separate lines")
    parser.add_argument("--keep-indent", action="store_true", help="Keep leading full-width spaces (\\u3000) inside GalTransl message strings")
    parser.add_argument("--keep-page-numbers", action="store_true", help="Do not strip isolated numeric page-number lines")
    parser.add_argument("--prefix", default="part_", help="Filename prefix for split JSON files (default: part_001.json)")
    parser.add_argument("--images-dir", default="", help="Optional screenshots dir for cropping inline illustration bboxes (defaults to ocr_pages.json meta.input_dir)")
    parser.add_argument("--illustrations-dir", default="", help="Output directory for cropped illustrations (defaults to <manifest_dir>/illustrations)")
    parser.add_argument("--no-crop-illustrations", action="store_true", help="Disable automatic cropping of [ILLUSTRATION: x1,y1,x2,y2] regions")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    ocr_meta = load_ocr_metadata(input_path)
    ocr_warnings = collect_ocr_input_warnings(input_path)
    if ocr_warnings:
        print(
            f"[WARN] Detected {len(ocr_warnings)} OCR warning(s) in {input_path} "
            "(consider re-running ocr_extract.py --retry-failed before translating):",
            file=sys.stderr,
        )
        for wline in ocr_warnings[:20]:
            print(f"  {wline}", file=sys.stderr)
        if len(ocr_warnings) > 20:
            print(f"  ... and {len(ocr_warnings) - 20} more (see merge_audit.log)", file=sys.stderr)
    pages = load_ocr_pages(input_path)
    paragraphs, illustrations, merge_logs = merge_pages_into_paragraphs(
        pages,
        drop_page_numbers=not args.keep_page_numbers,
        strip_leading_indent=not args.keep_indent,
        merge_intra_page=not args.cross_page_only,
        split_inline_dialogue=not args.no_split_inline_dialogue,
        max_merge_lines=args.max_merge_lines,
    )
    if ocr_warnings:
        merge_logs = [f"{w}\n" for w in ocr_warnings] + merge_logs

    if not paragraphs:
        print("[ERROR] No paragraphs extracted after cleaning.", file=sys.stderr)
        sys.exit(1)

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    illust_dir = Path(args.illustrations_dir) if args.illustrations_dir else (manifest_path.parent / "illustrations")
    cropped_count = 0
    if not args.no_crop_illustrations and any(ill.get("bbox") for ill in illustrations):
        images_dir_str = args.images_dir or str(ocr_meta.get("input_dir") or "")
        images_dir = Path(images_dir_str) if images_dir_str else None
        raw_margins = ocr_meta.get("crop_margins") or [0.0, 0.0, 0.0, 0.0]
        crop_margins = (
            tuple(float(v) for v in raw_margins)
            if isinstance(raw_margins, list) and len(raw_margins) == 4
            else (0.0, 0.0, 0.0, 0.0)
        )
        illustrations, cropped_count = materialize_cropped_illustrations(
            illustrations,
            images_dir=images_dir,
            output_dir=illust_dir,
            crop_margins=crop_margins,
        )

    # 1. Write full clean Japanese TXT (for Stage 3 glossary extraction)
    jp_txt_path = Path(args.jp_txt)
    jp_txt_path.parent.mkdir(parents=True, exist_ok=True)
    jp_txt_path.write_text("\n\n".join(p["text"] for p in paragraphs) + "\n", encoding="utf-8")

    # 2. Write GalTransl native JSON files
    gt_dir = Path(args.gt_input_dir)
    gt_dir.mkdir(parents=True, exist_ok=True)
    for old_f in gt_dir.glob(f"{args.prefix}*.json"):
        old_f.unlink()

    chunks = split_paragraphs(paragraphs, args.max_paras, args.chapter_regex)
    manifest_files = []
    for file_idx, chunk in enumerate(chunks, start=1):
        fname = f"{args.prefix}{file_idx:03d}.json"
        gt_items = [{"message": p["text"]} for _, p in chunk]
        (gt_dir / fname).write_text(
            json.dumps(gt_items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest_files.append({
            "filename": fname,
            "start_para_index": chunk[0][0],
            "end_para_index": chunk[-1][0],
            "count": len(chunk),
        })

    # 3. Write manifest.json & merge_audit.log
    manifest = {
        "source_ocr": str(input_path.resolve()),
        "total_pages": len(pages),
        "total_paragraphs": len(paragraphs),
        "audit_events": len(merge_logs),
        "illustrations": illustrations,
        "files": manifest_files,
    }
    if cropped_count > 0:
        manifest["illustrations_dir"] = str(illust_dir.resolve())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    merge_log_path = Path(args.merge_log)
    merge_log_path.parent.mkdir(parents=True, exist_ok=True)
    merge_log_path.write_text(
        "\n".join(merge_logs) if merge_logs else "(No merges or dialogue splits triggered)\n",
        encoding="utf-8",
    )

    print(
        f"[DONE] Pages: {len(pages)} | Paragraphs: {len(paragraphs)} | "
        f"Events: {len(merge_logs)} | Illustrations: {len(illustrations)}"
    )
    print(f"  Clean JP TXT   : {jp_txt_path}")
    print(f"  GalTransl JSON : {gt_dir} ({len(manifest_files)} files)")
    print(f"  Manifest       : {manifest_path}")
    print(f"  Merge audit log: {merge_log_path}")


if __name__ == "__main__":
    main()
