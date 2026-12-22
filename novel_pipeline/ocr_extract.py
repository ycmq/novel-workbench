#!/usr/bin/env python3
"""
Stage 1: Batch OCR extraction for book and document screenshots.

Supports OpenAI-compatible vision endpoints (vLLM, llama.cpp, Ollama, cloud gateways)
and Google Gemini REST API (`generateContent`), with optional automatic double-page
spread splitting (right-to-left or left-to-right, blank-half skipping, cross-gutter
artwork protection, and illustration bbox remapping), adaptive reasoning/thinking
control, checkpoint resume, concurrency, automatic OCR failure detection, adaptive
retry, and full-book checkpoint auditing.
"""

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import mimetypes
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


DEFAULT_SYSTEM_PROMPT = (
    "You are a high-precision book and document OCR engine. "
    "Transcribe only the body text accurately in its original language without translating, summarizing, or explaining."
)

DEFAULT_USER_PROMPT = """请识别图片中的书籍或文档正文，严格遵守以下规则：
1. 若页面为竖排文本，严格按照从右到左、从上到下的阅读顺序输出；若页面为横排，则按从左到右、从上到下输出。
2. 忽略注音/振假名（ルビ）、页眉书名、页码、装饰线与无关符号。
3. 按“逻辑自然段”输出：只把同一自然段内的排版折行拼成一整行，保留独立段落、短句独白与对话之间的换行及原有引号/缩进，不要把多个独立短段强行合并。
4. 只输出原文正文，不要翻译、不要总结、不要加任何说明或 Markdown 代码块。
5. 插画与图表处理：
   - 如果整页是纯插画、空白页或整页地图/示意图（图内的地名、图例、编号说明不要当正文识别），请只输出：[ILLUSTRATION]
   - 如果页面同时包含正文和插画/图表（图文混排或双页半图半字），请按阅读顺序在正文对应位置单独输出一行：[ILLUSTRATION: x1, y1, x2, y2]，其中 x1, y1, x2, y2 为插画区域的归一化边界框坐标（0~1000 整数，左上角到右下角），不要把插画或图表内部的标注文字识别成正文。
   - 如果是带章节标题文字的扉页插画，先输出章节标题文字，再另起一行输出 [ILLUSTRATION: x1, y1, x2, y2]（整页扉页则直接输出 [ILLUSTRATION]）。"""


GEMINI_DEFAULT_API_BASE = "https://generativelanguage.googleapis.com"
OPENAI_DEFAULT_API_BASE = "http://127.0.0.1:8080/v1"
GEMINI_DEFAULT_OCR_MODEL = "gemini-3.8-flash"
OPENAI_DEFAULT_OCR_MODEL = "qwen3.8-27b"

OCR_PROVIDERS = ("openai", "gemini")
OCR_THINKING_CHOICES = ("off", "low", "medium", "high", "xhigh", "server")
OCR_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
SPREAD_SPLIT_MODES = ("off", "auto", "always")
SPREAD_DIRECTIONS = ("rtl", "ltr")


def normalize_ocr_provider(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val in ("gemini", "google", "google-gemini"):
        return "gemini"
    return "openai"


def normalize_ocr_thinking(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val == "on":
        return "low"
    if val in ("none", "disabled", "false", "0"):
        return "off"
    if val in OCR_THINKING_CHOICES:
        return val
    return "off"


def normalize_spread_split_mode(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val in ("auto", "always", "off"):
        return val
    if val in ("true", "1", "yes", "on"):
        return "auto"
    return "off"


def normalize_spread_direction(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val in ("ltr", "left-to-right", "left_to_right"):
        return "ltr"
    return "rtl"


def get_ocr_prompts(source_lang: str = "auto") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) tailored to source_lang ('auto' for language-agnostic)."""
    raw = str(source_lang or "").strip()
    if not raw or raw.lower() in ("auto", "detect", "auto-detect"):
        return DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT
    sys_p = (
        f"You are a high-precision book and document OCR engine for {raw} text. "
        f"Transcribe only the {raw} body text accurately in its original language without translating, summarizing, or explaining."
    )
    user_p = f"{DEFAULT_USER_PROMPT}\n6. 原文语言：{raw}（请保持原语言转录，切勿翻译）。"
    return sys_p, user_p


THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
STRAY_THINK_TAG_RE = re.compile(r"</?think>", flags=re.IGNORECASE)
ILLUST_ONLY_LINE_RE = re.compile(
    r"^[\[\【]\s*ILLUSTRATION(?:\s*[:：]\s*[\[\(]?\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[\]\)]?)?\s*[\]\】]$",
    flags=re.IGNORECASE,
)
ILLUST_TAG_ANY_RE = re.compile(
    r"[\[\【]\s*ILLUSTRATION(?:\s*[:：]\s*[\[\(]?\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[\]\)]?)?\s*[\]\】]",
    flags=re.IGNORECASE,
)
ILLUST_TAG_CAPTURE_RE = re.compile(
    r"[\[\【]\s*ILLUSTRATION(?:\s*[:：]\s*[\[\(]?\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*[\]\)]?)?\s*[\]\】]",
    flags=re.IGNORECASE,
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Characters that legitimately elongate in dialogue/SFX (require longer run to flag)
_ELONGATION_CHARS = set(
    "あいうえおぁぃぅぇぉアイウエオァィゥェォー―─…・.!?！？aeiouAEIOU～〜=＝-－_＿*＊"
)
_CHAR_RUN_RE = re.compile(r"(.)\1{24,}")
_PHRASE_REPEAT_RE = re.compile(r"(.{2,40}?)\1{4,}", flags=re.DOTALL)
_DELIM_WORD_REPEAT_RE = re.compile(
    r"([^\s,，、。;；/\\|]{2,25})(?:[\s,，、。;；/\\|]+?\1){7,}"
)
_INCREMENTING_LOOP_RE = re.compile(r"([^\n]{3,35}?)\1{7,}")
_OMISSION_REFUSAL_RE = re.compile(
    r"(?:"
    r"[\[\【\(（]\s*(?:以下)?省?略\s*[\]\】\)）]"
    r"|[\[\【\(（]\s*(?:omitted|truncated|unreadable|illegible|skipped)\s*[\]\】\)）]"
    r"|(?:I\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:transcribe|read|extract|recognize|process)\s+(?:the\s+|this\s+)?(?:text|image|page))"
    r"|(?:unable\s+to\s+(?:transcribe|read|recognize)\s+(?:the\s+|this\s+)?(?:text|image|page))"
    r"|(?:(?:无法|不能)(?:识别|读取|提取|转录)(?:图片|图像|该页|此页)?(?:中的)?(?:文字|内容|文本)?)"
    r"|(?:申し訳ありませんが[、,]?\s*(?:画像|テキスト|このページ|本文).{0,15}(?:読み取|認識|転写|出力))"
    r"|(?:画像内のテキストを(?:読み取|認識)れ)"
    r")",
    flags=re.IGNORECASE,
)

# Language aliases mapped to broad script families for explicit script-mismatch checks
_CJK_LANG_ALIASES = {"ja", "jp", "jpn", "japanese", "zh", "zh-cn", "zh-tw", "zho", "chinese", "ko", "kor", "korean"}
_CYRILLIC_LANG_ALIASES = {"ru", "rus", "russian", "uk", "ukr", "ukrainian", "bg", "bulgarian"}
_ARABIC_LANG_ALIASES = {"ar", "ara", "arabic", "fa", "persian", "farsi"}


def is_pure_illustration_text(text: str) -> bool:
    """Return True iff the OCR output consists solely of one or more [ILLUSTRATION...] tags."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(bool(ILLUST_ONLY_LINE_RE.match(ln)) for ln in lines)


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def natural_name_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def parse_crop_margins(crop_str: str) -> tuple[float, float, float, float]:
    """Parse 'top,bottom,left,right' fractional margins in [0, 0.45)."""
    if not crop_str:
        return (0.0, 0.0, 0.0, 0.0)
    parts = [float(x.strip()) for x in crop_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop must have 4 comma-separated floats: top,bottom,left,right (e.g. 0.05,0.05,0,0)")
    for v in parts:
        if not (0.0 <= v < 0.45):
            raise ValueError(f"Invalid crop margin {v}; each must be in [0.0, 0.45)")
    return (parts[0], parts[1], parts[2], parts[3])


def compute_image_sha256(image_path: Path) -> str:
    """Return a short 16-char SHA-256 hex digest of an image file, or '' on error."""
    try:
        return hashlib.sha256(image_path.read_bytes()).hexdigest()[:16]
    except Exception:
        return ""


def analyze_image_text_metrics(
    image_path: Path,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> dict | None:
    """
    Compute lightweight grayscale ink/tile statistics on an image to distinguish
    pure-text pages from illustrations and estimate text coverage.
    Returns None if Pillow is unavailable or the image cannot be opened.
    """
    if not HAS_PIL or not image_path.is_file():
        return None
    try:
        with Image.open(image_path) as im:
            im = im.convert("L")
            orig_w, orig_h = im.size
            if orig_w <= 0 or orig_h <= 0:
                return None
            top, bottom, left, right = crop_margins
            if any(m > 0 for m in crop_margins):
                x1 = int(orig_w * left)
                y1 = int(orig_h * top)
                x2 = int(orig_w * (1.0 - right))
                y2 = int(orig_h * (1.0 - bottom))
                if x2 > x1 and y2 > y1:
                    im = im.crop((x1, y1, x2, y2))
                    orig_w, orig_h = im.size

            aspect = round(orig_w / float(max(1, orig_h)), 3)
            resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)
            im = im.resize((240, 160), resample)
            if hasattr(im, "get_flattened_data"):
                px = list(im.get_flattened_data())
            else:
                px = list(im.getdata())
            w, h = im.size
            mx, my = int(w * 0.06), int(h * 0.06)
            inner = [px[y * w + x] for y in range(my, h - my) for x in range(mx, w - mx)]
            if not inner:
                return None

            hist = [0] * 256
            for v in inner:
                hist[v] += 1
            acc = 0
            half = len(inner) // 2
            bg = 255
            for idx_val, cnt in enumerate(hist):
                acc += cnt
                if acc >= half:
                    bg = idx_val
                    break

            bg_uniform = sum(1 for v in inner if abs(v - bg) <= 30) / float(len(inner))
            if bg >= 128:
                thresh = bg - 45
                is_ink = lambda v: v < thresh  # noqa: E731
            else:
                thresh = bg + 45
                is_ink = lambda v: v > thresh  # noqa: E731

            ink_ratio = sum(1 for v in inner if is_ink(v)) / float(len(inner))

            mid_x = w // 2
            left_px = [px[y * w + x] for y in range(my, h - my) for x in range(mx, max(mx + 1, mid_x - 2))]
            right_px = [px[y * w + x] for y in range(my, h - my) for x in range(min(w - mx - 1, mid_x + 2), w - mx)]
            left_ink = sum(1 for v in left_px if is_ink(v)) / float(max(1, len(left_px)))
            right_ink = sum(1 for v in right_px if is_ink(v)) / float(max(1, len(right_px)))

            text_tiles = 0
            solid_tiles = 0
            total_tiles = 0
            for ty in range(my, h - my - 7, 8):
                for tx in range(mx, w - mx - 7, 8):
                    cnt = sum(
                        1
                        for dy in range(8)
                        for dx in range(8)
                        if is_ink(px[(ty + dy) * w + (tx + dx)])
                    )
                    r_tile = cnt / 64.0
                    total_tiles += 1
                    if 0.03 <= r_tile <= 0.65:
                        text_tiles += 1
                    elif r_tile > 0.65:
                        solid_tiles += 1

            return {
                "bg": int(bg),
                "bg_uniform": round(bg_uniform, 4),
                "ink_ratio": round(ink_ratio, 5),
                "left_ink": round(left_ink, 5),
                "right_ink": round(right_ink, 5),
                "text_tile_ratio": round(text_tiles / float(max(1, total_tiles)), 4),
                "solid_tile_ratio": round(solid_tiles / float(max(1, total_tiles)), 4),
                "aspect": aspect,
            }
    except Exception:
        return None


def _is_valid_image_metrics(m: object) -> bool:
    if not isinstance(m, dict):
        return False
    required = ("bg_uniform", "ink_ratio", "text_tile_ratio", "solid_tile_ratio")
    return all(isinstance(m.get(k), (int, float)) for k in required)


def _is_pure_text_image(
    m: dict,
    *,
    min_text_tiles: float = 0.25,
    min_ink: float = 0.025,
) -> bool:
    return (
        m["bg_uniform"] >= 0.80
        and m["solid_tile_ratio"] < 0.03
        and m["text_tile_ratio"] >= min_text_tiles
        and m["ink_ratio"] >= min_ink
    )


def _strip_illustration_and_think_tags(text: str) -> str:
    cleaned = THINK_TAG_RE.sub("", text or "")
    cleaned = STRAY_THINK_TAG_RE.sub("", cleaned)
    cleaned = ILLUST_TAG_ANY_RE.sub("", cleaned)
    return cleaned.strip()


def _script_profile(text: str) -> tuple[int, float, float, float, float]:
    """Return (letter_count, cjk_kana_ratio, ascii_latin_ratio, cyrillic_ratio, arabic_ratio)."""
    body = _strip_illustration_and_think_tags(text)
    letters = [ch for ch in body if ch.isalpha()]
    n = len(letters)
    if n == 0:
        return (0, 0.0, 0.0, 0.0, 0.0)
    cjk = sum(
        1
        for c in letters
        if ("\u3040" <= c <= "\u30ff")
        or ("\u4e00" <= c <= "\u9fff")
        or ("\u3400" <= c <= "\u4dbf")
        or ("\uac00" <= c <= "\ud7af")
        or ("\uff66" <= c <= "\uff9f")
    )
    latin = sum(1 for c in letters if ("A" <= c <= "Z") or ("a" <= c <= "z"))
    cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff")
    arab = sum(1 for c in letters if "\u0600" <= c <= "\u06ff")
    return (n, cjk / n, latin / n, cyr / n, arab / n)


def _make_issue(code: str, category: str, detail: str, severity: str = "error") -> dict:
    return {
        "code": code,
        "category": category,
        "severity": severity,
        "detail": detail,
    }


def detect_page_ocr_issues(
    text: str,
    *,
    raw_text: str | None = None,
    finish_reason: str | None = None,
    is_illustration: bool | None = None,
    source_lang: str = "auto",
    image_metrics: dict | None = None,
    reasoning: str | None = None,
) -> list[dict]:
    """
    Detect OCR failures on a single page across three categories:
      - 'repetition': runaway char loops, repeated words/phrases, incrementing token loops, low-entropy loops
      - 'duplicate_ocr': stray unpaired <think>/</think> tags, intra-page duplicate paragraphs/blocks
      - 'missing_ocr': empty output, max_tokens truncation, refusal/omission placeholders,
        image-backed false [ILLUSTRATION] or sparse output on dense text pages, script mismatch.
    """
    issues: list[dict] = []
    seen_codes: set[str] = set()

    def add(code: str, category: str, detail: str, severity: str = "error"):
        if code not in seen_codes:
            seen_codes.add(code)
            issues.append(_make_issue(code, category, detail, severity=severity))

    text_str = text or ""
    stripped = text_str.strip()
    fr = str(finish_reason or "").strip().lower()

    if fr == "length":
        add(
            "truncated_max_tokens",
            "missing_ocr",
            "Model stopped with finish_reason='length' (output truncated at max_tokens)",
        )

    raw_check = THINK_TAG_RE.sub("", raw_text if raw_text is not None else text_str)
    if STRAY_THINK_TAG_RE.search(raw_check) or STRAY_THINK_TAG_RE.search(text_str):
        add(
            "stray_think_tag",
            "duplicate_ocr",
            "Unpaired <think>/</think> tag leaked into output (often causes duplicate page OCR)",
        )

    if not stripped:
        if str(reasoning or "").strip():
            add(
                "truncated_in_reasoning",
                "missing_ocr",
                "OCR output was empty while reasoning/thinking trace was non-empty "
                "(likely exhausted max_tokens inside reasoning; increase --max-tokens or set --thinking low/off)",
            )
        else:
            add("empty_output", "missing_ocr", "OCR returned empty output")
        return issues

    is_ill = is_pure_illustration_text(stripped) if is_illustration is None else bool(is_illustration)
    body_text = _strip_illustration_and_think_tags(stripped)
    compact_body = re.sub(r"\s+", "", body_text)
    has_illust_tag = bool(ILLUST_TAG_ANY_RE.search(stripped))

    if _is_valid_image_metrics(image_metrics):
        if is_ill and _is_pure_text_image(image_metrics, min_text_tiles=0.25, min_ink=0.025):
            add(
                "false_illustration_text_page",
                "missing_ocr",
                (
                    f"Output is pure [ILLUSTRATION], but image looks like a text page "
                    f"(bg_uniform={image_metrics['bg_uniform']:.2f}, ink={image_metrics['ink_ratio']:.3f}, "
                    f"text_tiles={image_metrics['text_tile_ratio']:.2f})"
                ),
            )
        elif (
            not is_ill
            and not has_illust_tag
            and len(compact_body) < 40
            and _is_pure_text_image(image_metrics, min_text_tiles=0.35, min_ink=0.035)
        ):
            add(
                "sparse_ocr_on_dense_text_page",
                "missing_ocr",
                (
                    f"Only {len(compact_body)} chars extracted from a dense pure-text page "
                    f"(ink={image_metrics['ink_ratio']:.3f}, text_tiles={image_metrics['text_tile_ratio']:.2f})"
                ),
            )

    if is_ill:
        return issues

    # Omission / refusal markers
    m_ref = _OMISSION_REFUSAL_RE.search(body_text)
    if m_ref:
        add(
            "omission_or_refusal",
            "missing_ocr",
            f"Omission placeholder or model refusal detected: {m_ref.group(0)[:40]!r}",
        )

    # 1. Repetition detection (重复字词)
    for m in _CHAR_RUN_RE.finditer(body_text):
        ch = m.group(1)
        run_len = len(m.group(0))
        if ch in ("\n", "\r"):
            continue
        if ch in (" ", "\t", "\u3000"):
            if run_len >= 80:
                add("char_repeat", "repetition", f"Whitespace character {ch!r} repeated {run_len} times")
                break
        elif ch in _ELONGATION_CHARS:
            if run_len >= 40:
                add("char_repeat", "repetition", f"Character {ch!r} repeated {run_len} times")
                break
        else:
            if run_len >= 25:
                add("char_repeat", "repetition", f"Character {ch!r} repeated {run_len} times")
                break

    for m in _PHRASE_REPEAT_RE.finditer(body_text):
        unit = m.group(1)
        unit_clean = unit.strip()
        if len(set(unit_clean)) < 2:
            continue
        span = len(m.group(0))
        cnt = span // len(unit)
        if (
            span >= 60
            or (cnt >= 8 and span >= 32)
            or (cnt >= 5 and len(compact_body) >= 60 and span >= 0.35 * len(compact_body))
        ):
            add(
                "phrase_repeat",
                "repetition",
                f"Repeated phrase {unit[:20]!r} x{cnt} ({span} chars)",
            )
            break

    for m in _DELIM_WORD_REPEAT_RE.finditer(body_text):
        unit = m.group(1)
        if len(set(unit)) < 2:
            continue
        span = len(m.group(0))
        if span >= 50:
            add(
                "tail_word_repeat",
                "repetition",
                f"Delimiter-separated word {unit[:20]!r} repeated across {span} chars",
            )
            break

    norm_digits = re.sub(r"\d+", "#", body_text)
    for m in _INCREMENTING_LOOP_RE.finditer(norm_digits):
        unit = m.group(1)
        span = len(m.group(0))
        if "#" in unit and span >= 80 and len(set(unit.strip())) >= 3:
            add(
                "incrementing_token_loop",
                "repetition",
                f"Incrementing token loop matching {unit[:24]!r} across {span} chars",
            )
            break

    if len(body_text) >= 600:
        raw_bytes = body_text.encode("utf-8")
        comp_ratio = len(zlib.compress(raw_bytes, level=6)) / float(len(raw_bytes))
        if comp_ratio < 0.22:
            add(
                "low_entropy_repetition",
                "repetition",
                f"Abnormally low text entropy (zlib ratio={comp_ratio:.2f} over {len(body_text)} chars)",
            )

    # 2. Intra-page duplicate OCR detection (重复 OCR - 同页重复识别)
    # Track longest contiguous duplicate span so legitimate templated lists/rules
    # (e.g. recurring 30-55 char boilerplate clauses across numbered items) are not
    # confused with genuine duplicate OCR blocks.
    if len(compact_body) >= 120:
        w = 20
        seen_shingles: dict[str, int] = {}
        dup_hits = 0
        total_shingles = 0
        cur_dup_run = 0
        max_dup_run = 0
        for i in range(0, len(compact_body) - w + 1):
            sh = compact_body[i : i + w]
            if len(set(sh)) <= 4:
                cur_dup_run = 0
                continue
            total_shingles += 1
            prev_pos = seen_shingles.get(sh)
            if prev_pos is not None and (i - prev_pos) >= w:
                dup_hits += 1
                cur_dup_run += 1
                if cur_dup_run > max_dup_run:
                    max_dup_run = cur_dup_run
            else:
                cur_dup_run = 0
                if prev_pos is None:
                    seen_shingles[sh] = i
        max_contiguous_chars = (max_dup_run + w - 1) if max_dup_run > 0 else 0
        dup_ratio = dup_hits / float(total_shingles) if total_shingles else 0.0
        is_block_dup = (
            total_shingles >= 30
            and dup_hits >= 50
            and (
                (max_contiguous_chars >= 80 and dup_ratio >= 0.12)
                or (max_contiguous_chars >= 60 and dup_hits >= 80 and dup_ratio >= 0.30)
            )
        )
        if is_block_dup:
            add(
                "intrapage_duplicate_ocr",
                "duplicate_ocr",
                (
                    f"Intra-page duplicate OCR block detected "
                    f"({dup_hits}/{total_shingles} shingles = {dup_ratio:.0%}, "
                    f"max contiguous={max_contiguous_chars} chars)"
                ),
            )

    if "intrapage_duplicate_ocr" not in seen_codes:
        seen_lines: set[str] = set()
        dup_distinct_lines: set[str] = set()
        dup_line_count = 0
        dup_line_chars = 0
        for ln in body_text.splitlines():
            ln_c = re.sub(r"\s+", "", ln)
            if len(ln_c) < 20 or len(set(ln_c)) <= 4:
                continue
            if ln_c in seen_lines:
                dup_line_count += 1
                dup_line_chars += len(ln_c)
                dup_distinct_lines.add(ln_c)
            else:
                seen_lines.add(ln_c)
        if len(dup_distinct_lines) >= 2 and dup_line_count >= 3 and dup_line_chars >= 120:
            add(
                "intrapage_duplicate_ocr",
                "duplicate_ocr",
                f"{dup_line_count} long lines ({len(dup_distinct_lines)} distinct, {dup_line_chars} chars) duplicated within the same page",
            )

    # 3. Explicit source_lang script mismatch (e.g. Romaji output for Japanese)
    lang_norm = str(source_lang or "").strip().lower()
    if lang_norm and lang_norm not in ("auto", "detect", "auto-detect"):
        n_letters, cjk_r, latin_r, cyr_r, arab_r = _script_profile(body_text)
        if n_letters >= 80:
            if lang_norm in _CJK_LANG_ALIASES and cjk_r < 0.15 and latin_r >= 0.60:
                add(
                    "script_mismatch",
                    "missing_ocr",
                    f"Expected {source_lang} script, got {latin_r:.0%} Latin / {cjk_r:.0%} CJK ({n_letters} letters)",
                )
            elif lang_norm in _CYRILLIC_LANG_ALIASES and cyr_r < 0.15 and latin_r >= 0.60:
                add(
                    "script_mismatch",
                    "missing_ocr",
                    f"Expected {source_lang} Cyrillic script, got {latin_r:.0%} Latin / {cyr_r:.0%} Cyrillic",
                )
            elif lang_norm in _ARABIC_LANG_ALIASES and arab_r < 0.15 and latin_r >= 0.60:
                add(
                    "script_mismatch",
                    "missing_ocr",
                    f"Expected {source_lang} Arabic script, got {latin_r:.0%} Latin / {arab_r:.0%} Arabic",
                )

    return issues


def _has_error_issue(issues: list[dict]) -> bool:
    return any(iss.get("severity", "error") == "error" for iss in issues)


def _shingle_set(compact_text: str, k: int = 16, step: int = 2) -> set[str]:
    if len(compact_text) < k:
        return set()
    return {
        compact_text[i : i + k]
        for i in range(0, len(compact_text) - k + 1, step)
        if len(set(compact_text[i : i + k])) > 4
    }


def audit_ocr_checkpoint(
    checkpoint: dict,
    input_dir: Path | None = None,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    source_lang: str = "auto",
    check_images: bool = True,
    page_order: list[str] | None = None,
) -> dict:
    """
    Audit an entire OCR checkpoint (and optionally its source images) for:
      - Repeated words/characters ('repetition')
      - Missing / un-OCR'd pages or partial-page omissions ('missing_ocr')
      - Intra-page and cross-page duplicate OCR ('duplicate_ocr')
      - Book-calibrated script mismatch (e.g. Romaji outlier in a CJK book)
    """
    pages_map: dict = checkpoint.get("pages") if isinstance(checkpoint, dict) else {}
    if not isinstance(pages_map, dict):
        pages_map = {}
    meta: dict = checkpoint.get("meta") if isinstance(checkpoint, dict) else {}
    if not isinstance(meta, dict):
        meta = {}

    effective_lang = str(source_lang or "").strip()
    if not effective_lang or effective_lang.lower() == "auto":
        meta_lang = str(meta.get("source_lang") or "").strip()
        if meta_lang:
            effective_lang = meta_lang

    effective_crop = crop_margins
    if not any(m > 0 for m in effective_crop):
        meta_crop = meta.get("crop_margins")
        if isinstance(meta_crop, (list, tuple)) and len(meta_crop) == 4:
            try:
                effective_crop = tuple(float(x) for x in meta_crop)  # type: ignore[assignment]
            except Exception:
                pass

    resolved_img_dir: Path | None = None
    if input_dir is not None and Path(input_dir).is_dir():
        resolved_img_dir = Path(input_dir)
    elif meta.get("input_dir"):
        cand = Path(str(meta["input_dir"]))
        if cand.is_dir():
            resolved_img_dir = cand

    resolved_order: list[str] = [str(k) for k in page_order] if page_order else []
    if not resolved_order and resolved_img_dir is not None:
        disk_imgs = sorted(
            [p.name for p in resolved_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=natural_name_key,
        )
        if disk_imgs:
            resolved_order = disk_imgs
    if not resolved_order:
        meta_order = meta.get("page_order")
        if isinstance(meta_order, list) and meta_order:
            resolved_order = [str(k) for k in meta_order]
        else:
            resolved_order = sorted(pages_map.keys(), key=natural_name_key)
    page_order = resolved_order

    issues_by_page: dict[str, list[dict]] = {}
    img_metrics_map: dict[str, dict] = {}
    img_sha_cache: dict[str, str] = {}
    compact_by_page: dict[str, str] = {}
    image_check_used = False

    def add_page_issue(page_name: str, issue: dict):
        lst = issues_by_page.setdefault(page_name, [])
        if not any(x["code"] == issue["code"] for x in lst):
            lst.append(issue)

    def get_img_sha(page_name: str) -> str:
        if page_name in img_sha_cache:
            return img_sha_cache[page_name]
        entry = pages_map.get(page_name) or {}
        sha = str(entry.get("img_sha256") or "").strip()
        if not sha and resolved_img_dir is not None:
            p = resolved_img_dir / page_name
            if p.is_file():
                sha = compute_image_sha256(p)
        img_sha_cache[page_name] = sha
        return sha

    # Pass 1: per-page checks + gather metrics
    illustration_count = 0
    missing_count = 0
    pure_ratios: list[float] = []
    cjk_substantial = 0
    total_substantial = 0

    for key in page_order:
        entry = pages_map.get(key)
        if not isinstance(entry, dict):
            missing_count += 1
            add_page_issue(
                key,
                _make_issue("missing_page_entry", "missing_ocr", "Page image has not been OCR'd yet"),
            )
            continue

        status = str(entry.get("status") or "ok")
        text = str(entry.get("text") or "")
        is_ill = bool(entry.get("is_illustration")) or is_pure_illustration_text(text)
        if is_ill:
            illustration_count += 1

        if status == "error":
            missing_count += 1
            err_msg = str(entry.get("error") or "OCR request failed")
            add_page_issue(key, _make_issue("ocr_api_error", "missing_ocr", err_msg))
            continue

        metrics: dict | None = None
        if _is_valid_image_metrics(entry.get("img_metrics")):
            metrics = entry["img_metrics"]
            image_check_used = True
        elif check_images and HAS_PIL and resolved_img_dir is not None:
            img_path = resolved_img_dir / key
            if img_path.is_file():
                metrics = analyze_image_text_metrics(img_path, crop_margins=effective_crop)
                if metrics is not None:
                    image_check_used = True

        if metrics is not None:
            img_metrics_map[key] = metrics

        page_issues = detect_page_ocr_issues(
            text,
            raw_text=entry.get("raw_text"),
            finish_reason=entry.get("finish_reason"),
            is_illustration=is_ill,
            source_lang=effective_lang,
            image_metrics=metrics,
        )
        for iss in page_issues:
            add_page_issue(key, iss)

        if not text.strip():
            missing_count += 1

        body = _strip_illustration_and_think_tags(text)
        compact = re.sub(r"\s+", "", body)
        compact_by_page[key] = compact

        has_rep_or_dup = any(
            iss["category"] in ("repetition", "duplicate_ocr") for iss in page_issues
        )
        if not is_ill and compact:
            n_let, cjk_r, _lat_r, _cyr_r, _arab_r = _script_profile(body)
            if n_let >= 80:
                total_substantial += 1
                if cjk_r >= 0.60:
                    cjk_substantial += 1

            if (
                not has_rep_or_dup
                and not ILLUST_TAG_ANY_RE.search(text)
                and metrics is not None
                and metrics["bg_uniform"] >= 0.80
                and metrics["solid_tile_ratio"] < 0.03
                and metrics["ink_ratio"] >= 0.015
            ):
                pure_ratios.append(len(compact) / float(metrics["ink_ratio"]))

    # Pass 2: book-calibrated partial / missing OCR (image ink vs OCR text length)
    med_chars_per_ink: float | None = None
    if len(pure_ratios) >= 8:
        med_chars_per_ink = statistics.median(pure_ratios)
        for key in page_order:
            entry = pages_map.get(key)
            if not isinstance(entry, dict) or entry.get("status") == "error":
                continue
            metrics = img_metrics_map.get(key)
            if metrics is None:
                continue
            text = str(entry.get("text") or "")
            if ILLUST_TAG_ANY_RE.search(text):
                continue
            compact = compact_by_page.get(key, "")
            if not compact:
                continue
            if not _is_pure_text_image(metrics, min_text_tiles=0.15, min_ink=0.015):
                continue

            expected = metrics["ink_ratio"] * med_chars_per_ink
            actual = len(compact)
            missing_est = expected - actual
            is_partial = expected >= 250 and actual < expected * 0.45 and missing_est >= 180
            is_half_spread = (
                metrics.get("aspect", 1.0) >= 1.15
                and metrics.get("left_ink", 0.0) >= 0.02
                and metrics.get("right_ink", 0.0) >= 0.02
                and expected >= 350
                and actual < expected * 0.52
                and missing_est >= 200
            )
            if is_partial or is_half_spread:
                reason = "possible half-spread skipped" if is_half_spread and not is_partial else "text much shorter than page ink density"
                add_page_issue(
                    key,
                    _make_issue(
                        "partial_ocr_missing_text",
                        "missing_ocr",
                        f"Extracted {actual} chars vs expected ~{expected:.0f} chars ({reason})",
                    ),
                )

    # Pass 3: cross-page duplicate OCR (重复 OCR - 跨页重复)
    seen_exact: dict[str, str] = {}
    prev_text_key: str | None = None
    prev_compact = ""
    prev_shingles: set[str] = set()

    for key in page_order:
        entry = pages_map.get(key)
        if not isinstance(entry, dict) or entry.get("status") == "error":
            continue
        text = str(entry.get("text") or "")
        is_ill = bool(entry.get("is_illustration")) or is_pure_illustration_text(text)
        if is_ill:
            continue
        compact = compact_by_page.get(key, "")
        if len(compact) < 40:
            continue
        if any(iss["category"] == "repetition" for iss in issues_by_page.get(key, [])):
            continue

        matched_exact = False
        if compact in seen_exact:
            other = seen_exact[compact]
            sha_cur = get_img_sha(key)
            sha_oth = get_img_sha(other)
            if sha_cur and sha_oth and sha_cur == sha_oth:
                add_page_issue(
                    key,
                    _make_issue(
                        "crosspage_duplicate_image_and_ocr",
                        "duplicate_ocr",
                        f"Identical screenshot image and OCR text as {other} (duplicate capture)",
                        severity="warn",
                    ),
                )
            else:
                add_page_issue(
                    key,
                    _make_issue(
                        "crosspage_duplicate_ocr_exact",
                        "duplicate_ocr",
                        f"OCR text is identical to page {other} ({len(compact)} chars)",
                    ),
                )
            matched_exact = True
        else:
            seen_exact[compact] = key

        cur_shingles = _shingle_set(compact, k=16, step=2) if len(compact) >= 80 else set()
        if not matched_exact and prev_text_key and len(compact) >= 80 and len(prev_compact) >= 80:
            denom = min(len(cur_shingles), len(prev_shingles))
            if denom >= 15:
                overlap = len(cur_shingles & prev_shingles) / float(denom)
                if overlap >= 0.65:
                    sha_cur = get_img_sha(key)
                    sha_prev = get_img_sha(prev_text_key)
                    if sha_cur and sha_prev and sha_cur == sha_prev:
                        add_page_issue(
                            key,
                            _make_issue(
                                "crosspage_duplicate_image_and_ocr",
                                "duplicate_ocr",
                                f"Duplicate screenshot image with {prev_text_key} ({overlap:.0%} text overlap)",
                                severity="warn",
                            ),
                        )
                    else:
                        add_page_issue(
                            key,
                            _make_issue(
                                "crosspage_duplicate_ocr_overlap",
                                "duplicate_ocr",
                                f"High cross-page OCR overlap ({overlap:.0%}) with adjacent page {prev_text_key}",
                            ),
                        )

        prev_text_key = key
        prev_compact = compact
        prev_shingles = cur_shingles

    # Pass 4: book-calibrated script mismatch (when source_lang='auto')
    if total_substantial >= 10 and (cjk_substantial / float(total_substantial)) >= 0.85:
        for key in page_order:
            entry = pages_map.get(key)
            if not isinstance(entry, dict) or entry.get("status") == "error":
                continue
            text = str(entry.get("text") or "")
            if bool(entry.get("is_illustration")) or is_pure_illustration_text(text):
                continue
            body = _strip_illustration_and_think_tags(text)
            n_let, cjk_r, latin_r, _cyr_r, _arab_r = _script_profile(body)
            if n_let >= 80 and cjk_r < 0.15 and latin_r >= 0.60:
                add_page_issue(
                    key,
                    _make_issue(
                        "script_mismatch",
                        "missing_ocr",
                        f"Book is predominantly CJK, but page output is {latin_r:.0%} Latin / {cjk_r:.0%} CJK ({n_let} letters)",
                    ),
                )

    failed_pages: list[str] = []
    warn_pages: list[str] = []
    category_counts = {"repetition": 0, "duplicate_ocr": 0, "missing_ocr": 0}
    page_details: list[dict] = []

    for key in page_order:
        p_issues = issues_by_page.get(key, [])
        if not p_issues:
            continue
        cats_on_page = {iss["category"] for iss in p_issues if iss.get("category") in category_counts}
        for c in cats_on_page:
            category_counts[c] += 1
        if _has_error_issue(p_issues):
            failed_pages.append(key)
        else:
            warn_pages.append(key)
        entry = pages_map.get(key) or {}
        page_details.append(
            {
                "page": key,
                "status": str(entry.get("status") or "missing"),
                "chars": len(str(entry.get("text") or "")),
                "issues": p_issues,
            }
        )

    ok_count = len(page_order) - len(failed_pages) - len(warn_pages)
    return {
        "total_pages": len(page_order),
        "ok_count": max(0, ok_count),
        "failed_count": len(failed_pages),
        "warn_count": len(warn_pages),
        "missing_count": missing_count,
        "illustration_count": illustration_count,
        "category_counts": category_counts,
        "failed_pages": failed_pages,
        "warn_pages": warn_pages,
        "pages": issues_by_page,
        "page_details": page_details,
        "image_check_used": image_check_used,
        "median_chars_per_ink": round(med_chars_per_ink, 1) if med_chars_per_ink is not None else None,
    }


def encode_pil_image_data_uri(img: "Image.Image", max_side: int = 0) -> str:
    """Encode a PIL Image (converting to RGB and optionally resizing) as a PNG data URI."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def parse_data_uri(data_uri: str) -> tuple[str, str]:
    """Parse 'data:<mime>;base64,<b64>' into (mime_type, base64_data)."""
    raw = str(data_uri or "").strip()
    if raw.startswith("data:") and ";base64," in raw:
        header, b64_data = raw.split(";base64,", 1)
        mime_type = header[5:].strip() or "image/png"
        return mime_type, b64_data.strip()
    return "image/png", raw


def _crop_pil_margins(
    img: "Image.Image",
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> "Image.Image":
    w, h = img.size
    top, bottom, left, right = crop_margins
    if any(m > 0 for m in crop_margins):
        x1 = int(w * left)
        y1 = int(h * top)
        x2 = int(w * (1.0 - right))
        y2 = int(h * (1.0 - bottom))
        if x2 > x1 and y2 > y1:
            return img.crop((x1, y1, x2, y2))
    return img


def plan_spread_split(
    image_path: Path,
    *,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    split_mode: str = "off",
    direction: str = "rtl",
    min_aspect: float = 1.35,
) -> dict:
    """
    Decide whether to split a wide double-page spread into two single pages in reading order.
    In 'auto' mode, guards against splitting full-bleed cross-gutter artwork and skips completely
    blank halves when the opposite half contains content.
    """
    mode = normalize_spread_split_mode(split_mode)
    dir_norm = normalize_spread_direction(direction)
    if mode == "off":
        return {"should_split": False, "reason": "disabled", "aspect": 0.0, "halves": [], "skipped_sides": []}

    if not HAS_PIL:
        raise RuntimeError(
            "Pillow (PIL) is required when using --split-spread auto/always. Install with: pip install pillow"
        )

    with Image.open(image_path) as raw_im:
        cropped = _crop_pil_margins(raw_im.convert("L"), crop_margins)
        w, h = cropped.size
        if w < 4 or h < 2:
            return {"should_split": False, "reason": "too_small", "aspect": 0.0, "halves": [], "skipped_sides": []}

        aspect = round(w / float(max(1, h)), 3)
        if mode == "auto" and aspect < min_aspect:
            return {
                "should_split": False,
                "reason": "aspect_below_threshold",
                "aspect": aspect,
                "halves": [],
                "skipped_sides": [],
            }

        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)
        small = cropped.resize((240, 160), resample)
        if hasattr(small, "get_flattened_data"):
            px = list(small.get_flattened_data())
        else:
            px = list(small.getdata())

        sw, sh = small.size
        mx, my = int(sw * 0.06), int(sh * 0.06)
        inner = [px[y * sw + x] for y in range(my, sh - my) for x in range(mx, sw - mx)]
        hist = [0] * 256
        for v in inner:
            hist[v] += 1
        acc = 0
        half_cnt = len(inner) // 2
        bg = 255
        for idx_val, cnt in enumerate(hist):
            acc += cnt
            if acc >= half_cnt:
                bg = idx_val
                break

        overall_bg_uniform = sum(1 for v in inner if abs(v - bg) <= 30) / float(max(1, len(inner)))
        if bg >= 128:
            thresh = bg - 45
            is_ink = lambda v: v < thresh  # noqa: E731
        else:
            thresh = bg + 45
            is_ink = lambda v: v > thresh  # noqa: E731

        smid = sw // 2
        gy1, gy2 = int(sh * 0.08), int(sh * 0.92)
        if mode == "auto":
            # Compute outer border background so framed cross-gutter art/maps (whose interior fills >50%)
            # are still compared against the actual page margin rather than their own interior median.
            border_w = max(2, int(sw * 0.03))
            margin_px = [
                px[y * sw + x]
                for y in range(gy1, gy2)
                for x in (*range(0, border_w), *range(sw - border_w, sw))
            ]
            margin_bg = int(statistics.median(margin_px)) if margin_px else bg

            # Guard 1: continuous artwork across BOTH sides immediately adjacent to the center gutter
            g_left = [px[y * sw + x] for y in range(gy1, gy2) for x in range(max(0, smid - 6), smid)]
            g_right = [px[y * sw + x] for y in range(gy1, gy2) for x in range(smid, min(sw, smid + 6))]

            gl_ink = sum(1 for v in g_left if is_ink(v)) / float(max(1, len(g_left)))
            gr_ink = sum(1 for v in g_right if is_ink(v)) / float(max(1, len(g_right)))
            gl_bg = sum(1 for v in g_left if abs(v - bg) <= 30) / float(max(1, len(g_left)))
            gr_bg = sum(1 for v in g_right if abs(v - bg) <= 30) / float(max(1, len(g_right)))

            gl_margin_diff = sum(1 for v in g_left if abs(v - margin_bg) > 25) / float(max(1, len(g_left)))
            gr_margin_diff = sum(1 for v in g_right if abs(v - margin_bg) > 25) / float(max(1, len(g_right)))

            gl_std = statistics.pstdev(g_left) if len(g_left) > 1 else 0.0
            gr_std = statistics.pstdev(g_right) if len(g_right) > 1 else 0.0

            if (
                (gl_ink >= 0.15 and gr_ink >= 0.15 and gl_bg < 0.72 and gr_bg < 0.72)
                or (gl_margin_diff >= 0.35 and gr_margin_diff >= 0.35)
                or (gl_std >= 18.0 and gr_std >= 18.0)
            ):
                return {
                    "should_split": False,
                    "reason": "cross_gutter_artwork",
                    "aspect": aspect,
                    "halves": [],
                    "skipped_sides": [],
                }
            # Guard 2: entire spread is heavily shaded/textured full-bleed illustration
            if overall_bg_uniform < 0.50 and gl_bg < 0.75 and gr_bg < 0.75:
                return {
                    "should_split": False,
                    "reason": "full_spread_artwork",
                    "aspect": aspect,
                    "halves": [],
                    "skipped_sides": [],
                }

        left_px = [px[y * sw + x] for y in range(my, sh - my) for x in range(mx, max(mx + 1, smid - 2))]
        right_px = [px[y * sw + x] for y in range(my, sh - my) for x in range(min(sw - mx - 1, smid + 2), sw - mx)]
        left_ink = sum(1 for v in left_px if is_ink(v)) / float(max(1, len(left_px)))
        right_ink = sum(1 for v in right_px if is_ink(v)) / float(max(1, len(right_px)))
        left_bg = sum(1 for v in left_px if abs(v - bg) <= 30) / float(max(1, len(left_px)))
        right_bg = sum(1 for v in right_px if abs(v - bg) <= 30) / float(max(1, len(right_px)))

        left_blank = left_ink < 0.002 and left_bg >= 0.985
        right_blank = right_ink < 0.002 and right_bg >= 0.985

        if mode == "auto" and left_blank and right_blank:
            return {
                "should_split": False,
                "reason": "both_halves_blank",
                "aspect": aspect,
                "halves": [],
                "skipped_sides": [],
            }

        mid_x = w // 2
        half_specs = {
            "left": {
                "side": "left",
                "box": (0, 0, mid_x, h),
                "blank": left_blank,
                "ink_ratio": round(left_ink, 5),
                "bg_uniform": round(left_bg, 4),
            },
            "right": {
                "side": "right",
                "box": (mid_x, 0, w, h),
                "blank": right_blank,
                "ink_ratio": round(right_ink, 5),
                "bg_uniform": round(right_bg, 4),
            },
        }
        order = ("right", "left") if dir_norm == "rtl" else ("left", "right")
        halves: list[dict] = []
        skipped_sides: list[str] = []
        for side in order:
            spec = half_specs[side]
            if mode == "auto" and spec["blank"]:
                skipped_sides.append(side)
            else:
                halves.append(spec)

        return {
            "should_split": True,
            "reason": "split_auto" if mode == "auto" else "split_always",
            "aspect": aspect,
            "halves": halves,
            "skipped_sides": skipped_sides,
        }


def remap_illustration_tags_for_half(
    text: str,
    *,
    side: str,
    force_bbox: bool = True,
) -> str:
    """Remap [ILLUSTRATION] / [ILLUSTRATION: x1, y1, x2, y2] from a half-spread back to full spread 0..1000."""
    if not text:
        return ""
    is_right = str(side).strip().lower() == "right"
    x_off = 500.0 if is_right else 0.0

    def _repl(m: re.Match) -> str:
        g1, g2, g3, g4 = m.group(1), m.group(2), m.group(3), m.group(4)
        if g1 is not None and g2 is not None and g3 is not None and g4 is not None:
            x1 = max(0.0, min(1000.0, float(g1)))
            y1 = max(0.0, min(1000.0, float(g2)))
            x2 = max(0.0, min(1000.0, float(g3)))
            y2 = max(0.0, min(1000.0, float(g4)))
            nx1 = max(0, min(1000, int(round(x_off + x1 * 0.5))))
            nx2 = max(0, min(1000, int(round(x_off + x2 * 0.5))))
            ny1 = max(0, min(1000, int(round(y1))))
            ny2 = max(0, min(1000, int(round(y2))))
            if nx2 < nx1:
                nx1, nx2 = nx2, nx1
            if ny2 < ny1:
                ny1, ny2 = ny2, ny1
            return f"[ILLUSTRATION: {nx1}, {ny1}, {nx2}, {ny2}]"
        if force_bbox:
            return "[ILLUSTRATION: 500, 0, 1000, 1000]" if is_right else "[ILLUSTRATION: 0, 0, 500, 1000]"
        return "[ILLUSTRATION]"

    return ILLUST_TAG_CAPTURE_RE.sub(_repl, text)


def encode_image_data_uri(
    image_path: Path,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    max_side: int = 0,
) -> str:
    need_pil = any(m > 0 for m in crop_margins) or max_side > 0
    if need_pil:
        if not HAS_PIL:
            raise RuntimeError("Pillow (PIL) is required when using --crop or --max-image-side. Install with: pip install pillow")
        with Image.open(image_path) as img:
            cropped = _crop_pil_margins(img.convert("RGB"), crop_margins)
            return encode_pil_image_data_uri(cropped, max_side=max_side)

    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def clean_model_output(text: str) -> str:
    # Strip balanced <think>...</think> if the backend still emits it
    text = THINK_TAG_RE.sub("", text or "")
    # Strip accidental markdown code fences
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip("\r\n")


class OcrEndpointCapabilities:
    """Thread-safe adaptive capability flags for OpenAI-compatible vision endpoints."""

    def __init__(
        self,
        *,
        send_template_kwargs: bool = True,
        send_reasoning_effort: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.send_template_kwargs = bool(send_template_kwargs)
        self.send_reasoning_effort = bool(send_reasoning_effort)

    def snapshot(self) -> tuple[bool, bool]:
        with self._lock:
            return self.send_template_kwargs, self.send_reasoning_effort

    def disable_template_kwargs(self) -> None:
        with self._lock:
            self.send_template_kwargs = False

    def disable_reasoning_effort(self) -> None:
        with self._lock:
            self.send_reasoning_effort = False


def call_vision_api_detailed(
    api_base: str,
    model: str,
    data_uri: str,
    temperature: float,
    presence_penalty: float,
    max_tokens: int,
    api_key: str,
    timeout: int,
    send_disable_thinking: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
    thinking: str = "off",
    capabilities: OcrEndpointCapabilities | None = None,
) -> dict:
    """Call OpenAI-compatible vision endpoint with adaptive capability downgrade."""
    url = (api_base or OPENAI_DEFAULT_API_BASE).strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    norm_thinking = normalize_ocr_thinking(thinking)
    local_kwargs = bool(send_disable_thinking) and norm_thinking == "off"
    local_reasoning = norm_thinking in OCR_REASONING_EFFORTS

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    downgrades = 0
    while True:
        if capabilities is not None:
            cap_kwargs, cap_reasoning = capabilities.snapshot()
            use_kwargs = local_kwargs and cap_kwargs
            use_reasoning = local_reasoning and cap_reasoning
        else:
            use_kwargs = local_kwargs
            use_reasoning = local_reasoning

        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if presence_penalty != 0.0:
            payload["presence_penalty"] = presence_penalty
        if use_kwargs:
            # Compatible with vLLM and recent llama.cpp OpenAI-compatible servers
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if use_reasoning:
            payload["reasoning_effort"] = norm_thinking

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (400, 422) and downgrades < 3:
                err_low = err_body.lower()
                mentions_kwargs = "chat_template_kwargs" in err_low
                mentions_reasoning = "reasoning_effort" in err_low or "reasoning" in err_low
                mentions_extra = any(
                    kw in err_low for kw in ("extra_fields", "unknown field", "unrecognized", "extra inputs")
                )
                if use_kwargs and (mentions_kwargs or (mentions_extra and not use_reasoning)):
                    local_kwargs = False
                    if capabilities is not None:
                        capabilities.disable_template_kwargs()
                    downgrades += 1
                    continue
                if use_reasoning and (mentions_reasoning or mentions_extra):
                    local_reasoning = False
                    if capabilities is not None:
                        capabilities.disable_reasoning_effort()
                    downgrades += 1
                    continue
            raise RuntimeError(f"HTTP {e.code}: {err_body}") from e

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response: {body}")
    choice0 = choices[0] or {}
    msg = choice0.get("message") or {}
    raw_content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    finish_reason = choice0.get("finish_reason") or ""
    return {
        "raw_text": raw_content,
        "text": clean_model_output(raw_content),
        "finish_reason": str(finish_reason),
        "reasoning": str(reasoning),
    }


def call_gemini_vision_api_detailed(
    api_base: str,
    model: str,
    data_uri: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
    timeout: int,
    thinking: str = "off",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
) -> dict:
    """Call Google Gemini REST generateContent endpoint for multimodal OCR."""
    resolved_key = str(api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Pass --api-key or set the GEMINI_API_KEY environment variable.")

    base = str(api_base or GEMINI_DEFAULT_API_BASE).strip().rstrip("/") or GEMINI_DEFAULT_API_BASE
    model_id = str(model or GEMINI_DEFAULT_OCR_MODEL).strip()
    if model_id.startswith("models/"):
        model_id = model_id[len("models/") :]
    url = f"{base}/v1beta/models/{model_id}:generateContent"

    mime_type, b64_data = parse_data_uri(data_uri)
    gen_cfg: dict = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    norm_thinking = normalize_ocr_thinking(thinking)
    if norm_thinking in OCR_REASONING_EFFORTS:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": norm_thinking}

    payload: dict = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {"inlineData": {"mimeType": mime_type, "data": b64_data}},
                ],
            }
        ],
        "generationConfig": gen_cfg,
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e

    candidates = body.get("candidates") or []
    if not candidates:
        pf = body.get("promptFeedback") or {}
        block_reason = pf.get("blockReason")
        if block_reason:
            raise RuntimeError(f"Gemini blocked prompt (blockReason={block_reason})")
        raise RuntimeError(f"Empty candidates in Gemini response: {body}")

    cand0 = candidates[0] or {}
    raw_fr = str(cand0.get("finishReason") or "").strip()
    raw_fr_up = raw_fr.upper()
    if raw_fr_up in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"):
        raise RuntimeError(f"Gemini blocked response (finishReason={raw_fr})")

    parts = (cand0.get("content") or {}).get("parts") or []
    raw_chunks: list[str] = []
    thought_chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        ptxt = str(part.get("text") or "")
        if not ptxt:
            continue
        if part.get("thought"):
            thought_chunks.append(ptxt)
        else:
            raw_chunks.append(ptxt)

    raw_content = "".join(raw_chunks)
    reasoning = "".join(thought_chunks)
    if raw_fr_up == "MAX_TOKENS":
        finish_reason = "length"
    elif raw_fr_up == "STOP":
        finish_reason = "stop"
    else:
        finish_reason = raw_fr.lower()

    return {
        "raw_text": raw_content,
        "text": clean_model_output(raw_content),
        "finish_reason": finish_reason,
        "reasoning": reasoning,
    }


def _call_ocr_provider_detailed(
    *,
    provider: str,
    api_base: str,
    model: str,
    data_uri: str,
    temperature: float,
    presence_penalty: float,
    max_tokens: int,
    api_key: str,
    timeout: int,
    send_disable_thinking: bool,
    thinking: str,
    system_prompt: str,
    user_prompt: str,
    capabilities: OcrEndpointCapabilities | None = None,
) -> dict:
    if normalize_ocr_provider(provider) == "gemini":
        return call_gemini_vision_api_detailed(
            api_base=api_base,
            model=model,
            data_uri=data_uri,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            timeout=timeout,
            thinking=thinking,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    return call_vision_api_detailed(
        api_base=api_base,
        model=model,
        data_uri=data_uri,
        temperature=temperature,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        api_key=api_key,
        timeout=timeout,
        send_disable_thinking=send_disable_thinking,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        thinking=thinking,
        capabilities=capabilities,
    )


def ocr_page_with_spread_support(
    img_path: Path,
    *,
    provider: str,
    api_base: str,
    model: str,
    crop_margins: tuple[float, float, float, float],
    max_side: int,
    split_spread: str,
    spread_direction: str,
    temperature: float,
    presence_penalty: float,
    max_tokens: int,
    api_key: str,
    timeout: int,
    send_disable_thinking: bool,
    thinking: str,
    system_prompt: str,
    user_prompt: str,
    capabilities: OcrEndpointCapabilities | None = None,
) -> dict:
    """Run OCR on a page, automatically splitting wide double-page spreads when enabled."""
    plan = plan_spread_split(
        img_path,
        crop_margins=crop_margins,
        split_mode=split_spread,
        direction=spread_direction,
    )
    if not plan["should_split"] or not plan["halves"]:
        data_uri = encode_image_data_uri(img_path, crop_margins=crop_margins, max_side=max_side)
        res = _call_ocr_provider_detailed(
            provider=provider,
            api_base=api_base,
            model=model,
            data_uri=data_uri,
            temperature=temperature,
            presence_penalty=presence_penalty,
            max_tokens=max_tokens,
            api_key=api_key,
            timeout=timeout,
            send_disable_thinking=send_disable_thinking,
            thinking=thinking,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            capabilities=capabilities,
        )
        res["split_applied"] = False
        return res

    half_results: list[tuple[str, dict]] = []
    with Image.open(img_path) as raw_img:
        cropped = _crop_pil_margins(raw_img.convert("RGB"), crop_margins)
        for hspec in plan["halves"]:
            half_img = cropped.crop(hspec["box"])
            data_uri = encode_pil_image_data_uri(half_img, max_side=max_side)
            hres = _call_ocr_provider_detailed(
                provider=provider,
                api_base=api_base,
                model=model,
                data_uri=data_uri,
                temperature=temperature,
                presence_penalty=presence_penalty,
                max_tokens=max_tokens,
                api_key=api_key,
                timeout=timeout,
                send_disable_thinking=send_disable_thinking,
                thinking=thinking,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                capabilities=capabilities,
            )
            half_results.append((hspec["side"], hres))

    all_ran_pure_illust = (
        len(half_results) == 2
        and not plan["skipped_sides"]
        and all(is_pure_illustration_text(hr["text"]) for _, hr in half_results)
    )
    if all_ran_pure_illust:
        combined_text = "[ILLUSTRATION]"
    else:
        remapped_parts: list[str] = []
        for side, hr in half_results:
            remapped = remap_illustration_tags_for_half(hr["text"], side=side, force_bbox=True).strip()
            if remapped:
                remapped_parts.append(remapped)
        combined_text = "\n".join(remapped_parts)

    raw_parts = [hr.get("raw_text") or "" for _, hr in half_results if hr.get("raw_text")]
    reas_parts = [hr.get("reasoning") or "" for _, hr in half_results if hr.get("reasoning")]
    finish_reasons = [str(hr.get("finish_reason") or "").strip() for _, hr in half_results if hr.get("finish_reason")]
    if any(fr.lower() == "length" for fr in finish_reasons):
        combined_fr = "length"
    else:
        combined_fr = finish_reasons[-1] if finish_reasons else ""

    return {
        "raw_text": "\n".join(raw_parts),
        "text": combined_text,
        "finish_reason": combined_fr,
        "reasoning": "\n".join(reas_parts),
        "split_applied": True,
        "split_halves": [side for side, _ in half_results],
        "skipped_halves": list(plan["skipped_sides"]),
    }


def call_vision_api(
    api_base: str,
    model: str,
    data_uri: str,
    temperature: float,
    presence_penalty: float,
    max_tokens: int,
    api_key: str,
    timeout: int,
    send_disable_thinking: bool,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
) -> str:
    """Backward-compatible wrapper returning cleaned OCR text string."""
    return call_vision_api_detailed(
        api_base=api_base,
        model=model,
        data_uri=data_uri,
        temperature=temperature,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        api_key=api_key,
        timeout=timeout,
        send_disable_thinking=send_disable_thinking,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )["text"]


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {"meta": {}, "pages": {}}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "pages" in raw and isinstance(raw["pages"], dict):
        return raw
    # Backwards-compatible fallback for flat {filename: text}
    return {
        "meta": {},
        "pages": {k: {"page": k, "text": v, "status": "ok"} for k, v in raw.items()},
    }


def _format_issues_summary(issues: list[dict]) -> str:
    return "; ".join(f"[{iss['category']}:{iss['code']}] {iss['detail']}" for iss in issues)


def _print_audit_report(report: dict, out_path: Path):
    cats = report["category_counts"]
    print(
        f"[AUDIT] {out_path}: total={report['total_pages']}, ok={report['ok_count']}, "
        f"failed={report['failed_count']}, warn={report['warn_count']}, "
        f"illustrations={report['illustration_count']} "
        f"(repetition={cats['repetition']}, missing_ocr={cats['missing_ocr']}, duplicate_ocr={cats['duplicate_ocr']})",
        flush=True,
    )
    for item in report["page_details"]:
        sev = "FAIL" if _has_error_issue(item["issues"]) else "WARN"
        print(
            f"  [{sev}] {item['page']} (status={item['status']}, chars={item['chars']}): "
            f"{_format_issues_summary(item['issues'])}",
            flush=True,
        )


def _compute_retry_sampling(
    base_temp: float,
    base_pen: float,
    attempt: int,
    last_issues: list[dict],
) -> tuple[float, float]:
    """Slightly adjust temperature / presence_penalty on quality-failure retries to escape loops."""
    if attempt <= 1 or not last_issues:
        return (base_temp, base_pen)
    cats = {iss.get("category") for iss in last_issues}
    step = attempt - 1
    temp = min(0.5, round(base_temp + 0.08 * step, 3))
    pen = base_pen
    if "repetition" in cats or "duplicate_ocr" in cats:
        pen = min(1.2, round(base_pen + 0.15 * step, 3))
    return (temp, pen)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Batch OCR book/document screenshots via OpenAI-compatible vision or Google Gemini API."
    )
    parser.add_argument("--input-dir", default="../output", help="Directory containing screenshot images")
    parser.add_argument("--output", default="work/ocr_pages.json", help="Checkpoint & output JSON path")
    parser.add_argument(
        "--provider",
        default="openai",
        choices=list(OCR_PROVIDERS),
        help="Vision OCR provider: 'openai' (OpenAI-compatible vLLM/llama.cpp/Ollama/gateway) or 'gemini' (Google Gemini REST API)",
    )
    parser.add_argument(
        "--api-base",
        default="",
        help="API base URL (default: http://127.0.0.1:8080/v1 for openai, https://generativelanguage.googleapis.com for gemini)",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Vision model name (default: qwen3.8-27b for openai, gemini-3.8-flash for gemini)",
    )
    parser.add_argument("--source-lang", default="auto", help="Source document language or 'auto' (default: auto)")
    parser.add_argument(
        "--api-key",
        default="",
        help="API key (for gemini, falls back to GEMINI_API_KEY env var; for openai, falls back to LOCAL_LLM_API_KEY or 'sk-local')",
    )
    parser.add_argument(
        "--thinking",
        default="off",
        choices=list(OCR_THINKING_CHOICES),
        help="Thinking / reasoning effort control: off, low, medium, high, xhigh, or server (default: off)",
    )
    parser.add_argument(
        "--split-spread",
        default="off",
        choices=list(SPREAD_SPLIT_MODES),
        help="Double-page spread splitting: off, auto (split wide spreads while preserving cross-gutter art & skipping blank halves), or always",
    )
    parser.add_argument(
        "--spread-direction",
        default="rtl",
        choices=list(SPREAD_DIRECTIONS),
        help="Reading order when splitting double-page spreads: rtl (right->left, e.g. vertical CJK/manga) or ltr (left->right)",
    )
    parser.add_argument("--temperature", type=float, default=0.15, help="Sampling temperature (0.0~0.3 recommended)")
    parser.add_argument("--presence-penalty", type=float, default=0.3, help="Presence penalty for OpenAI-compatible endpoints (0.0=omit)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens per page (or per half when split)")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="Max retries per page on transient or quality failure")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (1 for llama.cpp single-slot; 2-4 for vLLM/Gemini)")
    parser.add_argument("--crop", default="", help="Optional crop margins 'top,bottom,left,right' in 0..0.45 (requires Pillow)")
    parser.add_argument("--max-image-side", type=int, default=0, help="Optional max image side resize (requires Pillow, 0=off)")
    parser.add_argument("--no-chat-template-kwargs", action="store_true", help="Do not send chat_template_kwargs (if server rejects extra fields)")
    parser.add_argument("--force", action="store_true", help="Re-run OCR on all pages ignoring existing cache")
    parser.add_argument("--retry-failed", action="store_true", help="Re-run pages marked failed/empty or flagged by quality audit (repetition, missing OCR, duplicate OCR)")
    parser.add_argument("--audit-only", action="store_true", help="Audit existing OCR checkpoint without calling the vision API")
    parser.add_argument("--no-image-check", action="store_true", help="Skip Pillow image ink-density checks during OCR and audit")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N pages (0 = all, useful for quick testing)")
    args = parser.parse_args()

    provider = normalize_ocr_provider(args.provider)
    thinking = normalize_ocr_thinking(args.thinking)
    split_spread = normalize_spread_split_mode(args.split_spread)
    spread_direction = normalize_spread_direction(args.spread_direction)

    resolved_api_base = str(args.api_base or "").strip()
    if not resolved_api_base:
        resolved_api_base = GEMINI_DEFAULT_API_BASE if provider == "gemini" else OPENAI_DEFAULT_API_BASE
    resolved_model = str(args.model or "").strip()
    if not resolved_model:
        resolved_model = GEMINI_DEFAULT_OCR_MODEL if provider == "gemini" else OPENAI_DEFAULT_OCR_MODEL
    resolved_api_key = str(args.api_key or "").strip()
    if not resolved_api_key:
        if provider == "gemini":
            resolved_api_key = str(os.environ.get("GEMINI_API_KEY") or "").strip()
        else:
            resolved_api_key = str(os.environ.get("LOCAL_LLM_API_KEY") or "sk-local").strip()

    out_path = Path(args.output)
    crop_margins = parse_crop_margins(args.crop)
    input_dir = Path(args.input_dir)

    if args.audit_only:
        if not out_path.is_file():
            print(f"[ERROR] Checkpoint file not found: {out_path}", file=sys.stderr)
            sys.exit(1)
        checkpoint = load_checkpoint(out_path)
        report = audit_ocr_checkpoint(
            checkpoint,
            input_dir=input_dir if input_dir.is_dir() else None,
            crop_margins=crop_margins,
            source_lang=args.source_lang,
            check_images=not args.no_image_check,
        )
        _print_audit_report(report, out_path)
        if report["failed_count"] > 0:
            sys.exit(2)
        return

    if split_spread != "off" and not HAS_PIL:
        print(
            "[ERROR] Pillow (PIL) is required when using --split-spread auto/always. Install with: pip install pillow",
            file=sys.stderr,
        )
        sys.exit(1)

    if not input_dir.is_dir():
        print(f"[ERROR] Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    images = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=natural_key,
    )
    if not images:
        print(f"[ERROR] No images found in {input_dir}", file=sys.stderr)
        sys.exit(1)
    if args.limit > 0:
        images = images[: args.limit]

    checkpoint = load_checkpoint(out_path)
    ocr_sys_prompt, ocr_user_prompt = get_ocr_prompts(args.source_lang)
    checkpoint["meta"] = {
        "input_dir": str(input_dir.resolve()),
        "provider": provider,
        "model": resolved_model,
        "api_base": resolved_api_base,
        "source_lang": str(args.source_lang or "auto").strip() or "auto",
        "thinking": thinking,
        "split_spread": split_spread,
        "spread_direction": spread_direction,
        "total_images": len(images),
        "page_order": [p.name for p in images],
        "crop_margins": list(crop_margins),
    }

    scoped_order = [p.name for p in images] if args.limit > 0 else None
    audit_failed_set: set[str] = set()
    if args.retry_failed and checkpoint["pages"]:
        pre_audit = audit_ocr_checkpoint(
            checkpoint,
            input_dir=input_dir,
            crop_margins=crop_margins,
            source_lang=args.source_lang,
            check_images=not args.no_image_check,
            page_order=scoped_order,
        )
        audit_failed_set = set(pre_audit["failed_pages"])
        if audit_failed_set:
            print(
                f"[INFO] Pre-retry quality audit flagged {len(audit_failed_set)} anomalous page(s) for re-OCR.",
                flush=True,
            )

    pending: list[tuple[int, Path]] = []
    for idx, img_path in enumerate(images, start=1):
        entry = checkpoint["pages"].get(img_path.name)
        if args.force or entry is None:
            pending.append((idx, img_path))
        elif args.retry_failed and (
            entry.get("status") != "ok"
            or not str(entry.get("text") or "").strip()
            or img_path.name in audit_failed_set
        ):
            pending.append((idx, img_path))

    print(
        f"[INFO] Found {len(images)} images, {len(images) - len(pending)} cached, "
        f"{len(pending)} to OCR (provider={provider}, model={resolved_model}, workers={args.workers}, "
        f"thinking={thinking}, split_spread={split_spread}:{spread_direction}).",
        flush=True,
    )

    if pending and provider == "gemini" and not resolved_api_key:
        print(
            "[ERROR] GEMINI_API_KEY is not set. Pass --api-key or set the GEMINI_API_KEY environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    capabilities = OcrEndpointCapabilities(
        send_template_kwargs=not args.no_chat_template_kwargs,
        send_reasoning_effort=True,
    )
    lock = threading.Lock()
    failed_pages: list[str] = []

    def process_one(item: tuple[int, Path]):
        idx, img_path = item
        key = img_path.name
        t0 = time.time()
        last_err: str | None = None
        last_quality_result: dict | None = None
        last_issues: list[dict] = []

        img_sha = compute_image_sha256(img_path)
        img_metrics = (
            analyze_image_text_metrics(img_path, crop_margins=crop_margins)
            if (not args.no_image_check and HAS_PIL)
            else None
        )

        for attempt in range(1, max(1, args.retries) + 1):
            attempt_temp, attempt_pen = _compute_retry_sampling(
                args.temperature, args.presence_penalty, attempt, last_issues
            )
            try:
                result = ocr_page_with_spread_support(
                    img_path,
                    provider=provider,
                    api_base=resolved_api_base,
                    model=resolved_model,
                    crop_margins=crop_margins,
                    max_side=args.max_image_side,
                    split_spread=split_spread,
                    spread_direction=spread_direction,
                    temperature=attempt_temp,
                    presence_penalty=attempt_pen,
                    max_tokens=args.max_tokens,
                    api_key=resolved_api_key,
                    timeout=args.timeout,
                    send_disable_thinking=not args.no_chat_template_kwargs,
                    thinking=thinking,
                    system_prompt=ocr_sys_prompt,
                    user_prompt=ocr_user_prompt,
                    capabilities=capabilities,
                )
                text = result["text"]
                is_illust = is_pure_illustration_text(text)
                page_issues = detect_page_ocr_issues(
                    text,
                    raw_text=result["raw_text"],
                    finish_reason=result["finish_reason"],
                    is_illustration=is_illust,
                    source_lang=args.source_lang,
                    image_metrics=img_metrics,
                    reasoning=result.get("reasoning"),
                )
                if _has_error_issue(page_issues):
                    last_quality_result = result
                    last_issues = page_issues
                    last_err = _format_issues_summary(page_issues)
                    if attempt < args.retries:
                        wait_s = min(30, 2 ** attempt)
                        print(
                            f"[WARN {idx}/{len(images)}] {key} attempt {attempt}/{args.retries} quality check failed "
                            f"(temp={attempt_temp}, pen={attempt_pen}): {last_err}; retrying in {wait_s}s...",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(wait_s)
                    continue

                elapsed = round(time.time() - t0, 2)
                entry_data: dict = {
                    "page": key,
                    "status": "ok",
                    "is_illustration": is_illust,
                    "text": text,
                    "elapsed_s": elapsed,
                }
                if result.get("finish_reason"):
                    entry_data["finish_reason"] = result["finish_reason"]
                if result.get("split_applied"):
                    entry_data["split_halves"] = result.get("split_halves") or []
                    if result.get("skipped_halves"):
                        entry_data["skipped_halves"] = result["skipped_halves"]
                if img_sha:
                    entry_data["img_sha256"] = img_sha
                if img_metrics is not None:
                    entry_data["img_metrics"] = img_metrics
                if page_issues:
                    entry_data["issues"] = page_issues

                with lock:
                    checkpoint["pages"][key] = entry_data
                    atomic_write_json(out_path, checkpoint)
                tag = "ILLUSTRATION" if is_illust else f"{len(text)} chars"
                split_tag = ""
                if result.get("split_applied"):
                    halves_str = "+".join(result.get("split_halves") or [])
                    split_tag = f", split={halves_str}"
                print(f"[OK {idx}/{len(images)}] {key} ({elapsed}s, {tag}{split_tag})", flush=True)
                return
            except Exception as exc:
                last_err = str(exc)
                last_issues = []
                if attempt < args.retries:
                    wait_s = min(30, 2 ** attempt)
                    print(
                        f"[WARN {idx}/{len(images)}] {key} attempt {attempt}/{args.retries} failed: {last_err}; retrying in {wait_s}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)

        elapsed = round(time.time() - t0, 2)
        if last_quality_result is not None and last_issues:
            failed_entry: dict = {
                "page": key,
                "status": "failed_quality",
                "is_illustration": is_pure_illustration_text(last_quality_result["text"]),
                "text": last_quality_result["text"],
                "elapsed_s": elapsed,
                "error": last_err,
                "issues": last_issues,
            }
            if last_quality_result.get("finish_reason"):
                failed_entry["finish_reason"] = last_quality_result["finish_reason"]
        else:
            failed_entry = {
                "page": key,
                "status": "error",
                "is_illustration": False,
                "text": "",
                "error": last_err,
            }
        if img_sha:
            failed_entry["img_sha256"] = img_sha
        if img_metrics is not None:
            failed_entry["img_metrics"] = img_metrics

        with lock:
            checkpoint["pages"][key] = failed_entry
            atomic_write_json(out_path, checkpoint)
            failed_pages.append(key)
        print(f"[FAIL {idx}/{len(images)}] {key}: {last_err}", file=sys.stderr, flush=True)

    if pending:
        if args.workers <= 1:
            for item in pending:
                process_one(item)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(process_one, pending))
    else:
        atomic_write_json(out_path, checkpoint)
        print(f"[INFO] No pages to OCR. Running quality audit on existing output: {out_path}", flush=True)

    # Post-batch full-book quality audit (catches cross-page duplicates, partial missing OCR, script outliers)
    post_audit = audit_ocr_checkpoint(
        checkpoint,
        input_dir=input_dir,
        crop_margins=crop_margins,
        source_lang=args.source_lang,
        check_images=not args.no_image_check,
        page_order=scoped_order,
    )
    dirty_after_audit = False
    for key in post_audit["failed_pages"]:
        entry = checkpoint["pages"].get(key)
        p_issues = post_audit["pages"].get(key, [])
        if isinstance(entry, dict) and entry.get("status") == "ok" and _has_error_issue(p_issues):
            entry["status"] = "failed_quality"
            entry["issues"] = p_issues
            entry["error"] = _format_issues_summary(p_issues)
            dirty_after_audit = True
        if key not in failed_pages:
            failed_pages.append(key)

    if dirty_after_audit:
        atomic_write_json(out_path, checkpoint)

    _print_audit_report(post_audit, out_path)
    print(f"[DONE] Saved OCR results to {out_path}", flush=True)
    if failed_pages:
        print(
            f"[WARN] {len(failed_pages)} pages failed or flagged by quality audit: {', '.join(failed_pages)}. "
            "Re-run with --retry-failed to retry only failed/anomalous pages.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
