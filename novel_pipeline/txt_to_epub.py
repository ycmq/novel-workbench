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
import difflib
import html
import io
import mimetypes
import re
import sys
import unicodedata
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


DIALOGUE_START_CHARS = ("「", "『", "“", "‘", "（", "(", "—", "─", "―", "…")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
ILLUST_TAG_RE = re.compile(r"^【插画[：:]\s*([^】]+?)\s*】$")
MD_HEADING_RE = re.compile(r"^(#{1,3})[\s\u3000]+(.+?)\s*$")

_CN_NUM_CHARS = "零〇一二三四五六七八九十百千万两兩壹贰叁肆伍陆柒捌玖拾廿卅"
_NUM_TOKEN = rf"(?:[{_CN_NUM_CHARS}]+|[0-9０-９]+|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ]+|[IVXLCDM]+)"

_PART_HEADING_RE = re.compile(
    rf"^(?:第{_NUM_TOKEN}[部卷篇辑](?:[\s\u3000：:·・\-—／/].{{0,40}})?|"
    rf"(?:Part|Book|Volume|Vol\.?|Act)[\s\u3000]+(?:[0-9]+|[IVXLCDM]+)(?:[\s：:\-—·/].{{0,45}})?)$",
    re.IGNORECASE,
)

_SPECIAL_SECTION_NAMES = (
    r"序章|序幕|序曲|楔子|引子|前言|开篇|终章|终幕|尾声|尾章|结局|后记|後記|"
    r"番外篇|番外|外传|外傳|特别篇|特別篇|特典|闲话|閑話|间章|間章|幕间|幕間|断章|斷章|"
    r"解说|解説|附录|附錄|致谢|致謝|人物介绍|登场人物|电子版SS|新作掌编|新作短篇|"
    r"プロローグ|エピローグ|インタールード|あとがき"
)

STD_CHAPTER_RE = re.compile(
    rf"^(?:第{_NUM_TOKEN}[章話话节節回幕折集讲講](?:[\s\u3000：:·・\-—／/].{{0,45}}|.{{0,30}})?|"
    rf"(?:{_SPECIAL_SECTION_NAMES})(?:[{_CN_NUM_CHARS}0-9０-９]{{1,3}})?(?:[\s\u3000：:·・\-—／/].{{0,45}})?|"
    rf"序[\s\u3000：:·・\-—／/].{{1,45}})$"
)

_ENGLISH_CHAPTER_RE = re.compile(
    r"^(?:(?:Chapter|Episode|Stage|Phase|Scene)\s+"
    r"(?:[0-9]+|[IVXLCDM]+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve)"
    r"(?:[\s：:\-—·/].{0,50})?"
    r"|(?:Prologue|Epilogue|Interlude|Afterword|Prelude|Appendix)"
    r"(?:\s+(?:[0-9]+|[IVXLCDM]+))?(?:[\s：:\-—·/].{0,45})?)$",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:[一二三四五六七八九十百]+[、．.]|（[一二三四五六七八九十百]+）|\([一二三四五六七八九十百]+\))"
    r"\s*\S.{0,28}"
    r"|(?:[0-9]{1,2}[、．.]|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ][、．.\s])\s*[^\s0-9].{0,28})$"
)

_BARE_CHAPTER_PREFIX_RE = re.compile(
    rf"^(?:第{_NUM_TOKEN}[章話话节節回幕部卷篇辑]|"
    rf"(?:{_SPECIAL_SECTION_NAMES})(?:[{_CN_NUM_CHARS}0-9０-９]{{1,3}})?|"
    rf"(?:Chapter|Episode|Part|Book|Volume|Act)\s+(?:[0-9]+|[IVXLCDM]+)|"
    rf"(?:Prologue|Epilogue|Interlude|Afterword))$",
    re.IGNORECASE,
)

_CH_NUM_EXTRACT_RE = re.compile(
    rf"^(?:第(?P<cn>{_NUM_TOKEN})(?P<unit>[章話话节節回幕部卷篇辑])|"
    rf"(?P<en_unit>Chapter|Episode|Part|Book|Volume|Act)\s+(?P<en_num>[0-9]+|[IVXLCDM]+))",
    re.IGNORECASE,
)

_CHAPTER_NARRATIVE_CONT_CHARS = set(
    "的是里中就很写说讲开已也还并让把被给在从对与和却但而呢吗吧了着过才都又再没不这那其实"
)

_TOC_STANDALONE_KEYS = {"目录", "目次", "もくじ", "contents", "tableofcontents", "index"}

_INLINE_TOC_SPLIT_RE = re.compile(
    rf"(?=(?:第{_NUM_TOKEN}[章話话节節回幕部卷篇辑]|"
    rf"(?:{_SPECIAL_SECTION_NAMES})(?:[\s\u3000：:·・\-—／/]|$|(?=[第序终尾后番外特新]))|"
    rf"(?:Chapter|Episode|Part)\s+[0-9IVX]+|Prologue|Epilogue|Afterword))"
)

_INLINE_TOC_CREDIT_CUT_RE = re.compile(
    r"(?:封面设计|封面插画|装帧|装帧设计|插画设计|发行人|出版发行|本书电子版|版权所有|※)"
)

END_PUNCT_RE = re.compile(r"[。！？!?：:；;，,、…—─―」』”’）\)]$")
HAS_WORD_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9]")
DECORATIVE_PREFIX_RE = re.compile(r"^[\*＊◇◆☆★■□●○※•·~～=\-─―]+")
_TIME_TOKEN = (
    r"(?:(?:凌晨|早上|清晨|上午|中午|下午|傍晚|晚上|深夜|午夜|次日|翌日|同日|当天|数日后|数小时后|几天后|"
    r"舰内时间|当地时间|北京时间|东京时间|标准时间|伦敦标准时间)?"
    r"(?:[零〇一二三四五六七八九十百千万两兩0-9０-９]+[年月日天号號时時点點分秒])+"
    r"|[0-9０-９]{1,2}[:：][0-9０-９]{2}(?:[:：][0-9０-９]{2})?|"
    r"[DTdt][+\-＋－][0-9０-９]+)"
)
PURE_TIME_DATE_RE = re.compile(rf"^{_TIME_TOKEN}(?:[\s\u3000/／\-－—·]+{_TIME_TOKEN})*$")
XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

_CN_DIGIT_MAP = {
    "零": 0, "〇": 0, "一": 1, "壹": 1, "二": 2, "贰": 2, "两": 2, "兩": 2,
    "三": 3, "叁": 3, "四": 4, "肆": 4, "五": 5, "伍": 5, "六": 6, "陆": 6,
    "七": 7, "柒": 7, "八": 8, "捌": 8, "九": 9, "玖": 9,
}
_CN_UNIT_MAP = {"十": 10, "拾": 10, "廿": 20, "卅": 30, "百": 100, "千": 1000, "万": 10000}
_ROMAN_UNICODE_MAP = {
    "Ⅰ": 1, "Ⅱ": 2, "Ⅲ": 3, "Ⅳ": 4, "Ⅴ": 5, "Ⅵ": 6,
    "Ⅶ": 7, "Ⅷ": 8, "Ⅸ": 9, "Ⅹ": 10, "Ⅺ": 11, "Ⅻ": 12,
}
_ROMAN_ASCII_VAL = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_EN_WORD_NUM_MAP = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def cn_numeral_to_int(raw: str) -> int | None:
    """Convert Arabic, Chinese, Unicode Roman, ASCII Roman, or English word numerals to int."""
    s = unicodedata.normalize("NFKC", str(raw or "")).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s.lower() in _EN_WORD_NUM_MAP:
        return _EN_WORD_NUM_MAP[s.lower()]
    if s in _ROMAN_UNICODE_MAP:
        return _ROMAN_UNICODE_MAP[s]
    if all(ch in _ROMAN_ASCII_VAL for ch in s.upper()) and len(s) <= 10:
        total = 0
        prev = 0
        for ch in reversed(s.upper()):
            v = _ROMAN_ASCII_VAL[ch]
            if v < prev:
                total -= v
            else:
                total += v
                prev = v
        return total if total > 0 else None

    # Pure positional Chinese digits like 二〇 -> 20
    if all(ch in _CN_DIGIT_MAP for ch in s):
        val = 0
        for ch in s:
            val = val * 10 + _CN_DIGIT_MAP[ch]
        return val

    if not all(ch in _CN_DIGIT_MAP or ch in _CN_UNIT_MAP for ch in s):
        return None

    total = 0
    section = 0
    num = 0
    for ch in s:
        if ch in _CN_DIGIT_MAP:
            num = _CN_DIGIT_MAP[ch]
        elif ch in ("廿", "卅"):
            section += _CN_UNIT_MAP[ch]
            num = 0
        elif ch == "万":
            section = (section + num) * 10000
            total += section
            section = 0
            num = 0
        else:
            unit = _CN_UNIT_MAP[ch]
            if num == 0 and unit == 10 and section == 0:
                num = 1
            section += num * unit
            num = 0
    return total + section + num


def normalize_chapter_numerals(text: str) -> str:
    """Canonicalize fullwidth chars and chapter numerals (e.g. 第一章 -> 第1章, Chapter II -> Chapter 2)."""
    s = unicodedata.normalize("NFKC", str(text or ""))

    def _repl_cn(m: re.Match) -> str:
        val = cn_numeral_to_int(m.group(1))
        if val is None:
            return m.group(0)
        unit = m.group(2)
        if unit in ("話",):
            unit = "话"
        elif unit in ("節",):
            unit = "节"
        elif unit in ("講",):
            unit = "讲"
        return f"第{val}{unit}"

    s = re.sub(rf"第({_NUM_TOKEN})([章話话节節回幕部卷篇辑折集讲講])", _repl_cn, s)

    def _repl_en(m: re.Match) -> str:
        val = cn_numeral_to_int(m.group(2))
        return f"{m.group(1)} {val}" if val is not None else m.group(0)

    s = re.sub(
        r"\b(Chapter|Episode|Part|Book|Volume|Act|Stage|Phase|Scene)\s+"
        r"([0-9]+|[IVXLCDM]+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve)\b",
        _repl_en,
        s,
        flags=re.IGNORECASE,
    )
    return s


def strip_toc_page_number(text: str, aggressive: bool = False) -> str:
    """Strip trailing printed TOC dot-leaders and page numbers while keeping real titles intact."""
    s = str(text or "").strip()
    if not s:
        return s
    # Explicit dot/dash leaders or tab + page number, or explicit p.12 / 12页
    s = re.sub(r"[\s\u3000]*(?:[\.·•・…─―\-]{2,}|\t+)[\s\u3000]*[pP]?\.?\s*[0-9０-９]{1,4}\s*[页頁]?\s*$", "", s)
    s = re.sub(r"[\s\u3000]+(?:[pP]\.?\s*[0-9０-９]{1,4}|[0-9０-９]{1,4}\s*[页頁])\s*$", "", s)
    if aggressive:
        m = re.match(r"^(.+?)[\s\u3000]+[0-9０-９]{1,4}$", s)
        if m:
            head = m.group(1).strip()
            # Never strip the chapter number itself (e.g. "Chapter 1" or "Part 2")
            if head and not re.match(r"^(?:Chapter|Episode|Part|Book|Volume|Vol\.?|Act|Stage|Phase|Scene|No\.?|#)$", head, re.IGNORECASE):
                s = head
    return s.strip()


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def sanitize_filename(name: str) -> str:
    cleaned = INVALID_FILENAME_RE.sub("_", name).strip().strip(".")
    return cleaned or "book_zh"


def xml_clean(text: str) -> str:
    return XML_ILLEGAL_RE.sub("", text)


def normalize_heading_key(text: str) -> str:
    """Normalize a heading for tolerant matching (NFKC, numeral canonicalization, strip spaces & punctuation)."""
    s = strip_toc_page_number(text, aggressive=False)
    s = normalize_chapter_numerals(s)
    s = re.sub(r"[\s\u3000·•・—－\-~～／/：:、]+", "", s)
    s = s.strip("「」『』“”‘’[]【】()（）《》〈〉◆◇●○★☆◎※■□。！？!?；;,")
    return s.lower()


def _extract_chapter_seq(text: str) -> tuple[str, int] | None:
    """Extract canonical (unit_group, number) from a numbered chapter heading for sequence auditing & matching."""
    norm = normalize_chapter_numerals(str(text or "").strip())
    m = _CH_NUM_EXTRACT_RE.match(norm)
    if not m:
        return None
    if m.group("cn"):
        val = cn_numeral_to_int(m.group("cn"))
        unit = m.group("unit")
        if val is not None:
            return (f"cn:{unit}", val)
    elif m.group("en_num"):
        val = cn_numeral_to_int(m.group("en_num"))
        unit = (m.group("en_unit") or "").lower()
        if val is not None:
            return (f"en:{unit}", val)
    return None


def _split_inline_toc_chunk(chunk: str) -> list[str]:
    """Split an OCR-merged inline TOC string like '序章第一章 不老的少女第二章 ...' into titles."""
    cleaned = _INLINE_TOC_CREDIT_CUT_RE.split(chunk, maxsplit=1)[0].strip()
    if not cleaned:
        return []
    parts = [p.strip(" \u3000·•・|｜/／") for p in _INLINE_TOC_SPLIT_RE.split(cleaned) if p and p.strip()]
    out: list[str] = []
    for p in parts:
        p = strip_toc_page_number(p, aggressive=False)
        if p and len(p) <= 45:
            out.append(p)
    return out


def _is_toc_header_line(s: str) -> bool:
    key = normalize_heading_key(s)
    if key in _TOC_STANDALONE_KEYS and len(s) <= 28:
        return True
    return False


def extract_printed_toc(lines: list[str]) -> tuple[int, int, list[str]]:
    """
    Look in the first 150 non-empty lines for a printed '目录' / '目次' / 'CONTENTS' block
    (including OCR-merged inline TOC lines).
    Returns (toc_start_idx, toc_end_idx_exclusive, toc_titles).
    If no printed TOC is found, returns (-1, -1, []).
    """
    toc_start = -1
    inline_titles: list[str] = []

    for i, raw in enumerate(lines[:150]):
        s = raw.strip()
        if not s:
            continue
        if _is_toc_header_line(s):
            toc_start = i
            break
        # Check for OCR-merged inline TOC line (e.g. "《书名》作者目录序章第一章 ...第二章 ...")
        m_inline = re.search(r"(?:目录|目次|CONTENTS|Table of Contents)\s*[:：]?\s*(.+)$", s, re.IGNORECASE)
        if m_inline:
            prefix = s[: m_inline.start()]
            # Skip narrative prose mentioning "目录" (e.g. "他翻开了目录，看到...")
            if not prefix.endswith(("的", "了", "着", "在", "看", "翻", "开", "查", "找")):
                tail = m_inline.group(1).strip()
                split_cands = _split_inline_toc_chunk(tail)
                if len(split_cands) >= 2:
                    toc_start = i
                    inline_titles = split_cands
                    break

    if toc_start == -1:
        return (-1, -1, [])

    toc_titles: list[str] = []
    seen_keys: set[str] = set()
    toc_end = toc_start + 1

    if inline_titles:
        for title_item in inline_titles:
            k = normalize_heading_key(title_item)
            if k and k not in seen_keys:
                toc_titles.append(title_item)
                seen_keys.add(k)
        return (toc_start, toc_end, toc_titles)

    raw_entries: list[str] = []
    for i in range(toc_start + 1, min(len(lines), toc_start + 150)):
        s = lines[i].strip()
        if not s:
            continue
        if ILLUST_TAG_RE.match(s):
            # Allow a decorative illustration right after "目录" header if TOC items follow
            if not raw_entries and i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith(DIALOGUE_START_CHARS) and "。" not in nxt and len(nxt) <= 50:
                    toc_end = i + 1
                    continue
            toc_end = i
            break
        if MD_HEADING_RE.match(s):
            toc_end = i
            break
        # Check if a long line is actually concatenated chapter markers from OCR
        if len(s) > 45 and "。" not in s and not s.startswith(DIALOGUE_START_CHARS):
            inline_sub = _split_inline_toc_chunk(s)
            if len(inline_sub) >= 2:
                first_k = normalize_heading_key(inline_sub[0])
                if first_k and first_k in seen_keys:
                    toc_end = i
                    break
                for item in inline_sub:
                    ki = normalize_heading_key(item)
                    if ki and ki not in seen_keys:
                        raw_entries.append(item)
                        seen_keys.add(ki)
                toc_end = i + 1
                continue

        # A real narrative sentence or dialogue marks the end of the printed TOC
        if s.startswith(DIALOGUE_START_CHARS) or ("。" in s) or len(s) > 85:
            toc_end = i
            break

        # Strip decorative bullet prefix if present
        cleaned = re.sub(r"^[●○◆◇■□★☆◎※・•]+\s*", "", s).strip()
        if not cleaned:
            toc_end = i + 1
            continue

        # If this line (or this line + next line for 2-line headings) repeats an already-seen TOC title,
        # the body's first chapter has started!
        k_whole = normalize_heading_key(cleaned)
        if k_whole and k_whole in seen_keys:
            toc_end = i
            break
        if i + 1 < len(lines):
            nxt_clean = re.sub(r"^[●○◆◇■□★☆◎※・•]+\s*", "", lines[i + 1].strip()).strip()
            if nxt_clean and normalize_heading_key(f"{cleaned} {nxt_clean}") in seen_keys:
                toc_end = i
                break

        # Handle space-separated multi-title TOC lines (common when OCR joins short TOC rows)
        parts = [p.strip() for p in re.split(r"[\s\u3000]+", cleaned) if p.strip()]
        if len(parts) >= 3 and all(len(p) <= 18 for p in parts) and not re.search(r"[\.…─\-]{2,}|^[第CcPp]", cleaned):
            if normalize_heading_key(parts[0]) in seen_keys:
                toc_end = i
                break
            for p in parts:
                kp = normalize_heading_key(p)
                if kp and kp not in seen_keys:
                    raw_entries.append(p)
                    seen_keys.add(kp)
        else:
            if k_whole and k_whole not in seen_keys:
                raw_entries.append(cleaned)
                seen_keys.add(k_whole)

        toc_end = i + 1

    # Detect whether this TOC consistently uses trailing space + page numbers (e.g. "第一章 动乱 15")
    trailing_num_count = sum(
        1
        for e in raw_entries
        if re.search(r"[\s\u3000]+[0-9０-９]{1,4}$", e)
        and not re.match(r"^(?:Chapter|Episode|Part|Book|Volume|Vol\.?|Act)\s+[0-9０-９]+$", e, re.IGNORECASE)
    )
    aggressive_pg = trailing_num_count >= 2 and trailing_num_count >= len(raw_entries) * 0.4

    final_seen: set[str] = set()
    for entry in raw_entries:
        stripped = strip_toc_page_number(entry, aggressive=aggressive_pg)
        k = normalize_heading_key(stripped)
        if k and k not in final_seen:
            toc_titles.append(stripped)
            final_seen.add(k)

    return (toc_start, toc_end, toc_titles)


def is_short_standalone_heading(s: str) -> bool:
    """Heuristic for novels whose chapter titles are short standalone phrases without '第X章'."""
    if not s or len(s) > 16:
        return False
    if s.startswith(DIALOGUE_START_CHARS) or ILLUST_TAG_RE.match(s):
        return False
    if END_PUNCT_RE.search(s):
        return False
    if any(ch in s for ch in ("。", "，", "、", "！", "？")):
        return False
    if not HAS_WORD_CHAR_RE.search(s):
        return False
    if DECORATIVE_PREFIX_RE.match(s):
        return False
    if PURE_TIME_DATE_RE.match(s):
        return False
    return True


def _has_balanced_quoted_ending(s: str) -> bool:
    """Allow titles like '第十章 「准备前进。前进！」' where ending punct is inside quotes."""
    pairs = (("「", "」"), ("『", "』"), ("“", "”"), ("《", "》"))
    for op, cl in pairs:
        if s.endswith(cl) and op in s and s.rfind(op) < len(s) - 1:
            return True
    return False


def _looks_like_narrative_sentence(s: str, has_structural_prefix: bool = False) -> bool:
    """Reject body narrative sentences that accidentally start with chapter-like words."""
    if not s:
        return True
    if s.startswith(DIALOGUE_START_CHARS):
        return True
    if PURE_TIME_DATE_RE.match(s):
        return True
    if _has_balanced_quoted_ending(s) and has_structural_prefix:
        # Ensure prefix before the quote does not contain narrative punctuation
        q_pos = min((s.find(q) for q in ("「", "『", "“", "《") if q in s), default=len(s))
        prefix = s[:q_pos]
        if any(ch in prefix for ch in ("。", "，", "；")):
            return True
        return False
    if s.endswith(("。", "，", "；", "：", ":", "、", "…", "」", "』", "”", "’")):
        return True
    if not has_structural_prefix and END_PUNCT_RE.search(s):
        return True
    if any(ch in s for ch in ("。", "；")):
        return True
    if "，" in s and len(s) > 20:
        return True
    return False


def match_standard_heading(s: str) -> tuple[str, str, int] | None:
    """
    Match structural headings across Chinese, Japanese, and English novels with
    false-positive guards against narrative prose sentences.
    Returns (title, source, default_level) or None.
    """
    if not s or len(s) > 65 or ILLUST_TAG_RE.match(s):
        return None
    if s.startswith(DIALOGUE_START_CHARS) or DECORATIVE_PREFIX_RE.match(s) or PURE_TIME_DATE_RE.match(s):
        return None

    # 1. Part / Volume / Book level (L1)
    if _PART_HEADING_RE.match(s):
        if not _looks_like_narrative_sentence(s, has_structural_prefix=True):
            # Guard against "第一部作品..." narrative continuation
            m_cn = re.match(rf"^第{_NUM_TOKEN}[部卷篇辑]([^\s\u3000：:·・\-—／/])", s)
            if not (m_cn and m_cn.group(1) in _CHAPTER_NARRATIVE_CONT_CHARS):
                return (s, "part_heading", 1)

    # 2. Chinese / Japanese standard chapter or special section
    if STD_CHAPTER_RE.match(s):
        if not _looks_like_narrative_sentence(s, has_structural_prefix=True):
            m_cn = re.match(rf"^第{_NUM_TOKEN}[章話话节節回幕折集讲講]([^\s\u3000：:·・\-—／/])", s)
            if m_cn and m_cn.group(1) in _CHAPTER_NARRATIVE_CONT_CHARS:
                return None
            # Also guard special section followed directly by narrative particle (e.g. "后记里提到...")
            m_sp = re.match(rf"^(?:{_SPECIAL_SECTION_NAMES})([^\s\u3000：:·・\-—／/{_CN_NUM_CHARS}0-9０-９])", s)
            if m_sp:
                return None
            return (s, "std_regex", 1)

    # 3. English standard chapters
    if _ENGLISH_CHAPTER_RE.match(s):
        if not _looks_like_narrative_sentence(s, has_structural_prefix=True):
            return (s, "english_heading", 1)

    return None


def _is_valid_multiline_subtitle(s: str) -> bool:
    """Check whether the line immediately after a bare '第一章' / 'Chapter 1' is a real subtitle."""
    if not s or len(s) > 32:
        return False
    if ILLUST_TAG_RE.match(s) or MD_HEADING_RE.match(s):
        return False
    if s.startswith(DIALOGUE_START_CHARS) or DECORATIVE_PREFIX_RE.match(s) or PURE_TIME_DATE_RE.match(s):
        return False
    if END_PUNCT_RE.search(s) or any(ch in s for ch in ("。", "，", "；")):
        return False
    if match_standard_heading(s) is not None:
        return False
    if not HAS_WORD_CHAR_RE.search(s):
        return False
    return True


def _parse_bilingual_pairs(bilingual_text: str) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """
    Parse `*_bilingual.txt` (`JP: ...` / `ZH: ...` or `SRC: ...` / `DST: ...`) into:
      - zh_norm_to_src_norms: maps normalized translated line -> set of normalized source lines
      - src_norm_to_zh_norms: maps normalized source line -> list of normalized translated lines
    """
    zh_to_src: dict[str, set[str]] = {}
    src_to_zh: dict[str, list[str]] = {}
    if not bilingual_text or not bilingual_text.strip():
        return zh_to_src, src_to_zh

    cur_src: str | None = None
    src_prefix_re = re.compile(r"^(?:JP|SRC|ORIG|EN|KO)\s*:\s*(.*)$", re.IGNORECASE)
    dst_prefix_re = re.compile(r"^(?:ZH|DST|TRANS|CN)\s*:\s*(.*)$", re.IGNORECASE)

    for raw in bilingual_text.splitlines():
        line = raw.strip()
        if not line:
            cur_src = None
            continue
        ms = src_prefix_re.match(line)
        if ms:
            cur_src = ms.group(1).strip()
            continue
        md = dst_prefix_re.match(line)
        if md and cur_src is not None:
            dst = md.group(1).strip()
            ks = normalize_heading_key(cur_src)
            kd = normalize_heading_key(dst)
            if ks and kd:
                zh_to_src.setdefault(kd, set()).add(ks)
                lst = src_to_zh.setdefault(ks, [])
                if kd not in lst:
                    lst.append(kd)
            cur_src = None
    return zh_to_src, src_to_zh


_SPECIAL_SYNONYM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PROLOGUE", ("序章", "序幕", "序曲", "楔子", "引子", "前言", "开篇", "プロローグ", "prologue", "prelude")),
    ("EPILOGUE", ("终章", "终幕", "尾声", "尾章", "结局", "エピローグ", "epilogue")),
    ("INTERLUDE", ("间章", "間章", "幕间", "幕間", "闲话", "閑話", "断章", "斷章", "インタールード", "interlude")),
    ("AFTERWORD", ("后记", "後記", "致谢", "致謝", "あとがき", "afterword")),
    ("EXTRA", ("番外篇", "番外", "外传", "外傳", "特别篇", "特別篇", "特典", "新作掌编", "新作短篇", "电子版ss", "appendix")),
)


def _canonicalize_special_section(norm_key: str) -> tuple[str | None, str]:
    """Map special-section synonyms (e.g. 终章/尾声 -> EPILOGUE) and return (group_id, remaining_subtitle)."""
    for gid, prefixes in _SPECIAL_SYNONYM_GROUPS:
        for pref in prefixes:
            if norm_key.startswith(pref):
                return (gid, norm_key[len(pref):])
    return (None, norm_key)


def _score_toc_candidate(toc_title: str, cand_line: str) -> tuple[float, str]:
    """Score how likely `cand_line` is the body heading corresponding to `toc_title`."""
    if not cand_line or len(cand_line) > 65 or ILLUST_TAG_RE.match(cand_line):
        return (0.0, "")
    if cand_line.startswith(DIALOGUE_START_CHARS) or DECORATIVE_PREFIX_RE.match(cand_line):
        return (0.0, "")
    if PURE_TIME_DATE_RE.match(cand_line):
        return (0.0, "")

    kt = normalize_heading_key(toc_title)
    kc = normalize_heading_key(cand_line)
    if not kt or not kc:
        return (0.0, "")
    if kt == kc:
        return (1.0, "exact_norm")

    # Penalize sentences that clearly read like body prose
    prose_penalty = 0.0
    if "。" in cand_line or "，" in cand_line or cand_line.endswith(("。", "！", "？", "：", ":")):
        if not _has_balanced_quoted_ending(cand_line):
            prose_penalty = 0.35
    if len(cand_line) > max(36, len(toc_title) * 2.5):
        prose_penalty += 0.25

    # Check special-section synonym match (e.g. "终章 列强国之影" vs "尾声 列强国之影")
    gt, sub_gt = _canonicalize_special_section(kt)
    gc, sub_gc = _canonicalize_special_section(kc)
    if gt and gc and gt == gc:
        if sub_gt == sub_gc:
            return (max(0.0, 0.95 - prose_penalty), "special_synonym")
        if sub_gt and sub_gc:
            sub_sim = difflib.SequenceMatcher(None, sub_gt, sub_gc).ratio()
            return (max(0.0, 0.55 + 0.40 * sub_sim - prose_penalty), "special_synonym_fuzzy")

    # Check chapter-number sequence match (e.g. "第3章 王国之影" vs "第三章 王国的阴影")
    seq_t = _extract_chapter_seq(toc_title)
    seq_c = _extract_chapter_seq(cand_line)
    if seq_t and seq_c:
        if seq_t[1] != seq_c[1]:
            return (0.0, "")
        # Same chapter number! Compare remaining subtitle portion
        sub_t = re.sub(r"^(?:第[0-9]+[章话节回幕部卷篇辑]|(?:chapter|episode|part|book|volume|act)[0-9]+)", "", kt)
        sub_c = re.sub(r"^(?:第[0-9]+[章话节回幕部卷篇辑]|(?:chapter|episode|part|book|volume|act)[0-9]+)", "", kc)
        if not sub_t or not sub_c:
            # One side is bare "第3章", the other has subtitle
            score = max(0.0, 0.80 - prose_penalty)
            return (score, "chapter_num_match")
        sub_sim = difflib.SequenceMatcher(None, sub_t, sub_c).ratio()
        score = max(0.0, 0.55 + 0.45 * sub_sim - prose_penalty)
        return (score, "chapter_num_fuzzy")

    # Pure text similarity for unnumbered chapter titles (e.g. "灰色布料" vs "灰色的布料", "纯真" vs "纯粹")
    seq_ratio = difflib.SequenceMatcher(None, kt, kc).ratio()
    set_t = set(kt)
    set_c = set(kc)
    jaccard = len(set_t & set_c) / max(1, len(set_t | set_c))

    contain_bonus = 0.0
    if (kt in kc or kc in kt) and min(len(kt), len(kc)) >= 2:
        len_ratio = min(len(kt), len(kc)) / max(len(kt), len(kc))
        if len_ratio >= 0.55:
            contain_bonus = 0.14 * len_ratio

    heading_bonus = 0.08 if (is_short_standalone_heading(cand_line) or match_standard_heading(cand_line)) else 0.0
    score = max(0.0, min(0.96, 0.62 * seq_ratio + 0.30 * jaccard + contain_bonus + heading_bonus - prose_penalty))
    reason = "fuzzy_similarity" if score >= 0.42 else ""
    return (score, reason)


def audit_toc_structure(
    chapters: list[dict],
    toc_titles: list[str],
    matched_count: int,
    total_non_empty_lines: int,
) -> list[dict]:
    """Run structural health checks on detected chapters to surface missed or noisy headings."""
    warnings: list[dict] = []

    body_chapters = [
        ch for ch in chapters
        if not ch.get("is_continuation")
        and not ch.get("hide_heading")
        and ch.get("source") not in ("printed_toc_block", "frontispiece")
    ]

    # 1. No chapters detected on a substantial book
    if len(body_chapters) == 1 and body_chapters[0].get("source") == "fallback_title" and total_non_empty_lines >= 100:
        warnings.append({
            "code": "no_chapters_detected",
            "severity": "warn",
            "line_no": body_chapters[0].get("line_no", 1),
            "message_zh": f"全书 {total_non_empty_lines} 行未检测到任何章节标题，已回退为单章；可尝试开启短标题检测或手动添加 ## 标题。",
            "message_en": f"No chapter headings detected across {total_non_empty_lines} lines (single fallback chapter). Try short-heading detection or add ## headings.",
            "detail": {"total_lines": total_non_empty_lines},
        })

    # 2. Low printed TOC match rate
    if len(toc_titles) >= 3 and matched_count < len(toc_titles):
        ratio = matched_count / len(toc_titles)
        if ratio < 0.8:
            warnings.append({
                "code": "low_toc_match",
                "severity": "warn",
                "line_no": 1,
                "message_zh": f"印刷目录匹配率偏低：{matched_count}/{len(toc_titles)}（{ratio * 100:.0f}%），请检查下方未匹配项或候选建议。",
                "message_en": f"Low printed TOC match rate: {matched_count}/{len(toc_titles)} ({ratio * 100:.0f}%). Review unmatched items or suggestions below.",
                "detail": {"matched": matched_count, "total": len(toc_titles)},
            })

    # 3. Missing chapter numbers in sequential chapters (e.g. 第1章, 第2章, 第4章)
    by_unit: dict[str, list[tuple[int, int, str]]] = {}
    for ch in body_chapters:
        seq = _extract_chapter_seq(ch.get("title", ""))
        if seq is not None:
            by_unit.setdefault(seq[0], []).append((seq[1], ch.get("line_no", 1), ch.get("title", "")))

    for unit_key, items in by_unit.items():
        if len(items) < 2:
            continue
        for (n1, l1, t1), (n2, l2, t2) in zip(items, items[1:]):
            if n2 > n1 + 1 and (n2 - n1) <= 5:
                missing_nums = list(range(n1 + 1, n2))
                miss_str = ", ".join(str(x) for x in missing_nums)
                warnings.append({
                    "code": "missing_sequence",
                    "severity": "warn",
                    "line_no": l1,
                    "message_zh": f"章节序号疑似跳号：在「{t1}」(L{l1}) 与「{t2}」(L{l2}) 之间可能缺少第 {miss_str} 节/章。",
                    "message_en": f"Possible skipped chapter number(s) [{miss_str}] between '{t1}' (L{l1}) and '{t2}' (L{l2}).",
                    "detail": {"unit": unit_key, "missing": missing_nums, "from_line": l1, "to_line": l2},
                })

    # 4. Oversized or empty chapters
    for ch in body_chapters:
        els = ch.get("elements") or []
        para_count = sum(1 for e in els if e.get("type") == "para")
        char_count = sum(len(e.get("raw_text", "")) for e in els if e.get("type") == "para")
        if para_count > 1200 or char_count > 60000:
            warnings.append({
                "code": "oversized_chapter",
                "severity": "warn",
                "line_no": ch.get("line_no", 1),
                "message_zh": f"章节「{ch['title']}」(L{ch['line_no']}) 篇幅过长（{para_count} 段 / {char_count} 字），内部可能存在漏检分章。",
                "message_en": f"Chapter '{ch['title']}' (L{ch['line_no']}) is very large ({para_count} paras / {char_count} chars); may contain missed headings.",
                "detail": {"title": ch["title"], "paras": para_count, "chars": char_count},
            })
        elif len(els) == 0 and ch.get("source") != "part_heading":
            warnings.append({
                "code": "empty_chapter",
                "severity": "info",
                "line_no": ch.get("line_no", 1),
                "message_zh": f"章节「{ch['title']}」(L{ch['line_no']}) 正文为空，可能是连续标题或误判。",
                "message_en": f"Chapter '{ch['title']}' (L{ch['line_no']}) has 0 body blocks (possible consecutive headings or false positive).",
                "detail": {"title": ch["title"]},
            })

    return warnings


def parse_txt_into_chapters(
    raw_text: str,
    title: str,
    auto_toc: bool = True,
    detect_short_headings: bool = False,
    custom_regex: str = "",
    drop_printed_toc: bool = False,
    bilingual_text: str = "",
) -> tuple[list[dict], dict]:
    """
    Parse TXT into ordered chapters using a multi-stage TOC detection engine:
      1. Printed TOC extraction (standalone, decorated, multilingual, OCR-merged inline, page-number stripped).
      2. Pass 1: Explicit Markdown headings (# / ## / ###) + exact normalized printed TOC matches
         (including 2-line combined headings) + structural regexes (Chinese/Japanese/English/Part/Numbered).
      3. Pass 2: Order-constrained alignment for unmatched printed TOC entries inside anchor windows
         (sibling bilingual alignment -> fuzzy similarity auto-match -> ranked candidate suggestions).
      4. Structural health audit (missing sequence numbers, oversized/empty chapters, match rate).

    Returns (safe_chapters, report).
    """
    raw_text = xml_clean(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    non_empty_lines: list[tuple[int, str]] = [
        (lineno, line.strip())
        for lineno, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip()
    ]
    plain_lines = [s for _, s in non_empty_lines]
    n_lines = len(non_empty_lines)

    toc_start, toc_end, toc_titles = (-1, -1, [])
    if auto_toc:
        toc_start, toc_end, toc_titles = extract_printed_toc(plain_lines)

    toc_key_to_idx: dict[str, int] = {}
    for t_idx, t_title in enumerate(toc_titles):
        k = normalize_heading_key(t_title)
        if k and k not in toc_key_to_idx:
            toc_key_to_idx[k] = t_idx

    custom_pat = re.compile(custom_regex) if custom_regex else None

    # Pre-scan isolated numbered lines so consecutive bulleted lists (1. / 2. / 3.) are never misclassified
    numbered_idxs = {
        idx for idx, (_, s) in enumerate(non_empty_lines)
        if _NUMBERED_HEADING_RE.match(s) and not _looks_like_narrative_sentence(s, has_structural_prefix=True)
    }
    isolated_numbered_idxs = {
        idx for idx in numbered_idxs
        if not any((idx + off) in numbered_idxs for off in (-3, -2, -1, 1, 2, 3))
    }

    # Heading hits keyed by index in non_empty_lines:
    # idx -> {"title": str, "level": int, "source": str, "confidence": str, "consume_next": bool, "toc_idx": int|None}
    heading_by_idx: dict[int, dict] = {}
    consumed_idxs: set[int] = set()
    matched_toc_anchor: dict[int, int] = {}  # toc_idx -> body non_empty_lines idx

    # ---- PASS 1: Explicit MD + Exact Printed TOC (1-line & 2-line) + Structural Regexes ----
    idx = 0
    while idx < n_lines:
        lineno, s = non_empty_lines[idx]
        if toc_start != -1 and toc_start <= idx < toc_end:
            idx += 1
            continue
        if ILLUST_TAG_RE.match(s):
            idx += 1
            continue

        # 1a. Explicit Markdown heading (# / ## / ###)
        m_md = MD_HEADING_RE.match(s)
        if m_md:
            lvl = len(m_md.group(1))
            htitle = m_md.group(2).strip()
            hk = normalize_heading_key(htitle)
            t_idx = toc_key_to_idx.get(hk)
            if t_idx is not None and t_idx not in matched_toc_anchor:
                matched_toc_anchor[t_idx] = idx
            heading_by_idx[idx] = {
                "title": htitle,
                "level": lvl,
                "source": "explicit_md",
                "confidence": "exact",
                "consume_next": False,
                "toc_idx": t_idx,
            }
            idx += 1
            continue

        if not auto_toc or idx < max(0, toc_end):
            idx += 1
            continue

        # 1b. Printed TOC exact match (single line or 2-line combined heading)
        k = normalize_heading_key(s)
        if k and k in toc_key_to_idx and len(s) <= 50 and not s.startswith(DIALOGUE_START_CHARS):
            t_idx = toc_key_to_idx[k]
            if t_idx not in matched_toc_anchor:
                matched_toc_anchor[t_idx] = idx
            heading_by_idx[idx] = {
                "title": toc_titles[t_idx],
                "level": 1,
                "source": "printed_toc",
                "confidence": "exact",
                "consume_next": False,
                "toc_idx": t_idx,
            }
            idx += 1
            continue

        # Two-line combined printed TOC match (e.g. "第一章" + next line "灾害派遣" == TOC "第一章 灾害派遣")
        if toc_key_to_idx and idx + 1 < n_lines:
            next_lineno, next_s = non_empty_lines[idx + 1]
            if (next_lineno - lineno) <= 2 and _is_valid_multiline_subtitle(next_s):
                comb_key = normalize_heading_key(f"{s} {next_s}")
                if comb_key and comb_key in toc_key_to_idx and not s.startswith(DIALOGUE_START_CHARS):
                    t_idx = toc_key_to_idx[comb_key]
                    if t_idx not in matched_toc_anchor:
                        matched_toc_anchor[t_idx] = idx
                    heading_by_idx[idx] = {
                        "title": toc_titles[t_idx],
                        "level": 1,
                        "source": "printed_toc_multiline",
                        "confidence": "exact",
                        "consume_next": True,
                        "toc_idx": t_idx,
                    }
                    consumed_idxs.add(idx + 1)
                    idx += 2
                    continue

        # 1c. Custom regex
        if custom_pat and custom_pat.match(s):
            heading_by_idx[idx] = {
                "title": s,
                "level": 1,
                "source": "custom_regex",
                "confidence": "high",
                "consume_next": False,
                "toc_idx": None,
            }
            idx += 1
            continue

        # 1d. Standard / Part / English structural headings (plus 2-line bare-prefix fusion)
        std_hit = match_standard_heading(s)
        if std_hit is not None:
            htitle, hsrc, hlvl = std_hit
            consume_next = False
            if (
                _BARE_CHAPTER_PREFIX_RE.match(s)
                and idx + 1 < n_lines
                and (non_empty_lines[idx + 1][0] - lineno) <= 2
                and _is_valid_multiline_subtitle(non_empty_lines[idx + 1][1])
                and len(non_empty_lines[idx + 1][1]) <= 24
            ):
                htitle = f"{s} {non_empty_lines[idx + 1][1]}"
                hsrc = "std_regex_multiline"
                consume_next = True
                consumed_idxs.add(idx + 1)
            heading_by_idx[idx] = {
                "title": htitle,
                "level": hlvl,
                "source": hsrc,
                "confidence": "high",
                "consume_next": consume_next,
                "toc_idx": None,
            }
            idx += 2 if consume_next else 1
            continue

        # 1e. Isolated numbered heading (only when no printed TOC dominates, and strictly isolated)
        if idx in isolated_numbered_idxs and not toc_titles:
            heading_by_idx[idx] = {
                "title": s,
                "level": 1,
                "source": "numbered_heading",
                "confidence": "medium",
                "consume_next": False,
                "toc_idx": None,
            }
            idx += 1
            continue

        # 1f. Optional short standalone heading heuristic
        if detect_short_headings and is_short_standalone_heading(s):
            heading_by_idx[idx] = {
                "title": s,
                "level": 1,
                "source": "short_heading",
                "confidence": "medium",
                "consume_next": False,
                "toc_idx": None,
            }
            idx += 1
            continue

        idx += 1

    # ---- PASS 2: Order-Constrained Alignment for Unmatched Printed TOC Items ----
    unmatched_suggestions: list[dict] = []
    if auto_toc and toc_titles:
        zh_to_src, src_to_zh = _parse_bilingual_pairs(bilingual_text)
        body_start_idx = max(0, toc_end)

        for t_idx, t_title in enumerate(toc_titles):
            if t_idx in matched_toc_anchor:
                continue

            # Determine monotonic search window [lo_idx, hi_idx) from matched neighbor anchors
            prev_anchors = [matched_toc_anchor[j] for j in range(t_idx - 1, -1, -1) if j in matched_toc_anchor]
            next_anchors = [matched_toc_anchor[j] for j in range(t_idx + 1, len(toc_titles)) if j in matched_toc_anchor]
            lo_idx = (prev_anchors[0] + 1) if prev_anchors else body_start_idx
            hi_idx = next_anchors[0] if next_anchors else n_lines
            if lo_idx >= hi_idx:
                continue

            # 2a. Sibling bilingual exact alignment (maps translation drift via identical source text!)
            bi_hit_idx: int | None = None
            kt = normalize_heading_key(t_title)
            src_keys = zh_to_src.get(kt, set())
            if src_keys:
                alt_zh_keys: set[str] = set()
                for sk in src_keys:
                    alt_zh_keys.update(src_to_zh.get(sk, []))
                alt_zh_keys.discard(kt)
                if alt_zh_keys:
                    for c_idx in range(lo_idx, hi_idx):
                        if c_idx in consumed_idxs:
                            continue
                        _, cs = non_empty_lines[c_idx]
                        raw_for_key = MD_HEADING_RE.match(cs).group(2) if MD_HEADING_RE.match(cs) else cs
                        kc = normalize_heading_key(raw_for_key)
                        if kc in alt_zh_keys and len(raw_for_key) <= 45 and not raw_for_key.startswith(DIALOGUE_START_CHARS):
                            bi_hit_idx = c_idx
                            break

            if bi_hit_idx is not None:
                matched_toc_anchor[t_idx] = bi_hit_idx
                if bi_hit_idx in heading_by_idx:
                    heading_by_idx[bi_hit_idx]["toc_idx"] = t_idx
                else:
                    _, cs = non_empty_lines[bi_hit_idx]
                    heading_by_idx[bi_hit_idx] = {
                        "title": cs,
                        "level": 1,
                        "source": "printed_toc_bilingual",
                        "confidence": "high",
                        "consume_next": False,
                        "toc_idx": t_idx,
                    }
                continue

            # 2b. Order-bounded fuzzy similarity scan inside [lo_idx, hi_idx)
            best_score = 0.0
            best_idx = -1
            best_reason = ""
            best_consume = False
            for c_idx in range(lo_idx, hi_idx):
                if c_idx in consumed_idxs:
                    continue
                _, cs = non_empty_lines[c_idx]
                if ILLUST_TAG_RE.match(cs):
                    continue
                # If already an explicit MD heading without a toc_idx, allow linking it to this TOC item!
                existing = heading_by_idx.get(c_idx)
                if existing and existing.get("toc_idx") is not None:
                    continue
                eval_text = existing["title"] if existing else cs
                sc, rsn = _score_toc_candidate(t_title, eval_text)
                if sc > best_score:
                    best_score = sc
                    best_idx = c_idx
                    best_reason = rsn
                    best_consume = False
                # Also check 2-line combined candidate if c_idx is a bare prefix
                if not existing and _BARE_CHAPTER_PREFIX_RE.match(cs) and c_idx + 1 < hi_idx:
                    if (non_empty_lines[c_idx + 1][0] - non_empty_lines[c_idx][0]) <= 2 and _is_valid_multiline_subtitle(non_empty_lines[c_idx + 1][1]):
                        comb_sc, comb_rsn = _score_toc_candidate(t_title, f"{cs} {non_empty_lines[c_idx + 1][1]}")
                        if comb_sc > best_score:
                            best_score = comb_sc
                            best_idx = c_idx
                            best_reason = comb_rsn or "multiline_fuzzy"
                            best_consume = True

            if best_idx != -1 and best_score >= 0.72:
                matched_toc_anchor[t_idx] = best_idx
                if best_idx in heading_by_idx:
                    heading_by_idx[best_idx]["toc_idx"] = t_idx
                else:
                    _, cs = non_empty_lines[best_idx]
                    final_title = (
                        f"{cs} {non_empty_lines[best_idx + 1][1]}" if best_consume else cs
                    )
                    if best_consume:
                        consumed_idxs.add(best_idx + 1)
                    heading_by_idx[best_idx] = {
                        "title": final_title,
                        "level": 1,
                        "source": "printed_toc_fuzzy",
                        "confidence": "medium",
                        "consume_next": best_consume,
                        "toc_idx": t_idx,
                    }
            elif best_idx != -1 and best_score >= 0.42:
                cand_lineno, cand_text = non_empty_lines[best_idx]
                unmatched_suggestions.append({
                    "toc_title": t_title,
                    "line_no": cand_lineno,
                    "line_text": cand_text[:80],
                    "score": round(best_score, 2),
                    "reason": best_reason,
                })

    # If the book has explicit Part/Volume headings alongside regular chapters, demote chapters to level 2
    has_parts = any(h["source"] == "part_heading" for h in heading_by_idx.values())
    if has_parts:
        for h in heading_by_idx.values():
            if h["source"] in ("std_regex", "std_regex_multiline", "english_heading", "printed_toc", "printed_toc_fuzzy", "printed_toc_multiline", "printed_toc_bilingual"):
                h["level"] = max(2, h["level"])

    # ---- PASS 3: Assemble Chapters ----
    detected_headings: list[tuple[int, str, str]] = []
    chapters: list[dict] = []
    current_chapter: dict | None = None
    leading_illusts: list[dict] = []

    def ensure_chapter(ch_title: str, level: int, lineno: int, source: str = "default", confidence: str = "exact"):
        nonlocal current_chapter
        current_chapter = {
            "title": ch_title,
            "level": level,
            "line_no": lineno,
            "source": source,
            "confidence": confidence,
            "elements": [],
        }
        chapters.append(current_chapter)

    for idx, (lineno, s) in enumerate(non_empty_lines):
        if idx in consumed_idxs:
            continue

        # Handle printed TOC lines
        if toc_start != -1 and toc_start <= idx < toc_end:
            if drop_printed_toc:
                continue
            if current_chapter is None:
                ensure_chapter("目录", 1, lineno, "printed_toc_block", "exact")
            if not _is_toc_header_line(s):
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

        hit = heading_by_idx.get(idx)
        if hit is not None:
            detected_headings.append((lineno, hit["title"], hit["source"]))
            ensure_chapter(hit["title"], hit["level"], lineno, hit["source"], hit.get("confidence", "high"))
            continue

        # Regular paragraph
        if current_chapter is None:
            ensure_chapter(title, 1, lineno, "fallback_title", "low")
        current_chapter["elements"].append({"type": "para", "raw_text": s})

    # Attach any leading illustrations before the first chapter heading
    if leading_illusts:
        if not chapters:
            ensure_chapter(title, 1, 1, "fallback_title", "low")
            chapters[0]["elements"] = leading_illusts + chapters[0]["elements"]
        elif len(leading_illusts) > 1:
            chapters.insert(0, {
                "title": "插画",
                "level": 1,
                "line_no": leading_illusts[0].get("line_no", 1),
                "source": "frontispiece",
                "confidence": "exact",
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
                    "confidence": ch.get("confidence", "high"),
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
                "confidence": ch.get("confidence", "high"),
                "hide_heading": bool(ch.get("hide_heading")),
                "elements": buf,
                "is_continuation": part_idx > 1,
            })

    unmatched_toc = [t for t_i, t in enumerate(toc_titles) if t_i not in matched_toc_anchor]
    toc_range = (
        [non_empty_lines[toc_start][0], non_empty_lines[toc_end - 1][0]]
        if toc_start != -1 and toc_end > toc_start
        else []
    )
    warnings = audit_toc_structure(safe_chapters, toc_titles, len(matched_toc_anchor), n_lines)
    report = {
        "toc_titles": toc_titles,
        "matched_count": len(matched_toc_anchor),
        "unmatched_toc": unmatched_toc,
        "unmatched_suggestions": unmatched_suggestions,
        "detected_headings": detected_headings,
        "toc_range": toc_range,
        "warnings": warnings,
    }
    return safe_chapters, report


def find_sibling_bilingual_text(in_path: Path) -> str:
    """Locate and read a sibling `*_bilingual.txt` file for cross-translation TOC alignment."""
    if not in_path:
        return ""
    stem = in_path.stem
    base_stem = re.sub(r"_(?:reviewed|annotated)$", "", stem)
    candidates = [
        in_path.with_name(f"{stem}_bilingual.txt"),
        in_path.with_name(f"{base_stem}_bilingual.txt"),
        in_path.parent / "book_bilingual.txt",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        try:
            res = cand.resolve()
        except OSError:
            continue
        if res in seen or res == in_path.resolve():
            continue
        seen.add(res)
        if cand.is_file():
            try:
                return cand.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""
    return ""


def apply_toc_heading_edit(
    txt_path: Path,
    line_no: int,
    action: str = "mark",
    title: str = "",
    level: int = 2,
) -> dict:
    """
    Safely edit a Markdown heading in a TXT file at 1-based `line_no`:
      - action='mark': prefix the existing line with `#`/`##`/`###` (or replace existing `#` prefix).
      - action='insert_before': insert a new `## <title>` line immediately before `line_no`.
      - action='unmark': strip leading `# ` / `## ` / `### ` prefix on `line_no`.
    """
    if not txt_path.is_file() or txt_path.suffix.lower() != ".txt":
        raise ValueError(f"TXT file not found: {txt_path}")
    lvl = max(1, min(3, int(level or 2)))
    hashes = "#" * lvl
    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    idx = int(line_no or 0) - 1
    if idx < 0 or idx >= len(lines):
        raise ValueError(f"Line number out of range: {line_no}")

    act = str(action or "mark").strip().lower()
    if act == "mark":
        cur = lines[idx].strip()
        m_md = MD_HEADING_RE.match(cur)
        core = m_md.group(2).strip() if m_md else cur
        new_title = str(title or "").strip() or core
        if not new_title:
            raise ValueError("Heading title cannot be empty")
        lines[idx] = f"{hashes} {new_title}"
        target_line = idx + 1
    elif act == "insert_before":
        new_title = str(title or "").strip()
        if not new_title:
            raise ValueError("Heading title cannot be empty")
        lines.insert(idx, f"{hashes} {new_title}")
        target_line = idx + 1
    elif act == "unmark":
        cur = lines[idx].strip()
        m_md = MD_HEADING_RE.match(cur)
        if not m_md:
            raise ValueError(f"Line {line_no} is not a Markdown heading")
        lines[idx] = m_md.group(2).strip()
        target_line = idx + 1
    else:
        raise ValueError(f"Unsupported heading edit action: {action}")

    content = ("\n".join(lines) + "\n") if lines else ""
    txt_path.write_text(content, encoding="utf-8")
    return {"ok": True, "action": act, "line_no": target_line, "total_lines": len(lines)}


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


def _build_nav_tree(entries: list[dict]) -> list[dict]:
    """Build a nested tree of TOC entries from flat (title, href, level) items."""
    root: list[dict] = []
    stack: list[tuple[int, dict]] = []
    for entry in entries:
        node = {
            "title": entry["title"],
            "href": entry["href"],
            "level": max(1, int(entry.get("level") or 1)),
            "play_order": entry["play_order"],
            "children": [],
        }
        while stack and stack[-1][0] >= node["level"]:
            stack.pop()
        if stack:
            stack[-1][1]["children"].append(node)
        else:
            root.append(node)
        stack.append((node["level"], node))
    return root


def _nav_tree_depth(nodes: list[dict]) -> int:
    if not nodes:
        return 1
    return 1 + max((_nav_tree_depth(n["children"]) if n["children"] else 0) for n in nodes)


def _render_nav_xhtml_list(nodes: list[dict], indent: int = 6) -> str:
    pad = " " * indent
    lines: list[str] = []
    for n in nodes:
        a_tag = f'<a href="{html.escape(n["href"])}">{html.escape(n["title"])}</a>'
        if n["children"]:
            lines.append(f"{pad}<li>{a_tag}")
            lines.append(f"{pad}  <ol>")
            lines.append(_render_nav_xhtml_list(n["children"], indent + 4))
            lines.append(f"{pad}  </ol>")
            lines.append(f"{pad}</li>")
        else:
            lines.append(f"{pad}<li>{a_tag}</li>")
    return "\n".join(lines)


def _render_ncx_navpoints(nodes: list[dict], indent: int = 4) -> str:
    pad = " " * indent
    parts: list[str] = []
    for n in nodes:
        po = n["play_order"]
        lines = [
            f'{pad}<navPoint id="navPoint-{po}" playOrder="{po}">',
            f'{pad}  <navLabel><text>{html.escape(n["title"])}</text></navLabel>',
            f'{pad}  <content src="{html.escape(n["href"])}"/>',
        ]
        if n["children"]:
            lines.append(_render_ncx_navpoints(n["children"], indent + 2))
        lines.append(f"{pad}</navPoint>")
        parts.append("\n".join(lines))
    return "\n".join(parts)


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
    nav_entries: list[dict] = []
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
            nav_entries.append({
                "title": ch_title,
                "href": ch_href,
                "level": int(ch.get("level") or 1),
                "play_order": play_order,
            })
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

    nav_tree = _build_nav_tree(nav_entries)
    ncx_depth = _nav_tree_depth(nav_tree)
    nav_ol_body = _render_nav_xhtml_list(nav_tree, indent=6)
    ncx_body = _render_ncx_navpoints(nav_tree, indent=4)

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
{nav_ol_body}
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
    <meta name="dtb:depth" content="{ncx_depth}"/>
    <meta name="dtb:totalPageCount" content="0"/>
    <meta name="dtb:maxPageNumber" content="0"/>
  </head>
  <docTitle><text>{html.escape(safe_title)}</text></docTitle>
  <navMap>
{ncx_body}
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
    bilingual_text = find_sibling_bilingual_text(in_path)

    chapters, report = parse_txt_into_chapters(
        raw_text=raw_text,
        title=title,
        auto_toc=not args.no_auto_toc,
        detect_short_headings=args.detect_short_headings,
        custom_regex=args.chapter_regex,
        drop_printed_toc=args.drop_printed_toc,
        bilingual_text=bilingual_text,
    )

    print(f"[TOC] Detected {len(chapters)} chapters ({len(report['detected_headings'])} headings matched):")
    for idx, ch in enumerate(chapters, start=1):
        indent = "  " * max(0, int(ch.get("level") or 1) - 1)
        print(f"  {idx:02d}. [L{ch['line_no']:4d}] {indent}{ch['title']} [{ch.get('source', 'default')}] ({len(ch['elements'])} blocks)")

    if report["toc_titles"]:
        print(f"[TOC] Printed TOC items found: {len(report['toc_titles'])} | Matched in body: {report['matched_count']}")
        if report["unmatched_toc"]:
            print("[WARN] 以下印刷目录项在正文中未自动匹配到（可能是译名略有差异或 OCR 漏标题，可在 TXT 中手动加 `## 标题`）：")
            print("  " + " | ".join(report["unmatched_toc"]))
        if report.get("unmatched_suggestions"):
            print("[HINT] 候选匹配建议：")
            for sug in report["unmatched_suggestions"]:
                print(f"  - 「{sug['toc_title']}」 -> L{sug['line_no']} ({int(sug['score'] * 100)}%): {sug['line_text']}")

    if report.get("warnings"):
        for w in report["warnings"]:
            print(f"[AUDIT:{w['code']}] {w['message_zh']}")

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
