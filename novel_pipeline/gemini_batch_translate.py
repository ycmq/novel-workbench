#!/usr/bin/env python3
"""
Zero-dependency Gemini Batch API translator for GalTransl JSONs.

Uses Google's official REST Files API (resumable upload) + `batchGenerateContent`
to translate `gt_input/part_*.json` asynchronously at 50% Batch API pricing,
then writes GalTransl-compatible `gt_output/part_*.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


API_BASE = "https://generativelanguage.googleapis.com"

# Batch API prices (USD per 1M tokens, 50% off standard paid tier rates)
BATCH_PRICING_PER_1M = {
    "gemini-4-helium": (0.75, 3.75),
    "gemini-3.8-flash": (0.375, 1.875),
    "gemini-4-neon": (1.50, 7.50),
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-argon": (2.00, 10.00),
    "gemini-3.5-flash-lite": (0.15, 1.25),
}

SYSTEM_INSTRUCTION = """你是一位专业的书籍与文档翻译专家，擅长将原文精准、自然地翻译为符合出版级阅读习惯的简体中文。
严格遵守以下规则：
1. 必须按输入数组中的 `id` 逐条一一对应翻译，绝对不能合并、拆分、遗漏或增删条目。
2. 保留原有的标点/对话结构与特殊标记（如 ** 等），不要自行改写排版结构。
3. 若提供了术语表（Glossary），人名、地名、组织名和专有名词必须严格按术语表翻译。
4. 仅翻译 `items` 数组中的条目；`context` 仅供理解前文语境，绝对不要翻译或输出 `context` 的内容。
5. 只输出符合 JSON Schema 的 JSON 对象 `{"translations": [{"id": ..., "zh": "..."}]}`，不要输出任何额外解释。"""

DEFAULT_SOURCE_LANG = "auto"
DEFAULT_TARGET_LANG = "zh-CN"

TARGET_LANGUAGE_SPECS: dict[str, dict[str, str]] = {
    "zh-CN": {"code": "zh-CN", "en_name": "Simplified Chinese", "native_name": "简体中文"},
    "zh-TW": {"code": "zh-TW", "en_name": "Traditional Chinese", "native_name": "繁體中文"},
    "en": {"code": "en", "en_name": "English", "native_name": "English"},
    "ko": {"code": "ko", "en_name": "Korean", "native_name": "한국어"},
    "ja": {"code": "ja", "en_name": "Japanese", "native_name": "日本語"},
    "fr": {"code": "fr", "en_name": "French", "native_name": "Français"},
    "es": {"code": "es", "en_name": "Spanish", "native_name": "Español"},
    "de": {"code": "de", "en_name": "German", "native_name": "Deutsch"},
    "ru": {"code": "ru", "en_name": "Russian", "native_name": "Русский"},
    "vi": {"code": "vi", "en_name": "Vietnamese", "native_name": "Tiếng Việt"},
    "th": {"code": "th", "en_name": "Thai", "native_name": "ภาษาไทย"},
    "id": {"code": "id", "en_name": "Indonesian", "native_name": "Bahasa Indonesia"},
}

_TARGET_LANG_ALIASES: dict[str, str] = {
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh_cn": "zh-CN",
    "zh-hans": "zh-CN",
    "cn": "zh-CN",
    "simplified chinese": "zh-CN",
    "zh-tw": "zh-TW",
    "zh_tw": "zh-TW",
    "zh-hant": "zh-TW",
    "zh-hk": "zh-TW",
    "tw": "zh-TW",
    "traditional chinese": "zh-TW",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "ko": "ko",
    "kr": "ko",
    "ko-kr": "ko",
    "korean": "ko",
    "ja": "ja",
    "jp": "ja",
    "ja-jp": "ja",
    "japanese": "ja",
    "fr": "fr",
    "fr-fr": "fr",
    "french": "fr",
    "es": "es",
    "es-es": "es",
    "spanish": "es",
    "de": "de",
    "de-de": "de",
    "german": "de",
    "ru": "ru",
    "ru-ru": "ru",
    "russian": "ru",
    "vi": "vi",
    "vi-vn": "vi",
    "vietnamese": "vi",
    "th": "th",
    "th-th": "th",
    "thai": "th",
    "id": "id",
    "id-id": "id",
    "indonesian": "id",
}


def normalize_target_lang(raw: str | None) -> str:
    """Normalize a target language code/name while permitting arbitrary custom values."""
    val = str(raw or "").strip()
    if not val:
        return DEFAULT_TARGET_LANG
    return _TARGET_LANG_ALIASES.get(val.lower(), val)


def normalize_source_lang(raw: str | None) -> str:
    """Normalize a source language code/name ('auto' means auto-detect)."""
    val = str(raw or "").strip()
    if not val or val.lower() in ("auto", "detect", "auto-detect"):
        return DEFAULT_SOURCE_LANG
    return normalize_target_lang(val)


def _target_lang_display(target_lang: str) -> tuple[str, str]:
    code = normalize_target_lang(target_lang)
    spec = TARGET_LANGUAGE_SPECS.get(code)
    if not spec:
        return code, code
    en_name = spec["en_name"]
    native_name = spec["native_name"]
    label = en_name if en_name.lower() == native_name.lower() else f"{en_name} ({native_name})"
    return code, label


def _source_lang_phrase(source_lang: str, lang_style: str = "en") -> str:
    norm_src = normalize_source_lang(source_lang)
    if norm_src == "auto":
        return "source" if lang_style == "en" else "原文"
    _, label = _target_lang_display(norm_src)
    return label


DEFAULT_CONTENT_MODE = "auto"


def normalize_content_mode(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val in ("novel", "book", "doc"):
        return "novel"
    if val in ("galgame", "gal", "galtransl", "vn"):
        return "galgame"
    if val in ("manga", "comic", "manhwa", "manhua"):
        return "manga"
    return DEFAULT_CONTENT_MODE


def get_translation_system_instruction(
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
    content_mode: str = "novel",
) -> str:
    code, label = _target_lang_display(target_lang)
    norm_src = normalize_source_lang(source_lang)
    norm_mode = normalize_content_mode(content_mode)
    is_gal = norm_mode == "galgame"
    is_manga = norm_mode == "manga"
    if code == "zh-CN":
        if norm_src == "auto":
            base = SYSTEM_INSTRUCTION
        else:
            src_label = _source_lang_phrase(norm_src, "zh-CN")
            base = f"""你是一位专业的书籍与文档翻译专家，擅长将{src_label}文本精准、自然地翻译为符合出版级阅读习惯的简体中文。
严格遵守以下规则：
1. 必须按输入数组中的 `id` 逐条一一对应翻译，绝对不能合并、拆分、遗漏或增删条目。
2. 保留原有的标点/对话结构与特殊标记（如 ** 等），不要自行改写排版结构。
3. 若提供了术语表（Glossary），人名、地名、组织名和专有名词必须严格按术语表翻译。
4. 仅翻译 `items` 数组中的条目；`context` 仅供理解前文语境，绝对不要翻译或输出 `context` 的内容。
5. 只输出符合 JSON Schema 的 JSON 对象 `{{"translations": [{{"id": ..., "zh": "..."}}]}}`，不要输出任何额外解释。"""
        if is_gal:
            base += "\n6. 若条目包含说话人字段 `name`，仅供结合角色身份、性别与口吻润色台词，切勿把 `name` 拼进 `zh` 输出中。"
        elif is_manga:
            base += "\n6. 当前文本来自漫画气泡台词：译文务必简短、口语化、富有情绪张力且适合放进狭小气泡内排版，避免冗长书面语和多余的引号；拟声词/感叹词请译为自然地道的中文漫画表达。"
        return base
    if code == "zh-TW":
        src_desc = "原文" if norm_src == "auto" else f"{_source_lang_phrase(norm_src, 'zh-TW')}文本"
        base = f"""你是一位專業的書籍與文件翻譯專家，擅長將{src_desc}精準、自然地翻譯為符合出版級閱讀習慣的繁體中文。
嚴格遵守以下規則：
1. 必須按輸入陣列中的 `id` 逐條一一對應翻譯，絕對不能合併、拆分、遺漏或增刪條目。
2. 保留原有的標點/對話結構與特殊標記（如 ** 等），不要自行改寫排版結構。
3. 若提供了術語表（Glossary），人名、地名、組織名與專有名詞必須嚴格按術語表翻譯。
4. 僅翻譯 `items` 陣列中的條目；`context` 僅供理解前文語境，絕對不要翻譯或輸出 `context` 的內容。
5. 只輸出符合 JSON Schema 的 JSON 物件 `{{"translations": [{{"id": ..., "zh": "..."}}]}}`（保留欄位名 `zh`），不要輸出任何額外解釋。"""
        if is_gal:
            base += "\n6. 若條目包含說話人欄位 `name`，僅供結合角色身分、性別與口吻潤色台詞，切勿把 `name` 拼進 `zh` 輸出中。"
        elif is_manga:
            base += "\n6. 目前文本來自漫畫氣泡台詞：譯文務必簡短、口語化、富有情緒張力且適合放進狹小氣泡內排版，避免冗長書面語和多餘的引號；擬聲詞/感嘆詞請譯為自然道地的繁體中文漫畫表達。"
        return base
    src_clause = (
        "auto-detecting the source language"
        if norm_src == "auto"
        else f"from {_source_lang_phrase(norm_src, 'en')}"
    )
    base = (
        f"You are a professional literary, book, and document translator specializing in accurate, natural, "
        f"publication-quality translations ({src_clause}) into {label}.\n"
        f"Follow these rules strictly:\n"
        f"1. Translate every entry in the input `items` array 1-to-1 matching its exact `id`. "
        f"Never merge, split, omit, add, or reorder entries.\n"
        f"2. Preserve special formatting markers (e.g., `**`) and use natural punctuation and dialogue conventions for {label}.\n"
        f"3. If a Glossary is provided, strictly follow it for names, places, organizations, and proper nouns/terms.\n"
        f"4. Translate ONLY entries in `items`; `context` is read-only reference for continuity and must never be translated or output.\n"
        f'5. Output ONLY valid JSON matching the schema `{{"translations": [{{"id": ..., "zh": "..."}}]}}` '
        f'(keep the JSON key name `"zh"` for the translated {label} text as required by the schema), with no extra commentary.'
    )
    if is_gal:
        base += (
            "\n6. If an entry includes a speaker `name` field, use it only for tone, register, and pronouns; "
            "never include the speaker name inside the translated `zh` string."
        )
    elif is_manga:
        base += (
            "\n6. These entries are manga/comic speech bubbles: keep translations concise, punchy, and conversational "
            "so they fit comfortably inside small bubbles; avoid verbose prose or unnecessary outer quotes, and render "
            "SFX/exclamations naturally."
        )
    return base


def get_review_system_instruction(
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
) -> str:
    code, label = _target_lang_display(target_lang)
    norm_src = normalize_source_lang(source_lang)
    if code == "zh-CN":
        if norm_src == "auto":
            return REVIEW_SYSTEM_INSTRUCTION
        src_label = _source_lang_phrase(norm_src, "zh-CN")
        return f"""你是一位资深的书籍与文档本地化终审校对编辑。
请逐条审校输入的简体中文译文段落（附带可选的{src_label}原文参考与术语表），重点检查并修正以下问题：
1. 漏翻或残留的{src_label}原文、误译（含褒贬/情感倾向与说话人视角不符）、乱码、错别字。
2. 与术语表（Glossary）不一致的人名、地名、组织名、专业术语译名。
3. 翻译腔与生硬直译（包括欧化或外语倒装语序、中转译痕迹、多余的「的/了/被/进行/感到/看来是这样」等冗词，以及机械字面直译），务必改写为自然地道、符合中文母语出版习惯的流畅表达。
4. 语序不通、指代混乱、病句，以及中文标点符号不规范（例如对话引号内漏缺句末句号等）。
5. 语气、口吻与上下文不符的平淡或生硬译文：结合原文还原说话人的身份、情绪、敬语/古风/口语色彩，但不得擅自增删原意。

严格遵守以下输出规则：
- 仅返回**确实需要修改**的段落！如果某段翻译已经准确且自然地道、无翻译腔，**不要**将其放入 `edits` 数组。
- 绝对不要合并、拆分或增删段落；保留原有的对话引号风格、`**` 标记与 `## ` 章节标题前缀，但可补全或修正引号内漏缺、错误的中文标点。
- 严格按 JSON Schema 输出 `{{"edits": [{{"id": <int>, "zh": "<修正后的完整段落>", "reason": "<简短修改原因>"}}]}}`。"""
    if code == "zh-TW":
        src_label = "原文" if norm_src == "auto" else _source_lang_phrase(norm_src, "zh-TW")
        return f"""你是一位資深的書籍與文件本地化終審校對編輯。
請逐條審校輸入的繁體中文譯文段落（附帶可選的{src_label}參考與術語表），重點檢查並修正以下問題：
1. 漏翻或殘留的{src_label}、誤譯（含褒貶/情感傾向與說話人視角不符）、亂碼、錯別字，以及簡繁轉換錯誤。
2. 與術語表（Glossary）不一致的人名、地名、組織名、專業術語譯名。
3. 翻譯腔與生硬直譯（包括歐化或外語倒裝語序、中轉譯痕跡、多餘的冗詞與機械字面直譯），務必改寫為自然道地、符合繁體中文母語出版習慣的流暢表達。
4. 語序不通、指代混亂、病句，以及中文標點符號不規範（例如對話引號內漏缺句末句號等）。
5. 語氣、口吻與上下文不符的平淡或生硬譯文：結合原文還原說話人的身分、情緒、敬語/古風/口語色彩，但不得擅自增刪原意。

嚴格遵守以下輸出規則：
- 僅返回**確實需要修改**的段落！如果某段翻譯已經準確且自然道地、無翻譯腔，**不要**將其放入 `edits` 陣列。
- 絕對不要合併、拆分或增刪段落；保留原有的對話引號風格、`**` 標記與 `## ` 章節標題前綴，但可補全或修正引號內漏缺、錯誤的中文標點。
- 嚴格按 JSON Schema 輸出 `{{"edits": [{{"id": <int>, "zh": "<修正後的完整段落>", "reason": "<簡短修改原因>"}}]}}`（保留欄位名 `zh`）。"""
    src_phrase = "source-language" if norm_src == "auto" else _source_lang_phrase(norm_src, "en")
    return (
        f"You are a senior book and document localization proofreader and copyeditor.\n"
        f"Review each {label} paragraph carefully (with optional {src_phrase} reference and Glossary), "
        f"focusing on:\n"
        f"1. Untranslated {src_phrase} remnants, mistranslations (including sentiment or speaker-perspective mismatches), garbled characters, spelling mistakes, or typos.\n"
        f"2. Inconsistencies with the Glossary for names, places, organizations, and domain terms.\n"
        f"3. Translationese and stiff literal phrasing (awkward source-language word order, pivot-language artifacts, redundant filler, or mechanical calques): rewrite into natural, idiomatic, publication-grade {label}.\n"
        f"4. Broken grammar, unclear pronouns, or missing/incorrect {label} punctuation (such as missing closing punctuation inside dialogue quotes).\n"
        f"5. Flat or mismatched tone, voice, or register: restore the speaker's nuance, formality, and rhythm from the source without adding or omitting meaning.\n\n"
        f"Strict output rules:\n"
        f"- Return ONLY paragraphs that genuinely need edits! If a paragraph is already accurate, idiomatic, and free of translationese, do NOT include it in `edits`.\n"
        f"- Never merge, split, add, or remove paragraphs; preserve existing quote styles, formatting markers (`**`), and `## ` heading prefixes while fixing missing or erroneous punctuation.\n"
        f'- Output ONLY valid JSON matching `{{"edits": [{{"id": <int>, "zh": "<revised {label} paragraph>", "reason": "<brief reason>"}}]}}` '
        f'(keep the JSON key name `"zh"` as required by the schema).'
    )


def get_gendic_prompts(
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
) -> tuple[str, str, str, str]:
    """Return (stage1_prompt, stage2_prompt, local_stage1_sys, local_stage2_sys) for source/target lang."""
    code, label = _target_lang_display(target_lang)
    norm_src = normalize_source_lang(source_lang)
    if code == "zh-CN":
        if norm_src == "auto":
            return (
                GENDIC_STAGE1_PROMPT,
                GENDIC_STAGE2_PROMPT,
                "你是一位资深的书籍与文档本地化编辑，擅长从原文中精确提取专有名词与术语并严格按 JSON Schema 输出。",
                "你是一位资深的书籍与文档本地化主编，请严格按 JSON Schema 输出统一后的术语表。",
            )
        src_label = _source_lang_phrase(norm_src, "zh-CN")
        note = f"\n\n注意：原文语言为 {src_label}，请将所有词条的 `zh` 译名与 `note` 备注写为规范简体中文。"
        return (
            GENDIC_STAGE1_PROMPT + note,
            GENDIC_STAGE2_PROMPT + note,
            f"你是一位资深的书籍与文档本地化编辑，擅长从{src_label}原文中精确提取专有名词与术语并严格按 JSON Schema 输出简体中文术语表。",
            "你是一位资深的书籍与文档本地化主编，请严格按 JSON Schema 输出统一后的简体中文术语表。",
        )
    if code == "zh-TW":
        src_note = "" if norm_src == "auto" else f"原文語言為 {_source_lang_phrase(norm_src, 'zh-TW')}。"
        note = f"\n\n注意：{src_note}所有詞條的 `zh` 譯名與 `note` 備註必須使用繁體中文。"
        return (
            GENDIC_STAGE1_PROMPT + note,
            GENDIC_STAGE2_PROMPT + note,
            "你是一位資深的書籍與文件本地化編輯，擅長從原文中精確提取專有名詞與術語並嚴格按 JSON Schema 輸出繁體中文術語表。",
            "你是一位資深的書籍與文件本地化主編，請嚴格按 JSON Schema 輸出統一後的繁體中文術語表。",
        )
    src_phrase = "source" if norm_src == "auto" else _source_lang_phrase(norm_src, "en")
    cats = ", ".join(f"`{c}`" for c in GENDIC_CATEGORIES)
    stage1 = (
        f"Carefully read the following {src_phrase} book/document excerpt and exhaustively extract proper nouns "
        f"and recurring terminology to build a {label} translation glossary:\n"
        f"1. Names: full names, standalone family/given names, spelling variants, and OCR typos "
        f"(list each variant as its own entry!).\n"
        f"2. Titles/Appellations: nicknames, callsigns, honorifics, and recurring ranks/titles.\n"
        f"3. Places: countries, cities, streets, islands, regions, landmarks, and facilities.\n"
        f"4. Organizations: agencies, companies, teams, units, factions, and institutions.\n"
        f"5. Terms: domain-specific terminology, technical concepts, product/model names, or fictional concepts.\n\n"
        f"Strict requirements:\n"
        f"- Copy each `jp` verbatim from the source text (keep the JSON key name `\"jp\"` for the source term).\n"
        f"- Write every `zh` translation and `note` in natural {label} (keep the JSON key name `\"zh\"`).\n"
        f"- Skip ordinary verbs, adjectives, and common everyday vocabulary.\n"
        f"- Set `category` strictly to one of the schema enum values: {cats} (use `人名` for names, "
        f"`称呼` for titles/appellations, `地名` for places, `组织` for organizations, `术语` for terms).\n"
        f'- Output strictly according to JSON Schema: `{{"entries": [{{"jp": "...", "zh": "...", "category": "...", "note": "..."}}]}}`.'
    )
    stage2 = (
        f"You are a senior book and document localization editor. Below is a list of candidate glossary entries "
        f"extracted from across the text (with occurrence `freq` and candidate {label} translations `cands`).\n"
        f"Perform global disambiguation, denoising, and unification:\n"
        f"1. Unify spelling variants & OCR typos to the exact same standard {label} translation in `zh`, "
        f"keeping each variant `jp` as a separate entry.\n"
        f"2. Keep full names and standalone family/given names consistent.\n"
        f"3. Remove ordinary non-proper-noun words, pure numbers, or broken fragments.\n"
        f"4. Respect `locked_entries`: keep their existing `zh` values unchanged and align related variants to them.\n"
        f"5. Always retain candidates marked `is_speaker_name: true` (extracted from GalTransl JSON `name`/`names` fields) as `人名` (or `称呼`) with an accurate {label} translation in `zh`.\n"
        f"6. Set `category` strictly to one of: {cats}, and write concise `note` descriptions in {label}.\n"
        f'- Output strictly according to JSON Schema: `{{"entries": [{{"jp": "...", "zh": "...", "category": "...", "note": "..."}}]}}`.'
    )
    local_s1_sys = (
        f"You are a senior book and document localization editor. Extract proper nouns and key terminology from {src_phrase} text into "
        f"{label} translations (in JSON field `zh`, source term in `jp`) and strictly follow the JSON Schema."
    )
    local_s2_sys = (
        f"You are a senior book and document localization chief editor. Output the unified {label} "
        f"glossary strictly according to the JSON Schema."
    )
    return stage1, stage2, local_s1_sys, local_s2_sys


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def load_glossary(dict_path: Path | None) -> list[tuple[str, str, str]]:
    if not dict_path or not dict_path.is_file():
        return []
    entries: list[tuple[str, str, str]] = []
    for raw_line in dict_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        jp = parts[0].strip()
        zh = parts[1].strip()
        note = parts[2].strip() if len(parts) > 2 else ""
        if jp and zh:
            entries.append((jp, zh, note))
    # Prefer longer keys first for cleaner matching
    entries.sort(key=lambda x: len(x[0]), reverse=True)
    return entries


def extract_item_text(item: dict) -> str:
    if not isinstance(item, dict):
        return ""
    return str(item.get("message") or item.get("pre_jp") or item.get("ori") or item.get("src") or "")


def _extract_item_names(item: dict | None) -> list[str]:
    """Extract GalTransl speaker name(s) from an item's `name` or `names` field."""
    if not isinstance(item, dict):
        return []
    names: list[str] = []
    raw_name = item.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        names.append(raw_name.strip())
    raw_names = item.get("names")
    if isinstance(raw_names, list):
        for n in raw_names:
            if isinstance(n, str) and n.strip() and n.strip() not in names:
                names.append(n.strip())
    return names


def _build_name_glossary_map(glossary: list[tuple[str, str, str]]) -> dict[str, str]:
    """Build exact-match speaker name map {src: dst} from glossary entries."""
    out: dict[str, str] = {}
    for jp, zh, _note in glossary:
        if jp and zh and jp not in out:
            out[jp] = zh
    return out


def _format_item_for_prompt(rel_id: int, item: dict | None, text: str) -> dict:
    """Build one prompt item, including speaker `name` when present in GalTransl JSON."""
    names = _extract_item_names(item)
    if names:
        return {"id": rel_id, "name": names[0] if len(names) == 1 else " / ".join(names), "jp": text}
    return {"id": rel_id, "jp": text}


def _format_context_text(item: dict | None, text: str) -> str:
    """Prefix speaker name onto context lines when present."""
    clean = str(text or "").strip()
    names = _extract_item_names(item)
    if names and clean:
        return f"{' / '.join(names)}：{clean}"
    return clean


def _build_output_item(
    orig_item: dict | None,
    translated_msg: str,
    name_map: dict[str, str] | None = None,
    translate_names: bool = True,
) -> dict:
    """Reconstruct a GalTransl output JSON item preserving `name`/`names` and extra fields."""
    if not isinstance(orig_item, dict):
        return {"message": translated_msg}
    out = dict(orig_item)
    out["message"] = translated_msg
    if translate_names and name_map:
        raw_name = out.get("name")
        if isinstance(raw_name, str) and raw_name.strip() in name_map:
            out["name"] = name_map[raw_name.strip()]
        raw_names = out.get("names")
        if isinstance(raw_names, list):
            out["names"] = [
                name_map.get(n.strip(), n) if isinstance(n, str) else n
                for n in raw_names
            ]
    return out


_BOILERPLATE_NOTE_RE = re.compile(
    r"^(?:JSON\s*角色名字段(?:\([^)]*\))?(?:[，,、。\s]*请补全译名)?)$",
    flags=re.IGNORECASE,
)


def is_passthrough_line(text: str) -> bool:
    """
    Return True for empty or punctuation/symbol-only lines (e.g. 「……」「――！」)
    that contain zero letters or digits and can safely bypass LLM translation.
    """
    stripped = str(text or "").strip()
    if not stripped:
        return True
    for ch in stripped:
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("L", "N"):
            return False
    return True


def _clean_glossary_note(note: str) -> str:
    s = str(note or "").strip()
    if not s or _BOILERPLATE_NOTE_RE.match(s):
        return ""
    return s


def _filter_glossary_for_chunk(
    glossary: list[tuple[str, str, str]],
    chunk_texts: list[str],
    chunk_items: list[dict] | None = None,
    ctx_lines: list[str] | None = None,
    compact_glossary: bool = True,
    limit: int = 120,
) -> list[tuple[str, str, str]]:
    """
    Match glossary entries relevant to the current chunk.
    When compact_glossary=True:
      - Matches against active chunk text only (not stale rolling Context).
      - Includes speaker-name-only entries only when they provide a meaningful non-boilerplate note.
      - Strips boilerplate `JSON角色名字段` notes to save prompt tokens.
    """
    if not glossary:
        return []
    if not compact_glossary:
        speaker_haystack = [nm for it in (chunk_items or []) for nm in _extract_item_names(it)]
        haystack = "\n".join(list(ctx_lines or []) + list(chunk_texts) + speaker_haystack)
        return [(jp, zh, note) for jp, zh, note in glossary if jp in haystack][:limit]

    text_haystack = "\n".join(chunk_texts)
    speaker_set = {nm for it in (chunk_items or []) for nm in _extract_item_names(it)}
    matched: list[tuple[str, str, str]] = []
    for jp, zh, note in glossary:
        clean_note = _clean_glossary_note(note)
        if jp in text_haystack:
            matched.append((jp, zh, clean_note))
        elif jp in speaker_set and clean_note:
            matched.append((jp, zh, clean_note))
        if len(matched) >= limit:
            break
    return matched


def _plan_translation_chunks(
    pending_files: list[dict],
    chunk_size: int,
    skip_punct_lines: bool = True,
    pack_small_files: bool = True,
) -> tuple[list[dict], dict[str, set[int]], int]:
    """
    Shared chunk planner for both Gemini Batch and Local LLM (Novel & Galgame).
    - Optionally skips pure-punctuation/empty lines (passthrough) so they consume 0 LLM tokens.
    - Optionally packs consecutive short files/tails into full `chunk_size` requests.
    Single-file chunks keep canonical `<fname>::<idx>` keys for backward-compatible checkpoints.
    """
    step = max(1, int(chunk_size or 20))
    passthrough_map: dict[str, set[int]] = {}
    passthrough_count = 0
    planned_chunks: list[dict] = []
    per_file_chunk_counter: dict[str, int] = {}
    pack_counter = 0

    def _emit_chunk(entries: list[dict]) -> None:
        nonlocal pack_counter
        if not entries:
            return
        fnames = list(dict.fromkeys(e["filename"] for e in entries))
        if len(fnames) == 1:
            fn = fnames[0]
            c_idx = per_file_chunk_counter.get(fn, 0)
            per_file_chunk_counter[fn] = c_idx + 1
            key = f"{fn}::{c_idx}"
        else:
            key = f"pack::{pack_counter}::{fnames[0]}+{len(fnames) - 1}"
            pack_counter += 1
        planned_chunks.append({
            "key": key,
            "entries": list(entries),
            "files": fnames,
        })

    buf: list[dict] = []
    for pf in pending_files:
        fname = pf["fname"]
        items = pf["items"]
        texts = pf["texts"]
        ctx_texts = pf["ctx_texts"]
        pt_set: set[int] = set()
        active: list[dict] = []
        for idx, (item, txt, ctx_t) in enumerate(zip(items, texts, ctx_texts)):
            if skip_punct_lines and is_passthrough_line(txt):
                pt_set.add(idx)
                passthrough_count += 1
            else:
                active.append({
                    "filename": fname,
                    "index": idx,
                    "item": item,
                    "text": txt,
                    "ctx_text": ctx_t,
                })
        passthrough_map[fname] = pt_set

        if not pack_small_files:
            for start in range(0, len(active), step):
                _emit_chunk(active[start : start + step])
        else:
            for entry in active:
                buf.append(entry)
                if len(buf) >= step:
                    _emit_chunk(buf)
                    buf = []

    if buf:
        _emit_chunk(buf)

    return planned_chunks, passthrough_map, passthrough_count


def should_skip_output(in_items: list[dict], out_file: Path, force: bool) -> bool:
    if force or not out_file.is_file():
        return False
    try:
        out_items = json.loads(out_file.read_text(encoding="utf-8"))
        return isinstance(out_items, list) and len(out_items) == len(in_items)
    except Exception:
        return False


def build_batch_requests(
    gt_input_dir: Path,
    gt_output_dir: Path,
    glossary: list[tuple[str, str, str]],
    model: str,
    thinking_level: str,
    chunk_size: int,
    context_num: int,
    limit_files: int,
    force: bool,
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
    translate_names: bool = True,
    content_mode: str = DEFAULT_CONTENT_MODE,
    skip_punct_lines: bool = True,
    pack_small_files: bool = True,
    compact_glossary: bool = True,
) -> tuple[list[dict], dict]:
    """Build JSONL request records and chunk metadata map for reassembly."""
    if not gt_input_dir.is_dir():
        raise FileNotFoundError(f"gt_input directory not found: {gt_input_dir}")

    norm_src = normalize_source_lang(source_lang)
    norm_lang = normalize_target_lang(target_lang)
    req_mode = normalize_content_mode(content_mode)
    full_name_map = _build_name_glossary_map(glossary) if translate_names else {}
    used_name_map: dict[str, str] = {}

    json_files = sorted(
        [p for p in gt_input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"],
        key=lambda p: natural_key(p.name),
    )
    if limit_files > 0:
        json_files = json_files[:limit_files]

    file_records: dict[str, dict] = {}
    pending_files: list[dict] = []
    rolling_context: list[str] = []
    skipped_files = 0
    total_paras = 0
    has_any_speaker_name = False
    has_any_manga_meta = False

    for jf in json_files:
        in_items = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(in_items, list):
            continue
        texts = [extract_item_text(item) for item in in_items]
        ctx_texts = [_format_context_text(item, txt) for item, txt in zip(in_items, texts)]
        out_file = gt_output_dir / jf.name
        if should_skip_output(in_items, out_file, force):
            skipped_files += 1
            if context_num > 0 and ctx_texts:
                non_pt_ctx = [c for c, t in zip(ctx_texts, texts) if not (skip_punct_lines and is_passthrough_line(t))]
                if non_pt_ctx:
                    rolling_context = (rolling_context + non_pt_ctx)[-context_num:]
            continue

        for item in in_items:
            if isinstance(item, dict) and item.get("manga_meta"):
                has_any_manga_meta = True
            names = _extract_item_names(item)
            if names:
                has_any_speaker_name = True
            for nm in names:
                if nm in full_name_map:
                    used_name_map[nm] = full_name_map[nm]

        file_records[jf.name] = {
            "count": len(texts),
            "originals": texts,
            "orig_items": in_items,
        }
        total_paras += len(texts)
        pending_files.append({
            "fname": jf.name,
            "items": in_items,
            "texts": texts,
            "ctx_texts": ctx_texts,
        })

    eff_content_mode = (
        ("manga" if has_any_manga_meta else ("galgame" if has_any_speaker_name else "novel"))
        if req_mode == "auto"
        else req_mode
    )
    sys_instruction = get_translation_system_instruction(norm_lang, norm_src, content_mode=eff_content_mode)

    planned_chunks, passthrough_map, passthrough_count = _plan_translation_chunks(
        pending_files,
        chunk_size=chunk_size,
        skip_punct_lines=skip_punct_lines,
        pack_small_files=pack_small_files,
    )

    requests: list[dict] = []
    chunk_map: dict[str, dict] = {}
    active_paras = 0

    for pchunk in planned_chunks:
        key = pchunk["key"]
        entries = pchunk["entries"]
        chunk_texts = [e["text"] for e in entries]
        chunk_items = [e["item"] for e in entries]
        chunk_ctx_texts = [e["ctx_text"] for e in entries]
        ctx_slice = rolling_context[-context_num:] if context_num > 0 else []
        active_paras += len(chunk_texts)

        matched_terms = _filter_glossary_for_chunk(
            glossary,
            chunk_texts=chunk_texts,
            chunk_items=chunk_items,
            ctx_lines=ctx_slice,
            compact_glossary=compact_glossary,
            limit=120,
        )

        prompt_parts: list[str] = []
        if matched_terms:
            lines = ["【术语表 Glossary（必须严格遵守）】"]
            for jp, zh, note in matched_terms:
                lines.append(f"- {jp} -> {zh}" + (f" ({note})" if note else ""))
            prompt_parts.append("\n".join(lines))

        if ctx_slice:
            ctx_lines = ["【前文参考 Context（仅供理解语境，勿输出）】"]
            for c in ctx_slice:
                if c.strip():
                    ctx_lines.append(c.strip())
            prompt_parts.append("\n".join(ctx_lines))

        items_payload = [
            _format_item_for_prompt(i, chunk_items[i], txt)
            for i, txt in enumerate(chunk_texts)
        ]
        prompt_parts.append(
            "【待翻译正文 Items（请逐条翻译并按 id 原样返回）】\n"
            + json.dumps(items_payload, ensure_ascii=False)
        )

        gen_cfg: dict = {
            "temperature": 0.3,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "translations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "INTEGER"},
                                "zh": {"type": "STRING"},
                            },
                            "required": ["id", "zh"],
                        },
                    }
                },
                "required": ["translations"],
            },
        }
        tl = thinking_level.strip().lower()
        if tl and tl not in ("off", "none", "disabled"):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": tl}

        item_refs = [{"filename": e["filename"], "index": e["index"]} for e in entries]
        chunk_info: dict = {
            "length": len(entries),
            "item_refs": item_refs,
        }
        if len(pchunk["files"]) == 1:
            chunk_info["filename"] = pchunk["files"][0]
            chunk_info["start"] = entries[0]["index"]
        chunk_map[key] = chunk_info

        requests.append({
            "key": key,
            "request": {
                "systemInstruction": {"parts": [{"text": sys_instruction}]},
                "contents": [{"role": "user", "parts": [{"text": "\n\n".join(prompt_parts)}]}],
                "generationConfig": gen_cfg,
                "safetySettings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                ],
            },
        })

        if context_num > 0:
            rolling_context = (rolling_context + chunk_ctx_texts)[-context_num:]

    meta = {
        "model": model,
        "thinking_level": thinking_level,
        "source_lang": norm_src,
        "target_lang": norm_lang,
        "content_mode": eff_content_mode,
        "translate_names": bool(translate_names),
        "skip_punct_lines": bool(skip_punct_lines),
        "pack_small_files": bool(pack_small_files),
        "compact_glossary": bool(compact_glossary),
        "name_map": used_name_map,
        "gt_input_dir": str(gt_input_dir),
        "gt_output_dir": str(gt_output_dir),
        "total_files": len(file_records),
        "skipped_files": skipped_files,
        "total_paras": total_paras,
        "active_paras": active_paras,
        "passthrough_paras": passthrough_count,
        "passthrough_indices": {fn: sorted(idxs) for fn, idxs in passthrough_map.items() if idxs},
        "total_requests": len(requests),
        "files": file_records,
        "chunk_map": chunk_map,
    }
    return requests, meta


def _http_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 90,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {err_body[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error on {method} {url}: {exc.reason}") from exc


def upload_jsonl_file(jsonl_path: Path, api_key: str, display_name: str) -> str:
    raw_bytes = jsonl_path.read_bytes()
    init_headers = {
        "x-goog-api-key": api_key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(raw_bytes)),
        "X-Goog-Upload-Header-Content-Type": "application/jsonl",
        "Content-Type": "application/json",
    }
    init_body = json.dumps({"file": {"display_name": display_name}}).encode("utf-8")
    _, resp_headers, _ = _http_request(
        f"{API_BASE}/upload/v1beta/files",
        method="POST",
        headers=init_headers,
        data=init_body,
        timeout=60,
    )
    upload_url = resp_headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Files API did not return x-goog-upload-url header.")

    fin_headers = {
        "Content-Length": str(len(raw_bytes)),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
    }
    _, _, body = _http_request(
        upload_url,
        method="POST",
        headers=fin_headers,
        data=raw_bytes,
        timeout=180,
    )
    parsed = json.loads(body.decode("utf-8"))
    file_name = (parsed.get("file") or {}).get("name") or parsed.get("name")
    if not file_name:
        raise RuntimeError(f"Unexpected file upload response: {parsed}")
    return str(file_name)


def submit_batch_job(model: str, uploaded_file_name: str, api_key: str, display_name: str) -> dict:
    payload = {
        "batch": {
            "display_name": display_name,
            "input_config": {
                "file_name": uploaded_file_name,
            },
        }
    }
    _, _, body = _http_request(
        f"{API_BASE}/v1beta/models/{model}:batchGenerateContent",
        method="POST",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        data=json.dumps(payload).encode("utf-8"),
        timeout=60,
    )
    return json.loads(body.decode("utf-8"))


def get_batch_status(batch_name: str, api_key: str) -> dict:
    name = batch_name if batch_name.startswith("batches/") else f"batches/{batch_name}"
    _, _, body = _http_request(
        f"{API_BASE}/v1beta/{name}",
        method="GET",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        timeout=60,
    )
    return json.loads(body.decode("utf-8"))


def _extract_batch_state_and_output(job_data: dict) -> tuple[str, str]:
    meta = job_data.get("metadata") or {}
    resp = job_data.get("response") or {}
    state = str(meta.get("state") or job_data.get("state") or "JOB_STATE_UNSPECIFIED")
    out_file = str(
        resp.get("responsesFile")
        or (meta.get("output") or {}).get("responsesFile")
        or job_data.get("responsesFile")
        or (resp.get("dest") or {}).get("fileName")
        or (job_data.get("dest") or {}).get("fileName")
        or (job_data.get("output") or {}).get("responsesFile")
        or ""
    )
    return state, out_file


def _extract_inlined_responses(job_data: dict) -> list[dict]:
    meta = job_data.get("metadata") or {}
    resp = job_data.get("response") or {}
    for container in (resp.get("inlinedResponses"), (meta.get("output") or {}).get("inlinedResponses")):
        if isinstance(container, list) and container:
            return container
        if isinstance(container, dict) and isinstance(container.get("inlinedResponses"), list):
            return container["inlinedResponses"]
    return []


def _extract_text_from_response(resp_obj: dict) -> str:
    candidates = resp_obj.get("candidates") or []
    if not candidates:
        return ""
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    text_chunks = [
        str(p.get("text") or "")
        for p in parts
        if not p.get("thought") and p.get("text")
    ]
    return "".join(text_chunks).strip()


def _extract_translations_map(data: dict | list) -> dict[int, str]:
    items = data.get("translations") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("Expected 'translations' list in response JSON")
    out: dict[int, str] = {}
    for entry in items:
        if isinstance(entry, dict) and "id" in entry and "zh" in entry:
            out[int(entry["id"])] = str(entry["zh"])
    return out


def _parse_translations_json(raw_text: str) -> dict[int, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    return _extract_translations_map(data)


def assemble_responses_jsonl(responses_jsonl_path: Path, state: dict) -> dict:
    """Assemble downloaded batch_responses.jsonl into gt_output/part_*.json files."""
    gt_output_dir = Path(state["gt_output_dir"])
    gt_output_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict] = state["files"]
    chunk_map: dict[str, dict] = state["chunk_map"]

    # Initialize per-file mutable output arrays seeded with originals for fallback
    assembled: dict[str, list[str]] = {
        fname: list(info["originals"]) for fname, info in files_meta.items()
    }
    translated_flags: dict[str, list[bool]] = {
        fname: [False] * int(info["count"]) for fname, info in files_meta.items()
    }
    pt_indices_map = state.get("passthrough_indices") or {}
    passthrough_paras = 0
    for fname, idxs in pt_indices_map.items():
        if fname in translated_flags and isinstance(idxs, list):
            for idx_val in idxs:
                i_pt = int(idx_val)
                if 0 <= i_pt < len(translated_flags[fname]):
                    translated_flags[fname][i_pt] = True
                    passthrough_paras += 1

    total_in_tok = 0
    total_out_tok = 0
    total_thought_tok = 0
    failed_chunks: list[str] = []

    if responses_jsonl_path.is_file():
        for line_no, raw_line in enumerate(
            responses_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = str(rec.get("key") or "")
            if key not in chunk_map:
                continue
            cinfo = chunk_map[key]

            if rec.get("error"):
                failed_chunks.append(f"{key} (API error: {rec['error']})")
                continue

            resp_obj = rec.get("response") or {}
            usage = resp_obj.get("usageMetadata") or {}
            total_in_tok += int(usage.get("promptTokenCount") or 0)
            total_out_tok += int(usage.get("candidatesTokenCount") or 0)
            total_thought_tok += int(usage.get("thoughtsTokenCount") or 0)

            raw_text = _extract_text_from_response(resp_obj)
            if not raw_text:
                failed_chunks.append(f"{key} (empty text at response line {line_no})")
                continue

            try:
                id_to_zh = _parse_translations_json(raw_text)
            except Exception as exc:
                failed_chunks.append(f"{key} (JSON parse error: {exc})")
                continue

            item_refs = cinfo.get("item_refs")
            if isinstance(item_refs, list):
                for rel_idx, ref in enumerate(item_refs):
                    if rel_idx in id_to_zh:
                        r_fn = str(ref["filename"])
                        r_idx = int(ref["index"])
                        if r_fn in assembled and 0 <= r_idx < len(assembled[r_fn]):
                            assembled[r_fn][r_idx] = id_to_zh[rel_idx]
                            translated_flags[r_fn][r_idx] = True
            else:
                fname = cinfo["filename"]
                start = int(cinfo["start"])
                length = int(cinfo["length"])
                for rel_idx in range(length):
                    if rel_idx in id_to_zh:
                        assembled[fname][start + rel_idx] = id_to_zh[rel_idx]
                        translated_flags[fname][start + rel_idx] = True

    written_files = 0
    translated_paras = 0
    fallback_paras = 0
    translate_names = bool(state.get("translate_names", True))
    raw_name_map = state.get("name_map")
    name_map = (
        {str(k): str(v) for k, v in raw_name_map.items()}
        if isinstance(raw_name_map, dict)
        else {}
    )
    for fname in sorted(assembled.keys(), key=natural_key):
        orig_items = files_meta.get(fname, {}).get("orig_items")
        if isinstance(orig_items, list) and len(orig_items) == len(assembled[fname]):
            out_arr = [
                _build_output_item(orig_items[i], txt, name_map=name_map, translate_names=translate_names)
                for i, txt in enumerate(assembled[fname])
            ]
        else:
            out_arr = [{"message": txt} for txt in assembled[fname]]
        out_path = gt_output_dir / fname
        out_path.write_text(json.dumps(out_arr, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written_files += 1
        t_cnt = sum(1 for f in translated_flags[fname] if f)
        translated_paras += t_cnt
        fallback_paras += len(out_arr) - t_cnt

    return {
        "written_files": written_files,
        "translated_paras": translated_paras,
        "passthrough_paras": passthrough_paras,
        "fallback_paras": fallback_paras,
        "failed_chunks": failed_chunks,
        "prompt_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "thought_tokens": total_thought_tok,
    }


def download_responses_file(responses_file: str, out_path: Path, api_key: str) -> Path:
    rf = responses_file.lstrip("/")
    url = f"{API_BASE}/download/v1beta/{rf}:download?alt=media"
    _, _, body = _http_request(
        url,
        method="GET",
        headers={"x-goog-api-key": api_key},
        timeout=180,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(body)
    return out_path


def estimate_cost(jsonl_path: Path, total_paras: int, model: str) -> dict:
    # Rough token heuristic for Japanese + JSON prompt overhead
    raw_text = jsonl_path.read_text(encoding="utf-8")
    est_in_tokens = int(len(raw_text) * 0.65)
    # Approximate Chinese output + JSON wrapper (~0.75x Japanese text chars + wrapper)
    est_out_tokens = int(total_paras * 45)
    in_rate, out_rate = BATCH_PRICING_PER_1M.get(model, (0.75, 3.75))
    est_usd = (est_in_tokens / 1_000_000) * in_rate + (est_out_tokens / 1_000_000) * out_rate
    return {
        "jsonl_bytes": jsonl_path.stat().st_size,
        "est_input_tokens": est_in_tokens,
        "est_output_tokens": est_out_tokens,
        "in_rate": in_rate,
        "out_rate": out_rate,
        "est_usd": est_usd,
    }


GENDIC_CATEGORIES = ("人名", "称呼", "地名", "组织", "术语")

GENDIC_STAGE1_PROMPT = """请精读以下书籍或文档原文片段，尽量穷尽地提取其中出现的专有名词与核心术语，用于后续翻译术语表：
1. 人名：全名、单独出现的姓、单独出现的名、拼写变体以及文中出现的 OCR 错字（必须各自单独成条，禁止只在备注里说明而不单独列条）。
2. 称呼：外号、绰号、昵称、代号/呼号、尊称/蔑称、固定职衔或头衔。
3. 地名：国家、城市、街道、地区、岛屿、海域、山川、建筑据点或机构所在地。
4. 组织：政府机关、军队部队、企业商会、科研/教育机构、团队派系、宗教或虚构组织。
5. 术语：专业概念、技术/学科名词、产品/型号、种族/装备/特殊设定或关键专有词。

严格要求：
- 每个 `jp` 字段必须原封不动摘自原文（保留 JSON 字段名 `jp` 作为原文词条）。
- 每个 `zh` 字段填写准确一致的目标译名（保留 JSON 字段名 `zh`）。
- 不要收录普通动词、形容词或常见日常词汇。
- 为每条标注 `category`（只能从 `人名`、`称呼`、`地名`、`组织`、`术语` 五类中选一）及简短 `note`（人名可注明性别/身份，术语可注明语境/领域）。
- 严格按 JSON Schema 输出 `{"entries": [{"jp": "...", "zh": "...", "category": "...", "note": "..."}]}`。"""

GENDIC_STAGE2_PROMPT = """你是一位资深的书籍与文档本地化主编。下面是从全文各个片段中提取并经原文词频校验后的候选术语表（含出现频次 `freq` 与各片段的候选译法 `cands`）。
请你进行**全局消歧、去噪与统一**：

1. **统一异体与 OCR 错字（最关键）**：
   - 若多个 `jp` 原文词条指向同一人物/地点/事物（包括拼写变体、OCR 漏字/错字、简称），请以 `freq` 最高的规范写法为准，**将所有变体和错字的 `zh` 统一成完全相同的标准译名**，同时**保留每一个变体 `jp` 作为独立词条**（在 `note` 中注明“同 XX”或“XX 的异写/简称”）。
2. **拆分人名**：
   - 若候选列表中同时存在全名及单独出现的姓/名/昵称，全部保留并保持译名一致。
3. **纠正明显误译**：
   - 对明显属于音译或约定俗成译名的专有名词修正为地道译名，并统一全称与简称。
4. **去噪过滤**：
   - 剔除明显不是专有名词或核心术语的普通词、纯数字或无意义碎片。
5. **尊重锁定词条**：
   - 若下方提供了 `locked_entries`（用户已有手工词条），请保持它们的 `zh` 译名不变，并让与之关联的新增变体或简称与锁定译名保持一致。
6. **保留 JSON 角色名字段**：
   - 若候选条目带有 `is_speaker_name: true`（来自 GalTransl JSON 的 `name`/`names` 角色名字段），务必保留为 `人名`（或 `称呼`）并给出准确一致的目标译名 `zh`（即使 `cands` 中译名为空也请补全翻译）。
7. **分类与备注**：
   - 每条必须指定 `category` 为 `人名`、`称呼`、`地名`、`组织`、`术语` 之一，并写出简洁准确的 `note`。

严格按 JSON Schema 输出 `{"entries": [{"jp": "...", "zh": "...", "category": "...", "note": "..."}]}`。"""


def _load_json_files_for_gendic(json_path: Path) -> tuple[str, dict[str, int]]:
    """
    Load text and GalTransl `name`/`names` speaker counts from a single `.json` file
    or a directory of `.json` files.
    """
    if json_path.is_file():
        json_files = [json_path]
    elif json_path.is_dir():
        json_files = sorted(
            [p for p in json_path.iterdir() if p.is_file() and p.suffix.lower() == ".json"],
            key=lambda p: natural_key(p.name),
        )
    else:
        raise FileNotFoundError(f"JSON source not found: {json_path}")

    parts: list[str] = []
    speaker_counts: dict[str, int] = {}

    for jf in json_files:
        raw = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                names = _extract_item_names(item)
                for nm in names:
                    speaker_counts[nm] = speaker_counts.get(nm, 0) + 1
                txt = extract_item_text(item).strip()
                if names and txt:
                    parts.append(f"{' / '.join(names)}：{txt}")
                elif txt:
                    parts.append(txt)
                elif names:
                    parts.append(" / ".join(names))
        elif isinstance(raw, dict):
            pages = raw.get("pages")
            if isinstance(pages, dict):
                order = (raw.get("meta") or {}).get("page_order")
                if not isinstance(order, list) or not order:
                    order = sorted(pages.keys(), key=natural_key)
                for key in order:
                    entry = pages.get(key)
                    if isinstance(entry, dict):
                        txt = str(entry.get("text") or "").strip()
                        if txt and txt != "[ILLUSTRATION]":
                            parts.append(txt)
            else:
                for _k, val in raw.items():
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                    elif isinstance(val, dict):
                        names = _extract_item_names(val)
                        for nm in names:
                            speaker_counts[nm] = speaker_counts.get(nm, 0) + 1
                        txt = extract_item_text(val).strip()
                        if names and txt:
                            parts.append(f"{' / '.join(names)}：{txt}")
                        elif txt:
                            parts.append(txt)

    if not parts:
        raise FileNotFoundError(f"No translatable text found in JSON source: {json_path}")
    return "\n".join(parts), speaker_counts


def _load_gendic_source(
    jp_txt_path: Path | None,
    gt_input_dir: Path,
    gendic_json_path: Path | None = None,
) -> tuple[str, dict[str, int], str]:
    """
    Resolve source text and optional JSON speaker names for Gendic.
    Returns (full_text, speaker_counts, source_mode) where source_mode is 'json' or 'txt'.
    """
    if gendic_json_path is not None:
        text, speaker_counts = _load_json_files_for_gendic(gendic_json_path)
        return text, speaker_counts, "json"
    if jp_txt_path and jp_txt_path.is_file():
        txt = jp_txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            return txt, {}, "txt"
    if gt_input_dir.is_dir():
        text, speaker_counts = _load_json_files_for_gendic(gt_input_dir)
        return text, speaker_counts, "json"
    raise FileNotFoundError(
        f"No source text found (checked gendic_json={gendic_json_path}, jp_txt={jp_txt_path}, gt_input_dir={gt_input_dir})"
    )


def _load_full_jp_text(jp_txt_path: Path | None, gt_input_dir: Path) -> str:
    text, _speakers, _mode = _load_gendic_source(jp_txt_path, gt_input_dir, gendic_json_path=None)
    return text


def _split_text_for_gendic(text: str, max_chars: int = 18000) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for line in text.splitlines():
        add_len = len(line) + 1
        if buf and buf_len + add_len > max_chars:
            chunks.append("\n".join(buf))
            buf = []
            buf_len = 0
        buf.append(line)
        buf_len += add_len
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def _parse_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY",
    "PROHIBITED_CONTENT",
    "RECITATION",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "OTHER",
})


class GeminiContentBlockedError(RuntimeError):
    """Raised when Gemini refuses a request due to promptFeedback/finishReason safety blocks."""

    def __init__(self, reason: str, resp_obj: dict):
        self.reason = reason
        self.resp_obj = resp_obj
        super().__init__(f"Gemini blocked generateContent response ({reason}): {resp_obj}")


def _extract_block_reason(resp_obj: dict) -> str | None:
    if not isinstance(resp_obj, dict):
        return None
    prompt_fb = resp_obj.get("promptFeedback")
    if isinstance(prompt_fb, dict):
        reason = str(prompt_fb.get("blockReason") or "").strip()
        if reason:
            return reason
    candidates = resp_obj.get("candidates")
    if isinstance(candidates, list) and candidates:
        first = candidates[0]
        if isinstance(first, dict):
            finish = str(first.get("finishReason") or "").strip().upper()
            if finish in _BLOCKED_FINISH_REASONS:
                return finish
    return None


def _bisect_text_for_gendic(text: str) -> tuple[str, str] | None:
    lines = text.splitlines()
    if len(lines) >= 2:
        total = len(text)
        target = total // 2
        acc = 0
        split_idx = 1
        for i, line in enumerate(lines[:-1], start=1):
            acc += len(line) + 1
            split_idx = i
            if acc >= target:
                break
        left = "\n".join(lines[:split_idx]).strip()
        right = "\n".join(lines[split_idx:]).strip()
        if left and right:
            return left, right
    stripped = text.strip()
    if len(stripped) >= 2:
        mid = len(stripped) // 2
        left = stripped[:mid].strip()
        right = stripped[mid:].strip()
        if left and right:
            return left, right
    return None


def _call_generate_content_with_retry(
    model: str,
    payload: dict,
    api_key: str,
    timeout: int = 300,
    max_retries: int = 3,
) -> tuple[dict, tuple[int, int, int]]:
    last_err: Exception | None = None
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(max_retries + 1):
        try:
            _, _, body = _http_request(
                f"{API_BASE}/v1beta/models/{model}:generateContent",
                method="POST",
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                data=encoded,
                timeout=timeout,
            )
            resp_obj = json.loads(body.decode("utf-8"))
            usage = resp_obj.get("usageMetadata") or {}
            toks = (
                int(usage.get("promptTokenCount") or 0),
                int(usage.get("candidatesTokenCount") or 0),
                int(usage.get("thoughtsTokenCount") or 0),
            )
            raw_text = _extract_text_from_response(resp_obj)
            if not raw_text:
                block_reason = _extract_block_reason(resp_obj)
                if block_reason:
                    raise GeminiContentBlockedError(block_reason, resp_obj)
                raise RuntimeError(f"Empty text in generateContent response: {resp_obj}")
            return _parse_json_payload(raw_text), toks
        except GeminiContentBlockedError:
            raise
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            retryable = (
                "HTTP 429" in msg
                or "HTTP 500" in msg
                or "HTTP 502" in msg
                or "HTTP 503" in msg
                or "HTTP 504" in msg
                or "Network error" in msg
                or isinstance(exc, json.JSONDecodeError)
            )
            if attempt < max_retries and retryable:
                time.sleep(2 ** attempt)
                continue
            raise
    assert last_err is not None
    raise last_err


def _gendic_gen_config(thinking_level: str, temperature: float = 0.2) -> dict:
    gen_cfg: dict = {
        "temperature": temperature,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "entries": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "jp": {"type": "STRING"},
                            "zh": {"type": "STRING"},
                            "category": {"type": "STRING"},
                            "note": {"type": "STRING"},
                        },
                        "required": ["jp", "zh", "category", "note"],
                    },
                }
            },
            "required": ["entries"],
        },
    }
    tl = thinking_level.strip().lower()
    if tl and tl not in ("off", "none", "disabled"):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": tl}
    return gen_cfg


def _normalize_category(raw_cat: str) -> str:
    c = str(raw_cat or "").strip()
    if c in GENDIC_CATEGORIES:
        return c
    for cat in GENDIC_CATEGORIES:
        if cat in c:
            return cat
    return "术语"


def _extract_gendic_chunk(
    idx: int,
    total_chunks: int,
    chunk: str,
    model: str,
    thinking_level: str,
    api_key: str,
    _depth: int = 0,
    _max_depth: int = 3,
    _min_chars: int = 1500,
    stage1_prompt: str = GENDIC_STAGE1_PROMPT,
) -> tuple[int, list[dict], tuple[int, int, int]]:
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"{stage1_prompt}\n\n【原文片段 {idx}/{total_chunks}】\n{chunk}"}],
            }
        ],
        "generationConfig": _gendic_gen_config(thinking_level, temperature=0.2),
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }
    try:
        parsed, toks = _call_generate_content_with_retry(model, payload, api_key, timeout=300)
    except GeminiContentBlockedError as exc:
        if _depth < _max_depth and len(chunk) > _min_chars:
            halves = _bisect_text_for_gendic(chunk)
            if halves is not None:
                left, right = halves
                print(
                    f"[GENDIC] Chunk {idx}/{total_chunks} blocked ({exc.reason}, {len(chunk):,} chars); "
                    f"splitting in half (depth {_depth + 1}/{_max_depth})...",
                    flush=True,
                )
                _, left_items, (lpi, lpo, lpt) = _extract_gendic_chunk(
                    idx, total_chunks, left, model, thinking_level, api_key,
                    _depth=_depth + 1, _max_depth=_max_depth, _min_chars=_min_chars,
                    stage1_prompt=stage1_prompt,
                )
                _, right_items, (rpi, rpo, rpt) = _extract_gendic_chunk(
                    idx, total_chunks, right, model, thinking_level, api_key,
                    _depth=_depth + 1, _max_depth=_max_depth, _min_chars=_min_chars,
                    stage1_prompt=stage1_prompt,
                )
                return idx, left_items + right_items, (lpi + rpi, lpo + rpo, lpt + rpt)
        print(
            f"[GENDIC] WARNING: Chunk {idx}/{total_chunks} segment ({len(chunk):,} chars) "
            f"blocked ({exc.reason}); skipping this segment.",
            flush=True,
        )
        return idx, [], (0, 0, 0)
    items = parsed.get("entries") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError(f"Expected 'entries' list from gendic chunk {idx}, got: {type(items)}")
    return idx, items, toks


def _unify_gendic_batch_gemini(
    cand_batch: list[dict],
    locked_list: list[dict],
    batch_label: str,
    model: str,
    stage2_thinking: str,
    api_key: str,
    _depth: int = 0,
    _max_depth: int = 3,
    stage2_prompt: str = GENDIC_STAGE2_PROMPT,
) -> tuple[list[dict], tuple[int, int, int]]:
    stage2_input = {
        "locked_entries": locked_list,
        "candidates": cand_batch,
    }
    payload2 = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"{stage2_prompt}\n\n【候选术语 JSON ({batch_label})】\n"
                            + json.dumps(stage2_input, ensure_ascii=False)
                        )
                    }
                ],
            }
        ],
        "generationConfig": _gendic_gen_config(stage2_thinking, temperature=0.15),
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }
    try:
        parsed2, toks = _call_generate_content_with_retry(model, payload2, api_key, timeout=300)
        items2 = parsed2.get("entries") if isinstance(parsed2, dict) else parsed2
        if not isinstance(items2, list):
            raise ValueError(f"Expected 'entries' list from gendic Stage 2, got: {type(items2)}")
        return items2, toks
    except Exception as exc:
        is_blocked = isinstance(exc, GeminiContentBlockedError)
        if is_blocked or _is_gendic_truncation_or_parse_error(exc):
            reason = exc.reason if is_blocked else str(exc)
            if _depth < _max_depth and len(cand_batch) > 1:
                mid = len(cand_batch) // 2
                print(
                    f"[GENDIC] Stage 2 batch {batch_label} failed ({reason}, {len(cand_batch)} candidates); "
                    f"splitting in half (depth {_depth + 1}/{_max_depth})...",
                    flush=True,
                )
                left_items, (lpi, lpo, lpt) = _unify_gendic_batch_gemini(
                    cand_batch[:mid], locked_list, f"{batch_label}.a", model, stage2_thinking, api_key,
                    _depth=_depth + 1, _max_depth=_max_depth, stage2_prompt=stage2_prompt,
                )
                right_items, (rpi, rpo, rpt) = _unify_gendic_batch_gemini(
                    cand_batch[mid:], locked_list, f"{batch_label}.b", model, stage2_thinking, api_key,
                    _depth=_depth + 1, _max_depth=_max_depth, stage2_prompt=stage2_prompt,
                )
                return left_items + right_items, (lpi + rpi, lpo + rpo, lpt + rpt)
            print(
                f"[GENDIC] WARNING: Stage 2 batch {batch_label} ({len(cand_batch)} candidates) "
                f"failed ({reason}); keeping top Stage 1 candidates as fallback.",
                flush=True,
            )
            return _fallback_stage1_candidates(cand_batch), (0, 0, 0)
        raise


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
LOCAL_REASONING_EFFORTS = ("off", "low", "medium", "high", "xhigh")
LOCAL_THINKING_CHOICES = ("off", "low", "medium", "high", "xhigh", "server", "on")
FORCED_THINKING_MODEL_PATTERNS = ("muse-glimmer",)


def _is_forced_thinking_model(model: str) -> bool:
    """Return True for model families that always emit reasoning traces and break under response_format."""
    low = (model or "").strip().lower()
    return any(pat in low for pat in FORCED_THINKING_MODEL_PATTERNS)

LOCAL_TRANSLATE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "zh": {"type": "string"},
                },
                "required": ["id", "zh"],
            },
        }
    },
    "required": ["translations"],
}

LOCAL_GENDIC_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "jp": {"type": "string"},
                    "zh": {"type": "string"},
                    "category": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["jp", "zh", "category", "note"],
            },
        }
    },
    "required": ["entries"],
}

LOCAL_REVIEW_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "zh": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "zh", "reason"],
            },
        }
    },
    "required": ["edits"],
}


def _resolve_local_chat_url(api_base: str) -> str:
    """Normalize an OpenAI-compatible base URL to .../chat/completions."""
    base = (api_base or "").strip().rstrip("/") or "http://127.0.0.1:8080"
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _estimate_tokens(text: str) -> int:
    """Conservative CJK/ASCII token count estimator for context budget planning."""
    if not text:
        return 16
    ascii_cnt = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_cnt = len(text) - ascii_cnt
    return int(non_ascii_cnt * 0.95 + ascii_cnt * 0.35) + 16


def _extract_json_from_llm_text(raw_text: str) -> dict | list:
    """Strip <think> tags and code fences, then parse JSON object or array."""
    cleaned = THINK_BLOCK_RE.sub("", str(raw_text or "")).strip()
    if "<think>" in cleaned.lower():
        raise RuntimeError(
            "Model output truncated inside <think> block; increase --local-max-tokens or set --local-thinking off"
        )
    if not cleaned:
        raise ValueError("Empty LLM response after stripping <think> block")

    candidate = cleaned
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
        candidate = candidate.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue

    return json.loads(candidate)


def _atomic_write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class LocalLLMClient:
    """OpenAI-compatible client for local LLMs (llama.cpp / vLLM / Ollama) with adaptive capability negotiation."""

    def __init__(
        self,
        api_base: str = "http://127.0.0.1:8080/v1",
        model: str = "qwen4-35b-a3b",
        api_key: str = "",
        context_length: int = 100000,
        max_tokens: int = 16384,
        thinking: str = "off",
        temperature: float = 0.3,
        presence_penalty: float = 0.15,
        timeout: int = 600,
    ) -> None:
        self.api_base = (api_base or "http://127.0.0.1:8080/v1").strip()
        self.model = (model or "qwen4-35b-a3b").strip()
        self.api_key = (api_key or "").strip()
        self.context_length = max(2048, int(context_length or 100000))
        self.max_tokens = max(256, int(max_tokens or 16384))
        self.thinking = str(thinking or "off").strip().lower()
        if self.thinking == "on":
            self.thinking = "low"
        elif self.thinking not in ("off", "low", "medium", "high", "xhigh", "server"):
            self.thinking = "off"
        # Forced-thinking models (e.g. Muse Glimmer 1.5) reject/ignore "off" and silently fall back to xhigh;
        # map "off" to their minimum valid effort ("low") so latency and thinking tokens stay bounded.
        if self.thinking == "off" and _is_forced_thinking_model(self.model):
            self.thinking = "low"
        self.thinking_enabled = self.thinking in ("low", "medium", "high", "xhigh")
        self.temperature = float(temperature)
        self.presence_penalty = float(presence_penalty)
        self.timeout = max(10, int(timeout or 600))

        self._lock = threading.Lock()
        # Avoid strict GBNF/guided JSON grammar conflicts when reasoning is enabled or forced by the model
        self._response_format_mode = (
            "none"
            if (self.thinking_enabled or _is_forced_thinking_model(self.model))
            else "json_schema"
        )
        self._send_reasoning_effort = self.thinking in LOCAL_REASONING_EFFORTS
        # For "off", also send chat_template_kwargs={"enable_thinking": False} for servers that ignore reasoning_effort;
        # for low/medium/high/xhigh, send reasoning_effort only so chat_template_kwargs cannot override the effort level.
        self._send_template_kwargs = self.thinking == "off"

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict | None = None,
        schema_name: str = "response",
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_retries: int = 3,
    ) -> tuple[dict | list, tuple[int, int, int]]:
        url = _resolve_local_chat_url(self.api_base)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        prompt_est = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
        safe_cap = max(512, int(self.context_length * 0.95) - prompt_est)
        base_max = self.max_tokens if max_tokens is None else int(max_tokens)
        eff_max_tokens = max(256, min(base_max, safe_cap))

        parse_retries = 0
        transient_retries = 0
        capability_downgrades = 0

        while True:
            with self._lock:
                rf_mode = self._response_format_mode
                send_reasoning = self._send_reasoning_effort
                send_kwargs = self._send_template_kwargs

            cur_temp = self.temperature if temperature is None else float(temperature)
            if parse_retries > 0:
                cur_temp = max(0.05, round(cur_temp - 0.1 * parse_retries, 3))

            payload: dict = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": cur_temp,
                "max_tokens": eff_max_tokens,
            }
            if self.presence_penalty != 0.0:
                payload["presence_penalty"] = self.presence_penalty
            if send_reasoning:
                payload["reasoning_effort"] = self.thinking
            if send_kwargs:
                payload["chat_template_kwargs"] = {"enable_thinking": self.thinking_enabled}
            if json_schema is not None and rf_mode == "json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }
            elif json_schema is not None and rf_mode == "json_object":
                payload["response_format"] = {"type": "json_object"}

            try:
                _, _, body = _http_request(
                    url,
                    method="POST",
                    headers=headers,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    timeout=self.timeout,
                )
                resp_obj = json.loads(body.decode("utf-8"))
                choices = resp_obj.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in local LLM response: {resp_obj}")
                msg_obj = choices[0].get("message") or {}
                raw_content = str(msg_obj.get("content") or "")
                reasoning_text = str(
                    msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or ""
                ).strip()
                if reasoning_text and rf_mode != "none":
                    # Server ignored enable_thinking=False and is still reasoning; disable guided JSON for future calls.
                    with self._lock:
                        if self._response_format_mode != "none":
                            self._response_format_mode = "none"
                if not raw_content.strip():
                    if json_schema is not None and rf_mode != "none" and capability_downgrades < 5:
                        # Forced-thinking models under json_schema/json_object often return whitespace-only content until max_tokens.
                        with self._lock:
                            if self._response_format_mode == rf_mode:
                                self._response_format_mode = "none"
                        capability_downgrades += 1
                        continue
                    if reasoning_text:
                        raise RuntimeError(
                            "Model output truncated inside <think> / reasoning_content; "
                            "increase --local-max-tokens or set --local-thinking off"
                        )
                    raise ValueError("Empty message content in local LLM response")

                usage = resp_obj.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                toks = (
                    int(usage.get("prompt_tokens") or 0),
                    int(usage.get("completion_tokens") or 0),
                    int(details.get("reasoning_tokens") or 0),
                )
                try:
                    parsed = _extract_json_from_llm_text(raw_content)
                except (json.JSONDecodeError, ValueError):
                    if json_schema is not None and rf_mode != "none" and capability_downgrades < 5:
                        with self._lock:
                            if self._response_format_mode == rf_mode:
                                self._response_format_mode = "none"
                        capability_downgrades += 1
                        continue
                    raise
                return parsed, toks
            except Exception as exc:
                msg = str(exc)
                msg_lower = msg.lower()
                is_400_422 = "http 400" in msg_lower or "http 422" in msg_lower

                if is_400_422 and capability_downgrades < 5:
                    mentions_kwargs = "chat_template_kwargs" in msg_lower
                    mentions_reasoning = "reasoning_effort" in msg_lower or "reasoning" in msg_lower
                    mentions_generic_extra = any(
                        kw in msg_lower for kw in ("extra_fields", "unknown field", "unrecognized", "extra inputs")
                    )
                    if send_kwargs and mentions_kwargs:
                        with self._lock:
                            self._send_template_kwargs = False
                        capability_downgrades += 1
                        continue
                    if send_reasoning and mentions_reasoning:
                        with self._lock:
                            self._send_reasoning_effort = False
                            if self.thinking_enabled:
                                self._send_template_kwargs = True
                        capability_downgrades += 1
                        continue
                    if json_schema is not None and rf_mode != "none":
                        next_mode = "json_object" if rf_mode == "json_schema" else "none"
                        with self._lock:
                            if self._response_format_mode == rf_mode:
                                self._response_format_mode = next_mode
                        capability_downgrades += 1
                        continue
                    if send_kwargs and (mentions_generic_extra or not send_reasoning):
                        with self._lock:
                            self._send_template_kwargs = False
                        capability_downgrades += 1
                        continue
                    if send_reasoning:
                        with self._lock:
                            self._send_reasoning_effort = False
                            if self.thinking_enabled and not send_kwargs:
                                self._send_template_kwargs = True
                        capability_downgrades += 1
                        continue

                is_parse_or_trunc = (
                    isinstance(exc, (json.JSONDecodeError, ValueError))
                    or "truncated inside <think>" in msg_lower
                    or "empty message content" in msg_lower
                )
                is_transient = (
                    isinstance(exc, TimeoutError)
                    or "http 429" in msg_lower
                    or "http 500" in msg_lower
                    or "http 502" in msg_lower
                    or "http 503" in msg_lower
                    or "http 504" in msg_lower
                    or "network error" in msg_lower
                    or "timed out" in msg_lower
                )

                if is_parse_or_trunc and parse_retries < max_retries:
                    parse_retries += 1
                    time.sleep(min(8, 2 ** (parse_retries - 1)))
                    continue
                if is_transient and transient_retries < max_retries:
                    transient_retries += 1
                    time.sleep(min(16, 2 ** (transient_retries - 1)))
                    continue
                raise


def _format_glossary_lines(terms: list[tuple[str, str, str]], compact_glossary: bool = True) -> str:
    lines = ["【术语表 Glossary（必须严格遵守）】"]
    for jp, zh, note in terms:
        clean_note = _clean_glossary_note(note) if compact_glossary else str(note or "").strip()
        lines.append(f"- {jp} -> {zh}" + (f" ({clean_note})" if clean_note else ""))
    return "\n".join(lines)


def _build_local_system_with_glossary(
    base_system: str,
    glossary: list[tuple[str, str, str]],
    context_length: int,
    compact_glossary: bool = True,
) -> tuple[str, bool]:
    """Attach the full glossary to the system prompt for KV-cache prefix reuse when within budget."""
    if not glossary:
        return base_system, False
    glossary_block = _format_glossary_lines(glossary, compact_glossary=compact_glossary)
    if _estimate_tokens(glossary_block) <= min(int(context_length * 0.18), 18000):
        return f"{base_system}\n\n{glossary_block}", True
    return base_system, False


def _fit_local_prompt_budget(
    system_prompt: str,
    matched_terms: list[tuple[str, str, str]],
    ctx_lines: list[str],
    items_block: str,
    context_length: int,
    max_tokens: int,
    ctx_header: str,
    thinking_on: bool = False,
) -> tuple[str, int, int]:
    """Trim oldest context lines if needed so prompt + output fit comfortably inside context_length."""
    safe_total = max(2048, int(context_length * 0.95))
    est_items_tok = _estimate_tokens(items_block)
    min_output = min(max_tokens, max(1024, int(est_items_tok * (2.5 if thinking_on else 1.8))))
    max_input = max(1024, safe_total - min_output)
    sys_tok = _estimate_tokens(system_prompt)
    trimmed_ctx = list(ctx_lines)

    def _assemble(cur_ctx: list[str]) -> str:
        parts: list[str] = []
        if matched_terms:
            parts.append(_format_glossary_lines(matched_terms))
        if cur_ctx:
            parts.append(f"{ctx_header}\n" + "\n".join(cur_ctx))
        parts.append(items_block)
        return "\n\n".join(parts)

    user_prompt = _assemble(trimmed_ctx)
    while trimmed_ctx and (sys_tok + _estimate_tokens(user_prompt) > max_input):
        trimmed_ctx.pop(0)
        user_prompt = _assemble(trimmed_ctx)

    est_prompt_tok = sys_tok + _estimate_tokens(user_prompt)
    effective_max_tokens = max(512, min(max_tokens, safe_total - est_prompt_tok))
    return user_prompt, effective_max_tokens, est_prompt_tok


def _is_gendic_truncation_or_parse_error(exc: Exception) -> bool:
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return True
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in (
            "unterminated string",
            "truncated",
            "expecting",
            "empty message content",
            "empty text in generatecontent",
        )
    )


def _fallback_stage1_candidates(cand_batch: list[dict]) -> list[dict]:
    fallback_items: list[dict] = []
    for cand in cand_batch:
        jp = cand.get("jp")
        cands = cand.get("cands") or []
        valid_cands = [c for c in cands if str(c.get("zh") or "").strip()]
        if jp and valid_cands:
            top = valid_cands[0]
            fallback_items.append({
                "jp": jp,
                "zh": top.get("zh", ""),
                "category": top.get("cat", "术语"),
                "note": top.get("note", ""),
            })
    return fallback_items


def _local_gendic_stage2_max_items(local_client: "LocalLLMClient") -> int:
    """
    Bound Stage 2 batch item count by local_client.max_tokens so the output JSON array
    (`entries`) does not get truncated mid-string.
    """
    ratio = 0.45 if local_client.thinking_enabled else 0.72
    avail_out = max(1024, int(local_client.max_tokens * ratio))
    # ~65 output tokens per glossary entry (jp + zh + category + note + JSON structure)
    return max(20, min(250, avail_out // 65))


def _extract_gendic_chunk_local(
    idx: int,
    total_chunks: int,
    chunk: str,
    local_client: "LocalLLMClient",
    stage1_prompt: str = GENDIC_STAGE1_PROMPT,
    system_prompt: str = "你是一位资深的书籍与文档本地化编辑，擅长从原文中精确提取专有名词与术语并严格按 JSON Schema 输出。",
    _depth: int = 0,
    _max_depth: int = 3,
    _min_chars: int = 1500,
) -> tuple[int, list[dict], tuple[int, int, int]]:
    user_prompt = f"{stage1_prompt}\n\n【原文片段 {idx}/{total_chunks}】\n{chunk}"
    try:
        parsed, toks = local_client.call_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=LOCAL_GENDIC_SCHEMA,
            schema_name="gendic_entries",
            temperature=0.2,
        )
        items = parsed.get("entries") if isinstance(parsed, dict) else parsed
        if not isinstance(items, list):
            raise ValueError(f"Expected 'entries' list from local gendic chunk {idx}, got: {type(items)}")
        return idx, items, toks
    except Exception as exc:
        if _is_gendic_truncation_or_parse_error(exc) and _depth < _max_depth and len(chunk) > _min_chars:
            halves = _bisect_text_for_gendic(chunk)
            if halves is not None:
                left, right = halves
                print(
                    f"[GENDIC] Local Stage 1 chunk {idx}/{total_chunks} truncated/parse failed ({exc}); "
                    f"splitting in half (depth {_depth + 1}/{_max_depth})...",
                    flush=True,
                )
                _, left_items, (lpi, lpo, lpt) = _extract_gendic_chunk_local(
                    idx, total_chunks, left, local_client,
                    stage1_prompt=stage1_prompt, system_prompt=system_prompt,
                    _depth=_depth + 1, _max_depth=_max_depth, _min_chars=_min_chars,
                )
                _, right_items, (rpi, rpo, rpt) = _extract_gendic_chunk_local(
                    idx, total_chunks, right, local_client,
                    stage1_prompt=stage1_prompt, system_prompt=system_prompt,
                    _depth=_depth + 1, _max_depth=_max_depth, _min_chars=_min_chars,
                )
                return idx, left_items + right_items, (lpi + rpi, lpo + rpo, lpt + rpt)
        raise


def _unify_gendic_batch_local(
    cand_batch: list[dict],
    locked_list: list[dict],
    batch_label: str,
    local_client: "LocalLLMClient",
    stage2_prompt: str = GENDIC_STAGE2_PROMPT,
    system_prompt: str = "你是一位资深的书籍与文档本地化主编，请严格按 JSON Schema 输出统一后的术语表。",
    _depth: int = 0,
    _max_depth: int = 4,
) -> tuple[list[dict], tuple[int, int, int]]:
    stage2_input = {
        "locked_entries": locked_list,
        "candidates": cand_batch,
    }
    try:
        parsed2, toks = local_client.call_json(
            system_prompt=system_prompt,
            user_prompt=(
                f"{stage2_prompt}\n\n【候选术语 JSON ({batch_label})】\n"
                + json.dumps(stage2_input, ensure_ascii=False)
            ),
            json_schema=LOCAL_GENDIC_SCHEMA,
            schema_name="gendic_entries",
            temperature=0.15,
        )
        items2 = parsed2.get("entries") if isinstance(parsed2, dict) else parsed2
        if not isinstance(items2, list):
            raise ValueError(f"Expected 'entries' list from gendic Stage 2, got: {type(items2)}")
        return items2, toks
    except Exception as exc:
        if _is_gendic_truncation_or_parse_error(exc):
            if _depth < _max_depth and len(cand_batch) > 1:
                mid = len(cand_batch) // 2
                print(
                    f"[GENDIC] Local Stage 2 batch {batch_label} truncated/parse failed ({len(cand_batch)} candidates: {exc}); "
                    f"splitting in half (depth {_depth + 1}/{_max_depth})...",
                    flush=True,
                )
                left_items, (lpi, lpo, lpt) = _unify_gendic_batch_local(
                    cand_batch[:mid], locked_list, f"{batch_label}.a", local_client,
                    stage2_prompt=stage2_prompt, system_prompt=system_prompt,
                    _depth=_depth + 1, _max_depth=_max_depth,
                )
                right_items, (rpi, rpo, rpt) = _unify_gendic_batch_local(
                    cand_batch[mid:], locked_list, f"{batch_label}.b", local_client,
                    stage2_prompt=stage2_prompt, system_prompt=system_prompt,
                    _depth=_depth + 1, _max_depth=_max_depth,
                )
                return left_items + right_items, (lpi + rpi, lpo + rpo, lpt + rpt)
            print(
                f"[GENDIC] WARNING: Local Stage 2 batch {batch_label} ({len(cand_batch)} candidates) "
                f"failed ({exc}); keeping top Stage 1 candidates as fallback.",
                flush=True,
            )
            return _fallback_stage1_candidates(cand_batch), (0, 0, 0)
        raise


def run_gendic(
    jp_txt_path: Path | None,
    gt_input_dir: Path,
    dict_path: Path,
    model: str,
    thinking_level: str,
    api_key: str,
    force: bool = False,
    chunk_chars: int = 0,
    workers: int = 4,
    local_client: "LocalLLMClient | None" = None,
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
    gendic_json_path: Path | None = None,
) -> dict:
    """Two-stage Gendic: fine-grained chunk extraction + deterministic grounding + global unification."""
    norm_src = normalize_source_lang(source_lang)
    norm_lang = normalize_target_lang(target_lang)
    stage1_prompt, stage2_prompt, local_s1_sys, local_s2_sys = get_gendic_prompts(norm_lang, norm_src)
    full_text, speaker_counts, source_mode = _load_gendic_source(
        jp_txt_path, gt_input_dir, gendic_json_path=gendic_json_path
    )
    if chunk_chars <= 0:
        effective_chunk_chars = (
            min(36000, max(6000, int(local_client.context_length * 0.36)))
            if local_client is not None
            else 18000
        )
    else:
        effective_chunk_chars = chunk_chars
    chunks = _split_text_for_gendic(full_text, max_chars=max(2000, effective_chunk_chars))
    max_workers = min(max(1, workers), len(chunks))
    mode_desc = (
        f"provider=local, model={local_client.model}, ctx={local_client.context_length}, thinking={local_client.thinking}"
        if local_client is not None
        else f"model={model}, thinking={thinking_level}"
    )
    print(
        f"[GENDIC] Stage 1 ({source_mode}): {len(full_text):,} chars -> {len(chunks)} chunk(s) "
        f"(chunk_chars={effective_chunk_chars:,}, workers={max_workers}, {mode_desc})",
        flush=True,
    )
    if speaker_counts:
        print(
            f"[GENDIC] Detected {len(speaker_counts)} unique speaker name(s) from JSON name/names fields.",
            flush=True,
        )

    locked_entries: dict[str, tuple[str, str]] = {}
    if not force and dict_path.is_file():
        for jp, zh, note in load_glossary(dict_path):
            locked_entries[jp] = (zh, note)

    total_in_tok = 0
    total_out_tok = 0
    total_thought_tok = 0

    # Stage 1: Fine-grained chunk extraction
    raw_candidates: dict[str, list[dict]] = {}
    seen_cand_keys: dict[str, set[tuple[str, str]]] = {}

    def _collect_items(items: list[dict]):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            jp = str(entry.get("jp") or "").replace("\t", " ").replace("\n", " ").strip()
            zh = str(entry.get("zh") or "").replace("\t", " ").replace("\n", " ").strip()
            cat = _normalize_category(str(entry.get("category") or ""))
            note = str(entry.get("note") or "").replace("\t", " ").replace("\n", " ").strip()
            if not jp or not zh:
                continue
            sig = (zh, cat)
            if jp not in seen_cand_keys:
                seen_cand_keys[jp] = set()
                raw_candidates[jp] = []
            if sig not in seen_cand_keys[jp]:
                seen_cand_keys[jp].add(sig)
                raw_candidates[jp].append({"zh": zh, "cat": cat, "note": note})

    def _run_stage1_chunk(idx: int, chunk: str):
        if local_client is not None:
            return _extract_gendic_chunk_local(
                idx, len(chunks), chunk, local_client,
                stage1_prompt=stage1_prompt, system_prompt=local_s1_sys,
            )
        return _extract_gendic_chunk(
            idx, len(chunks), chunk, model, thinking_level, api_key,
            stage1_prompt=stage1_prompt,
        )

    if max_workers == 1:
        for idx, chunk in enumerate(chunks, start=1):
            print(f"[GENDIC] Extracting chunk {idx}/{len(chunks)} ({len(chunk):,} chars)...", flush=True)
            _, items, (pi, po, pt) = _run_stage1_chunk(idx, chunk)
            total_in_tok += pi
            total_out_tok += po
            total_thought_tok += pt
            _collect_items(items)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_run_stage1_chunk, idx, chunk): idx
                for idx, chunk in enumerate(chunks, start=1)
            }
            done_cnt = 0
            for fut in as_completed(futs):
                idx, items, (pi, po, pt) = fut.result()
                done_cnt += 1
                total_in_tok += pi
                total_out_tok += po
                total_thought_tok += pt
                _collect_items(items)
                print(
                    f"[GENDIC] Chunk {idx}/{len(chunks)} done ({done_cnt}/{len(chunks)}, raw={len(raw_candidates)})",
                    flush=True,
                )

    # Deterministic grounding & frequency counting
    grounded_candidates: list[dict] = []
    grounded_jps: set[str] = set()
    dropped_ungrounded = 0
    for jp, cands in raw_candidates.items():
        freq = full_text.count(jp)
        spk_cnt = speaker_counts.get(jp, 0)
        if freq <= 0 and spk_cnt <= 0:
            dropped_ungrounded += 1
            continue
        cand_obj: dict = {
            "jp": jp,
            "freq": max(freq, spk_cnt),
            "cands": cands[:4],
        }
        if spk_cnt > 0:
            cand_obj["is_speaker_name"] = True
        grounded_candidates.append(cand_obj)
        grounded_jps.add(jp)

    # Guarantee all GalTransl JSON `name`/`names` speaker entries reach Stage 2 unification
    injected_speakers = 0
    for spk_name, spk_cnt in sorted(speaker_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if spk_name in grounded_jps:
            continue
        freq = max(full_text.count(spk_name), spk_cnt)
        seed_cands: list[dict] = []
        if spk_name in locked_entries:
            l_zh, l_note = locked_entries[spk_name]
            seed_cands.append({"zh": l_zh, "cat": "人名", "note": l_note or "JSON角色名字段"})
        else:
            seed_cands.append({"zh": "", "cat": "人名", "note": "JSON角色名字段(name)，请补全译名"})
        grounded_candidates.append({
            "jp": spk_name,
            "freq": freq,
            "cands": seed_cands,
            "is_speaker_name": True,
        })
        grounded_jps.add(spk_name)
        injected_speakers += 1

    grounded_candidates.sort(key=lambda x: (-x["freq"], -len(x["jp"]), x["jp"]))
    spk_info = f", injected_speaker_names={injected_speakers}" if injected_speakers else ""
    print(
        f"[GENDIC] Grounding: {len(raw_candidates)} raw -> {len(grounded_candidates)} verified in text "
        f"(dropped {dropped_ungrounded} ungrounded{spk_info})",
        flush=True,
    )

    # Stage 2: Global unification & variant alignment
    stage2_thinking = "medium" if thinking_level.strip().lower() == "low" else thinking_level.strip()
    locked_list = [
        {"jp": jp, "zh": zh, "note": note, "freq": full_text.count(jp)}
        for jp, (zh, note) in locked_entries.items()
    ]

    unified_map: dict[str, tuple[str, str, str, int]] = {}  # jp -> (zh, cat, note, freq)
    if grounded_candidates:
        if local_client is not None:
            # Dynamically pack candidate batches respecting BOTH input context and max_tokens output budget
            max_stage2_tok = max(2048, int(local_client.context_length * 0.55))
            max_stage2_items = _local_gendic_stage2_max_items(local_client)
            base_overhead = _estimate_tokens(stage2_prompt) + _estimate_tokens(
                json.dumps(locked_list, ensure_ascii=False)
            )
            cand_batches: list[list[dict]] = []
            cur_batch: list[dict] = []
            cur_tok = base_overhead
            for cand in grounded_candidates:
                cand_tok = _estimate_tokens(json.dumps(cand, ensure_ascii=False))
                if cur_batch and (len(cur_batch) >= max_stage2_items or cur_tok + cand_tok > max_stage2_tok):
                    cand_batches.append(cur_batch)
                    cur_batch = []
                    cur_tok = base_overhead
                cur_batch.append(cand)
                cur_tok += cand_tok
            if cur_batch:
                cand_batches.append(cur_batch)
            stage2_desc = (
                f"local={local_client.model}, ctx={local_client.context_length}, "
                f"max_tok={local_client.max_tokens}, batch_cap={max_stage2_items}"
            )
        else:
            batch_limit = 300
            cand_batches = [
                grounded_candidates[i : i + batch_limit]
                for i in range(0, len(grounded_candidates), batch_limit)
            ]
            stage2_desc = f"thinking={stage2_thinking}"
        print(
            f"[GENDIC] Stage 2: Global unification across {len(cand_batches)} call(s) ({stage2_desc})...",
            flush=True,
        )
        for b_idx, cand_batch in enumerate(cand_batches, start=1):
            if local_client is not None:
                items2, (pi, po, pt) = _unify_gendic_batch_local(
                    cand_batch=cand_batch,
                    locked_list=locked_list,
                    batch_label=f"{b_idx}/{len(cand_batches)}",
                    local_client=local_client,
                    stage2_prompt=stage2_prompt,
                    system_prompt=local_s2_sys,
                )
            else:
                items2, (pi, po, pt) = _unify_gendic_batch_gemini(
                    cand_batch=cand_batch,
                    locked_list=locked_list,
                    batch_label=f"{b_idx}/{len(cand_batches)}",
                    model=model,
                    stage2_thinking=stage2_thinking,
                    api_key=api_key,
                    stage2_prompt=stage2_prompt,
                )
            total_in_tok += pi
            total_out_tok += po
            total_thought_tok += pt

            for entry in items2:
                if not isinstance(entry, dict):
                    continue
                jp = str(entry.get("jp") or "").replace("\t", " ").replace("\n", " ").strip()
                zh = str(entry.get("zh") or "").replace("\t", " ").replace("\n", " ").strip()
                cat = _normalize_category(str(entry.get("category") or ""))
                note = str(entry.get("note") or "").replace("\t", " ").replace("\n", " ").strip()
                if not jp or not zh:
                    continue
                freq = max(full_text.count(jp), speaker_counts.get(jp, 0))
                if freq <= 0 and jp not in locked_entries:
                    continue
                if jp not in unified_map:
                    unified_map[jp] = (zh, cat, note, freq)

    # Preserve locked manual entries verbatim while keeping Stage 2 category if detected
    preserved_count = 0
    for jp, (zh, note) in locked_entries.items():
        cat = unified_map[jp][1] if jp in unified_map else "术语"
        freq = full_text.count(jp)
        unified_map[jp] = (zh, cat, note, freq)
        preserved_count += 1
    newly_added = max(0, len(unified_map) - preserved_count)

    # Group by category and sort by frequency descending
    grouped: dict[str, list[tuple[str, str, str, int]]] = {c: [] for c in GENDIC_CATEGORIES}
    for jp, (zh, cat, note, freq) in unified_map.items():
        grouped[_normalize_category(cat)].append((jp, zh, note, freq))

    out_lines = [
        "# 格式为 原文[Tab]译文[Tab]解释（两阶段精细提取 + 全局统一，按类别与原文频次降序排列）",
    ]
    cat_counts: dict[str, int] = {}
    for cat in GENDIC_CATEGORIES:
        rows = sorted(grouped[cat], key=lambda r: (-r[3], -len(r[0]), r[0]))
        cat_counts[cat] = len(rows)
        if not rows:
            continue
        out_lines.append("")
        out_lines.append(f"----------↓{cat}↓----------")
        for jp, zh, note, _freq in rows:
            out_lines.append(f"{jp}\t{zh}\t{note}".rstrip("\t"))

    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    cat_summary = ", ".join(f"{c}={cat_counts[c]}" for c in GENDIC_CATEGORIES)
    print(
        f"[DONE] Wrote {len(unified_map)} glossary entries to {dict_path} "
        f"(preserved={preserved_count}, added={newly_added} | {cat_summary})",
        flush=True,
    )
    if total_in_tok or total_out_tok:
        print(
            f"[USAGE] prompt={total_in_tok:,}, output={total_out_tok:,}, thoughts={total_thought_tok:,}",
            flush=True,
        )
    return {
        "total": len(unified_map),
        "preserved": preserved_count,
        "added": newly_added,
        "raw_candidates": len(raw_candidates),
        "grounded_candidates": len(grounded_candidates),
        "json_speaker_names": len(speaker_counts),
        "source_mode": source_mode,
        "category_counts": cat_counts,
        "dict_path": str(dict_path),
    }


REVIEW_SYSTEM_INSTRUCTION = """你是一位资深的书籍与文档本地化终审校对编辑。
请逐条审校输入的简体中文译文段落（附带可选的原文参考与术语表），重点检查并修正以下问题：
1. 漏翻或残留的原文词句、误译（含褒贬/情感倾向与说话人视角不符）、乱码、错别字。
2. 与术语表（Glossary）不一致的人名、地名、组织名、专业术语译名。
3. 翻译腔与生硬直译（包括欧化或外语倒装语序、中转译痕迹、多余的「的/了/被/进行/感到/看来是这样」等冗词，以及机械字面直译），务必改写为自然地道、符合中文母语出版习惯的流畅表达。
4. 语序不通、指代混乱、病句，以及中文标点符号不规范（例如对话引号内漏缺句末句号等）。
5. 语气、口吻与上下文不符的平淡或生硬译文：结合原文还原说话人的身份、情绪、敬语/古风/口语色彩，但不得擅自增删原意。

严格遵守以下输出规则：
- 仅返回**确实需要修改**的段落！如果某段翻译已经准确且自然地道、无翻译腔，**不要**将其放入 `edits` 数组。
- 绝对不要合并、拆分或增删段落；保留原有的对话引号风格、`**` 标记与 `## ` 章节标题前缀，但可补全或修正引号内漏缺、错误的中文标点。
- 严格按 JSON Schema 输出 `{"edits": [{"id": <int>, "zh": "<修正后的完整段落>", "reason": "<简短修改原因>"}]}`。"""


def _load_bilingual_jp_map(review_txt_path: Path) -> dict[str, str]:
    """Load ZH -> JP lookup map from sibling `<title>_bilingual.txt` if present."""
    stem = review_txt_path.stem
    candidates = [review_txt_path.parent / f"{stem}_bilingual.txt"]
    if stem.endswith("_reviewed"):
        candidates.append(review_txt_path.parent / f"{stem[:-9]}_bilingual.txt")

    bi_path = next((p for p in candidates if p.is_file()), None)
    if not bi_path:
        return {}

    zh_to_jp: dict[str, str] = {}
    cur_jp: str | None = None
    for line in bi_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("JP: "):
            cur_jp = line[4:].strip()
        elif line.startswith("ZH: ") and cur_jp is not None:
            zh_clean = line[4:].strip().lstrip("\u3000 \t")
            if zh_clean and cur_jp:
                zh_to_jp[zh_clean] = cur_jp
            cur_jp = None
    return zh_to_jp


def build_review_batch_requests(
    review_txt_path: Path,
    review_output_path: Path,
    review_report_path: Path,
    glossary: list[tuple[str, str, str]],
    model: str,
    thinking_level: str,
    chunk_size: int,
    context_num: int,
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
) -> tuple[list[dict], dict]:
    """Build sparse-diff Gemini Batch review requests from a translated TXT."""
    if not review_txt_path.is_file():
        raise FileNotFoundError(f"Review TXT not found: {review_txt_path}")

    norm_src = normalize_source_lang(source_lang)
    norm_lang = normalize_target_lang(target_lang)
    review_sys_instruction = get_review_system_instruction(norm_lang, norm_src)

    jp_map = _load_bilingual_jp_map(review_txt_path)
    raw_lines = review_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    illust_re = re.compile(r"^【插画[：:].+?】$")

    items_to_review: list[dict] = []
    for lineno, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped or illust_re.match(stripped):
            continue
        indent_len = len(raw_line) - len(raw_line.lstrip("\u3000 \t"))
        indent = raw_line[:indent_len]
        matched_jp = jp_map.get(stripped, "")
        items_to_review.append({
            "lineno": lineno,
            "indent": indent,
            "orig_zh": stripped,
            "jp": matched_jp,
        })

    step = max(1, chunk_size)
    requests: list[dict] = []
    chunk_map: dict[str, dict] = {}
    rolling_ctx: list[str] = []

    for chunk_idx, start in enumerate(range(0, len(items_to_review), step)):
        chunk_items = items_to_review[start : start + step]
        ctx_slice = rolling_ctx[-context_num:] if context_num > 0 else []

        haystack = "\n".join(
            ctx_slice + [it["orig_zh"] for it in chunk_items] + [it["jp"] for it in chunk_items if it["jp"]]
        )
        matched_terms = [
            (jp, zh, note) for jp, zh, note in glossary if jp in haystack or zh in haystack
        ][:120]

        prompt_parts: list[str] = []
        if matched_terms:
            gl_lines = ["【术语表 Glossary（必须严格统一）】"]
            for jp, zh, note in matched_terms:
                gl_lines.append(f"- {jp} -> {zh}" + (f" ({note})" if note else ""))
            prompt_parts.append("\n".join(gl_lines))

        if ctx_slice:
            prompt_parts.append("【前文译文参考 Context（仅供理解语境，勿修改）】\n" + "\n".join(ctx_slice))

        payload_items = []
        for rel_id, it in enumerate(chunk_items):
            obj: dict = {"id": rel_id, "zh": it["orig_zh"]}
            if it["jp"]:
                obj["jp"] = it["jp"]
            payload_items.append(obj)

        prompt_parts.append(
            "【待审校段落 Items（仅返回需要修正的 id 与修正后 zh）】\n"
            + json.dumps(payload_items, ensure_ascii=False)
        )

        gen_cfg: dict = {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "edits": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "INTEGER"},
                                "zh": {"type": "STRING"},
                                "reason": {"type": "STRING"},
                            },
                            "required": ["id", "zh", "reason"],
                        },
                    }
                },
                "required": ["edits"],
            },
        }
        tl = thinking_level.strip().lower()
        if tl and tl not in ("off", "none", "disabled"):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": tl}

        key = f"review::{chunk_idx}"
        chunk_map[key] = {"items": chunk_items}
        requests.append({
            "key": key,
            "request": {
                "systemInstruction": {"parts": [{"text": review_sys_instruction}]},
                "contents": [{"role": "user", "parts": [{"text": "\n\n".join(prompt_parts)}]}],
                "generationConfig": gen_cfg,
                "safetySettings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                ],
            },
        })

        if context_num > 0:
            rolling_ctx = (rolling_ctx + [it["orig_zh"] for it in chunk_items])[-context_num:]

    meta = {
        "kind": "review",
        "model": model,
        "thinking_level": thinking_level,
        "source_lang": norm_src,
        "target_lang": norm_lang,
        "review_txt_path": str(review_txt_path),
        "review_output_path": str(review_output_path),
        "review_report_path": str(review_report_path),
        "bilingual_matched": sum(1 for it in items_to_review if it["jp"]),
        "total_paras": len(items_to_review),
        "total_requests": len(requests),
        "chunk_map": chunk_map,
    }
    return requests, meta


def assemble_review_responses_jsonl(responses_jsonl_path: Path, state: dict) -> dict:
    """Apply sparse-diff AI reviewer edits onto the Chinese TXT and write review_audit.log."""
    review_txt_path = Path(state["review_txt_path"])
    review_output_path = Path(state["review_output_path"])
    review_report_path = Path(state["review_report_path"])

    lines = review_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    chunk_map: dict[str, dict] = state["chunk_map"]

    total_in_tok = 0
    total_out_tok = 0
    total_thought_tok = 0
    failed_chunks: list[str] = []
    audit_entries: list[str] = []
    edits_applied = 0

    for line_no, raw_line in enumerate(
        responses_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = str(rec.get("key") or "")
        if key not in chunk_map:
            continue
        citems = chunk_map[key]["items"]

        if rec.get("error"):
            failed_chunks.append(f"{key} (API error: {rec['error']})")
            continue

        resp_obj = rec.get("response") or {}
        usage = resp_obj.get("usageMetadata") or {}
        total_in_tok += int(usage.get("promptTokenCount") or 0)
        total_out_tok += int(usage.get("candidatesTokenCount") or 0)
        total_thought_tok += int(usage.get("thoughtsTokenCount") or 0)

        raw_text = _extract_text_from_response(resp_obj)
        if not raw_text:
            failed_chunks.append(f"{key} (empty text at response line {line_no})")
            continue

        try:
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned)
            edits = parsed.get("edits") if isinstance(parsed, dict) else parsed
            if not isinstance(edits, list):
                raise ValueError("Expected 'edits' list in response JSON")
        except Exception as exc:
            failed_chunks.append(f"{key} (JSON parse error: {exc})")
            continue

        for edit in edits:
            if not isinstance(edit, dict) or "id" not in edit or "zh" not in edit:
                continue
            rel_id = int(edit["id"])
            if rel_id < 0 or rel_id >= len(citems):
                continue
            item = citems[rel_id]
            orig_zh = item["orig_zh"]
            new_zh = str(edit["zh"]).replace("\r", "").replace("\n", " ").strip()
            reason = str(edit.get("reason") or "润色/修正").strip()
            if not new_zh or new_zh == orig_zh:
                continue

            # Preserve explicit Markdown heading marker if original had it
            m_hd = re.match(r"^(#{1,3}\s+)", orig_zh)
            if m_hd and not re.match(r"^#{1,3}\s+", new_zh):
                new_zh = m_hd.group(1) + new_zh

            lineno = int(item["lineno"])
            if 1 <= lineno <= len(lines):
                lines[lineno - 1] = f"{item['indent']}{new_zh}"
                edits_applied += 1
                audit_entries.append(
                    f"[L{lineno}] ({reason})\n  - 原译: {orig_zh}\n  + 修正: {new_zh}"
                )

    review_output_path.parent.mkdir(parents=True, exist_ok=True)
    review_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_header = [
        f"# AI Reviewer Audit Log",
        f"# Source : {review_txt_path}",
        f"# Output : {review_output_path}",
        f"# Model  : {state.get('model')} (thinking={state.get('thinking_level')})",
        f"# Total paragraphs reviewed: {state.get('total_paras', 0)} | Edits applied: {edits_applied}",
        "",
    ]
    if not audit_entries:
        report_header.append("（未发现需要修改的段落）")
    review_report_path.parent.mkdir(parents=True, exist_ok=True)
    review_report_path.write_text(
        "\n\n".join(report_header + audit_entries) + "\n",
        encoding="utf-8",
    )

    return {
        "edits_applied": edits_applied,
        "total_paras": state.get("total_paras", 0),
        "review_output_path": str(review_output_path),
        "review_report_path": str(review_report_path),
        "failed_chunks": failed_chunks,
        "prompt_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "thought_tokens": total_thought_tok,
    }


def _format_bilingual_ctx_lines(pairs: list[tuple[str, str]]) -> list[str]:
    lines: list[str] = []
    for jp, zh in pairs:
        jp_s = jp.strip()
        zh_s = zh.strip()
        if not jp_s:
            continue
        if zh_s:
            lines.append(f"JP: {jp_s}\nZH: {zh_s}")
        else:
            lines.append(jp_s)
    return lines


def _translate_local_chunk_with_fallback(
    client: LocalLLMClient,
    system_prompt: str,
    glossary_in_system: bool,
    glossary: list[tuple[str, str, str]],
    ctx_lines: list[str],
    chunk_texts: list[str],
    ctx_header: str,
    chunk_items: list[dict] | None = None,
    compact_glossary: bool = True,
) -> tuple[dict[int, str], tuple[int, int, int], list[str]]:
    """Translate one chunk with targeted mini-retry for missing IDs and recursive bisect fallback."""
    matched_terms: list[tuple[str, str, str]] = []
    if not glossary_in_system and glossary:
        matched_terms = _filter_glossary_for_chunk(
            glossary,
            chunk_texts=chunk_texts,
            chunk_items=chunk_items,
            ctx_lines=ctx_lines,
            compact_glossary=compact_glossary,
            limit=300,
        )

    items_payload = [
        _format_item_for_prompt(i, chunk_items[i] if chunk_items and i < len(chunk_items) else None, txt)
        for i, txt in enumerate(chunk_texts)
    ]
    items_block = (
        "【待翻译正文 Items（请逐条翻译并按 id 原样返回）】\n"
        + json.dumps(items_payload, ensure_ascii=False)
    )
    user_prompt, eff_max_tokens, _ = _fit_local_prompt_budget(
        system_prompt=system_prompt,
        matched_terms=matched_terms,
        ctx_lines=ctx_lines,
        items_block=items_block,
        context_length=client.context_length,
        max_tokens=client.max_tokens,
        ctx_header=ctx_header,
        thinking_on=client.thinking_enabled,
    )

    tot_in = 0
    tot_out = 0
    tot_reason = 0
    call_err: Exception | None = None
    id_to_zh: dict[int, str] = {}

    try:
        parsed, (pi, po, pr) = client.call_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=LOCAL_TRANSLATE_SCHEMA,
            schema_name="novel_translations",
            max_tokens=eff_max_tokens,
        )
        tot_in += pi
        tot_out += po
        tot_reason += pr
        id_to_zh = _extract_translations_map(parsed)
    except Exception as exc:
        call_err = exc

    if call_err is None:
        missing = [
            i for i, txt in enumerate(chunk_texts)
            if txt.strip() and (i not in id_to_zh or not str(id_to_zh[i]).strip())
        ]
        # Empty/whitespace source lines can pass through untouched
        for i, txt in enumerate(chunk_texts):
            if not txt.strip() and i not in id_to_zh:
                id_to_zh[i] = txt

        if not missing:
            return id_to_zh, (tot_in, tot_out, tot_reason), []

        if len(missing) <= max(1, len(chunk_texts) // 2):
            mini_payload = [
                _format_item_for_prompt(
                    i,
                    chunk_items[i] if chunk_items and i < len(chunk_items) else None,
                    chunk_texts[i],
                )
                for i in missing
            ]
            mini_block = (
                "【待补全漏翻条目 Items（请仅翻译这些缺失 id 并按原 id 返回）】\n"
                + json.dumps(mini_payload, ensure_ascii=False)
            )
            mini_prompt, mini_max_tok, _ = _fit_local_prompt_budget(
                system_prompt=system_prompt,
                matched_terms=matched_terms,
                ctx_lines=ctx_lines,
                items_block=mini_block,
                context_length=client.context_length,
                max_tokens=client.max_tokens,
                ctx_header=ctx_header,
                thinking_on=client.thinking_enabled,
            )
            try:
                parsed2, (pi2, po2, pr2) = client.call_json(
                    system_prompt=system_prompt,
                    user_prompt=mini_prompt,
                    json_schema=LOCAL_TRANSLATE_SCHEMA,
                    schema_name="novel_translations",
                    max_tokens=mini_max_tok,
                )
                tot_in += pi2
                tot_out += po2
                tot_reason += pr2
                mini_map = _extract_translations_map(parsed2)
                for idx_m in missing:
                    if idx_m in mini_map and str(mini_map[idx_m]).strip():
                        id_to_zh[idx_m] = mini_map[idx_m]
            except Exception as exc2:
                still_missing = [i for i in missing if i not in id_to_zh or not str(id_to_zh[i]).strip()]
                return id_to_zh, (tot_in, tot_out, tot_reason), [
                    f"mini-retry failed for ids {still_missing}: {exc2}"
                ]

            still_missing = [i for i in missing if i not in id_to_zh or not str(id_to_zh[i]).strip()]
            if not still_missing:
                return id_to_zh, (tot_in, tot_out, tot_reason), []
            return id_to_zh, (tot_in, tot_out, tot_reason), [
                f"missing ids after mini-retry: {still_missing}"
            ]

    # Bisect fallback when the whole chunk failed or >50% of IDs were lost
    if len(chunk_texts) > 1:
        mid = len(chunk_texts) // 2
        left_texts = chunk_texts[:mid]
        right_texts = chunk_texts[mid:]
        left_items = chunk_items[:mid] if chunk_items is not None else None
        right_items = chunk_items[mid:] if chunk_items is not None else None

        left_map, (li, lo, lr), left_fails = _translate_local_chunk_with_fallback(
            client=client,
            system_prompt=system_prompt,
            glossary_in_system=glossary_in_system,
            glossary=glossary,
            ctx_lines=ctx_lines,
            chunk_texts=left_texts,
            ctx_header=ctx_header,
            chunk_items=left_items,
            compact_glossary=compact_glossary,
        )
        right_ctx_lines = list(ctx_lines) + _format_bilingual_ctx_lines(
            [
                (
                    _format_context_text(left_items[i] if left_items and i < len(left_items) else None, left_texts[i]),
                    left_map.get(i, ""),
                )
                for i in range(len(left_texts))
            ]
        )
        right_map, (ri, ro, rr), right_fails = _translate_local_chunk_with_fallback(
            client=client,
            system_prompt=system_prompt,
            glossary_in_system=glossary_in_system,
            glossary=glossary,
            ctx_lines=right_ctx_lines,
            chunk_texts=right_texts,
            ctx_header=ctx_header,
            chunk_items=right_items,
            compact_glossary=compact_glossary,
        )
        merged: dict[int, str] = {}
        merged.update(left_map)
        for k, v in right_map.items():
            merged[mid + k] = v
        return (
            merged,
            (tot_in + li + ri, tot_out + lo + ro, tot_reason + lr + rr),
            left_fails + right_fails,
        )

    reason = str(call_err) if call_err is not None else "missing translation for single-item chunk"
    return id_to_zh, (tot_in, tot_out, tot_reason), [reason]


def run_local_translate(
    gt_input_dir: Path,
    gt_output_dir: Path,
    state_file: Path,
    glossary: list[tuple[str, str, str]],
    client: LocalLLMClient,
    chunk_size: int = 20,
    context_num: int = 5,
    limit_files: int = 0,
    force: bool = False,
    workers: int = 1,
    dry_run: bool = False,
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
    translate_names: bool = True,
    content_mode: str = DEFAULT_CONTENT_MODE,
    skip_punct_lines: bool = True,
    pack_small_files: bool = True,
    compact_glossary: bool = True,
) -> dict:
    """Translate gt_input/*.json synchronously/concurrently using a local OpenAI-compatible LLM."""
    if not gt_input_dir.is_dir():
        raise FileNotFoundError(f"gt_input directory not found: {gt_input_dir}")

    norm_src = normalize_source_lang(source_lang)
    norm_lang = normalize_target_lang(target_lang)
    req_mode = normalize_content_mode(content_mode)
    name_map = _build_name_glossary_map(glossary) if translate_names else {}
    json_files = sorted(
        [p for p in gt_input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"],
        key=lambda p: natural_key(p.name),
    )
    if limit_files > 0:
        json_files = json_files[:limit_files]

    step = max(1, int(chunk_size or 20))
    ctx_n = max(0, int(context_num))
    is_parallel = int(workers or 1) > 1
    ctx_header = (
        "【前文参考 Context（仅供理解语境，勿输出）】"
        if is_parallel
        else "【前文双语参考 Context（仅供理解人称、语气与剧情，勿翻译或输出）】"
    )

    # Pre-scan input files to detect content mode, seed initial context from skipped files, and plan chunks
    skipped_files = 0
    pending_files: list[dict] = []
    seed_pairs: list[tuple[str, str]] = []
    seed_jp: list[str] = []
    has_any_speaker_name = False
    has_any_manga_meta = False

    for jf in json_files:
        in_items = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(in_items, list):
            continue
        texts = [extract_item_text(item) for item in in_items]
        ctx_texts = [_format_context_text(item, txt) for item, txt in zip(in_items, texts)]
        out_file = gt_output_dir / jf.name
        if should_skip_output(in_items, out_file, force):
            skipped_files += 1
            if ctx_n > 0 and texts:
                if is_parallel:
                    non_pt = [c for c, t in zip(ctx_texts, texts) if not (skip_punct_lines and is_passthrough_line(t))]
                    if non_pt:
                        seed_jp = (seed_jp + non_pt)[-ctx_n:]
                else:
                    out_items = json.loads(out_file.read_text(encoding="utf-8"))
                    pairs = [
                        (ctx_texts[i], extract_item_text(out_items[i]))
                        for i in range(len(texts))
                        if not (skip_punct_lines and is_passthrough_line(texts[i]))
                    ]
                    if pairs:
                        seed_pairs = (seed_pairs + pairs)[-ctx_n:]
            continue

        if any(isinstance(it, dict) and it.get("manga_meta") for it in in_items):
            has_any_manga_meta = True
        if any(_extract_item_names(it) for it in in_items):
            has_any_speaker_name = True
        pending_files.append({
            "fname": jf.name,
            "items": in_items,
            "texts": texts,
            "ctx_texts": ctx_texts,
        })

    eff_content_mode = (
        ("manga" if has_any_manga_meta else ("galgame" if has_any_speaker_name else "novel"))
        if req_mode == "auto"
        else req_mode
    )
    system_prompt, glossary_in_system = _build_local_system_with_glossary(
        get_translation_system_instruction(norm_lang, norm_src, content_mode=eff_content_mode),
        glossary,
        client.context_length,
        compact_glossary=compact_glossary,
    )

    planned_chunks, passthrough_map, passthrough_count = _plan_translation_chunks(
        pending_files,
        chunk_size=step,
        skip_punct_lines=skip_punct_lines,
        pack_small_files=pack_small_files,
    )

    if dry_run:
        pending_paras = sum(len(pf["texts"]) for pf in pending_files)
        active_paras = sum(len(pc["entries"]) for pc in planned_chunks)
        total_chunks = len(planned_chunks)
        max_est_prompt_tok = 0
        total_est_in_tok = 0
        total_est_out_tok = 0
        rolling_pairs = list(seed_pairs)
        rolling_jp = list(seed_jp)

        for pchunk in planned_chunks:
            entries = pchunk["entries"]
            chunk_texts = [e["text"] for e in entries]
            chunk_items = [e["item"] for e in entries]
            chunk_ctx_texts = [e["ctx_text"] for e in entries]
            ctx_lines = (
                [c.strip() for c in rolling_jp[-ctx_n:] if c.strip()]
                if is_parallel
                else _format_bilingual_ctx_lines(rolling_pairs[-ctx_n:])
            ) if ctx_n > 0 else []
            matched_terms = []
            if not glossary_in_system and glossary:
                matched_terms = _filter_glossary_for_chunk(
                    glossary,
                    chunk_texts=chunk_texts,
                    chunk_items=chunk_items,
                    ctx_lines=ctx_lines,
                    compact_glossary=compact_glossary,
                    limit=300,
                )
            items_block = (
                "【待翻译正文 Items（请逐条翻译并按 id 原样返回）】\n"
                + json.dumps(
                    [_format_item_for_prompt(i, chunk_items[i], txt) for i, txt in enumerate(chunk_texts)],
                    ensure_ascii=False,
                )
            )
            _, _, est_prompt_tok = _fit_local_prompt_budget(
                system_prompt=system_prompt,
                matched_terms=matched_terms,
                ctx_lines=ctx_lines,
                items_block=items_block,
                context_length=client.context_length,
                max_tokens=client.max_tokens,
                ctx_header=ctx_header,
                thinking_on=client.thinking_enabled,
            )
            max_est_prompt_tok = max(max_est_prompt_tok, est_prompt_tok)
            total_est_in_tok += est_prompt_tok
            total_est_out_tok += int(sum(_estimate_tokens(t) for t in chunk_texts) * 0.9)
            if ctx_n > 0:
                if is_parallel:
                    rolling_jp = (rolling_jp + chunk_ctx_texts)[-ctx_n:]
                else:
                    rolling_pairs = (rolling_pairs + [(c, "") for c in chunk_ctx_texts])[-ctx_n:]

        glossary_mode = (
            f"full-system KV-cache ({len(glossary)} entries)"
            if glossary_in_system
            else f"per-chunk matched ({len(glossary)} total)"
        )
        print(
            f"[LOCAL DRY-RUN] Requests: {total_chunks} chunks ({len(pending_files)} files, "
            f"{active_paras}/{pending_paras} active paras, passthrough={passthrough_count}, skipped {skipped_files} files)",
            flush=True,
        )
        print(
            f"[LOCAL DRY-RUN] Endpoint: {client.api_base} | Model: {client.model} | Mode: {eff_content_mode} | "
            f"Lang: {norm_src} -> {norm_lang} | Context: {client.context_length:,} | Thinking: {client.thinking} | Workers: {workers}",
            flush=True,
        )
        print(
            f"[LOCAL DRY-RUN] Glossary mode: {glossary_mode} | "
            f"Max est. prompt: ~{max_est_prompt_tok:,} / {client.context_length:,} tokens",
            flush=True,
        )
        if max_est_prompt_tok > int(client.context_length * 0.85):
            print(
                f"[WARN] Max estimated prompt ({max_est_prompt_tok:,} tokens) exceeds 85% of context_length ({client.context_length:,}); "
                "consider lowering --chunk-size or --context-num.",
                flush=True,
            )
        print(
            f"[LOCAL DRY-RUN] Est. tokens: ~{total_est_in_tok:,} in / ~{total_est_out_tok:,} out | "
            "Est. cost: $0.00 (local LLM)",
            flush=True,
        )
        print("[DONE] Local dry-run complete. No API call was made.", flush=True)
        return {
            "total_chunks": total_chunks,
            "pending_files": len(pending_files),
            "skipped_files": skipped_files,
            "pending_paras": pending_paras,
            "active_paras": active_paras,
            "passthrough_paras": passthrough_count,
            "max_est_prompt_tokens": max_est_prompt_tok,
        }

    # Load resumable checkpoint if compatible
    completed_chunks: dict[str, dict[str, str]] = {}
    completed_files: list[str] = []
    if not force and state_file.is_file():
        try:
            prev_state = json.loads(state_file.read_text(encoding="utf-8"))
            if (
                isinstance(prev_state, dict)
                and prev_state.get("provider") == "local"
                and prev_state.get("gt_input_dir") == str(gt_input_dir)
                and prev_state.get("gt_output_dir") == str(gt_output_dir)
            ):
                raw_cc = prev_state.get("completed_chunks")
                if isinstance(raw_cc, dict):
                    completed_chunks = {
                        str(k): {str(ik): str(iv) for ik, iv in v.items()}
                        for k, v in raw_cc.items()
                        if isinstance(v, dict)
                    }
                raw_cf = prev_state.get("completed_files")
                if isinstance(raw_cf, list):
                    completed_files = [str(x) for x in raw_cf]
        except Exception:
            completed_chunks = {}

    def _save_state() -> None:
        _atomic_write_json(
            state_file,
            {
                "provider": "local",
                "model": client.model,
                "source_lang": norm_src,
                "target_lang": norm_lang,
                "content_mode": eff_content_mode,
                "api_base": client.api_base,
                "context_length": client.context_length,
                "gt_input_dir": str(gt_input_dir),
                "gt_output_dir": str(gt_output_dir),
                "completed_chunks": completed_chunks,
                "completed_files": completed_files,
                "updated_at": time.time(),
            },
        )

    gt_output_dir.mkdir(parents=True, exist_ok=True)
    stop_requested = False
    prev_sigint = None
    sigbreak = getattr(signal, "SIGBREAK", None)
    prev_sigbreak = None
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _on_sigint(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[LOCAL] Stop requested; saving checkpoint and stopping after active chunk(s)...", flush=True)

    if in_main_thread:
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _on_sigint)
        if sigbreak is not None:
            prev_sigbreak = signal.getsignal(sigbreak)
            signal.signal(sigbreak, _on_sigint)

    t_start = time.time()
    written_files = 0
    translated_paras = 0
    fallback_paras = 0
    total_in_tok = 0
    total_out_tok = 0
    total_reason_tok = 0
    failed_chunks: list[str] = []

    try:
        glossary_mode = (
            f"full-system KV-cache ({len(glossary)} entries)"
            if glossary_in_system
            else f"per-chunk matched ({len(glossary)} total)"
        )
        print(
            f"[LOCAL] Endpoint: {client.api_base} | Model: {client.model} | Mode: {eff_content_mode} | "
            f"Lang: {norm_src} -> {norm_lang} | Context: {client.context_length:,} | Thinking: {client.thinking} | "
            f"Workers: {workers} | Glossary: {glossary_mode} | Passthrough: {passthrough_count}",
            flush=True,
        )
        if completed_chunks:
            print(f"[LOCAL] Resuming from checkpoint ({len(completed_chunks)} cached chunk(s)).", flush=True)

        if not pending_files:
            print(
                f"[DONE] Nothing to translate (skipped {skipped_files} already-translated files).",
                flush=True,
            )
            return {
                "written_files": 0,
                "skipped_files": skipped_files,
                "translated_paras": 0,
                "passthrough_paras": 0,
                "fallback_paras": 0,
                "failed_chunks": [],
                "prompt_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
            }

        # Shared per-file assembly state across both sequential and concurrent paths
        file_state: dict[str, dict] = {}
        chunk_keys_by_file: dict[str, set[str]] = {pf["fname"]: set() for pf in pending_files}
        for pchunk in planned_chunks:
            for fn in pchunk["files"]:
                chunk_keys_by_file[fn].add(pchunk["key"])

        for pf in pending_files:
            fn = pf["fname"]
            pt_set = passthrough_map.get(fn, set())
            file_state[fn] = {
                "orig_items": pf["items"],
                "translations": list(pf["texts"]),
                "flags": [i in pt_set for i in range(len(pf["texts"]))],
                "needed_chunks": set(chunk_keys_by_file[fn]),
                "done_chunks": set(),
                "failed": False,
                "written": False,
            }

        def _try_flush_file(fname: str) -> None:
            nonlocal written_files, translated_paras, fallback_paras
            fs = file_state[fname]
            if fs["written"]:
                return
            if fs["done_chunks"] != fs["needed_chunks"]:
                return
            if fs["failed"]:
                _save_state()
                print(
                    f"[WARN] Skipped writing {fname} to gt_output because at least one chunk failed completely; "
                    "succeeded chunks are checkpointed for retry.",
                    file=sys.stderr,
                    flush=True,
                )
                return
            out_arr = [
                _build_output_item(fs["orig_items"][i], txt, name_map=name_map, translate_names=translate_names)
                for i, txt in enumerate(fs["translations"])
            ]
            _atomic_write_json(gt_output_dir / fname, out_arr)
            fs["written"] = True
            written_files += 1
            t_cnt = sum(1 for f in fs["flags"] if f)
            translated_paras += t_cnt
            fallback_paras += len(out_arr) - t_cnt
            # Evict chunk keys only when every file touched by that chunk has been written
            for ck in list(fs["needed_chunks"]):
                if all(file_state[other_fn]["written"] for other_fn in chunk_files_map.get(ck, [fname])):
                    completed_chunks.pop(ck, None)
            if fname not in completed_files:
                completed_files.append(fname)
            _save_state()

        chunk_files_map: dict[str, list[str]] = {pc["key"]: pc["files"] for pc in planned_chunks}

        # Flush any 100%-passthrough files immediately
        for pf in pending_files:
            _try_flush_file(pf["fname"])

        if not is_parallel:
            rolling_pairs = list(seed_pairs)
            total_pending_chunks = len(planned_chunks)
            done_chunks = 0
            executed_chunks = 0
            exec_elapsed = 0.0

            for pchunk in planned_chunks:
                if stop_requested:
                    break
                key = pchunk["key"]
                entries = pchunk["entries"]
                chunk_texts = [e["text"] for e in entries]
                chunk_items = [e["item"] for e in entries]

                if key in completed_chunks:
                    id_to_zh = {int(k): str(v) for k, v in completed_chunks[key].items()}
                    for rel_i, ent in enumerate(entries):
                        fn = ent["filename"]
                        abs_i = ent["index"]
                        src_txt = ent["text"]
                        zh_val = id_to_zh.get(rel_i)
                        if zh_val is not None and (zh_val.strip() or not src_txt.strip()):
                            file_state[fn]["translations"][abs_i] = zh_val
                            file_state[fn]["flags"][abs_i] = True
                        if ctx_n > 0:
                            rolling_pairs.append((ent["ctx_text"], zh_val if zh_val is not None else src_txt))
                    if ctx_n > 0:
                        rolling_pairs = rolling_pairs[-ctx_n:]
                    for fn in pchunk["files"]:
                        file_state[fn]["done_chunks"].add(key)
                        _try_flush_file(fn)
                    done_chunks += 1
                    continue

                ctx_lines = _format_bilingual_ctx_lines(rolling_pairs[-ctx_n:]) if ctx_n > 0 else []
                print(
                    f"[LOCAL {done_chunks + 1}/{total_pending_chunks}] Sending {key} "
                    f"({len(chunk_texts)} paras)...",
                    flush=True,
                )
                c_t0 = time.time()
                id_to_zh, (pi, po, pr), chunk_fails = _translate_local_chunk_with_fallback(
                    client=client,
                    system_prompt=system_prompt,
                    glossary_in_system=glossary_in_system,
                    glossary=glossary,
                    ctx_lines=ctx_lines,
                    chunk_texts=chunk_texts,
                    ctx_header=ctx_header,
                    chunk_items=chunk_items,
                    compact_glossary=compact_glossary,
                )
                c_dt = max(0.01, time.time() - c_t0)
                total_in_tok += pi
                total_out_tok += po
                total_reason_tok += pr
                exec_elapsed += c_dt
                executed_chunks += 1
                done_chunks += 1

                if chunk_fails:
                    failed_chunks.extend(f"{key} ({cf})" for cf in chunk_fails)

                has_non_empty_src = any(t.strip() for t in chunk_texts)
                ok_cnt = 0
                for rel_i, ent in enumerate(entries):
                    fn = ent["filename"]
                    abs_i = ent["index"]
                    src_txt = ent["text"]
                    zh_val = id_to_zh.get(rel_i)
                    if zh_val is not None and (zh_val.strip() or not src_txt.strip()):
                        file_state[fn]["translations"][abs_i] = zh_val
                        file_state[fn]["flags"][abs_i] = True
                        ok_cnt += 1
                    if ctx_n > 0:
                        rolling_pairs.append((ent["ctx_text"], zh_val if zh_val is not None else src_txt))
                if ctx_n > 0:
                    rolling_pairs = rolling_pairs[-ctx_n:]

                if has_non_empty_src and ok_cnt == 0:
                    for fn in pchunk["files"]:
                        file_state[fn]["failed"] = True
                        file_state[fn]["done_chunks"].add(key)
                        _try_flush_file(fn)
                else:
                    completed_chunks[key] = {str(k): v for k, v in id_to_zh.items()}
                    _save_state()
                    for fn in pchunk["files"]:
                        file_state[fn]["done_chunks"].add(key)
                        _try_flush_file(fn)

                tps = po / c_dt if po > 0 else 0.0
                avg_dt = exec_elapsed / max(1, executed_chunks)
                eta_s = int(avg_dt * max(0, total_pending_chunks - done_chunks))
                print(
                    f"[LOCAL {done_chunks}/{total_pending_chunks}] {key} "
                    f"({ok_cnt}/{len(chunk_texts)} paras) | {c_dt:.1f}s | tok: {pi}/{po} ({tps:.1f} tok/s) | ETA {eta_s}s",
                    flush=True,
                )
        else:
            # Concurrent path: pre-build pending tasks using rolling context
            rolling_jp = list(seed_jp)
            tasks: list[dict] = []

            for pchunk in planned_chunks:
                key = pchunk["key"]
                entries = pchunk["entries"]
                chunk_texts = [e["text"] for e in entries]
                chunk_items = [e["item"] for e in entries]
                chunk_ctx_texts = [e["ctx_text"] for e in entries]
                ctx_lines = [c.strip() for c in rolling_jp[-ctx_n:] if c.strip()] if ctx_n > 0 else []

                if key in completed_chunks:
                    id_to_zh = {int(k): str(v) for k, v in completed_chunks[key].items()}
                    for rel_i, ent in enumerate(entries):
                        fn = ent["filename"]
                        abs_i = ent["index"]
                        src_txt = ent["text"]
                        zh_val = id_to_zh.get(rel_i)
                        if zh_val is not None and (zh_val.strip() or not src_txt.strip()):
                            file_state[fn]["translations"][abs_i] = zh_val
                            file_state[fn]["flags"][abs_i] = True
                    for fn in pchunk["files"]:
                        file_state[fn]["done_chunks"].add(key)
                        _try_flush_file(fn)
                else:
                    tasks.append({
                        "key": key,
                        "entries": entries,
                        "files": pchunk["files"],
                        "chunk_texts": chunk_texts,
                        "chunk_items": chunk_items,
                        "ctx_lines": ctx_lines,
                    })
                if ctx_n > 0:
                    rolling_jp = (rolling_jp + chunk_ctx_texts)[-ctx_n:]

            state_lock = threading.Lock()
            total_tasks = len(tasks)
            if total_tasks > 0:
                def _run_one(task: dict):
                    print(
                        f"[LOCAL] Sending {task['key']} ({len(task['chunk_texts'])} paras)...",
                        flush=True,
                    )
                    t0 = time.time()
                    id_to_zh, toks, cfails = _translate_local_chunk_with_fallback(
                        client=client,
                        system_prompt=system_prompt,
                        glossary_in_system=glossary_in_system,
                        glossary=glossary,
                        ctx_lines=task["ctx_lines"],
                        chunk_texts=task["chunk_texts"],
                        ctx_header=ctx_header,
                        chunk_items=task.get("chunk_items"),
                        compact_glossary=compact_glossary,
                    )
                    return task, id_to_zh, toks, cfails, max(0.01, time.time() - t0)

                done_cnt = 0
                with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                    fut_map = {pool.submit(_run_one, tsk): tsk for tsk in tasks}
                    for fut in as_completed(fut_map):
                        if stop_requested:
                            for pending_fut in fut_map:
                                pending_fut.cancel()
                            break
                        task, id_to_zh, (pi, po, pr), cfails, c_dt = fut.result()
                        with state_lock:
                            done_cnt += 1
                            total_in_tok += pi
                            total_out_tok += po
                            total_reason_tok += pr
                            if cfails:
                                failed_chunks.extend(f"{task['key']} ({cf})" for cf in cfails)
                            has_non_empty_src = any(t.strip() for t in task["chunk_texts"])
                            ok_cnt = 0
                            for rel_i, ent in enumerate(task["entries"]):
                                fn = ent["filename"]
                                abs_i = ent["index"]
                                src_txt = ent["text"]
                                zh_val = id_to_zh.get(rel_i)
                                if zh_val is not None and (zh_val.strip() or not src_txt.strip()):
                                    file_state[fn]["translations"][abs_i] = zh_val
                                    file_state[fn]["flags"][abs_i] = True
                                    ok_cnt += 1
                            if has_non_empty_src and ok_cnt == 0:
                                for fn in task["files"]:
                                    file_state[fn]["failed"] = True
                                    file_state[fn]["done_chunks"].add(task["key"])
                                    _try_flush_file(fn)
                            else:
                                completed_chunks[task["key"]] = {str(k): v for k, v in id_to_zh.items()}
                                _save_state()
                                for fn in task["files"]:
                                    file_state[fn]["done_chunks"].add(task["key"])
                                    _try_flush_file(fn)
                            tps = po / c_dt if po > 0 else 0.0
                            print(
                                f"[LOCAL {done_cnt}/{total_tasks}] {task['key']} "
                                f"| {c_dt:.1f}s | tok: {pi}/{po} ({tps:.1f} tok/s)",
                                flush=True,
                            )
    finally:
        if in_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if in_main_thread and sigbreak is not None and prev_sigbreak is not None:
            signal.signal(sigbreak, prev_sigbreak)

    elapsed = max(0.01, time.time() - t_start)
    avg_tps = total_out_tok / elapsed if total_out_tok > 0 else 0.0
    if stop_requested:
        print(
            f"[STOPPED] Checkpoint saved to {state_file} ({len(completed_chunks)} pending chunk(s) cached). "
            f"Written {written_files} complete file(s).",
            flush=True,
        )
    else:
        print(
            f"[DONE] Wrote {written_files} files to {gt_output_dir} (skipped={skipped_files}) | "
            f"translated={translated_paras}, passthrough={passthrough_count}, fallback={fallback_paras}",
            flush=True,
        )
    if total_in_tok or total_out_tok:
        print(
            f"[USAGE] prompt={total_in_tok:,}, output={total_out_tok:,}, reasoning={total_reason_tok:,} | "
            f"elapsed={elapsed:.1f}s ({avg_tps:.1f} tok/s)",
            flush=True,
        )
    if failed_chunks:
        print(f"[WARN] {len(failed_chunks)} chunk(s) had fallback/errors:", file=sys.stderr)
        for fc in failed_chunks[:20]:
            print(f"  - {fc}", file=sys.stderr)

    return {
        "written_files": written_files,
        "skipped_files": skipped_files,
        "translated_paras": translated_paras,
        "passthrough_paras": passthrough_count,
        "fallback_paras": fallback_paras,
        "failed_chunks": failed_chunks,
        "prompt_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "thought_tokens": total_reason_tok,
        "stopped": stop_requested,
    }


def run_local_review(
    review_txt_path: Path,
    review_output_path: Path,
    review_report_path: Path,
    state_file: Path,
    glossary: list[tuple[str, str, str]],
    client: LocalLLMClient,
    chunk_size: int = 40,
    context_num: int = 5,
    workers: int = 1,
    dry_run: bool = False,
    target_lang: str = DEFAULT_TARGET_LANG,
    source_lang: str = DEFAULT_SOURCE_LANG,
) -> dict:
    """AI-review translated TXT synchronously/concurrently via a local OpenAI-compatible LLM."""
    if not review_txt_path.is_file():
        raise FileNotFoundError(f"Review TXT not found: {review_txt_path}")

    norm_src = normalize_source_lang(source_lang)
    norm_lang = normalize_target_lang(target_lang)

    jp_map = _load_bilingual_jp_map(review_txt_path)
    raw_lines = review_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    illust_re = re.compile(r"^【插画[：:].+?】$")

    items_to_review: list[dict] = []
    for lineno, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped or illust_re.match(stripped):
            continue
        indent_len = len(raw_line) - len(raw_line.lstrip("\u3000 \t"))
        indent = raw_line[:indent_len]
        matched_jp = jp_map.get(stripped, "")
        items_to_review.append({
            "lineno": lineno,
            "indent": indent,
            "orig_zh": stripped,
            "jp": matched_jp,
        })

    if not items_to_review:
        print("[DONE] No paragraphs found to review.", flush=True)
        return {"edits_applied": 0, "total_paras": 0, "failed_chunks": []}

    system_prompt, glossary_in_system = _build_local_system_with_glossary(
        get_review_system_instruction(norm_lang, norm_src), glossary, client.context_length
    )
    step = max(1, int(chunk_size or 40))
    ctx_n = max(0, int(context_num))
    ctx_header = "【前文译文参考 Context（仅供理解语境，勿修改）】"
    bilingual_matched = sum(1 for it in items_to_review if it["jp"])

    chunk_specs: list[dict] = []
    rolling_ctx: list[str] = []
    max_est_prompt_tok = 0
    total_est_in_tok = 0

    for chunk_idx, start in enumerate(range(0, len(items_to_review), step)):
        chunk_items = items_to_review[start : start + step]
        ctx_slice = rolling_ctx[-ctx_n:] if ctx_n > 0 else []
        matched_terms = []
        if not glossary_in_system and glossary:
            haystack = "\n".join(
                ctx_slice + [it["orig_zh"] for it in chunk_items] + [it["jp"] for it in chunk_items if it["jp"]]
            )
            matched_terms = [(jp, zh, note) for jp, zh, note in glossary if jp in haystack or zh in haystack][:300]

        payload_items = []
        for rel_id, it in enumerate(chunk_items):
            obj: dict = {"id": rel_id, "zh": it["orig_zh"]}
            if it["jp"]:
                obj["jp"] = it["jp"]
            payload_items.append(obj)

        items_block = (
            "【待审校段落 Items（仅返回需要修正的 id 与修正后 zh）】\n"
            + json.dumps(payload_items, ensure_ascii=False)
        )
        user_prompt, eff_max_tokens, est_prompt_tok = _fit_local_prompt_budget(
            system_prompt=system_prompt,
            matched_terms=matched_terms,
            ctx_lines=ctx_slice,
            items_block=items_block,
            context_length=client.context_length,
            max_tokens=client.max_tokens,
            ctx_header=ctx_header,
            thinking_on=client.thinking_enabled,
        )
        max_est_prompt_tok = max(max_est_prompt_tok, est_prompt_tok)
        total_est_in_tok += est_prompt_tok
        chunk_specs.append({
            "key": f"review::{chunk_idx}",
            "chunk_idx": chunk_idx,
            "items": chunk_items,
            "user_prompt": user_prompt,
            "max_tokens": eff_max_tokens,
            "est_prompt_tok": est_prompt_tok,
        })
        if ctx_n > 0:
            rolling_ctx = (rolling_ctx + [it["orig_zh"] for it in chunk_items])[-ctx_n:]

    if dry_run:
        est_sparse_out = int(len(items_to_review) * 8)
        print(
            f"[LOCAL REVIEW DRY-RUN] Prepared {len(chunk_specs)} requests "
            f"({len(items_to_review)} paragraphs, bilingual JP matched: {bilingual_matched})",
            flush=True,
        )
        print(
            f"[LOCAL REVIEW DRY-RUN] Output -> {review_output_path} | Audit -> {review_report_path}",
            flush=True,
        )
        print(
            f"[LOCAL REVIEW DRY-RUN] Endpoint: {client.api_base} | Model: {client.model} | "
            f"Context: {client.context_length:,} | Max est. prompt: ~{max_est_prompt_tok:,}",
            flush=True,
        )
        print(
            f"[LOCAL REVIEW DRY-RUN] Est. tokens: ~{total_est_in_tok:,} in / ~{est_sparse_out:,} sparse out | "
            "Est. cost: $0.00 (local LLM)",
            flush=True,
        )
        print("[DONE] Local review dry-run complete. No API call was made.", flush=True)
        return {
            "total_requests": len(chunk_specs),
            "total_paras": len(items_to_review),
            "bilingual_matched": bilingual_matched,
            "max_est_prompt_tokens": max_est_prompt_tok,
        }

    completed_chunks: dict[str, list[dict]] = {}
    if state_file.is_file():
        try:
            prev = json.loads(state_file.read_text(encoding="utf-8"))
            if (
                isinstance(prev, dict)
                and prev.get("kind") == "local_review"
                and prev.get("review_txt_path") == str(review_txt_path)
            ):
                raw_cc = prev.get("completed_chunks")
                if isinstance(raw_cc, dict):
                    completed_chunks = {
                        str(k): list(v) for k, v in raw_cc.items() if isinstance(v, list)
                    }
        except Exception:
            completed_chunks = {}

    def _save_review_state() -> None:
        _atomic_write_json(
            state_file,
            {
                "kind": "local_review",
                "provider": "local",
                "model": client.model,
                "source_lang": norm_src,
                "target_lang": norm_lang,
                "api_base": client.api_base,
                "review_txt_path": str(review_txt_path),
                "review_output_path": str(review_output_path),
                "review_report_path": str(review_report_path),
                "completed_chunks": completed_chunks,
                "updated_at": time.time(),
            },
        )

    stop_requested = False
    prev_sigint = None
    sigbreak = getattr(signal, "SIGBREAK", None)
    prev_sigbreak = None
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _on_sigint(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[LOCAL REVIEW] Stop requested; saving checkpoint...", flush=True)

    if in_main_thread:
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _on_sigint)
        if sigbreak is not None:
            prev_sigbreak = signal.getsignal(sigbreak)
            signal.signal(sigbreak, _on_sigint)

    total_in_tok = 0
    total_out_tok = 0
    total_reason_tok = 0
    failed_chunks: list[str] = []
    t_start = time.time()

    def _run_review_chunk(spec: dict):
        t0 = time.time()
        parsed, toks = client.call_json(
            system_prompt=system_prompt,
            user_prompt=spec["user_prompt"],
            json_schema=LOCAL_REVIEW_SCHEMA,
            schema_name="review_edits",
            temperature=0.2,
            max_tokens=spec["max_tokens"],
        )
        edits = parsed.get("edits") if isinstance(parsed, dict) else parsed
        if not isinstance(edits, list):
            raise ValueError("Expected 'edits' list in response JSON")
        return spec, edits, toks, max(0.01, time.time() - t0)

    try:
        glossary_mode = (
            f"full-system KV-cache ({len(glossary)} entries)"
            if glossary_in_system
            else f"per-chunk matched ({len(glossary)} total)"
        )
        print(
            f"[LOCAL REVIEW] Endpoint: {client.api_base} | Model: {client.model} | "
            f"Context: {client.context_length:,} | Thinking: {client.thinking} | "
            f"Workers: {workers} | Glossary: {glossary_mode} | "
            f"Requests: {len(chunk_specs)} ({len(items_to_review)} paras, bilingual JP matched: {bilingual_matched})",
            flush=True,
        )
        pending_specs = [s for s in chunk_specs if s["key"] not in completed_chunks]
        if completed_chunks:
            print(
                f"[LOCAL REVIEW] Resuming from checkpoint ({len(completed_chunks)}/{len(chunk_specs)} chunk(s) cached).",
                flush=True,
            )

        if int(workers or 1) <= 1:
            for idx_p, spec in enumerate(pending_specs, start=1):
                if stop_requested:
                    break
                print(
                    f"[LOCAL REVIEW {idx_p}/{len(pending_specs)}] Sending {spec['key']} "
                    f"({len(spec['items'])} paras, ~{spec['est_prompt_tok']:,} est. prompt tok)...",
                    flush=True,
                )
                try:
                    _, edits, (pi, po, pr), c_dt = _run_review_chunk(spec)
                    total_in_tok += pi
                    total_out_tok += po
                    total_reason_tok += pr
                    completed_chunks[spec["key"]] = edits
                    _save_review_state()
                    print(
                        f"[LOCAL REVIEW {idx_p}/{len(pending_specs)}] {spec['key']} "
                        f"({len(edits)} edit(s)) | {c_dt:.1f}s | tok: {pi}/{po}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[WARN] {spec['key']} failed: {exc}", file=sys.stderr, flush=True)
                    failed_chunks.append(f"{spec['key']} ({exc})")
        else:
            state_lock = threading.Lock()
            done_cnt = 0

            def _run_review_chunk_logged(spec: dict):
                print(
                    f"[LOCAL REVIEW] Sending {spec['key']} "
                    f"({len(spec['items'])} paras, ~{spec['est_prompt_tok']:,} est. prompt tok)...",
                    flush=True,
                )
                return _run_review_chunk(spec)

            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                fut_map = {pool.submit(_run_review_chunk_logged, s): s for s in pending_specs}
                for fut in as_completed(fut_map):
                    if stop_requested:
                        for pf in fut_map:
                            pf.cancel()
                        break
                    spec_orig = fut_map[fut]
                    try:
                        spec, edits, (pi, po, pr), c_dt = fut.result()
                        with state_lock:
                            done_cnt += 1
                            total_in_tok += pi
                            total_out_tok += po
                            total_reason_tok += pr
                            completed_chunks[spec["key"]] = edits
                            _save_review_state()
                            print(
                                f"[LOCAL REVIEW {done_cnt}/{len(pending_specs)}] {spec['key']} "
                                f"({len(edits)} edit(s)) | {c_dt:.1f}s | tok: {pi}/{po}",
                                flush=True,
                            )
                    except Exception as exc:
                        with state_lock:
                            print(f"[WARN] {spec_orig['key']} failed: {exc}", file=sys.stderr, flush=True)
                            failed_chunks.append(f"{spec_orig['key']} ({exc})")
    finally:
        if in_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if in_main_thread and sigbreak is not None and prev_sigbreak is not None:
            signal.signal(sigbreak, prev_sigbreak)

    if stop_requested and len(completed_chunks) < len(chunk_specs):
        print(
            f"[STOPPED] Review checkpoint saved ({len(completed_chunks)}/{len(chunk_specs)} chunk(s)) to {state_file}.",
            flush=True,
        )
        return {
            "edits_applied": 0,
            "total_paras": len(items_to_review),
            "stopped": True,
            "failed_chunks": failed_chunks,
        }

    # Apply edits onto TXT lines (matching assemble_review_responses_jsonl)
    lines = list(raw_lines)
    audit_entries: list[str] = []
    edits_applied = 0
    for spec in chunk_specs:
        citems = spec["items"]
        edits = completed_chunks.get(spec["key"]) or []
        for edit in edits:
            if not isinstance(edit, dict) or "id" not in edit or "zh" not in edit:
                continue
            try:
                rel_id = int(edit["id"])
            except (TypeError, ValueError):
                continue
            if rel_id < 0 or rel_id >= len(citems):
                continue
            item = citems[rel_id]
            orig_zh = item["orig_zh"]
            new_zh = str(edit["zh"]).replace("\r", "").replace("\n", " ").strip()
            reason = str(edit.get("reason") or "润色/修正").strip()
            if not new_zh or new_zh == orig_zh:
                continue
            m_hd = re.match(r"^(#{1,3}\s+)", orig_zh)
            if m_hd and not re.match(r"^#{1,3}\s+", new_zh):
                new_zh = m_hd.group(1) + new_zh
            lineno = int(item["lineno"])
            if 1 <= lineno <= len(lines):
                lines[lineno - 1] = f"{item['indent']}{new_zh}"
                edits_applied += 1
                audit_entries.append(
                    f"[L{lineno}] ({reason})\n  - 原译: {orig_zh}\n  + 修正: {new_zh}"
                )

    review_output_path.parent.mkdir(parents=True, exist_ok=True)
    review_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_header = [
        "# AI Reviewer Audit Log",
        f"# Source : {review_txt_path}",
        f"# Output : {review_output_path}",
        f"# Model  : local:{client.model} (ctx={client.context_length}, thinking={client.thinking})",
        f"# Total paragraphs reviewed: {len(items_to_review)} | Edits applied: {edits_applied}",
        "",
    ]
    if not audit_entries:
        report_header.append("（未发现需要修改的段落）")
    review_report_path.parent.mkdir(parents=True, exist_ok=True)
    review_report_path.write_text(
        "\n\n".join(report_header + audit_entries) + "\n",
        encoding="utf-8",
    )

    elapsed = max(0.01, time.time() - t_start)
    print(
        f"[DONE] Review complete: {edits_applied} edits applied across {len(items_to_review)} paragraphs.\n"
        f"[DONE] Reviewed TXT: {review_output_path}\n"
        f"[DONE] Audit Log   : {review_report_path}",
        flush=True,
    )
    if total_in_tok or total_out_tok:
        print(
            f"[USAGE] prompt={total_in_tok:,}, output={total_out_tok:,}, reasoning={total_reason_tok:,} | elapsed={elapsed:.1f}s",
            flush=True,
        )
    if failed_chunks:
        print(f"[WARN] {len(failed_chunks)} review chunk(s) failed:", file=sys.stderr)
        for fc in failed_chunks[:20]:
            print(f"  - {fc}", file=sys.stderr)

    return {
        "edits_applied": edits_applied,
        "total_paras": len(items_to_review),
        "review_output_path": str(review_output_path),
        "review_report_path": str(review_report_path),
        "failed_chunks": failed_chunks,
        "prompt_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "thought_tokens": total_reason_tok,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Translate, extract glossary, or AI-review novel text via Gemini Batch API or local OpenAI-compatible LLM."
    )
    parser.add_argument(
        "--mode",
        choices=[
            "dry-run", "submit", "status", "run", "gendic",
            "review-dry-run", "review-submit", "review-status", "review-run",
        ],
        default="run",
    )
    parser.add_argument("--provider", choices=["gemini", "local"], default="gemini")
    parser.add_argument("--gt-input-dir", default="translation/input")
    parser.add_argument("--gt-output-dir", default="translation/output")
    parser.add_argument("--dict-file", default="")
    parser.add_argument("--jp-txt", default="")
    parser.add_argument(
        "--gendic-json",
        default="",
        help="Single GalTransl .json file or directory of .json files for --mode gendic (overrides --jp-txt)",
    )
    parser.add_argument(
        "--no-translate-names",
        action="store_true",
        help="Preserve GalTransl JSON `name`/`names` fields untranslated instead of applying glossary replacement",
    )
    parser.add_argument(
        "--content-mode",
        choices=["auto", "novel", "galgame", "manga"],
        default=DEFAULT_CONTENT_MODE,
        help="Content mode: auto (detects manga_meta or speaker name fields), novel, galgame, or manga (default: auto)",
    )
    parser.add_argument(
        "--no-skip-punct-lines",
        action="store_true",
        help="Do not bypass pure-punctuation/symbol-only lines (send every line to LLM)",
    )
    parser.add_argument(
        "--no-pack-small-files",
        action="store_true",
        help="Do not pack consecutive small JSON files into shared chunk requests",
    )
    parser.add_argument(
        "--no-compact-glossary",
        action="store_true",
        help="Disable active-text-only & de-bloated glossary filtering (legacy full-context matching)",
    )
    parser.add_argument("--review-txt", default="")
    parser.add_argument("--review-output", default="")
    parser.add_argument("--review-report", default="work/review_audit.log")
    parser.add_argument("--state-file", default="work/batch_state.json")
    parser.add_argument("--model", default="gemini-4-helium")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--context-num", type=int, default=5)
    parser.add_argument("--limit-files", type=int, default=0)
    parser.add_argument("--poll-interval", type=int, default=20)
    parser.add_argument("--gendic-workers", type=int, default=4)
    parser.add_argument("--gendic-chunk-chars", type=int, default=0)
    parser.add_argument("--batch-name", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--local-api-base", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--local-api-key", default="")
    parser.add_argument("--local-context-length", type=int, default=100000)
    parser.add_argument("--local-max-tokens", type=int, default=16384)
    parser.add_argument("--local-thinking", choices=list(LOCAL_THINKING_CHOICES), default="off")
    parser.add_argument("--local-temperature", type=float, default=0.3)
    parser.add_argument("--local-presence-penalty", type=float, default=0.15)
    parser.add_argument("--local-workers", type=int, default=1)
    parser.add_argument("--local-timeout", type=int, default=600)
    parser.add_argument(
        "--source-lang",
        default=DEFAULT_SOURCE_LANG,
        help="Source language code/name or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--target-lang",
        default=DEFAULT_TARGET_LANG,
        help="Target translation language code/name (default: zh-CN)",
    )
    args = parser.parse_args()

    state_file = Path(args.state_file)
    state_dir = state_file.parent
    state_dir.mkdir(parents=True, exist_ok=True)
    is_review_mode = args.mode.startswith("review-")
    jsonl_path = state_dir / ("review_requests.jsonl" if is_review_mode else "batch_requests.jsonl")
    responses_path = state_dir / ("review_responses.jsonl" if is_review_mode else "batch_responses.jsonl")

    if args.provider == "local":
        if args.mode in ("submit", "status", "review-submit", "review-status"):
            print(
                f"[ERROR] Mode '--mode {args.mode}' is only supported for Gemini async Batch API; "
                "use 'run', 'dry-run', 'gendic', 'review-run', or 'review-dry-run' with --provider local.",
                file=sys.stderr,
            )
            sys.exit(1)

        local_model = args.model.strip()
        if not local_model or local_model in ("gemini-4-helium", "gemini-4-hydrogen"):
            local_model = "qwen4-35b-a3b"
        local_key = (args.local_api_key or os.environ.get("LOCAL_LLM_API_KEY") or "").strip()
        local_client = LocalLLMClient(
            api_base=args.local_api_base,
            model=local_model,
            api_key=local_key,
            context_length=args.local_context_length,
            max_tokens=args.local_max_tokens,
            thinking=args.local_thinking,
            temperature=args.local_temperature,
            presence_penalty=args.local_presence_penalty,
            timeout=args.local_timeout,
        )

        if args.mode == "gendic":
            gt_in_dir = Path(args.gt_input_dir)
            dict_path = Path(args.dict_file) if args.dict_file else (gt_in_dir.parent / "项目GPT字典.txt")
            jp_txt_path = Path(args.jp_txt) if args.jp_txt else None
            gendic_json_path = Path(args.gendic_json) if args.gendic_json.strip() else None
            run_gendic(
                jp_txt_path=jp_txt_path,
                gt_input_dir=gt_in_dir,
                dict_path=dict_path,
                model=local_model,
                thinking_level=args.local_thinking,
                api_key="",
                force=args.force,
                chunk_chars=args.gendic_chunk_chars,
                workers=max(1, args.local_workers),
                local_client=local_client,
                target_lang=args.target_lang,
                source_lang=args.source_lang,
                gendic_json_path=gendic_json_path,
            )
            return

        if args.mode in ("review-dry-run", "review-run"):
            if not args.review_txt.strip():
                print("[ERROR] --review-txt is required for review mode.", file=sys.stderr)
                sys.exit(1)
            review_txt_path = Path(args.review_txt.strip())
            raw_rev_out = args.review_output.strip()
            if not raw_rev_out or raw_rev_out.lower() == "auto":
                review_output_path = review_txt_path.with_name(f"{review_txt_path.stem}_reviewed.txt")
            else:
                review_output_path = Path(raw_rev_out)
            review_report_path = Path(args.review_report.strip() or "work/review_audit.log")
            dict_path = Path(args.dict_file) if args.dict_file else None
            glossary = load_glossary(dict_path)
            print(f"[LOCAL REVIEW] Loaded {len(glossary)} glossary entries from: {dict_path or '(none)'}", flush=True)
            run_local_review(
                review_txt_path=review_txt_path,
                review_output_path=review_output_path,
                review_report_path=review_report_path,
                state_file=state_file,
                glossary=glossary,
                client=local_client,
                chunk_size=args.chunk_size,
                context_num=args.context_num,
                workers=args.local_workers,
                dry_run=(args.mode == "review-dry-run"),
                target_lang=args.target_lang,
                source_lang=args.source_lang,
            )
            return

        gt_in_dir = Path(args.gt_input_dir)
        gt_out_dir = Path(args.gt_output_dir)
        dict_path = Path(args.dict_file) if args.dict_file else None
        glossary = load_glossary(dict_path)
        print(f"[LOCAL] Loaded {len(glossary)} glossary entries from: {dict_path or '(none)'}", flush=True)
        run_local_translate(
            gt_input_dir=gt_in_dir,
            gt_output_dir=gt_out_dir,
            state_file=state_file,
            glossary=glossary,
            client=local_client,
            chunk_size=args.chunk_size,
            context_num=args.context_num,
            limit_files=args.limit_files,
            force=args.force,
            workers=args.local_workers,
            dry_run=(args.mode == "dry-run"),
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            translate_names=not args.no_translate_names,
            content_mode=args.content_mode,
            skip_punct_lines=not args.no_skip_punct_lines,
            pack_small_files=not args.no_pack_small_files,
            compact_glossary=not args.no_compact_glossary,
        )
        return

    api_key = (args.api_key or os.environ.get("GEMINI_API_KEY") or "").strip()

    def _require_key() -> str:
        if not api_key:
            print("[ERROR] GEMINI_API_KEY is not set. Provide it in the GUI field or environment.", file=sys.stderr)
            sys.exit(1)
        return api_key

    if args.mode == "gendic":
        key = _require_key()
        gt_in_dir = Path(args.gt_input_dir)
        dict_path = Path(args.dict_file) if args.dict_file else (gt_in_dir.parent / "项目GPT字典.txt")
        jp_txt_path = Path(args.jp_txt) if args.jp_txt else None
        gendic_json_path = Path(args.gendic_json) if args.gendic_json.strip() else None
        run_gendic(
            jp_txt_path=jp_txt_path,
            gt_input_dir=gt_in_dir,
            dict_path=dict_path,
            model=args.model.strip(),
            thinking_level=args.thinking_level.strip(),
            api_key=key,
            force=args.force,
            chunk_chars=args.gendic_chunk_chars,
            workers=args.gendic_workers,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            gendic_json_path=gendic_json_path,
        )
        return

    if args.mode in ("review-dry-run", "review-submit", "review-run"):
        if not args.review_txt.strip():
            print("[ERROR] --review-txt is required for review mode.", file=sys.stderr)
            sys.exit(1)
        review_txt_path = Path(args.review_txt.strip())
        raw_rev_out = args.review_output.strip()
        if not raw_rev_out or raw_rev_out.lower() == "auto":
            review_output_path = review_txt_path.with_name(f"{review_txt_path.stem}_reviewed.txt")
        else:
            review_output_path = Path(raw_rev_out)
        review_report_path = Path(args.review_report.strip() or "work/review_audit.log")
        dict_path = Path(args.dict_file) if args.dict_file else None
        glossary = load_glossary(dict_path)
        print(f"[REVIEW] Loaded {len(glossary)} glossary entries from: {dict_path or '(none)'}", flush=True)

        requests, meta = build_review_batch_requests(
            review_txt_path=review_txt_path,
            review_output_path=review_output_path,
            review_report_path=review_report_path,
            glossary=glossary,
            model=args.model.strip(),
            thinking_level=args.thinking_level.strip(),
            chunk_size=args.chunk_size,
            context_num=args.context_num,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
        )
        if not requests:
            print("[DONE] No paragraphs found to review.", flush=True)
            return

        with jsonl_path.open("w", encoding="utf-8") as f:
            for req in requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        est = estimate_cost(jsonl_path, meta["total_paras"], args.model.strip())
        # Sparse review outputs only modified lines (typically ~10-20% of full text)
        est_sparse_out = int(meta["total_paras"] * 8)
        est_sparse_usd = (est["est_input_tokens"] / 1_000_000) * est["in_rate"] + (est_sparse_out / 1_000_000) * est["out_rate"]
        print(
            f"[REVIEW] Prepared {meta['total_requests']} requests "
            f"({meta['total_paras']} paragraphs, bilingual JP matched: {meta['bilingual_matched']})",
            flush=True,
        )
        print(
            f"[REVIEW] Output -> {review_output_path} | Audit -> {review_report_path}",
            flush=True,
        )
        print(
            f"[REVIEW] JSONL: {jsonl_path} ({est['jsonl_bytes'] / 1024:.1f} KB) | "
            f"Model: {args.model} (thinking={args.thinking_level})",
            flush=True,
        )
        print(
            f"[REVIEW] Est. tokens: ~{est['est_input_tokens']:,} in / ~{est_sparse_out:,} sparse out | "
            f"Batch rate (${est['in_rate']}/${est['out_rate']} per 1M): ~${est_sparse_usd:.2f} USD",
            flush=True,
        )

        state_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.mode == "review-dry-run":
            print("[DONE] Review dry-run complete. No API call was made.", flush=True)
            return

        key = _require_key()
        display_name = f"review_{review_txt_path.stem}_{int(time.time())}"
        print("[REVIEW] Uploading JSONL via Gemini Files API...", flush=True)
        uploaded_name = upload_jsonl_file(jsonl_path, key, display_name)
        print(f"[REVIEW] Uploaded: {uploaded_name}", flush=True)

        print(f"[REVIEW] Submitting batchGenerateContent to {args.model}...", flush=True)
        job = submit_batch_job(args.model.strip(), uploaded_name, key, display_name)
        batch_name = str(job.get("name") or "")
        if not batch_name:
            raise RuntimeError(f"Batch submit did not return job name: {job}")

        meta["uploaded_file"] = uploaded_name
        meta["batch_name"] = batch_name
        meta["submitted_at"] = time.time()
        state_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[REVIEW] Job submitted: {batch_name}", flush=True)

        if args.mode == "review-submit":
            print(f"[DONE] Saved state to {state_file}. Check later with --mode review-status.", flush=True)
            return
    elif args.mode in ("dry-run", "submit", "run"):
        gt_in_dir = Path(args.gt_input_dir)
        gt_out_dir = Path(args.gt_output_dir)
        dict_path = Path(args.dict_file) if args.dict_file else None
        glossary = load_glossary(dict_path)
        print(f"[BATCH] Loaded {len(glossary)} glossary entries from: {dict_path or '(none)'}", flush=True)

        requests, meta = build_batch_requests(
            gt_input_dir=gt_in_dir,
            gt_output_dir=gt_out_dir,
            glossary=glossary,
            model=args.model.strip(),
            thinking_level=args.thinking_level.strip(),
            chunk_size=args.chunk_size,
            context_num=args.context_num,
            limit_files=args.limit_files,
            force=args.force,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            translate_names=not args.no_translate_names,
            content_mode=args.content_mode,
            skip_punct_lines=not args.no_skip_punct_lines,
            pack_small_files=not args.no_pack_small_files,
            compact_glossary=not args.no_compact_glossary,
        )
        if not requests:
            if meta.get("total_files", 0) > 0 and args.mode != "dry-run":
                summary = assemble_responses_jsonl(responses_path, meta)
                print(
                    f"[DONE] All {summary['written_files']} pending file(s) were pure passthrough "
                    f"({summary['passthrough_paras']} lines); wrote directly without API calls.",
                    flush=True,
                )
            else:
                print(
                    f"[DONE] Nothing to translate (skipped {meta['skipped_files']} already-translated files, "
                    f"passthrough={meta.get('passthrough_paras', 0)}).",
                    flush=True,
                )
            return

        with jsonl_path.open("w", encoding="utf-8") as f:
            for req in requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        est = estimate_cost(jsonl_path, meta.get("active_paras", meta["total_paras"]), args.model.strip())
        print(
            f"[BATCH] Prepared {meta['total_requests']} requests "
            f"({meta['total_files']} files, {meta.get('active_paras', meta['total_paras'])}/{meta['total_paras']} active paras, "
            f"passthrough={meta.get('passthrough_paras', 0)}, skipped={meta['skipped_files']} files, mode={meta.get('content_mode', 'auto')})",
            flush=True,
        )
        print(
            f"[BATCH] JSONL: {jsonl_path} ({est['jsonl_bytes'] / 1024:.1f} KB) | "
            f"Model: {args.model} (thinking={args.thinking_level})",
            flush=True,
        )
        print(
            f"[BATCH] Est. tokens: ~{est['est_input_tokens']:,} in / ~{est['est_output_tokens']:,} out | "
            f"Batch rate (${est['in_rate']}/${est['out_rate']} per 1M): ~${est['est_usd']:.2f} USD "
            f"(excl. thinking tokens)",
            flush=True,
        )

        state_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.mode == "dry-run":
            print("[DONE] Dry-run complete. No API call was made.", flush=True)
            return

        key = _require_key()
        display_name = f"novel_{gt_in_dir.parent.name}_{int(time.time())}"
        print("[BATCH] Uploading JSONL via Gemini Files API...", flush=True)
        uploaded_name = upload_jsonl_file(jsonl_path, key, display_name)
        print(f"[BATCH] Uploaded: {uploaded_name}", flush=True)

        print(f"[BATCH] Submitting batchGenerateContent to {args.model}...", flush=True)
        job = submit_batch_job(args.model.strip(), uploaded_name, key, display_name)
        batch_name = str(job.get("name") or "")
        if not batch_name:
            raise RuntimeError(f"Batch submit did not return job name: {job}")

        meta["uploaded_file"] = uploaded_name
        meta["batch_name"] = batch_name
        meta["submitted_at"] = time.time()
        state_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[BATCH] Job submitted: {batch_name}", flush=True)

        if args.mode == "submit":
            print(f"[DONE] Saved state to {state_file}. Check later with --mode status.", flush=True)
            return
    else:
        key = _require_key()
        if not state_file.is_file():
            print(f"[ERROR] State file not found: {state_file}", file=sys.stderr)
            sys.exit(1)
        meta = json.loads(state_file.read_text(encoding="utf-8"))
        batch_name = (args.batch_name or meta.get("batch_name") or "").strip()
        if not batch_name:
            print("[ERROR] No batch_name recorded in state file and none provided.", file=sys.stderr)
            sys.exit(1)

    stop_polling = False

    def _on_sigint(signum, frame):
        nonlocal stop_polling
        stop_polling = True
        print("\n[BATCH] Stop requested; exiting local poll loop (cloud batch job continues running).", flush=True)

    signal.signal(signal.SIGINT, _on_sigint)
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signal.signal(sigbreak, _on_sigint)

    while True:
        job_data = get_batch_status(batch_name, key)
        job_state, out_file = _extract_batch_state_and_output(job_data)
        print(f"[BATCH] {batch_name} -> {job_state}", flush=True)

        if job_state in ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED", "SUCCEEDED") or job_state.endswith("_SUCCEEDED"):
            if out_file:
                print(f"[BATCH] Downloading results: {out_file}", flush=True)
                download_responses_file(out_file, responses_path, key)
            else:
                inlined = _extract_inlined_responses(job_data)
                if not inlined:
                    raise RuntimeError(f"Job succeeded without responsesFile or inlinedResponses: {job_data}")
                print(f"[BATCH] Writing {len(inlined)} inlined responses to {responses_path}", flush=True)
                responses_path.parent.mkdir(parents=True, exist_ok=True)
                with responses_path.open("w", encoding="utf-8") as rf:
                    for item in inlined:
                        item_key = item.get("key") or (item.get("metadata") or {}).get("key") or ""
                        line_obj = {
                            "key": item_key,
                            "response": item.get("response") if "response" in item else item,
                        }
                        if item.get("error"):
                            line_obj["error"] = item["error"]
                        rf.write(json.dumps(line_obj, ensure_ascii=False) + "\n")
            if meta.get("kind") == "review":
                summary = assemble_review_responses_jsonl(responses_path, meta)
                print(
                    f"[DONE] Review complete: {summary['edits_applied']} edits applied across {summary['total_paras']} paragraphs.\n"
                    f"[DONE] Reviewed TXT: {summary['review_output_path']}\n"
                    f"[DONE] Audit Log   : {summary['review_report_path']}",
                    flush=True,
                )
            else:
                summary = assemble_responses_jsonl(responses_path, meta)
                print(
                    f"[DONE] Wrote {summary['written_files']} files to {meta['gt_output_dir']} | "
                    f"translated={summary['translated_paras']}, fallback={summary['fallback_paras']}",
                    flush=True,
                )
            if summary["prompt_tokens"] or summary["output_tokens"]:
                print(
                    f"[USAGE] prompt={summary['prompt_tokens']:,}, "
                    f"output={summary['output_tokens']:,}, thoughts={summary['thought_tokens']:,}",
                    flush=True,
                )
            if summary["failed_chunks"]:
                print(f"[WARN] {len(summary['failed_chunks'])} chunk(s) had errors/skipped:", file=sys.stderr)
                for fc in summary["failed_chunks"][:20]:
                    print(f"  - {fc}", file=sys.stderr)
            return

        if any(job_state.endswith(s) for s in ("_FAILED", "_CANCELLED", "_EXPIRED")) or job_state in ("FAILED", "CANCELLED", "EXPIRED"):
            print(f"[ERROR] Batch job ended with state {job_state}: {json.dumps(job_data, ensure_ascii=False)}", file=sys.stderr)
            sys.exit(1)

        if args.mode in ("status", "review-status"):
            print("[INFO] Batch job is still running on Google servers. Check again later.", flush=True)
            return

        if stop_polling:
            return
        for _ in range(max(1, args.poll_interval)):
            if stop_polling:
                return
            time.sleep(1)


if __name__ == "__main__":
    main()
