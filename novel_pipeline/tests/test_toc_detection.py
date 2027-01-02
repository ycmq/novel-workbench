#!/usr/bin/env python3
"""Unit tests for the multi-stage TOC detection, alignment, audit, and nested EPUB navigation."""

from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402
import txt_to_epub  # noqa: E402


class TestTocNormalizationAndExtraction(unittest.TestCase):
    def test_cn_numeral_and_chapter_normalization(self):
        self.assertEqual(txt_to_epub.cn_numeral_to_int("一"), 1)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("十"), 10)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("十一"), 11)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("二十三"), 23)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("一百零五"), 105)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("Ⅲ"), 3)
        self.assertEqual(txt_to_epub.cn_numeral_to_int("XIV"), 14)

        self.assertEqual(
            txt_to_epub.normalize_heading_key("第一章 动乱"),
            txt_to_epub.normalize_heading_key("第1章　动乱"),
        )
        self.assertEqual(
            txt_to_epub.normalize_heading_key("Ｑ的闭店"),
            txt_to_epub.normalize_heading_key("Q的闭店"),
        )
        self.assertEqual(
            txt_to_epub.normalize_heading_key("Chapter II: Dawn"),
            txt_to_epub.normalize_heading_key("Chapter 2 - Dawn"),
        )

    def test_extract_printed_toc_decorated_and_page_numbers(self):
        lines = [
            "书名测试",
            "【目　录】",
            "序章 起始 ........ 003",
            "第一章 相遇 15",
            "第二章 决战 42",
            "后记 p.98",
            "序章 起始",
            "故事开始了。",
        ]
        start, end, titles = txt_to_epub.extract_printed_toc(lines)
        self.assertEqual(start, 1)
        self.assertEqual(end, 6)
        self.assertEqual(titles, ["序章 起始", "第一章 相遇", "第二章 决战", "后记"])

    def test_extract_printed_toc_ocr_merged_inline(self):
        lines = [
            "【插画：001.png】",
            "《久远之槛》知念实希人目录序章第一章 不老的少女第二章 龙神的复活第三章 转生之形尾声封面设计 某人",
            "序章",
            "正文开始。",
        ]
        start, end, titles = txt_to_epub.extract_printed_toc(lines)
        self.assertEqual(start, 1)
        self.assertEqual(end, 2)
        self.assertEqual(
            titles,
            ["序章", "第一章 不老的少女", "第二章 龙神的复活", "第三章 转生之形", "尾声"],
        )


class TestTocMatchingAndGuards(unittest.TestCase):
    def test_narrative_sentence_false_positive_guard(self):
        raw = "\n\n".join([
            "第一章 真正的开端",
            "第一章的内容其实非常精彩。",
            "第一章其实是作者最满意的部分",
            "后记里作者提到了这段往事",
            "第二章 真正的继续",
            "故事继续推进。",
        ])
        chapters, _ = txt_to_epub.parse_txt_into_chapters(raw, title="防误判测试")
        titles = [c["title"] for c in chapters]
        self.assertEqual(titles, ["第一章 真正的开端", "第二章 真正的继续"])

    def test_quoted_title_and_special_separator_matching(self):
        raw = "\n\n".join([
            "序章·特别地域／亚特兰蒂亚",
            "序章正文段落。",
            "第十章　「准备前进。前进！」",
            "第十章正文段落。",
            "尾声·面向未来",
            "尾声正文段落。",
        ])
        chapters, _ = txt_to_epub.parse_txt_into_chapters(raw, title="分隔符测试")
        titles = [c["title"] for c in chapters]
        self.assertEqual(
            titles,
            ["序章·特别地域／亚特兰蒂亚", "第十章　「准备前进。前进！」", "尾声·面向未来"],
        )

    def test_two_line_heading_fusion_with_and_without_toc(self):
        raw_with_toc = "\n".join([
            "目录",
            "第一章 灾害派遣",
            "第二章 皇居外苑",
            "",
            "第一章",
            "灾害派遣",
            "第一段正文。",
            "",
            "第二章",
            "皇居外苑",
            "第二段正文。",
        ])
        chapters, report = txt_to_epub.parse_txt_into_chapters(raw_with_toc, title="双行目录")
        self.assertEqual(report["matched_count"], 2)
        self.assertEqual(report["unmatched_toc"], [])
        body_chs = [c for c in chapters if c["source"] != "printed_toc_block"]
        self.assertEqual([c["title"] for c in body_chs], ["第一章 灾害派遣", "第二章 皇居外苑"])
        self.assertEqual([c["source"] for c in body_chs], ["printed_toc_multiline", "printed_toc_multiline"])
        # Subtitle line must be consumed, not duplicated as first body paragraph
        self.assertEqual(body_chs[0]["elements"][0]["raw_text"], "第一段正文。")

    def test_order_bounded_fuzzy_synonym_and_bilingual_alignment(self):
        raw = "\n\n".join([
            "目录",
            "序章 接触",
            "第1章 动乱",
            "纯粹",
            "第2章 王国的终焉",
            "终章 列强国之影",
            "序章 接触",
            "序章正文。",
            "第一章 动乱",
            "第一章正文。",
            "纯真",
            "关于纯真的正文。",
            "第二章 王国的终结",
            "第二章正文。",
            "尾声 列强国之影",
            "尾声正文。",
        ])
        bilingual = "\n\n".join([
            "JP: ピュア\nZH: 纯粹",
            "JP: ピュア\nZH: 纯真",
        ])
        chapters, report = txt_to_epub.parse_txt_into_chapters(
            raw, title="对齐测试", bilingual_text=bilingual
        )
        self.assertEqual(report["matched_count"], 5)
        self.assertEqual(report["unmatched_toc"], [])
        body_chs = [c for c in chapters if c["source"] != "printed_toc_block"]
        self.assertEqual(len(body_chs), 5)
        sources = {c["title"]: c["source"] for c in body_chs}
        self.assertEqual(sources["纯真"], "printed_toc_bilingual")
        self.assertIn(sources["第二章 王国的终结"], ("std_regex", "printed_toc_fuzzy"))
        self.assertIn(sources["尾声 列强国之影"], ("std_regex", "printed_toc_fuzzy"))

    def test_unmatched_suggestions_and_structural_health_warnings(self):
        raw = "\n\n".join([
            "目录",
            "第一章 启程",
            "第二章 迷雾",
            "第四章 终局",
            "第一章 启程",
            "启程正文。",
            "雾中行路",
            "迷雾正文。",
            "第四章 终局",
            "终局正文。",
        ])
        chapters, report = txt_to_epub.parse_txt_into_chapters(raw, title="审计测试")
        warn_codes = {w["code"] for w in report["warnings"]}
        # Chapter 1 -> Chapter 4 skips 2 and 3
        self.assertIn("missing_sequence", warn_codes)
        self.assertEqual(report["unmatched_toc"], ["第二章 迷雾"])

    def test_numbered_list_is_not_misclassified_as_chapters(self):
        raw = "\n\n".join([
            "第一章 正文开始",
            "他列出了三条规则：",
            "1. 禁止喧哗",
            "2. 禁止拍照",
            "3. 禁止饮食",
            "规则念完后大家散去。",
        ])
        chapters, _ = txt_to_epub.parse_txt_into_chapters(raw, title="列表保护测试")
        self.assertEqual([c["title"] for c in chapters], ["第一章 正文开始"])

    def test_english_and_hierarchical_part_epub_nav_and_ncx(self):
        raw = "\n\n".join([
            "Part I: The Beginning",
            "Chapter 1: Awakening",
            "First chapter text.",
            "Chapter 2: Departure",
            "Second chapter text.",
            "Part II: The Journey",
            "Chapter 3: Crossroads",
            "Third chapter text.",
        ])
        chapters, _ = txt_to_epub.parse_txt_into_chapters(raw, title="Nested Book")
        self.assertEqual([c["level"] for c in chapters], [1, 2, 2, 1, 2])

        with tempfile.TemporaryDirectory() as tmp:
            epub_path = Path(tmp) / "nested.epub"
            txt_to_epub.build_epub(epub_path, "Nested Book", "Author", chapters, None, None, lang="en")
            with zipfile.ZipFile(epub_path, "r") as zf:
                nav_xml = zf.read("OEBPS/nav.xhtml").decode("utf-8")
                ncx_xml = zf.read("OEBPS/toc.ncx").decode("utf-8")

            # nav.xhtml must contain nested <ol> inside Part I <li>
            self.assertIn("<ol>", nav_xml)
            self.assertGreaterEqual(nav_xml.count("<ol>"), 3)
            # toc.ncx must declare dtb:depth="2" and nest Chapter 1 inside Part I navPoint
            self.assertIn('name="dtb:depth" content="2"', ncx_xml)
            ncx_root = ET.fromstring(ncx_xml.encode("utf-8"))
            ns = {"ncx": "http://www.daisy.org/z3986/2005/ncx/"}
            top_navpoints = ncx_root.findall("./ncx:navMap/ncx:navPoint", ns)
            self.assertEqual(len(top_navpoints), 2)
            part1_children = top_navpoints[0].findall("./ncx:navPoint", ns)
            self.assertEqual(len(part1_children), 2)

    def test_apply_toc_heading_edit_and_gui_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.txt"
            p.write_text("第一行\n迷雾森林\n正文段落。\n", encoding="utf-8")
            res = txt_to_epub.apply_toc_heading_edit(p, line_no=2, action="mark", title="迷雾森林", level=2)
            self.assertTrue(res["ok"])
            self.assertEqual(p.read_text(encoding="utf-8").splitlines()[1], "## 迷雾森林")

            res2 = txt_to_epub.apply_toc_heading_edit(p, line_no=2, action="unmark")
            self.assertTrue(res2["ok"])
            self.assertEqual(p.read_text(encoding="utf-8").splitlines()[1], "迷雾森林")

        self.assertIn('id="tocWarningsBox"', gui_app.HTML_PAGE)
        self.assertIn('id="unmatchedSuggestionsBox"', gui_app.HTML_PAGE)
        self.assertIn("/api/toc/apply_heading", gui_app.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
