#!/usr/bin/env python3
"""Unit tests for strengthened OCR failure detection, retry, audit, Stage 2 warnings, and GUI endpoint."""

from __future__ import annotations

import http.client
import io
import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402
import ocr_extract  # noqa: E402
import text_to_galtransl  # noqa: E402


SAMPLE_CLEAN_JP_PAGE = (
    "朝田とダラスの議論は平行線に終わった。\n"
    "互いの外交目標は根元から相容れる部分がないので、当然と言えば当然だ。"
    "何事か考えていたシエリアが、ようやく口を開いた。\n"
    "「ダラス。帝国の意見、立場をよく表明した。ここから先は私が話そう」\n"
    "「本件担当は私です。皇帝陛下より賜った職務を全うする義務があります」\n"
    "会議室の空気は張り詰めたまま、次の発言を待っていた。"
)


class TestRepetitionDetection(unittest.TestCase):
    def test_detects_single_char_loops_without_false_positives_on_dialogue(self):
        # Runaway non-elongation character
        bad_non_vowel = "「あ、わわ、うわー！" + ("｜" * 60)
        issues = ocr_extract.detect_page_ocr_issues(bad_non_vowel)
        codes = {i["code"] for i in issues}
        self.assertIn("char_repeat", codes)
        self.assertTrue(any(i["category"] == "repetition" for i in issues))

        # Runaway vowel loop
        bad_vowel = "「うおおおお" + ("お" * 120)
        self.assertIn("char_repeat", {i["code"] for i in ocr_extract.detect_page_ocr_issues(bad_vowel)})

        # Legitimate light-novel dialogue screams must NOT trigger false positives
        legit_jp = "「あああああああああああああああああ！」\n伊丹は思わず叫んだ。"
        self.assertEqual(ocr_extract.detect_page_ocr_issues(legit_jp), [])

        legit_en = "「Uwaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaal」\nしかしそれで十分だった。"
        self.assertEqual(ocr_extract.detect_page_ocr_issues(legit_en), [])

    def test_detects_phrase_and_delimited_word_loops_without_flagging_short_stutters(self):
        bad_phrase = "い、" + ("ごめんなさい、" * 40)
        issues = ocr_extract.detect_page_ocr_issues(bad_phrase)
        self.assertIn("phrase_repeat", {i["code"] for i in issues})

        bad_slash = "「機械動力式の艦とはいえ、あれほど" + ("/big" * 80)
        issues2 = ocr_extract.detect_page_ocr_issues(bad_slash)
        self.assertIn("phrase_repeat", {i["code"] for i in issues2})

        bad_delim = "本文の途中で急に " + ", ".join(["hello"] * 18)
        issues3 = ocr_extract.detect_page_ocr_issues(bad_delim)
        self.assertIn("tail_word_repeat", {i["code"] for i in issues3})

        # Short crying/stuttering in dialogue must NOT trigger
        legit_stutter = "「おい……おいおいおいおいおいっ！」\n「ごめんなさい、ごめんなさい、ごめんなさい、ごめんなさい」"
        self.assertEqual(ocr_extract.detect_page_ocr_issues(legit_stutter), [])

    def test_detects_incrementing_token_loop_and_low_entropy_degeneration(self):
        bad_inc = "あるが、市街戦まで" + "".join(f"#linejk_109_{i}" for i in range(1, 50))
        codes = {i["code"] for i in ocr_extract.detect_page_ocr_issues(bad_inc)}
        self.assertIn("incrementing_token_loop", codes)

        # Alternating multi-phrase degeneration (not strictly adjacent identical repeats)
        alt_loop = "".join(
            f"「だから言っただろう、{['北', '南', '東'][i % 3]}へ進め」\n" for i in range(55)
        )
        codes_alt = {i["code"] for i in ocr_extract.detect_page_ocr_issues(alt_loop)}
        self.assertIn("low_entropy_repetition", codes_alt)


class TestDuplicateOcrDetection(unittest.TestCase):
    def test_detects_stray_think_tag_but_allows_balanced_think_cleaned(self):
        leaked = SAMPLE_CLEAN_JP_PAGE + "</think>" + SAMPLE_CLEAN_JP_PAGE
        issues = ocr_extract.detect_page_ocr_issues(leaked, raw_text=leaked)
        codes = {i["code"] for i in issues}
        self.assertIn("stray_think_tag", codes)
        self.assertIn("intrapage_duplicate_ocr", codes)
        self.assertTrue(all(i["category"] == "duplicate_ocr" for i in issues))

        # Balanced <think>...</think> stripped before clean text should pass cleanly
        raw_balanced = "<think>Check vertical layout.</think>\n" + SAMPLE_CLEAN_JP_PAGE
        cleaned = ocr_extract.clean_model_output(raw_balanced)
        self.assertEqual(ocr_extract.detect_page_ocr_issues(cleaned, raw_text=raw_balanced), [])

    def test_detects_intrapage_duplicate_ocr_at_any_offset(self):
        # Insert 1 extra character between copies so modulo-6 stepping would have missed it
        dup_text = SAMPLE_CLEAN_JP_PAGE + "\nX\n" + SAMPLE_CLEAN_JP_PAGE
        issues = ocr_extract.detect_page_ocr_issues(dup_text)
        codes = {i["code"] for i in issues}
        self.assertIn("intrapage_duplicate_ocr", codes)

        # Clean single-pass page has zero issues
        self.assertEqual(ocr_extract.detect_page_ocr_issues(SAMPLE_CLEAN_JP_PAGE), [])

    def test_templated_rules_checklist_does_not_false_positive_as_duplicate_ocr(self):
        # Legitimate structured game/tour rules with recurring 30-55 char boilerplate clauses
        templated_page = (
            "・課題修了後、地図係は地図上を自由に三回移動し、次の目的地をお決めください。\n\n"
            "〈第六チェックポイントに着いたら〉\n"
            "・もし今トルコの空港を利用可能であれば、地図はそのままにしてください。そうでないのなら、地図上から最もトルコの空港に近い都市を消してください。\n"
            "・粘土を材料にした彫塑で、コペルニクスの頭部を再現してください。\n"
            "・課題修了後、地図係は地図上を自由に三回移動し、次の目的地をお決めください。\n\n"
            "〈第七チェックポイントに着いたら〉\n"
            "・もし孤島もしくはアルバニアの首都に今いるのであれば、地図はそのままにしてください。そうでないのなら、地図上から孤島ひとつとアルバニアの首都を消してください。\n"
            "・粘土を材料にした彫塑で、伊達政宗の頭部を再現してください。\n"
            "・課題修了後、地図係は地図上を自由に三回移動し、次の目的地をお決めください。\n\n"
            "〈第八チェックポイントに着いたら〉\n"
            "・もし今スペインまたはギリシャにいるのであれば、地図はそのままにしてください。そうでないのなら、両国の都市をひとつずつ消してください。"
        )
        self.assertEqual(ocr_extract.detect_page_ocr_issues(templated_page), [])

    def test_audit_detects_crosspage_exact_and_overlap_duplicates(self):
        page1 = SAMPLE_CLEAN_JP_PAGE
        # Page 2 identical to page 1, different image SHA -> error
        # Page 3 identical to page 1, SAME image SHA -> warn (duplicate capture)
        # Page 4 shares ~80% overlap with page 5, different image SHAs -> error
        page4 = (
            "帝国三将の中でも最上位と称される軍神カイザルは、鋭い視線で幹部を射貫く。\n"
            "書面報告を待つ余裕などない。緊急性の高い情報は、まず口頭で叩き込まれる。\n"
            "「本日夕刻、第１先遣艦隊および第２先遣艦隊が日本国軍の攻撃を受けました」\n"
            "会議室が一斉にざわめいた。"
        )
        page5 = (
            "帝国三将の中でも最上位と称される軍神カイザルは、鋭い視線で幹部を射貫く。\n"
            "書面報告を待つ余裕などない。緊急性の高い情報は、まず口頭で叩き込まれる。\n"
            "「本日夕刻、第１先遣艦隊および第２先遣艦隊が日本国軍の攻撃を受けました」\n"
            "別の結末の文が最後に少しだけ付いている。"
        )
        ckpt = {
            "meta": {"page_order": ["001.png", "002.png", "003.png", "004.png", "005.png"]},
            "pages": {
                "001.png": {"page": "001.png", "status": "ok", "text": page1, "img_sha256": "aaaa1111"},
                "002.png": {"page": "002.png", "status": "ok", "text": page1, "img_sha256": "bbbb2222"},
                "003.png": {"page": "003.png", "status": "ok", "text": page1, "img_sha256": "aaaa1111"},
                "004.png": {"page": "004.png", "status": "ok", "text": page4, "img_sha256": "cccc3333"},
                "005.png": {"page": "005.png", "status": "ok", "text": page5, "img_sha256": "dddd4444"},
            },
        }
        report = ocr_extract.audit_ocr_checkpoint(ckpt, check_images=False)
        self.assertIn("002.png", report["failed_pages"])
        self.assertIn("crosspage_duplicate_ocr_exact", {i["code"] for i in report["pages"]["002.png"]})

        self.assertNotIn("003.png", report["failed_pages"])
        self.assertIn("003.png", report["warn_pages"])
        self.assertIn("crosspage_duplicate_image_and_ocr", {i["code"] for i in report["pages"]["003.png"]})

        self.assertIn("005.png", report["failed_pages"])
        self.assertIn("crosspage_duplicate_ocr_overlap", {i["code"] for i in report["pages"]["005.png"]})
        self.assertGreaterEqual(report["category_counts"]["duplicate_ocr"], 3)


class TestMissingOcrDetection(unittest.TestCase):
    def test_empty_truncated_and_refusal_without_flagging_normal_apology(self):
        self.assertIn("empty_output", {i["code"] for i in ocr_extract.detect_page_ocr_issues("   ")})

        trunc_issues = ocr_extract.detect_page_ocr_issues(SAMPLE_CLEAN_JP_PAGE, finish_reason="length")
        self.assertIn("truncated_max_tokens", {i["code"] for i in trunc_issues})

        for refusal in (
            "本文の続きです。（以下省略）",
            "I cannot transcribe this image because it is blurry.",
            "无法识别图片中的文字内容。",
            "申し訳ありませんが、画像内のテキストを読み取れませんでした。",
        ):
            codes = {i["code"] for i in ocr_extract.detect_page_ocr_issues(refusal)}
            self.assertIn("omission_or_refusal", codes, msg=f"Missed refusal: {refusal}")

        # Normal dialogue apology must NOT be flagged
        normal_apology = "「申し訳ございません。全ては私の不手際です」\nヘルムは深く頭を下げた。"
        self.assertEqual(ocr_extract.detect_page_ocr_issues(normal_apology), [])

    def test_image_metrics_false_illustration_sparse_and_book_calibrated_partial_missing(self):
        pure_text_metrics = {
            "bg": 255,
            "bg_uniform": 0.90,
            "ink_ratio": 0.08,
            "left_ink": 0.08,
            "right_ink": 0.08,
            "text_tile_ratio": 0.60,
            "solid_tile_ratio": 0.0,
            "aspect": 1.4,
        }
        illust_metrics = {
            "bg": 140,
            "bg_uniform": 0.30,
            "ink_ratio": 0.35,
            "left_ink": 0.35,
            "right_ink": 0.35,
            "text_tile_ratio": 0.30,
            "solid_tile_ratio": 0.25,
            "aspect": 1.4,
        }

        # Pure [ILLUSTRATION] on a pure-text image -> false_illustration_text_page
        iss_false_ill = ocr_extract.detect_page_ocr_issues(
            "[ILLUSTRATION]", is_illustration=True, image_metrics=pure_text_metrics
        )
        self.assertIn("false_illustration_text_page", {i["code"] for i in iss_false_ill})

        # Pure [ILLUSTRATION] on an actual illustration image -> clean
        self.assertEqual(
            ocr_extract.detect_page_ocr_issues("[ILLUSTRATION]", is_illustration=True, image_metrics=illust_metrics),
            [],
        )

        # Tiny output on dense text image -> sparse_ocr_on_dense_text_page
        iss_sparse = ocr_extract.detect_page_ocr_issues("第1章", image_metrics=pure_text_metrics)
        self.assertIn("sparse_ocr_on_dense_text_page", {i["code"] for i in iss_sparse})

        # Book-calibrated partial missing OCR (e.g. half of a 2-page spread skipped)
        topics = [
            "北方の補給拠点における燃料備蓄と整備体制の再編を進めた。",
            "沿岸防衛艦隊の哨戒航路および通信暗号の更新手順を確認した。",
            "首都近郊の鉄道網を活用した緊急輸送計画の立案が完了した。",
            "航空偵察隊が持ち帰った高高度写真の精密判読結果を共有した。",
            "外交使節団による条約草案の逐条審議と修正提案が提出された。",
            "山岳地帯の気象変化に伴う行軍速度と食糧配分の調整を行った。",
            "造船所での新型機関試験と耐久運転に関する技術報告が届いた。",
            "港湾施設の防空陣地強化および避難誘導の訓練記録を精査した。",
            "同盟諸国との情報共有網の構築と連絡将校の派遣が決定された。",
            "夜間作戦における灯火管制と無線封止の徹底方針が通達された。",
            "前線司令部から届いた戦況電報の分析と増援要請を検討した。",
            "戦後復興を見据えた商業航路の安全確保に関する協議が始まった。",
        ]
        verbs = [
            "参謀本部は翌朝の会議へ向けた資料を取りまとめた。",
            "現場の指揮官は直ちに各部隊へ具体的な命令を下達した。",
            "技術将校たちは図面を広げながら細部の数値を照合した。",
            "外務省の担当官は相手国の反応を慎重に見極めていた。",
            "補給部隊の責任者は倉庫の在庫台帳を最後まで点検した。",
            "通信室では暗号解読班が深夜まで電文の照合を続けた。",
            "整備員たちは滑走路の端で機体の最終確認を急いでいた。",
            "艦橋の見張り員は双眼鏡で水平線の微かな煙を捉えた。",
            "防衛委員会の議論は予想以上に長引き、夕刻まで続いた。",
            "各地の駐屯地から定期報告が次々と司令部へ集まってきた。",
            "医療班は負傷者の搬送経路と野戦病院の配置を確定した。",
            "気象観測所からは明日の低気圧接近を告げる速報が入った。",
        ]
        pages = {}
        order = []
        for idx in range(1, 11):
            name = f"{idx:03d}.png"
            order.append(name)
            txt = "\n".join(
                f"第{idx}頁の記録{p}：{topics[(idx + p) % len(topics)]}{verbs[(idx * 2 + p) % len(verbs)]}"
                for p in range(1, 13)
            )
            pages[name] = {"page": name, "status": "ok", "text": txt, "img_metrics": dict(pure_text_metrics)}

        # Add a page where only ~220 chars were OCR'd despite full 2-page ink density (~750 expected)
        order.append("011.png")
        pages["011.png"] = {
            "page": "011.png",
            "status": "ok",
            "text": "\n".join(
                f"第11頁抜粋{p}：{topics[p % len(topics)]}{verbs[(p + 3) % len(verbs)]}"
                for p in range(1, 5)
            ),
            "img_metrics": dict(pure_text_metrics),
        }
        # Add a legitimate short chapter-end page with low ink density -> must NOT be flagged
        order.append("012.png")
        pages["012.png"] = {
            "page": "012.png",
            "status": "ok",
            "text": "こうして長い一日は静かに幕を閉じたのだった。",
            "img_metrics": {**pure_text_metrics, "ink_ratio": 0.004, "left_ink": 0.0, "right_ink": 0.008, "text_tile_ratio": 0.04},
        }
        # Add an unprocessed missing page in page_order -> missing_page_entry
        order.append("013.png")

        report = ocr_extract.audit_ocr_checkpoint({"meta": {"page_order": order}, "pages": pages}, check_images=False)
        self.assertIn("011.png", report["failed_pages"])
        self.assertIn("partial_ocr_missing_text", {i["code"] for i in report["pages"]["011.png"]})
        self.assertNotIn("012.png", report["failed_pages"])
        self.assertIn("013.png", report["failed_pages"])
        self.assertIn("missing_page_entry", {i["code"] for i in report["pages"]["013.png"]})

    def test_script_mismatch_explicit_and_book_calibrated(self):
        romaji = (
            "kaikukugutte kuubo ni totsutsu komu. Hitori no inochi to hiki kae ni, "
            "yori ookuno tekigun heishi ni dageki o ataeru koto o erabu sensou no kyouki."
        )
        # Explicit source_lang='ja'
        iss_exp = ocr_extract.detect_page_ocr_issues(romaji, source_lang="ja")
        self.assertIn("script_mismatch", {i["code"] for i in iss_exp})

        # Book-calibrated with source_lang='auto'
        pages = {}
        order = []
        for idx in range(1, 12):
            name = f"{idx:03d}.png"
            order.append(name)
            txt = f"第{idx}頁の本文です。" + "".join(
                f"会議室では第{idx}章第{p}節の方針について活発な議論が続けられていた。" for p in range(1, 5)
            )
            pages[name] = {"page": name, "status": "ok", "text": txt}
        order.append("012.png")
        pages["012.png"] = {"page": "012.png", "status": "ok", "text": romaji}

        report = ocr_extract.audit_ocr_checkpoint(
            {"meta": {"page_order": order, "source_lang": "auto"}, "pages": pages},
            check_images=False,
        )
        self.assertIn("012.png", report["failed_pages"])
        self.assertIn("script_mismatch", {i["code"] for i in report["pages"]["012.png"]})

    @unittest.skipUnless(ocr_extract.HAS_PIL, "Pillow is required for real image metric test")
    def test_analyze_image_text_metrics_separates_text_and_illustration(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Synthetic pure-text page: white background with thin vertical strokes
            text_img = Image.new("L", (480, 320), color=250)
            draw = ImageDraw.Draw(text_img)
            for x in range(40, 440, 14):
                for y in range(40, 280, 10):
                    draw.rectangle((x, y, x + 3, y + 4), fill=25)
            text_path = tmp_path / "text_page.png"
            text_img.save(text_path)

            # Synthetic dark full-page illustration
            ill_img = Image.new("L", (480, 320), color=60)
            draw_ill = ImageDraw.Draw(ill_img)
            draw_ill.rectangle((60, 40, 420, 280), fill=15)
            draw_ill.ellipse((150, 80, 330, 240), fill=210)
            ill_path = tmp_path / "illust_page.png"
            ill_img.save(ill_path)

            m_text = ocr_extract.analyze_image_text_metrics(text_path)
            m_ill = ocr_extract.analyze_image_text_metrics(ill_path)
            self.assertIsNotNone(m_text)
            self.assertIsNotNone(m_ill)
            self.assertTrue(ocr_extract._is_pure_text_image(m_text))
            self.assertFalse(ocr_extract._is_pure_text_image(m_ill))


class TestOcrExtractWorkflowAndRetries(unittest.TestCase):
    def test_adaptive_retry_recovers_from_repetition_and_bumps_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            (img_dir / "001.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE1")
            out_json = tmp_path / "ocr_pages.json"

            seen_calls = []

            def fake_detailed(**kwargs):
                seen_calls.append((kwargs["temperature"], kwargs["presence_penalty"]))
                if len(seen_calls) == 1:
                    bad = "「うわあ" + ("あ" * 120)
                    return {"raw_text": bad, "text": bad, "finish_reason": "stop", "reasoning": ""}
                return {
                    "raw_text": SAMPLE_CLEAN_JP_PAGE,
                    "text": SAMPLE_CLEAN_JP_PAGE,
                    "finish_reason": "stop",
                    "reasoning": "",
                }

            argv = [
                "ocr_extract.py",
                "--input-dir",
                str(img_dir),
                "--output",
                str(out_json),
                "--retries",
                "3",
                "--no-image-check",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=fake_detailed),
                mock.patch.object(ocr_extract.time, "sleep"),
            ):
                ocr_extract.main()

            self.assertEqual(len(seen_calls), 2)
            self.assertGreater(seen_calls[1][0], seen_calls[0][0])
            self.assertGreater(seen_calls[1][1], seen_calls[0][1])
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["pages"]["001.png"]["status"], "ok")
            self.assertEqual(saved["pages"]["001.png"]["text"], SAMPLE_CLEAN_JP_PAGE)

    def test_persistent_quality_failure_marks_failed_quality_and_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            (img_dir / "001.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE1")
            out_json = tmp_path / "ocr_pages.json"

            def always_empty(**kwargs):
                return {"raw_text": "", "text": "", "finish_reason": "stop", "reasoning": ""}

            argv = [
                "ocr_extract.py",
                "--input-dir",
                str(img_dir),
                "--output",
                str(out_json),
                "--retries",
                "2",
                "--no-image-check",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=always_empty),
                mock.patch.object(ocr_extract.time, "sleep"),
                self.assertRaises(SystemExit) as ctx,
            ):
                ocr_extract.main()

            self.assertEqual(ctx.exception.code, 2)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            entry = saved["pages"]["001.png"]
            self.assertEqual(entry["status"], "failed_quality")
            self.assertTrue(any(i["code"] == "empty_output" for i in entry["issues"]))

    def test_retry_failed_detects_previously_cached_ok_anomalous_page_and_audit_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            (img_dir / "001.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE1")
            (img_dir / "002.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE2")
            out_json = tmp_path / "ocr_pages.json"

            # Legacy checkpoint where 002.png was wrongly marked 'ok' despite stray </think> double OCR
            initial = {
                "meta": {"page_order": ["001.png", "002.png"]},
                "pages": {
                    "001.png": {"page": "001.png", "status": "ok", "text": SAMPLE_CLEAN_JP_PAGE},
                    "002.png": {
                        "page": "002.png",
                        "status": "ok",
                        "text": SAMPLE_CLEAN_JP_PAGE + "</think>" + SAMPLE_CLEAN_JP_PAGE,
                    },
                },
            }
            out_json.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            # 1. --audit-only exits 2 and does NOT modify file
            before_bytes = out_json.read_bytes()
            with (
                mock.patch.object(
                    sys,
                    "argv",
                    ["ocr_extract.py", "--audit-only", "--input-dir", str(img_dir), "--output", str(out_json), "--no-image-check"],
                ),
                self.assertRaises(SystemExit) as ctx,
            ):
                ocr_extract.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(out_json.read_bytes(), before_bytes)

            # 2. --retry-failed re-OCRs ONLY 002.png (leaving 001.png cached)
            fixed_page2 = (
                "翌日、艦隊は港を出航した。海面は穏やかで、遠くに水平線が広がっている。\n"
                "「全艦、予定航路を維持せよ」と司令官が命じた。"
            )
            call_count = 0

            def fake_detailed(**kwargs):
                nonlocal call_count
                call_count += 1
                return {"raw_text": fixed_page2, "text": fixed_page2, "finish_reason": "stop", "reasoning": ""}

            with (
                mock.patch.object(
                    sys,
                    "argv",
                    ["ocr_extract.py", "--retry-failed", "--input-dir", str(img_dir), "--output", str(out_json), "--no-image-check"],
                ),
                mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=fake_detailed),
            ):
                ocr_extract.main()

            self.assertEqual(call_count, 1)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["pages"]["002.png"]["status"], "ok")
            self.assertEqual(saved["pages"]["002.png"]["text"], fixed_page2)

            # 3. --audit-only now exits cleanly (0)
            with mock.patch.object(
                sys,
                "argv",
                ["ocr_extract.py", "--audit-only", "--input-dir", str(img_dir), "--output", str(out_json), "--no-image-check"],
            ):
                ocr_extract.main()

    def test_limit_scopes_post_batch_audit_to_processed_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            for i in range(1, 5):
                (img_dir / f"{i:03d}.png").write_bytes(f"\x89PNG\r\n\x1a\nFAKE{i}".encode("latin1"))
            out_json = tmp_path / "ocr_pages.json"

            def fake_detailed(**kwargs):
                return {
                    "raw_text": SAMPLE_CLEAN_JP_PAGE,
                    "text": SAMPLE_CLEAN_JP_PAGE,
                    "finish_reason": "stop",
                    "reasoning": "",
                }

            argv = [
                "ocr_extract.py",
                "--input-dir",
                str(img_dir),
                "--output",
                str(out_json),
                "--limit",
                "1",
                "--no-image-check",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=fake_detailed),
            ):
                # Must exit cleanly without flagging 002..004 as missing when --limit 1 is requested
                ocr_extract.main()

            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(list(saved["pages"].keys()), ["001.png"])
            self.assertEqual(saved["pages"]["001.png"]["status"], "ok")

    def test_call_vision_api_backward_compatible_wrapper(self):
        fake_resp = io.BytesIO(
            json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": "```txt\n本文です。\n```"}}]}
            ).encode("utf-8")
        )
        fake_resp.__enter__ = lambda s: s
        fake_resp.__exit__ = lambda s, *a: False
        with mock.patch.object(ocr_extract.urllib.request, "urlopen", return_value=fake_resp):
            out = ocr_extract.call_vision_api(
                api_base="http://127.0.0.1:8080/v1",
                model="test-vlm",
                data_uri="data:image/png;base64,AA==",
                temperature=0.1,
                presence_penalty=0.3,
                max_tokens=512,
                api_key="sk-test",
                timeout=30,
                send_disable_thinking=True,
            )
        self.assertEqual(out, "本文です。")


class TestStage2AndGuiOcrAudit(unittest.TestCase):
    def test_stage2_collect_ocr_input_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ocr_pages.json"
            p.write_text(
                json.dumps(
                    {
                        "meta": {"page_order": ["001.png", "002.png", "003.png", "004.png"]},
                        "pages": {
                            "001.png": {"page": "001.png", "status": "ok", "text": "正常な本文。"},
                            "002.png": {
                                "page": "002.png",
                                "status": "failed_quality",
                                "text": "おおお",
                                "error": "[repetition:char_repeat] repeated",
                            },
                            "003.png": {"page": "003.png", "status": "ok", "text": "   "},
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            warnings = text_to_galtransl.collect_ocr_input_warnings(p)
            joined = "\n".join(warnings)
            self.assertEqual(len(warnings), 3)
            self.assertIn("002.png", joined)
            self.assertIn("003.png", joined)
            self.assertIn("004.png", joined)

    def test_gui_ocr_audit_endpoint_and_html_i18n(self):
        self.assertIn('id="btnAuditOcr"', gui_app.HTML_PAGE)
        self.assertIn('id="ocrAuditBox"', gui_app.HTML_PAGE)
        self.assertIn('id="btnRetryAnomalousOcr"', gui_app.HTML_PAGE)
        self.assertIn("/api/ocr/audit", gui_app.HTML_PAGE)
        # t(key, ...args) invokes functional I18N values directly and returns a string;
        # never double-call t("key")(...) which throws TypeError and stalls UI updates.
        self.assertIsNone(re.search(r'\bt\("[^"]+"\)\(', gui_app.HTML_PAGE))
        self.assertIn('t("msgOcrAuditClean",', gui_app.HTML_PAGE)
        self.assertIn('t("msgOcrAuditSummary",', gui_app.HTML_PAGE)
        self.assertIn('t("msgOcrAuditFailed",', gui_app.HTML_PAGE)

        # Verify I18N.en has zero CJK characters
        m_en = re.search(r"en:\s*\{(.*?)\n  \}\s*\n\};", gui_app.HTML_PAGE, flags=re.DOTALL)
        self.assertIsNotNone(m_en)
        en_block = m_en.group(1)
        self.assertIn("btnAuditOcr:", en_block)
        self.assertIn("msgOcrAuditSummary:", en_block)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", en_block))

        # Live HTTP round-trip against /api/ocr/audit inside a sandboxed temp workspace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pipe = root / "novel_pipeline"
            work = pipe / "work"
            work.mkdir(parents=True)
            ocr_json = work / "ocr_pages.json"
            ocr_json.write_text(
                json.dumps(
                    {
                        "meta": {"page_order": ["001.png", "002.png"]},
                        "pages": {
                            "001.png": {"page": "001.png", "status": "ok", "text": SAMPLE_CLEAN_JP_PAGE},
                            "002.png": {"page": "002.png", "status": "ok", "text": "わ" * 80},
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            orig_resolve = gui_app.resolve_safe_path

            def _resolve_in_tmp(raw_path: str, base_dir: Path | None = None) -> Path:
                return orig_resolve(raw_path, base_dir=pipe if base_dir is None else base_dir)

            with (
                mock.patch.object(gui_app, "ROOT_DIR", root),
                mock.patch.object(gui_app, "PIPELINE_DIR", pipe),
                mock.patch.object(gui_app, "resolve_safe_path", side_effect=_resolve_in_tmp),
            ):
                server = ThreadingHTTPServer(("127.0.0.1", 0), gui_app.PipelineRequestHandler)
                port = server.server_address[1]
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                try:
                    # 1. Valid audit request
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/ocr/audit",
                        body=json.dumps({"output": "work/ocr_pages.json", "check_images": False}),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    conn.close()
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(data["ok"])
                    self.assertEqual(data["failed_count"], 1)
                    self.assertEqual(data["failed_pages"], ["002.png"])
                    self.assertEqual(data["category_counts"]["repetition"], 1)

                    # 2. Missing file -> 404
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/ocr/audit",
                        body=json.dumps({"output": "work/does_not_exist.json"}),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    resp.read()
                    conn.close()
                    self.assertEqual(resp.status, 404)

                    # 3. Path traversal -> 400
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/ocr/audit",
                        body=json.dumps({"output": "../../etc/passwd"}),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    resp.read()
                    conn.close()
                    self.assertEqual(resp.status, 400)
                finally:
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()
