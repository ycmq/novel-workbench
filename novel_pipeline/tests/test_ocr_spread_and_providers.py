#!/usr/bin/env python3
"""Unit tests for generalized spread auto-splitting, OpenAI reasoning adaptation, Gemini OCR, and GUI integration."""

import io
import json
import os
import re
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gui_app  # noqa: E402
import ocr_extract  # noqa: E402


def _make_fake_http_resp(payload: dict):
    raw = io.BytesIO(json.dumps(payload).encode("utf-8"))
    raw.__enter__ = lambda s: s
    raw.__exit__ = lambda s, *a: False
    return raw


def _make_http_error(code: int, body_text: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://127.0.0.1:8080/v1/chat/completions",
        code=code,
        msg="Error",
        hdrs=None,
        fp=io.BytesIO(body_text.encode("utf-8")),
    )


class TestSpreadRemappingAndHelpers(unittest.TestCase):
    def test_remap_illustration_tags_right_and_left(self):
        # Right half maps x in [0,1000] -> [500,1000], y unchanged
        src_right = "本文一行。\n[ILLUSTRATION: 110, 38, 726, 914]"
        out_right = ocr_extract.remap_illustration_tags_for_half(src_right, side="right", force_bbox=True)
        self.assertEqual(out_right, "本文一行。\n[ILLUSTRATION: 555, 38, 863, 914]")

        # Left half maps x in [0,1000] -> [0,500], y unchanged
        src_left = "第13章\n[ILLUSTRATION: 324, 0, 1000, 998]"
        out_left = ocr_extract.remap_illustration_tags_for_half(src_left, side="left", force_bbox=True)
        self.assertEqual(out_left, "第13章\n[ILLUSTRATION: 162, 0, 500, 998]")

        # Bare [ILLUSTRATION] expands to half bbox when force_bbox=True
        self.assertEqual(
            ocr_extract.remap_illustration_tags_for_half("[ILLUSTRATION]", side="right", force_bbox=True),
            "[ILLUSTRATION: 500, 0, 1000, 1000]",
        )
        self.assertEqual(
            ocr_extract.remap_illustration_tags_for_half("[ILLUSTRATION]", side="left", force_bbox=True),
            "[ILLUSTRATION: 0, 0, 500, 1000]",
        )

    def test_parse_data_uri(self):
        mime, b64 = ocr_extract.parse_data_uri("data:image/jpeg;base64,QUJD")
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(b64, "QUJD")

        mime2, b64_2 = ocr_extract.parse_data_uri("QUJD")
        self.assertEqual(mime2, "image/png")
        self.assertEqual(b64_2, "QUJD")

    def test_detect_truncated_in_reasoning_vs_empty(self):
        issues_reas = ocr_extract.detect_page_ocr_issues("", reasoning="Thinking about page layout...")
        codes_reas = {i["code"] for i in issues_reas}
        self.assertIn("truncated_in_reasoning", codes_reas)
        self.assertNotIn("empty_output", codes_reas)

        issues_empty = ocr_extract.detect_page_ocr_issues("", reasoning="")
        self.assertEqual({i["code"] for i in issues_empty}, {"empty_output"})


class TestOpenAIReasoningAndAdaptiveCapabilities(unittest.TestCase):
    def test_thinking_modes_and_presence_penalty_omission(self):
        captured_payloads = []

        def fake_urlopen(req, timeout=30):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _make_fake_http_resp(
                {"choices": [{"finish_reason": "stop", "message": {"content": "本文です。", "reasoning": "ok"}}]}
            )

        with mock.patch.object(ocr_extract.urllib.request, "urlopen", side_effect=fake_urlopen):
            # 1. thinking=low, presence_penalty=0.0 -> sends reasoning_effort, omits chat_template_kwargs & presence_penalty
            res = ocr_extract.call_vision_api_detailed(
                api_base="http://127.0.0.1:8080/v1",
                model="any-reasoning-vlm",
                data_uri="data:image/png;base64,AA==",
                temperature=0.0,
                presence_penalty=0.0,
                max_tokens=2048,
                api_key="sk-test",
                timeout=30,
                send_disable_thinking=True,
                thinking="low",
            )
            self.assertEqual(res["text"], "本文です。")
            self.assertEqual(res["reasoning"], "ok")
            p1 = captured_payloads[-1]
            self.assertEqual(p1.get("reasoning_effort"), "low")
            self.assertNotIn("chat_template_kwargs", p1)
            self.assertNotIn("presence_penalty", p1)

            # 2. thinking=server -> sends neither chat_template_kwargs nor reasoning_effort
            ocr_extract.call_vision_api_detailed(
                api_base="http://127.0.0.1:8080/v1",
                model="any-vlm",
                data_uri="data:image/png;base64,AA==",
                temperature=0.1,
                presence_penalty=0.2,
                max_tokens=2048,
                api_key="sk-test",
                timeout=30,
                send_disable_thinking=True,
                thinking="server",
            )
            p2 = captured_payloads[-1]
            self.assertNotIn("reasoning_effort", p2)
            self.assertNotIn("chat_template_kwargs", p2)
            self.assertEqual(p2.get("presence_penalty"), 0.2)

    def test_adaptive_400_downgrade_persists_in_capabilities(self):
        caps = ocr_extract.OcrEndpointCapabilities(send_template_kwargs=True, send_reasoning_effort=True)
        seen_payloads = []

        def fake_urlopen(req, timeout=30):
            body = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(body)
            if "reasoning_effort" in body:
                raise _make_http_error(400, '{"error": "Unknown field: reasoning_effort"}')
            if "chat_template_kwargs" in body:
                raise _make_http_error(422, '{"error": "extra inputs not permitted: chat_template_kwargs"}')
            return _make_fake_http_resp(
                {"choices": [{"finish_reason": "stop", "message": {"content": "OK text"}}]}
            )

        with mock.patch.object(ocr_extract.urllib.request, "urlopen", side_effect=fake_urlopen):
            res1 = ocr_extract.call_vision_api_detailed(
                api_base="http://127.0.0.1:8080/v1",
                model="strict-server-model",
                data_uri="data:image/png;base64,AA==",
                temperature=0.0,
                presence_penalty=0.0,
                max_tokens=1024,
                api_key="sk-test",
                timeout=30,
                thinking="medium",
                capabilities=caps,
            )
            self.assertEqual(res1["text"], "OK text")
            self.assertFalse(caps.send_reasoning_effort)
            self.assertEqual(len(seen_payloads), 2)

            res2 = ocr_extract.call_vision_api_detailed(
                api_base="http://127.0.0.1:8080/v1",
                model="strict-server-model",
                data_uri="data:image/png;base64,AA==",
                temperature=0.0,
                presence_penalty=0.0,
                max_tokens=1024,
                api_key="sk-test",
                timeout=30,
                send_disable_thinking=True,
                thinking="off",
                capabilities=caps,
            )
            self.assertEqual(res2["text"], "OK text")
            self.assertFalse(caps.send_template_kwargs)


class TestGeminiVisionOCR(unittest.TestCase):
    def test_gemini_multimodal_request_and_response_parsing(self):
        captured = {}

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _make_fake_http_resp(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"text": "internal thought", "thought": True},
                                    {"text": "「テスト本文です。」"},
                                ]
                            },
                        }
                    ]
                }
            )

        with (
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "env-test-key"}, clear=False),
            mock.patch.object(ocr_extract.urllib.request, "urlopen", side_effect=fake_urlopen),
        ):
            res = ocr_extract.call_gemini_vision_api_detailed(
                api_base="https://proxy.example.com/",
                model="models/gemini-3.8-flash",
                data_uri="data:image/png;base64,QUJD",
                temperature=0.1,
                max_tokens=4096,
                api_key="",
                timeout=60,
                thinking="low",
            )

        self.assertEqual(captured["url"], "https://proxy.example.com/v1beta/models/gemini-3.8-flash:generateContent")
        headers_low = {k.lower(): v for k, v in captured["headers"].items()}
        self.assertEqual(headers_low["x-goog-api-key"], "env-test-key")
        parts = captured["body"]["contents"][0]["parts"]
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(parts[1]["inlineData"]["data"], "QUJD")
        self.assertEqual(captured["body"]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "low"})
        self.assertEqual(res["text"], "「テスト本文です。」")
        self.assertEqual(res["reasoning"], "internal thought")
        self.assertEqual(res["finish_reason"], "stop")

    def test_gemini_max_tokens_maps_to_length_and_safety_raises(self):
        def fake_max_tokens(req, timeout=30):
            return _make_fake_http_resp(
                {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "途中まで"}]}}]}
            )

        with mock.patch.object(ocr_extract.urllib.request, "urlopen", side_effect=fake_max_tokens):
            res = ocr_extract.call_gemini_vision_api_detailed(
                api_base="",
                model="gemini-3.8-flash",
                data_uri="data:image/png;base64,AA==",
                temperature=0.0,
                max_tokens=100,
                api_key="k-123",
                timeout=30,
                thinking="off",
            )
        self.assertEqual(res["finish_reason"], "length")

        def fake_blocked(req, timeout=30):
            return _make_fake_http_resp({"candidates": [{"finishReason": "SAFETY"}]})

        with mock.patch.object(ocr_extract.urllib.request, "urlopen", side_effect=fake_blocked):
            with self.assertRaises(RuntimeError) as ctx:
                ocr_extract.call_gemini_vision_api_detailed(
                    api_base="",
                    model="gemini-3.8-flash",
                    data_uri="data:image/png;base64,AA==",
                    temperature=0.0,
                    max_tokens=100,
                    api_key="k-123",
                    timeout=30,
                )
            self.assertIn("SAFETY", str(ctx.exception))


class TestSpreadPlanWithPillow(unittest.TestCase):
    @unittest.skipUnless(ocr_extract.HAS_PIL, "Pillow is required for real image spread split tests")
    def test_plan_spread_split_cases_and_end_to_end_assembly(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Portrait single page (aspect < 1.35) -> should NOT split in auto
            portrait = Image.new("RGB", (800, 1200), (255, 255, 255))
            d = ImageDraw.Draw(portrait)
            for x in range(100, 700, 60):
                d.line([(x, 120), (x, 1080)], fill=(20, 20, 20), width=8)
            p_portrait = tmp_path / "portrait.png"
            portrait.save(p_portrait)
            plan_p = ocr_extract.plan_spread_split(p_portrait, split_mode="auto", direction="rtl")
            self.assertFalse(plan_p["should_split"])
            self.assertEqual(plan_p["reason"], "aspect_below_threshold")

            # 2. Double-page text spread (2:1, white center gutter) -> splits RTL (right, left) and LTR (left, right)
            spread = Image.new("RGB", (2000, 1000), (255, 255, 255))
            d = ImageDraw.Draw(spread)
            for x in range(120, 880, 70):
                d.line([(x, 120), (x, 880)], fill=(15, 15, 15), width=10)
            for x in range(1120, 1880, 70):
                d.line([(x, 120), (x, 880)], fill=(15, 15, 15), width=10)
            p_spread = tmp_path / "spread.png"
            spread.save(p_spread)

            plan_rtl = ocr_extract.plan_spread_split(p_spread, split_mode="auto", direction="rtl")
            self.assertTrue(plan_rtl["should_split"])
            self.assertEqual([h["side"] for h in plan_rtl["halves"]], ["right", "left"])
            self.assertEqual(plan_rtl["skipped_sides"], [])

            plan_ltr = ocr_extract.plan_spread_split(p_spread, split_mode="auto", direction="ltr")
            self.assertTrue(plan_ltr["should_split"])
            self.assertEqual([h["side"] for h in plan_ltr["halves"]], ["left", "right"])

            # 3. Title page with blank right half and illustration/text on left -> skips blank right half!
            half_blank = Image.new("RGB", (2000, 1000), (255, 255, 255))
            d = ImageDraw.Draw(half_blank)
            d.rectangle([(320, 0), (998, 998)], fill=(60, 60, 60))
            p_hb = tmp_path / "half_blank.png"
            half_blank.save(p_hb)

            plan_hb = ocr_extract.plan_spread_split(p_hb, split_mode="auto", direction="rtl")
            self.assertTrue(plan_hb["should_split"])
            self.assertEqual([h["side"] for h in plan_hb["halves"]], ["left"])
            self.assertEqual(plan_hb["skipped_sides"], ["right"])

            # 4. Cross-gutter full-bleed double-page illustration -> must NOT split!
            cross_art = Image.new("RGB", (2000, 1000), (255, 255, 255))
            d = ImageDraw.Draw(cross_art)
            d.rectangle([(200, 100), (1800, 900)], fill=(50, 50, 50))
            p_art = tmp_path / "cross_art.png"
            cross_art.save(p_art)

            plan_art = ocr_extract.plan_spread_split(p_art, split_mode="auto", direction="rtl")
            self.assertFalse(plan_art["should_split"])
            self.assertIn(plan_art["reason"], ("cross_gutter_artwork", "full_spread_artwork"))

            # 5. End-to-end ocr_page_with_spread_support remaps coords and orders RTL right->left
            replies = iter([
                {"raw_text": "右页本文。\n[ILLUSTRATION: 100, 50, 700, 900]", "text": "右页本文。\n[ILLUSTRATION: 100, 50, 700, 900]", "finish_reason": "stop", "reasoning": ""},
                {"raw_text": "左页本文。", "text": "左页本文。", "finish_reason": "stop", "reasoning": ""},
            ])
            with mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=lambda **kw: next(replies)):
                combined = ocr_extract.ocr_page_with_spread_support(
                    p_spread,
                    provider="openai",
                    api_base="http://127.0.0.1:8080/v1",
                    model="test-vlm",
                    crop_margins=(0.0, 0.0, 0.0, 0.0),
                    max_side=0,
                    split_spread="auto",
                    spread_direction="rtl",
                    temperature=0.0,
                    presence_penalty=0.0,
                    max_tokens=2048,
                    api_key="sk-local",
                    timeout=30,
                    send_disable_thinking=True,
                    thinking="low",
                    system_prompt=ocr_extract.DEFAULT_SYSTEM_PROMPT,
                    user_prompt=ocr_extract.DEFAULT_USER_PROMPT,
                )
            self.assertTrue(combined["split_applied"])
            self.assertEqual(combined["split_halves"], ["right", "left"])
            self.assertEqual(combined["text"], "右页本文。\n[ILLUSTRATION: 550, 50, 850, 900]\n左页本文。")

            # 6. Dual pure [ILLUSTRATION] halves collapse to a single [ILLUSTRATION]
            dual_ill = iter([
                {"raw_text": "[ILLUSTRATION]", "text": "[ILLUSTRATION]", "finish_reason": "stop", "reasoning": ""},
                {"raw_text": "[ILLUSTRATION]", "text": "[ILLUSTRATION]", "finish_reason": "stop", "reasoning": ""},
            ])
            with mock.patch.object(ocr_extract, "call_vision_api_detailed", side_effect=lambda **kw: next(dual_ill)):
                combined_ill = ocr_extract.ocr_page_with_spread_support(
                    p_spread,
                    provider="openai",
                    api_base="http://127.0.0.1:8080/v1",
                    model="test-vlm",
                    crop_margins=(0.0, 0.0, 0.0, 0.0),
                    max_side=0,
                    split_spread="always",
                    spread_direction="rtl",
                    temperature=0.0,
                    presence_penalty=0.0,
                    max_tokens=2048,
                    api_key="sk-local",
                    timeout=30,
                    send_disable_thinking=True,
                    thinking="low",
                    system_prompt=ocr_extract.DEFAULT_SYSTEM_PROMPT,
                    user_prompt=ocr_extract.DEFAULT_USER_PROMPT,
                )
            self.assertEqual(combined_ill["text"], "[ILLUSTRATION]")


class TestGuiOcrProvidersAndSettings(unittest.TestCase):
    def test_build_command_for_ocr_openai_and_gemini(self):
        # OpenAI-compatible mode with spread split & thinking
        cmd_oai, _ = gui_app.build_command_for_action(
            "ocr",
            {
                "provider": "openai",
                "input_dir": "../output",
                "output": "work/ocr_pages.json",
                "api_base": "http://localhost:8000/v1",
                "model": "generic-vlm",
                "api_key": "sk-local",
                "thinking": "low",
                "split_spread": "auto",
                "spread_direction": "rtl",
                "temperature": 0,
                "presence_penalty": 0,
                "workers": 2,
            },
        )
        self.assertIn("--provider", cmd_oai)
        self.assertEqual(cmd_oai[cmd_oai.index("--provider") + 1], "openai")
        self.assertEqual(cmd_oai[cmd_oai.index("--thinking") + 1], "low")
        self.assertEqual(cmd_oai[cmd_oai.index("--split-spread") + 1], "auto")
        self.assertEqual(cmd_oai[cmd_oai.index("--spread-direction") + 1], "rtl")
        self.assertEqual(cmd_oai[cmd_oai.index("--presence-penalty") + 1], "0.0")

        # Gemini mode: NEVER leaks gemini_api_key into CLI command
        cmd_gem, _ = gui_app.build_command_for_action(
            "ocr",
            {
                "provider": "gemini",
                "input_dir": "../output",
                "output": "work/ocr_pages.json",
                "gemini_model": "gemini-3.8-flash",
                "gemini_api_base": "https://custom-proxy.example.com",
                "gemini_api_key": "SUPER_SECRET_KEY",
                "thinking": "medium",
                "split_spread": "auto",
                "spread_direction": "ltr",
                "workers": 4,
            },
        )
        self.assertEqual(cmd_gem[cmd_gem.index("--provider") + 1], "gemini")
        self.assertEqual(cmd_gem[cmd_gem.index("--model") + 1], "gemini-3.8-flash")
        self.assertEqual(cmd_gem[cmd_gem.index("--api-base") + 1], "https://custom-proxy.example.com")
        self.assertEqual(cmd_gem[cmd_gem.index("--spread-direction") + 1], "ltr")
        self.assertNotIn("SUPER_SECRET_KEY", " ".join(cmd_gem))
        self.assertNotIn("--api-key", cmd_gem)

    def test_gui_html_controls_settings_and_i18n_zero_cjk_in_en(self):
        for elem_id in (
            'id="ocr_provider"',
            'id="ocr_split_spread"',
            'id="ocr_spread_direction"',
            'id="ocr_thinking"',
            'id="ocr_gemini_model"',
            'id="ocr_gemini_api_key"',
            'id="ocr_gemini_api_base"',
            'id="btnFetchOcrLocalModels"',
            'id="btnFetchOcrGeminiModels"',
        ):
            self.assertIn(elem_id, gui_app.HTML_PAGE)

        # Ensure API key is NOT persisted in ALLOWED_SETTING_KEYS
        self.assertNotIn("ocr_gemini_api_key", gui_app.ALLOWED_SETTING_KEYS)
        for key in (
            "ocr_provider",
            "ocr_thinking",
            "ocr_split_spread",
            "ocr_spread_direction",
            "ocr_gemini_model",
            "ocr_gemini_api_base",
        ):
            self.assertIn(key, gui_app.ALLOWED_SETTING_KEYS)

        # Ensure I18N.en has zero CJK characters
        m_en = re.search(r"en:\s*\{(.*?)\n  \}\s*\n\};", gui_app.HTML_PAGE, flags=re.DOTALL)
        self.assertIsNotNone(m_en)
        en_block = m_en.group(1)
        self.assertIn("lblOcrProvider:", en_block)
        self.assertIn("lblOcrSplitSpread:", en_block)
        self.assertIn("lblOcrThinking:", en_block)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", en_block))


if __name__ == "__main__":
    unittest.main()
