import json
import sys
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gemini_batch_translate as gbt  # noqa: E402


class TestGendicSafetyFallback(unittest.TestCase):
    def test_extract_block_reason(self):
        self.assertEqual(
            gbt._extract_block_reason(
                {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}
            ),
            "PROHIBITED_CONTENT",
        )
        self.assertEqual(
            gbt._extract_block_reason(
                {"candidates": [{"finishReason": "SAFETY"}]}
            ),
            "SAFETY",
        )
        self.assertIsNone(
            gbt._extract_block_reason(
                {"candidates": [{"finishReason": "STOP"}]}
            )
        )

    def test_call_generate_content_raises_blocked_without_retry(self):
        blocked_body = json.dumps(
            {
                "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
                "usageMetadata": {"serviceTier": "standard"},
            }
        ).encode("utf-8")

        with mock.patch.object(
            gbt, "_http_request", return_value=(200, {}, blocked_body)
        ) as mock_req:
            with self.assertRaises(gbt.GeminiContentBlockedError) as ctx:
                gbt._call_generate_content_with_retry(
                    model="gemini-4-neon",
                    payload={"contents": []},
                    api_key="test-key",
                    max_retries=3,
                )
            self.assertEqual(ctx.exception.reason, "PROHIBITED_CONTENT")
            self.assertEqual(mock_req.call_count, 1)

    def test_extract_gendic_chunk_bisects_and_skips_blocked_leaf(self):
        safe_lines = [f"安全な行{i} アリスが王都へ行く。" for i in range(40)]
        bad_lines = [f"禁止行{i} BAD_SEGMENT" for i in range(40)]
        chunk = "\n".join(safe_lines + bad_lines)

        def fake_call(model, payload, api_key, timeout=300, max_retries=3):
            text = payload["contents"][0]["parts"][0]["text"]
            if "BAD_SEGMENT" in text:
                raise gbt.GeminiContentBlockedError(
                    "PROHIBITED_CONTENT",
                    {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
                )
            return (
                {
                    "entries": [
                        {
                            "jp": "アリス",
                            "zh": "爱丽丝",
                            "category": "人名",
                            "note": "主角",
                        }
                    ]
                },
                (100, 20, 5),
            )

        with mock.patch.object(
            gbt, "_call_generate_content_with_retry", side_effect=fake_call
        ):
            idx, items, toks = gbt._extract_gendic_chunk(
                idx=3,
                total_chunks=14,
                chunk=chunk,
                model="gemini-4-neon",
                thinking_level="low",
                api_key="test-key",
                _max_depth=3,
                _min_chars=100,
            )

        self.assertEqual(idx, 3)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["jp"], "アリス")
        self.assertEqual(toks, (100, 20, 5))

    def test_unify_gendic_batch_bisects_and_falls_back(self):
        cand_batch = [
            {
                "jp": "アリス",
                "freq": 10,
                "cands": [{"zh": "爱丽丝", "cat": "人名", "note": "主角"}],
            },
            {
                "jp": "BAD_TERM",
                "freq": 3,
                "cands": [{"zh": "敏感词", "cat": "术语", "note": "fallback"}],
            },
        ]

        def fake_call(model, payload, api_key, timeout=300, max_retries=3):
            text = payload["contents"][0]["parts"][0]["text"]
            if "BAD_TERM" in text:
                raise gbt.GeminiContentBlockedError(
                    "PROHIBITED_CONTENT",
                    {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
                )
            return (
                {
                    "entries": [
                        {
                            "jp": "アリス",
                            "zh": "爱丽丝",
                            "category": "人名",
                            "note": "统一主角",
                        }
                    ]
                },
                (50, 15, 0),
            )

        with mock.patch.object(
            gbt, "_call_generate_content_with_retry", side_effect=fake_call
        ):
            items, toks = gbt._unify_gendic_batch_gemini(
                cand_batch=cand_batch,
                locked_list=[],
                batch_label="1/1",
                model="gemini-4-neon",
                stage2_thinking="medium",
                api_key="test-key",
                _max_depth=2,
            )

        by_jp = {it["jp"]: it for it in items}
        self.assertIn("アリス", by_jp)
        self.assertEqual(by_jp["アリス"]["note"], "统一主角")
        self.assertIn("BAD_TERM", by_jp)
        self.assertEqual(by_jp["BAD_TERM"]["zh"], "敏感词")
        self.assertEqual(toks, (50, 15, 0))


if __name__ == "__main__":
    unittest.main()
