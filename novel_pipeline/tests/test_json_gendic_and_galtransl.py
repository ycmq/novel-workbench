#!/usr/bin/env python3
"""Unit tests for JSON dictionary extraction (gendic) and extended GalTransl JSON support."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gemini_batch_translate as gbt  # noqa: E402
import gui_app  # noqa: E402


class TestJsonGendicAndGalTransl(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_gendic_source_single_json_overrides_jp_txt_and_extracts_names(self):
        jp_txt = self.tmp_dir / "book_jp_clean.txt"
        jp_txt.write_text("これは別のTXT本文です。", encoding="utf-8")

        single_json = self.tmp_dir / "scene_01.json"
        single_json.write_text(
            json.dumps(
                [
                    {"name": "アリス", "message": "おはよう、王都へ出発しよう。"},
                    {"names": ["アリス", "ボブ"], "message": "了解！"},
                    {"message": "二人は歩き出した。"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        text, speakers, mode = gbt._load_gendic_source(
            jp_txt_path=jp_txt,
            gt_input_dir=self.tmp_dir / "nonexistent",
            gendic_json_path=single_json,
        )
        self.assertEqual(mode, "json")
        self.assertNotIn("別のTXT本文", text)
        self.assertIn("アリス：おはよう、王都へ出発しよう。", text)
        self.assertIn("アリス / ボブ：了解！", text)
        self.assertIn("二人は歩き出した。", text)
        self.assertEqual(speakers, {"アリス": 2, "ボブ": 1})

    def test_load_gendic_source_directory_natural_order(self):
        json_dir = self.tmp_dir / "gt_input"
        json_dir.mkdir()
        (json_dir / "part_10.json").write_text(
            json.dumps([{"name": "クロエ", "message": "第十幕"}], ensure_ascii=False),
            encoding="utf-8",
        )
        (json_dir / "part_2.json").write_text(
            json.dumps([{"name": "アリス", "message": "第二幕"}], ensure_ascii=False),
            encoding="utf-8",
        )

        text, speakers, mode = gbt._load_gendic_source(
            jp_txt_path=None,
            gt_input_dir=json_dir,
            gendic_json_path=json_dir,
        )
        self.assertEqual(mode, "json")
        self.assertLess(text.index("第二幕"), text.index("第十幕"))
        self.assertEqual(speakers, {"アリス": 1, "クロエ": 1})

    def test_run_gendic_from_json_injects_missed_speaker_names_into_stage2(self):
        json_dir = self.tmp_dir / "gal_json"
        json_dir.mkdir()
        (json_dir / "001.json").write_text(
            json.dumps(
                [
                    {"name": "アリス", "message": "おはよう、王都へ行くよ。"},
                    {"name": "ボブ", "message": "わかった。"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        dict_path = self.tmp_dir / "项目GPT字典.txt"
        captured_stage2_candidates: list[dict] = []

        def fake_call(model, payload, api_key, timeout=300, max_retries=3):
            prompt_text = payload["contents"][0]["parts"][0]["text"]
            if "【原文片段" in prompt_text:
                # Stage 1 intentionally misses speaker "ボブ"
                return (
                    {
                        "entries": [
                            {"jp": "アリス", "zh": "爱丽丝", "category": "人名", "note": "女主"},
                            {"jp": "王都", "zh": "王都", "category": "地名", "note": "首都"},
                        ]
                    },
                    (100, 30, 0),
                )
            # Stage 2: verify ボブ was injected with is_speaker_name=True
            marker = "】\n"
            raw_json = prompt_text[prompt_text.index(marker) + len(marker) :]
            stage2_obj = json.loads(raw_json)
            captured_stage2_candidates.extend(stage2_obj["candidates"])
            return (
                {
                    "entries": [
                        {"jp": "アリス", "zh": "爱丽丝", "category": "人名", "note": "女主"},
                        {"jp": "ボブ", "zh": "鲍勃", "category": "人名", "note": "男主"},
                        {"jp": "王都", "zh": "王都", "category": "地名", "note": "首都"},
                    ]
                },
                (120, 40, 0),
            )

        with mock.patch.object(gbt, "_call_generate_content_with_retry", side_effect=fake_call):
            res = gbt.run_gendic(
                jp_txt_path=None,
                gt_input_dir=self.tmp_dir / "unused",
                dict_path=dict_path,
                model="gemini-4-helium",
                thinking_level="low",
                api_key="test-key",
                workers=1,
                gendic_json_path=json_dir,
            )

        self.assertEqual(res["source_mode"], "json")
        self.assertEqual(res["json_speaker_names"], 2)
        self.assertEqual(res["total"], 3)

        by_jp = {c["jp"]: c for c in captured_stage2_candidates}
        self.assertIn("ボブ", by_jp)
        self.assertTrue(by_jp["ボブ"].get("is_speaker_name"))
        self.assertIn("アリス", by_jp)
        self.assertTrue(by_jp["アリス"].get("is_speaker_name"))

        dict_text = dict_path.read_text(encoding="utf-8")
        self.assertIn("アリス\t爱丽丝\t女主", dict_text)
        self.assertIn("ボブ\t鲍勃\t男主", dict_text)
        self.assertIn("王都\t王都\t首都", dict_text)

    def test_batch_requests_and_assemble_preserve_galtransl_fields_and_translate_names(self):
        gt_in = self.tmp_dir / "gt_input"
        gt_out = self.tmp_dir / "gt_output"
        gt_in.mkdir()
        (gt_in / "script_01.json").write_text(
            json.dumps(
                [
                    {"index": 1, "name": "アリス", "message": "おはよう。", "voice": "v001.ogg"},
                    {"index": 2, "names": ["アリス", "ボブ"], "message": "行こう！"},
                    {"index": 3, "message": "風が吹いた。"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        glossary = [
            ("アリス", "爱丽丝", "女主"),
            ("ボブ", "鲍勃", "男主"),
        ]

        requests, meta = gbt.build_batch_requests(
            gt_input_dir=gt_in,
            gt_output_dir=gt_out,
            glossary=glossary,
            model="gemini-4-helium",
            thinking_level="low",
            chunk_size=10,
            context_num=2,
            limit_files=0,
            force=True,
            translate_names=True,
        )
        self.assertEqual(len(requests), 1)
        prompt_text = requests[0]["request"]["contents"][0]["parts"][0]["text"]
        # Speaker name is passed in prompt payload and matched into glossary
        self.assertIn('"name": "アリス"', prompt_text)
        self.assertIn("アリス -> 爱丽丝", prompt_text)
        self.assertIn("ボブ -> 鲍勃", prompt_text)

        resp_jsonl = self.tmp_dir / "responses.jsonl"
        resp_record = {
            "key": "script_01.json::0",
            "response": {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "translations": [
                                                {"id": 0, "zh": "早上好。"},
                                                {"id": 1, "zh": "走吧！"},
                                                {"id": 2, "zh": "起风了。"},
                                            ]
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        }
        resp_jsonl.write_text(json.dumps(resp_record, ensure_ascii=False) + "\n", encoding="utf-8")

        summary = gbt.assemble_responses_jsonl(resp_jsonl, meta)
        self.assertEqual(summary["written_files"], 1)
        out_items = json.loads((gt_out / "script_01.json").read_text(encoding="utf-8"))
        self.assertEqual(
            out_items,
            [
                {"index": 1, "name": "爱丽丝", "message": "早上好。", "voice": "v001.ogg"},
                {"index": 2, "names": ["爱丽丝", "鲍勃"], "message": "走吧！"},
                {"index": 3, "message": "起风了。"},
            ],
        )

        # Also verify translate_names=False preserves original speaker names verbatim
        meta_keep = dict(meta)
        meta_keep["translate_names"] = False
        gbt.assemble_responses_jsonl(resp_jsonl, meta_keep)
        out_keep = json.loads((gt_out / "script_01.json").read_text(encoding="utf-8"))
        self.assertEqual(out_keep[0]["name"], "アリス")
        self.assertEqual(out_keep[1]["names"], ["アリス", "ボブ"])

    def test_local_translate_sequential_and_concurrent_preserve_and_translate_names(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                sub_dir = self.tmp_dir / f"local_w{workers}"
                gt_in = sub_dir / "input"
                gt_out = sub_dir / "output"
                gt_in.mkdir(parents=True)
                (gt_in / "part_001.json").write_text(
                    json.dumps(
                        [
                            {"name": "アリス", "message": "こんにちは", "tag": "t1"},
                            {"message": "静かな夜だ。"},
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                client = gbt.LocalLLMClient(
                    api_base="http://127.0.0.1:8080/v1",
                    model="qwen4-35b-a3b",
                    thinking="off",
                )
                seen_prompts: list[str] = []

                def fake_call_json(system_prompt, user_prompt, **kwargs):
                    seen_prompts.append(user_prompt)
                    return (
                        {
                            "translations": [
                                {"id": 0, "zh": "你好"},
                                {"id": 1, "zh": "宁静的夜晚。"},
                            ]
                        },
                        (80, 25, 0),
                    )

                with mock.patch.object(client, "call_json", side_effect=fake_call_json):
                    gbt.run_local_translate(
                        gt_input_dir=gt_in,
                        gt_output_dir=gt_out,
                        state_file=sub_dir / "state.json",
                        glossary=[("アリス", "爱丽丝", "女主")],
                        client=client,
                        chunk_size=10,
                        context_num=2,
                        workers=workers,
                        force=True,
                        translate_names=True,
                    )

                self.assertTrue(any('"name": "アリス"' in p for p in seen_prompts))
                out_items = json.loads((gt_out / "part_001.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    out_items,
                    [
                        {"name": "爱丽丝", "message": "你好", "tag": "t1"},
                        {"message": "宁静的夜晚。"},
                    ],
                )

    def test_gui_build_command_and_html_controls_for_json_gendic(self):
        cmd, _cwd = gui_app.build_command_for_action(
            "gemini_batch",
            {
                "mode": "gendic",
                "provider": "gemini",
                "gendic_json": "translation/input/part_001.json",
                "translate_names": False,
            },
        )
        self.assertIn("--gendic-json", cmd)
        idx = cmd.index("--gendic-json")
        self.assertTrue(cmd[idx + 1].endswith("translation/input/part_001.json"))
        self.assertIn("--no-translate-names", cmd)

        for token in (
            "gt_gendic_json",
            "batch_translate_names",
            "btnGendicFromJsonTab3",
            "btnGendicFromJsonTab4",
            "runGendicFromJson",
        ):
            self.assertIn(token, gui_app.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
