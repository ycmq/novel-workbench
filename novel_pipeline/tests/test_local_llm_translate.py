import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import gemini_batch_translate as gbt  # noqa: E402
import gui_app  # noqa: E402


class TestLocalUrlAndJsonExtraction(unittest.TestCase):
    def test_resolve_local_chat_url(self):
        self.assertEqual(
            gbt._resolve_local_chat_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )
        self.assertEqual(
            gbt._resolve_local_chat_url("http://192.168.50.166:8000/v1"),
            "http://192.168.50.166:8000/v1/chat/completions",
        )
        self.assertEqual(
            gbt._resolve_local_chat_url("http://192.168.50.166:8000/v1/"),
            "http://192.168.50.166:8000/v1/chat/completions",
        )
        self.assertEqual(
            gbt._resolve_local_chat_url("http://localhost:11434/v1/chat/completions"),
            "http://localhost:11434/v1/chat/completions",
        )
        self.assertEqual(
            gbt._resolve_local_chat_url(""),
            "http://127.0.0.1:8080/v1/chat/completions",
        )

    def test_extract_json_from_llm_text(self):
        plain = '{"translations": [{"id": 0, "zh": "你好"}]}'
        self.assertEqual(gbt._extract_json_from_llm_text(plain), {"translations": [{"id": 0, "zh": "你好"}]})

        with_think_and_fence = (
            "<think>\n思考过程...\n</think>\n"
            "```json\n"
            '{"translations": [{"id": 0, "zh": "世界"}]}\n'
            "```"
        )
        self.assertEqual(
            gbt._extract_json_from_llm_text(with_think_and_fence),
            {"translations": [{"id": 0, "zh": "世界"}]},
        )

        with_prose = '以下是翻译结果：\n{"translations": [{"id": 0, "zh": "完成"}]}\n请查收。'
        self.assertEqual(
            gbt._extract_json_from_llm_text(with_prose),
            {"translations": [{"id": 0, "zh": "完成"}]},
        )

        with self.assertRaises(RuntimeError) as ctx:
            gbt._extract_json_from_llm_text("<think>推理了一半被截断了...")
        self.assertIn("truncated inside <think>", str(ctx.exception))


class TestLocalLLMClientAdaptation(unittest.TestCase):
    def test_adaptive_downgrade_schema_and_template_kwargs(self):
        client = gbt.LocalLLMClient(
            api_base="http://127.0.0.1:8080/v1",
            model="qwen4-35b-a3b",
            context_length=100000,
            thinking="off",
        )
        seen_payloads = []

        def fake_http(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            seen_payloads.append(payload)
            if "chat_template_kwargs" in payload:
                raise RuntimeError("HTTP 400 on POST: unknown field chat_template_kwargs")
            rf = payload.get("response_format") or {}
            if rf.get("type") == "json_schema":
                raise RuntimeError("HTTP 400 on POST: response_format json_schema unsupported")
            if rf.get("type") == "json_object":
                raise RuntimeError("HTTP 422 on POST: response_format json_object unsupported")
            resp = {
                "choices": [{"message": {"content": '{"translations": [{"id": 0, "zh": "ok"}]}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
            parsed, toks = client.call_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=gbt.LOCAL_TRANSLATE_SCHEMA,
                schema_name="novel_translations",
            )

        self.assertEqual(parsed, {"translations": [{"id": 0, "zh": "ok"}]})
        self.assertEqual(toks, (50, 12, 0))
        self.assertEqual(len(seen_payloads), 4)
        self.assertEqual(seen_payloads[0]["reasoning_effort"], "off")
        self.assertEqual(client._send_reasoning_effort, True)
        self.assertEqual(client._send_template_kwargs, False)
        self.assertEqual(client._response_format_mode, "none")

    def test_reasoning_effort_levels_and_fallback(self):
        for level in ("low", "medium", "high", "xhigh"):
            client = gbt.LocalLLMClient(model="qwen4-35b-a3b", thinking=level)
            captured = {}

            def fake_http(url, method="GET", headers=None, data=None, timeout=600):
                captured.update(json.loads(data.decode("utf-8")))
                resp = {
                    "choices": [{"message": {"content": '<think>ok</think>{"translations": [{"id": 0, "zh": "译文"}]}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 15}},
                }
                return 200, {}, json.dumps(resp).encode("utf-8")

            with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
                parsed, toks = client.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA)

            self.assertNotIn("response_format", captured)
            self.assertNotIn("chat_template_kwargs", captured)
            self.assertEqual(captured["reasoning_effort"], level)
            self.assertEqual(toks, (20, 30, 15))
            self.assertEqual(parsed["translations"][0]["zh"], "译文")

        # Server rejecting reasoning_effort on low -> falls back to chat_template_kwargs={"enable_thinking": True}
        client_fb = gbt.LocalLLMClient(model="qwen4-35b-a3b", thinking="low")
        fb_payloads = []

        def fake_http_reject_effort(url, method="GET", headers=None, data=None, timeout=600):
            p = json.loads(data.decode("utf-8"))
            fb_payloads.append(p)
            if "reasoning_effort" in p:
                raise RuntimeError("HTTP 400 on POST: unknown field reasoning_effort")
            resp = {
                "choices": [{"message": {"content": '{"translations": [{"id": 0, "zh": "兼容"}]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_reject_effort):
            parsed_fb, _ = client_fb.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA)

        self.assertEqual(parsed_fb["translations"][0]["zh"], "兼容")
        self.assertEqual(len(fb_payloads), 2)
        self.assertEqual(fb_payloads[0]["reasoning_effort"], "low")
        self.assertEqual(fb_payloads[1]["chat_template_kwargs"], {"enable_thinking": True})

        # server mode sends neither reasoning_effort nor chat_template_kwargs
        client_srv = gbt.LocalLLMClient(model="qwen4-35b-a3b", thinking="server")
        srv_payload = {}

        def fake_http_srv(url, method="GET", headers=None, data=None, timeout=600):
            srv_payload.update(json.loads(data.decode("utf-8")))
            resp = {"choices": [{"message": {"content": '{"translations": [{"id": 0, "zh": "ok"}]}'}}], "usage": {}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_srv):
            client_srv.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA)

        self.assertNotIn("reasoning_effort", srv_payload)
        self.assertNotIn("chat_template_kwargs", srv_payload)

    def test_forced_thinking_model_skips_response_format_and_whitespace_downgrades(self):
        # 1. Known forced-thinking model (muse-glimmer) clamps thinking="off" -> "low", skips response_format & enable_thinking
        glimmer = gbt.LocalLLMClient(model="muse-glimmer-1.5-uncensored", thinking="off")
        self.assertEqual(glimmer.thinking, "low")
        self.assertTrue(glimmer.thinking_enabled)
        self.assertEqual(glimmer._response_format_mode, "none")
        glimmer_payloads = []

        def fake_glimmer(url, method="GET", headers=None, data=None, timeout=600):
            glimmer_payloads.append(json.loads(data.decode("utf-8")))
            resp = {
                "choices": [{
                    "message": {
                        "content": '{"translations": [{"id": 0, "zh": "偷渡"}]}',
                        "reasoning": "Japanese -> Chinese...",
                    }
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 40},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_glimmer):
            parsed, _ = glimmer.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA)

        self.assertEqual(parsed["translations"][0]["zh"], "偷渡")
        self.assertEqual(len(glimmer_payloads), 1)
        self.assertNotIn("response_format", glimmer_payloads[0])
        self.assertNotIn("chat_template_kwargs", glimmer_payloads[0])
        self.assertEqual(glimmer_payloads[0]["reasoning_effort"], "low")

        # 2. Unknown forced-thinking server returning HTTP 200 whitespace under json_schema auto-downgrades immediately
        generic = gbt.LocalLLMClient(model="custom-forced-thinker", thinking="off")
        self.assertEqual(generic._response_format_mode, "json_schema")
        generic_payloads = []

        def fake_whitespace_then_ok(url, method="GET", headers=None, data=None, timeout=600):
            p = json.loads(data.decode("utf-8"))
            generic_payloads.append(p)
            if "response_format" in p:
                resp = {
                    "choices": [{"finish_reason": "length", "message": {"content": "\n" + " " * 200}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 256},
                }
            else:
                resp = {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"translations": [{"id": 0, "zh": "恢复成功"}]}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 25},
                }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_whitespace_then_ok):
            parsed2, _ = generic.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA)

        self.assertEqual(parsed2["translations"][0]["zh"], "恢复成功")
        self.assertEqual(len(generic_payloads), 2)
        self.assertIn("response_format", generic_payloads[0])
        self.assertNotIn("response_format", generic_payloads[1])
        self.assertEqual(generic._response_format_mode, "none")

        # 3. msg.reasoning (without reasoning_content) with empty content under rf_mode="none" reports truncation
        trunc_client = gbt.LocalLLMClient(model="muse-glimmer-1.5-uncensored", thinking="low")

        def fake_reasoning_trunc(url, method="GET", headers=None, data=None, timeout=600):
            resp = {
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "still thinking..."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 256},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_reasoning_trunc):
            with self.assertRaises(RuntimeError) as ctx:
                trunc_client.call_json("sys", "usr", json_schema=gbt.LOCAL_TRANSLATE_SCHEMA, max_retries=0)
        self.assertIn("truncated inside <think>", str(ctx.exception))


class TestContextBudgetAndKvCache(unittest.TestCase):
    def test_kv_cache_glossary_prefix_and_oversized_fallback(self):
        small_glossary = [("伊丹耀司", "伊丹耀司", "男主"), ("ロゥリィ", "萝莉", "神官")]
        sys_prompt, in_sys = gbt._build_local_system_with_glossary(gbt.SYSTEM_INSTRUCTION, small_glossary, 100000)
        self.assertTrue(in_sys)
        self.assertIn("伊丹耀司 -> 伊丹耀司", sys_prompt)

        huge_glossary = [(f"用語{i}", f"术语{i}", "备注" * 20) for i in range(600)]
        sys_prompt2, in_sys2 = gbt._build_local_system_with_glossary(gbt.SYSTEM_INSTRUCTION, huge_glossary, 100000)
        self.assertFalse(in_sys2)
        self.assertEqual(sys_prompt2, gbt.SYSTEM_INSTRUCTION)

    def test_fit_local_prompt_budget_trims_oldest_context(self):
        ctx_lines = [f"OLD_{i}:" + ("あ" * 400) for i in range(10)]
        items_block = "【待翻译正文】\n" + json.dumps([{"id": 0, "jp": "短い文"}], ensure_ascii=False)
        user_prompt, eff_max_tok, est_prompt_tok = gbt._fit_local_prompt_budget(
            system_prompt="sys",
            matched_terms=[],
            ctx_lines=ctx_lines,
            items_block=items_block,
            context_length=4096,
            max_tokens=16384,
            ctx_header="【前文参考】",
        )
        self.assertNotIn("OLD_0:", user_prompt)
        self.assertIn("短い文", user_prompt)
        self.assertLessEqual(est_prompt_tok + eff_max_tok, int(4096 * 0.95) + 32)
        self.assertGreaterEqual(eff_max_tok, 512)


class TestRunLocalTranslate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.gt_in = self.tmp / "gt_input"
        self.gt_out = self.tmp / "gt_output"
        self.state_file = self.tmp / "batch_state.json"
        self.gt_in.mkdir(parents=True)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sequential_bilingual_context_and_checkpoint_resume(self):
        (self.gt_in / "part_001.json").write_text(
            json.dumps([{"message": "「行くぞ」"}, {"message": "伊丹は走った。"}], ensure_ascii=False),
            encoding="utf-8",
        )
        (self.gt_in / "part_002.json").write_text(
            json.dumps([{"message": "「待ってくれ」"}, {"message": "空が暗くなった。"}], ensure_ascii=False),
            encoding="utf-8",
        )
        glossary = [("伊丹", "伊丹", "主角")]
        client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)

        prompts_seen = []
        call_count = 0

        def fake_http(url, method="GET", headers=None, data=None, timeout=600):
            nonlocal call_count
            call_count += 1
            payload = json.loads(data.decode("utf-8"))
            prompts_seen.append(payload)
            if call_count == 2:
                raise RuntimeError("Simulated crash on second chunk")
            user_text = payload["messages"][1]["content"]
            items_json = json.loads(user_text.split("【待翻译正文 Items（请逐条翻译并按 id 原样返回）】\n", 1)[1])
            out = [{"id": it["id"], "zh": f"译_{it['jp']}"} for it in items_json]
            resp = {
                "choices": [{"message": {"content": json.dumps({"translations": out}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        # Simulate failure on part_001 chunk 1 (part_001 chunk 0 succeeded and is cached)
        with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
            first_summary = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=glossary,
                client=client,
                chunk_size=1,
                context_num=2,
                workers=1,
            )

        self.assertEqual(len(first_summary["failed_chunks"]), 1)
        self.assertFalse((self.gt_out / "part_001.json").exists())
        self.assertTrue((self.gt_out / "part_002.json").is_file())
        self.assertTrue(self.state_file.is_file())
        saved_state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertIn("part_001.json::0", saved_state["completed_chunks"])
        self.assertNotIn("part_001.json::1", saved_state["completed_chunks"])

        # Dry run must NOT wipe checkpoint or call HTTP
        with mock.patch.object(gbt, "_http_request", side_effect=AssertionError("dry-run should not call HTTP")):
            dry_summary = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=glossary,
                client=client,
                chunk_size=1,
                context_num=2,
                dry_run=True,
            )
        self.assertEqual(dry_summary["total_chunks"], 2)  # part_001 only (part_002 already finished)
        saved_after_dry = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertIn("part_001.json::0", saved_after_dry["completed_chunks"])

        # Resume: part_001.json::0 is skipped via checkpoint, part_002 is skipped via gt_output, only part_001.json::1 runs
        resumed_prompts = []

        def fake_http_resume(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            resumed_prompts.append(payload)
            user_text = payload["messages"][1]["content"]
            items_json = json.loads(user_text.split("【待翻译正文 Items（请逐条翻译并按 id 原样返回）】\n", 1)[1])
            out = [{"id": it["id"], "zh": f"译_{it['jp']}"} for it in items_json]
            resp = {
                "choices": [{"message": {"content": json.dumps({"translations": out}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 35},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_resume):
            summary = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=glossary,
                client=client,
                chunk_size=1,
                context_num=2,
                workers=1,
            )

        self.assertEqual(len(resumed_prompts), 1)
        # Bilingual sliding context propagated from cached part_001::0 into part_001::1
        self.assertIn("JP: 「行くぞ」\nZH: 译_「行くぞ」", resumed_prompts[0]["messages"][1]["content"])
        self.assertEqual(summary["written_files"], 1)
        self.assertEqual(summary["skipped_files"], 1)
        self.assertEqual(summary["translated_paras"], 2)
        p1_out = json.loads((self.gt_out / "part_001.json").read_text(encoding="utf-8"))
        self.assertEqual([x["message"] for x in p1_out], ["译_「行くぞ」", "译_伊丹は走った。"])

    def test_missing_id_mini_retry_and_bisect_fallback(self):
        (self.gt_in / "part_001.json").write_text(
            json.dumps([{"message": "A"}, {"message": "B"}, {"message": "C"}, {"message": "D"}], ensure_ascii=False),
            encoding="utf-8",
        )
        client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)

        # Case 1: missing 1 of 4 -> targeted mini-retry
        calls = []

        def fake_http_missing(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            calls.append(user_text)
            if len(calls) == 1:
                # Omit id=2
                out = [{"id": 0, "zh": "Z0"}, {"id": 1, "zh": "Z1"}, {"id": 3, "zh": "Z3"}]
            else:
                # Mini retry asks only for id=2
                self.assertIn("待补全漏翻条目", user_text)
                out = [{"id": 2, "zh": "Z2"}]
            resp = {"choices": [{"message": {"content": json.dumps({"translations": out})}}], "usage": {}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_missing):
            summary = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=[],
                client=client,
                chunk_size=4,
                context_num=2,
                force=True,
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(summary["translated_paras"], 4)
        p1 = json.loads((self.gt_out / "part_001.json").read_text(encoding="utf-8"))
        self.assertEqual([x["message"] for x in p1], ["Z0", "Z1", "Z2", "Z3"])

        # Case 2: unparseable 4-item chunk triggers bisect into [A, B] and [C, D]
        bisect_calls = []

        def fake_http_bisect(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            items_json = json.loads(user_text.split("】\n")[-1])
            bisect_calls.append(len(items_json))
            if len(items_json) == 4:
                # Return invalid JSON repeatedly to exhaust parse retries on 4-item chunk
                resp = {"choices": [{"message": {"content": "NOT_JSON"}}], "usage": {}}
                return 200, {}, json.dumps(resp).encode("utf-8")
            out = [{"id": it["id"], "zh": f"BI_{it['jp']}"} for it in items_json]
            resp = {"choices": [{"message": {"content": json.dumps({"translations": out})}}], "usage": {}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_bisect), mock.patch("time.sleep"):
            summary2 = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=[],
                client=client,
                chunk_size=4,
                context_num=2,
                force=True,
            )
        self.assertIn(2, bisect_calls)
        self.assertEqual(summary2["translated_paras"], 4)
        p1_b = json.loads((self.gt_out / "part_001.json").read_text(encoding="utf-8"))
        self.assertEqual([x["message"] for x in p1_b], ["BI_A", "BI_B", "BI_C", "BI_D"])

    def test_concurrent_workers_two(self):
        for i in range(1, 3):
            (self.gt_in / f"part_00{i}.json").write_text(
                json.dumps([{"message": f"文{i}_1"}, {"message": f"文{i}_2"}], ensure_ascii=False),
                encoding="utf-8",
            )
        client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)
        lock = threading.Lock()
        seen = []

        def fake_http(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            items_json = json.loads(user_text.split("】\n")[-1])
            with lock:
                seen.append(len(items_json))
            out = [{"id": it["id"], "zh": f"中_{it['jp']}"} for it in items_json]
            resp = {"choices": [{"message": {"content": json.dumps({"translations": out})}}], "usage": {"prompt_tokens": 30, "completion_tokens": 15}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
            summary = gbt.run_local_translate(
                gt_input_dir=self.gt_in,
                gt_output_dir=self.gt_out,
                state_file=self.state_file,
                glossary=[],
                client=client,
                chunk_size=1,
                context_num=2,
                workers=2,
            )
        self.assertEqual(summary["written_files"], 2)
        self.assertEqual(summary["translated_paras"], 4)
        self.assertEqual(len(seen), 4)


class TestLocalGendicAndReview(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_local_gendic_100k_auto_chunk_and_locked_entries(self):
        jp_txt = self.tmp / "book_jp_clean.txt"
        para = "ケミィはナスタ湾で伊丹耀司と話した。ケミーもいた。\n"
        # > 19,000 chars: fits in ONE 36,000-char chunk for 100k local context!
        full_text = (para * 5) + ("あ" * 19500) + "\n"
        jp_txt.write_text(full_text, encoding="utf-8")
        dict_path = self.tmp / "项目GPT字典.txt"
        dict_path.write_text("伊丹耀司\t伊丹耀司\t手动锁定男主\n", encoding="utf-8")
        gt_in = self.tmp / "gt_input"
        gt_in.mkdir()

        client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)
        stage1_count = 0
        stage2_count = 0

        def fake_http(url, method="GET", headers=None, data=None, timeout=600):
            nonlocal stage1_count, stage2_count
            payload = json.loads(data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            if "原文片段" in user_text:
                stage1_count += 1
                entries = [
                    {"jp": "ケミィ", "zh": "凯米", "category": "人名", "note": "女性，人鱼"},
                    {"jp": "ケミー", "zh": "凯蜜", "category": "人名", "note": "人鱼"},
                    {"jp": "ナスタ湾", "zh": "纳斯塔湾", "category": "地名", "note": "海湾"},
                    {"jp": "不存在幻觉词", "zh": "幻觉", "category": "术语", "note": "drop"},
                ]
            else:
                stage2_count += 1
                s2_json = json.loads(user_text.split("】\n", 1)[1])
                c_jps = {c["jp"] for c in s2_json["candidates"]}
                self.assertNotIn("不存在幻觉词", c_jps)
                entries = [
                    {"jp": "ケミィ", "zh": "凯米", "category": "人名", "note": "女性，人鱼族"},
                    {"jp": "ケミー", "zh": "凯米", "category": "人名", "note": "同ケミィ"},
                    {"jp": "ナスタ湾", "zh": "纳斯塔湾", "category": "地名", "note": "海湾"},
                ]
            resp = {"choices": [{"message": {"content": json.dumps({"entries": entries}, ensure_ascii=False)}}], "usage": {"prompt_tokens": 500, "completion_tokens": 90}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
            res = gbt.run_gendic(
                jp_txt_path=jp_txt,
                gt_input_dir=gt_in,
                dict_path=dict_path,
                model="qwen4-35b-a3b",
                thinking_level="off",
                api_key="",
                chunk_chars=0,
                workers=1,
                local_client=client,
            )

        # Auto 36,000 chunk size handles ~19.6k chars in 1 Stage 1 call + 1 Stage 2 call
        self.assertEqual(stage1_count, 1)
        self.assertEqual(stage2_count, 1)
        self.assertEqual(res["preserved"], 1)
        written = dict_path.read_text(encoding="utf-8")
        self.assertIn("伊丹耀司\t伊丹耀司\t手动锁定男主", written)
        self.assertIn("ケミー\t凯米\t", written)
        self.assertNotIn("不存在幻觉词", written)

    def test_local_review_bilingual_and_heading_preservation(self):
        rev_txt = self.tmp / "book.txt"
        bi_txt = self.tmp / "book_bilingual.txt"
        out_txt = self.tmp / "book_reviewed.txt"
        rep_log = self.tmp / "review_audit.log"
        state_file = self.tmp / "review_state.json"

        rev_txt.write_text("## 第一章 开端\n\u3000\u3000凯蜜走进了港口。\n【插画：001.png】\n", encoding="utf-8")
        bi_txt.write_text("JP: 第一章 始まり\nZH: ## 第一章 开端\nJP: ケミィは港へ入った。\nZH: 凯蜜走进了港口。\n", encoding="utf-8")

        client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)

        def fake_http(url, method="GET", headers=None, data=None, timeout=600):
            payload = json.loads(data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            items_json = json.loads(user_text.split("】\n", 1)[1])
            self.assertEqual(items_json[1]["jp"], "ケミィは港へ入った。")
            edits = [
                {"id": 0, "zh": "第一章 序幕", "reason": "微调标题"},
                {"id": 1, "zh": "凯米走进了港口。", "reason": "统一译名"},
            ]
            resp = {"choices": [{"message": {"content": json.dumps({"edits": edits}, ensure_ascii=False)}}], "usage": {"prompt_tokens": 80, "completion_tokens": 25}}
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http):
            res = gbt.run_local_review(
                review_txt_path=rev_txt,
                review_output_path=out_txt,
                review_report_path=rep_log,
                state_file=state_file,
                glossary=[("ケミィ", "凯米", "人鱼")],
                client=client,
                chunk_size=40,
            )

        self.assertEqual(res["edits_applied"], 2)
        out_lines = out_txt.read_text(encoding="utf-8").splitlines()
        self.assertEqual(out_lines[0], "## 第一章 序幕")
        self.assertEqual(out_lines[1], "\u3000\u3000凯米走进了港口。")
        self.assertEqual(out_lines[2], "【插画：001.png】")
        self.assertIn("统一译名", rep_log.read_text(encoding="utf-8"))

        # Dry-run should not overwrite review checkpoint or call HTTP
        with mock.patch.object(gbt, "_http_request", side_effect=AssertionError("review dry-run should not call HTTP")):
            dry_rev = gbt.run_local_review(
                review_txt_path=rev_txt,
                review_output_path=out_txt,
                review_report_path=rep_log,
                state_file=state_file,
                glossary=[("ケミィ", "凯米", "人鱼")],
                client=client,
                chunk_size=1,
                dry_run=True,
            )
        self.assertEqual(dry_rev["total_requests"], 2)

        # Resume from pre-populated review checkpoint skips chunk 0 and only runs chunk 1
        state_file.write_text(
            json.dumps({
                "kind": "local_review",
                "provider": "local",
                "review_txt_path": str(rev_txt),
                "completed_chunks": {
                    "review::0": [{"id": 0, "zh": "第一章 续篇", "reason": "断点复用"}]
                },
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        resumed_calls = []

        def fake_http_rev_resume(url, method="GET", headers=None, data=None, timeout=600):
            resumed_calls.append(1)
            resp = {
                "choices": [{"message": {"content": json.dumps({"edits": [{"id": 0, "zh": "凯米走向港口。", "reason": "润色"}]}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            }
            return 200, {}, json.dumps(resp).encode("utf-8")

        with mock.patch.object(gbt, "_http_request", side_effect=fake_http_rev_resume):
            res2 = gbt.run_local_review(
                review_txt_path=rev_txt,
                review_output_path=out_txt,
                review_report_path=rep_log,
                state_file=state_file,
                glossary=[("ケミィ", "凯米", "人鱼")],
                client=client,
                chunk_size=1,
            )
        self.assertEqual(len(resumed_calls), 1)
        self.assertEqual(res2["edits_applied"], 2)
        self.assertEqual(out_txt.read_text(encoding="utf-8").splitlines()[0], "## 第一章 续篇")


class TestGuiAppLocalLlm(unittest.TestCase):
    def test_allowed_setting_keys_include_local_fields(self):
        expected = {
            "batch_provider",
            "local_api_base",
            "local_model",
            "local_api_key",
            "local_context_length",
            "local_max_tokens",
            "local_thinking",
            "local_temperature",
            "local_presence_penalty",
            "local_workers",
            "local_timeout",
        }
        self.assertTrue(expected.issubset(gui_app.ALLOWED_SETTING_KEYS))

    def test_build_command_for_local_and_gemini_no_key_in_argv(self):
        cmd_local, _ = gui_app.build_command_for_action("gemini_batch", {
            "provider": "local",
            "mode": "run",
            "local_api_base": "http://192.168.50.166:8000/v1",
            "local_model": "qwen4-35b-a3b",
            "local_api_key": "secret-local-token",
            "api_key": "secret-gemini-token",
            "local_context_length": "100000",
            "local_max_tokens": "16384",
            "local_thinking": "off",
            "local_temperature": "0.3",
            "local_presence_penalty": "0.15",
            "local_workers": "1",
            "local_timeout": "600",
        })
        self.assertIn("--provider", cmd_local)
        self.assertEqual(cmd_local[cmd_local.index("--provider") + 1], "local")
        self.assertEqual(cmd_local[cmd_local.index("--model") + 1], "qwen4-35b-a3b")
        self.assertEqual(cmd_local[cmd_local.index("--local-context-length") + 1], "100000")
        self.assertEqual(cmd_local[cmd_local.index("--local-thinking") + 1], "off")
        self.assertNotIn("--thinking-level", cmd_local)
        self.assertNotIn("--poll-interval", cmd_local)
        self.assertNotIn("secret-local-token", " ".join(cmd_local))
        self.assertNotIn("secret-gemini-token", " ".join(cmd_local))

        # Async Gemini-only modes must be rejected for local provider
        with self.assertRaises(ValueError):
            gui_app.build_command_for_action("gemini_batch", {"provider": "local", "mode": "submit"})
        with self.assertRaises(ValueError):
            gui_app.build_command_for_action("gemini_batch", {"provider": "local", "mode": "review-status"})

        # Reasoning effort levels + legacy "on" -> "low" normalization
        for raw_val, exp_val in (
            ("off", "off"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("server", "server"),
            ("on", "low"),
        ):
            cmd_t, _ = gui_app.build_command_for_action("gemini_batch", {
                "provider": "local",
                "mode": "run",
                "local_thinking": raw_val,
            })
            self.assertEqual(cmd_t[cmd_t.index("--local-thinking") + 1], exp_val)

        # Backwards compatible Gemini default
        cmd_gem, _ = gui_app.build_command_for_action("gemini_batch", {"mode": "dry-run", "thinking_level": "medium"})
        self.assertEqual(cmd_gem[cmd_gem.index("--provider") + 1], "gemini")
        self.assertEqual(cmd_gem[cmd_gem.index("--model") + 1], "gemini-4-helium")
        self.assertEqual(cmd_gem[cmd_gem.index("--thinking-level") + 1], "medium")
        self.assertIn("--poll-interval", cmd_gem)

        cmd_gem_explicit, _ = gui_app.build_command_for_action("gemini_batch", {"mode": "dry-run", "model": "gemini-4-helium"})
        self.assertEqual(cmd_gem_explicit[cmd_gem_explicit.index("--model") + 1], "gemini-4-helium")

    def test_worker_defaults_clamp_and_html_page(self):
        # gemini_batch local: --local-workers defaults to 4, clamped to >= 1
        for params, expected in (
            ({"provider": "local", "mode": "run"}, "4"),
            ({"provider": "local", "mode": "run", "local_workers": "4"}, "4"),
            ({"provider": "local", "mode": "run", "local_workers": "1"}, "1"),
            ({"provider": "local", "mode": "run", "local_workers": "0"}, "1"),
            ({"provider": "local", "mode": "run", "local_workers": "-2"}, "1"),
        ):
            cmd, _ = gui_app.build_command_for_action("gemini_batch", params)
            self.assertEqual(cmd[cmd.index("--local-workers") + 1], expected)

        # ocr: --workers defaults to 4, clamped to >= 1
        for params, expected in (
            ({}, "4"),
            ({"workers": "2"}, "2"),
            ({"workers": "0"}, "1"),
        ):
            cmd, _ = gui_app.build_command_for_action("ocr", params)
            self.assertEqual(cmd[cmd.index("--workers") + 1], expected)

        # HTML_PAGE inputs default to 4
        self.assertRegex(gui_app.HTML_PAGE, r'id="local_workers"\s+value="4"')
        self.assertRegex(gui_app.HTML_PAGE, r'id="ocr_workers"\s+value="4"')

    def test_fetch_local_models_openai_and_ollama(self):
        with self.assertRaises(ValueError):
            gui_app.fetch_local_models("file:///etc/passwd")

        class _FakeResp:
            def __init__(self, payload):
                self._data = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp({"data": [{"id": "qwen4-35b-a3b"}, {"id": "qwen4-35b-a3b"}]})) as m_open:
            models = gui_app.fetch_local_models("http://127.0.0.1:8080/v1", "sk-test")
            self.assertEqual(models, ["qwen4-35b-a3b"])
            req_arg = m_open.call_args[0][0]
            self.assertEqual(req_arg.full_url, "http://127.0.0.1:8080/v1/models")
            self.assertEqual(req_arg.get_header("Authorization"), "Bearer sk-test")

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp({"models": [{"name": "qwen4:35b-a3b"}]})):
            models2 = gui_app.fetch_local_models("http://127.0.0.1:11434")
            self.assertEqual(models2, ["qwen4:35b-a3b"])

    def test_fetch_gemini_models_and_helium_ui(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            with self.assertRaises(ValueError):
                gui_app.fetch_gemini_models("")

        class _FakeResp:
            def __init__(self, payload):
                self._data = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        page1 = {
            "models": [
                {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemma-3-27b-it", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-helium", "supportedGenerationMethods": ["generateContent", "batchGenerateContent"]},
                {"name": "models/gemini-4-helium", "supportedGenerationMethods": ["generateContent"]},
            ],
            "nextPageToken": "tok-page-2",
        }
        page2 = {
            "models": [
                {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/imagen-4.0", "supportedGenerationMethods": ["predict"]},
            ],
        }

        with mock.patch("urllib.request.urlopen", side_effect=[_FakeResp(page1), _FakeResp(page2)]) as m_open:
            models = gui_app.fetch_gemini_models("test-gem-key")
            self.assertEqual(models, ["gemini-4-helium", "gemini-3.8-flash", "gemma-3-27b-it"])
            self.assertEqual(m_open.call_count, 2)
            req1 = m_open.call_args_list[0][0][0]
            req2 = m_open.call_args_list[1][0][0]
            self.assertIn("/v1beta/models?", req1.full_url)
            self.assertEqual(req1.get_header("X-goog-api-key"), "test-gem-key")
            self.assertIn("pageToken=tok-page-2", req2.full_url)

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "env-gem-key"}):
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp({"models": [{"name": "models/gemini-4-helium"}]})) as m_open:
                models_env = gui_app.fetch_gemini_models("")
                self.assertEqual(models_env, ["gemini-4-helium"])
                self.assertEqual(m_open.call_args[0][0].get_header("X-goog-api-key"), "env-gem-key")

        # UI contains helium preset and fetch button
        self.assertIn('value="gemini-4-helium"', gui_app.HTML_PAGE)
        self.assertNotIn('value="gemini-4-hydrogen"', gui_app.HTML_PAGE)
        self.assertIn('onclick="fetchGeminiModels()"', gui_app.HTML_PAGE)
        self.assertIn("gemini-4-helium", gbt.BATCH_PRICING_PER_1M)
        self.assertNotIn("gemini-4-hydrogen", gbt.BATCH_PRICING_PER_1M)


class TestTargetLanguageSelection(unittest.TestCase):
    def test_normalize_source_and_target_lang(self):
        self.assertEqual(gbt.normalize_source_lang(None), "auto")
        self.assertEqual(gbt.normalize_source_lang(""), "auto")
        self.assertEqual(gbt.normalize_source_lang("auto"), "auto")
        self.assertEqual(gbt.normalize_source_lang("en-US"), "en")
        self.assertEqual(gbt.normalize_source_lang("zh_cn"), "zh-CN")
        self.assertEqual(gbt.normalize_source_lang("Italian"), "Italian")

        self.assertEqual(gbt.normalize_target_lang(None), "zh-CN")
        self.assertEqual(gbt.normalize_target_lang(""), "zh-CN")
        self.assertEqual(gbt.normalize_target_lang("en-US"), "en")
        self.assertEqual(gbt.normalize_target_lang("zh_tw"), "zh-TW")
        self.assertEqual(gbt.normalize_target_lang("kr"), "ko")
        self.assertEqual(gbt.normalize_target_lang("Portuguese"), "Portuguese")

    def test_translation_prompts_general_and_multilang(self):
        self.assertEqual(gbt.get_translation_system_instruction("zh-CN"), gbt.SYSTEM_INSTRUCTION)
        for src, tgt, expected_tokens in (
            ("en", "zh-CN", ("English", "简体中文")),
            ("zh-CN", "en", ("Simplified Chinese", "English", '"zh"')),
            ("en", "ja", ("English", "Japanese", '"zh"')),
            ("ko", "fr", ("Korean", "French", '"zh"')),
            ("auto", "de", ("German", '"zh"')),
            ("auto", "zh-TW", ("繁體中文",)),
        ):
            prompt = gbt.get_translation_system_instruction(tgt, src)
            for tok in expected_tokens:
                self.assertIn(tok, prompt)
            self.assertNotIn("轻小说", prompt)
            self.assertNotIn("輕小說", prompt)
            self.assertNotIn("light-novel", prompt.lower())
            self.assertNotIn("light novel", prompt.lower())

    def test_review_and_gendic_prompts_general_and_multilang(self):
        en_review = gbt.get_review_system_instruction("en", "zh-CN")
        self.assertIn("English", en_review)
        self.assertIn("Simplified Chinese", en_review)
        self.assertIn('"zh"', en_review)
        self.assertIn("translationese", en_review.lower())
        self.assertNotIn("light-novel", en_review.lower())
        self.assertIn("翻译腔", gbt.REVIEW_SYSTEM_INSTRUCTION)
        self.assertIn("翻译腔", gbt.get_review_system_instruction("zh-CN", "ja"))
        self.assertIn("翻譯腔", gbt.get_review_system_instruction("zh-TW", "ja"))
        self.assertNotIn("轻小说", gbt.REVIEW_SYSTEM_INSTRUCTION)

        s1, s2, ls1, ls2 = gbt.get_gendic_prompts("fr", "ko")
        for text in (s1, s2, ls1, ls2):
            self.assertIn("French", text)
            self.assertNotIn("light-novel", text.lower())
        for text in (s1, ls1):
            self.assertIn("Korean", text)
        for text in (s1, s2, ls1):
            self.assertIn("zh", text)
        for cat in gbt.GENDIC_CATEGORIES:
            self.assertIn(cat, s1)
            self.assertIn(cat, s2)
        self.assertNotIn("轻小说", gbt.GENDIC_STAGE1_PROMPT)
        self.assertNotIn("轻小说", gbt.GENDIC_STAGE2_PROMPT)

    def test_build_batch_and_review_requests_include_source_and_target_lang(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gt_in = t / "gt_input"
            gt_out = t / "gt_output"
            gt_in.mkdir()
            gt_out.mkdir()
            (gt_in / "part_001.json").write_text(
                json.dumps([{"message": "Hello world"}], ensure_ascii=False),
                encoding="utf-8",
            )
            reqs, meta = gbt.build_batch_requests(
                gt_input_dir=gt_in,
                gt_output_dir=gt_out,
                glossary=[],
                model="gemini-4-helium",
                thinking_level="low",
                chunk_size=10,
                context_num=2,
                limit_files=0,
                force=True,
                target_lang="ja",
                source_lang="en-US",
            )
            self.assertEqual(meta["source_lang"], "en")
            self.assertEqual(meta["target_lang"], "ja")
            sys_text = reqs[0]["request"]["systemInstruction"]["parts"][0]["text"]
            self.assertIn("English", sys_text)
            self.assertIn("Japanese", sys_text)

            rev_txt = t / "book_en.txt"
            rev_txt.write_text("Hello world.\n", encoding="utf-8")
            r_reqs, r_meta = gbt.build_review_batch_requests(
                review_txt_path=rev_txt,
                review_output_path=t / "book_en_reviewed.txt",
                review_report_path=t / "review.log",
                glossary=[],
                model="gemini-4-helium",
                thinking_level="low",
                chunk_size=10,
                context_num=2,
                target_lang="en",
                source_lang="fr",
            )
            self.assertEqual(r_meta["source_lang"], "fr")
            self.assertEqual(r_meta["target_lang"], "en")
            r_sys = r_reqs[0]["request"]["systemInstruction"]["parts"][0]["text"]
            self.assertIn("French", r_sys)
            self.assertIn("English", r_sys)

    def test_run_local_translate_uses_source_and_target_lang_system_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gt_in = t / "gt_input"
            gt_out = t / "gt_output"
            gt_in.mkdir()
            gt_out.mkdir()
            (gt_in / "part_001.json").write_text(
                json.dumps([{"message": "Bonjour"}], ensure_ascii=False),
                encoding="utf-8",
            )
            client = gbt.LocalLLMClient(model="qwen4-35b-a3b", context_length=100000)
            captured: list[str] = []

            def fake_call_json(**kwargs):
                captured.append(kwargs["system_prompt"])
                return {"translations": [{"id": 0, "zh": "Hello."}]}, (10, 5, 0)

            with mock.patch.object(client, "call_json", side_effect=fake_call_json):
                gbt.run_local_translate(
                    gt_input_dir=gt_in,
                    gt_output_dir=gt_out,
                    state_file=t / "state.json",
                    glossary=[],
                    client=client,
                    chunk_size=10,
                    context_num=2,
                    force=True,
                    workers=1,
                    target_lang="en",
                    source_lang="fr",
                )
            self.assertTrue(captured)
            self.assertIn("French", captured[0])
            self.assertIn("English", captured[0])
            state = json.loads((t / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["source_lang"], "fr")
            self.assertEqual(state["target_lang"], "en")
            out_items = json.loads((gt_out / "part_001.json").read_text(encoding="utf-8"))
            self.assertEqual(out_items[0]["message"], "Hello.")

    def test_ocr_prompts_and_epub_lang_metadata(self):
        import zipfile
        import ocr_extract
        import txt_to_epub

        auto_sys, auto_usr = ocr_extract.get_ocr_prompts("auto")
        self.assertNotIn("light-novel", auto_sys.lower())
        self.assertNotIn("轻小说", auto_usr)
        self.assertNotIn("日文", auto_usr)

        en_sys, en_usr = ocr_extract.get_ocr_prompts("en")
        self.assertIn("en", en_sys)
        self.assertIn("en", en_usr)

        with tempfile.TemporaryDirectory() as tmp:
            epub_path = Path(tmp) / "sample_en.epub"
            chapters = [{"title": "Chapter 1", "level": 1, "elements": [{"type": "text", "raw_text": "Hello world."}]}]
            txt_to_epub.build_epub(epub_path, "Sample Book", "Author", chapters, None, None, lang="en")
            with zipfile.ZipFile(epub_path, "r") as zf:
                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                ch = zf.read("OEBPS/chap_001.xhtml").decode("utf-8")
            self.assertIn("<dc:language>en</dc:language>", opf)
            self.assertIn('xml:lang="en"', opf)
            self.assertIn('lang="en"', ch)

    def test_gui_source_and_target_lang_wiring(self):
        self.assertIn("batch_source_lang", gui_app.ALLOWED_SETTING_KEYS)
        self.assertIn("batch_target_lang", gui_app.ALLOWED_SETTING_KEYS)
        self.assertIn('id="batch_source_lang"', gui_app.HTML_PAGE)
        self.assertIn('id="batch_target_lang"', gui_app.HTML_PAGE)
        self.assertIn('"batch_source_lang"', gui_app.HTML_PAGE)
        self.assertIn('"batch_target_lang"', gui_app.HTML_PAGE)

        cmd_default, _ = gui_app.build_command_for_action("gemini_batch", {"mode": "dry-run"})
        self.assertEqual(cmd_default[cmd_default.index("--source-lang") + 1], "auto")
        self.assertEqual(cmd_default[cmd_default.index("--target-lang") + 1], "zh-CN")

        cmd_pair, _ = gui_app.build_command_for_action(
            "gemini_batch", {"mode": "dry-run", "source_lang": "en", "target_lang": "fr"}
        )
        self.assertEqual(cmd_pair[cmd_pair.index("--source-lang") + 1], "en")
        self.assertEqual(cmd_pair[cmd_pair.index("--target-lang") + 1], "fr")

        cmd_ocr, _ = gui_app.build_command_for_action("ocr", {"source_lang": "ko"})
        self.assertEqual(cmd_ocr[cmd_ocr.index("--source-lang") + 1], "ko")

        cmd_rec, _ = gui_app.build_command_for_action("from_galtransl", {"lang": "es"})
        self.assertEqual(cmd_rec[cmd_rec.index("--lang") + 1], "es")

        cmd_epub, _ = gui_app.build_command_for_action("txt_to_epub", {"input_txt": "work/book.txt", "lang": "de"})
        self.assertEqual(cmd_epub[cmd_epub.index("--lang") + 1], "de")


if __name__ == "__main__":
    unittest.main()
