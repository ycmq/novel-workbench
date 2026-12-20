#!/usr/bin/env python3
"""
Batch translate BookWalker Japanese novel screenshots using llama.cpp (llama-server)
with a Vision-Language model (e.g. Qwen3-VL).

Pipeline:
  1. OCR stage: extract clean Japanese body text per page (with checkpoint resume)
  2. Translate stage: translate multi-page chunks with optional glossary (with resume)
  3. Export stage: output clean Chinese Markdown (and optional bilingual Markdown)
"""

import argparse
import base64
import json
import mimetypes
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from PIL import Image
    import io
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


OCR_SYSTEM_PROMPT = (
    "You are an expert Japanese light-novel OCR engine. "
    "Extract only the main Japanese body text from the page image."
)

OCR_USER_PROMPT = """请严格按日文竖排（从右到左、从上到下）的阅读顺序提取图中的正文日文，要求：
1. 忽略页眉书名、页码以及汉字旁边的振假名（注音ルビ）。
2. 自动拼接被排版断行截断的词语，保留正常的段落换行与对话引号（「」『』）。
3. 只输出提取出的纯日文正文，不要加任何解释、标题或 Markdown 代码块。
4. 如果整页是纯插画（或几乎没有正文），请只输出：[ILLUSTRATION]"""


def encode_image_data_uri(image_path: Path, max_side: int = 0) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        mime = "image/png"

    if HAS_PIL and max_side > 0:
        with Image.open(image_path) as img:
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"

    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def call_llama_server(
    api_base: str,
    model: str,
    messages: list,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    api_key: str = "",
    timeout: int = 300,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from llama-server: {err_text}") from e

    content = body["choices"][0]["message"]["content"]
    # Strip <think>...</think> blocks if reasoning mode is enabled
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def run_ocr(args, images: list[Path], ocr_cache_path: Path) -> dict:
    ocr_data = load_json(ocr_cache_path, {})
    total = len(images)

    for idx, img_path in enumerate(images, start=1):
        key = img_path.name
        if key in ocr_data and not args.force_ocr:
            continue

        print(f"[OCR {idx}/{total}] {key} ...", flush=True)
        t0 = time.time()
        data_uri = encode_image_data_uri(img_path, max_side=args.max_image_side)
        messages = [
            {"role": "system", "content": OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]
        text = call_llama_server(
            api_base=args.api_base,
            model=args.model,
            messages=messages,
            temperature=0.1,
            max_tokens=4096,
            api_key=args.api_key,
        )
        ocr_data[key] = text
        save_json(ocr_cache_path, ocr_data)
        print(f"  done in {time.time() - t0:.1f}s ({len(text)} chars)", flush=True)

    return ocr_data


def build_chunks(images: list[Path], ocr_data: dict, chunk_pages: int) -> list[dict]:
    chunks = []
    buf_pages = []
    for img_path in images:
        key = img_path.name
        text = ocr_data.get(key, "").strip()
        if not text or text == "[ILLUSTRATION]":
            if buf_pages:
                chunks.append({"type": "text", "pages": buf_pages})
                buf_pages = []
            chunks.append({"type": "illustration", "page": key})
            continue

        buf_pages.append({"page": key, "text": text})
        if len(buf_pages) >= chunk_pages:
            chunks.append({"type": "text", "pages": buf_pages})
            buf_pages = []

    if buf_pages:
        chunks.append({"type": "text", "pages": buf_pages})
    return chunks


def run_translate(args, chunks: list[dict], trans_cache_path: Path) -> dict:
    trans_data = load_json(trans_cache_path, {})
    glossary_text = ""
    if args.glossary and Path(args.glossary).exists():
        glossary_text = Path(args.glossary).read_text(encoding="utf-8").strip()

    text_chunks = [c for c in chunks if c["type"] == "text"]
    total = len(text_chunks)
    prev_tail = ""

    for idx, chunk in enumerate(text_chunks, start=1):
        chunk_id = f"{chunk['pages'][0]['page']}..{chunk['pages'][-1]['page']}"
        if chunk_id in trans_data and not args.force_translate:
            prev_tail = trans_data[chunk_id][-400:]
            continue

        joined_jp = "\n\n".join(p["text"] for p in chunk["pages"])
        prompt_parts = [
            "请将以下日本轻小说正文翻译为流畅自然的简体中文。",
            "要求：",
            "1. 保持文学性与人物对话语气，不要机翻腔，不要漏译或擅自删改。",
            "2. 原文由 OCR 提取，若遇到极少数明显漏字、多余符号或跨页断句，请结合上下文自然衔接。",
            "3. 只输出中文译文，保留段落换行与对话引号，不要加任何说明或注释。",
        ]
        if glossary_text:
            prompt_parts.append(f"\n【专有名词与人名对照表】\n{glossary_text}")
        if prev_tail:
            prompt_parts.append(f"\n【上文末尾参考（仅用于保持人称与上下文衔接，勿重复翻译）】\n{prev_tail}")
        prompt_parts.append(f"\n【待翻译日文正文】\n{joined_jp}")

        print(f"[Translate {idx}/{total}] {chunk_id} ...", flush=True)
        t0 = time.time()
        messages = [
            {"role": "system", "content": "你是一名专业的日本轻小说汉化译者。"},
            {"role": "user", "content": "\n".join(prompt_parts)},
        ]
        zh_text = call_llama_server(
            api_base=args.api_base,
            model=args.model,
            messages=messages,
            temperature=0.3,
            max_tokens=6144,
            api_key=args.api_key,
        )
        trans_data[chunk_id] = zh_text
        save_json(trans_cache_path, trans_data)
        prev_tail = zh_text[-400:]
        print(f"  done in {time.time() - t0:.1f}s ({len(zh_text)} chars)", flush=True)

    return trans_data


def export_markdown(args, chunks: list[dict], trans_data: dict, input_dir: Path):
    out_zh = Path(args.output)
    out_zh.parent.mkdir(parents=True, exist_ok=True)

    zh_lines = []
    bi_lines = []

    for chunk in chunks:
        if chunk["type"] == "illustration":
            rel = Path(input_dir.name) / chunk["page"]
            zh_lines.append(f"![{chunk['page']}]({rel})\n")
            bi_lines.append(f"![{chunk['page']}]({rel})\n")
            continue

        chunk_id = f"{chunk['pages'][0]['page']}..{chunk['pages'][-1]['page']}"
        zh_text = trans_data.get(chunk_id, "").strip()
        zh_lines.append(zh_text + "\n")

        if args.bilingual:
            jp_text = "\n\n".join(p["text"] for p in chunk["pages"])
            bi_lines.append(f"<!-- {chunk_id} -->\n\n{jp_text}\n\n---\n\n{zh_text}\n")

    out_zh.write_text("\n".join(zh_lines), encoding="utf-8")
    print(f"Saved Chinese Markdown: {out_zh}")

    if args.bilingual:
        bi_path = out_zh.with_name(out_zh.stem + "_bilingual" + out_zh.suffix)
        bi_path.write_text("\n".join(bi_lines), encoding="utf-8")
        print(f"Saved Bilingual Markdown: {bi_path}")


def main():
    parser = argparse.ArgumentParser(description="Translate novel screenshots via llama.cpp server")
    parser.add_argument("--input-dir", default="output", help="Directory containing novel page images")
    parser.add_argument("--work-dir", default="novel_cache", help="Directory for OCR/translation checkpoints")
    parser.add_argument("--output", default="novel_zh.md", help="Output Chinese Markdown path")
    parser.add_argument("--api-base", default="http://127.0.0.1:8080/v1", help="llama-server OpenAI base URL")
    parser.add_argument("--model", default="qwen3-vl", help="Model name passed to llama-server")
    parser.add_argument("--api-key", default="", help="Optional API key")
    parser.add_argument("--chunk-pages", type=int, default=4, help="Pages per translation chunk")
    parser.add_argument("--max-image-side", type=int, default=0, help="Resize image max side if Pillow installed (0=off)")
    parser.add_argument("--glossary", default="", help="Optional glossary text file")
    parser.add_argument("--bilingual", action="store_true", help="Also export bilingual Markdown")
    parser.add_argument("--ocr-only", action="store_true", help="Only run OCR stage")
    parser.add_argument("--force-ocr", action="store_true", help="Re-run OCR ignoring cache")
    parser.add_argument("--force-translate", action="store_true", help="Re-run translation ignoring cache")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in exts], key=natural_key)
    if not images:
        print(f"No images found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    work_dir = Path(args.work_dir)
    ocr_cache = work_dir / "ocr.json"
    trans_cache = work_dir / "translated.json"

    ocr_data = run_ocr(args, images, ocr_cache)
    if args.ocr_only:
        print(f"OCR finished. Cache saved to {ocr_cache}")
        return

    chunks = build_chunks(images, ocr_data, args.chunk_pages)
    trans_data = run_translate(args, chunks, trans_cache)
    export_markdown(args, chunks, trans_data, input_dir)


if __name__ == "__main__":
    main()
