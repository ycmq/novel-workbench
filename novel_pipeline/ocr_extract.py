#!/usr/bin/env python3
"""
Stage 1: Batch OCR extraction for BookWalker Japanese light-novel screenshots.

Calls a local OpenAI-compatible vision endpoint (e.g. Qwen3.8-27B via llama.cpp / vLLM)
with thinking explicitly disabled, low temperature, and presence_penalty to prevent
repetition loops. Supports checkpoint resume and optional concurrency.
"""

import argparse
import base64
import concurrent.futures
import io
import json
import mimetypes
import re
import sys
import threading
import time
import urllib.error
import urllib.request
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
3. 按“逻辑自然段”输出，自动把同页内同一自然段的排版折行拼成一整行，保留段落之间的换行与原有引号/缩进。
4. 只输出原文正文，不要翻译、不要总结、不要加任何说明或 Markdown 代码块。
5. 插画与图表处理：
   - 如果整页是纯插画、空白页或整页地图/示意图（图内的地名、图例、编号说明不要当正文识别），请只输出：[ILLUSTRATION]
   - 如果页面同时包含正文和插画/图表（图文混排或双页半图半字），请按阅读顺序在正文对应位置单独输出一行：[ILLUSTRATION: x1, y1, x2, y2]，其中 x1, y1, x2, y2 为插画区域的归一化边界框坐标（0~1000 整数，左上角到右下角），不要把插画或图表内部的标注文字识别成正文。
   - 如果是带章节标题文字的扉页插画，先输出章节标题文字，再另起一行输出 [ILLUSTRATION: x1, y1, x2, y2]（整页扉页则直接输出 [ILLUSTRATION]）。"""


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

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
ILLUST_ONLY_LINE_RE = re.compile(
    r"^[\[\【]\s*ILLUSTRATION(?:\s*[:：]\s*[\[\(]?\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[,，]\s*\d+(?:\.\d+)?\s*[\]\)]?)?\s*[\]\】]$",
    flags=re.IGNORECASE,
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def is_pure_illustration_text(text: str) -> bool:
    """Return True iff the OCR output consists solely of one or more [ILLUSTRATION...] tags."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(bool(ILLUST_ONLY_LINE_RE.match(ln)) for ln in lines)


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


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
            img = img.convert("RGB")
            w, h = img.size
            top, bottom, left, right = crop_margins
            if any(m > 0 for m in crop_margins):
                x1 = int(w * left)
                y1 = int(h * top)
                x2 = int(w * (1.0 - right))
                y2 = int(h * (1.0 - bottom))
                if x2 > x1 and y2 > y1:
                    img = img.crop((x1, y1, x2, y2))
                    w, h = img.size
            if max_side > 0 and max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{b64}"

    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def clean_model_output(text: str) -> str:
    # Strip <think>...</think> if the backend still emits it
    text = THINK_TAG_RE.sub("", text)
    # Strip accidental markdown code fences
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip("\r\n")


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
    url = api_base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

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
        "presence_penalty": presence_penalty,
        "max_tokens": max_tokens,
    }
    if send_disable_thinking:
        # Compatible with vLLM and recent llama.cpp OpenAI-compatible servers
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response: {body}")
    content = choices[0].get("message", {}).get("content", "")
    return clean_model_output(content)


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


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Batch OCR book/document screenshots via an OpenAI-compatible vision endpoint."
    )
    parser.add_argument("--input-dir", default="../output", help="Directory containing screenshot images")
    parser.add_argument("--output", default="work/ocr_pages.json", help="Checkpoint & output JSON path")
    parser.add_argument("--api-base", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="qwen3.8-27b", help="Model name on llama.cpp / vLLM")
    parser.add_argument("--source-lang", default="auto", help="Source document language or 'auto' (default: auto)")
    parser.add_argument("--api-key", default="sk-local", help="API key if required by server")
    parser.add_argument("--temperature", type=float, default=0.15, help="Sampling temperature (0.1~0.3 recommended)")
    parser.add_argument("--presence-penalty", type=float, default=0.3, help="Presence penalty (0.2~0.5 recommended)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens per page")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="Max retries per page on transient failure")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (1 for llama.cpp single-slot; 2-4 for vLLM)")
    parser.add_argument("--crop", default="", help="Optional crop margins 'top,bottom,left,right' in 0..0.45 (requires Pillow)")
    parser.add_argument("--max-image-side", type=int, default=0, help="Optional max image side resize (requires Pillow, 0=off)")
    parser.add_argument("--no-chat-template-kwargs", action="store_true", help="Do not send chat_template_kwargs (if server rejects extra fields)")
    parser.add_argument("--force", action="store_true", help="Re-run OCR on all pages ignoring existing cache")
    parser.add_argument("--retry-failed", action="store_true", help="Only re-run pages previously marked failed or empty")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N pages (0 = all, useful for quick testing)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"[ERROR] Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    crop_margins = parse_crop_margins(args.crop)
    images = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=natural_key,
    )
    if not images:
        print(f"[ERROR] No images found in {input_dir}", file=sys.stderr)
        sys.exit(1)
    if args.limit > 0:
        images = images[: args.limit]

    out_path = Path(args.output)
    checkpoint = load_checkpoint(out_path)
    ocr_sys_prompt, ocr_user_prompt = get_ocr_prompts(args.source_lang)
    checkpoint["meta"] = {
        "input_dir": str(input_dir.resolve()),
        "model": args.model,
        "api_base": args.api_base,
        "source_lang": str(args.source_lang or "auto").strip() or "auto",
        "total_images": len(images),
        "page_order": [p.name for p in images],
        "crop_margins": list(crop_margins),
    }

    pending: list[tuple[int, Path]] = []
    for idx, img_path in enumerate(images, start=1):
        entry = checkpoint["pages"].get(img_path.name)
        if args.force or entry is None:
            pending.append((idx, img_path))
        elif args.retry_failed and (entry.get("status") != "ok" or not entry.get("text", "").strip()):
            pending.append((idx, img_path))

    print(
        f"[INFO] Found {len(images)} images, {len(images) - len(pending)} cached, "
        f"{len(pending)} to OCR (workers={args.workers}, disable_thinking={not args.no_chat_template_kwargs}).",
        flush=True,
    )
    if not pending:
        atomic_write_json(out_path, checkpoint)
        print(f"[INFO] Nothing to do. Output is up to date: {out_path}")
        return

    lock = threading.Lock()
    failed_pages: list[str] = []

    def process_one(item: tuple[int, Path]):
        idx, img_path = item
        key = img_path.name
        t0 = time.time()
        last_err = None

        for attempt in range(1, args.retries + 1):
            try:
                data_uri = encode_image_data_uri(
                    img_path,
                    crop_margins=crop_margins,
                    max_side=args.max_image_side,
                )
                text = call_vision_api(
                    api_base=args.api_base,
                    model=args.model,
                    data_uri=data_uri,
                    temperature=args.temperature,
                    presence_penalty=args.presence_penalty,
                    max_tokens=args.max_tokens,
                    api_key=args.api_key,
                    timeout=args.timeout,
                    send_disable_thinking=not args.no_chat_template_kwargs,
                    system_prompt=ocr_sys_prompt,
                    user_prompt=ocr_user_prompt,
                )
                elapsed = round(time.time() - t0, 2)
                is_illust = is_pure_illustration_text(text)
                with lock:
                    checkpoint["pages"][key] = {
                        "page": key,
                        "status": "ok",
                        "is_illustration": is_illust,
                        "text": text,
                        "elapsed_s": elapsed,
                    }
                    atomic_write_json(out_path, checkpoint)
                tag = "ILLUSTRATION" if is_illust else f"{len(text)} chars"
                print(f"[OK {idx}/{len(images)}] {key} ({elapsed}s, {tag})", flush=True)
                return
            except Exception as exc:
                last_err = str(exc)
                if attempt < args.retries:
                    wait_s = min(30, 2 ** attempt)
                    print(
                        f"[WARN {idx}/{len(images)}] {key} attempt {attempt}/{args.retries} failed: {last_err}; retrying in {wait_s}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)

        with lock:
            checkpoint["pages"][key] = {
                "page": key,
                "status": "error",
                "is_illustration": False,
                "text": "",
                "error": last_err,
            }
            atomic_write_json(out_path, checkpoint)
            failed_pages.append(key)
        print(f"[FAIL {idx}/{len(images)}] {key}: {last_err}", file=sys.stderr, flush=True)

    if args.workers <= 1:
        for item in pending:
            process_one(item)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(process_one, pending))

    print(f"[DONE] Saved OCR results to {out_path}", flush=True)
    if failed_pages:
        print(
            f"[WARN] {len(failed_pages)} pages failed: {', '.join(failed_pages)}. "
            "Re-run with --retry-failed to retry only failed pages.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
