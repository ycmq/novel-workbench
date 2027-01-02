#!/usr/bin/env python3
"""
Standalone Pure-Python Manga Localization Pipeline (Zero ComfyUI Required).

Stages:
  1. detect-ocr   : Detect speech bubbles & text masks (Hybrid RT-DETR+CTD / CTD / RT-DETR / YSGYolo / VLM)
                    and run bubble OCR (Local VLM batch / Gemini Vision / offline manga-ocr), saving
                    checkpoint to <work_dir>/manga_pages.json and exporting standard GalTransl JSONs
                    to <gt_input_dir>/manga_*.json for shared AI translation.
  2. import-trans : Merge translated bubbles from <gt_output_dir>/manga_*.json back into manga_pages.json
                    (preserving user-locked translations).
  3. inpaint      : Erase original text via LaMa / OpenCV / pure-PIL bubble_fill into <work_dir>/manga_clean/.
  4. typeset      : Render translated text via pure-PIL auto vertical/horizontal engine into <work_dir>/manga_typeset/.
  5. run-all      : Run detect-ocr -> inpaint -> import-trans -> typeset end-to-end with per-page checkpoints.

Also exposes fast single-page helpers for the GUI Visual Bubble Proofreading Studio:
  - inpaint_single_page / typeset_single_page / quick_ocr_page / quick_translate_page / save_page_mask_data_url
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import manga_core  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
_STOP_EVENT = threading.Event()


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _install_stop_handlers():
    def _handle(_sig, _frame):
        _STOP_EVENT.set()
        print("\n[MANGA] Stop signal received — finishing current page and saving checkpoint...", flush=True)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle)
            except Exception:
                pass


def checkpoint_path_for(work_dir: Path) -> Path:
    return work_dir / "manga_pages.json"


def load_manga_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "meta": {}, "pages": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("pages"), dict):
            data.setdefault("version", 1)
            data.setdefault("meta", {})
            return data
    except Exception:
        pass
    return {"version": 1, "meta": {}, "pages": {}}


def save_manga_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def list_source_manga_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        return []
    return sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_key(p.name),
    )


def _pil_to_jpeg_b64(pil_img: Any, max_side: int = 1280, quality: int = 86) -> tuple[str, str]:
    from PIL import Image

    rgb = pil_img.convert("RGB")
    if max_side > 0 and max(rgb.size) > max_side:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), resampling)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _extract_json_payload(raw_text: str) -> Any:
    s = str(raw_text or "").strip()
    if not s:
        return None
    # Strip <think>...</think> if present
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        for open_c, close_c in (("[", "]"), ("{", "}")):
            a = s.find(open_c)
            b = s.rfind(close_c)
            if a != -1 and b > a:
                try:
                    return json.loads(s[a : b + 1])
                except json.JSONDecodeError:
                    pass
    return None


def _resolve_openai_chat_url(api_base: str) -> str:
    base = (api_base or "http://127.0.0.1:8080/v1").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _normalize_thinking(raw: str | None, default: str = "low") -> str:
    val = str(raw or "").strip().lower()
    if val == "on":
        return "low"
    if val in ("off", "low", "medium", "high", "xhigh", "server"):
        return val
    return default


def _call_openai_vlm_json(
    api_base: str,
    model: str,
    api_key: str,
    content_parts: list[dict[str, Any]],
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 120.0,
    thinking: str = "low",
) -> str:
    url = _resolve_openai_chat_url(api_base)
    norm_thinking = _normalize_thinking(thinking, default="low")
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content_parts})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if norm_thinking == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif norm_thinking in ("low", "medium", "high", "xhigh"):
        payload["reasoning_effort"] = norm_thinking
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _send(body_dict: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body_dict).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    data: dict[str, Any] | None = None
    for _attempt in range(3):
        try:
            data = _send(payload)
            break
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code in (400, 422):
                err_low = err_body.lower()
                if "chat_template_kwargs" in payload and (
                    "chat_template_kwargs" in err_low or "enable_thinking" in err_low or "extra_forbidden" in err_low
                ):
                    payload.pop("chat_template_kwargs", None)
                    continue
                if "reasoning_effort" in payload and (
                    "reasoning_effort" in err_low or "reasoning" in err_low or "extra_forbidden" in err_low
                ):
                    payload.pop("reasoning_effort", None)
                    continue
            raise RuntimeError(f"VLM HTTP {exc.code} from {url} (model={model}): {err_body[:300]}") from exc
    if data is None:
        return ""

    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    if not content.strip() and msg.get("reasoning_content"):
        print(
            f"[MANGA][WARN] VLM (model={model}, thinking={norm_thinking}) returned empty `content` with "
            f"reasoning_content ({len(str(msg.get('reasoning_content')))} chars). Try increasing max_tokens or lowering thinking.",
            flush=True,
        )
    return content


def _parse_vlm_ocr_batch_output(raw: str, expected_count: int) -> list[str]:
    """Robustly parse VLM batch OCR response (JSON list, wrapped dict, numbered lines, or single plain text)."""
    out = [""] * expected_count
    if expected_count <= 0:
        return out
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.DOTALL).strip()
    if not cleaned:
        return out

    parsed = _extract_json_payload(cleaned)
    if isinstance(parsed, dict):
        # Accept {"texts": [...]}, {"bubbles": [...]}, {"ocr": [...]}, {"results": [...]}, or {"1": "...", "2": "..."}
        list_val = None
        for key in ("texts", "bubbles", "ocr", "results", "items", "lines"):
            if isinstance(parsed.get(key), list):
                list_val = parsed[key]
                break
        if list_val is not None:
            parsed = list_val
        else:
            matched_any = False
            for k, v in parsed.items():
                m = re.search(r"(\d+)", str(k))
                if m:
                    idx = int(m.group(1)) - 1
                    if 0 <= idx < expected_count:
                        out[idx] = str(v or "").strip()
                        matched_any = True
            if matched_any:
                return out

    if isinstance(parsed, list):
        for offset, val in enumerate(parsed[:expected_count]):
            if isinstance(val, dict):
                val = val.get("text") or val.get("ocr") or val.get("message") or ""
            out[offset] = str(val or "").strip()
        return out

    # Fallback 1: numbered lines like "1. 某日都内――" or "[1] 某日都内――" or "Bubble #1: 某日都内――"
    numbered_hits = 0
    for line in cleaned.splitlines():
        m = re.match(r"^\s*(?:Bubble\s*#?|\[|#)?(\d+)[\].:：)\s]+(.+?)\s*$", line, flags=re.IGNORECASE)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < expected_count:
                out[idx] = m.group(2).strip().strip('"\'')
                numbered_hits += 1
    if numbered_hits > 0:
        return out

    # Fallback 2: single bubble plain text response
    if expected_count == 1:
        plain = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip().strip('"')
        if plain:
            out[0] = plain
    return out


def _call_gemini_vision(
    model: str,
    api_key: str,
    parts: list[dict[str, Any]],
    api_base: str = "",
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 120.0,
) -> str:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini Vision / Translation")
    base = (api_base or "https://generativelanguage.googleapis.com").strip().rstrip("/")
    clean_model = (model or "gemini-3.8-flash").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/"):]
    url = f"{base}/v1beta/models/{urllib.parse.quote(clean_model)}:generateContent?key={urllib.parse.quote(key)}"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        },
    }
    if system_prompt:
        body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    cands = data.get("candidates") or []
    if not cands:
        return ""
    out_parts = cands[0].get("content", {}).get("parts") or []
    return "".join(str(p.get("text") or "") for p in out_parts if isinstance(p, dict))


# ==================== DETECTORS ====================

def detect_page_rtdetr(
    pil_img: Any,
    model_name_or_path: str = "ogkalu/comic-text-and-bubble-detector",
    force_cpu: bool = False,
    conf_thresh: float = 0.4,
    include_classes: str = "bubble,text_free",
    box_padding: int = 8,
    filter_margin_text: bool = True,
) -> list[dict[str, Any]]:
    import torch

    page = pil_img.convert("RGB")
    orig_w, orig_h = page.size
    processor, model, device = manga_core.get_rtdetr_model(
        model_name_or_path=model_name_or_path,
        force_cpu=force_cpu,
    )
    inputs = processor(images=page, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[orig_h, orig_w]], device=device)
    results = processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=float(conf_thresh),
    )
    id2label = getattr(model.config, "id2label", {}) or {}
    allowed = manga_core.parse_include_classes(include_classes)
    pad = int(box_padding)

    kept: list[dict[str, Any]] = []
    if results:
        res = results[0]
        for score_t, label_t, box_t in zip(res["scores"], res["labels"], res["boxes"]):
            cid = int(label_t.item())
            cname = str(id2label.get(cid, id2label.get(str(cid), str(cid))))
            if allowed and (cname.lower() not in allowed and str(cid) not in allowed):
                continue
            rx1, ry1, rx2, ry2 = box_t.tolist()
            if filter_margin_text and manga_core.is_thin_margin_text(rx1, ry1, rx2, ry2, orig_w, orig_h, cname):
                continue
            bx1 = max(0, min(orig_w, int(round(rx1)) - pad))
            by1 = max(0, min(orig_h, int(round(ry1)) - pad))
            bx2 = max(0, min(orig_w, int(round(rx2)) + pad))
            by2 = max(0, min(orig_h, int(round(ry2)) + pad))
            if bx2 <= bx1 or by2 <= by1:
                continue
            kept.append({
                "box": [bx1, by1, bx2, by2],
                "class_name": cname,
                "score": round(float(score_t.item()), 4),
            })
    return manga_core.deduplicate_detections(kept)


def detect_page_ctd(
    pil_img: Any,
    model_path: str = "",
    auto_download: bool = True,
    force_cpu: bool = False,
    conf_thresh: float = 0.4,
    iou_thresh: float = 0.45,
    mask_thresh: float = 0.35,
    mask_dilate: int = 7,
    box_padding: int = 4,
) -> tuple[list[dict[str, Any]], Any]:
    import numpy as np
    from PIL import Image

    page = pil_img.convert("RGB")
    orig_w, orig_h = page.size
    session = manga_core.get_ctd_session(
        model_path=model_path,
        force_cpu=force_cpu,
        auto_download=auto_download,
    )
    input_name = session.get_inputs()[0].name
    nchw, scale, new_w, new_h = manga_core.letterbox_rgb(page, input_size=1024)
    inp = nchw if getattr(nchw, "ndim", 4) == 4 else nchw[None, ...]
    outputs = session.run(None, {input_name: inp})
    boxes, full_mask = manga_core.postprocess_ctd_outputs(
        outputs=outputs,
        orig_w=orig_w,
        orig_h=orig_h,
        scale=scale,
        new_w=new_w,
        new_h=new_h,
        conf_thresh=float(conf_thresh),
        iou_thresh=float(iou_thresh),
        mask_thresh=float(mask_thresh),
        mask_dilate=int(mask_dilate),
        box_padding=int(box_padding),
    )
    dets = [{"box": b, "class_name": "bubble", "score": 1.0} for b in boxes]
    mask_u8 = (np.clip(full_mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    mask_pil = Image.fromarray(mask_u8, mode="L")
    return dets, mask_pil


def detect_page_ysgyolo(
    pil_img: Any,
    model_path: str = "",
    force_cpu: bool = False,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    include_classes: str = "bubble,text_free",
    box_padding: int = 6,
) -> list[dict[str, Any]]:
    page = pil_img.convert("RGB")
    orig_w, orig_h = page.size
    session, resolved = manga_core.get_ysg_session(model_path=model_path, force_cpu=force_cpu)
    classes = manga_core.load_ysg_classes(resolved)
    in_meta = session.get_inputs()[0]
    in_shape = in_meta.shape
    input_size = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 1024
    nchw, scale, _, _ = manga_core.letterbox_rgb(page, input_size=input_size)
    inp = nchw if getattr(nchw, "ndim", 4) == 4 else nchw[None, ...]
    outputs = session.run(None, {in_meta.name: inp})
    dets = manga_core.decode_yolo_onnx_outputs(
        outputs=outputs,
        orig_w=orig_w,
        orig_h=orig_h,
        scale=scale,
        conf_thresh=float(conf_thresh),
        iou_thresh=float(iou_thresh),
        class_names=classes,
        include_classes=manga_core.parse_include_classes(include_classes),
        box_padding=int(box_padding),
    )
    return dets


def detect_and_ocr_page_vlm(
    pil_img: Any,
    provider: str = "openai",
    api_base: str = "http://127.0.0.1:8080/v1",
    model: str = "qwen3.8-27b",
    api_key: str = "sk-local",
    gemini_api_key: str = "",
    gemini_api_base: str = "",
    timeout: float = 120.0,
) -> list[dict[str, Any]]:
    """Zero-PyTorch/ONNX fallback: use VLM directly to locate bubbles and extract text in one pass."""
    orig_w, orig_h = pil_img.size
    b64, mime = _pil_to_jpeg_b64(pil_img, max_side=1280, quality=86)
    prompt = (
        "Locate every speech bubble and standalone dialogue/narration text block in this manga page.\n"
        "Return ONLY a JSON array of objects, ordered in Japanese manga reading order (top-right to bottom-left).\n"
        'Each item MUST have: {"box": [x1, y1, x2, y2], "class_name": "bubble" or "text_free", "text": "exact original text"}.\n'
        "Coordinates must be normalized integers from 0 to 1000 relative to image width/height.\n"
        "If there is no text on the page, return []."
    )
    if provider == "gemini":
        raw = _call_gemini_vision(
            model=model or "gemini-3.8-flash",
            api_key=gemini_api_key,
            api_base=gemini_api_base,
            parts=[
                {"text": prompt},
                {"inlineData": {"mimeType": mime, "data": b64}},
            ],
            timeout=timeout,
        )
    else:
        raw = _call_openai_vlm_json(
            api_base=api_base,
            model=model,
            api_key=api_key,
            content_parts=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
            timeout=timeout,
        )

    parsed = _extract_json_payload(raw)
    if not isinstance(parsed, list):
        return []
    out: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            nx1, ny1, nx2, ny2 = [float(v) for v in box[:4]]
        except (TypeError, ValueError):
            continue
        # Handle both 0..1000 normalized and pixel coordinates gracefully
        if max(nx2, ny2) <= 1000.0 and (orig_w > 1000 or orig_h > 1000 or max(nx2, ny2) <= 1000.0):
            if max(nx2, ny2) <= 1.0:
                px1, py1, px2, py2 = nx1 * orig_w, ny1 * orig_h, nx2 * orig_w, ny2 * orig_h
            else:
                px1, py1, px2, py2 = (
                    (nx1 / 1000.0) * orig_w,
                    (ny1 / 1000.0) * orig_h,
                    (nx2 / 1000.0) * orig_w,
                    (ny2 / 1000.0) * orig_h,
                )
        else:
            px1, py1, px2, py2 = nx1, ny1, nx2, ny2
        bx1 = max(0, min(orig_w - 1, int(round(min(px1, px2)))))
        by1 = max(0, min(orig_h - 1, int(round(min(py1, py2)))))
        bx2 = max(bx1 + 4, min(orig_w, int(round(max(px1, px2)))))
        by2 = max(by1 + 4, min(orig_h, int(round(max(py1, py2)))))
        out.append({
            "box": [bx1, by1, bx2, by2],
            "class_name": str(item.get("class_name") or "bubble"),
            "score": 1.0,
            "text": str(item.get("text") or "").strip(),
        })
    return out


def detect_page(
    pil_img: Any,
    detector: str = "auto",
    force_cpu: bool = False,
    conf_thresh: float = 0.4,
    include_classes: str = "bubble,text_free",
    mask_dilate: int = 7,
    box_padding: int = 8,
    vlm_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], Any, str]:
    """
    Detect bubbles and build a grayscale 'L' text mask for a manga page.
    Returns (detections, mask_pil, actual_detector_used).
    """
    req = (detector or "auto").strip().lower()
    if req == "auto":
        caps = manga_core.probe_manga_capabilities()
        req = caps["recommended_detector"]

    w, h = pil_img.size
    if req == "hybrid":
        dets = detect_page_rtdetr(
            pil_img,
            force_cpu=force_cpu,
            conf_thresh=conf_thresh,
            include_classes=include_classes,
            box_padding=box_padding,
        )
        _, ctd_mask = detect_page_ctd(
            pil_img,
            force_cpu=force_cpu,
            conf_thresh=conf_thresh,
            mask_dilate=mask_dilate,
        )
        clipped_mask = manga_core.clip_mask_to_boxes_pil(ctd_mask, [d["box"] for d in dets])
        return dets, clipped_mask, "hybrid"

    if req == "rtdetr":
        dets = detect_page_rtdetr(
            pil_img,
            force_cpu=force_cpu,
            conf_thresh=conf_thresh,
            include_classes=include_classes,
            box_padding=box_padding,
        )
        mask = manga_core.generate_box_mask_pil(w, h, [d["box"] for d in dets])
        return dets, mask, "rtdetr"

    if req == "ctd":
        dets, mask = detect_page_ctd(
            pil_img,
            force_cpu=force_cpu,
            conf_thresh=conf_thresh,
            mask_dilate=mask_dilate,
            box_padding=min(box_padding, 6),
        )
        clipped_mask = manga_core.clip_mask_to_boxes_pil(mask, [d["box"] for d in dets])
        return dets, clipped_mask, "ctd"

    if req == "ysgyolo":
        dets = detect_page_ysgyolo(
            pil_img,
            force_cpu=force_cpu,
            conf_thresh=conf_thresh,
            include_classes=include_classes,
            box_padding=box_padding,
        )
        mask = manga_core.generate_box_mask_pil(w, h, [d["box"] for d in dets])
        return dets, mask, "ysgyolo"

    if req == "vlm":
        kw = vlm_kwargs or {}
        dets = detect_and_ocr_page_vlm(
            pil_img,
            provider=str(kw.get("provider") or "openai"),
            api_base=str(kw.get("api_base") or "http://127.0.0.1:8080/v1"),
            model=str(kw.get("model") or "qwen3.8-27b"),
            api_key=str(kw.get("api_key") or "sk-local"),
            gemini_api_key=str(kw.get("gemini_api_key") or ""),
            gemini_api_base=str(kw.get("gemini_api_base") or ""),
            timeout=float(kw.get("timeout") or 120.0),
        )
        mask = manga_core.generate_box_mask_pil(w, h, [d["box"] for d in dets])
        return dets, mask, "vlm"

    raise ValueError(f"Unsupported manga detector: {detector!r}")


# ==================== BUBBLE OCR ====================

def ocr_bubbles_on_page(
    pil_img: Any,
    bubbles: list[dict[str, Any]],
    ocr_engine: str = "vlm_batch",
    provider: str = "openai",
    api_base: str = "http://127.0.0.1:8080/v1",
    model: str = "qwen3.8-27b",
    api_key: str = "sk-local",
    gemini_api_key: str = "",
    gemini_api_base: str = "",
    batch_size: int = 16,
    max_side: int = 768,
    force_cpu: bool = False,
    timeout: float = 120.0,
    thinking: str = "low",
) -> list[str]:
    """Run OCR on each bubble crop in `bubbles` and return a list of recognized strings."""
    if not bubbles:
        return []

    w, h = pil_img.size
    crops = []
    for b in bubbles:
        x1, y1, x2, y2 = [int(v) for v in b["box"][:4]]
        cx1 = max(0, min(w - 1, x1 - 4))
        cy1 = max(0, min(h - 1, y1 - 4))
        cx2 = max(cx1 + 1, min(w, x2 + 4))
        cy2 = max(cy1 + 1, min(h, y2 + 4))
        crops.append(pil_img.crop((cx1, cy1, cx2, cy2)).convert("RGB"))

    eng = (ocr_engine or "vlm_batch").strip().lower()
    if eng == "manga_ocr":
        mocr = manga_core.get_or_load_manga_ocr(force_cpu=force_cpu)
        return [str(mocr(c) or "").strip() for c in crops]

    # VLM batch OCR
    out_texts: list[str] = [""] * len(crops)
    step = max(1, int(batch_size or 16))
    for start in range(0, len(crops), step):
        sub_crops = crops[start : start + step]
        prompt = (
            f"Transcribe the exact original text inside each of the {len(sub_crops)} numbered manga speech bubble crops.\n"
            "Ignore furigana/ruby reading guides. Keep punctuation as printed.\n"
            f'Return ONLY a JSON array of {len(sub_crops)} strings in exact order: ["text1", "text2", ...].'
        )
        if provider == "gemini":
            parts: list[dict[str, Any]] = [{"text": prompt}]
            for idx, c in enumerate(sub_crops, start=1):
                b64, mime = _pil_to_jpeg_b64(c, max_side=max_side, quality=88)
                parts.append({"text": f"Bubble #{idx}:"})
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            raw = _call_gemini_vision(
                model=model or "gemini-3.8-flash",
                api_key=gemini_api_key,
                api_base=gemini_api_base,
                parts=parts,
                timeout=timeout,
            )
        else:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for idx, c in enumerate(sub_crops, start=1):
                b64, mime = _pil_to_jpeg_b64(c, max_side=max_side, quality=88)
                content_parts.append({"type": "text", "text": f"Bubble #{idx}:"})
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            raw = _call_openai_vlm_json(
                api_base=api_base,
                model=model,
                api_key=api_key,
                content_parts=content_parts,
                timeout=timeout,
                thinking=thinking,
            )
        batch_texts = _parse_vlm_ocr_batch_output(raw, len(sub_crops))
        non_empty = sum(1 for t in batch_texts if t)
        if non_empty == 0:
            preview = str(raw or "").replace("\n", " ")[:220]
            print(
                f"[MANGA][WARN] VLM OCR returned 0/{len(sub_crops)} recognized bubbles "
                f"(provider={provider}, model={model}). Raw preview: {preview!r}",
                flush=True,
            )
        for offset, val in enumerate(batch_texts):
            out_texts[start + offset] = val
    return out_texts


# ==================== GALTRANSL JSON BRIDGE ====================

def export_bubbles_to_galtransl(
    checkpoint: dict[str, Any],
    gt_input_dir: Path,
) -> dict[str, Any]:
    """Export manga bubbles from manga_pages.json into standard GalTransl JSON files per page."""
    gt_input_dir.mkdir(parents=True, exist_ok=True)
    pages = checkpoint.get("pages") or {}
    written_files = 0
    total_bubbles = 0

    for page_name in sorted(pages.keys(), key=natural_key):
        pdata = pages[page_name]
        if not isinstance(pdata, dict):
            continue
        bubbles = pdata.get("bubbles") or []
        items: list[dict[str, Any]] = []
        for b in bubbles:
            if not isinstance(b, dict):
                continue
            txt = str(b.get("text") or b.get("ocr_text") or "").strip()
            if not txt:
                continue
            bid = int(b.get("id") or (len(items) + 1))
            items.append({
                "message": txt,
                "manga_meta": {
                    "page": page_name,
                    "bubble_id": bid,
                    "class_name": str(b.get("class_name") or "bubble"),
                },
            })
        if not items:
            continue
        stem = Path(page_name).stem
        out_file = gt_input_dir / f"manga_{stem}.json"
        out_file.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written_files += 1
        total_bubbles += len(items)

    return {"ok": True, "files": written_files, "bubbles": total_bubbles, "gt_input_dir": str(gt_input_dir)}


def import_translations_from_galtransl(
    checkpoint: dict[str, Any],
    gt_output_dir: Path,
    only_fill_empty: bool = False,
) -> dict[str, Any]:
    """Merge translated bubbles from gt_output/manga_*.json back into checkpoint (respecting locked bubbles)."""
    if not gt_output_dir.is_dir():
        return {"ok": True, "updated_pages": 0, "updated_bubbles": 0, "skipped_locked": 0}

    pages = checkpoint.setdefault("pages", {})
    updated_pages: set[str] = set()
    updated_bubbles = 0
    skipped_locked = 0

    json_files = sorted(
        [p for p in gt_output_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"],
        key=lambda p: natural_key(p.name),
    )

    for jf in json_files:
        try:
            entries = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(entries, list):
            continue

        # Fallback page inference from filename manga_<stem>.json
        inferred_page = ""
        if jf.stem.startswith("manga_"):
            raw_stem = jf.stem[len("manga_"):]
            for pname in pages.keys():
                if Path(pname).stem == raw_stem:
                    inferred_page = pname
                    break

        for pos, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            trans = str(item.get("message") or "").strip()
            meta = item.get("manga_meta") if isinstance(item.get("manga_meta"), dict) else {}
            pname = str(meta.get("page") or inferred_page).strip()
            if not pname or pname not in pages:
                continue
            bubbles = pages[pname].get("bubbles") or []
            bid = meta.get("bubble_id")
            target = None
            if bid is not None:
                target = next((b for b in bubbles if int(b.get("id") or 0) == int(bid)), None)
            if target is None and pos < len(bubbles):
                target = bubbles[pos]
            if target is None:
                continue
            if target.get("locked"):
                skipped_locked += 1
                continue
            if only_fill_empty and str(target.get("translated_text") or "").strip():
                continue
            if trans:
                target["translated_text"] = trans
                updated_bubbles += 1
                updated_pages.add(pname)

    return {
        "ok": True,
        "updated_pages": len(updated_pages),
        "updated_bubbles": updated_bubbles,
        "skipped_locked": skipped_locked,
    }


# ==================== SINGLE-PAGE INTERACTIVE HELPERS ====================

def save_page_mask_data_url(mask_path: Path, mask_data_url: str, expected_size: tuple[int, int] | None = None) -> Path:
    """Save a canvas-painted mask PNG data URL atomically as grayscale 'L' PNG."""
    raw_s = str(mask_data_url or "").strip()
    if ";base64," in raw_s:
        raw_s = raw_s.split(";base64,", 1)[1]
    if not raw_s or len(raw_s) > 32 * 1024 * 1024:
        raise ValueError("Invalid or oversized mask data URL")
    raw_bytes = base64.b64decode(raw_s, validate=True)

    try:
        from PIL import Image, ImageChops
    except ImportError:
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Mask payload must be a valid PNG image")
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = mask_path.with_suffix(".png.tmp")
        tmp.write_bytes(raw_bytes)
        tmp.replace(mask_path)
        return mask_path

    with Image.open(io.BytesIO(raw_bytes)) as im:
        if im.mode in ("RGBA", "LA"):
            alpha = im.getchannel("A")
            gray = im.convert("L")
            a_min, _ = alpha.getextrema()
            if a_min < 255:
                # Transparent canvas export: mask pixels must be opaque (and visible)
                mask_l = ImageChops.multiply(gray, alpha)
            else:
                # Opaque black-background white-foreground canvas export: luminance is the mask
                mask_l = gray
        else:
            mask_l = im.convert("L")
        if expected_size is not None and mask_l.size != expected_size:
            mask_l = mask_l.resize(expected_size, Image.NEAREST)
        mask_l = mask_l.point(lambda p: 255 if p >= 64 else 0)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = mask_path.with_suffix(".png.tmp")
        mask_l.save(tmp, format="PNG")
        tmp.replace(mask_path)
    return mask_path


def inpaint_single_page(
    images_dir: Path,
    work_dir: Path,
    page_name: str,
    backend: str = "auto",
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Run inpainting on a single manga page using its saved mask (or generated bubble mask)."""
    from PIL import Image

    src_path = images_dir / page_name
    if not src_path.is_file():
        raise FileNotFoundError(f"Manga page not found: {src_path}")

    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    pdata = cp["pages"].setdefault(page_name, {"bubbles": []})
    bubbles = pdata.get("bubbles") or []

    mask_dir = work_dir / "manga_masks"
    clean_dir = work_dir / "manga_clean"
    mask_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    mask_file = mask_dir / f"{Path(page_name).stem}_mask.png"
    clean_file = clean_dir / f"{Path(page_name).stem}.png"

    with Image.open(src_path) as raw_im:
        src_img = raw_im.convert("RGB")
        w, h = src_img.size
        pdata["width"] = w
        pdata["height"] = h
        if mask_file.is_file():
            with Image.open(mask_file) as m_im:
                mask_img = m_im.convert("L")
            if not pdata.get("mask_manual"):
                clipped = manga_core.clip_mask_to_boxes_pil(
                    mask_img,
                    [b["box"] for b in bubbles if isinstance(b.get("box"), list)],
                )
                if clipped.tobytes() != mask_img.tobytes():
                    tmp_m = mask_file.with_suffix(".png.tmp")
                    clipped.save(tmp_m, format="PNG")
                    tmp_m.replace(mask_file)
                mask_img = clipped
        else:
            mask_img = manga_core.generate_box_mask_pil(
                w, h, [b["box"] for b in bubbles if isinstance(b.get("box"), list)]
            )
            mask_img.save(mask_file, format="PNG")

        cleaned, used_backend = manga_core.inpaint_image(
            src_img,
            mask_img,
            bubbles,
            backend=backend,
            force_cpu=force_cpu,
        )
        tmp = clean_file.with_suffix(".png.tmp")
        cleaned.save(tmp, format="PNG")
        tmp.replace(clean_file)

    pdata["mask_file"] = mask_file.name
    pdata["clean_file"] = clean_file.name
    pdata["inpaint_backend"] = used_backend
    pdata["status"] = "cleaned" if pdata.get("status") not in ("typeset",) else "typeset"
    save_manga_checkpoint(cp_path, cp)
    return {
        "ok": True,
        "page": page_name,
        "clean_path": str(clean_file),
        "mask_path": str(mask_file),
        "backend": used_backend,
    }


def typeset_single_page(
    images_dir: Path,
    work_dir: Path,
    page_name: str,
    font_path: str = "",
    orientation: str = "auto",
    max_font_size: int = 42,
    min_font_size: int = 12,
    line_spacing: float = 1.25,
    padding_ratio: float = 0.08,
    text_color: str = "#000000",
    stroke_color: str = "#FFFFFF",
    stroke_width: int = 2,
    auto_contrast: bool = True,
    preserve_text_color: bool = True,
    auto_inpaint_if_missing: bool = True,
    inpaint_backend: str = "auto",
) -> dict[str, Any]:
    """Render translated text onto a single manga page and save atomically to manga_typeset/."""
    from PIL import Image

    src_path = images_dir / page_name
    if not src_path.is_file():
        raise FileNotFoundError(f"Manga page not found: {src_path}")

    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    pdata = cp["pages"].setdefault(page_name, {"bubbles": []})
    bubbles = pdata.get("bubbles") or []

    clean_file = work_dir / "manga_clean" / f"{Path(page_name).stem}.png"
    if not clean_file.is_file() and auto_inpaint_if_missing and bubbles:
        inpaint_single_page(images_dir, work_dir, page_name, backend=inpaint_backend)
        cp = load_manga_checkpoint(cp_path)
        pdata = cp["pages"].setdefault(page_name, {"bubbles": []})
        bubbles = pdata.get("bubbles") or []

    base_path = clean_file if clean_file.is_file() else src_path
    typeset_dir = work_dir / "manga_typeset"
    typeset_dir.mkdir(parents=True, exist_ok=True)
    out_file = typeset_dir / f"{Path(page_name).stem}.png"

    with Image.open(base_path) as im:
        base_img = im.convert("RGB")
        pdata["width"], pdata["height"] = base_img.size
        rendered = manga_core.typeset_page_pil(
            clean_img=base_img,
            bubbles=bubbles,
            font_path=font_path,
            orientation=orientation,
            max_font_size=max_font_size,
            min_font_size=min_font_size,
            line_spacing=line_spacing,
            padding_ratio=padding_ratio,
            text_color=text_color,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            auto_contrast=auto_contrast,
            preserve_text_color=preserve_text_color,
        )
        tmp = out_file.with_suffix(".png.tmp")
        rendered.save(tmp, format="PNG")
        tmp.replace(out_file)

    pdata["typeset_file"] = out_file.name
    pdata["status"] = "typeset"
    save_manga_checkpoint(cp_path, cp)
    return {
        "ok": True,
        "page": page_name,
        "typeset_path": str(out_file),
        "bubble_count": len(bubbles),
    }


def quick_ocr_page(
    images_dir: Path,
    work_dir: Path,
    page_name: str,
    bubble_id: int = 0,
    ocr_engine: str = "vlm_batch",
    provider: str = "openai",
    api_base: str = "http://127.0.0.1:8080/v1",
    model: str = "qwen3.8-27b",
    api_key: str = "sk-local",
    gemini_api_key: str = "",
    gemini_api_base: str = "",
    force_cpu: bool = False,
    thinking: str = "low",
) -> dict[str, Any]:
    """Re-run OCR on one specific bubble (bubble_id > 0) or all bubbles on `page_name`."""
    from PIL import Image

    src_path = images_dir / page_name
    if not src_path.is_file():
        raise FileNotFoundError(f"Manga page not found: {src_path}")

    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    pdata = cp["pages"].setdefault(page_name, {"bubbles": []})
    bubbles = pdata.get("bubbles") or []
    targets = [b for b in bubbles if int(b.get("id") or 0) == int(bubble_id)] if bubble_id > 0 else list(bubbles)
    if not targets:
        raise ValueError("No bubbles selected for quick OCR")

    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        texts = ocr_bubbles_on_page(
            rgb,
            targets,
            ocr_engine=ocr_engine,
            provider=provider,
            api_base=api_base,
            model=model,
            api_key=api_key,
            gemini_api_key=gemini_api_key,
            gemini_api_base=gemini_api_base,
            force_cpu=force_cpu,
            thinking=thinking,
        )
        for b, txt in zip(targets, texts):
            b["text"] = txt
            if not b.get("text_color"):
                b["text_color"] = manga_core.sample_bubble_text_color(rgb, b["box"]) or ""

    save_manga_checkpoint(cp_path, cp)
    return {"ok": True, "page": page_name, "updated": len(targets), "bubbles": bubbles}


def _load_compact_glossary_for_text(dict_path: Path | None, joined_text: str) -> list[str]:
    if dict_path is None or not dict_path.is_file():
        return []
    lines: list[str] = []
    for raw in dict_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith(("#", "//")):
            continue
        parts = raw.split("\t")
        if len(parts) >= 2:
            src, dst = parts[0].strip(), parts[1].strip()
            if src and dst and src in joined_text:
                note = parts[2].strip() if len(parts) >= 3 else ""
                lines.append(f"{src} -> {dst}" + (f" ({note})" if note else ""))
    return lines[:80]


def quick_translate_page(
    work_dir: Path,
    page_name: str,
    bubble_id: int = 0,
    dict_path: Path | None = None,
    provider: str = "local",
    target_lang: str = "zh-CN",
    source_lang: str = "auto",
    local_api_base: str = "http://127.0.0.1:8080/v1",
    local_model: str = "qwen4-35b-a3b",
    local_api_key: str = "sk-local",
    gemini_model: str = "gemini-3.8-flash",
    gemini_api_key: str = "",
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Quickly translate one bubble (bubble_id > 0) or all unlocked bubbles on a page with full-page context."""
    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    pdata = cp["pages"].get(page_name)
    if not isinstance(pdata, dict):
        raise ValueError(f"Page not found in manga checkpoint: {page_name}")
    bubbles = pdata.get("bubbles") or []
    if not bubbles:
        return {"ok": True, "page": page_name, "updated": 0, "bubbles": []}

    target_ids = (
        {int(bubble_id)}
        if bubble_id > 0
        else {
            int(b.get("id") or 0)
            for b in bubbles
            if not b.get("locked") and str(b.get("text") or b.get("ocr_text") or "").strip()
        }
    )
    if not target_ids:
        return {"ok": True, "page": page_name, "updated": 0, "bubbles": bubbles}

    joined = "\n".join(str(b.get("text") or b.get("ocr_text") or "") for b in bubbles)
    gloss = _load_compact_glossary_for_text(dict_path, joined)
    gloss_block = ("Glossary:\n" + "\n".join(gloss) + "\n\n") if gloss else ""

    items_payload = [
        {"id": int(b.get("id") or idx + 1), "text": str(b.get("text") or b.get("ocr_text") or "").strip()}
        for idx, b in enumerate(bubbles)
        if str(b.get("text") or b.get("ocr_text") or "").strip()
    ]
    focus_note = (
        f"Focus on translating bubble id={bubble_id} accurately using the other bubbles as page context; "
        f"return JSON array containing at least id={bubble_id}."
        if bubble_id > 0
        else "Translate EVERY bubble in the list."
    )
    sys_prompt = (
        f"You are an expert manga localization translator translating from {source_lang} into {target_lang}. "
        "Keep lines concise, punchy, and natural for narrow manga speech bubbles. "
        "Return ONLY a JSON array of objects: [{\"id\": 1, \"trans\": \"...\"}]."
    )
    user_prompt = f"{gloss_block}{focus_note}\nInput bubbles:\n{json.dumps(items_payload, ensure_ascii=False)}"

    if provider == "gemini":
        raw = _call_gemini_vision(
            model=gemini_model or "gemini-3.8-flash",
            api_key=gemini_api_key,
            parts=[{"text": user_prompt}],
            system_prompt=sys_prompt,
            temperature=0.3,
            timeout=timeout,
        )
    else:
        raw = _call_openai_vlm_json(
            api_base=local_api_base,
            model=local_model,
            api_key=local_api_key,
            content_parts=[{"type": "text", "text": user_prompt}],
            system_prompt=sys_prompt,
            temperature=0.3,
            timeout=timeout,
        )

    parsed = _extract_json_payload(raw)
    entries_list = parsed.get("translations") if isinstance(parsed, dict) else parsed
    trans_by_id: dict[int, str] = {}
    if isinstance(entries_list, list):
        for entry in entries_list:
            if isinstance(entry, dict) and entry.get("id") is not None:
                val = entry.get("trans") or entry.get("zh") or entry.get("translated_text") or entry.get("message") or ""
                trans_by_id[int(entry["id"])] = str(val).strip()

    updated = 0
    for b in bubbles:
        bid = int(b.get("id") or 0)
        if bid in target_ids and bid in trans_by_id and trans_by_id[bid]:
            b["translated_text"] = trans_by_id[bid]
            updated += 1

    save_manga_checkpoint(cp_path, cp)
    return {"ok": True, "page": page_name, "updated": updated, "bubbles": bubbles}


# ==================== BATCH COMMANDS ====================

def run_detect_ocr_batch(args: argparse.Namespace) -> None:
    from PIL import Image

    images_dir = Path(args.images_dir)
    work_dir = Path(args.work_dir)
    gt_input_dir = Path(args.gt_input_dir)
    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    mask_dir = work_dir / "manga_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    img_files = list_source_manga_images(images_dir)
    if args.limit > 0:
        img_files = img_files[: args.limit]
    if not img_files:
        print(f"[MANGA] No images found in {images_dir}")
        return

    print(
        f"[MANGA] Starting detect-ocr on {len(img_files)} page(s) "
        f"(detector={args.detector}, ocr={args.ocr_engine}, provider={args.ocr_provider}, order={args.reading_order})",
        flush=True,
    )
    vlm_kw = {
        "provider": args.ocr_provider,
        "api_base": args.ocr_api_base,
        "model": args.ocr_gemini_model if args.ocr_provider == "gemini" else args.ocr_model,
        "api_key": args.ocr_api_key,
        "gemini_api_key": os.environ.get("GEMINI_API_KEY", ""),
        "gemini_api_base": args.ocr_gemini_api_base,
        "timeout": args.timeout,
    }

    processed = 0
    for idx, img_path in enumerate(img_files, start=1):
        if _STOP_EVENT.is_set():
            break
        pname = img_path.name
        existing = cp["pages"].get(pname)
        if existing and existing.get("bubbles") is not None and not args.force:
            print(f"[SKIP {idx}/{len(img_files)}] {pname} (cached: {len(existing.get('bubbles') or [])} bubbles)", flush=True)
            continue

        t0 = time.monotonic()
        with Image.open(img_path) as raw_im:
            rgb = raw_im.convert("RGB")
            w, h = rgb.size
            dets, mask_img, used_det = detect_page(
                rgb,
                detector=args.detector,
                force_cpu=args.force_cpu,
                conf_thresh=args.conf_thresh,
                include_classes=args.include_classes,
                mask_dilate=args.mask_dilate,
                box_padding=args.box_padding,
                vlm_kwargs=vlm_kw,
            )
            ordered = manga_core.sort_bubbles_reading_order(
                dets,
                reading_order=args.reading_order,
                row_tolerance=0.5,
            )
            t_det = time.monotonic() - t0

            # Save mask
            mask_file = mask_dir / f"{img_path.stem}_mask.png"
            mask_img.save(mask_file, format="PNG")

            # Run OCR if detector didn't already extract text (i.e. non-VLM detector)
            t_ocr0 = time.monotonic()
            if used_det != "vlm" and ordered and str(args.ocr_engine).lower() != "none":
                texts = ocr_bubbles_on_page(
                    rgb,
                    ordered,
                    ocr_engine=args.ocr_engine,
                    provider=args.ocr_provider,
                    api_base=args.ocr_api_base,
                    model=args.ocr_gemini_model if args.ocr_provider == "gemini" else args.ocr_model,
                    api_key=args.ocr_api_key,
                    gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
                    gemini_api_base=args.ocr_gemini_api_base,
                    batch_size=args.batch_size,
                    max_side=args.max_side,
                    force_cpu=args.force_cpu,
                    timeout=args.timeout,
                    thinking=getattr(args, "ocr_thinking", "low"),
                )
            else:
                texts = [str(d.get("text") or "").strip() for d in ordered]
            t_ocr = time.monotonic() - t_ocr0

            bubbles: list[dict[str, Any]] = []
            for b_idx, (det, txt) in enumerate(zip(ordered, texts), start=1):
                col = manga_core.sample_bubble_text_color(rgb, det["box"]) or ""
                bubbles.append({
                    "id": b_idx,
                    "box": [int(v) for v in det["box"][:4]],
                    "class_name": str(det.get("class_name") or "bubble"),
                    "score": float(det.get("score") or 1.0),
                    "text": txt,
                    "translated_text": "",
                    "text_color": col,
                    "orientation": "auto",
                    "font_size_override": 0,
                    "locked": False,
                })

        cp["pages"][pname] = {
            "width": w,
            "height": h,
            "detector": used_det,
            "mask_file": mask_file.name,
            "mask_manual": False,
            "clean_file": (existing or {}).get("clean_file", ""),
            "typeset_file": (existing or {}).get("typeset_file", ""),
            "status": "detected",
            "bubbles": bubbles,
        }
        save_manga_checkpoint(cp_path, cp)
        processed += 1
        nonempty_ocr = sum(1 for b in bubbles if str(b.get("text") or "").strip())
        print(
            f"[OK {idx}/{len(img_files)}] {pname}: {len(bubbles)} bubbles (ocr={nonempty_ocr}/{len(bubbles)}) "
            f"via {used_det}/{args.ocr_engine} (det={t_det:.1f}s, ocr={t_ocr:.1f}s)",
            flush=True,
        )

    exp = export_bubbles_to_galtransl(cp, gt_input_dir)
    print(
        f"[DONE] detect-ocr finished ({processed} new page(s)). "
        f"Exported {exp['bubbles']} bubble(s) into {exp['files']} GalTransl JSON file(s) at {gt_input_dir}",
        flush=True,
    )


def run_inpaint_batch(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    work_dir = Path(args.work_dir)
    img_files = list_source_manga_images(images_dir)
    if args.limit > 0:
        img_files = img_files[: args.limit]
    cp = load_manga_checkpoint(checkpoint_path_for(work_dir))

    print(f"[MANGA] Starting inpaint on {len(img_files)} page(s) (backend={args.inpaint_backend})", flush=True)
    for idx, img_path in enumerate(img_files, start=1):
        if _STOP_EVENT.is_set():
            break
        pname = img_path.name
        clean_file = work_dir / "manga_clean" / f"{img_path.stem}.png"
        if clean_file.is_file() and not args.force:
            print(f"[SKIP {idx}/{len(img_files)}] {pname} (clean image exists)", flush=True)
            continue
        if pname not in cp.get("pages", {}):
            continue
        t0 = time.monotonic()
        res = inpaint_single_page(
            images_dir,
            work_dir,
            pname,
            backend=args.inpaint_backend,
            force_cpu=args.force_cpu,
        )
        print(f"[OK {idx}/{len(img_files)}] {pname} -> cleaned ({res['backend']}, {time.monotonic() - t0:.1f}s)", flush=True)
    print("[DONE] Manga inpaint batch complete.", flush=True)


def run_typeset_batch(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    work_dir = Path(args.work_dir)
    gt_output_dir = Path(args.gt_output_dir) if args.gt_output_dir else None

    cp_path = checkpoint_path_for(work_dir)
    cp = load_manga_checkpoint(cp_path)
    if gt_output_dir and gt_output_dir.is_dir():
        imp = import_translations_from_galtransl(cp, gt_output_dir)
        save_manga_checkpoint(cp_path, cp)
        print(
            f"[MANGA] Imported {imp['updated_bubbles']} translated bubbles across {imp['updated_pages']} pages "
            f"(locked skipped={imp['skipped_locked']}).",
            flush=True,
        )

    img_files = list_source_manga_images(images_dir)
    if args.limit > 0:
        img_files = img_files[: args.limit]
    print(f"[MANGA] Starting typeset on {len(img_files)} page(s) (orientation={args.orientation})", flush=True)
    for idx, img_path in enumerate(img_files, start=1):
        if _STOP_EVENT.is_set():
            break
        pname = img_path.name
        t0 = time.monotonic()
        res = typeset_single_page(
            images_dir=images_dir,
            work_dir=work_dir,
            page_name=pname,
            font_path=args.font_path,
            orientation=args.orientation,
            max_font_size=args.max_font_size,
            min_font_size=args.min_font_size,
            line_spacing=args.line_spacing,
            padding_ratio=args.padding_ratio,
            text_color=args.text_color,
            stroke_color=args.stroke_color,
            stroke_width=args.stroke_width,
            auto_contrast=not args.no_auto_contrast,
            preserve_text_color=not args.no_preserve_color,
            auto_inpaint_if_missing=True,
            inpaint_backend=args.inpaint_backend,
        )
        print(
            f"[OK {idx}/{len(img_files)}] {pname} -> typeset ({res['bubble_count']} bubbles, {time.monotonic() - t0:.2f}s)",
            flush=True,
        )
    print("[DONE] Manga typeset batch complete.", flush=True)


def main():
    _install_stop_handlers()
    parser = argparse.ArgumentParser(description="Standalone Python Manga Localization Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser):
        p.add_argument("--images-dir", default="../output")
        p.add_argument("--work-dir", default="work")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--force", action="store_true")
        p.add_argument("--force-cpu", action="store_true")

    def _add_detect_opts(p: argparse.ArgumentParser):
        p.add_argument("--gt-input-dir", default="translation/input")
        p.add_argument("--detector", default="auto", choices=["auto", "hybrid", "rtdetr", "ctd", "ysgyolo", "vlm"])
        p.add_argument("--conf-thresh", type=float, default=0.4)
        p.add_argument("--include-classes", default="bubble,text_free")
        p.add_argument("--mask-dilate", type=int, default=7)
        p.add_argument("--box-padding", type=int, default=8)
        p.add_argument("--reading-order", default="manga_rtl")
        p.add_argument("--ocr-engine", default="vlm_batch", choices=["vlm_batch", "manga_ocr", "none"])
        p.add_argument("--ocr-provider", default="openai", choices=["openai", "gemini"])
        p.add_argument("--ocr-api-base", default="http://127.0.0.1:8080/v1")
        p.add_argument("--ocr-model", default="qwen3.8-27b")
        p.add_argument("--ocr-api-key", default="sk-local")
        p.add_argument("--ocr-gemini-model", default="gemini-3.8-flash")
        p.add_argument("--ocr-gemini-api-base", default="")
        p.add_argument("--ocr-thinking", default="low", choices=["off", "low", "medium", "high", "xhigh", "server"])
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--max-side", type=int, default=768)
        p.add_argument("--timeout", type=float, default=120.0)

    def _add_typeset_opts(p: argparse.ArgumentParser):
        p.add_argument("--gt-output-dir", default="translation/output")
        p.add_argument("--inpaint-backend", default="auto", choices=["auto", "lama", "opencv", "bubble_fill"])
        p.add_argument("--font-path", default="")
        p.add_argument("--orientation", default="auto", choices=["auto", "vertical", "horizontal"])
        p.add_argument("--max-font-size", type=int, default=42)
        p.add_argument("--min-font-size", type=int, default=12)
        p.add_argument("--line-spacing", type=float, default=1.25)
        p.add_argument("--padding-ratio", type=float, default=0.08)
        p.add_argument("--text-color", default="#000000")
        p.add_argument("--stroke-color", default="#FFFFFF")
        p.add_argument("--stroke-width", type=int, default=2)
        p.add_argument("--no-auto-contrast", action="store_true")
        p.add_argument("--no-preserve-color", action="store_true")

    p_det = sub.add_parser("detect-ocr")
    _add_common(p_det)
    _add_detect_opts(p_det)

    p_imp = sub.add_parser("import-trans")
    p_imp.add_argument("--work-dir", default="work")
    p_imp.add_argument("--gt-output-dir", default="translation/output")

    p_inp = sub.add_parser("inpaint")
    _add_common(p_inp)
    p_inp.add_argument("--inpaint-backend", default="auto", choices=["auto", "lama", "opencv", "bubble_fill"])

    p_typ = sub.add_parser("typeset")
    _add_common(p_typ)
    _add_typeset_opts(p_typ)

    p_all = sub.add_parser("run-all")
    _add_common(p_all)
    _add_detect_opts(p_all)
    _add_typeset_opts(p_all)

    args = parser.parse_args()
    if args.cmd == "detect-ocr":
        run_detect_ocr_batch(args)
    elif args.cmd == "import-trans":
        cp_path = checkpoint_path_for(Path(args.work_dir))
        cp = load_manga_checkpoint(cp_path)
        res = import_translations_from_galtransl(cp, Path(args.gt_output_dir))
        save_manga_checkpoint(cp_path, cp)
        print(
            f"[DONE] Imported {res['updated_bubbles']} translated bubbles across {res['updated_pages']} pages "
            f"(locked skipped={res['skipped_locked']})."
        )
    elif args.cmd == "inpaint":
        run_inpaint_batch(args)
    elif args.cmd == "typeset":
        run_typeset_batch(args)
    elif args.cmd == "run-all":
        run_detect_ocr_batch(args)
        if not _STOP_EVENT.is_set():
            run_inpaint_batch(args)
        if not _STOP_EVENT.is_set():
            run_typeset_batch(args)


if __name__ == "__main__":
    main()
