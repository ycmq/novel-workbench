#!/usr/bin/env python3
"""
Standalone Manga Localization Core (100% self-contained, zero ComfyUI / sibling manga/ dependency):
  - Runtime & model capability probing (PIL, onnxruntime, torch, transformers, LaMa, OpenCV, manga-ocr)
  - Self-contained model loaders & decoders:
      * RT-DETR bubble/text_free detector (ogkalu/comic-text-and-bubble-detector)
      * ComicTextDetector (CTD ONNX) tight text-stroke mask & block detector
      * YSGYolo (YOLO26/YOLO11/YOLOv8 ONNX) detector
      * Offline Japanese manga-ocr loader
      * Native PyTorch TorchScript big-lama.pt + simple-lama-inpainting + OpenCV + pure-PIL bubble_fill
  - Full CJK manga reading-order sorting (band-clustered RTL/LTR)
  - Full CJK manga typesetting engine (vertical/horizontal, rotated punctuation, tate-chu-yoko,
    auto-contrast, sampled original text color preservation)
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PIPELINE_DIR.parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

DEFAULT_RTDETR_MODEL_ID = "ogkalu/comic-text-and-bubble-detector"
DEFAULT_CTD_FILENAME = "comictextdetector.pt.onnx"
DEFAULT_CTD_URLS = [
    "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
    "https://huggingface.co/dreMaz/mit_models/resolve/main/comictextdetector.pt.onnx",
]
DEFAULT_YSG_FILENAME = "YOLO26.onnx"
DEFAULT_MANGA_OCR_MODEL = "kha-white/manga-ocr-base"
BIG_LAMA_PT_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)

_RTDETR_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
_RTDETR_CACHE_LOCK = threading.Lock()
_CTD_SESSION_CACHE: dict[tuple[str, bool], Any] = {}
_CTD_CACHE_LOCK = threading.Lock()
_YSG_SESSION_CACHE: dict[tuple[str, bool], Any] = {}
_YSG_CACHE_LOCK = threading.Lock()
_MANGA_OCR_CACHE: dict[tuple[str, bool], Any] = {}
_MANGA_OCR_LOCK = threading.Lock()
_LAMA_CACHE_LOCK = threading.Lock()
_LAMA_MODEL: Any = None
_TORCH_LAMA_MODEL: Any = None
_TORCH_LAMA_DEVICE: str = ""

_DEFAULT_CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/Dengb.ttf",
    "C:/Windows/Fonts/Deng.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

_NO_LINE_START_PUNCT = set("，。！？、；：」』）】》…—·~,.!?;:)]}")
_VERTICAL_ROTATE_CHARS = set("（）()【】「」『』《》〈〉〔〕—─―ー–－-…～~")
_VERTICAL_CORNER_PUNCT = set("，。、")
_TCY_PATTERN = re.compile(r"([!！?？]{2})")


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(name))]


def resolve_manga_models_dir() -> Path:
    """Resolve self-contained model cache directory (MANGA_MODELS_DIR env or novel_pipeline/models)."""
    env_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return PIPELINE_DIR / "models"


def _has_module(mod_name: str) -> bool:
    return importlib.util.find_spec(mod_name) is not None


def discover_cjk_fonts() -> list[dict[str, str]]:
    """Discover installed CJK TrueType/OpenType fonts across Linux, WSL, Windows, macOS, and project dirs."""
    search_dirs: list[Path] = [
        PIPELINE_DIR / "fonts",
        ROOT_DIR / "fonts",
        resolve_manga_models_dir() / "fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local/share/fonts",
        Path.home() / ".fonts",
        Path("/mnt/c/Windows/Fonts"),
        Path("C:/Windows/Fonts"),
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
    ]
    preferred_keywords = (
        "sourcehan", "notosanscjk", "notoserifcjk", "notosanssc", "notosanstc",
        "wqy", "wenquanyi", "msyh", "simhei", "simsun", "pingfang", "hiragino",
        "yuanti", "kaiti", "fangsong", "sarasa", "lxgw", "alibaba", "harmony",
        "cjk", "sc-", "tc-", "jp-", "cn-", "hans", "hant",
    )
    found: list[dict[str, str]] = []
    seen_names: set[str] = set()

    for base in search_dirs:
        if not base.is_dir():
            continue
        try:
            for ext in ("*.otf", "*.ttf", "*.ttc"):
                for p in base.rglob(ext):
                    low = p.name.lower()
                    if any(kw in low for kw in preferred_keywords):
                        if low in seen_names:
                            continue
                        seen_names.add(low)
                        found.append({"name": p.name, "path": str(p)})
                        if len(found) >= 40:
                            return sorted(found, key=lambda x: x["name"].lower())
        except OSError:
            continue

    return sorted(found, key=lambda x: x["name"].lower())


def find_cjk_font(font_path: str = "") -> str | None:
    """Resolve a CJK-capable font file path from user input, project fonts, OS paths, or fc-match."""
    candidate = (font_path or "").strip()
    if candidate:
        if os.path.isfile(candidate):
            return candidate
        search_dirs = [
            "C:/Windows/Fonts",
            "/mnt/c/Windows/Fonts",
            str(PIPELINE_DIR / "fonts"),
            str(ROOT_DIR / "fonts"),
            str(resolve_manga_models_dir() / "fonts"),
        ]
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata:
            search_dirs.append(os.path.join(local_appdata, "Microsoft", "Windows", "Fonts"))
        for font_dir in search_dirs:
            joined = os.path.join(font_dir, candidate)
            if os.path.isfile(joined):
                return joined

    for path in _DEFAULT_CJK_FONT_CANDIDATES:
        if os.path.isfile(path):
            return path

    discovered = discover_cjk_fonts()
    if discovered:
        return discovered[0]["path"]

    try:
        out = subprocess.check_output(
            ["fc-match", ":lang=zh", "-f", "%{file}"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if out and os.path.isfile(out):
            return out
    except Exception:
        pass
    return None


def _find_cached_big_lama_pt(models_dir: Path | None = None) -> Path | None:
    mdir = models_dir or resolve_manga_models_dir()
    candidates = [
        mdir / "lama" / "big-lama.pt",
        mdir / "big-lama.pt",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "big-lama.pt",
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    return None


def probe_manga_capabilities() -> dict[str, Any]:
    """Return runtime dependency readiness, cached model paths, and recommended defaults."""
    import importlib

    importlib.invalidate_caches()
    has_pil = _has_module("PIL")
    has_numpy = _has_module("numpy")
    has_ort = _has_module("onnxruntime")
    has_torch = _has_module("torch")
    has_transformers = _has_module("transformers")
    has_cv2 = _has_module("cv2")
    has_manga_ocr = _has_module("manga_ocr")
    has_simple_lama = _has_module("simple_lama_inpainting")

    cuda_available = False
    if has_torch:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    models_dir = resolve_manga_models_dir()
    ctd_path = models_dir / DEFAULT_CTD_FILENAME
    if not ctd_path.is_file():
        alt_ctd = models_dir / "comic_text_detector" / DEFAULT_CTD_FILENAME
        if alt_ctd.is_file():
            ctd_path = alt_ctd
    rtdetr_dir = models_dir / "comic_text_and_bubble_detector"
    ysg_dir = models_dir / "ysgyolo"
    ysg_files = sorted(ysg_dir.glob("*.onnx")) if ysg_dir.is_dir() else []
    lama_onnx = models_dir / "lama" / "lama_fp32.onnx"
    if not lama_onnx.is_file():
        alt_lama = models_dir / "lama_fp32.onnx"
        if alt_lama.is_file():
            lama_onnx = alt_lama
    lama_pt = _find_cached_big_lama_pt(models_dir)

    can_rtdetr = has_torch and has_transformers and has_pil and has_numpy
    can_ctd = has_ort and has_pil and has_numpy
    can_ysg = has_ort and has_pil and has_numpy and bool(ysg_files)
    can_hybrid = can_rtdetr and can_ctd
    can_lama = (
        (has_simple_lama and has_pil)
        or (has_torch and has_numpy and has_pil)
        or (has_ort and has_numpy and has_pil and lama_onnx.is_file())
    )

    if can_hybrid:
        rec_detector = "hybrid"
    elif can_rtdetr:
        rec_detector = "rtdetr"
    elif can_ctd:
        rec_detector = "ctd"
    else:
        rec_detector = "vlm"

    if can_lama:
        rec_inpaint = "lama"
    elif has_cv2 and has_numpy:
        rec_inpaint = "opencv"
    else:
        rec_inpaint = "bubble_fill"

    return {
        "standalone": True,
        "models_dir": str(models_dir),
        "packages": {
            "PIL": has_pil,
            "numpy": has_numpy,
            "onnxruntime": has_ort,
            "torch": has_torch,
            "transformers": has_transformers,
            "cv2": has_cv2,
            "manga_ocr": has_manga_ocr,
            "simple_lama_inpainting": has_simple_lama,
        },
        "cuda_available": cuda_available,
        "models": {
            "ctd_onnx": str(ctd_path) if ctd_path.is_file() else "",
            "rtdetr_local": str(rtdetr_dir) if (rtdetr_dir / "config.json").is_file() else "",
            "ysg_onnx": str(ysg_files[0]) if ysg_files else "",
            "lama_onnx": str(lama_onnx) if lama_onnx.is_file() else "",
            "lama_pt": str(lama_pt) if lama_pt is not None else "",
        },
        "detectors": {
            "hybrid": can_hybrid,
            "rtdetr": can_rtdetr,
            "ctd": can_ctd,
            "ysgyolo": can_ysg,
            "vlm": has_pil,
        },
        "ocr_engines": {
            "vlm_batch": has_pil,
            "manga_ocr": has_manga_ocr and has_pil,
        },
        "inpaint_backends": {
            "lama": can_lama,
            "opencv": has_cv2 and has_numpy and has_pil,
            "bubble_fill": has_pil,
        },
        "recommended_detector": rec_detector,
        "recommended_inpaint": rec_inpaint,
        "fonts": discover_cjk_fonts(),
    }


# ==================== SELF-CONTAINED MODEL LOADERS & DECODERS ====================

def parse_include_classes(include_classes: str) -> set[str]:
    """Parse comma-separated class names or IDs into a normalized lowercase set."""
    raw = (include_classes or "").strip()
    if not raw:
        return set()
    return {part.strip().lower() for part in raw.split(",") if part.strip()}


def resolve_rtdetr_source(model_name_or_path: str = "") -> str:
    """Prefer local novel_pipeline/models/comic_text_and_bubble_detector/ if present, else HF ID."""
    candidate = (model_name_or_path or "").strip()
    models_dir = resolve_manga_models_dir()
    if candidate and candidate != DEFAULT_RTDETR_MODEL_ID:
        if os.path.isdir(candidate):
            return candidate
        in_models = models_dir / candidate
        if in_models.is_dir():
            return str(in_models)
        return candidate

    local_dir = models_dir / "comic_text_and_bubble_detector"
    if (local_dir / "config.json").is_file():
        return str(local_dir)
    return candidate or DEFAULT_RTDETR_MODEL_ID


def get_rtdetr_model(
    model_name_or_path: str = DEFAULT_RTDETR_MODEL_ID,
    force_cpu: bool = False,
) -> tuple[Any, Any, str]:
    """Load and cache (processor, model, device) for ogkalu/comic-text-and-bubble-detector."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers are required for RT-DETR detection. "
            "Install via: pip install -r requirements-manga.txt"
        ) from exc

    source = resolve_rtdetr_source(model_name_or_path)
    device = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    cache_key = (source, device)

    with _RTDETR_CACHE_LOCK:
        cached = _RTDETR_CACHE.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], device

        local_only = os.path.isdir(source)
        if local_only:
            processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
            model = AutoModelForObjectDetection.from_pretrained(source, local_files_only=True)
        else:
            try:
                processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
                model = AutoModelForObjectDetection.from_pretrained(source, local_files_only=True)
            except OSError:
                processor = AutoImageProcessor.from_pretrained(source, local_files_only=False)
                model = AutoModelForObjectDetection.from_pretrained(source, local_files_only=False)
        model.to(device)
        model.eval()
        print(f"[MANGA] RT-DETR loaded on {device} ({source})", flush=True)
        _RTDETR_CACHE[cache_key] = (processor, model)
        return processor, model, device


def _box_intersection_and_iou(a: list[int], b: list[int]) -> tuple[float, float]:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = float(max(0, a[2] - a[0]) * max(0, a[3] - a[1]))
    area_b = float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    return inter, iou


def deduplicate_detections(
    kept: list[dict[str, Any]],
    contain_thresh: float = 0.5,
    iou_thresh: float = 0.6,
) -> list[dict[str, Any]]:
    """Deduplicate overlapping detections and drop text boxes already inside bubbles."""
    if len(kept) <= 1:
        return list(kept)

    sorted_dets = sorted(kept, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    bubbles = [d for d in sorted_dets if str(d.get("class_name", "")).lower() == "bubble"]
    non_bubbles = [d for d in sorted_dets if str(d.get("class_name", "")).lower() != "bubble"]

    kept_bubbles: list[dict[str, Any]] = []
    for det in bubbles:
        box = det["box"]
        if any(_box_intersection_and_iou(box, kb["box"])[1] >= iou_thresh for kb in kept_bubbles):
            continue
        kept_bubbles.append(det)

    kept_non_bubbles: list[dict[str, Any]] = []
    for det in non_bubbles:
        box = det["box"]
        box_area = float(max(1, (box[2] - box[0]) * (box[3] - box[1])))
        inside_bubble = any(
            (_box_intersection_and_iou(box, kb["box"])[0] / box_area) >= contain_thresh
            for kb in kept_bubbles
        )
        if inside_bubble:
            continue
        if any(_box_intersection_and_iou(box, kn["box"])[1] >= iou_thresh for kn in kept_non_bubbles):
            continue
        kept_non_bubbles.append(det)

    combined = kept_bubbles + kept_non_bubbles
    combined.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    return combined


def is_thin_margin_text(
    rx1: float,
    ry1: float,
    rx2: float,
    ry2: float,
    orig_w: int,
    orig_h: int,
    class_name: str,
) -> bool:
    """Return True for ultra-thin margin/gutter note strips that distort OCR and should be kept as-is."""
    if class_name.strip().lower() == "bubble":
        return False
    rw = max(1.0, float(rx2 - rx1))
    rh = max(1.0, float(ry2 - ry1))
    short_side = min(rw, rh)
    long_side = max(rw, rh)
    aspect = long_side / short_side
    thin_limit = max(28.0, min(float(orig_w), float(orig_h)) * 0.025)
    return aspect >= 12.0 or (aspect >= 8.0 and short_side <= thin_limit)


def nms_boxes(boxes: Any, scores: Any, iou_thresh: float) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression on [N, 4] xyxy boxes."""
    import numpy as np

    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        min_area = np.minimum(areas[i], areas[order[1:]]) + 1e-6
        iomin = inter / min_area
        inds = np.where((iou <= iou_thresh) & (iomin <= 0.65))[0]
        order = order[inds + 1]
    return keep


def letterbox_rgb(pil_img: Any, input_size: int = 1024) -> tuple[Any, float, int, int]:
    """Resize RGB PIL image with top-left alignment and (114, 114, 114) right/bottom padding.

    Returns 4D NCHW float32 array `[1, 3, input_size, input_size]`, scale, new_w, new_h.
    """
    import numpy as np
    from PIL import Image

    orig_w, orig_h = pil_img.size
    scale = min(input_size / max(1, orig_w), input_size / max(1, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = pil_img.convert("RGB").resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (input_size, input_size), (114, 114, 114))
    canvas.paste(resized, (0, 0))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]
    return nchw, scale, new_w, new_h


def dilate_mask_u8(mask_uint8: Any, radius: int) -> Any:
    """Dilate a 2D uint8 (0/255) mask rapidly using cv2.dilate (preferred) or separable/PIL fallback."""
    if radius <= 0:
        return mask_uint8
    import numpy as np

    ksize = radius * 2 + 1
    try:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.dilate(mask_uint8, kernel, iterations=1)
    except ImportError:
        pass

    # Pure-NumPy separable 1D box max (O(H*W*K) instead of PIL MaxFilter's O(H*W*K^2))
    try:
        from numpy.lib.stride_tricks import sliding_window_view

        pad_x = np.pad(mask_uint8, ((0, 0), (radius, radius)), mode="edge")
        h_max = sliding_window_view(pad_x, ksize, axis=1).max(axis=-1)
        pad_y = np.pad(h_max, ((radius, radius), (0, 0)), mode="edge")
        return sliding_window_view(pad_y, ksize, axis=0).max(axis=-1).astype(np.uint8)
    except Exception:
        from PIL import Image, ImageFilter

        pil_m = Image.fromarray(mask_uint8, mode="L").filter(ImageFilter.MaxFilter(size=ksize))
        return np.asarray(pil_m, dtype=np.uint8)


def resolve_ctd_model_path(model_path: str = "", auto_download: bool = True) -> str:
    """Locate comictextdetector.pt.onnx locally in novel_pipeline/models/ or download on first run."""
    candidate = (model_path or "").strip()
    if candidate:
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"ComicTextDetector ONNX model not found: {candidate}")

    models_dir = resolve_manga_models_dir()
    for cand in (
        models_dir / DEFAULT_CTD_FILENAME,
        models_dir / "comic_text_detector" / DEFAULT_CTD_FILENAME,
    ):
        if cand.is_file():
            return str(cand)

    target_file = models_dir / DEFAULT_CTD_FILENAME
    if not auto_download:
        raise FileNotFoundError(
            f"{DEFAULT_CTD_FILENAME} not found in {models_dir}. "
            "Enable auto_download or place comictextdetector.pt.onnx there."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = target_file.with_suffix(".onnx.part")
    last_err: Exception | None = None
    for url in DEFAULT_CTD_URLS:
        try:
            print(f"[MANGA] Downloading {DEFAULT_CTD_FILENAME} to {target_file} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "novel-workbench/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_file, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_file, target_file)
            return str(target_file)
        except Exception as exc:
            last_err = exc
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {DEFAULT_CTD_FILENAME} to {target_file}: {last_err}") from last_err


def get_ctd_session(
    model_path: str = "",
    force_cpu: bool = False,
    auto_download: bool = True,
) -> Any:
    """Load and cache an onnxruntime.InferenceSession for comictextdetector.pt.onnx."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed. Install via: pip install onnxruntime (or onnxruntime-gpu)"
        ) from exc

    resolved = resolve_ctd_model_path(model_path=model_path, auto_download=auto_download)
    cache_key = (resolved, bool(force_cpu))

    with _CTD_CACHE_LOCK:
        cached = _CTD_SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached

        if not force_cpu and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        available = ort.get_available_providers()
        if force_cpu:
            providers = ["CPUExecutionProvider"]
        else:
            providers = [
                p
                for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or ["CPUExecutionProvider"]

        session = ort.InferenceSession(resolved, providers=providers)
        print(f"[MANGA] CTD ONNX loaded with {session.get_providers()} ({resolved})", flush=True)
        _CTD_SESSION_CACHE[cache_key] = session
        return session


def postprocess_ctd_outputs(
    outputs: list[Any],
    orig_w: int,
    orig_h: int,
    scale: float,
    new_w: int,
    new_h: int,
    conf_thresh: float = 0.4,
    iou_thresh: float = 0.45,
    mask_thresh: float = 0.35,
    mask_dilate: int = 7,
    box_padding: int = 4,
) -> tuple[list[list[int]], Any]:
    """Decode comictextdetector.pt.onnx outputs into pixel boxes and a 2D float32 mask [H, W]."""
    import numpy as np
    from PIL import Image

    blk_pred = None
    seg_pred = None
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 3 and arr.shape[-1] >= 6:
            blk_pred = arr[0]
        elif arr.ndim == 4 and arr.shape[1] == 1:
            seg_pred = arr[0, 0]

    boxes_out: list[list[int]] = []
    if blk_pred is not None and blk_pred.size > 0:
        obj_conf = blk_pred[:, 4]
        cls_conf = np.max(blk_pred[:, 5:], axis=1)
        scores = obj_conf * cls_conf
        valid = scores >= conf_thresh
        if np.any(valid):
            sel = blk_pred[valid]
            sel_scores = scores[valid]
            cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
            xyxy = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)
            keep = nms_boxes(xyxy, sel_scores, iou_thresh)
            pad = max(0, int(box_padding))
            for idx in keep:
                x1, y1, x2, y2 = xyxy[idx] / scale
                bx1 = max(0, min(orig_w, int(round(x1)) - pad))
                by1 = max(0, min(orig_h, int(round(y1)) - pad))
                bx2 = max(0, min(orig_w, int(round(x2)) + pad))
                by2 = max(0, min(orig_h, int(round(y2)) + pad))
                if bx2 > bx1 and by2 > by1:
                    boxes_out.append([bx1, by1, bx2, by2])

    if seg_pred is not None:
        if float(seg_pred.min()) < -0.01 or float(seg_pred.max()) > 1.01:
            seg_pred = 1.0 / (1.0 + np.exp(-np.clip(seg_pred, -20.0, 20.0)))
        cropped_seg = seg_pred[:new_h, :new_w]
        seg_u8 = np.clip(cropped_seg * 255.0, 0, 255).astype(np.uint8)
        seg_resized = Image.fromarray(seg_u8, mode="L").resize((orig_w, orig_h), Image.BILINEAR)
        seg_prob = np.asarray(seg_resized, dtype=np.float32) / 255.0
        bin_u8 = (seg_prob >= mask_thresh).astype(np.uint8) * 255
        bin_u8 = dilate_mask_u8(bin_u8, int(mask_dilate))
        full_mask = (bin_u8 > 0).astype(np.float32)
    else:
        full_mask = np.zeros((orig_h, orig_w), dtype=np.float32)

    return boxes_out, full_mask


def resolve_ysg_model_path(model_path: str = "") -> str:
    """Locate a YSGYolo ONNX file from an explicit path or novel_pipeline/models/ysgyolo/."""
    ysg_dir = resolve_manga_models_dir() / "ysgyolo"
    candidate = (model_path or "").strip()
    if candidate:
        if os.path.isfile(candidate):
            return candidate
        in_dir = ysg_dir / candidate
        if in_dir.is_file():
            return str(in_dir)
        raise FileNotFoundError(f"YSGYolo ONNX model not found: {candidate}")

    default_file = ysg_dir / DEFAULT_YSG_FILENAME
    if default_file.is_file():
        return str(default_file)
    if ysg_dir.is_dir():
        onnx_files = sorted(ysg_dir.glob("*.onnx"))
        if onnx_files:
            return str(onnx_files[0])
    raise FileNotFoundError(
        f"No ONNX model found in {ysg_dir}. Place {DEFAULT_YSG_FILENAME} there or specify model_path."
    )


def load_ysg_classes(model_file: str) -> list[str]:
    candidates = [
        Path(model_file).resolve().parent / "classes.txt",
        resolve_manga_models_dir() / "ysgyolo" / "classes.txt",
    ]
    for path in candidates:
        if path.is_file():
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
    return []


def get_ysg_session(model_path: str = "", force_cpu: bool = False) -> tuple[Any, str]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed. Install via: pip install onnxruntime (or onnxruntime-gpu)"
        ) from exc

    resolved = resolve_ysg_model_path(model_path=model_path)
    cache_key = (resolved, bool(force_cpu))
    with _YSG_CACHE_LOCK:
        cached = _YSG_SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached, resolved
        if not force_cpu and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        available = ort.get_available_providers()
        providers = (
            ["CPUExecutionProvider"]
            if force_cpu
            else [
                p
                for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                if p in available
            ]
            or ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(resolved, providers=providers)
        _YSG_SESSION_CACHE[cache_key] = session
        return session, resolved


def decode_yolo_onnx_outputs(
    outputs: list[Any],
    orig_w: int,
    orig_h: int,
    scale: float,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    class_names: list[str] | None = None,
    include_classes: set[str] | None = None,
    box_padding: int = 4,
) -> list[dict[str, Any]]:
    """Decode Ultralytics YOLO26/YOLO11/YOLOv8 ONNX outputs and filter by class names."""
    import numpy as np

    if not outputs:
        return []
    arr = np.asarray(outputs[0])
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    raw_dets: list[dict[str, Any]] = []
    pad = int(box_padding)

    if arr.shape[1] == 6:
        scores = arr[:, 4]
        valid = scores >= conf_thresh
        sel = arr[valid]
        if sel.size > 0:
            xyxy = sel[:, :4].astype(np.float32)
            sel_scores = sel[:, 4].astype(np.float32)
            sel_cls = sel[:, 5].astype(np.int32)
            for idx in nms_boxes(xyxy, sel_scores, iou_thresh):
                x1, y1, x2, y2 = xyxy[idx] / scale
                bx1 = max(0, min(orig_w, int(round(x1)) - pad))
                by1 = max(0, min(orig_h, int(round(y1)) - pad))
                bx2 = max(0, min(orig_w, int(round(x2)) + pad))
                by2 = max(0, min(orig_h, int(round(y2)) + pad))
                if bx2 > bx1 and by2 > by1:
                    raw_dets.append({
                        "box": [bx1, by1, bx2, by2],
                        "score": float(sel_scores[idx]),
                        "class_id": int(sel_cls[idx]),
                    })
    else:
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        if arr.shape[1] < 5:
            return []
        cls_scores = arr[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        best_scores = cls_scores[np.arange(len(arr)), cls_ids]
        valid = best_scores >= conf_thresh
        if np.any(valid):
            sel = arr[valid]
            sel_scores = best_scores[valid].astype(np.float32)
            sel_cls = cls_ids[valid].astype(np.int32)
            cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
            xyxy = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)
            for idx in nms_boxes(xyxy, sel_scores, iou_thresh):
                x1, y1, x2, y2 = xyxy[idx] / scale
                bx1 = max(0, min(orig_w, int(round(x1)) - pad))
                by1 = max(0, min(orig_h, int(round(y1)) - pad))
                bx2 = max(0, min(orig_w, int(round(x2)) + pad))
                by2 = max(0, min(orig_h, int(round(y2)) + pad))
                if bx2 > bx1 and by2 > by1:
                    raw_dets.append({
                        "box": [bx1, by1, bx2, by2],
                        "score": float(sel_scores[idx]),
                        "class_id": int(sel_cls[idx]),
                    })

    names = class_names or []
    allowed = include_classes or set()
    out: list[dict[str, Any]] = []
    for d in raw_dets:
        cid = d["class_id"]
        cname = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        if allowed and cname.lower() not in allowed and str(cid) not in allowed:
            continue
        out.append({
            "box": d["box"],
            "score": round(d["score"], 4),
            "class_name": cname,
        })
    return out


def get_or_load_manga_ocr(
    model_name_or_path: str = DEFAULT_MANGA_OCR_MODEL,
    force_cpu: bool = False,
) -> Any:
    """Load and cache a local MangaOcr instance."""
    try:
        from manga_ocr import MangaOcr
    except ImportError as exc:
        raise RuntimeError(
            "manga-ocr is not installed. Install via: pip install manga-ocr"
        ) from exc

    resolved = (model_name_or_path or "").strip() or DEFAULT_MANGA_OCR_MODEL
    key = (resolved, bool(force_cpu))
    with _MANGA_OCR_LOCK:
        cached = _MANGA_OCR_CACHE.get(key)
        if cached is not None:
            return cached
        inst = MangaOcr(pretrained_model_name_or_path=resolved, force_cpu=bool(force_cpu))
        _MANGA_OCR_CACHE[key] = inst
        return inst


# ==================== READING ORDER & COLOR SAMPLING ====================

def sort_bubbles_reading_order(
    bubbles: list[dict[str, Any]],
    reading_order: str = "manga_rtl",
    row_tolerance: float = 0.5,
) -> list[dict[str, Any]]:
    """Sort bubble dicts (each having 'box': [x1, y1, x2, y2]) in band-clustered manga reading order."""
    if len(bubbles) <= 1:
        return list(bubbles)

    ro_norm = str(reading_order or "manga_rtl").strip().lower()
    if ro_norm == "rtl":
        ro_norm = "manga_rtl"
    elif ro_norm == "ltr":
        ro_norm = "ltr_ttb"

    if ro_norm == "keep_original":
        return list(bubbles)

    wrapped = []
    for idx, b in enumerate(bubbles):
        x1, y1, x2, y2 = [int(v) for v in b["box"][:4]]
        wrapped.append({
            "orig_index": idx,
            "box": [x1, y1, x2, y2],
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "w": max(1, x2 - x1),
            "h": max(1, y2 - y1),
            "_payload": b,
        })

    if ro_norm == "top_to_bottom":
        ordered = sorted(wrapped, key=lambda e: (e["cy"], -e["cx"]))
        return [e["_payload"] for e in ordered]
    if ro_norm == "right_to_left":
        ordered = sorted(wrapped, key=lambda e: (-e["cx"], e["cy"]))
        return [e["_payload"] for e in ordered]

    by_y = sorted(wrapped, key=lambda e: (e["cy"], e["box"][1]))
    tol = max(0.0, float(row_tolerance))
    bands: list[list[dict[str, Any]]] = []
    current_band: list[dict[str, Any]] = [by_y[0]]
    band_ref_cy = by_y[0]["cy"]
    band_avg_h = float(by_y[0]["h"])

    for entry in by_y[1:]:
        threshold = max(band_avg_h, float(entry["h"])) * tol
        if abs(entry["cy"] - band_ref_cy) <= threshold:
            current_band.append(entry)
            n = len(current_band)
            band_ref_cy = sum(item["cy"] for item in current_band) / n
            band_avg_h = sum(item["h"] for item in current_band) / n
        else:
            bands.append(current_band)
            current_band = [entry]
            band_ref_cy = entry["cy"]
            band_avg_h = float(entry["h"])
    bands.append(current_band)

    reverse_x = ro_norm == "manga_rtl"
    result: list[dict[str, Any]] = []
    for band in bands:
        band.sort(key=lambda e: (-e["cx"] if reverse_x else e["cx"], e["cy"]))
        result.extend(item["_payload"] for item in band)
    return result


def _color_luminance(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def sample_bubble_text_color(pil_img: Any, box: list[int]) -> str | None:
    """Sample dominant foreground text color hex (#RRGGBB) from a cropped bubble."""
    if pil_img is None or not hasattr(pil_img, "crop") or not hasattr(pil_img, "size"):
        return None
    try:
        import numpy as np

        w, h = pil_img.size
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        crop = pil_img.crop((x1, y1, x2, y2)).convert("RGB")
        arr = np.asarray(crop, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] < 4 or arr.shape[1] < 4 or arr.shape[2] < 3:
            return None

        ch, cw = arr.shape[:2]
        if ch >= 24 and cw >= 24:
            iy = int(ch * 0.12)
            ix = int(cw * 0.12)
            inner = arr[iy : ch - iy, ix : cw - ix]
        else:
            inner = arr

        pixels = inner.reshape(-1, 3)
        bg_rgb = np.median(pixels, axis=0)
        dist = np.linalg.norm(pixels - bg_rgb, axis=1)
        fg_thresh = max(35.0, float(np.percentile(dist, 80)))
        fg_pixels = pixels[dist >= fg_thresh]
        if len(fg_pixels) < 5:
            return None

        chroma = fg_pixels.max(axis=1) - fg_pixels.min(axis=1)
        chrom_mask = chroma >= 40.0
        if int(np.sum(chrom_mask)) >= max(10, int(len(fg_pixels) * 0.20)):
            chrom_pixels = fg_pixels[chrom_mask]
            chrom_vals = chroma[chrom_mask]
            top_mask = chrom_vals >= float(np.percentile(chrom_vals, 50))
            top_pixels = chrom_pixels[top_mask] if int(np.sum(top_mask)) > 0 else chrom_pixels
            med = np.median(top_pixels, axis=0)
            r, g, b = (max(0, min(255, int(round(float(c))))) for c in med[:3])
            return f"#{r:02X}{g:02X}{b:02X}"

        strict_thresh = max(35.0, float(np.percentile(dist, 85)))
        strict_fg = pixels[dist >= strict_thresh]
        if len(strict_fg) < 5:
            strict_fg = fg_pixels
        med = np.median(strict_fg, axis=0)
        r, g, b = (max(0, min(255, int(round(float(c))))) for c in med[:3])
        med_chroma = max(r, g, b) - min(r, g, b)
        lum = _color_luminance((r, g, b))
        if med_chroma < 25 and lum < 55.0:
            return "#000000"
        if med_chroma < 25 and lum > 205.0:
            return "#FFFFFF"
        return f"#{r:02X}{g:02X}{b:02X}"
    except Exception:
        return None


# ==================== MASKING & INPAINTING ====================

def clip_mask_to_boxes_pil(
    mask_img: Any,
    boxes: list[list[int]],
    pad: int = 0,
) -> Any:
    """Strictly restrict a grayscale 'L' mask so every pixel outside `boxes` is 0."""
    from PIL import Image, ImageChops, ImageDraw

    mask_l = mask_img.convert("L")
    w, h = mask_l.size
    if not boxes:
        return Image.new("L", (w, h), 0)

    gate = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(gate)
    p = max(0, int(pad))
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        x1 = max(0, min(w, int(box[0]) - p))
        y1 = max(0, min(h, int(box[1]) - p))
        x2 = max(0, min(w, int(box[2]) + p))
        y2 = max(0, min(h, int(box[3]) + p))
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], fill=255)
    return ImageChops.darker(mask_l, gate)


def generate_box_mask_pil(
    width: int,
    height: int,
    boxes: list[list[int]],
    inset_ratio: float = 0.08,
    dilate: int = 0,
) -> Any:
    """Create a grayscale 'L' PIL mask (0/255) from bubble bounding boxes."""
    from PIL import Image, ImageDraw, ImageFilter

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        ix = int(bw * max(0.0, min(0.35, inset_ratio)))
        iy = int(bh * max(0.0, min(0.35, inset_ratio)))
        rx1 = max(0, x1 + ix)
        ry1 = max(0, y1 + iy)
        rx2 = min(width, max(rx1 + 1, x2 - ix))
        ry2 = min(height, max(ry1 + 1, y2 - iy))
        draw.rectangle([rx1, ry1, rx2, ry2], fill=255)
    if dilate > 0:
        mask = mask.filter(ImageFilter.MaxFilter(size=dilate * 2 + 1))
    return mask


def _sample_border_bg_color(pil_img: Any, box: list[int]) -> tuple[int, int, int]:
    """Sample median RGB along the inner border of `box` using pure PIL (no numpy required)."""
    w, h = pil_img.size
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))
    rgb = pil_img.convert("RGB")
    samples: list[tuple[int, int, int]] = []
    step_x = max(1, (x2 - x1) // 16)
    step_y = max(1, (y2 - y1) // 16)
    for x in range(x1, x2, step_x):
        samples.append(rgb.getpixel((x, y1)))
        samples.append(rgb.getpixel((x, min(h - 1, y2 - 1))))
    for y in range(y1, y2, step_y):
        samples.append(rgb.getpixel((x1, y)))
        samples.append(rgb.getpixel((min(w - 1, x2 - 1), y)))
    if not samples:
        return (255, 255, 255)
    rs = sorted(p[0] for p in samples)
    gs = sorted(p[1] for p in samples)
    bs = sorted(p[2] for p in samples)
    mid = len(samples) // 2
    return (rs[mid], gs[mid], bs[mid])


def inpaint_bubble_fill_pil(
    pil_img: Any,
    bubbles: list[dict[str, Any]],
    mask_img: Any | None = None,
) -> Any:
    """Pure-PIL smart bubble-fill fallback: fills masked areas inside each bubble with its border color."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    base = pil_img.convert("RGB").copy()
    w, h = base.size
    mask_l = mask_img.convert("L").resize((w, h), Image.NEAREST) if mask_img is not None else None

    if bubbles:
        for b in bubbles:
            box = b.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            bg = _sample_border_bg_color(base, [x1, y1, x2, y2])
            local_mask = Image.new("L", (w, h), 0)
            if mask_l is not None:
                box_gate = Image.new("L", (w, h), 0)
                ImageDraw.Draw(box_gate).rectangle(
                    [max(0, x1 - 4), max(0, y1 - 4), min(w, x2 + 4), min(h, y2 + 4)],
                    fill=255,
                )
                local_mask = ImageChops.darker(mask_l, box_gate)
            if local_mask.getbbox() is None:
                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)
                ix = int(bw * 0.08)
                iy = int(bh * 0.08)
                ImageDraw.Draw(local_mask).ellipse(
                    [max(0, x1 + ix), max(0, y1 + iy), min(w, max(x1 + ix + 1, x2 - ix)), min(h, max(y1 + iy + 1, y2 - iy))],
                    fill=255,
                )
            feathered = local_mask.filter(ImageFilter.GaussianBlur(radius=1.5))
            fill_layer = Image.new("RGB", (w, h), bg)
            base = Image.composite(fill_layer, base, feathered)
    elif mask_l is not None and mask_l.getbbox() is not None:
        feathered = mask_l.filter(ImageFilter.GaussianBlur(radius=1.5))
        fill_layer = Image.new("RGB", (w, h), (255, 255, 255))
        base = Image.composite(fill_layer, base, feathered)
    return base


def _ensure_big_lama_pt() -> Path:
    cached = _find_cached_big_lama_pt()
    if cached is not None:
        return cached
    target = resolve_manga_models_dir() / "lama" / "big-lama.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".pt.tmp")
    print(f"[MANGA] Downloading LaMa TorchScript weights to {target} ...", flush=True)
    req = urllib.request.Request(BIG_LAMA_PT_URL, headers={"User-Agent": "novel-workbench/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.replace(tmp, target)
    return target


def _run_torch_big_lama(rgb: Any, eff_mask: Any, force_cpu: bool = False) -> Any:
    """Run native PyTorch TorchScript big-lama.pt without needing simple-lama-inpainting's Pillow<10 pin."""
    global _TORCH_LAMA_MODEL, _TORCH_LAMA_DEVICE
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    dev_str = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    with _LAMA_CACHE_LOCK:
        if _TORCH_LAMA_MODEL is None or _TORCH_LAMA_DEVICE != dev_str:
            pt_path = _ensure_big_lama_pt()
            model = torch.jit.load(str(pt_path), map_location=dev_str)
            model.eval()
            model.to(dev_str)
            _TORCH_LAMA_MODEL = model
            _TORCH_LAMA_DEVICE = dev_str
        model = _TORCH_LAMA_MODEL

    img_np = np.asarray(rgb, dtype=np.float32) / 255.0
    mask_np = (np.asarray(eff_mask, dtype=np.uint8) > 127).astype(np.float32)
    h, w = mask_np.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8

    img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)
    if pad_h or pad_w:
        pad_mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        img_t = F.pad(img_t, (0, pad_w, 0, pad_h), mode=pad_mode)
        mask_t = F.pad(mask_t, (0, pad_w, 0, pad_h), mode=pad_mode)

    with torch.inference_mode():
        out_t = model(img_t.to(dev_str), mask_t.to(dev_str))
    out_t = out_t[0, :, :h, :w].detach().cpu()
    if float(out_t.max()) <= 1.5:
        out_t = out_t * 255.0
    out_np = out_t.clamp(0.0, 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
    return Image.fromarray(out_np, mode="RGB")


def _get_simple_lama(force_cpu: bool = False) -> Any:
    global _LAMA_MODEL
    with _LAMA_CACHE_LOCK:
        if _LAMA_MODEL is not None:
            return _LAMA_MODEL
        from simple_lama_inpainting import SimpleLama

        if force_cpu:
            import torch

            _LAMA_MODEL = SimpleLama(device=torch.device("cpu"))
        else:
            _LAMA_MODEL = SimpleLama()
        return _LAMA_MODEL


def inpaint_image(
    pil_img: Any,
    mask_img: Any | None,
    bubbles: list[dict[str, Any]],
    backend: str = "auto",
    force_cpu: bool = False,
) -> tuple[Any, str]:
    """
    Erase text on `pil_img` using requested backend ('auto'|'lama'|'opencv'|'bubble_fill').
    Returns (cleaned_pil_image, actual_backend_used).
    """
    from PIL import Image

    req = (backend or "auto").strip().lower()
    if req not in ("auto", "lama", "opencv", "bubble_fill"):
        raise ValueError(f"Unsupported inpaint backend: {backend!r}")

    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    eff_mask = (
        mask_img.convert("L").resize((w, h), Image.NEAREST)
        if mask_img is not None
        else generate_box_mask_pil(w, h, [b["box"] for b in bubbles if isinstance(b.get("box"), list)])
    )
    if eff_mask.getbbox() is None:
        return rgb.copy(), "noop"

    order = ["lama", "opencv", "bubble_fill"] if req == "auto" else [req]
    last_err: Exception | None = None
    for cand in order:
        if cand == "lama":
            if _has_module("simple_lama_inpainting"):
                try:
                    lama = _get_simple_lama(force_cpu=force_cpu)
                    out = lama(rgb, eff_mask)
                    if out.size != rgb.size:
                        out = out.resize(rgb.size, Image.LANCZOS)
                    return out.convert("RGB"), "lama"
                except Exception as exc:
                    last_err = exc
                    if req == "lama" and not (_has_module("torch") and _has_module("numpy")):
                        raise RuntimeError(f"LaMa inpainting failed: {exc}") from exc
            if _has_module("torch") and _has_module("numpy"):
                try:
                    out = _run_torch_big_lama(rgb, eff_mask, force_cpu=force_cpu)
                    return out, "lama"
                except Exception as exc:
                    last_err = exc
                    if req == "lama":
                        raise RuntimeError(f"LaMa TorchScript inpainting failed: {exc}") from exc
            elif req == "lama":
                raise RuntimeError(
                    "LaMa requires PyTorch + NumPy (pip install -r requirements-manga.txt) or simple-lama-inpainting."
                )
        elif cand == "opencv":
            if _has_module("cv2") and _has_module("numpy"):
                try:
                    import cv2
                    import numpy as np

                    img_np = np.asarray(rgb, dtype=np.uint8)
                    mask_np = (np.asarray(eff_mask, dtype=np.uint8) > 127).astype(np.uint8) * 255
                    res_np = cv2.inpaint(img_np, mask_np, 5, cv2.INPAINT_TELEA)
                    return Image.fromarray(res_np, mode="RGB"), "opencv"
                except Exception as exc:
                    last_err = exc
                    if req == "opencv":
                        raise RuntimeError(f"OpenCV inpainting failed: {exc}") from exc
            elif req == "opencv":
                raise RuntimeError("opencv-python is not installed. Install via: pip install opencv-python-headless")
        elif cand == "bubble_fill":
            return inpaint_bubble_fill_pil(rgb, bubbles, eff_mask), "bubble_fill"

    if last_err is not None:
        raise RuntimeError(f"All inpainting backends failed: {last_err}") from last_err
    return inpaint_bubble_fill_pil(rgb, bubbles, eff_mask), "bubble_fill"


# ==================== STANDALONE CJK MANGA TYPESETTING ENGINE ====================

def _parse_hex_color(color_str: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    val = (color_str or "").strip().lower()
    if val == "black":
        return (0, 0, 0)
    if val == "white":
        return (255, 255, 255)
    s = val.lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def _load_pil_font(font_file: str | None, size: int) -> Any:
    from PIL import ImageFont

    if font_file:
        try:
            return ImageFont.truetype(font_file, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _measure_text_width(draw: Any, text: str, font: Any) -> float:
    if not text:
        return 0.0
    if hasattr(draw, "textlength"):
        return float(draw.textlength(text, font=font))
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def _wrap_horizontal(draw: Any, text: str, font: Any, max_width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in (text or "").splitlines() or [""]:
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            trial = current + ch
            if current and _measure_text_width(draw, trial, font) > max_width:
                if ch in _NO_LINE_START_PUNCT and len(current) > 1:
                    lines.append(current[:-1])
                    current = current[-1] + ch
                else:
                    lines.append(current)
                    current = ch
            else:
                current = trial
        if current:
            lines.append(current)
    return lines or [""]


def _wrap_horizontal_balanced(draw: Any, text: str, font: Any, max_width: float) -> list[str]:
    lines = _wrap_horizontal(draw, text, font, max_width)
    if len(lines) <= 1 or "\n" in (text or "").strip():
        return lines
    target_count = len(lines)
    lo = max_width * 0.45
    hi = max_width
    best = lines
    for _ in range(8):
        mid = (lo + hi) / 2.0
        candidate = _wrap_horizontal(draw, text, font, mid)
        if len(candidate) <= target_count:
            best = candidate
            hi = mid
        else:
            lo = mid
    return best


def _tokenize_vertical(paragraph: str) -> list[str]:
    if not paragraph:
        return []
    tokens: list[str] = []
    pos = 0
    for match in _TCY_PATTERN.finditer(paragraph):
        start, end = match.span()
        if start > pos:
            tokens.extend(list(paragraph[pos:start]))
        tokens.append(match.group(0))
        pos = end
    if pos < len(paragraph):
        tokens.extend(list(paragraph[pos:]))
    return tokens


def _wrap_vertical_cells(text: str, max_cells_per_col: int) -> list[list[str]]:
    cols: list[list[str]] = []
    limit = max(1, max_cells_per_col)
    for paragraph in (text or "").splitlines() or [""]:
        if not paragraph:
            cols.append([])
            continue
        tokens = _tokenize_vertical(paragraph)
        idx = 0
        while idx < len(tokens):
            chunk = tokens[idx : idx + limit]
            idx += limit
            if idx < len(tokens) and tokens[idx][0] in _NO_LINE_START_PUNCT and len(chunk) > 1:
                cols.append(chunk[:-1])
                idx -= 1
            else:
                cols.append(chunk)
    return cols or [[]]


def _wrap_vertical_cells_balanced(text: str, max_cells_per_col: int) -> list[list[str]]:
    cols = _wrap_vertical_cells(text, max_cells_per_col)
    if len(cols) <= 1 or "\n" in (text or "").strip():
        return cols
    target_cols = len(cols)
    lo = 1
    hi = max_cells_per_col
    best = cols
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _wrap_vertical_cells(text, mid)
        if len(candidate) <= target_cols:
            best = candidate
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def _estimate_box_brightness(page_img: Any, box: list[int]) -> float | None:
    if page_img is None or not hasattr(page_img, "size") or not hasattr(page_img, "crop"):
        return None
    try:
        w, h = page_img.size
        x1 = max(0, min(int(w), int(box[0])))
        y1 = max(0, min(int(h), int(box[1])))
        x2 = max(0, min(int(w), int(box[2])))
        y2 = max(0, min(int(h), int(box[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = page_img.crop((x1, y1, x2, y2)).convert("L")
        hist = crop.histogram()
        total = sum(hist)
        if total <= 0:
            return None
        return sum(val * cnt for val, cnt in enumerate(hist)) / float(total)
    except Exception:
        return None


def _resolve_bubble_colors(
    page_img: Any,
    box: list[int],
    text_color: tuple[int, int, int],
    stroke_color: tuple[int, int, int],
    stroke_width: int,
    auto_contrast: bool = True,
    dark_threshold: float = 110.0,
    sampled_text_color: str | None = None,
    preserve_text_color: bool = True,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    if preserve_text_color and isinstance(sampled_text_color, str):
        s = sampled_text_color.strip()
        if s.startswith("#") and len(s) == 7:
            try:
                sampled_fg = (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
            except ValueError:
                sampled_fg = None
            if sampled_fg is not None:
                if _color_luminance(sampled_fg) >= 155.0:
                    return sampled_fg, (0, 0, 0), max(int(stroke_width), 3)
                brightness = _estimate_box_brightness(page_img, box)
                sw = (
                    max(int(stroke_width), 3)
                    if (brightness is not None and brightness < dark_threshold)
                    else int(stroke_width)
                )
                return sampled_fg, (255, 255, 255), sw

    if not auto_contrast:
        return text_color, stroke_color, stroke_width
    brightness = _estimate_box_brightness(page_img, box)
    if brightness is not None and brightness < dark_threshold:
        if _color_luminance(text_color) < 128.0 and _color_luminance(stroke_color) >= 128.0:
            return stroke_color, text_color, max(int(stroke_width), 3)
    return text_color, stroke_color, stroke_width


def _oval_fits_horizontal(
    draw: Any,
    lines: list[str],
    font: Any,
    step: float,
    inner_w: float,
    inner_h: float,
) -> bool:
    total_h = len(lines) * step
    if total_h > inner_h:
        return False
    start_y_rel = -total_h / 2.0 + step / 2.0
    half_h = max(1.0, inner_h / 2.0)
    for idx, line in enumerate(lines):
        dy = abs(start_y_rel + idx * step)
        ratio = min(0.95, dy / half_h)
        avail_w = inner_w * max(0.55, math.sqrt(max(0.0, 1.0 - ratio * ratio)))
        if _measure_text_width(draw, line, font) > avail_w:
            return False
    return True


def _normalize_typeset_text(text: str) -> str:
    if not text:
        return ""
    result = text
    for variant in ("⋯", "⋮", "︙", "︰", "‥"):
        result = result.replace(variant, "…")
    result = re.sub(r"\.{6,}", "……", result)
    result = re.sub(r"\.{3,5}", "…", result)
    result = re.sub(r"(?<=…)\s+(?=…)", "", result)
    return result


def _draw_ellipsis(
    draw: Any,
    cx: float,
    cy: float,
    size: int,
    text_color: tuple[int, int, int],
    stroke_color: tuple[int, int, int],
    stroke_width: int,
    vertical: bool = True,
) -> None:
    r = max(1.5, size * 0.085)
    offset = size * 0.30
    centers = (
        [(cx, cy - offset), (cx, cy), (cx, cy + offset)]
        if vertical
        else [(cx - offset, cy), (cx, cy), (cx + offset, cy)]
    )
    if stroke_width > 0:
        sr = r + stroke_width
        for dx, dy in centers:
            draw.ellipse([dx - sr, dy - sr, dx + sr, dy + sr], fill=stroke_color)
    for dx, dy in centers:
        draw.ellipse([dx - r, dy - r, dx + r, dy + r], fill=text_color)


def _draw_rotated_char(
    page_img: Any,
    ch: str,
    cx: float,
    cy: float,
    font: Any,
    size: int,
    text_color: tuple[int, int, int],
    stroke_color: tuple[int, int, int],
    stroke_width: int,
) -> None:
    from PIL import Image, ImageDraw

    cell = max(16, int(size * 2 + stroke_width * 4))
    tile = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    tile_draw = ImageDraw.Draw(tile)
    tile_draw.text(
        (cell / 2.0, cell / 2.0),
        ch,
        font=font,
        fill=(*text_color, 255),
        anchor="mm",
        stroke_width=stroke_width,
        stroke_fill=(*stroke_color, 255),
    )
    rotated = tile.rotate(-90, resample=Image.BICUBIC)
    px = int(round(cx - cell / 2.0))
    py = int(round(cy - cell / 2.0))
    page_img.paste(rotated, (px, py), rotated)


def _fit_and_draw_bubble(
    draw: Any,
    text: str,
    box: list[int],
    font_file: str | None,
    orientation: str = "auto",
    padding_ratio: float = 0.08,
    max_font_size: int = 42,
    min_font_size: int = 12,
    line_spacing: float = 1.25,
    text_color: tuple[int, int, int] = (0, 0, 0),
    stroke_color: tuple[int, int, int] = (255, 255, 255),
    stroke_width: int = 2,
    page_img: Any = None,
) -> None:
    clean_text = _normalize_typeset_text((text or "").strip())
    if not clean_text:
        return

    x1, y1, x2, y2 = box
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * max(0.0, min(0.45, padding_ratio)))
    pad_y = int(box_h * max(0.0, min(0.45, padding_ratio)))
    inner_w = max(8, box_w - 2 * pad_x)
    inner_h = max(8, box_h - 2 * pad_y)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    use_vertical = orientation == "vertical" or (orientation == "auto" and box_h > box_w * 1.25)
    hi = max(min_font_size, max_font_size)
    lo = max(6, min_font_size)

    chosen_size = lo
    chosen_font = _load_pil_font(font_file, lo)
    chosen_layout: Any = [clean_text]
    chosen_step = float(lo) * line_spacing

    for size in range(hi, lo - 1, -2):
        font = _load_pil_font(font_file, size)
        step = size * line_spacing
        if use_vertical:
            safe_h = inner_h * 0.92
            safe_w = inner_w * 0.94
            max_chars = max(1, int(safe_h // step))
            cols = _wrap_vertical_cells_balanced(clean_text, max_chars)
            total_w = len(cols) * step
            max_col_h = max((len(c) * step for c in cols), default=step)
            if total_w <= safe_w and max_col_h <= safe_h:
                chosen_size = size
                chosen_font = font
                chosen_layout = cols
                chosen_step = step
                break
        else:
            lines = _wrap_horizontal_balanced(draw, clean_text, font, inner_w)
            if _oval_fits_horizontal(draw, lines, font, step, inner_w, inner_h):
                chosen_size = size
                chosen_font = font
                chosen_layout = lines
                chosen_step = step
                break
    else:
        if use_vertical:
            max_chars = max(1, int((inner_h * 0.86) // chosen_step))
            chosen_layout = _wrap_vertical_cells_balanced(clean_text, max_chars)
        else:
            chosen_layout = _wrap_horizontal_balanced(draw, clean_text, chosen_font, inner_w)

    if use_vertical:
        num_cols = len(chosen_layout)
        total_w = num_cols * chosen_step
        start_x = cx + total_w / 2.0 - chosen_step / 2.0
        corner_dx = chosen_size * 0.22
        corner_dy = -chosen_size * 0.22
        tcy_font: Any = None
        for col_idx, col_cells in enumerate(chosen_layout):
            col_x = start_x - col_idx * chosen_step
            col_h = len(col_cells) * chosen_step
            start_y = cy - col_h / 2.0 + chosen_step / 2.0
            for row_idx, token in enumerate(col_cells):
                if len(token) > 1:
                    if tcy_font is None:
                        tcy_font = _load_pil_font(font_file, max(6, int(round(chosen_size * 0.72))))
                    ch_y = start_y + row_idx * chosen_step
                    draw.text(
                        (col_x, ch_y),
                        token,
                        font=tcy_font,
                        fill=text_color,
                        anchor="mm",
                        stroke_width=stroke_width,
                        stroke_fill=stroke_color,
                    )
                    continue
                ch = token
                ch_x = col_x + (corner_dx if ch in _VERTICAL_CORNER_PUNCT else 0.0)
                ch_y = start_y + row_idx * chosen_step + (corner_dy if ch in _VERTICAL_CORNER_PUNCT else 0.0)
                if ch == "…":
                    _draw_ellipsis(
                        draw=draw,
                        cx=ch_x,
                        cy=ch_y,
                        size=chosen_size,
                        text_color=text_color,
                        stroke_color=stroke_color,
                        stroke_width=stroke_width,
                        vertical=True,
                    )
                elif ch in _VERTICAL_ROTATE_CHARS and page_img is not None:
                    _draw_rotated_char(
                        page_img=page_img,
                        ch=ch,
                        cx=ch_x,
                        cy=ch_y,
                        font=chosen_font,
                        size=chosen_size,
                        text_color=text_color,
                        stroke_color=stroke_color,
                        stroke_width=stroke_width,
                    )
                else:
                    draw.text(
                        (ch_x, ch_y),
                        ch,
                        font=chosen_font,
                        fill=text_color,
                        anchor="mm",
                        stroke_width=stroke_width,
                        stroke_fill=stroke_color,
                    )
    else:
        num_lines = len(chosen_layout)
        total_h = num_lines * chosen_step
        start_y = cy - total_h / 2.0 + chosen_step / 2.0
        for line_idx, line_str in enumerate(chosen_layout):
            line_y = start_y + line_idx * chosen_step
            draw.text(
                (cx, line_y),
                line_str,
                font=chosen_font,
                fill=text_color,
                anchor="mm",
                stroke_width=stroke_width,
                stroke_fill=stroke_color,
            )


def typeset_page_pil(
    clean_img: Any,
    bubbles: list[dict[str, Any]],
    *,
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
) -> Any:
    """Render translated bubble texts onto `clean_img` using the standalone CJK manga typesetter."""
    from PIL import ImageDraw

    page = clean_img.convert("RGB").copy()
    if not bubbles:
        return page

    draw = ImageDraw.Draw(page)
    fg_rgb = _parse_hex_color(text_color, (0, 0, 0))
    bg_rgb = _parse_hex_color(stroke_color, (255, 255, 255))
    font_file = find_cjk_font(font_path)

    for b in bubbles:
        if not isinstance(b, dict):
            continue
        box = b.get("box")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        text = b.get("translated_text")
        if text is None or not str(text).strip():
            text = b.get("text") or ""
        text_s = str(text).strip()
        if not text_s:
            continue

        box_int = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
        b_orient = str(b.get("orientation") or orientation or "auto").strip().lower()
        if b_orient not in ("auto", "vertical", "horizontal"):
            b_orient = orientation or "auto"
        b_max = int(b.get("font_size_override") or 0) or int(max_font_size)
        b_min = min(int(min_font_size), b_max)

        item_fg, item_stroke, item_sw = _resolve_bubble_colors(
            page_img=page,
            box=box_int,
            text_color=fg_rgb,
            stroke_color=bg_rgb,
            stroke_width=int(stroke_width),
            auto_contrast=bool(auto_contrast),
            sampled_text_color=b.get("text_color"),
            preserve_text_color=bool(preserve_text_color),
        )
        item_pad = (
            min(float(padding_ratio), 0.03)
            if str(b.get("class_name") or "").lower() == "text_free"
            else float(padding_ratio)
        )
        _fit_and_draw_bubble(
            draw=draw,
            text=text_s,
            box=box_int,
            font_file=font_file,
            orientation=b_orient,
            padding_ratio=item_pad,
            max_font_size=b_max,
            min_font_size=b_min,
            line_spacing=float(line_spacing),
            text_color=item_fg,
            stroke_color=item_stroke,
            stroke_width=item_sw,
            page_img=page,
        )
    return page
