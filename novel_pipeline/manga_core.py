#!/usr/bin/env python3
"""
Standalone Manga Localization Core:
  - Runtime & model capability probing (PIL, onnxruntime, torch, transformers, LaMa, OpenCV, manga-ocr)
  - Zero-ComfyUI bridge reusing battle-tested algorithms from manga/ComfyUI-MangaOCR/
  - Unified model directory discovery (prefers manga/ComfyUI-MangaOCR/models/ when present)
  - Pure-PIL smart bubble-fill inpainting fallback + LaMa / OpenCV inpainting dispatch
  - Pure-PIL manga typesetting wrapper (vertical/horizontal, tate-chu-yoko, auto-contrast, color preservation)
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PIPELINE_DIR.parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(name))]

_COMFY_PKG_NAME = "_comfy_manga_ocr_bridge"
_BRIDGE_LOCK = threading.Lock()
_BRIDGE_MODULES: dict[str, Any] = {}
_LAMA_CACHE_LOCK = threading.Lock()
_LAMA_MODEL: Any = None
_LAMA_ONNX_SESSION: Any = None


def find_comfy_manga_ocr_dir() -> Path | None:
    """Locate the sibling manga/ComfyUI-MangaOCR directory if present in the repo."""
    candidates = [
        ROOT_DIR.parent / "manga" / "ComfyUI-MangaOCR",
        ROOT_DIR / "manga" / "ComfyUI-MangaOCR",
        PIPELINE_DIR / "ComfyUI-MangaOCR",
    ]
    for cand in candidates:
        if (cand / "nodes.py").is_file():
            return cand.resolve()
    return None


def resolve_manga_models_dir() -> Path:
    """Prefer manga/ComfyUI-MangaOCR/models/ to share existing model caches, else PIPELINE_DIR/models."""
    comfy_dir = find_comfy_manga_ocr_dir()
    if comfy_dir is not None:
        return comfy_dir / "models"
    return PIPELINE_DIR / "models"


def load_comfy_manga_module(module_name: str) -> Any | None:
    """
    Safely load a module from manga/ComfyUI-MangaOCR without requiring ComfyUI runtime
    or breaking ComfyUI-MangaOCR's relative imports.
    """
    with _BRIDGE_LOCK:
        if module_name in _BRIDGE_MODULES:
            return _BRIDGE_MODULES[module_name]

        comfy_dir = find_comfy_manga_ocr_dir()
        if comfy_dir is None:
            return None

        # Register virtual parent package once so relative imports inside ComfyUI-MangaOCR work
        if _COMFY_PKG_NAME not in sys.modules:
            pkg_spec = importlib.util.spec_from_file_location(
                _COMFY_PKG_NAME,
                str(comfy_dir / "__init__.py"),
                submodule_search_locations=[str(comfy_dir)],
            )
            if pkg_spec is None or pkg_spec.loader is None:
                return None
            pkg_mod = importlib.util.module_from_spec(pkg_spec)
            pkg_mod.__path__ = [str(comfy_dir)]
            sys.modules[_COMFY_PKG_NAME] = pkg_mod

        full_name = f"{_COMFY_PKG_NAME}.{module_name}"
        if full_name in sys.modules:
            _BRIDGE_MODULES[module_name] = sys.modules[full_name]
            return sys.modules[full_name]

        target_file = comfy_dir / f"{module_name}.py"
        if not target_file.is_file():
            return None

        spec = importlib.util.spec_from_file_location(full_name, str(target_file))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        _BRIDGE_MODULES[module_name] = mod
        return mod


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


def probe_manga_capabilities() -> dict[str, Any]:
    """Return runtime dependency readiness, cached model paths, and recommended defaults."""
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
    ctd_path = models_dir / "comictextdetector.pt.onnx"
    if not ctd_path.is_file():
        alt_ctd = models_dir / "comic_text_detector" / "comictextdetector.pt.onnx"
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
        "comfy_bridge_available": find_comfy_manga_ocr_dir() is not None,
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


def sort_bubbles_reading_order(
    bubbles: list[dict[str, Any]],
    reading_order: str = "manga_rtl",
    row_tolerance: float = 0.5,
) -> list[dict[str, Any]]:
    """Sort bubble dicts (each having 'box': [x1, y1, x2, y2]) in manga reading order."""
    if not bubbles:
        return []
    ro_norm = str(reading_order or "manga_rtl").strip().lower()
    if ro_norm == "rtl":
        ro_norm = "manga_rtl"
    elif ro_norm == "ltr":
        ro_norm = "ltr_ttb"
    nodes_mod = load_comfy_manga_module("nodes")
    if nodes_mod is not None and hasattr(nodes_mod, "_sort_boxes_reading_order"):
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
        sorted_wrapped = nodes_mod._sort_boxes_reading_order(
            wrapped,
            reading_order=ro_norm,
            row_tolerance=row_tolerance,
        )
        return [item["_payload"] for item in sorted_wrapped]

    # Standalone fallback matching manga_rtl / ltr_ttb
    if ro_norm == "keep_original":
        return list(bubbles)
    if ro_norm == "ltr_ttb":
        return sorted(bubbles, key=lambda b: (b["box"][1] // 80, b["box"][0]))
    if ro_norm == "top_to_bottom":
        return sorted(bubbles, key=lambda b: (b["box"][1], -b["box"][2]))
    if ro_norm == "right_to_left":
        return sorted(bubbles, key=lambda b: (-b["box"][2], b["box"][1]))
    return sorted(bubbles, key=lambda b: (b["box"][1] // 80, -b["box"][2]))


def sample_bubble_text_color(pil_img: Any, box: list[int]) -> str | None:
    """Sample dominant foreground text color hex from a cropped bubble."""
    nodes_mod = load_comfy_manga_module("nodes")
    if nodes_mod is None or not hasattr(nodes_mod, "_sample_text_color_hex"):
        return None
    try:
        w, h = pil_img.size
        x1 = max(0, min(w, int(box[0])))
        y1 = max(0, min(h, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        crop = pil_img.crop((x1, y1, x2, y2))
        return nodes_mod._sample_text_color_hex(crop)
    except Exception:
        return None


def generate_box_mask_pil(
    width: int,
    height: int,
    boxes: list[list[int]],
    shrink_ratio: float = 0.08,
    dilate: int = 0,
) -> Any:
    """Create a grayscale 'L' (0/255) mask image covering bubble interiors (pure PIL)."""
    from PIL import Image, ImageDraw, ImageFilter

    mask = Image.new("L", (max(1, int(width)), max(1, int(height))), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(round(bw * max(0.0, min(0.3, shrink_ratio))))
        pad_y = int(round(bh * max(0.0, min(0.3, shrink_ratio))))
        ix1 = max(0, min(width, x1 + pad_x))
        iy1 = max(0, min(height, y1 + pad_y))
        ix2 = max(ix1 + 1, min(width, x2 - pad_x))
        iy2 = max(iy1 + 1, min(height, y2 - pad_y))
        draw.rounded_rectangle([ix1, iy1, ix2, iy2], radius=max(2, min(bw, bh) // 6), fill=255)
    if dilate > 0:
        mask = mask.filter(ImageFilter.MaxFilter(size=dilate * 2 + 1))
    return mask


def _sample_border_bg_color(pil_img: Any, box: list[int]) -> tuple[int, int, int]:
    """Sample median background RGB around a bubble's inner border (pure PIL, zero numpy)."""
    w, h = pil_img.size
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))
    rgb_img = pil_img.convert("RGB")
    bw = x2 - x1
    bh = y2 - y1
    inset_x = max(1, min(6, bw // 10))
    inset_y = max(1, min(6, bh // 10))
    sx1, sy1 = min(w - 1, x1 + inset_x), min(h - 1, y1 + inset_y)
    sx2, sy2 = max(sx1, x2 - 1 - inset_x), max(sy1, y2 - 1 - inset_y)

    rs: list[int] = []
    gs: list[int] = []
    bs: list[int] = []
    step_x = max(1, (sx2 - sx1) // 16)
    step_y = max(1, (sy2 - sy1) // 16)
    for px in range(sx1, sx2 + 1, step_x):
        for py in (sy1, sy2):
            r, g, b = rgb_img.getpixel((px, py))
            rs.append(r); gs.append(g); bs.append(b)
    for py in range(sy1, sy2 + 1, step_y):
        for px in (sx1, sx2):
            r, g, b = rgb_img.getpixel((px, py))
            rs.append(r); gs.append(g); bs.append(b)
    if not rs:
        return (255, 255, 255)
    rs.sort(); gs.sort(); bs.sort()
    mid = len(rs) // 2
    return (rs[mid], gs[mid], bs[mid])


def inpaint_bubble_fill_pil(
    pil_img: Any,
    bubbles: list[dict[str, Any]],
    mask_img: Any | None = None,
) -> Any:
    """
    Pure-PIL zero-dependency bubble text erasure: fills each bubble interior (or mask intersection)
    with sampled local background color and subtle Gaussian edge feathering.
    """
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    base = pil_img.convert("RGB")
    w, h = base.size
    mask_l = mask_img.convert("L").resize((w, h), Image.NEAREST) if mask_img is not None else None

    if bubbles:
        for b in bubbles:
            box = b.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            bx1, by1, bx2, by2 = [int(v) for v in box[:4]]
            bg = _sample_border_bg_color(base, [bx1, by1, bx2, by2])
            bw = max(1, bx2 - bx1)
            bh = max(1, by2 - by1)
            local_mask = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(local_mask)
            pad_x = int(round(bw * 0.08))
            pad_y = int(round(bh * 0.08))
            ix1 = max(0, min(w, bx1 + pad_x))
            iy1 = max(0, min(h, by1 + pad_y))
            ix2 = max(ix1 + 1, min(w, bx2 - pad_x))
            iy2 = max(iy1 + 1, min(h, by2 - pad_y))
            draw.rounded_rectangle([ix1, iy1, ix2, iy2], radius=max(2, min(bw, bh) // 5), fill=255)
            if mask_l is not None:
                # If mask has non-zero pixels inside this box, intersect so artwork outside text strokes stays crisp
                sub = mask_l.crop((max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)))
                if sub.getbbox() is not None:
                    local_mask = ImageChops.multiply(local_mask, mask_l)
            feathered = local_mask.filter(ImageFilter.GaussianBlur(radius=1.5))
            fill_layer = Image.new("RGB", (w, h), bg)
            base = Image.composite(fill_layer, base, feathered)
    elif mask_l is not None and mask_l.getbbox() is not None:
        feathered = mask_l.filter(ImageFilter.GaussianBlur(radius=1.5))
        fill_layer = Image.new("RGB", (w, h), (255, 255, 255))
        base = Image.composite(fill_layer, base, feathered)
    return base


BIG_LAMA_PT_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)
_TORCH_LAMA_MODEL: Any = None
_TORCH_LAMA_DEVICE: str = ""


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


def _ensure_big_lama_pt() -> Path:
    cached = _find_cached_big_lama_pt()
    if cached is not None:
        return cached
    target = resolve_manga_models_dir() / "lama" / "big-lama.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".pt.tmp")
    import urllib.request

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


def _parse_hex_color(color_str: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(color_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def typeset_page_pil(
    clean_img: Any,
    bubbles: list[dict[str, Any]],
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
    """
    Render translated bubble texts onto `clean_img` using ComfyUI-MangaOCR's battle-tested
    pure-PIL typesetting engine (zero torch/ComfyUI required).
    """
    from PIL import ImageDraw, ImageFont

    page = clean_img.convert("RGB").copy()
    if not bubbles:
        return page

    draw = ImageDraw.Draw(page)
    nodes_mod = load_comfy_manga_module("nodes")

    if nodes_mod is not None and hasattr(nodes_mod, "_fit_and_draw_bubble"):
        font_file = nodes_mod._find_cjk_font(font_path)
        fg_rgb = nodes_mod._parse_color(text_color, (0, 0, 0))
        bg_rgb = nodes_mod._parse_color(stroke_color, (255, 255, 255))
        for item in bubbles:
            if not isinstance(item, dict):
                continue
            box = item.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            txt = item.get("translated_text")
            if txt is None or str(txt).strip() == "":
                txt = item.get("text", "")
            if not str(txt).strip():
                continue
            box_int = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
            item_fg, item_stroke, item_sw = nodes_mod._resolve_bubble_colors(
                page_img=page,
                box=box_int,
                text_color=fg_rgb,
                stroke_color=bg_rgb,
                stroke_width=int(stroke_width),
                auto_contrast=bool(auto_contrast),
                sampled_text_color=item.get("text_color"),
                preserve_text_color=bool(preserve_text_color),
            )
            item_orient = str(item.get("orientation") or orientation or "auto").strip().lower()
            if item_orient not in ("auto", "vertical", "horizontal"):
                item_orient = orientation or "auto"
            override_sz = int(item.get("font_size_override") or 0)
            eff_max = override_sz if override_sz >= 8 else int(max_font_size)
            eff_min = min(eff_max, int(min_font_size))
            item_pad = (
                min(float(padding_ratio), 0.03)
                if str(item.get("class_name", "")).lower() == "text_free"
                else float(padding_ratio)
            )
            nodes_mod._fit_and_draw_bubble(
                draw=draw,
                text=str(txt),
                box=box_int,
                font_file=font_file,
                orientation=item_orient,
                padding_ratio=item_pad,
                max_font_size=eff_max,
                min_font_size=eff_min,
                line_spacing=float(line_spacing),
                text_color=item_fg,
                stroke_color=item_stroke,
                stroke_width=item_sw,
                page_img=page,
            )
        return page

    # Pure-PIL minimal fallback if sibling ComfyUI-MangaOCR folder is absent
    fg_rgb = _parse_hex_color(text_color, (0, 0, 0))
    st_rgb = _parse_hex_color(stroke_color, (255, 255, 255))
    fonts = discover_cjk_fonts()
    resolved_font = font_path if (font_path and os.path.isfile(font_path)) else (fonts[0]["path"] if fonts else "")
    for item in bubbles:
        box = item.get("box")
        txt = str(item.get("translated_text") or item.get("text") or "").strip()
        if not isinstance(box, (list, tuple)) or len(box) < 4 or not txt:
            continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        fsize = max(int(min_font_size), min(int(max_font_size), max(12, (x2 - x1) // max(2, min(8, len(txt))))))
        try:
            font = ImageFont.truetype(resolved_font, fsize) if resolved_font else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        draw.text(
            (cx, cy),
            txt,
            fill=fg_rgb,
            font=font,
            anchor="mm",
            stroke_width=max(0, int(stroke_width)),
            stroke_fill=st_rgb,
        )
    return page
