#!/usr/bin/env python3
"""
Zero-dependency Bilingual (中文 / English) Web GUI for the BookWalker Novel Pipeline.

Uses Python standard library only (ThreadingHTTPServer + subprocess + threading) and
controls all 5 stages:
  1. Capture BookWalker screenshots (../capture_bookwalker.py)
  2. Batch OCR (ocr_extract.py)
  3. Clean, Cross-page Merge & GalTransl JSON (text_to_galtransl.py) + Glossary/Config Editor
  4. Reconstruct from GalTransl Output (galtransl_to_txt.py)
  5. Proofread TXT, Map TOC to Chapters & Build Play Books EPUB 3 (txt_to_epub.py)
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import html
import io
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


PIPELINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PIPELINE_DIR.parent
def _discover_venv_python(root_dir: Path) -> Path:
    subpaths = (
        (Path("Scripts") / "python.exe", Path("bin") / "python")
        if sys.platform == "win32"
        else (Path("bin") / "python", Path("Scripts") / "python.exe")
    )
    venv_roots = (
        root_dir / "venv",
        root_dir / ".venv",
        root_dir.parent / "venv",
        root_dir.parent / ".venv",
    )
    for vroot in venv_roots:
        for sub in subpaths:
            cand = vroot / sub
            if cand.is_file():
                return cand
    return root_dir / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


VENV_PYTHON = _discover_venv_python(ROOT_DIR)

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import browser_launcher  # noqa: E402
import ocr_extract  # noqa: E402
import txt_to_epub  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
TEXT_VIEW_EXTS = {".txt", ".log", ".yaml", ".yml", ".json", ".md", ".csv", ".tsv", ".ini", ".cfg", ".py"}
SKIP_BROWSE_DIRS = {"venv", ".git", "__pycache__"}
PROJECTS_FILE = PIPELINE_DIR / "projects.json"
SETTINGS_FILE = PIPELINE_DIR / "gui_settings.json"
DEFAULT_BROWSER_PROFILE_DIR = PIPELINE_DIR / ".browser_profile"
MAX_LOG_LINES = 5000
_PROJECTS_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()
_THUMB_CACHE_LOCK = threading.Lock()
_THUMB_CACHE: OrderedDict[tuple[str, int, int, int], tuple[bytes, str]] = OrderedDict()
_THUMB_CACHE_MAX = 256

ALLOWED_SETTING_KEYS = {
    "cap_cdp_url",
    "cap_wait",
    "cap_browser_url",
    "cap_direction",
    "cap_target_url",
    "cap_browser_choice",
    "cap_browser_custom_path",
    "cap_browser_profile",
    "ocr_provider",
    "ocr_api_base",
    "ocr_model",
    "ocr_api_key",
    "ocr_gemini_model",
    "ocr_gemini_api_base",
    "ocr_thinking",
    "ocr_split_spread",
    "ocr_spread_direction",
    "ocr_crop",
    "ocr_temp",
    "ocr_pen",
    "ocr_workers",
    "ocr_limit",
    "ocr_max_tokens",
    "ocr_max_side",
    "ocr_retry_failed",
    "ocr_force",
    "ocr_no_kwargs",
    "gt_max_paras",
    "gt_max_merge",
    "gt_chapter_regex",
    "gt_cross_only",
    "gt_no_split",
    "gt_keep_indent",
    "gt_keep_pgnum",
    "batch_model",
    "batch_provider",
    "batch_source_lang",
    "batch_target_lang",
    "batch_thinking",
    "batch_chunk_size",
    "batch_context_num",
    "batch_limit_files",
    "batch_poll_interval",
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
    "rev_chunk_size",
    "rec_quote_style",
    "rec_no_indent",
    "rec_no_blank",
    "rec_img_compress",
    "ep_win_size",
    "ep_chapter_regex",
    "ep_img_compress",
    "ep_img_quality",
    "ep_img_max_dim",
    "ep_short_headings",
    "ep_drop_toc",
    "ep_no_auto_toc",
}


def load_gui_settings() -> dict:
    with _SETTINGS_LOCK:
        if not SETTINGS_FILE.is_file():
            return {}
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            return {k: v for k, v in data.items() if k in ALLOWED_SETTING_KEYS}
        except Exception:
            return {}


def save_gui_settings(updates: dict) -> dict:
    if not isinstance(updates, dict):
        raise ValueError("Settings payload must be a JSON object")
    with _SETTINGS_LOCK:
        current: dict = {}
        if SETTINGS_FILE.is_file():
            try:
                loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    current = {k: v for k, v in loaded.items() if k in ALLOWED_SETTING_KEYS}
            except Exception:
                current = {}
        for k, v in updates.items():
            if k in ALLOWED_SETTING_KEYS:
                current[k] = v
        SETTINGS_FILE.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return current


def resolve_safe_path(raw_path: str, base_dir: Path = PIPELINE_DIR) -> Path:
    """Resolve a path relative to base_dir and strictly enforce containment inside ROOT_DIR."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Path cannot be empty")
    candidate = Path(str(raw_path).strip())
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(ROOT_DIR)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace root: {raw_path}") from exc
    return resolved


def to_pipeline_rel(path: Path) -> str:
    """Express a path inside ROOT_DIR relative to PIPELINE_DIR (e.g. ../output or work/a.txt)."""
    try:
        return os.path.relpath(path.resolve(), PIPELINE_DIR).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    return slug or "project"


DEFAULT_TRANSLATION_DIR = "translation"


def resolve_translation_io_dirs(trans_dir: Path) -> tuple[Path, Path]:
    """
    Resolve (input_dir, output_dir) inside a project's translation directory.
    New projects use `input/` and `output/`; existing legacy projects that already have
    `gt_input/` or `gt_output/` (and no `input/`/`output/`) keep using the legacy names seamlessly.
    """
    new_in = trans_dir / "input"
    new_out = trans_dir / "output"
    legacy_in = trans_dir / "gt_input"
    legacy_out = trans_dir / "gt_output"
    use_legacy = (legacy_in.is_dir() or legacy_out.is_dir()) and not (new_in.is_dir() or new_out.is_dir())
    if use_legacy:
        return legacy_in, legacy_out
    return new_in, new_out


def _guess_project_for_work_dir(work_dir: Path) -> dict:
    wname = work_dir.name
    if wname == "work":
        slug = "default"
        suffix = ""
    elif wname.startswith("work_"):
        suffix = wname[len("work_"):]
        slug = sanitize_slug(suffix)
    else:
        suffix = wname[len("work"):]
        slug = sanitize_slug(wname)

    # Match translation directory (prefer new `translation*`, fall back to existing legacy `galtransl_project*`)
    gt_candidates = []
    if wname == "work":
        gt_candidates.extend([
            PIPELINE_DIR / DEFAULT_TRANSLATION_DIR,
            PIPELINE_DIR / "galtransl_project",
        ])
    else:
        clean_suf = suffix.lstrip("_")
        if clean_suf:
            gt_candidates.extend([
                PIPELINE_DIR / f"{DEFAULT_TRANSLATION_DIR}_{clean_suf}",
                PIPELINE_DIR / f"{DEFAULT_TRANSLATION_DIR}{clean_suf}",
            ])
        gt_candidates.append(PIPELINE_DIR / f"{DEFAULT_TRANSLATION_DIR}_{slug}")
        if clean_suf:
            gt_candidates.extend([
                PIPELINE_DIR / f"galtransl_project_{clean_suf}",
                PIPELINE_DIR / f"galtransl_project{clean_suf}",
            ])
        gt_candidates.append(PIPELINE_DIR / f"galtransl_project_{slug}")

    gt_dir = next((c for c in gt_candidates if c.is_dir()), gt_candidates[0])

    # Match images directory
    img_candidates = []
    if suffix:
        clean_suf = suffix.lstrip("_")
        img_candidates.extend([
            ROOT_DIR / f"output_{clean_suf}",
            ROOT_DIR / f"output{clean_suf}",
        ])
    img_candidates.append(ROOT_DIR / "output")
    img_dir = next((c for c in img_candidates if c.is_dir()), ROOT_DIR / "output")

    # Guess book title from existing TXT or EPUB files
    ignore_stems = {"book_jp_clean", "book_annotated", "book_zh", "book_bilingual"}
    guessed_name = ""
    for ext in (".txt", ".epub"):
        for f in sorted(work_dir.iterdir(), key=lambda p: natural_key(p.name)):
            if f.is_file() and f.suffix.lower() == ext:
                if f.stem in ignore_stems or f.stem.endswith("_bilingual"):
                    continue
                guessed_name = f.stem
                break
        if guessed_name:
            break
    if not guessed_name:
        guessed_name = slug if slug != "default" else "默认项目 (work)"

    return {
        "id": slug,
        "name": guessed_name,
        "author": "Unknown",
        "images_dir": to_pipeline_rel(img_dir),
        "work_dir": to_pipeline_rel(work_dir),
        "galtransl_dir": to_pipeline_rel(gt_dir),
        "cover": "",
    }


def _is_known_author(author: str) -> bool:
    val = str(author or "").strip()
    return bool(val) and val.lower() != "unknown"


def resolve_series_author(
    projects: list[dict],
    series: str = "",
    series_dir: str = "",
    exclude_id: str = "",
) -> str:
    """Find a known (non-Unknown) author from sibling projects in the same series."""
    norm_dir = str(series_dir or "").strip().replace("\\", "/").rstrip("/")
    norm_series = str(series or "").strip().lower()
    if not norm_dir and not norm_series:
        return ""

    if norm_dir:
        for proj in projects:
            if exclude_id and proj.get("id") == exclude_id:
                continue
            p_dir = str(proj.get("series_dir") or "").strip().replace("\\", "/").rstrip("/")
            if p_dir and p_dir == norm_dir and _is_known_author(proj.get("author") or ""):
                return str(proj.get("author") or "").strip()

    if norm_series:
        for proj in projects:
            if exclude_id and proj.get("id") == exclude_id:
                continue
            p_series = str(proj.get("series") or "").strip().lower()
            if p_series and p_series == norm_series and _is_known_author(proj.get("author") or ""):
                return str(proj.get("author") or "").strip()
    return ""


def build_series_default_paths(slug: str, series_dir_rel: str = "") -> dict[str, str]:
    """Compute default volume directories and dictionary path (nested under series_dir when provided)."""
    sdir = str(series_dir_rel or "").strip().replace("\\", "/").rstrip("/")
    if sdir:
        vol_base = f"{sdir}/{slug}"
        return {
            "images_dir": f"{vol_base}/images",
            "work_dir": f"{vol_base}/work",
            "galtransl_dir": f"{vol_base}/{DEFAULT_TRANSLATION_DIR}",
            "dict_file": f"{sdir}/系列GPT字典.txt",
        }
    return {
        "images_dir": "../output" if slug == "default" else f"../output_{slug}",
        "work_dir": "work" if slug == "default" else f"work_{slug}",
        "galtransl_dir": DEFAULT_TRANSLATION_DIR if slug == "default" else f"{DEFAULT_TRANSLATION_DIR}_{slug}",
        "dict_file": "",
    }


def _guess_series_project(series_dir: Path, vol_dir: Path, work_dir: Path) -> dict:
    series_name = series_dir.name
    vol_slug = sanitize_slug(vol_dir.name)
    series_slug = sanitize_slug(series_name)
    slug = vol_slug if vol_slug.startswith(series_slug) else sanitize_slug(f"{series_slug}_{vol_slug}")

    gt_dir = vol_dir / DEFAULT_TRANSLATION_DIR
    if not gt_dir.is_dir():
        if (vol_dir / "galtransl_project").is_dir():
            gt_dir = vol_dir / "galtransl_project"
        else:
            for sub in sorted([p for p in vol_dir.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
                if sub.name.startswith(DEFAULT_TRANSLATION_DIR) or sub.name.startswith("galtransl_project"):
                    gt_dir = sub
                    break
    img_dir = vol_dir / "images"
    if not img_dir.is_dir() and (vol_dir / "output").is_dir():
        img_dir = vol_dir / "output"

    ignore_stems = {"book_jp_clean", "book_jp_clean_reviewed", "book_annotated", "book_zh", "book_bilingual"}
    guessed_name = ""
    for ext in (".txt", ".epub"):
        for f in sorted(work_dir.iterdir(), key=lambda p: natural_key(p.name)):
            if f.is_file() and f.suffix.lower() == ext:
                if f.stem in ignore_stems or f.stem.endswith(("_bilingual", "_reviewed")):
                    continue
                guessed_name = f.stem
                break
        if guessed_name:
            break
    if not guessed_name:
        guessed_name = f"{series_name} - {vol_dir.name}"

    return {
        "id": slug,
        "name": guessed_name,
        "author": "Unknown",
        "series": series_name,
        "series_dir": to_pipeline_rel(series_dir),
        "images_dir": to_pipeline_rel(img_dir),
        "work_dir": to_pipeline_rel(work_dir),
        "galtransl_dir": to_pipeline_rel(gt_dir),
        "dict_file": to_pipeline_rel(series_dir / "系列GPT字典.txt"),
        "cover": "",
    }


def discover_existing_projects() -> list[dict]:
    discovered: list[dict] = []
    seen_ids: set[str] = set()

    # 1. Discover nested series volumes under PIPELINE_DIR/series/<series>/<vol>/work*
    series_root = PIPELINE_DIR / "series"
    if series_root.is_dir():
        for sdir in sorted([p for p in series_root.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
            for vdir in sorted([p for p in sdir.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
                wdir = vdir / "work"
                if not wdir.is_dir():
                    work_cands = sorted(
                        [p for p in vdir.iterdir() if p.is_dir() and p.name.startswith("work")],
                        key=lambda p: natural_key(p.name),
                    )
                    wdir = work_cands[0] if work_cands else wdir
                if wdir.is_dir():
                    proj = _guess_series_project(sdir, vdir, wdir)
                    if proj["id"] not in seen_ids:
                        seen_ids.add(proj["id"])
                        discovered.append(proj)

    # 2. Discover legacy flat work* directories
    work_dirs = sorted(
        [p for p in PIPELINE_DIR.iterdir() if p.is_dir() and p.name.startswith("work")],
        key=lambda p: natural_key(p.name),
    )
    for wd in work_dirs:
        proj = _guess_project_for_work_dir(wd)
        if proj["id"] not in seen_ids:
            seen_ids.add(proj["id"])
            discovered.append(proj)

    if not discovered:
        default_work = PIPELINE_DIR / "work"
        default_work.mkdir(parents=True, exist_ok=True)
        discovered.append(_guess_project_for_work_dir(default_work))
    return discovered


def save_projects_store(store: dict):
    PROJECTS_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_projects_store() -> dict:
    with _PROJECTS_LOCK:
        if not PROJECTS_FILE.is_file():
            projects = discover_existing_projects()
            active_id = projects[0]["id"] if projects else ""
            store = {"active_id": active_id, "projects": projects}
            save_projects_store(store)
            return store
        try:
            data = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
            projects = data.get("projects")
            if not isinstance(projects, list):
                projects = discover_existing_projects()
            active_id = str(data.get("active_id") or "")
            if projects and not any(p.get("id") == active_id for p in projects):
                active_id = projects[0]["id"]
            return {"active_id": active_id, "projects": projects}
        except Exception:
            projects = discover_existing_projects()
            active_id = projects[0]["id"] if projects else ""
            return {"active_id": active_id, "projects": projects}


def resolve_project_dict_path(proj: dict) -> Path:
    """Resolve a project's active glossary path (dict_file -> series_dir/系列GPT字典.txt -> galtransl_dir/项目GPT字典.txt)."""
    raw_dict = str(proj.get("dict_file") or "").strip()
    if raw_dict:
        return resolve_safe_path(raw_dict)
    raw_series_dir = str(proj.get("series_dir") or "").strip()
    if raw_series_dir:
        return resolve_safe_path(raw_series_dir) / "系列GPT字典.txt"
    gt_dir = resolve_safe_path(proj.get("galtransl_dir") or DEFAULT_TRANSLATION_DIR)
    return gt_dir / "项目GPT字典.txt"


def count_glossary_entries(dict_path: Path) -> int:
    """Count valid tab-separated jp\tzh glossary entries in a dictionary file."""
    if not dict_path.is_file():
        return 0
    count = 0
    for raw_line in dict_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = raw_line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            count += 1
    return count


def inherit_glossary_file(src_path: Path, dst_path: Path, source_label: str = "") -> dict:
    """Copy or non-destructively merge glossary entries from src_path into dst_path."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source dictionary not found: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() == dst_path.resolve():
        return {"action": "same_file", "added": 0}

    if not dst_path.exists() or count_glossary_entries(dst_path) == 0:
        shutil.copy2(src_path, dst_path)
        return {"action": "copied", "added": count_glossary_entries(dst_path)}

    dst_text = dst_path.read_text(encoding="utf-8", errors="replace")
    existing_jp: set[str] = set()
    for raw_line in dst_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = raw_line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            existing_jp.add(parts[0].strip())

    new_lines: list[str] = []
    for raw_line in src_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        jp = parts[0].strip()
        zh = parts[1].strip()
        if not jp or not zh or jp in existing_jp:
            continue
        existing_jp.add(jp)
        new_lines.append(raw_line.rstrip("\r\n"))

    if new_lines:
        label = source_label.strip() or to_pipeline_rel(src_path)
        prefix = dst_text if (not dst_text or dst_text.endswith("\n")) else (dst_text + "\n")
        merged = f"{prefix}\n# Inherited from {label}\n" + "\n".join(new_lines) + "\n"
        dst_path.write_text(merged, encoding="utf-8")
    return {"action": "merged", "added": len(new_lines)}


def compute_project_stats(proj: dict) -> dict:
    stats = {
        "images_count": 0,
        "ocr_exists": False,
        "jp_clean_exists": False,
        "gt_input_count": 0,
        "gt_output_count": 0,
        "input_subdir": "input",
        "output_subdir": "output",
        "config_exists": False,
        "dict_exists": False,
        "dict_entries": 0,
        "dict_shared": bool(str(proj.get("dict_file") or "").strip() or str(proj.get("series_dir") or "").strip()),
        "dict_resolved": "",
        "txt_count": 0,
        "epub_count": 0,
    }
    try:
        img_dir = resolve_safe_path(proj.get("images_dir") or "../output")
        if img_dir.is_dir():
            stats["images_count"] = sum(
                1 for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            )
    except Exception:
        pass
    try:
        work_dir = resolve_safe_path(proj.get("work_dir") or "work")
        if work_dir.is_dir():
            stats["ocr_exists"] = (work_dir / "ocr_pages.json").is_file()
            stats["jp_clean_exists"] = (work_dir / "book_jp_clean.txt").is_file()
            stats["txt_count"] = sum(1 for f in work_dir.iterdir() if f.is_file() and f.suffix.lower() == ".txt")
            stats["epub_count"] = sum(1 for f in work_dir.iterdir() if f.is_file() and f.suffix.lower() == ".epub")
    except Exception:
        pass
    try:
        gt_dir = resolve_safe_path(proj.get("galtransl_dir") or DEFAULT_TRANSLATION_DIR)
        gt_in, gt_out = resolve_translation_io_dirs(gt_dir)
        stats["input_subdir"] = gt_in.name
        stats["output_subdir"] = gt_out.name
        if gt_dir.is_dir():
            if gt_in.is_dir():
                stats["gt_input_count"] = sum(
                    1 for f in gt_in.iterdir() if f.is_file() and f.suffix.lower() == ".json"
                )
            if gt_out.is_dir():
                stats["gt_output_count"] = sum(
                    1 for f in gt_out.iterdir() if f.is_file() and f.suffix.lower() == ".json"
                )
            stats["config_exists"] = (gt_dir / "config.yaml").is_file()
    except Exception:
        pass
    try:
        dict_path = resolve_project_dict_path(proj)
        stats["dict_resolved"] = to_pipeline_rel(dict_path)
        stats["dict_exists"] = dict_path.is_file()
        stats["dict_entries"] = count_glossary_entries(dict_path)
    except Exception:
        pass
    return {**proj, "stats": stats}


def init_project_files(
    proj: dict,
    create_dirs: bool = True,
    create_config: bool = True,
    create_dict: bool = True,
    inherit_dict_path: Path | None = None,
    inherit_label: str = "",
) -> dict:
    """Create project directories and starter files without overwriting existing files."""
    img_dir = resolve_safe_path(proj["images_dir"])
    work_dir = resolve_safe_path(proj["work_dir"])
    gt_dir = resolve_safe_path(proj["galtransl_dir"])

    created: list[str] = []
    existing: list[str] = []
    dict_inherit: dict | None = None

    if create_dirs:
        dirs_to_create: list[Path] = []
        raw_series_dir = str(proj.get("series_dir") or "").strip()
        if raw_series_dir:
            dirs_to_create.append(resolve_safe_path(raw_series_dir))
        io_in, io_out = resolve_translation_io_dirs(gt_dir)
        dirs_to_create.extend([img_dir, work_dir, gt_dir, io_in, io_out])
        for d in dirs_to_create:
            rel = to_pipeline_rel(d)
            if d.exists():
                existing.append(rel)
            else:
                d.mkdir(parents=True, exist_ok=True)
                created.append(rel)

    if create_config:
        gt_dir.mkdir(parents=True, exist_ok=True)
        cfg_dst = gt_dir / "config.yaml"
        cfg_src = PIPELINE_DIR / "galtransl_config.yaml"
        rel = to_pipeline_rel(cfg_dst)
        if cfg_dst.exists():
            existing.append(rel)
        elif cfg_src.is_file():
            shutil.copy2(cfg_src, cfg_dst)
            created.append(rel)

    if inherit_dict_path is not None:
        dict_dst = resolve_project_dict_path(proj)
        rel = to_pipeline_rel(dict_dst)
        existed_before = dict_dst.exists()
        dict_inherit = inherit_glossary_file(inherit_dict_path, dict_dst, source_label=inherit_label)
        if existed_before:
            existing.append(rel)
        else:
            created.append(rel)
    elif create_dict:
        dict_dst = resolve_project_dict_path(proj)
        dict_dst.parent.mkdir(parents=True, exist_ok=True)
        rel = to_pipeline_rel(dict_dst)
        if dict_dst.exists():
            existing.append(rel)
        else:
            dict_dst.write_text("", encoding="utf-8")
            created.append(rel)

    return {"created": created, "existing": existing, "dict_inherit": dict_inherit}


class JobManager:
    """Thread-safe manager for a single active pipeline subprocess."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.status = "idle"  # idle | running | done | error | stopped
        self.stage = ""
        self.cmd_display = ""
        self.logs: list[str] = []
        self.log_offset = 0
        self.exit_code: int | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.stop_requested = False

    def snapshot(self, since: int = 0) -> dict:
        with self._lock:
            total = self.log_offset + len(self.logs)
            if since < self.log_offset:
                slice_lines = list(self.logs)
                start_idx = self.log_offset
            else:
                rel_start = since - self.log_offset
                slice_lines = list(self.logs[rel_start:])
                start_idx = since
            return {
                "status": self.status,
                "stage": self.stage,
                "cmd": self.cmd_display,
                "exit_code": self.exit_code,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "total_lines": total,
                "from_line": start_idx,
                "lines": slice_lines,
            }

    def _append_line(self, line: str):
        with self._lock:
            self.logs.append(line.rstrip("\r\n"))
            if len(self.logs) > MAX_LOG_LINES:
                drop = len(self.logs) - MAX_LOG_LINES
                del self.logs[:drop]
                self.log_offset += drop

    def start(self, stage: str, cmd: list[str], cwd: Path, extra_env: dict[str, str] | None = None):
        with self._lock:
            if self.status == "running" and self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("A task is already running. Please wait or stop it first.")
            self.status = "running"
            self.stage = stage
            self.cmd_display = " ".join(cmd)
            self.logs = [f"$ (cd {cwd} && {' '.join(cmd)})"]
            self.log_offset = 0
            self.exit_code = None
            self.started_at = time.time()
            self.finished_at = None
            self.stop_requested = False

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            if extra_env:
                for k, v in extra_env.items():
                    env[k] = v
            popen_kwargs: dict = {
                "cwd": str(cwd),
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
                "env": env,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            self._proc = subprocess.Popen(cmd, **popen_kwargs)

        t = threading.Thread(target=self._reader_thread, daemon=True)
        t.start()

    def _reader_thread(self):
        proc = self._proc
        assert proc is not None
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_line(line)
        except Exception as exc:
            self._append_line(f"[GUI-READER-ERROR] {exc}")
        finally:
            rc = proc.wait()
            with self._lock:
                self.exit_code = rc
                self.finished_at = time.time()
                if self.stop_requested:
                    self.status = "stopped"
                    self.logs.append(f"[GUI] Task stopped by user (exit={rc}).")
                elif rc == 0:
                    self.status = "done"
                    self.logs.append("[GUI] Task completed successfully (exit=0).")
                else:
                    self.status = "error"
                    self.logs.append(f"[GUI] Task exited with code {rc}.")

    def stop(self) -> bool:
        with self._lock:
            proc = self._proc
            if self.status != "running" or proc is None or proc.poll() is not None:
                return False
            self.stop_requested = True
            is_win = sys.platform == "win32"
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None) if is_win else None
            if is_win:
                if ctrl_break is not None:
                    self.logs.append("[GUI] Sending CTRL_BREAK_EVENT for graceful checkpoint stop...")
                else:
                    self.logs.append("[GUI] Sending terminate signal for stop...")
            else:
                self.logs.append("[GUI] Sending SIGINT for graceful checkpoint stop...")

        try:
            if is_win:
                if ctrl_break is not None:
                    proc.send_signal(ctrl_break)
                else:
                    proc.terminate()
            else:
                proc.send_signal(signal.SIGINT)
        except (ProcessLookupError, OSError, ValueError):
            if is_win and proc.poll() is None:
                try:
                    proc.terminate()
                except (ProcessLookupError, OSError):
                    pass
            else:
                return True

        def _force_if_needed():
            time.sleep(3.0)
            if proc.poll() is None:
                self._append_line("[GUI] Still running after 3s, sending SIGTERM...")
                try:
                    proc.terminate()
                except (ProcessLookupError, OSError):
                    pass

        threading.Thread(target=_force_if_needed, daemon=True).start()
        return True


JOB_MANAGER = JobManager()


TXT_ROLE_ORDER = {
    "reviewed": 0,
    "translated": 1,
    "annotated": 2,
    "bilingual": 3,
    "source": 4,
}


def is_ignored_txt_asset(path: Path) -> bool:
    """Return True for non-book utility/dictionary TXT files that should not appear in book pickers."""
    name_low = path.name.lower()
    if name_low == "requirements.txt":
        return True
    if "gpt字典" in name_low or name_low.endswith("字典.txt"):
        return True
    return False


def classify_txt_asset(path: Path, project_by_work_dir: dict[str, dict] | None = None) -> dict:
    """Build enriched metadata for a discovered book TXT file."""
    rel_path = to_pipeline_rel(path)
    norm_rel = rel_path.replace("\\", "/")
    parts = [seg for seg in norm_rel.split("/") if seg]
    work_dir_rel = "/".join(parts[:-1]) if len(parts) > 1 else ""
    name = path.name
    low = name.lower()
    stem = path.stem

    if low in ("book_jp_clean.txt", "book_jp_clean_reviewed.txt") or low.endswith(("_jp_clean.txt", "_jp_clean_reviewed.txt")):
        role = "source"
        base_stem = re.sub(r"(?i)_jp_clean(?:_reviewed)?$", "", stem) or stem
    elif low.endswith("_bilingual.txt") or low == "book_bilingual.txt":
        role = "bilingual"
        base_stem = stem[:-10] if low.endswith("_bilingual.txt") else stem
    elif low == "book_annotated.txt" or low.endswith("_annotated.txt"):
        role = "annotated"
        base_stem = stem[:-10] if low.endswith("_annotated.txt") else stem
    elif low.endswith("_reviewed.txt"):
        role = "reviewed"
        base_stem = stem[:-9]
    else:
        role = "translated"
        base_stem = stem

    group = ""
    volume = ""
    if len(parts) >= 3 and parts[0] == "series":
        group = parts[1]
        if len(parts) >= 4:
            volume = parts[2]
    if not group and project_by_work_dir and work_dir_rel in project_by_work_dir:
        proj = project_by_work_dir[work_dir_rel]
        group = str(proj.get("series") or "").strip()
    if not group:
        group = work_dir_rel or "work"

    return {
        "path": rel_path,
        "name": name,
        "size": path.stat().st_size,
        "role": role,
        "group": group,
        "volume": volume,
        "work_dir": work_dir_rel,
        "base_stem": base_stem,
        "is_primary": role in ("reviewed", "translated", "annotated"),
    }


def discover_workspace_assets() -> dict:
    """Scan ROOT_DIR and PIPELINE_DIR for image dirs, TXT files, EPUBs, and projects."""
    store = load_projects_store()
    projects = [compute_project_stats(p) for p in store["projects"]]
    active_id = store["active_id"]
    active_proj = next((p for p in projects if p["id"] == active_id), projects[0] if projects else None)

    skip_names = {"venv", ".git", "__pycache__", "novel_pipeline"}
    img_dir_map: dict[Path, dict] = {}

    def _add_img_dir(d: Path):
        try:
            rd = d.resolve()
            rd.relative_to(ROOT_DIR)
        except Exception:
            return
        if not rd.is_dir() or rd in img_dir_map:
            return
        count = sum(1 for f in rd.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if count > 0 or rd.name.startswith("output") or rd.name == "images":
            img_dir_map[rd] = {
                "path": to_pipeline_rel(rd),
                "name": rd.name,
                "count": count,
            }

    for d in sorted([p for p in ROOT_DIR.iterdir() if p.is_dir() and p.name not in skip_names], key=lambda p: natural_key(p.name)):
        _add_img_dir(d)
    for proj in projects:
        try:
            _add_img_dir(resolve_safe_path(proj.get("images_dir") or ""))
        except Exception:
            pass
    image_dirs = sorted(img_dir_map.values(), key=lambda x: natural_key(x["name"]))

    work_dir = PIPELINE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    scan_bases: list[Path] = []
    seen_bases: set[Path] = set()

    def _add_base(b: Path):
        try:
            rb = b.resolve()
            rb.relative_to(ROOT_DIR)
        except Exception:
            return
        if rb.is_dir() and rb not in seen_bases:
            seen_bases.add(rb)
            scan_bases.append(rb)

    for p in sorted(PIPELINE_DIR.iterdir(), key=lambda p: natural_key(p.name)):
        if p.is_dir() and p.name.startswith("work"):
            _add_base(p)

    # Also scan nested series directories: series/<series>/work* and series/<series>/<vol>/work*
    series_root = PIPELINE_DIR / "series"
    if series_root.is_dir():
        for sdir in sorted([p for p in series_root.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
            if sdir.name.startswith("work"):
                _add_base(sdir)
            for vdir in sorted([p for p in sdir.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
                if vdir.name.startswith("work"):
                    _add_base(vdir)
                    continue
                for sub in sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
                    if sub.name.startswith("work"):
                        _add_base(sub)

    project_by_work_dir: dict[str, dict] = {}
    for proj in projects:
        raw_wd = str(proj.get("work_dir") or "").strip()
        if not raw_wd:
            continue
        try:
            wd_path = resolve_safe_path(raw_wd)
            _add_base(wd_path)
            norm_wd = to_pipeline_rel(wd_path).replace("\\", "/").rstrip("/")
            if norm_wd and norm_wd not in project_by_work_dir:
                project_by_work_dir[norm_wd] = proj
        except Exception:
            pass

    txt_paths: list[Path] = []
    epub_paths: list[Path] = []
    seen_files: set[Path] = set()
    for base in scan_bases:
        for p in base.iterdir():
            if not p.is_file():
                continue
            try:
                rp = p.resolve()
            except Exception:
                continue
            if rp in seen_files:
                continue
            seen_files.add(rp)
            suf = p.suffix.lower()
            if suf == ".txt":
                if not is_ignored_txt_asset(p):
                    txt_paths.append(p)
            elif suf == ".epub":
                epub_paths.append(p)

    txt_files = sorted(
        [classify_txt_asset(p, project_by_work_dir) for p in txt_paths],
        key=lambda f: (
            natural_key(f["group"]),
            natural_key(f["base_stem"]),
            TXT_ROLE_ORDER.get(f["role"], 9),
            natural_key(f["path"]),
        ),
    )
    epub_files = [
        {
            "path": to_pipeline_rel(p),
            "name": p.name,
            "size": p.stat().st_size,
            "work_dir": "/".join(to_pipeline_rel(p).replace("\\", "/").split("/")[:-1]),
        }
        for p in sorted(epub_paths, key=lambda p: natural_key(to_pipeline_rel(p)))
    ]

    if active_proj:
        gt_in_count = active_proj["stats"]["gt_input_count"]
        gt_out_count = active_proj["stats"]["gt_output_count"]
    else:
        default_gt = PIPELINE_DIR / DEFAULT_TRANSLATION_DIR
        if not default_gt.is_dir() and (PIPELINE_DIR / "galtransl_project").is_dir():
            default_gt = PIPELINE_DIR / "galtransl_project"
        gt_in_dir, gt_out_dir = resolve_translation_io_dirs(default_gt)
        gt_out_count = (
            sum(1 for f in gt_out_dir.iterdir() if f.is_file() and f.suffix.lower() == ".json")
            if gt_out_dir.is_dir()
            else 0
        )
        gt_in_count = (
            sum(1 for f in gt_in_dir.iterdir() if f.is_file() and f.suffix.lower() == ".json")
            if gt_in_dir.is_dir()
            else 0
        )

    return {
        "root_dir": str(ROOT_DIR),
        "pipeline_dir": str(PIPELINE_DIR),
        "image_dirs": image_dirs,
        "txt_files": txt_files,
        "epub_files": epub_files,
        "gt_input_count": gt_in_count,
        "gt_output_count": gt_out_count,
        "active_project_id": active_id,
        "projects": projects,
    }


def fetch_local_models(api_base: str, api_key: str = "") -> list[str]:
    """Query an OpenAI-compatible (/v1/models) or Ollama endpoint for available model IDs."""
    raw = (api_base or "").strip()
    if not raw:
        raise ValueError("Local API Base URL cannot be empty")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid Local API Base URL (must be http:// or https://): {raw}")

    base = raw.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if base.endswith("/models"):
        models_url = base
    elif base.endswith("/v1"):
        models_url = f"{base}/models"
    else:
        models_url = f"{base}/v1/models"

    headers = {"Accept": "application/json"}
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(models_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} fetching models from {models_url}: {err_body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching models from {models_url}: {exc.reason}") from exc

    models: list[str] = []
    if isinstance(data, dict):
        if isinstance(data.get("data"), list):
            for item in data["data"]:
                if isinstance(item, dict) and item.get("id"):
                    models.append(str(item["id"]).strip())
        if isinstance(data.get("models"), list):
            for item in data["models"]:
                if isinstance(item, dict) and (item.get("name") or item.get("model") or item.get("id")):
                    models.append(str(item.get("name") or item.get("model") or item.get("id")).strip())
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]).strip())
            elif isinstance(item, str) and item.strip():
                models.append(item.strip())

    seen: set[str] = set()
    deduped: list[str] = []
    for m in models:
        if m and m not in seen:
            seen.add(m)
            deduped.append(m)
    return deduped


def fetch_gemini_models(api_key: str = "") -> list[str]:
    """Query Google's Gemini API (/v1beta/models) for available generateContent model IDs."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not set. Provide it in the GUI field or environment.")

    base_url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {
        "Accept": "application/json",
        "x-goog-api-key": key,
    }

    gemini_models: list[str] = []
    other_models: list[str] = []
    seen: set[str] = set()
    page_token = ""

    for _ in range(10):
        params = {"pageSize": "1000"}
        if page_token:
            params["pageToken"] = page_token
        models_url = f"{base_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} fetching Gemini models: {err_body[:300]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Network error fetching Gemini models: {exc.reason}") from exc

        items = data.get("models") if isinstance(data, dict) else None
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                methods = item.get("supportedGenerationMethods")
                if isinstance(methods, list) and methods and "generateContent" not in methods:
                    continue
                raw_name = str(item.get("name") or item.get("id") or "").strip()
                if raw_name.startswith("models/"):
                    raw_name = raw_name[len("models/"):]
                if not raw_name or raw_name in seen:
                    continue
                seen.add(raw_name)
                if raw_name.lower().startswith("gemini"):
                    gemini_models.append(raw_name)
                else:
                    other_models.append(raw_name)

        next_token = str(data.get("nextPageToken") or "").strip() if isinstance(data, dict) else ""
        if not next_token:
            break
        page_token = next_token

    return gemini_models + other_models


def _validate_safe_image_filename(name: str) -> str:
    """Validate a flat safe image filename (no path separators or traversal)."""
    raw = str(name or "").strip()
    if not raw:
        raise ValueError("Image filename cannot be empty")
    if "/" in raw or "\\" in raw or ".." in raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"Unsafe image filename: {raw}")
    p = Path(raw)
    if p.name != raw or raw in (".", ".."):
        raise ValueError(f"Unsafe image filename: {raw}")
    if not p.suffix:
        raw = f"{raw}.png"
        p = Path(raw)
    if p.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension: {p.suffix}")
    return raw


def _snippet_around(lines: list[str], start_idx: int, step: int, max_len: int = 60) -> str:
    idx = start_idx
    while 0 <= idx < len(lines):
        s = lines[idx].strip()
        if s and not txt_to_epub.ILLUST_TAG_RE.match(s):
            return s[:max_len] + ("…" if len(s) > max_len else "")
        idx += step
    return ""


def render_image_thumbnail(image_path: Path, max_width: int = 320) -> tuple[bytes, str]:
    """Generate a cached JPEG thumbnail via Pillow, falling back to raw file bytes."""
    w_clamped = max(64, min(1200, int(max_width or 320)))
    st = image_path.stat()
    cache_key = (str(image_path.resolve()), st.st_mtime_ns, st.st_size, w_clamped)
    with _THUMB_CACHE_LOCK:
        cached = _THUMB_CACHE.get(cache_key)
        if cached is not None:
            _THUMB_CACHE.move_to_end(cache_key)
            return cached

    if HAS_PIL and PILImage is not None:
        try:
            with PILImage.open(image_path) as raw_img:
                img = raw_img.copy()
                max_h = int(w_clamped * 1.8)
                if img.width > w_clamped or img.height > max_h:
                    resampling = getattr(PILImage, "Resampling", PILImage).LANCZOS
                    img.thumbnail((w_clamped, max_h), resampling)
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    bg = PILImage.new("RGB", img.size, (15, 23, 42))
                    rgba = img.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=82, optimize=True)
                result = (buf.getvalue(), "image/jpeg")
                with _THUMB_CACHE_LOCK:
                    _THUMB_CACHE[cache_key] = result
                    _THUMB_CACHE.move_to_end(cache_key)
                    while len(_THUMB_CACHE) > _THUMB_CACHE_MAX:
                        _THUMB_CACHE.popitem(last=False)
                return result
        except Exception:
            pass

    mime, _ = mimetypes.guess_type(str(image_path))
    return image_path.read_bytes(), (mime or "image/png")


def list_workbench_images(images_dir_raw: str, work_dir_raw: str, txt_path_raw: str = "") -> dict:
    """List screenshots, cropped illustrations, manifest metadata, and TXT 【插画：...】 placements."""
    work_dir = resolve_safe_path(work_dir_raw or "work")
    illustrations_dir = work_dir / "illustrations"
    images_dir = resolve_safe_path(images_dir_raw) if str(images_dir_raw or "").strip() else None
    txt_path = resolve_safe_path(txt_path_raw) if str(txt_path_raw or "").strip() else None

    manifest_illustrations: list[dict] = []
    manifest_path = work_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict) and isinstance(manifest_data.get("illustrations"), list):
                manifest_illustrations = manifest_data["illustrations"]
        except Exception:
            manifest_illustrations = []

    cropped_by_source: dict[str, list[str]] = {}
    crop_meta_by_name: dict[str, dict] = {}
    source_bbox_by_name: dict[str, list] = {}
    manifest_sources: set[str] = set()
    for ill in manifest_illustrations:
        if not isinstance(ill, dict):
            continue
        pg = str(ill.get("page") or "").strip()
        src_pg = str(ill.get("source_page") or pg).strip()
        bbox_val = ill.get("bbox")
        if src_pg:
            manifest_sources.add(src_pg)
            if isinstance(bbox_val, list) and len(bbox_val) == 4 and src_pg not in source_bbox_by_name:
                source_bbox_by_name[src_pg] = bbox_val
        if pg and src_pg and pg != src_pg:
            cropped_by_source.setdefault(src_pg, []).append(pg)
        if pg:
            crop_meta_by_name[pg] = {
                "source_page": src_pg,
                "bbox": bbox_val,
                "after_para_index": ill.get("after_para_index"),
            }

    txt_placements: list[dict] = []
    txt_total_lines = 0
    txt_referenced_pages: set[str] = set()
    if txt_path is not None and txt_path.is_file():
        lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
        txt_total_lines = len(lines)
        for idx, line in enumerate(lines):
            m = txt_to_epub.ILLUST_TAG_RE.match(line.strip())
            if not m:
                continue
            page = m.group(1).strip()
            txt_referenced_pages.add(page)
            resolved = txt_to_epub.resolve_illustration_path(page, illustrations_dir, images_dir)
            resolved_mtime = 0
            if resolved is not None:
                try:
                    resolved_mtime = resolved.stat().st_mtime_ns // 1_000_000
                except OSError:
                    resolved_mtime = 0
            txt_placements.append({
                "line_no": idx + 1,
                "page": page,
                "resolved_path": to_pipeline_rel(resolved) if resolved is not None else "",
                "resolved_mtime_ms": resolved_mtime,
                "is_cropped": bool(resolved is not None and resolved.parent == illustrations_dir),
                "prev_snippet": _snippet_around(lines, idx - 1, -1),
                "next_snippet": _snippet_around(lines, idx + 1, 1),
            })

    screenshots: list[dict] = []
    if images_dir is not None and images_dir.is_dir():
        img_paths = sorted(
            [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_key(p.name),
        )
        for p in img_paths:
            st = p.stat()
            linked_crops = list(cropped_by_source.get(p.name, []))
            screenshots.append({
                "name": p.name,
                "path": to_pipeline_rel(p),
                "size": st.st_size,
                "mtime_ms": st.st_mtime_ns // 1_000_000,
                "in_manifest": p.name in manifest_sources,
                "bbox": source_bbox_by_name.get(p.name),
                "in_txt": p.name in txt_referenced_pages or any(c in txt_referenced_pages for c in linked_crops),
                "cropped_files": linked_crops,
            })

    cropped: list[dict] = []
    if illustrations_dir.is_dir():
        crop_paths = sorted(
            [p for p in illustrations_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_key(p.name),
        )
        for p in crop_paths:
            st = p.stat()
            meta = crop_meta_by_name.get(p.name) or {}
            cropped.append({
                "name": p.name,
                "path": to_pipeline_rel(p),
                "size": st.st_size,
                "mtime_ms": st.st_mtime_ns // 1_000_000,
                "source_page": meta.get("source_page") or "",
                "bbox": meta.get("bbox"),
                "in_txt": p.name in txt_referenced_pages,
            })

    return {
        "images_dir": to_pipeline_rel(images_dir) if images_dir is not None else "",
        "work_dir": to_pipeline_rel(work_dir),
        "illustrations_dir": to_pipeline_rel(illustrations_dir),
        "txt_path": to_pipeline_rel(txt_path) if txt_path is not None else "",
        "has_pil": HAS_PIL,
        "screenshots": screenshots,
        "cropped": cropped,
        "manifest_illustrations": manifest_illustrations,
        "txt_placements": txt_placements,
        "txt_total_lines": txt_total_lines,
    }


def crop_and_save_illustration(
    source_path_raw: str,
    illustrations_dir_raw: str,
    output_name: str,
    bbox: list | None = None,
    cropped_data_url: str = "",
    rotate: int = 0,
) -> dict:
    """Crop an image via Pillow (preferred) or browser-canvas PNG data URL and save atomically."""
    source_path = resolve_safe_path(source_path_raw)
    if not source_path.is_file() or source_path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"Source image not found or unsupported: {source_path_raw}")

    rot = int(rotate or 0) % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"Unsupported rotation angle (must be 0/90/180/270): {rotate}")

    illust_dir = resolve_safe_path(illustrations_dir_raw)
    safe_name = _validate_safe_image_filename(output_name)
    out_path = resolve_safe_path(str(illust_dir / safe_name))
    if out_path.parent != illust_dir.resolve():
        raise ValueError(f"Unsafe output path: {output_name}")

    illust_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    if HAS_PIL and PILImage is not None and isinstance(bbox, list) and len(bbox) == 4:
        vals = [max(0.0, min(1000.0, float(v))) for v in bbox]
        x1, y1, x2, y2 = vals
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid crop box coordinates")
        with PILImage.open(source_path) as img:
            work_img = img
            if rot != 0:
                work_img = img.rotate(-rot, expand=True)
            w, h = work_img.size
            px1 = max(0, min(w, int(round(w * (x1 / 1000.0)))))
            py1 = max(0, min(h, int(round(h * (y1 / 1000.0)))))
            px2 = max(0, min(w, int(round(w * (x2 / 1000.0)))))
            py2 = max(0, min(h, int(round(h * (y2 / 1000.0)))))
            if (px2 - px1) < 8 or (py2 - py1) < 8:
                raise ValueError("Crop region too small (must be at least 8x8 pixels)")
            cropped = work_img.crop((px1, py1, px2, py2))
            fmt = "JPEG" if out_path.suffix.lower() in (".jpg", ".jpeg") else "PNG"
            if fmt == "JPEG" and cropped.mode not in ("RGB", "L"):
                cropped = cropped.convert("RGB")
            cropped.save(tmp_path, format=fmt)
        tmp_path.replace(out_path)
        return {
            "ok": True,
            "name": safe_name,
            "path": to_pipeline_rel(out_path),
            "method": "pillow",
            "width": px2 - px1,
            "height": py2 - py1,
            "rotate": rot,
            "size": out_path.stat().st_size,
        }

    data_url = str(cropped_data_url or "").strip()
    if data_url.startswith("data:image/") and ";base64," in data_url:
        b64_part = data_url.split(";base64,", 1)[1]
        if len(b64_part) > 45 * 1024 * 1024:
            raise ValueError("Cropped image payload exceeds 32 MB limit")
        raw_bytes = base64.b64decode(b64_part, validate=True)
        if len(raw_bytes) > 32 * 1024 * 1024:
            raise ValueError("Cropped image exceeds 32 MB limit")
        valid_sig = (
            raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            or raw_bytes.startswith(b"\xff\xd8\xff")
            or raw_bytes.startswith(b"RIFF")
            or raw_bytes.startswith(b"GIF8")
            or raw_bytes.startswith(b"BM")
        )
        if not valid_sig:
            raise ValueError("Decoded payload is not a valid image")
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(out_path)
        return {
            "ok": True,
            "name": safe_name,
            "path": to_pipeline_rel(out_path),
            "method": "canvas",
            "rotate": rot,
            "size": len(raw_bytes),
        }

    raise ValueError("Cannot crop image: Pillow unavailable and no valid cropped_data_url provided")


def search_txt_lines(txt_path_raw: str, query: str, max_results: int = 25) -> dict:
    """Search non-tag lines in a translated TXT file for interactive illustration placement."""
    txt_path = resolve_safe_path(txt_path_raw)
    if not txt_path.is_file() or txt_path.suffix.lower() != ".txt":
        raise ValueError(f"TXT file not found: {txt_path_raw}")
    q = str(query or "").strip()
    if not q:
        raise ValueError("Search query cannot be empty")
    q_lower = q.lower()
    limit = max(1, min(100, int(max_results or 25)))
    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    matches: list[dict] = []
    total_matches = 0
    for idx, raw_ln in enumerate(lines):
        s = raw_ln.strip()
        if not s or txt_to_epub.ILLUST_TAG_RE.match(s):
            continue
        if q_lower in s.lower():
            total_matches += 1
            if len(matches) < limit:
                matches.append({
                    "line_no": idx + 1,
                    "text": s[:140] + ("…" if len(s) > 140 else ""),
                    "prev_snippet": _snippet_around(lines, idx - 1, -1, max_len=48),
                    "next_snippet": _snippet_around(lines, idx + 1, 1, max_len=48),
                })
    return {
        "ok": True,
        "txt_path": to_pipeline_rel(txt_path),
        "query": q,
        "total_matches": total_matches,
        "total_lines": len(lines),
        "matches": matches,
    }


def delete_cropped_illustration(illustrations_dir_raw: str, filename: str) -> dict:
    """Delete a cropped illustration file inside illustrations_dir (never touches original screenshots)."""
    illust_dir = resolve_safe_path(illustrations_dir_raw)
    safe_name = _validate_safe_image_filename(filename)
    target = (illust_dir / safe_name).resolve()
    if target.parent != illust_dir.resolve() or not target.is_file():
        raise ValueError(f"Cropped illustration not found: {safe_name}")
    target.unlink()
    return {"ok": True, "deleted": safe_name}


def edit_txt_illustrations(
    txt_path_raw: str,
    action: str,
    page: str = "",
    line_no: int = 0,
    query: str = "",
    position: str = "top",
    new_line_no: int = 0,
) -> dict:
    """Insert, replace, move, or remove 【插画：<filename>】 lines inside a translated TXT file."""
    txt_path = resolve_safe_path(txt_path_raw)
    if not txt_path.is_file() or txt_path.suffix.lower() != ".txt":
        raise ValueError(f"TXT file not found: {txt_path_raw}")

    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    target_line_no = 0

    if action == "insert":
        safe_page = _validate_safe_image_filename(page)
        tag = f"【插画：{safe_page}】"
        pos = str(position or "top").strip()
        if pos == "top":
            insert_at = 0
        elif pos == "after_line":
            insert_at = max(0, min(len(lines), int(line_no or 0)))
        elif pos == "after_query":
            q = str(query or "").strip()
            if not q:
                raise ValueError("Search query cannot be empty")
            found_idx = next((i for i, ln in enumerate(lines) if q in ln), -1)
            if found_idx < 0:
                raise ValueError(f"Text not found in TXT: {q}")
            insert_at = found_idx + 1
        else:
            raise ValueError(f"Unsupported insert position: {pos}")

        need_before_blank = insert_at > 0 and bool(lines[insert_at - 1].strip())
        need_after_blank = insert_at < len(lines) and bool(lines[insert_at].strip())
        block: list[str] = []
        if need_before_blank:
            block.append("")
        tag_offset = len(block)
        block.append(tag)
        if need_after_blank:
            block.append("")
        lines[insert_at:insert_at] = block
        target_line_no = insert_at + tag_offset + 1

    elif action == "remove":
        idx = int(line_no or 0) - 1
        if idx < 0 or idx >= len(lines):
            raise ValueError(f"Line number out of range: {line_no}")
        if not txt_to_epub.ILLUST_TAG_RE.match(lines[idx].strip()):
            raise ValueError(f"Line {line_no} is not an illustration tag")
        lines.pop(idx)
        if 0 < idx < len(lines) and not lines[idx - 1].strip() and not lines[idx].strip():
            lines.pop(idx)
        elif idx == 0 and lines and not lines[0].strip():
            lines.pop(0)
        target_line_no = idx + 1

    elif action == "replace":
        safe_page = _validate_safe_image_filename(page)
        idx = int(line_no or 0) - 1
        if idx < 0 or idx >= len(lines):
            raise ValueError(f"Line number out of range: {line_no}")
        if not txt_to_epub.ILLUST_TAG_RE.match(lines[idx].strip()):
            raise ValueError(f"Line {line_no} is not an illustration tag")
        lines[idx] = f"【插画：{safe_page}】"
        target_line_no = idx + 1

    elif action == "move":
        idx = int(line_no or 0) - 1
        if idx < 0 or idx >= len(lines):
            raise ValueError(f"Line number out of range: {line_no}")
        m = txt_to_epub.ILLUST_TAG_RE.match(lines[idx].strip())
        if not m:
            raise ValueError(f"Line {line_no} is not an illustration tag")
        tag = lines[idx].strip()
        removed_count = 1
        lines.pop(idx)
        if 0 < idx < len(lines) and not lines[idx - 1].strip() and not lines[idx].strip():
            lines.pop(idx)
            removed_count += 1
        elif idx == 0 and lines and not lines[0].strip():
            lines.pop(0)
            removed_count += 1
        raw_dest = int(new_line_no or 0)
        if raw_dest > idx + 1:
            raw_dest = max(0, raw_dest - removed_count)
        insert_at = max(0, min(len(lines), raw_dest))
        need_before_blank = insert_at > 0 and bool(lines[insert_at - 1].strip())
        need_after_blank = insert_at < len(lines) and bool(lines[insert_at].strip())
        block = []
        if need_before_blank:
            block.append("")
        tag_offset = len(block)
        block.append(tag)
        if need_after_blank:
            block.append("")
        lines[insert_at:insert_at] = block
        target_line_no = insert_at + tag_offset + 1

    else:
        raise ValueError(f"Unsupported TXT illustration action: {action}")

    content = ("\n".join(lines) + "\n") if lines else ""
    txt_path.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "action": action,
        "line_no": target_line_no,
        "total_lines": len(lines),
    }


def build_command_for_action(action: str, params: dict) -> tuple[list[str], Path]:
    """Validate parameters and construct the safe subprocess command list."""
    if action == "capture":
        py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        script = str(ROOT_DIR / "capture_bookwalker.py")
        out_dir = resolve_safe_path(params.get("output_dir") or "../output")
        cmd = [
            py,
            script,
            "--cdp-url",
            str(params.get("cdp_url") or "http://localhost:9222").strip(),
            "--output-dir",
            str(out_dir),
            "--wait",
            str(float(params.get("wait") or 1.0)),
        ]
        direction = str(params.get("direction") or "left").strip().lower()
        if direction not in ("left", "right"):
            raise ValueError(f"Invalid direction: {direction!r} (expected 'left' or 'right')")
        cmd.extend(["--direction", direction])
        target_url = str(params.get("target_url") or "").strip()
        if target_url:
            if target_url.startswith("http://") or target_url.startswith("https://"):
                cmd.extend(["--target-url", target_url])
            else:
                cmd.extend(["--url-contains", target_url])
        return cmd, ROOT_DIR

    if action == "ocr":
        in_dir = resolve_safe_path(params.get("input_dir") or "../output")
        out_file = resolve_safe_path(params.get("output") or "work/ocr_pages.json")
        provider = str(params.get("provider") or "openai").strip().lower()
        if provider not in ("openai", "gemini"):
            provider = "openai"
        thinking = str(params.get("thinking") or "off").strip().lower()
        if thinking == "on":
            thinking = "low"
        if thinking not in ("off", "low", "medium", "high", "xhigh", "server"):
            thinking = "off"
        split_spread = str(params.get("split_spread") or "off").strip().lower()
        if split_spread not in ("off", "auto", "always"):
            split_spread = "off"
        spread_direction = str(params.get("spread_direction") or "rtl").strip().lower()
        if spread_direction not in ("rtl", "ltr"):
            spread_direction = "rtl"

        cmd = [
            sys.executable,
            str(PIPELINE_DIR / "ocr_extract.py"),
            "--input-dir",
            to_pipeline_rel(in_dir),
            "--output",
            to_pipeline_rel(out_file),
            "--provider",
            provider,
            "--thinking",
            thinking,
            "--split-spread",
            split_spread,
            "--spread-direction",
            spread_direction,
            "--temperature",
            str(float(params.get("temperature") if params.get("temperature") not in (None, "") else 0.15)),
            "--max-tokens",
            str(int(params.get("max_tokens") or 4096)),
            "--workers",
            str(max(1, int(params.get("workers") or 4))),
            "--limit",
            str(int(params.get("limit") or 0)),
            "--max-image-side",
            str(int(params.get("max_image_side") or 0)),
            "--source-lang",
            str(params.get("source_lang") or "auto").strip() or "auto",
        ]
        if provider == "gemini":
            g_model = str(params.get("gemini_model") or params.get("model") or "gemini-3.8-flash").strip() or "gemini-3.8-flash"
            cmd.extend(["--model", g_model])
            g_base = str(params.get("gemini_api_base") or "").strip()
            if g_base:
                cmd.extend(["--api-base", g_base])
        else:
            cmd.extend([
                "--api-base",
                str(params.get("api_base") or "http://127.0.0.1:8080/v1").strip(),
                "--model",
                str(params.get("model") or "qwen3.8-27b").strip(),
                "--api-key",
                str(params.get("api_key") or "sk-local").strip(),
                "--presence-penalty",
                str(float(params.get("presence_penalty") if params.get("presence_penalty") not in (None, "") else 0.3)),
            ])
            if params.get("no_chat_template_kwargs"):
                cmd.append("--no-chat-template-kwargs")
        crop = str(params.get("crop") or "").strip()
        if crop:
            cmd.extend(["--crop", crop])
        if params.get("retry_failed"):
            cmd.append("--retry-failed")
        if params.get("force"):
            cmd.append("--force")
        return cmd, PIPELINE_DIR

    if action == "to_galtransl":
        in_path = resolve_safe_path(params.get("input") or "work/ocr_pages.json")
        jp_txt = resolve_safe_path(params.get("jp_txt") or "work/book_jp_clean.txt")
        gt_in = resolve_safe_path(params.get("gt_input_dir") or f"{DEFAULT_TRANSLATION_DIR}/input")
        manifest = resolve_safe_path(params.get("manifest") or "work/manifest.json")
        merge_log = resolve_safe_path(params.get("merge_log") or "work/merge_audit.log")
        cmd = [
            sys.executable,
            str(PIPELINE_DIR / "text_to_galtransl.py"),
            "--input",
            to_pipeline_rel(in_path),
            "--jp-txt",
            to_pipeline_rel(jp_txt),
            "--gt-input-dir",
            to_pipeline_rel(gt_in),
            "--manifest",
            to_pipeline_rel(manifest),
            "--merge-log",
            to_pipeline_rel(merge_log),
            "--max-paras",
            str(int(params.get("max_paras") if params.get("max_paras") not in (None, "") else 150)),
            "--max-merge-lines",
            str(int(params.get("max_merge_lines") if params.get("max_merge_lines") not in (None, "") else 12)),
        ]
        ch_regex = str(params.get("chapter_regex") or "").strip()
        if ch_regex:
            cmd.extend(["--chapter-regex", ch_regex])
        if params.get("cross_page_only"):
            cmd.append("--cross-page-only")
        if params.get("no_split_inline_dialogue"):
            cmd.append("--no-split-inline-dialogue")
        if params.get("keep_indent"):
            cmd.append("--keep-indent")
        if params.get("keep_page_numbers"):
            cmd.append("--keep-page-numbers")
        return cmd, PIPELINE_DIR

    if action == "from_galtransl":
        py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        gt_out = resolve_safe_path(params.get("gt_output_dir") or f"{DEFAULT_TRANSLATION_DIR}/output")
        manifest = resolve_safe_path(params.get("manifest") or "work/manifest.json")
        cmd = [
            py,
            str(PIPELINE_DIR / "galtransl_to_txt.py"),
            "--gt-output-dir",
            to_pipeline_rel(gt_out),
            "--manifest",
            to_pipeline_rel(manifest),
            "--title",
            str(params.get("title") or "轻小说译本").strip(),
            "--author",
            str(params.get("author") or "Unknown").strip(),
            "--quote-style",
            "cn" if params.get("quote_style") == "cn" else "keep",
            "--lang",
            str(params.get("lang") or "zh-CN").strip() or "zh-CN",
        ]
        out_val = str(params.get("output") or "auto").strip()
        if out_val.lower() != "auto":
            out_val = to_pipeline_rel(resolve_safe_path(out_val))
        cmd.extend(["--output", out_val])

        gt_in_val = str(params.get("gt_input_dir") or "").strip()
        if gt_in_val:
            cmd.extend(["--gt-input-dir", to_pipeline_rel(resolve_safe_path(gt_in_val))])

        bi_val = str(params.get("bilingual_output") or "").strip()
        if bi_val:
            if bi_val.lower() != "auto":
                bi_val = to_pipeline_rel(resolve_safe_path(bi_val))
            cmd.extend(["--bilingual-output", bi_val])

        epub_val = str(params.get("epub") or "").strip()
        if epub_val:
            if epub_val.lower() != "auto":
                epub_val = to_pipeline_rel(resolve_safe_path(epub_val))
            cmd.extend(["--epub", epub_val])

        img_val = str(params.get("images_dir") or "").strip()
        if img_val:
            cmd.extend(["--images-dir", to_pipeline_rel(resolve_safe_path(img_val))])

        cover_val = str(params.get("cover") or "").strip()
        if cover_val:
            cand = resolve_safe_path(cover_val)
            if cand.exists():
                cmd.extend(["--cover", to_pipeline_rel(cand)])
            elif "/" not in cover_val and "\\" not in cover_val:
                cmd.extend(["--cover", cover_val])
            else:
                cmd.extend(["--cover", to_pipeline_rel(cand)])

        if params.get("no_indent"):
            cmd.append("--no-indent")
        if params.get("no_blank_line"):
            cmd.append("--no-blank-line")
        img_comp = str(params.get("image_compress") or "jpeg").strip().lower()
        if img_comp not in ("jpeg", "png", "off"):
            img_comp = "jpeg"
        cmd.extend(["--image-compress", img_comp])
        if params.get("image_quality") not in (None, ""):
            try:
                q_val = max(40, min(98, int(params.get("image_quality"))))
                cmd.extend(["--image-quality", str(q_val)])
            except (TypeError, ValueError):
                pass
        if params.get("image_max_dim") not in (None, ""):
            try:
                d_val = max(0, min(8000, int(params.get("image_max_dim"))))
                cmd.extend(["--image-max-dim", str(d_val)])
            except (TypeError, ValueError):
                pass
        return cmd, PIPELINE_DIR

    if action == "txt_to_epub":
        py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        in_txt = resolve_safe_path(params.get("input_txt") or "")
        cmd = [
            py,
            str(PIPELINE_DIR / "txt_to_epub.py"),
            to_pipeline_rel(in_txt),
        ]
        title = str(params.get("title") or "").strip()
        if title:
            cmd.extend(["--title", title])
        author = str(params.get("author") or "Unknown").strip()
        if author:
            cmd.extend(["--author", author])
        lang_val = str(params.get("lang") or "zh-CN").strip() or "zh-CN"
        cmd.extend(["--lang", lang_val])
        out_val = str(params.get("output") or "").strip()
        if out_val:
            cmd.extend(["--output", to_pipeline_rel(resolve_safe_path(out_val))])
        img_val = str(params.get("images_dir") or "").strip()
        if img_val:
            cmd.extend(["--images-dir", to_pipeline_rel(resolve_safe_path(img_val))])
        cover_val = str(params.get("cover") or "").strip()
        if cover_val:
            cand = resolve_safe_path(cover_val)
            if cand.exists():
                cmd.extend(["--cover", to_pipeline_rel(cand)])
            elif "/" not in cover_val and "\\" not in cover_val:
                cmd.extend(["--cover", cover_val])
            else:
                cmd.extend(["--cover", to_pipeline_rel(cand)])
        ch_regex = str(params.get("chapter_regex") or "").strip()
        if ch_regex:
            cmd.extend(["--chapter-regex", ch_regex])
        ann_val = str(params.get("annotate") or "").strip()
        if ann_val:
            cmd.extend(["--annotate", to_pipeline_rel(resolve_safe_path(ann_val))])
        if params.get("detect_short_headings"):
            cmd.append("--detect-short-headings")
        if params.get("drop_printed_toc"):
            cmd.append("--drop-printed-toc")
        if params.get("no_auto_toc"):
            cmd.append("--no-auto-toc")
        img_comp = str(params.get("image_compress") or "jpeg").strip().lower()
        if img_comp not in ("jpeg", "png", "off"):
            img_comp = "jpeg"
        cmd.extend(["--image-compress", img_comp])
        if params.get("image_quality") not in (None, ""):
            try:
                q_val = max(40, min(98, int(params.get("image_quality"))))
                cmd.extend(["--image-quality", str(q_val)])
            except (TypeError, ValueError):
                pass
        if params.get("image_max_dim") not in (None, ""):
            try:
                d_val = max(0, min(8000, int(params.get("image_max_dim"))))
                cmd.extend(["--image-max-dim", str(d_val)])
            except (TypeError, ValueError):
                pass
        if params.get("inspect"):
            cmd.append("--inspect")
        return cmd, PIPELINE_DIR

    if action == "gemini_batch":
        mode = str(params.get("mode") or "run").strip()
        valid_modes = (
            "dry-run", "submit", "status", "run", "gendic",
            "review-dry-run", "review-submit", "review-run", "review-status",
        )
        if mode not in valid_modes:
            raise ValueError(f"Invalid batch mode: {mode}")
        provider = "local" if str(params.get("provider") or "gemini").strip().lower() == "local" else "gemini"
        if provider == "local" and mode in ("submit", "status", "review-submit", "review-status"):
            raise ValueError(f"Mode '{mode}' is only supported for Gemini Batch API, not local LLM")

        gt_in = resolve_safe_path(params.get("gt_input_dir") or f"{DEFAULT_TRANSLATION_DIR}/input")
        gt_out = resolve_safe_path(params.get("gt_output_dir") or f"{DEFAULT_TRANSLATION_DIR}/output")
        state_file = resolve_safe_path(params.get("state_file") or "work/batch_state.json")
        if provider == "local":
            model_val = str(params.get("local_model") or params.get("model") or "qwen4-35b-a3b").strip()
        else:
            model_val = str(params.get("model") or "gemini-4-helium").strip()

        source_lang = str(params.get("source_lang") or "auto").strip() or "auto"
        target_lang = str(params.get("target_lang") or "zh-CN").strip() or "zh-CN"
        cmd = [
            sys.executable,
            str(PIPELINE_DIR / "gemini_batch_translate.py"),
            "--provider",
            provider,
            "--source-lang",
            source_lang,
            "--target-lang",
            target_lang,
            "--mode",
            mode,
            "--gt-input-dir",
            to_pipeline_rel(gt_in),
            "--gt-output-dir",
            to_pipeline_rel(gt_out),
            "--state-file",
            to_pipeline_rel(state_file),
            "--model",
            model_val,
            "--chunk-size",
            str(int(params.get("chunk_size") or 20)),
            "--context-num",
            str(int(params.get("context_num") if params.get("context_num") not in (None, "") else 5)),
            "--limit-files",
            str(int(params.get("limit_files") or 0)),
        ]
        if provider != "local":
            cmd.extend([
                "--thinking-level",
                str(params.get("thinking_level") or "low").strip(),
                "--poll-interval",
                str(int(params.get("poll_interval") or 20)),
            ])
        if provider == "local":
            local_thinking = str(params.get("local_thinking") or "off").strip().lower()
            if local_thinking == "on":
                local_thinking = "low"
            elif local_thinking not in ("off", "low", "medium", "high", "xhigh", "server"):
                local_thinking = "off"
            cmd.extend([
                "--local-api-base",
                str(params.get("local_api_base") or "http://127.0.0.1:8080/v1").strip(),
                "--local-context-length",
                str(int(params.get("local_context_length") or 100000)),
                "--local-max-tokens",
                str(int(params.get("local_max_tokens") or 16384)),
                "--local-thinking",
                local_thinking,
                "--local-temperature",
                str(float(params.get("local_temperature") if params.get("local_temperature") not in (None, "") else 0.3)),
                "--local-presence-penalty",
                str(float(params.get("local_presence_penalty") if params.get("local_presence_penalty") not in (None, "") else 0.15)),
                "--local-workers",
                str(max(1, int(params.get("local_workers") or 4))),
                "--local-timeout",
                str(int(params.get("local_timeout") or 600)),
            ])
        dict_raw = str(params.get("dict_file") or "").strip()
        if dict_raw:
            cmd.extend(["--dict-file", to_pipeline_rel(resolve_safe_path(dict_raw))])
        jp_txt_raw = str(params.get("jp_txt") or "").strip()
        if jp_txt_raw:
            cmd.extend(["--jp-txt", to_pipeline_rel(resolve_safe_path(jp_txt_raw))])
        gendic_json_raw = str(params.get("gendic_json") or "").strip()
        if gendic_json_raw:
            cmd.extend(["--gendic-json", to_pipeline_rel(resolve_safe_path(gendic_json_raw))])
        content_mode = str(params.get("content_mode") or "").strip().lower()
        if content_mode in ("auto", "novel", "galgame"):
            cmd.extend(["--content-mode", content_mode])
        if params.get("translate_names") is False:
            cmd.append("--no-translate-names")
        if params.get("skip_punct_lines") is False:
            cmd.append("--no-skip-punct-lines")
        if params.get("pack_small_files") is False:
            cmd.append("--no-pack-small-files")
        if params.get("compact_glossary") is False:
            cmd.append("--no-compact-glossary")
        rev_txt_raw = str(params.get("review_txt") or "").strip()
        if rev_txt_raw:
            cmd.extend(["--review-txt", to_pipeline_rel(resolve_safe_path(rev_txt_raw))])
        rev_out_raw = str(params.get("review_output") or "").strip()
        if rev_out_raw:
            if rev_out_raw.lower() == "auto":
                cmd.extend(["--review-output", "auto"])
            else:
                cmd.extend(["--review-output", to_pipeline_rel(resolve_safe_path(rev_out_raw))])
        rev_rep_raw = str(params.get("review_report") or "").strip()
        if rev_rep_raw:
            cmd.extend(["--review-report", to_pipeline_rel(resolve_safe_path(rev_rep_raw))])
        bname = str(params.get("batch_name") or "").strip()
        if bname:
            cmd.extend(["--batch-name", bname])
        if params.get("force"):
            cmd.append("--force")
        return cmd, PIPELINE_DIR

    raise ValueError(f"Unknown action: {action}")


FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#0284c7"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="14" fill="url(#bgGrad)"/>
  <rect x="2" y="2" width="60" height="60" rx="12" fill="none" stroke="#334155" stroke-width="2"/>
  <path d="M12 18c6-3 14-2 20 2 6-4 14-5 20-2v28c-6-3-14-2-20 2-6-4-14-5-20-2V18z" fill="#0b1220" stroke="url(#accentGrad)" stroke-width="2.6" stroke-linejoin="round"/>
  <line x1="32" y1="20" x2="32" y2="48" stroke="#38bdf8" stroke-width="2"/>
  <text x="22" y="37" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="700" fill="#94a3b8">あ</text>
  <text x="42" y="37" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="700" fill="#38bdf8">文</text>
  <circle cx="51" cy="13" r="4" fill="#22c55e"/>
</svg>
"""


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BookWalker Novel Pipeline GUI</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"/>
<link rel="alternate icon" href="/favicon.ico"/>
<style>
  :root,
  [data-theme="dark"] {
    color-scheme: dark;
    --bg: #0b1120;
    --bg-grad: radial-gradient(1200px 420px at 15% -10%, rgba(56, 189, 248, 0.11), transparent 60%),
               radial-gradient(900px 360px at 90% -15%, rgba(99, 102, 241, 0.09), transparent 55%);
    --panel: #131d31;
    --card: #131d31;
    --panel-2: #192640;
    --header-bg: rgba(15, 23, 42, 0.86);
    --border: #25344f;
    --border-hover: #3b5278;
    --text: #e2e8f0;
    --text-strong: #f8fafc;
    --muted: #8fa3be;
    --accent: #38bdf8;
    --accent-2: #0ea5e9;
    --accent-hover: #0284c7;
    --accent-soft: rgba(56, 189, 248, 0.16);
    --accent-surface: rgba(14, 165, 233, 0.14);
    --accent-text: #e0f2fe;
    --ok: #22c55e;
    --ok-bg: rgba(34, 197, 94, 0.14);
    --ok-border: rgba(34, 197, 94, 0.42);
    --ok-text: #86efac;
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --warn-border: rgba(245, 158, 11, 0.45);
    --warn-text: #fde68a;
    --err: #f43f5e;
    --err-bg: rgba(244, 63, 94, 0.14);
    --err-border: rgba(244, 63, 94, 0.45);
    --err-text: #fecdd3;
    --chip: #1e2d47;
    --chip-hover: #293c5c;
    --input-bg: #080e1a;
    --stage-bg: #070b14;
    --console-bg: #060a13;
    --console-text: #cbd5e1;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.28);
    --shadow-md: 0 8px 24px rgba(2, 6, 23, 0.36);
    --shadow-lg: 0 16px 40px rgba(2, 6, 23, 0.55);
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 14px;
  }
  [data-theme="light"] {
    color-scheme: light;
    --bg: #f1f5f9;
    --bg-grad: radial-gradient(1200px 420px at 15% -10%, rgba(14, 165, 233, 0.08), transparent 60%),
               radial-gradient(900px 360px at 90% -15%, rgba(99, 102, 241, 0.06), transparent 55%);
    --panel: #ffffff;
    --card: #ffffff;
    --panel-2: #f8fafc;
    --header-bg: rgba(255, 255, 255, 0.88);
    --border: #d8e1ee;
    --border-hover: #94a3b8;
    --text: #1e293b;
    --text-strong: #0f172a;
    --muted: #52627a;
    --accent: #0284c7;
    --accent-2: #0284c7;
    --accent-hover: #0369a1;
    --accent-soft: rgba(2, 132, 199, 0.14);
    --accent-surface: rgba(2, 132, 199, 0.10);
    --accent-text: #0369a1;
    --ok: #16a34a;
    --ok-bg: rgba(22, 163, 74, 0.10);
    --ok-border: rgba(22, 163, 74, 0.38);
    --ok-text: #15803d;
    --warn: #d97706;
    --warn-bg: rgba(217, 119, 6, 0.10);
    --warn-border: rgba(217, 119, 6, 0.40);
    --warn-text: #92400e;
    --err: #e11d48;
    --err-bg: rgba(225, 29, 72, 0.10);
    --err-border: rgba(225, 29, 72, 0.38);
    --err-text: #be123c;
    --chip: #eef2f7;
    --chip-hover: #e2e8f0;
    --input-bg: #f8fafc;
    --stage-bg: #e8eef6;
    --console-bg: #0f172a;
    --console-text: #e2e8f0;
    --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06);
    --shadow-md: 0 6px 20px rgba(15, 23, 42, 0.08);
    --shadow-lg: 0 16px 40px rgba(15, 23, 42, 0.18);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    background-color: var(--bg);
    background-image: var(--bg-grad);
    background-attachment: fixed;
    color: var(--text);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
  }
  /* Subtle custom scrollbars */
  * {
    scrollbar-width: thin;
    scrollbar-color: var(--border-hover) transparent;
  }
  *::-webkit-scrollbar { width: 8px; height: 8px; }
  *::-webkit-scrollbar-track { background: transparent; }
  *::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 999px;
    border: 2px solid transparent;
    background-clip: padding-box;
  }
  *::-webkit-scrollbar-thumb:hover { background: var(--border-hover); background-clip: padding-box; }

  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    padding: 10px 22px;
    background: var(--header-bg);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
    box-shadow: var(--shadow-sm);
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 0; }
  .brand-logo {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(14, 165, 233, 0.25);
  }
  .brand-text { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text-strong);
    line-height: 1.25;
  }
  .brand .sub {
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 520px;
  }
  .top-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--chip);
    border: 1px solid var(--border);
    color: var(--text);
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
    font-variant-numeric: tabular-nums;
  }
  .badge:hover { border-color: var(--border-hover); }
  .badge::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--muted);
    flex-shrink: 0;
  }
  .badge.running { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
  .badge.running::before { background: var(--accent); animation: pulseDot 1.3s ease-in-out infinite; }
  .badge.done { border-color: var(--ok-border); color: var(--ok-text); background: var(--ok-bg); }
  .badge.done::before { background: var(--ok); }
  .badge.error { border-color: var(--err-border); color: var(--err-text); background: var(--err-bg); }
  .badge.error::before { background: var(--err); }
  .badge.stopped { border-color: var(--warn-border); color: var(--warn-text); background: var(--warn-bg); }
  .badge.stopped::before { background: var(--warn); }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.35); }
  }

  .container { max-width: 1460px; margin: 0 auto; padding: 16px 20px 32px; }

  .tabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 16px;
    padding: 6px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-sm);
  }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 8px 13px;
    border-radius: 9px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tab-btn:hover { color: var(--text-strong); background: var(--chip); }
  .tab-btn.active {
    background: var(--accent-surface);
    color: var(--accent-text);
    border-color: var(--accent);
    box-shadow: 0 2px 8px var(--accent-soft);
  }
  .tab-btn:focus-visible,
  button:focus-visible,
  input:focus-visible,
  select:focus-visible,
  textarea:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  .mode-switch {
    display: inline-flex;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 2px;
    gap: 2px;
  }
  .mode-btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 5px 11px;
    border-radius: 7px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    transition: all 0.15s ease;
  }
  .mode-btn:hover { color: var(--text-strong); }
  .mode-btn.active {
    background: var(--accent-2);
    color: #ffffff;
    box-shadow: 0 1px 4px rgba(14, 165, 233, 0.35);
  }
  .engine-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 8px 12px;
    margin-bottom: 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .token-opt-box {
    background: var(--accent-soft);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: var(--radius-md);
    padding: 10px 12px;
    margin-top: 10px;
  }
  .token-opt-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 6px;
  }

  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: panelFadeIn 0.16s ease-out; }
  @keyframes panelFadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 980px) {
    .grid-2 { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 16px 18px;
    margin-bottom: 16px;
    box-shadow: var(--shadow-sm);
    transition: border-color 0.18s ease;
  }
  .card h2 {
    margin: 0 0 6px;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text-strong);
  }
  .card p.desc {
    margin: 0 0 14px;
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.55;
  }

  .form-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 720px) {
    .form-grid { grid-template-columns: 1fr; }
  }
  .field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
  .field.full { grid-column: 1 / -1; }
  .field label { font-size: 12px; font-weight: 600; color: var(--text); opacity: 0.9; }
  .field .hint { font-size: 11px; color: var(--muted); }
  input[type="text"], input[type="number"], input[type="password"], input[type="search"], select, textarea {
    width: 100%;
    background: var(--input-bg);
    color: var(--text-strong);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 13px;
    font-family: inherit;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
  }
  input[type="number"] { font-variant-numeric: tabular-nums; }
  input::placeholder, textarea::placeholder { color: var(--muted); opacity: 0.72; }
  input:hover:not(:disabled), select:hover:not(:disabled), textarea:hover:not(:disabled) {
    border-color: var(--border-hover);
  }
  input:disabled, select:disabled, textarea:disabled {
    opacity: 0.52;
    cursor: not-allowed;
  }
  textarea {
    font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.58;
    resize: vertical;
  }
  input:focus, select:focus, textarea:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft);
  }
  select optgroup {
    background: var(--panel);
    color: var(--accent);
    font-weight: 700;
    font-style: normal;
  }
  select option {
    background: var(--input-bg);
    color: var(--text-strong);
    font-weight: 400;
  }
  .checks {
    display: flex;
    flex-wrap: wrap;
    gap: 12px 16px;
    margin: 12px 0;
  }
  .check-item {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  .check-item input[type="checkbox"] {
    accent-color: var(--accent);
    width: 15px;
    height: 15px;
    cursor: pointer;
  }

  .btn-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    align-items: center;
  }
  button.btn {
    border: 1px solid var(--border);
    background: var(--chip);
    color: var(--text-strong);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    transition: background 0.14s ease, border-color 0.14s ease, transform 0.08s ease, box-shadow 0.14s ease;
  }
  button.btn:hover:not(:disabled) { background: var(--chip-hover); border-color: var(--border-hover); }
  button.btn:active:not(:disabled) { transform: translateY(1px); }
  button.btn:disabled { opacity: 0.48; cursor: not-allowed; }
  button.btn.primary {
    background: var(--accent-2);
    border-color: var(--accent);
    color: #ffffff;
    box-shadow: 0 2px 8px var(--accent-soft);
  }
  button.btn.primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent); }
  button.btn.danger {
    background: var(--err-bg);
    border-color: var(--err-border);
    color: var(--err-text);
  }
  button.btn.danger:hover:not(:disabled) { background: rgba(244, 63, 94, 0.24); border-color: var(--err); }
  button.btn.ok {
    background: var(--ok-bg);
    border-color: var(--ok-border);
    color: var(--ok-text);
  }
  button.btn.ok:hover:not(:disabled) { background: rgba(34, 197, 94, 0.24); border-color: var(--ok); }
  button.btn.sm { padding: 5px 10px; font-size: 12px; border-radius: 7px; }
  button.btn.xs { padding: 3px 8px; font-size: 11px; border-radius: 6px; }

  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .chip-btn {
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    color: var(--warn-text);
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: background 0.14s ease;
  }
  .chip-btn:hover { background: rgba(245, 158, 11, 0.26); }

  .table-wrap {
    max-height: 290px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--input-bg);
    margin-top: 10px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th, td {
    text-align: left;
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
  }
  th {
    position: sticky;
    top: 0;
    background: var(--panel-2);
    color: var(--muted);
    font-weight: 600;
    z-index: 2;
  }
  tr.clickable:hover { background: var(--accent-soft); cursor: pointer; }

  .console-card.collapsed .console-box { display: none; }
  .console-box {
    background: var(--console-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    height: 240px;
    overflow: auto;
    font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 12px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--console-text);
    transition: height 0.18s ease;
  }
  .console-box.tall { height: 460px; }
  .console-preview {
    font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
    font-size: 11.5px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 520px;
    display: none;
  }
  .console-card.collapsed .console-preview { display: inline-block; }

  .file-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .file-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 12px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 12.5px;
    transition: border-color 0.14s ease;
  }
  .file-row:hover { border-color: var(--border-hover); }
  .file-meta { color: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }
  .toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    background: var(--panel);
    border: 1px solid var(--accent);
    border-left: 4px solid var(--accent);
    color: var(--text-strong);
    padding: 11px 16px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 500;
    z-index: 120;
    box-shadow: var(--shadow-lg);
    max-width: min(440px, calc(100vw - 32px));
    opacity: 0;
    transform: translateY(10px);
    pointer-events: none;
    transition: opacity 0.18s ease, transform 0.18s ease;
  }
  .toast.show {
    opacity: 1;
    transform: translateY(0);
    pointer-events: auto;
  }
  .toast.ok { border-color: var(--ok-border); border-left-color: var(--ok); }
  .toast.error { border-color: var(--err-border); border-left-color: var(--err); }
  .inline-row { display: flex; gap: 8px; align-items: center; min-width: 0; }
  .inline-row > *:first-child { flex: 1; min-width: 0; }
  .muted { color: var(--muted); font-size: 12px; }
  .project-card {
    padding: 12px 14px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    gap: 7px;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .project-card:hover { border-color: var(--border-hover); }
  .project-card.active {
    border-color: var(--accent);
    background: var(--accent-soft);
    box-shadow: 0 0 0 1px var(--accent-soft);
  }
  .proj-progress {
    display: flex;
    gap: 4px;
    height: 4px;
    border-radius: 999px;
    overflow: hidden;
    background: var(--border);
  }
  .proj-progress-seg {
    flex: 1;
    background: transparent;
    transition: background 0.2s ease;
  }
  .proj-progress-seg.done { background: var(--ok); }
  .proj-progress-seg.partial { background: var(--accent); }
  .series-group-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding: 7px 11px;
    margin-top: 6px;
    border-left: 3px solid var(--accent);
    background: var(--accent-soft);
    border-radius: 6px;
    font-size: 13px;
  }
  .series-group-head:first-child { margin-top: 0; }
  .proj-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .proj-chips { display: flex; flex-wrap: wrap; gap: 5px; }
  .proj-chip {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--chip);
    border: 1px solid var(--border);
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .proj-chip.ok { border-color: var(--ok-border); color: var(--ok-text); background: var(--ok-bg); }
  .browser-box {
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .browser-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 6px;
  }
  .browser-list {
    max-height: 190px;
    overflow: auto;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .browser-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 5px 8px;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
    color: var(--text);
  }
  .browser-item:hover { background: var(--chip); }
  .browser-item.disabled { color: var(--muted); opacity: 0.7; }
  .src-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--chip);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .cdp-status-box {
    margin-top: 12px;
    padding: 10px 12px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    font-size: 12.5px;
  }
  .cdp-status-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .cdp-status-line {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .cdp-dot {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: #64748b;
    display: inline-block;
    flex-shrink: 0;
  }
  .cdp-dot.ok { background: var(--ok); box-shadow: 0 0 8px rgba(34, 197, 94, 0.55); }
  .cdp-dot.warn { background: var(--warn); }
  .cdp-tabs-list {
    margin-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    max-height: 150px;
    overflow: auto;
  }
  .cdp-tab-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 9px;
    border-radius: 7px;
    background: var(--panel);
    border: 1px solid var(--border);
    font-size: 12px;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.14s ease;
  }
  .cdp-tab-item:hover { border-color: var(--accent); }
  .cdp-tab-item.reader { border-color: var(--ok-border); background: var(--ok-bg); }
  .cdp-tab-item.selected { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }
  .cdp-tab-title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
  }
  .cdp-tab-url {
    color: var(--muted);
    font-size: 11px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 45%;
  }

  /* ==================== IMAGE WORKBENCH STUDIO STYLES ==================== */
  .wb-layout {
    display: grid;
    grid-template-columns: minmax(340px, 42%) minmax(0, 58%);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1080px) {
    .wb-layout { grid-template-columns: 1fr; }
  }
  .wb-config-bar {
    padding: 12px 16px;
  }
  .wb-config-details > summary {
    cursor: pointer;
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    user-select: none;
  }
  .wb-config-details > summary::-webkit-details-marker { display: none; }
  .wb-filter-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }
  .wb-filter-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }
  .wb-pill-cnt {
    font-size: 10.5px;
    opacity: 0.85;
    padding: 0 5px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    font-variant-numeric: tabular-nums;
  }
  .wb-gallery-controls {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .wb-density-group {
    display: inline-flex;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 2px;
    gap: 2px;
  }
  .wb-density-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 5px;
    cursor: pointer;
  }
  .wb-density-btn.active { background: var(--accent-2); color: #fff; }
  .img-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(var(--wb-thumb-min, 120px), 1fr));
    gap: 9px;
    max-height: 500px;
    overflow: auto;
    padding: 8px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .img-grid.size-sm { --wb-thumb-min: 92px; --wb-thumb-h: 88px; }
  .img-grid.size-md { --wb-thumb-min: 120px; --wb-thumb-h: 118px; }
  .img-grid.size-lg { --wb-thumb-min: 162px; --wb-thumb-h: 162px; }
  .img-card {
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 6px;
    border-radius: 9px;
    background: var(--panel);
    border: 1px solid var(--border);
    cursor: pointer;
    content-visibility: auto;
    contain-intrinsic-size: 120px 152px;
    transition: border-color 0.14s ease, transform 0.1s ease, box-shadow 0.14s ease;
  }
  .img-card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .img-card.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent-soft), var(--shadow-sm);
    background: var(--panel-2);
  }
  .img-thumb-wrap {
    position: relative;
    width: 100%;
    height: var(--wb-thumb-h, 118px);
    background: var(--stage-bg);
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .img-thumb {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .img-card-del {
    position: absolute;
    top: 4px;
    right: 4px;
    width: 20px;
    height: 20px;
    border-radius: 999px;
    border: 1px solid var(--err-border);
    background: rgba(15, 23, 42, 0.82);
    color: #fecdd3;
    font-size: 12px;
    line-height: 1;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    opacity: 0.78;
    transition: opacity 0.14s ease, background 0.14s ease;
  }
  .img-card:hover .img-card-del { opacity: 1; }
  .img-card-del:hover { background: var(--err); color: #fff; }
  .img-card-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    font-size: 11px;
  }
  .img-card-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--text-strong);
    font-weight: 500;
    font-variant-numeric: tabular-nums;
  }
  .img-badge {
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: var(--accent);
    flex-shrink: 0;
  }
  .img-badge.ok {
    background: var(--ok-bg);
    border-color: var(--ok-border);
    color: var(--ok-text);
  }
  .img-badge.warn {
    background: var(--warn-bg);
    border-color: var(--warn-border);
    color: var(--warn-text);
  }
  .img-badge.err {
    background: var(--err-bg);
    border-color: var(--err-border);
    color: var(--err-text);
  }
  .wb-stage-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    padding: 7px 10px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px 9px 0 0;
    border-bottom: none;
  }
  .wb-tool-group {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .crop-stage {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 340px;
    max-height: 600px;
    overflow: auto;
    background-color: var(--stage-bg);
    background-image:
      linear-gradient(45deg, rgba(148, 163, 184, 0.06) 25%, transparent 25%),
      linear-gradient(-45deg, rgba(148, 163, 184, 0.06) 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, rgba(148, 163, 184, 0.06) 75%),
      linear-gradient(-45deg, transparent 75%, rgba(148, 163, 184, 0.06) 75%);
    background-size: 18px 18px;
    background-position: 0 0, 0 9px, 9px -9px, -9px 0;
    border: 1px solid var(--border);
    border-radius: 0 0 9px 9px;
    padding: 12px;
  }
  .crop-canvas {
    cursor: crosshair;
    user-select: none;
    touch-action: none;
    display: block;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    border-radius: 3px;
  }
  .wb-coords-bar {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr)) auto;
    gap: 8px;
    align-items: end;
    margin-top: 10px;
    padding: 9px 10px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  @media (max-width: 640px) {
    .wb-coords-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .wb-coord-field { display: flex; flex-direction: column; gap: 3px; }
  .wb-coord-field label { font-size: 10.5px; color: var(--muted); font-weight: 600; }
  .wb-coord-field input { padding: 5px 7px; font-size: 12px; }
  .wb-save-grid {
    display: grid;
    grid-template-columns: 112px minmax(0, 1fr);
    gap: 12px;
    align-items: center;
    margin-top: 10px;
    padding: 10px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  @media (max-width: 640px) {
    .wb-save-grid { grid-template-columns: 1fr; }
  }
  .wb-preview-box {
    width: 112px;
    height: 112px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--stage-bg);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .wb-preview-box canvas {
    max-width: 100%;
    max-height: 100%;
    display: block;
  }
  .wb-preview-label {
    position: absolute;
    bottom: 3px;
    right: 4px;
    font-size: 9.5px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(15, 23, 42, 0.8);
    color: #e2e8f0;
    font-variant-numeric: tabular-nums;
  }
  .wb-shortcuts-hint {
    margin-top: 8px;
    font-size: 11px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .kbd {
    display: inline-block;
    padding: 1px 5px;
    font-size: 10.5px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    background: var(--chip);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text);
  }
  .placement-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 360px;
    overflow: auto;
  }
  .placement-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 9px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    transition: border-color 0.14s ease;
  }
  .placement-item:hover { border-color: var(--border-hover); }
  .placement-item.missing { border-color: var(--err-border); background: var(--err-bg); }
  .placement-thumb {
    width: 56px;
    height: 78px;
    object-fit: contain;
    background: var(--stage-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    flex-shrink: 0;
    cursor: pointer;
  }
  .placement-body { flex: 1; min-width: 0; font-size: 12px; }
  .placement-snippet {
    color: var(--muted);
    font-size: 11.5px;
    margin-top: 3px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .wb-search-results {
    margin-top: 8px;
    max-height: 190px;
    overflow: auto;
    display: flex;
    flex-direction: column;
    gap: 5px;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px;
    background: var(--input-bg);
  }
  .wb-search-hit {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 8px;
    border-radius: 6px;
    background: var(--panel);
    border: 1px solid var(--border);
    font-size: 12px;
    cursor: pointer;
    transition: border-color 0.14s ease;
  }
  .wb-search-hit:hover { border-color: var(--accent); }
  .wb-search-hit-text {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  /* Fullscreen Lightbox Dialog */
  dialog.wb-lightbox {
    padding: 0;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--panel);
    color: var(--text);
    max-width: 94vw;
    max-height: 92vh;
    width: auto;
    box-shadow: var(--shadow-lg);
    overflow: hidden;
  }
  dialog.wb-lightbox::backdrop {
    background: rgba(2, 6, 23, 0.78);
    backdrop-filter: blur(4px);
  }
  .wb-lightbox-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--panel-2);
  }
  .wb-lightbox-body {
    padding: 12px;
    background: var(--stage-bg);
    display: flex;
    align-items: center;
    justify-content: center;
    max-height: calc(92vh - 58px);
    overflow: auto;
  }
  .wb-lightbox-body img {
    max-width: 88vw;
    max-height: calc(90vh - 82px);
    object-fit: contain;
    display: block;
    border-radius: 4px;
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <img class="brand-logo" src="/favicon.svg" alt="" width="30" height="30"/>
    <div class="brand-text">
      <h1 data-i18n="appTitle">BookWalker 轻小说自动化汉化工作台</h1>
      <span class="sub" id="wsSubtitle"></span>
    </div>
  </div>
  <div class="top-actions">
    <input type="hidden" id="workflow_mode" value="novel"/>
    <div class="mode-switch" role="group" aria-label="Workflow Mode">
      <button type="button" class="mode-btn active" id="btnModeNovel" onclick="switchWorkflowMode('novel')" data-i18n="modeNovel">轻小说 / 文档</button>
      <button type="button" class="mode-btn" id="btnModeGalgame" onclick="switchWorkflowMode('galgame')" data-i18n="modeGalgame">Galgame / JSON</button>
    </div>
    <select id="activeProjectSelect" onchange="selectProject(this.value)" style="width:auto; min-width:170px; max-width:260px; padding:5px 9px; font-size:12px;"></select>
    <span id="jobBadge" class="badge" onclick="focusConsolePanel()" data-i18n="status_idle">空闲</span>
    <button class="btn sm" onclick="refreshState()" data-i18n="btnRefresh">刷新资产</button>
    <button class="btn sm" id="themeToggleBtn" type="button" onclick="toggleTheme()" title="Switch Dark / Light Theme">☀️</button>
    <button class="btn sm primary" id="langToggleBtn" onclick="toggleLang()">English</button>
  </div>
</header>

<div class="container">
  <div class="tabs">
    <button class="tab-btn active" data-wf="both" data-tab="tab-projects" onclick="switchTab('tab-projects')" data-i18n="tabProjects">0. 项目管理</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-capture" onclick="switchTab('tab-capture')" data-i18n="tabCapture">1. 截图采集</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-ocr" onclick="switchTab('tab-ocr')" data-i18n="tabOcr">2. 批量 OCR</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-galtransl" onclick="switchTab('tab-galtransl')" data-i18n="tabGaltransl">3. 清洗 &amp; 分段准备</button>
    <button class="tab-btn" data-wf="galgame" data-tab="tab-galgame" onclick="switchTab('tab-galgame')" style="display:none;" data-i18n="tabGalgame">1. Galgame JSON &amp; 字典翻译</button>
    <button class="tab-btn" data-wf="both" data-tab="tab-batch" onclick="switchTab('tab-batch')" data-i18n="tabBatch">3.5. AI 翻译 &amp; 审校 (Gemini / 本地 LLM)</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-reconstruct" onclick="switchTab('tab-reconstruct')" data-i18n="tabReconstruct">4. 译文还原</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-epub" onclick="switchTab('tab-epub')" data-i18n="tabEpub">5. TXT 校对 &amp; 目录转 EPUB</button>
    <button class="tab-btn" data-wf="novel" data-tab="tab-images" onclick="switchTab('tab-images')" data-i18n="tabImages">6. 图像工作台</button>
  </div>

  <!-- TAB 0: PROJECTS -->
  <section id="tab-projects" class="tab-panel active">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="projFormTitle">创建 / 编辑项目</h2>
        <p class="desc" data-i18n="projFormDesc">填写项目标识与书名后，可一键生成独立工作目录、GalTransl 项目目录、config.yaml 及空白术语字典，并自动同步后续所有步骤路径。</p>
        <div class="form-grid">
          <div class="field full">
            <label data-i18n="lblProjSeries">所属书籍系列 (可选，用于归类与共享系列字典)</label>
            <div class="inline-row">
              <select id="proj_series_pick" onchange="onProjSeriesPick()"></select>
              <input type="text" id="proj_series" data-i18n-ph="phProjSeries" placeholder="留空为独立单卷" oninput="onProjSeriesInput()"/>
            </div>
          </div>
          <div class="field full">
            <label data-i18n="lblProjSeriesDir">系列总目录 (series_dir，可选；填写后各卷子目录与系列总字典自动归入此目录)</label>
            <input type="text" id="proj_series_dir" data-i18n-ph="phProjSeriesDir" placeholder="例如 series/my_series（留空使用传统平铺目录）" oninput="onProjSeriesDirInput()"/>
          </div>
          <div class="field">
            <label data-i18n="lblProjId">项目标识 (Slug，用于目录名)</label>
            <input type="text" id="proj_id" data-i18n-ph="phProjId" placeholder="vol1" oninput="onProjIdInput()"/>
          </div>
          <div class="field">
            <label data-i18n="lblProjName">书名 / 项目名称</label>
            <input type="text" id="proj_name" data-i18n-ph="phProjName" placeholder="书名 / 项目名称"/>
          </div>
          <div class="field">
            <label data-i18n="lblAuthor">作者 (--author)</label>
            <input type="text" id="proj_author" value="Unknown" oninput="markProjPathEdited('author')"/>
          </div>
          <div class="field">
            <label data-i18n="lblCoverOpt">指定封面图片 (可选)</label>
            <input type="text" id="proj_cover" placeholder="001.png"/>
          </div>
          <div class="field full">
            <label data-i18n="lblProjImgDir">截图目录 (images_dir)</label>
            <div class="inline-row">
              <select id="proj_img_pick" onchange="syncPick('proj_img_pick','proj_images_dir'); markProjPathEdited('img')"></select>
              <input type="text" id="proj_images_dir" value="../output" oninput="markProjPathEdited('img')"/>
            </div>
          </div>
          <div class="field">
            <label data-i18n="lblProjWorkDir">工作目录 (work_dir)</label>
            <input type="text" id="proj_work_dir" value="work" oninput="markProjPathEdited('work')"/>
          </div>
          <div class="field">
            <label data-i18n="lblProjGtDir">翻译目录 (translation)</label>
            <input type="text" id="proj_gt_dir" value="translation" oninput="markProjPathEdited('gt')"/>
          </div>
          <div class="field full">
            <label data-i18n="lblProjDictFile">共享 / 自定义字典路径 (可选，留空使用项目默认字典)</label>
            <div class="inline-row">
              <select id="proj_dict_pick" onchange="syncPick('proj_dict_pick','proj_dict_file'); markProjPathEdited('dict')"></select>
              <input type="text" id="proj_dict_file" data-i18n-ph="phProjDictFile" placeholder="留空使用默认路径（同系列填同一路径即可共享）" oninput="markProjPathEdited('dict')"/>
            </div>
          </div>
          <div class="field full">
            <label data-i18n="lblProjInheritDict">从已有项目继承 / 合并字典 (可选，仅在点击保存时执行)</label>
            <select id="proj_inherit_dict"></select>
          </div>
        </div>
        <div class="checks">
          <label class="check-item"><input type="checkbox" id="proj_init_dirs" checked/> <span data-i18n="chkProjInitDirs">创建目录结构 (images / work / translation)</span></label>
          <label class="check-item"><input type="checkbox" id="proj_init_config" checked/> <span data-i18n="chkProjInitConfig">生成 config.yaml (不覆盖已有文件)</span></label>
          <label class="check-item"><input type="checkbox" id="proj_init_dict" checked/> <span data-i18n="chkProjInitDict">生成 项目GPT字典.txt (若不存在)</span></label>
        </div>
        <div class="btn-row">
          <button class="btn primary" onclick="saveAndInitProject()" data-i18n="btnSaveInitProj">保存并生成/初始化项目</button>
          <button class="btn" onclick="resetProjectForm()" data-i18n="btnNewProjForm">新建空白表单</button>
        </div>
      </div>

      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px;">
          <h2 style="margin:0;" data-i18n="projListTitle">项目列表与进度</h2>
          <button class="btn sm" onclick="scanExistingProjects()" data-i18n="btnScanProjects">扫描已有工作目录</button>
        </div>
        <p class="desc" data-i18n="projListDesc">切换项目会自动把第 1～5 步的所有路径、书名与封面同步为当前项目配置。</p>
        <div id="projectsListBox" class="file-list"></div>
      </div>
    </div>
  </section>

  <!-- TAB 1: CAPTURE -->
  <section id="tab-capture" class="tab-panel">
    <div class="card">
      <h2 data-i18n="capTitle">网页阅读器截图采集</h2>
      <p class="desc" data-i18n="capDesc">通过 Playwright CDP 连接已开启远程调试端口 (--remote-debugging-port=9222) 的浏览器，支持任意网站阅读器标签页：按所选方向（向左/向右）自动翻页并截图保存，遇到重复帧、死循环或结束弹窗自动停止。</p>
      <div class="form-grid">
        <div class="field">
          <label data-i18n="lblCdpUrl">Chrome CDP 地址</label>
          <input type="text" id="cap_cdp_url" value="http://localhost:9222"/>
        </div>
        <div class="field">
          <label data-i18n="lblOutImgDir">截图保存目录</label>
          <input type="text" id="cap_output_dir" value="../output"/>
        </div>
        <div class="field">
          <label data-i18n="lblWaitSec">每页等待秒数 (--wait)</label>
          <input type="number" id="cap_wait" value="1.0" step="0.1" min="0.2"/>
        </div>
        <div class="field">
          <label data-i18n="lblBrowserUrl">浏览器打开网址</label>
          <input type="text" id="cap_browser_url" value="" data-i18n-ph="phBrowserUrl" placeholder="https://... 任意阅读器或网页地址（可留空）"/>
        </div>
        <div class="field">
          <label data-i18n="lblDirection">翻页方向</label>
          <select id="cap_direction">
            <option value="left" data-i18n="optDirLeft">向左翻页 (ArrowLeft)</option>
            <option value="right" data-i18n="optDirRight">向右翻页 (ArrowRight)</option>
          </select>
        </div>
        <div class="field" style="grid-column: 1 / -1;">
          <label data-i18n="lblTargetUrl">目标标签页 URL / 标题关键词（可选）</label>
          <input type="text" id="cap_target_url" value="" data-i18n-ph="phTargetUrl" placeholder="留空则采集当前激活标签页；也可点击下方标签页列表直接选择"/>
        </div>
        <div class="field">
          <label data-i18n="lblBrowserChoice">采集浏览器</label>
          <select id="cap_browser_choice" onchange="onBrowserChoiceChange()">
            <option value="auto" data-i18n="optBrowserAutoStatic">自动检测 (Auto)</option>
            <option value="custom" data-i18n="optBrowserCustom">自定义路径</option>
          </select>
        </div>
        <div class="field">
          <label data-i18n="lblBrowserProfile">独立配置目录（可选，保留登录状态）</label>
          <input type="text" id="cap_browser_profile" value="" data-i18n-ph="phBrowserProfile" placeholder="留空使用默认 .browser_profile"/>
        </div>
        <div class="field" id="cap_browser_custom_field" style="display:none; grid-column: 1 / -1;">
          <label data-i18n="lblBrowserCustomPath">自定义浏览器可执行文件路径</label>
          <input type="text" id="cap_browser_custom_path" value="" data-i18n-ph="phBrowserCustomPath" placeholder="/usr/bin/google-chrome 或 /mnt/c/Program Files/Google/Chrome/Application/chrome.exe"/>
        </div>
      </div>
      <div class="btn-row">
        <button class="btn" id="btnLaunchBrowser" onclick="launchCaptureBrowser()" data-i18n="btnOpenBrowser">打开采集浏览器</button>
        <button class="btn" id="btnCheckCdp" onclick="checkCdpStatus(true)" data-i18n="btnCheckCdp">检测 CDP 状态</button>
        <button class="btn danger" id="btnCloseBrowser" onclick="closeCaptureBrowser()" data-i18n="btnCloseBrowser">关闭采集浏览器</button>
        <button class="btn primary" onclick="runCapture()" data-i18n="btnStartCapture">开始采集截图</button>
        <button class="btn danger" onclick="stopJob()" data-i18n="btnStopJob">安全停止任务 (SIGINT)</button>
      </div>
      <div id="cdpStatusBox" class="cdp-status-box">
        <div class="cdp-status-head">
          <div class="cdp-status-line">
            <span class="cdp-dot" id="cdpDot"></span>
            <span id="cdpStatusText" data-i18n="cdpStatusIdle">尚未检测 CDP 连接状态</span>
          </div>
          <span class="muted" id="cdpBrowserMeta"></span>
        </div>
        <div id="cdpTabsList" class="cdp-tabs-list" style="display:none;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: OCR -->
  <section id="tab-ocr" class="tab-panel">
    <div class="card">
      <h2 data-i18n="ocrTitle">本地批量 OCR 提取 (llama.cpp / vLLM)</h2>
      <p class="desc" data-i18n="ocrDesc">逐页调用 OpenAI 兼容视觉接口或 Google Gemini API 识别竖排/横排书籍与文档正文，支持双页自动拆单页、自适应思考控制、自动跳过注音与页眉页码及断点续传。</p>
      <div class="form-grid">
        <div class="field full">
          <label data-i18n="lblOcrProvider">OCR 引擎 (--provider)</label>
          <select id="ocr_provider" onchange="onOcrProviderChange()">
            <option value="openai" data-i18n="optOcrProviderOpenai">OpenAI 兼容视觉接口 (vLLM / llama.cpp / Ollama / 中转)</option>
            <option value="gemini" data-i18n="optOcrProviderGemini">Google Gemini API (云端视觉直连)</option>
          </select>
        </div>
        <div class="field">
          <label data-i18n="lblInputImgDir">截图输入目录</label>
          <div class="inline-row">
            <select id="ocr_dir_pick" onchange="syncPick('ocr_dir_pick','ocr_input_dir')"></select>
            <input type="text" id="ocr_input_dir" value="../output"/>
          </div>
        </div>
        <div class="field">
          <label data-i18n="lblOcrOutput">OCR 缓存输出 JSON</label>
          <input type="text" id="ocr_output" value="work/ocr_pages.json"/>
        </div>
        <div class="field" data-ocr-provider="openai">
          <label data-i18n="lblApiBase">OpenAI 兼容接口地址 (--api-base)</label>
          <input type="text" id="ocr_api_base" value="http://127.0.0.1:8080/v1"/>
        </div>
        <div class="field" data-ocr-provider="openai">
          <label data-i18n="lblModel">模型名称 (--model)</label>
          <div class="inline-row">
            <input type="text" id="ocr_model" value="qwen3.8-27b" list="ocr_model_list"/>
            <datalist id="ocr_model_list"></datalist>
            <button class="btn sm" type="button" id="btnFetchOcrLocalModels" onclick="fetchOcrLocalModels()" data-i18n="btnFetchLocalModels">拉取模型</button>
          </div>
        </div>
        <div class="field" data-ocr-provider="openai">
          <label data-i18n="lblApiKey">API Key</label>
          <input type="text" id="ocr_api_key" value="sk-local"/>
        </div>
        <div class="field" data-ocr-provider="gemini" style="display:none;">
          <label data-i18n="lblOcrGeminiApiKey">Gemini API Key（仅注入进程环境变量，不保存不打印）</label>
          <input type="password" id="ocr_gemini_api_key" data-i18n-ph="phOcrGeminiApiKey" placeholder="留空则复用翻译页 Key 或读取服务端 GEMINI_API_KEY"/>
        </div>
        <div class="field" data-ocr-provider="gemini" style="display:none;">
          <label data-i18n="lblOcrGeminiModel">Gemini 视觉模型 (--model)</label>
          <div class="inline-row">
            <input type="text" id="ocr_gemini_model" value="gemini-3.8-flash" list="ocr_gemini_model_list"/>
            <datalist id="ocr_gemini_model_list">
              <option value="gemini-3.8-flash"></option>
              <option value="gemini-4-helium"></option>
              <option value="gemini-3.5-flash-lite"></option>
              <option value="gemini-4-neon"></option>
            </datalist>
            <button class="btn sm" type="button" id="btnFetchOcrGeminiModels" onclick="fetchOcrGeminiModels()" data-i18n="btnFetchGeminiModels">拉取模型</button>
          </div>
        </div>
        <div class="field" data-ocr-provider="gemini" style="display:none;">
          <label data-i18n="lblOcrGeminiBase">Gemini API 地址（可选，自定义代理/网关）</label>
          <input type="text" id="ocr_gemini_api_base" placeholder="https://generativelanguage.googleapis.com"/>
        </div>
        <div class="field">
          <label data-i18n="lblOcrSplitSpread">双页跨页图自动拆分 (--split-spread)</label>
          <select id="ocr_split_spread">
            <option value="off" data-i18n="optSpreadOff">关闭 — 整图直接识别</option>
            <option value="auto" data-i18n="optSpreadAuto">自动拆分 — 宽图拆单页（保留跨页大图、跳过空白页）</option>
            <option value="always" data-i18n="optSpreadAlways">强制拆分 — 始终对半拆成两页</option>
          </select>
        </div>
        <div class="field">
          <label data-i18n="lblOcrSpreadDir">双页阅读顺序 (--spread-direction)</label>
          <select id="ocr_spread_direction">
            <option value="rtl" data-i18n="optSpreadRtl">从右到左 (RTL，竖排日/中文、漫画)</option>
            <option value="ltr" data-i18n="optSpreadLtr">从左到右 (LTR，横排书籍/双页 PDF)</option>
          </select>
        </div>
        <div class="field">
          <label data-i18n="lblOcrThinking">思考 / 推理控制 (--thinking)</label>
          <select id="ocr_thinking">
            <option value="off" data-i18n="optOcrThinkOff">off（关闭思考；非强制思考模型最快）</option>
            <option value="low" data-i18n="optOcrThinkLow">low（轻量思考；适合强制思考/复杂排版模型）</option>
            <option value="medium">medium</option>
            <option value="high">high</option>
            <option value="xhigh">xhigh</option>
            <option value="server" data-i18n="optOcrThinkServer">server（不传思考参数，跟随服务端默认）</option>
          </select>
        </div>
        <div class="field">
          <label data-i18n="lblCrop">裁切页眉页脚比例 (--crop: 上,下,左,右)</label>
          <input type="text" id="ocr_crop" placeholder="0.05,0.05,0,0"/>
        </div>
        <div class="field">
          <label data-i18n="lblTemp">Temperature</label>
          <input type="number" id="ocr_temp" value="0.15" step="0.05"/>
        </div>
        <div class="field" data-ocr-provider="openai">
          <label data-i18n="lblPresPen">Presence Penalty (0=省略)</label>
          <input type="number" id="ocr_pen" value="0.3" step="0.05"/>
        </div>
        <div class="field">
          <label data-i18n="lblWorkers">并发数 (--workers, vLLM/Gemini 推荐 2~4 / llama.cpp 推荐 1)</label>
          <input type="number" id="ocr_workers" value="4" min="1" max="16"/>
        </div>
        <div class="field">
          <label data-i18n="lblLimit">限制页数 (--limit, 0=全部)</label>
          <input type="number" id="ocr_limit" value="0" min="0"/>
        </div>
        <div class="field">
          <label data-i18n="lblMaxTokens">Max Tokens</label>
          <input type="number" id="ocr_max_tokens" value="4096" min="256"/>
        </div>
        <div class="field">
          <label data-i18n="lblMaxSide">最大边长缩放 (--max-image-side, 0=不缩放)</label>
          <input type="number" id="ocr_max_side" value="0" min="0"/>
        </div>
      </div>
      <div class="checks">
        <label class="check-item"><input type="checkbox" id="ocr_retry_failed"/> <span data-i18n="chkRetryFailed">仅重试失败/空页/异常页 (--retry-failed)</span></label>
        <label class="check-item"><input type="checkbox" id="ocr_force"/> <span data-i18n="chkForce">忽略缓存全部重跑 (--force)</span></label>
        <label class="check-item" data-ocr-provider="openai"><input type="checkbox" id="ocr_no_kwargs"/> <span data-i18n="chkNoKwargs">不发送 chat_template_kwargs</span></label>
      </div>
      <div class="btn-row">
        <button class="btn primary" onclick="runOcr()" data-i18n="btnStartOcr">开始批量 OCR</button>
        <button class="btn" id="btnAuditOcr" onclick="auditOcr()" data-i18n="btnAuditOcr">检测 OCR 异常</button>
        <button class="btn danger" onclick="stopJob()" data-i18n="btnStopJob">安全停止任务 (SIGINT)</button>
      </div>
      <div id="ocrAuditBox" class="cdp-status-box" style="display:none; margin-top:12px;">
        <div class="cdp-status-head">
          <div class="cdp-status-line">
            <span id="ocrAuditSummary"></span>
          </div>
          <button class="btn sm primary" id="btnRetryAnomalousOcr" style="display:none;" onclick="retryAnomalousOcr()" data-i18n="btnRetryAnomalousOcr">一键重试异常页</button>
        </div>
        <div id="ocrAuditList" style="max-height:240px; overflow:auto; font-family:monospace; font-size:12px; margin-top:8px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: CLEAN & GALTRANSL -->
  <section id="tab-galtransl" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="gtPrepTitle">阶段二：跨页合行清洗 &amp; 转换 GalTransl JSON</h2>
        <p class="desc" data-i18n="gtPrepDesc">自动合并同页折行与跨页断句（带防失控引号熔断保护），拆分句首粘连的对话+旁白，导出全书日文 TXT 与 GalTransl 原生 JSON。</p>
        <div class="form-grid">
          <div class="field full">
            <label data-i18n="lblGtSource">OCR 输入源 (ocr_pages.json / 原始 .txt / 文件夹)</label>
            <input type="text" id="gt_input" value="work/ocr_pages.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblJpTxt">输出纯净日文 TXT</label>
            <input type="text" id="gt_jp_txt" value="work/book_jp_clean.txt"/>
          </div>
          <div class="field">
            <label data-i18n="lblGtJsonDir">输出待翻译 JSON 目录</label>
            <input type="text" id="gt_json_dir" value="translation/input"/>
          </div>
          <div class="field">
            <label data-i18n="lblManifest">Manifest 路径</label>
            <input type="text" id="gt_manifest" value="work/manifest.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblMergeLog">合行审计日志路径</label>
            <input type="text" id="gt_merge_log" value="work/merge_audit.log"/>
          </div>
          <div class="field">
            <label data-i18n="lblMaxParas">单文件最大段落数 (--max-paras)</label>
            <input type="number" id="gt_max_paras" value="150" min="0"/>
          </div>
          <div class="field">
            <label data-i18n="lblMaxMergeLines">单段最多合行熔断数 (--max-merge-lines)</label>
            <input type="number" id="gt_max_merge" value="12" min="1"/>
          </div>
          <div class="field full">
            <label data-i18n="lblChapterRegex">章节拆分正则（可选）</label>
            <input type="text" id="gt_chapter_regex" data-i18n-ph="phChapterRegex" placeholder="可选自定义分章正则"/>
          </div>
        </div>
        <div class="checks">
          <label class="check-item"><input type="checkbox" id="gt_cross_only"/> <span data-i18n="chkCrossOnly">仅跨页合行</span></label>
          <label class="check-item"><input type="checkbox" id="gt_no_split"/> <span data-i18n="chkNoSplit">不拆分对话+旁白</span></label>
          <label class="check-item"><input type="checkbox" id="gt_keep_indent"/> <span data-i18n="chkKeepIndent">保留段首全角空格</span></label>
          <label class="check-item"><input type="checkbox" id="gt_keep_pgnum"/> <span data-i18n="chkKeepPgNum">保留纯数字页码行</span></label>
        </div>
        <div class="btn-row">
          <button class="btn primary" onclick="runToGaltransl()" data-i18n="btnRunToGt">执行清洗并生成 JSON</button>
          <button class="btn" onclick="copyDictPrompt()" data-i18n="btnCopyDictPrompt">复制术语表提取 Prompt</button>
          <button class="btn" onclick="runGeminiBatch('gendic')" data-i18n="btnBatchGendic">一键提取全书 GPT 字典 (Gendic)</button>
        </div>
      </div>

      <div class="card">
        <h2 data-i18n="gtFilesTitle">辅助查看与编辑（合行日志 / 字典 / GalTransl 配置）</h2>
        <p class="desc" data-i18n="gtFilesDesc">可直接查看合行审计日志、编辑 galtransl_config.yaml、浏览任意工作目录文件，或粘贴「项目GPT字典.txt」（日文\t中文\t备注）。</p>
        <div class="btn-row" style="margin-top:0; margin-bottom:10px;">
          <button class="btn sm" onclick="loadAuxQuick('merge_log')" data-i18n="btnLoadMergeLog">合行审计日志</button>
          <button class="btn sm" onclick="loadAuxQuick('jp_txt')" data-i18n="btnLoadJpClean">纯净日文 TXT</button>
          <button class="btn sm" onclick="loadAuxQuick('project_config')" data-i18n="btnLoadProjConfig">项目 config.yaml</button>
          <button class="btn sm" onclick="loadAuxFile('galtransl_config.yaml')" data-i18n="btnLoadConfig">模板 galtransl_config.yaml</button>
          <button class="btn sm" onclick="loadAuxQuick('dict')" data-i18n="btnLoadDict">项目GPT字典.txt</button>
        </div>
        <div class="field">
          <label data-i18n="lblCurrentFile">当前编辑/查看文件</label>
          <div class="inline-row">
            <input type="text" id="aux_file_path" value="work/merge_audit.log" onkeydown="if(event.key==='Enter'){event.preventDefault();loadAuxFileFromInput();}"/>
            <button class="btn sm primary" onclick="loadAuxFileFromInput()" data-i18n="btnLoadTxt">加载</button>
            <button class="btn sm" onclick="toggleAuxBrowser()" data-i18n="btnBrowseDir">浏览目录</button>
          </div>
        </div>
        <div id="auxBrowserBox" class="browser-box" style="display:none; margin-top:8px;">
          <div class="browser-toolbar">
            <span class="muted" id="auxBrowserPath">.</span>
            <div class="btn-row" style="margin-top:0;">
              <button class="btn sm" id="auxBrowserUpBtn" onclick="browseAuxParent()" data-i18n="btnParentDir">上一级</button>
              <button class="btn sm" onclick="browseAuxDir('.')">pipeline</button>
              <button class="btn sm" onclick="browseAuxWorkDir()" data-i18n="btnCurWorkDir">当前工作目录</button>
              <button class="btn sm" onclick="browseAuxGtDir()" data-i18n="btnCurGtDir">当前 GalTransl</button>
              <button class="btn sm" onclick="browseAuxDir('..')" data-i18n="btnWorkspaceRoot">根目录</button>
            </div>
          </div>
          <div id="auxBrowserList" class="browser-list"></div>
        </div>
        <div class="field" style="margin-top:8px;">
          <textarea id="aux_file_content" rows="15" spellcheck="false" autocomplete="off"></textarea>
        </div>
        <div class="btn-row">
          <button class="btn ok" onclick="saveAuxFile()" data-i18n="btnSaveAux">保存当前文件</button>
          <button class="btn" onclick="downloadFileById('aux_file_path')" data-i18n="btnDownloadFile">下载该文件</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB GALGAME: DEDICATED GALTRANSL JSON & DICTIONARY WORKBENCH -->
  <section id="tab-galgame" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="galTitle">Galgame / GalTransl JSON 工作台</h2>
        <p class="desc" data-i18n="galDesc">专用于 GalTransl JSON（含 name/names 说话人字段）：直接从单个 JSON 或目录提取 GPT 字典，完整保留原字段并按字典自动替换角色名。引擎与 API 配置共用「AI 引擎设置」页。</p>
        <div class="engine-banner">
          <span id="galEngineSummary">Gemini · gemini-4-helium · thinking=low · auto -> zh-CN</span>
          <button class="btn sm" type="button" onclick="switchTab('tab-batch')" data-i18n="btnGalEngineCfg">切换模型 / API 设置</button>
        </div>
        <div class="form-grid">
          <div class="field full">
            <label data-i18n="lblGtGendicJson">从 JSON 提取字典输入源（单个 .json 文件或目录，自动识别 name/names 角色名）</label>
            <input type="text" id="gal_gendic_json" value="translation/input" data-i18n-ph="phGtGendicJson" placeholder="例如 translation/input 或 translation/input/part_001.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchDict">术语表路径 (项目GPT字典.txt)</label>
            <input type="text" id="gal_dict" value="translation/项目GPT字典.txt"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchState">状态 / 断点记录文件 (--state-file)</label>
            <input type="text" id="gal_state" value="work/gal_batch_state.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchGtIn">输入目录 (--gt-input-dir)</label>
            <input type="text" id="gal_gt_in" value="translation/input"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchGtOut">输出目录 (--gt-output-dir)</label>
            <input type="text" id="gal_gt_out" value="translation/output"/>
          </div>
          <div class="field">
            <label data-i18n="lblGalChunk">每批台词条数 (--chunk-size，Gal 推荐 100~150)</label>
            <input type="number" id="gal_chunk_size" value="120" min="1" max="300"/>
          </div>
          <div class="field">
            <label data-i18n="lblGalCtx">附带前文台词数 (--context-num，Gal 推荐 5~8)</label>
            <input type="number" id="gal_context_num" value="6" min="0" max="100"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchLimit">限制测试文件数 (--limit-files, 0=全书)</label>
            <input type="number" id="gal_limit_files" value="0" min="0"/>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchJobName">指定 Batch 任务 ID（可选，用于查询旧任务）</label>
            <input type="text" id="gal_job_name" placeholder="batches/..."/>
          </div>
        </div>
        <div class="token-opt-box">
          <div class="token-opt-title" data-i18n="tokenSaveTitle">通用省 Token 优化（轻小说与 Galgame 双向同步生效）</div>
          <div class="checks" style="margin-top:0;">
            <label class="check-item"><input type="checkbox" id="gal_skip_punct" checked onchange="syncTokenSavingOpt('skip_punct', this.checked)"/> <span data-i18n="chkSkipPunct">跳过纯标点/省略号行直通（不消耗输入与输出 Token）</span></label>
            <label class="check-item"><input type="checkbox" id="gal_pack_small" checked onchange="syncTokenSavingOpt('pack_small', this.checked)"/> <span data-i18n="chkPackSmall">跨文件合包短文件/尾包（减少请求数与 Thinking 起步费）</span></label>
            <label class="check-item"><input type="checkbox" id="gal_compact_glossary" checked onchange="syncTokenSavingOpt('compact_glossary', this.checked)"/> <span data-i18n="chkCompactGlossary">精准术语表过滤与去冗余（仅按当前正文匹配，剔除无关旧词与占位备注）</span></label>
          </div>
        </div>
        <div class="checks">
          <label class="check-item"><input type="checkbox" id="gal_translate_names" checked onchange="syncTokenSavingOpt('translate_names', this.checked)"/> <span data-i18n="chkTranslateNames">按字典自动翻译 JSON 中的 name/names 角色名</span></label>
          <label class="check-item"><input type="checkbox" id="gal_force"/> <span data-i18n="chkBatchForce">忽略已有 gt_output 文件全部重翻 (--force)</span></label>
        </div>
        <div class="btn-row">
          <button class="btn ok" id="btnGendicFromJsonGal" onclick="runGalgameTask('gendic')" data-i18n="btnBatchGendicJson">从 JSON 提取字典 (Gendic JSON)</button>
          <button class="btn" onclick="runGalgameTask('dry-run')" data-i18n="btnBatchDryRun">预览打包 &amp; 估算费用 (Dry Run)</button>
          <button class="btn" data-provider="gemini" onclick="runGalgameTask('submit')" data-i18n="btnBatchSubmit">仅提交 Batch 任务</button>
          <button class="btn primary" data-provider="gemini" onclick="runGalgameTask('run')" data-i18n="btnBatchRun">提交并等待完成</button>
          <button class="btn ok" data-provider="gemini" onclick="runGalgameTask('status')" data-i18n="btnBatchStatus">查询进度 / 拉取译文</button>
          <button class="btn danger" data-provider="gemini" onclick="stopJob()" data-i18n="btnBatchStopPoll">停止本地轮询 (云端继续)</button>
          <button class="btn primary" data-provider="local" style="display:none;" onclick="runGalgameTask('run')" data-i18n="btnLocalRun">开始本地 LLM 翻译 (支持断点续传)</button>
          <button class="btn danger" data-provider="local" style="display:none;" onclick="stopJob()" data-i18n="btnLocalStop">安全停止并保留断点</button>
        </div>
      </div>

      <div class="card">
        <h2 data-i18n="galEditorTitle">Galgame 字典 &amp; JSON 查看编辑</h2>
        <p class="desc" data-i18n="galEditorDesc">快速加载编辑「项目GPT字典.txt」、检查翻译前后的 GalTransl JSON 或 Batch 状态文件。</p>
        <div class="btn-row" style="margin-top:0; margin-bottom:10px;">
          <button class="btn sm" onclick="loadGalQuick('dict')" data-i18n="btnLoadDict">项目GPT字典.txt</button>
          <button class="btn sm" onclick="loadGalQuick('state')" data-i18n="btnGalLoadState">Batch 状态文件</button>
          <button class="btn sm" onclick="browseGalDir('in')" data-i18n="btnGalBrowseIn">浏览输入 JSON</button>
          <button class="btn sm" onclick="browseGalDir('out')" data-i18n="btnGalBrowseOut">浏览输出 JSON</button>
        </div>
        <div class="field">
          <label data-i18n="lblCurrentFile">当前编辑/查看文件</label>
          <div class="inline-row">
            <input type="text" id="gal_aux_path" value="translation/项目GPT字典.txt" onkeydown="if(event.key==='Enter'){event.preventDefault();loadGalAuxFile();}"/>
            <button class="btn sm primary" onclick="loadGalAuxFile()" data-i18n="btnLoadTxt">加载</button>
          </div>
        </div>
        <div id="galBrowserBox" class="browser-box" style="display:none; margin-top:8px;">
          <div class="browser-toolbar">
            <span class="muted" id="galBrowserPath">.</span>
            <button class="btn sm" onclick="document.getElementById('galBrowserBox').style.display='none'" data-i18n="btnClose">关闭</button>
          </div>
          <div id="galBrowserList" class="browser-list"></div>
        </div>
        <div class="field" style="margin-top:8px;">
          <textarea id="gal_aux_content" rows="16" spellcheck="false" autocomplete="off"></textarea>
        </div>
        <div class="btn-row">
          <button class="btn ok" onclick="saveGalAuxFile()" data-i18n="btnSaveAux">保存当前文件</button>
          <button class="btn" onclick="downloadFileById('gal_aux_path')" data-i18n="btnDownloadFile">下载该文件</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3.5: AI TRANSLATION & REVIEW (GEMINI BATCH / LOCAL LLM) -->
  <section id="tab-batch" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 id="batchCardTitle" data-i18n="batchTitle">Gemini Batch API 异步半价翻译 (Helium / Flash)</h2>
        <p class="desc" id="batchCardDesc" data-i18n="batchDesc">读取 gt_input/*.json 与项目术语表，通过 Google 官方 Batch API 半价异步翻译并写回 gt_output/，无需担心 429 并发限速（通常几分钟至 24 小时内完成）。</p>
        <div class="form-grid">
          <div class="field full">
            <label data-i18n="lblBatchProvider">翻译 / 审校引擎 (--provider)</label>
            <select id="batch_provider" onchange="onProviderChange()">
              <option value="gemini" data-i18n="optProviderGemini">Gemini Batch API（云端 50% 折扣异步）</option>
              <option value="local" data-i18n="optProviderLocal">本地 LLM（OpenAI 兼容 / qwen4-35b-a3b 100k）</option>
            </select>
          </div>
          <div class="field">
            <label data-i18n="lblBatchSourceLang">原文语言 (--source-lang)</label>
            <select id="batch_source_lang">
              <option value="auto" data-i18n="optLangAuto">自动检测 (auto)</option>
              <option value="ja" data-i18n="optLangJa">日语 (日本語)</option>
              <option value="en" data-i18n="optLangEn">英语 (English)</option>
              <option value="zh-CN" data-i18n="optLangZhCN">简体中文 (zh-CN)</option>
              <option value="zh-TW" data-i18n="optLangZhTW">繁體中文 (zh-TW)</option>
              <option value="ko" data-i18n="optLangKo">韩语 (한국어)</option>
              <option value="fr" data-i18n="optLangFr">法语 (Français)</option>
              <option value="es" data-i18n="optLangEs">西班牙语 (Español)</option>
              <option value="de" data-i18n="optLangDe">德语 (Deutsch)</option>
              <option value="ru" data-i18n="optLangRu">俄语 (Русский)</option>
              <option value="vi" data-i18n="optLangVi">越南语 (Tiếng Việt)</option>
              <option value="th" data-i18n="optLangTh">泰语 (ภาษาไทย)</option>
              <option value="id" data-i18n="optLangId">印尼语 (Bahasa Indonesia)</option>
            </select>
          </div>
          <div class="field">
            <label data-i18n="lblBatchTargetLang">目标翻译语言 (--target-lang)</label>
            <select id="batch_target_lang">
              <option value="zh-CN" data-i18n="optLangZhCN">简体中文 (zh-CN)</option>
              <option value="zh-TW" data-i18n="optLangZhTW">繁體中文 (zh-TW)</option>
              <option value="en" data-i18n="optLangEn">英语 (English)</option>
              <option value="ko" data-i18n="optLangKo">韩语 (한국어)</option>
              <option value="ja" data-i18n="optLangJa">日语 (日本語)</option>
              <option value="fr" data-i18n="optLangFr">法语 (Français)</option>
              <option value="es" data-i18n="optLangEs">西班牙语 (Español)</option>
              <option value="de" data-i18n="optLangDe">德语 (Deutsch)</option>
              <option value="ru" data-i18n="optLangRu">俄语 (Русский)</option>
              <option value="vi" data-i18n="optLangVi">越南语 (Tiếng Việt)</option>
              <option value="th" data-i18n="optLangTh">泰语 (ภาษาไทย)</option>
              <option value="id" data-i18n="optLangId">印尼语 (Bahasa Indonesia)</option>
            </select>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchApiKey">Gemini API Key（仅注入进程环境变量，不保存不打印）</label>
            <input type="password" id="batch_api_key" data-i18n-ph="phBatchApiKey" placeholder="留空则读取服务端 GEMINI_API_KEY 环境变量"/>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchModel">翻译 / 审校模型</label>
            <div class="inline-row">
              <select id="batch_model">
                <option value="gemini-4-helium">gemini-4-helium (Batch: $0.75 / $3.75 per 1M)</option>
                <option value="gemini-3.8-flash">gemini-3.8-flash (Batch: $0.375 / $1.875 per 1M)</option>
                <option value="gemini-4-neon">gemini-4-neon (Batch: $1.50 / $7.50 per 1M)</option>
                <option value="gemini-4-carbon">gemini-4-carbon (Batch: $2.00 / $10.00 per 1M)</option>
              </select>
              <button class="btn sm" type="button" id="btnFetchGeminiModels" onclick="fetchGeminiModels()" data-i18n="btnFetchGeminiModels">拉取模型</button>
            </div>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchThinking">思考档位 (thinkingLevel)</label>
            <select id="batch_thinking">
              <option value="low" data-i18n="optThinkingLow">low（推荐，省钱且防输出爆量）</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
              <option value="off" data-i18n="optThinkingOff">off（仅适用 Gemini 3 及以下）</option>
            </select>
          </div>

          <div class="field full" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalApiBase">本地 OpenAI 兼容接口地址 (--local-api-base)</label>
            <div class="inline-row">
              <input type="text" id="local_api_base" value="http://127.0.0.1:8080/v1"/>
              <button class="btn sm" type="button" onclick="syncLocalFromOcr()" data-i18n="btnSyncOcrAddr">同步 OCR 地址</button>
            </div>
          </div>
          <div class="field full" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalModel">本地模型名 (--model)</label>
            <div class="inline-row">
              <input type="text" id="local_model" value="qwen4-35b-a3b" list="local_model_list"/>
              <datalist id="local_model_list">
                <option value="qwen4-35b-a3b"></option>
                <option value="qwen3.8-27b"></option>
              </datalist>
              <button class="btn sm" type="button" onclick="fetchLocalModels()" data-i18n="btnFetchLocalModels">拉取模型</button>
            </div>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalApiKey">本地 API Key（可选，留空读取 LOCAL_LLM_API_KEY）</label>
            <input type="text" id="local_api_key" value="sk-local"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalCtxLen">上下文长度 (--local-context-length)</label>
            <input type="number" id="local_context_length" value="100000" min="4096" step="4096"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalMaxTok">单次最大输出 Tokens (--local-max-tokens)</label>
            <input type="number" id="local_max_tokens" value="16384" min="512" step="1024"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalThinking">本地思考力度 (reasoning_effort)</label>
            <select id="local_thinking">
              <option value="off" data-i18n="optLocalThinkOff">off（关闭思考，推荐初翻，最快最稳）</option>
              <option value="low" data-i18n="optLocalThinkLow">low（轻度思考，推荐审校 / 难句）</option>
              <option value="medium" data-i18n="optLocalThinkMedium">medium（中等思考，推荐 Glimmer 等多语言推理）</option>
              <option value="high" data-i18n="optLocalThinkHigh">high（深度思考）</option>
              <option value="xhigh" data-i18n="optLocalThinkXhigh">xhigh（极深思考）</option>
              <option value="server" data-i18n="optLocalThinkServer">server（沿用服务端默认）</option>
            </select>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalTemp">Temperature (--local-temperature)</label>
            <input type="number" id="local_temperature" value="0.3" step="0.05" min="0" max="2"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalPresPen">Presence Penalty (--local-presence-penalty)</label>
            <input type="number" id="local_presence_penalty" value="0.15" step="0.05" min="-2" max="2"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalWorkers">并发数 (--local-workers, vLLM 推荐 4 / llama.cpp 推荐 1)</label>
            <input type="number" id="local_workers" value="4" min="1" max="16"/>
          </div>
          <div class="field" data-provider="local" style="display:none;">
            <label data-i18n="lblLocalTimeout">单次请求超时秒数 (--local-timeout)</label>
            <input type="number" id="local_timeout" value="600" min="30" step="30"/>
          </div>

          <div class="field">
            <label data-i18n="lblBatchDict">术语表路径 (项目GPT字典.txt)</label>
            <input type="text" id="batch_dict" value="translation/项目GPT字典.txt"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchGtIn">输入目录 (--gt-input-dir)</label>
            <input type="text" id="batch_gt_in" value="translation/input"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchGtOut">输出目录 (--gt-output-dir)</label>
            <input type="text" id="batch_gt_out" value="translation/output"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchState">状态 / 断点记录文件 (--state-file)</label>
            <input type="text" id="batch_state" value="work/batch_state.json"/>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchJobName">指定 Batch 任务 ID（可选，用于查询旧任务）</label>
            <input type="text" id="batch_job_name" placeholder="batches/..."/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchChunk">单次请求段落数 (--chunk-size)</label>
            <input type="number" id="batch_chunk_size" value="20" min="1" max="300"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchCtx">附带前文参考段数 (--context-num)</label>
            <input type="number" id="batch_context_num" value="5" min="0" max="300"/>
          </div>
          <div class="field">
            <label data-i18n="lblBatchLimit">限制测试文件数 (--limit-files, 0=全书)</label>
            <input type="number" id="batch_limit_files" value="0" min="0"/>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblBatchPoll">轮询间隔秒数 (--poll-interval)</label>
            <input type="number" id="batch_poll_interval" value="20" min="5"/>
          </div>
        </div>
        <div class="token-opt-box">
          <div class="token-opt-title" data-i18n="tokenSaveTitle">通用省 Token 优化（轻小说与 Galgame 双向同步生效）</div>
          <div class="checks" style="margin-top:0;">
            <label class="check-item"><input type="checkbox" id="batch_skip_punct" checked onchange="syncTokenSavingOpt('skip_punct', this.checked)"/> <span data-i18n="chkSkipPunct">跳过纯标点/省略号行直通（不消耗输入与输出 Token）</span></label>
            <label class="check-item"><input type="checkbox" id="batch_pack_small" checked onchange="syncTokenSavingOpt('pack_small', this.checked)"/> <span data-i18n="chkPackSmall">跨文件合包短文件/尾包（减少请求数与 Thinking 起步费）</span></label>
            <label class="check-item"><input type="checkbox" id="batch_compact_glossary" checked onchange="syncTokenSavingOpt('compact_glossary', this.checked)"/> <span data-i18n="chkCompactGlossary">精准术语表过滤与去冗余（仅按当前正文匹配，剔除无关旧词与占位备注）</span></label>
          </div>
        </div>
        <div class="checks">
          <label class="check-item"><input type="checkbox" id="batch_force"/> <span data-i18n="chkBatchForce">忽略已有 gt_output 文件全部重翻 (--force)</span></label>
          <label class="check-item"><input type="checkbox" id="batch_translate_names" checked onchange="syncTokenSavingOpt('translate_names', this.checked)"/> <span data-i18n="chkTranslateNames">按字典自动翻译 JSON 中的 name/names 角色名</span></label>
          <label class="check-item" data-provider="gemini"><input type="checkbox" id="batch_remember_key"/> <span data-i18n="chkRememberKey">记住 Gemini API Key（仅存本机浏览器）</span></label>
        </div>
        <div class="btn-row">
          <button class="btn" onclick="runGeminiBatch('gendic')" data-i18n="btnBatchGendic">一键提取全书 GPT 字典 (Gendic)</button>
          <button class="btn" onclick="runGeminiBatch('dry-run')" data-i18n="btnBatchDryRun">预览打包 &amp; 估算费用 (Dry Run)</button>
          <button class="btn" data-provider="gemini" onclick="runGeminiBatch('submit')" data-i18n="btnBatchSubmit">仅提交 Batch 任务</button>
          <button class="btn primary" data-provider="gemini" onclick="runGeminiBatch('run')" data-i18n="btnBatchRun">提交并等待完成</button>
          <button class="btn ok" data-provider="gemini" onclick="runGeminiBatch('status')" data-i18n="btnBatchStatus">查询进度 / 拉取译文</button>
          <button class="btn danger" data-provider="gemini" onclick="stopJob()" data-i18n="btnBatchStopPoll">停止本地轮询 (云端继续)</button>
          <button class="btn primary" data-provider="local" style="display:none;" onclick="runGeminiBatch('run')" data-i18n="btnLocalRun">开始本地 LLM 翻译 (支持断点续传)</button>
          <button class="btn danger" data-provider="local" style="display:none;" onclick="stopJob()" data-i18n="btnLocalStop">安全停止并保留断点</button>
        </div>
      </div>

      <div class="card">
        <h2 id="revCardTitle" data-i18n="revTitle">AI Reviewer：翻译后 TXT 异步审校 (Batch API)</h2>
        <p class="desc" id="revCardDesc" data-i18n="revDesc">将翻译完的中文 TXT 发送给 Batch API 过一遍（自动匹配同目录 *_bilingual.txt 中的日文原文与项目字典），仅输出需修改的段落并生成对比审校日志（共用左侧 Key 与模型设置）。</p>
        <div class="form-grid">
          <div class="field full">
            <label data-i18n="lblRevInputTxt">待审校的中文 TXT (--review-txt)</label>
            <div class="inline-row">
              <select id="rev_txt_pick" onchange="syncRevTxtPick()"></select>
              <input type="text" id="rev_input_txt" value="work/book_zh.txt"/>
            </div>
          </div>
          <div class="field full">
            <label data-i18n="lblRevOutputTxt">审校后输出 TXT（auto = &lt;原名&gt;_reviewed.txt，填原路径则覆盖）</label>
            <input type="text" id="rev_output_txt" value="auto"/>
          </div>
          <div class="field">
            <label data-i18n="lblRevReport">审校修改对比日志 (--review-report)</label>
            <input type="text" id="rev_report_log" value="work/review_audit.log"/>
          </div>
          <div class="field">
            <label data-i18n="lblRevState">审校状态文件 (--state-file)</label>
            <input type="text" id="rev_state" value="work/review_batch_state.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblRevChunk">审校每批段落数 (--chunk-size)</label>
            <input type="number" id="rev_chunk_size" value="40" min="5" max="300"/>
          </div>
          <div class="field" data-provider="gemini">
            <label data-i18n="lblRevJobName">审校 Batch ID（可选，查询旧任务）</label>
            <input type="text" id="rev_job_name" placeholder="batches/..."/>
          </div>
        </div>
        <div class="btn-row" style="margin-top:14px;">
          <button class="btn" onclick="runGeminiReview('review-dry-run')" data-i18n="btnRevDryRun">预览审校 &amp; 估算费用 (Dry Run)</button>
          <button class="btn" data-provider="gemini" onclick="runGeminiReview('review-submit')" data-i18n="btnRevSubmit">仅提交审校任务</button>
          <button class="btn primary" data-provider="gemini" onclick="runGeminiReview('review-run')" data-i18n="btnRevRun">提交并等待审校完成</button>
          <button class="btn ok" data-provider="gemini" onclick="runGeminiReview('review-status')" data-i18n="btnRevStatus">查询进度 / 生成审校 TXT</button>
          <button class="btn primary" data-provider="local" style="display:none;" onclick="runGeminiReview('review-run')" data-i18n="btnLocalRevRun">开始本地 LLM 审校</button>
          <button class="btn danger" data-provider="local" style="display:none;" onclick="stopJob()" data-i18n="btnLocalStop">安全停止并保留断点</button>
        </div>
        <div class="btn-row">
          <button class="btn" onclick="openReviewReport()" data-i18n="btnOpenRevReport">查看审校对比日志</button>
          <button class="btn" onclick="openReviewedTxtInEditor()" data-i18n="btnOpenRevTxt">在第五步打开审校后 TXT</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: RECONSTRUCT FROM GALTRANSL -->
  <section id="tab-reconstruct" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="recTitle">阶段三：从 GalTransl 译文 JSON 还原 TXT / EPUB</h2>
        <p class="desc" data-i18n="recDesc">读取 GalTransl 翻译完成的 gt_output JSON，按 manifest 顺序还原插画位置与段落缩进，并校验是否存在漏翻假名。</p>
        <div class="form-grid">
          <div class="field">
            <label data-i18n="lblGtOutDir">译文 JSON 目录 (--gt-output-dir)</label>
            <input type="text" id="rec_gt_out" value="translation/output"/>
          </div>
          <div class="field">
            <label data-i18n="lblGtInDirOpt">原文对比目录 (--gt-input-dir, 双语用)</label>
            <input type="text" id="rec_gt_in" value="translation/input"/>
          </div>
          <div class="field">
            <label data-i18n="lblManifest">Manifest 路径</label>
            <input type="text" id="rec_manifest" value="work/manifest.json"/>
          </div>
          <div class="field">
            <label data-i18n="lblBookTitle">书名 (--title, 决定默认文件名)</label>
            <input type="text" id="rec_title" value="" data-i18n-ph="phBookTitle" placeholder="书名"/>
          </div>
          <div class="field">
            <label data-i18n="lblAuthor">作者 (--author)</label>
            <input type="text" id="rec_author" value="Unknown"/>
          </div>
          <div class="field">
            <label data-i18n="lblQuoteStyle">引号风格 (--quote-style)</label>
            <select id="rec_quote_style">
              <option value="keep" data-i18n="optQuoteKeep">保留 「」『』</option>
              <option value="cn" data-i18n="optQuoteCn">转为中文 “”‘’</option>
            </select>
          </div>
          <div class="field">
            <label data-i18n="lblTxtOut">中文 TXT 输出 (auto = work/&lt;书名&gt;.txt)</label>
            <input type="text" id="rec_output" value="auto"/>
          </div>
          <div class="field">
            <label data-i18n="lblBiOut">双语 TXT 输出 (留空不生成)</label>
            <input type="text" id="rec_bilingual" value="auto"/>
          </div>
          <div class="field">
            <label data-i18n="lblEpubOut">EPUB 3 输出 (auto = work/&lt;书名&gt;.epub)</label>
            <input type="text" id="rec_epub" value="auto"/>
          </div>
          <div class="field">
            <label data-i18n="lblImgDirCov">插画与封面截图目录 (--images-dir)</label>
            <div class="inline-row">
              <select id="rec_img_pick" onchange="syncPick('rec_img_pick','rec_images_dir')"></select>
              <input type="text" id="rec_images_dir" value="../output"/>
            </div>
          </div>
          <div class="field">
            <label data-i18n="lblCoverOpt">指定封面图片路径 (留空则自动用目录第 1 张)</label>
            <input type="text" id="rec_cover" placeholder="001.png"/>
          </div>
          <div class="field">
            <label data-i18n="lblImgCompress">EPUB 图片压缩 (--image-compress)</label>
            <select id="rec_img_compress">
              <option value="jpeg" selected data-i18n="optImgCompressJpeg">转 JPEG 高效压缩（推荐，体积降 ~90%）</option>
              <option value="png" data-i18n="optImgCompressPng">PNG 无损/缩放优化（保持 PNG）</option>
              <option value="off" data-i18n="optImgCompressOff">不压缩（嵌入原图）</option>
            </select>
          </div>
        </div>
        <div class="checks">
          <label class="check-item"><input type="checkbox" id="rec_no_indent"/> <span data-i18n="chkNoIndent">取消段首双全角缩进</span></label>
          <label class="check-item"><input type="checkbox" id="rec_no_blank"/> <span data-i18n="chkNoBlank">取消段落间空行</span></label>
        </div>
        <div class="btn-row">
          <button class="btn primary" onclick="runFromGaltransl()" data-i18n="btnRunReconstruct">还原 TXT &amp; 生成 EPUB</button>
        </div>
      </div>

      <div class="card">
        <h2 data-i18n="downloadsTitle">已生成的成品下载 (TXT / EPUB)</h2>
        <p class="desc" data-i18n="downloadsDesc">点击刷新后可直接下载 work/ 下的中文 TXT 或符合 Google Play Books 标准的 EPUB 3。</p>
        <div id="assetsBox" class="file-list"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: PROOFREAD & TXT -> EPUB -->
  <section id="tab-epub" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="epubEditorTitle">中文 TXT 校对编辑器</h2>
        <p class="desc" data-i18n="epubEditorDesc">选择中文 TXT 直接修改错字或手动插入 `## 章节名` 标记，保存后即可 1 秒重打 EPUB 3。</p>
        <div class="field">
          <label data-i18n="lblTargetTxt">目标中文 TXT 文件</label>
          <div class="inline-row">
            <select id="ep_txt_pick" onchange="syncTxtPick()"></select>
            <input type="text" id="ep_input_txt" value="work/book_zh.txt"/>
            <button class="btn sm" onclick="loadEpubTxt()" data-i18n="btnLoadTxt">加载</button>
          </div>
        </div>
        <div class="inline-row" style="margin-top:10px;">
          <input type="text" id="ep_search_kw" data-i18n-ph="phSearchTxt" placeholder="搜索正文关键词..."/>
          <button class="btn sm" onclick="findInEditor()" data-i18n="btnFindNext">查找下一处</button>
          <input type="number" id="ep_jump_line" style="width:95px;" placeholder="Line #" min="1"/>
          <button class="btn sm" onclick="jumpToLine()" data-i18n="btnJumpLine">跳行</button>
        </div>
        <div class="btn-row" style="margin-top:8px; justify-content:space-between;">
          <div class="btn-row" style="margin-top:0;">
            <button class="btn sm" onclick="shiftEditorWindow(-1)" data-i18n="btnPrevWin">⬅ 上一页</button>
            <span class="muted" id="epWinInfo">0 / 0</span>
            <button class="btn sm" onclick="shiftEditorWindow(1)" data-i18n="btnNextWin">下一页 ➡</button>
          </div>
          <select id="ep_win_size" onchange="changeEditorWinSize()" style="width:auto; padding:4px 8px; font-size:12px;">
            <option value="500" selected data-i18n="optWin500">500 行/页 (流畅)</option>
            <option value="1500" data-i18n="optWin1500">1500 行/页</option>
            <option value="0" data-i18n="optWinAll">全文加载</option>
          </select>
        </div>
        <div class="field" style="margin-top:6px;">
          <textarea id="ep_editor" rows="20" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off"></textarea>
        </div>
        <div class="btn-row">
          <button class="btn ok" onclick="saveEpubTxt()" data-i18n="btnSaveTxt">保存 TXT (Ctrl+S)</button>
          <button class="btn" onclick="insertHeadingAtCursor()" data-i18n="btnInsertHeading">在光标行前插入 ## 标题</button>
          <button class="btn" onclick="sendEditorTxtToReviewer()" data-i18n="btnSendToReview">送去 AI Batch 审校</button>
          <span class="muted" id="editorStatus"></span>
        </div>
      </div>

      <div>
        <div class="card">
          <h2 data-i18n="tocTitle">目录匹配 &amp; EPUB 3 打包设置</h2>
          <p class="desc" data-i18n="tocDesc">自动读取开头的“目录”匹配正文各章（或按 `## 标题` 切分），支持导出带标记文本微调后再出最终 EPUB。</p>
          <div class="form-grid">
            <div class="field">
              <label data-i18n="lblBookTitle">书名 (--title)</label>
              <input type="text" id="ep_title" value="" data-i18n-ph="phBookTitle" placeholder="书名"/>
            </div>
            <div class="field">
              <label data-i18n="lblAuthor">作者 (--author)</label>
              <input type="text" id="ep_author" value="Unknown"/>
            </div>
            <div class="field">
              <label data-i18n="lblEpubOutPath">输出 EPUB 路径 (留空=&lt;书名&gt;.epub)</label>
              <input type="text" id="ep_output" placeholder="work/"/>
            </div>
            <div class="field">
              <label data-i18n="lblImgDirCov">插画与封面目录 (--images-dir)</label>
              <div class="inline-row">
                <select id="ep_img_pick" onchange="syncPick('ep_img_pick','ep_images_dir')"></select>
                <input type="text" id="ep_images_dir" value="../output"/>
              </div>
            </div>
            <div class="field">
              <label data-i18n="lblCoverOpt">指定封面图片 (留空用第 1 张)</label>
              <input type="text" id="ep_cover" placeholder="001.png"/>
            </div>
            <div class="field">
              <label data-i18n="lblChapterRegex">自定义章节正则（可选）</label>
              <input type="text" id="ep_chapter_regex"/>
            </div>
            <div class="field full">
              <label data-i18n="lblAnnotatePath">导出带 ## 章节标记的 TXT 路径 (--annotate)</label>
              <input type="text" id="ep_annotate" value="work/book_annotated.txt"/>
            </div>
            <div class="field full">
              <label data-i18n="lblImgCompress">EPUB 图片压缩 (--image-compress)</label>
              <select id="ep_img_compress" onchange="onEpImgCompressChange()">
                <option value="jpeg" selected data-i18n="optImgCompressJpeg">转 JPEG 高效压缩（推荐，体积降 ~90%）</option>
                <option value="png" data-i18n="optImgCompressPng">PNG 无损/缩放优化（保持 PNG）</option>
                <option value="off" data-i18n="optImgCompressOff">不压缩（嵌入原图）</option>
              </select>
            </div>
            <div class="field">
              <label data-i18n="lblImgQuality">JPEG 压缩质量 (--image-quality, 40-98)</label>
              <input type="number" id="ep_img_quality" value="85" min="40" max="98"/>
            </div>
            <div class="field">
              <label data-i18n="lblImgMaxDim">图片最大边长 px (--image-max-dim, 0=原尺寸)</label>
              <input type="number" id="ep_img_max_dim" value="1600" min="0" max="8000" step="100"/>
            </div>
          </div>
          <div class="checks">
            <label class="check-item"><input type="checkbox" id="ep_short_headings"/> <span data-i18n="chkShortHeadings">识别独立短标题 (--detect-short-headings)</span></label>
            <label class="check-item"><input type="checkbox" id="ep_drop_toc"/> <span data-i18n="chkDropToc">移除正文开头纯文本目录 (--drop-printed-toc)</span></label>
            <label class="check-item"><input type="checkbox" id="ep_no_auto_toc"/> <span data-i18n="chkNoAutoToc">仅按 # / ## 切分 (--no-auto-toc)</span></label>
          </div>
          <div class="btn-row">
            <button class="btn" onclick="inspectToc()" data-i18n="btnInspectToc">检测章节与目录映射</button>
            <button class="btn" onclick="generateAnnotatedTxt()" data-i18n="btnAnnotateTxt">生成带 ## 标记 TXT</button>
            <button class="btn primary" onclick="buildEpubFromTxt()" data-i18n="btnBuildEpub">一键生成 EPUB 3</button>
          </div>
        </div>

        <div class="card">
          <h2 data-i18n="tocPreviewTitle">章节检测结果 &amp; 未匹配目录项</h2>
          <p class="desc" id="tocSummary" data-i18n="tocSummaryEmpty">点击上方「检测章节与目录映射」查看当前章节切分效果；点击表格任意一行可在左侧跳到对应行号。</p>
          <div id="unmatchedWrap" style="display:none; margin-bottom:10px;">
            <div class="muted" data-i18n="lblUnmatchedHint">未在正文匹配到的印刷目录（点击可在左侧编辑器搜索，或复制为 ## 标题）：</div>
            <div id="unmatchedChips" class="chips"></div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th data-i18n="thLine">行号</th>
                  <th data-i18n="thTitle">章节标题</th>
                  <th data-i18n="thSource">来源</th>
                  <th data-i18n="thBlocks">段落数</th>
                </tr>
              </thead>
              <tbody id="tocTableBody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 6: IMAGE WORKBENCH & CROPPER -->
  <section id="tab-images" class="tab-panel">
    <div class="card wb-config-bar">
      <details class="wb-config-details" open>
        <summary>
          <div>
            <h2 style="margin-bottom:2px;" data-i18n="wbTitle">图像工作台 &amp; 交互式剪裁</h2>
            <p class="desc" style="margin-bottom:0;" data-i18n="wbDesc">集中查看原截图与已裁剪插画，支持在画布上框选重裁、旋转、智能去白边并保存到 work/illustrations/，同时管理译文 TXT 中的【插画：...】位置。</p>
          </div>
          <div class="btn-row" style="margin-top:0;" onclick="event.stopPropagation();">
            <span class="src-tag" id="wbBackendModeBadge">Canvas</span>
            <button class="btn primary sm" type="button" onclick="refreshImageWorkbench()" data-i18n="btnWbRefresh">刷新图像工作台</button>
          </div>
        </summary>
        <div class="form-grid" style="margin-top:12px;">
          <div class="field">
            <label data-i18n="lblWbImagesDir">原截图目录 (images_dir)</label>
            <div class="inline-row">
              <select id="wb_img_pick" onchange="syncPick('wb_img_pick','wb_images_dir'); refreshImageWorkbench()"></select>
              <input type="text" id="wb_images_dir" value="../output" onkeydown="if(event.key==='Enter'){event.preventDefault();refreshImageWorkbench();}"/>
            </div>
          </div>
          <div class="field">
            <label data-i18n="lblWbWorkDir">工作目录 (work_dir)</label>
            <input type="text" id="wb_work_dir" value="work" onkeydown="if(event.key==='Enter'){event.preventDefault();refreshImageWorkbench();}"/>
          </div>
          <div class="field full">
            <label data-i18n="lblWbTxtPath">目标译文 TXT (管理【插画：...】标记)</label>
            <div class="inline-row">
              <select id="wb_txt_pick" onchange="syncWbTxtPick()"></select>
              <input type="text" id="wb_txt_path" data-i18n-ph="phWbTxtPath" placeholder="work/book_zh.txt" onkeydown="if(event.key==='Enter'){event.preventDefault();refreshImageWorkbench();}"/>
            </div>
          </div>
        </div>
      </details>
    </div>

    <div class="wb-layout">
      <div>
        <div class="card">
          <div class="wb-filter-bar">
            <div class="wb-filter-pills">
              <button class="btn sm primary" type="button" id="wbFilterAll" onclick="setWbFilter('all')"><span data-i18n="btnWbFilterAll">全部截图</span> <span class="wb-pill-cnt" id="wbCntAll">0</span></button>
              <button class="btn sm" type="button" id="wbFilterManifest" onclick="setWbFilter('manifest')"><span data-i18n="btnWbFilterManifest">插画页</span> <span class="wb-pill-cnt" id="wbCntManifest">0</span></button>
              <button class="btn sm" type="button" id="wbFilterCrop" onclick="setWbFilter('cropped')"><span data-i18n="btnWbFilterCropped">裁剪结果</span> <span class="wb-pill-cnt" id="wbCntCrop">0</span></button>
              <button class="btn sm" type="button" id="wbFilterUsed" onclick="setWbFilter('used')"><span data-i18n="btnWbFilterUsed">TXT 已引用</span> <span class="wb-pill-cnt" id="wbCntUsed">0</span></button>
            </div>
          </div>
          <div class="wb-gallery-controls">
            <input type="search" id="wb_search" data-i18n-ph="phWbSearch" placeholder="按文件名筛选..." oninput="renderWbGallery()" style="flex:1; min-width:130px;"/>
            <div class="wb-density-group" role="group" aria-label="Thumbnail Size">
              <button type="button" class="wb-density-btn" id="wbDensSm" onclick="setWbDensity('sm')">S</button>
              <button type="button" class="wb-density-btn active" id="wbDensMd" onclick="setWbDensity('md')">M</button>
              <button type="button" class="wb-density-btn" id="wbDensLg" onclick="setWbDensity('lg')">L</button>
            </div>
            <div class="wb-tool-group">
              <button class="btn xs" type="button" onclick="stepWbGallery(-1)" title="Previous (Left Arrow)">◀</button>
              <span class="muted" id="wbNavIndex" style="font-variant-numeric:tabular-nums;">0 / 0</span>
              <button class="btn xs" type="button" onclick="stepWbGallery(1)" title="Next (Right Arrow)">▶</button>
            </div>
          </div>
          <div class="muted" id="wbGalleryStats" style="margin-bottom:6px; font-variant-numeric:tabular-nums;">--</div>
          <div id="wbThumbGrid" class="img-grid size-md"></div>
        </div>

        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px;">
            <h2 style="margin:0;" data-i18n="wbPlacementsTitle">TXT 中的插画标记 (【插画：...】)</h2>
            <span class="src-tag" id="wbPlacementsCount">0</span>
          </div>
          <div id="wbPlacementsList" class="placement-list"></div>
        </div>
      </div>

      <div>
        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px;">
            <h2 style="margin:0;" data-i18n="wbCropTitle">交互式图像剪裁 (Canvas Cropper)</h2>
            <span class="muted" id="wbCropMeta" style="font-variant-numeric:tabular-nums;">--</span>
          </div>

          <div class="wb-stage-toolbar">
            <div class="wb-tool-group">
              <button class="btn xs" type="button" onclick="adjustWbZoom(-1)" title="Zoom Out">−</button>
              <span class="src-tag" id="wbZoomLabel" style="min-width:46px; justify-content:center;">Fit</span>
              <button class="btn xs" type="button" onclick="adjustWbZoom(1)" title="Zoom In">+</button>
              <button class="btn xs" type="button" onclick="setWbZoom('fit')" data-i18n="btnWbZoomFit">适应</button>
            </div>
            <div class="wb-tool-group">
              <button class="btn xs" type="button" onclick="rotateWbImage(-90)" title="Rotate -90°">↶ 90°</button>
              <button class="btn xs" type="button" onclick="rotateWbImage(90)" title="Rotate +90° (R)">↷ 90°</button>
              <span class="src-tag" id="wbRotBadge">0°</span>
            </div>
            <div class="wb-tool-group">
              <button class="btn xs" type="button" id="btnWbUndo" onclick="undoWbCrop()" disabled data-i18n="btnWbUndo">撤销</button>
              <button class="btn xs" type="button" id="btnWbRedo" onclick="redoWbCrop()" disabled data-i18n="btnWbRedo">重做</button>
              <button class="btn xs" type="button" id="btnWbOpenSource" style="display:none;" onclick="openWbSourcePage()" data-i18n="btnWbOpenSource">回原图重裁</button>
              <button class="btn xs" type="button" onclick="openWbLightbox()" data-i18n="btnWbLightbox">大图查看</button>
            </div>
          </div>

          <div class="crop-stage" id="wbCropStage">
            <canvas id="wbCropCanvas" class="crop-canvas"></canvas>
          </div>

          <div class="btn-row" style="margin-top:8px; justify-content:space-between;">
            <div class="wb-tool-group">
              <button class="btn sm" type="button" onclick="applyCropPreset('full')" data-i18n="btnPresetFull">全图</button>
              <button class="btn sm" type="button" onclick="applyCropPreset('left')" data-i18n="btnPresetLeft">左半页</button>
              <button class="btn sm" type="button" onclick="applyCropPreset('right')" data-i18n="btnPresetRight">右半页</button>
              <button class="btn sm" type="button" onclick="applyCropPreset('trim')" data-i18n="btnPresetTrim">居中去白边</button>
              <button class="btn sm primary" type="button" id="btnPresetAutoTrim" onclick="autoTrimCropBox()" data-i18n="btnPresetAutoTrim">智能去白/黑边</button>
              <button class="btn sm" type="button" id="btnPresetManifestBbox" style="display:none;" onclick="applyManifestBbox()" data-i18n="btnPresetManifestBbox">载入清单选区</button>
              <button class="btn sm" type="button" onclick="applyCropPreset('reset')" data-i18n="btnPresetReset">重置选区</button>
            </div>
            <div class="wb-tool-group">
              <label for="wb_aspect_ratio" class="muted" data-i18n="lblWbAspect">比例</label>
              <select id="wb_aspect_ratio" onchange="onWbAspectChange()" style="width:auto; padding:4px 8px; font-size:12px;">
                <option value="free" data-i18n="optAspectFree">自由</option>
                <option value="2:3">2:3</option>
                <option value="3:4">3:4</option>
                <option value="1:1">1:1</option>
                <option value="16:9">16:9</option>
              </select>
            </div>
          </div>

          <div class="wb-coords-bar">
            <div class="wb-coord-field">
              <label for="wb_coord_x1">X1 (‰)</label>
              <input type="number" id="wb_coord_x1" min="0" max="990" value="0" onchange="onWbCoordInput()"/>
            </div>
            <div class="wb-coord-field">
              <label for="wb_coord_y1">Y1 (‰)</label>
              <input type="number" id="wb_coord_y1" min="0" max="990" value="0" onchange="onWbCoordInput()"/>
            </div>
            <div class="wb-coord-field">
              <label for="wb_coord_x2">X2 (‰)</label>
              <input type="number" id="wb_coord_x2" min="10" max="1000" value="1000" onchange="onWbCoordInput()"/>
            </div>
            <div class="wb-coord-field">
              <label for="wb_coord_y2">Y2 (‰)</label>
              <input type="number" id="wb_coord_y2" min="10" max="1000" value="1000" onchange="onWbCoordInput()"/>
            </div>
            <button class="btn sm" type="button" onclick="setWbAsCover()" data-i18n="btnWbSetCover">设为书籍封面</button>
          </div>

          <div class="wb-save-grid">
            <div class="wb-preview-box">
              <canvas id="wbPreviewCanvas" width="112" height="112"></canvas>
              <span class="wb-preview-label" id="wbPreviewDims">--</span>
            </div>
            <div class="field" style="gap:8px;">
              <label for="wb_crop_out_name" data-i18n="lblWbCropOutName">保存裁剪文件名 (存入 work/illustrations/)</label>
              <input type="text" id="wb_crop_out_name" placeholder="002_illust1.png"/>
              <div class="btn-row" style="margin-top:0;">
                <button class="btn ok" type="button" onclick="saveCroppedImage()" data-i18n="btnSaveCrop">保存裁剪图</button>
                <button class="btn primary" type="button" onclick="saveAndInsertCroppedImage()" data-i18n="btnSaveAndInsertCrop">保存并插入 TXT</button>
              </div>
            </div>
          </div>

          <div class="wb-shortcuts-hint">
            <span data-i18n="wbShortcutsLabel">快捷键：</span>
            <span><span class="kbd">←</span>/<span class="kbd">→</span> <span data-i18n="wbKeyNav">切图</span></span>
            <span><span class="kbd">A</span> <span data-i18n="wbKeyTrim">自动去边</span></span>
            <span><span class="kbd">R</span> <span data-i18n="wbKeyRot">旋转</span></span>
            <span><span class="kbd">Ctrl+S</span> <span data-i18n="wbKeySave">保存</span></span>
            <span><span class="kbd">Ctrl+Z</span> <span data-i18n="wbKeyUndo">撤销</span></span>
            <span><span class="kbd">Esc</span> <span data-i18n="wbKeyReset">重置</span></span>
          </div>
        </div>

        <div class="card">
          <h2 data-i18n="wbInsertTitle">将图片插入译文 TXT</h2>
          <div class="form-grid">
            <div class="field">
              <label data-i18n="lblWbInsertPage">目标插画文件名</label>
              <input type="text" id="wb_insert_page" placeholder="002.png / 014_illust1.png"/>
            </div>
            <div class="field">
              <label data-i18n="lblWbInsertPos">插入位置</label>
              <select id="wb_insert_pos" onchange="onWbInsertPosChange()">
                <option value="top" data-i18n="optWbPosTop">文章开头（卷首彩插）</option>
                <option value="after_line" data-i18n="optWbPosLine">指定行号之后</option>
                <option value="after_query" data-i18n="optWbPosQuery">搜索正文并在其后插入</option>
              </select>
            </div>
            <div class="field full" id="wbInsertLineRow" style="display:none;">
              <label data-i18n="lblWbInsertLine">目标行号（在该行后插入，1 起）</label>
              <input type="number" id="wb_insert_line" value="1" min="0"/>
            </div>
            <div class="field full" id="wbInsertQueryRow" style="display:none;">
              <label data-i18n="lblWbInsertQuery">搜索正文关键词（可预览匹配行并点击定位插入）</label>
              <div class="inline-row">
                <input type="text" id="wb_insert_query" data-i18n-ph="phWbInsertQuery" placeholder="输入一段正文关键词..." onkeydown="if(event.key==='Enter'){event.preventDefault();searchWbTxtMatches();}"/>
                <button class="btn sm" type="button" onclick="searchWbTxtMatches()" data-i18n="btnWbSearchTxt">预览匹配行</button>
              </div>
              <div id="wbTxtSearchResults" class="wb-search-results" style="display:none;"></div>
            </div>
          </div>
          <div class="btn-row">
            <button class="btn primary" type="button" onclick="insertIllustrationIntoTxt()" data-i18n="btnInsertIllustTxt">插入【插画：...】到 TXT</button>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- PERSISTENT CONSOLE -->
  <div class="card console-card" id="consoleCard">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap;">
      <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; min-width:0;">
        <strong data-i18n="consoleTitle">实时运行日志</strong>
        <span class="muted" id="consoleCmd" style="font-family:monospace; font-size:11.5px;"></span>
        <span class="console-preview" id="consolePreview"></span>
      </div>
      <div class="btn-row" style="margin-top:0;">
        <button class="btn sm" type="button" onclick="copyConsoleLogs()" data-i18n="btnCopyLog">复制日志</button>
        <button class="btn sm" type="button" id="btnConsoleTall" onclick="toggleConsoleTall()" data-i18n="btnConsoleExpand">放大高度</button>
        <button class="btn sm" type="button" id="btnConsoleToggle" onclick="toggleConsoleCollapse()" data-i18n="btnConsoleCollapse">折叠</button>
        <button class="btn sm danger" type="button" onclick="stopJob()" data-i18n="btnStopShort">停止任务</button>
        <button class="btn sm" type="button" onclick="clearConsole()" data-i18n="btnClearLog">清空视图</button>
      </div>
    </div>
    <div id="consoleBox" class="console-box"></div>
  </div>
</div>

<dialog id="wbLightboxDialog" class="wb-lightbox" onclick="if(event.target===this)this.close()">
  <div class="wb-lightbox-head">
    <strong id="wbLightboxTitle">--</strong>
    <div class="btn-row" style="margin-top:0;">
      <span class="muted" id="wbLightboxMeta"></span>
      <button class="btn sm" type="button" onclick="document.getElementById('wbLightboxDialog').close()" data-i18n="btnClose">关闭</button>
    </div>
  </div>
  <div class="wb-lightbox-body">
    <img id="wbLightboxImg" src="" alt=""/>
  </div>
</dialog>

<div id="toast" class="toast" role="status" aria-live="polite"></div>

<script>
const I18N = {
  zh: {
    appTitle: "多语言书籍与文档翻译工作台",
    btnRefresh: "刷新资产",
    tabProjects: "0. 项目管理",
    tabCapture: "1. 截图采集",
    tabOcr: "2. 批量 OCR",
    modeNovel: "轻小说 / 文档",
    modeGalgame: "Galgame / JSON",
    tabGaltransl: "3. 清洗 & 分段准备",
    tabGalgame: "1. Galgame JSON & 字典翻译",
    tabBatch: "3.5. AI 翻译 & 审校 (Gemini / 本地 LLM)",
    tabBatchEngine: "2. AI 引擎设置 (Gemini / 本地 LLM)",
    tabReconstruct: "4. 译文还原",
    tabEpub: "5. TXT 校对 & 目录转 EPUB",
    galTitle: "Galgame / GalTransl JSON 工作台",
    galDesc: "专用于 GalTransl JSON（含 name/names 说话人字段）：直接从单个 JSON 或目录提取 GPT 字典，完整保留原字段并按字典自动替换角色名。引擎与 API 配置共用「AI 引擎设置」页。",
    btnGalEngineCfg: "切换模型 / API 设置",
    lblGalChunk: "每批台词条数 (--chunk-size，Gal 推荐 100~150)",
    lblGalCtx: "附带前文台词数 (--context-num，Gal 推荐 5~8)",
    galEditorTitle: "Galgame 字典 & JSON 查看编辑",
    galEditorDesc: "快速加载编辑「项目GPT字典.txt」、检查翻译前后的 GalTransl JSON 或 Batch 状态文件。",
    btnGalLoadState: "Batch 状态文件",
    btnGalBrowseIn: "浏览输入 JSON",
    btnGalBrowseOut: "浏览输出 JSON",
    btnClose: "关闭",
    tokenSaveTitle: "通用省 Token 优化（轻小说与 Galgame 双向同步生效）",
    chkSkipPunct: "跳过纯标点/省略号行直通（不消耗输入与输出 Token）",
    chkPackSmall: "跨文件合包短文件/尾包（减少请求数与 Thinking 起步费）",
    chkCompactGlossary: "精准术语表过滤与去冗余（仅按当前正文匹配，剔除无关旧词与占位备注）",
    batchTitle: "Gemini Batch API 异步半价翻译 (Helium / Flash)",
    batchDesc: "读取 gt_input/*.json 与项目术语表，通过 Google 官方 Batch API 半价异步翻译并写回 gt_output/，无需担心 429 并发限速（通常几分钟至 24 小时内完成）。",
    localBatchTitle: "本地 LLM 同步/并发翻译 (qwen4-35b-a3b / 100k 上下文)",
    localBatchDesc: "直连本地 OpenAI 兼容接口（llama.cpp / vLLM / Ollama）按章节顺序翻译并写回 gt_output/，支持 KV-cache 全量术语表前缀复用、双语滑窗与断点续传。",
    lblBatchProvider: "翻译 / 审校引擎 (--provider)",
    lblBatchSourceLang: "原文语言 (--source-lang)",
    optLangAuto: "自动检测 (auto)",
    lblBatchTargetLang: "目标翻译语言 (--target-lang)",
    optLangZhCN: "简体中文 (zh-CN)",
    optLangZhTW: "繁體中文 (zh-TW)",
    optLangEn: "英语 (English)",
    optLangKo: "韩语 (한국어)",
    optLangJa: "日语 (日本語)",
    optLangFr: "法语 (Français)",
    optLangEs: "西班牙语 (Español)",
    optLangDe: "德语 (Deutsch)",
    optLangRu: "俄语 (Русский)",
    optLangVi: "越南语 (Tiếng Việt)",
    optLangTh: "泰语 (ภาษาไทย)",
    optLangId: "印尼语 (Bahasa Indonesia)",
    optProviderGemini: "Gemini Batch API（云端 50% 折扣异步）",
    optProviderLocal: "本地 LLM（OpenAI 兼容 / qwen4-35b-a3b 100k）",
    lblLocalApiBase: "本地 OpenAI 兼容接口地址 (--local-api-base)",
    btnSyncOcrAddr: "同步 OCR 地址",
    lblLocalModel: "本地模型名 (--model)",
    btnFetchLocalModels: "拉取模型",
    lblLocalApiKey: "本地 API Key（可选，留空读取 LOCAL_LLM_API_KEY）",
    lblLocalCtxLen: "上下文长度 (--local-context-length)",
    lblLocalMaxTok: "单次最大输出 Tokens (--local-max-tokens)",
    lblLocalThinking: "本地思考力度 (reasoning_effort)",
    optLocalThinkOff: "off（关闭思考，推荐初翻，最快最稳）",
    optLocalThinkLow: "low（轻度思考，推荐审校 / 难句）",
    optLocalThinkMedium: "medium（中等思考，推荐 Glimmer 等多语言推理）",
    optLocalThinkHigh: "high（深度思考）",
    optLocalThinkXhigh: "xhigh（极深思考）",
    optLocalThinkServer: "server（沿用服务端默认）",
    lblLocalTemp: "Temperature (--local-temperature)",
    lblLocalPresPen: "Presence Penalty (--local-presence-penalty)",
    lblLocalWorkers: "并发数 (--local-workers, vLLM 推荐 4 / llama.cpp 推荐 1)",
    lblLocalTimeout: "单次请求超时秒数 (--local-timeout)",
    btnLocalRun: "开始本地 LLM 翻译 (支持断点续传)",
    btnLocalStop: "安全停止并保留断点",
    lblBatchApiKey: "Gemini API Key（仅注入进程环境变量，不保存不打印）",
    phBatchApiKey: "留空则读取服务端 GEMINI_API_KEY 环境变量",
    lblBatchModel: "翻译 / 审校模型",
    btnFetchGeminiModels: "拉取模型",
    lblBatchThinking: "思考档位 (thinkingLevel)",
    optThinkingLow: "low（推荐，省钱且防输出爆量）",
    optThinkingOff: "off（仅适用 Gemini 3 及以下）",
    lblBatchDict: "术语表路径 (项目GPT字典.txt)",
    lblBatchGtIn: "输入目录 (--gt-input-dir)",
    lblBatchGtOut: "输出目录 (--gt-output-dir)",
    lblBatchState: "状态 / 断点记录文件 (--state-file)",
    lblBatchJobName: "指定 Batch 任务 ID（可选，用于查询旧任务）",
    lblBatchChunk: "单次请求段落数 (--chunk-size)",
    lblBatchCtx: "附带前文参考段数 (--context-num)",
    lblBatchLimit: "限制测试文件数 (--limit-files, 0=全书)",
    lblBatchPoll: "轮询间隔秒数 (--poll-interval)",
    chkBatchForce: "忽略已有 gt_output 文件全部重翻 (--force)",
    chkTranslateNames: "按字典自动翻译 JSON 中的 name/names 角色名",
    chkRememberKey: "记住 Gemini API Key（仅存本机浏览器）",
    btnBatchGendic: "一键提取全书 GPT 字典 (Gendic)",
    btnBatchGendicJson: "从 JSON 提取字典 (Gendic JSON)",
    lblGtGendicJson: "从 JSON 提取字典输入源（单个 .json 文件或目录，自动识别 name/names 角色名）",
    phGtGendicJson: "例如 translation/input 或 translation/input/part_001.json",
    btnBatchDryRun: "预览打包 & 估算费用 (Dry Run)",
    btnBatchSubmit: "仅提交 Batch 任务",
    btnBatchRun: "提交并等待完成",
    btnBatchStatus: "查询进度 / 拉取译文",
    btnBatchStopPoll: "停止本地轮询 (云端继续)",
    revTitle: "AI Reviewer：翻译后 TXT 异步审校 (Batch API)",
    revDesc: "将翻译完的 TXT 发送给 Batch API 过一遍（自动匹配同目录 *_bilingual.txt 中的原文与项目字典），仅输出需修改的段落并生成对比审校日志（共用左侧 Key 与模型设置）。",
    localRevTitle: "AI Reviewer：本地 LLM 译后审校",
    localRevDesc: "使用左侧配置的本地 LLM 逐批审校译文 TXT（自动匹配同目录 *_bilingual.txt 中的原文与项目字典），仅输出需修改的段落并生成对比审校日志（支持断点续传）。",
    btnLocalRevRun: "开始本地 LLM 审校",
    lblRevInputTxt: "待审校的译文 TXT (--review-txt)",
    lblRevOutputTxt: "审校后输出 TXT（auto = <原名>_reviewed.txt，填原路径则覆盖）",
    lblRevReport: "审校修改对比日志 (--review-report)",
    lblRevState: "审校状态文件 (--state-file)",
    lblRevChunk: "审校每批段落数 (--chunk-size)",
    lblRevJobName: "审校 Batch ID（可选，查询旧任务）",
    btnRevDryRun: "预览审校 & 估算费用 (Dry Run)",
    btnRevSubmit: "仅提交审校任务",
    btnRevRun: "提交并等待审校完成",
    btnRevStatus: "查询进度 / 生成审校 TXT",
    btnOpenRevReport: "查看审校对比日志",
    btnOpenRevTxt: "在第五步打开审校后 TXT",
    btnSendToReview: "送去 AI Batch 审校",
    projFormTitle: "创建 / 编辑项目",
    projFormDesc: "填写项目标识与书名后，可一键生成独立工作目录、GalTransl 项目目录、config.yaml 及空白术语字典，并自动同步后续所有步骤路径。",
    lblProjSeries: "所属书籍系列 (可选，用于归类与共享系列字典)",
    phProjSeries: "留空为独立单卷",
    optProjSeriesPickNone: "-- 选择已有系列 --",
    lblProjSeriesDir: "系列总目录 (series_dir，可选；填写后各卷子目录与系列总字典自动归入此目录)",
    phProjSeriesDir: "例如 series/my_series（留空使用传统平铺目录）",
    btnNewVolInSeries: "+ 新建本系列下一卷",
    seriesStandaloneTitle: "独立单卷 / 未归类系列",
    lblProjId: "项目标识 (Slug，用于目录名)",
    phProjId: "vol1",
    lblProjName: "书名 / 项目名称",
    phProjName: "书名 / 项目名称",
    lblProjImgDir: "截图目录 (images_dir)",
    lblProjWorkDir: "工作目录 (work_dir)",
    lblProjGtDir: "翻译目录 (translation)",
    lblProjDictFile: "共享 / 自定义字典路径 (可选，留空使用项目默认字典)",
    phProjDictFile: "留空使用默认路径（同系列填同一路径即可共享）",
    optProjDictPickNone: "-- 选择已有字典快速填入 --",
    lblProjInheritDict: "从已有项目继承 / 合并字典 (可选，仅在点击保存时执行)",
    optProjInheritNone: "-- 不继承（保持独立或空白）--",
    badgeDictShared: "共享",
    chkProjInitDirs: "创建目录结构 (images / work / translation)",
    chkProjInitConfig: "生成 config.yaml (不覆盖已有文件)",
    chkProjInitDict: "生成 项目GPT字典.txt (若不存在)",
    btnSaveInitProj: "保存并生成/初始化项目",
    btnNewProjForm: "新建空白表单",
    projListTitle: "项目列表与进度",
    btnScanProjects: "扫描已有工作目录",
    projListDesc: "切换项目会自动把第 1～5 步的所有路径、书名与封面同步为当前项目配置。",
    btnSwitchProj: "切换到此项目",
    btnEditProj: "编辑",
    btnInitProj: "补全目录/配置",
    btnRemoveProj: "移除记录",
    badgeActiveProj: "当前项目",
    status_idle: "空闲",
    status_running: "运行中...",
    status_done: "已完成",
    status_error: "出错",
    status_stopped: "已停止",
    capTitle: "网页阅读器截图采集",
    capDesc: "通过 Playwright CDP 连接已开启远程调试端口 (--remote-debugging-port=9222) 的浏览器，支持任意网站阅读器标签页：按所选方向（向左/向右）自动翻页并截图保存，遇到重复帧、死循环或结束弹窗自动停止。",
    lblCdpUrl: "Chrome CDP 地址",
    lblOutImgDir: "截图保存目录",
    lblWaitSec: "每页等待秒数 (--wait)",
    lblBrowserUrl: "浏览器打开网址",
    phBrowserUrl: "https://... 任意阅读器或网页地址（可留空）",
    lblDirection: "翻页方向",
    optDirLeft: "向左翻页 (ArrowLeft)",
    optDirRight: "向右翻页 (ArrowRight)",
    lblTargetUrl: "目标标签页 URL / 标题关键词（可选）",
    phTargetUrl: "留空则采集当前激活标签页；也可点击下方标签页列表直接选择",
    lblBrowserChoice: "采集浏览器",
    optBrowserAuto: (firstLabel) => firstLabel ? `自动检测（优先：${firstLabel}）` : "自动检测 (Auto)",
    optBrowserAutoStatic: "自动检测 (Auto)",
    optBrowserCustom: "自定义路径",
    chipDictPrefix: "字典",
    lblBrowserCustomPath: "自定义浏览器可执行文件路径",
    phBrowserCustomPath: "/usr/bin/google-chrome 或 /mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    lblBrowserProfile: "独立配置目录（可选，保留登录状态）",
    phBrowserProfile: "留空使用默认 .browser_profile",
    btnOpenBrowser: "打开采集浏览器",
    btnOpeningBrowser: "正在启动浏览器...",
    btnCheckCdp: "检测 CDP 状态",
    btnCloseBrowser: "关闭采集浏览器",
    btnClosingBrowser: "正在关闭浏览器...",
    cdpStatusIdle: "尚未检测 CDP 连接状态",
    cdpStatusReady: (url, tabs, readers) => `CDP 已就绪 (${url}) · 共 ${tabs} 个标签页` + (readers > 0 ? `（检测到 ${readers} 个阅读器）` : ""),
    cdpStatusOffline: (url) => `CDP 未连接 (${url}) — 可点击「打开采集浏览器」一键启动`,
    cdpStatusLocalWarn: (pids) => `检测到残留的 WSL/本地浏览器进程 (PID: ${pids.join(", ")})，可点击「关闭采集浏览器」清理`,
    cdpBadgeReader: "阅读器",
    cdpBadgeStore: "BookWalker",
    cdpBadgeSelected: "已选",
    msgBrowserLaunched: (label) => `已启动调试浏览器 (${label})，CDP 已就绪`,
    msgBrowserLaunchedPending: (label) => `已启动 ${label}，若 CDP 暂未就绪请稍后点击「检测 CDP 状态」（WSL 启动宿主机 Chrome 需开启镜像网络）`,
    msgBrowserAlreadyRunning: (opened) => opened ? "调试浏览器已在运行，已为您新建标签页" : "调试浏览器已在运行，CDP 已就绪",
    msgBrowserClosedAlready: "采集浏览器已经处于关闭状态",
    msgBrowserClosedCdp: (remaining) => `已通过 CDP 关闭采集浏览器` + (remaining ? `（仍有进程 PID: ${remaining.join(", ")}）` : ""),
    msgBrowserClosedSignals: (pids, remaining) => `已终止 ${pids.length} 个残留 WSL/本地浏览器进程 (PID: ${pids.join(", ")})` + (remaining ? `，但仍有进程存活 (PID: ${remaining.join(", ")})` : ""),
    msgCdpReady: "CDP 端口已就绪",
    msgCdpOffline: "当前未检测到 CDP 调试浏览器",
    btnStartCapture: "开始采集截图",
    btnStopJob: "安全停止任务 (SIGINT)",
    ocrTitle: "本地批量 OCR 提取 (llama.cpp / vLLM)",
    ocrGeminiTitle: "云端批量 OCR 提取 (Gemini API)",
    ocrDesc: "逐页调用 OpenAI 兼容视觉接口或 Google Gemini API 识别竖排/横排书籍与文档正文，支持双页自动拆单页、自适应思考控制、自动跳过注音与页眉页码及断点续传。",
    lblOcrProvider: "OCR 引擎 (--provider)",
    optOcrProviderOpenai: "OpenAI 兼容视觉接口 (vLLM / llama.cpp / Ollama / 中转)",
    optOcrProviderGemini: "Google Gemini API (云端视觉直连)",
    lblOcrGeminiApiKey: "Gemini API Key（仅注入进程环境变量，不保存不打印）",
    phOcrGeminiApiKey: "留空则复用翻译页 Key 或读取服务端 GEMINI_API_KEY",
    lblOcrGeminiModel: "Gemini 视觉模型 (--model)",
    lblOcrGeminiBase: "Gemini API 地址（可选，自定义代理/网关）",
    lblOcrSplitSpread: "双页跨页图自动拆分 (--split-spread)",
    optSpreadOff: "关闭 — 整图直接识别",
    optSpreadAuto: "自动拆分 — 宽图拆单页（保留跨页大图、跳过空白页）",
    optSpreadAlways: "强制拆分 — 始终对半拆成两页",
    lblOcrSpreadDir: "双页阅读顺序 (--spread-direction)",
    optSpreadRtl: "从右到左 (RTL，竖排日/中文、漫画)",
    optSpreadLtr: "从左到右 (LTR，横排书籍/双页 PDF)",
    lblOcrThinking: "思考 / 推理控制 (--thinking)",
    optOcrThinkOff: "off（关闭思考；非强制思考模型最快）",
    optOcrThinkLow: "low（轻量思考；适合强制思考/复杂排版模型）",
    optOcrThinkServer: "server（不传思考参数，跟随服务端默认）",
    lblInputImgDir: "截图输入目录",
    lblOcrOutput: "OCR 缓存输出 JSON",
    lblApiBase: "OpenAI 兼容接口地址 (--api-base)",
    lblModel: "模型名称 (--model)",
    lblApiKey: "API Key",
    lblCrop: "裁切页眉页脚比例 (--crop: 上,下,左,右)",
    lblTemp: "Temperature",
    lblPresPen: "Presence Penalty (0=省略)",
    lblWorkers: "并发数 (--workers, vLLM/Gemini 推荐 2~4 / llama.cpp 推荐 1)",
    lblLimit: "限制页数 (--limit, 0=全部)",
    lblMaxTokens: "Max Tokens",
    lblMaxSide: "最大边长缩放 (--max-image-side, 0=不缩放)",
    chkRetryFailed: "仅重试失败/空页/异常页 (--retry-failed)",
    chkForce: "忽略缓存全部重跑 (--force)",
    chkNoKwargs: "不发送 chat_template_kwargs",
    btnStartOcr: "开始批量 OCR",
    btnAuditOcr: "检测 OCR 异常",
    btnRetryAnomalousOcr: "一键重试异常页",
    msgOcrAuditing: "正在检测 OCR 结果（重复字词 / 缺失未识别 / 重复 OCR）...",
    msgOcrAuditClean: (total, ok, ill) => `检测通过：共 ${total} 页，正常 ${ok} 页（含插画 ${ill} 页），未发现异常。`,
    msgOcrAuditSummary: (total, failed, warn, cats) =>
      `共 ${total} 页 | 失败/异常 ${failed} 页 | 警告 ${warn} 页（重复字词: ${cats.repetition || 0}，缺失未识别: ${cats.missing_ocr || 0}，重复OCR: ${cats.duplicate_ocr || 0}）`,
    msgOcrAuditFailed: (msg) => `OCR 异常检测失败：${msg}`,
    gtPrepTitle: "阶段二：跨页合行清洗 & 转换 GalTransl JSON",
    gtPrepDesc: "自动合并同页折行与跨页断句（带防失控引号熔断保护），拆分句首粘连的对话+旁白，导出全书原文 TXT 与 GalTransl 原生 JSON。",
    lblGtSource: "OCR 输入源 (ocr_pages.json / 原始 .txt / 文件夹)",
    lblJpTxt: "输出纯净原文 TXT",
    lblGtJsonDir: "输出 GalTransl JSON 目录",
    lblManifest: "Manifest 路径",
    lblMergeLog: "合行审计日志路径",
    lblMaxParas: "单文件最大段落数 (--max-paras)",
    lblMaxMergeLines: "单段最多合行熔断数 (--max-merge-lines)",
    lblChapterRegex: "章节拆分正则（可选）",
    phChapterRegex: "可选自定义分章正则",
    chkCrossOnly: "仅跨页合行",
    chkNoSplit: "不拆分对话+旁白",
    chkKeepIndent: "保留段首全角空格",
    chkKeepPgNum: "保留纯数字页码行",
    btnRunToGt: "执行清洗并生成 JSON",
    btnCopyDictPrompt: "复制术语表提取 Prompt",
    gtFilesTitle: "辅助查看与编辑（合行日志 / 字典 / GalTransl 配置）",
    gtFilesDesc: "可直接查看合行审计日志、编辑 galtransl_config.yaml、浏览任意工作目录文件，或粘贴「项目GPT字典.txt」（原文\\t译文\\t备注）。",
    btnLoadMergeLog: "合行审计日志",
    btnLoadJpClean: "纯净原文 TXT",
    btnLoadProjConfig: "项目 config.yaml",
    btnLoadConfig: "模板 galtransl_config.yaml",
    btnLoadDict: "项目GPT字典.txt",
    btnBrowseDir: "浏览目录",
    btnParentDir: "上一级",
    btnCurWorkDir: "当前工作目录",
    btnCurGtDir: "当前 GalTransl",
    btnWorkspaceRoot: "根目录",
    lblCurrentFile: "当前编辑/查看文件",
    btnSaveAux: "保存当前文件",
    btnDownloadFile: "下载该文件",
    recTitle: "阶段三：从 GalTransl 译文 JSON 还原 TXT / EPUB",
    recDesc: "读取 GalTransl 翻译完成的 gt_output JSON，按 manifest 顺序还原插画位置与段落缩进，并校验是否存在漏翻假名。",
    lblGtOutDir: "GalTransl 译文目录 (--gt-output-dir)",
    lblGtInDirOpt: "原文对比目录 (--gt-input-dir, 双语用)",
    lblBookTitle: "书名 (--title, 决定默认文件名)",
    phBookTitle: "书名",
    lblAuthor: "作者 (--author)",
    lblQuoteStyle: "引号风格 (--quote-style)",
    optQuoteKeep: "保留 「」『』",
    optQuoteCn: "转为中文 “”‘’",
    lblTxtOut: "译文 TXT 输出 (auto = work/<书名>.txt)",
    lblBiOut: "双语 TXT 输出 (留空不生成)",
    lblEpubOut: "EPUB 3 输出 (auto = work/<书名>.epub)",
    lblImgDirCov: "插画与封面截图目录 (--images-dir)",
    lblCoverOpt: "指定封面图片路径 (留空则自动用目录第 1 张)",
    chkNoIndent: "取消段首双全角缩进",
    chkNoBlank: "取消段落间空行",
    btnRunReconstruct: "还原 TXT & 生成 EPUB",
    downloadsTitle: "已生成的成品下载 (TXT / EPUB)",
    downloadsDesc: "点击刷新后可直接下载 work/ 下的译文 TXT 或符合 Google Play Books 标准的 EPUB 3。",
    epubEditorTitle: "译文 TXT 校对编辑器",
    epubEditorDesc: "选择译文 TXT 直接修改错字或手动插入 `## 章节名` 标记，保存后即可 1 秒重打 EPUB 3。",
    lblTargetTxt: "目标译文 TXT 文件",
    btnLoadTxt: "加载",
    phSearchTxt: "搜索正文关键词...",
    defaultHeadingPlaceholder: "新章节标题",
    btnFindNext: "查找下一处",
    btnJumpLine: "跳行",
    btnSaveTxt: "保存 TXT (Ctrl+S)",
    btnInsertHeading: "在光标行前插入 ## 标题",
    btnPrevWin: "⬅ 上一页",
    btnNextWin: "下一页 ➡",
    optWin500: "500 行/页 (流畅)",
    optWin1500: "1500 行/页",
    optWinAll: "全文加载",
    tocTitle: "目录匹配 & EPUB 3 打包设置",
    tocDesc: "自动读取开头的“目录”匹配正文各章（或按 `## 标题` 切分），支持导出带标记文本微调后再出最终 EPUB。",
    lblEpubOutPath: "输出 EPUB 路径 (留空=<书名>.epub)",
    lblAnnotatePath: "导出带 ## 章节标记的 TXT 路径 (--annotate)",
    lblImgCompress: "EPUB 图片压缩 (--image-compress)",
    optImgCompressJpeg: "转 JPEG 高效压缩（推荐，体积降 ~90%）",
    optImgCompressPng: "PNG 无损/缩放优化（保持 PNG）",
    optImgCompressOff: "不压缩（嵌入原图）",
    lblImgQuality: "JPEG 压缩质量 (--image-quality, 40-98)",
    lblImgMaxDim: "图片最大边长 px (--image-max-dim, 0=原尺寸)",
    chkShortHeadings: "识别独立短标题 (--detect-short-headings)",
    chkDropToc: "移除正文开头纯文本目录 (--drop-printed-toc)",
    chkNoAutoToc: "仅按 # / ## 切分 (--no-auto-toc)",
    btnInspectToc: "检测章节与目录映射",
    btnAnnotateTxt: "生成带 ## 标记 TXT",
    btnBuildEpub: "一键生成 EPUB 3",
    tocPreviewTitle: "章节检测结果 & 未匹配目录项",
    tocSummaryEmpty: "点击上方「检测章节与目录映射」查看当前章节切分效果；点击表格任意一行可在左侧跳到对应行号。",
    lblUnmatchedHint: "未在正文匹配到的印刷目录（点击可在左侧编辑器搜索，或复制为 ## 标题）：",
    thLine: "行号",
    thTitle: "章节标题",
    thSource: "来源",
    thBlocks: "段落数",
    src_explicit_md: "手动 ## 标记",
    src_printed_toc: "印刷目录匹配",
    src_std_regex: "标准章回正则",
    src_custom_regex: "自定义正则",
    src_short_heading: "短标题启发",
    src_printed_toc_block: "目录页",
    src_frontispiece: "卷首插画",
    src_fallback_title: "默认书名",
    src_default: "自动",
    consoleTitle: "实时运行日志",
    btnStopShort: "停止任务",
    btnClearLog: "清空视图",
    btnDownload: "下载",
    txtGroupActive: (name) => `★ 当前项目：${name}`,
    txtGroupOther: "其他路径",
    txtRoleReviewed: "审校",
    txtRoleTranslated: "译文",
    txtRoleAnnotated: "标注",
    txtRoleBilingual: "双语",
    txtRoleSource: "原文",
    msgSaved: "文件已保存！",
    msgLoaded: "文件已加载。",
    msgCopiedPrompt: "已复制术语表提取 Prompt 到剪贴板。",
    msgTaskStarted: "任务已启动。",
    msgNotFoundSearch: "未找到该关键词。",
    msgSyncedWorkDir: (w) => `已自动联动更新工作目录: ${w}`,
    msgProjSaved: (n) => `项目「${n}」已保存并初始化！`,
    msgProjSavedInherited: (n, action, added) =>
      action === "copied"
        ? `项目「${n}」已保存，已复制继承 ${added} 条字典词条！`
        : action === "merged"
          ? `项目「${n}」已保存，已合并新增 ${added} 条字典词条！`
          : `项目「${n}」已保存（与源字典为同一文件，已共享）。`,
    msgProjSwitched: (n) => `已切换到项目「${n}」，所有步骤路径已同步。`,
    msgProjInited: "项目目录与配置文件已补全（已有文件未覆盖）。",
    msgProjScanned: (c) => c > 0 ? `扫描完成，新增 ${c} 个项目。` : "未发现新的工作目录。",
    msgProjRemoved: "已从项目列表移除记录（磁盘文件已保留）。",
    msgNotTextFile: "该文件不是文本文件，无法在编辑器中打开。",
    msgFallbackConfig: "未找到项目 config.yaml，已加载模板 galtransl_config.yaml。",
    msgTocStats: (c, p, m) => `共切分 ${c} 个章节 | 检测到印刷目录 ${p} 项，成功匹配 ${m} 项。`,
    msgJumpSearch: (t) => `已在编辑器搜索「${t}」，并复制 "## ${t}" 到剪贴板。`,
    msgSyncedOcrEndpoint: "已同步第 2 步 OCR 的本地接口地址。",
    msgFetchedLocalModels: (n, preview) => `已拉取 ${n} 个本地模型：${preview}`,
    msgNoLocalModels: "接口未返回可用模型列表。",
    msgFetchedGeminiModels: (n, preview) => `已拉取 ${n} 个 Gemini 模型：${preview}`,
    msgNoGeminiModels: "Gemini 接口未返回可用模型列表。",
    tabImages: "6. 图像工作台",
    wbTitle: "图像工作台 & 交互式剪裁",
    wbDesc: "集中查看原截图与已裁剪插画，支持在画布上框选重裁并保存到 work/illustrations/，同时管理译文 TXT 中的【插画：...】位置。",
    btnWbRefresh: "刷新图像工作台",
    lblWbImagesDir: "原截图目录 (images_dir)",
    lblWbWorkDir: "工作目录 (work_dir)",
    lblWbTxtPath: "目标译文 TXT (管理【插画：...】标记)",
    phWbTxtPath: "work/book_zh.txt",
    wbStatsSummary: (s, c, n) => `截图 ${s} | 已裁剪 ${c} | TXT 插画标记 ${n}`,
    wbBadgeCropped: "已裁",
    btnWbFilterAll: "全部截图",
    btnWbFilterCropped: "裁剪结果",
    btnWbFilterUsed: "TXT 已引用",
    phWbSearch: "按文件名筛选...",
    wbPlacementsTitle: "TXT 中的插画标记 (【插画：...】)",
    wbCropTitle: "交互式图像剪裁 (Canvas Cropper)",
    btnPresetFull: "全图",
    btnPresetLeft: "左半页",
    btnPresetRight: "右半页",
    btnPresetTrim: "居中去白边",
    btnPresetReset: "重置选区",
    lblWbCropOutName: "保存裁剪文件名 (存入 work/illustrations/)",
    btnSaveCrop: "保存裁剪图",
    wbInsertTitle: "将图片插入译文 TXT",
    lblWbInsertPage: "目标插画文件名",
    lblWbInsertPos: "插入位置",
    optWbPosTop: "文章开头（卷首彩插）",
    optWbPosLine: "指定行号之后",
    optWbPosQuery: "搜索正文并在其后插入",
    lblWbInsertLine: "目标行号（在该行后插入，1 起）",
    lblWbInsertQuery: "搜索正文关键词（插入到首次匹配行之后）",
    phWbInsertQuery: "输入一段正文关键词...",
    btnInsertIllustTxt: "插入【插画：...】到 TXT",
    msgWbCropSaved: (name, method) => `已保存裁剪插画：${name} (${method})`,
    msgWbCropDeleted: (name) => `已删除裁剪文件：${name}`,
    msgWbTxtUpdated: (line) => `已更新 TXT 插画标记（第 ${line} 行）`,
    msgWbSelectFirst: "请先在左侧点击选择一张图片",
    wbCropSourceBtn: "剪裁",
    wbReplaceBtn: "替换为选中图",
    wbDeleteBtn: "删除",
    wbJumpEditorBtn: "跳到编辑器",
    wbMissingFileBadge: "缺失",
    btnWbFilterManifest: "插画页",
    btnWbZoomFit: "适应",
    btnWbUndo: "撤销",
    btnWbRedo: "重做",
    btnWbOpenSource: "回原图重裁",
    btnWbLightbox: "大图查看",
    btnPresetAutoTrim: "智能去白/黑边",
    btnPresetManifestBbox: "载入清单选区",
    lblWbAspect: "比例",
    optAspectFree: "自由",
    btnWbSetCover: "设为书籍封面",
    btnSaveAndInsertCrop: "保存并插入 TXT",
    wbShortcutsLabel: "快捷键：",
    wbKeyNav: "切图",
    wbKeyTrim: "自动去边",
    wbKeyRot: "旋转",
    wbKeySave: "保存",
    wbKeyUndo: "撤销",
    wbKeyReset: "重置",
    btnWbSearchTxt: "预览匹配行",
    wbInsertHereBtn: "在此后插入",
    wbUseLineBtn: "填入行号",
    msgWbAutoTrimDone: "已自动裁切白/黑边。",
    msgWbAutoTrimNoop: "未检测到可裁切的均匀边距。",
    msgWbCoverSet: (name) => `已将「${name}」设为当前项目封面（第 4/5 步已同步）。`,
    msgWbSearchNone: "TXT 中未找到匹配段落。",
    msgWbSearchCount: (shown, total) => `找到 ${total} 处匹配（显示前 ${shown} 条），点击可直接插入或定位：`,
    btnCopyLog: "复制日志",
    btnConsoleExpand: "放大高度",
    btnConsoleShrink: "恢复高度",
    btnConsoleCollapse: "折叠",
    btnConsoleShow: "展开",
    msgLogCopied: "运行日志已复制到剪贴板。",
    msgThemeDark: "已切换至深色主题",
    msgThemeLight: "已切换至浅色主题",
  },
  en: {
    appTitle: "Multilingual Book & Document Localization Studio",
    btnRefresh: "Refresh Assets",
    tabProjects: "0. Projects",
    tabCapture: "1. Capture",
    tabOcr: "2. Batch OCR",
    modeNovel: "Novel / Document",
    modeGalgame: "Galgame / JSON",
    tabGaltransl: "3. Clean & Split Prep",
    tabGalgame: "1. Galgame JSON & Glossary",
    tabBatch: "3.5. AI Translate & Review (Gemini / Local)",
    tabBatchEngine: "2. AI Engine Settings (Gemini / Local)",
    tabReconstruct: "4. Reconstruct",
    tabEpub: "5. Proofread & EPUB",
    galTitle: "Galgame / GalTransl JSON Workbench",
    galDesc: "Dedicated workflow for GalTransl JSONs (with name/names speaker fields): extract GPT dictionaries directly from a single JSON or folder, preserve original fields, and auto-translate speaker names. Shares model and API settings with AI Engine Settings.",
    btnGalEngineCfg: "Switch Model / API Settings",
    lblGalChunk: "Lines per Request (--chunk-size, 100-150 recommended for Galgame)",
    lblGalCtx: "Preceding Context Lines (--context-num, 5-8 recommended)",
    galEditorTitle: "Galgame Glossary & JSON Inspector",
    galEditorDesc: "Quickly load and edit your project GPT dictionary, inspect input/output GalTransl JSONs, or check batch state.",
    btnGalLoadState: "Batch State File",
    btnGalBrowseIn: "Browse Input JSONs",
    btnGalBrowseOut: "Browse Output JSONs",
    btnClose: "Close",
    tokenSaveTitle: "Shared Token-Saving Optimizations (Synced Across Novel & Galgame)",
    chkSkipPunct: "Bypass punctuation/symbol-only lines (0 input & output tokens)",
    chkPackSmall: "Pack short files & tail chunks across files (fewer requests & thinking overhead)",
    chkCompactGlossary: "Precise active-text glossary matching & strip boilerplate notes",
    batchTitle: "Gemini Batch API Translator (50% Off / Helium & Flash)",
    batchDesc: "Packs gt_input/*.json + glossary and submits async jobs via Google Batch API at 50% discount without 429 rate limits, then writes gt_output/*.json.",
    localBatchTitle: "Local LLM Translator (qwen4-35b-a3b / 100k Context)",
    localBatchDesc: "Calls a local OpenAI-compatible server (llama.cpp / vLLM / Ollama) sequentially or concurrently, reusing a KV-cache glossary system prefix and bilingual context with checkpoint resume.",
    lblBatchProvider: "Translation / Review Provider (--provider)",
    lblBatchSourceLang: "Source Language (--source-lang)",
    optLangAuto: "Auto Detect (auto)",
    lblBatchTargetLang: "Target Translation Language (--target-lang)",
    optLangZhCN: "Simplified Chinese (zh-CN)",
    optLangZhTW: "Traditional Chinese (zh-TW)",
    optLangEn: "English (en)",
    optLangKo: "Korean (ko)",
    optLangJa: "Japanese (ja)",
    optLangFr: "French (fr)",
    optLangEs: "Spanish (es)",
    optLangDe: "German (de)",
    optLangRu: "Russian (ru)",
    optLangVi: "Vietnamese (vi)",
    optLangTh: "Thai (th)",
    optLangId: "Indonesian (id)",
    optProviderGemini: "Gemini Batch API (Cloud 50% Off Async)",
    optProviderLocal: "Local LLM (OpenAI-Compatible / qwen4-35b-a3b 100k)",
    lblLocalApiBase: "Local OpenAI-Compatible Base URL (--local-api-base)",
    btnSyncOcrAddr: "Sync from OCR",
    lblLocalModel: "Local Model Name (--model)",
    btnFetchLocalModels: "Fetch Models",
    lblLocalApiKey: "Local API Key (optional; blank uses LOCAL_LLM_API_KEY env)",
    lblLocalCtxLen: "Context Length (--local-context-length)",
    lblLocalMaxTok: "Max Output Tokens (--local-max-tokens)",
    lblLocalThinking: "Local Reasoning Effort (--local-thinking)",
    optLocalThinkOff: "off (disable thinking; fastest & strictest JSON)",
    optLocalThinkLow: "low (light reasoning; good for review / hard lines)",
    optLocalThinkMedium: "medium (balanced reasoning; recommended for Glimmer)",
    optLocalThinkHigh: "high (deep reasoning)",
    optLocalThinkXhigh: "xhigh (extra-high reasoning)",
    optLocalThinkServer: "server (use server default)",
    lblLocalTemp: "Temperature (--local-temperature)",
    lblLocalPresPen: "Presence Penalty (--local-presence-penalty)",
    lblLocalWorkers: "Workers (--local-workers, 4 recommended for vLLM / 1 for llama.cpp)",
    lblLocalTimeout: "Request Timeout Seconds (--local-timeout)",
    btnLocalRun: "Start Local LLM Translation (Resumable)",
    btnLocalStop: "Graceful Stop (Keep Checkpoint)",
    lblBatchApiKey: "Gemini API Key (env only, never saved/logged)",
    phBatchApiKey: "Leave blank to use GEMINI_API_KEY env var",
    lblBatchModel: "Translator / Reviewer Model",
    btnFetchGeminiModels: "Fetch Models",
    lblBatchThinking: "Thinking Level (thinkingLevel)",
    optThinkingLow: "low (recommended, cost-effective)",
    optThinkingOff: "off (Gemini 3 and earlier only)",
    lblBatchDict: "Glossary Path (GPT Dictionary .txt)",
    lblBatchGtIn: "Input Dir (--gt-input-dir)",
    lblBatchGtOut: "Output Dir (--gt-output-dir)",
    lblBatchState: "State / Checkpoint File (--state-file)",
    lblBatchJobName: "Batch Job Name Override (optional, for status)",
    lblBatchChunk: "Paragraphs per Request (--chunk-size)",
    lblBatchCtx: "Preceding Context Paras (--context-num)",
    lblBatchLimit: "Limit Files (--limit-files, 0=all)",
    lblBatchPoll: "Poll Interval Seconds (--poll-interval)",
    chkBatchForce: "Re-translate existing gt_output files (--force)",
    chkTranslateNames: "Auto-translate GalTransl JSON name/names via glossary",
    chkRememberKey: "Remember Gemini API Key (browser localStorage only)",
    btnBatchGendic: "Auto-Extract GPT Dictionary (Gendic)",
    btnBatchGendicJson: "Extract Dict from JSON (Gendic JSON)",
    lblGtGendicJson: "JSON Source for Dict Extraction (single .json file or folder, auto-extracts name/names)",
    phGtGendicJson: "e.g. translation/input or translation/input/part_001.json",
    btnBatchDryRun: "Dry Run & Estimate Cost",
    btnBatchSubmit: "Submit Only",
    btnBatchRun: "Submit & Wait",
    btnBatchStatus: "Check Status / Fetch Output",
    btnBatchStopPoll: "Stop Local Polling (Cloud Keeps Running)",
    revTitle: "AI Reviewer: Batch Proofread Translated TXT",
    revDesc: "Sends your translated TXT to Gemini Batch API (auto-matching sibling *_bilingual.txt source lines + glossary), returning sparse fixes + a diff audit log (shares API Key & model on the left).",
    localRevTitle: "AI Reviewer: Local LLM Proofreader",
    localRevDesc: "Proofreads your translated TXT chunk by chunk via the local LLM on the left (auto-matching sibling *_bilingual.txt source lines + glossary) with checkpoint resume and audit log.",
    btnLocalRevRun: "Start Local LLM Review",
    lblRevInputTxt: "Translated TXT to Review (--review-txt)",
    lblRevOutputTxt: "Output TXT (auto = <stem>_reviewed.txt, or same path to overwrite)",
    lblRevReport: "Review Audit Log (--review-report)",
    lblRevState: "Review Batch State File (--state-file)",
    lblRevChunk: "Review Paragraphs per Request (--chunk-size)",
    lblRevJobName: "Review Batch ID Override (optional)",
    btnRevDryRun: "Review Dry Run & Cost",
    btnRevSubmit: "Submit Review Job",
    btnRevRun: "Submit & Wait Review",
    btnRevStatus: "Check Status / Write Reviewed TXT",
    btnOpenRevReport: "Open Review Audit Log",
    btnOpenRevTxt: "Open Reviewed TXT in Stage 5",
    btnSendToReview: "Send to AI Batch Review",
    projFormTitle: "Create / Edit Project",
    projFormDesc: "Enter a project slug and book title to generate its isolated work folder, GalTransl folder, config.yaml, and empty GPT dictionary, and sync all pipeline tabs.",
    lblProjSeries: "Book Series (optional; groups volumes & shares master glossary)",
    phProjSeries: "Leave blank for standalone",
    optProjSeriesPickNone: "-- Pick existing series --",
    lblProjSeriesDir: "Series Root Directory (series_dir, optional; nests volume dirs & master glossary)",
    phProjSeriesDir: "e.g. series/my_series (leave blank for flat layout)",
    btnNewVolInSeries: "+ New Volume in Series",
    seriesStandaloneTitle: "Standalone / Uncategorized Projects",
    lblProjId: "Project Slug (folder suffix)",
    phProjId: "vol1",
    lblProjName: "Book Title / Project Name",
    phProjName: "Book Title / Project Name",
    lblProjImgDir: "Images Directory (images_dir)",
    lblProjWorkDir: "Work Directory (work_dir)",
    lblProjGtDir: "Translation Directory (translation)",
    lblProjDictFile: "Shared / Custom Glossary Path (optional; blank = project default)",
    phProjDictFile: "Leave blank for default path (use same path across a series)",
    optProjDictPickNone: "-- Pick existing glossary --",
    lblProjInheritDict: "Inherit / Merge Glossary from Project (optional, runs on save)",
    optProjInheritNone: "-- Do not inherit --",
    badgeDictShared: "Shared",
    chkProjInitDirs: "Create folders (images / work / translation)",
    chkProjInitConfig: "Create config.yaml (skip if exists)",
    chkProjInitDict: "Create project glossary file (skip if exists)",
    btnSaveInitProj: "Save & Initialize Project",
    btnNewProjForm: "New Blank Form",
    projListTitle: "Projects & Progress",
    btnScanProjects: "Scan Existing Work Dirs",
    projListDesc: "Switching a project automatically syncs all paths, book title, and cover across Stages 1–5.",
    btnSwitchProj: "Switch",
    btnEditProj: "Edit",
    btnInitProj: "Init Missing",
    btnRemoveProj: "Remove",
    badgeActiveProj: "Active",
    status_idle: "Idle",
    status_running: "Running...",
    status_done: "Done",
    status_error: "Error",
    status_stopped: "Stopped",
    capTitle: "Web Reader Screenshot Capture",
    capDesc: "Connects via Playwright CDP to a browser started with --remote-debugging-port=9222 and works with any site's reader tab: turns pages in the chosen direction (left/right) and stops automatically on duplicate frames, loops, or end-of-book popups.",
    lblCdpUrl: "Chrome CDP URL",
    lblOutImgDir: "Screenshot Output Directory",
    lblWaitSec: "Wait Seconds per Page (--wait)",
    lblBrowserUrl: "Target URL to Open",
    phBrowserUrl: "https://... Any reader or webpage URL (optional)",
    lblDirection: "Page Turn Direction",
    optDirLeft: "Turn Left (ArrowLeft)",
    optDirRight: "Turn Right (ArrowRight)",
    lblTargetUrl: "Target Tab URL / Title Keyword (Optional)",
    phTargetUrl: "Leave empty to capture the current active tab, or click a tab below to select it",
    lblBrowserChoice: "Capture Browser",
    optBrowserAuto: (firstLabel) => firstLabel ? `Auto Detect (Prefer: ${firstLabel})` : "Auto Detect",
    optBrowserAutoStatic: "Auto Detect",
    optBrowserCustom: "Custom Path",
    chipDictPrefix: "Dict",
    lblBrowserCustomPath: "Custom Browser Executable Path",
    phBrowserCustomPath: "/usr/bin/google-chrome or /mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    lblBrowserProfile: "Isolated Profile Dir (Optional, keeps login)",
    phBrowserProfile: "Leave empty for default .browser_profile",
    btnOpenBrowser: "Open Capture Browser",
    btnOpeningBrowser: "Launching Browser...",
    btnCheckCdp: "Check CDP Status",
    btnCloseBrowser: "Close Capture Browser",
    btnClosingBrowser: "Closing Browser...",
    cdpStatusIdle: "CDP status not checked yet",
    cdpStatusReady: (url, tabs, readers) => `CDP Ready (${url}) · ${tabs} tab(s)` + (readers > 0 ? ` (${readers} reader detected)` : ""),
    cdpStatusOffline: (url) => `CDP Offline (${url}) — Click "Open Capture Browser" to launch`,
    cdpStatusLocalWarn: (pids) => `Residual WSL/local browser process(es) detected (PIDs: ${pids.join(", ")}) — click "Close Capture Browser" to clean up`,
    cdpBadgeReader: "Reader",
    cdpBadgeStore: "BookWalker",
    cdpBadgeSelected: "Selected",
    msgBrowserLaunched: (label) => `Launched debug browser (${label}); CDP is ready`,
    msgBrowserLaunchedPending: (label) => `Launched ${label}; click "Check CDP Status" shortly (Windows host Chrome from WSL requires mirrored networking)`,
    msgBrowserAlreadyRunning: (opened) => opened ? "Debug browser already running — opened a new tab" : "Debug browser already running and ready",
    msgBrowserClosedAlready: "Capture browser was already closed",
    msgBrowserClosedCdp: (remaining) => `Capture browser closed via CDP` + (remaining ? ` (process(es) still alive, PIDs: ${remaining.join(", ")})` : ""),
    msgBrowserClosedSignals: (pids, remaining) => `Terminated ${pids.length} leftover WSL/local browser process(es) (PIDs: ${pids.join(", ")})` + (remaining ? `, but some are still alive (PIDs: ${remaining.join(", ")})` : ""),
    msgCdpReady: "CDP endpoint is ready",
    msgCdpOffline: "No CDP debug browser detected",
    btnStartCapture: "Start Capture",
    btnStopJob: "Graceful Stop (SIGINT)",
    ocrTitle: "Local Batch OCR (llama.cpp / vLLM)",
    ocrGeminiTitle: "Cloud Batch OCR (Gemini API)",
    ocrDesc: "Calls an OpenAI-compatible vision endpoint or Google Gemini API page by page with optional auto double-page spread splitting, adaptive thinking control, and checkpoint resume.",
    lblOcrProvider: "OCR Provider (--provider)",
    optOcrProviderOpenai: "OpenAI-Compatible Vision API (vLLM / llama.cpp / Ollama / Gateway)",
    optOcrProviderGemini: "Google Gemini API (Cloud Vision)",
    lblOcrGeminiApiKey: "Gemini API Key (process env only, never saved or logged)",
    phOcrGeminiApiKey: "Leave blank to reuse Stage 4 key or GEMINI_API_KEY env var",
    lblOcrGeminiModel: "Gemini Vision Model (--model)",
    lblOcrGeminiBase: "Gemini API Base URL (optional custom proxy/gateway)",
    lblOcrSplitSpread: "Double-Page Spread Split (--split-spread)",
    optSpreadOff: "Off - OCR full image as-is",
    optSpreadAuto: "Auto - Split wide spreads (keep cross-gutter art, skip blank halves)",
    optSpreadAlways: "Always - Split every image in half",
    lblOcrSpreadDir: "Spread Reading Order (--spread-direction)",
    optSpreadRtl: "Right-to-Left (RTL, vertical CJK / manga)",
    optSpreadLtr: "Left-to-Right (LTR, horizontal books / PDFs)",
    lblOcrThinking: "Thinking / Reasoning Control (--thinking)",
    optOcrThinkOff: "off (Disable thinking; fastest for non-forced models)",
    optOcrThinkLow: "low (Light reasoning; good for forced-thinking models)",
    optOcrThinkServer: "server (Omit flag; use server default)",
    lblInputImgDir: "Input Screenshots Dir",
    lblOcrOutput: "OCR Checkpoint JSON",
    lblApiBase: "OpenAI-Compatible Base URL",
    lblModel: "Model Name (--model)",
    lblApiKey: "API Key",
    lblCrop: "Crop Margins (--crop: top,bottom,left,right)",
    lblTemp: "Temperature",
    lblPresPen: "Presence Penalty (0=omit)",
    lblWorkers: "Workers (--workers, 2-4 for vLLM/Gemini / 1 for llama.cpp)",
    lblLimit: "Page Limit (--limit, 0=all)",
    lblMaxTokens: "Max Tokens",
    lblMaxSide: "Max Image Side (--max-image-side, 0=off)",
    chkRetryFailed: "Retry failed/empty/anomalous pages (--retry-failed)",
    chkForce: "Force re-run all (--force)",
    chkNoKwargs: "Omit chat_template_kwargs",
    btnStartOcr: "Start Batch OCR",
    btnAuditOcr: "Audit OCR Quality",
    btnRetryAnomalousOcr: "Retry Flagged Pages",
    msgOcrAuditing: "Auditing OCR results (repetition / missing OCR / duplicate OCR)...",
    msgOcrAuditClean: (total, ok, ill) => `Audit passed: ${total} pages total, ${ok} ok (${ill} illustrations), no anomalies found.`,
    msgOcrAuditSummary: (total, failed, warn, cats) =>
      `${total} pages | ${failed} failed | ${warn} warn (repetition: ${cats.repetition || 0}, missing: ${cats.missing_ocr || 0}, duplicate: ${cats.duplicate_ocr || 0})`,
    msgOcrAuditFailed: (msg) => `OCR audit failed: ${msg}`,
    gtPrepTitle: "Stage 2: Merge Lines & Export GalTransl JSON",
    gtPrepDesc: "Merges intra-page & cross-page broken sentences with orphan-quote safeguard, splits glued dialogue+narration, and outputs clean source TXT + GalTransl JSONs.",
    lblGtSource: "OCR Input (ocr_pages.json / raw .txt / folder)",
    lblJpTxt: "Clean Source TXT",
    lblGtJsonDir: "GalTransl JSON Output Dir",
    lblManifest: "Manifest Path",
    lblMergeLog: "Merge Audit Log Path",
    lblMaxParas: "Max Paragraphs per File (--max-paras)",
    lblMaxMergeLines: "Max Merge Cap (--max-merge-lines)",
    lblChapterRegex: "Chapter Split Regex (optional)",
    phChapterRegex: "Optional custom chapter regex",
    chkCrossOnly: "Cross-page merge only",
    chkNoSplit: "Do not split glued dialogue",
    chkKeepIndent: "Keep leading full-width indent",
    chkKeepPgNum: "Keep numeric page-number lines",
    btnRunToGt: "Clean & Build JSONs",
    btnCopyDictPrompt: "Copy Glossary Prompt",
    gtFilesTitle: "Inspect & Edit (Audit Log / Dict / GalTransl Config)",
    gtFilesDesc: "View merge_audit.log, edit galtransl_config.yaml, browse any workspace directory, or paste your tab-separated GPT dictionary file.",
    btnLoadMergeLog: "Audit Log",
    btnLoadJpClean: "Clean Source TXT",
    btnLoadProjConfig: "Project config.yaml",
    btnLoadConfig: "Template galtransl_config.yaml",
    btnLoadDict: "GPT Dictionary",
    btnBrowseDir: "Browse Dir",
    btnParentDir: "Up",
    btnCurWorkDir: "Current Work",
    btnCurGtDir: "Current GalTransl",
    btnWorkspaceRoot: "Root",
    lblCurrentFile: "Active File Path",
    btnSaveAux: "Save Active File",
    btnDownloadFile: "Download File",
    recTitle: "Stage 3: Reconstruct TXT / EPUB from GalTransl Output",
    recDesc: "Reads translated gt_output JSONs in manifest order, restores illustration anchors & indentation, and warns on untranslated source remnants.",
    lblGtOutDir: "GalTransl Output Dir (--gt-output-dir)",
    lblGtInDirOpt: "Original Input Dir (for bilingual)",
    lblBookTitle: "Book Title (--title, default filename)",
    phBookTitle: "Book title",
    lblAuthor: "Author (--author)",
    lblQuoteStyle: "Quote Style (--quote-style)",
    optQuoteKeep: "Keep 「」『』",
    optQuoteCn: "Convert to “”‘’",
    lblTxtOut: "Translated TXT (auto = work/<title>.txt)",
    lblBiOut: "Bilingual TXT (blank = skip)",
    lblEpubOut: "EPUB 3 Output (auto = work/<title>.epub)",
    lblImgDirCov: "Images / Cover Dir (--images-dir)",
    lblCoverOpt: "Custom Cover Path (blank = 1st image)",
    chkNoIndent: "No paragraph indent",
    chkNoBlank: "No blank lines",
    btnRunReconstruct: "Reconstruct TXT & EPUB",
    downloadsTitle: "Generated Outputs (TXT / EPUB)",
    downloadsDesc: "Click Download to save reconstructed TXT or Google Play Books compatible EPUB 3 files.",
    epubEditorTitle: "Translated TXT Proofreading Editor",
    epubEditorDesc: "Fix typos directly or add `## Chapter Title` markers, save, and rebuild EPUB 3 in one second.",
    lblTargetTxt: "Target Translated TXT",
    btnLoadTxt: "Load",
    phSearchTxt: "Search keyword in text...",
    defaultHeadingPlaceholder: "New Chapter Title",
    btnFindNext: "Find Next",
    btnJumpLine: "Go Line",
    btnSaveTxt: "Save TXT (Ctrl+S)",
    btnInsertHeading: "Insert ## Heading at Cursor Line",
    btnPrevWin: "⬅ Prev Page",
    btnNextWin: "Next Page ➡",
    optWin500: "500 lines/page (Fast)",
    optWin1500: "1500 lines/page",
    optWinAll: "Load Full File",
    tocTitle: "TOC Mapping & EPUB 3 Builder",
    tocDesc: "Matches the book's leading printed TOC to body chapters (or splits on `## Heading`), with optional annotated TXT export.",
    lblEpubOutPath: "Output EPUB (blank=<title>.epub)",
    lblAnnotatePath: "Annotated TXT Output (--annotate)",
    lblImgCompress: "EPUB Image Compression (--image-compress)",
    optImgCompressJpeg: "Convert PNG to JPEG (Recommended, ~90% smaller)",
    optImgCompressPng: "Optimize PNG (Keep PNG format)",
    optImgCompressOff: "Off (Embed Raw Original)",
    lblImgQuality: "JPEG Quality (--image-quality, 40-98)",
    lblImgMaxDim: "Max Image Edge px (--image-max-dim, 0=original)",
    chkShortHeadings: "Detect short standalone headings (--detect-short-headings)",
    chkDropToc: "Drop printed TOC from body (--drop-printed-toc)",
    chkNoAutoToc: "Only split on # / ## (--no-auto-toc)",
    btnInspectToc: "Inspect Chapters & TOC",
    btnAnnotateTxt: "Generate ## Annotated TXT",
    btnBuildEpub: "Build EPUB 3",
    tocPreviewTitle: "Detected Chapters & Unmatched TOC Items",
    tocSummaryEmpty: "Click 'Inspect Chapters & TOC' above; click any table row to jump the editor to that line.",
    lblUnmatchedHint: "Unmatched printed TOC titles (click to search in editor & copy '## Title'):",
    thLine: "Line",
    thTitle: "Chapter Title",
    thSource: "Source",
    thBlocks: "Blocks",
    src_explicit_md: "Manual ##",
    src_printed_toc: "Printed TOC",
    src_std_regex: "Chapter Regex",
    src_custom_regex: "Custom Regex",
    src_short_heading: "Short Heading",
    src_printed_toc_block: "TOC Page",
    src_frontispiece: "Frontispiece",
    src_fallback_title: "Book Title",
    src_default: "Auto",
    consoleTitle: "Live Console Output",
    btnStopShort: "Stop Task",
    btnClearLog: "Clear View",
    btnDownload: "Download",
    txtGroupActive: (name) => `★ Active: ${name}`,
    txtGroupOther: "Other Path",
    txtRoleReviewed: "Reviewed",
    txtRoleTranslated: "Translated",
    txtRoleAnnotated: "Annotated",
    txtRoleBilingual: "Bilingual",
    txtRoleSource: "Source",
    msgSaved: "Saved!",
    msgLoaded: "Loaded.",
    msgCopiedPrompt: "Copied glossary extraction prompt to clipboard.",
    msgTaskStarted: "Task started.",
    msgNotFoundSearch: "Keyword not found.",
    msgSyncedWorkDir: (w) => `Auto-synced downstream paths for work dir: ${w}`,
    msgProjSaved: (n) => `Project "${n}" saved & initialized!`,
    msgProjSavedInherited: (n, action, added) =>
      action === "copied"
        ? `Project "${n}" saved; copied ${added} glossary entries!`
        : action === "merged"
          ? `Project "${n}" saved; merged ${added} new glossary entries!`
          : `Project "${n}" saved (same glossary file; shared).`,
    msgProjSwitched: (n) => `Switched to "${n}"; all stage paths synced.`,
    msgProjInited: "Missing project folders/files initialized.",
    msgProjScanned: (c) => c > 0 ? `Scan complete: added ${c} project(s).` : "No new work directories found.",
    msgProjRemoved: "Removed from project list (files on disk kept).",
    msgNotTextFile: "Not a text file; cannot open in editor.",
    msgFallbackConfig: "Project config.yaml not found; loaded template galtransl_config.yaml.",
    msgTocStats: (c, p, m) => `Detected ${c} chapters | Printed TOC items: ${p}, Matched in body: ${m}.`,
    msgJumpSearch: (t) => `Searched "${t}" in editor and copied "## ${t}" to clipboard.`,
    msgSyncedOcrEndpoint: "Synced Local LLM URL from Stage 2 OCR.",
    msgFetchedLocalModels: (n, preview) => `Fetched ${n} local model(s): ${preview}`,
    msgNoLocalModels: "No models returned by the local endpoint.",
    msgFetchedGeminiModels: (n, preview) => `Fetched ${n} Gemini model(s): ${preview}`,
    msgNoGeminiModels: "No models returned by the Gemini API.",
    tabImages: "6. Image Workbench",
    wbTitle: "Image Workbench & Interactive Cropper",
    wbDesc: "Browse screenshots and cropped illustrations, drag-crop regions on canvas into work/illustrations/, and manage illustration tags inside the translated TXT.",
    btnWbRefresh: "Refresh Workbench",
    lblWbImagesDir: "Screenshots Dir (images_dir)",
    lblWbWorkDir: "Work Dir (work_dir)",
    lblWbTxtPath: "Target Translated TXT",
    phWbTxtPath: "work/book_zh.txt",
    wbStatsSummary: (s, c, n) => `Screenshots ${s} | Cropped ${c} | TXT Tags ${n}`,
    wbBadgeCropped: "cropped",
    btnWbFilterAll: "All Screenshots",
    btnWbFilterCropped: "Cropped",
    btnWbFilterUsed: "Used in TXT",
    phWbSearch: "Filter by filename...",
    wbPlacementsTitle: "TXT Illustration Tags",
    wbCropTitle: "Interactive Image Cropper",
    btnPresetFull: "Full",
    btnPresetLeft: "Left Half",
    btnPresetRight: "Right Half",
    btnPresetTrim: "Trim Margins",
    btnPresetReset: "Reset",
    lblWbCropOutName: "Save Cropped Filename (to work/illustrations/)",
    btnSaveCrop: "Save Crop",
    wbInsertTitle: "Insert Image into Translated TXT",
    lblWbInsertPage: "Target Image Filename",
    lblWbInsertPos: "Insertion Position",
    optWbPosTop: "Beginning of File (Frontispiece)",
    optWbPosLine: "After Line Number",
    optWbPosQuery: "After Matching Paragraph",
    lblWbInsertLine: "Line Number (insert after this line, 1-based)",
    lblWbInsertQuery: "Search Text (insert after first matching line)",
    phWbInsertQuery: "Enter a snippet from the TXT...",
    btnInsertIllustTxt: "Insert Illustration Tag into TXT",
    msgWbCropSaved: (name, method) => `Saved cropped illustration: ${name} (${method})`,
    msgWbCropDeleted: (name) => `Deleted cropped file: ${name}`,
    msgWbTxtUpdated: (line) => `Updated TXT illustration tag (line ${line})`,
    msgWbSelectFirst: "Please select an image from the gallery first",
    wbCropSourceBtn: "Crop",
    wbReplaceBtn: "Replace w/ Selected",
    wbDeleteBtn: "Delete",
    wbJumpEditorBtn: "Open in Editor",
    wbMissingFileBadge: "Missing",
    btnWbFilterManifest: "Illustrations",
    btnWbZoomFit: "Fit",
    btnWbUndo: "Undo",
    btnWbRedo: "Redo",
    btnWbOpenSource: "Re-crop Source",
    btnWbLightbox: "Lightbox",
    btnPresetAutoTrim: "Auto-Trim Borders",
    btnPresetManifestBbox: "Manifest BBox",
    lblWbAspect: "Aspect",
    optAspectFree: "Free",
    btnWbSetCover: "Set as Cover",
    btnSaveAndInsertCrop: "Save & Insert TXT",
    wbShortcutsLabel: "Shortcuts:",
    wbKeyNav: "Nav",
    wbKeyTrim: "Auto-Trim",
    wbKeyRot: "Rotate",
    wbKeySave: "Save",
    wbKeyUndo: "Undo",
    wbKeyReset: "Reset",
    btnWbSearchTxt: "Preview Matches",
    wbInsertHereBtn: "Insert Here",
    wbUseLineBtn: "Use Line",
    msgWbAutoTrimDone: "Auto-trimmed uniform margins.",
    msgWbAutoTrimNoop: "No uniform outer borders detected to trim.",
    msgWbCoverSet: (name) => `Set "${name}" as book cover (synced to Stages 4 & 5).`,
    msgWbSearchNone: "No matching paragraphs found in TXT.",
    msgWbSearchCount: (shown, total) => `Found ${total} match(es) (showing ${shown}). Click to insert or select line:`,
    btnCopyLog: "Copy Logs",
    btnConsoleExpand: "Tall View",
    btnConsoleShrink: "Normal Height",
    btnConsoleCollapse: "Collapse",
    btnConsoleShow: "Expand",
    msgLogCopied: "Console logs copied to clipboard.",
    msgThemeDark: "Switched to Dark Theme",
    msgThemeLight: "Switched to Light Theme",
  }
};

let currentLang = localStorage.getItem("bw_gui_lang") || "zh";
let currentTheme = localStorage.getItem("bw_gui_theme") || "dark";
let consoleCollapsed = localStorage.getItem("bw_gui_console_collapsed") === "1";
let consoleTall = localStorage.getItem("bw_gui_console_tall") === "1";

function applyTheme(theme, opts = {}) {
  currentTheme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = currentTheme;
  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.textContent = currentTheme === "dark" ? "☀️" : "🌙";
    btn.title = currentTheme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme";
  }
  if (typeof wbCropImg !== "undefined" && !wbCropImg && typeof drawWbCropCanvas === "function") {
    drawWbCropCanvas();
  }
  if (!opts.silent) {
    try { localStorage.setItem("bw_gui_theme", currentTheme); } catch {}
    showToast(t(currentTheme === "dark" ? "msgThemeDark" : "msgThemeLight"));
  }
}

function toggleTheme() {
  applyTheme(currentTheme === "dark" ? "light" : "dark");
}

function applyConsoleState() {
  const card = document.getElementById("consoleCard");
  const box = document.getElementById("consoleBox");
  const toggleBtn = document.getElementById("btnConsoleToggle");
  const tallBtn = document.getElementById("btnConsoleTall");
  if (card) card.classList.toggle("collapsed", consoleCollapsed);
  if (box) box.classList.toggle("tall", consoleTall);
  if (toggleBtn) toggleBtn.textContent = t(consoleCollapsed ? "btnConsoleShow" : "btnConsoleCollapse");
  if (tallBtn) tallBtn.textContent = t(consoleTall ? "btnConsoleShrink" : "btnConsoleExpand");
}

function toggleConsoleCollapse(forceExpand = false) {
  consoleCollapsed = forceExpand ? false : !consoleCollapsed;
  try { localStorage.setItem("bw_gui_console_collapsed", consoleCollapsed ? "1" : "0"); } catch {}
  applyConsoleState();
}

function toggleConsoleTall() {
  consoleTall = !consoleTall;
  if (consoleTall && consoleCollapsed) consoleCollapsed = false;
  try {
    localStorage.setItem("bw_gui_console_tall", consoleTall ? "1" : "0");
    localStorage.setItem("bw_gui_console_collapsed", consoleCollapsed ? "1" : "0");
  } catch {}
  applyConsoleState();
}

function focusConsolePanel() {
  toggleConsoleCollapse(true);
  const card = document.getElementById("consoleCard");
  if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function copyConsoleLogs() {
  const box = document.getElementById("consoleBox");
  const text = box ? box.textContent : "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showToast(t("msgLogCopied"), "ok");
  } catch {
    showToast(t("msgLogCopied"));
  }
}
let logCursor = 0;
let consoleClearedOffset = 0;
let lastSearchPos = 0;
let editorDirty = false;
let latestAssets = null;
let initialProjectApplied = false;
let lastJobStatus = "idle";
let epFullLines = [];
let epWinStart = 0;
let epWinCount = 0;
let currentBrowseDir = ".";
let currentBrowseParent = "";
let projEditedFlags = { img: false, work: false, gt: false, series_dir: false, dict: false, author: false };
let detectedBrowsers = [];
let latestCdpStatus = null;

function t(key, ...args) {
  const dict = I18N[currentLang] || I18N.zh;
  const val = dict[key] ?? I18N.zh[key] ?? key;
  return typeof val === "function" ? val(...args) : val;
}

function applyI18n() {
  document.documentElement.lang = currentLang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach(el => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-ph]").forEach(el => {
    el.placeholder = t(el.dataset.i18nPh);
  });
  document.getElementById("langToggleBtn").textContent = currentLang === "zh" ? "English" : "中文";
  const dirSel = document.getElementById("cap_direction");
  if (dirSel) {
    dirSel.querySelectorAll("option").forEach(opt => {
      if (opt.dataset.i18n) opt.textContent = t(opt.dataset.i18n);
    });
  }
  onProviderChange();
  renderBrowserSelect();
  if (latestCdpStatus) renderCdpStatus(latestCdpStatus);
  if (latestAssets) renderAssets(latestAssets);
  if (wbData) {
    renderWbGallery(true);
    renderWbPlacements();
  }
  if (typeof wbZoom !== "undefined" && wbZoom === "fit" && typeof setWbZoom === "function") {
    setWbZoom("fit");
  }
  applyConsoleState();
}

function toggleLang() {
  currentLang = currentLang === "zh" ? "en" : "zh";
  localStorage.setItem("bw_gui_lang", currentLang);
  applyI18n();
}

function switchWorkflowMode(mode, opts = {}) {
  const m = (mode === "galgame") ? "galgame" : "novel";
  const hiddenEl = document.getElementById("workflow_mode");
  if (hiddenEl) hiddenEl.value = m;
  const btnN = document.getElementById("btnModeNovel");
  const btnG = document.getElementById("btnModeGalgame");
  if (btnN) btnN.classList.toggle("active", m === "novel");
  if (btnG) btnG.classList.toggle("active", m === "galgame");

  document.querySelectorAll(".tab-btn[data-wf]").forEach(btn => {
    const wf = btn.dataset.wf;
    const show = (wf === "both" || wf === m);
    btn.style.display = show ? "" : "none";
  });

  const batchTabBtn = document.querySelector('.tab-btn[data-tab="tab-batch"]');
  if (batchTabBtn) {
    batchTabBtn.textContent = t(m === "galgame" ? "tabBatchEngine" : "tabBatch");
  }

  const activeBtn = document.querySelector(".tab-btn.active");
  if (!activeBtn || activeBtn.style.display === "none") {
    switchTab(m === "galgame" ? "tab-galgame" : "tab-galtransl");
  }
  updateGalEngineSummary();
  if (!opts.silent) {
    saveGuiSettingsDebounced();
  }
}

function syncTokenSavingOpt(key, checked, opts = {}) {
  const pairs = {
    skip_punct: ["batch_skip_punct", "gal_skip_punct"],
    pack_small: ["batch_pack_small", "gal_pack_small"],
    compact_glossary: ["batch_compact_glossary", "gal_compact_glossary"],
    translate_names: ["batch_translate_names", "gal_translate_names"],
  };
  const ids = pairs[key] || [];
  ids.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.checked = Boolean(checked);
  });
  if (!opts.silent) {
    saveGuiSettingsDebounced();
  }
}

function updateGalEngineSummary() {
  const el = document.getElementById("galEngineSummary");
  if (!el) return;
  const p = document.getElementById("batch_provider")?.value || "gemini";
  const src = document.getElementById("batch_source_lang")?.value || "auto";
  const dst = document.getElementById("batch_target_lang")?.value || "zh-CN";
  if (p === "local") {
    const model = document.getElementById("local_model")?.value || "qwen4-35b-a3b";
    const think = document.getElementById("local_thinking")?.value || "off";
    const workers = document.getElementById("local_workers")?.value || "4";
    el.textContent = `Local LLM · ${model} · thinking=${think} · workers=${workers} · ${src} -> ${dst}`;
  } else {
    const model = document.getElementById("batch_model")?.value || "gemini-4-helium";
    const think = document.getElementById("batch_thinking")?.value || "low";
    el.textContent = `Gemini Batch · ${model} · thinking=${think} · ${src} -> ${dst}`;
  }
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tabId));
  if (tabId === "tab-capture") {
    checkCdpStatus(false);
  }
  if (tabId === "tab-images") {
    refreshImageWorkbench();
  }
}

function showToast(msg, kind = "info") {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.className = "toast show" + (kind === "ok" ? " ok" : kind === "error" ? " error" : "");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.classList.remove("show"); }, 3000);
}

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

async function apiPost(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function syncPick(selectId, inputId) {
  const sel = document.getElementById(selectId);
  if (sel.value) {
    const inp = document.getElementById(inputId);
    inp.value = sel.value;
    inp.dispatchEvent(new Event("change"));
  }
}

function syncTxtPick() {
  const sel = document.getElementById("ep_txt_pick");
  if (sel.value) {
    document.getElementById("ep_input_txt").value = sel.value;
    loadEpubTxt();
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function naturalCompare(a, b) {
  return String(a || "").localeCompare(String(b || ""), undefined, { numeric: true, sensitivity: "base" });
}

function getTxtRoleBadge(role) {
  if (role === "reviewed") return `[${t("txtRoleReviewed")}]`;
  if (role === "annotated") return `[${t("txtRoleAnnotated")}]`;
  if (role === "bilingual") return `[${t("txtRoleBilingual")}]`;
  if (role === "source") return `[${t("txtRoleSource")}]`;
  return `[${t("txtRoleTranslated")}]`;
}

function renderTxtPickers(assets, activeProjOverride = null) {
  const allTxt = Array.isArray(assets?.txt_files) ? assets.txt_files : [];
  const projects = Array.isArray(assets?.projects) ? assets.projects : [];
  const activeProj = activeProjOverride ||
    projects.find(p => p.id === assets?.active_project_id) ||
    projects[0] ||
    null;
  const activeWorkDir = String(activeProj?.work_dir || "").trim().replace(/\\/g, "/").replace(/\/+$/, "");

  const primaryTxt = allTxt.filter(f => {
    if (typeof f.is_primary === "boolean") return f.is_primary;
    const n = String(f.name || "").toLowerCase();
    return n !== "book_jp_clean.txt" && !n.endsWith("_bilingual.txt") && n !== "requirements.txt";
  });

  const pickerSpecs = [
    { selectId: "ep_txt_pick", inputId: "ep_input_txt", preferReviewed: true },
    { selectId: "rev_txt_pick", inputId: "rev_input_txt", preferReviewed: false },
    { selectId: "wb_txt_pick", inputId: "wb_txt_path", preferReviewed: true },
  ];

  const sortForPicker = (items, preferReviewed) => {
    const rank = (role) => {
      if (preferReviewed) {
        return role === "reviewed" ? 0 : role === "translated" ? 1 : role === "annotated" ? 2 : 3;
      }
      return role === "translated" ? 0 : role === "reviewed" ? 1 : role === "annotated" ? 2 : 3;
    };
    return [...items].sort((a, b) =>
      naturalCompare(a.base_stem || a.name, b.base_stem || b.name) ||
      (rank(a.role) - rank(b.role)) ||
      naturalCompare(a.path, b.path)
    );
  };

  const renderOptions = (items) => {
    const nameCounts = new Map();
    items.forEach(f => nameCounts.set(f.name, (nameCounts.get(f.name) || 0) + 1));
    return items.map(f => {
      const badge = getTxtRoleBadge(f.role || "translated");
      const disambig = (nameCounts.get(f.name) || 0) > 1
        ? ` · ${f.volume || f.work_dir || ""}`
        : "";
      const label = `${badge} ${f.name}${disambig} (${formatBytes(f.size)})`;
      return `<option value="${escHtml(f.path)}" title="${escHtml(f.path)}">${escHtml(label)}</option>`;
    }).join("");
  };

  pickerSpecs.forEach(({ selectId, inputId, preferReviewed }) => {
    const txtSel = document.getElementById(selectId);
    if (!txtSel) return;
    const inp = document.getElementById(inputId);
    const desiredVal = String((inp && inp.value) || txtSel.value || "").trim();

    const activeItems = [];
    const grouped = new Map();
    primaryTxt.forEach(f => {
      const fWork = String(f.work_dir || extractParentDir(f.path)).replace(/\\/g, "/").replace(/\/+$/, "");
      if (activeWorkDir && fWork === activeWorkDir) {
        activeItems.push(f);
        return;
      }
      const gKey = String(f.group || fWork || "work");
      if (!grouped.has(gKey)) grouped.set(gKey, []);
      grouped.get(gKey).push(f);
    });

    const parts = [`<option value="">--</option>`];
    const includedPaths = new Set();

    if (activeItems.length) {
      const sortedActive = sortForPicker(activeItems, preferReviewed);
      sortedActive.forEach(f => includedPaths.add(f.path));
      const groupLabel = t("txtGroupActive", activeProj?.name || activeWorkDir);
      parts.push(`<optgroup label="${escHtml(groupLabel)}">${renderOptions(sortedActive)}</optgroup>`);
    }

    Array.from(grouped.keys()).sort((a, b) => {
      const aSeries = grouped.get(a).some(f => String(f.path || "").startsWith("series/")) ? 0 : 1;
      const bSeries = grouped.get(b).some(f => String(f.path || "").startsWith("series/")) ? 0 : 1;
      if (aSeries !== bSeries) return aSeries - bSeries;
      return naturalCompare(a, b);
    }).forEach(gKey => {
      const sortedItems = sortForPicker(grouped.get(gKey), preferReviewed);
      sortedItems.forEach(f => includedPaths.add(f.path));
      parts.push(`<optgroup label="${escHtml(gKey)}">${renderOptions(sortedItems)}</optgroup>`);
    });

    if (desiredVal && !includedPaths.has(desiredVal)) {
      const matchedExtra = allTxt.find(f => f.path === desiredVal);
      if (matchedExtra) {
        parts.push(`<optgroup label="${escHtml(t("txtGroupOther"))}">${renderOptions([matchedExtra])}</optgroup>`);
        includedPaths.add(desiredVal);
      }
    }

    txtSel.innerHTML = parts.join("");
    txtSel.value = includedPaths.has(desiredVal) ? desiredVal : "";
  });
}

function renderAssets(assets) {
  latestAssets = assets;
  document.getElementById("wsSubtitle").textContent =
    `${assets.pipeline_dir}  |  gt_input: ${assets.gt_input_count}  |  gt_output: ${assets.gt_output_count}`;

  const imgSelectIds = ["proj_img_pick", "ocr_dir_pick", "rec_img_pick", "ep_img_pick", "wb_img_pick"];
  imgSelectIds.forEach(sid => {
    const sel = document.getElementById(sid);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = `<option value="">--</option>` + assets.image_dirs.map(
      d => `<option value="${escHtml(d.path)}">${escHtml(d.name)} (${d.count})</option>`
    ).join("");
    if (prev) sel.value = prev;
  });

  renderProjects(assets.projects || [], assets.active_project_id || "");
  if (!initialProjectApplied && assets.projects && assets.projects.length) {
    initialProjectApplied = true;
    const activeProj = assets.projects.find(p => p.id === assets.active_project_id) || assets.projects[0];
    if (activeProj) applyProjectToForms(activeProj, { silent: true });
  }
  renderTxtPickers(assets);

  const box = document.getElementById("assetsBox");
  const activeProj = (assets.projects || []).find(p => p.id === assets.active_project_id) || (assets.projects || [])[0] || null;
  const activeWorkDir = String(activeProj?.work_dir || "").trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const isInActive = (f) => {
    const wd = String(f.work_dir || extractParentDir(f.path)).replace(/\\/g, "/").replace(/\/+$/, "");
    return Boolean(activeWorkDir && wd === activeWorkDir);
  };
  const visibleTxts = (assets.txt_files || []).filter(f => f.role !== "source");
  const allDownloads = [
    ...assets.epub_files.map(f => ({ ...f, kind: "EPUB" })),
    ...visibleTxts.map(f => ({ ...f, kind: "TXT" })),
  ].sort((a, b) => {
    const aAct = isInActive(a) ? 0 : 1;
    const bAct = isInActive(b) ? 0 : 1;
    if (aAct !== bAct) return aAct - bAct;
    const aKind = a.kind === "EPUB" ? 0 : 1;
    const bKind = b.kind === "EPUB" ? 0 : 1;
    if (aKind !== bKind) return aKind - bKind;
    return naturalCompare(a.path, b.path);
  });
  if (!allDownloads.length) {
    box.innerHTML = `<div class="muted">--</div>`;
    return;
  }
  box.innerHTML = allDownloads.map(f => `
    <div class="file-row">
      <div>
        <strong>[${f.kind}] ${escHtml(f.name)}</strong>
        <div class="file-meta">${escHtml(f.path)} · ${formatBytes(f.size)}</div>
      </div>
      <a class="btn sm primary" style="text-decoration:none;" href="/api/download?path=${encodeURIComponent(f.path)}">${t("btnDownload")}</a>
    </div>
  `).join("");
}

function extractParentDir(filePath) {
  const s = String(filePath || "").trim().replace(/\\/g, "/");
  const idx = s.lastIndexOf("/");
  return idx > 0 ? s.slice(0, idx) : "";
}

function derivePathsFromWorkDir(workDir) {
  const clean = String(workDir || "work").trim().replace(/\\/g, "/").replace(/\/+$/, "") || "work";
  const parts = clean.split("/");
  const base = parts[parts.length - 1] || "work";
  const parent = parts.length > 1 ? parts.slice(0, -1).join("/") : "";
  let gtDir = "translation";
  if (base === "work") {
    gtDir = parent ? `${parent}/translation` : "translation";
  } else if (base.startsWith("work_")) {
    gtDir = parent ? `${parent}/translation_${base.slice(5)}` : ("translation_" + base.slice(5));
  } else if (/^work\d+$/.test(base)) {
    gtDir = parent ? `${parent}/translation${base.slice(4)}` : ("translation" + base.slice(4));
  } else {
    gtDir = clean + "/translation";
  }
  return { workDir: clean, gtDir };
}

function getCurrentGtDir() {
  const gtIn = document.getElementById("gt_json_dir").value.trim().replace(/\\/g, "/");
  return extractParentDir(gtIn) || "translation";
}

function getCurrentWorkDir() {
  return extractParentDir(document.getElementById("gt_manifest").value) ||
    extractParentDir(document.getElementById("ocr_output").value) ||
    "work";
}

function syncPipelineWorkDir(newWorkDir, opts = {}) {
  const derived = derivePathsFromWorkDir(newWorkDir);
  const workDir = derived.workDir;
  const gtDir = (opts.gtDirOverride || derived.gtDir).replace(/[/\\]+$/, "");
  const inSub = opts.inputSubdir || "input";
  const outSub = opts.outputSubdir || "output";
  const ocrPath = opts.ocrOutputPath || `${workDir}/ocr_pages.json`;

  if (opts.source !== "ocr_output") {
    document.getElementById("ocr_output").value = ocrPath;
  }
  if (opts.source !== "gt_input") {
    document.getElementById("gt_input").value = ocrPath;
  }
  document.getElementById("gt_jp_txt").value = `${workDir}/book_jp_clean.txt`;
  document.getElementById("gt_json_dir").value = `${gtDir}/${inSub}`;
  document.getElementById("gt_manifest").value = `${workDir}/manifest.json`;
  document.getElementById("gt_merge_log").value = `${workDir}/merge_audit.log`;
  document.getElementById("batch_gt_in").value = `${gtDir}/${inSub}`;
  document.getElementById("batch_gt_out").value = `${gtDir}/${outSub}`;
  const dictPath = String(opts.dictFileOverride || "").trim() || `${gtDir}/项目GPT字典.txt`;
  document.getElementById("batch_dict").value = dictPath;
  document.getElementById("batch_state").value = `${workDir}/batch_state.json`;
  const galGendicEl = document.getElementById("gal_gendic_json");
  if (galGendicEl) galGendicEl.value = `${gtDir}/${inSub}`;
  const galGtInEl = document.getElementById("gal_gt_in");
  if (galGtInEl) galGtInEl.value = `${gtDir}/${inSub}`;
  const galGtOutEl = document.getElementById("gal_gt_out");
  if (galGtOutEl) galGtOutEl.value = `${gtDir}/${outSub}`;
  const galDictEl = document.getElementById("gal_dict");
  if (galDictEl) galDictEl.value = dictPath;
  const galStateEl = document.getElementById("gal_state");
  if (galStateEl) galStateEl.value = `${workDir}/gal_batch_state.json`;
  const galAuxEl = document.getElementById("gal_aux_path");
  if (galAuxEl) galAuxEl.value = dictPath;
  document.getElementById("rev_report_log").value = `${workDir}/review_audit.log`;
  document.getElementById("rev_state").value = `${workDir}/review_batch_state.json`;
  document.getElementById("rec_gt_out").value = `${gtDir}/${outSub}`;
  document.getElementById("rec_gt_in").value = `${gtDir}/${inSub}`;
  document.getElementById("rec_manifest").value = `${workDir}/manifest.json`;
  document.getElementById("ep_output").value = `${workDir}/`;
  document.getElementById("ep_annotate").value = `${workDir}/book_annotated.txt`;
  document.getElementById("aux_file_path").value = `${workDir}/merge_audit.log`;
  const wbWorkEl = document.getElementById("wb_work_dir");
  if (wbWorkEl) wbWorkEl.value = workDir;

  if (!opts.silent) {
    showToast(t("msgSyncedWorkDir", workDir));
  }
}

function syncImagesDir(newImgDir, sourceId) {
  const val = String(newImgDir || "").trim();
  if (!val) return;
  ["cap_output_dir", "ocr_input_dir", "rec_images_dir", "ep_images_dir", "wb_images_dir"].forEach(id => {
    if (id !== sourceId) document.getElementById(id).value = val;
  });
}

function applyProjectToForms(proj, opts = {}) {
  if (!proj) return;
  const resolvedSeriesDict = proj.series_dir
    ? `${String(proj.series_dir).replace(/[/\\]+$/, "")}/系列GPT字典.txt`
    : "";
  syncPipelineWorkDir(proj.work_dir || "work", {
    gtDirOverride: proj.galtransl_dir || "",
    inputSubdir: (proj.stats && proj.stats.input_subdir) || "input",
    outputSubdir: (proj.stats && proj.stats.output_subdir) || "output",
    dictFileOverride: proj.dict_file || resolvedSeriesDict,
    silent: true,
  });
  syncImagesDir(proj.images_dir || "../output", "");
  document.getElementById("rec_title").value = proj.name || "";
  document.getElementById("ep_title").value = proj.name || "";
  document.getElementById("rec_author").value = proj.author || "Unknown";
  document.getElementById("ep_author").value = proj.author || "Unknown";
  document.getElementById("rec_cover").value = proj.cover || "";
  document.getElementById("ep_cover").value = proj.cover || "";

  const workPrefix = (proj.work_dir || "work").replace(/[/\\]+$/, "") + "/";
  let matchedTxt = "";
  let matchedReviewedTxt = "";
  if (latestAssets && Array.isArray(latestAssets.txt_files)) {
    const candidates = latestAssets.txt_files.filter(f => f.path.startsWith(workPrefix) && f.role !== "source");
    const exact = candidates.find(f => f.name === `${proj.name}.txt`);
    const revExact = candidates.find(f => f.name === `${proj.name}_reviewed.txt`) || candidates.find(f => f.role === "reviewed");
    const normal = candidates.find(f => f.role === "translated") || candidates.find(
      f => !["book_jp_clean.txt", "book_annotated.txt"].includes(f.name) && !f.name.endsWith("_bilingual.txt") && !f.name.endsWith("_reviewed.txt")
    );
    matchedTxt = (exact || normal || candidates[0] || {}).path || "";
    matchedReviewedTxt = (revExact || {}).path || "";
  }
  const resolvedTxt = matchedTxt || `${workPrefix}${proj.name || "book"}.txt`;
  document.getElementById("ep_input_txt").value = matchedReviewedTxt || resolvedTxt;
  document.getElementById("rev_input_txt").value = resolvedTxt;
  const wbTxtEl = document.getElementById("wb_txt_path");
  if (wbTxtEl) wbTxtEl.value = matchedReviewedTxt || resolvedTxt;
  if (latestAssets) renderTxtPickers(latestAssets, proj);
  if (proj.stats && latestAssets) {
    document.getElementById("wsSubtitle").textContent =
      `[${proj.name}]  work: ${proj.work_dir}  |  gt_input: ${proj.stats.gt_input_count}  |  gt_output: ${proj.stats.gt_output_count}`;
  }
  if (!opts.silent) {
    showToast(t("msgProjSwitched", proj.name || proj.id));
  }
}

function renderProjects(projects, activeId) {
  const sel = document.getElementById("activeProjectSelect");
  if (sel) {
    sel.innerHTML = projects.map(
      p => `<option value="${escHtml(p.id)}">${p.series ? `[${escHtml(p.series)}] ` : ""}${escHtml(p.name)} (${escHtml(p.work_dir)})</option>`
    ).join("");
    if (activeId) sel.value = activeId;
  }

  const seriesPick = document.getElementById("proj_series_pick");
  if (seriesPick) {
    const prevSeries = seriesPick.value;
    const seenSeries = new Map();
    projects.forEach(p => {
      const sName = String(p.series || "").trim();
      const sDir = String(p.series_dir || "").trim().replace(/\\/g, "/");
      if (!sName && !sDir) return;
      const key = sDir || sName;
      const pAuthor = String(p.author || "").trim();
      const validAuthor = pAuthor && pAuthor.toLowerCase() !== "unknown" ? pAuthor : "";
      if (!seenSeries.has(key)) {
        seenSeries.set(key, {
          series: sName || sDir.split("/").pop() || sDir,
          series_dir: sDir,
          author: validAuthor,
        });
      } else if (!seenSeries.get(key).author && validAuthor) {
        seenSeries.get(key).author = validAuthor;
      }
    });
    const opts = [`<option value="">${escHtml(t("optProjSeriesPickNone"))}</option>`];
    seenSeries.forEach((info, key) => {
      const label = info.series_dir ? `${info.series} (${info.series_dir})` : info.series;
      opts.push(
        `<option value="${escHtml(key)}" data-series="${escHtml(info.series)}" data-dir="${escHtml(info.series_dir)}" data-author="${escHtml(info.author)}">${escHtml(label)}</option>`
      );
    });
    seriesPick.innerHTML = opts.join("");
    if (prevSeries) seriesPick.value = prevSeries;
  }

  const dictPick = document.getElementById("proj_dict_pick");
  if (dictPick) {
    const prevPick = dictPick.value;
    const seenDicts = new Set();
    const opts = [`<option value="">${escHtml(t("optProjDictPickNone"))}</option>`];
    projects.forEach(p => {
      const s = p.stats || {};
      const dPath = (p.dict_file || s.dict_resolved || `${(p.galtransl_dir || "translation").replace(/[/\\]+$/, "")}/项目GPT字典.txt`).trim();
      if (!dPath || seenDicts.has(dPath)) return;
      seenDicts.add(dPath);
      const cnt = s.dict_entries ? ` (${s.dict_entries})` : "";
      opts.push(`<option value="${escHtml(dPath)}">${escHtml(p.name)} — ${escHtml(dPath)}${cnt}</option>`);
    });
    dictPick.innerHTML = opts.join("");
    if (prevPick) dictPick.value = prevPick;
  }

  const inheritSel = document.getElementById("proj_inherit_dict");
  if (inheritSel) {
    const prevInherit = inheritSel.value;
    const opts = [`<option value="">${escHtml(t("optProjInheritNone"))}</option>`];
    projects.forEach(p => {
      const s = p.stats || {};
      if (!s.dict_exists) return;
      const cnt = s.dict_entries ? ` (${s.dict_entries})` : "";
      opts.push(`<option value="${escHtml(p.id)}">${escHtml(p.name)} [${escHtml(p.id)}]${cnt}</option>`);
    });
    inheritSel.innerHTML = opts.join("");
    if (prevInherit) inheritSel.value = prevInherit;
  }

  const box = document.getElementById("projectsListBox");
  if (!box) return;
  if (!projects.length) {
    box.innerHTML = `<div class="muted">--</div>`;
    return;
  }

  const renderCard = (p) => {
    const s = p.stats || {};
    const isActive = p.id === activeId;
    const pidArg = JSON.stringify(p.id).replace(/"/g, "&quot;");
    const dictMeta = p.dict_file ? ` · dict: ${escHtml(p.dict_file)}` : "";
    const dictChipParts = [];
    if (s.dict_shared) dictChipParts.push(t("badgeDictShared"));
    if (s.dict_entries > 0) dictChipParts.push(`${s.dict_entries}`);
    const dictChipText = s.dict_exists
      ? `✓${dictChipParts.length ? ` (${dictChipParts.join("·")})` : ""}`
      : (s.dict_shared ? `(${t("badgeDictShared")})` : "-");
    return `
      <div class="project-card ${isActive ? "active" : ""}">
        <div class="proj-head">
          <div>
            <strong>${escHtml(p.name)}</strong>
            <span class="muted">(${escHtml(p.id)})</span>
            ${isActive ? `<span class="proj-chip ok" style="margin-left:6px;">${escHtml(t("badgeActiveProj"))}</span>` : ""}
          </div>
          <div class="btn-row" style="margin-top:0;">
            <button class="btn sm primary" onclick="selectProject(${pidArg})">${escHtml(t("btnSwitchProj"))}</button>
            <button class="btn sm" onclick="editProjectInForm(${pidArg})">${escHtml(t("btnEditProj"))}</button>
            <button class="btn sm" onclick="initExistingProject(${pidArg})">${escHtml(t("btnInitProj"))}</button>
            <button class="btn sm danger" onclick="deleteProjectRecord(${pidArg})">${escHtml(t("btnRemoveProj"))}</button>
          </div>
        </div>
        <div class="proj-progress" title="IMG -> OCR -> Translate -> EPUB">
          <div class="proj-progress-seg ${s.images_count > 0 ? "done" : ""}"></div>
          <div class="proj-progress-seg ${s.ocr_exists ? "done" : ""}"></div>
          <div class="proj-progress-seg ${s.gt_input_count > 0 && s.gt_output_count >= s.gt_input_count ? "done" : (s.gt_output_count > 0 || s.gt_input_count > 0 ? "partial" : "")}"></div>
          <div class="proj-progress-seg ${s.epub_count > 0 ? "done" : (s.txt_count > 0 ? "partial" : "")}"></div>
        </div>
        <div class="file-meta">img: ${escHtml(p.images_dir)} · work: ${escHtml(p.work_dir)} · gt: ${escHtml(p.galtransl_dir)}${dictMeta}</div>
        <div class="proj-chips">
          <span class="proj-chip ${s.images_count > 0 ? "ok" : ""}">IMG: ${s.images_count || 0}</span>
          <span class="proj-chip ${s.ocr_exists ? "ok" : ""}">OCR JSON: ${s.ocr_exists ? "✓" : "-"}</span>
          <span class="proj-chip ${s.jp_clean_exists ? "ok" : ""}">JP TXT: ${s.jp_clean_exists ? "✓" : "-"}</span>
          <span class="proj-chip ${s.gt_input_count > 0 ? "ok" : ""}">gt_in: ${s.gt_input_count || 0}</span>
          <span class="proj-chip ${s.gt_output_count > 0 ? "ok" : ""}">gt_out: ${s.gt_output_count || 0}</span>
          <span class="proj-chip ${s.config_exists ? "ok" : ""}">config.yaml: ${s.config_exists ? "✓" : "-"}</span>
          <span class="proj-chip ${s.dict_exists ? "ok" : ""}">${escHtml(t("chipDictPrefix"))}: ${escHtml(dictChipText)}</span>
          <span class="proj-chip ${s.epub_count > 0 ? "ok" : ""}">EPUB: ${s.epub_count || 0}</span>
        </div>
      </div>
    `;
  };

  const hasAnySeries = projects.some(p => (p.series || "").trim() || (p.series_dir || "").trim());
  if (!hasAnySeries) {
    box.innerHTML = projects.map(renderCard).join("");
    return;
  }

  const seriesGroups = new Map();
  const standalone = [];
  projects.forEach(p => {
    const sName = String(p.series || "").trim();
    const sDir = String(p.series_dir || "").trim().replace(/\\/g, "/");
    if (!sName && !sDir) {
      standalone.push(p);
      return;
    }
    const key = sDir || sName;
    const pAuthor = String(p.author || "").trim();
    const validAuthor = pAuthor && pAuthor.toLowerCase() !== "unknown" ? pAuthor : "";
    if (!seriesGroups.has(key)) {
      seriesGroups.set(key, {
        series: sName || sDir.split("/").pop() || sDir,
        series_dir: sDir,
        author: validAuthor,
        items: [],
      });
    } else if (!seriesGroups.get(key).author && validAuthor) {
      seriesGroups.get(key).author = validAuthor;
    }
    seriesGroups.get(key).items.push(p);
  });

  const parts = [];
  seriesGroups.forEach(g => {
    const sArg = JSON.stringify(g.series).replace(/"/g, "&quot;");
    const dArg = JSON.stringify(g.series_dir).replace(/"/g, "&quot;");
    const aArg = JSON.stringify(g.author || "").replace(/"/g, "&quot;");
    parts.push(`
      <div class="series-group-head">
        <div>
          <strong>📚 ${escHtml(g.series)}</strong>
          ${g.author ? `<span class="muted" style="margin-left:6px;">· ${escHtml(g.author)}</span>` : ""}
          ${g.series_dir ? `<span class="muted" style="margin-left:6px;">${escHtml(g.series_dir)}</span>` : ""}
          <span class="muted" style="margin-left:6px;">(${g.items.length})</span>
        </div>
        <button class="btn sm" onclick="newVolumeInSeries(${sArg}, ${dArg}, ${aArg})">${escHtml(t("btnNewVolInSeries"))}</button>
      </div>
    `);
    parts.push(g.items.map(renderCard).join(""));
  });

  if (standalone.length) {
    parts.push(`
      <div class="series-group-head" style="border-left-color: var(--muted); background: rgba(148,163,184,0.06);">
        <div><strong>${escHtml(t("seriesStandaloneTitle"))}</strong> <span class="muted">(${standalone.length})</span></div>
      </div>
    `);
    parts.push(standalone.map(renderCard).join(""));
  }
  box.innerHTML = parts.join("");
}

function markProjPathEdited(kind) {
  projEditedFlags[kind] = true;
}

function sanitizeSlugJs(raw) {
  return String(raw || "").trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "");
}

function updateProjDerivedPaths() {
  const slug = sanitizeSlugJs(document.getElementById("proj_id").value) || "project";
  const sdir = document.getElementById("proj_series_dir").value.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  if (sdir) {
    if (!projEditedFlags.work) {
      document.getElementById("proj_work_dir").value = `${sdir}/${slug}/work`;
    }
    if (!projEditedFlags.gt) {
      document.getElementById("proj_gt_dir").value = `${sdir}/${slug}/translation`;
    }
    if (!projEditedFlags.img) {
      document.getElementById("proj_images_dir").value = `${sdir}/${slug}/images`;
    }
    if (!projEditedFlags.dict) {
      document.getElementById("proj_dict_file").value = `${sdir}/系列GPT字典.txt`;
    }
  } else {
    if (!projEditedFlags.work) {
      document.getElementById("proj_work_dir").value = slug === "default" ? "work" : `work_${slug}`;
    }
    if (!projEditedFlags.gt) {
      document.getElementById("proj_gt_dir").value = slug === "default" ? "translation" : `translation_${slug}`;
    }
    if (!projEditedFlags.img) {
      document.getElementById("proj_images_dir").value = slug === "default" ? "../output" : `../output_${slug}`;
    }
    if (!projEditedFlags.dict) {
      document.getElementById("proj_dict_file").value = "";
    }
  }
}

function findSeriesAuthor(seriesName, seriesDir) {
  const normDir = String(seriesDir || "").trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const normName = String(seriesName || "").trim().toLowerCase();
  const projects = (latestAssets && latestAssets.projects) || [];
  if (normDir) {
    for (const p of projects) {
      const pDir = String(p.series_dir || "").trim().replace(/\\/g, "/").replace(/\/+$/, "");
      const a = String(p.author || "").trim();
      if (pDir && pDir === normDir && a && a.toLowerCase() !== "unknown") return a;
    }
  }
  if (normName) {
    for (const p of projects) {
      const pName = String(p.series || "").trim().toLowerCase();
      const a = String(p.author || "").trim();
      if (pName && pName === normName && a && a.toLowerCase() !== "unknown") return a;
    }
  }
  return "";
}

function maybeFillSeriesAuthor(explicitAuthor = "") {
  const authorEl = document.getElementById("proj_author");
  if (!authorEl) return;
  const cur = authorEl.value.trim();
  if (projEditedFlags.author && cur && cur.toLowerCase() !== "unknown") return;
  const candidate = String(explicitAuthor || "").trim() ||
    findSeriesAuthor(document.getElementById("proj_series").value, document.getElementById("proj_series_dir").value);
  if (candidate) {
    authorEl.value = candidate;
  }
}

function onProjSeriesPick() {
  const sel = document.getElementById("proj_series_pick");
  const opt = sel && sel.options[sel.selectedIndex];
  if (!opt || !opt.value) return;
  document.getElementById("proj_series").value = opt.dataset.series || "";
  document.getElementById("proj_series_dir").value = opt.dataset.dir || "";
  projEditedFlags.series_dir = false;
  maybeFillSeriesAuthor(opt.dataset.author || "");
  updateProjDerivedPaths();
}

function onProjSeriesInput() {
  const raw = document.getElementById("proj_series").value.trim();
  if (!projEditedFlags.series_dir) {
    if (!raw) {
      document.getElementById("proj_series_dir").value = "";
    } else {
      const slug = sanitizeSlugJs(raw) || raw.replace(/[\\/:*?"<>|\s]+/g, "_");
      document.getElementById("proj_series_dir").value = `series/${slug}`;
    }
  }
  maybeFillSeriesAuthor();
  updateProjDerivedPaths();
}

function onProjSeriesDirInput() {
  projEditedFlags.series_dir = true;
  maybeFillSeriesAuthor();
  updateProjDerivedPaths();
}

function onProjIdInput() {
  updateProjDerivedPaths();
}

function newVolumeInSeries(seriesName, seriesDir, seriesAuthor = "") {
  resetProjectForm();
  document.getElementById("proj_series").value = seriesName || "";
  document.getElementById("proj_series_dir").value = seriesDir || "";
  maybeFillSeriesAuthor(seriesAuthor);
  updateProjDerivedPaths();
  document.getElementById("proj_id").focus();
}

function resetProjectForm() {
  projEditedFlags = { img: false, work: false, gt: false, series_dir: false, dict: false, author: false };
  document.getElementById("proj_series").value = "";
  document.getElementById("proj_series_pick").value = "";
  document.getElementById("proj_series_dir").value = "";
  document.getElementById("proj_id").value = "";
  document.getElementById("proj_name").value = "";
  document.getElementById("proj_author").value = "Unknown";
  document.getElementById("proj_cover").value = "";
  document.getElementById("proj_images_dir").value = "../output";
  document.getElementById("proj_work_dir").value = "work";
  document.getElementById("proj_gt_dir").value = "translation";
  document.getElementById("proj_dict_file").value = "";
  document.getElementById("proj_dict_pick").value = "";
  document.getElementById("proj_inherit_dict").value = "";
  document.getElementById("proj_init_dirs").checked = true;
  document.getElementById("proj_init_config").checked = true;
  document.getElementById("proj_init_dict").checked = true;
}

function editProjectInForm(pid) {
  const proj = (latestAssets && latestAssets.projects || []).find(p => p.id === pid);
  if (!proj) return;
  projEditedFlags = { img: true, work: true, gt: true, series_dir: true, dict: true, author: true };
  document.getElementById("proj_series").value = proj.series || "";
  document.getElementById("proj_series_pick").value = "";
  document.getElementById("proj_series_dir").value = proj.series_dir || "";
  document.getElementById("proj_id").value = proj.id || "";
  document.getElementById("proj_name").value = proj.name || "";
  document.getElementById("proj_author").value = proj.author || "Unknown";
  document.getElementById("proj_cover").value = proj.cover || "";
  document.getElementById("proj_images_dir").value = proj.images_dir || "../output";
  document.getElementById("proj_work_dir").value = proj.work_dir || "work";
  document.getElementById("proj_gt_dir").value = proj.galtransl_dir || "translation";
  document.getElementById("proj_dict_file").value = proj.dict_file || "";
  document.getElementById("proj_dict_pick").value = "";
  document.getElementById("proj_inherit_dict").value = "";
}

async function saveAndInitProject() {
  const payload = {
    series: document.getElementById("proj_series").value.trim(),
    series_dir: document.getElementById("proj_series_dir").value.trim(),
    id: document.getElementById("proj_id").value.trim(),
    name: document.getElementById("proj_name").value.trim(),
    author: document.getElementById("proj_author").value.trim() || "Unknown",
    cover: document.getElementById("proj_cover").value.trim(),
    images_dir: document.getElementById("proj_images_dir").value.trim(),
    work_dir: document.getElementById("proj_work_dir").value.trim(),
    galtransl_dir: document.getElementById("proj_gt_dir").value.trim(),
    dict_file: document.getElementById("proj_dict_file").value.trim(),
    inherit_dict_from: document.getElementById("proj_inherit_dict").value.trim(),
    init_dirs: document.getElementById("proj_init_dirs").checked,
    init_config: document.getElementById("proj_init_config").checked,
    init_dict: document.getElementById("proj_init_dict").checked,
    set_active: true,
  };
  try {
    const res = await apiPost("/api/projects", payload);
    document.getElementById("proj_inherit_dict").value = "";
    await refreshState(false);
    applyProjectToForms(res.project, { silent: true });
    const inh = res.init_result && res.init_result.dict_inherit;
    if (inh) {
      showToast(t("msgProjSavedInherited", res.project.name || res.project.id, inh.action, inh.added || 0));
    } else {
      showToast(t("msgProjSaved", res.project.name || res.project.id));
    }
  } catch (err) {
    alert(err.message);
  }
}

async function selectProject(pid) {
  if (!pid) return;
  try {
    const res = await apiPost("/api/projects/select", { id: pid });
    await refreshState(false);
    applyProjectToForms(res.project, { silent: false });
  } catch (err) {
    alert(err.message);
  }
}

async function initExistingProject(pid) {
  try {
    await apiPost("/api/projects/init", { id: pid });
    await refreshState(false);
    showToast(t("msgProjInited"));
  } catch (err) {
    alert(err.message);
  }
}

async function scanExistingProjects() {
  try {
    const res = await apiPost("/api/projects/scan", {});
    await refreshState(false);
    showToast(t("msgProjScanned", res.added_count || 0));
  } catch (err) {
    alert(err.message);
  }
}

async function deleteProjectRecord(pid) {
  try {
    await apiPost("/api/projects/delete", { id: pid });
    await refreshState(false);
    showToast(t("msgProjRemoved"));
  } catch (err) {
    alert(err.message);
  }
}

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

async function refreshState(pollOnly = false) {
  try {
    const data = await apiGet(`/api/state?since=${logCursor}&assets=${pollOnly ? "0" : "1"}`);
    const job = data.job;
    const prevStatus = lastJobStatus;
    lastJobStatus = job.status;
    const badge = document.getElementById("jobBadge");
    badge.className = "badge " + job.status;
    badge.textContent = (job.stage ? `[${job.stage}] ` : "") + t("status_" + job.status);
    document.getElementById("consoleCmd").textContent = job.cmd || "";

    if (job.lines && job.lines.length) {
      const box = document.getElementById("consoleBox");
      const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 45;
      box.textContent += (box.textContent ? "\n" : "") + job.lines.join("\n");
      if (atBottom) box.scrollTop = box.scrollHeight;
      const lastLine = job.lines[job.lines.length - 1] || "";
      const prevEl = document.getElementById("consolePreview");
      if (prevEl) prevEl.textContent = lastLine;
      logCursor = job.from_line + job.lines.length;
    } else if (job.total_lines < logCursor) {
      // New task reset log lines
      logCursor = 0;
      document.getElementById("consoleBox").textContent = "";
      const prevEl = document.getElementById("consolePreview");
      if (prevEl) prevEl.textContent = "";
    }

    if (data.assets) {
      renderAssets(data.assets);
    } else if (pollOnly && prevStatus === "running" && job.status !== "running") {
      refreshState(false);
    }
  } catch (err) {
    console.error(err);
  }
}

function clearConsole() {
  document.getElementById("consoleBox").textContent = "";
  const prevEl = document.getElementById("consolePreview");
  if (prevEl) prevEl.textContent = "";
}

async function startTask(action, params) {
  try {
    document.getElementById("consoleBox").textContent = "";
    logCursor = 0;
    toggleConsoleCollapse(true);
    await apiPost("/api/run", { action, params });
    showToast(t("msgTaskStarted"), "ok");
    await refreshState(false);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function stopJob() {
  try {
    await apiPost("/api/stop", {});
    await refreshState(true);
  } catch (err) {
    alert(err.message);
  }
}

function onBrowserChoiceChange() {
  const sel = document.getElementById("cap_browser_choice");
  const customField = document.getElementById("cap_browser_custom_field");
  if (!sel || !customField) return;
  customField.style.display = sel.value === "custom" ? "" : "none";
}

function renderBrowserSelect(preferredValue) {
  const sel = document.getElementById("cap_browser_choice");
  if (!sel) return;
  const prev = preferredValue !== undefined ? preferredValue : sel.value || "auto";
  const firstLabel = detectedBrowsers.length ? detectedBrowsers[0].label : "";
  sel.innerHTML = "";

  const optAuto = document.createElement("option");
  optAuto.value = "auto";
  optAuto.textContent = t("optBrowserAuto", firstLabel);
  sel.appendChild(optAuto);

  detectedBrowsers.forEach(b => {
    const opt = document.createElement("option");
    opt.value = b.id;
    opt.textContent = `${b.label} (${b.path})`;
    sel.appendChild(opt);
  });

  const optCustom = document.createElement("option");
  optCustom.value = "custom";
  optCustom.textContent = t("optBrowserCustom");
  sel.appendChild(optCustom);

  const validValues = new Set(["auto", "custom", ...detectedBrowsers.map(b => b.id)]);
  sel.value = validValues.has(prev) ? prev : "auto";
  onBrowserChoiceChange();
}

async function loadDetectedBrowsers(preferredValue) {
  try {
    const data = await apiGet("/api/browser/list");
    detectedBrowsers = Array.isArray(data.browsers) ? data.browsers : [];
    renderBrowserSelect(preferredValue);
  } catch (err) {
    console.error(err);
  }
}

function renderCdpStatus(status) {
  latestCdpStatus = status;
  const dot = document.getElementById("cdpDot");
  const textEl = document.getElementById("cdpStatusText");
  const metaEl = document.getElementById("cdpBrowserMeta");
  const tabsEl = document.getElementById("cdpTabsList");
  if (!dot || !textEl || !metaEl || !tabsEl) return;

  if (!status) {
    dot.className = "cdp-dot";
    textEl.textContent = t("cdpStatusIdle");
    metaEl.textContent = "";
    tabsEl.style.display = "none";
    tabsEl.innerHTML = "";
    return;
  }

  const targetInput = document.getElementById("cap_target_url");
  const selectedTarget = targetInput ? targetInput.value.trim() : "";

  if (status.ok) {
    const tabs = Array.isArray(status.tabs) ? status.tabs : [];
    dot.className = "cdp-dot ok";
    textEl.textContent = t("cdpStatusReady", status.cdp_url, tabs.length, status.reader_tab_count || 0);
    metaEl.textContent = status.browser || "";
    if (tabs.length) {
      tabsEl.style.display = "flex";
      tabsEl.innerHTML = tabs.map((tab, idx) => {
        const badge = tab.is_reader
          ? `<span class="proj-chip ok">${escHtml(t("cdpBadgeReader"))}</span>`
          : (tab.is_bookwalker ? `<span class="proj-chip">${escHtml(t("cdpBadgeStore"))}</span>` : "");
        const title = tab.title || tab.url || "(untitled)";
        const url = tab.url || "";
        const isSelected = selectedTarget && (selectedTarget === url || selectedTarget === title);
        const selectedBadge = isSelected ? `<span class="proj-chip ok">${escHtml(t("cdpBadgeSelected"))}</span>` : "";
        return `<div class="cdp-tab-item ${tab.is_reader ? "reader" : ""} ${isSelected ? "selected" : ""}" onclick="selectCaptureTab(${idx})" title="${escHtml(url)}">
          ${badge}${selectedBadge}
          <span class="cdp-tab-title" title="${escHtml(title)}">${escHtml(title)}</span>
          <span class="cdp-tab-url" title="${escHtml(url)}">${escHtml(url)}</span>
        </div>`;
      }).join("");
      window._cdpTabsCache = tabs;
    } else {
      tabsEl.style.display = "none";
      tabsEl.innerHTML = "";
      window._cdpTabsCache = [];
    }
  } else {
    dot.className = "cdp-dot warn";
    const localPids = Array.isArray(status.local_pids) ? status.local_pids : [];
    if (localPids.length > 0) {
      textEl.textContent = t("cdpStatusLocalWarn", localPids);
    } else {
      textEl.textContent = t("cdpStatusOffline", status.cdp_url || document.getElementById("cap_cdp_url")?.value || "http://localhost:9222");
    }
    metaEl.textContent = "";
    tabsEl.style.display = "none";
    tabsEl.innerHTML = "";
  }
}

function selectCaptureTab(idx) {
  const tabs = Array.isArray(window._cdpTabsCache) ? window._cdpTabsCache : [];
  const tab = tabs[idx];
  if (!tab) return;
  const input = document.getElementById("cap_target_url");
  if (!input) return;
  const current = input.value.trim();
  // Toggle: clicking the already-selected tab clears the selection (capture active tab).
  input.value = (current === tab.url || current === tab.title) ? "" : (tab.url || tab.title || "");
  saveGuiSettingsDebounced();
  renderCdpStatus(latestCdpStatus);
}

async function checkCdpStatus(showFeedback = false) {
  const cdpUrl = (document.getElementById("cap_cdp_url")?.value || "http://localhost:9222").trim();
  const profileDir = (document.getElementById("cap_browser_profile")?.value || "").trim();
  try {
    const data = await apiGet(`/api/browser/status?cdp_url=${encodeURIComponent(cdpUrl)}&profile_dir=${encodeURIComponent(profileDir)}`);
    renderCdpStatus(data);
    if (showFeedback) {
      showToast(data.ok ? t("msgCdpReady") : t("msgCdpOffline"));
    }
    return data;
  } catch (err) {
    renderCdpStatus({ ok: false, cdp_url: cdpUrl, error: err.message });
    if (showFeedback) alert(err.message);
    return null;
  }
}

async function closeCaptureBrowser() {
  const btn = document.getElementById("btnCloseBrowser");
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("btnClosingBrowser");
  }
  try {
    const res = await apiPost("/api/browser/close", {
      cdp_url: document.getElementById("cap_cdp_url").value,
      profile_dir: document.getElementById("cap_browser_profile").value,
      force: false,
    });
    if (res.status) renderCdpStatus(res.status);
    const killed = Array.isArray(res.killed_pids) ? res.killed_pids : [];
    const remaining = Array.isArray(res.remaining_pids) ? res.remaining_pids : [];
    if (res.already_closed) {
      showToast(t("msgBrowserClosedAlready"));
    } else if (killed.length > 0) {
      showToast(t("msgBrowserClosedSignals", killed, remaining));
    } else {
      showToast(t("msgBrowserClosedCdp", remaining));
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = t("btnCloseBrowser");
    }
  }
}

async function launchCaptureBrowser() {
  const btn = document.getElementById("btnLaunchBrowser");
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("btnOpeningBrowser");
  }
  try {
    const res = await apiPost("/api/browser/launch", {
      cdp_url: document.getElementById("cap_cdp_url").value,
      target_url: document.getElementById("cap_browser_url").value,
      browser_choice: document.getElementById("cap_browser_choice").value,
      custom_path: document.getElementById("cap_browser_custom_path").value,
      profile_dir: document.getElementById("cap_browser_profile").value,
    });
    if (res.status) renderCdpStatus(res.status);
    if (res.already_running) {
      showToast(t("msgBrowserAlreadyRunning", Boolean(res.tab_opened)));
    } else if (res.cdp_ready) {
      showToast(t("msgBrowserLaunched", res.browser_label || res.browser_path || "Browser"));
    } else {
      showToast(t("msgBrowserLaunchedPending", res.browser_label || res.browser_path || "Browser"));
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = t("btnOpenBrowser");
    }
  }
}

function runCapture() {
  startTask("capture", {
    cdp_url: document.getElementById("cap_cdp_url").value,
    output_dir: document.getElementById("cap_output_dir").value,
    wait: document.getElementById("cap_wait").value,
    direction: document.getElementById("cap_direction").value,
    target_url: document.getElementById("cap_target_url").value,
  });
}

function onOcrProviderChange() {
  const sel = document.getElementById("ocr_provider");
  const p = sel ? (sel.value || "openai") : "openai";
  document.querySelectorAll("[data-ocr-provider]").forEach(el => {
    el.style.display = (el.dataset.ocrProvider === p) ? "" : "none";
  });
  const titleEl = document.querySelector('#tab-ocr h2[data-i18n="ocrTitle"]');
  if (titleEl) {
    titleEl.textContent = t(p === "gemini" ? "ocrGeminiTitle" : "ocrTitle");
  }
}

async function fetchOcrLocalModels() {
  const apiBase = (document.getElementById("ocr_api_base")?.value || "").trim();
  const apiKey = (document.getElementById("ocr_api_key")?.value || "").trim();
  const btn = document.getElementById("btnFetchOcrLocalModels");
  if (btn) btn.disabled = true;
  try {
    const res = await apiPost("/api/local_models", { api_base: apiBase, api_key: apiKey });
    const models = Array.isArray(res.models) ? res.models : [];
    const dl = document.getElementById("ocr_model_list");
    if (dl && models.length) {
      dl.innerHTML = models.map(m => `<option value="${escHtml(m)}"></option>`).join("");
    }
    const modelInp = document.getElementById("ocr_model");
    if (models.length && modelInp && (!modelInp.value.trim() || models.length === 1)) {
      modelInp.value = models[0];
      saveGuiSettingsDebounced();
    }
    if (models.length) {
      showToast(t("msgFetchedLocalModels", models.length, models.slice(0, 3).join(", ")));
    } else {
      showToast(t("msgNoLocalModels"));
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function fetchOcrGeminiModels() {
  const ownKey = (document.getElementById("ocr_gemini_api_key")?.value || "").trim();
  const sharedKey = (document.getElementById("batch_api_key")?.value || "").trim();
  const apiKey = ownKey || sharedKey;
  const btn = document.getElementById("btnFetchOcrGeminiModels");
  if (btn) btn.disabled = true;
  try {
    const res = await apiPost("/api/gemini_models", { api_key: apiKey });
    const models = Array.isArray(res.models) ? res.models : [];
    const dl = document.getElementById("ocr_gemini_model_list");
    if (dl && models.length) {
      dl.innerHTML = models.map(m => `<option value="${escHtml(m)}"></option>`).join("");
    }
    const modelInp = document.getElementById("ocr_gemini_model");
    if (models.length && modelInp && !modelInp.value.trim()) {
      modelInp.value = models.includes("gemini-3.8-flash") ? "gemini-3.8-flash" : models[0];
      saveGuiSettingsDebounced();
    }
    if (models.length) {
      showToast(t("msgFetchedGeminiModels", models.length, models.slice(0, 3).join(", ")));
    } else {
      showToast(t("msgNoGeminiModels"));
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function runOcr() {
  const provider = document.getElementById("ocr_provider")?.value || "openai";
  const ocrGeminiKey = (document.getElementById("ocr_gemini_api_key")?.value || "").trim();
  const sharedGeminiKey = (document.getElementById("batch_api_key")?.value || "").trim();
  startTask("ocr", {
    provider,
    input_dir: document.getElementById("ocr_input_dir").value,
    output: document.getElementById("ocr_output").value,
    api_base: document.getElementById("ocr_api_base").value,
    model: document.getElementById("ocr_model").value,
    api_key: document.getElementById("ocr_api_key").value,
    gemini_model: document.getElementById("ocr_gemini_model")?.value || "gemini-3.8-flash",
    gemini_api_base: document.getElementById("ocr_gemini_api_base")?.value || "",
    gemini_api_key: provider === "gemini" ? (ocrGeminiKey || sharedGeminiKey) : "",
    thinking: document.getElementById("ocr_thinking")?.value || "off",
    split_spread: document.getElementById("ocr_split_spread")?.value || "off",
    spread_direction: document.getElementById("ocr_spread_direction")?.value || "rtl",
    crop: document.getElementById("ocr_crop").value,
    temperature: document.getElementById("ocr_temp").value,
    presence_penalty: document.getElementById("ocr_pen").value,
    workers: document.getElementById("ocr_workers").value,
    limit: document.getElementById("ocr_limit").value,
    max_tokens: document.getElementById("ocr_max_tokens").value,
    max_image_side: document.getElementById("ocr_max_side").value,
    retry_failed: document.getElementById("ocr_retry_failed").checked,
    force: document.getElementById("ocr_force").checked,
    no_chat_template_kwargs: document.getElementById("ocr_no_kwargs").checked,
    source_lang: document.getElementById("batch_source_lang")?.value || "auto",
  });
}

async function auditOcr() {
  const box = document.getElementById("ocrAuditBox");
  const summaryEl = document.getElementById("ocrAuditSummary");
  const listEl = document.getElementById("ocrAuditList");
  const retryBtn = document.getElementById("btnRetryAnomalousOcr");
  const btn = document.getElementById("btnAuditOcr");
  if (!box || !summaryEl || !listEl) return;
  box.style.display = "block";
  summaryEl.textContent = t("msgOcrAuditing");
  listEl.innerHTML = "";
  if (retryBtn) retryBtn.style.display = "none";
  if (btn) btn.disabled = true;
  try {
    const res = await apiPost("/api/ocr/audit", {
      output: document.getElementById("ocr_output").value,
      input_dir: document.getElementById("ocr_input_dir").value,
      crop: document.getElementById("ocr_crop").value,
      source_lang: document.getElementById("batch_source_lang")?.value || "auto",
      check_images: true,
    });
    const cats = res.category_counts || {};
    if ((res.failed_count || 0) === 0 && (res.warn_count || 0) === 0) {
      summaryEl.textContent = t("msgOcrAuditClean", res.total_pages || 0, res.ok_count || 0, res.illustration_count || 0);
    } else {
      summaryEl.textContent = t("msgOcrAuditSummary", res.total_pages || 0, res.failed_count || 0, res.warn_count || 0, cats);
      if (retryBtn && (res.failed_count || 0) > 0) retryBtn.style.display = "inline-flex";
      const rows = (res.page_details || []).map((item) => {
        const badges = (item.issues || []).map((iss) => `[${iss.category}:${iss.code}] ${iss.detail}`).join(" ; ");
        return `<div style="padding:3px 0; border-bottom:1px solid var(--border);">${escHtml(item.page)} (${escHtml(item.status)}, ${item.chars || 0} chars): ${escHtml(badges)}</div>`;
      });
      listEl.innerHTML = rows.join("");
    }
  } catch (e) {
    summaryEl.textContent = t("msgOcrAuditFailed", e.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function retryAnomalousOcr() {
  const retryChk = document.getElementById("ocr_retry_failed");
  const forceChk = document.getElementById("ocr_force");
  if (retryChk) retryChk.checked = true;
  if (forceChk) forceChk.checked = false;
  runOcr();
}

function runToGaltransl() {
  startTask("to_galtransl", {
    input: document.getElementById("gt_input").value,
    jp_txt: document.getElementById("gt_jp_txt").value,
    gt_input_dir: document.getElementById("gt_json_dir").value,
    manifest: document.getElementById("gt_manifest").value,
    merge_log: document.getElementById("gt_merge_log").value,
    max_paras: document.getElementById("gt_max_paras").value,
    max_merge_lines: document.getElementById("gt_max_merge").value,
    chapter_regex: document.getElementById("gt_chapter_regex").value,
    cross_page_only: document.getElementById("gt_cross_only").checked,
    no_split_inline_dialogue: document.getElementById("gt_no_split").checked,
    keep_indent: document.getElementById("gt_keep_indent").checked,
    keep_page_numbers: document.getElementById("gt_keep_pgnum").checked,
  });
}

function runFromGaltransl() {
  startTask("from_galtransl", {
    gt_output_dir: document.getElementById("rec_gt_out").value,
    gt_input_dir: document.getElementById("rec_gt_in").value,
    manifest: document.getElementById("rec_manifest").value,
    title: document.getElementById("rec_title").value,
    author: document.getElementById("rec_author").value,
    quote_style: document.getElementById("rec_quote_style").value,
    output: document.getElementById("rec_output").value,
    bilingual_output: document.getElementById("rec_bilingual").value,
    epub: document.getElementById("rec_epub").value,
    images_dir: document.getElementById("rec_images_dir").value,
    cover: document.getElementById("rec_cover").value,
    no_indent: document.getElementById("rec_no_indent").checked,
    no_blank_line: document.getElementById("rec_no_blank").checked,
    image_compress: document.getElementById("rec_img_compress")?.value || "jpeg",
    image_quality: document.getElementById("ep_img_quality")?.value || "85",
    image_max_dim: document.getElementById("ep_img_max_dim")?.value || "1600",
    lang: document.getElementById("batch_target_lang")?.value || "zh-CN",
  });
}

function onProviderChange() {
  const sel = document.getElementById("batch_provider");
  const p = sel ? (sel.value || "gemini") : "gemini";
  document.querySelectorAll("[data-provider]").forEach(el => {
    el.style.display = (el.dataset.provider === p) ? "" : "none";
  });
  const bt = document.getElementById("batchCardTitle");
  const bd = document.getElementById("batchCardDesc");
  const rt = document.getElementById("revCardTitle");
  const rd = document.getElementById("revCardDesc");
  if (bt) bt.textContent = t(p === "local" ? "localBatchTitle" : "batchTitle");
  if (bd) bd.textContent = t(p === "local" ? "localBatchDesc" : "batchDesc");
  if (rt) rt.textContent = t(p === "local" ? "localRevTitle" : "revTitle");
  if (rd) rd.textContent = t(p === "local" ? "localRevDesc" : "revDesc");
  updateGalEngineSummary();
}

function syncLocalFromOcr() {
  const ocrBase = (document.getElementById("ocr_api_base")?.value || "").trim();
  const ocrKey = (document.getElementById("ocr_api_key")?.value || "").trim();
  if (ocrBase) document.getElementById("local_api_base").value = ocrBase;
  if (ocrKey && !document.getElementById("local_api_key").value.trim()) {
    document.getElementById("local_api_key").value = ocrKey;
  }
  saveGuiSettingsDebounced();
  showToast(t("msgSyncedOcrEndpoint"));
}

const GEMINI_MODEL_PRICE_HINTS = {
  "gemini-4-helium": "Batch: $0.75 / $3.75 per 1M",
  "gemini-3.8-flash": "Batch: $0.375 / $1.875 per 1M",
  "gemini-4-neon": "Batch: $1.50 / $7.50 per 1M",
  "gemini-4-carbon": "Batch: $2.00 / $10.00 per 1M",
  "gemini-4-argon": "Batch: $2.00 / $10.00 per 1M",
  "gemini-3.5-flash-lite": "Batch: $0.15 / $1.25 per 1M",
};

function formatGeminiModelLabel(modelId) {
  const hint = GEMINI_MODEL_PRICE_HINTS[modelId];
  return hint ? `${modelId} (${hint})` : modelId;
}

async function fetchGeminiModels() {
  const apiKey = (document.getElementById("batch_api_key")?.value || "").trim();
  const btn = document.getElementById("btnFetchGeminiModels");
  if (btn) btn.disabled = true;
  try {
    const res = await apiPost("/api/gemini_models", { api_key: apiKey });
    const models = Array.isArray(res.models) ? res.models : [];
    const sel = document.getElementById("batch_model");
    if (sel && models.length) {
      const prev = sel.value;
      sel.innerHTML = models
        .map(m => `<option value="${escHtml(m)}">${escHtml(formatGeminiModelLabel(m))}</option>`)
        .join("");
      if (prev && models.includes(prev)) {
        sel.value = prev;
      } else if (models.includes("gemini-4-helium")) {
        sel.value = "gemini-4-helium";
      } else {
        sel.value = models[0];
      }
      if (sel.value !== prev) {
        saveGuiSettingsDebounced();
      }
    }
    if (models.length) {
      showToast(t("msgFetchedGeminiModels", models.length, models.slice(0, 3).join(", ")));
    } else {
      showToast(t("msgNoGeminiModels"));
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function fetchLocalModels() {
  const apiBase = document.getElementById("local_api_base").value.trim();
  const apiKey = document.getElementById("local_api_key").value.trim();
  try {
    const res = await apiPost("/api/local_models", { api_base: apiBase, api_key: apiKey });
    const models = Array.isArray(res.models) ? res.models : [];
    const dl = document.getElementById("local_model_list");
    if (dl && models.length) {
      dl.innerHTML = models.map(m => `<option value="${escHtml(m)}"></option>`).join("");
    }
    const modelInp = document.getElementById("local_model");
    if (models.length && (!modelInp.value.trim() || models.length === 1)) {
      modelInp.value = models[0];
      saveGuiSettingsDebounced();
    }
    if (models.length) {
      showToast(t("msgFetchedLocalModels", models.length, models.slice(0, 3).join(", ")));
    } else {
      showToast(t("msgNoLocalModels"));
    }
  } catch (err) {
    alert(err.message);
  }
}

function getLocalLlmParams() {
  return {
    provider: document.getElementById("batch_provider").value || "gemini",
    local_api_base: document.getElementById("local_api_base").value,
    local_model: document.getElementById("local_model").value,
    local_api_key: document.getElementById("local_api_key").value,
    local_context_length: document.getElementById("local_context_length").value,
    local_max_tokens: document.getElementById("local_max_tokens").value,
    local_thinking: document.getElementById("local_thinking").value,
    local_temperature: document.getElementById("local_temperature").value,
    local_presence_penalty: document.getElementById("local_presence_penalty").value,
    local_workers: document.getElementById("local_workers").value,
    local_timeout: document.getElementById("local_timeout").value,
  };
}

function getSharedTokenSavingParams() {
  const skipEl = document.getElementById("batch_skip_punct") || document.getElementById("gal_skip_punct");
  const packEl = document.getElementById("batch_pack_small") || document.getElementById("gal_pack_small");
  const compEl = document.getElementById("batch_compact_glossary") || document.getElementById("gal_compact_glossary");
  return {
    skip_punct_lines: skipEl ? Boolean(skipEl.checked) : true,
    pack_small_files: packEl ? Boolean(packEl.checked) : true,
    compact_glossary: compEl ? Boolean(compEl.checked) : true,
  };
}

function runGeminiBatch(mode, extraOpts = {}) {
  const localParams = getLocalLlmParams();
  const isLocal = localParams.provider === "local";
  const transNamesEl = document.getElementById("batch_translate_names");
  startTask("gemini_batch", {
    mode,
    content_mode: "novel",
    ...localParams,
    ...getSharedTokenSavingParams(),
    source_lang: document.getElementById("batch_source_lang").value || "auto",
    target_lang: document.getElementById("batch_target_lang").value || "zh-CN",
    api_key: document.getElementById("batch_api_key").value,
    model: isLocal ? localParams.local_model : document.getElementById("batch_model").value,
    thinking_level: document.getElementById("batch_thinking").value,
    dict_file: document.getElementById("batch_dict").value,
    jp_txt: document.getElementById("gt_jp_txt").value,
    gt_input_dir: document.getElementById("batch_gt_in").value,
    gt_output_dir: document.getElementById("batch_gt_out").value,
    state_file: document.getElementById("batch_state").value,
    batch_name: document.getElementById("batch_job_name").value,
    chunk_size: document.getElementById("batch_chunk_size").value,
    context_num: document.getElementById("batch_context_num").value,
    limit_files: document.getElementById("batch_limit_files").value,
    poll_interval: document.getElementById("batch_poll_interval").value,
    force: document.getElementById("batch_force").checked,
    translate_names: transNamesEl ? transNamesEl.checked : true,
    ...extraOpts,
  });
}

function runGalgameTask(mode) {
  const localParams = getLocalLlmParams();
  const isLocal = localParams.provider === "local";
  const galIn = (document.getElementById("gal_gt_in")?.value || "translation/input").trim();
  const gendicJson = (document.getElementById("gal_gendic_json")?.value || galIn).trim();
  const transNamesEl = document.getElementById("gal_translate_names");
  const payload = {
    mode,
    content_mode: "galgame",
    ...localParams,
    ...getSharedTokenSavingParams(),
    source_lang: document.getElementById("batch_source_lang").value || "auto",
    target_lang: document.getElementById("batch_target_lang").value || "zh-CN",
    api_key: document.getElementById("batch_api_key").value,
    model: isLocal ? localParams.local_model : document.getElementById("batch_model").value,
    thinking_level: document.getElementById("batch_thinking").value,
    dict_file: document.getElementById("gal_dict").value,
    gt_input_dir: galIn,
    gt_output_dir: document.getElementById("gal_gt_out").value,
    state_file: document.getElementById("gal_state").value,
    batch_name: document.getElementById("gal_job_name").value,
    chunk_size: document.getElementById("gal_chunk_size").value,
    context_num: document.getElementById("gal_context_num").value,
    limit_files: document.getElementById("gal_limit_files").value,
    poll_interval: document.getElementById("batch_poll_interval").value,
    force: document.getElementById("gal_force").checked,
    translate_names: transNamesEl ? transNamesEl.checked : true,
  };
  if (mode === "gendic") {
    payload.gendic_json = gendicJson;
  }
  startTask("gemini_batch", payload);
}

function runGendicFromJson() {
  runGalgameTask("gendic");
}

async function loadGalAuxFile(pathOverride) {
  const pathEl = document.getElementById("gal_aux_path");
  const relPath = (pathOverride !== undefined ? pathOverride : (pathEl?.value || "")).trim();
  if (!relPath) return;
  if (pathEl) pathEl.value = relPath;
  try {
    const res = await apiGet("/api/file?path=" + encodeURIComponent(relPath));
    const ta = document.getElementById("gal_aux_content");
    if (ta) ta.value = res.content || "";
    showToast(t("msgLoadedFile", relPath));
  } catch (err) {
    alert(err.message);
  }
}

function loadGalQuick(kind) {
  if (kind === "dict") {
    return loadGalAuxFile(document.getElementById("gal_dict")?.value.trim() || "translation/项目GPT字典.txt");
  }
  if (kind === "state") {
    return loadGalAuxFile(document.getElementById("gal_state")?.value.trim() || "work/gal_batch_state.json");
  }
}

async function saveGalAuxFile() {
  const pathVal = (document.getElementById("gal_aux_path")?.value || "").trim();
  const content = document.getElementById("gal_aux_content")?.value || "";
  if (!pathVal) return;
  try {
    await apiPost("/api/file", { path: pathVal, content });
    showToast(t("msgSavedFile", pathVal));
    refreshState();
  } catch (err) {
    alert(err.message);
  }
}

async function browseGalDir(which) {
  const dirPath = (
    which === "out"
      ? document.getElementById("gal_gt_out")?.value
      : document.getElementById("gal_gt_in")?.value
  )?.trim() || "translation/input";
  const box = document.getElementById("galBrowserBox");
  const pathLabel = document.getElementById("galBrowserPath");
  const listEl = document.getElementById("galBrowserList");
  if (!box || !listEl) return;
  box.style.display = "block";
  if (pathLabel) pathLabel.textContent = dirPath;
  try {
    const res = await apiGet("/api/list_dir?path=" + encodeURIComponent(dirPath));
    const entries = res.entries || [];
    if (!entries.length) {
      listEl.innerHTML = `<div class="muted" style="padding:8px;">(empty)</div>`;
      return;
    }
    listEl.innerHTML = entries.map(ent => {
      const icon = ent.is_dir ? "📁" : "📄";
      const safePath = escHtml(ent.path).replace(/'/g, "&#39;");
      if (ent.is_dir) {
        return `<div class="browser-item"><span>${icon} ${escHtml(ent.name)}</span></div>`;
      }
      return `<div class="browser-item" style="cursor:pointer;" onclick="loadGalAuxFile('${safePath}')"><span>${icon} ${escHtml(ent.name)}</span><span class="muted">${ent.size} B</span></div>`;
    }).join("");
  } catch (err) {
    listEl.innerHTML = `<div class="muted" style="padding:8px;">${escHtml(err.message)}</div>`;
  }
}

function syncRevTxtPick() {
  const sel = document.getElementById("rev_txt_pick");
  if (sel && sel.value) {
    document.getElementById("rev_input_txt").value = sel.value;
  }
}

function runGeminiReview(mode) {
  const localParams = getLocalLlmParams();
  const isLocal = localParams.provider === "local";
  startTask("gemini_batch", {
    mode,
    ...localParams,
    source_lang: document.getElementById("batch_source_lang").value || "auto",
    target_lang: document.getElementById("batch_target_lang").value || "zh-CN",
    api_key: document.getElementById("batch_api_key").value,
    model: isLocal ? localParams.local_model : document.getElementById("batch_model").value,
    thinking_level: document.getElementById("batch_thinking").value,
    dict_file: document.getElementById("batch_dict").value,
    review_txt: document.getElementById("rev_input_txt").value,
    review_output: document.getElementById("rev_output_txt").value,
    review_report: document.getElementById("rev_report_log").value,
    state_file: document.getElementById("rev_state").value,
    batch_name: document.getElementById("rev_job_name").value,
    chunk_size: document.getElementById("rev_chunk_size").value,
    context_num: document.getElementById("batch_context_num").value,
    poll_interval: document.getElementById("batch_poll_interval").value,
  });
}

function openReviewReport() {
  const p = document.getElementById("rev_report_log").value.trim() || "work/review_audit.log";
  switchTab("tab-galtransl");
  loadAuxFile(p);
}

function openReviewedTxtInEditor() {
  const inTxt = document.getElementById("rev_input_txt").value.trim();
  const outVal = document.getElementById("rev_output_txt").value.trim();
  let target = outVal;
  if (!target || target.toLowerCase() === "auto") {
    const dot = inTxt.lastIndexOf(".");
    target = dot > 0 ? `${inTxt.slice(0, dot)}_reviewed${inTxt.slice(dot)}` : `${inTxt}_reviewed.txt`;
  }
  document.getElementById("ep_input_txt").value = target;
  switchTab("tab-epub");
  loadEpubTxt();
}

function sendEditorTxtToReviewer() {
  const cur = document.getElementById("ep_input_txt").value.trim();
  if (cur) document.getElementById("rev_input_txt").value = cur;
  switchTab("tab-batch");
}

async function copyDictPrompt() {
  const srcLang = document.getElementById("batch_source_lang")?.value || "auto";
  const tgtLang = document.getElementById("batch_target_lang")?.value || "zh-CN";
  const srcLabel = srcLang === "auto" ? "source" : srcLang;
  const prompt = currentLang === "en"
    ? `Read the following ${srcLabel} book/document text and extract all proper nouns, names, places, organizations, titles, and key terminology.\nOutput strictly in tab-separated glossary format (one entry per line, single Tab delimiter, no Markdown table or extra commentary):\nSource Term\\t${tgtLang} Translation\\tBrief note (role/context/definition)\nRequirements:\n1. List full names and frequently used standalone family/given names separately.\n2. Include only proper nouns and key terms, skipping ordinary everyday words.\n3. Keep translations consistent throughout the entire document.`
    : `请通读以下${srcLang === "auto" ? "原文" : srcLang}书籍或文档文本，提取所有人名、地名、组织名、职衔/称呼与关键专业术语。\n严格按 GalTransl GPT 字典格式输出（每行一条，使用单个 Tab 制表符分隔，不要输出 Markdown 表格或多余说明）：\n原文词条\\t${tgtLang} 译名\\t简短备注（身份/语境/定义）\n要求：\n1. 同一人物的全名与经常单独出现的姓/名分别列出。\n2. 只保留专有名词与核心术语，不要收录普通日常词汇。\n3. 译名保持全文统一。`;
  try {
    await navigator.clipboard.writeText(prompt);
    showToast(t("msgCopiedPrompt"));
  } catch {
    alert(prompt);
  }
}

async function loadAuxFile(path) {
  document.getElementById("aux_file_path").value = path;
  try {
    const data = await apiGet(`/api/file?path=${encodeURIComponent(path)}`);
    document.getElementById("aux_file_content").value = data.content || "";
    showToast(t("msgLoaded"));
  } catch (err) {
    document.getElementById("aux_file_content").value = "";
    alert(err.message);
  }
}

function loadAuxFileFromInput() {
  const path = document.getElementById("aux_file_path").value.trim();
  if (path) loadAuxFile(path);
}

async function loadAuxQuick(kind) {
  if (kind === "merge_log") {
    return loadAuxFile(document.getElementById("gt_merge_log").value.trim() || "work/merge_audit.log");
  }
  if (kind === "jp_txt") {
    return loadAuxFile(document.getElementById("gt_jp_txt").value.trim() || "work/book_jp_clean.txt");
  }
  const gtDir = getCurrentGtDir();
  if (kind === "dict") {
    const activeDict = (document.getElementById("batch_dict").value || "").trim();
    return loadAuxFile(activeDict || `${gtDir}/项目GPT字典.txt`);
  }
  if (kind === "project_config") {
    const cfgPath = `${gtDir}/config.yaml`;
    try {
      const data = await apiGet(`/api/file?path=${encodeURIComponent(cfgPath)}`);
      document.getElementById("aux_file_path").value = cfgPath;
      document.getElementById("aux_file_content").value = data.content || "";
      showToast(t("msgLoaded"));
    } catch {
      showToast(t("msgFallbackConfig"));
      return loadAuxFile("galtransl_config.yaml");
    }
  }
}

function toggleAuxBrowser() {
  const box = document.getElementById("auxBrowserBox");
  const isHidden = box.style.display === "none";
  box.style.display = isHidden ? "block" : "none";
  if (isHidden) {
    const curFile = document.getElementById("aux_file_path").value.trim();
    const startDir = extractParentDir(curFile) || getCurrentWorkDir() || ".";
    browseAuxDir(startDir);
  }
}

async function browseAuxDir(dirPath) {
  try {
    const res = await apiGet(`/api/browse?dir=${encodeURIComponent(dirPath || ".")}`);
    currentBrowseDir = res.dir;
    currentBrowseParent = res.parent || "";
    document.getElementById("auxBrowserPath").textContent = res.dir;
    document.getElementById("auxBrowserUpBtn").disabled = !currentBrowseParent;
    const listEl = document.getElementById("auxBrowserList");
    if (!res.entries.length) {
      listEl.innerHTML = `<div class="muted" style="padding:4px 6px;">(empty)</div>`;
      return;
    }
    listEl.innerHTML = res.entries.map(e => {
      const arg = JSON.stringify(e.path).replace(/"/g, "&quot;");
      if (e.is_dir) {
        return `<div class="browser-item" onclick="browseAuxDir(${arg})"><span>📁 ${escHtml(e.name)}/</span><span class="muted">dir</span></div>`;
      }
      if (e.is_text) {
        return `<div class="browser-item" onclick="loadAuxFile(${arg})"><span>📄 ${escHtml(e.name)}</span><span class="muted">${formatBytes(e.size)}</span></div>`;
      }
      return `<div class="browser-item disabled" title="${escHtml(t("msgNotTextFile"))}"><span>🗂 ${escHtml(e.name)}</span><span class="muted">${formatBytes(e.size)}</span></div>`;
    }).join("");
  } catch (err) {
    if (dirPath && dirPath !== ".") {
      browseAuxDir(".");
    } else {
      alert(err.message);
    }
  }
}

function browseAuxParent() {
  if (currentBrowseParent) browseAuxDir(currentBrowseParent);
}

function browseAuxWorkDir() {
  browseAuxDir(getCurrentWorkDir());
}

function browseAuxGtDir() {
  browseAuxDir(getCurrentGtDir());
}

async function saveAuxFile() {
  const path = document.getElementById("aux_file_path").value;
  const content = document.getElementById("aux_file_content").value;
  try {
    await apiPost("/api/file", { path, content });
    showToast(t("msgSaved"));
  } catch (err) {
    alert(err.message);
  }
}

function downloadFileById(inputId) {
  const p = document.getElementById(inputId).value.trim();
  if (p) window.location.href = `/api/download?path=${encodeURIComponent(p)}`;
}

function getEditorWinSize() {
  const el = document.getElementById("ep_win_size");
  return el ? Number(el.value || 0) : 500;
}

function commitEditorSlice() {
  if (!epFullLines.length) return;
  const ta = document.getElementById("ep_editor");
  const sliceLines = ta.value.split("\n");
  epFullLines.splice(epWinStart, epWinCount, ...sliceLines);
  epWinCount = sliceLines.length;
}

function renderEditorWindow(startIdx) {
  const ta = document.getElementById("ep_editor");
  const info = document.getElementById("epWinInfo");
  if (!epFullLines.length) {
    ta.value = "";
    epWinStart = 0;
    epWinCount = 0;
    if (info) info.textContent = "0 / 0";
    return;
  }
  const winSize = getEditorWinSize();
  if (winSize <= 0) {
    epWinStart = 0;
    epWinCount = epFullLines.length;
    ta.value = epFullLines.join("\n");
  } else {
    const clampedStart = Math.max(0, Math.min(startIdx, Math.max(0, epFullLines.length - 1)));
    const endIdx = Math.min(epFullLines.length, clampedStart + winSize);
    epWinStart = clampedStart;
    epWinCount = endIdx - clampedStart;
    ta.value = epFullLines.slice(clampedStart, endIdx).join("\n");
  }
  if (info) {
    info.textContent = `L${epWinStart + 1} - L${epWinStart + epWinCount} / ${epFullLines.length}`;
  }
}

function shiftEditorWindow(dir) {
  if (!epFullLines.length) return;
  commitEditorSlice();
  const winSize = getEditorWinSize();
  if (winSize <= 0) return;
  const step = Math.max(1, winSize - 20);
  renderEditorWindow(epWinStart + dir * step);
  document.getElementById("ep_editor").scrollTop = 0;
}

function changeEditorWinSize() {
  if (!epFullLines.length) return;
  commitEditorSlice();
  renderEditorWindow(epWinStart);
}

async function loadEpubTxt() {
  const path = document.getElementById("ep_input_txt").value.trim();
  if (!path) return;
  try {
    const data = await apiGet(`/api/file?path=${encodeURIComponent(path)}`);
    const raw = data.content || "";
    epFullLines = raw.split("\n");
    renderEditorWindow(0);
    editorDirty = false;
    lastSearchPos = 0;
    document.getElementById("editorStatus").textContent = `${path} (${epFullLines.length} lines)`;
    showToast(t("msgLoaded"));
  } catch (err) {
    alert(err.message);
  }
}

async function saveEpubTxt() {
  const path = document.getElementById("ep_input_txt").value.trim();
  if (!path) return;
  commitEditorSlice();
  const content = epFullLines.length ? epFullLines.join("\n") : document.getElementById("ep_editor").value;
  const totalLines = content.split("\n").length;
  try {
    await apiPost("/api/file", { path, content });
    editorDirty = false;
    document.getElementById("editorStatus").textContent = `${path} (${totalLines} lines)`;
    const info = document.getElementById("epWinInfo");
    if (info && epFullLines.length) {
      info.textContent = `L${epWinStart + 1} - L${epWinStart + epWinCount} / ${epFullLines.length}`;
    }
    showToast(t("msgSaved"));
    const tbody = document.getElementById("tocTableBody");
    if (tbody && tbody.children.length > 0) {
      await inspectToc(true);
    }
  } catch (err) {
    alert(err.message);
  }
}

function jumpToLine(lineNum) {
  commitEditorSlice();
  const ta = document.getElementById("ep_editor");
  const totalCount = epFullLines.length || ta.value.split("\n").length;
  const ln = Math.max(1, Math.min(Number(lineNum || document.getElementById("ep_jump_line").value || 1), totalCount));
  if (epFullLines.length) {
    const winSize = getEditorWinSize();
    if (winSize > 0 && (ln < epWinStart + 1 || ln > epWinStart + epWinCount)) {
      const targetStart = Math.max(0, (ln - 1) - Math.floor(winSize * 0.2));
      renderEditorWindow(targetStart);
    }
  }
  const relIdx = epFullLines.length ? ((ln - 1) - epWinStart) : (ln - 1);
  const lines = ta.value.split("\n");
  const clampedRel = Math.max(0, Math.min(relIdx, lines.length - 1));
  let pos = 0;
  for (let i = 0; i < clampedRel; i++) pos += lines[i].length + 1;
  ta.focus();
  ta.setSelectionRange(pos, pos + (lines[clampedRel] || "").length);
  const ratio = clampedRel / Math.max(1, lines.length);
  ta.scrollTop = Math.max(0, ratio * ta.scrollHeight - ta.clientHeight * 0.35);
}

function jumpToChapter(lineNum, title) {
  commitEditorSlice();
  const ta = document.getElementById("ep_editor");
  const lines = epFullLines.length ? epFullLines : ta.value.split("\n");
  const norm = s => String(s || "").trim().replace(/^#{1,3}\s+/, "").trim();
  const target = norm(title);
  if (!target) {
    jumpToLine(lineNum);
    return;
  }
  const baseIdx = Math.max(0, Math.min(Number(lineNum || 1) - 1, lines.length - 1));
  const curNorm = norm(lines[baseIdx]);
  if (curNorm === target || (target.length >= 2 && curNorm.includes(target))) {
    jumpToLine(baseIdx + 1);
    return;
  }
  for (let pass = 0; pass < 2; pass++) {
    for (let d = 1; d < lines.length; d++) {
      for (const idx of [baseIdx + d, baseIdx - d]) {
        if (idx < 0 || idx >= lines.length) continue;
        const lnNorm = norm(lines[idx]);
        if (pass === 0 ? lnNorm === target : (target.length >= 2 && lnNorm.includes(target))) {
          jumpToLine(idx + 1);
          return;
        }
      }
    }
  }
  jumpToLine(lineNum);
}

function findInEditor(kwOverride) {
  const kw = kwOverride || document.getElementById("ep_search_kw").value;
  if (!kw) return;
  commitEditorSlice();
  const ta = document.getElementById("ep_editor");
  const fullText = epFullLines.length ? epFullLines.join("\n") : ta.value;
  let idx = fullText.indexOf(kw, lastSearchPos);
  if (idx === -1 && lastSearchPos > 0) idx = fullText.indexOf(kw, 0);
  if (idx === -1) {
    showToast(t("msgNotFoundSearch"));
    return;
  }
  lastSearchPos = idx + kw.length;
  const targetLine = fullText.slice(0, idx).split("\n").length;
  const lineStartOffset = fullText.lastIndexOf("\n", idx - 1) + 1;
  const colOffset = idx - lineStartOffset;

  if (epFullLines.length) {
    const winSize = getEditorWinSize();
    if (winSize > 0 && (targetLine < epWinStart + 1 || targetLine > epWinStart + epWinCount)) {
      const targetStart = Math.max(0, (targetLine - 1) - Math.floor(winSize * 0.25));
      renderEditorWindow(targetStart);
    }
  }
  const relIdx = epFullLines.length ? ((targetLine - 1) - epWinStart) : (targetLine - 1);
  const lines = ta.value.split("\n");
  let pos = 0;
  for (let i = 0; i < relIdx; i++) pos += lines[i].length + 1;
  pos += colOffset;
  ta.focus();
  ta.setSelectionRange(pos, pos + kw.length);
  const ratio = relIdx / Math.max(1, lines.length);
  ta.scrollTop = Math.max(0, ratio * ta.scrollHeight - ta.clientHeight * 0.35);
}

function insertHeadingAtCursor() {
  const ta = document.getElementById("ep_editor");
  const pos = ta.selectionStart || 0;
  const lineStart = ta.value.lastIndexOf("\n", pos - 1) + 1;
  const before = ta.value.slice(0, lineStart);
  const after = ta.value.slice(lineStart);
  const headingLabel = t("defaultHeadingPlaceholder");
  const marker = `## ${headingLabel}\n\n`;
  ta.value = before + marker + after;
  ta.focus();
  ta.setSelectionRange(lineStart + 3, lineStart + 3 + headingLabel.length);
  editorDirty = true;
}

async function onUnmatchedChipClick(title) {
  document.getElementById("ep_search_kw").value = title;
  findInEditor(title);
  try { await navigator.clipboard.writeText("## " + title); } catch {}
  showToast(t("msgJumpSearch", title));
}

async function inspectToc(skipSave = false) {
  if (editorDirty && !skipSave) await saveEpubTxt();
  const payload = {
    input_txt: document.getElementById("ep_input_txt").value,
    title: document.getElementById("ep_title").value,
    detect_short_headings: document.getElementById("ep_short_headings").checked,
    drop_printed_toc: document.getElementById("ep_drop_toc").checked,
    no_auto_toc: document.getElementById("ep_no_auto_toc").checked,
    chapter_regex: document.getElementById("ep_chapter_regex").value,
  };
  try {
    const res = await apiPost("/api/inspect_toc", payload);
    document.getElementById("tocSummary").textContent = t(
      "msgTocStats",
      res.chapters.length,
      res.toc_titles.length,
      res.matched_count
    );
    const wrap = document.getElementById("unmatchedWrap");
    const chips = document.getElementById("unmatchedChips");
    if (res.unmatched_toc && res.unmatched_toc.length) {
      wrap.style.display = "block";
      chips.innerHTML = res.unmatched_toc.map(
        u => `<button class="chip-btn" onclick="onUnmatchedChipClick(${JSON.stringify(u).replace(/"/g, '&quot;')})">${escHtml(u)}</button>`
      ).join("");
    } else {
      wrap.style.display = "none";
      chips.innerHTML = "";
    }
    const tbody = document.getElementById("tocTableBody");
    tbody.innerHTML = res.chapters.map((ch, idx) => `
      <tr class="clickable" onclick="jumpToChapter(${ch.line_no}, ${JSON.stringify(ch.title).replace(/"/g, '&quot;')})">
        <td>${idx + 1}</td>
        <td>L${ch.line_no}</td>
        <td>${escHtml(ch.title)}</td>
        <td><span class="src-tag">${escHtml(t("src_" + (ch.source || "default")))}</span></td>
        <td>${ch.blocks}</td>
      </tr>
    `).join("");
  } catch (err) {
    alert(err.message);
  }
}

async function generateAnnotatedTxt() {
  if (editorDirty) await saveEpubTxt();
  const annPath = document.getElementById("ep_annotate").value.trim() || "work/book_annotated.txt";
  await startTask("txt_to_epub", {
    input_txt: document.getElementById("ep_input_txt").value,
    title: document.getElementById("ep_title").value,
    detect_short_headings: document.getElementById("ep_short_headings").checked,
    drop_printed_toc: document.getElementById("ep_drop_toc").checked,
    no_auto_toc: document.getElementById("ep_no_auto_toc").checked,
    chapter_regex: document.getElementById("ep_chapter_regex").value,
    annotate: annPath,
    inspect: true,
  });
  document.getElementById("ep_input_txt").value = annPath;
  setTimeout(loadEpubTxt, 900);
}

function onEpImgCompressChange() {
  const mode = document.getElementById("ep_img_compress")?.value || "jpeg";
  const qEl = document.getElementById("ep_img_quality");
  const dEl = document.getElementById("ep_img_max_dim");
  if (qEl) qEl.disabled = (mode !== "jpeg");
  if (dEl) dEl.disabled = (mode === "off");
}

async function buildEpubFromTxt() {
  if (editorDirty) await saveEpubTxt();
  await startTask("txt_to_epub", {
    input_txt: document.getElementById("ep_input_txt").value,
    title: document.getElementById("ep_title").value,
    author: document.getElementById("ep_author").value,
    output: document.getElementById("ep_output").value,
    images_dir: document.getElementById("ep_images_dir").value,
    cover: document.getElementById("ep_cover").value,
    chapter_regex: document.getElementById("ep_chapter_regex").value,
    detect_short_headings: document.getElementById("ep_short_headings").checked,
    drop_printed_toc: document.getElementById("ep_drop_toc").checked,
    no_auto_toc: document.getElementById("ep_no_auto_toc").checked,
    image_compress: document.getElementById("ep_img_compress")?.value || "jpeg",
    image_quality: document.getElementById("ep_img_quality")?.value || "85",
    image_max_dim: document.getElementById("ep_img_max_dim")?.value || "1600",
    lang: document.getElementById("batch_target_lang")?.value || "zh-CN",
  });
}

document.getElementById("ocr_output").addEventListener("change", e => {
  const val = e.target.value.trim();
  const dir = extractParentDir(val);
  if (dir) syncPipelineWorkDir(dir, { ocrOutputPath: val, source: "ocr_output" });
});
document.getElementById("gt_input").addEventListener("change", e => {
  const val = e.target.value.trim();
  const dir = extractParentDir(val);
  if (dir) syncPipelineWorkDir(dir, { ocrOutputPath: val, source: "gt_input" });
});
document.getElementById("cap_output_dir").addEventListener("change", e => syncImagesDir(e.target.value, "cap_output_dir"));
document.getElementById("ocr_input_dir").addEventListener("change", e => syncImagesDir(e.target.value, "ocr_input_dir"));

document.getElementById("ep_editor").addEventListener("input", () => { editorDirty = true; });
document.addEventListener("keydown", e => {
  const tag = (e.target && e.target.tagName || "").toUpperCase();
  const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target && e.target.isContentEditable);

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    if (document.getElementById("tab-epub")?.classList.contains("active")) {
      e.preventDefault();
      saveEpubTxt();
      return;
    }
    if (document.getElementById("tab-galtransl")?.classList.contains("active")) {
      e.preventDefault();
      saveAuxFile();
      return;
    }
    if (document.getElementById("tab-galgame")?.classList.contains("active")) {
      e.preventDefault();
      saveGalAuxFile();
      return;
    }
    if (document.getElementById("tab-images")?.classList.contains("active")) {
      e.preventDefault();
      saveCroppedImage();
      return;
    }
  }

  // Alt+1..8 quick tab switch across visible tabs
  if (e.altKey && !e.ctrlKey && !e.metaKey && /^[1-8]$/.test(e.key)) {
    const visibleTabs = Array.from(document.querySelectorAll(".tab-btn")).filter(b => b.style.display !== "none");
    const idx = parseInt(e.key, 10) - 1;
    if (visibleTabs[idx]) {
      e.preventDefault();
      switchTab(visibleTabs[idx].dataset.tab);
      return;
    }
  }

  // Image Workbench keyboard shortcuts
  if (document.getElementById("tab-images")?.classList.contains("active")) {
    const dlg = document.getElementById("wbLightboxDialog");
    if (dlg && dlg.open) return;
    if ((e.ctrlKey || e.metaKey) && !isTyping) {
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {
        e.preventDefault();
        undoWbCrop();
        return;
      }
      if (k === "y" || (k === "z" && e.shiftKey)) {
        e.preventDefault();
        redoWbCrop();
        return;
      }
    }
    if (!isTyping && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepWbGallery(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepWbGallery(1);
      } else if (e.key === "Escape") {
        e.preventDefault();
        applyCropPreset("reset");
      } else if (e.key.toLowerCase() === "r") {
        e.preventDefault();
        rotateWbImage(90);
      } else if (e.key.toLowerCase() === "a") {
        e.preventDefault();
        autoTrimCropBox();
      }
    }
  }
});

const PERSIST_IDS = [
  "cap_cdp_url", "cap_wait",
  "cap_browser_url", "cap_direction", "cap_target_url",
  "cap_browser_choice", "cap_browser_custom_path", "cap_browser_profile",
  "ocr_provider", "ocr_api_base", "ocr_model", "ocr_api_key",
  "ocr_gemini_model", "ocr_gemini_api_base",
  "ocr_thinking", "ocr_split_spread", "ocr_spread_direction",
  "ocr_crop", "ocr_temp", "ocr_pen",
  "ocr_workers", "ocr_limit", "ocr_max_tokens", "ocr_max_side",
  "ocr_retry_failed", "ocr_force", "ocr_no_kwargs",
  "gt_max_paras", "gt_max_merge", "gt_chapter_regex",
  "gt_cross_only", "gt_no_split", "gt_keep_indent", "gt_keep_pgnum",
  "batch_provider", "batch_source_lang", "batch_target_lang", "batch_model", "batch_thinking", "batch_chunk_size", "batch_context_num",
  "workflow_mode",
  "batch_limit_files", "batch_poll_interval",
  "batch_skip_punct", "batch_pack_small", "batch_compact_glossary", "batch_translate_names",
  "gal_chunk_size", "gal_context_num", "gal_limit_files",
  "local_api_base", "local_model", "local_api_key", "local_context_length", "local_max_tokens",
  "local_thinking", "local_temperature", "local_presence_penalty", "local_workers", "local_timeout",
  "rev_chunk_size",
  "rec_quote_style", "rec_no_indent", "rec_no_blank", "rec_img_compress",
  "ep_win_size", "ep_chapter_regex", "ep_img_compress", "ep_img_quality", "ep_img_max_dim",
  "ep_short_headings", "ep_drop_toc", "ep_no_auto_toc",
];

function collectGuiSettings() {
  const out = {};
  PERSIST_IDS.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    out[id] = el.type === "checkbox" ? Boolean(el.checked) : el.value;
  });
  return out;
}

function applyGuiSettings(obj) {
  if (!obj || typeof obj !== "object") return;
  PERSIST_IDS.forEach(id => {
    if (!(id in obj)) return;
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === "checkbox") {
      el.checked = Boolean(obj[id]);
    } else if (obj[id] !== undefined && obj[id] !== null) {
      let val = String(obj[id]);
      if (id === "local_thinking" && val === "on") val = "low";
      if (id === "batch_model" && val === "gemini-4-hydrogen") val = "gemini-4-helium";
      if (id === "batch_model" && val && el.tagName === "SELECT") {
        const exists = Array.from(el.options).some(opt => opt.value === val);
        if (!exists) {
          const opt = document.createElement("option");
          opt.value = val;
          opt.textContent = formatGeminiModelLabel(val);
          el.appendChild(opt);
        }
      }
      el.value = val;
    }
  });
  onEpImgCompressChange();
  syncTokenSavingOpt("skip_punct", document.getElementById("batch_skip_punct")?.checked ?? true, { silent: true });
  syncTokenSavingOpt("pack_small", document.getElementById("batch_pack_small")?.checked ?? true, { silent: true });
  syncTokenSavingOpt("compact_glossary", document.getElementById("batch_compact_glossary")?.checked ?? true, { silent: true });
  syncTokenSavingOpt("translate_names", document.getElementById("batch_translate_names")?.checked ?? true, { silent: true });
  switchWorkflowMode(document.getElementById("workflow_mode")?.value || "novel", { silent: true });
}

let _saveSettingsTimer = null;
function saveGuiSettingsDebounced() {
  const settings = collectGuiSettings();
  try {
    localStorage.setItem("bw_gui_settings_v1", JSON.stringify(settings));
    const remEl = document.getElementById("batch_remember_key");
    const keyEl = document.getElementById("batch_api_key");
    if (remEl && remEl.checked && keyEl) {
      localStorage.setItem("bw_gui_gemini_key", keyEl.value);
    } else {
      localStorage.removeItem("bw_gui_gemini_key");
    }
  } catch {}
  clearTimeout(_saveSettingsTimer);
  _saveSettingsTimer = setTimeout(() => {
    apiPost("/api/settings", { settings }).catch(() => {});
  }, 400);
}

async function initGuiSettings() {
  let hasLocalBase = false;
  let savedBrowserChoice = "auto";
  try {
    const raw = localStorage.getItem("bw_gui_settings_v1");
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed.local_api_base === "string" && parsed.local_api_base.trim()) {
        hasLocalBase = true;
      }
      if (parsed && typeof parsed.cap_browser_choice === "string" && parsed.cap_browser_choice.trim()) {
        savedBrowserChoice = parsed.cap_browser_choice.trim();
      }
      applyGuiSettings(parsed);
    }
    const savedKey = localStorage.getItem("bw_gui_gemini_key");
    const remEl = document.getElementById("batch_remember_key");
    const keyEl = document.getElementById("batch_api_key");
    if (savedKey !== null && remEl && keyEl) {
      remEl.checked = true;
      keyEl.value = savedKey;
    }
  } catch {}

  PERSIST_IDS.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("change", saveGuiSettingsDebounced);
    if (el.type !== "checkbox" && el.tagName !== "SELECT") {
      el.addEventListener("input", saveGuiSettingsDebounced);
    }
  });
  ["batch_api_key", "batch_remember_key"].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("change", saveGuiSettingsDebounced);
    if (el.type !== "checkbox") el.addEventListener("input", saveGuiSettingsDebounced);
  });

  try {
    const res = await apiGet("/api/settings");
    if (res && res.settings && Object.keys(res.settings).length > 0) {
      if (typeof res.settings.local_api_base === "string" && res.settings.local_api_base.trim()) {
        hasLocalBase = true;
      }
      if (typeof res.settings.cap_browser_choice === "string" && res.settings.cap_browser_choice.trim()) {
        savedBrowserChoice = res.settings.cap_browser_choice.trim();
      }
      applyGuiSettings(res.settings);
      try {
        localStorage.setItem("bw_gui_settings_v1", JSON.stringify(collectGuiSettings()));
      } catch {}
    }
  } catch {}

  if (!hasLocalBase) {
    const ocrBase = (document.getElementById("ocr_api_base")?.value || "").trim();
    const localBaseEl = document.getElementById("local_api_base");
    if (ocrBase && localBaseEl) {
      localBaseEl.value = ocrBase;
    }
  }
  await loadDetectedBrowsers(savedBrowserChoice);
  onProviderChange();
  onOcrProviderChange();
  onBrowserChoiceChange();
  switchWorkflowMode(document.getElementById("workflow_mode")?.value || "novel", { silent: true });
  ["batch_model", "batch_thinking", "batch_source_lang", "batch_target_lang", "local_model", "local_thinking", "local_workers"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", updateGalEngineSummary);
  });
  checkCdpStatus(false);
}

// ==================== IMAGE WORKBENCH & CANVAS CROPPER ====================
let wbData = null;
let wbFilter = "all"; // all | manifest | cropped | used
let wbDensity = localStorage.getItem("bw_gui_wb_density") || "md"; // sm | md | lg
let wbDisplayedGallery = [];
let wbSelectedItem = null; // { kind: "screenshot"|"cropped", name, path, bbox?, source_page?, mtime_ms? }
let wbCropImg = null;
let wbRotatedCanvas = null;
let wbRotateDeg = 0; // 0 | 90 | 180 | 270
let wbZoom = "fit"; // "fit" | 0.5 | 0.75 | 1 | 1.5 | 2
const WB_ZOOM_STEPS = ["fit", 0.5, 0.75, 1, 1.5, 2];
let wbAspectRatio = "free";
let wbCropBox = [0, 0, 1000, 1000]; // normalized 0..1000 [x1, y1, x2, y2]
let wbCropHistory = [[0, 0, 1000, 1000]];
let wbCropHistoryIdx = 0;
let wbDragState = null;

function getWbThumbUrl(path, mtimeMs = 0, w = 320) {
  const qs = new URLSearchParams({ path: String(path || ""), w: String(w) });
  if (mtimeMs) qs.set("v", String(mtimeMs));
  return `/api/image/thumb?${qs.toString()}`;
}

function getWbFullUrl(path, mtimeMs = 0) {
  const qs = new URLSearchParams({ path: String(path || "") });
  if (mtimeMs) qs.set("v", String(mtimeMs));
  return `/api/image?${qs.toString()}`;
}

function getWbActiveSourceCanvas() {
  if (!wbCropImg) return null;
  if (wbRotateDeg === 0) return wbCropImg;
  return wbRotatedCanvas || wbCropImg;
}

function getWbSourceDims() {
  if (!wbCropImg) return { w: 0, h: 0 };
  if (wbRotateDeg === 90 || wbRotateDeg === 270) {
    return { w: wbCropImg.naturalHeight, h: wbCropImg.naturalWidth };
  }
  return { w: wbCropImg.naturalWidth, h: wbCropImg.naturalHeight };
}

function rebuildWbRotatedCanvas() {
  if (!wbCropImg || wbRotateDeg === 0) {
    wbRotatedCanvas = null;
    return;
  }
  const rad = (wbRotateDeg * Math.PI) / 180;
  const swap = wbRotateDeg === 90 || wbRotateDeg === 270;
  const cw = swap ? wbCropImg.naturalHeight : wbCropImg.naturalWidth;
  const ch = swap ? wbCropImg.naturalWidth : wbCropImg.naturalHeight;
  const off = document.createElement("canvas");
  off.width = cw;
  off.height = ch;
  const octx = off.getContext("2d");
  octx.translate(cw / 2, ch / 2);
  octx.rotate(rad);
  octx.drawImage(wbCropImg, -wbCropImg.naturalWidth / 2, -wbCropImg.naturalHeight / 2);
  wbRotatedCanvas = off;
}

function resetWbCropHistory(box) {
  wbCropHistory = [[...box]];
  wbCropHistoryIdx = 0;
  updateWbUndoRedoButtons();
}

function pushWbCropHistory(box) {
  const rounded = box.map(v => Math.round(v));
  const cur = wbCropHistory[wbCropHistoryIdx];
  if (cur && cur.every((v, i) => Math.abs(v - rounded[i]) < 1)) return;
  wbCropHistory = wbCropHistory.slice(0, wbCropHistoryIdx + 1);
  wbCropHistory.push([...rounded]);
  if (wbCropHistory.length > 40) wbCropHistory.shift();
  wbCropHistoryIdx = wbCropHistory.length - 1;
  updateWbUndoRedoButtons();
}

function updateWbUndoRedoButtons() {
  const uBtn = document.getElementById("btnWbUndo");
  const rBtn = document.getElementById("btnWbRedo");
  if (uBtn) uBtn.disabled = wbCropHistoryIdx <= 0;
  if (rBtn) rBtn.disabled = wbCropHistoryIdx >= wbCropHistory.length - 1;
}

function undoWbCrop() {
  if (wbCropHistoryIdx <= 0) return;
  wbCropHistoryIdx -= 1;
  wbCropBox = [...wbCropHistory[wbCropHistoryIdx]];
  updateWbUndoRedoButtons();
  drawWbCropCanvas();
  updateWbCropMeta();
}

function redoWbCrop() {
  if (wbCropHistoryIdx >= wbCropHistory.length - 1) return;
  wbCropHistoryIdx += 1;
  wbCropBox = [...wbCropHistory[wbCropHistoryIdx]];
  updateWbUndoRedoButtons();
  drawWbCropCanvas();
  updateWbCropMeta();
}

function syncWbTxtPick() {
  const sel = document.getElementById("wb_txt_pick");
  if (sel && sel.value) {
    document.getElementById("wb_txt_path").value = sel.value;
    const resBox = document.getElementById("wbTxtSearchResults");
    if (resBox) resBox.style.display = "none";
    refreshImageWorkbench();
  }
}

function setWbFilter(mode) {
  wbFilter = mode;
  ["wbFilterAll", "wbFilterManifest", "wbFilterCrop", "wbFilterUsed"].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    const active =
      (id === "wbFilterAll" && mode === "all") ||
      (id === "wbFilterManifest" && mode === "manifest") ||
      (id === "wbFilterCrop" && mode === "cropped") ||
      (id === "wbFilterUsed" && mode === "used");
    el.classList.toggle("primary", active);
  });
  renderWbGallery(true);
}

function setWbDensity(size, opts = {}) {
  wbDensity = ["sm", "md", "lg"].includes(size) ? size : "md";
  const grid = document.getElementById("wbThumbGrid");
  if (grid) {
    grid.classList.remove("size-sm", "size-md", "size-lg");
    grid.classList.add(`size-${wbDensity}`);
  }
  ["sm", "md", "lg"].forEach(s => {
    const btn = document.getElementById(`wbDens${s[0].toUpperCase()}${s.slice(1)}`);
    if (btn) btn.classList.toggle("active", s === wbDensity);
  });
  if (!opts.silent) {
    try { localStorage.setItem("bw_gui_wb_density", wbDensity); } catch {}
  }
}

function setWbZoom(z) {
  wbZoom = z;
  const lbl = document.getElementById("wbZoomLabel");
  if (lbl) lbl.textContent = z === "fit" ? t("btnWbZoomFit") : `${Math.round(Number(z) * 100)}%`;
  drawWbCropCanvas();
}

function adjustWbZoom(delta) {
  let idx = WB_ZOOM_STEPS.indexOf(wbZoom);
  if (idx < 0) idx = 0;
  const next = Math.max(0, Math.min(WB_ZOOM_STEPS.length - 1, idx + delta));
  setWbZoom(WB_ZOOM_STEPS[next]);
}

function rotateWbImage(deltaDeg) {
  if (!wbCropImg) return;
  wbRotateDeg = (wbRotateDeg + deltaDeg + 360) % 360;
  const badge = document.getElementById("wbRotBadge");
  if (badge) badge.textContent = `${wbRotateDeg}°`;
  rebuildWbRotatedCanvas();
  wbCropBox = [0, 0, 1000, 1000];
  resetWbCropHistory(wbCropBox);
  drawWbCropCanvas();
  updateWbCropMeta();
}

function onWbAspectChange() {
  const sel = document.getElementById("wb_aspect_ratio");
  wbAspectRatio = sel ? sel.value : "free";
  if (wbAspectRatio !== "free" && wbCropImg) {
    wbCropBox = fitBoxToAspect(wbCropBox, wbAspectRatio, "center");
    pushWbCropHistory(wbCropBox);
    drawWbCropCanvas();
    updateWbCropMeta();
  }
}

function parseAspectRatioValue(val) {
  if (!val || val === "free") return 0;
  const parts = String(val).split(":").map(Number);
  if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) return parts[0] / parts[1];
  return 0;
}

function fitBoxToAspect(box, ratioStr, anchor = "center") {
  const targetRatio = parseAspectRatioValue(ratioStr);
  const { w, h } = getWbSourceDims();
  if (!targetRatio || !w || !h) return box;
  let [x1, y1, x2, y2] = box;
  const bwPx = Math.max(8, ((x2 - x1) / 1000) * w);
  const bhPx = Math.max(8, ((y2 - y1) / 1000) * h);
  let newWPx = bwPx;
  let newHPx = bwPx / targetRatio;
  if (newHPx > bhPx) {
    newHPx = bhPx;
    newWPx = bhPx * targetRatio;
  }
  const nw = Math.min(1000, (newWPx / w) * 1000);
  const nh = Math.min(1000, (newHPx / h) * 1000);
  if (anchor === "center") {
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    x1 = Math.max(0, Math.min(1000 - nw, cx - nw / 2));
    y1 = Math.max(0, Math.min(1000 - nh, cy - nh / 2));
    return [x1, y1, x1 + nw, y1 + nh];
  }
  return [x1, y1, Math.min(1000, x1 + nw), Math.min(1000, y1 + nh)];
}

function onWbCoordInput() {
  if (!wbCropImg) return;
  let x1 = Math.max(0, Math.min(980, Number(document.getElementById("wb_coord_x1")?.value || 0)));
  let y1 = Math.max(0, Math.min(980, Number(document.getElementById("wb_coord_y1")?.value || 0)));
  let x2 = Math.max(x1 + 20, Math.min(1000, Number(document.getElementById("wb_coord_x2")?.value || 1000)));
  let y2 = Math.max(y1 + 20, Math.min(1000, Number(document.getElementById("wb_coord_y2")?.value || 1000)));
  wbCropBox = [x1, y1, x2, y2];
  pushWbCropHistory(wbCropBox);
  drawWbCropCanvas();
  updateWbCropMeta();
}

function onWbInsertPosChange() {
  const pos = document.getElementById("wb_insert_pos").value;
  document.getElementById("wbInsertLineRow").style.display = pos === "after_line" ? "flex" : "none";
  document.getElementById("wbInsertQueryRow").style.display = pos === "after_query" ? "flex" : "none";
}

async function refreshImageWorkbench() {
  const imgDir = (document.getElementById("wb_images_dir").value || "").trim();
  const workDir = (document.getElementById("wb_work_dir").value || "work").trim();
  const txtPath = (document.getElementById("wb_txt_path").value || "").trim();
  try {
    const qs = new URLSearchParams({
      images_dir: imgDir,
      work_dir: workDir,
      txt_path: txtPath,
    });
    wbData = await apiGet(`/api/images/list?${qs.toString()}`);
    const badge = document.getElementById("wbBackendModeBadge");
    if (badge) badge.textContent = wbData.has_pil ? "Pillow + Canvas" : "Canvas PNG";
    renderWbGallery(true);
    renderWbPlacements();
    if (wbSelectedItem) {
      // Refresh selected item metadata (mtime_ms/bbox/source_page) if it still exists
      const pool = wbSelectedItem.kind === "cropped" ? (wbData.cropped || []) : (wbData.screenshots || []);
      const refreshed = pool.find(x => x.path === wbSelectedItem.path);
      if (refreshed) {
        wbSelectedItem = { ...refreshed, kind: wbSelectedItem.kind };
        updateWbContextButtons();
      }
    }
    if (!wbSelectedItem) {
      const first = (wbData.cropped && wbData.cropped[0]) || (wbData.screenshots && wbData.screenshots[0]);
      if (first) {
        const kind = (wbData.cropped && wbData.cropped[0]) ? "cropped" : "screenshot";
        selectWbImage(kind, first.name, first.path, first.bbox || null, first);
      } else {
        wbCropImg = null;
        wbRotatedCanvas = null;
        drawWbCropCanvas();
        drawWbPreviewCanvas();
        updateWbCropMeta();
      }
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

function updateWbFilterCounts() {
  if (!wbData) return;
  const shots = wbData.screenshots || [];
  const crops = wbData.cropped || [];
  const manifestShots = shots.filter(x => x.in_manifest);
  const usedCount = crops.filter(x => x.in_txt).length + shots.filter(x => x.in_txt).length;
  const setTxt = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = String(val); };
  setTxt("wbCntAll", shots.length);
  setTxt("wbCntManifest", manifestShots.length);
  setTxt("wbCntCrop", crops.length);
  setTxt("wbCntUsed", usedCount);
}

function updateWbGallerySelectionDom() {
  const grid = document.getElementById("wbThumbGrid");
  const navEl = document.getElementById("wbNavIndex");
  if (!grid) return;
  let activeIdx = -1;
  const cards = grid.querySelectorAll(".img-card[data-idx]");
  cards.forEach(card => {
    const idx = parseInt(card.dataset.idx, 10);
    const item = wbDisplayedGallery[idx];
    const isAct = Boolean(wbSelectedItem && item && item.path === wbSelectedItem.path);
    card.classList.toggle("active", isAct);
    if (isAct) activeIdx = idx;
  });
  if (navEl) {
    navEl.textContent = wbDisplayedGallery.length
      ? `${activeIdx >= 0 ? activeIdx + 1 : 0} / ${wbDisplayedGallery.length}`
      : "0 / 0";
  }
  if (activeIdx >= 0) {
    const activeCard = grid.querySelector(`.img-card[data-idx="${activeIdx}"]`);
    if (activeCard && typeof activeCard.scrollIntoView === "function") {
      activeCard.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }
}

function renderWbGallery(rebuildDom = true) {
  const grid = document.getElementById("wbThumbGrid");
  const stats = document.getElementById("wbGalleryStats");
  if (!grid || !wbData) return;
  updateWbFilterCounts();

  if (!rebuildDom) {
    updateWbGallerySelectionDom();
    return;
  }

  const q = (document.getElementById("wb_search").value || "").trim().toLowerCase();

  let items = [];
  if (wbFilter === "cropped") {
    items = (wbData.cropped || []).map(x => ({ ...x, kind: "cropped" }));
  } else if (wbFilter === "manifest") {
    items = (wbData.screenshots || []).filter(x => x.in_manifest).map(x => ({ ...x, kind: "screenshot" }));
  } else if (wbFilter === "used") {
    const usedShots = (wbData.screenshots || []).filter(x => x.in_txt).map(x => ({ ...x, kind: "screenshot" }));
    const usedCrops = (wbData.cropped || []).filter(x => x.in_txt).map(x => ({ ...x, kind: "cropped" }));
    items = [...usedCrops, ...usedShots];
  } else {
    items = (wbData.screenshots || []).map(x => ({ ...x, kind: "screenshot" }));
  }

  if (q) {
    items = items.filter(x => x.name.toLowerCase().includes(q) || (x.source_page || "").toLowerCase().includes(q));
  }

  const scCount = (wbData.screenshots || []).length;
  const crCount = (wbData.cropped || []).length;
  const txtCount = (wbData.txt_placements || []).length;
  stats.textContent = t("wbStatsSummary", scCount, crCount, txtCount);

  if (!items.length) {
    wbDisplayedGallery = [];
    grid.innerHTML = `<div class="muted" style="grid-column:1/-1; padding:22px; text-align:center;">--</div>`;
    const navEl = document.getElementById("wbNavIndex");
    if (navEl) navEl.textContent = "0 / 0";
    return;
  }

  wbDisplayedGallery = items;
  const thumbW = wbDensity === "lg" ? 420 : (wbDensity === "sm" ? 220 : 320);
  grid.innerHTML = items.map((item, idx) => {
    const active = wbSelectedItem && wbSelectedItem.path === item.path ? "active" : "";
    let badge = "";
    if (item.kind === "cropped") {
      badge = `<span class="img-badge ok">crop</span>`;
    } else if (item.cropped_files && item.cropped_files.length) {
      badge = `<span class="img-badge ok">${escHtml(t("wbBadgeCropped"))}</span>`;
    } else if (item.in_txt) {
      badge = `<span class="img-badge">TXT</span>`;
    } else if (item.in_manifest) {
      badge = `<span class="img-badge warn">ILL</span>`;
    }
    const delBtn = item.kind === "cropped"
      ? `<button class="img-card-del" type="button" title="${escHtml(t("wbDeleteBtn"))}" onclick="event.stopPropagation(); deleteWbCroppedByIdx(${idx})">×</button>`
      : "";
    return `
      <div class="img-card ${active}" data-idx="${idx}" onclick="selectWbGalleryIdx(${idx})" ondblclick="selectWbGalleryIdx(${idx}); openWbLightbox();">
        <div class="img-thumb-wrap">
          <img class="img-thumb" loading="lazy" decoding="async" src="${getWbThumbUrl(item.path, item.mtime_ms || 0, thumbW)}" alt="${escHtml(item.name)}"/>
          ${delBtn}
        </div>
        <div class="img-card-foot">
          <span class="img-card-name" title="${escHtml(item.name)} (${formatBytes(item.size || 0)})">${escHtml(item.name)}</span>
          <span>${badge}</span>
        </div>
      </div>
    `;
  }).join("");
  updateWbGallerySelectionDom();
}

function stepWbGallery(delta) {
  if (!wbDisplayedGallery.length) return;
  let cur = wbSelectedItem
    ? wbDisplayedGallery.findIndex(x => x.path === wbSelectedItem.path)
    : -1;
  if (cur < 0) {
    cur = delta > 0 ? 0 : wbDisplayedGallery.length - 1;
  } else {
    cur = (cur + delta + wbDisplayedGallery.length) % wbDisplayedGallery.length;
  }
  selectWbGalleryIdx(cur);
}

function selectWbGalleryIdx(idx) {
  const item = wbDisplayedGallery[idx];
  if (!item) return;
  selectWbImage(item.kind, item.name, item.path, item.bbox || null, item);
}

function deleteWbCroppedByIdx(idx) {
  const item = wbDisplayedGallery[idx];
  if (item) deleteWbCropped(item.name);
}

function selectWbPlacementSource(idx) {
  const pl = (wbData && wbData.txt_placements || [])[idx];
  if (!pl || !pl.resolved_path) return;
  selectWbImage(pl.is_cropped ? "cropped" : "screenshot", pl.page, pl.resolved_path, null, {
    mtime_ms: pl.resolved_mtime_ms || 0,
  });
}

async function jumpWbPlacementToEditor(lineNo) {
  const wbTxt = (document.getElementById("wb_txt_path")?.value || "").trim();
  const epInput = document.getElementById("ep_input_txt");
  switchTab("tab-epub");
  if (wbTxt && epInput && epInput.value.trim() !== wbTxt) {
    epInput.value = wbTxt;
    await loadEpubTxt();
  } else if (!epFullLines.length && wbTxt) {
    if (epInput) epInput.value = wbTxt;
    await loadEpubTxt();
  }
  jumpToLine(lineNo);
}

function renderWbPlacements() {
  const listEl = document.getElementById("wbPlacementsList");
  const countEl = document.getElementById("wbPlacementsCount");
  if (!listEl || !wbData) return;
  const placements = wbData.txt_placements || [];
  if (countEl) countEl.textContent = `${placements.length}`;
  if (!placements.length) {
    listEl.innerHTML = `<div class="muted" style="padding:10px;">--</div>`;
    return;
  }
  listEl.innerHTML = placements.map((pl, idx) => {
    const missing = !pl.resolved_path;
    const thumb = !missing
      ? `<img class="placement-thumb" loading="lazy" decoding="async" onclick="selectWbPlacementSource(${idx})" src="${getWbThumbUrl(pl.resolved_path, pl.resolved_mtime_ms || 0, 160)}" alt="${escHtml(pl.page)}"/>`
      : `<div class="placement-thumb" style="display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--err-text);">!</div>`;
    const snippet = [pl.prev_snippet, pl.next_snippet].filter(Boolean).join(" / ");
    return `
      <div class="placement-item ${missing ? "missing" : ""}">
        ${thumb}
        <div class="placement-body">
          <div>
            <strong>L${pl.line_no}: ${escHtml(pl.page)}</strong>
            ${pl.is_cropped ? '<span class="img-badge ok" style="margin-left:4px;">crop</span>' : ''}
            ${missing ? `<span class="img-badge err" style="margin-left:4px;">${escHtml(t("wbMissingFileBadge"))}</span>` : ''}
          </div>
          <div class="placement-snippet" title="${escHtml(snippet)}">${escHtml(snippet || "--")}</div>
          <div class="btn-row" style="margin-top:6px;">
            ${!missing ? `<button class="btn xs" type="button" onclick="selectWbPlacementSource(${idx})">${escHtml(t("wbCropSourceBtn"))}</button>` : ""}
            <button class="btn xs" type="button" onclick="jumpWbPlacementToEditor(${pl.line_no})">${escHtml(t("wbJumpEditorBtn"))}</button>
            <button class="btn xs" type="button" onclick="replaceTxtPlacement(${pl.line_no})">${escHtml(t("wbReplaceBtn"))}</button>
            <button class="btn xs danger" type="button" onclick="removeTxtPlacement(${pl.line_no})">${escHtml(t("wbDeleteBtn"))}</button>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function suggestCropFilename(name, kind) {
  if (kind === "cropped") return name;
  const dot = name.lastIndexOf(".");
  const stem = dot > 0 ? name.slice(0, dot) : name;
  return `${stem}_illust1.png`;
}

function updateWbContextButtons() {
  const srcBtn = document.getElementById("btnWbOpenSource");
  const bboxBtn = document.getElementById("btnPresetManifestBbox");
  if (srcBtn) {
    const hasSrc = Boolean(wbSelectedItem && wbSelectedItem.kind === "cropped" && wbSelectedItem.source_page);
    srcBtn.style.display = hasSrc ? "" : "none";
  }
  if (bboxBtn) {
    const hasBbox = Boolean(wbSelectedItem && Array.isArray(wbSelectedItem.bbox) && wbSelectedItem.bbox.length === 4);
    bboxBtn.style.display = hasBbox ? "" : "none";
  }
}

function openWbSourcePage() {
  if (!wbSelectedItem || !wbSelectedItem.source_page || !wbData) return;
  const srcShot = (wbData.screenshots || []).find(s => s.name === wbSelectedItem.source_page);
  if (!srcShot) {
    showToast(wbSelectedItem.source_page, "error");
    return;
  }
  const savedBbox = wbSelectedItem.bbox || srcShot.bbox || null;
  const targetOutName = wbSelectedItem.name;
  selectWbImage("screenshot", srcShot.name, srcShot.path, savedBbox, srcShot);
  document.getElementById("wb_crop_out_name").value = targetOutName;
  if (Array.isArray(savedBbox) && savedBbox.length === 4) {
    wbCropBox = savedBbox.map(v => Math.max(0, Math.min(1000, Number(v) || 0)));
    resetWbCropHistory(wbCropBox);
  }
}

function applyManifestBbox() {
  if (!wbSelectedItem || !Array.isArray(wbSelectedItem.bbox) || wbSelectedItem.bbox.length !== 4) return;
  wbCropBox = wbSelectedItem.bbox.map(v => Math.max(0, Math.min(1000, Number(v) || 0)));
  pushWbCropHistory(wbCropBox);
  drawWbCropCanvas();
  updateWbCropMeta();
}

function selectWbImage(kind, name, path, bbox, itemMeta = null) {
  wbSelectedItem = {
    kind,
    name,
    path,
    bbox: bbox || (itemMeta && itemMeta.bbox) || null,
    source_page: (itemMeta && itemMeta.source_page) || "",
    mtime_ms: (itemMeta && itemMeta.mtime_ms) || 0,
    size: (itemMeta && itemMeta.size) || 0,
  };
  document.getElementById("wb_insert_page").value = name;
  document.getElementById("wb_crop_out_name").value = suggestCropFilename(name, kind);
  wbRotateDeg = 0;
  wbRotatedCanvas = null;
  const rotBadge = document.getElementById("wbRotBadge");
  if (rotBadge) rotBadge.textContent = "0°";
  wbCropBox = [0, 0, 1000, 1000];
  resetWbCropHistory(wbCropBox);
  updateWbContextButtons();
  updateWbGallerySelectionDom();

  const img = new Image();
  img.onload = () => {
    wbCropImg = img;
    drawWbCropCanvas();
    updateWbCropMeta();
  };
  img.onerror = () => {
    wbCropImg = null;
    wbRotatedCanvas = null;
    drawWbCropCanvas();
    drawWbPreviewCanvas();
  };
  img.src = getWbFullUrl(path, wbSelectedItem.mtime_ms || Date.now());
}

function openWbLightbox() {
  if (!wbSelectedItem) {
    showToast(t("msgWbSelectFirst"));
    return;
  }
  const dlg = document.getElementById("wbLightboxDialog");
  const img = document.getElementById("wbLightboxImg");
  const title = document.getElementById("wbLightboxTitle");
  const meta = document.getElementById("wbLightboxMeta");
  if (!dlg || !img) return;
  if (title) title.textContent = wbSelectedItem.name;
  const dims = getWbSourceDims();
  if (meta) {
    const parts = [];
    if (dims.w && dims.h) parts.push(`${dims.w}×${dims.h}px`);
    if (wbSelectedItem.size) parts.push(formatBytes(wbSelectedItem.size));
    meta.textContent = parts.join(" · ");
  }
  img.src = getWbFullUrl(wbSelectedItem.path, wbSelectedItem.mtime_ms || Date.now());
  if (typeof dlg.showModal === "function") {
    if (!dlg.open) dlg.showModal();
  } else {
    dlg.setAttribute("open", "");
  }
}

function syncWbCoordInputs() {
  const [x1, y1, x2, y2] = wbCropBox.map(v => Math.round(v));
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el && document.activeElement !== el) el.value = String(v);
  };
  setVal("wb_coord_x1", x1);
  setVal("wb_coord_y1", y1);
  setVal("wb_coord_x2", x2);
  setVal("wb_coord_y2", y2);
}

function drawWbPreviewCanvas() {
  const pCanvas = document.getElementById("wbPreviewCanvas");
  const pDims = document.getElementById("wbPreviewDims");
  if (!pCanvas) return;
  const pctx = pCanvas.getContext("2d");
  const src = getWbActiveSourceCanvas();
  const { w, h } = getWbSourceDims();
  pctx.clearRect(0, 0, pCanvas.width, pCanvas.height);
  if (!src || !w || !h) {
    if (pDims) pDims.textContent = "--";
    return;
  }
  const [x1, y1, x2, y2] = wbCropBox;
  const sx = Math.max(0, Math.round(w * (x1 / 1000)));
  const sy = Math.max(0, Math.round(h * (y1 / 1000)));
  const sw = Math.max(1, Math.min(w - sx, Math.round(w * ((x2 - x1) / 1000))));
  const sh = Math.max(1, Math.min(h - sy, Math.round(h * ((y2 - y1) / 1000))));
  const scale = Math.min(112 / sw, 112 / sh);
  const dw = Math.max(1, Math.round(sw * scale));
  const dh = Math.max(1, Math.round(sh * scale));
  pCanvas.width = dw;
  pCanvas.height = dh;
  pctx.drawImage(src, sx, sy, sw, sh, 0, 0, dw, dh);
  if (pDims) pDims.textContent = `${sw}×${sh}`;
}

function updateWbCropMeta() {
  const el = document.getElementById("wbCropMeta");
  syncWbCoordInputs();
  drawWbPreviewCanvas();
  if (!el) return;
  if (!wbCropImg || !wbSelectedItem) {
    el.textContent = "--";
    return;
  }
  const { w, h } = getWbSourceDims();
  const [x1, y1, x2, y2] = wbCropBox.map(v => Math.round(v));
  const pw = Math.max(1, Math.round(w * (x2 - x1) / 1000));
  const ph = Math.max(1, Math.round(h * (y2 - y1) / 1000));
  const rotTxt = wbRotateDeg ? ` · ${wbRotateDeg}°` : "";
  el.textContent = `${wbSelectedItem.name} (${w}×${h}${rotTxt}) | [${x1}, ${y1}, ${x2}, ${y2}] -> ${pw}×${ph}px`;
}

function applyCropPreset(preset) {
  if (preset === "full" || preset === "reset") wbCropBox = [0, 0, 1000, 1000];
  else if (preset === "left") wbCropBox = [0, 0, 500, 1000];
  else if (preset === "right") wbCropBox = [500, 0, 1000, 1000];
  else if (preset === "trim") wbCropBox = [80, 60, 920, 940];
  pushWbCropHistory(wbCropBox);
  drawWbCropCanvas();
  updateWbCropMeta();
}

function autoTrimCropBox() {
  const src = getWbActiveSourceCanvas();
  const { w, h } = getWbSourceDims();
  if (!src || !w || !h) {
    showToast(t("msgWbSelectFirst"));
    return;
  }
  const maxSample = 640;
  const scale = Math.min(maxSample / w, maxSample / h, 1);
  const sw = Math.max(16, Math.round(w * scale));
  const sh = Math.max(16, Math.round(h * scale));
  const off = document.createElement("canvas");
  off.width = sw;
  off.height = sh;
  const octx = off.getContext("2d", { willReadFrequently: true });
  octx.drawImage(src, 0, 0, sw, sh);
  let data;
  try {
    data = octx.getImageData(0, 0, sw, sh).data;
  } catch {
    showToast(t("msgWbAutoTrimNoop"));
    return;
  }

  // Sample 4 corners to classify background as light or dark
  const cornerPts = [[1, 1], [sw - 2, 1], [1, sh - 2], [sw - 2, sh - 2]];
  let lumSum = 0;
  cornerPts.forEach(([cx, cy]) => {
    const o = (cy * sw + cx) * 4;
    lumSum += 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
  });
  const avgCornerLum = lumSum / cornerPts.length;
  const isLightBg = avgCornerLum >= 200;
  const isDarkBg = avgCornerLum <= 45;

  const isBgPixel = (x, y) => {
    const o = (y * sw + x) * 4;
    const r = data[o], g = data[o + 1], b = data[o + 2], a = data[o + 3];
    if (a < 20) return true;
    if (isLightBg) return r >= 238 && g >= 238 && b >= 238;
    if (isDarkBg) return r <= 24 && g <= 24 && b <= 24;
    return (r >= 244 && g >= 244 && b >= 244) || (r <= 14 && g <= 14 && b <= 14);
  };

  const rowHasContent = (y) => {
    let nonBg = 0;
    const thresh = Math.max(2, Math.floor(sw * 0.015));
    for (let x = 0; x < sw; x++) {
      if (!isBgPixel(x, y)) {
        nonBg++;
        if (nonBg >= thresh) return true;
      }
    }
    return false;
  };

  const colHasContent = (x, yTop, yBot) => {
    let nonBg = 0;
    const span = Math.max(1, yBot - yTop + 1);
    const thresh = Math.max(2, Math.floor(span * 0.015));
    for (let y = yTop; y <= yBot; y++) {
      if (!isBgPixel(x, y)) {
        nonBg++;
        if (nonBg >= thresh) return true;
      }
    }
    return false;
  };

  let top = 0;
  while (top < sh - 4 && !rowHasContent(top)) top++;
  let bottom = sh - 1;
  while (bottom > top + 4 && !rowHasContent(bottom)) bottom--;
  let left = 0;
  while (left < sw - 4 && !colHasContent(left, top, bottom)) left++;
  let right = sw - 1;
  while (right > left + 4 && !colHasContent(right, top, bottom)) right--;

  if (right - left < 8 || bottom - top < 8) {
    showToast(t("msgWbAutoTrimNoop"));
    return;
  }

  const pad = 3; // 3 per-mille breathing pad
  const x1 = Math.max(0, Math.round((left / sw) * 1000) - pad);
  const y1 = Math.max(0, Math.round((top / sh) * 1000) - pad);
  const x2 = Math.min(1000, Math.round(((right + 1) / sw) * 1000) + pad);
  const y2 = Math.min(1000, Math.round(((bottom + 1) / sh) * 1000) + pad);

  if (x1 <= 4 && y1 <= 4 && x2 >= 996 && y2 >= 996) {
    showToast(t("msgWbAutoTrimNoop"));
    return;
  }

  wbCropBox = [x1, y1, x2, y2];
  pushWbCropHistory(wbCropBox);
  drawWbCropCanvas();
  updateWbCropMeta();
  showToast(t("msgWbAutoTrimDone"), "ok");
}

function drawWbCropCanvas() {
  const canvas = document.getElementById("wbCropCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const src = getWbActiveSourceCanvas();
  const { w, h } = getWbSourceDims();

  if (!src || !w || !h) {
    canvas.width = 520;
    canvas.height = 300;
    canvas.style.width = "520px";
    canvas.style.height = "300px";
    ctx.fillStyle = currentTheme === "light" ? "#e2e8f0" : "#0b1120";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = currentTheme === "light" ? "#475569" : "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(t("msgWbSelectFirst"), canvas.width / 2, canvas.height / 2);
    return;
  }

  const stage = document.getElementById("wbCropStage");
  const stageW = Math.max(420, (stage ? stage.clientWidth : 740) - 28);
  const stageH = 540;
  let scale;
  if (wbZoom === "fit") {
    scale = Math.min(stageW / w, stageH / h, 1.0);
  } else {
    scale = Math.max(0.2, Math.min(2.5, Number(wbZoom) || 1.0));
  }
  const cw = Math.max(1, Math.round(w * scale));
  const ch = Math.max(1, Math.round(h * scale));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  canvas.style.width = `${cw}px`;
  canvas.style.height = `${ch}px`;

  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(src, 0, 0, cw, ch);

  const sx1 = (wbCropBox[0] / 1000) * cw;
  const sy1 = (wbCropBox[1] / 1000) * ch;
  const sx2 = (wbCropBox[2] / 1000) * cw;
  const sy2 = (wbCropBox[3] / 1000) * ch;
  const sw = sx2 - sx1;
  const sh = sy2 - sy1;

  // Dim outside region
  ctx.fillStyle = "rgba(2, 6, 23, 0.54)";
  ctx.fillRect(0, 0, cw, sy1);
  ctx.fillRect(0, sy2, cw, ch - sy2);
  ctx.fillRect(0, sy1, sx1, sh);
  ctx.fillRect(sx2, sy1, cw - sx2, sh);

  // Rule-of-thirds subtle guides inside selection
  if (sw > 48 && sh > 48) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx1 + sw / 3, sy1); ctx.lineTo(sx1 + sw / 3, sy2);
    ctx.moveTo(sx1 + (2 * sw) / 3, sy1); ctx.lineTo(sx1 + (2 * sw) / 3, sy2);
    ctx.moveTo(sx1, sy1 + sh / 3); ctx.lineTo(sx2, sy1 + sh / 3);
    ctx.moveTo(sx1, sy1 + (2 * sh) / 3); ctx.lineTo(sx2, sy1 + (2 * sh) / 3);
    ctx.stroke();
    ctx.restore();
  }

  // Selection border (double-stroke for high contrast on both light & dark artwork)
  ctx.save();
  ctx.strokeStyle = "rgba(15, 23, 42, 0.8)";
  ctx.lineWidth = 3;
  ctx.strokeRect(sx1, sy1, sw, sh);
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(sx1, sy1, sw, sh);
  ctx.restore();

  // 8 handles: 4 corners + 4 edge midpoints
  const mx = (sx1 + sx2) / 2;
  const my = (sy1 + sy2) / 2;
  const handles = [
    [sx1, sy1, 9], [sx2, sy1, 9], [sx1, sy2, 9], [sx2, sy2, 9],
    [mx, sy1, 7], [mx, sy2, 7], [sx1, my, 7], [sx2, my, 7],
  ];
  ctx.save();
  handles.forEach(([hx, hy, hs]) => {
    ctx.fillStyle = "#38bdf8";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
    ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
  });
  ctx.restore();

  // Floating live pixel size pill on selection
  const pw = Math.max(1, Math.round(w * ((wbCropBox[2] - wbCropBox[0]) / 1000)));
  const ph = Math.max(1, Math.round(h * ((wbCropBox[3] - wbCropBox[1]) / 1000)));
  const badgeText = `${pw} × ${ph} px`;
  ctx.save();
  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  const tw = ctx.measureText(badgeText).width + 12;
  const th = 20;
  const bx = Math.max(4, Math.min(cw - tw - 4, sx1 + 6));
  const by = sy1 > th + 6 ? sy1 - th - 4 : sy1 + 6;
  ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
  ctx.fillRect(bx, by, tw, th);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
  ctx.lineWidth = 1;
  ctx.strokeRect(bx, by, tw, th);
  ctx.fillStyle = "#f8fafc";
  ctx.textBaseline = "middle";
  ctx.fillText(badgeText, bx + 6, by + th / 2);
  ctx.restore();
}

(function initWbCropCanvasEvents() {
  const canvas = document.getElementById("wbCropCanvas");
  if (!canvas) return;

  function toNormCoords(evt) {
    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1000, ((evt.clientX - rect.left) / Math.max(1, rect.width)) * 1000));
    const ny = Math.max(0, Math.min(1000, ((evt.clientY - rect.top) / Math.max(1, rect.height)) * 1000));
    return [nx, ny];
  }

  function hitHandle(nx, ny) {
    const rect = canvas.getBoundingClientRect();
    const tolX = (14 / Math.max(1, rect.width)) * 1000;
    const tolY = (14 / Math.max(1, rect.height)) * 1000;
    const [x1, y1, x2, y2] = wbCropBox;
    const mx = (x1 + x2) / 2;
    const my = (y1 + y2) / 2;
    // Corners first
    if (Math.abs(nx - x1) < tolX && Math.abs(ny - y1) < tolY) return "nw";
    if (Math.abs(nx - x2) < tolX && Math.abs(ny - y1) < tolY) return "ne";
    if (Math.abs(nx - x1) < tolX && Math.abs(ny - y2) < tolY) return "sw";
    if (Math.abs(nx - x2) < tolX && Math.abs(ny - y2) < tolY) return "se";
    // Edge midpoints & borders
    if (Math.abs(nx - mx) < tolX * 1.5 && Math.abs(ny - y1) < tolY) return "n";
    if (Math.abs(nx - mx) < tolX * 1.5 && Math.abs(ny - y2) < tolY) return "s";
    if (Math.abs(nx - x1) < tolX && Math.abs(ny - my) < tolY * 1.5) return "w";
    if (Math.abs(nx - x2) < tolX && Math.abs(ny - my) < tolY * 1.5) return "e";
    if (nx > x1 && nx < x2 && Math.abs(ny - y1) < tolY * 0.7) return "n";
    if (nx > x1 && nx < x2 && Math.abs(ny - y2) < tolY * 0.7) return "s";
    if (ny > y1 && ny < y2 && Math.abs(nx - x1) < tolX * 0.7) return "w";
    if (ny > y1 && ny < y2 && Math.abs(nx - x2) < tolX * 0.7) return "e";
    if (nx > x1 && nx < x2 && ny > y1 && ny < y2) return "move";
    return "new";
  }

  const CURSOR_MAP = {
    nw: "nwse-resize", se: "nwse-resize",
    ne: "nesw-resize", sw: "nesw-resize",
    n: "ns-resize", s: "ns-resize",
    e: "ew-resize", w: "ew-resize",
    move: "move", new: "crosshair",
  };

  canvas.addEventListener("pointerdown", evt => {
    if (!wbCropImg) return;
    canvas.setPointerCapture(evt.pointerId);
    const [nx, ny] = toNormCoords(evt);
    const mode = hitHandle(nx, ny);
    wbDragState = {
      mode,
      startX: nx,
      startY: ny,
      origBox: [...wbCropBox],
    };
  });

  canvas.addEventListener("pointermove", evt => {
    if (!wbCropImg) return;
    const [nx, ny] = toNormCoords(evt);
    if (!wbDragState) {
      const hoverMode = hitHandle(nx, ny);
      canvas.style.cursor = CURSOR_MAP[hoverMode] || "crosshair";
      return;
    }
    const { mode, startX, startY, origBox } = wbDragState;
    const minSpan = 20;
    let [x1, y1, x2, y2] = origBox;

    if (mode === "new") {
      x1 = Math.min(startX, nx);
      y1 = Math.min(startY, ny);
      x2 = Math.max(startX, nx);
      y2 = Math.max(startY, ny);
    } else if (mode === "move") {
      const dx = Math.max(-x1, Math.min(1000 - x2, nx - startX));
      const dy = Math.max(-y1, Math.min(1000 - y2, ny - startY));
      x1 += dx; x2 += dx; y1 += dy; y2 += dy;
    } else {
      if (mode.includes("w")) x1 = Math.min(x2 - minSpan, Math.max(0, nx));
      if (mode.includes("e")) x2 = Math.max(x1 + minSpan, Math.min(1000, nx));
      if (mode.includes("n")) y1 = Math.min(y2 - minSpan, Math.max(0, ny));
      if (mode.includes("s")) y2 = Math.max(y1 + minSpan, Math.min(1000, ny));
    }

    if (x2 - x1 >= minSpan && y2 - y1 >= minSpan) {
      let nextBox = [x1, y1, x2, y2];
      if (wbAspectRatio !== "free" && mode !== "move") {
        nextBox = fitBoxToAspect(nextBox, wbAspectRatio, "topleft");
      }
      wbCropBox = nextBox;
      drawWbCropCanvas();
      updateWbCropMeta();
    }
  });

  function endDrag() {
    if (wbDragState) {
      wbDragState = null;
      pushWbCropHistory(wbCropBox);
      updateWbCropMeta();
    }
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  const stage = document.getElementById("wbCropStage");
  if (stage) {
    stage.addEventListener("wheel", evt => {
      if (!evt.ctrlKey || !wbCropImg) return;
      evt.preventDefault();
      adjustWbZoom(evt.deltaY < 0 ? 1 : -1);
    }, { passive: false });
  }
})();

function renderCroppedDataUrl() {
  const src = getWbActiveSourceCanvas();
  const { w, h } = getWbSourceDims();
  if (!src || !w || !h) return "";
  const [x1, y1, x2, y2] = wbCropBox;
  const px1 = Math.max(0, Math.round(w * (x1 / 1000)));
  const py1 = Math.max(0, Math.round(h * (y1 / 1000)));
  const px2 = Math.min(w, Math.round(w * (x2 / 1000)));
  const py2 = Math.min(h, Math.round(h * (y2 / 1000)));
  const cw = Math.max(1, px2 - px1);
  const ch = Math.max(1, py2 - py1);
  const off = document.createElement("canvas");
  off.width = cw;
  off.height = ch;
  const octx = off.getContext("2d");
  octx.drawImage(src, px1, py1, cw, ch, 0, 0, cw, ch);
  return off.toDataURL("image/png");
}

async function saveCroppedImage(opts = {}) {
  if (!wbSelectedItem || !wbCropImg) {
    showToast(t("msgWbSelectFirst"));
    return null;
  }
  const workDir = (document.getElementById("wb_work_dir").value || "work").trim().replace(/[/\\]+$/, "");
  const outName = (document.getElementById("wb_crop_out_name").value || "").trim();
  const bbox = wbCropBox.map(v => Math.round(v));
  try {
    const croppedDataUrl = (wbData && wbData.has_pil) ? "" : renderCroppedDataUrl();
    const res = await apiPost("/api/images/crop", {
      source_path: wbSelectedItem.path,
      illustrations_dir: `${workDir}/illustrations`,
      output_name: outName,
      bbox,
      rotate: wbRotateDeg,
      cropped_data_url: croppedDataUrl,
    });
    document.getElementById("wb_insert_page").value = res.name;
    showToast(t("msgWbCropSaved", res.name, res.method), "ok");
    wbSelectedItem = { kind: "cropped", name: res.name, path: res.path, bbox: null, mtime_ms: Date.now() };
    await refreshImageWorkbench();
    const refreshed = (wbData && wbData.cropped || []).find(c => c.name === res.name);
    selectWbImage("cropped", res.name, res.path, null, refreshed || { mtime_ms: Date.now() });
    if (opts.andInsert) {
      await insertIllustrationIntoTxt();
    }
    return res;
  } catch (err) {
    showToast(err.message, "error");
    return null;
  }
}

async function saveAndInsertCroppedImage() {
  await saveCroppedImage({ andInsert: true });
}

function setWbAsCover() {
  const page = (document.getElementById("wb_insert_page")?.value || (wbSelectedItem && wbSelectedItem.name) || "").trim();
  if (!page) {
    showToast(t("msgWbSelectFirst"));
    return;
  }
  ["ep_cover", "rec_cover", "proj_cover"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = page;
  });
  showToast(t("msgWbCoverSet", page), "ok");
}

async function searchWbTxtMatches() {
  const txtPath = (document.getElementById("wb_txt_path")?.value || "").trim();
  const query = (document.getElementById("wb_insert_query")?.value || "").trim();
  const resBox = document.getElementById("wbTxtSearchResults");
  if (!resBox) return;
  if (!query) {
    resBox.style.display = "none";
    return;
  }
  try {
    const qs = new URLSearchParams({ txt_path: txtPath, q: query, limit: "25" });
    const data = await apiGet(`/api/images/txt_search?${qs.toString()}`);
    resBox.style.display = "flex";
    const hits = data.matches || [];
    if (!hits.length) {
      resBox.innerHTML = `<div class="muted" style="padding:6px;">${escHtml(t("msgWbSearchNone"))}</div>`;
      return;
    }
    const header = `<div class="muted" style="padding:2px 4px;">${escHtml(t("msgWbSearchCount", hits.length, data.total_matches || hits.length))}</div>`;
    resBox.innerHTML = header + hits.map(h => `
      <div class="wb-search-hit">
        <span class="wb-search-hit-text" title="${escHtml(h.text)}"><strong>L${h.line_no}</strong>: ${escHtml(h.text)}</span>
        <span class="wb-tool-group" style="flex-shrink:0;">
          <button class="btn xs" type="button" onclick="useWbSearchHitLine(${h.line_no})">${escHtml(t("wbUseLineBtn"))}</button>
          <button class="btn xs primary" type="button" onclick="insertWbAtExactLine(${h.line_no})">${escHtml(t("wbInsertHereBtn"))}</button>
        </span>
      </div>
    `).join("");
  } catch (err) {
    showToast(err.message, "error");
  }
}

function useWbSearchHitLine(lineNo) {
  document.getElementById("wb_insert_pos").value = "after_line";
  document.getElementById("wb_insert_line").value = String(lineNo);
  onWbInsertPosChange();
}

async function insertWbAtExactLine(lineNo) {
  const txtPath = (document.getElementById("wb_txt_path").value || "").trim();
  const page = (document.getElementById("wb_insert_page").value || "").trim();
  if (!page) {
    showToast(t("msgWbSelectFirst"));
    return;
  }
  try {
    const res = await apiPost("/api/images/txt_action", {
      txt_path: txtPath,
      action: "insert",
      page,
      position: "after_line",
      line_no: lineNo,
    });
    showToast(t("msgWbTxtUpdated", res.line_no), "ok");
    await refreshImageWorkbench();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function deleteWbCropped(filename) {
  const workDir = (document.getElementById("wb_work_dir").value || "work").trim().replace(/[/\\]+$/, "");
  try {
    await apiPost("/api/images/delete_crop", {
      illustrations_dir: `${workDir}/illustrations`,
      filename,
    });
    showToast(t("msgWbCropDeleted", filename), "ok");
    if (wbSelectedItem && wbSelectedItem.name === filename) {
      wbSelectedItem = null;
    }
    await refreshImageWorkbench();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function insertIllustrationIntoTxt() {
  const txtPath = (document.getElementById("wb_txt_path").value || "").trim();
  const page = (document.getElementById("wb_insert_page").value || "").trim();
  const position = document.getElementById("wb_insert_pos").value;
  const lineNo = parseInt(document.getElementById("wb_insert_line").value || "0", 10) || 0;
  const query = (document.getElementById("wb_insert_query").value || "").trim();
  try {
    const res = await apiPost("/api/images/txt_action", {
      txt_path: txtPath,
      action: "insert",
      page,
      position,
      line_no: lineNo,
      query,
    });
    showToast(t("msgWbTxtUpdated", res.line_no), "ok");
    await refreshImageWorkbench();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function removeTxtPlacement(lineNo) {
  const txtPath = (document.getElementById("wb_txt_path").value || "").trim();
  try {
    await apiPost("/api/images/txt_action", {
      txt_path: txtPath,
      action: "remove",
      line_no: lineNo,
    });
    showToast(t("msgWbTxtUpdated", lineNo), "ok");
    await refreshImageWorkbench();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function replaceTxtPlacement(lineNo) {
  const txtPath = (document.getElementById("wb_txt_path").value || "").trim();
  const page = (document.getElementById("wb_insert_page").value || "").trim();
  if (!page) {
    showToast(t("msgWbSelectFirst"));
    return;
  }
  try {
    await apiPost("/api/images/txt_action", {
      txt_path: txtPath,
      action: "replace",
      page,
      line_no: lineNo,
    });
    showToast(t("msgWbTxtUpdated", lineNo), "ok");
    await refreshImageWorkbench();
  } catch (err) {
    showToast(err.message, "error");
  }
}

applyTheme(currentTheme, { silent: true });
setWbDensity(wbDensity, { silent: true });
initGuiSettings();
applyI18n();
applyConsoleState();
refreshState(false);
setInterval(() => refreshState(true), 1200);
</script>
</body>
</html>
"""


class PipelineRequestHandler(BaseHTTPRequestHandler):
    server_version = "BookWalkerNovelGUI/1.0"

    def log_message(self, format, *args):
        # Suppress noisy per-poll HTTP access logs
        pass

    def _send_json(self, data: dict, status: int = HTTPStatus.OK):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, content: str):
        body = content.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 48 * 1024 * 1024:
            raise ValueError("Request body exceeds 48 MB limit")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            self._send_html(HTML_PAGE)
            return

        if parsed.path in ("/favicon.svg", "/favicon.ico"):
            body = FAVICON_SVG.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/state":
            since = int(qs.get("since", ["0"])[0] or 0)
            include_assets = qs.get("assets", ["1"])[0] == "1"
            job = JOB_MANAGER.snapshot(since=since)
            assets = discover_workspace_assets() if include_assets else None
            self._send_json({"job": job, "assets": assets})
            return

        if parsed.path == "/api/browse":
            raw_dir = qs.get("dir", ["."])[0] or "."
            try:
                target = resolve_safe_path(raw_dir)
                if not target.is_dir():
                    self._send_json({"error": f"Directory not found: {raw_dir}"}, HTTPStatus.NOT_FOUND)
                    return
                parent = to_pipeline_rel(target.parent) if target != ROOT_DIR else ""
                dirs: list[dict] = []
                files: list[dict] = []
                for entry in sorted(target.iterdir(), key=lambda p: natural_key(p.name)):
                    if entry.name.startswith(".") or entry.name in SKIP_BROWSE_DIRS:
                        continue
                    rel = to_pipeline_rel(entry)
                    if entry.is_dir():
                        dirs.append({
                            "name": entry.name,
                            "path": rel,
                            "is_dir": True,
                            "size": 0,
                            "is_text": False,
                        })
                    elif entry.is_file():
                        files.append({
                            "name": entry.name,
                            "path": rel,
                            "is_dir": False,
                            "size": entry.stat().st_size,
                            "is_text": entry.suffix.lower() in TEXT_VIEW_EXTS,
                        })
                self._send_json({
                    "dir": to_pipeline_rel(target),
                    "abs_dir": str(target),
                    "parent": parent,
                    "entries": dirs + files,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/projects":
            store = load_projects_store()
            self._send_json({
                "active_id": store["active_id"],
                "projects": [compute_project_stats(p) for p in store["projects"]],
            })
            return

        if parsed.path == "/api/settings":
            self._send_json({"settings": load_gui_settings()})
            return

        if parsed.path == "/api/browser/list":
            self._send_json({
                "ok": True,
                "is_wsl": browser_launcher.is_wsl(),
                "has_linux_gui": browser_launcher.has_linux_gui_display(),
                "default_profile": str(DEFAULT_BROWSER_PROFILE_DIR),
                "browsers": browser_launcher.detect_browsers(),
            })
            return

        if parsed.path == "/api/browser/status":
            cdp_url = qs.get("cdp_url", ["http://localhost:9222"])[0] or "http://localhost:9222"
            profile_dir = qs.get("profile_dir", [""])[0]
            try:
                status = browser_launcher.check_cdp_status(cdp_url, profile_dir=profile_dir)
                self._send_json(status)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/file":
            raw_path = qs.get("path", [""])[0]
            try:
                p = resolve_safe_path(raw_path)
                if not p.is_file():
                    self._send_json({"error": f"File not found: {raw_path}"}, HTTPStatus.NOT_FOUND)
                    return
                content = p.read_text(encoding="utf-8", errors="replace")
                self._send_json({"path": to_pipeline_rel(p), "content": content})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/image":
            raw_path = qs.get("path", [""])[0]
            ver = qs.get("v", [""])[0]
            try:
                p = resolve_safe_path(raw_path)
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                data = p.read_bytes()
                mime, _ = mimetypes.guess_type(str(p))
                mime = mime or "image/png"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=31536000, immutable" if ver else "no-cache")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, html.escape(str(exc)))
            return

        if parsed.path == "/api/image/thumb":
            raw_path = qs.get("path", [""])[0]
            ver = qs.get("v", [""])[0]
            raw_w = qs.get("w", ["320"])[0]
            try:
                p = resolve_safe_path(raw_path)
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                max_w = int(raw_w or 320)
                data, mime = render_image_thumbnail(p, max_width=max_w)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=31536000, immutable" if ver else "no-cache")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, html.escape(str(exc)))
            return

        if parsed.path == "/api/images/list":
            try:
                data = list_workbench_images(
                    qs.get("images_dir", [""])[0],
                    qs.get("work_dir", ["work"])[0],
                    qs.get("txt_path", [""])[0],
                )
                self._send_json(data)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/images/txt_search":
            try:
                data = search_txt_lines(
                    qs.get("txt_path", [""])[0],
                    qs.get("q", [""])[0],
                    max_results=int(qs.get("limit", ["25"])[0] or 25),
                )
                self._send_json(data)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/download":
            raw_path = qs.get("path", [""])[0]
            try:
                p = resolve_safe_path(raw_path)
                if not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                    return
                data = p.read_bytes()
                mime, _ = mimetypes.guess_type(str(p))
                mime = mime or "application/octet-stream"
                encoded_name = urllib.parse.quote(p.name)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{encoded_name}")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, html.escape(str(exc)))
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/run":
            action = str(body.get("action") or "").strip()
            params = body.get("params") or {}
            try:
                cmd, cwd = build_command_for_action(action, params)
                extra_env: dict[str, str] = {}
                if action == "gemini_batch":
                    api_key = str(params.get("api_key") or "").strip()
                    if api_key:
                        extra_env["GEMINI_API_KEY"] = api_key
                    local_api_key = str(params.get("local_api_key") or "").strip()
                    if local_api_key:
                        extra_env["LOCAL_LLM_API_KEY"] = local_api_key
                elif action == "ocr" and str(params.get("provider") or "openai").strip().lower() == "gemini":
                    g_key = str(params.get("gemini_api_key") or "").strip()
                    if g_key:
                        extra_env["GEMINI_API_KEY"] = g_key
                JOB_MANAGER.start(action, cmd, cwd, extra_env=extra_env or None)
                self._send_json({"ok": True, "cmd": " ".join(cmd)})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/local_models":
            try:
                api_base = str(body.get("api_base") or "").strip()
                api_key = str(body.get("api_key") or "").strip()
                models = fetch_local_models(api_base, api_key)
                self._send_json({"ok": True, "models": models})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/gemini_models":
            try:
                api_key = str(body.get("api_key") or "").strip()
                models = fetch_gemini_models(api_key)
                self._send_json({"ok": True, "models": models})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/settings":
            try:
                updates = body.get("settings") if isinstance(body.get("settings"), dict) else body
                saved = save_gui_settings(updates)
                self._send_json({"ok": True, "settings": saved})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/stop":
            stopped = JOB_MANAGER.stop()
            self._send_json({"ok": True, "stopped": stopped})
            return

        if parsed.path == "/api/browser/launch":
            try:
                result = browser_launcher.launch_debug_browser(
                    cdp_url=str(body.get("cdp_url") or "http://localhost:9222"),
                    target_url=str(body.get("target_url") or ""),
                    browser_choice=str(body.get("browser_choice") or "auto"),
                    custom_path=str(body.get("custom_path") or ""),
                    profile_dir=str(body.get("profile_dir") or ""),
                    default_profile_dir=DEFAULT_BROWSER_PROFILE_DIR,
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/browser/close":
            try:
                result = browser_launcher.close_debug_browser(
                    cdp_url=str(body.get("cdp_url") or "http://localhost:9222"),
                    profile_dir=str(body.get("profile_dir") or ""),
                    force=bool(body.get("force")),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/file":
            raw_path = str(body.get("path") or "").strip()
            content = str(body.get("content") or "")
            try:
                p = resolve_safe_path(raw_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                self._send_json({"ok": True, "path": to_pipeline_rel(p)})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/ocr/audit":
            try:
                out_path = resolve_safe_path(body.get("output") or "work/ocr_pages.json")
                if not out_path.is_file():
                    self._send_json({"error": f"OCR checkpoint not found: {out_path}"}, HTTPStatus.NOT_FOUND)
                    return
                in_dir: Path | None = None
                raw_in_dir = str(body.get("input_dir") or "").strip()
                if raw_in_dir:
                    cand_dir = resolve_safe_path(raw_in_dir)
                    if cand_dir.is_dir():
                        in_dir = cand_dir
                crop_margins = ocr_extract.parse_crop_margins(str(body.get("crop") or "").strip())
                source_lang = str(body.get("source_lang") or "auto").strip() or "auto"
                check_images = bool(body.get("check_images", True))
                checkpoint = ocr_extract.load_checkpoint(out_path)
                if in_dir is None and isinstance(checkpoint.get("meta"), dict) and checkpoint["meta"].get("input_dir"):
                    try:
                        cand_meta_dir = resolve_safe_path(str(checkpoint["meta"]["input_dir"]))
                        if cand_meta_dir.is_dir():
                            in_dir = cand_meta_dir
                    except ValueError:
                        checkpoint = {**checkpoint, "meta": {**checkpoint["meta"], "input_dir": ""}}
                report = ocr_extract.audit_ocr_checkpoint(
                    checkpoint,
                    input_dir=in_dir,
                    crop_margins=crop_margins,
                    source_lang=source_lang,
                    check_images=check_images,
                )
                self._send_json({"ok": True, "output": to_pipeline_rel(out_path), **report})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/inspect_toc":
            try:
                in_path = resolve_safe_path(body.get("input_txt") or "")
                if not in_path.is_file():
                    self._send_json({"error": f"Input TXT not found: {in_path}"}, HTTPStatus.NOT_FOUND)
                    return
                title = str(body.get("title") or "").strip() or in_path.stem
                raw_text = in_path.read_text(encoding="utf-8")
                chapters, report = txt_to_epub.parse_txt_into_chapters(
                    raw_text=raw_text,
                    title=title,
                    auto_toc=not bool(body.get("no_auto_toc")),
                    detect_short_headings=bool(body.get("detect_short_headings")),
                    custom_regex=str(body.get("chapter_regex") or "").strip(),
                    drop_printed_toc=bool(body.get("drop_printed_toc")),
                )
                self._send_json({
                    "chapters": [
                        {
                            "index": i + 1,
                            "line_no": ch["line_no"],
                            "title": ch["title"],
                            "level": ch.get("level", 1),
                            "blocks": len(ch["elements"]),
                            "source": ch.get("source", "default"),
                            "is_continuation": bool(ch.get("is_continuation")),
                        }
                        for i, ch in enumerate(chapters)
                    ],
                    "toc_titles": report["toc_titles"],
                    "matched_count": report["matched_count"],
                    "unmatched_toc": report["unmatched_toc"],
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/projects":
            try:
                raw_id = str(body.get("id") or body.get("name") or "").strip()
                if not raw_id:
                    raise ValueError("Project ID / slug cannot be empty")
                slug = sanitize_slug(raw_id)
                name = str(body.get("name") or slug).strip()
                raw_author = str(body.get("author") or "").strip()
                series = str(body.get("series") or "").strip()
                series_dir_raw = str(body.get("series_dir") or "").strip()
                if not series_dir_raw and series:
                    series_dir_raw = f"series/{sanitize_slug(series)}"
                series_dir_rel = to_pipeline_rel(resolve_safe_path(series_dir_raw)) if series_dir_raw else ""

                cur_store = load_projects_store() if (series or series_dir_rel or str(body.get("inherit_dict_from") or "").strip()) else None
                if _is_known_author(raw_author):
                    author = raw_author
                else:
                    reused_author = (
                        resolve_series_author(
                            cur_store["projects"],
                            series=series,
                            series_dir=series_dir_rel,
                            exclude_id=slug,
                        )
                        if cur_store is not None
                        else ""
                    )
                    author = reused_author or "Unknown"

                defaults = build_series_default_paths(slug, series_dir_rel)
                work_rel = to_pipeline_rel(resolve_safe_path(body.get("work_dir") or defaults["work_dir"]))
                gt_rel = to_pipeline_rel(resolve_safe_path(body.get("translation_dir") or body.get("galtransl_dir") or defaults["galtransl_dir"]))
                img_rel = to_pipeline_rel(resolve_safe_path(body.get("images_dir") or defaults["images_dir"]))
                dict_file_raw = str(body.get("dict_file") or "").strip() or defaults["dict_file"]
                dict_rel = to_pipeline_rel(resolve_safe_path(dict_file_raw)) if dict_file_raw else ""
                cover = str(body.get("cover") or "").strip()

                inherit_raw = str(body.get("inherit_dict_from") or "").strip()
                inherit_dict_path: Path | None = None
                inherit_label = ""
                if inherit_raw:
                    src_proj = next(
                        (p for p in (cur_store["projects"] if cur_store else []) if p.get("id") == inherit_raw),
                        None,
                    )
                    if src_proj:
                        inherit_dict_path = resolve_project_dict_path(src_proj)
                        inherit_label = str(src_proj.get("name") or src_proj.get("id") or inherit_raw)
                    else:
                        inherit_dict_path = resolve_safe_path(inherit_raw)
                        inherit_label = to_pipeline_rel(inherit_dict_path)

                proj = {
                    "id": slug,
                    "name": name,
                    "author": author,
                    "series": series,
                    "series_dir": series_dir_rel,
                    "images_dir": img_rel,
                    "work_dir": work_rel,
                    "galtransl_dir": gt_rel,
                    "dict_file": dict_rel,
                    "cover": cover,
                }
                init_result = init_project_files(
                    proj,
                    create_dirs=bool(body.get("init_dirs", True)),
                    create_config=bool(body.get("init_config", True)),
                    create_dict=bool(body.get("init_dict", True)),
                    inherit_dict_path=inherit_dict_path,
                    inherit_label=inherit_label,
                )
                with _PROJECTS_LOCK:
                    store = {"active_id": "", "projects": []}
                    if PROJECTS_FILE.is_file():
                        store = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
                    projects = [p for p in store.get("projects", []) if p.get("id") != slug]
                    projects.insert(0, proj)
                    active_id = slug if body.get("set_active", True) else (store.get("active_id") or slug)
                    save_projects_store({"active_id": active_id, "projects": projects})
                self._send_json({
                    "ok": True,
                    "project": compute_project_stats(proj),
                    "init_result": init_result,
                    "active_id": active_id,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/projects/select":
            pid = str(body.get("id") or "").strip()
            store = load_projects_store()
            match = next((p for p in store["projects"] if p["id"] == pid), None)
            if not match:
                self._send_json({"error": f"Project not found: {pid}"}, HTTPStatus.NOT_FOUND)
                return
            with _PROJECTS_LOCK:
                store["active_id"] = pid
                save_projects_store(store)
            self._send_json({"ok": True, "active_id": pid, "project": compute_project_stats(match)})
            return

        if parsed.path == "/api/projects/init":
            pid = str(body.get("id") or "").strip()
            store = load_projects_store()
            match = next((p for p in store["projects"] if p["id"] == pid), None)
            if not match:
                self._send_json({"error": f"Project not found: {pid}"}, HTTPStatus.NOT_FOUND)
                return
            try:
                init_result = init_project_files(match, create_dirs=True, create_config=True, create_dict=True)
                self._send_json({"ok": True, "project": compute_project_stats(match), "init_result": init_result})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/projects/scan":
            store = load_projects_store()
            existing_work = set()
            existing_ids = {p["id"] for p in store["projects"]}
            for p in store["projects"]:
                try:
                    existing_work.add(resolve_safe_path(p["work_dir"]))
                except Exception:
                    pass
            added: list[dict] = []
            for cand in discover_existing_projects():
                try:
                    cand_work = resolve_safe_path(cand["work_dir"])
                except Exception:
                    continue
                if cand_work not in existing_work and cand["id"] not in existing_ids:
                    if not _is_known_author(cand.get("author") or ""):
                        reused = resolve_series_author(
                            store["projects"],
                            series=str(cand.get("series") or ""),
                            series_dir=str(cand.get("series_dir") or ""),
                            exclude_id=str(cand.get("id") or ""),
                        )
                        if reused:
                            cand["author"] = reused
                    store["projects"].append(cand)
                    existing_work.add(cand_work)
                    existing_ids.add(cand["id"])
                    added.append(cand)
            if added:
                with _PROJECTS_LOCK:
                    save_projects_store(store)
            self._send_json({
                "ok": True,
                "added_count": len(added),
                "active_id": store["active_id"],
                "projects": [compute_project_stats(p) for p in store["projects"]],
            })
            return

        if parsed.path == "/api/projects/delete":
            pid = str(body.get("id") or "").strip()
            store = load_projects_store()
            new_list = [p for p in store["projects"] if p["id"] != pid]
            if len(new_list) == len(store["projects"]):
                self._send_json({"error": f"Project not found: {pid}"}, HTTPStatus.NOT_FOUND)
                return
            new_active = store["active_id"]
            if new_active == pid:
                new_active = new_list[0]["id"] if new_list else ""
            with _PROJECTS_LOCK:
                save_projects_store({"active_id": new_active, "projects": new_list})
            self._send_json({
                "ok": True,
                "active_id": new_active,
                "projects": [compute_project_stats(p) for p in new_list],
            })
            return

        if parsed.path == "/api/images/crop":
            try:
                res = crop_and_save_illustration(
                    source_path_raw=str(body.get("source_path") or ""),
                    illustrations_dir_raw=str(body.get("illustrations_dir") or "work/illustrations"),
                    output_name=str(body.get("output_name") or ""),
                    bbox=body.get("bbox"),
                    cropped_data_url=str(body.get("cropped_data_url") or ""),
                    rotate=int(body.get("rotate") or 0),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/images/delete_crop":
            try:
                res = delete_cropped_illustration(
                    illustrations_dir_raw=str(body.get("illustrations_dir") or "work/illustrations"),
                    filename=str(body.get("filename") or ""),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/images/txt_action":
            try:
                res = edit_txt_illustrations(
                    txt_path_raw=str(body.get("txt_path") or ""),
                    action=str(body.get("action") or ""),
                    page=str(body.get("page") or ""),
                    line_no=int(body.get("line_no") or 0),
                    query=str(body.get("query") or ""),
                    position=str(body.get("position") or "top"),
                    new_line_no=int(body.get("new_line_no") or 0),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)


def main():
    parser = argparse.ArgumentParser(description="Start the Bilingual BookWalker Novel Pipeline Web GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Listen port (default: 7860)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the Web GUI URL in a browser on startup",
    )
    args = parser.parse_args()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), PipelineRequestHandler)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    host_fmt = f"[{display_host}]" if ":" in display_host else display_host
    gui_url = f"http://{host_fmt}:{args.port}"
    print(f"[GUI] BookWalker Novel Pipeline GUI running at http://{args.host}:{args.port}", flush=True)
    print(f"[GUI] Workspace root: {ROOT_DIR}", flush=True)

    open_timer: threading.Timer | None = None
    no_browser_env = os.environ.get("BW_GUI_NO_BROWSER", "").strip().lower() in ("1", "true", "yes")
    if not args.no_browser and not no_browser_env:
        def _auto_open_gui():
            opened = browser_launcher.open_url_in_default_browser(gui_url)
            if opened:
                print(f"[GUI] Opened browser at {gui_url}", flush=True)

        open_timer = threading.Timer(0.4, _auto_open_gui)
        open_timer.daemon = True
        open_timer.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[GUI] Shutting down...")
        if open_timer is not None:
            open_timer.cancel()
        JOB_MANAGER.stop()
        server.shutdown()


if __name__ == "__main__":
    main()
