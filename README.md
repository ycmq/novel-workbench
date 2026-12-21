**English** | [中文](README.zh-CN.md)

# BookWalker Novel Workbench

A cross-platform (**macOS / Linux / WSL / Windows**) workbench for capturing books and documents, running batch OCR, cleaning and splitting text, translating between multiple languages with glossaries, proofreading, and packaging EPUB 3 books.

## Pipeline Overview

1. **Capture**: Automate web-reader page turning and screenshots over Playwright CDP ([capture_bookwalker.py](capture_bookwalker.py)).
2. **Batch OCR**: Extract body text page by page in any source language using any OpenAI-compatible vision model ([ocr_extract.py](novel_pipeline/ocr_extract.py)).
3. **Clean & Split**: Merge cross-page paragraphs and emit GalTransl JSON chunks with inline illustration markers ([text_to_galtransl.py](novel_pipeline/text_to_galtransl.py)).
4. **Translation & Glossary**: Multi-language-to-multi-language translation (`--source-lang` / `--target-lang`) via Gemini Batch or local OpenAI-compatible endpoints such as vLLM, llama.cpp, or Ollama ([gemini_batch_translate.py](novel_pipeline/gemini_batch_translate.py)).
5. **Reconstruct, Proofread & EPUB 3**: Reassemble translated text, proofread, and build Play Books–compatible EPUB 3 files with configurable `--lang` metadata ([galtransl_to_txt.py](novel_pipeline/galtransl_to_txt.py), [txt_to_epub.py](novel_pipeline/txt_to_epub.py)).

The zero-dependency (Python standard library) bilingual Web GUI lives at [novel_pipeline/gui_app.py](novel_pipeline/gui_app.py).

## Setup & Quickstart

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python novel_pipeline\gui_app.py
```

### macOS

```bash
# Optional: if Python 3.10+ is not installed
brew install python

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 novel_pipeline/gui_app.py
```

Installed Chromium-based browsers in `/Applications` (Google Chrome, Microsoft Edge, Brave Browser, or Chromium) are auto-detected for Stage 1 CDP capture.

### Linux / WSL

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 novel_pipeline/gui_app.py
```

Open `http://127.0.0.1:7860` once started. You can customize the server with `--host`, `--port`, and `--no-browser`.

> Note: Stage 1 connects over CDP to an already-installed Chrome, Edge, or Brave browser—you do not need to download Playwright browser binaries. If you only use OCR, translation, proofreading, and EPUB packaging, installing `playwright` is optional.

## Running Tests

```bash
python -m unittest discover -s novel_pipeline/tests -v
```

## Privacy & `.gitignore`

[.gitignore](.gitignore) excludes local runtime data and book files by default:
- Browser profiles and session state (`novel_pipeline/.browser_profile/`, `novel_pipeline/.browser_state.json`)
- Personal settings and project registries (`novel_pipeline/gui_settings.json`, `novel_pipeline/projects.json`, `glossary.json`)
- Captured screenshots, exported EPUBs, images, and logs (`output/`, `output_*/`, `*.epub`, `*.png`, `*.jpg`, `*.log`)
