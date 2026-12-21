[English](README.md) | **中文**

# BookWalker Novel Workbench (小说工作台)

跨平台（**macOS / Linux / WSL / Windows**）的多语言书籍与文档抓图、OCR、清洗切分、互译、校对与 EPUB 3 生成工作台。

## 流程概览

1. **抓图（Capture）**：通过 Playwright CDP 控制本地浏览器翻页截图（[capture_bookwalker.py](capture_bookwalker.py)）
2. **批量 OCR**：调用兼容 OpenAI 的视觉模型逐页提取任意语言正文（[ocr_extract.py](novel_pipeline/ocr_extract.py)）
3. **清洗与切分**：跨页段落合并并生成 GalTransl JSON 与插画标记（[text_to_galtransl.py](novel_pipeline/text_to_galtransl.py)）
4. **多语言翻译与术语表**：支持任意原文/目标语言互译（`--source-lang` / `--target-lang`），适配 Gemini Batch 与本地 OpenAI 兼容接口（vLLM、llama.cpp、Ollama 等）（[gemini_batch_translate.py](novel_pipeline/gemini_batch_translate.py)）
5. **回填、校对与打包**：重组译文并导出支持自定义 `--lang` 元数据的 EPUB 3（[galtransl_to_txt.py](novel_pipeline/galtransl_to_txt.py)、[txt_to_epub.py](novel_pipeline/txt_to_epub.py)）

Web GUI（零第三方依赖标准库）入口：[novel_pipeline/gui_app.py](novel_pipeline/gui_app.py)

## 环境安装与启动

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python novel_pipeline\gui_app.py
```

### macOS

```bash
# 可选：若尚未安装 Python 3.10+
brew install python

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 novel_pipeline/gui_app.py
```

阶段 1 CDP 抓图会自动检测 `/Applications` 下已安装的 Chromium 内核浏览器（Google Chrome、Microsoft Edge、Brave Browser、Chromium）。

### Linux / WSL

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 novel_pipeline/gui_app.py
```

启动后默认访问 `http://127.0.0.1:7860`（可通过 `--host` / `--port` / `--no-browser` 参数调整）。

> 提示：阶段 1 抓图通过 CDP 连接本机已安装的 Chrome / Edge / Brave（无需额外下载 Playwright 浏览器内核）。如果仅使用 OCR、翻译、校对与 EPUB 打包功能，也可不安装 `playwright`。

## 运行测试

```bash
python -m unittest discover -s novel_pipeline/tests -v
```

## 隐私与忽略规则

[.gitignore](.gitignore) 已默认排除：
- 浏览器配置与登录态（`novel_pipeline/.browser_profile/`、`novel_pipeline/.browser_state.json`）
- 个人设置与项目列表（`novel_pipeline/gui_settings.json`、`novel_pipeline/projects.json`、`glossary.json`）
- 抓取的截图、导出的 EPUB、图片与日志（`output/`、`output_*/`、`*.epub`、`*.png`、`*.jpg`、`*.log`）
