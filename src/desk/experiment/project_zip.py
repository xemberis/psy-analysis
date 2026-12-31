"""Export a clean, zero-CDN, locally editable jsPsych 8 project ZIP."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
import zipfile

from .exporter import ASSETS_DIR, _sanitize_public_design

_ASSET_CACHE: dict[Path, tuple[int, int, bytes]] = {}


def _read_asset_cached(path: Path) -> bytes:
    st = path.stat()
    cached = _ASSET_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    data = path.read_bytes()
    _ASSET_CACHE[path] = (st.st_mtime_ns, st.st_size, data)
    return data


def export_jspsych_project_zip(pid: str, sid: str, design: dict) -> bytes:
    """Package a clean standalone jsPsych 8 project directory as ZIP (zero CDN, no internal protocol)."""
    js_path = ASSETS_DIR / "jspsych-runner.iife.js"
    css_path = ASSETS_DIR / "jspsych-runner.css"
    if not js_path.is_file() or not css_path.is_file():
        raise ValueError("离线 jsPsych 8 运行库尚未构建，请先运行 npm.cmd --prefix desktop run build。")

    public_design = _sanitize_public_design(design)
    config = {"project_id": pid, "study_id": sid, "design": public_design}
    config_json = json.dumps(config, ensure_ascii=False, indent=2)
    safe_payload = (
        json.dumps(config, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    title_text = html.escape(str(public_design.get("title", "jsPsych 8 行为实验")))

    index_html = (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{title_text}</title>\n"
        '  <link rel="stylesheet" href="lib/jspsych-runner.css">\n'
        "</head>\n"
        "<body>\n"
        '  <div id="psy-experiment-root"></div>\n'
        f'  <script id="study-config" type="application/json">{safe_payload}</script>\n'
        '  <script src="experiment.js"></script>\n'
        '  <script src="lib/jspsych-runner.iife.js"></script>\n'
        "</body>\n"
        "</html>\n"
    )

    experiment_js = (
        "// Psy-Analysis 导出的本地 jsPsych 8 工程入口脚本\n"
        "// 你可以在 VS Code 或借助 AI 在此定制页面行为、样式或前置逻辑。\n"
        "// 若改动试次或随机化逻辑，请另存标准试次表，在「数据与计分 → 导入数据」选文件后勾选「标准 jsPsych 7/8 格式」。\n"
        "(function () {\n"
        "  'use strict';\n"
        "  const el = document.getElementById('study-config');\n"
        "  if (!el) return;\n"
        "  window.PSY_EXPERIMENT_CONFIG = JSON.parse(el.textContent);\n"
        "  // 可在此处微调 window.PSY_EXPERIMENT_CONFIG 后写回 el.textContent\n"
        "})();\n"
    )

    readme_md = (
        f"# {public_design.get('title', '行为实验')} · jsPsych 8 本地工程包\n\n"
        "本工程包由 Psy-Analysis 心理学科研工作台导出，**完全本地离线运行，不含任何外部 CDN 依赖**。\n\n"
        "## 文件结构\n"
        "- `index.html`：实验入口页（双击即可在浏览器断网运行）\n"
        "- `experiment.js`：可定制的实验入口脚本\n"
        "- `design.json`：公开实验设计参数（不包含研究内部方案、假设或文献记录）\n"
        "- `lib/jspsych-runner.iife.js` & `lib/jspsych-runner.css`：锁死版本的 jsPsych 8.5.0 运行库与样式\n\n"
        "## 数据导回分析系统\n"
        "1. 未修改实验逻辑时，将参与者下载的 `psy-local-v2` JSON 交回原研究「问卷与实验 → 数据回收」，先预览，再确认导入。\n"
        "2. 若已修改实验逻辑，请另存逐试次 CSV、TSV、JSON 数组或 JSONL。在「数据与计分 → 导入数据」中选择文件，"
        "勾选「标准 jsPsych 7/8 格式」，预览并核对编号、反应时和未作答记录，再确认导入。此路径不执行本机设计版本核验。\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.html", index_html.encode("utf-8"))
        zf.writestr("experiment.js", experiment_js.encode("utf-8"))
        zf.writestr("design.json", config_json.encode("utf-8"))
        zf.writestr("README.md", readme_md.encode("utf-8"))
        zf.writestr("lib/jspsych-runner.iife.js", _read_asset_cached(js_path))
        zf.writestr("lib/jspsych-runner.css", _read_asset_cached(css_path))
    return buf.getvalue()
