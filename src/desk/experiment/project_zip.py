"""Export a clean, zero-CDN, locally editable jsPsych 8 project ZIP."""

from __future__ import annotations

import html
import io
import json
import zipfile

from .exporter import ASSETS_DIR, _sanitize_public_design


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
        "// 注意：若大幅修改试次结构或随机化逻辑，请通过「数据与计分 → 导入外部数据（jsPsych 7/8 标准格式）」导回分析。\n"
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
        "1. 未修改试次结构时：参与者下载的 `psy-local-v2` JSON 文件可直接回到原研究「问卷与实验 → 回收作答记录」导入，由服务端重建真值核验。\n"
        "2. 若你在外部深度修改了实验代码：请将结果导出为标准 CSV/JSON，在「数据与计分 → 导入数据」中勾选标准 jsPsych 7/8 格式导入。\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.html", index_html.encode("utf-8"))
        zf.writestr("experiment.js", experiment_js.encode("utf-8"))
        zf.writestr("design.json", config_json.encode("utf-8"))
        zf.writestr("README.md", readme_md.encode("utf-8"))
        zf.writestr("lib/jspsych-runner.iife.js", js_path.read_bytes())
        zf.writestr("lib/jspsych-runner.css", css_path.read_bytes())
    return buf.getvalue()
