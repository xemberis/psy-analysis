"""Self-contained offline HTML exporter for jsPsych 8 experiments & survey+task bundles (zero CDN)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ..offline import check_survey_ids
from .custom_blocks import validate_ending

ASSETS_DIR = Path(__file__).resolve().with_name("assets")
PUBLIC_JSPSYCH_FIELDS = frozenset(
    {
        "id",
        "version",
        "kind",
        "engine",
        "paradigm",
        "spec_version",
        "title",
        "instructions",
        "created_at",
        "colors",
        "canvas_theme",
        "congruent_ratio",
        "practice_trials",
        "formal_trials",
        "blocks",
        "fixation_ms",
        "timeout_ms",
        "iti_min_ms",
        "iti_max_ms",
        "practice_feedback",
        "show_key_hints",
        "no_immediate_repeat",
        "allow_custom_pid",
        "randomization",
        "custom_stimuli",
        # Flanker
        "left_key",
        "right_key",
        "include_neutral",
        # Go/No-Go
        "go_stimulus",
        "nogo_stimulus",
        "go_key",
        "go_ratio",
        # N-back
        "n_level",
        "letters",
        "target_ratio",
        "target_key",
        "nontarget_key",
        "stimulus_ms",
        # Recognition
        "old_key",
        "new_key",
        "study_duration_ms",
        # Custom blocks (Phase 3)
        "stages",
        # Session bundle (survey + experiment)
        "survey_design_id",
        "experiment_design_id",
        "survey_design",
        "experiment_design",
    }
)


def _safe_inline_script(source: str) -> str:
    return (
        source.replace("</script", "<\\/script")
        .replace("</SCRIPT", "<\\/SCRIPT")
        .replace("<!--", "<\\!--")
    )


def _safe_inline_style(source: str) -> str:
    return source.replace("</style", "<\\/style").replace("</STYLE", "<\\/STYLE")


def _sanitize_public_design(design: dict) -> dict:
    experiment = design.get("experiment_design") or design
    if experiment.get("paradigm") == "custom_blocks":
        validate_ending(experiment["stages"])
    out = {k: v for k, v in design.items() if k in PUBLIC_JSPSYCH_FIELDS}
    if isinstance(out.get("survey_design"), dict):
        check_survey_ids(out["survey_design"]["items"])
        allowed_survey = {"id", "version", "kind", "title", "instructions", "created_at", "items"}
        out["survey_design"] = {
            k: v for k, v in out["survey_design"].items() if k in allowed_survey
        }
    if isinstance(out.get("experiment_design"), dict):
        out["experiment_design"] = {
            k: v for k, v in out["experiment_design"].items() if k in PUBLIC_JSPSYCH_FIELDS
        }
    return out


def export_jspsych_offline_html(pid: str, sid: str, design: dict) -> str:
    """Build a single self-contained offline HTML file with inlined jsPsych 8 IIFE."""
    js_path = ASSETS_DIR / "jspsych-runner.iife.js"
    css_path = ASSETS_DIR / "jspsych-runner.css"
    if not js_path.is_file() or not css_path.is_file():
        raise ValueError(
            "离线 jsPsych 8 运行库尚未构建，请先运行 npm.cmd --prefix desktop run build。"
        )
    runner_js = _safe_inline_script(js_path.read_text(encoding="utf-8"))
    runner_css = _safe_inline_style(css_path.read_text(encoding="utf-8"))

    public_design = _sanitize_public_design(design)
    config = {"project_id": pid, "study_id": sid, "design": public_design}
    payload = (
        json.dumps(config, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    title_text = html.escape(str(design.get("title", "行为实验")))
    csp = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data:; connect-src 'none'"
    )
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">\n'
        f"<title>{title_text}</title>\n"
        f"<style>{runner_css}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div id="psy-experiment-root"></div>\n'
        f'<script id="study-config" type="application/json">{payload}</script>\n'
        f"<script>{runner_js}</script>\n"
        "</body>\n"
        "</html>\n"
    )
