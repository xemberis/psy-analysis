"""Phase 3 verification: custom block builder, jsPsych 8 project ZIP export & two-way RM-ANOVA."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.engine import analyze, catalog, generate_code
from src.desk.experiment import (
    clean_jspsych_design,
    export_jspsych_project_zip,
    generate_experiment_schedule,
    generate_synthetic_experiment_receipts,
    verify_v2_receipts,
)
from src.desk.tables import transform

ROOT = Path(__file__).resolve().parents[1]


def _custom_blocks_raw():
    return {
        "kind": "experiment",
        "engine": "jspsych_v8",
        "paradigm": "custom_blocks",
        "title": "自定义积木实验",
        "stages": [
            {"id": "s1", "kind": "instructions", "title": "欢迎", "body": "请按键作答", "button_text": "开始"},
            {
                "id": "s2",
                "kind": "survey_mini",
                "title": "基线情绪",
                "items": [{"id": "M1", "text": "当前警觉度", "min": 1, "max": 7}],
            },
            {
                "id": "s3",
                "kind": "trial_block",
                "title": "正式区组",
                "practice": False,
                "randomize": True,
                "repetitions": 2,
                "fixation_ms": 200,
                "timeout_ms": 1500,
                "iti_ms": 100,
                "trials": [
                    {"id": "cb1", "stimulus": "快乐", "condition": "积极", "correct_key": "f"},
                    {"id": "cb2", "stimulus": "悲伤", "condition": "消极", "correct_key": "j"},
                ],
            },
            {"id": "s4", "kind": "rest", "title": "休息", "body": "稍作休息", "button_text": "继续"},
            {"id": "s5", "kind": "ending", "title": "结束", "body": "谢谢参与"},
        ],
    }


def test_custom_planning_counts_distinct_formal_conditions():
    raw = _custom_blocks_raw()
    trials = raw["stages"][2]["trials"]
    for i, label in enumerate(("中性", "明确")):
        trials.append(dict(trials[0], id=f"new{i}", condition=label))
    # The practice condition must be ignored even when it precedes the formal block.
    raw["stages"].insert(2, dict(raw["stages"][2], id="extra", practice=True,
                                trials=[dict(trials[0], id="prac", condition="练习")]))
    preset = clean_jspsych_design(raw)["design_contract"]["recommended_power"]
    assert preset["method"] == "rm_anova" and preset["measurements"] == 4
    single = _custom_blocks_raw()
    single["stages"][2]["trials"][1]["condition"] = "积极"
    assert clean_jspsych_design(single)["design_contract"]["recommended_power"]["method"] == ""


def test_custom_blocks_schema_parity_and_v2_verification():
    design = clean_jspsych_design(_custom_blocks_raw())
    assert design["paradigm"] == "custom_blocks"
    assert design["formal_trials"] == 4
    assert design["design_contract"]["recommended_analyses"][0]["method"] == "paired_ttest"

    script = """
    const fs = require('fs');
    const esbuild = require('./desktop/node_modules/esbuild');
    const tsCode = fs.readFileSync('./desktop/src/experiment/runtime/prng.ts', 'utf8');
    const { code } = esbuild.transformSync(tsCode, { loader: 'ts', format: 'cjs' });
    const mod = { exports: {} };
    new Function('exports', 'module', code)(mod.exports, mod);
    const d = JSON.parse(fs.readFileSync(0, 'utf8'));
    process.stdout.write(JSON.stringify(mod.exports.generateExperimentSchedule(d, 99, false)));
    """
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=ROOT,
        input=json.dumps(design),
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert json.loads(proc.stdout) == generate_experiment_schedule(design, 99, quick_pilot=False)

    receipts = generate_synthetic_experiment_receipts("p1", "s1", design, n_participants=5, seed=11)
    proj = {"id": "p1", "studies": [{"id": "s1", "designs": [design]}]}
    df, accepted, _ = verify_v2_receipts(proj, "s1", receipts, allow_synthetic=True)
    assert len(accepted) == 5
    assert df["survey_s2_M1"].between(1, 7).all()
    old = {k: v for k, v in receipts[0].items() if k != "stage_events"}
    with pytest.raises(ValueError, match="必经阶段"):
        verify_v2_receipts(proj, "s1", [old], allow_synthetic=True)
    import copy
    for bad in ("missing", "order", "answer", "position"):
        invalid = copy.deepcopy(receipts[0])
        events = invalid["stage_events"]
        if bad == "missing":
            events.pop()
        elif bad == "order":
            events.reverse()
        elif bad == "answer":
            events[1]["answers"]["M1"] = 8
        else:
            events[1]["after_trials"] = 1
        with pytest.raises(ValueError, match="阶段|问卷"):
            verify_v2_receipts(proj, "s1", [invalid], allow_synthetic=True)
    wide, _ = transform(df, {"trial_metrics": design["design_contract"]["recommended_cleaning"]})
    assert "积极_平均RT" in wide.columns and "消极_平均RT" in wide.columns


def test_jspsych_project_zip_export_and_offline_browser_run(tmp_path):
    origin = "http://127.0.0.1:8767"
    ticket = "p3-zip-ticket"
    app = create_app(tmp_path / "desk", origin=origin, ticket=ticket)
    headers = {"Host": "127.0.0.1:8767", "Origin": origin, "X-Psy-Client": "desktop"}

    with TestClient(app, base_url=origin) as client:
        assert client.post("/v1/session", headers={**headers, "X-Psy-Ticket": ticket}, json={}).status_code == 200
        client.headers.update(headers)
        proj = client.post("/v1/projects", json={"name": "工程导出测试"}).json()
        pid, sid = proj["id"], proj["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"
        proj = client.post(
            f"{base}/designs",
            json={
                "revision": proj["revision"],
                "design": {
                    "kind": "experiment",
                    "engine": "jspsych_v8",
                    "paradigm": "flanker",
                    "title": "Flanker 工程导出",
                    "practice_trials": 0,
                    "formal_trials": 8,
                    "blocks": 1,
                    "fixation_ms": 100,
                    "timeout_ms": 1000,
                    "iti_min_ms": 40,
                    "iti_max_ms": 40,
                },
            },
        ).json()
        did = proj["studies"][0]["designs"][0]["id"]
        resp = client.get(f"{base}/designs/{did}/jspsych-project")
        assert resp.status_code == 200
        assert "application/zip" in resp.headers["content-type"]

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            names = set(zf.namelist())
            assert {
                "index.html",
                "experiment.js",
                "design.json",
                "README.md",
                "lib/jspsych-runner.iife.js",
                "lib/jspsych-runner.css",
            } <= names
            idx_html = zf.read("index.html").decode("utf-8")
            assert 'src="http' not in idx_html and 'href="http' not in idx_html
            assert "protocol_id" not in zf.read("design.json").decode("utf-8")

            # Extract ZIP and verify index.html loads cleanly offline in Chromium
            from playwright.sync_api import sync_playwright

            extract_dir = tmp_path / "unzipped"
            zf.extractall(extract_dir)
            errors = []
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                page = browser.new_page()
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.route(
                    "**/*",
                    lambda route: route.continue_()
                    if route.request.url.startswith(("file://", "blob:", "data:"))
                    else route.abort(),
                )
                page.goto((extract_dir / "index.html").as_uri())
                page.wait_for_selector("#psy-start-btn", timeout=5000)
                browser.close()
            assert not errors, f"Extracted ZIP browser errors: {errors}"


def test_two_way_rm_anova_exact_2x2_and_2x3_gg_reference():
    assert any(m["id"] == "two_way_rm_anova" for m in catalog())

    # Exact 2x2 within-subjects dataset (N = 6) with clear interaction + 1 missing row
    df = pd.DataFrame(
        {
            "A1B1": [420.0, 440.0, 460.0, 430.0, 450.0, 470.0, np.nan],
            "A1B2": [480.0, 505.0, 515.0, 495.0, 510.0, 535.0, 500.0],
            "A2B1": [450.0, 465.0, 490.0, 460.0, 475.0, 500.0, 470.0],
            "A2B2": [590.0, 610.0, 635.0, 600.0, 625.0, 650.0, 610.0],
        }
    )
    plan = {
        "method": "two_way_rm_anova",
        "variables": ["A1B1", "A1B2", "A2B1", "A2B2"],
        "groups": [],
        "options": {
            "missing_strategy": "listwise",
            "factor_a_name": "情绪",
            "factor_a_levels": ["积极", "消极"],
            "factor_b_name": "一致性",
            "factor_b_levels": ["一致", "不一致"],
            "confidence": 0.95,
        },
    }
    res = analyze(df, plan)
    assert res["n"] == 6
    assert any("缺失" in w for w in res["warnings"])
    anova_tbl = next(t for t in res["tables"] if t["title"] == "双因素重复测量方差分析表")
    assert len(anova_tbl["rows"]) == 3
    # Verify interaction F against direct paired t^2 on difference-of-differences:
    # For 2x2 RM-ANOVA, F_AB == t_paired((A2B2 - A2B1) - (A1B2 - A1B1))^2!
    clean = df.dropna()
    d_inter = (clean["A2B2"] - clean["A2B1"]) - (clean["A1B2"] - clean["A1B1"])
    expected_f_ab = float((d_inter.mean() / (d_inter.std(ddof=1) / np.sqrt(len(clean)))) ** 2)
    assert res["statistics"]["f_ab"] == pytest.approx(expected_f_ab, rel=1e-9)
    assert res["statistics"]["p_ab"] < 0.001
    # Significant interaction must produce simple-effects table
    assert any("简单效应" in t["title"] for t in res["tables"])

    # Python reproduction code works cleanly
    py_code = generate_code(plan, "python")
    assert "two_way_rm_anova" in py_code

    # 2x3 design verifying Greenhouse-Geisser epsilon bounds
    rng = np.random.default_rng(42)
    n = 12
    cols_2x3 = ["A1B1", "A1B2", "A1B3", "A2B1", "A2B2", "A2B3"]
    base_s = rng.normal(500, 40, size=(n, 1))
    mat = base_s + np.array([0, 20, 90, 30, 60, 180]) + rng.normal(0, [10, 15, 45, 12, 20, 50], size=(n, 6))
    df_2x3 = pd.DataFrame(mat, columns=cols_2x3)
    res_2x3 = analyze(
        df_2x3,
        {
            "method": "two_way_rm_anova",
            "variables": cols_2x3,
            "groups": [],
            "options": {
                "missing_strategy": "listwise",
                "factor_a_name": "负荷",
                "factor_a_levels": ["低", "高"],
                "factor_b_name": "干扰",
                "factor_b_levels": ["一致", "中性", "不一致"],
                "confidence": 0.95,
            },
        },
    )
    assert 0.5 <= res_2x3["statistics"]["gg_eps_ab"] <= 1.0
    assert res_2x3["n"] == 12
    from scipy.stats import f
    from src.desk.publication import _draft_summary

    table = res_2x3["tables"][0]
    row = dict(zip(table["columns"], table["rows"][2]))
    assert row["GG df1"] == pytest.approx(1.3885963, abs=1e-6)
    assert row["GG df2"] == pytest.approx(15.274559, abs=1e-6)
    assert row["原始 p"] == pytest.approx(f.sf(row["F"], 2, 22))
    assert row["GG 校正 p"] == pytest.approx(f.sf(row["F"], row["GG df1"], row["GG df2"]))
    assert "交互效应（GG 校正） F(1.3886, 15.2746) = 12.669, p = 0.001371" in res_2x3["summary"]
    legacy = {"n": 12, "summary": "旧版 F(2, 22)", "tables": [
        {**table, "columns": table["columns"][:-2], "rows": [r[:-2] for r in table["rows"]]}
    ]}
    assert _draft_summary(plan, legacy) == res_2x3["summary"]
    assert legacy["summary"] == "旧版 F(2, 22)"


@pytest.mark.parametrize("width,packaged", [(375, False), (1366, True)])
def test_custom_pages_offline_resume_and_answers(tmp_path, width, packaged):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.experiment import export_jspsych_offline_html

    raw = _custom_blocks_raw()
    raw["stages"][2].update(timeout_ms=400, fixation_ms=100, iti_ms=0)
    raw["stages"][1]["items"].append({"id": "M2", "text": "疲倦程度", "min": 0, "max": 3})
    d = clean_jspsych_design(raw)
    p = {"id": "p1", "studies": [{"id": "s1", "designs": [d]}]}
    page_path = tmp_path / "index.html"
    if packaged:
        with zipfile.ZipFile(io.BytesIO(export_jspsych_project_zip("p1", "s1", d))) as z:
            z.extractall(tmp_path)
    else:
        page_path.write_text(export_jspsych_offline_html("p1", "s1", d), encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(offline=True, viewport={"width": width, "height": 800})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_default_timeout(7500)
        page.goto(page_path.as_uri())
        page.locator("#psy-consent-check").check()
        page.locator("#psy-start-btn").click()
        expect(page.get_by_text("请按键作答", exact=True)).to_be_visible()
        button = page.locator(".jspsych-btn")
        button.click()
        expect(button).to_be_disabled()
        page.get_by_label("当前警觉度").select_option("6")
        expect(button).to_be_disabled()
        page.get_by_label("疲倦程度").select_option("0")
        expect(button).to_be_enabled()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=tmp_path / "survey.png")
        button.click()
        page.locator(".psy-stroop-word").first.wait_for()
        expect(page.get_by_text("稍作休息", exact=True)).to_be_visible()
        if not packaged:
            page.reload()
            page.locator("#psy-consent-check").check()
            page.locator("#psy-resume-btn").click()
            expect(page.get_by_text("稍作休息", exact=True)).to_be_visible()
        button.click()
        expect(page.get_by_text("谢谢参与", exact=True)).to_be_visible()
        with page.expect_download() as download:
            button.click()
        result = json.loads(download.value.path().read_text(encoding="utf-8-sig"))
        browser.close()
    assert not errors
    assert result["status"] == "completed"
    assert [e["kind"] for e in result["stage_events"]] == ["instructions", "survey_mini", "rest", "ending"]
    assert [e["after_trials"] for e in result["stage_events"]] == [0, 0, 4, 4]
    assert len(result["trials"]) == 4
    assert all(t["rt_ms"] is None for t in result["trials"])
    frame, _, _ = verify_v2_receipts(p, "s1", [result])
    assert frame["survey_s2_M1"].tolist() == [6] * 4
    assert frame["survey_s2_M2"].tolist() == [0] * 4
