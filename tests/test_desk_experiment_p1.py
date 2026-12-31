"""Collection boundaries, real keyboard timing, manuscript text and studio round trips."""

import io
import json
import zipfile
from collections import Counter

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.experiment import (
    build_experiment_method_text, clean_jspsych_design, export_jspsych_offline_html,
    export_jspsych_project_zip, generate_experiment_schedule, verify_v2_receipts,
)
from src.desk.publication import _draft_summary


def _raw(paradigm="stroop", **kwargs):
    return dict(kind="experiment", engine="jspsych_v8", paradigm=paradigm, title="隔离验收",
                practice_trials=0, formal_trials=20, blocks=1, **kwargs)


def _receipt(pid, sid, design, quick):
    schedule = generate_experiment_schedule(design, 77, quick_pilot=quick)
    return dict(
        schema="psy-local-v2", project_id=pid, study_id=sid, design_id=design["id"],
        design_version=design["version"], receipt_id="rcpt_00123", participant_id="audit_01",
        seed=77, duration_ms=32000, status="completed", quick_pilot=quick,
        trials=[dict(trial_id=t["trial_id"], trial_index=t["trial_index"], stimulus_id=t["stimulus_id"],
                     response=t["correct_response"], rt_ms=420) for t in schedule],
    )


def test_pilot_is_read_only_and_cannot_shorten_collection(tmp_path):
    origin = "http://127.0.0.1:8766"
    app = create_app(tmp_path / "desk", origin=origin, ticket="p1-ticket")
    with TestClient(app, base_url=origin) as client:
        client.headers.update({"Host": "127.0.0.1:8766", "Origin": origin, "X-Psy-Client": "desktop"})
        assert client.post("/v1/session", headers={"X-Psy-Ticket": "p1-ticket"}, json={}).status_code == 200
        project = client.post("/v1/projects", json={"name": "试跑隔离"}).json()
        pid, sid = project["id"], project["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"
        saved = client.post(base + "/designs", json={"revision": project["revision"], "design": _raw()}).json()
        design = saved["studies"][0]["designs"][0]
        url = f"{base}/designs/{design['id']}/pilot-receipt"
        short = _receipt(pid, sid, design, True)
        full = _receipt(pid, sid, design, False)
        assert len(short["trials"]) == 8 and len(full["trials"]) == 20
        for record in (short, dict(full, pilot=True)):
            check = client.post(url, json={"receipt": record, "quick_pilot": record["quick_pilot"]})
            assert check.status_code == 200 and check.json()["formal_trials"] == len(record["trials"])
        for body in ({"receipt": short}, {"receipt": short, "quick_pilot": "true"},
                     {"receipt": dict(full, design_id="other")}):
            assert client.post(url, json=body).status_code == 422
        unmarked = short.copy()
        del unmarked["quick_pilot"]
        for invalid in (short, unmarked, dict(full, pilot=True), dict(full, quick_pilot=True),
                        dict(short, status="interrupted"), dict(full, quick_pilot="false")):
            for endpoint in ("receipts/preview", "receipts"):
                res = client.post(f"{base}/{endpoint}", json={
                    "revision": saved["revision"], "receipts": [invalid], "quick_pilot": True,
                })
                assert res.status_code == 422, res.text[:250]
        after = client.get(f"/v1/projects/{pid}").json()
        assert after["revision"] == saved["revision"] and not after["studies"][0]["datasets"]
        del full["quick_pilot"]
        interrupted = dict(full, status="interrupted", receipt_id="rcpt_00456", participant_id="audit_02",
                           trials=full["trials"][:8])
        res = client.post(base + "/receipts", json={"revision": saved["revision"], "receipts": [interrupted, full]})
        assert res.status_code == 200
        version = res.json()["studies"][0]["datasets"][0]["versions"][0]
        assert version["rows"] == 28 and version["summary"]["interrupted"] == 1


def test_design_timing_boundaries():
    assert clean_jspsych_design(_raw("n_back", timeout_ms=300))["stimulus_ms"] == 300
    assert clean_jspsych_design(_raw("n_back", timeout_ms=900, stimulus_ms=900))["stimulus_ms"] == 900
    with pytest.raises(ValueError, match="刺激呈现时长"):
        clean_jspsych_design(_raw("n_back", timeout_ms=900, stimulus_ms=950))


@pytest.mark.parametrize("packaged", [False, True])
def test_nback_visible_then_blank_then_late_key_and_timeout(tmp_path, packaged):
    from playwright.sync_api import expect, sync_playwright

    duration = 600 if packaged else 300
    design = clean_jspsych_design(_raw("n_back", stimulus_ms=duration, timeout_ms=2000,
                                       fixation_ms=150, iti_min_ms=100, iti_max_ms=100))
    path = tmp_path / "index.html"
    if packaged:
        with zipfile.ZipFile(io.BytesIO(export_jspsych_project_zip("p1", "s1", design))) as z:
            z.extractall(tmp_path)
    else:
        path.write_text(export_jspsych_offline_html("p1", "s1", design), encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(offline=True)
        page.goto(path.as_uri())
        page.locator("#psy-consent-check").check()
        page.evaluate("""() => {
            const timing = window.timing = {}
            new MutationObserver(() => {
                const word = document.querySelector('.psy-stroop-word')
                if (!word || timing.hidden) return
                if (getComputedStyle(word).visibility === 'visible') timing.start ??= performance.now()
                else if (timing.start) timing.hidden = performance.now() - timing.start
            }).observe(document.body, {attributes: true, subtree: true, childList: true})
        }""")
        page.locator("#psy-start-btn").click()
        word = page.locator(".psy-stroop-word")
        progress = page.locator("#psy-stage-progress")
        page.wait_for_function("() => !!window.timing.start", polling="raf")
        page.wait_for_timeout(850)
        expect(progress).to_contain_text("进度 1 / 20")
        assert word.count() == 1 and not word.is_visible()
        observed_ms = page.evaluate("window.timing.hidden")
        assert duration - 30 <= observed_ms <= duration + 150
        page.keyboard.press("f")
        page.wait_for_function("""() => {
            const el = document.querySelector('.psy-stroop-word')
            return el && getComputedStyle(el).visibility === 'visible' &&
                   document.querySelector('#psy-stage-progress').textContent.includes('进度 2 / 20')
        }""", polling="raf")
        page.keyboard.press("j")
        expect(progress).to_contain_text("进度 3 / 20")
        expect(progress).to_contain_text("进度 4 / 20")
        with page.expect_download() as download:
            page.locator("#psy-abort-btn").click()
        receipt = json.loads(download.value.path().read_text(encoding="utf-8-sig"))
        browser.close()
    trials = receipt["trials"]
    assert receipt["status"] == "interrupted" and len(trials) == 3
    assert trials[0]["response"] == "f" and 800 <= trials[0]["rt_ms"] < 2000
    assert trials[1]["response"] == "j" and trials[1]["rt_ms"] < 300
    assert trials[2]["response"] is None and trials[2]["rt_ms"] is None
    (tmp_path / "timing.json").write_text(json.dumps({
        "export": "zip" if packaged else "html", "configured_ms": duration,
        "dom_visible_ms": round(observed_ms, 1), "late_key_ms": trials[0]["rt_ms"],
        "early_key_ms": trials[1]["rt_ms"], "no_key_ms": trials[2]["rt_ms"],
    }), encoding="utf-8")
    project = {"id": "p1", "studies": [{"id": "s1", "designs": [design]}]}
    frame, _, _ = verify_v2_receipts(project, "s1", [receipt])
    assert len(frame) == 3 and bool(frame.iloc[-1]["timed_out"])


def test_report_uses_stimulus_conditions_and_separate_exclusions():
    stimuli = [{"word": w, "condition": c} for w, c in
               [("压力", "消极"), ("焦虑", "消极"), ("椅子", "中性"), ("快乐", "积极")]]
    design = clean_jspsych_design(_raw(custom_stimuli=stimuli))
    trials = generate_experiment_schedule(design, 2026)
    assert Counter(t["condition"] for t in trials) == {"消极": 10, "中性": 5, "积极": 5}
    chain = [{"rules": {"trial_metrics": design["design_contract"]["recommended_cleaning"]},
              "trial_metrics_summary": {"rt_excluded_timeout": 3, "rt_excluded_incorrect": 2}}]
    text = build_experiment_method_text(design, chain, {})
    assert "消极、中性、积极" in text and "不放回" in text and "未设置练习" in text
    assert not any(bad in text for bad in ("一致", "相邻", "50%", "练习阶段提供"))
    assert "超时试次 3 条" in text and "错误试次 2 条" in text
    standard = build_experiment_method_text(clean_jspsych_design(_raw()), [], {})
    assert "四舍五入" in standard and "尝试减少" in standard


def test_paired_contrast_and_legacy_summary(monkeypatch):
    from src.analysis.ttest import paired_ttest
    from src.output import formatter

    variables = ["不一致_平均RT", "一致_平均RT"]
    result = paired_ttest(pd.DataFrame({variables[0]: [520, 608, 582], variables[1]: [410, 480, 512]}), *variables)
    for language in ("zh", "en"):
        monkeypatch.setattr(formatter, "_lang", lambda: language)
        text = formatter._format_ttest(result)
        assert "不一致_平均RT − 一致_平均RT" in text and "前后测" not in text and "pre- and post-test" not in text
    previous = {"summary": "配对样本t检验结果显示，前后测之间存在显著差异（t(2)=4.0）"}
    corrected = _draft_summary({"method": "paired_ttest", "variables": variables}, previous)
    assert "不一致_平均RT − 一致_平均RT" in corrected and "前后测" in previous["summary"]


@pytest.mark.parametrize("paradigm", ["go_nogo", "n_back", "recognition"])
def test_signal_detection_requires_a_planning_choice(paradigm):
    preset = clean_jspsych_design(_raw(paradigm))["design_contract"]["recommended_power"]
    assert not preset["method"] and "单样本" in preset["note"]
