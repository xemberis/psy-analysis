"""Phase 2 verification: 4 new paradigms, per-subject SDT, Excel stimuli, bundle, merge, external jsPsych & resume."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.stats import norm

from src.desk.api import create_app
from src.desk.experiment import (
    check_experiment_design,
    clean_jspsych_design,
    export_jspsych_offline_html,
    generate_experiment_schedule,
    generate_synthetic_experiment_receipts,
    parse_external_jspsych,
    parse_stimulus_upload,
    verify_v2_receipts,
)
from src.desk.tables import transform

ROOT = Path(__file__).resolve().parents[1]


def _client_ctx(tmp_path):
    origin = "http://127.0.0.1:8766"
    ticket = "p2-ticket"
    app = create_app(tmp_path / "desk", origin=origin, ticket=ticket)
    headers = {"Host": "127.0.0.1:8766", "Origin": origin, "X-Psy-Client": "desktop"}
    return app, origin, ticket, headers


def test_all_five_paradigms_python_typescript_prng_parity():
    designs = [
        clean_jspsych_design({"kind": "experiment", "engine": "jspsych_v8", "paradigm": "stroop", "title": "S", "practice_trials": 4, "formal_trials": 16, "blocks": 2}),
        clean_jspsych_design({"kind": "experiment", "engine": "jspsych_v8", "paradigm": "flanker", "title": "F", "practice_trials": 4, "formal_trials": 18, "blocks": 2, "include_neutral": True}),
        clean_jspsych_design({"kind": "experiment", "engine": "jspsych_v8", "paradigm": "go_nogo", "title": "G", "practice_trials": 4, "formal_trials": 20, "blocks": 2}),
        clean_jspsych_design({"kind": "experiment", "engine": "jspsych_v8", "paradigm": "n_back", "title": "N", "n_level": 2, "practice_trials": 6, "formal_trials": 20, "blocks": 2}),
        clean_jspsych_design({"kind": "experiment", "engine": "jspsych_v8", "paradigm": "recognition", "title": "R"}),
    ]
    script = """
    const fs = require('fs');
    const esbuild = require('./desktop/node_modules/esbuild');
    const tsCode = fs.readFileSync('./desktop/src/experiment/runtime/prng.ts', 'utf8');
    const { code } = esbuild.transformSync(tsCode, { loader: 'ts', format: 'cjs' });
    const mod = { exports: {} };
    new Function('exports', 'module', code)(mod.exports, mod);
    const input = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = input.designs.map(d => mod.exports.generateExperimentSchedule(d, 2026, false));
    process.stdout.write(JSON.stringify(out));
    """
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=ROOT,
        input=json.dumps({"designs": designs}),
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=True,
    )
    js_schedules = json.loads(proc.stdout)
    for design, js_sched in zip(designs, js_schedules):
        py_sched = generate_experiment_schedule(design, 2026, quick_pilot=False)
        assert js_sched == py_sched, f"Parity mismatch for {design['paradigm']}"


def test_go_nogo_inhibition_ground_truth_and_exact_hautus_sdt():
    design = clean_jspsych_design(
        {
            "kind": "experiment",
            "engine": "jspsych_v8",
            "paradigm": "go_nogo",
            "title": "Go/No-Go 抑制",
            "practice_trials": 0,
            "formal_trials": 20,
            "blocks": 1,
            "go_ratio": 0.75,
        }
    )
    schedule = generate_experiment_schedule(design, 77)
    # Construct exact known responses:
    # 15 Go trials -> press 'j' on 12 (hit=12), miss 3 (miss=3)
    # 5 No-Go trials -> withhold on 4 (CR=4), press 'j' on 1 (FA=1)
    go_seen, nogo_seen = 0, 0
    trials = []
    for t in schedule:
        if t["correct_response"] is not None:
            go_seen += 1
            resp = "j" if go_seen <= 12 else None
            rt = 420.0 if resp else 2000.0
        else:
            nogo_seen += 1
            resp = "j" if nogo_seen == 1 else None
            rt = 380.0 if resp else 2000.0
        trials.append(
            {
                "trial_id": t["trial_id"],
                "trial_index": t["trial_index"],
                "block": t["block"],
                "practice": t["practice"],
                "stimulus_id": t["stimulus_id"],
                "response": resp,
                "rt_ms": rt,
            }
        )
    rcpt = {
        "schema": "psy-local-v2",
        "engine": "jspsych_v8",
        "paradigm": "go_nogo",
        "project_id": "p1",
        "study_id": "s1",
        "design_id": design["id"],
        "design_version": design["version"],
        "participant_id": "GNG_01",
        "receipt_id": "rcpt_gng_0001",
        "record_revision": 1,
        "status": "completed",
        "seed": 77,
        "duration_ms": 18000,
        "runtime_meta": {"jspsych_version": "8.5.0", "blur_count": 0, "visibility_hidden_count": 0, "estimated_fps": 60},
        "trials": trials,
    }
    proj = {"id": "p1", "studies": [{"id": "s1", "designs": [design]}]}
    df, _, _ = verify_v2_receipts(proj, "s1", [rcpt])
    assert int((df["outcome"] == "hit").sum()) == 12
    assert int((df["outcome"] == "miss").sum()) == 3
    assert int((df["outcome"] == "false_alarm").sum()) == 1
    assert int((df["outcome"] == "correct_rejection").sum()) == 4

    wide, _ = transform(df, {"trial_metrics": design["design_contract"]["recommended_cleaning"]})
    assert len(wide) == 1
    row = wide.iloc[0]
    exp_hr = (12 + 0.5) / (15 + 1.0)
    exp_far = (1 + 0.5) / (5 + 1.0)
    exp_dp = norm.ppf(exp_hr) - norm.ppf(exp_far)
    exp_c = -0.5 * (norm.ppf(exp_hr) + norm.ppf(exp_far))
    assert row["击中数"] == 12 and row["漏报数"] == 3 and row["虚报数"] == 1 and row["正确拒绝数"] == 4
    assert row["No-Go_有效RT试次数"] == 0 and pd.isna(row["No-Go_平均RT"])
    assert row["Go_有效RT试次数"] == 12 and row["Go_平均RT"] == 420
    assert row["No-Go_正确率"] == pytest.approx(0.8)
    assert row["Go_遗漏率"] == pytest.approx(0.2)
    assert row["灵敏度_d_prime"] == pytest.approx(exp_dp, abs=1e-5)
    assert row["判断标准_c"] == pytest.approx(exp_c, abs=1e-5)


def test_stimulus_csv_upload_emotional_stroop_and_recognition():
    emo_csv = "word,condition\n焦虑,消极\n压力,消极\n桌椅,中性\n快乐,积极\n".encode("utf-8")
    parsed = parse_stimulus_upload(emo_csv, "emo.csv", "stroop")
    assert parsed["count"] == 4
    assert parsed["conditions"] == ["消极", "中性", "积极"]

    emo_design = clean_jspsych_design(
        {
            "kind": "experiment",
            "engine": "jspsych_v8",
            "paradigm": "stroop",
            "title": "情绪 Stroop",
            "practice_trials": 4,
            "formal_trials": 24,
            "blocks": 2,
            "custom_stimuli": parsed["stimuli"],
        }
    )
    assert emo_design["design_contract"]["recommended_analyses"][0]["method"] == "repeated_anova"
    chk = check_experiment_design(emo_design)
    assert chk["formal_trials"] == 24

    rec_csv = "word,item_type\n月亮,old\n河流,old\n大楼,new\n汽车,new\n".encode("utf-8")
    rec_parsed = parse_stimulus_upload(rec_csv, "rec.csv", "recognition")
    assert rec_parsed["count"] == 4


def test_external_jspsych_standard_import_keeps_english_and_null_responses():
    csv_bytes = (
        "subject,trial_index,trial_type,rt,response,correct,condition\n"
        "S01,0,html-keyboard-response,450,j,true,Go\n"
        "S01,1,html-keyboard-response,,,true,No-Go\n"
    ).encode("utf-8")
    df, meta = parse_external_jspsych(csv_bytes, "ext_jspsych.csv")
    assert len(df) == 2
    assert "participant_id" in df.columns and "rt_ms" in df.columns
    assert pd.isna(df.iloc[1]["response"])


def test_bundle_dual_import_and_dataset_merge_api(tmp_path):
    app, origin, ticket, headers = _client_ctx(tmp_path)
    with TestClient(app, base_url=origin) as client:
        assert client.post("/v1/session", headers={**headers, "X-Psy-Ticket": ticket}, json={}).status_code == 200
        client.headers.update(headers)

        proj = client.post("/v1/projects", json={"name": "问卷+实验联合研究"}).json()
        pid, sid = proj["id"], proj["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"

        # Save survey + Flanker experiment
        proj = client.post(
            f"{base}/designs",
            json={
                "revision": proj["revision"],
                "design": {
                    "kind": "survey",
                    "title": "焦虑简表",
                    "items": [
                        {"id": "A1", "text": "感到紧张", "min": 1, "max": 5, "reverse": False, "dimension": "焦虑"},
                        {"id": "A2", "text": "难以放松", "min": 1, "max": 5, "reverse": False, "dimension": "焦虑"},
                    ],
                },
            },
        ).json()
        survey_d = proj["studies"][0]["designs"][0]

        proj = client.post(
            f"{base}/designs",
            json={
                "revision": proj["revision"],
                "design": {
                    "kind": "experiment",
                    "engine": "jspsych_v8",
                    "paradigm": "flanker",
                    "title": "Flanker 任务",
                    "practice_trials": 0,
                    "formal_trials": 12,
                    "blocks": 1,
                },
            },
        ).json()
        exp_d = proj["studies"][0]["designs"][1]

        # Save Session Bundle & export offline HTML
        proj = client.post(
            f"{base}/bundles",
            json={
                "revision": proj["revision"],
                "title": "焦虑与冲突一包连测",
                "survey_design_id": survey_d["id"],
                "experiment_design_id": exp_d["id"],
            },
        ).json()
        bundle_d = proj["studies"][0]["designs"][2]
        dl = client.get(f"{base}/designs/{bundle_d['id']}/offline")
        assert dl.status_code == 200
        assert "connect-src 'none'" in dl.text and "焦虑简表" in dl.text and "Flanker 任务" in dl.text

        # Build 3 synthetic bundle receipts sharing identical participant_id
        exp_rcpts = generate_synthetic_experiment_receipts(pid, sid, exp_d, n_participants=4, seed=55)
        bundle_rcpts = []
        for idx in range(3):
            pid_code = f"BUNDLE_U0{idx + 1}"
            er = {**exp_rcpts[idx], "synthetic": False, "participant_id": pid_code, "receipt_id": f"re_0000000{idx + 1}"}
            sr = {
                "schema": "psy-local-v1",
                "project_id": pid,
                "study_id": sid,
                "design_id": survey_d["id"],
                "design_version": survey_d["version"],
                "participant_id": pid_code,
                "receipt_id": f"rs_0000000{idx + 1}",
                "record_revision": 1,
                "status": "completed",
                "duration_ms": 5000,
                "answers": {"A1": 2 + idx, "A2": 3 + (idx % 2)},
                "trials": [],
            }
            bundle_rcpts.append(
                {
                    "schema": "psy-local-bundle-v1",
                    "project_id": pid,
                    "study_id": sid,
                    "bundle_id": bundle_d["id"],
                    "participant_id": pid_code,
                    "survey_receipt": sr,
                    "experiment_receipt": er,
                }
            )

        first = bundle_rcpts[0]
        for bad in (
            dict(first, pilot=True),
            dict(first, experiment_receipt=dict(first["experiment_receipt"], quick_pilot=True)),
        ):
            for endpoint in ("receipts/preview", "receipts"):
                blocked = client.post(f"{base}/{endpoint}", json={"revision": proj["revision"], "receipts": [bad]})
                assert blocked.status_code == 422 and "试跑" in blocked.text
        assert not client.get(f"/v1/projects/{pid}").json()["studies"][0]["datasets"]
        prev = client.post(f"{base}/receipts/preview", json={"receipts": bundle_rcpts})
        assert prev.status_code == 200 and prev.json()["bundle"] is True

        proj = client.post(
            f"{base}/receipts",
            json={"revision": proj["revision"], "receipts": bundle_rcpts},
        ).json()
        assert len(proj["studies"][0]["datasets"]) == 2
        survey_ds, exp_ds = proj["studies"][0]["datasets"]

        # Summarize experiment into participant-level wide table
        proj = client.post(
            f"{base}/transform",
            json={
                "revision": proj["revision"],
                "dataset_id": exp_ds["id"],
                "version_id": exp_ds["active_version_id"],
                "rules": {"trial_metrics": exp_d["design_contract"]["recommended_cleaning"]},
            },
        ).json()

        # Merge survey dataset & experiment wide table by participant_id
        mp = client.post(
            f"{base}/datasets/merge-preview",
            json={
                "revision": proj["revision"],
                "left_dataset_id": survey_ds["id"],
                "right_dataset_id": exp_ds["id"],
                "left_key": "participant_id",
                "right_key": "participant_id",
                "how": "inner",
                "duplicate_policy": "error",
            },
        )
        assert mp.status_code == 200
        assert mp.json()["stats"]["matched_n"] == 3

        merged_proj = client.post(
            f"{base}/datasets/merge",
            json={
                "revision": proj["revision"],
                "left_dataset_id": survey_ds["id"],
                "right_dataset_id": exp_ds["id"],
                "left_key": "participant_id",
                "right_key": "participant_id",
                "how": "inner",
                "duplicate_policy": "error",
                "name": "焦虑×Flanker联合表",
            },
        ).json()
        merged_ds = merged_proj["studies"][0]["datasets"][-1]
        assert merged_ds["name"] == "焦虑×Flanker联合表"
        cols = merged_ds["versions"][-1]["columns"]
        assert "A1" in cols and "Flanker干扰效应_ms" in cols
