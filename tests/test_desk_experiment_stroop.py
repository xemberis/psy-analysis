"""Comprehensive tests for jsPsych 8 Stroop paradigm, v2 receipts, trial_metrics and paper draft."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from src.desk.experiment import (
    check_stroop_design,
    clean_jspsych_design,
    export_jspsych_offline_html,
    generate_stroop_schedule,
    generate_synthetic_stroop_receipts,
    verify_v2_receipts,
)
from src.desk.offline import clean_design, export_page, receipt_frame
from src.desk.publication import draft_sections
from src.desk.publication_lineage import run_lineage
from src.desk.tables import transform

ROOT = Path(__file__).resolve().parents[1]


def _stroop_raw(**overrides):
    base = {
        "kind": "experiment",
        "engine": "jspsych_v8",
        "paradigm": "stroop",
        "title": "经典色词 Stroop 实验",
        "practice_trials": 8,
        "formal_trials": 32,
        "blocks": 2,
        "fixation_ms": 500,
        "timeout_ms": 2000,
        "iti_min_ms": 500,
        "iti_max_ms": 800,
    }
    base.update(overrides)
    return base


def test_stroop_schema_contrast_balance_and_no_repeat():
    design = clean_design(_stroop_raw())
    assert design["engine"] == "jspsych_v8"
    assert design["paradigm"] == "stroop"
    assert "design_contract" in design
    assert design["design_contract"]["recommended_analyses"][0]["method"] == "paired_ttest"

    check = check_stroop_design(design, seed=2026)
    assert check["practice_trials"] == 8
    assert check["formal_trials"] == 32
    assert all(b["congruent"] == 8 and b["incongruent"] == 8 for b in check["blocks"])
    assert all(b["adjacent_repeats"] == 0 for b in check["blocks"])
    assert all(c["accessible"] for c in check["contrast"])

    light = clean_jspsych_design(_stroop_raw(canvas_theme="light"))
    light_check = check_stroop_design(light, seed=2026)
    yellow = next(c for c in light_check["contrast"] if c["id"] == "yellow")
    assert yellow["accessible"] is False
    assert any("对比度" in w for w in light_check["warnings"])


def test_python_and_typescript_prng_schedule_exact_parity():
    design = clean_jspsych_design(_stroop_raw(practice_trials=8, formal_trials=40, blocks=2))
    script = """
    const fs = require('fs');
    const esbuild = require('./desktop/node_modules/esbuild');
    const tsCode = fs.readFileSync('./desktop/src/experiment/runtime/prng.ts', 'utf8');
    const { code } = esbuild.transformSync(tsCode, { loader: 'ts', format: 'cjs' });
    const mod = { exports: {} };
    new Function('exports', 'module', code)(mod.exports, mod);
    const input = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = {};
    for (const seed of input.seeds) {
      out[String(seed)] = mod.exports.generateStroopSchedule(input.design, seed, false);
      out[String(seed) + '_quick'] = mod.exports.generateStroopSchedule(input.design, seed, true);
    }
    process.stdout.write(JSON.stringify(out));
    """
    seeds = [1, 42, 2026, 987654321]
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=ROOT,
        input=json.dumps({"design": design, "seeds": seeds}),
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=True,
    )
    js_out = json.loads(proc.stdout)
    for seed in seeds:
        assert js_out[str(seed)] == generate_stroop_schedule(design, seed, quick_pilot=False)
        assert js_out[f"{seed}_quick"] == generate_stroop_schedule(design, seed, quick_pilot=True)


def test_offline_jspsych_html_is_self_contained_and_safe():
    design = clean_jspsych_design(
        _stroop_raw(title="Stroop </script><img src=x onerror=alert(1)>")
    )
    design["protocol_id"] = "internal-secret-protocol-id"
    html_text = export_page("proj1", "study1", design)
    assert 'src="http' not in html_text and 'href="http' not in html_text
    assert "src='http" not in html_text and "href='http" not in html_text
    assert "connect-src 'none'" in html_text
    assert "</script><img" not in html_text
    assert "internal-secret-protocol-id" not in html_text
    cfg_match = re.search(
        r'id="study-config" type="application/json">(.*?)</script>', html_text, re.S
    )
    assert cfg_match is not None
    cfg = json.loads(cfg_match.group(1))
    assert cfg["design"]["engine"] == "jspsych_v8"
    assert "protocol_id" not in cfg["design"]


def test_v2_receipt_server_ground_truth_and_tamper_rejection():
    design = clean_jspsych_design(_stroop_raw(practice_trials=4, formal_trials=16, blocks=2))
    project = {"id": "p1", "studies": [{"id": "s1", "designs": [design]}]}
    receipts = generate_synthetic_stroop_receipts("p1", "s1", design, n_participants=2, seed=99)
    real_receipt = {**receipts[0], "synthetic": False}
    # Tamper with client-side correct/condition (should be ignored; server recomputes)
    for t in real_receipt["trials"]:
        t["correct"] = False
        t["condition"] = "被篡改条件"

    frame, accepted, summary = receipt_frame(project, "s1", [real_receipt])
    assert summary["accepted"] == 1
    assert summary["engine"] == "jspsych_v8"
    assert set(frame["condition"].unique()).issubset({"一致", "不一致"})
    assert frame["correct"].sum() > 0

    # Synthetic receipt must be rejected on real import
    with pytest.raises(ValueError, match="合成演练"):
        receipt_frame(project, "s1", [receipts[0]])

    # Tampered trial_id or seed must be rejected
    bad_trial = json.loads(json.dumps(real_receipt))
    bad_trial["trials"][0]["stimulus_id"] = "w_red__c_fake"
    with pytest.raises(ValueError, match="不一致"):
        receipt_frame(project, "s1", [bad_trial])

    bad_seed = {**real_receipt, "seed": real_receipt["seed"] + 1}
    with pytest.raises(ValueError, match="不一致"):
        receipt_frame(project, "s1", [bad_seed])


def test_trial_metrics_separate_rt_and_accuracy_denominators():
    design = clean_jspsych_design(_stroop_raw(practice_trials=4, formal_trials=24, blocks=2))
    project = {"id": "p1", "studies": [{"id": "s1", "designs": [design]}]}
    receipts = generate_synthetic_stroop_receipts("p1", "s1", design, n_participants=6, seed=123)
    raw_df, _, _ = verify_v2_receipts(project, "s1", receipts, allow_synthetic=True)

    exclusions = []
    wide, summary = transform(
        raw_df,
        {"trial_metrics": design["design_contract"]["recommended_cleaning"]},
        exclusions=exclusions,
    )
    # 6 synthetic participants: 5 completed, 1 interrupted -> 5 rows in wide table
    assert len(wide) == 5
    for col in (
        "一致_平均RT",
        "不一致_平均RT",
        "Stroop干扰效应_ms",
        "一致_正确率",
        "不一致_正确率",
        "一致_遗漏率",
        "不一致_遗漏率",
        "总有效试次数",
        "切屏次数",
    ):
        assert col in wide.columns
    # Verify accuracy is computed on ALL formal trials (not 1.0 after RT correct-only filter!)
    assert (wide["不一致_正确率"] < 1.0).any() or (wide["一致_正确率"] < 1.0).any()
    assert (wide["总有效试次数"] == 24).all()
    # Verify Stroop effect equals Incongruent - Congruent
    diff = (wide["不一致_平均RT"] - wide["一致_平均RT"] - wide["Stroop干扰效应_ms"]).abs().max()
    assert diff < 1e-9
    assert summary["trial_metrics_summary"]["collected_participants"] == 6
    assert summary["trial_metrics_summary"]["interrupted_participants"] == 1
    assert len(exclusions) > 0


def test_full_api_stroop_loop_dryrun_stats_paper_and_backup(tmp_path):
    from fastapi.testclient import TestClient
    from src.desk.api import create_app

    origin = "http://127.0.0.1:8765"
    ticket = "stroop-test-ticket"
    app = create_app(tmp_path / "desk", origin=origin, ticket=ticket)
    headers = {"Host": "127.0.0.1:8765", "Origin": origin, "X-Psy-Client": "desktop"}

    with TestClient(app, base_url=origin) as client:
        auth = client.post(
            "/v1/session",
            headers={**headers, "X-Psy-Ticket": ticket},
            json={},
        )
        assert auth.status_code == 200
        client.headers.update(headers)

        created = client.post("/v1/projects", json={"name": "Stroop 全链路研究"})
        assert created.status_code == 200
        proj = created.json()
        pid = proj["id"]
        sid = proj["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"

        # 1. Check design
        chk = client.post(f"{base}/experiments/check", json={"design": _stroop_raw()})
        assert chk.status_code == 200
        assert chk.json()["check"]["formal_trials"] == 32

        # 2. Save Stroop design
        saved = client.post(
            f"{base}/designs",
            json={"revision": proj["revision"], "design": _stroop_raw()},
        )
        assert saved.status_code == 200
        proj = saved.json()
        design = proj["studies"][0]["designs"][0]
        did = design["id"]

        # 3. Export offline HTML via HTTP
        dl = client.get(f"{base}/designs/{did}/offline")
        assert dl.status_code == 200
        assert "jspsych" in dl.text.lower()
        assert "connect-src 'none'" in dl.text

        # 4. Pilot receipt verification
        pilot_rcpt = generate_synthetic_stroop_receipts(pid, sid, design, n_participants=1, seed=7)[0]
        pilot_resp = client.post(
            f"{base}/designs/{did}/pilot-receipt",
            json={"receipt": pilot_rcpt, "quick_pilot": False},
        )
        assert pilot_resp.status_code == 200, pilot_resp.text
        assert pilot_resp.json()["verified"] is True
        assert pilot_resp.json()["formal_trials"] == 32

        # 5. Synthetic dry-run (12 participants)
        dry = client.post(
            f"{base}/designs/{did}/synthetic-dryrun",
            json={"revision": proj["revision"], "n_participants": 12},
        )
        assert dry.status_code == 200
        proj = dry.json()
        ds = proj["studies"][0]["datasets"][0]
        assert ds["synthetic"] is True
        vid = ds["active_version_id"]

        # 6. Multi-metric trial_metrics transform
        tr = client.post(
            f"{base}/transform",
            json={
                "revision": proj["revision"],
                "dataset_id": ds["id"],
                "version_id": vid,
                "rules": {"trial_metrics": design["design_contract"]["recommended_cleaning"]},
            },
        )
        assert tr.status_code == 200
        proj = tr.json()
        ds = proj["studies"][0]["datasets"][0]
        wide_vid = ds["active_version_id"]

        # 7. Saved exclusions CSV reproduction
        excl = client.get(f"{base}/datasets/{ds['id']}/versions/{wide_vid}/exclusions.csv")
        assert excl.status_code == 200
        assert "首次排除原因" in excl.text

        # 8. Run recommended paired_ttest
        rec_plan = design["design_contract"]["recommended_analyses"][0]
        run_resp = client.post(
            f"{base}/runs",
            json={
                "revision": proj["revision"],
                "dataset_id": ds["id"],
                "version_id": wide_vid,
                "request_id": "stroop-paired-1",
                "plan": {
                    "method": rec_plan["method"],
                    "variables": rec_plan["variables"],
                    "groups": [],
                    "options": rec_plan["options"],
                },
            },
        )
        assert run_resp.status_code == 200
        proj = run_resp.json()
        run_id = proj["studies"][0]["runs"][0]["id"]

        # Poll until run succeeds
        import time

        deadline = time.monotonic() + 30
        while True:
            proj = client.get(f"/v1/projects/{pid}").json()
            run_obj = proj["studies"][0]["runs"][0]
            if run_obj["status"] == "success":
                break
            assert run_obj["status"] in ("queued", "running"), run_obj
            if time.monotonic() >= deadline:
                pytest.fail(f"Stroop 分析 30 秒内未完成，最后状态为 {run_obj['status']}")
            time.sleep(0.1)

        # 9. Add run to paper & generate living Methods + Results draft
        ref_resp = client.post(
            f"/v1/projects/{pid}/paper/refs",
            json={"revision": proj["revision"], "run_id": run_id, "action": "add", "role": "primary"},
        )
        assert ref_resp.status_code == 200
        proj = ref_resp.json()

        sections = draft_sections(proj)
        assert "Stroop" in sections["methods"]
        assert "前后测" not in sections["results"]
        assert " − ".join(rec_plan["variables"]) in sections["results"]
        assert all("合成演练" in sections[k] for k in ("methods", "results"))
        from src.desk.publication import export_parts, fingerprint, paper_status
        import copy
        marked = copy.deepcopy(proj)
        marked["paper"]["sections"] = {"methods": "手工改写文本"}
        marked["paper"]["review_fingerprint"] = fingerprint(marked)
        assert not paper_status(marked)["can_export"]
        assert paper_status(marked)["refs"][0]["provenance"]["synthetic"]
        assert marked["studies"][0]["runs"][0]["synthetic"]
        with pytest.raises(ValueError, match="合成演练"):
            export_parts(marked)
        assert "jsPsych 8" in sections["methods"]
        assert "数据预处理与排除" in sections["methods"]
        assert "[待研究者补充]" in sections["methods"]

        lineage = run_lineage(proj, proj["studies"][0]["runs"][0])
        assert any("trial_metrics" in step["rules"] for step in lineage["chain"])

        # 10. Backup & restore round-trip
        bak = client.get(f"/v1/projects/{pid}/backup")
        assert bak.status_code == 200
        restored = client.post(
            "/v1/restore", files={"file": ("backup.zip", bak.content, "application/zip")}
        )
        assert restored.status_code == 200
        assert restored.json()["studies"][0]["designs"][0]["engine"] == "jspsych_v8"

        assert "合成演练" in draft_sections(restored.json())["results"]

        # 11. Removing synthetic dataset is blocked while cited, succeeds after removing ref
        blocked = client.post(
            f"{base}/datasets/{ds['id']}/remove-synthetic",
            json={"revision": proj["revision"]},
        )
        assert blocked.status_code == 422

        unlinked = client.post(
            f"/v1/projects/{pid}/paper/refs",
            json={"revision": proj["revision"], "run_id": run_id, "action": "remove"},
        )
        assert unlinked.status_code == 200
        proj = unlinked.json()

        removed = client.post(
            f"{base}/datasets/{ds['id']}/remove-synthetic",
            json={"revision": proj["revision"]},
        )
        assert removed.status_code == 200
        assert removed.json()["studies"][0]["datasets"] == []
