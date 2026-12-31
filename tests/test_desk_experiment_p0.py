"""Regression cases from the first experimental workbench audit. No live projects."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.engine import analyze
from src.desk.experiment import (
    clean_jspsych_design,
    generate_experiment_schedule,
    generate_synthetic_experiment_receipts,
    verify_v2_receipts,
)
from src.desk.tables import transform


@pytest.mark.parametrize("delta", [0, 3, 0.1])
def test_unestimable_within_contrasts_do_not_claim_significance(delta):
    data = [[x, y, x + delta, y + delta] for x, y in [(1, 2), (2, 4), (3, 7), (4, 9)]]
    cols = ["xa", "xb", "ya", "yb"]
    res = analyze(pd.DataFrame(data, columns=cols), {
        "method": "two_way_rm_anova", "variables": cols, "groups": [],
        "options": {"missing_strategy": "listwise", "factor_a_levels": ["x", "y"],
                    "factor_b_levels": ["a", "b"]},
    })
    stats = res["statistics"]
    for key in ("f_a", "p_a", "f_ab", "p_ab"):
        assert stats[key] is None
    assert stats["f_b"] == pytest.approx(10.8)
    assert "不可检验" in res["summary"] and "inf" not in res["summary"]
    assert not any("简单效应" in t["title"] for t in res["tables"])
    for i in (0, 2):
        assert res["tables"][0]["rows"][i][5:7] == [None, None]


@pytest.mark.parametrize("paradigm,condition", [("go_nogo", "No-Go"), ("n_back", "非目标")])
def test_withholding_has_no_latency_even_for_old_files(paradigm, condition):
    d = clean_jspsych_design(dict(kind="experiment", engine="jspsych_v8", title="抑制",
        paradigm=paradigm, practice_trials=0, formal_trials=20, blocks=1, nontarget_key=None))
    p = {"id": "p1", "studies": [{"id": "s1", "designs": [d]}]}
    r = generate_synthetic_experiment_receipts("p1", "s1", d, n_participants=1)[0]
    for t, row in zip(generate_experiment_schedule(d, r["seed"]), r["trials"], strict=True):
        row.update(response=t["correct_response"], rt_ms=2000 if t["correct_response"] is None else 420)
    frame, _, _ = verify_v2_receipts(p, "s1", [r], allow_synthetic=True)
    withheld = frame.response.isna()
    assert withheld.any() and frame.loc[withheld, "rt_ms"].isna().all()
    assert frame.loc[withheld, "correct"].all()
    rules = {"trial_metrics": d["design_contract"]["recommended_cleaning"]}
    for legacy in (False, True):
        if legacy:
            frame.loc[withheld, "rt_ms"] = 2000
        wide, _ = transform(frame, rules)
        row = wide.iloc[0]
        assert pd.isna(row[condition + "_平均RT"])
        assert row[condition + "_有效RT试次数"] == 0
        assert row[condition + "_正确率"] == 1
        assert row["总有效试次数"] == 20
        assert row["正确拒绝数"] == int(withheld.sum())
        assert row["击中数"] == int((~withheld).sum())
        assert row["Go_平均RT" if paradigm == "go_nogo" else "目标_平均RT"] == 420


@pytest.mark.parametrize("synthetic", [False, True])
def test_saved_outer_join_preserves_identity_and_source_versions(tmp_path, synthetic):
    origin = "http://127.0.0.1:8766"
    app = create_app(tmp_path / "desk", origin=origin, ticket="audit")
    with TestClient(app, base_url=origin) as client:
        client.headers.update({"Origin": origin, "X-Psy-Client": "desktop"})
        client.post("/v1/session", headers={"X-Psy-Ticket": "audit"}, json={}).raise_for_status()
        p = client.post("/v1/projects", json={"name": "编号核对"}).json()
        pid, sid = p["id"], p["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"
        svc = app.state.service
        for name, ids in [("a", ["P01", "P02"]), ("b", ["P02", "P03"])]:
            frame = pd.DataFrame({"participant_id": ids, name: [1, 2]})
            p = svc.add_data(pid, p["revision"], sid, name, frame, {"synthetic": synthetic and name == "b"})
        left, right = p["studies"][0]["datasets"]
        body = dict(revision=p["revision"], left_dataset_id=left["id"], right_dataset_id=right["id"],
                    left_key="participant_id", right_key="participant_id", how="outer", name="联合表")
        preview = client.post(base + "/datasets/merge-preview", json=body).json()
        assert preview["stats"]["synthetic"] is synthetic
        assert [row[0] for row in preview["preview"]["rows"]] == ["P01", "P02", "P03"]
        p = client.post(base + "/datasets/merge", json=body).json()
        ds = p["studies"][0]["datasets"][-1]
        v = ds["versions"][0]
        saved = svc.store.frame(pid, v["asset"])
        assert saved.participant_id.tolist() == ["P01", "P02", "P03"]
        assert saved.loc[2, "b"] == 2 and pd.isna(saved.loc[2, "a"])
        assert bool(ds.get("synthetic")) == bool(v["summary"].get("synthetic")) == synthetic
        assert [parent["version_id"] for parent in v["meta"]["parents"]] == [
            left["active_version_id"], right["active_version_id"]]
        assert client.post(base + "/datasets/" + ds["id"] + "/remove-synthetic",
                           json={"revision": p["revision"]}).status_code == 422

        tr = client.post(base + "/transform", json={
            "revision": p["revision"], "dataset_id": ds["id"], "version_id": v["id"],
            "rules": {"rename": {"a": "left_result"}},
        })
        tr.raise_for_status()
        revised = tr.json()["studies"][0]["datasets"][-1]
        assert bool(revised["versions"][-1]["summary"].get("synthetic")) is synthetic
        backup = client.get(f"/v1/projects/{pid}/backup")
        restore = client.post("/v1/restore", files={"file": ("test.zip", backup.content, "application/zip")})
        restore.raise_for_status()
        restored = restore.json()["studies"][0]["datasets"][-1]
        assert restored["versions"][0]["meta"]["parents"] == v["meta"]["parents"]
        assert bool(restored["versions"][-1]["summary"].get("synthetic")) is synthetic
