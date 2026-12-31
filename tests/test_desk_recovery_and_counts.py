"""Regression checks for offline collection, experiment summaries and analysis handoff."""

import io
import json
import time
import zipfile
from copy import deepcopy

import pandas as pd
import pytest
from docx import Document

from src.desk.experiment.methods_draft import build_experiment_method_text
from src.desk.offline import clean_design, receipt_frame
from src.desk.tables import parse_upload, transform
from tests.test_desk_identity_lineage import (
    TASK,
    exported_page,
    finish,
    record,
    start,
)
from tests.test_desk_identity_lineage import (
    desk as desk,  # noqa: PLC0414 -- pytest fixture
)
from tests.test_desk_identity_lineage import (
    offline_browser as offline_browser,  # noqa: PLC0414 -- pytest fixture
)


def _batch(p, n=6):
    sid = p["active_study_id"]
    ed = p["studies"][0]["designs"][1]
    return [record(p["id"], sid, ed, f"S{i:02}", i) for i in range(n)]


def _partial(r):
    return dict(
        r, trials=deepcopy(r["trials"][:1]), status="interrupted", duration_ms=680
    )


def _reject(desk, rows, word):
    c, store, p, base, _ = desk
    before = store.get(p["id"])
    for suffix in ["/preview", ""]:
        r = c.post(
            base + "/receipts" + suffix,
            json={"receipts": rows, "revision": p["revision"]},
        )
        assert r.status_code == 422 and word in r.text, (
            suffix,
            r.status_code,
            r.text[:240],
        )
        assert store.get(p["id"]) == before


def test_counts_are_per_receipt_subject_and_included_sample(desk, tmp_path):
    c, store, p, _, edit = desk
    ed = p["studies"][0]["designs"][1]
    rows = _batch(p)
    rows.insert(0, dict(_partial(rows[0]), receipt_id="interrupt_01"))
    spec = ed["design_contract"]["recommended_cleaning"]
    rules = {"trial_metrics": spec}
    edit("/receipts", receipts=rows)
    raw = p["studies"][0]["datasets"][0]
    df = store.frame(p["id"], raw["versions"][0]["asset"])
    for raw_frame in [df, df.iloc[::-1]]:
        wide, summary = transform(raw_frame, rules)
        counts = summary["trial_metrics_summary"]
        assert counts["completed_participants"] == 6
        assert counts["collected_receipts"] == 7 and counts["interrupted_receipts"] == 1
        assert (
            counts["collected_participants"]
            == counts["included_participants"]
            == len(wide)
            == 6
        )
        assert counts["interrupted_participants"] == 0
    edit(
        "/transform",
        dataset_id=raw["id"],
        version_id=raw["active_version_id"],
        rules=rules,
    )
    v = p["studies"][0]["datasets"][0]["versions"][-1]
    actual = v["summary"]["trial_metrics_summary"]
    prose = build_experiment_method_text(
        ed, [{"rules": rules, "trial_metrics_summary": actual}], {}
    )
    for word in [
        "共回收 7 份",
        "6 个独立编号",
        "至少完成一次 6 人",
        "中断 1 份",
        "最终纳入 6 人",
    ]:
        assert word in prose
    (tmp_path / "counts.txt").write_text(prose, encoding="utf8")
    edit(
        "/runs",
        dataset_id=raw["id"],
        version_id=v["id"],
        plan={
            "method": "descriptive",
            "variables": ["按键_平均RT"],
            "groups": [],
            "options": {},
        },
        request_id="counts-" + v["id"],
    )
    project = f"/v1/projects/{p['id']}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        p.update(c.get(project).json())
        run = p["studies"][0]["runs"][-1]
        if run["status"] not in {"queued", "running"}:
            break
        time.sleep(0.1)
    assert run["status"] == "success" and run["result"]["n"] == 6

    def paper(route, **kwargs):
        reply = c.post(
            project + "/paper/" + route, json={"revision": p["revision"], **kwargs}
        )
        assert reply.status_code == 200, reply.text[:250]
        p.update(reply.json())

    paper("refs", run_id=run["id"], action="add")
    sections = c.get(project + "/paper/suggestions").json()["sections"]
    paper(
        "save",
        title="合成样例 · 7 份作答与 6 个独立编号",
        sections={k: sections[k] for k in ("methods", "results")},
    )
    paper("ack")
    reply = c.post(project + "/exports/zip", json={"revision": p["revision"]})
    assert reply.status_code == 200, reply.text[:150]
    with zipfile.ZipFile(io.BytesIO(reply.content)) as z:
        docx = z.read("manuscript.docx")
        text = "".join(p.text for p in Document(io.BytesIO(docx)).paragraphs)
        for source in [sections["methods"], text, z.read("manuscript.md").decode()]:
            assert (
                "共回收 7 份作答，6 个独立编号，至少完成一次 6 人，中断 1 份" in source
            )
            assert "最终纳入 6 人" in source
        assert (
            json.loads(z.read("processing-records.json"))[0]["chain"][-1][
                "trial_metrics_summary"
            ]
            == actual
        )
    (tmp_path / "counts.docx").write_bytes(docx)
    (tmp_path / "counts.zip").write_bytes(reply.content)


def test_multiple_complete_require_explicit_choice(desk):
    _, _, p, _, _ = desk
    rows = _batch(p)
    rows.append(dict(rows[0], receipt_id="second_01"))
    df, _, _ = receipt_frame(p, p["active_study_id"], rows)
    spec = p["studies"][0]["designs"][1]["design_contract"]["recommended_cleaning"]
    with pytest.raises(ValueError, match="多份"):
        transform(df, {"trial_metrics": spec})
    for policy, n, t in [("exclude", 5, 10), ("pool", 6, 14)]:
        out, summary = transform(
            df, {"trial_metrics": dict(spec, repeat_policy=policy)}
        )
        counts = summary["trial_metrics_summary"]
        assert len(out) == n and counts["formal_trials_total"] == t
        assert (
            counts["repeated_participants"] == 1
            and counts["applied"]["repeat_policy"] == policy
        )


def test_revision_order_and_conflicts(desk):
    c, _store, p, base, edit = desk
    full = _batch(p)[0]
    early = _partial(full)
    newer = dict(full, record_revision=2)
    altered = deepcopy(newer)
    altered["trials"][0]["rt_ms"] += 90
    for pair in [[early, full], [early, altered]]:
        for order in [pair, pair[::-1]]:
            _reject(desk, order, "冲突")
    for order in [[early, newer], [newer, early]]:
        preview = c.post(base + "/receipts/preview", json={"receipts": order}).json()
        assert (
            preview["rows"] == 2 and preview["accepted"] == preview["duplicates"] == 1
        )
    edit("/receipts", receipts=[early])
    _reject(desk, [altered], "冲突")
    _reject(desk, [full], "冲突")
    edit("/receipts", receipts=[newer])
    assert len(p["studies"][0]["datasets"][0]["versions"]) == 2
    _reject(desk, [dict(early, record_revision=3)], "冲突")
    _reject(desk, [altered], "冲突")
    preview = c.post(
        base + "/receipts/preview", json={"receipts": [early, newer]}
    ).json()
    assert preview["duplicates"] == 2 and preview["accepted"] == 0


@pytest.mark.parametrize("how,n", [("left", 4), ("outer", 6), ("inner", 1)])
def test_unkeyed_rows_not_paired_or_silently_lost(desk, how, n, tmp_path):
    c, store, p, base, edit = desk
    svc = c.app.state.service
    for name, ids in [("L", ["A", "B", None, " "]), ("R", ["A", "C", None])]:
        df = pd.DataFrame({"id": ids, name: list(range(len(ids)))})
        p.update(
            svc.add_data(
                p["id"],
                p["revision"],
                p["active_study_id"],
                name,
                df,
                {"source_type": "csv"},
            )
        )
    lft, rgt = p["studies"][0]["datasets"]
    body = {
        "left_dataset_id": lft["id"],
        "right_dataset_id": rgt["id"],
        "left_key": "id",
        "right_key": "id",
        "how": how,
    }
    res = c.post(
        base + "/datasets/merge-preview", json={**body, "revision": p["revision"]}
    )
    assert res.status_code == 200, res.text[:300]
    stats = res.json()["stats"]
    assert stats["output_rows"] == n
    assert (stats["left_rows"], stats["right_rows"], stats["matched_n"]) == (4, 3, 1)
    assert stats["left_missing_rows"] == [3, 4] and stats["right_missing_rows"] == [3]
    edit("/datasets/merge", **body)
    merged = p["studies"][0]["datasets"][-1]["versions"][-1]
    df = store.frame(p["id"], merged["asset"])
    assert len(df) == n and len(df.dropna(subset=["L", "R"])) == 1
    assert df.id.isna().sum() == {"inner": 0, "outer": 3, "left": 2}[how]
    assert merged["meta"]["merge_counts"]["matched_n"] == 1
    (tmp_path / "stats.json").write_text(json.dumps(stats), encoding="utf8")


@pytest.mark.parametrize("ext,sep", [("csv", ","), ("tsv", "\t")])
def test_external_preserves_conditions_and_distinguishes_invalid_time(ext, sep):
    payload = "subject,condition,rt,response\n001,01,450 ms,x\n001,1,,\n001,001,380,y\n001,00,-9,y\n001,02,inf,x\n".replace(
        ",", sep
    ).encode()
    frame, meta = parse_upload(payload, "trials." + ext, {"jspsych_standard": True})
    assert frame["condition"].tolist() == ["01", "1", "001", "00", "02"]
    assert frame["participant_id"].unique().tolist() == ["001"]
    assert meta["rt_quality"] == {"missing": 1, "invalid": 3, "invalid_rows": [1, 4, 5]}
    assert frame["rt_ms"].isna().sum() == 4 and frame["rt_ms"].iat[2] == 380
    assert pd.isna(frame["response"].iat[1]) and "450 ms" in frame["rt_ms_raw"].tolist()
    assert meta["warnings"] and "1、4、5" in " ".join(meta["warnings"])


def test_bundle_checks_all_three_layers_and_restored_project(desk):
    c, store, p, _, _ = desk
    sd, _ed, bd = p["studies"][0]["designs"]
    er = _batch(p)[0]
    shared = {k: er[k] for k in ["project_id", "study_id", "participant_id"]}
    sr = dict(
        shared,
        schema="psy-local-v1",
        design_id=sd["id"],
        design_version=sd["version"],
        receipt_id="survey_010",
        status="completed",
        duration_ms=700,
        answers={"Q1": 1},
    )
    pair = dict(
        shared,
        schema="psy-local-bundle-v1",
        bundle_id=bd["id"],
        survey_receipt=sr,
        experiment_receipt=er,
    )
    for layer, key in [
        (None, k)
        for k in [
            "project_id",
            "study_id",
            "participant_id",
            "bundle_id",
            "bundle_version",
        ]
    ] + [
        (s, k)
        for s in ["survey_receipt", "experiment_receipt"]
        for k in [
            "design_id",
            "design_version",
            "study_id",
            "project_id",
            "participant_id",
        ]
    ]:
        bad = deepcopy(pair)
        (bad[layer] if layer else bad)[key] = "mismatch"
        _reject(desk, [pair, bad], "连测")
    _reject(
        desk,
        [dict(pair, experiment_receipt=dict(er, receipt_id=sr["receipt_id"]))],
        "连测",
    )
    restored = store.restore(store.backup(p["id"]))
    assert restored["id"] != p["id"] and p["id"] in restored["collection_source_ids"]
    path = (
        f"/v1/projects/{restored['id']}/studies/{restored['active_study_id']}/receipts"
    )
    data = {"revision": restored["revision"], "receipts": [pair]}
    assert c.post(path + "/preview", json=data).json()["accepted"] == 1
    c.post(path, json=data).raise_for_status()
    saved = store.get(restored["id"])["studies"][0]["datasets"]
    assert [d["versions"][-1]["rows"] for d in saved] == [1, 2]
    assert not store.get(p["id"])["studies"][0]["datasets"]


def test_browser_interrupted_then_resumed_receipts(desk, offline_browser, tmp_path):
    c, store, p, base, edit = desk
    ed = p["studies"][0]["designs"][1]
    uri = exported_page(c, base, ed, tmp_path) + "?pid=S01"
    page = offline_browser.new_page(offline=True, accept_downloads=True)
    page.set_default_timeout(8000)
    page.goto(uri)
    start(page)
    with page.expect_download() as dl:
        page.locator("#psy-abort-btn").click()
    first = json.loads(dl.value.path().read_text(encoding="utf-8-sig"))
    assert first["status"] == "interrupted" and len(first["trials"]) == 1
    edit("/receipts", receipts=[first])
    page.goto(uri)
    page.locator("#psy-consent-check").check()
    page.locator("#psy-resume-btn").click()
    page.get_by_text("三角", exact=True).wait_for()
    resumed = finish(page, None)
    page.close()
    assert (
        resumed["receipt_id"] == first["receipt_id"] and resumed["record_revision"] == 2
    )
    assert resumed["trials"][:1] == first["trials"]
    edit("/receipts", receipts=[resumed])
    versions = p["studies"][0]["datasets"][0]["versions"]
    assert [v["rows"] for v in versions] == [1, 2]
    frame = store.frame(p["id"], versions[-1]["asset"])
    assert frame["collection_status"].tolist() == ["completed", "completed"]
    assert frame.iloc[0]["rt_ms"] == first["trials"][0]["rt_ms"]
    (tmp_path / "resume.json").write_text(
        json.dumps([first, resumed]), encoding="utf-8"
    )


@pytest.mark.parametrize("abort", [True, False])
def test_bundle_screen_and_download(desk, offline_browser, tmp_path, abort):
    c, store, p, base, edit = desk
    sd, _ed, bd = p["studies"][0]["designs"]
    text = "请根据最近七天的感受作答。\n1 表示从不，5 表示总是。" + "A" * 95
    sd.update(instructions=text, title="最近七天感受量表")
    p.update(store.save(p))
    page = offline_browser.new_page(offline=True, accept_downloads=True)
    page.set_default_timeout(5000)
    page.goto(exported_page(c, base, sd, tmp_path))
    assert text in page.locator("#instructions").text_content()
    page.goto(exported_page(c, base, bd, tmp_path))
    for w in [375, 768, 1440]:
        page.set_viewport_size({"width": w, "height": 920})
        if not abort:
            assert (
                sd["title"] in page.locator("body").inner_text()
                and text in page.locator("body").text_content()
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.screenshot(path=tmp_path / f"survey-{w}.png", full_page=True)
    page.locator("#psy-bundle-pid").fill("01")
    page.locator('input[value="1"]').check()
    page.locator("#psy-bundle-next").click()
    start(page)
    if abort:
        with page.expect_download() as dl:
            page.locator("#psy-abort-btn").click()
        saved = json.loads(dl.value.path().read_text(encoding="utf-8-sig"))
    else:
        saved = finish(page, None)
    screen = page.locator("body").inner_text()
    assert ("连测全部完成" in screen) == (not abort)
    assert ("实验已中断" in screen) == abort and "问卷已完成" in screen
    assert saved["experiment_receipt"]["status"] == (
        "interrupted" if abort else "completed"
    )
    assert saved["survey_receipt"]["status"] == "completed"
    preview = c.post(base + "/receipts/preview", json={"receipts": [saved]}).json()
    assert preview["interrupted"] == int(abort)
    edit("/receipts", receipts=[saved])
    assert [d["versions"][-1]["rows"] for d in p["studies"][0]["datasets"]] == [
        1,
        1 if abort else 2,
    ]
    page.screenshot(path=tmp_path / "result.png")
    (tmp_path / "status.json").write_text(
        json.dumps([screen, preview, saved], ensure_ascii=False), encoding="utf8"
    )
    page.close()


def test_only_usable_custom_recommendations(desk, tmp_path):
    c, store, p, base, edit = desk
    ed = p["studies"][0]["designs"][1]
    rows = _batch(p, 12)
    edit("/receipts", receipts=rows)
    raw = p["studies"][0]["datasets"][0]
    edit(
        "/transform",
        dataset_id=raw["id"],
        version_id=raw["active_version_id"],
        rules={"trial_metrics": ed["design_contract"]["recommended_cleaning"]},
    )
    v = p["studies"][0]["datasets"][0]["versions"][-1]
    recs = v["summary"]["design_contract"]["recommended_analyses"]
    assert recs and all("抑制_平均RT" not in rec["variables"] for rec in recs)
    assert any("抑制_正确率" in rec["variables"] for rec in recs)
    assert not any(rec["method"] == "paired_ttest" for rec in recs)
    from src.desk.engine import analyze

    frame = store.frame(p["id"], v["asset"])
    url = base + f"/datasets/{raw['id']}/versions/{v['id']}?limit=1"
    shown = c.get(url).json()["recommended_analyses"]
    assert shown and shown == recs
    for rec in shown:
        result = analyze(
            frame, {k: rec[k] for k in ["method", "variables", "groups", "options"]}
        )
        assert result["n"] == 12
    (tmp_path / "recommendations.json").write_text(
        json.dumps(shown, ensure_ascii=False), encoding="utf8"
    )


def test_legacy_receipt_rebuilt_from_original_trials(desk):
    c, store, p, base, edit = desk
    task = deepcopy(TASK)
    task["stages"][0]["repetitions"] = 3
    edit("/designs", design=task)
    ed = p["studies"][0]["designs"][-1]
    from src.desk.experiment.custom_blocks import generate_custom_blocks_schedule

    r = record(p["id"], p["active_study_id"], ed, "S01")
    r["trials"] = [
        {
            **{k: t[k] for k in ("trial_index", "trial_id", "stimulus_id")},
            "response": t["correct_response"],
            "rt_ms": 340 if t["correct_response"] else None,
        }
        for t in generate_custom_blocks_schedule(ed, r["seed"])
    ]
    early = dict(r, status="interrupted", trials=r["trials"][:4])
    edit("/receipts", receipts=[early])
    entry = p["collection_versions"][r["receipt_id"]]
    entry.pop("evidence")
    p.update(store.save(p))
    later = dict(r, record_revision=2)
    _reject(desk, [dict(_partial(later), record_revision=2)], "冲突")
    altered = deepcopy(later)
    altered["trials"][2]["rt_ms"] = 378
    _reject(desk, [altered], "冲突")
    assert (
        c.post(base + "/receipts/preview", json={"receipts": [early]}).json()[
            "duplicates"
        ]
        == 1
    )
    edit("/receipts", receipts=[later])
    versions = p["studies"][0]["datasets"][0]["versions"]
    assert [v["rows"] for v in versions] == [4, 6]
    assert store.frame(p["id"], versions[-1]["asset"]).iloc[2].rt_ms == 340
    assert "_observations" not in p["collection_versions"][r["receipt_id"]]


def test_standard_import_preview_and_saved_table(desk, tmp_path):
    c, store, p, base, _ = desk
    payload = (
        b"subject,condition,rt,response\n001,01,450 ms,x\n001,1,,\n001,001,380,y\n"
    )
    data = {
        "revision": p["revision"],
        "options": json.dumps({"jspsych_standard": True}),
    }
    files = {"file": ("study.csv", payload, "text/csv")}
    preview = c.post(base + "/import-preview", data=data, files=files).json()
    assert preview["meta"]["rt_quality"] == {
        "missing": 1,
        "invalid": 1,
        "invalid_rows": [1],
    }
    r = c.post(base + "/import", data=data, files=files)
    assert r.status_code == 200, r.text[:250]
    ver = r.json()["studies"][0]["datasets"][0]["versions"][-1]
    df = store.frame(p["id"], ver["asset"])
    assert (
        df["condition"].tolist() == ["01", "1", "001"]
        and df["participant_id"].tolist() == ["001"] * 3
    )
    assert df["rt_ms_raw"][0] == "450 ms" and pd.isna(df["response"][1])
    assert ver["meta"]["rt_quality"] == {"missing": 1, "invalid": 1}
    (tmp_path / "import.json").write_text(
        json.dumps(preview, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def test_recommendations_check_pairs_in_the_actual_version(desk, tmp_path):
    from src.desk.engine import analyze
    from src.desk.experiment.recommendations import usable_analyses

    c, store, p, base, edit = desk
    task = deepcopy(TASK)
    task["stages"][0]["trials"][1].update(condition="另键", correct_key="f")
    edit("/designs", design=task)
    ed = p["studies"][0]["designs"][-1]
    rows = [record(p["id"], p["active_study_id"], ed, f"P{i:02}", i) for i in range(12)]
    for i, r in enumerate(rows):
        r["trials"][1].update(response="f", rt_ms=460 + i * 20)
    edit("/receipts", receipts=rows)
    raw = p["studies"][0]["datasets"][0]
    edit(
        "/transform",
        dataset_id=raw["id"],
        version_id=raw["active_version_id"],
        rules={"trial_metrics": ed["design_contract"]["recommended_cleaning"]},
    )
    v = p["studies"][0]["datasets"][0]["versions"][-1]
    frame = store.frame(p["id"], v["asset"])
    url = base + f"/datasets/{raw['id']}/versions/{v['id']}?limit=1"
    recs = c.get(url).json()["recommended_analyses"]
    paired = next(x for x in recs if x["method"] == "paired_ttest")
    result = analyze(
        frame, {k: paired[k] for k in ["method", "variables", "groups", "options"]}
    )
    assert result["n"] == 12
    (tmp_path / "paired.json").write_text(
        json.dumps({"n": result["n"], "rec": paired}, ensure_ascii=False),
        encoding="utf8",
    )
    left, right = paired["variables"]
    frame.loc[:5, left] = None
    frame.loc[5:, right] = None
    for keep in [0, 1]:
        if keep:
            frame.loc[4, left] = 500
        usable = usable_analyses(frame, v["summary"]["design_contract"], ed)
        assert not any(x["method"] == "paired_ttest" for x in usable)
        assert all(
            analyze(
                frame, {k: x[k] for k in ["method", "variables", "groups", "options"]}
            )["n"]
            == 12
            for x in usable
        )


def test_old_contract_without_withholding_guard_still_uses_actual_columns():
    from src.desk.experiment.recommendations import usable_analyses

    ed = clean_design(TASK)
    frame = pd.DataFrame(
        {
            "按键_平均RT": [345, 500, 550],
            "抑制_平均RT": [321, 435, 520],
            "抑制_正确率": [0.5, 0.75, 0.8],
        }
    )
    cols = ["按键_平均RT", "抑制_平均RT"]
    old = {
        "recommended_analyses": [
            {"method": "paired_ttest", "id": "custom_rt_paired", "variables": cols},
            {
                "method": "descriptive",
                "id": "custom_desc",
                "variables": cols + ["抑制_正确率"],
            },
        ]
    }
    recs = usable_analyses(frame, old, ed)
    assert len(recs) == 1 and recs[0]["variables"] == ["抑制_正确率"]
