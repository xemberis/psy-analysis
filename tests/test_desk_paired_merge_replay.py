"""Pair visits by explicit text keys, then replay the saved paired sample."""

import io
import json
import math
import os
import subprocess
from statistics import mean, stdev

import pandas as pd
import pytest

from src.desk.engine import analyze, generate_run_code
from src.desk.r_reference import export_csv
from src.desk.service import _new_run
from src.desk.tables import parse_upload
from tests.test_desk_integration import change, desk, project


PLAN = {"method": "paired_ttest", "variables": ["before", "after"],
        "options": {"missing_strategy": "mean_imputation"}}
PRE = ["001,True", "01,False", "1,True", "002,False", "003,True", "004,False", ",True"]
POST = ["003,False", "1,True", "01,True", "001,False", "999,False", ",True"]
WIDE = b"before,after\nTrue,False\nFalse,True\nTrue,True\nTrue,False\nTrue,\nFalse,\n"


def _upload(client, p, route, field, rows, dataset_id=None):
    response = client.post(
        route + "/import",
        data={"revision": str(p["revision"]), "options": json.dumps({"text_columns": ["pid"]}),
              **({"dataset_id": dataset_id} if dataset_id else {})},
        files={"file": (field + ".csv", (f"pid,{field}\n" + "\n".join(rows)).encode())},
    )
    assert response.is_success, response.text
    return response.json()


def _t(differences):
    return mean(differences) * math.sqrt(len(differences)) / stdev(differences)


def test_saved_merge_preserves_longitudinal_pairs_across_order_and_source_versions(desk):
    store = desk.app.state.service.store
    p, _, route = project(desk)
    p = _upload(desk, p, route, "before", PRE)
    p = _upload(desk, p, route, "after", POST)
    left, right = p["studies"][0]["datasets"]
    fields = dict(left_dataset_id=left["id"], right_dataset_id=right["id"],
                  left_key="pid", right_key="pid", how="outer")
    p = change(desk, route + "/datasets/merge", p, **fields)
    study = p["studies"][0]
    dataset = study["datasets"][-1]
    version = dataset["versions"][0]
    frame = store.frame(p["id"], version["asset"])
    complete = frame.dropna(subset=["before", "after"])
    assert len(frame) == 9 and len(complete) == 4
    assert complete.set_index("pid")[["before", "after"]].apply(tuple, axis=1).to_dict() == {
        "001": (True, False), "01": (False, True), "1": (True, True), "003": (True, False),
    }
    assert frame["pid"].isna().sum() == 2
    expected = _t([1, -1, 0, 1])
    within = {"method": "repeated_anova", "variables": PLAN["variables"], "options": {"n_bootstrap": 0}}
    result = analyze(frame, within)
    assert result["n"] == 4 and result["statistics"]["f_stat"] == pytest.approx(expected**2)

    # Store the actual result so data can be downloaded through the workdesk's replay route.
    run = _new_run(study, dataset, version, PLAN, "paired-replay-fixture")
    run.update(status="success", result=analyze(frame, PLAN))
    p = store.save(p)
    p = _upload(desk, p, route, "after", POST[::-1], dataset_id=right["id"])
    p = change(desk, route + "/datasets/merge", p, **fields)
    reversed_version = p["studies"][0]["datasets"][-1]["versions"][0]
    reordered = store.frame(p["id"], reversed_version["asset"])
    assert analyze(reordered, PLAN)["statistics"] == run["result"]["statistics"]

    p = _upload(desk, p, route, "after", POST + ["001,True"], dataset_id=right["id"])
    blocked = desk.post(route + "/datasets/merge-preview", json={**fields, "revision": p["revision"]})
    assert blocked.status_code == 422 and "重复编号" in blocked.text
    assert len(p["studies"][0]["datasets"]) == 4

    url = route + "/runs/" + run["id"]
    code = desk.get(url + "/syntax/r")
    data = desk.post(url + "/r-input")
    assert code.is_success and data.is_success
    assert data.content == export_csv(frame, PLAN) and b"pid" not in data.content
    assert run["result"]["n"] == 4 and run["result"]["preprocessing"]["rows_removed"] == 5


def _inputs():
    raw, _ = parse_upload(WIDE, "wide.csv")
    numeric, _ = parse_upload(WIDE.replace(b"True", b"1").replace(b"False", b"0"), "wide.csv")
    return raw.astype({"before": "boolean", "after": "boolean"}), raw, numeric


@pytest.mark.parametrize("policy", ["listwise", "mean_imputation"])
def test_nullable_pair_report_and_download_preserve_existing_sample_policy(policy):
    frame, _, _ = _inputs()
    plan = dict(PLAN, options={"missing_strategy": policy})
    result = analyze(frame, plan)
    assert result["n"] == result["preprocessing"]["n_after"] == 4
    assert result["preprocessing"]["rows_removed"] == 2
    assert result["statistics"]["t_statistic"] == pytest.approx(_t([1, -1, 0, 1]), abs=.00051)
    payload = export_csv(frame, plan)
    assert b'"True","False"' in payload
    assert b'"True",""' in payload


def test_object_inferred_from_real_csv_and_numeric_binary_keep_existing_numeric_sample():
    _, raw, numeric = _inputs()
    assert raw.after.dtype.kind == "O" and all(type(x) is bool for x in raw.after.dropna())
    for frame in (raw, numeric):
        result = analyze(frame, PLAN)
        assert result["n"] == 6
        cells = pd.read_csv(io.BytesIO(export_csv(frame, PLAN)), keep_default_na=False, dtype=str)
        assert cells["after"].tolist() == ["0.0", "1.0", "1.0", "0.0", "", ""]
        assert result["statistics"]["t_statistic"] == pytest.approx(_t([1, -1, 0, 1, .5, -.5]), abs=.00051)


def test_base_r_replays_established_paired_samples_in_one_process(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT")
    if not rscript:
        pytest.skip("set PSY_RSCRIPT for independent paired analysis")
    logical, raw, numeric = _inputs()
    complete = dict(PLAN, options={"missing_strategy": "listwise"})
    cases = [(logical, complete, [1, -1, 0, 1]), (logical, PLAN, [1, -1, 0, 1]),
             (raw, PLAN, [1, -1, 0, 1, .5, -.5]), (numeric, PLAN, [1, -1, 0, 1, .5, -.5])]
    driver = ['read_fit <- function(folder) {',
              '  here <- getwd(); on.exit(setwd(here)); setwd(folder); e <- new.env()',
              '  invisible(capture.output(sys.source("analysis.R", envir=e))); e$contrast', '}']
    for i, (frame, plan, differences) in enumerate(cases, start=1):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "data.csv").write_bytes(export_csv(frame, plan))
        (folder / "analysis.R").write_text(generate_run_code({"plan": plan}, "r"), encoding="utf-8")
        driver += [f'a <- read_fit("{i}")',
                   f'stopifnot(a$n_used == {len(differences)}, abs(a$t-({_t(differences)})) < 1e-10)',
                   f'cat(sprintf("case {i} N=%d t=%.12g mean difference=%.12g\\n",a$n_used,a$t,a$difference))']
    (tmp_path / "verify.R").write_text("\n".join(driver), encoding="utf-8")
    completed = subprocess.run([rscript, "--vanilla", "verify.R"], cwd=tmp_path,
                               capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    print(completed.stdout, end="")
