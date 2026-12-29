"""Check actual desk tables and replay exported scripts in a separate R process."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import hadamard

from src.desk.engine import analyze, generate_code
from src.desk.publication import correlation_result_text
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run


def _plan(cols, method="pearson", **options):
    return {
        "variables": cols, "method": method, "groups": [],
        "options": {"confidence": .99, "missing_strategy": "pairwise", **options},
    }


def _pairs(result):
    t = next(t for t in result["tables"] if t["title"] == "逐对相关结果")
    return [dict(zip(t["columns"], row, strict=True)) for row in t["rows"]]


def test_sparse_pairs_do_not_break_replay_or_inflate_the_holm_family(tmp_path):
    h = hadamard(16).astype(float)
    r = .5598040659602415
    frame = pd.DataFrame({
        "x": h[:, 1], "y": r*h[:, 1] + np.sqrt(1-r*r)*h[:, 2], "z": h[:, 3],
        "sparse": [2., 1.] + [np.nan]*14, "constant": 7., "private": "ignore-me",
    })
    spec = _plan(["x", "y", "z", "sparse", "constant"])
    fit = analyze(frame, spec)
    pairs = _pairs(fit)
    assert len(pairs) == 10
    assert fit["n_range"] == [2, 16]
    assert pairs[0]["原始 p（未校正）"] == "0.0241"
    assert pairs[0]["Holm 校正 p"] == "0.0724"
    assert pairs[0]["显著性标记（Holm 校正）"] == ""
    assert pairs[2]["使用 N"] == 2 and pairs[2]["相关系数"] is None
    assert pairs[3]["使用 N"] == 16 and pairs[3]["Holm 校正 p"] == "—"
    assert any("7 对" in w for w in fit["warnings"])
    data = export_csv(frame, spec)
    assert b"ignore-me" not in data
    _run(tmp_path, generate_code(spec, "r"), data, """
        stopifnot(nrow(pair_table)==10L, sum(is.finite(pair_table$p))==3L)
        stopifnot(pair_table$N[3]==2, is.na(pair_table$r[3]), is.na(pair_table$p_used[4]))
        stopifnot(pair_table$p[1]<.05, pair_table$p_used[1]>.05, pair_table$mark[1]=="")
        near(pair_table$p_used[1],3*pair_table$p[1])
        near(pair_table$lower[1],tanh(atanh(.5598040659602415)-qnorm(.995)/sqrt(13)))
    """)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_decimal_midrank_after_imputation_is_row_order_independent(tmp_path, method):
    frame = pd.DataFrame({"x": [.1, .2, .3, 999.], "y": [3, 2, 1, 4]})
    spec = _plan(["x", "y"], method, item_ranges={"x": [-.9, .9]},
                 missing_strategy="mean_imputation")
    expected = -np.sqrt(.4)
    for order in ([0, 1, 2, 3], [2, 1, 3, 0], [1, 2, 0, 3]):
        fit = analyze(frame.iloc[order], spec)
        row = _pairs(fit)[0]
        assert row["使用 N"] == 4
        assert row["相关系数"] == pytest.approx(expected)
        assert "拦截" in fit["preprocessing"]["description_zh"]
    assert frame.loc[3, "x"] == 999
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         "near(answer$imputed[1],1); near(answer$excluded[1],1); near(pair_table$r,-sqrt(.4))")


@pytest.mark.parametrize("sign", [1., -1.])
def test_near_perfect_pair_keeps_distinct_interval_and_estimate(tmp_path, sign):
    x = np.arange(1, 13, dtype=float)
    frame = pd.DataFrame({"x": x, "y": sign*x + .001*np.sin(x)})
    spec = _plan(["x", "y"], confidence=.95)
    fit = analyze(frame, spec)
    row = _pairs(fit)[0]
    ref = stats.pearsonr(frame["x"], frame["y"])
    assert row["相关系数"] == pytest.approx(ref.statistic, abs=1.e-12)
    assert -1 < row["95% CI 下限"] < row["相关系数"] < row["95% CI 上限"] < 1
    ci = ref.confidence_interval(confidence_level=.95)
    assert row["95% CI 下限"] == pytest.approx(ci.low, abs=1.e-12)
    assert row["95% CI 上限"] == pytest.approx(ci.high, abs=1.e-12)
    text = correlation_result_text(fit, spec)
    assert "0.999999" in text and "CI [1, 1]" not in text and "CI [-1, -1]" not in text
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         f"near(pair_table$r,{ref.statistic}); near(pair_table$lower,{ci.low})")


def test_large_translation_cannot_change_r_or_p(tmp_path):
    x = np.arange(1, 13, dtype=float)
    y = np.array([1, 2, 4, 3, 5, 5, 7, 9, 10, 12, 11, 12], dtype=float)
    frame = pd.DataFrame({"x": x+1.e15, "y": y})
    spec = _plan(["x", "y"])
    row = _pairs(analyze(frame, spec))[0]
    assert row["相关系数"] == pytest.approx(.9780492982104337, abs=1.e-13)
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         "near(pair_table$r,.9780492982104337)")


def test_spearman_ranks_are_computed_within_each_pair(tmp_path):
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [3, 1, np.nan, 3, 2, np.nan],
                          "z": [4, 6, 2, 3, 1, 5]})
    spec = _plan(list(frame), "spearman")
    fit = analyze(frame, spec)
    row = _pairs(fit)[0]
    ref = stats.spearmanr([1, 2, 4, 5], [3, 1, 3, 2])
    assert row["使用 N"] == 4 and row["相关系数"] == pytest.approx(ref.statistic)
    assert any("置换检验" in w for w in fit["warnings"])
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         f"near(pair_table$r[1],{ref.statistic}); near(pair_table$p[1],{ref.pvalue})")


def test_listwise_zero_effective_rows_has_no_tests(tmp_path):
    spec = _plan(["x", "y", "z"], missing_strategy="listwise")
    frame = pd.DataFrame({"x": [1., 2, 3, 4, 5], "y": [3., 2, 1, 4, 8], "z": [np.nan]*5})
    fit = analyze(frame, spec)
    pairs = _pairs(fit)
    assert fit["n_range"] == [0, 0]
    assert len(pairs) == 3
    assert all(p["使用 N"] == 0 and p["相关系数"] is None for p in pairs)
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         "stopifnot(all(is.na(pair_table$r)), nrow(pair_table)==3L, all(pair_table$N==0))")


def test_legacy_runner_and_export_apply_same_mean_to_tied_ranks(tmp_path):
    from src.analysis.runner import run_analysis
    from src.output.code_exporter import generate_reproducible_code
    from src.parser.intent_resolver import AnalysisPlan

    frame = pd.DataFrame({"x": [.1, .2, .3, np.nan], "y": [3, 2, 1, 4]})
    plan = AnalysisPlan(
        "spearman_corr", dependent_vars=["x", "y"], missing_strategy="mean_imputation"
    )
    output = run_analysis(frame, plan)
    assert output["result"].corr_matrix.iat[0, 1] == pytest.approx(-.632)
    code = generate_reproducible_code(plan, output, file_name="data.csv")
    _run(tmp_path, code["r"], frame.to_csv(index=False).encode(), "near(answer$r,-sqrt(.4))")


def test_real_download_and_paper_zip_agree_with_a_stored_spearman_run(tmp_path):
    import io
    import time
    import zipfile
    from contextlib import contextmanager

    from src.desk.publication import export_file
    from tests.test_desk_integration import change, desk, project
    from tests.test_desk_paper_round2 import project as paper
    from tests.test_desk_paper_round2 import reviewed

    csv = b"x,y,ignored\n0.1,3,omit\n0.2,2,omit\n0.3,1,omit\n999,4,omit\n"
    plan = _plan(["x", "y"], "spearman", missing_strategy="mean_imputation",
                 item_ranges={"x": [-1, 1]})
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = project(client)
        upload = client.post(study+"/import", data={"revision": p["revision"]},
                             files={"file": ("test.csv", csv)})
        assert upload.is_success
        p = upload.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="matrix-export-1",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        limit = time.monotonic() + 20
        run = p["studies"][0]["runs"][0]
        while run["status"] in {"queued", "running"} and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        assert _pairs(run["result"])[0]["相关系数"] == pytest.approx(-np.sqrt(.4), abs=1.e-12)
        url = study + "/runs/" + run["id"]
        syntax, data = client.get(url+"/syntax/r"), client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
        assert b"omit" not in data.content and b"ignored" not in data.content
    selected = paper()
    selected["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    payload, _, _ = export_file(reviewed(selected), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        script = archive.read("code/analysis-1.R").decode("utf8")
    assert script == syntax.json()["code"]
    _run(tmp_path, script, data.content,
         "near(pair_table$r,-sqrt(.4)); near(answer$excluded[1],1); near(pair_table$level,.99)")
