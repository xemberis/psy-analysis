"""Independent group ranks through the real desk, CSV and manuscript export."""

import io
import time
import zipfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.analysis.nonparametric import kruskal_wallis, mann_whitney
from src.desk.engine import analyze, catalog, generate_run_code
from src.desk.migration import upgrade_plan
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _spec(method="mann_whitney", **settings):
    return {"method": method, "variables": ["y"], "groups": ["g"], "options": settings}


def _table(fit, name):
    return next(t for t in fit["tables"] if t["title"] == name)


def _code(plan, result):
    return generate_run_code({"plan": plan, "result": result}, "r")


def _three():
    return pd.DataFrame({
        "y": np.arange(1., 19.), "g": np.repeat([10., 2., 3.], 6), "unrelated": "omit_me",
    })


def test_tied_sample_changes_conclusion_under_asymptotic_test(tmp_path):
    data = pd.DataFrame({
        "y": [1.]*3+[2.]*4+[99., np.nan], "g": ["Z"]*3+["A"]*4+["　", "A"],
    })
    plan = _spec()
    result = analyze(data, plan)
    assert stats.mannwhitneyu([1]*3, [2]*4, method="asymptotic").pvalue < .05
    assert result["n"] == result["preprocessing"]["n_after"] == 7
    assert result["preprocessing"]["rows_removed"] == 2
    assert result["statistics"]["p_value"] == 2/35
    assert result["statistics"]["statistic"] == 0
    assert result["statistics"]["p_method"] == "permutation"
    assert _table(result, "非参数检验")["rows"][0][2] == 2/35
    assert not any(row["title"] == "描述统计" for row in result["tables"])
    assert mann_whitney(data, "y", "g").p_value == .0571
    _run(tmp_path, _code(plan, result), export_csv(data, plan), """
stopifnot(answer$N==7, answer$first=="Z", answer$p_method=="permutation")
near(answer$test[1],0)
near(answer$test[2],2/35)
near(answer$test[3],sqrt(6/7))
""")


@pytest.mark.parametrize("n,expected", [(3, "exact"), (9, "exact"), (10, "asymptotic")])
def test_size_switch_uses_raw_measurements(tmp_path, n, expected):
    data = pd.DataFrame({"y": 1+np.arange(2*n)*1e-11, "g": ["Z"]*n+["A"]*n})
    plan = _spec()
    result = analyze(data, plan)
    p = stats.mannwhitneyu(range(n), range(n, 2*n), method=expected).pvalue
    assert result["statistics"]["p_value"] == pytest.approx(p)
    _run(tmp_path, _code(plan, result), export_csv(data, plan),
         f'near(answer$test[2],{p}); stopifnot(answer$p_method=="{expected}")')


def test_inserted_value_preserves_true_tie_and_group_filter(tmp_path):
    data = pd.DataFrame({"y": [.1, .2, .3, 999., 10.], "g": ["01", "01", "1", "1", " "]})
    spec = _spec(missing_strategy="mean_imputation", item_ranges={"y": [0, 1]})
    fit = analyze(data, spec)
    assert fit["statistics"]["p_value"] == 2/3
    assert fit["statistics"]["statistic"] == .5
    assert fit["preprocessing"]["imputed_cells"] == {"y": 1}
    assert fit["preprocessing"]["oob_intercepted"] == {"y": 1}
    _run(tmp_path, _code(spec, fit), export_csv(data, spec), """
near(answer$test[1],.5)
near(answer$test[2],2/3)
stopifnot(answer$imputed==1,answer$excluded==1,answer$first=="01")
""")


@pytest.mark.parametrize("choice", ["holm", "fdr", "bonferroni", "none"])
def test_dunn_signed_record_order_and_actual_adjustment(tmp_path, choice):
    frame, spec = _three(), _spec("kruskal_wallis", mc_method=choice)
    fit = analyze(frame, spec)
    info = fit["statistics"]
    assert info["df"] == 2 and info["comparisons"] == 3
    assert info["statistic"] == pytest.approx(288/19)
    assert fit["group_order_hint"] == [2, 3, 1]
    assert [r[0] for r in _table(fit, "分组描述")["rows"]] == ["2.0", "3.0", "10.0"]
    z = np.array([6., 6., 12.])/np.sqrt(9.5)
    raw = 2*stats.norm.sf(z)
    used = raw if choice == "none" else multipletests(
        raw, method="fdr_bh" if choice == "fdr" else choice,
    )[1]
    rows = _table(fit, "事后多重比较")["rows"]
    np.testing.assert_allclose([row[1] for row in rows], z, rtol=1e-13)
    np.testing.assert_allclose([row[2] for row in rows], raw, rtol=1e-13)
    np.testing.assert_allclose([row[-1] for row in rows], used, rtol=1e-13)
    assert kruskal_wallis(frame, "y", "g").statistic == 15.158
    _run(tmp_path, _code(spec, fit), export_csv(frame, spec), f"""
stopifnot(identical(levels(g),c("2.0","3.0","10.0")),nrow(answer$dunn)==3)
stopifnot(answer$adjustment=="{choice}")
near(answer$test[1],288/19)
near(answer$dunn$adjusted[1],{used[0]})
near(answer$dunn$adjusted[3],{used[2]})
""")


def test_no_dunn_for_null_or_two_group_tests(tmp_path):
    frame = _three()
    frame["y"] = np.tile(np.arange(6.), 3)
    plan = _spec("kruskal_wallis")
    for data in (frame, _three().iloc[:12]):
        result = analyze(data, plan)
        assert result["statistics"]["comparisons"] == 0
        assert not any(table["title"] == "事后多重比较" for table in result["tables"])
        _run(tmp_path, _code(plan, result), export_csv(data, plan), "stopifnot(is.null(answer$dunn))")


def test_catalog_migration_and_option_guards():
    fields = {m["id"]: m["options"] for m in catalog()}
    assert "mc_method" in fields["kruskal_wallis"] and "mc_method" not in fields["mann_whitney"]
    old = {
        "test_type": "kruskal_wallis", "dependent_vars": ["y"], "independent_vars": ["g"],
        "mc_method": "fdr", "item_ranges": {"y": [0, 25], "unused": [0, 10]},
    }
    upgraded = upgrade_plan(old)
    assert upgraded["options"]["item_ranges"] == {"y": [0, 25]}
    assert upgraded["options"]["mc_method"] == "fdr"
    for spec in [_spec(mc_method="holm"), _spec("kruskal_wallis", mc_method="other")]:
        with pytest.raises(ValueError, match="Dunn"):
            analyze(_three(), spec)
    with pytest.raises(ValueError, match="组"):
        _code(_spec("kruskal_wallis"), {"group_order_hint": [2, 2, 1]})


def test_csv_rejects_collision_and_formula():
    for group in [[1, "1", 1, "2"], ["a", "b", "a", "=10"]]:
        with pytest.raises(ValueError):
            export_csv(pd.DataFrame({"y": [1., 3., 4., 6.], "g": group}), _spec())


def test_ordered_factor_and_text_identifiers(tmp_path):
    frame = _three()
    frame["g"] = pd.Categorical(np.repeat(["NA", "1", "01"], 6),
                                categories=["01", "NA", "1", "unused"], ordered=True)
    spec = _spec("kruskal_wallis")
    result = analyze(frame, spec)
    assert result["group_order_hint"] == [3, 1, 2]
    _run(tmp_path, _code(spec, result), export_csv(frame, spec), """
stopifnot(identical(levels(g),c("01","NA","1")),answer$dunn$first[1]=="01")
""")


def test_real_download_and_paper_replay_share_group_order(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    frame = _three()
    plan = _spec("kruskal_wallis", mc_method="fdr")
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        response = client.post(study+"/import", data={"revision": p["revision"]},
                               files={"file": ("case.csv", frame.to_csv(index=False).encode())})
        assert response.is_success
        p = response.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="group-ranks-download",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        run = p["studies"][0]["runs"][0]
        limit = time.monotonic()+20
        while run["status"] in ("running", "queued") and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study+"/runs/"+run["id"]
        syntax = client.get(url+"/syntax/r")
        data = client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
    assert b"omit_me" not in data.content and b"unrelated" not in data.content
    paper = project()
    paper["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    contents, _, _ = export_file(reviewed(paper), "zip")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        code = archive.read("code/analysis-1.R").decode("utf8")
        assert "FDR-BH" in archive.read("analysis-records.json").decode("utf8")
        assert not any(n.endswith(".parquet") for n in archive.namelist())
    assert code == syntax.json()["code"] and "omit_me" not in code
    assert run["result"]["group_order_hint"] == [2, 3, 1]
    _run(tmp_path, code, data.content, """
stopifnot(all(as.numeric(levels(g))==c(2,3,10)),nrow(answer$dunn)==3,answer$adjustment=="fdr")
near(answer$test[1],288/19)
""")
