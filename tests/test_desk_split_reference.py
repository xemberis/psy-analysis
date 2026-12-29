"""Verify odd/even totals, undefined corrections, independent scripts and report exports."""

import contextlib
import io
import runpy
import time
import zipfile
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.desk.engine import analyze, generate_run_code
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from src.output.apa_tables import reliability_table
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.parser.intent_resolver import AnalysisPlan
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _spec(names="abcd", **options):
    return {"method": "split_half", "variables": list(names), "groups": [],
            "options": {"confidence": .99, **options}}


def _code(spec, fit):
    return generate_run_code({"plan": spec, "result": fit}, "r")


@pytest.mark.parametrize("orientation", [-1, 1])
def test_large_origin_and_reverse_scoring(tmp_path, orientation):
    x = np.arange(12, dtype=float)
    a = 1e16+2*x
    b = a if orientation == 1 else a[::-1]
    frame = pd.DataFrame({"a": a, "b": b, "c": 1e16, "d": 1e16})
    spec = _spec()
    data = export_csv(frame, spec)
    if orientation < 0:
        with pytest.raises(ValueError, match="反向"):
            analyze(frame, spec)
        header = _code(spec, {}).split("answer <- split_pairs(")[0]
        _run(tmp_path, header, data, """
msg <- tryCatch(split_pairs(raw,cols,level,'listwise'), error=function(e) conditionMessage(e))
stopifnot(is.character(msg),grepl('reversed halves',msg))
""")
        return
    fit = analyze(frame, spec)
    assert fit["statistics"]["estimate"] == 1
    assert fit["statistics"]["split_half_r"] == 1
    _run(tmp_path, _code(spec, fit), data, "stopifnot(answer$r==1, all(answer$conf.int==1))")


def test_near_reversal_does_not_amplify_roundoff_in_raw_correlation(tmp_path):
    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": -x+.0002*(x==5), "c": x, "d": -x})
    # Integer scores scaled by 5000 give an independent exact covariance.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 64
        a = [10000*j for j in range(12)]
        b = [-v+int(j == 5) for j, v in enumerate(a)]

        def cov(u, v):
            return Decimal(12*sum(i*j for i, j in zip(u, v))-sum(u)*sum(v))

        r = cov(a, b)/(cov(a, a)*cov(b, b)).sqrt()
        target = float(2*r/(1+r))
    fit = analyze(frame, _spec())
    assert fit["statistics"]["estimate"] == pytest.approx(target, rel=1e-10)
    assert fit["statistics"]["ci_lower"] < target < fit["statistics"]["ci_upper"] < 0
    _run(tmp_path, _code(_spec(), fit), export_csv(frame, _spec()),
         f"stopifnot(abs(answer$estimate/({target})-1)<1e-10)")


def test_near_perfect_is_not_one_in_any_output(tmp_path, monkeypatch):
    from src.ui import renderers

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": x+.002*(x==8), "c": x, "d": x})
    fit = analyze(frame, _spec())
    info = fit["statistics"]
    assert info["ci_lower"] < info["estimate"] < info["ci_upper"] < 1
    assert "0.999999" in fit["summary"] and "99% CI" in fit["summary"]
    plan = AnalysisPlan("split_half", dependent_vars=list(frame), confidence_level=.99)
    old = run_analysis(frame, plan)
    result, card = old["result"], build_card_from_output(old)
    assert card.effect_sizes[0]["value"] == info["estimate"]
    assert float(reliability_table(result).rows[0]["值"]) < 1.
    for text in [card.apa_text, format_result_summary(old), generate_interpretation(old)]:
        assert "0.999999" in text and "[1.000, 1.000]" not in text
    view = Mock()
    view.columns.side_effect = lambda n: [view]*n
    monkeypatch.setattr(renderers, "st", view)
    renderers._render_reliability(result)
    assert all(float(call.args[1]) < 1 for call in view.metric.call_args_list[:3])
    path = tmp_path/"data.csv"
    frame.to_csv(path, index=False)
    scripts = generate_reproducible_code(plan, old, file_name=str(path))
    script = tmp_path/"replay.py"
    script.write_text(scripts["python"], encoding="utf8")
    with contextlib.redirect_stdout(io.StringIO()):
        env = runpy.run_path(str(script))
    assert env["corrected"].tolist() == [info[k] for k in ("estimate", "ci_lower", "ci_upper")]
    _run(tmp_path, scripts["r"], path.read_bytes(), """
stopifnot(answer$conf.int[1]<answer$estimate, answer$estimate<answer$conf.int[2], answer$conf.int[2]<1)
""")


@pytest.mark.parametrize("impute", [False, True])
def test_odd_half_missing_range_and_unselected_text(tmp_path, impute):
    x = np.arange(15, dtype=float)
    frame = pd.DataFrame({"题 a": x, "b": x[::-1]**2, "c": x, "d": x%3, "extra": 1.})
    frame.loc[0, "题 a"] = np.nan
    frame.loc[1, "b"] = np.inf
    frame.loc[2, "c"] = -10
    spec = _spec(list(frame))
    if impute:
        spec["options"].update(missing_strategy="mean_imputation", item_ranges={"c": [0, 15]})
    frame["unused"] = "private_extra"
    fit = analyze(frame, spec)
    p = fit["preprocessing"]
    assert p["n_before"] == 15 and p["n_after"] == fit["n"] == (15 if impute else 13)
    assert p["imputed_cells"] == ({"题 a": 1, "b": 1, "c": 1} if impute else {})
    assert p["oob_intercepted"] == ({"c": 1} if impute else {})
    assert any("不等" in s for s in fit["warnings"])
    clean = frame[spec["variables"]].replace(np.inf, np.nan)
    if impute:
        clean.loc[2, "c"] = np.nan
        clean = clean.fillna(clean.mean())
    clean = clean.dropna()
    raw = stats.pearsonr(clean.iloc[:, ::2].sum(axis=1), clean.iloc[:, 1::2].sum(axis=1))
    vals = np.array([raw.statistic, *raw.confidence_interval(.99)])
    expected = 2*vals/(1+vals)
    got = [fit["statistics"][k] for k in ("estimate", "ci_lower", "ci_upper")]
    assert got == pytest.approx(expected, rel=2e-12)
    data = export_csv(frame, spec)
    assert b"private_extra" not in data and b"unused" not in data
    _run(tmp_path, _code(spec, fit), data, f"""
stopifnot(answer$N=={len(clean)},sum(answer$imputed)=={3 if impute else 0})
stopifnot(sum(answer$excluded)=={int(impute)})
near(answer$estimate,{expected[0]})
near(answer$conf.int[1],{expected[1]})
near(answer$conf.int[2],{expected[2]})
""")


def test_constant_decimal_totals_rejected():
    x = np.arange(12, dtype=float)
    a = x%5
    frame = pd.DataFrame({"a": a/10, "b": x, "c": (4-a)/10, "d": x})
    with pytest.raises(ValueError, match="没有变异"):
        analyze(frame, _spec())


def test_download_and_manuscript_use_stored_level_and_complete_pairs(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": 3*x+4, "c": x, "d": x, "unrelated": "private_extra"})
    frame.loc[1, "a"] = np.nan
    spec = _spec()
    with contextlib.contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        reply = client.post(study+"/import", data={"revision": p["revision"]},
                            files={"file": ("split.csv", frame.to_csv(index=False).encode())})
        assert reply.is_success
        p = reply.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="split-stability",
                   version_id=ds["active_version_id"], dataset_id=ds["id"], plan=spec)
        run = p["studies"][0]["runs"][0]
        limit = time.monotonic()+20
        while run["status"] in ("running", "queued") and time.monotonic()<limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study+"/runs/"+run["id"]
        syntax = client.get(url+"/syntax/r")
        data = client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
    assert b"private_extra" not in data.content and b"unrelated" not in data.content
    paper = project()
    paper["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    contents, _, _ = export_file(reviewed(paper), "zip")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        code = archive.read("code/analysis-1.R").decode("utf8")
        assert "99% CI" in archive.read("analysis-records.json").decode("utf8")
    assert code == syntax.json()["code"]
    assert run["result"]["n"] == 11
    _run(tmp_path, code, data.content, """
near(answer$estimate,1)
near(level,.99)
stopifnot(answer$N==11,all(answer$conf.int==1))
""")
