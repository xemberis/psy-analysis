"""Raw Cronbach alpha, complete-case diagnostics and independent downloads."""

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
    return {"method": "reliability", "variables": list(names), "groups": [],
            "options": {"confidence": .99, **options}}


def _code(spec, fit):
    return generate_run_code({"plan": spec, "result": fit}, "r")


def _rows(fit):
    assert [t["title"] for t in fit["tables"]].count("题目分析") == 1
    assert all(t["title"] != "描述统计" for t in fit["tables"])
    return next(t["rows"] for t in fit["tables"] if t["title"] == "题目分析")


@pytest.mark.parametrize("offset", [0., 1e16])
def test_complements_and_third_item_deletion_survive_large_translation(tmp_path, offset):
    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": x[::-1], "c": x**2, "d": x%3})
    # Direct variance ratios on the original integer table.
    target = 4/3*(1-frame.var().sum()/frame.sum(axis=1).var())
    ci = 1-(1-target)*stats.f.ppf([.995, .005], 11, 33)
    check = 2*frame + offset
    spec = _spec()
    fit = analyze(check, spec)
    info = fit["statistics"]
    assert info["estimate"] == pytest.approx(target, abs=1e-14)
    assert [info["ci_lower"], info["ci_upper"]] == pytest.approx(ci, abs=2e-12)
    third = _rows(fit)[2]
    assert third[3] == pytest.approx(stats.pearsonr(x**2, x%3).statistic)
    assert third[4] == pytest.approx(-53.625)
    _run(tmp_path, _code(spec, fit), export_csv(check, spec), f"""
near(alpha,{target})
near(answer$conf.int[1],{ci[0]})
near(answer$conf.int[2],{ci[1]})
near(answer$items$deleted[3],-53.625)
near(answer$items$CITC[3],{third[3]})
stopifnot(identical(answer$items$item,cols),answer$N==12)
""")


def test_near_perfect_is_not_one_in_any_output(tmp_path, monkeypatch):
    from src.ui import renderers

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": x+.002*(x==8), "c": x, "d": x})
    fit = analyze(frame, _spec())
    info = fit["statistics"]
    assert info["ci_lower"] < info["estimate"] < info["ci_upper"] < 1
    assert "0.999999" in fit["summary"] and "99% CI" in fit["summary"]
    plan = AnalysisPlan("cronbach_alpha", dependent_vars=list(frame), confidence_level=.99)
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
    assert env["alpha"] == info["estimate"]
    assert env["ci"].tolist() == [info["ci_lower"], info["ci_upper"]]
    assert env["detail"]["CITC"].max() < 1.
    _run(tmp_path, scripts["r"], path.read_bytes(), """
stopifnot(answer$conf.int[1]<answer$estimate, answer$estimate<answer$conf.int[2], answer$conf.int[2]<1)
""")


@pytest.mark.parametrize("impute", [False, True])
def test_missing_range_and_unselected_text(tmp_path, impute):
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
    clean = frame[spec["variables"]].replace(np.inf, np.nan)
    if impute:
        clean.loc[2, "c"] = np.nan
        clean = clean.fillna(clean.mean())
    clean = clean.dropna()
    k, df = clean.shape[1], len(clean) - 1
    raw = k/(k-1)*(1-clean.var().sum()/clean.sum(axis=1).var())
    expected = [raw, *(1-(1-raw)*stats.f.ppf([.995, .005], df, df*(k-1)))]
    assert _rows(fit)[-1][3] is None
    got = [fit["statistics"][k] for k in ("estimate", "ci_lower", "ci_upper")]
    assert got == pytest.approx(expected, rel=2e-12)
    data = export_csv(frame, spec)
    assert b"private_extra" not in data and b"unused" not in data
    _run(tmp_path, _code(spec, fit), data, f"""
stopifnot(answer$N=={len(clean)},sum(answer$imputed)=={3 if impute else 0})
stopifnot(sum(answer$excluded)=={int(impute)})
stopifnot(is.na(answer$items$CITC[5]))
near(answer$estimate,{expected[0]})
near(answer$conf.int[1],{expected[1]})
near(answer$conf.int[2],{expected[2]})
""")


@pytest.mark.parametrize("r,flag", [(.2996, True), (.3004, False)])
def test_citc_alert_uses_unrounded_correlation(tmp_path, r, flag):
    x = np.tile([1., -1., 1., -1.], 3)
    y = np.tile([1., 1., -1., -1.], 3)
    spec = _spec("ab")
    frame = pd.DataFrame({"a": x, "b": r*x+np.sqrt(1-r*r)*y})
    fit = analyze(frame, spec)
    assert _rows(fit)[0][3] == pytest.approx(r, abs=1e-14)
    assert _rows(fit)[0][4] is None
    assert any("题总相关<0.30" in w for w in fit["warnings"]) == flag
    _run(tmp_path, _code(spec, fit), export_csv(frame, spec), f"""
near(answer$items$CITC[1],{r})
stopifnot(all(is.na(answer$items$deleted)))
""")


def test_negative_alpha_with_nearly_constant_total(tmp_path):
    t = np.arange(12)
    raw = np.column_stack([10000*t, -10000*t+(t == 5), 10000*t, -10000*t])
    frame = pd.DataFrame(raw/10000., columns=list("abcd"))
    target = 4/3*(1-raw.var(axis=0).sum()/raw.sum(axis=1).var())
    fit = analyze(frame, _spec())
    assert fit["statistics"]["estimate"] == pytest.approx(target, rel=1e-13)
    _run(tmp_path, _code(_spec(), fit), export_csv(frame, _spec()),
         f"stopifnot(abs(alpha/({target})-1)<1e-12)")


def test_decimal_sum_has_no_variation():
    a = np.arange(12)
    frame = pd.DataFrame({"a": a/10, "b": (11-a)/10, "c": a%2, "d": -(a%2)})
    with pytest.raises(ValueError, match="总分没有变异"):
        analyze(frame, _spec())


def test_download_and_manuscript_use_stored_level_and_complete_pairs(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": x+4, "c": x, "d": x, "unrelated": "private_extra"})
    frame.loc[1, "a"] = np.nan
    spec = _spec()
    with contextlib.contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        reply = client.post(study+"/import", data={"revision": p["revision"]},
                            files={"file": ("alpha.csv", frame.to_csv(index=False).encode())})
        assert reply.is_success
        p = reply.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="alpha-stability",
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
near(answer$confidence,.99)
stopifnot(nrow(answer$items)==4,all(abs(answer$items$deleted-1)<1e-12))
stopifnot(answer$N==11,all(answer$conf.int==1))
""")
