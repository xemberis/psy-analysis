"""Retest stability must not depend on the origin of the two scales."""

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

from src.analysis.reliability import test_retest_reliability as retest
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


def _spec(missing="listwise"):
    return {
        "method": "test_retest", "variables": ["pre", "post"], "groups": [],
        "options": {"confidence": .99, "missing": missing},
    }


def _code(spec, fit):
    return generate_run_code({"plan": spec, "result": fit}, "r")


def _legacy(frame):
    return run_analysis(frame, AnalysisPlan("test_retest", dependent_vars=["pre", "post"],
                                            confidence_level=.99))


@pytest.mark.parametrize("slope", [-1, 1])
def test_affine_score_uses_correct_origin_in_both_scripts(tmp_path, slope):
    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"pre": 1e16+2*x, "post": -1e16+2*slope*x})
    plan = _spec("error")
    fit = analyze(frame, plan)
    assert fit["statistics"]["r"] == slope
    assert fit["tables"][0]["rows"][0][:3] == [slope]*3
    assert retest(frame, "pre", "post").estimate == slope
    _run(tmp_path, _code(plan, fit), export_csv(frame, plan),
         f"near(answer$estimate,{slope}); stopifnot(all(answer$conf.int=={slope}),answer$N==12)")
    frame.to_csv(tmp_path/"data.csv", index=False)
    old = AnalysisPlan("test_retest", dependent_vars=["pre", "post"], confidence_level=.99)
    programs = generate_reproducible_code(old, run_analysis(frame, old),
                                           file_name=str(tmp_path/"data.csv"))
    script = tmp_path/"replay.py"
    script.write_text(programs["python"], encoding="utf8")
    with contextlib.redirect_stdout(io.StringIO()):
        env = runpy.run_path(str(script))
    assert env["values"].tolist() == [slope]*3
    _run(tmp_path, programs["r"], (tmp_path/"data.csv").read_bytes(),
         f"stopifnot(length(values)==3,all(values=={slope}))")


def test_near_perfect_not_displayed_as_one(tmp_path, monkeypatch):
    from src.ui import renderers

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"pre": x, "post": x+np.where(x==8, .002, 0.)})
    fit = analyze(frame, _spec())
    assert "r=1" not in fit["summary"] and "99% CI" in fit["summary"]
    lo, hi = stats.pearsonr(frame.pre, frame.post).confidence_interval(.99)
    info = fit["statistics"]
    assert info["ci_lower"] == pytest.approx(lo, abs=1e-13)
    assert info["ci_upper"] == pytest.approx(hi, abs=1e-13)
    assert info["ci_lower"] < info["r"] < info["ci_upper"] < 1.
    old = _legacy(frame)
    result, card = old["result"], build_card_from_output(old)
    assert card.effect_sizes[0]["value"] == info["r"]
    assert float(reliability_table(result).rows[0]["值"]) < 1.
    for text in [card.apa_text, format_result_summary(old), generate_interpretation(old)]:
        assert "0.999999" in text and "[1.000, 1.000]" not in text
    view = Mock()
    view.columns.side_effect = lambda n: [view]*n
    monkeypatch.setattr(renderers, "st", view)
    renderers._render_reliability(result)
    assert all(float(call.args[1])<1 for call in view.metric.call_args_list[:3])
    _run(tmp_path, _code(_spec(), fit), export_csv(frame, _spec()), """
stopifnot(answer$conf.int[1]<answer$estimate, answer$estimate<answer$conf.int[2], answer$conf.int[2]<1)
""")


def test_nonfinite_and_invalid_scores_do_not_reappear_in_replay(tmp_path):
    x = list(range(15))
    frame = pd.DataFrame({"pre": x+[None, np.inf, "unusable", -1, "=no_formula"],
                          "post": x+[1, 2, 3, None, 1], "other": "private_extra"})
    spec = _spec()
    fit = analyze(frame, spec)
    data = export_csv(frame, spec)
    assert not any(word in data for word in (b"unusable", b"private_extra", b"no_formula"))
    assert fit["n"] == 15 and fit["preprocessing"]["excluded_n"] == 5
    _run(tmp_path, _code(spec, fit), data, "stopifnot(answer$N==15,answer$excluded==5)")
    with pytest.raises(ValueError, match="缺失"):
        analyze(frame, _spec("error"))
    with pytest.raises(ValueError, match="缺失"):
        export_csv(frame, _spec("error"))


@pytest.mark.parametrize("n,constant", [(9, False), (14, True)])
def test_invalid_data_is_not_mistaken_for_a_valid_retest(n, constant):
    d = pd.DataFrame({"pre": np.arange(n), "post": np.ones(n) if constant else np.arange(n)})
    with pytest.raises(ValueError):
        analyze(d, _spec())


def test_download_and_manuscript_use_stored_level_and_complete_pairs(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"pre": x, "post": -3*x+4, "unrelated": "private_extra"})
    frame.loc[1, "pre"] = np.nan
    spec = _spec()
    with contextlib.contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        reply = client.post(study+"/import", data={"revision": p["revision"]},
                            files={"file": ("retest.csv", frame.to_csv(index=False).encode())})
        assert reply.is_success
        p = reply.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="repeat-stability",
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
near(answer$estimate,-1)
near(answer$level,.99)
stopifnot(answer$excluded==1,answer$N==11)
""")
