"""Reproduce fitted, clustered designs without copying study labels into code."""
import io
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import run_analysis, _snapshot_prefix
from src.analysis.result_card import build_card_from_output
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def packed(card):
    paper = PaperDraftBundle(title="sample", source="test", sections={
        "results": PaperSection(name="results", markdown="sample", source="test")})
    bundle = ResearchDeliverableBundle(project_id="sample", title="sample", paper_bundle=paper,
                                       analysis_cards=[json.loads(json.dumps(asdict(card), default=str))])
    return zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full")))


def example(policy="listwise", centering="cwc", slopes=False):
    rng = np.random.default_rng(571)
    groups, m = 16, 9
    labels = ["01", "1", "NA", "样例 A"] + [f"school-{i}" for i in range(4, groups)]
    i = np.repeat(np.arange(groups), m)
    x = rng.normal(size=len(i)) + 2 + .2 * i
    z = rng.normal(size=groups)[i]
    y = 6 + rng.normal(0, 3, size=groups)[i] + 1.7 * x + z + rng.normal(size=len(i))
    if slopes:
        y += rng.normal(size=groups)[i] * (x - 2 - .2*i)
    data = pd.DataFrame({"得分 Y":y, "班级":np.array(labels)[i], "时长 (分)":x, "Q+1":z,
                         "其他":1., "备注":"text"})
    data.loc[0, "其他"] = np.nan
    data.loc[1, "备注"] = None
    data.loc[2, "时长 (分)"] = np.nan
    data.loc[3, "班级"] = "\u3000"
    if policy == "mean_imputation":
        data.loc[6,"时长 (分)"] = 999
    plan = AnalysisPlan("hlm", ["得分 Y"], ["时长 (分)", "Q+1"], "班级",
                        missing_strategy=policy, centering=centering,
                        item_ranges={"时长 (分)":[-10,20]}, random_slopes=["时长 (分)"] if slopes else [])
    return data, plan


def test_center_and_slopes_change_snapshot():
    df,p = example()
    keys = [_snapshot_prefix(df,p)]
    p.centering = "cgm"
    keys.append(_snapshot_prefix(df,p))
    p.random_slopes = ["时长 (分)"]
    keys.append(_snapshot_prefix(df,p))
    assert len(set(keys)) == 3


def test_old_export_shifts_model_even_with_simple_column_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,p = example()
    df.columns = ["y","school","x","z","extra","notes"]
    df = df.dropna().loc[lambda d:d.school.str.strip()!=""].copy()
    df.school = pd.factorize(df.school)[0]
    p = AnalysisPlan("hlm", ["y"], ["x","z"], "school", centering="cwc")
    original = run_analysis(df,p)
    df.to_csv("data.csv",index=False)
    ns = {}
    exec(generate_reproducible_code(p,original)["python"],ns)
    observed = np.asarray(ns["res"].fe_params)
    np.testing.assert_allclose(observed, original["result"].fixed_effects["系数"], atol=.00006)


@pytest.mark.parametrize("policy,center,slope,n", [
    ("listwise","cwc",True,141), ("mean_imputation","cgm",False,143),
    ("pairwise","none",False,142)])
def test_scripts_follow_fit_including_cluster_and_center(tmp_path,monkeypatch,policy,center,slope,n):
    monkeypatch.chdir(tmp_path)
    df,p = example(policy,center,slope)
    out = run_analysis(df,p)
    fit = out["result"]
    assert fit and fit.is_mixedlm and fit.converged, out["errors"]
    assert (fit.n_groups,fit.n_total)==(16,n)
    assert fit.random_slopes == p.random_slopes
    df.to_csv("data.csv",index=False)
    p.centering = "none"
    p.random_slopes = []
    p.item_ranges.clear()
    p.grouping_var = "备注"
    scripts = generate_reproducible_code(p,out)
    with packed(build_card_from_output(out)) as z:
        assert scripts["python"] == z.read("reproduce/analysis.py").decode()
        assert scripts["r"] == z.read("reproduce/analysis.R").decode()
    assert all("school-4" not in s and "样例 A" not in s for s in scripts.values())
    ns = {}
    exec(scripts["python"], ns)
    assert ns["res"].nobs == n and ns["res"].model.n_groups == 16
    assert ns["res"].model.k_re == 1 + int(slope)
    np.testing.assert_allclose(ns["res"].fe_params, fit.fixed_effects["系数"], atol=.00006)
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    rfile = tmp_path / "check.R"
    rfile.write_text(scripts["r"] + '\nwrite.csv(data.frame(value=unname(beta)), "stats.csv",row.names=FALSE)\n',encoding="utf8")
    subprocess.run(["Rscript","--vanilla",str(rfile)],check=True,timeout=20)
    np.testing.assert_allclose(pd.read_csv("stats.csv").value, fit.fixed_effects["系数"], atol=.001)
    df.loc[10,"班级"] = "added"
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError, match="分组"):
        exec(scripts["python"], {})
    assert subprocess.run(["Rscript","--vanilla",str(rfile)],timeout=20).returncode != 0


def test_slope_report_and_likelihood_ratio_preserve_random_structure():
    from statsmodels.regression.mixed_linear_model import MixedLM
    from scipy.stats import chi2
    from src.analysis.hlm import format_hlm_report
    df,p = example("pairwise","none",True)
    out = run_analysis(df,p)
    fit = out["result"]
    ref = df.dropna(subset=["得分 Y","时长 (分)","Q+1"])
    ref = ref.loc[ref["班级"].str.strip().ne("")].copy()
    ref.columns = ["y","g","x","z","extra","notes"]
    ll = [MixedLM.from_formula(f,groups="g",data=ref,re_formula="1 + x").fit(
        reml=False,method=["lbfgs","powell"],maxiter=150).llf for f in ("y~1","y~x+z")]
    stat = 2*(ll[1]-ll[0])
    assert fit.lrt_chi2 == pytest.approx(stat,abs=.00051)
    assert fit.lrt_df == 2
    assert fit.lrt_p == pytest.approx(chi2.sf(stat,2),rel=1e-7,abs=1e-150)
    text = format_hlm_report(fit)
    assert "随机斜率" in text and "时长 (分)" in text and "> 2.0" not in text
    apa = build_card_from_output(out).apa_text
    assert ", z = " in apa and "p = 0.000" not in apa and "p < .001" in apa


def test_approximation_and_old_card_do_not_invent_mixed_fit():
    from src.analysis.hlm import run_hlm, format_hlm_report
    df,p = example()
    fit = run_hlm(df, "得分 Y", "班级", p.independent_vars, use_mixedlm=False, centering="cgm")
    assert not fit.is_mixedlm
    text = format_hlm_report(fit)
    assert "OLS" in text and "组间方差" not in text
    card = build_card_from_output({"test_type":"hlm", "plan":p, "result":fit})
    assert "ICC 过低" not in card.apa_text and "OLS" in card.apa_text
    with packed(card) as z:
        assert "reproduce/analysis.R" not in z.namelist()
    card.provenance.clear()
    with packed(card) as z:
        assert "reproduce/analysis.py" not in z.namelist()
        assert any("旧卡" in w and "分组" in w for w in json.loads(z.read("manifest.json"))["warnings"])


def test_numeric_group_and_snapshot_bounds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,p = example("mean_imputation", "cwc")
    df["班级"] = pd.factorize(df["班级"])[0].astype(float)
    df.loc[3,"班级"] = np.inf
    out = run_analysis(df,p)
    assert out["result"].n_total == 143
    p.item_ranges["时长 (分)"][1] = 1200
    df.to_csv("data.csv",index=False)
    ns = {}
    exec(generate_reproducible_code(p,out)["python"],ns)
    np.testing.assert_allclose(ns["res"].fe_params, out["result"].fixed_effects["系数"], atol=.00006)


def test_plan_only_never_uses_first_predictor_as_cluster():
    _,p = example()
    p.grouping_var = None
    with pytest.raises(ValueError,match="分组"):
        generate_reproducible_code(p)


def test_studio_keeps_result_visible_without_publishing_approximation():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import streamlit as st
from src.analysis.hlm import HLMResult
from src.parser.intent_resolver import AnalysisPlan
from src.ui.analysis_studio import _render_replay_scripts
from src.ui.renderers import _render_hlm
p = AnalysisPlan("hlm",["y"],["x"],"group")
result = HLMResult(is_mixedlm=False, response="y", predictors=["x"],group_var="group",
                   n_total=120,n_groups=12,cluster_sizes=[10]*12)
_render_hlm(result)
_render_replay_scripts(p,{"result":result},"data.csv")
st.write("其余结果仍可查看")
""").run(timeout=15)
    assert not app.exception
    assert any("无法生成复算脚本" in w.value for w in app.warning)
    assert not app.get("download_button")
    assert not any("方差" in m.label for m in app.metric)
    assert "其余结果仍可查看" in app.markdown[-1].value


def test_one_valid_cluster_is_not_a_multilevel_fit():
    df,p = example()
    df["班级"] = "同班"
    out = run_analysis(df,p)
    assert out["result"] is None and any(e["severity"] == "error" for e in out["errors"])
    with pytest.raises(ValueError,match="原分析"):
        generate_reproducible_code(p,out)
