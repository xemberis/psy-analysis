"""Reproduce evidence synthesis from study SEs or source confidence intervals."""
import io
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from scipy import stats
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


def example(model="fixed", intervals=True):
    df = pd.DataFrame({
        "研究": ["01","1","NA","试验 A","trial-b","other","last"],
        "效应 (g)": [.2,.7,.15,.37,-.23,.5,1.6],
        "实际标准误": [.06,.10,.17,.08,.09,.07,.02],
        "其他数值": [3.,4.,1.,2.,3.,4.,np.nan],
        "备注": ["a", None, "b","c","d","e","f"],
    })
    cfg = dict(effect_col="效应 (g)", label_col="研究", model=model, effect_type="g")
    if intervals:
        half = stats.norm.isf(.025)*df["实际标准误"]
        df["L (95%)"] = df["效应 (g)"] - half
        df["U (95%)"] = df["效应 (g)"] + half
        cfg.update(ci_lower_col="L (95%)",ci_upper_col="U (95%)",input_confidence=.95)
    else:
        cfg.update(se_col="实际标准误")
    return df, AnalysisPlan("meta_analysis",["效应 (g)","实际标准误"],meta_cols=cfg,confidence_level=.99)


def test_source_interval_is_not_the_requested_output_level():
    df,p = example()
    expected = 1 / np.sqrt(np.sum(df["实际标准误"].iloc[:6]**-2))
    r = run_analysis(df,p)["result"].full_precision()
    assert r.pooled_se == pytest.approx(expected)
    assert (r.ci_upper-r.ci_lower)/2 == pytest.approx(stats.norm.isf(.005)*expected)
    old = _snapshot_prefix(df,p)
    p.meta_cols["input_confidence"] = .9
    assert _snapshot_prefix(df,p) != old


def test_card_never_relables_a_99_percent_interval_as_95():
    df,p = example("reml",False)
    card = build_card_from_output(run_analysis(df,p))
    text = card.to_markdown()
    assert text.count("99% CI") >= 2 and "95% CI" not in text


def test_direct_script_uses_actual_screen(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, p = example("fixed", False)
    df.to_csv("data.csv",index=False)
    out = run_analysis(df,p)
    ns = {}
    exec(generate_reproducible_code(p,out)["python"],ns)
    assert ns["res"].k == out["result"].k == 6
    assert ns["res"].study_labels[:3] == ["01","1","NA"]


@pytest.mark.parametrize("model",["fixed","dl","reml"])
@pytest.mark.parametrize("intervals",[True,False])
def test_meta_replay_both_downloads(tmp_path, monkeypatch, model, intervals):
    monkeypatch.chdir(tmp_path)
    df,p = example(model,intervals)
    df.to_csv("data.csv",index=False)
    out = run_analysis(df,p)
    original = out["result"].full_precision()
    p.meta_cols.clear()
    p.confidence_level = .9
    scripts = generate_reproducible_code(p,out)
    with packed(build_card_from_output(out)) as z:
        for lang,ext in (("python","py"),("r","R")):
            assert scripts[lang] == z.read("reproduce/analysis."+ext).decode()
            assert "trial-b" not in scripts[lang] and "其他数值" not in scripts[lang]
    ns = {}
    exec(scripts["python"],ns)
    observed = ns["res"].full_precision()
    keys = ["pooled_effect","pooled_se","ci_lower","ci_upper","z_value","p_value",
            "q_statistic","q_p_value","i_squared","tau_squared"]
    assert observed.k == original.k == 6 and observed.effect_type == "g"
    assert observed.study_labels == original.study_labels
    assert observed.model == original.model and observed.confidence == .99
    assert observed.study_weights == pytest.approx(original.study_weights,abs=1e-8)
    for key in keys:
        assert getattr(observed,key) == pytest.approx(getattr(original,key),abs=1e-10)
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    script = tmp_path / "check.R"
    script.write_text(scripts["r"] + '\nstopifnot(identical(labels[1:3],c("01","1","NA")))\n'
                      'write.csv(as.data.frame(as.list(summary_values)), "stats.csv",row.names=FALSE)\n',encoding="utf8")
    subprocess.run(["Rscript","--vanilla",str(script)],check=True,timeout=20)
    values = pd.read_csv("stats.csv").iloc[0]
    for key in keys:
        assert values[key] == pytest.approx(getattr(original,key),abs=2e-8)
    assert values["k"] == 6
    df.iloc[-1,3] = 1.
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="缺失"):
        exec(scripts["python"],{})
    assert subprocess.run(["Rscript","--vanilla",str(script)],timeout=20).returncode != 0


def test_no_synthetic_standard_error_from_study_mean():
    df,p = example("fixed",False)
    p.missing_strategy = "mean_imputation"
    df.loc[0,"实际标准误"] = np.nan
    out = run_analysis(df,p)
    assert out["result"] is None
    assert any("标准误" in e["message"] for e in out["errors"])


def test_meta_studio_source_level_is_separate_from_output():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from src.ui.analysis_studio import render_structured_modeler, _render_replay_scripts
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
df = pd.DataFrame(dict(y=[.1,.2,.3,.5], lo=[-.2,-.1,.05,.1], hi=[.4,.5,.55,.9]))
plan = render_structured_modeler(df)
if plan:
    out = run_analysis(df,plan)
    st.markdown(build_card_from_output(out).to_markdown())
    _render_replay_scripts(plan,out,"data.csv")
""", default_timeout=20).run()
    menu=app.selectbox(key="_studio_group")
    menu.select(next(label for label in menu.options if "元分析" in label)).run()
    app.checkbox(key="_st_meta_ci").check().run()
    app.selectbox(key="_st_meta_source").select(.9)
    app.select_slider(key="_st_conf").set_value(.99)
    app.selectbox(key="_st_meta_model").select("reml")
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception
    assert any("REML" in item.value and "原始 90%" in item.value and "99% CI" in item.value for item in app.markdown)
    assert len(app.get("download_button")) == 2


def test_legacy_meta_zip_preserves_the_card_without_making_up_a_model():
    df,p = example()
    card = build_card_from_output(run_analysis(df,p))
    card.provenance.clear()
    with packed(card) as z:
        assert "analysis_cards/card_1.json" in z.namelist()
        assert "reproduce/analysis.py" not in z.namelist()
        assert any("旧卡" in w and "元分析" in w for w in json.loads(z.read("manifest.json"))["warnings"])


@pytest.mark.parametrize("level",[False,.0,1.,1.2,np.nan,np.inf])
def test_invalid_source_level_not_accepted(level):
    df,p = example()
    p.meta_cols["input_confidence"]=level
    out = run_analysis(df,p)
    assert out["result"] is None
    with pytest.raises(ValueError):
        generate_reproducible_code(p,out)


def test_explicit_bounds_win_over_an_unrelated_predictor():
    df,p = example()
    p.independent_vars = ["其他数值"]
    out = run_analysis(df,p)
    np.testing.assert_allclose(out["result"].full_precision().study_ses, df["实际标准误"].iloc[:6])
    p.meta_cols["se_col"] = "实际标准误"
    p.meta_cols["input_confidence"] = .85
    direct = run_analysis(df,p)
    cfg = build_card_from_output(direct).provenance["meta_settings"]["meta_settings"]
    assert cfg["input_confidence"] is None
    assert cfg["se_col"] == "实际标准误" and cfg["ci_lower_col"] is None
    assert direct["result"].input_confidence is None


def test_legacy_complete_studies_are_still_readable_and_no_false_zero():
    df,p = example("fixed",False)
    p.missing_strategy = "mean_imputation"
    df["效应 (g)"] *= 1e-6
    df["实际标准误"] *= 1e-6
    out = run_analysis(df,p)
    assert out["result"].k == 7
    text = build_card_from_output(out).to_markdown()
    assert "汇总效应 (g)=0.000" not in text and "e-06" in text
    p.item_ranges = {"实际标准误":[0.,.12e-6]}
    assert run_analysis(df,p)["result"] is None


def test_meta_pairwise_ignores_extra_numeric_columns_but_never_missing_variance():
    df,p = example("fixed",False)
    p.missing_strategy = "pairwise"
    p.meta_cols = {}
    out = run_analysis(df,p)
    assert "仅核对所选研究列" in out["missing_meta"]["description_zh"]
    result = out["result"]
    assert result.k == 7 and result.source_columns["se_col"] == "实际标准误"
    df.loc[1,"实际标准误"] = np.nan
    assert run_analysis(df,p)["result"] is None
