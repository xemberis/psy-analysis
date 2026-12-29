"""Repeated measures. Test numeric targets, real application routing and both download paths."""

import io
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.anova import repeated_measures_anova, repeated_inference
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.apa_tables import anova_result_table
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import _format_anova
from src.output.interpretation import generate_interpretation
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan

from scipy.linalg import hadamard
from src.output.apa_tables import generate_tables_from_card
from src.output.result_tables import result_tables

NAMES = ["dv", "time", "_subject", 'post "x"']


def data(offset=0):
    h = hadamard(8)
    x = h[:,1:5]*[1., 1., 1., 10.]
    noise = x-x.mean(1, keepdims=True)
    shift = np.sqrt(3.25*np.square(noise).sum()/21*3/16)
    return pd.DataFrame(x+[-shift, 0, 0, shift]+offset*h[:,5:6], columns=NAMES)


@pytest.mark.parametrize("method", ["repeated_anova", "repeated_measures_anova", "rm_anova"])
def test_corrected_inference_drives_all_reports(method):
    plan = AnalysisPlan(method, NAMES, confidence_level=.99, n_bootstrap=199, bootstrap_seed=17)
    out = run_analysis(data(), plan)
    assert plan.test_type == method
    r = out["result"]
    assert r.n_subjects == 8
    assert r.table.iloc[0]["F"] == pytest.approx(3.25)
    assert r.table.iloc[0]["p"] == pytest.approx(.0422502431232032)
    assert r.sphericity["p_gg"] == pytest.approx(.111449232560772)
    assert r.assumption_sphericity["passed"] is False
    assert r.effect_size == pytest.approx(.25827814569536)
    assert r.bootstrap_valid == 199
    assert r.confidence_level == .99
    card = build_card_from_output(out)
    for text in (card.apa_text, _format_anova(r), generate_interpretation(out)):
        assert "Greenhouse-Geisser" in text and "0.1114" in text and "99% CI" in text
        assert "0.0423" not in text
    assert "未发现" in card.plain_language_summary and len(card.effect_sizes) == 2
    assert card.provenance["within_settings"]["bootstrap_seed"] == 17
    report = generate_tables_from_card({"method_id": method, "result": r})[0]
    assert "ηG² 99% CI" in report.columns and "Greenhouse-Geisser" in report.note
    assert float(report.rows[0]["p"]) == .1114
    assert result_tables(r)["重复测量报告"].iloc[0]["报告 p"] == pytest.approx(.11144923256)
    changed = run_analysis(data(200), plan)["result"]
    assert changed.table.iloc[0]["F"] == pytest.approx(3.25)
    assert changed.ci_upper < r.ci_lower


@pytest.mark.parametrize("policy", ["pairwise", "listwise", "mean_imputation", "drop_column"])
@pytest.mark.parametrize("lang", ["r", "python"])
def test_downloads_and_paper_zip(tmp_path, monkeypatch, policy, lang):
    monkeypatch.chdir(tmp_path)
    d = data()
    d["aux"] = 1.
    d.loc[0, "aux"] = np.nan
    d.loc[4, "dv"] = np.nan
    if policy == "mean_imputation":
        d.loc[3, NAMES[-1]] = 999
    plan = AnalysisPlan("rm_anova", NAMES, missing_strategy=policy, confidence_level=.99,
                        n_bootstrap=199, bootstrap_seed=73, item_ranges={NAMES[-1]: (-20,20)})
    out = run_analysis(d, plan)
    r = out["result"]
    assert r.n_subjects == {"listwise": 6, "pairwise": 7, "mean_imputation": 8, "drop_column": 7}[policy]
    d.to_csv("data.csv", index=False)
    code = generate_reproducible_code(plan, out)[lang]
    assert "src.analysis" not in code
    if policy == "mean_imputation":
        card = build_card_from_output(out)
        assert card.provenance["within_settings"]["item_ranges"][NAMES[-1]] == [-20,20]
        paper = PaperDraftBundle(title="Study", source="test", sections={
            "results": PaperSection(name="results", markdown="results", source="test")})
        bundle = ResearchDeliverableBundle(project_id="test", title="Study", paper_bundle=paper,
                                           analysis_cards=[asdict(card)])
        with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as z:
            filename = "reproduce/analysis." + ("py" if lang == "python" else "R")
            assert z.read(filename).decode() == code
    if lang == "python":
        scope = {}
        exec(compile(code, "<download>", "exec"), scope)
        answer = scope["answer"].iloc[0]
    else:
        exe = shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path = tmp_path / "check.R"
        path.write_text(code + '\nwrite.csv(answer,"main.csv",row.names=FALSE)\n', encoding="utf8")
        subprocess.run([exe, "--vanilla", str(path)], cwd=tmp_path, check=True, timeout=30)
        answer = pd.read_csv("main.csv").iloc[0]
    assert answer["n"] == r.n_subjects and answer["valid"] == r.bootstrap_valid
    np.testing.assert_allclose(answer[["report_df1","report_df2","report_p"]], repeated_inference(r), atol=1e-10)
    np.testing.assert_allclose(answer[["eta_g","lower","upper"]], [r.effect_size, r.ci_lower, r.ci_upper], atol=1e-10)
    assert answer["sphericity_p"] == pytest.approx(r.sphericity["p"], abs=1e-10)


def test_two_conditions_and_zero_effect():
    d = pd.DataFrame({"dv": [0.,1.,2.,3.], "time": [3.,2.,1.,0.]})
    out = run_analysis(d, AnalysisPlan("repeated_anova", ["dv","time"], n_bootstrap=0))
    r = out["result"]
    assert r.sphericity is None and r.effect_size_ci is None
    assert r.table.iloc[0]["F"] == 0 and r.table.iloc[0]["p"] == 1
    assert "0.000" in build_card_from_output(out).apa_text
    d["time"] += 3
    t = stats.ttest_rel(d.dv, d.time)
    r = repeated_measures_anova(d, ["dv","time"])
    assert r.table.iloc[0]["F"] == pytest.approx(t.statistic**2)
    assert r.table.iloc[0]["p"] == pytest.approx(t.pvalue)


def test_singular_sphericity_uses_gg_and_no_false_pass():
    d = data().iloc[:3]
    out = run_analysis(d, AnalysisPlan("repeated_anova", NAMES, n_bootstrap=0))
    r = out["result"]
    assert r.sphericity["passed"] is None and r.assumption_sphericity is None
    assert r.corrected_table is not None
    assert "无法检验球形性" in build_card_from_output(out).apa_text


def test_bad_columns_repeated_ids_and_undefined_error():
    d = data()
    for columns in ([NAMES[0]]*2, NAMES + ["missing"]):
        with pytest.raises(ValueError):
            repeated_measures_anova(d, columns)
    for ids in ([0]*8, list(range(7))+[" "]):
        with pytest.raises(ValueError):
            repeated_measures_anova(d.assign(id=ids), NAMES, "id")
    with pytest.raises(ValueError):
        repeated_measures_anova(d, NAMES, "absent")
    with pytest.raises(ValueError):
        repeated_measures_anova(pd.DataFrame({"t1": [0,1,2], "t2": [2,3,4]}), ["t1","t2"])
