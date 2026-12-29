"""Mixed ANOVA. Test numeric targets, real application routing and both download paths."""

import io
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.analysis.anova import mixed_anova
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis, chart_frame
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

COLS = ["dv", "time", "post 3", 'final "4"']
GROUP = "study group"
ID = "ID custom"
WAVE = "wave:label"
Y = "O'Brien"


def data():
    h = hadamard(8)
    z = h[:, 1:5].astype(float) + 3*h[:, 5:6]
    d = pd.DataFrame(np.vstack([z, z+[-6.,-2.,2.,6.]]), columns=COLS)
    d[ID] = np.arange(1,17)
    d[GROUP] = ["A"]*8+["B"]*8
    return d


def setup(long, policy="pairwise"):
    d = data()
    dv, iv, subject = COLS, [GROUP], None
    if long:
        d = d.melt(id_vars=[ID, GROUP], var_name=WAVE, value_name=Y)
        dv, iv, subject = [Y], [GROUP,WAVE], ID
    return d, AnalysisPlan("mixed_anova", dv, iv, grouping_var=subject, confidence_level=.99,
                           n_bootstrap=199, bootstrap_seed=17, missing_strategy=policy,
                           item_ranges={dv[-1]: (-20,20)})


@pytest.mark.parametrize("long", [True,False])
def test_mixed_interaction_and_pooled_covariance(long):
    d, plan = setup(long)
    old = d.copy()
    out = run_analysis(d, plan)
    r = out["result"]
    pd.testing.assert_frame_equal(old,d)
    assert r.n_subjects == 16
    assert len(chart_frame(d, out)) == len(d)
    assert r.sphericity["W"] == pytest.approx(1)
    assert r.sphericity["eps_gg"] == pytest.approx(1)
    assert r.sphericity["passed"] and r.corrected_table is None
    assert r.table.iloc[0]["p"] == 1
    assert r.table.iloc[2]["F"] == pytest.approx(280/3)
    assert r.table.iloc[2]["报告p"] == pytest.approx(1.304923843716874e-18, abs=1e-25)
    assert r.effect_size == pytest.approx(20/23)
    assert r.effect_size_ci and r.confidence_level == .99
    assert len(r.post_hoc) == 4
    np.testing.assert_allclose(r.post_hoc["均值差"], [6,2,-2,-6])
    np.testing.assert_allclose(r.post_hoc["p (校正)"], np.minimum(r.post_hoc["p"]*4, 1))
    card = build_card_from_output(out)
    for text in (card.apa_text, _format_anova(r), generate_interpretation(out)):
        assert "交互效应显著" in text and "0.870" in text
        assert "99% CI" in text and "Bonferroni" in text
    assert len(card.effect_sizes) == 3
    table = generate_tables_from_card({"method_id":"mixed_anova","result":r})[0]
    assert len(table.rows) == 3 and table.rows[2]["ηp²"] == "0.870"
    assert result_tables(r)["混合设计样本记录"].iloc[0]["计划比较数"] == 4


@pytest.mark.parametrize("long", [True, False])
@pytest.mark.parametrize("policy", ["listwise","mean_imputation","pairwise","drop_column"])
@pytest.mark.parametrize("lang", ["python","r"])
def test_mixed_exports(tmp_path, monkeypatch, long, policy, lang):
    monkeypatch.chdir(tmp_path)
    d, plan = setup(long, policy)
    d["aux"] = 0.
    d.loc[0,"aux"] = np.nan
    d.loc[1, Y if long else COLS[0]] = np.nan
    d.loc[51 if long else 3, Y if long else COLS[-1]] = 999 if policy == "mean_imputation" else 2
    out = run_analysis(d, plan)
    r = out["result"]
    assert r.n_subjects == {"listwise":14,"mean_imputation":16,"pairwise":15,"drop_column":15}[policy]
    assert len(chart_frame(d, out)) == (4 if long else 1)*r.n_subjects
    card = build_card_from_output(out)
    assert card.provenance["mixed_settings"]["grouping_var"] == (ID if long else None)
    d.to_csv("data.csv",index=False)
    code = generate_reproducible_code(plan,out)[lang]
    assert "src.analysis" not in code
    if policy == "mean_imputation":
        paper = PaperDraftBundle(title="Study", source="test", sections={
            "results": PaperSection(name="results", markdown="results", source="test")})
        bundle = ResearchDeliverableBundle(project_id="test", title="Study", paper_bundle=paper,
                                           analysis_cards=[asdict(card)])
        with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as z:
            filename = "reproduce/analysis." + ("py" if lang == "python" else "R")
            assert z.read(filename).decode() == code
    if lang == "python":
        state = {}
        exec(compile(code,"<download>","exec"),state)
        a,b = state["answer"], state["pairs"]
    else:
        exe = shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path = tmp_path/"check.R"
        path.write_text(code+'\nwrite.csv(answer,"main.csv",row.names=FALSE)\n'
                            'write.csv(pairs,"pairs.csv",row.names=FALSE)\n',encoding="utf8")
        subprocess.run([exe,"--vanilla",str(path)], cwd=tmp_path, check=True, timeout=30)
        a,b = pd.read_csv("main.csv"),pd.read_csv("pairs.csv")
    assert a["term"].tolist() == ["between","within","interaction"]
    for key,col in (("f","F"),("report_p","报告p"),("report_df1","报告df1"),("report_df2","报告df2"),
                    ("eta","ηp²"),("lower","区间下限"),("upper","区间上限"),("valid","有效重抽")):
        np.testing.assert_allclose(a[key],r.table[col],atol=1e-10)
    for key,col in (("diff","均值差"),("t","T"),("df","df"),("bonf","p (校正)"),("d","Cohen's d")):
        np.testing.assert_allclose(b[key],r.post_hoc[col],atol=1e-10)


def test_gg_changes_interaction_decision_only_when_required():
    h = hadamard(8)
    z = h[:,1:5]*[1.,1.,1.,10.]+3*h[:,5:6]
    error = z-z.mean(1,keepdims=True)
    scale = np.sqrt(3.1*np.square(error).sum()/42*3/16)
    shift = np.array([-scale,0,0,scale])
    d = pd.DataFrame(np.vstack((z+shift,z-shift)),columns=COLS)
    d[GROUP] = ["a"]*8+["b"]*8
    r = mixed_anova(d,COLS,None,None,GROUP)
    assert r.table.iloc[2]["p"] < .05 < r.table.iloc[2]["报告p"]
    assert r.table.iloc[0]["报告df2"] == 14
    assert r.post_hoc is None and len(r.corrected_table) == 2


def test_incomplete_or_ambiguous_layout_is_not_pooled():
    d, plan = setup(True)
    bad = pd.concat([d,d.iloc[:1]],ignore_index=True)
    assert run_analysis(bad,plan)["result"] is None
    d.loc[0,GROUP] = "B"
    with pytest.raises(ValueError):
        mixed_anova(d,Y,WAVE,ID,GROUP)
    d, plan = setup(True)
    d.loc[d[WAVE] == COLS[-1],Y] = np.nan
    assert run_analysis(d,plan)["result"] is None
    d, plan = setup(False)
    d[ID] = "same"
    with pytest.raises(ValueError):
        mixed_anova(d,COLS,None,ID,GROUP)
