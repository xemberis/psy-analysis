"""Synthetic integration checks. Large paired fits run in the independent validation notebook."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis import cfa, sem, runner
from src.analysis.result_card import build_card_from_output
from src.parser.intent_resolver import AnalysisPlan

pytest.importorskip("semopy", reason="拟合真实 CFA 与 SEM 需要 semopy 估计器")
FACTORS = {v: [v.lower() + str(i) for i in range(3)] for v in "XMY"}
PATHS = ["M ~ X", "Y ~ M + X"]


def data():
    rng = np.random.default_rng(345)
    x, e, u = rng.normal(size=(3, 320))
    m = .54*x + e
    y = -.48*m + .33*x + u
    return pd.DataFrame({c: w + rng.normal(0, .5, len(w))
                         for w, cols in zip((x, m, y), FACTORS.values()) for c in cols})


def plan(method="sem"):
    return AnalysisPlan(test_type=method, factor_structure=FACTORS,
                        structural_paths=PATHS if method == "sem" else [],
                        n_bootstrap=51, bootstrap_seed=0, confidence_level=.99)


def test_sem_respects_analysis_plan(monkeypatch):
    passed = {}
    def intercept(*args, **kwargs):
        passed.update(kwargs)
        return sem.SEMResult()
    monkeypatch.setattr(sem, "structural_equation_model", intercept)
    runner._run_sem(data(), plan(), {"errors": []})
    assert passed.get("n_bootstrap") == 51
    assert passed.get("bootstrap_seed") == 0
    assert passed.get("confidence") == .99


def test_cfa_studio_structure_works_without_repeating_items():
    out = {"errors": []}
    runner._run_cfa(data(), plan("cfa"), out)
    assert out.get("result") and out["result"].n_items == 9
    assert out["result"].converged is True


def test_failed_solver_excluded_from_every_resample(monkeypatch):
    class Failed:
        names_beta = (["X", "M", "Y"], ["X", "M", "Y"])
        mx_beta = np.ones((3, 3))

        def fit(self, *args, **kwargs):
            return SimpleNamespace(success=False, fun=.01, x=np.ones(3))

    monkeypatch.setattr(sem.semopy, "Model", lambda _: Failed())
    samples = sem._bootstrap_sem_indirect(data(), "model", "MLW", [("X","M","Y")], 11, 0)
    assert samples[("X","M","Y")] == []


def test_tli_above_one_valid_when_chisq_below_df():
    stats = SimpleNamespace(CFI=1., TLI=1.06, RMSEA=0., DoF=9, chi2=4.)
    acc, good, label = cfa._assess_fit(stats, srmr_value=.01)
    assert acc and good and "越界" not in label


def test_no_global_claim_for_saturated_model():
    r = cfa.confirmatory_factor_analysis(data(), {"X": FACTORS["X"]})
    assert r.chi2_df == 0 and "自由度" in r.fit_summary_zh
    card = build_card_from_output({"test_type":"cfa", "result":r})
    assert "自由度" in card.plain_language_summary
    assert "模型拟合可接受" not in card.plain_language_summary
    assert "RMSEA =" not in card.apa_text


def test_sign_is_checked_before_rounding(monkeypatch):
    vals = np.linspace(.00001, .00023, 51).tolist()
    monkeypatch.setattr(sem, "_bootstrap_sem_indirect", lambda *a: {("X","M","Y"): vals})
    table = pd.DataFrame([{"自变量":"X","因变量":"M","B":.0001,"β":.2},
                          {"自变量":"M","因变量":"Y","B":1.,"β":.3}])
    row = sem._compute_indirect_effects(table, FACTORS, clean_df=data(),
                                        model_syntax="model", n_bootstrap=51)[0]
    assert row["显著"] == "✅ 显著" and 0 < row["CI下限"] < .0001
    assert row["间接效应 (a×b)"] == pytest.approx(.0001)


def test_actual_sem_products_and_joint_recovery(monkeypatch, tmp_path):
    import io
    from openpyxl import load_workbook
    from src.output.apa_tables import generate_tables_from_card
    from src.output.code_exporter import generate_reproducible_code
    from src.output.formatter import format_result_summary
    from src.output.html_report import build_analysis_html
    from src.output.interpretation import generate_interpretation
    from src.output.result_tables import analysis_tables, pack_result_tables, unpack_result_tables, excel_tables
    from src.output.wizard_draft import result_paragraph
    frame = data()
    frame["other"] = np.nan
    frame.loc[0,"x0"] = np.nan
    p = plan()
    before = runner._snapshot_prefix(frame, p)
    p.bootstrap_seed = 42
    assert runner._snapshot_prefix(frame, p) != before
    p.bootstrap_seed = 0
    p.n_bootstrap = 50
    assert runner._snapshot_prefix(frame, p) != before
    p.n_bootstrap = 51
    calls = []
    # One known sample series isolates confidence level and active seed from solver noise.
    def sample(clean, desc, obj, triples, B, seed):
        calls.append((len(clean), B, seed))
        return {triple:list(np.linspace(-.55, .01, B)) for triple in triples}
    monkeypatch.setattr(sem, "_bootstrap_sem_indirect", sample)
    out = runner.run_analysis(frame, p)
    assert out["result"] is not None, out["errors"]
    r = out["result"]
    assert calls == [(319, 51, 0)] and r.converged
    row = r.indirect_effects.iloc[0]
    assert row["CI上限"] == pytest.approx(.0072)
    assert row["显著"] == "不显著"
    assert row["间接效应 (a×b)"] == pytest.approx(row["a (X→M)"] * row["b (M→Y)"], abs=1e-12)
    assert r.fit_indices["DoF"] == 24
    assert r.fit_indices["RMSEA 90% CI (UB)"] > 0
    assert r.bootstrap_counts == {"X → M → Y":51}
    for text in (format_result_summary(out), result_paragraph(out), generate_interpretation(out),
                 build_analysis_html(out), build_card_from_output(out).apa_text):
        assert "99%" in text and "非标准化" in text and "51/51" in text
        assert "路径系数" in text and "χ²(24)" in text and "未知结果" not in text
    tables = analysis_tables(out)
    assert {"间接效应","模型拟合","因子载荷","结构路径","解释率"} <= set(tables)
    exported = unpack_result_tables(pack_result_tables(out))
    pd.testing.assert_frame_equal(exported["间接效应"], tables["间接效应"])
    wb = load_workbook(io.BytesIO(excel_tables(tables)), read_only=True)
    values = list(wb["间接效应"].values)
    assert values[1][values[0].index("CI上限")] == pytest.approx(.0072)
    assert values[1][values[0].index("随机种子")] == 0
    wb.close()
    apa = generate_tables_from_card(dict(method="sem", result=r))
    assert {a.title for a in apa} >= {"间接效应","模型拟合","结构路径"}
    file_name = str(tmp_path / "input.csv")
    frame.to_csv(file_name, index=False)
    scripts = generate_reproducible_code(p, file_name=file_name)
    assert all(t in scripts["r"] for t in ("level <- 0.99","set.seed(0)", "B <- 51L","bootstrapLavaan"))
    env = {}
    exec(scripts["python"], env)
    pd.testing.assert_frame_equal(env["res"].indirect_effects, r.indirect_effects)
    assert calls == [(319, 51, 0), (319, 51, 0)]


def test_small_real_bootstrap_handles_units_and_zero_seed():
    # Eleven draws exercise integration only. Numerical validation uses independent paired samples.
    r = sem.structural_equation_model(data(), FACTORS, PATHS, n_bootstrap=11, bootstrap_seed=0)
    assert r.bootstrap_counts == {"X → M → Y":11}
    assert r.indirect_effects.iloc[0]["CI上限"] < 0
    assert r.bootstrap_seed == 0


def test_failed_optimizations_never_report_perfect_fit(monkeypatch):
    def fail(self, *args, **kwargs):
        return SimpleNamespace(success=False, fun=.01, x=np.ones(3))
    monkeypatch.setattr(sem.semopy.Model, "fit", fail)
    for name in ("cfa", "sem"):
        model = runner.run_analysis(data(), plan(name))["result"]
        assert model.converged is False and not model.fit_indices
        assert model.loadings is None and not model.fit_acceptable
        card = build_card_from_output({"test_type":name,"result":model})
        assert "未收敛" in card.apa_text and "RMSEA =" not in card.apa_text


@pytest.mark.parametrize("problem", ["duplicate","missing","collinear","constant","too_few"])
def test_invalid_model_inputs_are_not_silently_refit(problem):
    frame = data()
    spec = {k:list(v) for k,v in FACTORS.items()}
    if problem == "duplicate": spec["M"].append("m2")
    if problem == "missing": del frame["x2"]
    if problem == "collinear": frame["m1"] = frame["x1"] * 3
    if problem == "constant": frame["y2"] = 1
    if problem == "too_few": frame = frame.iloc[:6]
    for result in (cfa.confirmatory_factor_analysis(frame, spec),
                   sem.structural_equation_model(frame, spec, PATHS, n_bootstrap=0)):
        assert result.warnings and not result.fit_indices and result.loadings is None


def test_confidence_limits_obey_tail_probabilities():
    from scipy.stats import ncx2
    for level in (.90,.95,.99):
        a,b = cfa.compute_rmsea_ci(76, 30, 500, level)
        assert ncx2.cdf(76, 30, a*a*30*499) == pytest.approx((1+level)/2)
        assert ncx2.cdf(76, 30, b*b*30*499) == pytest.approx((1-level)/2)


def test_simple_cfa_script_reproduces_only_measured_columns(tmp_path):
    from src.output.code_exporter import generate_reproducible_code
    from src.output.result_tables import analysis_tables
    p = plan("cfa")
    frame = data().assign(unused=np.nan)
    out = runner.run_analysis(frame, p)
    assert out["result"].n_obs == len(frame)
    name = str(tmp_path / "data.csv")
    frame.to_csv(name, index=False)
    scripts = generate_reproducible_code(p, file_name=name)
    env = {}
    exec(scripts["python"], env)
    assert env["res"].chi2 == out["result"].chi2
    assert {"模型拟合","因子载荷","因子协方差"} <= set(analysis_tables(out))
    assert "Y ~" not in scripts["r"]


def test_studio_models_and_bootstrap_controls():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import numpy as np
import pandas as pd
import streamlit as st
from src.ui.analysis_studio import render_structured_modeler
from src.ui.renderers import render_result_table
from src.analysis.runner import run_analysis
rng=np.random.default_rng(81)
x,e,v=rng.normal(size=(3,240))
m=.55*x+e
y=.5*m+v
d=pd.DataFrame({name+str(i):a+rng.normal(size=len(x))*.5 for name,a in zip("xmy",[x,m,y]) for i in range(3)})
p=render_structured_modeler(d)
if p:
    st.code(str((p.test_type,len(p.dependent_vars),p.n_bootstrap,p.bootstrap_seed,p.confidence_level)))
    if p.test_type=='sem':p.n_bootstrap=0
    out=run_analysis(d,p)
    if not out["result"]:st.error(str(out["errors"]))
    else:render_result_table(out["result"])
""",default_timeout=25).run()
    factors = "X: x0,x1,x2\nM: m0,m1,m2\nY: y0,y1,y2"
    group = app.selectbox(key="_studio_group")
    group.select(next(g for g in group.options if "结构方程" in g)).run()
    app.text_area(key="_st_factors_sem").set_value(factors)
    app.text_area(key="_st_sem_paths").set_value("M ~ X\nY ~ M + X")
    app.number_input(key="_st_sem_seed").set_value(0)
    app.number_input(key="_st_boot_n").set_value(77)
    app.select_slider(key="_st_conf").set_value(.99)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception and not app.error
    assert any("('sem', 9, 77, 0, 0.99)" in s.value for s in app.code)
    assert any(v.label == "CFI" for v in app.metric)
    group = app.selectbox(key="_studio_group")
    group.select(next(g for g in group.options if "问卷信度" in g)).run()
    app.selectbox(key="_studio_method_idx").select(5).run()
    app.text_area(key="_st_factors_cfa").set_value(factors)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception and not app.error
    assert any("('cfa', 9," in s.value for s in app.code)
    assert any(v.label == "CFI" for v in app.metric)


def test_invalid_or_ambiguous_text_does_not_fit_a_smaller_model():
    from src.ui.analysis_studio import _checked_factor_structure
    for txt in ("X: x0, x1, x2, x3","X: x0,x1,x2\nX: y0,y1,y2","X x1 x2",""):
        with pytest.raises(ValueError):
            _checked_factor_structure(txt, data().columns)


@pytest.mark.parametrize("method", ["confirmatory_factor_analysis", "structural_equation_model"])
def test_alias_and_old_pairwise_plan_report_actual_rows(method):
    frame = data()
    frame.loc[2, "x0"] = np.inf
    p = plan("cfa" if method.startswith("confirmatory") else "sem")
    p.n_bootstrap = 0
    p.test_type = method
    p.missing_strategy = "pairwise"
    output = runner.run_analysis(frame, p)
    assert output["result"].n_obs == 319
    assert output["missing_strategy"] == "listwise"
    assert output["missing_meta"]["n_after"] == 319
    assert any("完整个案" in e["message"] for e in output["errors"])
    assert len(runner.chart_frame(frame,output)) == 319
