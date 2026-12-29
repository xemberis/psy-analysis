"""Mediation planning, case bootstrap and lookup invariants."""
import numpy as np
import pytest

from src.experiment_design.power_analysis import estimate_mediation_power_mc as simulate
from src.experiment_design.mediation_power import _bootstrap_products, _summary


@pytest.mark.parametrize("options", [
    {"a": 1.2}, {"b": .8, "a": .9, "c_prime": .8}, {"a": np.nan}, {"b": 1},
    {"n": 5}, {"n": 20.5}, {"n_sims": 0}, {"n_boot": 0}, {"n_sims": -1},
    {"alpha": .001, "n_boot": 150}, {"alpha": 1}, {"c_prime": np.inf},
])
def test_invalid_plans_do_not_invent_power(options):
    args = dict(a=.3, b=.3, n=30, n_sims=2, n_boot=49)
    with pytest.raises(ValueError):
        simulate(**(args | options))


def test_joint_bootstrap_matches_pair_of_direct_regressions():
    rng = np.random.default_rng(123)
    x, m, y = rng.standard_normal((3, 30))
    idx = rng.integers(0, 30, (11, 30))
    expected = []
    for row in idx:
        design = np.column_stack([np.ones(30), x[row], m[row]])
        a = np.linalg.lstsq(design[:, :2], m[row], rcond=None)[0][1]
        b = np.linalg.lstsq(design, y[row], rcond=None)[0][2]
        expected.append(a * b)
    np.testing.assert_allclose(_bootstrap_products(x, m, y, idx), expected, atol=1e-12)


def test_seed_and_wilson_bounds_without_huge_bootstrap_allocations():
    args = dict(a=-.3, b=.45, n=20, c_prime=.1, n_sims=5, n_boot=49, seed=8)
    r = simulate(**args)
    assert r == simulate(**args)
    assert r["mc_low"] <= r["power"] <= r["mc_high"]
    assert r["indirect_true"] == -.135
    for hits in (0, 5):
        d = _summary(hits, 5, 49, 20, .3, .3, .05, "test")
        assert 0 <= d["mc_low"] < d["mc_high"] <= 1


def test_colab_lookup_is_exact_and_does_not_call_simulator(monkeypatch):
    from src.experiment_design import mediation_power as mp
    def forbidden(*args, **kwargs):
        raise AssertionError("the interactive planner must not run bootstraps")
    monkeypatch.setattr(mp, "estimate_mediation_power_mc", forbidden)
    case = mp.reference_power(.1 + .2, .30, 150, .05)
    assert case["source"] == "colab" and case["n_sims"] == 10000
    assert .7 < case["power"] < .99
    assert mp.reference_power(.301, .30, 150, .05) is None
    assert mp.reference_power(.3, .30, 151, .05) is None
    assert mp.reference_power(.3, .30, 150, .02) is None


def test_custom_notebook_keeps_exact_request_and_is_self_contained():
    import json
    from src.experiment_design.mediation_power import custom_notebook
    notebook = json.loads(custom_notebook(.27,.41,137,.01))
    code = "".join(notebook["cells"][-1]["source"])
    compile(code, "custom", "exec")
    assert "0.27, 0.41, 137, alpha=0.01" in code
    assert "src." not in code and "import os" not in code and "D:/" not in code


def test_planner_reports_mc_uncertainty_without_local_sampling(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.experiment_design import power_analysis
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected local simulation")
    monkeypatch.setattr(power_analysis, "estimate_mediation_power_mc", forbidden)
    at = AppTest.from_string("""
import streamlit as st
from src.ui.experiment_design_ui import render_experiment_design_ui
st.session_state.setdefault("experiment_engine", None)
render_experiment_design_ui()
""", default_timeout=30).run()
    at.selectbox(key="gp_test_type").select("mediation_mc").run()
    assert not at.exception and any("模拟误差" in item.value for item in at.markdown)
    assert any("Colab 预计算" in item.value for item in at.caption)
    at.number_input(key="gp_mc_n").set_value(137).run()
    assert not at.exception and len(at.get("download_button")) == 1
    assert not any("估计检验力" in item.value for item in at.markdown)


def test_simultaneous_threshold_matches_exact_binomial_inversion():
    from scipy.stats import binomtest
    from src.experiment_design.mediation_power import reference_threshold, reference_power
    for goal,expected_n in ((.80,120),(.90,150)):
        result=reference_threshold(.30,.30,goal)
        assert result["n"]==expected_n and result["tested"]==98
        hit=reference_power(.3,.3,expected_n)
        limit=binomtest(hit['hits'],hit['n_sims'],alternative="greater").proportion_ci(
            1-.05/98,method="exact").low
        assert result["mc_lower"]==pytest.approx(limit,abs=1e-11)
        assert result["mc_lower"]>=goal
        assert reference_power(.3,.3,expected_n-10)["power"]<goal
    assert reference_threshold(.05,.05,.9,.001)["n"] is None
    assert reference_threshold(.285,.3,.9) is None
    with pytest.raises(ValueError):
        reference_threshold(.30,.30,1.)


def test_full_grid_metadata_and_registered_offline_reference():
    from src.experiment_design.mediation_power import _reference,reference_power
    table=_reference()
    assert table["sims"]==10000 and table["boot"]==20001
    assert table["tails_checked"]==180 and len(table["records"])==98
    for n,hits in [(100,7014),(110,7601),(120,8134),(150,9115)]:
        assert reference_power(.3,.3,n)["hits"]==hits
    assert reference_power(.9,.9,1000,.001)["hits"]==10000
    assert reference_power(.05,.05,30,.001)["hits"] is not None


def test_special_level_available_for_matching_mediation_table():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_string("""
import streamlit as st
import pandas as pd
import numpy as np
from src.ui.analysis_studio import render_structured_modeler
frame=pd.DataFrame(np.random.default_rng(6).normal(size=(31,3)),columns=["Y","X","M"])
p=render_structured_modeler(frame)
if p:
    st.code(str((p.confidence_level,p.bootstrap_method,p.n_bootstrap)))
""",default_timeout=20).run()
    family=at.selectbox(key="_studio_group")
    family.select(next(v for v in family.options if "中介与调节" in v)).run()
    at.select_slider(key="_st_conf").set_value(.999)
    at.selectbox(key="_st_boot_method").select("percentile")
    at.number_input(key="_st_boot_n").set_value(20001)
    at.button(key="_studio_run_btn").click().run()
    assert not at.exception and any("0.999, 'percentile', 20001" in v.value for v in at.code)
