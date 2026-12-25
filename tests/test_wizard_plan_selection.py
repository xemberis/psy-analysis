"""Use exact selected fields, including labels that a natural-language tokenizer would split."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analysis.runner import AnalysisRegistry
from src.ui.wizard_analysis import build_wizard_plan


@pytest.mark.parametrize("method,dv,iv", [
    ("independent_ttest", ["y"], ["group"]),
    ("one_way_anova", ["y"], ["level"]),
    ("mann_whitney", ["y"], ["group"]),
    ("kruskal_wallis", ["y"], ["level"]),
    ("point_biserial", ["y"], ["group"]),
    ("paired_ttest", ["post", "pre"], []),
    ("pearson_corr", ["y", "x"], []),
    ("partial_corr", ["y", "x", "control"], []),
    ("efa", ["s1", "s2", "s3"], []),
    ("cronbach_alpha", ["s2", "s3"], []),
    ("mediation", ["y"], ["x", "m1", "m2"]),
    ("moderation", ["y"], ["x", "w"]),
    ("chi_square", [], ["group", "level"]),
])
def test_all_recommended_methods_bind_to_real_handlers(method, dv, iv):
    plan = build_wizard_plan(method, dv, iv, confidence=.9)
    assert plan.test_type in AnalysisRegistry
    assert plan.test_type == ("chi_square_independence" if method == "chi_square" else method)
    assert plan.dependent_vars == dv and plan.independent_vars == iv
    assert plan.confidence_level == (.9 if method.endswith("ttest") else .95)


@pytest.mark.parametrize("method,dv,iv", [
    ("paired_ttest", ["same", "same"], []), ("paired_ttest", ["x"], []),
    ("partial_corr", ["x", "y"], []), ("mediation", ["x"], ["y"]),
    ("chi_square", ["x"], ["y"]), ("efa", [], []), ("unknown", ["y"], ["x"]),
])
def test_incomplete_choices_cannot_silently_run_a_different_method(method, dv, iv):
    with pytest.raises(ValueError):
        build_wizard_plan(method, dv, iv)


_SCRIPT = """
import pandas as pd
import streamlit as st
from src.data.inspector import inspect_dataframe
from src.ui.undergrad_wizard import render_undergrad_wizard
st.session_state.setdefault("undergrad_path", "survey")
st.session_state.setdefault("undergrad_wizard_data", {})
st.session_state.setdefault("analysis_history", [])
st.session_state.setdefault("undergrad_step", 4)
st.session_state.setdefault("df", pd.DataFrame({
    "score": [1, 3, 2, 4, 6, 9, 2, 3, 15, 10, 3],
    "score after (2)": [3, 4, 3, 6, 8, 9, 4, 5, 16, 12, 8],
    "unrelated": [1, 3, 5, None, 3, 6, 7, 3, 4, 7, 8],
    "group": ["A"] * 5 + ["B"] * 5 + [None],
    "pass": ["Y", "N"] * 5 + ["Y"],
}))
st.session_state.setdefault("meta", {})
st.session_state.setdefault("file_name", "synthetic.csv")
st.session_state.setdefault("inspector", inspect_dataframe(st.session_state.df))
render_undergrad_wizard()
"""


@pytest.fixture
def wizard(monkeypatch):
    import src.ui.undergrad_wizard as ui
    from src.utils import autosave
    monkeypatch.setattr(autosave, "trigger_autosave", lambda *args, **kwargs: True)
    monkeypatch.setattr(ui, "render_charts", lambda *args, **kwargs: None)
    monkeypatch.setattr(ui, "_render_ai_tutor", lambda *args, **kwargs: None)
    return AppTest.from_string(_SCRIPT, default_timeout=45)


def test_wizard_runs_explicit_group_choice_and_uses_effective_count(wizard):
    at = wizard.run()
    assert not at.exception and not at.button(key="step4_next").disabled
    at.button(key="step4_next").click().run()
    at.selectbox(key="wiz_dv").select("score after (2)")
    at.slider(key="wiz_confidence").set_value(.9)
    at.button(key="step5_run").click().run()
    assert not at.exception and at.session_state["undergrad_step"] == 6
    output = at.session_state["analysis_output"]
    assert output["test_type"] == "independent_ttest"
    assert output["plan"].dependent_vars == ["score after (2)"]
    assert output["plan"].independent_vars == ["group"]
    assert output["result"].confidence_level == .9
    assert output["missing_meta"]["n_after"] == 10
    assert output["result"].n_used == 9
    assert at.session_state["undergrad_wizard_data"]["wizard_results_context"]["sample_size"] == 9
    at.button(key="step6_back").click().run()
    assert at.selectbox(key="wiz_dv").value == "score after (2)"
    assert at.slider(key="wiz_confidence").value == .9


@pytest.mark.parametrize("goal,method", [
    ("检验前后变化", "paired_ttest"), ("检验类别变量关联", "chi_square_independence"),
])
def test_two_column_choices_follow_the_displayed_method_and_order(wizard, goal, method):
    at = wizard.run()
    at.selectbox(key="analysis_goal").select(goal).run()
    at.button(key="step4_next").click().run()
    left = at.selectbox(key=f"wiz_first_{method}").value
    right = at.selectbox(key=f"wiz_second_{method}").value
    assert left != right
    at.button(key="step5_run").click().run()
    assert not at.exception and at.session_state["undergrad_step"] == 6
    plan = at.session_state["plan"]
    assert plan.test_type == method
    assert [*plan.dependent_vars, *plan.independent_vars] == [left, right]


def test_failed_analysis_keeps_original_and_displayed_choices(wizard, monkeypatch):
    import src.ui.undergrad_wizard as ui

    monkeypatch.setattr(ui, "run_analysis", lambda *a: {"errors": [{"severity": "error", "message": "检查失败"}]})
    at = wizard.run()
    at.button(key="step4_next").click().run()
    at.session_state["analysis_output"] = {"snapshot_id": "previous"}
    at.button(key="step5_run").click().run()
    assert not at.exception and at.session_state["undergrad_step"] == 5
    assert at.session_state["analysis_output"] == {"snapshot_id": "previous"}
    assert "检查失败" in at.error[0].value
