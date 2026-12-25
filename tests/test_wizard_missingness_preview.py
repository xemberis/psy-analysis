"""The real analyze step previews listwise loss before touching the data."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan


_ROWS = {
    "得分": [1.0, 2.3, 3.2, 4.4, None, 6.4, 7.5, 8.8, 3.8, 8.2],
    "附加列": [10.0, 12.0, None, 14.0, None, 16.0, None, 18.0, 20.0, 22.0],
    "组别": ["A", "A", "A", None, "A", "B", "B", "B", "A", "B"],
}

_WIZARD = f"""
import pandas as pd
import streamlit as st
from src.data.inspector import inspect_dataframe
from src.ui.undergrad_wizard import render_undergrad_wizard

st.session_state.undergrad_path = "survey"
st.session_state.undergrad_step = 5
st.session_state.undergrad_wizard_data = {{"recommended_method": "independent_ttest"}}
st.session_state.df = pd.DataFrame({_ROWS!r})
st.session_state.inspector = inspect_dataframe(st.session_state.df)
render_undergrad_wizard()
"""


def test_step_five_previews_actual_row_loss_before_running(monkeypatch):
    import src.ui.undergrad_wizard as wizard

    def fail_on_run(*args, **kwargs):
        raise AssertionError("Analysis ran before the user clicked")

    monkeypatch.setattr(wizard, "run_analysis", fail_on_run)
    at = AppTest.from_string(_WIZARD, default_timeout=30).run()

    assert not at.exception
    assert at.selectbox(key="wiz_iv").value == "组别"
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["当前数据行数"] == "10"
    assert metrics["预处理排除"] == "3"
    assert metrics["预处理后保留"] == "7"
    assert any("2 行仅因未选中的数值列" in item.value for item in at.warning)
    assert any("不是检验最终的 N" in item.value for item in at.caption)
    assert at.dataframe[0].value.set_index("数值列")["缺失行数"].to_dict() == {
        "附加列": 3,
        "得分": 1,
    }
    original = pd.DataFrame(_ROWS)
    pd.testing.assert_frame_equal(at.session_state.df, original)

    plan = AnalysisPlan("independent_ttest", dependent_vars=["得分"], independent_vars=["组别"])
    output = run_analysis(original, plan)
    assert output["missing_meta"]["n_after"] == int(metrics["预处理后保留"])
    assert output["result"].group_stats["N"].sum() == 6  # Missing group excluded next.
