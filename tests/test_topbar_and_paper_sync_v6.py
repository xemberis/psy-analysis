# -*- coding: utf-8 -*-
"""Batch 3: 全局本硕双模式与统一工作区→论文写作同步测试。"""
import pandas as pd

from src.analysis.ttest import independent_ttest
from src.paper_writer.workspace_sync import sync_workspace_to_paper_engine
from src.ui.state_keys import ANALYSIS_CARDS_KEY


def test_sync_workspace_to_paper_engine_transfers_metadata_and_cards():
    df = pd.DataFrame({
        "group": ["A"] * 10 + ["B"] * 10,
        "score": [10, 12, 11, 13, 12, 11, 10, 14, 12, 11, 20, 21, 19, 22, 20, 23, 21, 20, 22, 19],
    })
    ttest_res = independent_ttest(df, "score", "group")
    state = {
        "df": df,
        "undergrad_wizard_data": {
            "title": "正念训练对焦虑的影响",
            "research_q": "正念训练是否显著降低焦虑水平？",
            "hypothesis": "实验组焦虑显著低于控制组。",
        },
        "analysis_output": {
            "test_type": "independent_ttest",
            "test_name_zh": "独立样本t检验",
            "result": ttest_res,
            "snapshot_id": "snap_001",
        },
    }

    counts = sync_workspace_to_paper_engine(state)
    assert counts["fields_updated"] >= 4
    assert counts["analyses_synced"] == 1

    engine = state["paper_engine"]
    assert engine.state.topic == "正念训练对焦虑的影响"
    assert engine.state.participants_n == 20
    assert "independent_ttest" in engine.state.analysis_results
    assert len(state[ANALYSIS_CARDS_KEY]) == 1
    assert state[ANALYSIS_CARDS_KEY][0].method_id == "independent_ttest"
