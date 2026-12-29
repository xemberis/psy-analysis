"""Small end-to-end rank-test checks. Large numerical comparisons run in Colab."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest
from scipy.stats import friedmanchisquare

from src.parser.intent_resolver import AnalysisPlan
from src.analysis.runner import run_analysis, snapshot_matches_input
from src.analysis.result_card import build_card_from_output
from src.output.apa_tables import generate_tables_from_card
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import format_result_summary
from src.output.rank_reference import RANK_ANALYSIS_R, DECIMAL_CONTRASTS_R
from src.output.result_tables import result_tables
from src.output.wizard_draft import result_paragraph


@pytest.mark.parametrize("method,label", [
    ("mann_whitney_u","mann_whitney"), ("wilcoxon_signed_rank","wilcoxon"),
    ("kruskal_wallis","kruskal_wallis"), ("friedman","friedman")])
def test_generated_script_runs_real_test_on_selected_columns(tmp_path, method, label):
    frame=pd.DataFrame({"group":["B"]*6+["A"]*6+["C"]*6,
                        "before":np.arange(18.)+1, "after":np.arange(18.)+3,
                        "third":np.arange(18.)+5, "fourth":np.arange(18.)+7})
    if label=="mann_whitney":
        frame=frame.iloc[:12].copy()
    if label=="wilcoxon":
        frame.loc[0,"before"]=3.
    if label=="friedman":
        frame.loc[0,"fourth"]=np.nan
    grouped=label in ("mann_whitney","kruskal_wallis")
    dvs=["before"] if grouped else list(frame)[1:3] if label=="wilcoxon" else list(frame)[1:]
    plan=AnalysisPlan(method,dependent_vars=dvs,independent_vars=["group"] if grouped else [],
                      mc_method="fdr",missing_strategy="pairwise")
    output=run_analysis(frame,plan)
    result=output["result"]
    assert result is not None and result.test_type==label
    path=tmp_path/"scores.csv"
    frame.to_csv(path,index=False)
    scripts=generate_reproducible_code(plan,output,file_name=str(path))
    env={}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(scripts["python"],env)
    actual=env["result"]
    assert actual.test_type==label
    assert actual.statistic==result.statistic and actual.p_value==result.p_value
    assert RANK_ANALYSIS_R in scripts["r"] and "describe()" not in scripts["python"]
    assert label in scripts["r"].split("answer <- ")[-1]
    assert "Unknown" not in format_result_summary(output) and "未知" not in format_result_summary(output)
    if label=="friedman":
        complete=frame[dvs].dropna()
        assert actual.statistic==pytest.approx(friedmanchisquare(*complete.to_numpy().T).statistic)
        assert all(c in scripts["r"] for c in dvs)
        assert result_tables(result)["非参数检验"].iloc[0]["自由度"]==3
        for text in (format_result_summary(output),result_paragraph(output),
                     build_card_from_output({"test_type":label,"result":result}).apa_text):
            assert "χ²(3)" in text and "N = 17" in text and "p < .001" in text
    elif label=="wilcoxon":
        assert DECIMAL_CONTRASTS_R in scripts["r"]
        assert actual.group_stats["检验有效N"].iloc[0]==17
    elif label=="kruskal_wallis":
        assert "FDR-BH" in actual.dunn_p_column
        assert len(generate_tables_from_card({"method":label,"result":result}))==2
        assert snapshot_matches_input(frame,output)
        plan.mc_method="holm"
        assert not snapshot_matches_input(frame,output)


@pytest.mark.parametrize("correction", ["none","fdr","holm","bonferroni"])
def test_adjustment_is_restored_in_export_and_report(correction):
    f=pd.DataFrame({"y":np.arange(60.),"g":np.repeat(["a","b","c"],20)})
    p=AnalysisPlan("kruskal_wallis",["y"],["g"],mc_method=correction)
    output=run_analysis(f,p)
    assert output["result"].dunn_p_column in format_result_summary(output)
    r=generate_reproducible_code(p,output)["r"]
    assert f'adjust="{correction}"' in r
    tables=generate_tables_from_card({"method":"kruskal_wallis","result":output["result"]})
    assert len(tables[1].rows)==3 and output["result"].dunn_p_column in tables[1].note


def test_no_unrelated_column_imputation_for_paired_scores():
    df=pd.DataFrame({"x":["1","2","bad","0","3"],"y":[2.,2.,1.,0.,0.],
                     "unused":[3.,np.nan,2.,1.,1.]})
    plan=AnalysisPlan("wilcoxon",["x","y"],missing_strategy="mean_imputation")
    out=run_analysis(df,plan)
    assert out["missing_meta"]["imputed_cells"]=={"x":1}
    assert out["result"].group_stats.N.iloc[0]==5
    assert df.iloc[2,0]=="bad"
