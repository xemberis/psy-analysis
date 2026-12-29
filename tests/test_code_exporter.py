# -*- coding: utf-8 -*-
"""Batch 2: jamovi / JASP Syntax Mode 可复现代码生成器测试。"""
from types import SimpleNamespace
import zipfile
import io

import pytest

from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle


@pytest.mark.parametrize("method,expected_r,expected_py", [
    ("descriptive", "Describe(", "describe()"),
    ("independent_ttest", 'answer <- t_contrast(df, "independent"', "answer = t_contrast(df, 'independent'"),
    ("paired_ttest", 'answer <- t_contrast(df, "paired"', "answer = t_contrast(df, 'paired'"),
    ("one_way_anova", "res <- one_factor(data,", "answer, post_hoc = one_factor(data,"),
    ("welch_anova", "welch=TRUE", "welch=True"),
    ("pearson_corr", "answer <- correlation_pairs(", "correlation_audit_rows(result)"),
    ("multiple_regression", "lm(", "sm.OLS("),
    ("cronbach_alpha", "Alpha(", "pg.cronbach_alpha("),
    ("cfa", "lavaan", "semopy"),
    ("sem", "sem(model", "semopy"),
    ("mediation", "PROCESS(", "mediation_analysis("),
    ("serial_mediation", 'med.type = "serial"', "serial_mediation_analysis("),
    ("moderated_mediation", "PROCESS(", "moderated_mediation_analysis("),
    ("hlm", "lmer(", "MixedLM.from_formula("),
    ("meta_analysis", "metafor", "run_meta_analysis("),
    ("common_method_bias", "eigen(cor(", "common_method_bias("),
])
def test_generate_reproducible_code_covers_all_major_methods(method, expected_r, expected_py):
    plan = SimpleNamespace(
        test_type=method,
        dependent_vars=["Y1", "Y2"],
        independent_vars=["X1", "M1", "W1"],
        grouping_var="Group",
        covariates=["Age"],
        scale_items=["Q1", "Q2", "Q3"],
        confidence_level=0.95,
        missing_strategy="listwise",
        factor_structure={"F1": ["Q1", "Q2", "Q3"], "F2": ["Q4", "Q5", "Q6"]},
        structural_paths=["F2 ~ F1"],
        process_model="model7",
        n_bootstrap=1000,
        bootstrap_seed=42,
    )
    bundle = generate_reproducible_code(plan, file_name="study.csv")
    assert set(bundle.keys()) == {"r", "python"}
    assert expected_r in bundle["r"]
    assert expected_py in bundle["python"]
    assert "study.csv" in bundle["r"]
    assert "study.csv" in bundle["python"]


def test_full_deliverable_zip_embeds_reproducible_scripts():
    paper = PaperDraftBundle(
        title="复现测试",
        source="test",
        sections={"results": PaperSection(name="结果", markdown="t = 2.50, p = .015", source="test")},
    )
    bundle = ResearchDeliverableBundle(
        project_id="p_repro",
        title="复现测试",
        paper_bundle=paper,
        analysis_cards=[{
            "method_id": "independent_ttest",
            "variables": {"dependent": ["Score"], "independent": ["Group"]},
            "apa_text": "t(48) = 2.50, p = .015",
        }],
    )
    raw = build_deliverable_zip(bundle, mode="full")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = zf.namelist()
        assert "reproduce/analysis.R" in names
        assert "reproduce/analysis.py" in names
        assert 'answer <- t_contrast(df, "independent"' in zf.read("reproduce/analysis.R").decode("utf-8")
