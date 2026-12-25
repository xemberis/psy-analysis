# -*- coding: utf-8 -*-
"""Batch 2: JASP/jamovi 统计实验室结构解析与目录完整性测试。"""
from src.ui.analysis_studio import STUDIO_METHOD_GROUPS, parse_factor_structure_text


def test_parse_factor_structure_text_handles_cn_and_en_separators():
    text = "自尊: SE1, SE2, SE3\n焦虑：ANX1，ANX2 + ANX3\n无效行\n缺失: NOPE1"
    cols = ["SE1", "SE2", "SE3", "ANX1", "ANX2", "ANX3"]
    parsed = parse_factor_structure_text(text, cols)
    assert parsed == {
        "自尊": ["SE1", "SE2", "SE3"],
        "焦虑": ["ANX1", "ANX2", "ANX3"],
    }


def test_studio_method_groups_cover_undergrad_and_grad_families():
    all_ids = {m[0] for group in STUDIO_METHOD_GROUPS.values() for m in group}
    for required in (
        "descriptive", "independent_ttest", "one_way_anova", "pearson_corr",
        "multiple_regression", "cronbach_alpha", "efa", "cfa", "sem", "hlm",
        "mediation", "serial_mediation", "moderation", "moderated_mediation",
        "common_method_bias", "measurement_invariance", "meta_analysis", "clpm", "lgcm",
    ):
        assert required in all_ids, f"统计实验室缺少方法：{required}"
