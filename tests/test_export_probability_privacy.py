"""Only typed statistical probabilities may be reformatted for export checks."""

from dataclasses import asdict

import pytest

from src.analysis.data_quality import DataQualityReport
from src.ui.export_gate import run_export_gate
from src.utils.privacy_ethics import export_pre_check


def _privacy_reasons(output):
    _, reasons, _ = run_export_gate({"analysis_output": output})
    return [reason for reason in reasons if "PRIVACY_HIGH" in reason]


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize(
    "probability", [0.007153428784752301, 0.13987654321, 0.13800138001]
)
def test_normality_probability_keeps_precision_without_false_id_or_phone(
    restored, probability
):
    quality = DataQualityReport(
        normality_checks={"总分": {"p_value": probability, "test": "Shapiro-Wilk"}}
    )
    report = asdict(quality) if restored else quality
    output = {"data_quality": report}
    before = repr(output)
    assert not _privacy_reasons(output)
    assert repr(output) == before and output["data_quality"] is report
    checks = report["normality_checks"] if restored else report.normality_checks
    assert checks["总分"]["p_value"] is probability


@pytest.mark.parametrize(
    "field, value",
    [
        ("p_value", "0.007153428784752301"),
        ("p_value", 13800138000.0),
        ("p_value", 13800138000),
        ("message", "身份证号 110101199001011234"),
        ("message", "邮箱 sample@example.org"),
        ("message", "密码=synthetic-test"),
    ],
)
def test_sensitive_content_in_same_record_still_blocks(field, value):
    record = {"p_value": 0.007153428784752301, field: value}
    report = DataQualityReport(normality_checks={"总分": record})
    assert _privacy_reasons({"data_quality": report})


def test_other_fields_and_raw_text_still_checked():
    quality = DataQualityReport(
        normality_checks={"总分": {"p_value": 0.007153428784752301}}
    )
    assert _privacy_reasons({"data_quality": quality, "notes": "联系电话13800138000"})
    quality.warnings = ["联系邮箱 sample@example.org"]
    assert _privacy_reasons({"data_quality": quality})
    assert not export_pre_check("0.007153428784752301")["safe"]


def test_word_export_block_does_not_confirm_success(monkeypatch):
    from unittest.mock import MagicMock
    from src.ui import undergrad_wizard as wizard

    ui = MagicMock()
    ui.session_state = {"analysis_output": {"notes": "联系电话13800138000"}}
    ui.checkbox.return_value = False
    ui.button.return_value = True
    ui.columns.return_value = [MagicMock(), MagicMock()]
    for col in ui.columns.return_value:
        col.text_input.side_effect = lambda label, **kwargs: kwargs["value"]
    monkeypatch.setattr(wizard, "st", ui)
    monkeypatch.setattr(wizard, "build_thesis_docx", lambda **kwargs: b"simulated")
    wizard._render_docx_download("方法", "结果", {}, {}, {})
    assert any("PRIVACY_HIGH" in str(c) for c in ui.error.call_args_list)
    assert all("已生成" not in str(c) for c in ui.caption.call_args_list)
    ui.download_button.assert_not_called()
    assert "_docx_bytes" not in ui.session_state
