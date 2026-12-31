"""用合成数据读回 CSV、工作簿和课程作业包，核对同一分析的记录。"""

import csv
import io
import json
from unittest.mock import MagicMock
from zipfile import ZipFile

import pandas as pd
import pytest
from openpyxl import load_workbook

from src.analysis.runner import run_analysis, snapshot_matches_input
from src.output.html_report import build_analysis_html
from src.output.result_tables import analysis_tables, csv_tables, excel_tables
from src.parser.intent_resolver import AnalysisPlan
from src.ui import app_pages_text, renderers


def _sample():
    frame = pd.DataFrame({
        "=题一": [1, 2, 4, 3, 999, 3, 2, 1],
        "题二": [3, 5, 4, 4, 2, 1, 5, 3],
        "题三": [6, 5, 3, 4, 6, 3, 2, 1],
        "private": ["not-for-summary"] * 8,
    })
    plan = AnalysisPlan(
        "pearson_corr", dependent_vars=["=题一", "题二", "题三"],
        missing_strategy="mean_imputation", item_ranges={"=题一": (1, 5)},
        raw_request="private-user-input",
    )
    return frame, run_analysis(frame, plan)


def test_excel_button_exports_the_same_snapshot_and_tables_as_csv_and_html(monkeypatch):
    frame, output = _sample()
    before = frame.copy()
    fake = MagicMock()
    monkeypatch.setattr(renderers, "st", fake)
    renderers.export_csv(output)
    renderers.export_excel(output)
    csv_args, excel_args = (call.kwargs for call in fake.download_button.call_args_list)
    assert csv_args["file_name"].endswith(".csv") and excel_args["file_name"].endswith(".xlsx")
    text = csv_args["data"].decode("utf-8-sig")
    html = build_analysis_html(output)
    book = load_workbook(io.BytesIO(excel_args["data"]))
    assert book.sheetnames == list(analysis_tables(output))
    assert book["分析记录"]["A2"].value == output["snapshot_id"]
    assert output["snapshot_id"] in text and output["snapshot_id"] in html
    assert book["逐列插补记录"]["C2"].value == 1
    pairs = book["逐对相关结果"]
    assert pairs.max_row == 4 and pairs.freeze_panes == "A2" and pairs.auto_filter.ref
    assert pairs["A2"].value == "=题一" and pairs["A2"].data_type == "s"
    assert pairs["C2"].value == 8 and pairs["C2"].data_type == "n"
    assert pairs["D2"].value == pytest.approx(output["result"].corr_matrix.iloc[0, 1])
    assert "'=题一" in text
    assert "显著性标记（Holm 校正）" in html and "显著性标记（Holm 校正）" in text
    assert book["原始 p 矩阵（未校正）"]["C2"].value == pytest.approx(output["result"].p_matrix.iloc[0, 1])
    for sheet in book:
        for row in sheet:
            assert all(cell.data_type != "f" for cell in row)
            assert not any("not-for-summary" in str(cell.value) for cell in row)
    assert "not-for-summary" not in text + html and "private-user-input" not in text + html
    pd.testing.assert_frame_equal(frame, before)


def test_csv_protects_headers_index_and_text_cells_but_preserves_negative_numbers():
    frame = pd.DataFrame({"=header": [" \t+input", "quoted,\nline"], "num": [-1.5, 3]}, index=["@index", "-id"])
    data = csv_tables({"example": frame}, sections=False).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(data)))
    assert rows[0] == ["行标签", "'=header", "num"]
    assert rows[1] == ["'@index", "' \t+input", "-1.5"]
    assert rows[2][1] == "quoted,\nline"
    sheet = load_workbook(io.BytesIO(excel_tables({"样例": frame}))).active
    assert sheet["C2"].value == -1.5
    assert sheet["B1"].data_type == "s" and sheet["B1"].value == "=header"


@pytest.mark.parametrize("plan, section", [
    (AnalysisPlan("independent_ttest", ["y"], ["g"]), "t 检验结果"),
    (AnalysisPlan("mann_whitney", ["y"], ["g"]), "非参数检验"),
    (AnalysisPlan("one_way_anova", ["y"], ["g"]), "方差分析表"),
    (AnalysisPlan("linear_regression", ["y"], ["x"]), "回归系数"),
])
def test_core_tables_present_in_both_formats(plan, section):
    frame = pd.DataFrame({
        "x": [1, 5, 3, 4, 7, 8, 9, 7, 5, 1, 4, 3],
        "y": [2, 3, 5, 4, 1, 5, 4, 3, 8, 5, 9, 2],
        "g": ["A", "B"] * 6,
    })
    output = run_analysis(frame, plan)
    tables = analysis_tables(output)
    assert section in tables and section in build_analysis_html(output)
    assert section in load_workbook(io.BytesIO(excel_tables(tables))).sheetnames


def test_failed_and_incomplete_results_cannot_export_empty_or_misleading_files():
    with pytest.raises(ValueError, match="未完成"):
        analysis_tables({"errors": [{"severity": "error"}]})
    with pytest.raises(ValueError, match="未保存"):
        analysis_tables({"result": object()})
    tables = analysis_tables({"test_type": "unknown", "descriptive": pd.DataFrame({"n": [4]})})
    assert "仅含描述" in tables["分析记录"]["导出范围"].iat[0]


def test_point_biserial_labels_are_not_reported_as_holm():
    from src.analysis.correlation import point_biserial_corr

    frame = pd.DataFrame({"response": [1, 2, 3, 4, 6, 7], "group": ["a", "b"] * 3})
    result = point_biserial_corr(frame, "response", "group")
    tables = analysis_tables({"test_type": "point_biserial", "result": result})
    text = csv_tables(tables).decode("utf-8-sig")
    assert "显著性标记（未校正）" in text and "Holm" not in text


def test_snapshot_matrices_remain_machine_readable_after_an_interrupted_replacement(tmp_path, monkeypatch):
    from src.analysis.runner import export_snapshot
    from src.utils import project_manager

    _, output = _sample()
    output["result"].p_matrix.iat[0, 1] = float("nan")
    output["result"].corr_matrix.iat[1, 0] = float("inf")
    path = tmp_path / "reports" / "saved.json"
    export_snapshot(output, str(path))
    saved_bytes = path.read_bytes()
    result = json.loads(saved_bytes, parse_constant=lambda value: pytest.fail(value))["result"]
    assert result["p_matrix"]["data"][0][1] is None
    assert result["corr_matrix"]["data"][1][0] is None
    assert result["n_matrix"]["columns"] == result["n_matrix"]["index"] == ["=题一", "题二", "题三"]
    assert result["n_matrix"]["data"][0][1] == 8

    def fail_replace(*_):
        raise PermissionError("simulated file in use")

    monkeypatch.setattr(project_manager.os, "replace", fail_replace)
    output["snapshot_id"] = "snap_other"
    with pytest.raises(PermissionError):
        export_snapshot(output, str(path))
    assert path.read_bytes() == saved_bytes
    assert list(path.parent.iterdir()) == [path]


def test_workspace_snapshot_identifier_cannot_redirect_the_default_save(tmp_path, monkeypatch):
    from src.analysis.runner import export_snapshot

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="编号无效"):
        export_snapshot({"snapshot_id": "../outside"})
    assert list(tmp_path.iterdir()) == []


def test_mixed_source_or_mutated_plan_never_produces_a_package(monkeypatch):
    frame, output = _sample()
    ui = MagicMock()
    ui.session_state = {}
    monkeypatch.setattr(app_pages_text, "st", ui)
    assert snapshot_matches_input(frame, output)
    changed = frame.copy()
    changed.iloc[-1, 1] = -1
    app_pages_text._build_homework_package(output, changed)
    output["plan"].missing_strategy = "listwise"
    app_pages_text._build_homework_package(output, frame)
    assert ui.warning.call_count == 2
    ui.download_button.assert_not_called()


def test_zip_matches_archived_settings_and_reports_counts_without_exposing_contact_text(tmp_path, monkeypatch):
    from src.analysis.runner import analysis_record_settings
    from src.utils import archive_manager
    from src.output import formatter

    monkeypatch.setattr(archive_manager, "ARCHIVE_ROOT", tmp_path / "archive")
    ui = MagicMock()
    ui.session_state = {"output_language": "zh"}
    monkeypatch.setattr(app_pages_text, "st", ui)
    note = "请联系 13800138000"
    monkeypatch.setattr(formatter, "build_apa7_report", lambda output: note)
    frame = pd.DataFrame({
        "score": list(range(12)), "group": ["A"] * 5 + ["B"] * 6 + [None],
        "unrelated": [None] + [2] * 11, "memo": pd.Categorical([note] * 12),
    })
    plan = AnalysisPlan("independent_ttest", dependent_vars=["score"], independent_vars=["group"],
                        confidence_level=.9, raw_request="private-prompt", items_text="private-items")
    output = run_analysis(frame, plan)
    stored = archive_manager.archive_analysis(
        frame, output, note, analysis_record_settings(output), tag=note, file_name="13800138000.csv",
    )
    record = archive_manager.load_archive(stored["archive_id"])["params"]
    assert "13800138000" not in str(record) and "13800138000" not in stored["path"]
    app_pages_text._build_homework_package(output, frame, tag=note)
    with ZipFile(ui.download_button.call_args.kwargs["data"]) as package:
        for filename in package.namelist():
            payload = package.read(filename)
            assert not any(secret in payload for secret in (b"13800138000", b"private-prompt", b"private-items"))
        params = json.loads(package.read("params.json"))
        assert all(params[key] == value for key, value in record["params"].items())
        assert params["confidence_level"] == .9
        assert params["missing_meta"]["original_n"] == 12
        assert params["missing_meta"]["n_after"] == 11
        assert params["sample_record"]["实际使用"] == 10
        assert params["sample_record"]["缺少分组"] == 1
        assert params["privacy_redaction"]["redacted_report_matches"] == {"phone": 1}
        assert params["privacy_redaction"]["redacted_content_matches"] == {"memo:phone": 12}


@pytest.mark.parametrize("language", ["zh", "en"])
def test_zip_uses_saved_plan_and_valid_utf8_csv_with_original_preprocessing_counts(monkeypatch, language):
    frame, output = _sample()
    ui = MagicMock()
    ui.session_state = {"plan": AnalysisPlan("descriptive"), "output_language": language}
    monkeypatch.setattr(app_pages_text, "st", ui)
    app_pages_text._build_homework_package(output, frame)
    with ZipFile(ui.download_button.call_args.kwargs["data"]) as archive:
        params = json.loads(archive.read("params.json"))
        assert params["test_type"] == "pearson_corr"
        assert params["missing_meta"]["oob_intercepted"]["=题一"] == 1
        assert params["missing_strategy"] == "mean_imputation"
        assert "private-user-input" not in str(params)
        assert archive.read("data.csv").startswith(b"\xef\xbb\xbf")
        data = pd.read_csv(io.BytesIO(archive.read("data.csv")))
        assert data["'=题一"].iloc[4] == 999
        report = archive.read("report.md").decode()
        assert output["snapshot_id"] == params["snapshot_id"] and output["snapshot_id"] in report
        assert "Spearman" not in report
        assert "Pearson" in report


def test_csv_tables_neutralizes_bom_tab_and_fullwidth_formula_cells():
    frame = pd.DataFrame(
        {
            "\ufeff=CMD()": ["\t+1", "\r-2", "\n@risk"],
            "＝SUM(A1)": ["＋3", "－4", "＠host"],
            "num": [-1.5, 0, 2.5],
        }
    )
    data = csv_tables({"check": frame}, sections=False).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(data)))
    assert rows[0] == ["'\ufeff=CMD()", "'＝SUM(A1)", "num"]
    assert rows[1] == ["'\t+1", "'＋3", "-1.5"]
    assert rows[2] == ["'\r-2", "'－4", "0.0"]
    assert rows[3] == ["'\n@risk", "'＠host", "2.5"]


def test_load_snapshot_rejects_zip_bomb_and_encrypted_entries(monkeypatch):
    import zipfile
    from src.output import snapshot

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.md", b"x" * 10_000)
    monkeypatch.setattr(snapshot, "_MAX_TEXT_BYTES", 1024)
    with pytest.raises(ValueError, match="超过大小上限"):
        snapshot.load_snapshot(buf.getvalue())

    monkeypatch.setattr(snapshot, "_MAX_TEXT_BYTES", 20 * 1024 * 1024)
    enc = io.BytesIO()
    with zipfile.ZipFile(enc, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", b"hello")
    orig_getinfo = zipfile.ZipFile.getinfo

    def encrypted_getinfo(self, name):
        info = orig_getinfo(self, name)
        info.flag_bits |= 0x1
        return info

    monkeypatch.setattr(zipfile.ZipFile, "getinfo", encrypted_getinfo)
    with pytest.raises(ValueError, match="加密"):
        snapshot.load_snapshot(enc.getvalue())


def test_create_snapshot_atomic_write_and_rejects_links(tmp_path, monkeypatch):
    from pathlib import Path
    from src.output import snapshot

    df = pd.DataFrame({"x": [1, 2]})
    out_zip = tmp_path / "snap" / "out.zip"
    blob = snapshot.create_snapshot(df, {"test_type": "t"}, "# r", output_path=out_zip)
    assert out_zip.exists() and out_zip.read_bytes() == blob

    # Symlinked target file rejected
    monkeypatch.setattr(snapshot, "_is_link", lambda p: Path(p) == out_zip)
    with pytest.raises(ValueError, match="符号链接"):
        snapshot.create_snapshot(df, {"test_type": "t"}, "# r", output_path=out_zip)

    # Symlinked parent directory rejected
    monkeypatch.setattr(snapshot, "_is_link", lambda p: Path(p) == out_zip.parent)
    with pytest.raises(ValueError, match="符号链接"):
        snapshot.create_snapshot(df, {"test_type": "t"}, "# r", output_path=out_zip)
