"""用合成结果验证 ZIP 内容和交付中心的缺项提示，不启动 Office。"""
import csv
import io
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from PIL import Image

from src.analysis.result_card import AnalysisResultCard
from src.output import apa_tables, docx_exporter, pdf_exporter
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.ui import deliverable_center_panel as panel
from src.ui.state_keys import ANALYSIS_CARDS_KEY


@pytest.fixture(autouse=True)
def no_office(monkeypatch):
    convert = Mock(return_value=pdf_exporter.PDFResult(False, error="offline"))
    monkeypatch.setattr(pdf_exporter, "convert_docx_to_pdf", convert)
    return convert


def _read(data):
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert zf.testzip() is None
        files = {name: zf.read(name) for name in zf.namelist()}
        manifest = json.loads(files.pop("manifest.json"))
        assert manifest["file_count"] == len(files) + 1 == len(zf.namelist())
        assert sorted(f["path"] for f in manifest["files"]) == sorted(files)
        return files, manifest


def _descriptive(value):
    return {"method": "descriptive", "variables": ["x"], "df": pd.DataFrame({"x": [value, value]})}


def test_same_method_tables_keep_values_and_share_one_docx(no_office, monkeypatch):
    generate = Mock(wraps=docx_exporter.build_deliverable_docx)
    monkeypatch.setattr(docx_exporter, "build_deliverable_docx", generate)
    bundle = ResearchDeliverableBundle(analysis_cards=[_descriptive(11), _descriptive(22)])
    files, manifest = _read(build_deliverable_zip(bundle))
    means = [next(csv.DictReader(io.StringIO(data.decode())))["M"]
             for name, data in files.items() if name.endswith(".csv")]
    assert list(map(float, means)) == [11, 22]
    assert json.loads(files["analysis_cards/card_1.json"])["df"] == "<DataFrame shape=(2, 1)>"
    generate.assert_called_once()
    no_office.assert_called_once_with(files["paper.docx"])
    assert manifest["warnings"] == []


def test_current_cards_are_structured_and_old_project_is_not_included(monkeypatch):
    state = {"project_id": "B", panel._BUNDLE_KEY: ResearchDeliverableBundle(project_id="A"),
             ANALYSIS_CARDS_KEY: [AnalysisResultCard("descriptive", "汇总", {}, apa_text="M=30")]}
    files, manifest = _read(build_deliverable_zip(panel._get_or_build_bundle(state)))
    assert manifest["project_id"] == "B"
    assert json.loads(files["analysis_cards/card_1.json"])["apa_text"] == "M=30"
    assert "M=30" in files["paper.md"].decode()
    del state[ANALYSIS_CARDS_KEY]
    monkeypatch.setattr(panel.st, "warning", Mock())
    panel.render_deliverable_center_panel(state)
    assert panel.get_deliverable_bundle(state) is None


def test_missing_and_corrupt_figure_reported_without_renumbering():
    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    bundle = ResearchDeliverableBundle(figures=[
        SimpleNamespace(png_bytes=data) for data in (b"", b"corrupt", png.getvalue())
    ])
    files, manifest = _read(build_deliverable_zip(bundle))
    assert [p for p in files if p.startswith("figures/")] == ["figures/figure_3.png"]
    assert files["figures/figure_3.png"] == png.getvalue()
    assert "paper.docx" in files
    assert bundle.figures[1].png_bytes == b"corrupt"
    assert all(any(f"figure_{n}.png" in w for w in manifest["warnings"]) for n in (1, 2))


def test_broken_table_does_not_leave_orphan_csv_or_hide_later_cards(monkeypatch):
    original = apa_tables.table_to_markdown

    def fail_first(table):
        if float(table.rows[0]["M"]) == 11:
            raise ValueError("sensitive detail")
        return original(table)

    monkeypatch.setattr(apa_tables, "table_to_markdown", fail_first)
    bundle = ResearchDeliverableBundle(analysis_cards=[_descriptive(11), _descriptive(22)])
    files, manifest = _read(build_deliverable_zip(bundle))
    assert len([p for p in files if p.endswith(".csv")]) == 1
    assert len(json.loads(files["tables/apa_tables.json"])) == 1
    assert any("结果卡 1" in w for w in manifest["warnings"])
    assert "sensitive detail" not in str(manifest)


def test_missing_variable_does_not_hide_next_table():
    broken = _descriptive(11)
    broken["variables"] = ["missing"]
    bundle = ResearchDeliverableBundle(analysis_cards=[broken, _descriptive(22)])
    files, manifest = _read(build_deliverable_zip(bundle))
    assert any("结果卡 1" in w for w in manifest["warnings"])
    assert [t["card_number"] for t in json.loads(files["tables/apa_tables.json"])] == [2]


def test_archive_io_error_must_not_return_partial_download(monkeypatch):
    original = zipfile.ZipFile.writestr

    def fail_csv(self, filename, *args, **kwargs):
        if str(filename).endswith(".csv"):
            raise OSError("archive write failed")
        return original(self, filename, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", fail_csv)
    with pytest.raises(OSError, match="archive write failed"):
        build_deliverable_zip(ResearchDeliverableBundle(analysis_cards=[_descriptive(11)]))


def test_zip_download_discloses_missing_docx(monkeypatch, no_office):
    make_docx = Mock(side_effect=ValueError("sensitive detail"))
    monkeypatch.setattr(docx_exporter, "build_deliverable_docx", make_docx)
    bundle = ResearchDeliverableBundle(analysis_cards=[{"method": "demo"}])
    monkeypatch.setattr(bundle, "is_exportable", lambda: (True, []))
    monkeypatch.setattr(panel, "run_export_gate", lambda _: (True, [], []))
    ui = Mock()
    ui.radio.side_effect = ["标准版", "ZIP 完整包"]
    ui.button.return_value = True
    monkeypatch.setattr(panel, "st", ui)
    panel._render_export(bundle, {})
    files, manifest = _read(ui.download_button.call_args_list[0].args[1])
    assert "paper.docx" not in files and "analysis_cards/card_1.json" in files
    assert "paper.docx" in str(ui.warning.call_args_list)
    assert "paper.docx" in str(manifest["warnings"])
    assert "sensitive detail" not in str(manifest)
    make_docx.assert_called_once()
    no_office.assert_not_called()
