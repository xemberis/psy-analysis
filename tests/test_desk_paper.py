"""Independent small fixtures for versioned manuscripts and safe export."""

import copy
import io
import json
import zipfile

import pytest
from docx import Document

from src.desk.publication import (
    clean_entry,
    draft_sections,
    export_file,
    fingerprint,
    literature_entries,
    paper_status,
    parse_references,
    sample_description,
)


@pytest.fixture
def project():
    def study(sid, value):
        return {
            "id": sid,
            "name": "研究" + sid,
            "datasets": [
                {"id": "d" + sid, "active_version_id": "v1", "versions": [{"id": "v1"}]}
            ],
            "runs": [
                {
                    "id": "r" + sid,
                    "study_id": sid,
                    "dataset_id": "d" + sid,
                    "version_id": "v1",
                    "status": "success",
                    "created_at": "2026-12-27T00:00:00Z",
                    "plan": {"method": "pearson", "variables": ["压力", "睡眠"]},
                    "result": {
                        "title": "相关分析",
                        "n": 5,
                        "summary": "五个有效观测。",
                        "warnings": [],
                        "tables": [
                            {
                                "title": "相关结果",
                                "columns": ["变量", "相关系数"],
                                "rows": [["压力与睡眠", value]],
                            }
                        ],
                    },
                }
            ],
        }

    return {
        "id": "p",
        "name": "睡眠研究",
        "revision": 1,
        "studies": [study("A", 0.7), study("B", 0.3)],
        "paper": {
            "title": "睡眠与压力",
            "refs": ["rA", "rB"],
            "sections": {"discussion": "我写的研究解释。"},
        },
        "literature": [],
    }


def reviewed(p):
    p["paper"]["review_fingerprint"] = fingerprint(p)
    return p


def test_same_method_runs_remain_independent_and_manuscript_is_not_changed(project):
    original = copy.deepcopy(project)
    status = paper_status(project)
    assert [r["result"]["tables"][0]["rows"][0][1] for r in status["refs"]] == [
        0.7,
        0.3,
    ]
    assert status["review_required"] is True
    assert draft_sections(project)["results"].count("相关分析") == 2
    assert project == original


def test_changed_questionnaire_does_not_invalidate_experiment(project):
    reviewed(project)
    assert paper_status(project)["can_export"] is True
    project["studies"][0]["datasets"][0]["active_version_id"] = "v2"
    status = paper_status(project)
    assert status["issues"] == [
        {"id": "rA", "reason": "数据或计分版本已变化，请重新分析并核对。"}
    ]
    assert status["refs"][1]["stale"] is False
    with pytest.raises(ValueError, match="失效"):
        export_file(project, "docx")
    assert project["paper"]["sections"]["discussion"] == "我写的研究解释。"


def test_missing_reference_requires_repair_not_silent_drop(project):
    project["paper"]["refs"].append("missing")
    reviewed(project)
    assert len(paper_status(project)["issues"]) == 1
    with pytest.raises(ValueError):
        export_file(project, "zip")


def test_word_and_zip_contain_both_studies_and_no_data_assets(project):
    project["studies"][0]["runs"][0]["result"]["raw_data"] = [
        ["individual-private-answer"]
    ]
    reviewed(project)
    body, mime, filename = export_file(project, "docx")
    doc = Document(io.BytesIO(body))
    assert "wordprocessingml" in mime
    assert filename.endswith("docx")
    assert len(doc.tables) == 2
    assert doc.tables[0].cell(1, 1).text == "0.7"
    assert doc.tables[1].cell(1, 1).text == "0.3"
    assert "我写的研究解释。" in [p.text for p in doc.paragraphs]
    package, _, _ = export_file(project, "zip")
    with zipfile.ZipFile(io.BytesIO(package)) as z:
        assert json.loads(z.read("manifest.json"))["raw_data_included"] is False
        assert len(json.loads(z.read("analysis-records.json"))) == 2
        assert "tables/analysis-1-table-1.csv" in z.namelist()
        assert all(
            not name.endswith(("parquet", "sqlite", ".sav")) for name in z.namelist()
        )
        assert b"individual-private-answer" not in z.read("analysis-records.json")


def test_actual_export_content_is_privacy_checked(project):
    project["paper"]["sections"]["discussion"] = "联系方式：13812345678"
    reviewed(project)
    with pytest.raises(ValueError, match="识别个人"):
        export_file(project, "zip")


def test_literature_change_requires_review_and_missing_citation_blocks(project):
    reviewed(project)
    project["literature"].append(
        clean_entry(
            {
                "title": "自编文献",
                "authors": ["虚构作者"],
                "year": "2026",
                "key": "sample",
            }
        )
    )
    assert paper_status(project)["review_required"]
    project["paper"]["sections"]["introduction"] = "论点 [@missing]"
    reviewed(project)
    assert paper_status(project)["missing_citations"] == ["missing"]
    with pytest.raises(ValueError, match="文献标记"):
        export_file(project, "markdown")


def test_ris_bibtex_and_json_imports_preserve_source_metadata():
    ris = "TY  - JOUR\nTI  - Fictional sleep study\nAU  - Example, A\nAU  - Example, B\nPY  - 2026\nJO  - Test Journal\nDO  - 10.1234/test\nER  -\n"
    entry = parse_references(ris, "ris")[0]
    assert entry["authors"] == ["Example, A", "Example, B"]
    assert entry["source_level"] == "metadata"
    bib = '@article{sleep26, title={Sleep and {Stress}}, author={Example, A and Example, B}, year=2026, journal="Test Journal", pages={1--9}}'
    entry = parse_references(bib, "bibtex")[0]
    assert entry["title"] == "Sleep and Stress"
    assert entry["key"] == "sleep26"
    assert entry["pages"] == "1–9"
    assert parse_references('[{"title":"示例"}]', "json")[0]["title"] == "示例"
    with pytest.raises(ValueError, match="ER"):
        parse_references(ris.replace("ER  -", ""), "ris")
    with pytest.raises(ValueError, match="括号"):
        parse_references("@article{x,title={broken}", "bibtex")
    with pytest.raises(ValueError, match="链接"):
        clean_entry({"title": "示例", "url": "javascript:alert(1)"})


def test_spreadsheet_export_neutralizes_formula_in_labels(project):
    project["studies"][0]["runs"][0]["result"]["tables"][0]["rows"][0][0] = "=1+2"
    reviewed(project)
    payload, _, _ = export_file(project, "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert "'=1+2" in z.read("tables/analysis-1-table-1.csv").decode("utf-8-sig")


def test_document_citations_are_resolved_without_changing_editable_manuscript(project):
    project["literature"] = [
        clean_entry(
            {
                "title": "自编示例",
                "authors": ["虚构作者"],
                "year": "2026",
                "key": "sample",
            }
        )
    ]
    project["paper"]["sections"]["introduction"] = "依据 [@sample]。"
    reviewed(project)
    payload, _, _ = export_file(project, "markdown")
    assert "（虚构作者，2026）" in payload.decode()
    assert project["paper"]["sections"]["introduction"] == "依据 [@sample]。"
    project["paper"]["reference_style"] = "gbt7714"
    reviewed(project)
    payload, _, _ = export_file(project, "markdown")
    assert "依据 [1]。" in payload.decode()


def test_routes_preserve_handwritten_sections_and_import_deduplicates(tmp_path):
    import pandas as pd
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from src.desk.manuscript import router
    from src.desk.service import DeskService

    svc = DeskService(tmp_path / "isolated")
    app = FastAPI()
    app.state.service = svc
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    try:
        p = svc.store.create_project("合成研究")
        sid = p["studies"][0]["id"]
        p = svc.add_data(
            p["id"],
            p["revision"],
            sid,
            "合成数据",
            pd.DataFrame({"x": [1, 2], "y": [2, 4]}),
            {},
        )
        ds = p["studies"][0]["datasets"][0]
        run = {
            "id": "runA",
            "study_id": sid,
            "dataset_id": ds["id"],
            "version_id": ds["active_version_id"],
            "status": "success",
            "created_at": "2026-12-27T00:00:00Z",
            "plan": {"method": "pearson", "variables": ["x", "y"]},
            "result": {
                "title": "相关分析",
                "n": 2,
                "summary": "合成示例。",
                "tables": [],
                "warnings": [],
            },
        }
        p["studies"][0]["runs"].append(run)
        p = svc.store.save(p)
        pid = p["id"]
        with TestClient(app) as client:

            def post(path, **body):
                nonlocal p
                res = client.post(
                    f"/projects/{pid}/{path}", json={"revision": p["revision"], **body}
                )
                assert res.status_code == 200, res.text
                if path.split("/")[0] != "exports":
                    p = res.json()
                return res

            post("paper/refs", run_id="runA", action="add")
            post(
                "paper/save",
                title="合成论文",
                sections={"discussion": "保留我写的讨论。"},
            )
            post("paper/draft")
            assert p["paper"]["sections"]["discussion"] == "保留我写的讨论。"
            assert "合成示例" in p["paper"]["sections"]["results"]
            assert (
                client.post(
                    f"/projects/{pid}/exports/docx", json={"revision": p["revision"]}
                ).status_code
                == 400
            )
            post("paper/ack")
            exported = post("exports/docx")
            assert exported.content[:2] == b"PK"
            ris = "TY  - JOUR\nTI  - Fictional reference\nAU  - Example, A\nPY  - 2026\nER  -\n"
            post("literature/import", format="ris", text=ris)
            post("literature/import", format="ris", text=ris)
            assert len(p["literature"]) == 1
            assert client.get(f"/projects/{pid}/paper/status").json()["review_required"]
            assert client.get(f"/projects/{pid}/literature/preview").json()[0][
                "formatted"
            ]
    finally:
        svc.close()


def add_correlation_intervals(project):
    rows = [[f"题项{i}", "睡眠", 20 + i, 0.30, 0.05, 0.55] for i in range(1, 13)]
    project["studies"][0]["runs"][0]["result"]["tables"].append(
        {
            "title": "逐对相关结果",
            "columns": [
                "变量 1",
                "变量 2",
                "使用 N",
                "相关系数",
                "95% CI 下限",
                "95% CI 上限",
            ],
            "rows": rows,
        }
    )
    return project


def test_correlation_interval_figure_is_embedded_and_exported_from_aggregates(project):
    from PIL import Image
    from src.desk.publication_figures import correlation_pairs

    add_correlation_intervals(project)
    reviewed(project)
    pairs, total = correlation_pairs(project["studies"][0]["runs"][0]["result"])
    assert len(pairs) == 10 and total == 12
    assert pairs[0]["r"] == 0.3 and pairs[0]["lo"] == 0.05 and pairs[0]["hi"] == 0.55
    assert pairs[9]["n"] == 30
    payload, _, _ = export_file(project, "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        png = z.read("figures/analysis-1-correlation-ci.png")
        picture = Image.open(io.BytesIO(png))
        assert picture.format == "PNG" and picture.width > 800
        assert "rA" in picture.info["Source"] and "v1" in picture.info["Source"]
        doc = Document(io.BytesIO(z.read("manuscript.docx")))
        assert len(doc.inline_shapes) == 1
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "95% 置信区间" in text and "前 10 对，共 12 对" in text
        assert "Pair 10" in text and "Pair 11" not in text
        manifest = json.loads(z.read("manifest.json"))
        assert (
            manifest["figures"][0]["filename"]
            == "figures/analysis-1-correlation-ci.png"
        )
    payload, _, _ = export_file(project, "html")
    assert b"data:image/png;base64," in payload
    assert b"<script" not in payload


def test_correlation_figure_handles_missing_values_and_fonts(project, monkeypatch):
    from src.desk import publication_figures as figures

    add_correlation_intervals(project)
    result = project["studies"][0]["runs"][0]["result"]
    result["tables"][-1]["rows"][0][3] = None
    result["tables"][-1]["rows"][1][4] = None
    pairs, total = figures.correlation_pairs(result)
    assert len(pairs) == 9 and total == 12
    assert pairs[0]["number"] == 2 and pairs[0]["lo"] is None
    monkeypatch.setattr(figures, "_chinese_font", lambda: None)
    image = figures.correlation_figure(
        {**project["studies"][0]["runs"][0], "study_name": "问卷"}, 1
    )
    assert image["data"].startswith(b"\x89PNG")
    assert "中文绘图字体" in image["note"] and "仅显示系数点" in image["note"]
    for row in result["tables"][-1]["rows"]:
        row[3] = None
    assert figures.correlation_figure({"result": result}, 1) is None


def test_actual_90_percent_correlation_uses_its_bounds_and_draft_statistics(project):
    import pandas as pd
    from PIL import Image
    from src.desk.engine import analyze
    from src.desk.publication_figures import correlation_pairs, correlation_figure

    plan = {
        "method": "pearson",
        "variables": ["压力", "睡眠"],
        "options": {"confidence": 0.90, "missing_strategy": "pairwise"},
    }
    result = analyze(
        pd.DataFrame(
            {"压力": [1, 2, 3, 4, 5, 6, 7, 8], "睡眠": [1, 4, 2, 5, 8, 7, 9, 12]}
        ),
        plan,
    )
    run = project["studies"][0]["runs"][0]
    run.update(plan=plan, result=result)
    project["paper"]["refs"] = [run["id"]]
    pairs, _ = correlation_pairs(result)
    assert pairs[0]["confidence_label"] == "90%"
    assert pairs[0]["lo"] is not None and pairs[0]["hi"] is not None
    figure = correlation_figure({**run, "study_name": "问卷研究"}, 1)
    assert "90% 置信区间" in figure["title"] and "95%" not in figure["title"]
    assert "90%" in Image.open(io.BytesIO(figure["data"])).info["Title"]
    draft = draft_sections(project)["results"]
    assert "r = " in draft and "原始 p（未校正）" in draft
    assert "90% CI [" in draft and "该配对有效 N = 8" in draft
    reviewed(project)
    docx, _, _ = export_file(project, "docx")
    text = "\n".join(p.text for p in Document(io.BytesIO(docx)).paragraphs)
    assert "90% 置信区间" in text and "95% 置信区间" not in text


def test_pairwise_range_and_observation_units_survive_draft_and_exports(project):
    import pandas as pd
    from src.desk.engine import analyze

    run = project["studies"][0]["runs"][0]
    run["plan"] = {
        "method": "pearson",
        "variables": ["x", "y", "z"],
        "options": {"confidence": 0.90, "missing_strategy": "pairwise"},
    }
    run["result"] = analyze(
        pd.DataFrame(
            {
                "x": [1, 2, 3, 4, 5, 6, 7, 8],
                "y": [3, 1, 4, 2, 5, None, None, None],
                "z": [2, 4, 1, 5, 3, 7, 6, 8],
            }
        ),
        run["plan"],
    )
    assert run["result"]["n_range"] == [5, 8]
    text = draft_sections(project)["methods"]
    assert "5–8 个有效观测" in text
    assert "实际使用 8 个有效观测" not in text
    run["result"].update(n=3, n_range=[3, 3], unit="项研究")
    assert "实际使用 3 项研究" in draft_sections(project)["methods"]
    reviewed(project)
    payload, _, _ = export_file(project, "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        records = json.loads(z.read("analysis-records.json"))
        assert records[0]["result"]["unit"] == "项研究"
        assert "实际使用 3 项研究" in z.read("manuscript.md").decode()
        doc = Document(io.BytesIO(z.read("manuscript.docx")))
        assert "实际使用 3 项研究。" in [p.text for p in doc.paragraphs]
    assert (
        sample_description({"n": 2, "n_range": [2, 2], "unit": "频数记录"})
        == "2 条频数记录"
    )


def test_legacy_literature_without_ids_exports_and_has_stable_preview_identity(project):
    raw = {
        "title": "旧示例文献",
        "authors": "虚构甲;虚构乙",
        "year": "2020",
        "key": "old",
    }
    project["literature"] = [raw]
    project["paper"]["sections"]["introduction"] = "依据 [@old]。"
    first = literature_entries(project)
    second = literature_entries(project)
    assert first == second and first[0]["id"].startswith("legacy-")
    assert "id" not in raw
    reviewed(project)
    payload, _, _ = export_file(project, "markdown")
    assert "虚构甲与虚构乙，2020" in payload.decode()
    assert "旧示例文献" in payload.decode()


def test_adding_and_removing_references_after_normalizing_legacy_entry(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.desk.manuscript import router
    from src.desk.service import DeskService

    svc = DeskService(tmp_path / "legacy-paper")
    app = FastAPI()
    app.state.service = svc
    app.include_router(router)
    try:
        p = svc.store.create_project("旧文献兼容样例")
        p["literature"] = [{"title": "旧题录", "authors": "示例甲", "year": "2020"}]
        # New storage validates IDs. Use the same read normalization as the paper
        # boundary before writing a legacy record back to the versioned store.
        p["literature"] = literature_entries(p)
        p = svc.store.save(p)
        base = f"/projects/{p['id']}/literature"
        with TestClient(app) as client:
            old = client.get(base + "/preview")
            assert old.status_code == 200 and old.json()[0]["id"]
            rid = old.json()[0]["id"]
            added = client.post(
                base + "/add",
                json={
                    "revision": p["revision"],
                    "entry": {"title": "新题录", "authors": ["示例乙"]},
                },
            )
            assert added.status_code == 200, added.text
            p = added.json()
            assert len(p["literature"]) == 2
            removed = client.post(
                base + "/remove", json={"revision": p["revision"], "id": rid}
            )
            assert removed.status_code == 200, removed.text
            assert [e["title"] for e in removed.json()["literature"]] == ["新题录"]
    finally:
        svc.close()


def test_zip_csv_neutralizes_bom_tab_and_fullwidth_formula_cells(project):
    import csv
    import io
    from src.desk.publication import export_file

    project["studies"][0]["runs"][0]["result"]["tables"].append(
        {
            "title": "公式防注入校验表",
            "columns": ["\ufeff=CMD()", "\t+1", "＝SUM(A1)", "普通列"],
            "rows": [["\r-2", "\n@risk", "＋3", "安全文本"]],
        }
    )
    project["paper"]["review_fingerprint"] = fingerprint(project)

    payload, media, _ = export_file(project, "zip")
    assert media == "application/zip"
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        raw = z.read("tables/analysis-1-table-2.csv").decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(raw)))
    assert rows[0] == ["'\ufeff=CMD()", "'\t+1", "'＝SUM(A1)", "普通列"]
    assert rows[1] == ["'\r-2", "'\n@risk", "'＋3", "安全文本"]


def test_docx_and_html_export_skip_redundant_markdown_renders(project, monkeypatch):
    from src.desk import publication

    project["paper"]["review_fingerprint"] = fingerprint(project)

    calls = []
    real_as_markdown = publication.as_markdown

    def spy_as_markdown(parts):
        calls.append(len(parts.get("figures", [])))
        return real_as_markdown(parts)

    monkeypatch.setattr(publication, "as_markdown", spy_as_markdown)

    docx_bytes, docx_media, _ = publication.export_file(project, "docx")
    assert docx_bytes[:2] == b"PK"
    assert "wordprocessingml" in docx_media
    assert calls == []

    html_bytes, html_media, _ = publication.export_file(project, "html")
    assert b"<!doctype html>" in html_bytes
    assert html_media == "text/html; charset=utf-8"
    assert calls == [0]
