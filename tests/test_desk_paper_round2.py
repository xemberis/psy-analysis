"""Synthetic manuscript, aggregate figures and provenance acceptance cases."""

import copy
import io
import json
import zipfile

import pytest
from docx import Document
from PIL import Image

from src.desk.publication import (
    draft_sections,
    draft_targets,
    export_file,
    export_literature,
    fingerprint,
    paper_status,
    parse_references,
)
from src.desk.publication_lineage import chapter_key, run_lineage
from src.desk.publication_visuals import (
    coefficient_spec,
    loadings_spec,
    means_spec,
    meta_spec,
    render_figure,
)


def coefficient_result():
    return {
        "title": "线性回归",
        "n": 8,
        "n_range": [8, 8],
        "summary": "独立合成回归示例。",
        "warnings": [],
        "settings": {"confidence_level": 0.9},
        "versions": {"scipy": "synthetic"},
        "tables": [
            {
                "title": "回归系数",
                "columns": ["变量", "B", "SE", "p"],
                "rows": [
                    ["截距", 3.0, 0.5, 0.01],
                    ["压力", 2.0, 0.25, 0.001],
                    ["支持", -0.4, 0.1, 0.02],
                ],
            }
        ],
    }


def project():
    result = coefficient_result()
    studies = []
    for sid in ["A", "B"]:
        studies.append(
            {
                "id": sid,
                "name": "研究" + sid,
                "active_dataset_id": "d" + sid,
                "datasets": [
                    {
                        "id": "d" + sid,
                        "name": "量表数据" + sid,
                        "active_version_id": "v2" + sid,
                        "versions": [
                            {
                                "id": "v1" + sid,
                                "asset": "privateasset",
                                "rows": 10,
                                "columns": ["压力", "支持"],
                                "rules": {},
                                "summary": {},
                                "meta": {"file_name": "private-source-name.csv"},
                            },
                            {
                                "id": "v2" + sid,
                                "asset": "other-private-asset",
                                "parent_id": "v1" + sid,
                                "rows": 8,
                                "columns": ["压力", "支持"],
                                "rules": {
                                    "filters": [
                                        {
                                            "column": "匿名编号",
                                            "op": "ne",
                                            "value": "sensitive-subject-42",
                                        }
                                    ],
                                    "reverse": [{"column": "支持", "min": 1, "max": 7}],
                                },
                                "summary": {
                                    "original_n": 10,
                                    "retained_n": 8,
                                    "steps": [
                                        {
                                            "step": "预先规定的排除条件",
                                            "excluded": 2,
                                            "remaining": 8,
                                        }
                                    ],
                                    "raw_records": [["sensitive-subject-42"]],
                                },
                            },
                        ],
                    }
                ],
                "runs": [
                    {
                        "id": "r" + sid,
                        "study_id": sid,
                        "dataset_id": "d" + sid,
                        "version_id": "v2" + sid,
                        "status": "success",
                        "created_at": "2026-12-27T00:00:00Z",
                        "plan": {"method": "regression", "variables": ["压力", "支持"]},
                        "result": copy.deepcopy(result),
                    }
                ],
            }
        )
    return {
        "id": "p",
        "name": "合成多研究论文",
        "revision": 1,
        "studies": studies,
        "paper": {
            "title": "研究压力的多项研究",
            "sections": {
                "introduction": "手写引言。",
                "discussion": "保留手写总讨论。",
            },
            "refs": ["rA", "rB"],
            "ref_roles": {"rA": "primary", "rB": "supplementary"},
        },
        "literature": [
            {
                "id": "lit1",
                "title": "虚构示例文献",
                "authors": ["示例作者"],
                "year": "2026",
                "evidence": "研究设计需要透明报告。",
                "locator": "第 4 页，第 2 段",
                "source_level": "fulltext",
                "verified": True,
            }
        ],
    }


def reviewed(p):
    p["paper"]["review_fingerprint"] = fingerprint(p)
    return p


def test_coefficient_uncertainty_is_one_se_not_a_fabricated_confidence_interval():
    spec = coefficient_spec(coefficient_result())
    assert spec["points"] == [
        {"label": "压力", "value": 2.0, "low": 1.75, "high": 2.25},
        {"label": "支持", "value": -0.4, "low": -0.5, "high": -0.30000000000000004},
    ]
    assert "±1 SE" in spec["note"] and "不表示置信区间" in spec["note"]
    result = coefficient_result()
    result["tables"][0] = {
        "title": "回归系数",
        "columns": ["变量", "B", "90% CI 下限", "90% CI 上限"],
        "rows": [["压力", 2.0, 1.1, 2.7]],
    }
    spec = coefficient_spec(result)
    assert spec["points"][0]["low"] == 1.1
    assert "90%" in spec["note"] and "95%" not in spec["note"]


def test_means_and_loadings_use_saved_values_without_inference():
    spec = means_spec(
        {
            "tables": [
                {
                    "title": "分组描述",
                    "columns": ["组别", "N", "M", "SD"],
                    "rows": [["实验", 10, 4.0, 1.0], ["对照", 12, 3.0, 0.5]],
                }
            ]
        }
    )
    assert spec["points"][0]["low"] == 3 and spec["points"][0]["high"] == 5
    assert "标准差 SD" in spec["note"]
    loading = loadings_spec(
        {
            "tables": [
                {
                    "title": "因子载荷",
                    "columns": ["潜在变量", "观测变量", "标准载荷", "p"],
                    "rows": [
                        ["F1", "Q1", 0.8, 0.01],
                        ["F1", "Q2", 0.0, 0.9],
                        ["F2", "Q3", 0.7, 0.01],
                    ],
                }
            ]
        }
    )
    assert loading["matrix"] == [[0.8, None], [0.0, None], [None, 0.7]]
    assert "不能解释为零" in loading["note"]


def test_meta_forest_retains_pooled_effect_and_study_weights():
    result = {
        "settings": {"confidence_level": 0.95},
        "tables": [
            {
                "title": "纳入研究与权重",
                "columns": ["研究", "效应量", "SE", "区间下限", "区间上限", "权重"],
                "rows": [
                    ["Study1", 0.2, 0.1, 0.01, 0.4, 0.6],
                    ["Study2", 0.6, 0.2, 0.2, 1.0, 0.4],
                ],
            },
            {
                "title": "元分析汇总",
                "columns": ["合并效应", "区间下限", "区间上限"],
                "rows": [[0.36, 0.15, 0.58]],
            },
        ],
    }
    spec = meta_spec(result)
    assert spec["points"][0]["weight"] == 0.6
    assert spec["points"][-1] == {
        "label": "合并效应",
        "value": 0.36,
        "low": 0.15,
        "high": 0.58,
        "pooled": True,
    }
    fig = render_figure(
        spec, {"id": "r1", "version_id": "v1", "study_name": "合成研究"}, 1
    )
    image = Image.open(io.BytesIO(fig["data"]))
    assert image.format == "PNG" and image.width > 800
    assert "r1" in image.info["Source"] and fig["kind"] == "meta"


def test_independent_study_chapters_roles_and_handwritten_discussion():
    p = project()
    generated = draft_sections(p)
    assert "主要分析" in generated[chapter_key("A", "results")]
    assert "补充分析" in generated[chapter_key("B", "results")]
    target = draft_targets(p, generated)
    assert set(target) == {
        "study:A:methods",
        "study:A:results",
        "study:B:methods",
        "study:B:results",
    }
    p["paper"]["sections"].update(target)
    reviewed(p)
    before = p["paper"]["sections"]["discussion"]
    payload, _, _ = export_file(p, "docx")
    doc = Document(io.BytesIO(payload))
    text = "\n".join(x.text for x in doc.paragraphs)
    assert "研究A · 研究方法" in text and "研究B · 研究结果" in text
    assert "主要分析" in text and "补充分析" in text
    assert len(doc.inline_shapes) == 2
    assert p["paper"]["sections"]["discussion"] == before
    p["paper"]["ref_roles"]["rB"] = "primary"
    assert paper_status(p)["review_required"] is True


def test_processing_and_evidence_export_never_includes_source_data():
    p = reviewed(project())
    lineage = run_lineage(p, p["studies"][0]["runs"][0])
    assert [x["version_id"] for x in lineage["chain"]] == ["v1A", "v2A"]
    assert lineage["chain"][-1]["steps"][0]["excluded"] == 2
    assert lineage["chain"][-1]["rules"]["filters"] == [
        {"column": "匿名编号", "op": "ne"}
    ]
    payload, _, _ = export_file(p, "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert "figures/analysis-1-coefficients.png" in z.namelist()
        record = json.loads(z.read("processing-records.json"))
        assert record[0]["chain"][1]["counts"]["retained_n"] == 8
        evidence = json.loads(z.read("literature-evidence.json"))
        assert evidence[0]["locator"] == "第 4 页，第 2 段"
        assert evidence[0]["source_level"] == "fulltext"
        text = (
            z.read("processing-records.json").decode()
            + z.read("analysis-records.json").decode()
        )
        assert "sensitive-subject-42" not in text
        assert "private-source-name.csv" not in text and "privateasset" not in text
        assert (
            json.loads(z.read("manifest.json"))["runs"][0]["citation_role"] == "primary"
        )


def test_privacy_checks_include_evidence_and_local_library_exports():
    p = reviewed(project())
    payload, _, _ = export_literature(p, "json")
    assert json.loads(payload)[0]["evidence"] == "研究设计需要透明报告。"
    ris, _, _ = export_literature(p, "ris")
    restored = parse_references(ris.decode(), "ris")
    assert "第 4 页，第 2 段" in restored[0]["note"]
    p["literature"][0]["evidence"] = "联络手机13812345678"
    reviewed(p)
    with pytest.raises(ValueError, match="识别个人"):
        export_file(p, "zip")
    with pytest.raises(ValueError, match="识别个人"):
        export_literature(p, "json")


def test_r_script_failure_leaves_python_and_the_rest_of_package_usable(monkeypatch):
    from src.desk import engine

    def code(plan, language):
        if language == "r":
            raise NotImplementedError("reference is unavailable")
        return "print('synthetic replay')"

    monkeypatch.setattr(engine, "generate_code", code)
    payload, _, _ = export_file(reviewed(project()), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert z.read("code/analysis-1.py") == b"print('synthetic replay')"
        assert "code/analysis-1-r-LIMITATIONS.txt" in z.namelist()
        assert "manuscript.docx" in z.namelist()
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["replay"] == {
            "implementation": "workbench_at_export",
            "verified_against_saved_results": False,
            "input_version_field": "runs[].version_id",
        }
        assert "使用同一数据版本，复算也可能与已保存结果不同" in z.read("README.txt").decode()
        status = manifest["code"]
        assert status[:2] == [
            {"run_id": "rA", "language": "python", "status": "generated"},
            {
                "run_id": "rA",
                "language": "r",
                "status": "unavailable",
                "reason_type": "NotImplementedError",
            },
        ]


def test_manuscript_routes_publish_study_chapters_roles_figures_and_processing(
    tmp_path,
):
    import pandas as pd
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from src.desk.manuscript import router
    from src.desk.service import DeskService

    svc = DeskService(tmp_path / "paper-http")
    app = FastAPI()
    app.state.service = svc
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    try:
        p = svc.store.create_project("合成问卷与实验")
        first = p["studies"][0]["id"]
        p = svc.add_data(
            p["id"],
            p["revision"],
            first,
            "问卷表",
            pd.DataFrame({"压力": range(8), "支持": range(8)}),
            {},
        )
        p = svc.add_study(p["id"], p["revision"], "合成实验")
        second = p["studies"][1]["id"]
        p = svc.add_data(
            p["id"],
            p["revision"],
            second,
            "实验表",
            pd.DataFrame({"压力": range(8), "支持": range(8)}),
            {},
        )
        for i, study in enumerate(p["studies"]):
            ds = study["datasets"][0]
            study["runs"].append(
                {
                    "id": f"run{i}",
                    "study_id": study["id"],
                    "dataset_id": ds["id"],
                    "version_id": ds["active_version_id"],
                    "status": "success",
                    "created_at": "2026-12-27T00:00:00Z",
                    "plan": {"method": "regression", "variables": ["压力", "支持"]},
                    "result": coefficient_result(),
                }
            )
        p = svc.store.save(p)
        base = f"/projects/{p['id']}"
        with TestClient(app) as client:

            def post(path, **body):
                nonlocal p
                response = client.post(
                    base + path, json={"revision": p["revision"], **body}
                )
                assert response.status_code == 200, response.text
                p = response.json()
                return p

            post("/paper/refs", action="add", run_id="run0", role="primary")
            post("/paper/refs", action="add", run_id="run1", role="supplementary")
            post("/paper/draft")
            assert p["paper"]["sections"][chapter_key(first, "results")]
            assert p["paper"]["sections"][chapter_key(second, "results")]
            assert not p["paper"]["sections"].get("results")
            stat = client.get(base + "/paper/status").json()
            assert [r["citation_role"] for r in stat["refs"]] == [
                "primary",
                "supplementary",
            ]
            assert stat["chapters"][1]["section_keys"]["methods"] == chapter_key(
                second, "methods"
            )
            graph = client.get(base + "/runs/run0/figures")
            assert graph.status_code == 200, graph.text
            assert graph.json()[0]["kind"] == "coefficients"
            assert graph.json()[0]["data_url"].startswith("data:image/png;base64,")
            provenance = client.get(base + "/runs/run0/provenance").json()
            assert provenance["study_id"] == first
            assert provenance["chain"][0]["rows"] == 8
            assert "asset" not in provenance["chain"][0]
            post("/paper/ack")
            assert client.get(base + "/paper/status").json()["can_export"]
            post("/paper/refs", action="role", run_id="run1", role="primary")
            assert client.get(base + "/paper/status").json()["review_required"]
            invalid_role = client.post(
                base + "/paper/refs",
                json={
                    "revision": p["revision"],
                    "action": "role",
                    "run_id": "run1",
                    "role": {"bad": "input"},
                },
            )
            assert invalid_role.status_code == 400
    finally:
        svc.close()


def test_zip_fisher_reference_retains_numeric_order_without_embedding_labels(tmp_path):
    import pandas as pd

    from src.desk.engine import analyze, generate_run_code

    p = project()
    selected = p["studies"][0]["runs"][0]
    frame = pd.DataFrame({
        "压力": [2, 2, 2, 2, 10, 10, 10, 10],
        "支持": ["group-low", "group-high", "group-low", "group-low"] * 2,
    })
    selected["plan"] = {
        "method": "fisher_exact", "variables": ["压力", "支持"], "groups": [],
        "options": {"alternative": "greater"},
    }
    selected["result"] = analyze(frame, selected["plan"])
    expected = generate_run_code(selected, "r")
    payload, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        code = archive.read("code/analysis-1.R").decode("utf8")
        assert code == expected
        assert '"greater", c("number","text")' in code
        assert "group-low" not in code and "group-high" not in code

    from src.desk.r_reference import export_csv
    from tests.test_desk_categorical_reference import _run

    _run(tmp_path, code, export_csv(frame, selected["plan"]),
         'stopifnot(rownames(tab)[1]=="2",fit$alternative=="greater"); near(answer$sample_OR,1)')
