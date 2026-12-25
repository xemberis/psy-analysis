"""Batch 6 (P3) 测试：GB/T 7714-2015 与 APA 7th 双引文格式、Zotero/EndNote RIS + 知网 RefWorks 自动导入、
OpenAlex 摘要还原与检索、Elicit 7 维矩阵、6 大心理学子学科预设、审稿人 #2 预审模拟与 OSF 预注册锁定。
"""

import pytest

from src.experiment_design.preregistration import (
    build_prereg_analysis_lock,
    generate_preregistration,
    verify_prereg_lock,
)
from src.literature.bibtex_ris_io import (
    BibEntry,
    export_ris,
    import_references_auto,
    parse_cnki_refworks,
)
from src.literature_feed.trend.domain_weights import DomainWeights, PSYCH_SUBFIELD_PRESETS
from src.literature_review.matrix import (
    DEFAULT_DIMENSIONS,
    ELICIT_PSYCH_DIMENSIONS,
    auto_fill_abstract_info,
    create_matrix,
)
from src.literature_review.models import LiteratureItem
from src.literature_review.search import (
    reconstruct_openalex_abstract,
    search_literature,
    search_openalex,
)
from src.paper_writer.literature_manager import LiteratureEntry, LiteratureManager
from src.paper_writer.reviewer_sim import export_response_to_reviewers_md, run_reviewer_audit


class TestDualCitationStyles:
    def test_apa7_default_and_gbt7714_formatting(self):
        cn = LiteratureEntry(
            key="温忠麟2014",
            authors=["温忠麟", "叶宝娟"],
            year="2014",
            title="中介效应分析: 方法和模型发展",
            journal="心理科学进展",
            volume="22",
            issue="5",
            pages="731-745",
            doi="10.3724/SP.J.1042.2014.00731",
            is_chinese=True,
        )
        en = LiteratureEntry(
            key="Hayes2018",
            authors=["Hayes, A. F.", "Preacher, K. J.", "MacKinnon, D. P.", "Lockwood, C. M."],
            year="2018",
            title="Conditional process analysis",
            journal="Psychological Methods",
            volume="23",
            issue="1",
            pages="1-18",
            doi="10.1037/met0000123",
            is_chinese=False,
        )
        # 默认 APA 7th 保持向后兼容
        assert "(2014)" in cn.format_reference()
        assert "*Psychological Methods*" in en.format_reference()

        # GB/T 7714-2015
        cn_gbt = cn.format_reference(style="gbt7714")
        assert "[J]." in cn_gbt
        assert "心理科学进展, 2014, 22(5): 731-745." in cn_gbt
        assert "DOI: 10.3724/SP.J.1042.2014.00731." in cn_gbt

        en_gbt = en.format_reference(style="gbt7714")
        assert "HAYES AF" in en_gbt
        assert "et al." in en_gbt
        assert "[J]." in en_gbt

        mgr = LiteratureManager()
        mgr.add_entry(cn)
        mgr.add_entry(en)
        mgr.cite("温忠麟2014")
        mgr.cite("Hayes2018")
        refs_gbt = mgr.format_reference_list(style="gbt7714")
        assert len(refs_gbt) == 2
        assert refs_gbt[0].startswith("[1]") and "[J]." in refs_gbt[0]


class TestLiteratureEcosystemUpgrade:
    def test_cnki_refworks_ris_bibtex_auto_import_and_export(self):
        cnki_text = (
            "RT Journal Article\n"
            "A1 温忠麟; 叶宝娟\n"
            "T1 中介效应分析：方法和模型发展\n"
            "JF 心理科学进展\n"
            "YR 2014\n"
            "VO 22\n"
            "IS 5\n"
            "OP 731-745\n"
            "K1 中介效应; Bootstrap\n"
            "DO 10.3724/SP.J.1042.2014.00731\n"
        )
        entries = parse_cnki_refworks(cnki_text)
        assert len(entries) == 1
        assert entries[0].journal == "心理科学进展"
        assert entries[0].year == "2014"

        auto_entries = import_references_auto(cnki_text)
        assert len(auto_entries) == 1 and auto_entries[0].title == entries[0].title

        ris_out = export_ris(entries)
        assert "TY  - JOUR" in ris_out and "ER  -" in ris_out
        reimported = import_references_auto(ris_out)
        assert len(reimported) == 1 and reimported[0].year == "2014"

    def test_openalex_abstract_reconstruction_and_mock_search(self):
        inv = {"Mindfulness": [0], "reduces": [1], "student": [2], "anxiety": [3]}
        assert reconstruct_openalex_abstract(inv) == "Mindfulness reduces student anxiety"

        class _FakeResp:
            status_code = 200
            def json(self):
                return {
                    "results": [{
                        "display_name": "Mindfulness and Anxiety",
                        "publication_year": 2023,
                        "doi": "https://doi.org/10.1000/test1",
                        "cited_by_count": 42,
                        "authorships": [{"author": {"display_name": "Jane Doe"}}],
                        "primary_location": {"source": {"display_name": "Journal of Consulting Psychology"}},
                        "abstract_inverted_index": inv,
                    }]
                }

        items = search_openalex("mindfulness anxiety", http_get=lambda *a, **k: _FakeResp())
        assert len(items) == 1
        assert items[0].source == "openalex"
        assert "Mindfulness reduces student anxiety" in items[0].abstract

        # Offline safe fallback
        def _boom(*a, **k):
            raise RuntimeError("offline")
        assert search_openalex("mindfulness", http_get=_boom) == []

        # search_literature integration with openalex_search_fn
        res = search_literature(
            "mindfulness anxiety",
            crawler_search_all=lambda *a, **k: [],
            include_chinese=False,
            openalex_search_fn=lambda *a, **k: items,
        )
        assert "openalex" in res["sources"]
        assert len(res["items"]) == 1

    def test_elicit_matrix_and_six_subfield_presets(self):
        item = LiteratureItem(
            key="Wang2024",
            title="正念对大学生焦虑的影响",
            authors=["王明"],
            year=2024,
            journal="心理学报",
            abstract="本研究以 320 名大学生为被试，采用 GAD-7 量表和横断面问卷调查，发现正念与焦虑呈显著负向关系（r = -0.42）。局限在于横断面设计。",
        )
        mat_default = create_matrix([item])
        assert mat_default.dimensions == DEFAULT_DIMENSIONS

        mat_elicit = create_matrix([item], preset="elicit")
        assert mat_elicit.dimensions == ELICIT_PSYCH_DIMENSIONS
        auto_fill_abstract_info(item, mat_elicit)
        assert "320" in mat_elicit.get_cell("Wang2024", "样本量")
        assert "大学生" in mat_elicit.get_cell("Wang2024", "研究人群")
        assert "GAD-7" in mat_elicit.get_cell("Wang2024", "测量工具")

        assert len(PSYCH_SUBFIELD_PRESETS) == 6
        for pid in PSYCH_SUBFIELD_PRESETS:
            dw = DomainWeights.from_preset(pid)
            assert len(dw.all_canonical()) >= 4
        clin = DomainWeights.from_preset("clinical_counseling")
        assert clin.domain_for("PHQ-9") == "Clinical"
        assert clin.multiplier_for("CBT") == 1.5


class TestReviewerSimAndPreregLock:
    def test_reviewer_audit_detects_red_flags_and_exports_rebuttal(self):
        bad_paper = (
            "本研究采用横断面问卷调查，共收集 N = 60 名被试数据。"
            "结果表明自尊导致了抑郁下降（p = 0.000）。"
        )
        doc = generate_preregistration(
            title="测试预注册",
            hypotheses="H1: X 预测 Y",
            analysis_plan="multiple_regression",
            template="osf",
        )
        doc.metadata.update({"primary_test": "multiple_regression", "target_n": 150, "alpha": 0.05})
        lock = build_prereg_analysis_lock(doc)
        assert lock["schema"] == "prereg-lock-v1" and len(lock["sha256"]) == 64

        ver_ok = verify_prereg_lock(lock, {"primary_test": "multiple_regression", "n_total": 155, "alpha": 0.05})
        assert ver_ok["compliant"] is True

        audit = run_reviewer_audit(
            bad_paper,
            analysis_outputs=[{"test_type": "independent_ttest"}],
            prereg_lock=lock,
        )
        assert audit.major_count >= 4
        assert audit.minor_count >= 1
        assert audit.readiness_score < 60
        md = export_response_to_reviewers_md(audit, manuscript_title="测试稿件")
        assert "# Response to Reviewers" in md and "Author Response" in md
