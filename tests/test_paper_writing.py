"""v3.6: 论文「反问式审阅」核心函数测试。"""

import json
from unittest.mock import MagicMock

from src.paper_writer.paper_engine import (
    _rule_reviewer_questions,
    _parse_reviewer_output,
    generate_reviewer_questions,
    generate_revised_with_questions,
)


def _ok_llm_config():
    return {
        "provider": "openai", "base_url": "https://x",
        "api_key": "sk-test", "model": "gpt-4", "timeout": 30,
    }


def _mock_requests(content: str):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    req = MagicMock()
    req.post.return_value = resp
    return req


# ---------------------------------------------------------------------------
# generate_reviewer_questions
# ---------------------------------------------------------------------------

class TestReviewerQuestionsLLM:
    def test_llm_returns_3_to_5_questions(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        text = ("本研究采用独立样本 t 检验比较两组焦虑水平。"
                "结果显示实验组（M=3.2）显著低于对照组（M=4.1），p=0.024。"
                "未报告效应量。")
        # mock 返回 4 条追问
        llm_output = (
            "1. 你的样本量是多少？为什么没报告？\n"
            "2. 是否检查了正态性和方差齐性假设？\n"
            "3. 你提到 p=0.024，但没给效应量——Cohen's d 是多少？\n"
            "4. 95% 置信区间是多少？为什么没报告？"
        )
        result = generate_reviewer_questions(
            text, section="results",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests(llm_output),
        )
        assert result["method"] == "llm"
        assert 3 <= len(result["questions"]) <= 5
        assert all("？" in q or "?" in q for q in result["questions"])

    def test_does_not_return_rewritten_text(self):
        """关键哲学测试：返回的 questions 应是问句，不应是改写文本。"""
        text = "我使用 t 检验。"
        llm_output = (
            "1. 为什么选择 t 检验而非非参数检验？\n"
            "2. 你的样本量是否足够？\n"
            "3. 是否报告了效应量？"
        )
        result = generate_reviewer_questions(
            text, section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests(llm_output),
        )
        for q in result["questions"]:
            # 反问应以问号结尾，不应是「建议改成 X」式陈述
            assert q.endswith("？") or q.endswith("?")
            assert "建议改成" not in q
            assert "请改为" not in q


class TestReviewerQuestionsRuleFallback:
    def test_no_llm_falls_back_to_rule(self):
        result = generate_reviewer_questions(
            "我使用了独立样本 t 检验来比较两组的焦虑水平。两组样本量均为 60。",
            section="methods",
            llm_config={"provider": "openai", "api_key": ""},   # 无 key
        )
        assert result["method"] == "rule"
        assert len(result["questions"]) >= 3

    def test_short_text_returns_skip(self):
        result = generate_reviewer_questions("太短", section="methods")
        assert result["method"] == "skip"
        assert result["questions"] == []

    def test_apa7_checklist_per_section(self):
        """每个章节的规则模板应覆盖 APA7 关键检查点。"""
        for section, keywords in [
            ("methods", ["样本量", "信度", "缺失"]),
            ("results", ["效应量", "置信区间", "p"]),
            ("discussion", ["局限", "未来", "启示"]),
        ]:
            result = generate_reviewer_questions(
                "x" * 100,
                section=section,
                llm_config={"provider": "openai", "api_key": ""},
            )
            joined = " ".join(result["questions"])
            # 至少命中 1 个 APA7 关键词
            assert any(k in joined for k in keywords), \
                f"{section} 模板未覆盖 APA7 关键词 {keywords}"


# ---------------------------------------------------------------------------
# generate_revised_with_questions
# ---------------------------------------------------------------------------

class TestRevisedWithQuestions:
    def test_revised_only_when_questions_provided(self):
        result = generate_revised_with_questions(
            "原文", questions_with_answers=[],
            llm_config=_ok_llm_config(),
        )
        assert result["method"] == "skip"
        assert result["revised_text"] == "原文"

    def test_stream_yields_chunks_then_dict(self):
        """v3.7 N1: 流式变体应先 yield 文本片段，最后 yield 结果 dict。"""
        from src.paper_writer.paper_engine import generate_revised_with_questions_stream
        # 空 questions → 直接 yield dict
        gen = generate_revised_with_questions_stream(
            "原文", questions_with_answers=[], llm_config=_ok_llm_config(),
        )
        chunks = list(gen)
        assert len(chunks) == 1
        assert isinstance(chunks[0], dict)
        assert chunks[0]["method"] == "skip"

    def test_revised_invokes_llm(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        qa = [
            {"question": "样本量是多少？", "answer": "120 名大学生"},
            {"question": "是否报告效应量？", "answer": "已计算 d=0.42"},
        ]
        result = generate_revised_with_questions(
            "原文：本研究 t 检验。",
            questions_with_answers=qa,
            section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests("修订后的方法部分文字"),
        )
        assert result["method"] == "llm"
        assert "修订后的方法部分文字" in result["revised_text"]


# ---------------------------------------------------------------------------
# _parse_reviewer_output 解析鲁棒性
# ---------------------------------------------------------------------------

class TestParseReviewerOutput:
    def test_numbered_format(self):
        text = "1. 第一问？\n2. 第二问？\n3. 第三问？"
        result = _parse_reviewer_output(text)
        assert len(result) == 3
        assert "第一问？" in result[0]

    def test_chinese_punctuation(self):
        text = "1、问题一？\n2、问题二？"
        result = _parse_reviewer_output(text)
        assert len(result) == 2

    def test_empty_returns_empty(self):
        assert _parse_reviewer_output("") == []
        assert _parse_reviewer_output(None) == []


# ---------------------------------------------------------------------------
# v3.7 N4: gap_analysis 注入
# ---------------------------------------------------------------------------

class TestReviewerGapInjection:
    def test_no_gap_no_context_used(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        text = "本研究采用 t 检验，样本量 N=60。"
        result = generate_reviewer_questions(
            text, section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests("1. q1?\n2. q2?\n3. q3?"),
            gap_analysis=None,
        )
        assert result.get("gap_context_used") is False

    def test_empty_gap_list_no_context(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        result = generate_reviewer_questions(
            "学生写的方法段落足够长足够长足够长" * 3,
            section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests("1. q?\n2. q?\n3. q?"),
            gap_analysis=[],
        )
        assert result["gap_context_used"] is False

    def test_gap_dict_injected_into_prompt(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        gaps = [
            {"gap_description": "已有研究多在西方样本，缺乏中国大学生数据"},
            {"gap_description": "情绪调节策略与社交焦虑的关联未在纵向设计中检验"},
        ]
        text = "本研究采用独立样本 t 检验比较两组的社交焦虑得分。" * 2
        captured_messages = []

        def _capture_post(*args, **kwargs):
            json_body = kwargs.get("json") or {}
            captured_messages.extend(json_body.get("messages", []))
            return _mock_requests("1. q1？\n2. q2？\n3. q3？").post(*args, **kwargs)

        req = MagicMock()
        req.post.side_effect = _capture_post
        result = generate_reviewer_questions(
            text, section="methods",
            llm_config=_ok_llm_config(),
            requests_module=req,
            gap_analysis=gaps,
        )
        assert result["gap_context_used"] is True
        sys_msg = next((m["content"] for m in captured_messages if m["role"] == "system"), "")
        assert "已在文献综述阶段识别" in sys_msg
        assert "西方样本" in sys_msg
        assert "纵向设计" in sys_msg
        assert "避免重复追问" in sys_msg

    def test_gap_dataclass_compatible(self):
        from src.llm_gateway import clear_cache
        from src.literature_review.models import GapAnalysis
        clear_cache()
        gaps = [
            GapAnalysis(gap_description="X 与 Y 在低自尊群体中的特殊机制未被检验"),
        ]
        text = "学生写的初稿足够长" * 5
        result = generate_reviewer_questions(
            text, section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests("1. q1？\n2. q2？\n3. q3？"),
            gap_analysis=gaps,
        )
        assert result["gap_context_used"] is True

    def test_gap_falls_back_to_rule_with_context_flag(self):
        """LLM 失败时 rule fallback 也应保留 gap_context_used 标志。"""
        gaps = [{"gap_description": "fake gap"}]
        result = generate_reviewer_questions(
            "学生方法段落需要至少 20 字以上才能触发审阅" * 2,
            section="methods",
            llm_config={"provider": "openai", "api_key": ""},  # 无 key → rule
            gap_analysis=gaps,
        )
        assert result["method"] == "rule"
        assert result["gap_context_used"] is True

    def test_gap_with_no_description_filtered(self):
        from src.llm_gateway import clear_cache
        clear_cache()
        gaps = [{"gap_description": ""}, {"gap_description": "  "}]
        text = "学生写的初稿足够长" * 5
        result = generate_reviewer_questions(
            text, section="methods",
            llm_config=_ok_llm_config(),
            requests_module=_mock_requests("1. q?\n2. q?\n3. q?"),
            gap_analysis=gaps,
        )
        # 全部 gap 描述为空 → 视为无 gap
        assert result["gap_context_used"] is False


class TestFormatGapContext:
    def test_empty_returns_empty_string(self):
        from src.paper_writer.paper_engine import _format_gap_context
        assert _format_gap_context(None) == ""
        assert _format_gap_context([]) == ""

    def test_truncates_long_descriptions(self):
        from src.paper_writer.paper_engine import _format_gap_context
        long_gap = [{"gap_description": "x" * 500}]
        out = _format_gap_context(long_gap)
        # 单条 gap 截断到 200 字符
        assert "x" * 200 in out
        assert "x" * 300 not in out

    def test_caps_at_5_gaps(self):
        from src.paper_writer.paper_engine import _format_gap_context
        gaps = [{"gap_description": f"gap {i}"} for i in range(10)]
        out = _format_gap_context(gaps)
        assert "gap 0" in out
        assert "gap 4" in out
        assert "gap 5" not in out  # 第 6 条不应出现


class TestParseMethodsExcelSecurity:
    def test_happy_path_excel(self, tmp_path):
        import pandas as pd
        from src.paper_writer.paper_engine import PaperEngine

        xlsx = tmp_path / "methods.xlsx"
        with pd.ExcelWriter(xlsx) as writer:
            pd.DataFrame([{"participants_n": 120, "ethics": "已获伦理批准"}]).to_excel(
                writer, sheet_name="基本信息", index=False
            )
        engine = PaperEngine()
        data = engine._parse_methods_excel(xlsx)
        assert data["participants_n"] == 120
        assert data["ethics"] == "已获伦理批准"

    def test_rejects_zip_bomb_even_with_xls_suffix(self, tmp_path, monkeypatch):
        import zipfile
        import pytest
        from src.data import tabular
        from src.paper_writer.paper_engine import PaperEngine

        bomb_path = tmp_path / "disguised.xls"
        with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"0" * 10_000)
        monkeypatch.setattr(tabular, "_MAX_XLSX_UNCOMPRESSED", 4096)

        with pytest.raises(ValueError, match="200 MB"):
            PaperEngine()._parse_methods_excel(bomb_path)

    def test_rejects_encrypted_and_symlink(self, tmp_path, monkeypatch):
        import zipfile
        import pytest
        from src.paper_writer import paper_engine
        from src.paper_writer.paper_engine import PaperEngine

        enc_path = tmp_path / "enc.xlsx"
        with zipfile.ZipFile(enc_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/workbook.xml", b"<workbook/>")
        orig_infolist = zipfile.ZipFile.infolist

        def flagged(self):
            infos = orig_infolist(self)
            infos[0].flag_bits |= 0x1
            return infos

        monkeypatch.setattr(zipfile.ZipFile, "infolist", flagged)
        with pytest.raises(ValueError, match="加密"):
            PaperEngine()._parse_methods_excel(enc_path)

        monkeypatch.setattr(paper_engine, "_is_link", lambda p: True)
        with pytest.raises(ValueError, match="符号链接"):
            PaperEngine()._parse_methods_excel(enc_path)

    def test_import_methods_json_happy_path_and_security_guards(self, tmp_path, monkeypatch):
        import json
        import pytest
        from src.paper_writer import paper_engine
        from src.paper_writer.paper_engine import PaperEngine

        good = tmp_path / "methods.json"
        good.write_text(
            json.dumps({"participants_n": 88, "ethics": "已批准"}),
            encoding="utf-8-sig",
        )
        engine = PaperEngine().import_methods_from_file(str(good))
        assert engine.state.participants_n == 88
        assert engine.state.ethics == "已批准"

        # Non-dict JSON rejected
        arr = tmp_path / "bad.json"
        arr.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match="对象"):
            PaperEngine().import_methods_from_file(str(arr))

        # Oversized JSON (> 10 MB) rejected
        big = tmp_path / "big.json"
        big.write_bytes(b'{"ethics":"' + b"a" * (10 * 1024 * 1024 + 16) + b'"}')
        with pytest.raises(ValueError, match="10 MB"):
            PaperEngine().import_methods_from_file(str(big))

        # Symlinked JSON rejected
        monkeypatch.setattr(paper_engine, "_is_link", lambda p: p == good)
        with pytest.raises(ValueError, match="符号链接"):
            PaperEngine().import_methods_from_file(str(good))

    def test_import_literature_security_and_happy_paths(self, tmp_path, monkeypatch):
        import json
        import pytest
        from src.paper_writer import paper_engine
        from src.paper_writer.paper_engine import PaperEngine

        lit_json = tmp_path / "lit.json"
        lit_json.write_text(
            json.dumps([{"title": "焦虑研究", "authors": ["张三"], "year": "2024"}]),
            encoding="utf-8-sig",
        )
        eng = PaperEngine().import_literature_from_file(str(lit_json))
        assert len(eng.state.user_literature) == 1

        lit_csv = tmp_path / "lit.csv"
        lit_csv.write_text(
            "title,authors,year,journal\n睡眠研究,李四,2025,心理学报\n",
            encoding="utf-8-sig",
        )
        eng2 = PaperEngine().import_literature_from_file(str(lit_csv))
        assert len(eng2.state.user_literature) == 1

        lit_bib = tmp_path / "lit.bib"
        lit_bib.write_text(
            "@article{k1, title={Stress Study}, author={Doe, Jane}, year={2024}, journal={Psy}}\n",
            encoding="utf-8-sig",
        )
        eng3 = PaperEngine().import_literature_from_file(str(lit_bib))
        assert len(eng3.state.user_literature) == 1

        # Non-list JSON rejected
        bad_json = tmp_path / "obj.json"
        bad_json.write_text('{"title": "not a list"}', encoding="utf-8")
        with pytest.raises(ValueError, match="列表"):
            PaperEngine().import_literature_from_file(str(bad_json))

        # Oversized CSV rejected (monkeypatch limit for speed)
        monkeypatch.setattr(paper_engine, "_MAX_IMPORT_BYTES", 32)
        with pytest.raises(ValueError, match="上限"):
            PaperEngine().import_literature_from_file(str(lit_csv))

        # Symlinked .bib rejected
        monkeypatch.setattr(paper_engine, "_MAX_IMPORT_BYTES", 10 * 1024 * 1024)
        monkeypatch.setattr(paper_engine, "_is_link", lambda p: p == lit_bib)
        with pytest.raises(ValueError, match="符号链接"):
            PaperEngine().import_literature_from_file(str(lit_bib))

    def test_http_bounded_response_rejects_oversized_payload(self, monkeypatch):
        import io
        import urllib.request
        import pytest
        from src.paper_writer import literature_crawler, literature_manager

        class _BigResp:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)

            def read(self, n=-1):
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with pytest.raises(OSError, match="上限"):
            literature_crawler._read_bounded_response(_BigResp(b"x" * 100), max_bytes=32)

        monkeypatch.setattr(literature_crawler, "_MAX_HTTP_BYTES", 32)
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=30: _BigResp(b"{" + b" " * 100 + b"}"),
        )
        res = literature_crawler.search_crossref("stress", use_cache=False)
        assert res.total_found == 0 and res.references == []
        assert literature_manager.validate_doi("10.1000/test") is None

    def test_wave36_bounded_http_in_kb_academic_and_polish(self, monkeypatch):
        import io
        import json
        import urllib.request
        from src.paper_writer import literature_crawler, paper_engine
        from src.questionnaire import academic_literature, kb_search

        class _MockResp:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)

            def read(self, n=-1):
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. Oversized responses (> limit) degrade cleanly
        monkeypatch.setattr(literature_crawler, "_MAX_HTTP_BYTES", 32)
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=30: _MockResp(b"{" + b" " * 100 + b"}"),
        )
        assert kb_search.verify_by_doi("10.1000/xyz") is None
        assert academic_literature._search_crossref_scales("anxiety") == []
        polished = paper_engine.polish_with_llm(
            "这是一段足够长的心理学方法学测试正文用于验证润色接口。",
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        )
        assert polished["success"] is False

        # 2. Normal bounded responses still succeed
        monkeypatch.setattr(literature_crawler, "_MAX_HTTP_BYTES", 10 * 1024 * 1024)
        ok_doi = json.dumps(
            {"message": {"title": ["Stress Scale"], "publisher": "APA", "published-print": {"date-parts": [[2024]]}}}
        ).encode("utf-8")
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=30: _MockResp(ok_doi),
        )
        meta = kb_search.verify_by_doi("10.1000/xyz")
        assert meta is not None and meta["verified"] is True and meta["title"] == "Stress Scale"

        ok_polish = json.dumps(
            {"choices": [{"message": {"content": '{"polished_text": "润色后的正文内容。", "changes": ["精简"]}'}}]}
        ).encode("utf-8")
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=30: _MockResp(ok_polish),
        )
        res_ok = paper_engine.polish_with_llm(
            "这是一段足够长的心理学方法学测试正文用于验证润色接口。",
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        )
        assert res_ok["success"] is True and res_ok["polished_text"] == "润色后的正文内容。"

    def test_wave39_psychopy_atomic_write_and_symlink_rejection(self, tmp_path, monkeypatch):
        from pathlib import Path
        import pytest
        from src.experiment_design import psychopy_generator as pg

        exp = pg.PsychoPyExperiment(title="Stroop")
        out_py = tmp_path / "scripts" / "stroop.py"
        script = pg.generate_psychopy_script(exp, output_path=str(out_py))
        assert out_py.exists() and out_py.read_text(encoding="utf-8") == script

        monkeypatch.setattr(pg, "_is_link", lambda p: Path(p) == out_py)
        with pytest.raises(ValueError, match="符号链接"):
            pg.generate_psychopy_script(exp, output_path=str(out_py))

        monkeypatch.setattr(pg, "_is_link", lambda p: Path(p) == out_py.parent)
        with pytest.raises(ValueError, match="符号链接"):
            pg.generate_psychopy_script(exp, output_path=str(out_py))

    def test_wave39_confirm_paper_file_blocks_oversized_before_temp_write(self, monkeypatch):
        import io
        from unittest.mock import MagicMock
        from src.ui import paper_actions

        monkeypatch.setattr(paper_actions, "_MAX_IMPORT_BYTES", 32)
        temp_called = []
        monkeypatch.setattr(
            paper_actions,
            "TemporaryDirectory",
            lambda *a, **kw: temp_called.append(True),
        )

        ui = MagicMock()
        ui.button.return_value = True
        upload = io.BytesIO(b"{" + b"x" * 100 + b"}")
        upload.name = "big.json"
        engine = MagicMock()

        paper_actions.confirm_paper_file(ui, upload, engine, methods=True)
        ui.error.assert_called_once()
        assert "10 MB" in ui.error.call_args.args[0]
        assert temp_called == []
        engine.import_methods_from_file.assert_not_called()

        ui.reset_mock()
        ui.button.return_value = True
        paper_actions.confirm_paper_file(ui, upload, engine, methods=False)
        ui.error.assert_called_once()
        assert temp_called == []
        engine.import_literature_from_file.assert_not_called()
