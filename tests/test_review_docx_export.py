"""Word 文献综述导出测试（build_review_docx）：返回可重开的 docx 且含标题与正文。"""

import io

from docx import Document

from src.output.docx_exporter import build_review_docx


def test_returns_bytes():
    data = build_review_docx("测试标题", "# 引言\n正文内容")
    assert isinstance(data, bytes)
    assert len(data) > 0


def test_reopenable():
    data = build_review_docx("标题", "一些正文")
    doc = Document(io.BytesIO(data))
    assert len(doc.paragraphs) > 0


def test_title_in_doc():
    data = build_review_docx("独特标题ABC123", "正文")
    doc = Document(io.BytesIO(data))
    assert any("独特标题ABC123" in p.text for p in doc.paragraphs)


def test_markdown_rendered():
    data = build_review_docx("标题", "## 主题一\n这里是正文内容段落")
    doc = Document(io.BytesIO(data))
    texts = [p.text for p in doc.paragraphs]
    assert any("主题一" in t for t in texts)
    assert any("正文内容段落" in t for t in texts)


def test_author_date_optional():
    data = build_review_docx("标题", "正文", author="张三", date="2026-06-02")
    doc = Document(io.BytesIO(data))
    texts = [p.text for p in doc.paragraphs]
    assert any("张三" in t for t in texts)


def test_empty_body_ok():
    data = build_review_docx("仅标题", "")
    doc = Document(io.BytesIO(data))
    assert any("仅标题" in p.text for p in doc.paragraphs)


def test_custom_cover_happy_path_path_and_stream(tmp_path):
    from src.output.docx_exporter import ThesisMeta, build_thesis_with_custom_cover

    cover = Document()
    cover.add_paragraph("自定义封面标题")
    cover_path = tmp_path / "cover.docx"
    cover.save(str(cover_path))

    meta = ThesisMeta(title="测试", abstract="摘要内容", keywords=["心理"])
    from_path = build_thesis_with_custom_cover(str(cover_path), meta, method_md="方法正文")
    doc1 = Document(io.BytesIO(from_path))
    assert any("自定义封面标题" in p.text for p in doc1.paragraphs)
    assert any("摘要内容" in p.text for p in doc1.paragraphs)

    from_stream = build_thesis_with_custom_cover(
        io.BytesIO(cover_path.read_bytes()), meta, method_md="方法正文"
    )
    doc2 = Document(io.BytesIO(from_stream))
    assert any("自定义封面标题" in p.text for p in doc2.paragraphs)


def test_custom_cover_rejects_zip_bomb_encrypted_and_symlink(tmp_path, monkeypatch):
    import zipfile
    import pytest
    from src.data import tabular
    from src.output import docx_exporter
    from src.output.docx_exporter import ThesisMeta, build_thesis_with_custom_cover

    meta = ThesisMeta(title="测试")

    # 1. ZIP bomb via stream
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"0" * 10_000)
    monkeypatch.setattr(tabular, "_MAX_XLSX_UNCOMPRESSED", 4096)
    with pytest.raises(ValueError, match="200 MB"):
        build_thesis_with_custom_cover(io.BytesIO(bomb.getvalue()), meta)

    # 2. Encrypted entry via path
    monkeypatch.setattr(tabular, "_MAX_XLSX_UNCOMPRESSED", 200 * 1024 * 1024)
    enc_path = tmp_path / "enc.docx"
    with zipfile.ZipFile(enc_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"<w:document/>")
    orig_infolist = zipfile.ZipFile.infolist

    def flagged(self):
        infos = orig_infolist(self)
        infos[0].flag_bits |= 0x1
        return infos

    monkeypatch.setattr(zipfile.ZipFile, "infolist", flagged)
    with pytest.raises(ValueError, match="加密"):
        build_thesis_with_custom_cover(str(enc_path), meta)

    # 3. Symlink rejection
    monkeypatch.setattr(docx_exporter, "_is_link", lambda p: True)
    with pytest.raises(ValueError, match="符号链接"):
        build_thesis_with_custom_cover(str(enc_path), meta)


def test_wave44_pdf_exporter_rejects_non_ooxml_and_zip_bomb_before_temp_write(monkeypatch):
    import zipfile
    from src.data import tabular
    from src.output import pdf_exporter

    mkdtemp_called = []
    monkeypatch.setattr(
        pdf_exporter.tempfile,
        "mkdtemp",
        lambda *a, **kw: mkdtemp_called.append(True) or "",
    )

    # 1. Non-ZIP bytes rejected before mkdtemp
    r_bad = pdf_exporter._try_libreoffice(b"not a docx")
    assert r_bad.success is False and "无效" in r_bad.error or "有效" in r_bad.error
    assert mkdtemp_called == []

    # 2. ZIP bomb rejected before mkdtemp in both backends
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"0" * 10_000)
    monkeypatch.setattr(tabular, "_MAX_XLSX_UNCOMPRESSED", 4096)

    r_lo = pdf_exporter._try_libreoffice(bomb.getvalue())
    assert r_lo.success is False and "200 MB" in r_lo.error
    r_com = pdf_exporter._try_word_com(bomb.getvalue())
    assert r_com.success is False
    assert mkdtemp_called == []
