import io
from types import SimpleNamespace

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from src.literature_review.ingest import ingest_files


def _mixed_pdf():
    n, d, num = NameObject, DictionaryObject, NumberObject
    writer = PdfWriter()

    def stream(content):
        obj = DecodedStreamObject()
        obj.set_data(content)
        return obj

    text = writer.add_blank_page(400, 400)
    font = writer._add_object(d({n('/Type'): n('/Font'), n('/Subtype'): n('/Type1'), n('/BaseFont'): n('/Helvetica')}))
    text[n('/Resources')] = d({n('/Font'): d({n('/F1'): font})})
    text[n('/Contents')] = writer._add_object(stream(
        b'BT /F1 10 Tf 20 380 Td (Synthetic text on the first page, long enough to keep while checking the other page.) Tj ET'
    ))
    image = writer.add_blank_page(400, 400)
    pixels = stream(bytes([100, 110, 120]))
    pixels.update(d({n('/Type'): n('/XObject'), n('/Subtype'): n('/Image'), n('/Width'): num(1),
                     n('/Height'): num(1), n('/BitsPerComponent'): num(8), n('/ColorSpace'): n('/DeviceRGB')}))
    image[n('/Resources')] = d({n('/XObject'): d({n('/Im0'): writer._add_object(pixels)})})
    image[n('/Contents')] = writer._add_object(stream(b'q 200 0 0 200 30 30 cm /Im0 Do Q'))
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _word_with_table():
    doc = Document()
    doc.add_paragraph('BEFORE-TABLE')
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = 'MERGED HEADER'
    table.cell(1, 0).text = 'NUMBER ONLY 12'
    table.cell(1, 1).text = 'RESULT CELL'
    doc.add_paragraph('AFTER-TABLE')
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_real_mixed_pdf_and_word_table_keep_readable_content_and_report_loss():
    pdf, broken, word = ingest_files([('mixed.pdf', _mixed_pdf()), ('broken.docx', b'broken'), ('ordered.docx', _word_with_table())])
    assert pdf.extraction_ok and pdf.is_partial
    assert (pdf.pages_extracted, pdf.pages_total) == (1, 2)
    assert any('第 2 页未提取到文字' in warning for warning in pdf.warnings)
    assert 'Synthetic text on the first page' in pdf.full_text
    assert not broken.extraction_ok and broken.warnings
    assert word.extraction_ok and not word.is_partial
    assert word.full_text.count('MERGED HEADER') == 1
    assert word.full_text.index('BEFORE-TABLE') < word.full_text.index('NUMBER ONLY 12') < word.full_text.index('RESULT CELL') < word.full_text.index('AFTER-TABLE')


def test_upload_preflight_does_not_call_ai_and_same_filename_replacement_invalidates(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    from src.llm_gateway import active_config
    from src.ui import literature_review_panel as panel

    active_checks = []
    sent = []
    monkeypatch.setattr(active_config, 'is_llm_active', lambda: active_checks.append(True) or True)

    def summarize(docs, **kwargs):
        sent.append([d.source_filename for d in docs])
        return []

    monkeypatch.setattr(panel, 'summarize_papers', summarize)
    monkeypatch.setattr(panel, 'synthesize_review', lambda *a, **k: SimpleNamespace(markdown='Synthetic review', title='Test', warnings=[], ok=True, error=''))
    app = testing.AppTest.from_string('from src.ui.literature_review_panel import _render_drop_and_review_section\n_render_drop_and_review_section({})').run()
    upload = app.get('file_uploader')[0]
    upload.set_value([('mixed.pdf', _mixed_pdf(), 'application/pdf'), ('readable.txt', b'Complete readable text', 'text/plain')]).run()
    assert not any(button.key == '_lr_drop_run' for button in app.button)
    app.button(key='_lr_drop_check').click().run()
    assert not app.exception and not active_checks and not sent
    assert any('部分提取' in row.value and '1/2' in row.value for row in app.text)
    assert any('第 2 页未提取到文字' in row.value for row in app.warning)
    app.button(key='_lr_drop_run').click().run()
    assert not app.exception and active_checks == [True] and sent == [['readable.txt']]
    assert '1 个文件未纳入摘要' in app.session_state['_lr_drop_review']['markdown']
    app.checkbox(key='_lr_drop_include_partial').check().run()
    app.button(key='_lr_drop_run').click().run()
    assert sent[-1] == ['mixed.pdf', 'readable.txt']
    assert '1 个文件仅使用提取到的部分文字' in app.session_state['_lr_drop_review']['markdown']
    app.get('file_uploader')[0].set_value([('mixed.pdf', b'not the original fixture', 'application/pdf'),
                                         ('readable.txt', b'Complete readable text', 'text/plain')]).run()
    assert not app.exception and not any(button.key == '_lr_drop_run' for button in app.button)
    assert len(sent) == 2
