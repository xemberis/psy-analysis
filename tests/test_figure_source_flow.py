"""会话内合成数据，检查新旧分析共用变量时的图表、收藏和导出。"""
from io import BytesIO
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from src.ui import renderers, undergrad_wizard
from src.visualization import paper_export


PNG = b"\x89PNG\r\n\x1a\nsynthetic"


def test_png_survives_ordinary_rerender_and_invalidates_on_setting_or_sample_change(monkeypatch):
    generated = []

    def render(fig, **opts):
        generated.append(opts)
        return PNG

    monkeypatch.setattr(renderers, "to_paper_png", render)
    app = AppTest.from_string("""
import streamlit as st
from src.ui.renderers import _render_paper_export_button
source = st.radio("来源", ["old", "new"], key="scope")
_render_paper_export_button(object(), 0, snapshot_id=source, chart_key=("散点图", ("a", "b")))
""", default_timeout=30).run()
    app.button(key="paper_gen_0").click().run()
    app.run()
    assert not app.exception and len(app.get("download_button")) == len(generated) == 1
    app.selectbox(key="paper_size_0").select("8×5 英寸").run()
    assert not app.get("download_button")
    app.button(key="paper_gen_0").click().run()
    assert generated[-1]["width_px"] == 2400
    app.radio(key="scope").set_value("new").run()
    assert "_paper_png" not in app.session_state and not app.get("download_button")
    monkeypatch.setattr(renderers, "to_paper_png", lambda *a, **kw: b"broken")
    app.button(key="paper_gen_0").click().run()
    assert not app.exception and not app.get("download_button") and app.warning


def test_similar_figures_from_distinct_analyses_can_be_saved_and_exported_separately(monkeypatch):
    monkeypatch.setattr(undergrad_wizard, "run_export_gate", lambda *_: (True, [], []))
    monkeypatch.setattr(paper_export, "_kaleido_available", lambda: True)
    monkeypatch.setattr(paper_export, "to_paper_png", lambda *a, **kw: PNG)
    app = AppTest.from_string("""
import streamlit as st
import plotly.graph_objects as go
from src.ui.renderers import _render_add_to_collection_button
from src.ui.undergrad_wizard import _render_collection_manager, _render_delivery_package_top_card
source = st.radio("来源", ["snap_first", "snap_second"], key="scope")
fig = go.Figure(go.Bar(x=["a"], y=[7 if source == "snap_first" else 8]))
_render_add_to_collection_button(fig, 0, "柱状图", ["a"], {
    "snapshot_id": source, "test_type": "descriptive", "test_name_zh": "描述统计",
})
_render_collection_manager(source)
_render_delivery_package_top_card(source)
""", default_timeout=30).run()
    app.button(key="coll_add_0").click().run()
    app.radio(key="scope").set_value("snap_second").run()
    assert any("相似图表" in c.value for c in app.caption)
    app.button(key="coll_add_0").click().run()
    state = app.session_state
    coll = state["figure_collection"]
    assert not app.exception and [e.fig_object.data[0].y[0] for e in coll.list_all()] == [7, 8]
    assert not app.get("plotly_chart")
    current = coll.entries[1]
    app.toggle(key=f"coll_load_{current.figure_id}").set_value(True).run()
    assert len(app.get("plotly_chart")) == 1
    app.checkbox(key="delivery_include_figs").check().run()
    app.button(key="delivery_gen").click().run()
    assert state["_delivery_zip_count"] == 1
    with ZipFile(BytesIO(state["_delivery_zip"])) as package:
        text = package.read("README.txt").decode("utf-8-sig")
        assert "snap_first" not in text and "本次分析 · snap_second" in text
    app.radio(key="delivery_figure_scope_snap_second").set_value("全部收藏").run()
    assert "_delivery_zip" not in state
    app.button(key="delivery_gen").click().run()
    assert state["_delivery_zip_count"] == 2
    app.selectbox(key="coll_scope").select("本次分析").run()
    app.button(key="coll_select_all").click().run()
    app.button(key="coll_zip").click().run()
    assert state["_collection_zip_count"] == 1
    app.button(key="coll_batch_del").click().run()
    assert len(coll) == 2
    app.button(key="coll_batch_confirm").click().run()
    assert not app.exception and len(coll) == 1 and coll.entries[0].snapshot_id == "snap_first"
    assert state["_pending_table_save"] and "_collection_zip" not in state and "_delivery_zip" not in state
