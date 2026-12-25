"""统一工作区 → 论文写作同步服务（收敛 #L2 双论文写作入口的数据共享）。"""

from __future__ import annotations

from typing import Any, Dict


def sync_workspace_to_paper_engine(session_state: Any, *, overwrite: bool = False) -> Dict[str, int]:
    """将当前研究工作区的课题、假设、分析结果与卡片无损同步到 PaperEngine。

    返回同步计数字典 ``{"fields_updated": int, "analyses_synced": int}``。
    """
    from src.paper_writer import PaperEngine
    from src.ui.state_keys import ANALYSIS_CARDS_KEY

    engine = session_state.get("paper_engine")
    if engine is None:
        engine = PaperEngine()
        session_state["paper_engine"] = engine

    state = engine.state
    fields_updated = 0
    analyses_synced = 0

    wiz = session_state.get("undergrad_wizard_data") or {}
    upstream = session_state.get("upstream_state") or {}

    # 1. 同步主题 / 标题 / 研究问题 / 假设
    topic = wiz.get("title") or upstream.get("topic") or ""
    if topic and (overwrite or not state.topic):
        state.topic = str(topic)
        fields_updated += 1

    rq = wiz.get("research_q") or upstream.get("research_question") or ""
    if rq and (overwrite or not state.research_questions):
        state.research_questions = [str(rq)]
        fields_updated += 1

    hyp = wiz.get("hypothesis") or ""
    if hyp and (overwrite or not state.hypotheses):
        state.hypotheses = [str(hyp)]
        fields_updated += 1

    # 2. 同步被试人数（来自当前有效数据）
    df = session_state.get("df")
    if df is not None and hasattr(df, "__len__") and len(df) > 0:
        if overwrite or not state.participants_n:
            state.participants_n = int(len(df))
            fields_updated += 1

    # 3. 同步最近一次分析输出到 PaperEngine 与 ANALYSIS_CARDS_KEY
    active = session_state.get("analysis_output")
    if isinstance(active, dict) and active.get("result") is not None:
        test_type = str(active.get("test_type") or "analysis")
        snap_id = active.get("snapshot_id")
        existing = (state.analysis_results or {}).get(test_type)
        existing_snap = existing.get("snapshot_id") if isinstance(existing, dict) else None
        if overwrite or existing is None or (snap_id and snap_id != existing_snap):
            engine.import_analysis_results({test_type: active})
            analyses_synced += 1

        # 同步生成结构化结果卡供交付包中心消费
        try:
            from src.analysis.result_card import build_card_from_output
            cards = list(session_state.get(ANALYSIS_CARDS_KEY) or [])
            card = build_card_from_output(active)
            # 按 (method_id, snapshot_id) 去重替换
            card_meta_key = (card.method_id, snap_id)
            cards = [
                c for c in cards
                if (getattr(c, "method_id", None) if not isinstance(c, dict) else c.get("method_id"),
                    getattr(c, "provenance", {}).get("snapshot_id") if not isinstance(c, dict) else (c.get("provenance") or {}).get("snapshot_id"))
                != card_meta_key
            ]
            if snap_id:
                card.provenance["snapshot_id"] = snap_id
            cards.append(card)
            session_state[ANALYSIS_CARDS_KEY] = cards
        except Exception:
            pass

    return {"fields_updated": fields_updated, "analyses_synced": analyses_synced}
