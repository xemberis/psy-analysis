"""分析 Pipeline 保存与复跑

将分析历史记录为可重放的 pipeline，支持：
- 保存当前分析计划到 pipeline
- 复跑整个 pipeline（重新执行所有分析步骤）
- 导出/导入 pipeline（JSON）
"""
from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

if TYPE_CHECKING:
    from src.parser.intent_resolver import AnalysisPlan

from config.settings import get_test_name
from src.analysis.fingerprint import frame_digest
from src.utils.pipeline_recipe import (
    MAX_RECIPE_SIZE, bind_recipe_columns, decode_recipe, required_recipe_columns,
)
from src.utils.workspace import _serialize_plan


_MISSING_LABELS = {
    "listwise": "列表删除", "pairwise": "成对删除",
    "mean_imputation": "均值插补", "drop_column": "删除高缺失列",
}
_CHECKPOINT = "_pipeline_checkpoint"
_MAX_SAVED_TABLE_BYTES = 24 * 1024 * 1024


@dataclass
class PipelineStep:
    """Pipeline 中的单个分析步骤"""
    plan: AnalysisPlan
    result_summary: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass
class AnalysisPipeline:
    """可保存、可复跑的分析 Pipeline"""
    name: str = "未命名Pipeline"
    steps: List[PipelineStep] = field(default_factory=list)
    created_at: str = ""
    source_df_hash: str = ""  # 用于验证数据源是否一致
    imported_recipe: bool = False


@dataclass
class ReplayCheckpoint:
    """仅在当前会话保存各步的汇总表。原始数据、完整结果对象和分析计划不写入此处。"""
    fingerprint: str
    changed_source: bool = False
    rows: dict[int, dict] = field(default_factory=dict)
    table_bytes: int = 0
    workbook: bytes | None = None


def _replay_fingerprint(pipeline, df):
    if df is None:
        return ""
    try:
        digest = frame_digest(df)
        metadata = json.dumps([
            st.session_state.get("_active_project_id"),
            pipeline.imported_recipe,
            [vars(step.plan) for step in pipeline.steps],
        ], sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        # 包含自定义评分矩阵等无法完整比较的配置时，本轮仍可运行，禁止复用。
        return ""
    return sha256((digest + metadata).encode("utf-8")).hexdigest()


def _get_df_hash(df: pd.DataFrame) -> str:
    """计算完整数据指纹，识别前五行之后的改动。"""
    try:
        return frame_digest(df)
    except (TypeError, ValueError, OverflowError):
        return ""


def save_current_analysis_to_pipeline(name: str = "") -> bool:
    """将当前 analysis_output 和 plan 保存到 pipeline。

    返回是否保存成功。
    """
    plan = st.session_state.get("plan")
    output = st.session_state.get("analysis_output")
    df = st.session_state.get("df")

    if plan is None or output is None:
        return False
    if any(err.get("severity") == "error" for err in output.get("errors", []) if isinstance(err, dict)):
        return False

    if st.session_state.get("analysis_pipeline") is None:
        st.session_state.analysis_pipeline = AnalysisPipeline()

    pipeline = st.session_state.analysis_pipeline
    if not pipeline.steps:
        pipeline.source_df_hash = _get_df_hash(df) if df is not None else ""

    step = PipelineStep(
        plan=deepcopy(output.get("plan") or plan),
        result_summary={
            "test_type": output.get("test_type", ""),
            "test_name_zh": output.get("test_name_zh", ""),
        },
        timestamp=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    pipeline.steps.append(step)
    st.session_state.pop(_CHECKPOINT, None)
    return True


def replay_pipeline(df: pd.DataFrame = None) -> List[Dict]:
    """复跑当前 pipeline 中的所有步骤。

    参数：
        df: 用于复跑的数据集，默认使用 session_state.df

    返回：
        每个步骤的结果列表
    """
    pipeline = st.session_state.get("analysis_pipeline")
    if pipeline is None or not pipeline.steps:
        return []

    if df is None:
        df = st.session_state.get("df")
    if df is None:
        raise ValueError("没有可用数据，无法复跑 Pipeline。")

    return [_run_step(df, step, index) for index, step in enumerate(pipeline.steps, 1)]


def _run_step(df, step, index):
    from src.analysis.runner import AnalysisRegistry, run_analysis

    row = {"step": index, "test_type": step.plan.test_type}
    try:
        if not df.columns.is_unique:
            raise ValueError("当前数据包含重名列，请先修改为唯一列名。")
        if step.plan.test_type == "ai_item_review":
            raise ValueError("批量复跑仅执行本地分析。需要外部模型的题目预审请在对应页面单独处理。")
        if step.plan.test_type not in AnalysisRegistry:
            raise ValueError("当前版本未提供该分析方法，请检查步骤设置。")
        missing = [col for col in required_recipe_columns(step.plan) if col not in df.columns]
        if missing:
            raise ValueError("当前数据缺少列：" + "、".join(missing))
        output = run_analysis(df, deepcopy(step.plan))
        failures = [err.get("message", "检验未完成") for err in output.get("errors", [])
                    if err.get("severity") == "error"]
        row.update(success=not failures, output=output, error="；".join(failures))
    except Exception as exc:
        row.update(success=False, error=str(exc))
    return row


def _step_summary(row):
    from src.output.result_tables import analysis_tables

    output = row.pop("output", {})
    meta = output.get("missing_meta") or {}
    row.update(
        test_name=output.get("test_name_zh") or get_test_name(row["test_type"]),
        original_n=meta.get("original_n"), retained_n=meta.get("n_after"),
        description=meta.get("description_zh"), snapshot_id=output.get("snapshot_id"),
        warnings=[e.get("message", "") for e in output.get("errors", []) if e.get("severity") == "warning"],
        tables={},
    )
    if row["success"]:
        try:
            row["tables"] = analysis_tables(output)
        except ValueError:
            row["warnings"].append("本步检验已完成，但结果不含支持导出的汇总表。")
    row["size"] = sum(int(table.memory_usage(deep=True).sum()) for table in row["tables"].values())
    return row


def _run_remaining(df, pipeline, checkpoint, progress):
    """按步骤保存。页面在运行中重绘时，下一次只需重试未成功的步骤。"""
    checkpoint.workbook = None
    for index, step in enumerate(pipeline.steps, 1):
        previous = checkpoint.rows.get(index, {})
        if previous.get("success"):
            continue
        progress(index, len(pipeline.steps))
        summary = _step_summary(_run_step(df, step, index))
        checkpoint.rows[index] = summary
        checkpoint.table_bytes += summary["size"] - previous.get("size", 0)
        if checkpoint.table_bytes > _MAX_SAVED_TABLE_BYTES:
            st.session_state.pop(_CHECKPOINT, None)
            checkpoint.fingerprint = ""


def export_pipeline() -> str:
    """将当前 pipeline 导出为 JSON 字符串。"""
    pipeline = st.session_state.get("analysis_pipeline")
    if pipeline is None:
        return "{}"

    steps_data = []
    for step in pipeline.steps:
        steps_data.append({
            "plan": _serialize_plan(step.plan),
            "result_summary": step.result_summary,
            "timestamp": step.timestamp,
        })

    data = {
        "name": pipeline.name,
        "created_at": pipeline.created_at,
        "source_df_hash": pipeline.source_df_hash,
        "steps": steps_data,
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


def import_pipeline(json_str: str) -> bool:
    """Load a validated local recipe without executing its steps."""
    try:
        plans = decode_recipe(json_str)
    except ValueError:
        return False
    _load_recipe(plans)
    return True


def _load_recipe(plans: list[AnalysisPlan]):
    st.session_state.pop(_CHECKPOINT, None)
    st.session_state.analysis_pipeline = AnalysisPipeline(
        name="导入的分析方案",
        steps=[PipelineStep(p, {"test_name_zh": get_test_name(p.test_type)}) for p in plans],
        imported_recipe=True,
    )


def clear_pipeline():
    """清空当前 pipeline。"""
    st.session_state.pop(_CHECKPOINT, None)
    st.session_state.analysis_pipeline = AnalysisPipeline()


def _preview_column_mapping(plans: list[AnalysisPlan], df, payload: bytes) -> dict[str, str]:
    if df is None:
        return {}
    required = list(dict.fromkeys(col for plan in plans for col in required_recipe_columns(plan)))
    missing = [col for col in required if col not in df.columns]
    if not missing:
        return {}
    if len(missing) > 24:
        st.caption("缺少的列超过 24 个，请先对齐文件表头，再载入方案。")
        return {}

    counts = Counter(df.columns)
    targets = [
        col for col, count in counts.items()
        if isinstance(col, str) and col.strip() and len(col) <= 200 and count == 1 and col not in required
    ]
    if not targets:
        st.caption("没有可用于映射的唯一列名。可以按原列名载入，再换用匹配的数据。")
        return {}
    st.caption("可手动把缺少的列对应到当前数据。请核对含义、单位和编码；系统不会按相似名称猜测。")
    fingerprint = sha256(payload + repr(tuple(df.columns)).encode()).hexdigest()[:16]
    mapping = {}
    for index, source in enumerate(missing):
        left, right = st.columns([1, 2])
        left.text(source)
        selected = right.selectbox(
            "对应当前列", options=[None, *targets], key=f"pipe_map_{fingerprint}_{index}",
            format_func=lambda name: "保持原列名" if name is None else name,
        )
        if selected is not None:
            mapping[source] = selected
    return mapping


def _render_replay_results(checkpoint, total, *, workbook=False):
    """显示保存的汇总表和逐步诊断，不重新跑统计分析。"""
    from src.ui.renderers import render_pipeline_workbook

    results = list(checkpoint.rows.values())
    success = sum(1 for r in results if r["success"])
    if len(results) < total:
        st.warning(f"上次复跑中断，已完成 {success}/{total} 步。")
    elif success == total:
        st.success(f"Pipeline 复跑完成，{success}/{total} 步成功。")
    else:
        st.warning(f"Pipeline 复跑完成，{success}/{total} 步成功。")
    if not results:
        return
    summary_frame = pd.DataFrame([{
        "步骤": row["step"], "方法": row["test_name"], "状态": "完成" if row["success"] else "未完成",
        "原始行数": row["original_n"], "预处理保留": row["retained_n"], "警告数": len(row["warnings"]),
    } for row in results])
    st.dataframe(summary_frame, hide_index=True, width="stretch")
    if workbook:
        try:
            checkpoint.workbook = render_pipeline_workbook(results, summary_frame, checkpoint.workbook)
        except (ImportError, ValueError, OSError, TypeError) as exc:
            st.warning(f"工作簿生成失败。已完成步骤仍可查看。{exc}")
    st.caption("预处理保留行数可能与检验样本量不同。本次复跑不替换下方的当前分析。")
    for row in results:
        if not row["success"]:
            st.error(f"步骤 {row['step']}（{row['test_name']}）未完成。")
            st.text(row["error"])
            continue
        with st.expander(f"第 {row['step']} 步 · {row['test_name']}"):
            if row["description"]:
                st.text(row["description"])
            for warning in row["warnings"]:
                st.text(warning)
            for title, table in row["tables"].items():
                if title == "分析记录":
                    continue
                st.caption(title)
                st.dataframe(table, width="stretch", hide_index=isinstance(table.index, pd.RangeIndex))
            if row["snapshot_id"]:
                st.caption(f"分析快照编号 {row['snapshot_id']}")


def render_pipeline_ui():
    """在 Streamlit 中渲染 Pipeline 管理 UI"""
    from src.ui.renderers import render_private_pipeline_backup, render_recipe_download

    pipeline = st.session_state.get("analysis_pipeline")
    if pipeline is None:
        st.session_state.analysis_pipeline = AnalysisPipeline()
        pipeline = st.session_state.analysis_pipeline

    st.subheader("📊 分析 Pipeline")
    if pipeline.steps:
        st.caption("方案和复跑结果仅保留在当前会话。切换项目或开始新研究前，请下载方案和所需的工作簿。")
    if st.session_state.pop("_pipe_loaded_notice", False):
        st.success("已载入方案，尚未运行。请确认数据后点击「复跑 Pipeline」。")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("➕ 保存当前分析", width="stretch", key="pipe_save"):
            if save_current_analysis_to_pipeline():
                st.success("已保存到 Pipeline！")
                st.rerun()
            else:
                st.warning("没有可保存的分析结果。")
    with col2:
        replay = st.button("▶ 复跑 Pipeline", width="stretch", key="pipe_replay",
                           disabled=not pipeline.steps or st.session_state.get("df") is None)
    with col3:
        if pipeline.steps:
            render_recipe_download([step.plan for step in pipeline.steps])
    with col4:
        if st.button("🗑 清空", width="stretch", key="pipe_clear"):
            clear_pipeline()
            st.success("Pipeline 已清空。")
            st.rerun()

    workbook = pipeline.steps and st.checkbox(
        "复跑时同时生成 Excel 工作簿", key="pipe_workbook",
        help="可在复跑结束后勾选，无需重新计算。每步分表，失败步骤只标记状态。",
    )
    df = st.session_state.get("df")
    checkpoint = st.session_state.get(_CHECKPOINT)
    fingerprint = _replay_fingerprint(pipeline, df) if replay or checkpoint else ""
    if checkpoint and (not fingerprint or checkpoint.fingerprint != fingerprint):
        st.session_state.pop(_CHECKPOINT, None)
        checkpoint = None
        st.caption("当前项目、数据或分析步骤已改变，已撤下上次复跑的结果。")
    resume = False
    if checkpoint and not replay:
        remaining = len(pipeline.steps) - sum(1 for row in checkpoint.rows.values() if row["success"])
        if remaining:
            resume = st.button(f"继续未完成的 {remaining} 步", key="pipe_resume",
                               help="保留已成功的步骤，仅重试失败和中断后尚未执行的步骤。")
        if st.button("清除本次复跑结果", key="pipe_discard"):
            st.session_state.pop(_CHECKPOINT, None)
            st.rerun()

    if replay or resume:
        if replay:
            changed = bool(pipeline.source_df_hash and pipeline.source_df_hash != _get_df_hash(df))
            checkpoint = ReplayCheckpoint(fingerprint, changed_source=changed)
            if fingerprint:
                st.session_state[_CHECKPOINT] = checkpoint
        status = st.empty()
        try:
            _run_remaining(df, pipeline, checkpoint, lambda i, n: status.progress(
                (i - 1) / n, text=f"正在复跑第 {i}/{n} 步…",
            ))
        finally:
            status.empty()
        if checkpoint.fingerprint:
            # 数据来源提醒在重绘后继续保留。刷新继续按钮状态，防止看到旧步骤数。
            st.rerun()

    if checkpoint:
        if checkpoint.changed_source:
            st.warning("当前数据与首次保存步骤时不同。本次复跑使用当前工作区的数据。")
        if not checkpoint.fingerprint:
            st.caption("本次汇总较大或无法完整核对输入，仅在本页展示。请及时下载。")
        else:
            st.caption("本次汇总只保存在当前会话。复跑 Pipeline 会重新执行所有步骤。")
        _render_replay_results(checkpoint, len(pipeline.steps), workbook=workbook)

    with st.expander("载入或交换分析方案（JSON）"):
        st.caption("方案只含方法、列名和设置，不含数据行、结果和原始分析描述。载入不会运行分析。")
        upload = st.file_uploader("上传分析方案", type=["json"], key="pipe_upload")
        if upload is not None:
            try:
                if upload.size > MAX_RECIPE_SIZE:
                    raise ValueError("方案超过 128 KB，未载入。")
                payload = upload.getvalue()
                imported_plans = decode_recipe(payload)
            except ValueError as exc:
                st.error(str(exc))
            else:
                df = st.session_state.get("df")
                mapping = _preview_column_mapping(imported_plans, df, payload)
                bound_plans = imported_plans
                valid_mapping = True
                if mapping:
                    try:
                        bound_plans = bind_recipe_columns(imported_plans, mapping, list(df.columns))
                    except ValueError as exc:
                        st.error(str(exc))
                        valid_mapping = False
                st.dataframe(pd.DataFrame([
                    {
                        "步骤": index,
                        "方法": get_test_name(plan.test_type),
                        "所需列": "、".join(required_recipe_columns(original)) or "自动使用数值列",
                        **({"映射后列": "、".join(required_recipe_columns(plan))}
                           if mapping and valid_mapping else {}),
                        "缺失处理": _MISSING_LABELS[getattr(plan, "missing_strategy", "listwise")],
                        "检验参照值": plan.test_value,
                        "缺少列": "、".join(col for col in required_recipe_columns(plan) if col not in df.columns)
                        if df is not None else "尚未提供数据",
                    }
                    for index, (original, plan) in enumerate(zip(imported_plans, bound_plans), 1)
                ]), hide_index=True, width="stretch")
                if st.button("载入并替换当前方案", key="pipe_load", disabled=not valid_mapping):
                    _load_recipe(bound_plans)
                    st.session_state["_pipe_loaded_notice"] = True
                    st.rerun()
        if pipeline.steps:
            render_private_pipeline_backup(export_pipeline())

    if pipeline.steps:
        st.markdown(f"**当前 Pipeline**：{len(pipeline.steps)} 步")
        for i, step in enumerate(pipeline.steps):
            test_name = step.result_summary.get("test_name_zh", step.plan.test_type)
            st.caption(f"步骤 {i+1}：{test_name} ({step.timestamp})")
    else:
        st.info("暂无保存的分析步骤。执行分析后点击「保存当前分析」即可构建 Pipeline。")
