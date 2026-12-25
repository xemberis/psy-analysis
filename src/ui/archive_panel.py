"""分析档案的本地查找、报告预览和数据恢复。"""
import streamlit as st

from src.data.inspector import inspect_dataframe
from src.ui.upload_state import commit_loaded_dataset
from src.utils.archive_manager import list_archives, load_archive


PAGE_SIZE = 20


def matching_archives(entries, query="", tag=None):
    terms = query.casefold().split()
    selected = []
    for entry in entries:
        if tag is not None and tag != entry.get("tag"):
            continue
        content = " ".join(str(entry.get(k, "")) for k in (
            "timestamp", "archive_id", "file_name", "test_name_zh", "test_type", "tag"
        )).casefold()
        if all(word in content for word in terms):
            selected.append(entry)
    return selected


def _settings_rows(record):
    """给单份预览与两份对照提供相同口径。旧档案未保存的信息不作推断。"""
    config = record.get("params")
    config = config if isinstance(config, dict) else {}
    method = record.get("test_name_zh") or record.get("test_type") or "未记录"
    rows = {"归档方法": method}
    for field, label in (("dependent_vars", "分析变量"), ("independent_vars", "自变量或分组"),
                         ("covariates", "协变量"), ("scale_items", "量表题项")):
        columns = config.get(field)
        if isinstance(columns, list) and columns:
            rows[label] = "、".join(map(str, columns))
    level = config.get("confidence_level")
    if type(level) in (float, int) and 0 < level < 1 and record.get("test_type", "").endswith("ttest"):
        rows["归档设置的置信水平"] = f"{level * 100:.10g}%"
    if record.get("test_type") == "one_sample_ttest" and config.get("test_value") is not None:
        rows["检验值"] = str(config["test_value"])
    strategies = {"listwise": "按全表数值列删除含缺失的行", "pairwise": "逐对处理",
                  "mean_imputation": "均值插补", "drop_column": "删除高缺失列"}
    strategy = config.get("missing_strategy")
    if isinstance(strategy, str):
        rows["缺失处理"] = strategies.get(strategy, strategy)
    meta = config.get("missing_meta")
    if isinstance(meta, dict):
        from src.analysis.data_quality import listwise_audit

        for key, label in (("original_n", "原始行数"), ("rows_removed", "预处理排除行数"),
                           ("n_after", "预处理后保留行数"), ("cols_removed", "预处理移除列数")):
            if type(meta.get(key)) is int:
                rows[label] = str(meta[key])
        exclusions = listwise_audit(meta)
        if exclusions:
            counts = exclusions["列表删除汇总"].iloc[0]
            for label in ("检查数值列数", "仅一列缺失", "多列同时缺失", "仅计划列缺失", "仅其他列缺失", "两类列均缺失"):
                if label in counts:
                    rows[label if label == "检查数值列数" else label + "行数"] = str(counts[label])
        for key, label in (("oob_intercepted", "越界值拦截"), ("imputed_cells", "已插补"),
                           ("unfilled_cells", "无法插补")):
            counts = meta.get(key)
            if isinstance(counts, dict) and all(type(n) is int for n in counts.values()):
                rows[label] = f"{sum(counts.values())} 个单元格"
    sample = config.get("sample_record")
    if isinstance(sample, dict):
        for field in ("缺少分组", "测量缺失或非数值", "实际使用"):
            if type(sample.get(field)) is int:
                unit = "完整配对" if field == "实际使用" and sample.get("单位") == "完整配对" else "行"
                rows["检验阶段" + field] = f"{sample[field]} {unit}"
    if record.get("snapshot_id"):
        rows["原分析快照"] = str(record["snapshot_id"])
    return rows


def render_archive_settings(record):
    rows = _settings_rows(record)
    for label, text in rows.items():
        st.text(f"{label}  {text}")
    if "预处理后保留行数" in rows and "检验阶段实际使用" not in rows:
        st.caption("预处理后保留的行数可能与各项检验的有效样本量不同。请核对归档报告。")
    redacted = record.get("privacy_redaction") or {}
    if isinstance(redacted, dict) and any(redacted.values()):
        st.caption("档案副本经过脱敏，可能移除了列、替换了标识符或隐藏了敏感文本。请核对后再分析。")
    if record.get("format_version") != 2:
        st.caption("旧版档案没有完整校验和列类型记录，请检查编号、缺失标记和前导零。")
    elif record.get("text_fallback"):
        st.caption("部分混合或特殊类型已按文本恢复，请核对变量类型。")


def _summary(record):
    keys = ("params", "test_name_zh", "test_type", "privacy_redaction", "snapshot_id", "format_version")
    info = {k: record[k] for k in keys if k in record}
    info["text_fallback"] = any(t.get("text_fallback") for t in (record.get("df_schema") or {}).get("types", []))
    return info


def _comparison_rows(archive_ids):
    from src.utils.privacy_ethics import redact_sensitive_text

    def fields(archive_id):
        saved = load_archive(archive_id, include_data=False, include_report=False)
        if saved is None:
            raise ValueError("档案不存在")
        record = saved["params"]
        summary = {
            "档案编号": archive_id, "归档时间": record["timestamp"][:19].replace("T", " "),
            "来源文件": record.get("file_name") or "未记录", **_settings_rows(record),
        }
        return {key: redact_sensitive_text(value)[0] for key, value in summary.items()}

    first, second = map(fields, archive_ids)
    return [
        {"项目": key, "档案一": first.get(key, "未记录"), "档案二": second.get(key, "未记录")}
        for key in dict.fromkeys([*first, *second])
    ]


def _render_comparison(entries):
    labels = {
        item["archive_id"]: (
            f"{item['timestamp'][:16].replace('T', ' ')} · "
            f"{item.get('file_name') or item.get('test_name_zh') or '研究记录'} · {item['archive_id'][:8]}"
        ) for item in entries
    }
    selection = st.multiselect("选择两份档案对照设置", list(labels), max_selections=2,
                               format_func=lambda key: labels.get(key, key), key="archive_compare")
    if len(selection) != 2 or any(key not in labels for key in selection):
        return
    try:
        rows = _comparison_rows(selection)
    except (ValueError, KeyError, OSError, TypeError, AttributeError, RecursionError, OverflowError):
        st.warning("其中一份档案的设置无法读取，当前研究已保留。")
        return
    from src.ui.renderers import render_archived_comparison
    render_archived_comparison(rows, selection)


def _select_record(archive_id, preview):
    loaded = load_archive(archive_id, include_data=not preview)
    if loaded is None:
        raise ValueError("找不到档案")
    record = loaded["params"]
    summary = _summary(record)
    name = record.get("file_name") or "存档数据"
    if preview:
        st.text(name)
        render_archive_settings(summary)
        report = loaded.get("report")
        if report:
            from src.ui.renderers import render_archived_report
            render_archived_report(report, archive_id)
        else:
            st.info("该档案没有保存报告正文。")
        return
    frame = loaded["df"]
    commit_loaded_dataset(
        st.session_state, dataframe=frame, file_name=name, inspector=inspect_dataframe(frame),
        identity=(name, len(frame), archive_id), source="archive",
        meta={"source_type": "存档", "row_count": len(frame), "col_count": len(frame.columns)},
    )
    st.session_state.archive_tag = record.get("tag", "")
    st.session_state["_loaded_params"] = summary
    st.session_state["_pending_widget_resets"] = ["request_input", "ttest_confidence", "archive_tag_input"]
    st.session_state["_project_restore_notice"] = f"已加载存档数据「{name}」，请重新运行分析。"
    st.rerun()


def render_archive_panel():
    entries = list_archives()
    if not entries:
        st.caption("暂无存档。完成分析后会自动保存。")
        return
    st.caption(f"当前索引有 {len(entries)} 条档案，最多显示最近 200 条。")
    tags = sorted({e["tag"] for e in entries if e.get("tag")})
    tag = None
    if tags:
        tag = st.selectbox("按标签筛选", [None, *tags], format_func=lambda value: "全部标签" if value is None else value,
                           key="archive_filter_tag")
    query = st.text_input("搜索档案", placeholder="文件、日期、标签、方法或编号", key="archive_search")
    entries = matching_archives(entries, query, tag)
    if not entries:
        st.info("没有符合条件的档案，请检查关键词和标签。")
        return
    pages = (len(entries) + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.selectbox("档案页码", range(1, pages + 1), key="archive_page") if pages > 1 else 1
    start = (page - 1) * PAGE_SIZE
    st.caption(f"显示 {start + 1} 至 {min(start + PAGE_SIZE, len(entries))}，共 {len(entries)} 条。")
    preview = st.toggle("仅查看归档报告和设置", key="archive_preview_only")
    st.caption("预览不会读取数据表或切换当前研究。" if preview else
               "点击档案会替换当前表格和结果。只查报告时请开启上方预览。")
    if preview and len(entries) >= 2:
        _render_comparison(entries)
    for i, entry in enumerate(entries[start:start + PAGE_SIZE], start):
        date = entry["timestamp"][:16].replace("T", " ")
        tag_label = f" [{entry['tag']}]" if entry.get("tag") else ""
        method = entry.get("test_name_zh") or entry.get("test_type") or "研究记录"
        label = f"{date} · {method}{tag_label}"
        archive_id = entry["archive_id"]
        if st.button(label, key=f"archive_{i}_{archive_id[:8]}", width="stretch",
                     help=f"{entry.get('file_name', '')} · {entry.get('n_rows', '未知')} 行 · {archive_id[:8]}"):
            try:
                _select_record(archive_id, preview)
            except (ValueError, KeyError, OSError, TypeError, AttributeError, RecursionError, OverflowError):
                st.error("存档数据无法恢复，已保留当前研究。请核对档案文件。")
