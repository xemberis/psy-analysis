"""Build a standalone analysis report from the saved result, not live input rows."""

from html import escape

import pandas as pd

from src.analysis.data_quality import LISTWISE_NOTE, imputation_audit, listwise_audit
from src.analysis.correlation import CorrResult
from src.output.result_tables import saved_details
from src.output.interpretation import generate_interpretation
from src.version import APP_VERSION_LABEL


def _text(value) -> str:
    return escape(str(value))


def build_analysis_html(output: dict) -> str:
    """Render a local/downloadable report with the analysis-time preprocessing record."""
    plan = output.get("plan")
    result = output.get("result")
    method = output.get("test_name_zh") or output.get("test_type") or "未记录"
    if getattr(result, "is_welch", False):
        method = f"{method}（Welch 校正）"
    fields = [
        ("检验方法", method),
        ("导出工具版本", APP_VERSION_LABEL),
        ("分析快照编号", output.get("snapshot_id") or "未记录"),
    ]
    if output.get("_workspace_summary"):
        fields.append(("结果来源", "项目快照中的汇总表，未重新分析。"))
    for label, field in (
        ("因变量 / 分析变量", "dependent_vars"),
        ("自变量 / 分组变量", "independent_vars"),
        ("协变量", "covariates"),
        ("量表题项", "scale_items"),
    ):
        values = getattr(plan, field, None)
        if values:
            fields.append((label, "、".join(map(str, values))))
    test_value = getattr(plan, "test_value", None)
    if test_value is not None:
        fields.append(("单样本参照值", test_value))
    if output.get("test_type") == "partial_corr" and len(getattr(plan, "dependent_vars", None) or ()) >= 3:
        fields.append(("偏相关控制规则", "每一变量对控制所选的其他变量。"))

    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>心理学数据分析报告</title>",
        "<style>",
        "body{font-family:'Microsoft YaHei',system-ui,sans-serif;max-width:900px;margin:auto;padding:2rem;line-height:1.55}",
        "h1,h2{color:#203f59}dt{font-weight:600}dd{margin:0 0 .65rem}",
        "table{border-collapse:collapse}th,td{border:1px solid #c7c7c7;padding:.4rem}th{background:#f2f2f2}",
        ".table-wrap{overflow-x:auto}.result-text{white-space:pre-wrap}dd,p,.result-text{overflow-wrap:anywhere}",
        "@media(max-width:600px){body{padding:1rem}h1{font-size:1.45rem}h2{font-size:1.15rem}}",
        "@media print{body{padding:0;font-size:10pt}tr,h2{break-inside:avoid}h2{break-after:avoid}",
        ".table-wrap{overflow:visible}table{width:100%;font-size:9pt}td,th{padding:.2rem;overflow-wrap:anywhere}}",
        "</style></head><body><main>",
        "<h1>心理学数据分析报告</h1>",
        "<h2>分析记录</h2><dl>",
    ]
    parts.extend(f"<dt>{label}</dt><dd>{_text(value)}</dd>" for label, value in fields)
    parts.extend(["</dl>", "<h2>缺失值处理</h2>"])
    meta = output.get("missing_meta") or {}
    if meta.get("description_zh"):
        parts.append(f"<p>{_text(meta['description_zh'])}</p>")
    if all(meta.get(key) is not None for key in ("original_n", "rows_removed", "n_after")):
        parts.append(
            f"<p>原始输入：{_text(meta['original_n'])} 行；"
            f"预处理排除：{_text(meta['rows_removed'])} 行；"
            f"预处理后保留：{_text(meta['n_after'])} 行。</p>"
        )
        parts.append("<p>预处理保留行数不等于检验最终 N；分组缺失等情况可能在检验时进一步排除。</p>")
    else:
        parts.append("<p>该结果未记录完整的预处理行数，不能用当前工作区数据代替。</p>")

    exclusions = listwise_audit(meta)
    for title, table in exclusions.items():
        parts.append(f"<h3>{_text(title)}</h3><div class='table-wrap'>")
        parts.append(table.to_html(index=False, escape=True))
        parts.append("</div>")
    if exclusions:
        parts.append(f"<p>{_text(LISTWISE_NOTE)}</p>")
    audit = imputation_audit(meta)
    if not audit.empty:
        parts.append("<h3>逐列插补记录</h3><div class='table-wrap'>")
        parts.append(audit.to_html(index=False, escape=True))
        parts.append("</div><p>计数单位为单元格。越界值先转缺失，再参与待填充计数。</p>")

    desc = output.get("descriptive")
    if isinstance(desc, pd.DataFrame) and not desc.empty:
        parts.append("<h2>描述性统计</h2><div class='table-wrap'>")
        parts.append(desc.to_html(index=not isinstance(desc.index, pd.RangeIndex), escape=True, na_rep="—"))
        parts.append("</div>")
    details = saved_details(output)
    for title, table in details.items():
        if table is desc:
            continue
        parts.append(f"<h2>{_text(title)}</h2><div class='table-wrap'>")
        # 小的标准化效应仍须可见，不能在导出时被固定小数位抹为零。
        number_format = "{:.10g}".format if output.get("test_type") in ("mediation", "serial_mediation") else None
        parts.append(table.to_html(index=not isinstance(table.index, pd.RangeIndex), escape=True,
                                   na_rep="—", float_format=number_format))
        parts.append("</div>")
        if isinstance(result, CorrResult) or title == "逐对相关结果":
            parts.append("<p>每行显示实际使用的样本量。横线表示该项无法估计。</p>")
    if output.get("_workspace_summary"):
        if output.get("test_type") != "descriptive" and not details:
            parts.append("<p>此快照未保存检验结果表，仅列出可用记录。</p>")
    else:
        interpretation = generate_interpretation(output)
        parts.append(f"<h2>结果解读</h2><div class='result-text'>{_text(interpretation)}</div>")
    parts.append("</main></body></html>")
    return "\n".join(parts)
