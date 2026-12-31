"""页面与下载文件共用已保存的汇总表，不读取当前数据或逐条观测。"""

from __future__ import annotations

import csv
import io
import math
import re

import pandas as pd

from src.analysis.cfa import CFAResult
from src.analysis.sem import SEMResult
from src.analysis.logistic_regression import LogisticResult
from src.output.logistic_summary import logistic_tables
from src.output.latent_summary import latent_tables
from src.analysis.longitudinal import LongitudinalResult
from src.analysis.anova import ANOVAResult
from src.analysis.chi_square import ChiSquareResult
from src.analysis.correlation import CorrResult
from src.analysis.data_quality import imputation_audit, listwise_audit
from src.analysis.nonparametric import NonParamResult
from src.analysis.reliability import ReliabilityResult
from src.analysis.ttest import TTestResult
from src.output.correlation_audit import correlation_audit_rows
from src.output.mediation_summary import interval_table


def _nonempty(frame):
    return isinstance(frame, pd.DataFrame) and not frame.empty


def result_tables(result, *, matrices=False):
    """允许导出的结果字段显式列出。避免把回归诊断的逐人记录等混入汇总。"""
    tables = {}
    if getattr(result, "test_type", None) in ("manova", "mancova"):
        from src.output.manova_summary import manova_tables
        return manova_tables(result)
    if getattr(result, "test_type", None) == "ancova" and getattr(result, "covariate_means", None):
        blocks = {"组间与协变量检验": result.model_summary, "调整后均值": result.coef_table}
        blocks["调整位置"] = pd.DataFrame(list(result.covariate_means.items()), columns=["协变量", "总体样本均值"])
        return {name: frame for name, frame in blocks.items() if _nonempty(frame)}
    if isinstance(result, LogisticResult):
        return logistic_tables(result)
    if isinstance(result, (CFAResult, SEMResult)):
        return latent_tables(result)
    if isinstance(result, CorrResult):
        tables["逐对相关结果"] = correlation_audit_rows(result)
        if matrices:
            symbol = "ρ" if result.test_type.endswith("spearman") else "r"
            tables[f"相关矩阵 ({symbol})"] = result.corr_matrix
            tables["原始 p 矩阵（未校正）"] = result.p_matrix
            tables["逐对样本量"] = result.n_matrix
            basis = "Holm 校正" if result.uses_holm else "未校正"
            marks = result.sig_mask.copy()
            for i in range(min(marks.shape)):
                marks.iat[i, i] = ""
            tables[f"显著性标记（{basis}）"] = marks
    elif isinstance(result, TTestResult):
        if record := result.sample_record():
            tables["检验样本记录"] = pd.DataFrame([record])
        tables["t 检验结果"] = pd.DataFrame([{
            "t": result.t_statistic, "df": result.df, "p": result.p_value,
            "差值顺序": result.comparison, "置信水平": result.confidence_label,
            "均值差": result.mean_diff, "均值差区间下限": result.ci_lower,
            "均值差区间上限": result.ci_upper, "Welch 校正": result.is_welch,
        }])
    elif isinstance(result, ChiSquareResult):
        tables["卡方检验结果"] = pd.DataFrame([{
            "χ²": result.chi_sq, "df": result.df, "p": result.p_value,
        }])
        tables["列联表"] = result.contingency_table
        tables["期望频数"] = result.expected_table
    elif isinstance(result, ANOVAResult):
        tables["方差分析表"] = result.table
        tables["校正后方差分析表"] = result.corrected_table
        if result.test_type == "mixed" and result.n_subjects:
            tables["混合设计样本记录"] = pd.DataFrame([{
                "被试数": result.n_subjects, "平方和类型": "II", "置信水平": result.confidence_level,
                "分层重抽次数": result.bootstrap_requested, "随机种子": result.bootstrap_seed,
                "计划比较数": result.planned_comparisons,
            }])
            if result.sphericity:
                tables["球形性检验"] = pd.DataFrame([result.sphericity])
        if result.test_type == "repeated" and result.n_subjects:
            from src.analysis.anova import repeated_inference
            v1, v2, p = repeated_inference(result)
            tables["重复测量报告"] = pd.DataFrame([{
                "被试数": result.n_subjects, "被试间 SS": result.ss_subject,
                "校正": "Greenhouse-Geisser" if result.corrected_table is not None else "无",
                "报告 df1": v1, "报告 df2": v2, "报告 p": p, "ηG²": result.effect_size,
                "置信水平": result.confidence_level, "ηG² 下限": result.ci_lower, "ηG² 上限": result.ci_upper,
                "整行重抽次数": result.bootstrap_requested, "有效次数": result.bootstrap_valid,
                "随机种子": result.bootstrap_seed,
            }])
            if result.sphericity:
                tables["球形性检验"] = pd.DataFrame([result.sphericity])
    elif isinstance(result, NonParamResult):
        row = {"方法": result.test_type, "统计量": result.statistic, "p": result.p_value}
        if result.test_type in ("friedman", "kruskal_wallis") and result.group_stats is not None:
            row["自由度"] = len(result.group_stats)-1
        if result.dunn_p_column:
            row["Dunn 判定列"] = result.dunn_p_column
        tables["非参数检验"] = pd.DataFrame([row])
    elif isinstance(result, ReliabilityResult):
        row = {
            "方法": result.test_type, "主指标": result.estimate if result.is_estimable else None,
            "置信水平": result.confidence_label if result.has_interval else None,
            "区间方法": result.ci_method.strip() if result.has_interval else None,
            "区间下限": result.ci_lower if result.has_interval else None,
            "区间上限": result.ci_upper if result.has_interval else None,
            "样本量": result.n_cases, "题目数": result.n_items,
        }
        if result.test_type in ("icc", "cohens_kappa", "fleiss_kappa"):
            row["评分者数"] = row.pop("题目数")
            row["设计"] = result.agreement_design
            if result.icc_type:
                row["ICC 类型"] = result.icc_type
            if result.kappa_weights and result.category_order:
                row["类别顺序"] = " → ".join(map(str, result.category_order))
        if result.bootstrap_requested:
            row.update({"请求重抽": result.bootstrap_requested, "有效重抽": result.bootstrap_valid,
                        "随机种子": result.bootstrap_seed})
        tables["信度结果"] = pd.DataFrame([row])
        tables["题目分析"] = result.item_stats
    elif isinstance(result, LongitudinalResult):
        # Only model summaries and column roles. No individual trajectories.
        values = {key: v for key,v in result.fit_indices.items() if key not in ("df","p")}
        tables["纵向模型拟合"] = pd.DataFrame([{
            "模型":result.subtype, "有效人数":result.n_obs, "波次数":result.n_waves,
            "置信水平":f"{100*getattr(result,'confidence_level',.95):g}%", **values,
        }])
        tables["增长参数"] = result.growth_params
        tables["纵向路径"] = result.path_table
        mapping = getattr(result, "column_map", {}) or {}
        timestamps = getattr(result, "time_scores", []) or []
        roles = []
        for alias,name in mapping.items():
            t = int(alias[1:])-1 if alias.startswith("z") and alias[1:].isdigit() else -1
            roles.append({"模型列":alias, "原始列":name, "测量时间":timestamps[t] if 0<=t<len(timestamps) else None})
        tables["测量设置"] = pd.DataFrame(roles)
        if result.warnings:
            tables["模型说明"] = pd.DataFrame({"说明":result.warnings})
    if isinstance(result, (TTestResult, ChiSquareResult, ANOVAResult, NonParamResult)):
        effect = {"效应量名称": result.effect_size_name, "效应量": result.effect_size}
        if isinstance(result, TTestResult):
            effect["置信水平"] = result.confidence_label
        if isinstance(result, (TTestResult, ChiSquareResult)):
            if isinstance(result, TTestResult) and result.is_welch:
                effect.update({"区间下限": None, "区间上限": None,
                               "说明": "Welch 检验的置信区间对应均值差，合并标准差的 d 仅报告点估计。"})
            else:
                effect.update({"区间下限": result.effect_size_ci_lower, "区间上限": result.effect_size_ci_upper})
        else:
            effect["效应量区间"] = result.effect_size_ci
            if isinstance(result, ANOVAResult) and result.test_type == "one_way":
                effect["检验方法"] = "Welch 单因素方差分析" if result.is_welch else "单因素方差分析"
                if result.effect_size_ci:
                    effect["置信水平"] = f"{100 * result.confidence_level:.10g}%"
        tables["效应量"] = pd.DataFrame([effect])
    for field, title in (
        ("group_stats", "分组描述"), ("post_hoc", "事后多重比较"),
        ("model_summary", "模型摘要"), ("coef_table", "回归系数"),
        ("vif_table", "共线性检查"), ("block_tests", "分层检验"),
        ("odds_ratios", "比值比"), ("classification_table", "分类汇总"),
    ):
        tables[title] = getattr(result, field, None)
    if getattr(result, "test_type", None) == "mediation":
        tables["Bootstrap 区间"] = interval_table(result)
    elif getattr(result, "test_type", None) == "serial_mediation":
        tables["重抽样区间"] = interval_table(result)
        tables["间接效应差异"] = interval_table(getattr(result, "contrasts", None))
    elif getattr(result, "test_type", None) == "moderated_mediation":
        from .conditional_summary import checked_table, index_title
        tables["条件间接效应"] = checked_table(result, index=False)
        tables[index_title(result)] = checked_table(result, index=True)
    return {key: value for key, value in tables.items() if _nonempty(value)}


def saved_details(output, *, matrices=False):
    """从当前检验对象或项目保存的汇总表读取。恢复时不再运行检验。"""
    if output.get("_workspace_summary"):
        details = dict(output.get("_saved_tables") or {})
        if not matrices and "逐对相关结果" in details:
            return {"逐对相关结果": details["逐对相关结果"]}
        return details
    return result_tables(output.get("result"), matrices=matrices)


def pack_result_tables(output):
    """保留原始表头、行标签及数值。只保存与下载相同的汇总，不保存诊断明细。"""
    packed = {}
    for title, table in saved_details(output, matrices=True).items():
        if table is output.get("descriptive"):
            continue
        block = {
            "columns": [_cell(v) for v in table.columns],
            "data": [[_cell(v) for v in row] for row in table.itertuples(index=False, name=None)],
        }
        if not isinstance(table.index, pd.RangeIndex) or table.index.name is not None:
            block["index"] = [_cell(v) for v in table.index]
            block["index_name"] = _cell(table.index.name)
        packed[title] = block
    return packed


def unpack_result_tables(packed):
    """工作区来自外部 JSON，先校验形状，防止稀疏行扩成巨型矩阵或覆盖分析记录。"""
    if not isinstance(packed, dict) or len(packed) > 32:
        raise ValueError("工作区汇总表格式无效")
    tables = {}
    for title, block in packed.items():
        if (not isinstance(title, str) or not title.strip() or len(title) > 31
                or title in ("分析记录", "逐列插补记录", "描述性统计")
                or re.search(r"[\x00-\x1f\\/:*?\[\]]", title) or not isinstance(block, dict)):
            raise ValueError("工作区汇总表名称无效")
        columns, rows, index = block.get("columns"), block.get("data"), block.get("index")
        if (not isinstance(columns, list) or not columns or not isinstance(rows, list) or not rows
                or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)
                or index is not None and (not isinstance(index, list) or len(index) != len(rows))):
            raise ValueError("工作区汇总表行列数不匹配")
        for row in (columns, index or [], [block.get("index_name")], *rows):
            if any(v is not None and type(v) not in (str, float, bool, int) for v in row):
                raise ValueError("工作区汇总表单元格格式无效")
        table = pd.DataFrame(rows, columns=columns, index=index)
        table.index.name = block.get("index_name")
        tables[title] = table
    return tables


def analysis_tables(output):
    """构建按章节组织的 CSV 和工作簿。旧分析未保存的数据留空。"""
    if any(error.get("severity") == "error" for error in output.get("errors", [])):
        raise ValueError("分析未完成，请修正错误后重新运行。")
    meta = output.get("missing_meta") or {}
    tables = {
        "分析记录": pd.DataFrame([{
            "分析快照编号": output.get("snapshot_id"),
            "检验方法": output.get("test_name_zh") or output.get("test_type"),
            "缺失处理": output.get("missing_strategy") or meta.get("strategy"),
            "原始输入": meta.get("original_n"), "预处理排除": meta.get("rows_removed"),
            "预处理后保留": meta.get("n_after"),
        }]),
    }
    tables.update(listwise_audit(meta))
    audit = imputation_audit(meta)
    details = saved_details(output, matrices=True)
    desc = output.get("descriptive")
    if not details and not _nonempty(desc):
        raise ValueError("本次结果未保存可导出的汇总表，请查看报告或重新分析。")
    if not audit.empty:
        tables["逐列插补记录"] = audit
    if _nonempty(desc):
        tables["描述性统计"] = desc
        if details.get("分组描述") is desc:
            details.pop("分组描述")
    if output.get("test_type") != "descriptive" and not details:
        tables["分析记录"]["导出范围"] = "仅含描述统计，未包含检验结果"
    tables.update(details)
    return tables


def _rows(table):
    with_index = not isinstance(table.index, pd.RangeIndex) or table.index.name is not None
    headers = list(table.columns)
    if with_index:
        headers.insert(0, table.index.name if table.index.name is not None else "行标签")
    yield headers
    yield from table.itertuples(index=with_index, name=None)


def _cell(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict, tuple)):
        return str(value)
    if pd.isna(value):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value.item() if hasattr(value, "item") else value


_FORMULA = re.compile(r"^[\s\ufeff]*[=+@\-＝＋＠－]|^[\t\r\n]")


def _csv_text(value):
    value = _cell(value)
    if isinstance(value, str) and _FORMULA.match(value):
        return "'" + value
    return value


def csv_tables(tables, *, sections=True):
    """保留分节 CSV，表头、行标签及字符串值均按文本导出，负数仍为数值。"""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    for title, table in tables.items():
        if sections:
            writer.writerow([f"# {title}"])
        writer.writerows([_csv_text(value) for value in row] for row in _rows(table))
        if sections:
            writer.writerow([])
    return buf.getvalue().encode("utf-8-sig")


def excel_tables(tables):
    """一个汇总表一张工作表，保留数字类型，外部输入只按字面文本写入。"""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook(write_only=True)
    header_font = Font(color="FFFFFF", bold=True)
    header_fill = PatternFill("solid", fgColor="254866")
    for title, table in tables.items():
        sheet = book.create_sheet(title)
        sheet.freeze_panes = "A2"
        rows = _rows(table)
        headers = next(rows)
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(table) + 1}"
        for i, column in enumerate(headers, 1):
            sheet.column_dimensions[get_column_letter(i)].width = min(46, max(16, len(str(column)) * 2 + 5))

        def row_cells(row, *, header=False):
            for value in row:
                value = _cell(value)
                cell = WriteOnlyCell(sheet, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                if header:
                    cell.font = header_font
                    cell.fill = header_fill
                yield cell

        sheet.append(row_cells(headers, header=True))
        for row in rows:
            sheet.append(row_cells(row))
    with io.BytesIO() as buf:
        book.save(buf)
        return buf.getvalue()
