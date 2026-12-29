"""分类结局在界面、结果卡和下载中的共用表述。"""
import pandas as pd

from src.analysis.group_sample import group_interval, group_number, group_p_text


def direction_text(r):
    if r.test_type == "ordinal":
        return f"从低到高为 {' < '.join(r.categories)}。OR 大于 1 表示处于更高类别的累积优势增加。"
    if r.test_type == "binary":
        return f"事件为 {r.event}，参照类别为 {r.reference}，事件数为 {r.n_events}。"
    return f"参照类别为 {r.reference}。各行分别报告所列类别相对于参照类别的优势比。"


def logistic_summary(r):
    kind = {"binary":"二元", "ordinal":"有序", "multinomial":"多项"}[r.test_type]
    answer = [
        f"{kind} Logistic 回归以 {r.dependent_var} 为结局，N = {r.n_obs}。{direction_text(r)}",
        f"似然比 χ²({r.model_df}) = {group_number(r.model_chi2)}，{group_p_text(r.p_value)}，"
        f"McFadden R² = {group_number(r.pseudo_r2['McFadden R²'])}。",
    ]
    for _, row in r.odds_ratios.iterrows():
        prefix = f"{row['对比']}，" if r.test_type == "multinomial" else ""
        interval = group_interval(row["OR下限"],row["OR上限"])
        answer.append(f"{prefix}{row['变量']} 的 OR = {group_number(row['OR'])}，{r.ci_label} CI {interval}。")
    rule = f"按事件概率 ≥ {r.threshold:g} 分类，" if r.test_type == "binary" else "按最高预测概率分类，"
    answer.append(f"{rule}样本内正确率 {r.accuracy:.1%}，全部预测为多数类时为 {r.baseline_accuracy:.1%}。"
                  "未评估样本外表现。")
    if r.hosmer_lemeshow and pd.notna(r.hosmer_lemeshow["p"]):
        h = r.hosmer_lemeshow
        answer.append(f"Hosmer–Lemeshow 检验按 {h['groups']} 组计算，"
                      f"χ²({h['df']}) = {group_number(h['chi2'])}，{group_p_text(h['p'])}。")
    if r.warning:
        answer.append(r.warning)
    return "".join(answer)


def logistic_tables(r):
    result = {"回归模型": r.model_summary, "回归系数": r.coef_table,
              "结局类别": pd.DataFrame({"类别":r.categories,"样本数":r.counts}),
              "分类表":r.classification_table}
    if r.hosmer_lemeshow and pd.notna(r.hosmer_lemeshow["p"]):
        result["校准检验"] = pd.DataFrame([r.hosmer_lemeshow])
    if r.warning:
        result["回归提示"] = pd.DataFrame([{"说明":r.warning}])
    return result
