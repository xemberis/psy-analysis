"""SPSS / jamovi 风格统一数据与变量属性工作台（Data View + Variable View + 计算变量 + 清洗向导）。"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import VAR_ROLE_LABELS


SUPPORTED_TRANSFORMS = {
    "zscore": "Z 标准化 ((x - M) / SD)",
    "center": "均值中心化 (x - M)",
    "log1p": "对数变换 ln(x + 1)",
    "mean_composite": "多题均分合成 (MEAN)",
    "sum_composite": "多题总分合成 (SUM)",
    "reverse": "反向计分 (min + max - x)",
}


def apply_variable_transform(
    df: pd.DataFrame,
    op: str,
    cols: List[str],
    *,
    new_col: str,
    min_score: float = 1.0,
    max_score: float = 5.0,
) -> Tuple[pd.DataFrame, str]:
    """对 DataFrame 执行可追溯的变量计算/转换，返回 (新 DataFrame, 中文日志说明)。

    遵循「整体替换、不原地修改」快照安全规范（返回 copy）。
    """
    if not new_col or not str(new_col).strip():
        raise ValueError("新变量名不能为空。")
    new_col = str(new_col).strip()
    valid_cols = [c for c in cols if c in df.columns]
    if not valid_cols:
        raise ValueError("请至少选择一个有效列。")

    out = df.copy()
    numeric_df = out[valid_cols].apply(pd.to_numeric, errors="coerce")

    if op == "zscore":
        s = numeric_df[valid_cols[0]]
        sd = float(s.std(ddof=1))
        if not np.isfinite(sd) or sd == 0.0:
            raise ValueError(f"列「{valid_cols[0]}」标准差为 0，无法 Z 标准化。")
        out[new_col] = ((s - float(s.mean())) / sd).round(6)
        desc = f"新建 Z 标准化变量「{new_col}」（源自 {valid_cols[0]}）"
    elif op == "center":
        s = numeric_df[valid_cols[0]]
        if not s.notna().any():
            raise ValueError(f"列「{valid_cols[0]}」无有效数值。")
        out[new_col] = (s - float(s.mean())).round(6)
        desc = f"新建均值中心化变量「{new_col}」（源自 {valid_cols[0]}）"
    elif op == "log1p":
        s = numeric_df[valid_cols[0]]
        if (s.dropna() < 0).any():
            raise ValueError(f"列「{valid_cols[0]}」存在负值，无法执行 ln(x + 1) 变换。")
        out[new_col] = np.log1p(s).round(6)
        desc = f"新建对数变换变量「{new_col}」= ln({valid_cols[0]} + 1)"
    elif op == "mean_composite":
        out[new_col] = numeric_df.mean(axis=1, skipna=True).round(6)
        desc = f"新建多题均分变量「{new_col}」（{len(valid_cols)} 题均值：{', '.join(valid_cols[:5])}）"
    elif op == "sum_composite":
        has_any = numeric_df.notna().any(axis=1)
        out[new_col] = numeric_df.sum(axis=1, skipna=True).where(has_any, np.nan).round(6)
        desc = f"新建多题总分变量「{new_col}」（{len(valid_cols)} 题总分：{', '.join(valid_cols[:5])}）"
    elif op == "reverse":
        if min_score >= max_score:
            raise ValueError("反向计分要求最低分严格小于最高分。")
        s = numeric_df[valid_cols[0]]
        out[new_col] = (float(min_score) + float(max_score) - s).round(6)
        desc = f"新建反向计分变量「{new_col}」= {min_score:g} + {max_score:g} - {valid_cols[0]}"
    else:
        raise ValueError(f"不支持的变量变换类型：{op}")

    return out, desc


def render_data_workbench(
    df: pd.DataFrame,
    inspector: Optional[Dict[str, Any]],
    session_state: Any = None,
    *,
    on_df_updated: Optional[Callable[[pd.DataFrame, str], None]] = None,
) -> None:
    """渲染 SPSS / jamovi 风格数据与变量工作台（数据预览 + Variable View + 计算变量）。"""
    if session_state is None:
        session_state = st.session_state

    with st.expander("🗂️ 变量属性、值域与计算变量 (SPSS / jamovi Variable View)", expanded=False):
        tab_vars, tab_compute, tab_ranges = st.tabs([
            "🏷️ 变量属性表",
            "🧮 新建计算变量",
            "📏 量表题项合法值域",
        ])

        with tab_vars:
            rows = []
            stored_ranges = session_state.get("_workspace_item_ranges") or {}
            for col in df.columns:
                info = (inspector or {}).get(col, {})
                vtype = VAR_ROLE_LABELS.get(info.get("type", ""), info.get("type", str(df[col].dtype)))
                rng = stored_ranges.get(col)
                rows.append({
                    "变量名": col,
                    "测量类型": vtype,
                    "非缺失 N": int(df[col].notna().sum()),
                    "缺失数": int(df[col].isna().sum()),
                    "唯一值": int(df[col].nunique(dropna=True)),
                    "合法范围": f"[{rng[0]:g}, {rng[1]:g}]" if rng else "未限制",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with tab_compute:
            num_cols = list(df.select_dtypes(include=["number"]).columns) or list(df.columns)
            c1, c2 = st.columns(2)
            op = c1.selectbox(
                "变换方式",
                list(SUPPORTED_TRANSFORMS.keys()),
                format_func=lambda k: SUPPORTED_TRANSFORMS[k],
                key="_wb_transform_op",
            )
            new_col = c2.text_input("新变量名", placeholder="如：焦虑_Z 或 自尊_总分", key="_wb_new_col")
            if op in ("mean_composite", "sum_composite"):
                sel_cols = st.multiselect("选择参与合成的列", num_cols, key="_wb_multi_cols")
            else:
                one = st.selectbox("选择源变量", num_cols, key="_wb_one_col")
                sel_cols = [one] if one else []
            min_s, max_s = 1.0, 5.0
            if op == "reverse":
                rc1, rc2 = st.columns(2)
                min_s = float(rc1.number_input("量表最低分", value=1.0, key="_wb_rev_min"))
                max_s = float(rc2.number_input("量表最高分", value=5.0, key="_wb_rev_max"))

            if st.button("✨ 生成新变量并写入当前数据", type="primary", key="_wb_apply_transform"):
                try:
                    new_df, log_msg = apply_variable_transform(
                        df, op, sel_cols, new_col=new_col, min_score=min_s, max_score=max_s,
                    )
                    if on_df_updated is not None:
                        on_df_updated(new_df, log_msg)
                    st.success(f"✅ {log_msg}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        with tab_ranges:
            st.caption("设置量表题项的合法取值范围后，缺失值均值插补会自动拦截越界哨兵值（如 999）。")
            num_cols = list(df.select_dtypes(include=["number"]).columns)
            r_cols = st.multiselect("选择需要限定值域的题项列", num_cols, key="_wb_range_cols")
            r1, r2 = st.columns(2)
            lo_val = float(r1.number_input("下界 (min)", value=1.0, key="_wb_range_lo"))
            hi_val = float(r2.number_input("上界 (max)", value=5.0, key="_wb_range_hi"))
            if st.button("保存题项值域", key="_wb_save_ranges"):
                if lo_val >= hi_val:
                    st.error("下界必须严格小于上界。")
                elif not r_cols:
                    st.warning("请至少选择一列。")
                else:
                    existing = dict(session_state.get("_workspace_item_ranges") or {})
                    for c in r_cols:
                        existing[c] = (lo_val, hi_val)
                    session_state["_workspace_item_ranges"] = existing
                    st.success(f"✅ 已为 {len(r_cols)} 列设置合法范围 [{lo_val:g}, {hi_val:g}]。")
