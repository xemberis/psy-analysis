"""用列表删除汇总复现原表的数值列筛选。只记录列号与计数。"""


def listwise_settings(meta):
    if not meta or meta.get("strategy") != "listwise" or not meta.get("rows_removed"):
        return {}
    audit = meta.get("listwise_audit")
    rows = audit.get("columns") if isinstance(audit, dict) else None
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("缺少列表删除的原始列号，无法安全复算。")
    settings = dict(positions=[row.get("position") for row in rows],
                    missing=[row.get("missing") for row in rows],
                    width=meta.get("original_n_cols"), removed=meta.get("rows_removed"))
    _validate(settings)
    return settings


def _validate(settings):
    positions = settings.get("positions")
    width, removed = settings.get("width"), settings.get("removed")
    if (type(width) is not int or type(removed) is not int or removed < 1
            or not isinstance(positions, list) or not positions
            or any(type(i) is not int or not 1 <= i <= width for i in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("列表删除列位置或排除行数无效。")
    counts = settings.get("missing")
    # 早期回归卡只记录了总排除行数。
    if counts is not None and (not isinstance(counts, list) or len(counts) != len(positions)
            or any(type(k) is not int or not 1 <= k <= removed for k in counts)
            or sum(counts) < removed):
        raise ValueError("列表删除缺失计数无效。")


def screen_lines(settings):
    """CSV 不能保留原始类型，不能根据重读后看起来像数值的列重新筛选。"""
    if not isinstance(settings, dict):
        raise ValueError("缺失筛选设置无效。")
    if not settings.get("positions") and not settings.get("removed") and not settings.get("missing"):
        return [], []
    _validate(settings)
    pos, width, removed = settings["positions"], settings["width"], settings["removed"]
    desc = "# 保持原表列序。按原分析中存在缺失的数值列筛选，多列同时缺失只排除一次。"
    py = [desc, f"if df.shape[1] != {width}: raise ValueError('请核对原始列数和顺序')",
          f"missing = df.iloc[:, {[i - 1 for i in pos]!r}].isna()"]
    r = [desc, f"stopifnot(ncol(df) == {width})",
         "missing_cells <- is.na(df[,c(" + ",".join(map(str, pos)) + "),drop=FALSE])"]
    if settings.get("missing") is not None:
        counts = settings["missing"]
        py.append(f"if missing.sum().tolist() != {counts!r}: raise ValueError('请核对原始各列缺失数及列序')")
        r.append("stopifnot(all(colSums(missing_cells) == c(" + ",".join(map(str, counts)) + ")))")
    py += ["drop = missing.any(axis=1)",
           f"if drop.sum() != {removed}: raise ValueError('请核对原始缺失行数')",
           "df = df.loc[~drop]"]
    r += ["keep <- rowSums(missing_cells) == 0",
          f"stopifnot(sum(!keep) == {removed})", "df <- df[keep,,drop=FALSE]"]
    return py, r
