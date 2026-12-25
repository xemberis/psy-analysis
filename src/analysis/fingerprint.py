"""工作区缓存、分析快照和方案复跑共用的数据身份。"""
from hashlib import sha256

import pandas as pd


def frame_digest(df: pd.DataFrame) -> str:
    """行顺序、索引、任一单元格、列名或类型变化都应重新计算。"""
    schema = [(col, repr(dtype)) for col, dtype in df.dtypes.items()]
    digest = sha256(repr(schema).encode("utf-8"))
    marked = set(df.attrs.get("text_columns", ()))
    text_columns = [col for col in df.columns if col in marked]
    if text_columns:
        # 相同的字符串值可作为数值或标签。未显式设置时保留旧快照摘要。
        digest.update(repr(("text_columns", text_columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return digest.hexdigest()


def analysis_cache_key(df: pd.DataFrame, plan) -> str | None:
    """无法可靠比较的输入绕过缓存，仍允许启动分析。"""
    try:
        rows = frame_digest(df)
        # 部分方法会额外接收一个评分矩阵。DataFrame 的截断 repr 不能当作缓存键。
        expert = getattr(plan, "expert_ratings", None)
        if expert is not None:
            if not isinstance(expert, pd.DataFrame):
                return None
            rows += frame_digest(expert)
        return sha256(f"{rows}|{plan!r}".encode("utf-8")).hexdigest()
    except (TypeError, ValueError, OverflowError):
        return None
