"""给工作区的旧版 CSV 增加类型、空值和完整性信息。只处理内存中的数据。"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re

import numpy as np
import pandas as pd


_NUMBER = re.compile(r"(?:[Uu]?[Ii]nt(?:8|16|32|64)|[Ff]loat(?:32|64))")
_DATE = re.compile(r"datetime64\[(?:ns|us|ms|s)(?:, UTC)?\]")


def _checksum(payload, schema):
    digest = hashlib.sha256(payload)
    digest.update(json.dumps(schema, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _column_info(series):
    dtype = str(series.dtype)
    if _NUMBER.fullmatch(dtype) or _DATE.fullmatch(dtype) or dtype in ("bool", "boolean"):
        return {"dtype": dtype}
    info = {"dtype": dtype if dtype in ("str", "string") else "object"}
    if isinstance(series.dtype, pd.CategoricalDtype) and all(isinstance(c, str) for c in series.cat.categories):
        info.update(categories=list(series.cat.categories), ordered=series.cat.ordered)
    elif dtype not in ("str", "string") and pd.api.types.infer_dtype(series, skipna=True) not in ("string", "empty"):
        info["text_fallback"] = True
    # 文本中 "" 是有效值；用位图保存原始缺失位置，避免与 "NA" 等字面值混淆。
    missing = series.isna().to_numpy()
    if missing.any():
        info["missing"] = base64.b64encode(np.packbits(missing)).decode("ascii")
    return info


def pack_frame(df):
    payload, schema = pack_frame_bytes(df)
    return base64.b64encode(payload).decode("ascii"), schema


def pack_frame_bytes(df):
    """项目 JSON 才需要 Base64。最近数据和档案直接复用 CSV 字节。"""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, encoding="utf-8", lineterminator="\r\n")
    payload = buffer.getvalue().encode("utf-8")
    buffer.close()
    if not isinstance(df, pd.DataFrame):
        # 第三方只提供 to_csv 写入接口的对象继续走旧版格式。
        return payload, None
    meta = {
        "version": 1, "n": len(df),
        "columns": [str(c) for c in df.columns],
        "types": [_column_info(col) for _, col in df.items()],
    }
    # 仅在校验过的列信息中记录当前仍存在的文本列。归档时移除的列不会留下名字。
    marked = set(df.attrs.get("text_columns", ()))
    names = [c for c, info in zip(meta["columns"], meta["types"])
             if c in marked and info["dtype"] in ("str", "string", "object")]
    if names:
        meta["text_columns"] = names
    if not df.index.equals(pd.RangeIndex(len(df))) or df.index.name is not None:
        labels = df.index.tolist()
        if all(type(label) in (str, int) for label in labels):
            meta["index"] = labels
            if isinstance(df.index.name, str):
                meta["index_name"] = df.index.name
    meta["sha256"] = _checksum(payload, meta)
    return payload, meta


def _restore_column(values, info):
    dtype = info["dtype"]
    if _DATE.fullmatch(dtype):
        return pd.to_datetime(values, format="ISO8601", utc="UTC" in dtype).astype(dtype)
    if dtype in ("bool", "boolean"):
        if not values.isin(["True", "False", ""]).all() or (dtype == "bool" and values.eq("").any()):
            raise ValueError("布尔列值无效")
        return values.map({"True": True, "False": False}).astype(dtype)
    if _NUMBER.fullmatch(dtype):
        # 直接将十进制字符串按指定类型转换，避免大整数和长小数途经低精度推断。
        return values.mask(values.eq("")).astype(dtype)
    if dtype not in ("str", "object", "string"):
        raise ValueError("未知的项目数据类型")
    if "missing" in info:
        packed = base64.b64decode(info["missing"], validate=True)
        if len(packed) != (len(values) + 7) // 8:
            raise ValueError("缺失标记长度与数据不一致")
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=len(values))
        values = values.mask(mask.astype(bool))
    if "categories" in info:
        return values.astype(pd.CategoricalDtype(info["categories"], ordered=info["ordered"]))
    return values.astype(dtype)


def unpack_frame(encoded, schema=None):
    if schema is None:
        # 旧项目没有类型信息，保留原恢复行为。
        return pd.read_csv(io.BytesIO(base64.b64decode(encoded)))
    return unpack_frame_bytes(base64.b64decode(encoded, validate=True), schema)


def unpack_frame_bytes(payload, schema):
    meta = dict(schema)
    checksum = meta.pop("sha256")
    if meta["version"] != 1 or _checksum(payload, meta) != checksum:
        raise ValueError("工作区数据或列信息校验失败")
    source = pd.read_csv(
        io.BytesIO(payload), dtype=object, na_filter=False, skip_blank_lines=False,
        engine="python" if b"\0" in payload else "c",
    )
    if source.shape != (meta["n"], len(meta["types"])) or not source.columns.is_unique:
        raise ValueError("工作区行列数不匹配")
    source.columns = meta["columns"]
    if not source.columns.is_unique:
        raise ValueError("工作区列名重复")
    restored = pd.DataFrame({
        column: _restore_column(source[column], spec)
        for column, spec in zip(source.columns, meta["types"])
    })
    if "index" in meta:
        restored.index = pd.Index(meta["index"], name=meta.get("index_name"))
    if "text_columns" in meta:
        marked = meta["text_columns"]
        if not isinstance(marked, list) or not all(isinstance(c, str) and c in restored for c in marked):
            raise ValueError("按文本保留的列信息无效")
        restored.attrs["text_columns"] = list(marked)
    return restored
