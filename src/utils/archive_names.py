"""论文交付包与图表包共用的文件名和来源文字，不依赖界面或图形引擎。"""

import re


def single_line(value):
    return "".join(ch if ch.isprintable() else " " for ch in str(value)).strip()


def _stem(name):
    return re.sub(r'[<>:"/\\|?*]', "_", single_line(name))[:60].strip(" .")


def figure_name(index, test_name, chart_type):
    return _stem(f"图{index}_{test_name}_{chart_type}") + ".png"


def document_name(value, default):
    """只允许当前格式对应的单个文件名。忽略上级路径和意外扩展名。"""
    ext = "." + default.rsplit(".", 1)[-1]
    name = single_line(value).replace("\\", "/").rsplit("/", 1)[-1]
    if not name.casefold().endswith(ext):
        return default
    stem = _stem(name[:-len(ext)])
    if not stem or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", stem.split(".")[0], re.I):
        return default
    return stem + ext


def figure_source_note(spec):
    """不将个人工作备注写入交付文件。"""
    fields = [single_line(spec[key]) for key in ("title", "source_label", "snapshot_id") if spec.get(key)]
    return " · ".join(filter(None, fields))
