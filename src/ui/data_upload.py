"""在临时状态完成文件预览、选表及校验，成功后才交给主页面替换工作区。"""

from pathlib import Path
from zipfile import BadZipFile

import streamlit as st

from src.data.inspector import inspect_dataframe
from src.data.loader import MAX_FILE_SIZE_MB, load_data, preview_columns, preview_sheets
from src.data.tabular import DataImportError, check_header
from src.ui.upload_state import uploaded_file_identity


LARGE_FILE_MB = 20


def _prepare_selection(uploaded_file, identity):
    """只缓存当前会话的一个文件的表名与列名，不缓存文件内容。"""
    name, size, token = identity
    size_mb = size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise DataImportError(f"文件超过 {MAX_FILE_SIZE_MB} MB，请先拆分或移除不需要的变量。")
    preview = st.session_state.get("_upload_preview", {})
    if preview.get("identity") != identity:
        preview = {"identity": identity}
        st.session_state["_upload_preview"] = preview

    excel = name.lower().endswith((".xlsx", ".xls"))
    tabular = excel or name.lower().endswith((".csv", ".tsv"))
    if excel and "sheets" not in preview:
        preview["sheets"] = preview_sheets(uploaded_file)
    sheets = preview.get("sheets", [])
    sheet = sheets[0] if sheets else None
    if len(sheets) > 1:
        sheet = st.selectbox("选择要导入的工作表", sheets, key=f"upload_sheet_{token}")
    loaded = st.session_state.get("_uploaded_file_identity") == identity
    same = loaded and (not excel or (st.session_state.get("meta") or {}).get("sheet_name") == sheet)
    large = size_mb > LARGE_FILE_MB
    edit_columns = large and tabular
    if tabular and (not large or same):
        edit_columns = st.checkbox(
            "重新选择导入列" if large else "选择导入列", key=f"reselect_columns_{token}_{sheet}",
            help="从原文件重新读取指定列。更改导入范围可能改变缺失值处理和保留的样本量。",
        )
    if same and large and not edit_columns:
        return None

    previous_text = preview.get("loaded_text_columns", []) if same else []
    text_key = f"{token}_{sheet}" if excel else token
    edit_text = tabular and st.checkbox(
        "按文本保留编号等列", value=bool(previous_text), key=f"csv_text_{text_key}",
        help=("仅空字段记作缺失。编号前导零、长整数、NA 和 NULL 等会按原文保留。其他列仍自动识别。"
              + ("Excel 按单元格存储值读取，无法恢复仅通过数字格式显示的前导零。" if excel else "")),
    )
    if same and not edit_columns and not edit_text and not previous_text:
        return None

    usecols = None
    text_columns = []
    if edit_columns or edit_text or previous_text:
        if "columns" not in preview or preview.get("sheet") != sheet:
            preview["columns"] = preview_columns(uploaded_file, sheet_name=sheet)
            preview["sheet"] = sheet
        columns = preview["columns"]
        if not columns:
            raise DataImportError("所选表没有列名，请检查表头或切换工作表。")
        previous = preview.get("loaded_columns") if same else None
        if edit_columns:
            size_note = f"文件大小 {size_mb:.1f} MB。" if large else ""
            st.caption(f"{size_note}原表共 {len(columns)} 列。按原表顺序加载，后续缺失检查会以新表为准。")
            selected = st.multiselect(
                "选择需要加载的列（留空则加载全部）", columns,
                key=f"large_file_cols_{token}_{sheet}",
                default=[columns[i] for i in previous] if previous else None,
            )
            if selected:
                # 用列位置避免 Excel 数字表头被 pandas 解释成列号。
                selected_set = set(selected)
                usecols = [i for i, col in enumerate(columns) if col in selected_set]
        else:
            # 单独调整文本设置时不得重新带回已经排除的列。
            usecols = previous
        if edit_text:
            marked = st.multiselect(
                "选择按文本读取的列", list(map(str, columns)), key=f"csv_text_columns_{text_key}",
                default=previous_text,
                help="只对本次导入的列生效。清空后确认重新加载即可恢复自动识别。",
            )
            marked_set = set(marked)
            text_columns = [str(columns[i]) for i in (usecols or range(len(columns))) if str(columns[i]) in marked_set]
            if len(text_columns) != len(marked):
                st.caption("部分标记列不在导入范围内，本次将跳过这些列。")
        if same:
            all_indices = list(range(len(columns)))
            if (usecols or all_indices) == (previous or all_indices) and text_columns == previous_text:
                st.caption("导入列没有变化。当前数据和分析结果已保留。")
                return None
            st.caption("未确认时继续使用当前数据。确认后会从原文件重新加载，清除当前清洗记录和分析结果。")
        if large or not same:
            if not st.button("加载所选列" if usecols else "加载全部列", key="load_large_file", type="primary"):
                return None
        elif not st.button("按列设置重新加载", key=f"reload_csv_{token}", type="primary"):
            return None
    elif large:
        st.caption(f"文件大小 {size_mb:.1f} MB。此格式需完整导入，可能需要较多内存。")
        if not st.button("导入完整文件", key="load_large_document", type="primary"):
            return None
    elif len(sheets) > 1:
        if not st.button("导入所选工作表", key="load_selected_sheet", type="primary"):
            return None
    return sheet, usecols, text_columns


def inspect_import(frame):
    """用户上传、练习表和模板在替换当前数据前共用有效性检查。"""
    if frame.empty:
        raise DataImportError("文件或所选工作表没有有效数据行，请检查表头、数据范围和选列。")
    frame.columns = frame.columns.map(str)
    check_header(frame.columns)
    if frame.columns.has_duplicates:
        raise DataImportError("表头包含重复列名，请为每列填写唯一名称。")
    inspector = inspect_dataframe(frame)
    if not any(info["n_unique"] for info in inspector.values()):
        raise DataImportError("所选数据全部为空，请检查表头、数据范围和选列。")
    return inspector


def prepare_practice_table(name):
    """沿用随应用提供的练习表。精简安装未包含测试文件时改用本地生成的模拟数据。"""
    from src.data import demo_datasets

    samples = {
        "sample_survey.csv": lambda: demo_datasets.generate_demo_questionnaire_data(50),
        "sample_ttest.csv": demo_datasets.generate_demo_experiment_data,
        "sample_anova.csv": demo_datasets.generate_demo_multi_group_data,
    }
    if name not in samples:
        raise DataImportError("没有对应的练习数据。")
    path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / name
    if path.is_file():
        frame, meta = load_data(path)
    else:
        frame = samples[name]()
        meta = {"source_type": "本地模拟", "row_count": len(frame), "col_count": len(frame.columns)}
    return dict(
        dataframe=frame, meta={**meta, "is_demo": True}, inspector=inspect_import(frame),
        file_name=name, identity=(name, len(frame), f"sample:{name}"), source="demo",
    )


def prepare_upload(uploaded_file):
    """返回待提交的参数。预览和检查失败时不改变当前数据、分析或历史。"""
    identity = uploaded_file_identity(uploaded_file)
    selection = _prepare_selection(uploaded_file, identity)
    if selection is None:
        return None
    sheet, columns, text_columns = selection
    with st.spinner("正在检查数据..."):
        frame, meta = load_data(uploaded_file, sheet_name=sheet, usecols=columns, text_columns=text_columns)
        inspector = inspect_import(frame)
    if columns:
        meta["source_col_count"] = len(st.session_state["_upload_preview"]["columns"])
        meta["selected_col_count"] = len(columns)
    st.session_state["_upload_preview"]["loaded_columns"] = columns
    st.session_state["_upload_preview"]["loaded_text_columns"] = text_columns
    return dict(
        dataframe=frame, meta=meta, inspector=inspector,
        file_name=identity[0], identity=identity,
    )


def upload_error_message(exc, name):
    """避免在解析错误中显示研究记录、系统路径或依赖内部堆栈。"""
    if name.lower().endswith(".xls") and isinstance(exc, ImportError):
        return "当前环境缺少旧版 Excel 读取组件，请另存为 .xlsx 后上传。"
    if isinstance(exc, BadZipFile):
        return "文件损坏或格式与扩展名不符，请重新导出后上传。"
    if isinstance(exc, DataImportError):
        return str(exc)
    return "无法读取该文件，请核对扩展名、编码和表头后重新上传。"


def render_import_details(meta, frame=None):
    source, selected = meta.get("source_col_count"), meta.get("selected_col_count")
    if type(source) is int and type(selected) is int and 0 < selected < source:
        st.caption(f"导入时从原表 {source} 列中选取了 {selected} 列。分析记录中的列号以分析时的输入表为准。")
    if frame is not None:
        names = [c for c in frame.attrs.get("text_columns", ()) if c in frame]
        if names:
            suffix = f" 等 {len(names)} 列" if len(names) > 5 else ""
            st.text("已按文本保留 · " + "、".join(names[:5]) + suffix)
            st.caption("这些列保留前导零及 NA、NULL 等原文，仅空字段记作缺失。")
            if meta.get("source_type") == "excel":
                st.caption("Excel 读取的是存储值，数字格式显示的补零无法恢复。")
    if meta.get("is_demo"):
        st.caption("当前使用模拟练习数据。请在正式分析前换成自己的研究文件。")
    for warning in meta.get("warnings") or []:
        st.warning(warning)
    if meta.get("source_type") == "csv":
        delimiter = {",": "逗号", ";": "分号", "\t": "制表符"}.get(meta.get("delimiter"))
        if delimiter:
            st.caption(f"读取编码 {meta.get('encoding')} · 分隔符为{delimiter}")
    elif meta.get("source_type") == "excel":
        st.caption(f"当前工作表 · {meta.get('sheet_name')}")
