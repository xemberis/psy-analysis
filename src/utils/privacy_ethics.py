"""隐私、伦理与 AI 安全声明模块。

在系统关键节点提供：
1. 非诊断免责声明
2. LLM 数据外发提示
3. 一键缓存清理
4. 敏感信息扫描
5. 数据治理声明
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import re
import os
import shutil
import stat


# --- 声明文本 ---

NON_DIAGNOSTIC_DISCLAIMER = (
    "⚠️ 本系统仅为学术研究辅助工具，不具备临床诊断功能。"
    "系统输出的任何心理学分析结果不构成心理健康评估或诊断意见。"
    "如需心理健康服务，请咨询持证专业人士。"
)

LLM_DATA_DISCLOSURE = (
    "📤 本操作将通过大语言模型（LLM）处理数据。"
    "数据会发送至外部 API 服务。请确保数据中不含敏感个人信息。"
    "系统已内置 PII 脱敏机制，但建议您在上传前自行检查。"
)

DATA_GOVERNANCE_NOTICE = (
    "📋 数据治理声明：\n"
    "• 所有数据默认仅存储在本地，不自动上传至云端\n"
    "• 临时文件在会话结束后自动清理\n"
    "• 导出包中不含原始数据，仅含统计结果\n"
    "• 您可随时使用「清理缓存」功能删除所有本地临时数据"
)

AI_USAGE_DISCLOSURE = (
    "🤖 AI 使用声明：本系统部分功能使用 AI 大语言模型辅助生成。"
    "AI 生成内容已标注来源，最终学术判断和论文内容应由研究者本人负责。"
    "建议在提交论文前向导师披露 AI 辅助工具的使用情况。"
)


@dataclass
class SensitiveFinding:
    """敏感信息扫描发现。"""
    pattern_type: str   # id_card / phone / email / api_key / password
    location: str       # 文件名或字段名
    masked_sample: str  # 脱敏后的样本
    severity: str  # high / medium / low


# Labels occur in prose as well as serialized JSON field names. Quotes and a
# field separator are accepted only between an explicit label and its value.
_VALUE_SEPARATOR = r"""[ \t]*["']?[ \t]*[：:=]?[ \t]*["']?[ \t]*"""

# 敏感信息正则
_PATTERNS = {
    "id_card": (
        r"(?<!\d)(?:\d{17}[\dXx]|\d{6}[ \t-](?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[ \t-]\d{3}[\dXx])(?![A-Za-z0-9_])"
        r"|(?:身份证(?:号码?|号)?|证件(?:号码?|号)?)"
        + _VALUE_SEPARATOR
        + r"\d{6}\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}(?!\d)",
        "high",
    ),
    "phone": (
        r"(?<!\d)(?:\+?86[ \t-]?)?1[3-9]\d[ \t-]?\d{4}[ \t-]?\d{4}(?!\d)",
        "high",
    ),
    # pd01（20260922-1830）：座机后挂的分机号一并吞进替换段——旧写法只到 \d{7,8}，
    # 脱敏后 "转 802" 原样留在导出文本里（s922-124 探针 test_landline_extension_... 钉的就是这条泄漏现状）。
    # 只许收紧：新增的是"多盖一段数字"，不缩小任何既有匹配面。
    "landline": (
        r"(?i)(?:(?:电话|座机|tel(?:ephone)?)"
        + _VALUE_SEPARATOR
        + r"0\d{2,3}[ \t-]?\d{3,4}[ \t-]?\d{4}|(?<![A-Za-z0-9_.])0\d{2,3}-\d{7,8})"
        r"(?:\s*[（(]?\s*(?:转|分机号?|extension|ext\.?|#)\s*[：:]?\s*\d{1,6}\s*[)）]?)?(?!\d)",
        "high",
    ),
    # Chinese characters are word characters in Python. ASCII token boundaries
    # also cover identifiers embedded directly in Chinese sentences.
    "email": (
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])",
        "medium",
    ),
    "api_key": (r"(?<![A-Za-z0-9])(?:sk-|ak_|AKIA)[A-Za-z0-9_-]{20,}", "high"),
    "password": (
        r"""(?i)(?:password|passwd|pwd|密码)["']?\s*[=:：]\s*"""
        r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\S+)""",
        "medium",
    ),
    "messenger": (
        # A bare QQ account is numeric. An alias needs a label separator.
        # This prevents Q-Q chart keys like qq_show_test being read as accounts.
        r"(?i)(?:(?:微信(?:号)?|(?<![A-Za-z])(?:wechat(?:[ \t]+id)?|qq号|qq(?=[\d\s:：=\"'])))"
        + _VALUE_SEPARATOR
        + r"|(?<![A-Za-z])vx[ \t]*[\"']?[ \t]*[：:=][ \t]*[\"']?[ \t]*)[A-Za-z0-9_-]{5,20}(?![A-Za-z0-9_-])",
        "high",
    ),
    "address": (
        r"(?:家住|家庭地址|家庭住址|居住地址|通讯地址|联系地址|住址)"
        + _VALUE_SEPARATOR
        + r"[\u4e00-\u9fffA-Za-z·]{2,60}(?:\d{1,6}(?:号楼|号院|号|弄|栋|幢|楼|单元|室|层)){1,8}\d{0,5}",
        "high",
    ),
    "student_id": (
        r"(?i)(?:学号|学籍号|student[ _-]?(?:id|number))"
        + _VALUE_SEPARATOR
        + r"[A-Za-z]?\d{6,15}(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])S(?:19|20)\d{8}(?![A-Za-z0-9])",
        "medium",
    ),
    "employee_id": (
        r"(?i)(?:工号|员工号|employee[ _-]?(?:id|number)|job[ _-]?(?:id|no))"
        + _VALUE_SEPARATOR
        + r"[A-Za-z]?\d{4,15}(?![A-Za-z0-9])",
        "medium",
    ),
    "medical_record": (
        r"(?i)(?:病历号|就诊号|门诊号|住院号|(?<![A-Za-z])mrn)"
        + _VALUE_SEPARATOR
        + r"(?=[A-Za-z0-9_-]{0,31}\d)[A-Za-z0-9][A-Za-z0-9_-]{3,31}(?![A-Za-z0-9_-])",
        "medium",
    ),
    "subject_id": (
        r"(?i)(?:被试(?:编号|代码)|参与者(?:编号|代码)|subject[ _-]?id|participant[ _-]?id)"
        + _VALUE_SEPARATOR
        + r"[A-Za-z]\d{2,8}(?![A-Za-z0-9])",
        "low",
    ),
    "birth_date": (
        r"(?i)(?:出生日期|出生年月日|生日|date[ _-]?of[ _-]?birth|(?<![A-Za-z])dob)"
        + _VALUE_SEPARATOR
        + r"(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])(?!\d)",
        "medium",
    ),
    "bank_card": (
        r"(?i)(?:银行卡号?|卡号|银行账户|bank[ _-]?(?:card|account))"
        + _VALUE_SEPARATOR
        + r"\d{16,19}(?!\d)",
        "high",
    ),
}

#: 除全部 high 档之外，另外点名拦的两档（用户 2026-09-22 18:2x 拍板「把 safe 判据扩到含
#: email／password 档」；出处 s922-124 裁决 ①，commit `4a33a88`：门禁只看 high ⇒ 这两档检出也放行）。
#: 按档名点名而非"medium 全拦"：将来 owner 新增 medium 档时**不会**被顺手放行，也不会被顺手拦下，
#: 必须回到这里过一次决定。
_BLOCKING_MEDIUM_TYPES = ("email", "password")


def scan_text_for_sensitive(text: str, source: str = "unknown") -> list[SensitiveFinding]:
    """扫描文本中的敏感信息。"""
    findings = []
    for pattern_type, (regex, severity) in _PATTERNS.items():
        for match in re.finditer(regex, text):
            raw = match.group()
            masked = raw[:3] + "***" + raw[-2:] if len(raw) > 5 else "***"
            findings.append(SensitiveFinding(
                pattern_type=pattern_type,
                location=source,
                masked_sample=masked,
                severity=severity,
            ))
    return findings


def redact_sensitive_text(text: str) -> tuple[str, dict[str, int]]:
    """替换文本中的可识别信息，返回脱敏文本与按类型计数。

    使用与导出预检完全相同的模式，避免出现“门禁能发现、归档却未处理”的分叉。
    """
    redacted = str(text)
    counts: dict[str, int] = {}
    for pattern_type, (regex, _severity) in _PATTERNS.items():
        redacted, count = re.subn(regex, f"[REDACTED_{pattern_type.upper()}]", redacted)
        if count:
            counts[pattern_type] = count
    return redacted, counts


def scan_dataframe_for_sensitive(df, column_names_only: bool = False) -> list[SensitiveFinding]:
    """扫描 DataFrame 中的敏感信息（列名 + 可选内容）。"""
    findings = []
    # 检查列名
    sensitive_col_keywords = ["姓名", "name", "身份证", "id_card", "手机", "phone", "邮箱", "email", "密码", "password", "地址", "address"]
    for col in df.columns:
        col_lower = str(col).lower()
        for kw in sensitive_col_keywords:
            if kw in col_lower:
                findings.append(SensitiveFinding(
                    pattern_type="column_name",
                    location=f"列: {col}",
                    masked_sample=col,
                    severity="medium",
                ))
                break

    if not column_names_only:
        # 逐单元检查，不能把多行拼成一个号码。items() 也能遍历同名列。
        for col, values in df.items():
            location = f"列: {col}"
            for value in values:
                if value is None:
                    continue
                text = str(value)
                if not isinstance(value, str) and len(text) < 11:
                    continue
                findings.extend(scan_text_for_sensitive(text, source=location))

    return findings


def get_cache_dirs(project_root: str = ".") -> list[dict]:
    """获取可清理的缓存目录列表。"""
    cache_candidates = [
        ("data/cache", "分析缓存"),
        ("data/literature_feed/cache", "文献缓存"),
        ("data/tmp", "临时文件"),
        (".streamlit/cache", "Streamlit 缓存"),
        ("__pycache__", "Python 字节码"),
    ]
    result = []
    for rel_path, label in cache_candidates:
        full_path = os.path.join(project_root, rel_path)
        if os.path.exists(full_path):
            size = _dir_size(full_path)
            result.append({
                "path": rel_path,
                "label": label,
                "size_mb": round(size / 1024 / 1024, 2),
                "exists": True,
            })
    return result


def _is_link(path: str | Path) -> bool:
    """判断路径是否为符号链接或 Windows 目录联接（junction）。"""
    p = Path(path)
    try:
        if p.is_symlink():
            return True
        is_junction = getattr(p, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        st = p.lstat()
        return stat.S_ISLNK(st.st_mode) or bool(
            getattr(st, "st_file_attributes", 0) & 0x400
        )
    except OSError:
        return False


def clear_cache(project_root: str = ".", targets: Optional[list[str]] = None) -> dict:
    """清理指定缓存目录。返回清理结果。"""
    all_dirs = get_cache_dirs(project_root)
    cleared = []
    errors = []

    for d in all_dirs:
        if targets and d["path"] not in targets:
            continue
        full_path = os.path.join(project_root, d["path"])
        try:
            if _is_link(full_path):
                errors.append(f"{d['path']}: 跳过符号链接或目录联接")
                continue
            if os.path.isdir(full_path):
                shutil.rmtree(full_path)
                os.makedirs(full_path, exist_ok=True)
                cleared.append(d["path"])
        except OSError as e:
            errors.append(f"{d['path']}: {e}")

    return {"cleared": cleared, "errors": errors}


def _dir_size(path: str) -> int:
    """计算目录大小（字节），跳过符号链接与目录联接。"""
    if _is_link(path):
        return 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [
            d for d in dirnames if not _is_link(os.path.join(dirpath, d))
        ]
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                if _is_link(fp):
                    continue
                st = os.lstat(fp)
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
            except OSError:
                pass
    return total


def export_pre_check(text_content: str, source: str = "export") -> dict:
    """导出前敏感信息预检。返回 {'safe': bool, 'findings': [...]}。

    判据口径（pd01 / 20260922-1830 起）：`safe` 不再只看 high——
    `severity == "high"` 全档 **＋** `_BLOCKING_MEDIUM_TYPES`（email／password）都算拦。
    只增不减：原来会被拦的现在一定还拦。
    另补 `medium_count`／`blocking_count` 两个键：前者 `app.py` 与 `zip_exporter.py` 早就在用
    `.get("medium_count", 0)` 读，但本函数此前**从不返回该键** ⇒ 交付摘要里的中风险数恒为 0。
    """
    findings = scan_text_for_sensitive(text_content, source)
    high_severity = [f for f in findings if f.severity == "high"]
    medium_severity = [f for f in findings if f.severity == "medium"]
    blocking = [f for f in findings
                if f.severity == "high" or f.pattern_type in _BLOCKING_MEDIUM_TYPES]
    return {
        "safe": len(blocking) == 0,
        "findings": findings,
        "high_count": len(high_severity),
        "medium_count": len(medium_severity),
        "blocking_count": len(blocking),
        "total_count": len(findings),
    }
