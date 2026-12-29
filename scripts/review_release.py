"""Compare a complete release run with explicit, chronological JUnit reruns.

The original release status is immutable. The output describes observed cases,
not whether all the sources at a single revision have passed a release gate.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

if __package__:
    from .release_gate import _groups
else:
    from release_gate import _groups


def cases(path):
    result = {}
    for case in ET.parse(path).iter("testcase"):
        key = (case.get("classname"), case.get("name"))
        if not all(key) or key in result:
            raise ValueError(f"{path} 用例缺少标识或标识重复 {key}")
        result[key] = (
            "failed"
            if case.find("failure") is not None or case.find("error") is not None
            else "skipped"
            if case.find("skipped") is not None
            else "passed"
        )
    if not result or set(result.values()) == {"skipped"}:
        raise ValueError(f"{path} 为空或全部跳过")
    return result


def review(directory, reruns):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary.get("full") is not True:
        raise ValueError("需要完整模式的原始报告")
    checks = summary["checks"]
    if "版本一致性" in checks and checks["版本一致性"]["ok"] is not True:
        raise ValueError("版本一致性未通过，请核实实际运行版本")
    for name in ("ZIP 导出", "Word 导出", "模板完整性", "性能预算"):
        if checks[name]["ok"] is not True:
            raise ValueError(f"{name}未通过，不能用 pytest 复验代替")
    original, failed_groups = {}, []
    for tag, label, _, _ in _groups(True):
        group = cases(directory / f"{tag}.xml")
        if original.keys() & group.keys():
            raise ValueError(f"重复执行的用例分组 {tag}")
        if "failed" in group.values():
            failed_groups.append(label)
        original.update(group)
    # A timeout or a crashed runner may leave an otherwise plausible XML file.
    expected = not failed_groups
    if checks["测试"]["ok"] is not expected or summary["ok"] is not expected:
        raise ValueError("原始退出状态与报告不符，请检查中断、超时或缺失的分组")
    if failed_groups and checks["测试"]["message"] != "未通过 " + "、".join(
        failed_groups
    ):
        raise ValueError("原始失败组与报告不符")
    latest = original.copy()
    trace = {}
    for path in reruns:
        for key, outcome in cases(path).items():
            if outcome == "skipped" and latest.get(key) in {"passed", "failed"}:
                # Losing required coverage cannot turn an earlier failure green.
                latest[key] = "failed"
            else:
                latest[key] = outcome
            trace[key] = path.name
    return {
        "original_gate_ok": summary["ok"],
        "original": dict(Counter(original.values())),
        "after_rechecks": dict(Counter(latest[k] for k in original)),
        "additional": dict(Counter(latest[k] for k in latest.keys() - original.keys())),
        "original_failures": [
            {"case": "::".join(k), "latest": latest[k], "recheck": trace.get(k)}
            for k, outcome in original.items()
            if outcome == "failed"
        ],
        "unresolved": ["::".join(k) for k, v in latest.items() if v == "failed"],
        "skipped": ["::".join(k) for k, v in latest.items() if v == "skipped"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="按用例对照完整发布记录与复验，保留原始门禁状态。"
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("reruns", nargs="*", type=Path, help="按执行顺序提供复验 XML")
    args = parser.parse_args()
    try:
        result = review(args.directory, args.reruns)
    except (KeyError, TypeError, ValueError, OSError, ET.ParseError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["unresolved"]))


if __name__ == "__main__":
    raise SystemExit(main())
