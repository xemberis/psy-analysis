"""质量自检脚本。

快速确认核心功能正常：测试通过、ZIP 能导出、Word 能导出、金标准统计正确。
--mode full 增加 method_id 一致性、模板 Golden Flow、交付包结构、APA 表格测试。

运行:
  python scripts/release_gate.py            # 快速模式（默认）
  python scripts/release_gate.py --mode full  # 完整模式
退出码: 0=全部通过, 1=有失败
"""

import argparse
from hashlib import sha256
import json
import os
import time
import tempfile
import xml.etree.ElementTree as ET
import subprocess
import sys
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
FEED_SEEDS = ("domain_weights.yaml", "method_weights.yaml", "trending_weights.yaml")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _prepare_feed(reports: Path) -> Path:
    """Use the shipped dictionaries without opening a reader's feed or history."""
    source = ROOT / "data" / "literature_feed"
    target = reports / "literature_feed"
    target.mkdir()
    for name in FEED_SEEDS:
        data = (source / name).read_bytes()
        if not data.strip():
            raise ValueError(f"文献词表为空 {name}")
        (target / name).write_bytes(data)
    return target


def run_cmd(cmd: list[str], timeout: int = 300) -> tuple[int, str]:
    start = time.monotonic()
    # A browser fixture can leave a server holding the output pipe if the
    # parent times out. Keep bounded, file-backed output and stop only this tree.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            with subprocess.Popen(
                cmd,
                stdout=stdout,
                stderr=stderr,
                cwd=ROOT,
                start_new_session=os.name != "nt",
            ) as proc:
                try:
                    while True:
                        remaining = timeout - (time.monotonic() - start)
                        try:
                            proc.wait(timeout=max(0, min(remaining, 45)))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() - start >= timeout:
                                break
                            print(
                                f"    仍在运行，已用 {time.monotonic() - start:.0f} 秒",
                                flush=True,
                            )
                finally:
                    expired = proc.poll() is None
                    if expired:
                        try:
                            if os.name == "nt":
                                subprocess.run(
                                    [
                                        str(
                                            Path(os.environ["SystemRoot"])
                                            / "System32"
                                            / "taskkill.exe"
                                        ),
                                        "/T",
                                        "/F",
                                        "/PID",
                                        str(proc.pid),
                                    ],
                                    capture_output=True,
                                    timeout=10,
                                )
                            else:
                                import signal

                                os.killpg(proc.pid, signal.SIGKILL)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                stdout.seek(0)
                stderr.seek(0)
                output = (stdout.read() + stderr.read()).decode("utf-8", "replace")
                if expired:
                    return -1, f"{output}\nTIMEOUT after {timeout}s"
                return proc.returncode, output
        except (OSError, subprocess.SubprocessError) as exc:
            return -1, str(exc)


def _pytest_summary(output: str) -> str:
    """从警告/文档链接之后仍能取到真实 passed/skipped 汇总。"""
    for line in reversed(output.strip().splitlines()):
        if re.search(r"\b\d+ (passed|failed|skipped|xfailed|xpassed|error)s?\b", line):
            return line.strip()
    lines = output.strip().splitlines()
    return lines[-1].strip() if lines else ""


CONTRACTS = {
    "golden": ("金标准统计", ["golden_stats"], 120),
    "methods": ("方法编号", ["method_id_consistency"], 60),
    "templates": ("模板流程", ["template_golden_flows"], 180),
    "delivery": ("交付包结构", ["golden_delivery"], 120),
    "apa": ("APA 表格", ["apa_tables"], 60),
    "statistics": (
        "统计与证据",
        ["golden_stats_v2", "effect_size_ci", "output_formatter", "evidence_quality"],
        240,
    ),
    "privacy": (
        "隐私和降级",
        [
            "guardrails_pii",
            "privacy_archive_usage",
            "llm_gateway",
            "export_gate_global_scan",
            "ui_golden_research_flow",
        ],
        180,
    ),
    "workspace": (
        "工作区恢复",
        [
            "workspace",
            "workspace_state",
            "project_manager",
            "autosave",
            "template_center_ui",
        ],
        180,
    ),
    "accessible": ("无障碍交互", ["accessibility", "e2e_ui"], 180),
}


# Each file has one owner. The default invocation still discovers new files.
BROWSER_FILES = {
    "v52": ("旧版页面", "test_e2e_v52_paths.py"),
    "playwright": ("旧版项目", "test_playwright_e2e.py"),
    "golden_flow": ("旧版研究流程", "test_playwright_golden_research_flow.py"),
    "browser_flow": ("上传、分析和下载", "test_browser_analysis_flow.py"),
}


def _groups(full):
    explicit = []
    for tag, (label, names, timeout) in CONTRACTS.items():
        if full or tag == "golden":
            explicit.append(
                (tag, label, [f"tests/test_{name}.py" for name in names], timeout)
            )
    desk = sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_desk_*.py")
    )
    if not desk:
        raise ValueError("未找到工作台测试")
    explicit.extend(
        (key, label, ["tests/" + name], 480)
        for key, (label, name) in BROWSER_FILES.items()
        if full or key != "browser_flow"
    )
    explicit.append(("desk", "工作台", desk, 420))
    owned = [path for _, _, files, _ in explicit for path in files]
    if len(owned) != len(set(owned)):
        raise ValueError("发布检查存在重复分组")
    return [
        ("offline", "离线测试", ["--ignore=" + path for path in owned], 600),
        *explicit,
    ]


def _run_group(tag, label, targets, timeout, report_dir=None):
    start = time.monotonic()
    print(f"  [{label}] 开始，限时 {timeout} 秒", flush=True)
    cmd = [
        PYTHON,
        "-X",
        "utf8",
        "-m",
        "pytest",
        *targets,
        "--tb=short",
        "-ra",
        "--durations=8",
        "--color=no",
    ]
    if report_dir is not None:
        cmd.append("--junitxml=" + str(report_dir / f"{tag}.xml"))
    code, output = run_cmd(cmd, timeout=timeout)
    if report_dir is not None:
        (report_dir / f"{tag}.log").write_text(output, encoding="utf-8")
    detail = (
        _pytest_summary(output) if code == 0 else f"FAIL (exit {code}) {output[-1400:]}"
    )
    if code == 0 and report_dir is not None:
        try:
            rows = list(ET.parse(report_dir / f"{tag}.xml").iter("testcase"))
            if not rows or any(
                r.find("failure") is not None or r.find("error") is not None
                for r in rows
            ):
                raise ValueError("结果为空或包含失败项")
            if all(r.find("skipped") is not None for r in rows):
                raise ValueError("分组全部跳过")
        except (ET.ParseError, ValueError, OSError) as exc:
            code, detail = 1, f"FAIL 测试报告异常 {exc}"
    print(f"  [{label}] {time.monotonic() - start:.2f}s {detail}", flush=True)
    return code == 0, detail


def check_unit_tests(*, full=False, report_dir=None):
    try:
        groups = _groups(full)
    except ValueError as exc:
        return False, str(exc)
    failures, summaries = [], []
    for tag, label, targets, timeout in groups:
        ok, detail = _run_group(tag, label, targets, timeout, report_dir)
        summaries.append(f"{label} {detail}")
        if not ok:
            failures.append(label)
    if report_dir is None:
        return not failures, " / ".join(summaries)
    return not failures, "未通过 " + "、".join(
        failures
    ) if failures else f"{len(groups)} 组均通过"


def check_zip_export() -> tuple[bool, str]:
    """ZIP 交付包能正常生成。"""
    try:
        sys.path.insert(0, str(ROOT))
        from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
        from src.paper_writer.research_deliverable import ResearchDeliverableBundle
        from src.output.zip_exporter import build_deliverable_zip
        import zipfile

        paper = PaperDraftBundle(
            title="自检",
            source="gate",
            sections={
                "r": PaperSection(name="结果", markdown="t=2.1, p=.04", source="t")
            },
        )
        bundle = ResearchDeliverableBundle(
            project_id="gate",
            title="自检",
            paper_bundle=paper,
            analysis_cards=[
                {"method_id": "independent_ttest", "apa_text": "t(28)=2.1, p=.04"}
            ],
        )
        zip_bytes = build_deliverable_zip(bundle, mode="standard")
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
            assert "manifest.json" in names
            assert "AI_USAGE_DISCLOSURE.md" in names
        return True, f"PASS: ZIP {len(names)} 个文件"
    except Exception as e:
        return False, f"FAIL: {e}"


def check_word_export() -> tuple[bool, str]:
    """Word 导出。"""
    try:
        sys.path.insert(0, str(ROOT))
        from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
        from src.paper_writer.research_deliverable import ResearchDeliverableBundle
        from src.output.docx_exporter import build_deliverable_docx

        paper = PaperDraftBundle(
            title="自检",
            source="gate",
            sections={"r": PaperSection(name="结果", markdown="r=.45", source="t")},
        )
        bundle = ResearchDeliverableBundle(
            project_id="gate",
            title="自检",
            paper_bundle=paper,
            analysis_cards=[{"method_id": "pearson_corr", "apa_text": "r=.45"}],
        )
        docx_bytes = build_deliverable_docx(bundle, mode="standard")
        assert len(docx_bytes) > 500
        return True, f"PASS: Word {len(docx_bytes)} bytes"
    except Exception as e:
        return False, f"FAIL: {e}"


def _check_contract(tag):
    label, names, timeout = CONTRACTS[tag]
    return _run_group(tag, label, [f"tests/test_{name}.py" for name in names], timeout)


def check_golden_stats():
    return _check_contract("golden")


def check_method_id_consistency():
    return _check_contract("methods")


def check_template_golden_flows():
    return _check_contract("templates")


def check_delivery_structure():
    return _check_contract("delivery")


def check_apa_tables():
    return _check_contract("apa")


def check_statistics_and_evidence():
    return _check_contract("statistics")


def check_privacy_ai_integrity():
    return _check_contract("privacy")


def check_workspace_compatibility():
    return _check_contract("workspace")


def check_accessible_ui_flow():
    return _check_contract("accessible")


def check_template_data() -> tuple[bool, str]:
    """模板目录完整性（每个模板含 data.csv）。"""
    templates_dir = ROOT / "project_templates"
    if not templates_dir.exists():
        return False, "FAIL: project_templates/ 不存在"
    template_dirs = [d for d in templates_dir.iterdir() if d.is_dir()]
    missing = [d.name for d in template_dirs if not (d / "data.csv").exists()]
    if missing:
        return False, f"FAIL: 缺少 data.csv: {', '.join(missing)}"
    return True, f"PASS: {len(template_dirs)} 个模板完整"


def check_performance_budget() -> tuple[bool, str]:
    """关键离线操作必须全部低于已固化阈值，且不污染历史基线。"""
    code, output = run_cmd(
        [
            PYTHON,
            "-X",
            "utf8",
            "scripts/perf_smoke.py",
            "--json",
            "--strict",
            "--no-history",
        ],
        timeout=120,
    )
    if code == 0:
        try:
            # 第三方库偶尔会把初始化日志写到 stderr；run_cmd 合并输出后，
            # 从首个 JSON 对象开始解析即可保留可靠的性能摘要。
            json_module = __import__("json")
            payload, _ = json_module.JSONDecoder().raw_decode(
                output[output.index("{") :]
            )
            results = payload.get("results", {})
            slowest = max(results.items(), key=lambda item: item[1].get("ms", 0))
            return True, f"PASS: 0 WARN/FAIL；最慢 {slowest[0]} {slowest[1]['ms']} ms"
        except (ValueError, AttributeError, TypeError):
            return False, "FAIL: 无法核对性能报告"
    return False, f"FAIL (exit {code}): {output[-300:]}"


def _release_snapshot():
    """Check what actually ships, including the two Windows entry paths."""
    from src.desk.bundle import verify_bundle

    frontend = verify_bundle(ROOT / "desktop" / "dist", check_sources=True)
    files = [ROOT / name for name in ("run-desk.bat", "run.bat", "app.py")]
    for directory in ("src", "config", "tests"):
        files.extend((ROOT / directory).rglob("*.py"))
    return {
        "frontend": frontend,
        "files": {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)
        },
    }


def _check_release_snapshot(before):
    try:
        after = _release_snapshot()
    except (ValueError, OSError) as exc:
        return False, str(exc)
    if before["frontend"] != after["frontend"]:
        return False, "检查期间工作台界面已替换，不能将结果计入新版本。"
    files, current = before["files"], after["files"]
    changed = sorted(
        k for k in files.keys() | current.keys() if files.get(k) != current.get(k)
    )
    if changed:
        return False, "检查期间程序或测试已改动，涉及 " + "、".join(changed[:5])
    return True, "界面与源码匹配，启动入口、程序和测试在检查前后一致"


def main():
    parser = argparse.ArgumentParser(description="离线发布检查")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    full = args.full or args.mode == "full"
    start = time.monotonic()
    base = ROOT / "tmp" / "release-gate"
    base.mkdir(parents=True, exist_ok=True)
    reports = Path(tempfile.mkdtemp(prefix="full-" if full else "fast-", dir=base))
    print(f"检查报告 {reports}", flush=True)
    try:
        feed = _prepare_feed(reports)
    except (ValueError, OSError) as exc:
        print(
            f"准备隔离文献词表失败，请检查 data/literature_feed 中的配置文件。{exc}",
            flush=True,
        )
        return 1
    sys.path.insert(0, str(ROOT))
    os.environ["PYTHONPATH"] = str(ROOT)
    os.environ["PATH"] = (
        str(Path(PYTHON).parent) + os.pathsep + os.environ.get("PATH", "")
    )
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    if full:
        os.environ.update(
            PSY_DESK_BROWSER="1",
            PSY_BROWSER_TEST="1",
            PSY_DESK_PROOF=str(reports / "desktop"),
        )
    # The legacy R checks resolve Rscript with PATH. Use a user-selected
    # installation and leave the parent shell and its locale untouched.
    rscript = os.environ.get("PSY_RSCRIPT")
    if rscript and Path(rscript).is_file():
        os.environ["PATH"] = (
            str(Path(rscript).resolve().parent) + os.pathsep + os.environ["PATH"]
        )
    if os.name == "nt":
        for key in ("LANG", "LC_ALL", "LC_CTYPE"):
            if os.environ.get(key, "").lower() in {"c.utf-8", "c.utf8"}:
                os.environ.pop(key)
    os.environ.update(
        LITERATURE_FEED_DATA_ROOT=str(feed),
        PSY_ANALYSIS_HOME=str(reports / "workspace"),
        PSY_LEGACY_PROOF=str(reports / "legacy"),
        PSY_ANALYSIS_ARCHIVE_DIR=str(reports / "archive"),
        PSY_ANALYSIS_RECENT_DIR=str(reports / "recent"),
        PSY_ANALYSIS_LOG_DIR=str(reports / "logs"),
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        BENCHMARK_LLM_API_KEY="",
        DEEPSEEK_API_KEY="",
        OPENAI_API_KEY="",
    )
    results = {}
    if full:
        try:
            before = _release_snapshot()
            (reports / "release.json").write_text(
                json.dumps(before, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except (ValueError, OSError) as exc:
            print(f"发布文件核对失败，{exc}", flush=True)
            return 1
    gates = [
        ("测试", lambda: check_unit_tests(full=full, report_dir=reports)),
        ("ZIP 导出", check_zip_export),
        ("Word 导出", check_word_export),
        ("模板完整性", check_template_data),
    ]
    if full:
        gates.append(("性能预算", check_performance_budget))
        gates.append(("版本一致性", lambda: _check_release_snapshot(before)))
    for name, fn in gates:
        passed, message = fn()
        results[name] = {"ok": passed, "message": message}
        print(f"  [{name}] {message}", flush=True)
    ok = all(g["ok"] for g in results.values())
    seconds = round(time.monotonic() - start, 2)
    summary = {"full": full, "ok": ok, "elapsed_s": seconds, "checks": results}
    (reports / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{'全部通过' if ok else '有检查未通过'}，共 {seconds} 秒")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
