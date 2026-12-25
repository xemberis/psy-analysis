"""离线核验合成 CSV、分析导出与项目恢复。运行 python scripts/browser_smoke.py。"""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "keep_csv_ids_then_export_snapshot_and_restore_inference",
    "keyboard_upload_preview_analyze_and_read_back_downloads",
    "rename_and_duplicate_project_then_switch_back_with_the_original_table",
    "import_snapshot_and_return_to_project_with_current_csv",
)


def browser_path():
    override = os.environ.get("PSY_TEST_CHROMIUM")
    if override:
        return Path(override).resolve(strict=True)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as api:
        return Path(api.chromium.executable_path).resolve(strict=True)


def main():
    browser = browser_path()
    temp = ROOT / "tmp"
    temp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="browser-smoke-", dir=temp) as folder:
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "PATHEXT", "LANG", "LC_ALL",
        }}
        env.update(dict.fromkeys(("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
                                  "APPDATA", "LOCALAPPDATA", "MPLCONFIGDIR", "PSY_ANALYSIS_HOME"), folder))
        env.update(PSY_BROWSER_TEST="1", PSY_TEST_CHROMIUM=str(browser),
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(ROOT),
                   PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        test = ROOT / "tests/test_browser_analysis_flow.py"
        args = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-v", "--tb=short",
                "--basetemp", str(Path(folder) / "cases"), *(f"{test}::test_{case}" for case in CASES)]
        result = subprocess.run(args, env=env, cwd=folder)
        if result.returncode == 0:
            previews = ROOT / "test_artifacts" / Path(folder).name
            previews.mkdir(parents=True)
            for image in (Path(folder) / "cases").glob("*/analysis-*.png"):
                shutil.copyfile(image, previews / image.name)
            print(f"合成预览 {previews}")
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
