"""One real legacy correlation flow, with all state isolated before imports."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_legacy_correlation_interaction_baseline(tmp_path):
    env = dict(os.environ)
    for key, name in (
        ("PSY_ANALYSIS_HOME", "home"),
        ("PSY_ANALYSIS_ARCHIVE_DIR", "archive"),
        ("PSY_ANALYSIS_LOG_DIR", "logs"),
        ("LITERATURE_FEED_DATA_ROOT", "feed"),
    ):
        env[key] = str(tmp_path / name)
    for key in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        env.pop(key, None)
    script = """
import json, logging, socket, time
original_connect = socket.socket.connect
def local_only(self, address):
    if isinstance(address, tuple) and address[0] not in ('127.0.0.1', '::1', 'localhost'):
        raise OSError('Remote requests disabled for isolated baseline')
    return original_connect(self, address)
socket.socket.connect = local_only
from streamlit.testing.v1 import AppTest
from src.utils import autosave
autosave.BACKGROUND_AUTOSAVE_ENABLED = False
at = AppTest.from_file('app.py', default_timeout=30)
for key, value in {
    'privacy_accepted': True, 'onboarding_completed': True, '_onboarding_skipped': True,
    'app_mode': '📈 数据分析', 'has_auto_cleaned': True,
    'startup_check_done': True, '_heavy_preload_started': True,
}.items():
    at.session_state[key] = value
timings = {}
start = time.perf_counter()
at.run()
timings['ready_ms'] = round(1000 * (time.perf_counter() - start), 1)
assert not at.exception, [x.value for x in at.exception]
at.file_uploader(key='file_uploader').upload(
    'corr.csv', b'x,y\\n1,1\\n2,3\\n3,2\\n4,5\\n5,4\\n6,6\\n', 'text/csv')
start = time.perf_counter()
at.run()
timings['upload_ms'] = round(1000 * (time.perf_counter() - start), 1)
assert not at.exception, [x.value for x in at.exception]
at.text_area(key='request_input').set_value('分析 x 与 y 的 Pearson 相关')
next(x for x in at.button if x.label == '🔍 开始分析').click()
start = time.perf_counter()
at.run()
timings['analysis_ms'] = round(1000 * (time.perf_counter() - start), 1)
assert not at.exception, [x.value for x in at.exception]
out = at.session_state['analysis_output']
assert out['test_type'] == 'pearson_corr'
assert out['result'].corr_matrix.iloc[0, 1] == 0.886
assert out['result'].n_matrix.iloc[0, 1] == 6
assert not at.error, [x.value for x in at.error]
timings['actions'] = ['上传 CSV', '输入相关分析需求', '点击开始分析']
timings['coefficient'] = float(out['result'].corr_matrix.iloc[0, 1])
timings['n'] = int(out['result'].n_matrix.iloc[0, 1])
logging.shutdown()
print(json.dumps(timings, ensure_ascii=False))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        encoding="utf-8",
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(result.stdout.strip().splitlines()[-1])
    assert record["actions"] == ["上传 CSV", "输入相关分析需求", "点击开始分析"]
    print("LEGACY_BASELINE " + json.dumps(record, ensure_ascii=False))
