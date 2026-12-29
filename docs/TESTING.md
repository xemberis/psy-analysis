# 测试体系说明

## 测试层级

| 标记 | 含义 | 运行时机 |
|------|------|----------|
| (无标记) | 纯单元测试 | 每次改动后 |
| `integration` | 模块间协作测试 | 日常 |
| `ui` | Streamlit 渲染相关 | 改 UI 时 |
| `e2e` | Playwright 浏览器端到端 | 发版前 |
| `online` | 需要外部网络（Crossref 等） | 月度检查 |
| `benchmark` | LLM 漂移基准 | 月度/季度 |

## 日常开发命令

```powershell
# 快速离线测试（推荐日常使用）
.\.venv\Scripts\python.exe -m pytest -m "not online and not e2e and not benchmark" -q

# 只跑某个文件
.\.venv\Scripts\python.exe -m pytest tests/test_xxx.py -v

# UI 相关改动后
.\.venv\Scripts\python.exe -m pytest -m "ui" -v
```

## 解释器口径（两口径数字不可混比）

一切测试 / collect 一律用**仓内虚拟环境解释器**：`.venv/Scripts/python.exe -m pytest …`（Windows）。
系统 python 与 .venv 的依赖集不同，口径混用会把**环境差异误报成代码回归**。

| 口径 | 节点数字（2026-09-15/16 复跑） | 出处 |
|---|---|---|
| `.venv` 全量 | **2606 passed / 60 skipped / 0 failed**（4m22s）；同口径 9/14 夜为 2600/60 | `docs/insights/psy-interpreter-caliber-20260915.md`（引 915-40 result） |
| 系统 python 全量 | 2600 passed / 60 skipped；`collect-only` 口径下 collect=2665 | 同上（p914-19-bridge-collect-relocation） |
| `.venv` collect | **2665 collected / 0 error** | 同上 |
| 系统 python 跑 d914 批 | 曾出 **25 failed / 13 error 假失败** | `psy-interpreter-caliber-20260915.md` 前言 |

差异原因：系统解释器缺 Playwright 等依赖 ⇒ 收集与跳过判定与 `.venv` 不一致
（同一批用例在系统口径下报 ERROR、在 venv 口径下是 SKIP）；`.venv` 是 `requirements-lock.txt` 的权威镜像。

```powershell
# 权威口径（引用测试数字时必须用这两条，并附复跑时刻）
cd D:/code/psy-analysis
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests --collect-only -q | Select-Object -Last 1
```

> ⚠️ 表内 2606 / 2665 是 **9/15–9/16 的节点值**，不是现值。例如 2026-09-19 夜补测后 collect 已到 **2766**；
> 引用前请按上面的命令现跑一次。桥侧任务书若只写 `python -m pytest`，执行班按本口径替换解释器并在 result 披露
> （既有先例：915-19 / 915-40）。

## 发版前命令

在 Windows 仓库根目录执行 `./.venv/Scripts/python.exe scripts/release_gate.py --mode full`。准备好预构建的 `desktop/dist`、Chromium 和 R。浏览器可通过 `PSY_CHROME` 与 `PSY_TEST_CHROMIUM` 指定同一可执行文件，R 可通过 `PSY_RSCRIPT` 指定。完整模式开启桌面和旧版浏览器流程，离线回放默认运行，在线模型基准单独保留。

改动界面源码后，先运行 `npm --prefix desktop run build`，缺少依赖时先运行 `npm --prefix desktop ci`。构建会生成 `desktop/dist/release.json`，随整个目录一起交付。Windows 启动脚本使用 CRLF，构建产物按原始字节保存。工作台启动时核对页面、脚本和样式，运行不依赖 Node.js。

完整检查在开始时比对前端源码与构建清单，记录 `run-desk.bat`、`run.bat`、`app.py` 和 `src`、`config`、`tests` 下的 Python 文件。结束时再核对一次。`release.json` 保存在本次报告目录，版本变化会导致发布检查失败。

门禁把普通离线、九组专项、四组旧版浏览器及新版工作台分成 15 组，每个测试文件只分配一次。各组串行运行，超过 45 秒输出进度。报告在启动时打印的 `tmp/release-gate/full-*` 目录。组内出错会继续检查其余组，最终保留非零退出码。另查 ZIP、Word、模板和性能预算。

每次检查只从 `data/literature_feed/` 复制 `domain_weights.yaml`、`method_weights.yaml` 和 `trending_weights.yaml` 到独立目录。词表缺失或为空时会先报错。不要用个人文献库替代这三份词表。旧版上传分析流程失败时可在报告的 `legacy/analysis/` 下查找失败截图，截图仅在浏览器仍可用时留存。

修复后可以把失败用例的复验 XML 与原始报告对照。以下路径仅作示例，多个复验文件按执行先后传入。复验工具按类名和参数化用例名匹配，缺少原始分组、重复计数或导出检查失败会报错。有版本一致性检查的报告必须通过该项。工具不会比对当前工作区。返回 0 表示所给记录中没有未解决的失败项，原始发布状态保留在 `original_gate_ok`。仅原始完整检查的结果可用于确认同一轮全部通过。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_release_gate.py --junitxml=tmp/recheck.xml
.\.venv\Scripts\python.exe scripts/review_release.py tmp/release-gate/full-示例 tmp/recheck.xml
```

参见[最新检查与跳过原因](RESEARCH_DESK_ROUND7.md)。[逐行核对与跨研究引用](../tests/test_desk_review_flow.py)用隔离的合成样例检查浏览器实际下载的文件、版本切换与历史分析定位。新建含超长文本的参数测试时请使用简短的 `ids`，以免 Windows 的测试环境变量超长。

需要单独测量首算时，在 Windows 仓库根目录运行 `./run-desk.bat --smoke`。脚本使用临时目录和合成问卷，核对计算与论文引用后关闭窗口。计时分别报告窗口启动、打开示例、进入分析到结果、点击确认到结果及总耗时。以下单项命令适合按需诊断。

```powershell
# 全量离线测试（含集成）
.\.venv\Scripts\python.exe -m pytest -m "not online and not benchmark"

# 性能 smoke（检查性能退化）
.\.venv\Scripts\python.exe scripts/perf_smoke.py

# 性能 smoke JSON 模式（CI 用，可 json.loads 解析）
.\.venv\Scripts\python.exe scripts/perf_smoke.py --json

# 系统指标报告（确认版本号、代码量一致）
.\.venv\Scripts\python.exe scripts/generate_system_report.py --format markdown --collect-pytest
```

## 月度联网检查

```powershell
# 检查文献源（Crossref 等）是否可达
.\.venv\Scripts\python.exe -m pytest -m online -v
```

## 关键守护测试

以下三组测试是核心闭环守护，每次改动后建议运行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_llm_cancel.py tests/test_recent_datasets.py tests/test_export_naming_global.py tests/test_literature_review_service.py tests/test_paper_draft_bundle.py -q
```

## Playwright E2E 测试

浏览器端到端测试使用 Playwright，验证真实用户流程。

### 安装

```powershell
# 安装 Python 包
.\.venv\Scripts\pip.exe install playwright pytest-playwright

# 安装浏览器（仅需 Chromium）
.\.venv\Scripts\playwright.exe install chromium
```

### 运行

```powershell
# 黄金路径（使用 demo 项目数据，无需网络和 API key）
.\.venv\Scripts\python.exe -m pytest tests/test_playwright_golden_research_flow.py -m e2e -v

# 完整 E2E（含更多路径覆盖）
.\.venv\Scripts\python.exe -m pytest tests/test_playwright_e2e.py -m e2e -v

# 所有 E2E
.\.venv\Scripts\python.exe -m pytest -m e2e -v
```

### 失败诊断

- 失败截图保存于 `test_artifacts/screenshots/`
- 失败 trace 保存于 `test_artifacts/traces/`
- 用 Playwright Trace Viewer 打开 trace：`npx playwright show-trace test_artifacts/traces/test_xxx.zip`

### 注意事项

- 新旧版的浏览器流程使用隔离目录和本机动态端口，避免与正在使用的项目冲突。
- 测试自动启动和关闭 Streamlit 服务器
- `test_artifacts/` 目录已加入 `.gitignore`

---

## 常见失败处理

| 失败情况 | 解法 |
|---------|------|
| `import error` 类测试失败 | 本项目非安装包（根目录无 pyproject.toml/setup.py），可编辑安装不适用；请从项目根用 `.venv\Scripts\python.exe -m pytest` 运行，确实缺依赖再 `.venv\Scripts\pip.exe install -r requirements.txt` |
| `online` 标记测试超时 | 检查网络连接，Crossref 可能限流 |
| `perf_smoke` 显示 WARN | 非错误，只是超阈值提醒；FAIL 才需要排查 |
| pytest 收集报错 | 运行 `pytest --collect-only` 查看哪个文件语法错 |
| `test_export_naming` 失败 | 检查新加的 `st.download_button` 是否用了 `export_filename()` |
