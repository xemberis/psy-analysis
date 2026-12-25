# 2026-12-12 分析工作流优化

## 使用变化

- 选择缺失值处理方式后，可在分析前点击「预览缺失影响」，比较各列原始缺失、越界、实际插补及未填数量。正式结果和 HTML 报告保留处理记录。
- 量表越界值先标为缺失，再计算插补值。例子中，合法范围为 1 到 5 的一列含 1、2、999 时，均值插补使用 1.5。整列没有有效值时保留缺失。预处理或配置错误会停止本次分析并提示原因。
- 描述统计按实际变量显示有效样本量范围。相关分析的文字、矩阵、逐对审计表与 HTML 报告共用显著性标记，指出校正口径和不可计算的配对。
- 保存流程时记录分析设置和源数据指纹。重放时提示数据变动、逐步展示样本量与失败原因，并保留已有工作区结果。

## 第一轮改动文件

| 文件 | 作用 |
| --- | --- |
| `app.py`、`src/ui/renderers.py`、`src/ui/undergrad_wizard.py` | 缺失处理预览、结果记录、缓存和失败状态 |
| `src/analysis/data_quality.py`、`src/analysis/descriptive.py`、`src/analysis/runner.py` | 越界处理、可空数据类型、异常阻断与分析记录 |
| `src/analysis/fingerprint.py`、`src/parser/intent_resolver.py`、`src/utils/workspace.py` | 共享数据指纹、缺失处理方式和快照持久化 |
| `src/utils/pipeline_recipe.py`、`src/utils/pipeline_manager.py` | 批量步骤校验和重放诊断 |
| `src/analysis/correlation.py` | 只计算上三角，并镜像系数、显著性及样本数 |
| `src/output/correlation_audit.py`、`src/output/formatter.py`、`src/output/interpretation.py`、`src/output/html_report.py` | 统一表格与解释、报告布局和安全文本转义 |
| `tests/test_preprocessing_integrity.py`、`tests/test_correlation_output_consistency.py`、`tests/test_correlation_stars_holm.py`、`tests/test_pipeline_recipe_ui.py`、`tests/test_e2e_ui.py` | 合成数据、流程重放、结果展示和页面交互回归 |

## 第一轮验收

使用项目 `.venv`，工作区、归档、日志和文献数据根目录指向独立临时目录，禁用模型密钥。22 个相关测试文件合计 **328 项通过**，用时 42.40 秒，包含 Streamlit AppTest。合成 5 变量的 Pearson 或 Spearman 矩阵，底层相关计算次数由 20 降到 10，4 变量偏相关由 12 降到 6。比较的是调用次数，未测量整页速度。

```text
tests/test_questionnaire_boundary_and_invalid_values.py
tests/test_analysis_result_schema.py
tests/test_workspace.py
tests/test_workspace_plan_item_ranges.py
tests/test_pipeline_manager.py
tests/test_pipeline_recipe_ui.py
tests/test_analysis_html_report.py
tests/test_wizard_missingness_preview.py
tests/test_item_ranges_bridge.py
tests/test_correlation_audit_render.py
tests/test_partial_correlation_inference.py
tests/test_output_formatter.py
tests/test_correlation_stars_holm.py
tests/test_effect_size_ci.py
tests/test_output_interpretation_helpers.py
tests/test_correlation_output_consistency.py
tests/test_preprocessing_integrity.py
tests/test_golden_stats.py
tests/test_robustness.py
tests/test_e2e_ui.py
tests/test_app_defaults_keys_snapshot.py
tests/test_workspace_restore_pairing_pins.py
```

## 第二轮使用变化

- CSV、TSV 的列预览和实际加载共用同一套编码与分隔符识别。支持 UTF-8、带字节序标记的 UTF-16 和 UTF-32、GBK、GB18030，并提示 Latin-1 回退。可识别逗号、分号及制表符。选择部分列时额外逐行检查字段数，防止末尾多出的字段被静默丢弃。
- 对多表 Excel，先选择工作表，再点「导入所选工作表」。超过 20 MB 的表格文件可先选列。新文件没有可用行、重复表头或格式有误时，保留当前数据、计划和分析结果。导入成功后清除上一份数据的分析历史、缓存和待下载快照。
- jsPsych JSONL 会显示跳过的行数和最多 8 个原始行号。嵌套对象和列表保留可还原的 JSON 文本，展开字段与已有列重名时保留原列并提示。
- 多重比较提示可切换需求文本或单次确认，确认后数据、需求或相关分析历史如有变动，需要重新核对。分析失败不会自动归档、复用缓存或提供正式结果导出。相关分析的提示只看不同变量之间的系数。
- 在结果区点「导出 Excel 工作簿」按表核对分析记录、预处理、描述统计和已支持的检验结果。CSV 保留分节格式，HTML 展示同一批主要结果表。批量流程可勾选「复跑时同时生成 Excel 工作簿」，即使一项失败也可下载其他项结果。
- 作业包以实际分析时的方案为准。输入或设置与快照不一致时，避免将旧报告与新数据一起导出。软件标记的身份字段仍按原规则脱敏。CSV 中有公式含义的文本加单引号，Excel 中按文本写入。JSON 快照保存带行列标签的矩阵，采用临时文件写完后原子替换。

## 第二轮改动文件

| 文件 | 作用 |
| --- | --- |
| `.gitignore`、`src/data/tabular.py`、`src/data/loader.py` | 仅允许数据加载目录的 Python 源码进入版本控制，预览、选列、编码检测与导入校验 |
| `src/experiment_design/jspsych_data_importer.py` | 安全展开试次字段，保留原列及诊断 |
| `app.py`、`src/ui/data_upload.py`、`src/ui/upload_state.py`、`src/ui/session_reset.py` | 选表、错误恢复、单次确认与会话状态清理 |
| `src/output/result_tables.py`、`src/output/html_report.py`、`src/ui/renderers.py`、`src/utils/pipeline_manager.py` | 共享汇总表、Excel、CSV 和多步复跑导出 |
| `src/ui/app_pages_text.py`、`src/analysis/runner.py` | 作业包输入校验、方法说明与快照保存 |
| `tests/test_import_integrity.py`、`tests/test_result_exports.py`、`tests/test_e2e_ui.py`、`tests/test_pipeline_recipe_ui.py` | 合成文件、内存工作簿与 ZIP 回读、错误状态和按钮交互 |

## 第二轮验收

两轮累计 **31 个相关测试文件、474 项通过**，用时 56.46 秒。此数字包含第一轮回归，不重复相加。对本轮修改的已跟踪文件执行 `git diff --check`，未发现空白错误。

另建独立临时目录，沿用上述隔离设置。除了第一轮的 22 个测试文件，还运行以下 9 个文件。覆盖 GBK、UTF 字节序、嵌入换行、预览后字段溢出、选表、坏行位置、同名文件替换失败、工作簿公式文本、部分失败的批量复跑和快照写入中断。大文件交互测试通过降低测试阈值触发列选择，未将生产环境阈值调低。

```text
tests/test_result_exports.py
tests/test_import_integrity.py
tests/test_data_loader.py
tests/test_jspsych_data_importer.py
tests/test_upload_state.py
tests/test_session_reset.py
tests/test_export_gate_global_scan.py
tests/test_golden_path_e2e.py
tests/test_reliability_bands.py
```

## 第三轮使用变化

- 首次进入可通过键盘跳至主要内容。数据分析页用“准备数据、设置分析、核对结果”提示当前位置，当前数据状态支持屏幕阅读器，长文件名在窄屏自动换行。可选组件提示放到设置区，文件上传器按现有 50 MB 限制展示。
- 点击「5 分钟体验」会实际运行演示步骤。已有研究打开演示时，演示状态单独保留，点「返回当前研究」可继续原流程。论文助手在桌面展示全部七个步骤，在窄屏展示当前步骤。
- 论文初稿区分输入和预处理后保留的行数，使用实际方法和软件版本。既有数据不能说明的招募人数、软件版本及统计量不再自动补写。切换方法沿用原方案的变量和缺失值设置，按原有规则判断能否切换。遇到分析失败或禁止切换，原结果仍可核对。
- Word 和 ZIP 下载绑定当前项目、结果及导出设置。修改题目、封面或相关选项后要先重新生成。交付包内的 Word 与本次单独下载的文档一致。
- 复跑某一步中断或失败，可在当前会话点击「继续未完成的 N 步」，保留已完成的结果表。勾选工作簿可随时打包，无需重复分析。切换项目或修改数据、步骤配置后撤下旧结果。需要保留时，请先下载可交换方案和工作簿。
- 侧栏「项目 · 工作区」可导入 JSON 快照为独立项目。先还原并验证目标，待当前项目保存完成后再切换。遇到锁冲突、快照损坏、文件缺失或保存失败，保留当前研究。创建项目时先写完整快照再登记项目索引，避免残留空项目。

## 第三轮改动文件

| 文件 | 作用 |
| --- | --- |
| `app.py`、`src/ui/onboarding.py`、`src/ui/pages/privacy_gate.py`、`src/ui/workspace_chrome.py`、`src/ui/accessibility.py`、`src/ui/design_system.py`、`src/utils/env_check.py` | 入门、键盘操作、状态提示与响应式布局 |
| `src/ui/undergrad_wizard.py`、`src/ui/wizard_artifacts.py`、`src/output/wizard_draft.py`、`src/output/formatter.py`、`src/output/correlation_audit.py`、`src/output/docx_exporter.py` | 方法切换、草稿数据来源和 Word、ZIP 一致性 |
| `src/utils/pipeline_manager.py`、`src/ui/renderers.py`、`src/ui/session_reset.py`、`src/ui/upload_state.py` | 批量复跑、会话内恢复及旧结果清理 |
| `src/ui/project_panel.py`、`src/utils/project_manager.py`、`src/utils/workspace.py` | 项目切换、首次恢复、项目索引与保存异常 |
| `tests/test_browser_analysis_flow.py`、`tests/test_design_system.py`、`tests/test_e2e_ui.py`、`tests/test_wizard_draft.py`、`tests/test_undergrad_wizard_warnings.py` | 真实浏览器、演示与下载、方法切换和草稿验证 |
| `tests/test_project_panel_ui.py`、`tests/test_project_manager.py`、`tests/test_session_reset.py`、`tests/test_pipeline_recipe_ui.py` | 项目数据保护、中断恢复和失败重试 |

## 第三轮验收

在临时源码副本运行以上 31 个文件和下面 25 个文件，共 **56 个文件、748 项通过**，用时 107.52 秒。副本仅包含所需源码、配置、演示模板及测试基准数据，应用目录、日志、档案和文献库均隔离。模型密钥为空，Python 审计钩子拦截非本机连接。涉及源码变异的检查仅在副本中执行。

```text
tests/test_wizard_draft.py
tests/test_docx_export.py
tests/test_wizard_figure_specs.py
tests/test_undergrad_wizard_warnings.py
tests/test_assumption_router.py
tests/test_onboarding.py
tests/test_privacy_gate.py
tests/test_accessibility.py
tests/test_startup_checks.py
tests/test_design_system.py
tests/test_apa7_gate_and_citation.py
tests/test_apa7_manual_string_pin.py
tests/test_env_check.py
tests/test_project_panel_ui.py
tests/test_project_panel_banner_s1002_16.py
tests/test_undergrad_wizard_gap_warning_observability.py
tests/test_s1007_04_wizard_silent_pass_observability.py
tests/test_two_way_anova_route.py
tests/test_independent_mean_difference_ci.py
tests/test_nonparametric.py
tests/test_reliability.py
tests/test_project_manager.py
tests/test_autosave.py
tests/test_autosave_bg.py
tests/test_e2e_rendering.py
```

单独使用项目的 Streamlit 1.59.1、Playwright 1.64.1 和本机 Chromium 完成 **4 项真实浏览器回归**，用时 70.46 秒。测试在新的本机随机端口启动临时副本，浏览器仅放行该端口的请求。可在仓库目录执行下列命令复现，结束后关闭临时实例。

```powershell
$env:PSY_BROWSER_TEST = '1'
& .venv\Scripts\python.exe -B -m pytest -q tests/test_browser_analysis_flow.py
```

- 1366 × 820、360 × 800 两种宽度均从隐私声明、首次入门到键盘分析，核对 6 行输入、1 行移除、5 行保留以及 Excel、HTML、CSV 的同一快照编号。
- 1280 × 800 演示在论文助手检查桌面与窄屏进度，核对输入 200 行、保留 183 行，回读 Word 和 ZIP 文件。修改论文题目后原下载入口消失。
- 1366 × 820 上传合成 CSV，导入另一份快照为新项目，再切回原项目。核对当前数据指示和页面异常。

## 第四轮计算与报告

中介分析先把所选列转成数值数组，每轮只抽取所需行并复用设计矩阵，减少 pandas 列对象和索引的重复创建。保留抽样次数、随机数生成器、抽取顺序、样本标准差、带截距的 statsmodels OLS 以及原有的偏差校正区间计算方式。新增回归用原 pandas 计算逐轮核对单中介和并列中介的路径乘积。

对固定的 100 行合成数据，用同一个解释器、同一组库和种子 42 分别运行变更前后的源码，计时不包含模块导入和数据准备。单次测量仅反映本机当前环境。

| 输入 | 原实现 | 本次实现 | 核对 |
| --- | ---: | ---: | --- |
| 一条中介路径，5,000 次重采样 | 21.02 秒 | 1.31 秒 | 路径系数表和区间表的原有列一致 |
| 两条并列路径，64 次重采样 | 0.545 秒 | 0.045 秒 | 路径系数表和区间表的原有列一致 |

对于原先可能产生错误判断的输入，处理方式有意改变。变量恒定、非有限或没有有效重采样时，显示无法计算并停止导出。单次重采样中任何路径无法拟合、出现恒定列或非有限效应值时，整次排除，避免用零填充失败项。区间表同时显示有效次数和尝试次数，进度回调按尝试次数触发。旧记录中不可用的区间只在展示时标注「无法计算」，保留原文件。

本次补充中介分析在页面、结果卡、分析摘要、论文草稿及各导出文件中的区间展示，逐条列出并列路径和总间接效应。接近零的非零区间端点保留有效位。模型摘要的 R² 标签与本来就使用的 Y 对 X 和中介变量的模型一致。

| 文件 | 作用 |
| --- | --- |
| `src/analysis/advanced.py`、`src/analysis/runner.py` | 重采样开销、失败路径及有效次数 |
| `src/analysis/result_card.py`、`src/output/mediation_summary.py`、`src/output/formatter.py`、`src/output/interpretation.py`、`src/output/reasoning.py` | 直接使用实际区间表，保留零值，识别旧版无效区间 |
| `src/output/apa_tables.py`、`src/output/result_tables.py`、`src/output/wizard_draft.py`、`src/ui/renderers.py`、`src/ui/undergrad_wizard.py` | 区间表、论文草稿、下载和页面说明 |
| `tests/test_mediation_integrity.py`、`tests/test_characterization_redline_sem.py` | 旧版逐轮对照、失败注入、部分无效、旧快照、页面与导出。保留原有正常区间的固定断言，将旧版错误行为的断言改成验证明确报错 |

## 第四轮验收

在临时副本追加下列 10 个测试文件，累计 **66 个文件、1,010 项通过**，用时 114.27 秒。独立 Chromium 回归另有 **4 项通过**，用时 91.25 秒。结果卡区间端点精度调整后另复测 129 项通过，已计入上述文件范围。

```text
tests/test_mediation_integrity.py
tests/test_characterization_redline_sem.py
tests/test_analysis_result_card.py
tests/test_apa_tables.py
tests/test_output_reasoning.py
tests/test_result_card_registry_snapshot.py
tests/test_result_card_runner_contract.py
tests/test_result_card_v2_methods.py
tests/test_semantic_alignment.py
tests/test_golden_stats_v2.py
```

没有调整随机重采样的默认次数，也未尝试用测试性能推断所有样本的提速比例。现有结果的学科解释、模型选择和样本适用性仍需研究者独立核对。

## 第五轮大文件导入与失败恢复

- 超过 20 MiB 的 CSV、TSV 和 Excel 可在成功导入后勾选「重新选择导入列」。选项没有变化时保留当前结果，改动后点加载才替换当前数据。大于该阈值的其他格式先提示需完整导入，点击确认后再解析。50 MiB 上传上限不变。
- CSV 首批 64 KiB 以外的空字节会触发包含位置的错误，防止回答被截断。超宽表头按完整逻辑行检查同名列。jsPsych 的 CSV 专用导入沿用相同编码识别和列名检查，避免重复打开上传流。全部试次类型缺失时仍能查看其他字段。
- jsPsych 逐行 JSON 按 CR、LF 或 CRLF 分行，回答内的 Unicode 分行符保留。重复键、非有限值、非对象或格式错误的行按原因计数，最多展示 8 个原始行号，不显示被跳过的内容。整个 JSON 数组解析失败时直接阻止导入。实验工具的 `raw_df` 保留列名归一化与反应时转换之前的值，嵌套字段以可还原的 JSON 文本保留。

| 文件 | 作用 |
| --- | --- |
| `src/data/trial_records.py`、`src/data/loader.py`、`src/experiment_design/jspsych_data_importer.py` | 逐行解析、按列累计、共享校验、保留原值与错误行号 |
| `src/data/tabular.py`、`src/ui/data_upload.py`、`app.py` | 宽表头与空字节校验、大文件重选列和整文件导入 |
| `tests/test_trial_streaming.py`、`tests/test_e2e_ui.py`、`tests/test_browser_analysis_flow.py` | Unicode、缺字段、重复键、非有限值、原始流回卷、按列加载和错误替换 |

## 第五轮验收

使用之前的隔离方法，在 66 个文件基础上增加 `tests/test_trial_streaming.py`，累计 **67 个文件、1,025 项通过**，用时 131.10 秒。另跑 **5 项 Chromium 真实流程**，用时 111.38 秒。新增流程用生产环境的大小阈值，上传超过 20 MiB 的合成 CSV，先选一列，再扩展到两列，最后尝试上传带空字节的损坏文件。验证原来的 2,100 行、2 列仍然保留。

另在两个独立进程中用相同的项目虚拟环境读取 21,960,000 字节的合成 JSONL，含 36,000 条试次、4 列及中文回答。按同一脚本用 tracemalloc 测量加载期间的 Python 分配峰值，变更前后分别为 67.84 和 38.11 MiB，单次用时 0.70 和 0.66 秒。计时不含源文件构造。该数值没有包含所有底层库分配和浏览器内存。

逐行解析适用于 JSONL。数组 JSON 仍需整体解析，导入后完整数据表及展开列仍驻留内存。非常宽的表格、稀疏试次或单条很长的回答可能增加内存消耗。CSV 完整加载会多做解码和空字节核对，未对所有编码测量时延。

## 第六轮项目恢复、分析复查与保存隔离

- 真实浏览器复现了一个项目切换问题。切回原项目后首屏显示正确，但第一次预览或下载会收到先前上传的 CSV，覆盖刚恢复的结果。切换项目、开始新研究或读取档案后，现在会替换上传控件实例。编辑分析需求后会明确提示上次分析尚未改变，可一键恢复需求。开始分析或清空时丢弃旧下载，清空也触发保存。
- 旧版快照保留原读取方式。新快照在原有 CSV 之外保存常用列类型、文本缺失位置、字符串分组顺序、常见行标签及内容校验。编号前导零、文本 “NA”、空字符串和缺失位置可区分。校验失败、分析设置或汇总表结构损坏时，导入流程不替换当前研究。旧快照中残缺的变量检查信息会按恢复的数据补算。
- 本地分析设置补存评分者列、量表结构、重测列、结构路径和效标设置。保存与下载共用允许导出的汇总表，恢复后显示核对状态，可直接下载汇总 CSV 或 Excel。不会在切换项目时自动复跑和重复归档。快捷分析失败时不再进入已完成历史或归档，成功后同步安排项目保存。缓存命中还要求缓存标记属于正在显示的结果。
- 后台队列仅合并同会话同项目的待写版本，每个会话单独接收保存结果。最多保留 8 个待写任务，满时明确提示另存；旧任务不冒充新一次保存成功。后台空闲时释放上一项数据及打包后的大字符串。保存错误在后续页面交互时显示，不用再运行一次分析。

| 文件 | 作用 |
| --- | --- |
| `src/utils/workspace_frame.py`、`src/utils/workspace.py` | 表格往返、输入校验、分析计划和汇总恢复 |
| `src/output/result_tables.py`、`src/output/html_report.py`、`src/ui/renderers.py` | 汇总表、旧报告兼容、来源提示及下载 |
| `app.py`、`src/ui/quick_entries.py`、`src/ui/session_reset.py`、`src/utils/guardrails.py` | 上传和请求隔离、失败历史、缓存与旧记录兼容 |
| `src/utils/autosave.py`、`src/utils/autosave_bg.py` | 分会话保存回执、队列合并和释放 |
| `tests/test_workspace_recovery.py`、`tests/test_autosave_sessions.py`、`tests/test_e2e_ui.py`、`tests/test_browser_analysis_flow.py`、`tests/test_quick_entries_min.py` | 切换下载、历史数据、阻塞写入、并行会话、异常恢复 |

## 第六轮验收

使用前述临时源码副本和合成数据，在第五轮基础上增加下列 8 个文件，合计 **75 个文件、1,077 项通过**，用时 148.99 秒。

```text
tests/test_autosave_sessions.py
tests/test_workspace_recovery.py
tests/test_workspace_pair_write_s93001.py
tests/test_quick_entries_min.py
tests/test_quick_entries_warning_timing.py
tests/test_restore_consistency_s1004_01.py
tests/test_autosave_throttle.py
tests/test_autosave_acceptance_h912_06.py
```

另跑 **5 项 Chromium 流程**，用时 139.19 秒。扩展了项目切换验证，用 36 行合成数据做相关分析，记录预处理排除 1 行、保留 35 行。编辑并恢复需求，导入另一个旧版项目并预览，切回原项目后逐字节核对两份 CSV，最后清空结果并回读下载的项目 JSON。确认分析历史仍为 1 条。

工作区保存的是可导出的汇总，未重建所有内部检验对象、外部专家评分矩阵、图表或生成式解读。混合或特殊类型列可能按文本恢复，页面会提醒核对。旧快照未存的类型和检验表无法补回。内容校验不能证明文件来源。多窗口编辑同一项目仍按写入顺序保存，不提供协同合并或冲突解决。

## 第七轮　设置、样本数与实际导出对齐

同一组合成记录从界面切换置信水平，原先 90%、95%、99% 三次经分析入口均得到区间下限 -3.872，单独调用底层函数却不同。三类 t 检验现在都使用计划中的置信水平，单样本保留参考值，配对按第一列减第二列输出，独立样本保留组别顺序和 Welch 非整数自由度。页面、结果卡、表格、草稿及工作区保留实际参数。修正零统计量显示为空、配对方向在文字中颠倒等问题。其他检验不再出现一个不会生效的向导置信度滑块。

论文向导 13 种方法直接绑定所选变量和次序。新上传、最近数据、演示和自由分析共用数据交接，同名文件重新核验，坏文件不清空已有结果。清洗时显示删除前后的行列数，近零方差仍有变异的列不会自动删除。删除至空表时保留全部旧数据和日志。撤销、jsPsych 长宽表往返、切换文件同步更新元信息与变量类型，清空失效的图表和下载。工作区中与主表、结果相同的对象只保存一次，重开时按已验证字段恢复。

涉及 `app.py`、`src/analysis/{runner,ttest,result_card}.py`、`src/output/{result_tables,wizard_draft,formatter,interpretation,apa_tables,reasoning}.py`、`src/paper_writer/section_writers.py`、`src/ui/{renderers,undergrad_wizard,wizard_analysis,session_reset,upload_state,cleaning_wizard}.py` 和 `src/utils/workspace.py`。新增或扩展以下测试。

- `tests/test_ttest_reproducibility.py` 核对 90%、95%、97.5% 和 99% 区间、有效样本、配对顺序及各格式输出。
- `tests/test_wizard_plan_selection.py` 核对推荐方法及变量，错误设置不得静默换方法。
- `tests/test_wizard_data_flow.py` 用 12 行合成数据从上传、去常数和删除含缺失的行、选择分析直至项目恢复，再导出 Excel。原表 12 行，向导清洗后 11 行，分组缺失 1 行，实际检验 10 行。
- `tests/test_browser_analysis_flow.py` 实际切换 90% 和 99% 并回读两次下载的工作簿，区间下限分别为 -3.006、-5.906。

第六轮基础上添加上述三个 Python 模块及 `tests/test_cleaning_wizard.py`、`tests/test_recent_datasets.py`，隔离回归 **1,155 项通过**，用时 86.70 秒。另有 **6 项 Chromium 流程通过**，用时 105.47 秒。恢复的已存汇总可以导出，生成新草稿前仍需重跑分析。撤销历史仅保留在会话中，项目恢复会保留此前已保存的清洗文字。

## 第八轮　最近上传的副本

向导上传区增加本地副本开关，默认沿用原有开启设置，关闭后在本会话后续上传时保持关闭。该开关只控制「最近使用的数据集」，不会清除已存副本或关闭项目自动保存。清除按钮增加确认，并在部分删除失败时提示重试。

`src/utils/recent_files.py` 将快照和索引写入同目录临时文件，完成后再替换。索引写入成功后才淘汰旧快照。进程内并发保存串行更新索引。新增内容摘要和字段核对，避免读取已损坏的文件或跟随异常路径。新 CSV 备用格式保留可还原的列类型、带前导零的编号、文本 NA、空串、缺失位置和索引。若备用格式无法保留混合列则跳过快照。旧快照仍可读取，但无法补回未保存的类型信息。索引损坏时停止覆盖，界面不会列出不可用的条目。

`src/utils/app_paths.py` 添加 `PSY_ANALYSIS_RECENT_DIR`，优先于 `PSY_ANALYSIS_HOME/recent_datasets`。两项都未配置时仍用原来的仓库 `data/recent_datasets`。不迁移现有文件。另改动 `src/ui/undergrad_wizard.py` 和 `src/utils/workspace.py`，后者确保重建的字段信息和向导引用保持一致。

新增并扩展 `tests/test_recent_datasets.py`、`tests/test_wizard_data_flow.py`。包含索引写入中断、篡改、损坏、临时文件清理、旧格式、10 次多线程保存以及切换页面后上传副本偏好。与清洗、工作区、上传和向导选项共 8 个文件 **145 项通过**，耗时 26.10 秒，与第七轮存在重叠。未模拟多个应用进程同时写入，进程异常退出时也不保证零残留，内容摘要不能验证文件来源。

## 第九轮　模式切换与交付前复核

关闭再开启全流程向导后，继续本项目原来的步骤。自由分析或快捷入口运行失败时，保留上次成功结果、设置、分析历史和缓存，单独提示本次错误。自由模式成功替换结果或清空分析后，向导回到设置，保留已有选列、置信水平和课题，重新运行后才能用于写作。恢复过期断点也会检查数据和结果是否还在。

Word 题目、单位及手册标题等在本项目会话中保留，切换项目时清除。用答辩题、掌握状态和标题页内容核对 PDF 下载。内容已变更时撤下过期的手册及相应的交付包。勾选答辩掌握状态会立即更新进度。Word 附录在本轮答辩题渲染完成后再准备，避免附上上轮题目。封面模板本身不加入项目快照。

涉及 `app.py`、`src/ui/{analysis_state,quick_entries,session_reset,undergrad_wizard,upload_state,wizard_analysis,wizard_artifacts}.py` 和 `tests/{test_e2e_ui,test_quick_entries_min,test_session_reset,test_wizard_data_flow,test_browser_analysis_flow}.py`。第七轮相同范围隔离回归 **80 个文件 1,173 项通过**，用时 98.99 秒。另跑 **6 项 Chromium 通过**，127.39 秒。第七步先修改题目使 Word 和 ZIP 失效，切出向导再返回，重新生成并回读 Word，核对新标题和原样本说明。手册状态测试采用模拟的 PDF 字节并实际生成 ZIP，未检验 PDF 排版。

## 第十轮　研究档案检索、预览与完整性

侧栏「项目 · 工作区」内的研究档案支持按文件名、日期、方法、标签或编号联合查找。原先只能查看前 20 条，现在按 20 条分页浏览最近 200 条。开启「仅查看归档报告和设置」后，点选档案只读参数和报告，保留当前研究，不会读取数据表。预览以纯文本呈现并对旧报告执行敏感信息检查。关闭该开关后，点选档案沿用载入数据的行为。页面会说明原方法、选列和脱敏情况，请重新核对变量后分析。

新档案继续使用原来的目录、CSV、JSON、Markdown 结构。保存时使用独立临时目录，内容完成后再发布，索引写入失败则撤回本次新建档案。同进程并发录入串行更新索引。完整索引可按编号直接定位文件，不必逐次递归扫描。无索引或损坏时仅从两层已知档案目录读参数重建最近记录。读取时核对文件摘要，保存类型、缺失位置、空串和文本形式的编号。行索引仍会丢弃，避免保存额外身份字段。分类列按普通文本处理，未使用的类别不会进入档案。旧格式继续支持，但无法补回缺失的类型记录或原始校验值。校验不证明来源真实，档案副本也不等同于完整项目快照。

涉及 `app.py`、`src/ui/{archive_panel,upload_state,session_reset,renderers}.py`、`src/utils/{archive_manager,atomic_files,recent_files,workspace_frame}.py`、`tests/{test_analysis_archive_restore,test_recent_datasets,test_browser_analysis_flow}.py`。新档案及备用 CSV 直接读写字节，项目 JSON 才需 Base64。用 90,000 行、7,816,568 字节合成 CSV 在同一解释器比较两条恢复路径，数据逐列完全一致。各三次的中位数分别为 0.567 秒和 0.432 秒，另测 tracemalloc 峰值分别为 35.423 和 18.029 MiB。对照的是同一类型恢复逻辑是否额外经过 Base64，不是相对旧版直接推断 CSV 类型的速度，也不代表应用进程总内存。

上轮 80 个文件加 `tests/test_analysis_archive_restore.py`、`tests/test_privacy_archive_usage.py`，隔离回归 **1,196 项通过**，用时 186.88 秒。Chromium 并行验收曾遇到重绘短暂重复按钮及本地启动检查未返回完整 HTTP 状态行，修复测试对就绪状态的等待后，复测 **6 项通过**，116.13 秒。确认预览下载报告与原档案报告字节相同、当前汇总 CSV 保持不变，然后导入新项目再切回。

## 第十一轮　含缺失值的标识列

用 object、string、Int64 和 category 四种合成标识列复现点击哈希脱敏报错。现只处理非缺失值，重复值维持一致，缺失值仍保留在原行。界面先准备并检查所有列，任一列失败均保留原表和结果。全部成功后更新变量信息，撤下旧结果、缓存、下载和含原标识的撤销记录，避免从原始长表或清洗历史还原标识。当前项目沿用自动保存设置。既有文件及最近副本不变，哈希值仍可能用于关联，不保证匿名。

涉及 `src/utils/guardrails.py`、`app.py`、`src/ui/{undergrad_wizard,upload_state,session_reset}.py`、`tests/{test_wizard_data_flow,test_analysis_archive_restore}.py`。8 个文件隔离回归 **142 项通过、26 项已有预期失败**，21.25 秒。预期失败来自 `tests/test_guardrails_pii_probes.py` 标记的既有敏感信息识别缺口，此处未改变检测规则或放宽导出门禁。

## 第十二轮　模板切换、重复扫描和归档占用

- 模板改用与普通上传相同的 CSV 读取，支持 UTF-16、分号分隔并拦截重复列名。一次渲染直接复用预览表。无效样例不会切换当前项目。首次存档与切走前的核心快照都携带列类型、缺失掩码和 SHA-256。按原快照能力保留日期、文本前导零、空串、分类及可空整数。模板解析仍使用 pandas 的默认 CSV 推断，不能恢复已在首次读取时被推断成数字的前导零。
- 列检查复用同一份非空数据与唯一值，数字文本只解析一次。对 45,000 行、20 列含缺失的混合合成表，三次中位耗时从 288 ms 到 135 ms，结果字典相同。脱敏时每列临时复用至多 256 个短答的替换结果，仍逐个单元格计数。分类变量现在也走作业包的文本脱敏逻辑。6 万行重复短答耗时从 310 ms 到 33 ms，3 万行全不同答复为 132 ms 和 136 ms。数据为同机局部函数测量，不能外推整页速度。
- 实际回归两次遇到 Windows 在档案目录刚写完时拒绝重命名。只针对系统错误码 5、32、33 最多重试四次，累计等待 370 ms。模拟两次短暂占用后成功、持续占用返回错误，验证旧索引、旧报告及临时文件清理。同步更新清洗页面的静态成对写测试，覆盖首帧、六个操作共享的提交函数和撤销，另有向导运行测试。

涉及 `src/data/inspector.py`、`src/ui/template_center_panel.py`、`src/utils/{guardrails,archive_manager}.py` 和 `tests/{test_template_center_workspace,test_guardrails_pii,test_inspector_profiles,test_analysis_archive_restore,test_cleaning_wizard_pairkeys_q1002_05}.py`。隔离副本使用脚本生成的模板数据、配置及证据占位文件，16 个文件 **261 项通过**，29.62 秒。未核验实际研究项目或模板内容。

## 第十三轮　以同一份运行记录生成档案与作业包

侧栏「项目 · 工作区」开启「仅查看归档报告和设置」后，可从筛选结果选两条档案，按选择顺序查看设置和下载对照 CSV。对照只读取两份 `params.json`，跳过原始数据和报告正文。旧档案没有保存的设置显示「未记录」，0 值单独保留。仅比较设置不代表输入或分析结果相同。

自由分析、快捷入口和作业包复用同一个运行参数清单，包括变量、置信水平、缺失处理和 t 检验样本数。检验的实际使用数与预处理保留数分别呈现。原始分析指令、专家作答和题目正文不进入运行参数。作业包报告、课程标签和新档案的文件名、标签也按现有模式替换可识别的联系方式，仍需在分享前人工复核，不作完全匿名的保证。向导和旧版记录的归档范围保持原状。

涉及 `app.py`、`src/analysis/runner.py`、`src/ui/{app_pages_text,archive_panel,quick_entries}.py`、`src/utils/archive_manager.py` 和 `tests/{test_analysis_archive_restore,test_browser_analysis_flow,test_result_exports}.py`。针对性回归 24 个文件 **413 项通过**，59.50 秒。合成数据逐项核对原始 12 行、预处理后 11 行、实际使用 10 行和报告脱敏。新增的 Chromium 单项通过，用时 51.43 秒。生成两份独立归档，上传第三张表，在侧栏对照前两份并回读 CSV，验证选择顺序、11 行与 12 行的差别，以及当前研究未替换。

扩大回归时，导出入口清单检查发现档案对照缺少最终 CSV 预检。在 `src/ui/renderers.py` 复用历史报告的预检，任何剩余的拦截项都会同时隐藏表格和下载。未修改导出门禁或白名单。加入阻断测试后，88 个文件 **1,271 项通过**，156.15 秒，另在 Chromium 复测档案对照及项目恢复两项通过，72.05 秒。与前述小范围回归有重叠，不能相加。

## 第十四轮　项目管理和自动保存

在「项目 · 工作区」展开「更名或另存副本」，可以同时改名、写备注，或保存后打开独立副本。若继续使用原名，副本名带「(副本)」。新建模板直接提交完整初始快照。更换项目、从模板新建和「开始新研究」统一等待来源项目的后台任务，切换前也等待目标项目的写入，不等其他无关项目。超过 5 秒时保留当前项目并提示稍后重试。退出应用仍等待全部任务。这一处控制进程内的队列，不能防止另一个标签页稍后主动保存同一项目。

临时读锁或权限错误不再隔离有效索引。索引丢失时从应用生成的 12 位编号文件找回研究，旧名称和备注无法从工作区单独还原。索引仅部分损坏时保留有效名称和备注，并备份损坏原件。跳过异常路径和链接。同一秒内连续访问的项目按实际最后使用顺序打开，相关测试改用固定时钟，去掉两次 1.1 秒等待。删除流程先更新索引，移除原件失败时尝试恢复索引并报告失败，仍不提供跨文件事务。

涉及 `app.py`、`src/ui/{project_panel,template_center_panel,session_reset}.py`、`src/utils/{project_manager,autosave,autosave_bg}.py` 和 `tests/{test_project_manager,test_autosave_sessions,test_e2e_ui}.py`。16 个文件隔离回归 **220 项通过**，61.58 秒。通过阻塞合成保存任务和模拟文件拒绝写入核对超时与失败路径。仅在临时项目中测试删除和索引恢复。

## 第十五轮　重新打开、切换练习数据与替换模板

上传、练习表和模板共用空表、空数据和重名列检查。应用带练习文件时继续读取原文件，未包含测试样例时由既有本地生成器提供模拟练习表，页面会标记并保存练习状态。新上传、清洗或更换数据时清理旧模板别名。数据健康、下一步和诊断包的表格大小以当前表为准，兼容仅有旧字段的项目。初次分析失败不再显示已完成。恢复项目时根据已读取的表格重建列统计、缺失信息及行列数，拒绝错误长度、非有限值和上下界颠倒的题项范围。不重新执行统计检验。

涉及 `app.py`、`src/ui/{data_upload,template_center_panel,upload_state,state_keys}.py`、`src/utils/{workspace,feedback_logger,next_step_engine,readiness_scorer}.py` 和 `tests/{test_e2e_ui,test_browser_analysis_flow,test_upload_state,test_next_step_engine_core,test_workspace_recovery}.py`。28 个文件 **431 项通过**，51.98 秒。浏览器中连续填写名称和备注后立即点击保存曾丢失点击，改为一次表单提交后复测 Chromium 通过，16.04 秒。新流程覆盖载入模拟表、更名、复制、上传替换表、切回原项目，核对原表标记。另复跑两项项目切换测试通过，13.02 秒。

侧栏改为一次提交表单之前的扩大回归为 92 个文件 **1,359 项通过**，124.36 秒。表单调整后的 Chromium 全套 **8 项通过**，137.82 秒，覆盖键盘操作、1366 / 360 像素主流程、大表选列、失败上传、向导、档案、复制项目和区间设置。与小范围回归重叠。

## 第十六轮　保留文本编号与缺失值标记

自由分析和向导都可在上传 CSV 或 TSV 后选「按文本保留编号等列」。选择编号、组别等列后确认重新加载。20 MiB 以上文件在选列时一起设置，仅对本次导入的列生效。保留前导零、超长整数、字面值 NA 和 NULL，空字段仍计作缺失。文本编号不再自动生成均值等数值统计，少量重复标签仍可作为分类变量。其他列保留自动识别。取消勾选后再次确认可恢复自动识别。用户确认前保留原表格和结果，重新加载成功后会清空原清洗记录和分析。请在清洗前核对编号。源文件已经丢掉的前导零或精度无法恢复。单独在表格软件里打开 CSV 可能再次触发自动转换。

项目快照在原有校验范围内保存文本列设置，恢复时据此重建变量信息。已移除列不再出现在表格的类型清单中。新数据的分析摘要区分显式文本列，未选择时沿用旧摘要算法。向导从上传页前进和后退改在重新渲染前完成，避免离页后再次处理上传控件。

涉及 `app.py`、`src/data/{inspector,loader,tabular}.py`、`src/analysis/fingerprint.py`、`src/ui/{data_upload,session_reset,undergrad_wizard}.py`、`src/utils/workspace_frame.py` 和 `tests/{test_import_integrity,test_workspace_recovery,test_wizard_data_flow,test_browser_analysis_flow}.py`。合成数据覆盖不同编码、分隔符、选列方式、同名替换和快照还原。第一次扩大回归发现 3 项向导切页失败，修复后向导 14 项通过。重新运行 92 个文件 **1,371 项通过**，126.63 秒。独立 Chromium **9 项通过**，168.74 秒，包含先分析再改变导入设置，回读快照的原始编号、缺失数和类型信息，再恢复自动识别并核对旧下载失效。

## 第十七轮　解释失去的样本并允许重新选列

分析前预览和实际运行共用相同的数值列缺失检查。结果、历史档案与报表现在能说明排除行中有多少只涉及一列、有多少涉及多列。计划明确声明变量时，还可区分仅涉及计划内、仅涉及计划外和两者都有的行。每列单列导致的排除数可相加，包含重叠缺失的逐列总数不可直接相加。新增记录使用分析输入表从 1 开始的列序号和汇总计数，不写入答卷、人员标识或额外列名。旧档案缺少这些记录时不推算。表格类导出提供汇总与明细，文稿附样本说明。

普通 CSV、工作簿也可展开「选择导入列」后确认使用的列，保留来源顺序，清空选择可恢复全部。没有更改导入设置时保留结果，重新选择后核对变量、数据、文本列和旧下载。浏览器点验发现重新选列会清空同文件已填的分析请求，现保留可继续使用的草稿。默认缺失处理仍检查当前整张输入表的数值列。

质量检查每列只抽取一次非缺失值，合并两次四分位数计算。18 个合成混合表按字段与改前对照，除小样本提醒的表述外保持一致。大样本 K-S 显示的统计量改标 D。涉及 `app.py`、`src/analysis/{data_quality,runner}.py`、`src/ui/{archive_panel,data_upload,renderers,undergrad_wizard}.py`、`src/output/{result_tables,html_report,wizard_draft}.py` 及 `tests/{test_listwise_audit,test_browser_analysis_flow,test_e2e_ui,test_wizard_data_flow}.py`。

## 第十八轮　图表与导出核对

页面、Word 的前三张图与 ZIP 共用绘图清单。按已运行的缺失处理和样本范围准备数据，配对图两侧使用相同观测，多元回归按模型中全部变量检查完整性。数据或处理记录不符时停止绘制依赖原表的图，不重新执行统计检验，也不把额外被试记录存入快照。合并重复的方差分析箱线图。缺失均值不再当成组号或 0，标准误缺失时不显示误差线，常数列保留散点。秩相关、多元回归和效标检验的局部散点不再额外展示一元线性拟合的显著性。

ZIP 根据实际 PNG 数量提示全部、部分成功或仅含说明。更换配色、图表选择或分析快照后旧包失效。修复重新渲染时下载文件名函数未加载的问题。压缩包内部文件名去除分隔符、换行和方向控制字符，失败时不写入本机异常路径。用模拟渲染器核对正常、异常和非 PNG 返回，未验证本机完整图片渲染效果。涉及 `app.py`、`src/analysis/runner.py`、`src/ui/{renderers,session_reset,undergrad_wizard,wizard_artifacts}.py`、`src/visualization/{charts,paper_export}.py` 与 `tests/{test_visualization_charts,test_wizard_figure_specs,test_listwise_audit}.py`。两个批次的针对性回归最近一次 **80 项通过**，13.06 秒。

## 第十九轮　脱敏后的预览与相关热力图

94 个文件的首轮扩大回归为 1,401 项通过、1 项失败。失败用例显示上传页脱敏后仍保留旧操作按钮。现改为点击回调先核对当前表、全部目标列的处理都成功再切换数据，随后生成新预览。页面不再输出脱敏异常中的原始内容。实际 Chromium 通过从旧文件切换到含姓名的合成文件、脱敏、导出项目快照、逐项读取 CSV 和列检查信息的流程，16.32 秒。验证同值对应相同代号、异值不混淆、缺失留空、预览和统计不含原名。原上传文件及此前的最近副本仍独立保留。

相关热力图直接读取结果中的方法、样本数和显著性标记，显示逐对 N 的范围，悬停可核对每一对的 N。页面矩阵、热力图及显著性导出均去掉对角线自身相关的星号，未更改原始矩阵或校正方法。Spearman 以 ρ 标识，Pearson 拟合线不再额外显示未校正 p 值。非数值变量不参与矩阵计算时，散点改用实际参与的前两列。涉及 `src/ui/{session_reset,upload_state,undergrad_wizard,renderers}.py`、`src/analysis/runner.py`、`src/output/{correlation_audit,result_tables}.py`、`src/visualization/charts.py` 以及 `tests/{test_wizard_data_flow,test_browser_analysis_flow,test_correlation_output_consistency}.py`。修复后 7 个文件的针对性回归 **91 项通过**，13.51 秒。

第十七至十九轮最终复测在新的临时源码副本中串行执行，94 个文件 **1,404 项通过**，88.13 秒。独立 Chromium **9 项通过**，162.05 秒，含 1366 与 360 像素宽度的键盘主流程、普通与大表选列、保留原始文本后还原、脱敏后重新导出、项目切换、档案对照和快照回读。

## 第二十轮　中介分析图表

单中介结果新增路径图和间接效应区间图，并列中介展示各中介及总间接效应的区间。两张图均来自已有系数表和 Bootstrap 记录，不额外拟合。区间与点估计分别绘制，保留接近零的端点和有效重采样次数。未能计算的区间会提示，缺少路径系数时不填零。兼容旧 B 列及新 β 列。页面与导出使用同一份图表清单。

涉及 `src/analysis/runner.py`、`src/output/mediation_summary.py`、`src/visualization/charts.py` 与 `tests/test_mediation_integrity.py`。首轮相关检查 **77 项通过**，22.25 秒。使用本地 Plotly 和 Chromium 的 360 与 744 像素合成图核对长标题、箭头、变量文字和区间，随后调整分行与参考线。

## 第二十一轮　描述统计可复现绘图和实际成图

单变量描述统计有至少三条有效观测时附 Q-Q 图，不附加新的正态性检验。原绘图函数每次重新生成随机正态样本作为横轴，已换成固定中点概率 `(i - 0.5) / n` 的正态分位数。全空字段显示说明，常数和单观测保留真实频数，无法估计的标准差留空。按实际有统计结果的列选择分布图。论文配色同时适用于路径箭头、置信带及零参考线，气泡大小数组不再触发布尔判断异常。

涉及 `src/analysis/runner.py`、`src/visualization/{charts,paper_export}.py`、`tests/{test_wizard_figure_specs,test_visualization_charts,test_paper_export}.py`。7 个文件 **91 项通过**，36.25 秒。项目虚拟环境实测安装了 Kaleido。追加使用临时数据导出 720 × 460 的灰度 ZIP，回读并查看单中介路径图、并列中介区间图与 Q-Q 图三个 PNG。说明文件列出的图数、文件名与实际一致。第十八轮的部分失败验证使用替身模拟，独立于这次实机检查。

## 第二十二轮　批量导出复用本地渲染器

论文 Word、图表 ZIP 和交付包按单次导出复用一个本地渲染进程，按顺序逐张处理。没有生成图片时不启动浏览器，导出结束或异常退出时清理。Kaleido 1 使用本机 Plotly 脚本，关闭在线公式组件，不修改进程级浏览器路径。单张图失败与浏览器未能启动分开处理。使用现有版本 1.3.0 验收，未安装旧版 0.2 做额外实测。

涉及 `src/visualization/{render_session,paper_export}.py`、`src/output/{docx_exporter,delivery_package}.py` 和 `src/ui/undergrad_wizard.py`。真实图片、说明降级、故障隔离及 Word 保留统计表在内的 7 个文件 **58 项通过**，48.18 秒。相同三张合成灰度图分别逐张启动与复用渲染器，单次计时 6.31 秒与 2.27 秒，启动次数 3 次与 1 次，三张 PNG 的 SHA-256 逐一相同。该观察仅对应本机当次负载。

## 第二十三轮　收藏图的来源和最终交付

两种分析入口都为收藏图保留当次快照编号、方法和有序变量。另一轮同名分析可以另存，旧收藏无来源时不猜测归属。恢复时修复重复的图表编号，防止同一控件误操作多条记录。生成单张 PNG 后，普通页面重绘仍可下载，变更分析、配色或尺寸后重新生成。会话仅保留最近一张生成的 PNG。

图表集按来源、标题、变量或备注查找，按需打开指定图的预览。批量删除需再次确认。编辑、收藏或更改选择时撤下失效下载，收藏变化后按项目设置自动保存。交付包遇到多次分析的图时默认选择本次分析，仍可显式加入全部收藏。交付 README 和批量图表说明记录来源及标题，不加入个人工作备注。文件名去除目录和无效字符，分别标明未包含、部分生成和完整导出。

涉及 `app.py`、`src/ui/{undergrad_wizard,renderers,wizard_artifacts,session_reset}.py`、`src/utils/{figure_collection,archive_names}.py`、`src/visualization/paper_export.py`、`src/output/delivery_package.py` 和 `tests/{test_figure_source_flow,test_figure_collection,test_delivery_package,test_paper_export,test_browser_analysis_flow}.py`。8 个文件 **97 项通过**，41.10 秒。真实 Chromium 上传同一份合成数据，两次选列后分别收藏同名柱状图，导出的项目快照保留 13.6 和 14.0 两个均值，两张图来源编号与对应 CSV 逐一相同，22.20 秒通过。

第二十至二十三轮合并复测包含渲染会话清理、启动失败、真实 PNG/SVG 和项目操作，102 个文件 **1,463 项通过**，123.46 秒。

## 第二十四轮　带校验清单的压缩快照

项目面板和主侧栏统一按需生成下载。默认仍为 JSON，勾选压缩时生成含 workspace.json 与 manifest.json 的 ZIP。可以单独排除收藏图表，原项目和自动保存仍保留收藏。切换格式和范围会撤下已过期的下载。快照仍含研究数据，压缩不加密，摘要可核对传输完整性，不能验证来源身份。

导入只在内存中读取固定的两个成员，检查数量、类型、清单、解压大小、字节长度、CRC 和 SHA-256，并拒绝重复 JSON 键。压缩快照中文件正文上限 200 MiB，清单上限 8 KiB。校验失败不切换项目、不创建空项目。5 万行合成编号和得分的测试快照为 733,433 字节，压缩后 128,062 字节，回读内容一致，实际压缩率依数据而变。

涉及 app.py、src/ui/{project_panel,session_reset}.py、src/utils/{workspace,workspace_transfer}.py 和 tests/{test_workspace_transfer,test_e2e_ui,test_project_panel_ui,test_browser_analysis_flow}.py。

## 第二十五轮　旧项目恢复及保存时的并发读写

实测 v2.5 已有设置时，旧迁移逻辑把设置当成整个项目。v2.8 有收藏时，迁移把列表当成项目拒绝加载。v3.0 和 v3.1 会跳过向导阶段恢复。现在各步骤保留完整项目，在副本上逐步迁移，校验失败时不标记为已升级。

Chromium 连续复现导入前误报另一实例占用。后台写入和页面读取交错时，原有按进程记录的锁在退出时仍保留锁文件。调整为先取得同进程的线程锁，再按原方式取得进程锁。测试固定先写后读的交错顺序，检查残余文件和再次保存。跨实例占用保护保持生效，未操作已有锁文件。

涉及 src/utils/{project_manager,workspace}.py、tests/{test_project_manager,test_workspace}.py。项目管理、锁、快照和升级检查合计 **135 项通过**，30.36 秒。实际 Chromium 复测从重新选列、两次收藏、排除收藏、下载 ZIP 至导入新项目和回读汇总，CSV 与导出前相同，31.49 秒通过。

## 第二十六轮　论文资料导入与项目恢复

方法与文献上传都经过明确确认。页面重绘不会重复写入，成功及失败均清理临时文件。验证整数人数、比例范围、有限数字、量表记录和文献字段，整批检查后再更新。Excel 空白单元格不覆盖已有设置，CSV 文献保留空白、作者顺序及 false 标记，引用键冲突时另行编号。论文与证据表共用 BibTeX 解析，支持常用单行、引号、数字年份和嵌套花括号，不展开宏。

项目快照现在保存已确认的研究问题、方法、讨论、用户文献、确认问题与回答、章节和引用顺序。恢复时只在方法、分析快照编号和数据设置核验全部匹配时关联已有汇总。没有通过核验就保留初稿，并提示重新核对分析。保留向导断点位置，文献页不再拿漏斗步数比较断点。后台保存为可编辑的论文和收藏元数据单独留存当时的值，不复制数据表和图像对象，也不留存已生成的下载。

涉及 app.py、src/ui/{paper_actions,paper_writing_ui,evidence_table_panel,session_reset}.py、src/paper_writer/{paper_engine,interactive_qa,import_data,literature_manager,workspace_io}.py、src/literature/bibtex_ris_io.py、src/utils/{workspace,autosave,autosave_bg}.py，以及 tests/{test_paper_project,test_paper_writing_ui_charac,test_autosave_bg}.py。

## 第二十七轮　初稿与报告口径、真实导出

修复确认问题接收论文对象时抛错。初稿按用户已保存的回答分节补入，手动填写人数与实际分析的样本记录分别呈现。没有数据、伦理信息、明确分析或结论时保留待核对项，避免把假设自动写成结论。结果段沿用 CSV 的统计汇总，显示快照编号、缺失处理、相关校正及区间口径。长表标注总行数和展示范围，未收录的方法提示核对原报告。

写作和预览页可下载同一份初稿。Markdown、Word、HTML 共用初稿内容。Word 标题不再重复，HTML 正确关闭各级标题并转义正文。下载采用 Streamlit 原生控件，复用已有的敏感信息预检。材料变更后保留原稿并提醒，过期下载撤下。正式交付仍沿用原有项目检查。涉及 src/paper_writer/{result_text,section_writers,manuscript_export}.py、app.py、src/ui/{paper_actions,paper_writing_ui}.py 和 tests/{test_section_writers_offline,test_paper_project,test_browser_analysis_flow}.py。

论文、问答、章节、项目、文献和 t 检验首次合并检查 **229 项通过**，11.59 秒。真实 Chromium 发现方法文件已写入 73 人，页面输入却仍为 0。现已让导入和项目切换重新实例化相关控件，并让待确认的上传面板保持展开。修复后在 1366 像素下从首访、录入与确认方法、生成问题、填写回答至预览和下载 Word / HTML 完成，回读两份文件均为 73 人且含保存的回答，再将预览调整到 360 像素核对宽度，19.75 秒通过。

第二十四至二十七轮与此前验收范围合并，在隔离工作区串行运行 **117 个文件、1,639 项通过**，190.34 秒。合并复测包括桌面应用测试、跨进程目录锁、真实渲染器与统计结果回读。真实 Chromium 另行运行。

最后单独串行运行 `tests/test_browser_analysis_flow.py`，真实 Chromium **10 项通过**，285.86 秒。覆盖 1366 和 360 像素的键盘上传、预览、分析与下载回读，另核对首访示例、方法导入至初稿导出、复制与重命名项目、只读归档对照、导入快照后返回原项目、置信区间变更、CSV 编号保留、大文件选列和替换失败后的原数据保留。每项使用单独的临时源码副本、合成数据和本机端口。

## 验收边界

未使用真实研究数据，未运行全仓测试或外部模型调用。保留默认整表整行删除的既有范围，沿用原有统计方法和校正阈值。上述测试核对程序输出及展示的一致性，不评价特定研究的学科结论。

自动编码和分隔符识别仍可能遇到歧义，请在预览中复核。旧版二进制 `.xls` 依赖额外读取组件，本次只用 `.xlsx` 验收。通过 openpyxl 和 python-docx 回读，未验证桌面 Office 或 WPS 排版。工作簿按可用汇总表分节，不支持的检验会提示缺少表格或仅提供描述统计。旧工作区缺少校验记录时，需重新分析才能导出含数据的作业包。

批量恢复仅在同一会话内生效，关闭会话或应用进程后无法续跑。摘要表占用超过 24 MiB 或无法生成配置指纹时，只展示当次结果。该阈值不包括另行生成的工作簿。浏览器验收覆盖 Chromium，未验证其他浏览器或使用真机读屏软件。
