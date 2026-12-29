# 多研究工作台首轮验证记录

> 以下内容保留首轮基线。多组测量不变性、功效规划和 R 样例见[第二轮验收记录](RESEARCH_DESK_ROUND2.md)。首次分析和发布检查见[第三轮记录](RESEARCH_DESK_ROUND3.md)。

2026-12-27 · Windows 本机试用版本 · [操作指南](RESEARCH_DESK.md)

## 本轮通过的检查

在原工作区的隔离目录内使用合成样例。保留已有未提交修改，没有对个人项目执行迁移，没有对外发送研究材料。下列测试数按用例去重，不能推算为整个仓库的通过率。

| 检查 | 结果 | 证据入口 |
| --- | --- | --- |
| 新工作台和关联旧版用例 | 205 通过，0 失败，0 跳过，2 条依赖警告 | [端到端](../tests/test_desk_browser.py)、[接口](../tests/test_desk_integration.py)、[服务](../tests/test_desk_service.py)、[跨研究](../tests/test_desk_research_flow.py) 等 test_desk 文件 |
| 原问卷导入面板与清洗 | 59 通过，其中 9 项已含在上组，另 50 项不重复 | [旧版基线](../tests/test_desk_legacy_baseline.py)、[失效回归](../tests/test_desk_legacy_state.py)、test_questionnaire_import_panel、test_questionnaire_import_panel_render、test_questionnaire_import_cleaning |
| 浏览器 | 运行真实本机服务和计算进程，检查项目切换、草稿撤回、下载、刷新重开、定位引用和外部表格导入。未发现外部请求或未捕获页面异常 | Chromium，1366×768、1920×1080、390×844 |
| 桌面 | 实际加载隐藏的 WebView2 窗口，检查界面就绪、启动片段清除、未保存标志触发与解除、关窗、端口停止和项目锁释放 | 启动实测见下表 |
| 文档 | 浏览器下载，python-docx 回读，WPS 只读打开并渲染。最终示例为两页 A4、6 表、1 张相关区间图，检查了分栏、中文、图题和样本说明 | [论文导出测试](../tests/test_desk_paper.py) |
| 构建和依赖 | TypeScript 无错误，Vite 生产构建成功，pip check 通过，Ruff F 与 E9 通过 | desktop/package-lock.json、requirements-lock.txt |

### 数据和统计

- **同一样例对照**　原版 AppTest 的 6 行样例与新版浏览器快捷相关均为 3 个主动操作。新版依次点入口、选文件、确认运行。原版依次上传、输入需求、启动。两者 N = 6、r = 0.886。用单独下载的 Parquet 和 Python 脚本在相同依赖环境复算，p = 0.0188，95% CI [0.264, 0.987]。没有把不同框架的耗时直接比较。
- **独立参照**　5 行手算示例的相关系数是 0.8。手动、关键确认、自动三种模式均返回相同的表。经过筛选与反向计分后得到 −0.8。自动复用保留原始批次和两步处理结果，字段映射变化时暂停，未替换手稿。更多方法见[统计适配测试](../tests/test_desk_engine.py)。
- **问卷**　500 行、多工作表、前导零编号、反向题和特殊缺失编码的样例成功保留原始 500 行并生成 495 行处理版。两种模拟外部文件使用不同列名、时长单位和缺失编码，处理结果一致。
- **实验**　合成试次 450、600、2000 ms 依次对应练习、正式正确和超时。默认处理仅保留 600 ms。真实断网 Chromium 验证了六题七点量表、文字或图片刺激、指定组和自选组、中断续答、重复文件识别与回收解析。
- **隔离**　两个项目各两项研究、每研究两份数据、八次同名回归。更新一份表时仅对应结果过期。检验了交错保存、重复请求、迟到结果、取消、重启、中断恢复、过期导出拦截、损坏备份拒绝、单项研究恢复和旧版 JSON/ZIP 迁移。
- **复核后修正**　补齐了练习和超时排除，论文逐对样本范围、非默认置信水平图题、矩阵极小 p 值与逐对表保持一致。旧文献可迁移、编辑并导出。独立验证了 90% 区间和各配对有效样本 5–8 的例子。

### 耗时口径

| 场景 | 结果 |
| --- | --- |
| 新建 5 次本机服务和 WebView2 窗口，至前端可交互 | 3359、2453、2359、2344、2250 ms。中位数 2359 ms。最终构建额外复查 2797 ms |
| 最终构建 20 次已打开项目切换研究 | 中位数 66.1 ms，按最近秩计算 P95 为 79.5 ms，最大 150.7 ms |
| 较早一次整合检查 | 包含一次 867.3 ms 的较慢切换。本轮保留该观察，未认定已排除所有长尾延迟 |

桌面计时从测试进程内启动服务前至窗口内出现可用的入口及原生桥接就绪。未清系统缓存，未计入双击到 Python 开始执行的时间。切换计时从浏览器驱动发起点击至侧栏选中更新，包含驱动等待，不等于全部表格绘制完毕。仅覆盖当前设备和小样。

## 仍待验证

本轮按试用入口交付。未运行全仓发布门槛、干净 Windows 安装、大型数据压力测试或真实问卷平台账号回收。未使用真实研究资料，外部平台兼容以实际文件格式为准。Word 验证使用 WPS，未验证各版本 Microsoft Word。R 脚本、全部高级模型、所有估计器及跨软件数值等价性仍需逐项确认。旧版保留功效分析、多组测量不变性和尚未迁移的扩展能力。没有自动替换原启动器。

## 重跑定位

在隔离的开发环境和虚拟环境中安装项目和测试依赖。浏览器测试需 Playwright 和 Chromium，设置 PSY_CHROME 可选用现成的 Chrome Headless Shell。程序运行本身不需要测试依赖。

```powershell
npm --prefix desktop run build
$env:PSY_DESK_BROWSER = '1'
$cases = Get-ChildItem -LiteralPath tests -File -Filter 'test_desk_*.py'
.\.venv\Scripts\python.exe -B -m pytest -q $cases.FullName
.\.venv\Scripts\python.exe -B -m pip check
ruff check --select F,E9 src/desk tests/test_desk*.py
```

本轮本机证据放在忽略目录 `tmp/desk-20261227-01a2b5c1/`。以 `evidence.tsv`、`desk-final.xml`、`legacy.xml`、`ui/` 与 `collection-proof/` 为准。阶段排查期间的失败截图和中间日志只用于追溯。
