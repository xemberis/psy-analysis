# 心理学分析系统 × jsPsych 深度融合方案（V1.1 · 设计即契约一站式版）

- **方案版本**：V1.1（基于 V1.0 产品与技术架构审阅稿，结合 Round 7 桌面工作台代码实测修订）
- **修订日期**：2026-12-29
- **定位**：保留心理学科研工作台核心定位（统计分析与数据处理合计 ≥ 50% 投入），将实验编程建设为**可独立运行、按需加载、与分析与论文系统深度联动**的专业模块。

---

## 一、核心思想：设计即契约（Design-as-Contract）

不把 jsPsych 做成孤立的“实验编辑器”，而是让**实验设计本身成为贯穿研究全链路的唯一说明书**：
- **研究概览**：自动识别实验阶段（已保存待试跑 / 已导出待回收 / 新收数据待重算），给出准确下一步引导。
- **功效规划**：从实验设计直接带入检验类型与条件数，一键回写样本量依据。
- **零文件倒腾试跑 + 合成干跑**：在工作台同源独立覆盖层直接试跑（快速试跑 / 完整试跑）并由后端真值核验；提供明确标识的**合成试跑演示数据**（与真实被试数据物理隔离），正式收数前即可走通“清洗 → 统计 → 出图 → 论文草稿”全管线。
- **多指标一次汇总**：同一份原始试次表保留为第 1 版，一次汇总同时产出各条件平均/中位 RT（仅正确有效试次）、正确率/遗漏率（全部有效正式试次）、效应差值（如 Stroop 干扰效应）及质控伴随列（切屏次数、有效试次数）。
- **分批增量复算**：复用工作台既有版本合并与 `recipes` 机制，新批次回收后一键沿用已确认清洗规则更新宽表与统计分析。
- **推荐分析套餐与活体方法段草稿**：数据版本携带设计契约，统计页一键预填配对样本 t 检验等候选方案（仍须研究者确认运行）；论文页自动起草含实验参数与实际清洗排除计数的中文/APA 方法段骨架（未知伦理/招募信息留 `[待研究者补充]`，绝不编造）。

---

## 二、既有系统基线与硬性架构约束

| 维度 | Round 7 实测基线 | V1.1 强制约束 |
|---|---|---|
| 一级导航与统计法 | 6 个一级入口、56 个统计分析方法 | 保持 6 个一级入口不变；统计能力完全复用，严禁重复建设 |
| 前端首包体积 | `index-*.js` 140 KB + `.css` 16 KB = **156 KB gzip** | 首包压缩增幅 **≤ 5%**（≤ 163.8 KB gzip）；jsPsych 8 严格隔离在 `React.lazy` 懒加载 chunk 中 |
| 启动耗时基线 | `scripts.desk_first_result` 实测：`window_s=3.063s`、`first_result_s=0.391s`、`total_s=4.032s` | 同环境下中位启动耗时增幅 **≤ 5%** |
| 发布完整性 | `desktop/dist/release.json` SHA-256 整包校验 | 前端修改后必跑 `npm.cmd --prefix desktop run build` 并通过 `test_desk_release.py` |
| 安全与隐私 | `LocalGuard` 强制 `X-Frame-Options: DENY`、`frame-ancestors 'none'`、`script-src 'self'` | 不放宽安全头；工作台内试跑走同源 SPA 懒加载组件（非 iframe、非内联脚本）；离线导出走单文件 IIFE 内联 HTML（CSP `connect-src 'none'`，零外部 CDN，不泄露 `protocol_id` / 方案 / 文献） |
| 服务端真值原则 | 旧版 `psy-local-v1` 由后端重建条件与正误 | 升级 `psy-local-v2`（与 `v1` 并行兼容）；使用前后端逐位一致的确定性 PRNG（`mulberry32`）重建试次序列，后端独立重算条件与结果类型（`correct`/`incorrect`/`timeout`），不轻信客户端上传的 `correct` |
| 历史兼容 | 既有 F/J 离线实验与量表问卷完整可用 | 保留旧引擎零回归；88+ 既有采集/随机/发布/试次测试全绿 |
| 文档存储上限 | `project.sqlite` 单项目文档上限 24 MB | 实验设计仅紧凑存储参数与规则（单版 < 5 KB），不内嵌全量展开试次 HTML |
| 统计形态边界 | `paired_ttest` / `repeated_anova` 强要求宽表；`sdt` 为总体汇总 | 多指标汇总直接产出被试级宽表；二期在汇总阶段补充逐被试 `d'` / `c` 指标 |

---

## 三、目录与模块隔离设计

- **后端独立子包**：`src/desk/experiment/`（`schema.py` / `stroop.py` / `receipts.py` / `exporter.py` / `methods_draft.py` / `routes.py` / `assets/`），避免继续膨胀 `src/desk/offline.py`。
- **前端独立模块**：`desktop/src/experiment/`（`runtime/prng.ts` / `runtime/stroopRunner.ts` / `runtime/offlineEntry.ts` / `ExperimentStudio.tsx` / `PilotRunner.tsx` / `TrialMetricsPanel.tsx` / `ExperimentAnalysisCard.tsx` / `experiment.css`）。
- **单源码双通道构建**：`desktop/scripts/build-offline-runtime.mjs` 使用 `esbuild` 将 `offlineEntry.ts` 编译为 `src/desk/experiment/assets/jspsych-runner.iife.js` 与 `jspsych-runner.css`，确保工作台内试跑与离线单文件导出运行完全一致的 jsPsych 8（锁定 `jspsych@8.5.0`、`@jspsych/plugin-html-keyboard-response@2.2.0`、`@jspsych/plugin-html-button-response@2.1.0`）逻辑。

---

## 四、三阶段精简路线图

### 第一阶段（当前实施）：Stroop 全链路体验闭环
1. 建立声明式范式包底座与 `psy-local-v2` 服务端真值校验（含切屏/失焦计数、粗粒度帧率估算、可选匿名研究编号）。
2. 完整实现经典色词 Stroop：高对比度默认暗色画布 + WCAG 对比度检查、2–6 色自定义按键映射、区组条件平衡与防相邻试次同词/同色重复约束、1:1 过采样说明。
3. 打通「问卷与实验」卡片与懒加载全屏工作室、一键本机试跑、一键合成干跑、数据区 `trial_metrics` 多指标一次汇总（同步修复 `publication_lineage.py` 溯源白名单）、统计页推荐分析套餐预填、论文页活体方法段草稿。
4. 验收：全链路 API 与 UI 走通、前后端 PRNG 逐位一致、断网离线 HTML 实测通过、首包 gzip 增幅 ≤ 5%、既有工作台测试零回归。

### 第二阶段：高频科研提效包
- 问卷 + 实验「一包连测」（同一离线 HTML 串联，共用匿名 `participant_id`）与数据工作区「按匿名编号合并多表」。
- 范式内刺激材料 Excel/CSV 一键导入（支持文字/图片与自定义因素列，覆盖情绪 Stroop 等研究生自编变体）。
- 扩充 Go/No-Go、Flanker、N-back、再认实验范式包，并在试次汇总中补齐逐被试信号检测指标（d'、c、击中率、虚报率）。
- 统一外部 jsPsych 7/8 CSV/JSON 导入规范；评估补齐刷新后逐试次断点续答。

### 第三阶段：轻量积木编排与专业开放导出
- 轻积木式阶段编排（指导语 / 问卷 / 练习 / 多区组与休息 / 结束页），不建设重型自由连线拖拽画布。
- 支持导出完整 jsPsych 8 本地工程包供外部或 AI 深度定制后导回分析。
- 视需求补齐多因素全被试内方差分析。

---

## 五、不越界原则（冻结项）
- 不建设完整 E-Prime / PsychoPy 替代品、内置代码 IDE、独立统计/数据系统、在线招募与结算市场、脑电/眼动硬件直连、VR/AR、多人实时联网与强制云端账号体系。
- 所有排除阈值、统计运行与论文修改均须研究者显式确认，原始试次数据永久保留为不可变版本。

---

## 六、三阶段实施与验收交付记录（2026-12-29）

| 阶段 | 本地提交 | 核心交付内容 | 实测验收结果 |
|---|---|---|---|
| 基线存档 | `2dbed9e` | Round 7 工作台基线 + V1.1 方案文档 | 首包 `155,962 B gzip`；启动 `window_s=3.063s` |
| 第一阶段 | `01455e9` | jsPsych 8.5.0 独立子包与懒加载工作室、Stroop 闭环、本机试跑与合成干跑、`psy-local-v2` 服务端真值核验、`trial_metrics` 多指标汇总、推荐分析套餐、论文活体方法段草稿 | 主包 `159,216 B`（`+2.09%`），`initJsPsych` 零入主包；149 passed；离线 Chromium 实测通过 |
| 第二阶段 | `54b1530` | Flanker / Go-NoGo / N-back / 再认 4 大范式、逐被试 Hautus SDT（`d'`/`c`）、Excel/CSV 刺激词表导入、问卷+实验一包连测、多表按匿名编号合并、外部 jsPsych 7/8 标准导入、离线 `localStorage` 刷新断点续答 | 主包 `159,806 B`（`+2.46%`）；84 passed；离线 Chromium Go/No-Go 刷新续答实测通过 |
| 第三阶段 | 本次提交 | 轻量积木式阶段编排（`custom_blocks`）、零 CDN 本地可编辑 jsPsych 8 工程 ZIP 导出、双因素重复测量方差分析（`two_way_rm_anova`，含精确 GG 校正与交互简单效应） | 最终主包 `159,916 B`（**+2.54%**，远低于 5% 红线）；全部 15 组工作台与实验回归测试 **248 passed, 1 skipped, 0 failed**；解压 ZIP 离线 Chromium 实测与桌面启动实测通过 |

