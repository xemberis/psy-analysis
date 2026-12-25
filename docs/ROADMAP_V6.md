# Psy-Analysis v6.x 一站式心理学本硕科研工具优化路线图

> **更新日期**：2026-12-25  
> **基线存档点**：`0a805ab`（收口 2026-12-12 27 轮完整性优化）  
> **配套架构蓝图**：详见 [BENCHMARK_AND_ARCHITECTURE_V6.md](BENCHMARK_AND_ARCHITECTURE_V6.md)（JASP / jamovi / `bruceR` / SPSSAU / Elicit / Zotero 竞品吸收与“六大深模块重生架构”）。  
> **核心定位**：面向心理学本科生与研究生的一站式本地优先科研工作台（选题 → 文献 → 设计 → 清洗 → 统计 → 写作 → 交付）。

---

## 一、已确认的产品边界与决策

1. **运行与使用形态（单人 Windows 深度科研优先）**：
   - 暂不做跨平台打包（macOS）与多用户服务端部署，集中投入研究方法深度、统计严谨性与交互效率。
   - 保持现有 Windows 本地运行模式与 `D:\code\.env.local` 四模型快捷切换兼容，后续仅在不破坏现有 `.env.local` 体验的前提下增加可选自定义覆盖。
2. **参考文献体例（双标准可选）**：
   - 同时支持 **APA 7th（英文 / 《心理学报》体例）** 与 **GB/T 7714-2015（国内高校本硕学位论文国标）**，由用户在写作/导出时自由切换。
3. **本硕全功能覆盖**：
   - 全面打通本科课程/毕设引导流与硕博高阶实证/实验/元分析/追踪研究方法体系。
4. **工程纪律**：
   - 每个阶段按可独立验证的垂直切片推进，统计数值改动均附独立金标准对照测试，交付前跑真实测试与门禁取证。

---

## 二、分阶段演进路线（P0 → P3）

### P0：统计真实性止血与核心缺陷修复（✅ 已完成 `83235b2`）

- **P0-1 HLM 多层线性模型修复**：修复 `src/analysis/hlm.py` 中 `MixedLM` 随机效应提取崩溃与 OLS 回退 `sm.stats.t` 二次崩溃，兼容中文/特殊字符列名，修复 `result_card.py` 中 `_build_hlm` 对 DataFrame 布尔判断崩溃并对齐真实字段。
- **P0-2 CFA 真实 SRMR 与 RMSEA 90% CI**：在 `src/analysis/cfa.py` 基于样本协方差矩阵 $S$ 与模型隐含协方差矩阵 $\hat{\Sigma}$ 精确自算 Bentler SRMR，基于非中心 $\chi^2$ 反求 RMSEA 90% CI；统一 `SRMR ≤ .08` 单源阈值（`thresholds.py`），消除假达标与 UI 第三内联源。
- **P0-3 SEM 学术级口径补齐**：在 `src/analysis/sem.py` 同步输出非标准化 $B$ 与标准化 $\beta$（载荷与路径）、基于标准化残差方差修正潜变量 $R^2$、补齐 `DoF`/`chi2/df`/真实 `SRMR`/`RMSEA 90% CI`、为间接效应补齐标准化效应与 Bootstrap 95% CI；修复 `result_card.py` `_build_sem` 对 DataFrame 布尔判断崩溃。
- **P0-4 挂起红线与测试基线清零**：收口 `s927-65` 挂起红线项，保持离线测试与发布门禁全绿。

### P1：真一站式数据流打通与交互收敛（✅ 已完成 `a260cf5` + `68e13ca`）

- **双模态数据分析入口**：在保留中文自然语言分析的基础上，新增「结构化可视化建模器」（点选方法 + 分配 DV/IV/中介/调节/协变量 + 可视化 CFA 因子映射 / SEM 路径编辑 / HLM 分层配置），产出统一 `AnalysisPlan`。
- **问卷清洗计分 → 统计分析一键贯通**：`questionnaire_import_panel.py` 接入统一 `loader.py`，内置问卷星 / Credamo / 腾讯问卷 / Qualtrics 适配、注意力检查题（Attention Check）与长串同值作答（Longstring/IRV）剔除漏斗，新增「一键将计分数据与维度结构送入数据分析」。
- **全局本科/硕博双模式切换**：将 `ResearchTier` 升级为全局研究模式（本科引导模式 vs 硕博专业工作台），统一去排他命名。
- **收敛重复入口与统一交付中心**：合并 `paper_writing_ui.py` 与向导第 7 步（`#L2`）；统一 4 处导出至交付中心（课程作业包 / 学位论文包 / 期刊投稿与 OSF 复现包，`P2`）；恢复并升级论文就绪度评分面板（`#N20`）；消除 `app.py` 与 `questionnaire_panel.py` 双份问卷 UI 漂移。

### P2：心理学研究生级方法学与可复现能力跃升（✅ 已完成 `d29365c` + `9f40ef6`）

- **共同方法偏差（CMV）专题**：Harman 单因素检验（附方法学局限说明）+ 控制未测单一方法潜因子法（ULMC）CFA 模型对比（$\Delta\chi^2, \Delta\text{CFI}, \Delta\text{TLI}, \Delta\text{RMSEA}$）及 APA 报告段。
- **PROCESS 级中介与调节全家桶**：全面支持控制变量（Covariates）；新增链式中介（Model 6，$X \to M_1 \to M_2 \to Y$ + 路径差值对比）、有调节的中介（Model 7/8/14/15/58/59 + Index of Moderated Mediation 与条件间接效应表/图）、调节效应 Johnson-Neyman 显著域数值与可视化图及分类调节变量。
- **测量学与高阶表格补齐**：多组 CFA 测量不变性检验（Configural → Metric → Scalar，$\Delta\text{CFI}/\Delta\text{RMSEA}$）；补齐 AVE/CR/Fornell-Larcker/HTMT、MANOVA、ICC、Friedman 自动 APA 三线表与结果卡；量表项目分析增强（高低分组 27% 临界比 CR 与随机劈半 EFA/CFA 交叉验证）。
- **完整 HLM 与纵向追踪**：HLM 扩展支持组均值中心化（CWC）/ 总均值中心化（CGM）、随机斜率、跨层交互、嵌套模型 LRT 比较、Nakagawa $R^2_m / R^2_c$、$r_{wg}$ / ICC(1) / ICC(2)；新增两波/三波交叉滞后模型（CLPM / RI-CLPM）与潜变量增长曲线（LGCM）模板。
- **元分析全流程工作台**：将 `meta_analysis.py` 接入注册表与 UI，补齐效应量转换器（$t/F/\chi^2/M,SD \to d/g/r/z$）、REML 估计器、漏斗图 + Egger 回归 + Trim-and-Fill 剪补法 + 失安全系数、亚组分析与 Meta 回归、PRISMA 2020 流程图。
- **实验心理学闭环强化**：将 `power_analysis.py` 独立暴露并扩展多元回归 $f^2$、混合设计交互项、中介 Monte Carlo 检验力与敏感性曲线；新增反应时（RT）试次级清洗管线（错误试次/绝对边界/被试内 $\pm 2.5/3\text{SD}$ 或 MAD）、信号检测论（$d', c, \beta$）、RM/Mixed ANOVA 的 Mauchly 球形检验 + GG/HF 校正 + 简单效应分析。
- **一键导出可复现代码**：为每次分析与交付包自动生成带注释的 R（`psych`/`lavaan`/`lme4`/`bruceR` 风格）或 Python 复现脚本。

### P3：全学科文献生态、审稿辅助与工程长治（✅ 已完成）

- **全学科文献与主流工具互通**：文献雷达支持临床/发展与教育/社会与人格/认知与神经/IO-HR/心理测量自由切换；接入 OpenAlex / PubMed / PsyArXiv 免费开放源；支持 Zotero / EndNote / 知网（CNKI）题录导入，并支持 **APA 7th + GB/T 7714-2015** 双格式参考文献导出。
- **OSF 预注册与审稿模拟**：预注册假设与排除标准联动默认分析计划（自动区分验证性与探索性分析）；新增研究生「审稿人（Reviewer #2）预审模式」与修回信（Response to Reviewers）模板。
- **代码架构瘦身与术语统一**：按控制器与步骤渐进拆分 `app.py`、`undergrad_wizard.py`、`result_card.py`；治理统计与落盘链路宽泛 `except`；维护 `docs/GLOSSARY.md` 统一产品与方法学术语。
