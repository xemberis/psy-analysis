# Psy-Analysis v6 竞品深度调研与“重生”架构重构蓝图

> **更新日期**：2026-12-25  
> **定位**：单人本地优先、面向心理学本科生与研究生的一站式科研工作台  
> **设计哲学**：吸收国际顶尖心理统计与文献工具的成熟交互范式，敢于对臃肿历史代码做深模块重构（Deep Modules），换取接近 JASP / jamovi / `bruceR` + Elicit / Zotero 融合级别的顺滑体验。

---

## 一、成熟同类产品调研与可吸收精华

| 标杆产品 | 核心定位 | 经核验的最佳体验与设计范式 | `psy-analysis` 吸收落地策略 |
|---|---|---|---|
| **JASP (0.98–0.99)** | 心理统计图形工作台（频率学派 + 贝叶斯） | 1. **左配置、右结果实时双栏**，勾选项渐进披露（Progressive Disclosure），拒绝满屏纵向长表单。<br>2. **假设检验内嵌**：正态性/方差齐性/效应量/CI 就在分析配置面板里按需勾选。<br>3. **Plotly 交互图 + APA 即复制三线表**，附白话注解。<br>4. **JASP AI + R 语法透明**：自然语言与图形界面双向协同，同时公开底层 R 代码，接轨 OSF 开放科学。 | 重构数据分析页为**「双栏统计实验室」**：左侧分模式（点选建模 / 自然语言快查）+ 折叠选项组；右侧多 Tab（APA 三线表、Plotly 论文图、假设诊断、实时复现代码、白话解读）。 |
| **jamovi (`Syntax Mode` / `GAMLj` / `jAMM` / `SEMLj` / `MAJOR`)** | R 驱动的心理学桌面统计平台 | 1. **Syntax Mode**：界面每点一下，实时输出对应的 R 复现代码。<br>2. **Data View + Variable View + 计算变量**：可视化管理测量尺度、缺失标记与公式衍生列。<br>3. **四大心理学高阶模块范式**：`GAMLj`（一般/广义/混合线性模型含简单斜率）、`jAMM`（条件过程/中介调节）、`SEMLj`（可视化 CFA/SEM）、`MAJOR`（元分析含漏斗图与发表偏倚）。 | 1. 新增**统一数据与量表工作台**（Data View + Variable View + 量表计分器）。<br>2. 新增 **Syntax Mode 复现代码生成器**（每次分析实时生成 `bruceR`/`lavaan`/`lme4`/`metafor` 风格 R 与 Python 脚本）。<br>3. P2 高阶统计完整对标 `GAMLj` / `jAMM` / `SEMLj` / `MAJOR`。 |
| **`bruceR` / SPSSAU** | 中文心理学高效实证分析与自动制表 | 1. **`MEAN()` / `SUM()` 一键处理反向题与量表维度分**。<br>2. **单步直出 APA Word 三线表**（`file="xxx.docx"`），免手动调边框。<br>3. **原生 `PROCESS()`** 支持协变量、Model 4/6/7/8/14/15/58/59 与 Bootstrap CI。<br>4. 中文心理学常见规范（共同方法偏差、问卷星/Credamo 适配）。 | 1. 问卷清洗计分与数据分析彻底零拷贝打通，一键生成维度分并继承因子结构与题项值域。<br>2. 所有核心三线表支持单表一键导出 `.docx`。<br>3. 完整补齐带协变量的 PROCESS 家族与共同方法偏差（Harman + ULMC）。 |
| **Elicit + ResearchRabbit + Zotero** | 现代心理学文献综述三件套 | 1. **发现 → 管理 → 抽取 → 综合**分层流水线。<br>2. **Elicit 结构化抽取矩阵**：按心理学核心列（样本量 $N$、人群、构念/量表、研究设计、效应方向、局限性）批量表格化抽取。<br>3. **Zotero / BibTeX / RIS** 作为权威题录源，人工回原文核验防 AI 幻觉。 | 升级文献综述工作台：接入 OpenAlex / PubMed / PsyArXiv 免费开放源，支持 Zotero / EndNote / 知网（CNKI）题录导入，强化心理学结构化抽取矩阵，并支持 **APA 7th + GB/T 7714-2015** 双参考文献体例。 |

---

## 二、“新生”重构架构蓝图（六大深模块工作台）

### 重构原则
1. **消灭重复与巨石文件**：
   - 将 `app.py`（现 2,185 行）彻底瘦身为 **< 300 行纯路由与状态引导壳**；
   - **删除 `app.py:1565-2320` 重复的 755 行内联问卷页面**，全部收口到统一的 `src/ui/questionnaire_panel.py`；
   - 将 `src/ui/undergrad_wizard.py`（现 3,326 行）按职责拆分为独立模块，并把第 7 步与 `src/ui/paper_writing_ui.py` 合并为统一写作台；
   - 将零散 4 处导出收口至统一的「研究交付中心」，同时盘活悬空的论文就绪度面板（`project_status_panel.py`）。
2. **数据与状态单源（Zero-Copy Workspace）**：
   - 问卷清洗计分、实验 RT 清洗、常规数据导入全部写入同一份工作区数据状态（`df` + `meta` + `item_ranges` + `scale_dimensions` + `cleaning_log`），任何模块改完即刻对统计实验室和论文写作台可见。
3. **全局双层级体验（本科引导 × 硕博专业）**：
   - 顶栏常驻全局模式开关：`🎓 本科课程与毕设模式` vs `🔬 硕博科研与投稿模式`，自动调节引导密度、方法暴露层级、术语解释深度与审稿视角。
4. **向后兼容底线**：
   - 保留现有 `D:\code\.env.local` 快捷模型切换、工作区 JSON/ZIP 快照兼容、历史测试路由契约与隐私硬门禁，所有重构均由测试套件护航。

### 重构后的六大深模块布局

```mermaid
flowchart TB
    TopBar["顶栏：当前项目 · 全局模式(🎓本科 / 🔬硕博) · 论文就绪度雷达 · 快速保存"]
    TopBar --> M1["1. 研究首页与模板\n项目总览 / 本硕模板 / 5分钟体验"]
    TopBar --> M2["2. 文献与选题\n选题漏斗 / Elicit抽取矩阵 / Zotero&CNKI / 全学科文献雷达"]
    TopBar --> M3["3. 问卷与实验设计\n问卷设计与预审 / 实验范式 / 独立G*Power检验力 / OSF预注册"]
    TopBar --> M4["4. 统一数据与量表工作台\nData+Variable视图 / 问卷星&Credamo清洗计分 / RT清洗"]
    TopBar --> M5["5. JASP/jamovi 双栏统计实验室\n左: 点选建模+自然语言 | 右: APA表/图/假设/实时R&Python代码"]
    TopBar --> M6["6. 论文写作与交付中心\n统一写作台 / APA7&GB7714 / 答辩&Reviewer#2 / 一键打包"]
```

---

## 三、分批重构落地节奏

| 批次 | 里程碑 | 核心交付 |
|---|---|---|
| **Batch 1（本批 P0）** | 统计止血与蓝图定稿 | 27 轮存档点 `0a805ab` + 修复 HLM 双重崩溃 + CFA 真实 Bentler SRMR & RMSEA 90% CI + SEM 标准化系数/真实潜变量 $R^2$/Bootstrap CI + `result_card.py` DataFrame 崩溃修复 + 竞品调研与重构蓝图。 |
| **Batch 2（P1-A 架构新生）** | 统计实验室 + Syntax Mode + 数据工作台 | 新建 `src/output/code_exporter.py`（jamovi Syntax Mode R/Python 实时复现代码）；新建 `src/ui/analysis_studio.py`（JASP/jamovi 双栏统计实验室，支持点选建模 + 自然语言互转）；打通问卷清洗计分→主分析零拷贝桥接；删除 `app.py` 重复 755 行问卷 UI。 |
| **Batch 3（P1-B 入口收敛）** | 顶栏双模式 + 统一写作与交付 | 全局本科/硕博模式切换 + 盘活论文就绪度仪表盘；合并双论文写作入口（`#L2`）；收敛 4 处导出至统一交付中心（`P2`）；`app.py` 瘦身至 < 300 行。 |
| **Batch 4（P2-A 问卷发刊全家桶）** | 硕博高频统计引擎 | 共同方法偏差（Harman + ULMC）；PROCESS 全家桶（协变量 + Model 6 链式中介 + Model 7/8/14/15/58/59 有调节中介与 IMM + Johnson-Neyman 显著域）；多组 CFA 测量不变性；AVE/CR/HTMT/MANOVA/ICC/Friedman 自动 APA 表与卡。 |
| **Batch 5（P2-B 多层/元分析/实验）** | 全范式统计闭环 | HLM 进阶（CWC/CGM、随机斜率、跨层交互、LRT、Nakagawa $R^2$、$r_{wg}$）；元分析完整工作台（转换器、REML、漏斗图、Egger、Trim-and-Fill、亚组、PRISMA）；独立先验检验力 + RT 试次清洗 + SDT + RM/Mixed 球形校正与简单效应；纵向 CLPM/RI-CLPM/LGCM。 |
| **Batch 6（P3 文献与长治）** | 全学科文献 + 国标 + 审稿模拟 | 多学科文献雷达 + OpenAlex/PubMed/PsyArXiv + Zotero/EndNote/CNKI 导入 + APA7 & GB/T 7714-2015 双格式；OSF 预注册联动分析计划；Reviewer #2 审稿模拟与修回信；拆分 `undergrad_wizard.py` 与 `result_card.py` + `docs/GLOSSARY.md`。 |
