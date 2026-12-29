# 心理学科研工作台统一术语表（GLOSSARY）

本术语表对齐 `psy-analysis` v6 界面、代码标识符与学术报告（APA 7th / GB/T 7714-2015）中使用的核心概念，避免同一概念在不同页面出现命名漂移。

| 中文术语 | 英文 / 国际标准名 | 代码/方法标识符 | 适用场景与核心判据 |
|---|---|---|---|
| 共同方法偏差 | Common Method Bias (CMV) | `common_method_bias` | 同源问卷自陈数据必做；Harman 首因子 < 40%，ULMC \|ΔCFI\| < .010 且 \|ΔRMSEA\| < .015 |
| 多组测量不变性 | Multi-Group CFA Measurement Invariance | `measurement_invariance` | 跨群体均值/斜率比较前提；Configural → Metric → Scalar，Chen (2007) ΔCFI ≥ -.010 & ΔRMSEA ≤ +.015 |
| 项目区分度 / 决断值 | Critical Ratio (CR, Extreme 27% Group) | `item_discrimination_cr` | 量表编制与题项筛选；高低 27% 组 Welch t 检验，\|CR\| ≥ 3.0 且 p < .05 |
| 简单/并列中介 | Simple / Parallel Mediation (Model 4) | `mediation` | 偏差校正 Bootstrap 95% CI（支持控制变量） |
| 链式中介 | Serial Mediation (PROCESS Model 6) | `serial_mediation` | X → M1 → M2 → Y，含 3 条间接路径与两两差值对比 |
| 调节效应与显著域 | Moderation + Johnson-Neyman Region | `moderation` | 交互项检验 + 简单斜率 (-1SD/M/+1SD) + 精确 JN 显著域临界点 |
| 有调节的中介 | Moderated Mediation (PROCESS 7/8/14/15/58/59) | `moderated_mediation` | 有调节中介指数 IMM 与条件间接效应 95% Bootstrap CI |
| 多层线性模型 | Hierarchical Linear Model (HLM / MixedLM) | `hlm` | 嵌套数据；支持组均值中心化 `cwc`/总均值中心化 `cgm`、随机斜率、Nakagawa R²m/R²c、ML LRT 与 r_wg/ICC(1)/ICC(2) |
| 元分析 | Meta-Analysis (FE / DL / REML) | `meta_analysis` | 效应量换算、REML τ²、Egger 回归、Trim-and-Fill 剪补法、Rosenthal 失安全数、亚组/元回归、PRISMA 2020 |
| 反应时清洗管线 | Reaction Time (RT) Trial Cleaning | `clean_rt_trials` | 先核对反应时、被试编号、所选条件和正确性标记。用有效标记计算剔错前正确率，再剔错、按闭区间筛选时长，按被试×条件做一次样本 SD 或 1.4826 倍中位绝对偏差（MAD）截尾。少于三次或离散程度为零不截尾。工作台另可先排除练习、超时和中断记录。 |
| 信号检测论 | Signal Detection Theory (SDT) | `compute_sdt` | Hautus (1995) log-linear 校正下的 d'、反应偏向 c、β 与 A' |
| 交叉滞后面板模型 | Cross-Lagged Panel Model (CLPM / RI-CLPM) | `clpm` | 纵向双向预测；≥3 波推荐 Hamaker (2015) RI-CLPM 分离个体间与个体内效应 |
| 潜增长曲线模型 | Latent Growth Curve Model (LGCM) | `lgcm` | 纵向发展轨迹建模；截距因子 I（初始水平）与斜率因子 S（变化率） |
| 复现语法模式 | Syntax Mode (R / Python) | `code_exporter.py` | 一键导出 R (`bruceR`/`lavaan`/`lme4`/`metafor`) 与 Python 可独立复现脚本 |
| 审稿人 #2 预审 | Reviewer #2 Pre-Review Audit | `reviewer_sim.py` | 投稿前 8 项确定性方法学红旗检查 + Response to Reviewers 逐条回复模板 |
| 预注册分析锁定 | OSF / AsPredicted Analysis Lock | `build_prereg_analysis_lock` | SHA-256 锁定研究假设、目标 N、主检验与 α，自动核对执行偏离 |
