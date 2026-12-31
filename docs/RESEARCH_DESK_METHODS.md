# 新版统计方法与旧项目对照

在「统计分析」搜索名称、缩写、方法编号或旧版别名。分组列另选，数字顺序表示输入角色。先核对样本单位、缺失规则和组序，再解释统计量。「显示记录精度」可查看保存值。

**当前目录共 57 个统计入口。** 旧目录的 90 个登记名称合并别名后为 58 项。简单和多元线性回归共用一个入口，两个二项 Logistic 名称也共用一个入口。题项评阅移至「问卷与实验」。其余对应 55 个统计入口，再加上汇总信号检测和双因素重复测量方差分析。样本量与检验力规划另列于研究设计。

**独立复算范围**　27 个入口有独立 R 基础样例，另 30 个入口未在此表登记此类样例。「已运行」表示用合成数据实际执行过 R 脚本，至少核对过一个核心数值。具体设置见[基础样例](../tests/test_desk_r_interop.py)和各行测试链接。其他方法可优先使用同版 Python 重放，部分还提供需要额外依赖的 R 参考脚本。请逐项核对所用统计量、区间、缺失策略和估计器。Python 的数据文件为同一版本的 `data.parquet`，脚本不含答卷。

**如何核对目录**　[工作台目录测试](../tests/test_desk_custom_stage_workflow.py)逐行核对当前选择器的名称、方法编号、顺序和旧名映射，同时检查复算标记、指南入口和本地链接。末行题项评阅仅说明旧功能的去向。

**迁移后的历史结果**　旧版 JSON 和 ZIP 导入独立副本，旧记录保留为历史摘要。可载入可识别的设置，核对变量角色、分组、参照类别、量尺与参数后重算。旧版未保存的原始值或未支持的扩展设置无法自动恢复。保留旧文件和原入口便于复核。

| 工作台 | 旧版登记名称 | 选列和使用条件 | R 样例 |
| --- | --- | --- | --- |
| 描述统计 `descriptive` | `descriptive`、`descriptive_statistics` | 选择要描述的数值变量。 | 已运行 |
| Pearson 相关 `pearson` | `pearson_corr`、`pearson_correlation` | 选择两个或更多连续变量。保留逐对样本、原始及 Holm 校正 p、Fisher z 区间。 | [已运行](../tests/test_desk_matrix_reference.py) |
| Spearman 等级相关 `spearman` | `spearman_corr`、`spearman_correlation` | 选择两个或更多数值或有序变量。逐对取平均秩，p 和区间为近似值。 | [已运行](../tests/test_desk_matrix_reference.py) |
| 偏相关 `partial_corr` | `partial_corr`、`partial_correlation` | 选择两个目标变量，另填控制变量。仅检验目标对，共用同一批有效记录。 | [已运行](../tests/test_desk_partial_reference.py) |
| 线性回归 `regression` | `linear_regression`、`multiple_regression` | 首个变量为因变量，其余为预测变量。 | 已运行 |
| 二项 Logistic 回归 `logistic` | `logistic_regression`、`binary_logistic` | 首个变量为二分类结局，其余为数值预测变量。 | — |
| 独立样本 t 检验 `ttest` | `independent_ttest`、`independent_t_test` | 一个因变量和一个含两个水平的分组变量。按有效记录首次出现的组序相减，依据 Levene 检验选择合并方差或 Welch 校正。 | [已运行](../tests/test_desk_t_reference.py) |
| 配对样本 t 检验 `paired_ttest` | `paired_ttest`、`paired_t_test` | 依次选择两次测量，每行须为同一参与者。第一列减第二列，效应量为 dz。 | [已运行](../tests/test_desk_t_reference.py) |
| 单样本 t 检验 `one_sample_ttest` | `one_sample_ttest` | 选择测量变量并填写检验值。区间针对样本均值减检验值。 | [已运行](../tests/test_desk_t_reference.py) |
| 单因素方差分析 `anova` | `one_way_anova` | 选择一个因变量和一个分组变量。三组及以上且总体显著时用 Tukey 事后比较。 | [已运行](../tests/test_desk_oneway_reference.py) |
| Welch 方差分析 `welch_anova` | `welch_anova` | 选择因变量和分组变量，允许组间方差不等。三组及以上且总体显著时用 Games–Howell。 | [已运行](../tests/test_desk_oneway_reference.py) |
| 双因素方差分析 `two_way_anova` | `two_way_anova`、`factorial_anova` | 组名含前导零或字面值 NA 时，导入时将两因素列设为文本。按顺序选择因素 A、B。完整两因素设计，Type III 等权主效应及交互，三个偏 η² 区间。交互显著时固定 B 做 Welch 比较，按层做 Holm 校正。 | [已运行](../tests/test_desk_factorial_reference.py) |
| 重复测量方差分析 `repeated_anova` | `repeated_measures_anova`、`repeated_anova`、`rm_anova` | 宽表每行一名参与者，按顺序选择 2–12 列。以重复测量报告中的自由度和 p 为准。整行重抽默认 5000 次，填 0 可关闭。采用均值插补时，可按列指定有效范围，迁移保留所选测量的范围。 | [已运行](../tests/test_desk_within_reference.py) |
| Mann–Whitney U `mann_whitney` | `mann_whitney`、`mann_whitney_u` | 选择测量列与两组标签。U 属于分组表第一组。较小组少于 10 人时，无并列用精确法，有并列且分配数不超过 10,000 用精确置换。其余用同秩及连续性校正的渐近检验。 | [已运行](../tests/test_desk_group_rank_reference.py) |
| Wilcoxon 配对检验 `wilcoxon` | `wilcoxon`、`wilcoxon_signed_rank` | 每人一行，按第一列减第二列。排除零差，W 取正负秩和的较小值，效应量保留方向。非零差不足 10 对时做双侧精确符号翻转。完整配对保留录入小数，插补采用双精度。 | [已运行](../tests/test_desk_paired_rank_reference.py) |
| Kruskal–Wallis 检验 `kruskal_wallis` | `kruskal_wallis` | 至少两组。三组及以上且总体 p < .05 才计算 Dunn 比较。默认 Holm，也可选 Bonferroni、FDR-BH 或不校正。R 脚本依赖导出时的原始行序。 | [已运行](../tests/test_desk_group_rank_reference.py) |
| Friedman 重复测量检验 `friedman` | `friedman` | 宽表每人一行，选 3 至 12 个测量列。按人排秩，报告并列校正的卡方、自由度和 Kendall 协调系数。卡方近似在小样本中可能不准确。 | [已运行](../tests/test_desk_paired_rank_reference.py) |
| 卡方独立性检验 `chi_square` | `chi_square`、`chi_square_test`、`chi_square_independence` | 按行、列顺序选择两列分类变量，输入逐条记录。2×2 检验用 Yates 校正，Cramér V 由未校正的 Pearson 统计量计算。 | [已运行](../tests/test_desk_categorical_reference.py) |
| Cronbach α 信度 `reliability` | `cronbach_alpha` | 先完成反向计分。按原始得分计算 α 和 Feldt 区间。所有题总相关（该题与其余题总分的相关）和删除后 α 沿用同一批完整作答。总分恒定时不可估计。 | [已运行](../tests/test_desk_alpha_reference.py) |
| 分半信度 `split_half` | `split_half` | 按题项顺序选择至少四题，先完成反向计分。至少四份完整作答。按奇偶位置分半，对总分相关及其 Fisher z 近似区间作 Spearman-Brown 校正。奇数题时两半不等长，校正仅供参考。完全反向或有一半总分恒定时不可估计。 | [已运行](../tests/test_desk_split_reference.py) |
| McDonald ω 信度 `omega` | `mcdonalds_omega`、`mcdonald_omega`、`omega` | 选择已完成反向计分的题项。 | — |
| 探索性因素分析 `efa` | `efa`、`exploratory_factor_analysis` | 选择题项，内核要求有效样本至少为 100 且不少于题项数的五倍，使用平行分析确定因素数。 | — |
| 验证性因素分析 `cfa` | `cfa`、`confirmatory_factor_analysis` | 选择题项，明确填写因子与题项映射。 | — |
| 结构方程模型 `sem` | `sem`、`structural_equation_model` | 选择题项，填写因子映射和结构路径。 | — |
| 中介效应 `mediation` | `mediation` | 依次选择 X、中介变量、Y。中间多列为并列中介。 | — |
| 调节效应 `moderation` | `moderation` | 依次选择 X、调节变量、Y。 | — |
| 协方差分析 `ancova` | `ancova` | 选择因变量和分组变量，填写协变量。 | — |
| 多层线性模型 `hlm` | `hlm`、`hierarchical_linear_model`、`mixed_effects` | 首列为因变量，其余为数值预测变量。分组列为班级、学校等群组编号。 | — |
| 元分析 `meta` | `meta_analysis`、`meta` | 首列为各研究效应量，第二列为同尺度的正标准误。每行是一项研究。相关元分析宜先转换为 Fisher z。选择 r 时不会自动变换。 | — |
| 交叉滞后面板模型 `clpm` | `clpm`、`ri_clpm`、`cross_lagged` | 选择所有波次列，填写 X 和 Y 各自的时间顺序。至少两波、30 个完整个案。 | — |
| 线性潜增长模型 `lgcm` | `lgcm`、`latent_growth` | 按时间顺序选择至少三次测量，可填写严格递增的测量时间。至少30个完整个案。 | — |
| 汇总信号检测 `sdt` | 新增 | 依次选择击中、漏报、虚报、正确拒绝。必须是完整非负整数，合计不超过 10¹²，信号和噪声均要有试次。先汇总再对四格各加 0.5，报告校正后击中率、虚报率、d′、c、β 和 A′，不检验参与者间差异。 | [已运行](../tests/test_desk_signal_reference.py) |
| 多组测量不变性 `measurement_invariance` | `measurement_invariance`、`mgcfa`、`invariance` | 选择题项和分组列，填写完整因子映射。计算形态、弱、强不变性，逐阶段保存真实优化器收敛记录。 | — |
| 链式中介（Model 6） `serial_mediation` | `serial_mediation`、`process_model6` | 严格按 X、M1、M2、Y 选择四列数值变量。协变量另填，区间基于同一批完整记录重抽样。 | — |
| 有调节的中介 `moderated_mediation` | `moderated_mediation` | 依次选择 X、中介 M、调节 W、Y。当前入口要求 W 已完成数值编码。模型编号须符合研究假设。 | — |
| 分层回归 `hierarchical_regression` | `hierarchical_regression` | 首列为因变量，其余为预测变量。填写依次新增的变量块，每个预测变量只进入一次。各模型使用同一批完整个案。 | — |
| 有序 Logistic 回归 `ordinal_logistic` | `ordinal_logistic` | 首列为有序结局，后续列为数值预测变量。必须明确从低到高的类别顺序，至少三个类别。 | — |
| 多项 Logistic 回归 `multinomial_logistic` | `multinomial_logistic` | 首列为无序多分类结局，后续列为数值预测变量。至少三个类别，参考类别与各对比方向会保留在结果中。 | — |
| 卡方拟合优度 `chi_square_gof` | `chi_square_gof` | 选择一列逐人类别。默认比较已观测类别的均匀分布。自定义类别顺序可包含零频类别。期望比例按此顺序传入。 | [已运行](../tests/test_desk_categorical_reference.py) |
| Fisher 精确检验 `fisher_exact` | `fisher_exact` | 依次选择行、列两个二分类变量，输入逐人记录。单侧方向取决于行列顺序。工作台显示样本 OR，R 脚本另列条件估计。 | [已运行](../tests/test_desk_categorical_reference.py) |
| 点二列相关 `point_biserial` | `point_biserial` | 选择一个连续变量和一个二分类分组列。结果显示二分类的 0/1 编码。 | — |
| 正态性检验 `normality_test` | `normality_test` | 选择数值列，按所选列完整观测检验。自动模式在 N≤5000 用 Shapiro，更多用 D’Agostino K²。 | 已运行 |
| Levene 方差齐性检验 `levene_test` | `levene_test` | 选择一个数值变量及分组列。默认以组内中位数为中心（Brown–Forsythe）。 | 已运行 |
| 多元方差分析 MANOVA `manova` | `manova` | 选择至少两个连续因变量和一个分类分组列。共同完整观测，默认优先查看 Pillai’s trace。 | — |
| 混合设计方差分析 `mixed_anova` | `mixed_anova` | 长表每被试每条件一行，选择一个因变量、组内因素、组间因素和被试编号。宽表每人一行，按时点顺序选择至少两个测量列，另选一个组间因素。自动布局根据测量列数判定。仅保留完整被试，按组内残差检查球形性，需要时对组内和交互效应同时做 GG 校正。 | [已运行](../tests/test_desk_mixed_accuracy.py) · [长宽表迁移](../tests/test_desk_mixed_migration.py) |
| 双因素重复测量方差分析 `two_way_rm_anova` | — | A、B 均为被试内因素，每行一名被试。两因素各至少 2 个水平，按 A1B1、A1B2…A2B1、A2B2…依次选择全部 4–36 个测量列，填写对应水平名称，无需分组列。按完整观测分析，至少 3 名完整被试。分别核对两个主效应和交互效应的校正结果。 | [已运行](../tests/test_desk_experiment_statistics.py) |
| 聚合效度 AVE 与组合信度 CR `ave_cr` | `ave_cr`、`ave` | 原始题项模式选择被试×题项数据并填写因子映射。载荷模式依次选择因子名、题项名、标准化载荷三列。下文说明输入限制与计数单位。 | [载荷表回归](../tests/test_desk_loading_table.py) |
| 两评分者 Cohen κ `cohens_kappa` | `cohens_kappa` | 每行一个评分对象，依次选择两名评分者的分类评分。加权评分须明确类别等级顺序。 | — |
| 共同方法偏差检查 `common_method_bias` | `common_method_bias`、`cmv`、`harman` | 选择原始题项得分，每行一名被试。Harman 检查仅作线索，不能证明不存在共同方法偏差。 | — |
| 题项模型组合信度 CR `composite_reliability` | `composite_reliability` | 输入被试×题项得分并填写因子映射。每因子单独拟合单因子 ML 模型，不是已给定载荷表。 | — |
| 效标关联效度 `criterion_validity` | `criterion_validity` | 依次选择量表题项，最后一列选外部效标。对完整作答题项求总分，再与效标作 Pearson 相关。 | — |
| 内容效度指数 CVI `cvi` | `cvi` | 每行一道待评题目，每列一位专家，评分只能为 1、2、3、4。这里的 N 是题目数。 | — |
| 区分效度 `discriminant_validity` | `discriminant_validity`、`discriminant_fl`、`discriminant_htmt` | HTMT 输入被试×题项得分及因子映射。Fornell–Larcker 直接输入已估计的因子 AVE 与潜变量相关矩阵。 | — |
| 多评分者 Fleiss κ `fleiss_kappa` | `fleiss_kappa` | 每行一个对象，每列一名评分者，至少三名评分者的分类评分。不接受已经汇总的类别频数表。 | — |
| 组内相关系数 ICC `icc` | `icc` | 每行一个对象，每列一名评分者，输入连续评分宽表。明确模型、绝对或相对一致性及单次或均分。 | — |
| 已知组别效度 `known_groups_validity` | `known_groups_validity` | 选择量表题项与一个事先确定的分组变量。完整题项总分比较，两组为 Welch t，三组及以上为传统单因素 ANOVA。 | — |
| 重测信度 `test_retest` | `test_retest` | 依次选择同一被试的两次总分，至少 10 对完整测量。无效观测可整行剔除或直接停止。报告 Pearson 相关和 Fisher z 区间。高相关不表示两次分数绝对一致。 | [已运行](../tests/test_desk_retest_reference.py) |
| 设计中的题项评阅 | `ai_item_review` | 本地规则检查，提供四类评阅指令和逐题结果导入。工作台不自动联网或将模拟评分当作专家评定。 | — |

Pearson 与 Spearman 的「完整观测」使用所有所选变量均有效的行，「逐对完整观测」分别核对每对变量。明确选入的逻辑列以 `True = 1`、`False = 0` 计算相关。均值插补只填补数值列，逻辑列缺失继续按每对有效记录处理。结果页的 R 复算下载保留这一区别。

卡方独立性只用两个分类值均完整的记录。卡方拟合优度可明确指定有名称但没有实际观测的类别，空白值仍视为缺失。Fisher 和拟合优度的自定义顺序使用类别在原表中的取值类型。例如布尔值用 `true`、`false`，以文本导入的编号 `01` 用 `"01"`。

配对 t 检验按同行使用两次测量。均值插补只作用于分析前转为数值类型的列。可空布尔列的缺失值仍排除对应配对。普通 CSV 中存为对象、随后转成数值 0/1 的逻辑值，按数值列插补，与直接录入数字 0/1 的处理相同。复算下载保留分析时的两种口径。

### 用已有标准化载荷计算 AVE 与 CR

每行一个题项，每题只归属一个因子，每个因子至少两题。因子名和题项编号按文本导入，以保留前导零。检查题项唯一性时忽略首尾空白。若因子名只有首尾空白不同，先核对原表并统一命名。Excel 中载荷若可能混有布尔单元格，也应将载荷列按文本导入，避免自动类型推断把 `False` 转成 `0`。若数据已被数值化，应回到原表核对两者。

此入口接受 `[0, 1)` 内有限的实数载荷。负载荷请先核对反向计分和因子方向，边界值请先核对模型估计。发现缺项或无效值时停止整表计算。「原始题项」模式仍按所选缺失规则处理被试行。

采用已标准化的简单结构，假定题项误差不相关。以 `λ` 表示每题载荷，误差方差按 `1−λ²` 计算。AVE 为 `Σλ² / (Σλ² + Σ(1−λ²))`，CR 为 `(Σλ)² / ((Σλ)² + Σ(1−λ²))`。载荷模式的 `N` 是题项载荷行数。它不重新拟合模型，也不由载荷表推断原研究的被试数、模型拟合优度或置信区间。
