"""答辩问题模板库 — 按统计方法 × 问题类别 × 难度索引。

每条 QATemplate 字段：
- question: 中文问题
- answer_template: 标准答案模板（用 {占位符} 自动填充）
- placeholders: 该模板需要的占位符
- category: 6 大类别之一
- difficulty: 必问 🟢 / 常问 🟡 / 刁钻 🔴
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


# --------------------------------------------------------------------------- #
# 类别 + 难度
# --------------------------------------------------------------------------- #

CATEGORIES = {
    "method": "🎯 方法选择",
    "data": "📊 数据合规",
    "effect": "📐 效应量",
    "assumption": "✅ 假设验证",
    "limit": "⚠ 研究局限",
    "infer": "🔍 推论谨慎",
}

DIFFICULTY_LEVELS = {
    "必问": ("🟢", 0, "导师答辩几乎一定会问"),
    "常问": ("🟡", 1, "常见追问"),
    "刁钻": ("🔴", 2, "进阶质疑，视情况准备"),
}

DIFFICULTY_ORDER = {"必问": 0, "常问": 1, "刁钻": 2}


@dataclass
class QATemplate:
    question: str
    answer_template: str
    category: str
    placeholders: List[str] = field(default_factory=list)
    difficulty: str = "常问"  # 必问 / 常问 / 刁钻


def difficulty_emoji(level: str) -> str:
    return DIFFICULTY_LEVELS.get(level, ("🟡", 1, ""))[0]


def difficulty_label(level: str) -> str:
    emoji = difficulty_emoji(level)
    return f"{emoji} {level}"


# --------------------------------------------------------------------------- #
# 通用模板（跨方法）
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# 类别填补：本表覆盖 CATEGORIES 全部 6 类（s924-56 补 assumption / limit 两条）。
# 引擎侧只从 REQUIRED_CATEGORIES（method/data/effect/infer）取用，见 defense_qa.py
# --------------------------------------------------------------------------- #

CATEGORY_FALLBACK_QA: Dict[str, QATemplate] = {
    "data": QATemplate(
        question="检验实际用了多少样本？",
        answer_template="{sample_note}核对原始记录、缺失处理和排除标准，区分招募数量与纳入检验的数量。",
        category="data", difficulty="必问", placeholders=["sample_note"],
    ),
    "infer": QATemplate(
        question="显著的结果能证明研究假设成立吗？",
        answer_template="不能。推论还需考虑模型假设、效应大小、区间估计及研究设计能否排除其他解释。",
        category="infer", difficulty="必问", placeholders=[],
    ),
    "effect": QATemplate(
        question="本次的效应量及其实际意义是什么？",
        answer_template="{effect_note}实际意义要结合指标定义、原量表单位、估计精度和研究领域判断。",
        category="effect", difficulty="必问", placeholders=["effect_note"],
    ),
    "method": QATemplate(
        question="选择这一统计方法要考虑哪些条件？",
        answer_template="解释{method}时，应说明研究问题、变量尺度和观测之间的关系，再逐项核对方法的适用条件。",
        category="method", difficulty="必问", placeholders=["method"],
    ),
    "assumption": QATemplate(
        question="前提条件不满足时怎么办？",
        answer_template="先核对{method}具体要求哪些条件，再看诊断记录。若有明显偏离，可选适用的稳健方法做敏感性分析。",
        category="assumption", difficulty="必问", placeholders=["method"],
    ),
    "limit": QATemplate(
        question="样本的局限会如何影响推论？",
        answer_template="{sample_note}还需核对招募范围、未响应情况和样本构成，再判断结论能否推广。",
        category="limit", difficulty="必问", placeholders=["sample_note"],
    ),
}


GENERIC_QA: List[QATemplate] = [
    QATemplate(
        question="样本量是如何确定的？",
        answer_template="{sample_note}请根据研究计划说明样本量依据，核对目标效应和估计精度。没有事先计算记录时，不声称做过功效分析。",
        category="data", difficulty="必问", placeholders=["sample_note"],
    ),
    QATemplate(
        question="样本能代表目标人群吗？",
        answer_template="要说明{method}的结果适用于谁，需要查招募渠道、纳入条件和未响应情况，单靠样本量不能判断代表性。",
        category="data", difficulty="常问", placeholders=["method"],
    ),
    QATemplate(
        question="如何交代这项研究的局限？",
        answer_template="结合{method}的适用条件，逐项核对抽样、测量和研究设计。只报告有材料支持的局限，并说明可能影响哪些结论。",
        category="limit", difficulty="刁钻", placeholders=["method"],
    ),
    QATemplate(
        question="本次 p 值该怎样解释？",
        answer_template="{probability_note}在零假设和相应模型成立时，p 值描述出现当前或更极端检验统计量的概率。解释前需核对检验方向、预设显著性水平及多重比较校正。",
        category="infer", difficulty="必问", placeholders=["probability_note"],
    ),
]

# --------------------------------------------------------------------------- #
# 按检验类型分组
# --------------------------------------------------------------------------- #

TEST_SPECIFIC_QA: Dict[str, List[QATemplate]] = {

    # ====================================================================== #
    # t 检验家族
    # ====================================================================== #
    "independent_ttest": [
        QATemplate(
            question="为什么选用独立样本 t 检验？",
            answer_template="比较「{iv}」两组的「{dv}」均值。{direction}要结合分组和采样方法确认两组观测相互独立。",
            category="method", difficulty="必问", placeholders=["iv", "dv", "direction"],
        ),
        QATemplate(
            question="两组的方差和分布检查有什么结果？",
            answer_template="{checks}样本较小时还要查看各组的分布图和离群点。",
            category="assumption", difficulty="常问", placeholders=["checks"],
        ),
        QATemplate(
            question="如何解释两组之间的标准化差异？",
            answer_template="{effect_note}这里的 d 用两组均值差除以合并标准差。实际意义还要结合量表单位和研究背景判断。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="这次组间比较能说明什么？",
            answer_template="{test_result}仅凭组间差异不能推断因果，还要核对分组方式和潜在混杂因素。",
            category="infer", difficulty="必问", placeholders=["test_result"],
        ),
        QATemplate(
            question="如果两组样本量差距很大，t 检验结果还可信吗？",
            answer_template="先查各组样本数和离散程度。样本量与方差同时失衡时，要留意标准误的估计，核对选用的检验和置信区间。",
            category="limit", difficulty="刁钻", placeholders=[],
        ),
    ],
    "paired_ttest": [
        QATemplate(
            question="为什么选用配对样本 t 检验？",
            answer_template="检验每对观测的差值均值是否为零。{direction}需从研究记录确认配对关系和不同对之间的独立性。",
            category="method", difficulty="必问", placeholders=["direction"],
        ),
        QATemplate(
            question="差值的正态性怎么验？",
            answer_template="{checks}应查看完整配对差值的分布和离群点。两列各自的检查不能替代差值检查。",
            category="assumption", difficulty="常问", placeholders=["checks"],
        ),
        QATemplate(
            question="配对效应量怎样解读？",
            answer_template="{effect_note}配对设计的 dz 用差值均值除以差值标准差，方向取决于两列相减的顺序。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="配对差异能直接归因于干预吗？",
            answer_template="不能。还要核对是否有干预、对照条件、顺序效应和其他可能的解释。",
            category="infer", difficulty="刁钻", placeholders=[],
        ),
    ],
    "one_sample_ttest": [
        QATemplate(
            question="单样本 t 检验比较的是什么？",
            answer_template="比较「{dv}」的均值和指定参照值。{reference}{direction}参照值的来源和适用人群需回查研究方案。",
            category="method", difficulty="必问", placeholders=["dv", "reference", "direction"],
        ),
        QATemplate(
            question="本次是否检验过测量值的正态性？",
            answer_template="{checks}特别是小样本时，应结合分布图检查明显偏态和离群点。",
            category="assumption", difficulty="常问", placeholders=["checks"],
        ),
        QATemplate(
            question="相对于参照值的效应量怎么算？",
            answer_template="{effect_note}这里的 d 用样本均值减去参照值，再除以样本标准差。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="与参照值有差异就能认定样本异常吗？",
            answer_template="不能。还要核实参照值是否适合研究对象，并对照原始单位下的差值及其不确定性判断。",
            category="infer", difficulty="刁钻", placeholders=[],
        ),
    ],
    # ====================================================================== #
    # 方差分析家族
    # ====================================================================== #
    "one_way_anova": [
        QATemplate(
            question="为什么用单因素 ANOVA 比较均值？",
            answer_template="总体 F 检验一次比较各组均值。直接做多次未经校正的两两检验会增加误报风险，各次检验共享样本，不能套用独立事件的公式给出精确风险。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="实际纳入了多少数据，有几组？",
            answer_template="{sample_note}应核对各组有效样本和缺失记录。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
        QATemplate(
            question="单因素设计的效应量表示什么？",
            answer_template="{effect_note}η² 表示本样本中组间平方和占总平方和的比例，不能据此判断因果。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="这次有事后比较结果吗？",
            answer_template="{comparisons}要确认哪些组有差异，需回看对应组别和均值差的方向。",
            category="infer", difficulty="常问", placeholders=["comparisons"],
        ),
        QATemplate(
            question="方差和样本量都不平衡时怎么办？",
            answer_template="先看各组离散程度与样本量，必要时对照允许方差不同的稳健方法，说明结论是否改变。",
            category="assumption", difficulty="刁钻", placeholders=[],
        ),
    ],
    "two_way_anova": [
        QATemplate(
            question="双因素 ANOVA 同时回答哪些问题？",
            answer_template="分别检验两个因素的主效应及交互效应。交互效应关心一个因素的差异是否随另一因素的水平改变。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="如果交互效应明显，怎样解释主效应？",
            answer_template="主效应是跨另一因素各水平的平均比较。{comparisons}分层结论要结合具体水平和校正后的比较，不能只看主效应。",
            category="infer", difficulty="常问", placeholders=["comparisons"],
        ),
        QATemplate(
            question="双因素设计的效应量怎么报告？",
            answer_template="{effect_note}每项偏 η² 的分母使用该项平方和与误差平方和之和，不把几项相加当作整体解释率。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="样本量需要多大？",
            answer_template="应结合计划检出的效应和各单元格的样本数判断。尤其要检查缺失组合和样本很少的单元格。",
            category="limit", difficulty="常问", placeholders=[],
        ),
    ],
    "repeated_anova": [
        QATemplate(
            question="为什么用重复测量 ANOVA？",
            answer_template="同一被试的多个测量相互关联，需要把被试间差异与被试内变化分开。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="球形性需要怎样核对？",
            answer_template="{checks}当有三个或更多水平时，要核对各对差值的方差和报告采用的自由度。",
            category="assumption", difficulty="常问", placeholders=["checks"],
        ),
        QATemplate(
            question="效应量？",
            answer_template="{effect_note}广义 η² 的分母还包含被试间差异，不能与偏 η² 混用。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="重复测量使用了多少完整记录？",
            answer_template="{sample_note}多个水平的记录不能当作彼此独立的被试。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
    ],
    "welch_anova": [
        QATemplate(
            question="为什么用 Welch ANOVA？",
            answer_template="它允许组间方差不同，按组内方差和样本量加权并调整自由度。选用这个方法本身不能证明各组方差不同。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="Welch ANOVA 有哪些事后比较结果？",
            answer_template="{comparisons}解释组间差异时应区分总体检验与校正后的逐对比较。",
            category="infer", difficulty="常问", placeholders=["comparisons"],
        ),
        QATemplate(
            question="效应量怎么算？",
            answer_template="{effect_note}这里的 η² 是按原始组间平方和占总平方和的比例描述样本差异，不从 Welch 的 F 值反推。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="如何判断各组方差差异会不会影响解释？",
            answer_template="核对组内离散程度、极端值和各组样本量。即便采用稳健检验，也需要从研究设计确认组间独立性。",
            category="assumption", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="样本量不平衡时要看什么？",
            answer_template="小组的均值和方差可能不稳定，应并列报告各组样本数、均值和离散程度。",
            category="limit", difficulty="刁钻", placeholders=[],
        ),
    ],

    "ancova": [
        QATemplate(
            question="为什么用 ANCOVA 比较组别？",
            answer_template="{ancova_model}用共同斜率模型把各组的协变量固定在相同水平，比较预测均值。协变量的选择应根据设计和测量时序说明。",
            category="method", difficulty="必问", placeholders=["ancova_model"],
        ),
        QATemplate(
            question="协方差分析需要核对哪些假设？",
            answer_template="核对观测独立性、协变量与结果的线性关系、各组斜率是否相近，以及残差的分布和方差。还要检查各组协变量范围是否重叠。",
            category="assumption", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="如果各组回归斜率不同怎么办？",
            answer_template="加入组别与协变量的交互项，在有资料支持的协变量取值上比较组别。此时组间差异可能随协变量改变。",
            category="assumption", difficulty="刁钻", placeholders=[],
        ),
        QATemplate(
            question="调整后均值怎么解释？",
            answer_template="{ancova_means}逐组区间只反映各自均值的估计精度，具体哪两组有差异要看相应的组间对比。",
            category="effect", difficulty="必问", placeholders=["ancova_means"],
        ),
        QATemplate(
            question="样本量需要多大？",
            answer_template="{ancova_sample}样本量论证应结合组数、预期组间差异、组内噪声和协变量分布，另查设计阶段的功效或精度记录。",
            category="data", difficulty="必问", placeholders=["ancova_sample"],
        ),
        QATemplate(
            question="控制协变量后，组间差异支持什么结论？",
            answer_template="{ancova_test}组间总体检验考察调整后均值是否全部相等。因果解释还要看分组方式和未测量的混杂因素。",
            category="infer", difficulty="必问", placeholders=["ancova_test"],
        ),
    ],

    "kruskal_wallis": [
        QATemplate(
            question="独立组的样本要满足什么条件？",
            answer_template="不同组的观测应相互独立，结果至少能排序。核对分组编码、各组人数和缺失记录后再合并编秩。",
            category="data", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="能确定具体哪些组有差异吗？",
            answer_template="{rank_followup}",
            category="infer", difficulty="必问", placeholders=["rank_followup"],
        ),
        QATemplate(
            question="效应量？",
            answer_template="{rank_result}{rank_effect}这里的 η²H 根据 H、组数和总样本数计算，负估计截到零。",
            category="effect", difficulty="必问", placeholders=["rank_result", "rank_effect"],
        ),
        QATemplate(
            question="为什么考虑 Kruskal-Wallis 检验？",
            answer_template="当研究问题关注多个独立组的秩次差异时，可以用这一总体检验。选择依据应结合研究设计、测量尺度和实际分布。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="各组样本量不同时要注意什么？",
            answer_template="检查每组有效人数、分布形状及同秩情况。样本太小时应说明渐近近似的局限。",
            category="data", difficulty="常问", placeholders=[],
        ),
    ],
    "friedman": [
        QATemplate(
            question="为什么使用 Friedman 检验？",
            answer_template="同一对象在多个条件下重复测量时，先在对象内部编秩，再比较各条件的秩和。需核对配对是否正确。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="Friedman 总体检验能定位差异吗？",
            answer_template="总体检验只能判断各条件的秩是否存在系统差异。后续若做成对比较，需要另行控制多重检验错误率。",
            category="infer", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="效应量？",
            answer_template="{rank_result}{rank_effect}Kendall's W 衡量对象对条件排序的一致程度，取值越大，排序越一致。",
            category="effect", difficulty="必问", placeholders=["rank_result", "rank_effect"],
        ),
        QATemplate(
            question="小样本时能否直接套用卡方近似？",
            answer_template="小样本、条件较少或同秩很多时要说明近似误差。可在设计允许时另行核对置换结果。",
            category="limit", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="样本量需求？",
            answer_template="{rank_sample}各条件来自同一批对象，不能把条件数乘以人数当成独立样本数。",
            category="data", difficulty="必问", placeholders=["rank_sample"],
        ),
        QATemplate(
            question="条件不同等于效果随时间稳定变化吗？",
            answer_template="条件可能没有时间顺序。解释时间趋势需要先明确顺序，再检验预先提出的变化模式。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],
    "wilcoxon": [
        QATemplate(
            question="为什么考虑配对符号秩检验？",
            answer_template="两项测量一一对应时，可以按差值绝对值编秩，比较正、负差值各自的秩和。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="符号秩检验怎样解释位置变化？",
            answer_template="将检验结果解释为位置偏移，需考虑配对差值分布的对称性，还要检查不同配对之间是否独立。",
            category="infer", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="效应量怎么算？",
            answer_template="{rank_result}{rank_effect}用正差秩和减负差秩和，再除以两者之和。交换测量顺序会改变效应的符号。",
            category="effect", difficulty="必问", placeholders=["rank_result", "rank_effect"],
        ),
        QATemplate(
            question="配对相等时要怎样计数？",
            answer_template="报告完整配对数，并说明有多少对差值为零。本工具剔除零差后对剩余差值编秩，同秩取平均秩。",
            category="data", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="配对差异能说明干预有效吗？",
            answer_template="配对检验可以描述差异。是否由干预引起，还要结合对照条件、实施顺序和其他可能的影响。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],
    "mann_whitney": [
        QATemplate(
            question="Mann-Whitney 比较的是什么？",
            answer_template="两个独立组按合并秩比较。U 统计量与组的排列顺序有关，解释时要核对分组顺序。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="能否直接解释为中位数不同？",
            answer_template="只有在两组分布形状等条件合适时，才能进一步解释为位置差异。也应查看两组分布与中位数。",
            category="infer", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="效应量怎么计算？",
            answer_template="{rank_result}{rank_effect}按合并秩的方差标准化 U，再用 |Z| 除以总样本数的平方根。该数值不包含差异方向。",
            category="effect", difficulty="必问", placeholders=["rank_result", "rank_effect"],
        ),
        QATemplate(
            question="两组人数相差较大时怎样核对？",
            answer_template="{rank_sample}检查同秩和缺失情况，并区分精确概率与渐近近似。",
            category="data", difficulty="必问", placeholders=["rank_sample"],
        ),
    ],

    # ====================================================================== #
    # 相关分析家族
    # ====================================================================== #
    "pearson_corr": [
        QATemplate(
            question="Pearson 相关回答什么问题？",
            answer_template="衡量两个定量变量之间线性关系的方向和强度。解释前应查看散点图，留意非线性趋势和个别极端值。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="相关分析各对变量用了多少数据？",
            answer_template="{sample_note}每对的 N 取两列共同有效的观测数，详见逐对结果。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
        QATemplate(
            question="各对变量的线性相关有多强？",
            answer_template="系数的正负表示方向，绝对值描述线性关联的强弱。\n\n{pair_details}",
            category="effect", difficulty="必问", placeholders=["pair_details"],
        ),
        QATemplate(
            question="相关结果能否支持因果判断？",
            answer_template="{adjustment}即使相关显著，也不能仅凭相关确定因果方向，还要考虑混杂和选择偏差。",
            category="infer", difficulty="必问", placeholders=["adjustment"],
        ),
    ],
    "spearman_corr": [
        QATemplate(
            question="Spearman 相关衡量什么？",
            answer_template="它衡量两个变量的秩之间的关联，适合考察单调趋势。需要留意并列秩和非单调关系。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="各对变量的秩相关是多少？",
            answer_template="正值表示两列的秩倾向同向变化，负值表示反向变化。\n\n{pair_details}",
            category="effect", difficulty="必问", placeholders=["pair_details"],
        ),
        QATemplate(
            question="秩相关能推出因果吗？",
            answer_template="{adjustment}秩相关仅描述关联，不能确认因果关系。",
            category="infer", difficulty="必问", placeholders=["adjustment"],
        ),
        QATemplate(
            question="有缺失值时怎样处理并列秩？",
            answer_template="先确定当前变量对共同有效的行，再在这些行内分别计算秩，并列值取其平均秩。",
            category="assumption", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="各对秩相关的样本量是否相同？",
            answer_template="{sample_note}各对实际使用的 N 见逐对结果。缺失行不同时，样本量也可能不同。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
    ],
    "partial_corr": [
        QATemplate(
            question="偏相关和普通相关的区别？",
            answer_template="偏相关衡量扣除指定控制变量后两变量之间的关联。这里每一对的控制变量取自本次矩阵中的其他列。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="控制变量怎么选？",
            answer_template="应结合研究问题、测量顺序和理论依据，防止把中介或共同结果随意作为控制变量。",
            category="assumption", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="偏相关显著就能说排除了第三变量影响吗？",
            answer_template="{adjustment}只能讨论本次纳入的控制变量，不能证明已排除遗漏因素或确定因果关系。",
            category="infer", difficulty="必问", placeholders=["adjustment"],
        ),
        QATemplate(
            question="效应量解读？",
            answer_template="每对偏相关都要结合实际控制的变量解释。\n\n{pair_details}",
            category="effect", difficulty="必问", placeholders=["pair_details"],
        ),
        QATemplate(
            question="样本量需求？",
            answer_template="{sample_note}这里使用所选各列都有效的记录，解释前要结合控制变量个数核对剩余自由度。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
    ],
    "point_biserial": [
        QATemplate(
            question="点二列相关和 Pearson 是同一回事吗？",
            answer_template="二分类变量按 0 与 1 编码后，与连续变量的 Pearson 相关就是点二列相关。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="效应量？",
            answer_template="正的点二列相关表示编码为 1 的组均值较高，负值表示该组均值较低。\n\n{pair_details}",
            category="effect", difficulty="必问", placeholders=["pair_details"],
        ),
        QATemplate(
            question="题目分析中点二列相关多少算合格？",
            answer_template="先核对分组含义、题目难度与总分是否包含该题，再结合用途判断。单个系数不足以确定题目去留。",
            category="limit", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="二分类变量怎样编码？",
            answer_template="{coding}交换编码会改变系数符号，解读前要核对哪组对应 1。",
            category="data", difficulty="必问", placeholders=["coding"],
        ),
        QATemplate(
            question="点二列相关能证明组别决定了连续测量吗？",
            answer_template="不能。点二列相关描述两组与连续测量的关联，需要结合抽样、分组和其他影响因素讨论因果。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],

    # ====================================================================== #
    # 回归家族
    # ====================================================================== #
    "linear_regression": [
        QATemplate(
            question="为什么用简单线性回归？",
            answer_template="用一个预测变量描述结果均值随它变化的线性趋势。应结合散点图核对直线能否概括这种变化。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="简单回归用了哪些观测和变量？",
            answer_template="{sample_note}还应说明筛选规则，并核查残差图和有影响的观测。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
        QATemplate(
            question="这条回归线解释了多少变异？",
            answer_template="{model_note}R² 反映样本内线性模型解释的变异比例，外推表现还需要另行验证。",
            category="effect", difficulty="必问", placeholders=["model_note"],
        ),
        QATemplate(
            question="如何解释简单回归斜率？",
            answer_template="{slope}预测变量增加一个单位，拟合的结果均值改变 B 个单位。斜率的方向不能单独确定因果方向。",
            category="infer", difficulty="必问", placeholders=["slope"],
        ),
        QATemplate(
            question="截距一定有实际含义吗？",
            answer_template="截距是预测变量为零时的拟合均值。如果零点远离观测范围，对它的实质解释要谨慎。",
            category="method", difficulty="常问", placeholders=[],
        ),
    ],
    "multiple_regression": [
        QATemplate(
            question="为什么把多个预测变量一起放入模型？",
            answer_template="可在其他入模变量保持不变的条件下估计某个变量与结果的线性关系。遗漏的重要混杂因素仍会影响解释。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="本次多元回归要如何检查共线性？",
            answer_template="{sample_note}{vif}方差膨胀因子反映预测变量之间的线性重叠，应结合系数稳定性检查。",
            category="data", difficulty="必问", placeholders=["sample_note", "vif"],
        ),
        QATemplate(
            question="多个变量合起来解释了多少变异？",
            answer_template="{model_note}调整 R² 考虑了参数个数。不能把各预测变量的简单相关平方直接相加。",
            category="effect", difficulty="必问", placeholders=["model_note"],
        ),
        QATemplate(
            question="样本量需要多大？",
            answer_template="结合待检验的效应、预测变量个数、显著性水平和目标功效事先估算，另给缺失和排除留出余量。",
            category="data", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="整体模型的检验能替代各个系数的检验吗？",
            answer_template="整体 F 检验考察所有斜率是否同时为零。解释单个变量时，还要核对它的系数、标准误和区间。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],
    "hierarchical_regression": [
        QATemplate(
            question="为什么按事先设定的变量块逐层建模？",
            answer_template="按理论顺序加入变量块，可以考察前面各层已经入模后，新变量共同增加的解释量。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="各层比较用的是哪批样本？",
            answer_template="{sample_note}各层应使用同一批观测，避免把样本改变带来的差异归给新增变量。",
            category="data", difficulty="必问", placeholders=["sample_note"],
        ),
        QATemplate(
            question="每一层增加了多少解释量？",
            answer_template="{steps}最终模型中，{model_note}",
            category="effect", difficulty="必问", placeholders=["steps", "model_note"],
        ),
        QATemplate(
            question="某一层有增量，就能归因于其中一个变量吗？",
            answer_template="增量检验针对该层共同加入的变量。要解释某个变量，需要再核对条件系数及其不确定性。",
            category="infer", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="交换两层的顺序会发生什么？",
            answer_template="样本和最终变量集合相同时，整体拟合不变。相关变量共享的解释量会随进入顺序重新分配。",
            category="method", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="怎样核对最后一层的增量检验？",
            answer_template="核对前后模型是否嵌套、残差自由度是否足够。只新增一个预测变量时，可对照该变量的 t 统计量平方。",
            category="infer", difficulty="刁钻", placeholders=[],
        ),
    ],
    "moderation": [
        QATemplate(
            question="调节模型回答什么问题？",
            answer_template="{moderation_model}交互项描述调节变量每增加一个单位，预测变量的斜率改变多少。因果解释还需要研究设计支持。",
            category="method", difficulty="必问", placeholders=["moderation_model"],
        ),
        QATemplate(
            question="中心化后怎样解释系数？",
            answer_template="连续变量减去均值后，预测变量的主效应表示调节变量处在均值时的斜率。二分类变量的均值未必对应实际组别。中心化便于解释截距和主效应，不能保证降低共线性。",
            category="assumption", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="不同水平下的斜率是多少？",
            answer_template="{moderation_slopes}两条斜率分别通过或未通过检验，不能直接证明两者有差异。",
            category="effect", difficulty="必问", placeholders=["moderation_slopes"],
        ),
        QATemplate(
            question="交互项能否支持调节假设？",
            answer_template="{moderation_test}应结合估计值和不确定性报告结果。",
            category="infer", difficulty="必问", placeholders=["moderation_test"],
        ),
        QATemplate(
            question="样本量需要多大？",
            answer_template="{moderation_n}判断精度还要看预期的交互效应、变量分布和区间宽度，不能按一个固定人数作结论。",
            category="data", difficulty="必问", placeholders=["moderation_n"],
        ),
    ],

    # ====================================================================== #
    # 中介
    # ====================================================================== #
    "mediation": [
        QATemplate(
            question="用 Bootstrap 怎样估计间接效应的不确定性？",
            answer_template=(
                "通过重复抽样，重新估计每一条间接路径的效应，再由抽样分布构造区间。"
                "区间方法、置信水平和有效次数以本次记录为准。"
            ),
            category="method",
            difficulty="必问",
            placeholders=[],
        ),
        QATemplate(
            question="各条间接路径和总间接效应的区间是否含零？",
            answer_template=(
                "{mediation_intervals}\n"
                "按各自的置信水平解读。区间包含零时，现有证据不足以排除零效应。"
                "单条路径与总间接效应需要分别判断。"
            ),
            category="infer",
            difficulty="必问",
            placeholders=["mediation_intervals"],
        ),
        QATemplate(
            question="怎样核对中介分析的有效样本和抽样次数？",
            answer_template=(
                "先核对原始样本数、缺失处理和实际纳入人数，再核对 Bootstrap 尝试次数和有效次数。"
                "重复抽样次数与参与研究的人数是两个不同的量。未记录的数字应回查结果表。"
            ),
            category="data",
            difficulty="必问",
            placeholders=[],
        ),
        QATemplate(
            question="怎样解释间接效应的大小和方向？",
            answer_template=(
                "一起报告各路径的估计值和区间。方向相反的路径可能相互抵消，"
                "单凭间接效应大小无法划分完全中介或部分中介。"
            ),
            category="effect",
            difficulty="必问",
            placeholders=[],
        ),
        QATemplate(
            question="间接效应能说明因果顺序吗？",
            answer_template=(
                "还要核对测量时间、研究设计和可能的混杂因素。横断面数据本身无法确立时间顺序。"
            ),
            category="limit",
            difficulty="刁钻",
            placeholders=[],
        ),
    ],

    # ====================================================================== #
    # 信度
    # ====================================================================== #
    "cronbach_alpha": [
        QATemplate(
            question="这次的内部一致性如何？",
            answer_template="{alpha_evidence}解释时应结合使用目的、题项数量与区间宽度。",
            category="effect", difficulty="必问", placeholders=["alpha_evidence"],
        ),
        QATemplate(
            question="α 高就足以证明单维性吗？",
            answer_template="数个相关维度也可能产生较高的 α。要判断维度，应核对题项内容和因素结构。",
            category="limit", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="题项很相似会怎样影响 α？",
            answer_template="大量重复内容可能提高内部一致性，却缩小构念覆盖面。先看题意和题间相关，再讨论是否精简。",
            category="limit", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="哪些作答会参与内部一致性计算？",
            answer_template="要核对缺失处理记录和各题计分方向。总分与各题的方差使用处理后同一批题项完整的记录。",
            category="data", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="用 α 了解量表的哪一方面？",
            answer_template="α 结合题数、各题方差和总分方差，描述题项在当前样本中的内部一致性。解释为总分信度需要额外的测量假设。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="能直接将本次 α 用于个人判断吗？",
            answer_template="还要检查目标人群、测量误差及具体用途的效度证据。换到另一群体时应重新评估信度。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],
    "split_half": [
        QATemplate(
            question="为什么要对两半的总分相关做校正？",
            answer_template="每一半的题目比整份量表少。两半近似平行时，Spearman-Brown 校正可据此估计整份量表的信度。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="分半法与 α 各自受什么影响？",
            answer_template="分半估计会随分法改变，α 利用所有题项的方差和协方差。应结合测量假设选择，避免只报告更高的数值。",
            category="method", difficulty="常问", placeholders=[],
        ),
        QATemplate(
            question="校正后的分半信度是多少？",
            answer_template="{corrected_note}区间描述估计精度，解读时还要看两半是否可比。",
            category="effect", difficulty="必问", placeholders=["corrected_note"],
        ),
        QATemplate(
            question="哪些作答和题目进入了两半？",
            answer_template="{half_sample}复算前应核对题目顺序和反向计分。",
            category="data", difficulty="必问", placeholders=["half_sample"],
        ),
        QATemplate(
            question="分半信度能说明跨时间稳定性吗？",
            answer_template="两半的一致性来自同一次作答。若要评价跨时间的稳定性，需要在合适的间隔后对同一批人再次测量。",
            category="infer", difficulty="必问", placeholders=[],
        ),
    ],

    # ====================================================================== #
    # EFA
    # ====================================================================== #
    "efa": [
        QATemplate(
            question="你怎么决定保留几个因素？",
            answer_template=(
                "本次提取数量为{n_factors}。应核对分析设置中是手动指定还是自动选择，"
                "并说明理论依据。只有实际检查过碎石图或平行分析后，才能引用相应结果。"
            ),
            category="method",
            difficulty="必问",
            placeholders=["n_factors"],
        ),
        QATemplate(
            question="怎样结合 KMO 和 Bartlett 检验判断数据是否适合因素分析？",
            answer_template=(
                "KMO = {kmo}（{kmo_judge}），{bartlett}。"
                "本工具分别核对 KMO ≥ 0.60 和 p < .05。缺失或未达标时要说明限制，"
                "还要结合样本、题目质量和共同度判断。"
            ),
            category="assumption",
            difficulty="必问",
            placeholders=["kmo", "kmo_judge", "bartlett"],
        ),
        QATemplate(
            question="正交旋转和斜交旋转哪个好？",
            answer_template=(
                "Varimax（正交）：假设因素间不相关，结构清晰，便于解读。"
                "Promax/Oblimin（斜交）：允许因素相关，更符合心理学构念实际"
                "（如焦虑维度间常相关）。"
                "现代心理学研究推荐先用斜交，看因素相关矩阵：相关 < .30 可改用正交。"
            ),
            category="method",
            difficulty="刁钻",
            placeholders=[],
        ),
        QATemplate(
            question="EFA 的样本量要求？",
            answer_template=(
                "本次有效样本数为 {n}，题目数为 {efa_items}。本工具要求至少 100 例，"
                "且样本数不少于题目数的 5 倍。还需根据共同度、载荷和因素数评估结构稳定性。"
            ),
            category="data",
            difficulty="必问",
            placeholders=["n", "efa_items"],
        ),
        QATemplate(
            question="EFA 找出的「因素」就是真实的心理结构吗？",
            answer_template=(
                "不一定。EFA 找的是「数学上能解释相关」的潜变量，"
                "是否对应真实心理结构需要：(1) 理论支持；(2) 命名合理；"
                "(3) CFA 在新样本验证；(4) 效标关联效度证据。"
                "命名因素时切忌「过度推断」（不能因为有几道题载荷高就贴新标签）。"
            ),
            category="infer",
            difficulty="刁钻",
            placeholders=[],
        ),
    ],

    # ====================================================================== #
    # 卡方
    # ====================================================================== #
    "chi_square_independence": [
        QATemplate(
            question="卡方独立性检验在做什么？",
            answer_template="比较实际的交叉计数和两个分类变量相互独立时的期望频数。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="列联表有多少观测，期望频数够吗？",
            answer_template="{sample_note}{expected_note}",
            category="data", difficulty="必问", placeholders=["sample_note", "expected_note"],
        ),
        QATemplate(
            question="效应量 Cramér's V 怎么解读？",
            answer_template="{effect_note}V 描述关联强度，计算使用未校正的 Pearson 卡方统计量。要判断具体哪些类别有差别，还需查各格残差。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
        QATemplate(
            question="检验结果能说明一个变量导致另一个吗？",
            answer_template="{test_result}该检验只考察关联，无法据此确定因果方向。",
            category="infer", difficulty="必问", placeholders=["test_result"],
        ),
    ],
    "chi_square_gof": [
        QATemplate(
            question="卡方拟合优度检验回答什么问题？",
            answer_template="比较一个分类变量的实际频数和事先指定比例对应的期望频数。",
            category="method", difficulty="必问", placeholders=[],
        ),
        QATemplate(
            question="期望比例的来源是什么？",
            answer_template="{ratio_note}需从研究方案核实比例的依据，不能仅凭这列数值断定来源。",
            category="method", difficulty="常问", placeholders=["ratio_note"],
        ),
        QATemplate(
            question="拟合优度检验的期望频数够吗？",
            answer_template="{sample_note}各类期望频数等于总观测数乘以相应期望比例。{expected_note}",
            category="data", difficulty="必问", placeholders=["sample_note", "expected_note"],
        ),
        QATemplate(
            question="拟合优度检验的结果说明什么？",
            answer_template="{test_result}判断哪些类别偏离预期，需要再看各类的实际频数和残差。",
            category="infer", difficulty="必问", placeholders=["test_result"],
        ),
        QATemplate(
            question="效应量怎么算？",
            answer_template="{effect_note}w 是卡方统计量除以有效观测总数后开平方，表示实际分布偏离预期的程度。",
            category="effect", difficulty="必问", placeholders=["effect_note"],
        ),
    ],
}
