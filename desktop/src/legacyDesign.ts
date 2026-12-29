// Convert only fields the legacy workspace actually recorded. Loading is opt-in.
type RecordValue = Record<string, unknown>
function record(value: unknown): RecordValue {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as RecordValue) : {}
}
const text = (v: unknown) => (typeof v === 'string' ? v.trim() : '')
const lines = (v: unknown) => (Array.isArray(v) ? v.map(text).filter(Boolean).join('\n') : text(v))

export function designSource(raw: unknown) {
  const source = record(raw)
  const wizard = record(source.undergrad_wizard_data)
  const survey = record(source.questionnaire_design ?? wizard.questionnaire_design_full)
  const experiment = record(source.experiment_design ?? wizard.experiment_design_full)
  const proposals = []
  const question = text(wizard.research_q) || text(wizard.research_question)
  if (question || lines(wizard.hypothesis)) {
    proposals.push({
      label: '沿用向导方案',
      title: text(wizard.title),
      question,
      hypotheses: lines(wizard.hypothesis),
      sample_rationale: '',
    })
  }
  if (text(experiment.title) || lines(experiment.hypotheses) || text(experiment.background)) {
    const n = experiment.n_subjects
    proposals.push({
      label: '沿用实验方案',
      title: text(experiment.title),
      question: text(experiment.research_question),
      hypotheses: lines(experiment.hypotheses),
      sample_rationale:
        typeof n === 'number' && Number.isSafeInteger(n) && n > 0
          ? '原实验计划人数 ' + n + ' 人。样本量依据待核对。'
          : '',
    })
  }
  if (text(survey.research_question) && text(survey.research_question) !== question) {
    proposals.push({
      label: '沿用问卷方案',
      title: text(survey.title) || text(survey.construct_name),
      question: text(survey.research_question),
      hypotheses: '',
      sample_rationale: '',
    })
  }
  return {
    proposals,
    background: text(experiment.background),
    experimentType: text(experiment.design_type_zh),
    survey,
  }
}

export function surveyDraft(survey: RecordValue) {
  const scale = record(survey.scale_config)
  const points = scale.points
  if (
    typeof points !== 'number' ||
    !Number.isInteger(points) ||
    points < 2 ||
    points > 10 ||
    (scale.min !== undefined && scale.min !== 1) ||
    (scale.max !== undefined && scale.max !== points)
  ) {
    throw Error('无法确定原量尺范围。请对照旧项目原件核对每题上下界，再录入。')
  }
  const items = survey.items
  if (
    !Array.isArray(items) ||
    !items.length ||
    items.length > 250 ||
    (scale.n_items !== undefined && scale.n_items !== items.length)
  ) {
    throw Error('原问卷题数不完整或超过 250 题，请核对原件。')
  }
  const anchors = scale.anchors
  if (
    anchors !== undefined &&
    (!Array.isArray(anchors) ||
      anchors.length !== points ||
      anchors.some((a, i) => !text(a) || !text(a).startsWith(String(i + 1) + '=')))
  ) {
    throw Error('选项说明与原量尺不一致，请核对原件。')
  }
  const seen = new Set<string>()
  const rows = items.map((raw, i) => {
    const item = record(raw)
    const id = item.id ?? 'Q' + (item.index ?? i + 1)
    const body = text(item.text)
    const dimension = text(item.dimension)
    if (
      typeof id !== 'string' ||
      !/^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(id) ||
      seen.has(id) ||
      (item.id === undefined &&
        item.index !== undefined &&
        (!Number.isSafeInteger(item.index) || Number(item.index) < 1)) ||
      !body ||
      body.length > 2000 ||
      /[|\n\r]/.test(body + dimension) ||
      !dimension ||
      dimension.length > 80 ||
      typeof item.reverse !== 'boolean' ||
      (item.min !== undefined && item.min !== 1) ||
      (item.max !== undefined && item.max !== points)
    ) {
      throw Error('第 ' + (i + 1) + ' 题的题号、题干、维度、方向或量尺需人工核对，未替换草稿。')
    }
    seen.add(id)
    return [id, body, dimension, item.reverse ? '反向' : '正向', 1, points].join(' | ')
  })
  let instructions = text(survey.instructions)
  if (Array.isArray(anchors) && !anchors.every((a) => instructions.includes(a))) {
    instructions = [instructions, anchors.join('  ')].filter(Boolean).join('\n')
  }
  if (instructions.length > 5000) throw Error('原指导语与选项超过 5000 字，未替换草稿。')
  return {
    title: text(survey.title) || text(survey.construct_name) || text(survey.name),
    instructions,
    low: 1,
    high: points,
    text: rows.join('\n'),
  }
}
