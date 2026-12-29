import test from 'node:test'
import assert from 'node:assert/strict'
import { designSource, surveyDraft } from './legacyDesign.ts'

const item = { index: 3, text: '散步后感到放松。', dimension: '感受', reverse: true }
const survey = {
  construct_name: '练习',
  items: [item],
  scale_config: { points: 4, n_items: 1, anchors: ['1=从不', '2=偶尔', '3=经常', '4=总是'] },
}

test('legacy survey draft preserves question identifiers, scale, wording and direction', () => {
  const raw = { undergrad_wizard_data: { questionnaire_design_full: survey } }
  const draft = surveyDraft(designSource(raw).survey)
  assert.equal(draft.text, 'Q3 | 散步后感到放松。 | 感受 | 反向 | 1 | 4')
  assert.equal(draft.title, '练习')
  assert.match(draft.instructions, /1=从不.*4=总是/)
  assert.equal(item.index, 3)
})

test('manual review is required for mixed scales, ambiguous separators and missing or repeated fields', () => {
  for (const fields of [
    { text: 'x|y' },
    { text: 'A\nB' },
    { min: 0 },
    { reverse: 'false' },
    { dimension: undefined },
    { id: '3' },
  ]) {
    assert.throws(() => surveyDraft({ ...survey, items: [{ ...item, ...fields }] }))
  }
  assert.throws(() => surveyDraft({ ...survey, items: [item, item], scale_config: { points: 4 } }))
  assert.throws(() =>
    surveyDraft({ ...survey, scale_config: { points: 3, anchors: ['0=少', '1=中', '2=多'] } }),
  )
  assert.throws(() => surveyDraft({ ...survey, scale_config: { points: 4, n_items: 2 } }))
})

test('experiment metadata and wizard questions stay separate, with no invented task', () => {
  const src = designSource({
    undergrad_wizard_data: { research_q: '向导问题' },
    experiment_design: {
      title: '另一实验',
      background: '内部材料',
      hypotheses: ['一', '二'],
      n_subjects: 32,
    },
  })
  assert.equal(src.proposals[0].question, '向导问题')
  assert.equal(src.proposals[1].question, '')
  assert.equal(src.proposals[1].hypotheses, '一\n二')
  assert.match(src.proposals[1].sample_rationale, /32/)
  assert.equal(src.background, '内部材料')
  assert.equal(designSource(null).proposals.length, 0)
})
