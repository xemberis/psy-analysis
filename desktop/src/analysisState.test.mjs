import test from 'node:test'
import assert from 'node:assert/strict'
import { alignGroups, buildPlan, elapsedTime, layoutOf, planIdentity } from './analysisState.ts'

const confidence = {
  key: 'confidence',
  label: '置信水平',
  type: 'number',
  default: 0.95,
  min: 0.8,
  max: 0.999,
}
const corr = { id: 'pearson', min_vars: 2, max_vars: 30, group_count: 0, fields: [confidence] }
const mixed = {
  id: 'mixed_anova',
  min_vars: 1,
  max_vars: 30,
  group_count: 2,
  fields: [
    {
      key: 'data_layout',
      label: '数据布局',
      type: 'select',
      default: 'auto',
      choices: [
        { value: 'auto', label: '自动' },
        { value: 'long', label: '长表' },
        { value: 'wide', label: '宽表' },
      ],
    },
    { key: 'subject', label: '被试编号', type: 'json', default: '', required: false },
  ],
  layouts: {
    wide: { min_vars: 2, max_vars: 30, group_count: 1 },
    long: { min_vars: 1, max_vars: 1, group_count: 2 },
  },
}
test('settings reject duplicate roles and invalid numerical inputs', () => {
  assert.throws(() => buildPlan(corr, ['x', 'x'], [], {}), /重复/)
  assert.throws(() => buildPlan(corr, ['x', 'y'], [], { confidence: '' }), /数值范围/)
  assert.throws(() => buildPlan(corr, ['x', 'y'], [], { confidence: 'NaN' }), /数值范围/)
  assert.throws(() => buildPlan(corr, ['x', 'y'], [], { confidence: 0.5 }), /数值范围/)
  assert.deepEqual(buildPlan(corr, ['x', 'y'], [], { confidence: '0.9' }).options, { confidence: 0.9 })
})
test('auto mixed wide layout requires one between-subject group and accepts no subject', () => {
  const plan = buildPlan(mixed, ['pre', 'post'], ['arm'], { data_layout: 'auto', subject: '""' })
  assert.equal(plan.options.subject, '')
  assert.equal(layoutOf(mixed, plan.variables, plan.options).group_count, 1)
  assert.throws(() => buildPlan(mixed, ['pre', 'post'], ['time', 'arm'], { subject: '"id"' }), /分组变量/)
})
test('mixed long layout requires a subject and exactly one value column', () => {
  assert.throws(
    () => buildPlan(mixed, ['score'], ['time', 'arm'], { data_layout: 'long', subject: '""' }),
    /被试编号/,
  )
  assert.throws(
    () => buildPlan(mixed, ['a', 'b'], ['time', 'arm'], { data_layout: 'long', subject: '"id"' }),
    /最多选择/,
  )
  assert.equal(buildPlan(mixed, ['score'], ['time', 'arm'], { subject: '"id"' }).options.subject, 'id')
})
test('changing layout preserves between-subject role and leaves within-subject role empty', () => {
  assert.deepEqual(alignGroups(['time', 'arm'], 2, 1), ['arm'])
  assert.deepEqual(alignGroups(['arm'], 1, 2), ['', 'arm'])
  assert.deepEqual(alignGroups(['', 'arm'], 2, 2), ['', 'arm'])
})
test('plan comparison ignores object key order while preserving measurement order', () => {
  const a = { method: 'cfa', variables: ['a', 'b'], options: { structure: { B: ['b'], A: ['a'] } } }
  const b = {
    method: 'cfa',
    variables: ['a', 'b'],
    groups: [],
    options: { structure: { A: ['a'], B: ['b'] } },
  }
  assert.equal(planIdentity(a), planIdentity(b))
  assert.notEqual(planIdentity(a), planIdentity({ ...b, variables: ['b', 'a'] }))
})
test('elapsed display tolerates missing timestamps and future clock skew', () => {
  assert.equal(elapsedTime('invalid', 0), '计时待同步')
  assert.equal(elapsedTime('1970-01-01T00:01:00Z', 0), '0 秒')
  assert.equal(elapsedTime('1970-01-01T00:00:00Z', 67000), '1 分 07 秒')
})
