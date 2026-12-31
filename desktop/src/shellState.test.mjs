import test from 'node:test'
import assert from 'node:assert/strict'
import { atStudy, isExternalBatch, receiveProject, shouldPoll } from './shellState.ts'

test('external replacements do not inherit the experiment panel, including saved older branches', () => {
  const raw = { id: 'raw', summary: { source: 'local_collection' } }
  const wide = { id: 'wide', parent_id: 'raw', summary: { design_contract: {} } }
  const csv = { id: 'csv', parent_id: 'wide', summary: { kind: 'import', design_contract: {} } }
  const next = { id: 'new', parent_id: 'csv', summary: { design_contract: {} } }
  const ds = { versions: [raw, wide, csv, next] }
  assert.deepEqual(ds.versions.map((v) => isExternalBatch(ds, v)), [false, false, true, true])
})

function project(revision = 1) {
  return {
    id: 'A',
    revision,
    active_study_id: 'one',
    studies: [
      {
        id: 'one',
        active_dataset_id: 'raw',
        datasets: [
          { id: 'raw', active_version_id: 'v1', versions: [{ id: 'v1' }, { id: 'v2' }] },
          { id: 'other', active_version_id: 'x', versions: [{ id: 'x' }] },
        ],
        runs: [],
      },
      { id: 'two', active_dataset_id: null, datasets: [], runs: [] },
    ],
    paper: { sections: { discussion: '保留手写内容' } },
  }
}

test('browsing a study only changes the window cursor and does not clone the document', () => {
  const saved = project(7)
  const window = atStudy(saved, 'two')
  assert.equal(window.active_study_id, 'two')
  assert.equal(saved.active_study_id, 'one')
  assert.equal(window.revision, saved.revision)
  assert.equal(window.studies, saved.studies)
  assert.equal(atStudy(window, 'missing'), window)
  const updated = atStudy(receiveProject(window, project(8)), window.active_study_id)
  assert.equal(updated.revision, 8)
  assert.equal(updated.active_study_id, 'two')
})
test('late response cannot replace a newer local project', () => {
  const current = project(5)
  assert.equal(receiveProject(current, project(4), true), current)
  assert.equal(receiveProject(current, project(4)), current)
})
test('another window cannot move current research, dataset or version during polling', () => {
  const current = project()
  const other = project(2)
  other.active_study_id = 'two'
  other.studies[0].active_dataset_id = 'other'
  other.studies[0].datasets[0].active_version_id = 'v2'
  other.studies[0].runs.push({ id: 'new-result' })
  const result = receiveProject(current, other, true)
  assert.equal(result.active_study_id, 'one')
  assert.equal(result.studies[0].active_dataset_id, 'raw')
  assert.equal(result.studies[0].datasets[0].active_version_id, 'v1')
  assert.equal(result.studies[0].runs[0].id, 'new-result')
  assert.equal(other.active_study_id, 'two')
  assert.equal(result.paper.sections.discussion, '保留手写内容')
})
test('explicit navigation and successful imports accept new cursor', () => {
  const next = project(2)
  next.active_study_id = 'two'
  assert.equal(receiveProject(project(), next).active_study_id, 'two')
})
test('unchanged passive snapshot preserves referential identity', () => {
  const current = project()
  assert.equal(receiveProject(current, project(), true), current)
})
test('polling backs off for idle, hidden and disconnected workspaces', () => {
  assert.equal(shouldPoll(249, 0, true, true), false)
  assert.equal(shouldPoll(250, 0, true, true), true)
  assert.equal(shouldPoll(1500, 0, true, true), true)
  assert.equal(shouldPoll(1500, 0, false, true), false)
  assert.equal(shouldPoll(1500, 0, true, false), false)
  assert.equal(shouldPoll(1500, 0, true, true, 1), false)
  assert.equal(shouldPoll(31000, 0, false, false, 3), true)
})
