import { useState } from 'react'
import { Archive, Download } from 'lucide-react'
import { download, json } from './api'
import type { DeskProps, Meta } from './types'
import './legacy.css'

function record(value: unknown): Meta {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Meta) : {}
}

export default function LegacyArchive({ project, study, navigate, notify }: DeskProps) {
  const [saving, setSaving] = useState(false)
  const migration = record(project.migration)
  const source = record(study.legacy_workspace)
  if (!Object.keys(migration).length || !Object.keys(source).length) return null
  const wizard = record(source.undergrad_wizard_data)
  const originalPaper = record(source.paper_engine_state)
  const experiment = record(source.experiment_design)
  const originalSurvey = record(source.questionnaire_design)
  const notes = Array.isArray(migration.notes) ? migration.notes.filter((n) => typeof n === 'string') : []
  const missing = Array.isArray(project.legacy_literature_unmapped)
    ? project.legacy_literature_unmapped.length
    : 0
  const fields = [
    ['向导标题', wizard.title],
    ['研究问题', wizard.research_q || wizard.research_question],
    ['研究假设', wizard.hypothesis],
    ['原方法段落', wizard.method_text],
    ['原结果段落', wizard.result_text],
    ['原实验设计', experiment.title],
    ['实验类型', experiment.design_type_zh],
    ['原问卷名称', originalSurvey.title || originalSurvey.name],
    ['原论文标题', originalPaper.title_hint || originalPaper.topic],
  ].filter((item): item is [string, string] => typeof item[1] === 'string' && !!item[1].trim())
  async function save() {
    if (
      saving ||
      !window.confirm('旧项目原件可能含有逐行答卷、身份信息和未公开手稿。请仅保存到受控位置。继续下载？')
    )
      return
    setSaving(true)
    try {
      await download(
        '/projects/' + project.id + '/legacy-original',
        (r) =>
          project.name +
          '-旧项目原件.' +
          (r.headers.get('content-type')?.startsWith('application/zip') ? 'zip' : 'json'),
        json({ revision: project.revision }),
      )
    } catch (error) {
      notify((error as Error).message, 'error')
    } finally {
      setSaving(false)
    }
  }
  return (
    <details className="legacy-archive">
      <summary>
        <Archive size={17} aria-hidden />
        <strong>旧项目迁移记录</strong>
        <span>{missing ? missing + ' 条文献待核对' : '核对源稿与历史结果'}</span>
      </summary>
      <div className="legacy-body">
        <p>这里保留导入时的原文。编辑新版论文不会改写原件。旧版统计摘要需要核对变量后重新计算。</p>
        {notes.slice(2).map((note, i) => (
          <p key={i}>{note}</p>
        ))}
        {!!fields.length && (
          <dl>
            {fields.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        )}
        <div className="row">
          <button className="btn small primary" onClick={() => navigate('paper')}>
            继续编辑论文
          </button>
          <button className="btn small" onClick={() => navigate('design', 'protocol')}>
            核对研究方案
          </button>
          {!!study.runs.length && (
            <button className="btn small" onClick={() => navigate('analysis')}>
              查看历史分析
            </button>
          )}
          <button className="btn small" disabled={saving} onClick={save}>
            <Download size={15} />
            {saving ? '正在核验原件' : '下载旧项目原件'}
          </button>
        </div>
      </div>
    </details>
  )
}
