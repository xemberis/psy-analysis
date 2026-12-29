import { useState } from 'react'
import { ArrowLeft, Layers, Save } from 'lucide-react'
import { api, json } from '../api'
import type { Project, Study } from '../types'
import './experiment.css'

export interface BundleBuilderProps {
  project: Project
  study: Study
  surveys: { id: string; title: string; version: string; items?: unknown[] }[]
  experiments: { id: string; title: string; version: string; paradigm?: string }[]
  update: (next: Project) => void
  notify: (message: string, kind?: 'ok' | 'error') => void
  onClose: () => void
}

export default function BundleBuilder({
  project,
  study,
  surveys,
  experiments,
  update,
  notify,
  onClose,
}: BundleBuilderProps) {
  const [title, setTitle] = useState(
    `${surveys[0]?.title || '问卷'} + ${experiments[0]?.title || '实验'} · 一包连测`,
  )
  const [surveyId, setSurveyId] = useState(surveys[0]?.id || '')
  const [expId, setExpId] = useState(experiments[0]?.id || '')
  const [instructions, setInstructions] = useState(
    '本次研究包含量表问卷与行为实验两部分，全程自动共用同一匿名编号。完成后将下载一份合并结果文件，请交回研究者。',
  )
  const [allowCustomPid, setAllowCustomPid] = useState(true)
  const [busy, setBusy] = useState(false)

  const save = async () => {
    setBusy(true)
    try {
      const next = await api<Project>(
        `/projects/${project.id}/studies/${study.id}/bundles`,
        json({
          revision: project.revision,
          title,
          survey_design_id: surveyId,
          experiment_design_id: expId,
          instructions,
          allow_custom_pid: allowCustomPid,
        }),
      )
      update(next)
      notify('一包连测已保存，可直接导出单个离线 HTML 给参与者连续完成')
      onClose()
    } catch (err) {
      notify(err instanceof Error ? err.message : '保存连测包失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="exp-studio-backdrop" role="dialog" aria-modal="true" aria-label="创建问卷与实验一包连测">
      <header className="exp-studio-bar">
        <div className="row">
          <button type="button" className="btn ghost" onClick={onClose}>
            <ArrowLeft size={16} />
            返回研究
          </button>
          <strong>
            <Layers size={15} /> 创建「问卷 + 行为实验」一包连测
          </strong>
        </div>
        <button
          type="button"
          className="btn primary"
          disabled={busy || !surveyId || !expId || !title.trim()}
          onClick={() => void save()}
        >
          <Save size={15} />
          {busy ? '正在保存…' : '保存连测包'}
        </button>
      </header>
      <div className="exp-pilot-report stack">
        <div className="panel stack">
          <p className="muted">
            参与者只需双击打开一个离线 HTML 文件，先做问卷再做行为实验，自动共用同一个匿名编号；结束后仅下载一份 JSON，回收时自动拆入问卷与实验两张表。
          </p>
          <label className="field">
            连测包名称
            <input value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} />
          </label>
          <div className="exp-grid-2">
            <label className="field">
              第 1 步：选择已保存的问卷
              <select value={surveyId} onChange={(e) => setSurveyId(e.target.value)}>
                {surveys.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.title}（{s.items?.length ?? 0} 题 · {s.version.slice(0, 6)}）
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              第 2 步：选择已保存的 jsPsych 实验
              <select value={expId} onChange={(e) => setExpId(e.target.value)}>
                {experiments.map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.title}（{e.paradigm} · {e.version.slice(0, 6)}）
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="field">
            连测开场说明
            <textarea rows={3} value={instructions} onChange={(e) => setInstructions(e.target.value)} />
          </label>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 14 }}>
            <input
              type="checkbox"
              checked={allowCustomPid}
              onChange={(e) => setAllowCustomPid(e.target.checked)}
            />
            允许输入或 URL 预设匿名研究编号（?pid=S001）
          </label>
        </div>
      </div>
    </div>
  )
}
