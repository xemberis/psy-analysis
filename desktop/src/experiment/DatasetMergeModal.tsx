import { useState } from 'react'
import { ArrowLeft, Check, GitMerge } from 'lucide-react'
import { api, json } from '../api'
import type { Dataset, Project, Study } from '../types'
import './experiment.css'

interface MergePreviewResp {
  stats: {
    left_dataset: string
    right_dataset: string
    matched_n: number
    left_only_n: number
    right_only_n: number
    left_duplicates: number
    right_duplicates: number
    output_rows: number
  }
  preview: { columns: string[]; rows: unknown[][]; total: number }
}

export interface DatasetMergeModalProps {
  project: Project
  study: Study
  update: (next: Project) => void
  notify: (message: string, kind?: 'ok' | 'error') => void
  onClose: () => void
}

function defaultKey(ds?: Dataset): string {
  const cols = ds?.versions.find((v) => v.id === ds.active_version_id)?.columns || []
  for (const cand of ['participant_id', 'subject_id', 'subject', '编号', 'id']) {
    if (cols.includes(cand)) return cand
  }
  return cols[0] || ''
}

export default function DatasetMergeModal({
  project,
  study,
  update,
  notify,
  onClose,
}: DatasetMergeModalProps) {
  const list = study.datasets
  const [leftId, setLeftId] = useState(list[0]?.id || '')
  const [rightId, setRightId] = useState(list[1]?.id || '')
  const leftDs = list.find((d) => d.id === leftId)
  const rightDs = list.find((d) => d.id === rightId)
  const leftCols = leftDs?.versions.find((v) => v.id === leftDs.active_version_id)?.columns || []
  const rightCols = rightDs?.versions.find((v) => v.id === rightDs.active_version_id)?.columns || []

  const [leftKey, setLeftKey] = useState(() => defaultKey(list[0]))
  const [rightKey, setRightKey] = useState(() => defaultKey(list[1]))
  const [how, setHow] = useState<'inner' | 'left' | 'outer'>('inner')
  const [dupPolicy, setDupPolicy] = useState<'error' | 'first' | 'last'>('error')
  const [name, setName] = useState('')
  const [preview, setPreview] = useState<MergePreviewResp | null>(null)
  const [busy, setBusy] = useState(false)

  const base = `/projects/${project.id}/studies/${study.id}/datasets`

  const payload = {
    revision: project.revision,
    left_dataset_id: leftId,
    right_dataset_id: rightId,
    left_key: leftKey,
    right_key: rightKey,
    how,
    duplicate_policy: dupPolicy,
    name,
  }

  const runPreview = async () => {
    setBusy(true)
    try {
      const res = await api<MergePreviewResp>(`${base}/merge-preview`, json(payload))
      setPreview(res)
    } catch (err) {
      notify(err instanceof Error ? err.message : '合并预览失败', 'error')
      setPreview(null)
    } finally {
      setBusy(false)
    }
  }

  const commit = async () => {
    setBusy(true)
    try {
      const next = await api<Project>(`${base}/merge`, json(payload))
      update(next)
      notify('已按匿名编号合并为新的联合分析数据集（原数据完整保留）')
      onClose()
    } catch (err) {
      notify(err instanceof Error ? err.message : '合并失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="exp-studio-backdrop" role="dialog" aria-modal="true" aria-label="按匿名编号合并研究数据表">
      <header className="exp-studio-bar">
        <div className="row">
          <button type="button" className="btn ghost" onClick={onClose}>
            <ArrowLeft size={16} />
            返回数据工作区
          </button>
          <strong>
            <GitMerge size={15} /> 按匿名编号合并研究数据表（问卷 + 实验联合分析）
          </strong>
        </div>
        <div className="row">
          <button type="button" className="btn" disabled={busy || !leftId || !rightId} onClick={() => void runPreview()}>
            预览匹配率
          </button>
          <button type="button" className="btn primary" disabled={busy || !leftId || !rightId} onClick={() => void commit()}>
            <Check size={15} />
            确认生成联合表
          </button>
        </div>
      </header>
      <div className="exp-pilot-report stack">
        <div className="panel stack">
          <div className="exp-grid-2">
            <label className="field">
              左表（例如问卷量表总分表）
              <select
                value={leftId}
                onChange={(e) => {
                  const id = e.target.value
                  setLeftId(id)
                  setLeftKey(defaultKey(list.find((d) => d.id === id)))
                  setPreview(null)
                }}
              >
                {list.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              右表（例如实验汇总宽表）
              <select
                value={rightId}
                onChange={(e) => {
                  const id = e.target.value
                  setRightId(id)
                  setRightKey(defaultKey(list.find((d) => d.id === id)))
                  setPreview(null)
                }}
              >
                {list.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="exp-grid-2">
            <label className="field">
              左表匿名编号列
              <select value={leftKey} onChange={(e) => { setLeftKey(e.target.value); setPreview(null) }}>
                {leftCols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
            <label className="field">
              右表匿名编号列
              <select value={rightKey} onChange={(e) => { setRightKey(e.target.value); setPreview(null) }}>
                {rightCols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
          </div>
          <div className="exp-grid-3">
            <label className="field">
              连接方式
              <select value={how} onChange={(e) => { setHow(e.target.value as 'inner' | 'left' | 'outer'); setPreview(null) }}>
                <option value="inner">仅保留双表均匹配的被试（Inner）</option>
                <option value="left">保留左表全部被试（Left）</option>
                <option value="outer">保留两表全部被试（Outer）</option>
              </select>
            </label>
            <label className="field">
              重复编号处理
              <select value={dupPolicy} onChange={(e) => { setDupPolicy(e.target.value as 'error' | 'first' | 'last'); setPreview(null) }}>
                <option value="error">发现重复编号时暂停提醒（推荐）</option>
                <option value="first">保留首条记录</option>
                <option value="last">保留末条记录</option>
              </select>
            </label>
            <label className="field">
              新联合数据集名称（可选）
              <input value={name} placeholder="留空自动命名" onChange={(e) => setName(e.target.value)} />
            </label>
          </div>
        </div>

        {preview && (
          <div className="panel stack">
            <h3>匹配预览结果</h3>
            <div className="exp-stat-strip" style={{ marginTop: 0 }}>
              <span>匹配成功<strong>{preview.stats.matched_n} 人</strong></span>
              <span>仅左表<strong>{preview.stats.left_only_n}</strong></span>
              <span>仅右表<strong>{preview.stats.right_only_n}</strong></span>
              <span>合并后行数<strong>{preview.stats.output_rows}</strong></span>
              <span>重复编号（左/右）<strong>{preview.stats.left_duplicates} / {preview.stats.right_duplicates}</strong></span>
            </div>
            <p className="muted" style={{ margin: 0, fontSize: 13 }}>
              输出列（{preview.preview.columns.length} 列）：{preview.preview.columns.join('、')}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
