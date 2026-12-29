import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, LoaderCircle, RefreshCw, X } from 'lucide-react'
import { api, form, json } from './api'
import type { DeskProps, Project } from './types'

type Preview = {
  total: number
  profile: { name: string; kind: string; missing: number; unique: number }[]
  rows: (number | string | null)[][]
}
type Imported = { dataset: string; version: string; revision: number }

export default function QuickAnalysis({ project, study, update, notify, navigate, refresh }: DeskProps) {
  const input = useRef<HTMLInputElement>(null),
    dialog = useRef<HTMLDialogElement>(null)
  const generation = useRef(0),
    previewRequest = useRef<AbortController | null>(null)
  const requestId = useRef(''),
    locked = useRef(false),
    mounted = useRef(true)
  const [file, setFile] = useState<File>(),
    [candidate, setCandidate] = useState<Preview>()
  const [method, setMethod] = useState('pearson'),
    [revision, setRevision] = useState(-1)
  const [busy, setBusy] = useState(''),
    [issue, setIssue] = useState('')
  const [imported, setImported] = useState<Imported>(),
    [uncertain, setUncertain] = useState(false)
  const base = '/projects/' + project.id + '/studies/' + study.id
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      generation.current++
      previewRequest.current?.abort()
    }
  }, [])
  useEffect(() => {
    if (file) dialog.current?.showModal()
    else dialog.current?.close()
  }, [file])
  useEffect(() => {
    const detail = { projectId: project.id, source: 'quick:' + study.id, dirty: !!file }
    window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail }))
    return () => {
      window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail: { ...detail, dirty: false } }))
    }
  }, [file, project.id, study.id])
  function upload(source: File, rev: number) {
    const data = new FormData()
    data.set('file', source)
    data.set('revision', String(rev))
    return form(data)
  }
  function close() {
    if (locked.current) return
    generation.current++
    previewRequest.current?.abort()
    setFile(undefined)
    setCandidate(undefined)
    setBusy('')
    setIssue('')
    setImported(undefined)
  }
  async function preview(source: File) {
    if (locked.current) return
    void api('/compute/prepare', json({})).catch(() => {})
    const id = ++generation.current
    previewRequest.current?.abort()
    const controller = new AbortController()
    previewRequest.current = controller
    const rev = project.revision
    setFile(source)
    setBusy('preview')
    setIssue('')
    setCandidate(undefined)
    setImported(undefined)
    setUncertain(false)
    setRevision(rev)
    setMethod('pearson')
    requestId.current = crypto.randomUUID()
    try {
      const { preview: result } = await api<{ preview: Preview }>(base + '/import-preview', {
        ...upload(source, rev),
        signal: controller.signal,
      })
      if (!mounted.current || id !== generation.current) return
      if (
        result.profile.length !== 2 ||
        result.profile.some(
          (c) => c.kind !== 'number' || c.unique < 2 || /^(id|编号|被试编号|序号)$/i.test(c.name),
        )
      )
        throw new Error(
          '快捷相关需要两列有变化的数值。多列、编号、特殊缺失或需要计分时，请从「数据与计分」导入。',
        )
      setCandidate(result)
    } catch (error) {
      if (mounted.current && id === generation.current && !controller.signal.aborted)
        setIssue((error as Error).message)
    } finally {
      if (mounted.current && id === generation.current) setBusy('')
    }
  }
  async function submit() {
    if (!file || !candidate || locked.current || uncertain || (!imported && revision !== project.revision))
      return
    locked.current = true
    setIssue('')
    let target = imported
    try {
      if (!target) {
        setBusy('import')
        const before = new Set(study.datasets.map((d) => d.id))
        let saved: Project
        try {
          saved = await api<Project>(base + '/import', {
            ...upload(file, revision),
            signal: AbortSignal.timeout(30000),
          })
        } catch (error) {
          setUncertain(true)
          throw new Error(
            '导入未获确认，请先到「数据与计分」核对数据集，避免重复导入。' + (error as Error).message,
          )
        }
        update(saved)
        const ownStudy = saved.studies.find((s) => s.id === study.id),
          data = ownStudy?.datasets.find((d) => !before.has(d.id))
        if (!data) {
          setUncertain(true)
          throw new Error('无法确定新导入的数据集，请到数据工作区核对。')
        }
        target = { dataset: data.id, version: data.active_version_id, revision: saved.revision }
        setImported(target)
      } else {
        const latest = await api<Project>('/projects/' + project.id, { signal: AbortSignal.timeout(12000) })
        target = { ...target, revision: latest.revision }
      }
      setBusy('run')
      const next = await api<Project>(
        base + '/runs',
        json({
          revision: target.revision,
          dataset_id: target.dataset,
          version_id: target.version,
          request_id: requestId.current,
          plan: {
            method,
            variables: candidate.profile.map((c) => c.name),
            groups: [],
            options: { missing_strategy: 'listwise', confidence: 0.95 },
          },
        }),
      )
      update(next)
      setFile(undefined)
      navigate('analysis')
      notify('两列数据已导入，相关分析已提交。')
    } catch (error) {
      if (mounted.current) setIssue((error as Error).message)
    } finally {
      locked.current = false
      if (mounted.current) setBusy('')
    }
  }
  const changed = !imported && revision !== project.revision
  return (
    <>
      <input
        type="file"
        ref={input}
        hidden
        accept=".csv"
        aria-label="快捷相关 CSV 文件"
        onChange={(e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (f) void preview(f)
        }}
      />
      <button className="btn" onClick={() => input.current?.click()}>
        两列 CSV 快捷相关
      </button>
      {file &&
        createPortal(
          <dialog
            ref={dialog}
            className="desk-dialog quick-dialog"
            aria-labelledby={'quick-title-' + study.id}
            onCancel={(e) => {
              e.preventDefault()
              close()
            }}
          >
            <div className="dialog-heading">
              <h2 id={'quick-title-' + study.id}>两列数据的相关分析</h2>
              <button
                className="icon-btn"
                disabled={!!busy && busy !== 'preview'}
                aria-label="关闭快捷相关"
                onClick={close}
              >
                <X size={18} />
              </button>
            </div>
            <div className="stack">
              <p className="muted">
                {file.name} · 导入到「{study.name}」的独立数据集，已有数据保留。
              </p>
              {busy && (
                <p className="quick-progress" role="status">
                  <LoaderCircle size={16} className="spin" />
                  {busy === 'preview'
                    ? '正在预览文件…'
                    : busy === 'import'
                      ? '正在保存独立数据集…'
                      : '正在提交分析…'}
                </p>
              )}
              {issue && (
                <div className="quick-issue" role="alert">
                  {issue}
                  {imported && <p>数据已保存。可用同一个请求继续提交分析，不会重复导入数据。</p>}
                </div>
              )}
              {candidate && (
                <>
                  <p className="quick-scope">{candidate.total} 行 · 仅使用两列都有值的记录 · 95% 置信区间</p>
                  <div className="quick-table">
                    <table>
                      <thead>
                        <tr>
                          {candidate.profile.map((c) => (
                            <th key={c.name}>
                              {c.name}
                              <small>缺失 {c.missing} 个</small>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {candidate.rows.slice(0, 3).map((row, i) => (
                          <tr key={i}>
                            {row.map((c, j) => (
                              <td key={j}>{c ?? '—'}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <label className="field">
                    方法
                    <select
                      value={method}
                      disabled={!!imported || !!busy}
                      onChange={(e) => setMethod(e.target.value)}
                    >
                      <option value="pearson">Pearson · 连续变量的线性关系</option>
                      <option value="spearman">Spearman · 等级或单调关系</option>
                    </select>
                  </label>
                </>
              )}
              {candidate && changed && !uncertain && (
                <div className="quick-issue" role="alert">
                  项目已变更，请重新核对文件。
                  <button className="btn small" disabled={!!busy} onClick={() => void preview(file)}>
                    <RefreshCw size={14} />
                    重新核对
                  </button>
                </div>
              )}
              <div className="dialog-actions">
                <button className="btn" disabled={!!busy && busy !== 'preview'} onClick={close}>
                  取消
                </button>
                {(issue && !imported) || uncertain ? (
                  <button
                    className="btn"
                    disabled={!!busy}
                    onClick={() => {
                      close()
                      void refresh().catch((error) => notify((error as Error).message, 'error'))
                      navigate('data')
                    }}
                  >
                    前往数据与计分
                    <ArrowRight size={15} />
                  </button>
                ) : (
                  <button
                    className="btn primary"
                    disabled={!candidate || !!busy || uncertain || changed}
                    onClick={() => void submit()}
                  >
                    {busy ? '处理中…' : imported ? '继续提交分析' : '确认导入并运行'}
                  </button>
                )}
              </div>
            </div>
          </dialog>,
          document.body,
        )}
    </>
  )
}
