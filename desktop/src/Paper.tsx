import { useEffect, useState } from 'react'
import {
  AlertCircle,
  ArrowRight,
  Check,
  Download,
  FileText,
  Plus,
  Save,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react'
import type { DeskProps, Project, Run, RunResult } from './types'
import { api, download, json } from './api'
import './paper.css'

interface Provenance {
  dataset_name: string
  chain_complete: boolean
  chain: {
    version_id: string
    rows?: number
    steps: { step?: string; excluded?: number; remaining?: number }[]
  }[]
  sharing_note: string
}
type RefRun = Run & {
  study_name: string
  citation_role?: 'primary' | 'supplementary'
  provenance?: Provenance
}
interface ResearchFigure {
  title: string
  source: string
  note: string
  data_url: string | null
  filename?: string
  historical?: boolean
}
interface Status {
  refs: RefRun[]
  issues: { id: string; reason: string }[]
  review_required: boolean
  drafted: boolean
  can_export: boolean
  synthetic_blocked?: boolean
  missing_citations: string[]
  available_runs: RefRun[]
}
const labels: Record<string, string> = {
  introduction: '引言与研究问题',
  methods: '研究方法',
  results: '研究结果',
  discussion: '总讨论',
  limitations: '局限与后续研究',
}
function cells(value: unknown, precise: boolean) {
  if (value == null) return '—'
  if (precise || typeof value !== 'number' || Number.isInteger(value)) return String(value)
  const rounded = Number(value.toFixed(3))
  // Keep a small nonzero value or a near-perfect association distinguishable.
  if (rounded === 0) return value.toExponential(3)
  if (Math.abs(rounded) === 1 && Math.abs(value) < 1) return String(value)
  return String(rounded)
}
function sampleScope(result: RunResult | null | undefined) {
  if (!result) return '计数待核对'
  const bounds = result.n_range
  const range =
    Array.isArray(bounds) &&
    bounds.length === 2 &&
    bounds.every((v) => typeof v === 'number' && Number.isFinite(v))
      ? bounds
      : null
  const n = range ? (range[0] === range[1] ? String(range[0]) : range.join('–')) : String(result.n ?? '—')
  const raw = typeof result.unit === 'string' ? result.unit : '个有效观测'
  return (
    n +
    ' ' +
    (raw === '频数记录' ? '条频数记录' : raw) +
    (range && range[0] !== range[1] ? ' · 逐变量或配对计数' : '')
  )
}
function savedDraft(id: string) {
  try {
    const raw = sessionStorage.getItem('psy-paper-draft-' + id)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

export default function Paper({ project, update, notify, navigate, openRun }: DeskProps) {
  const [title, setTitle] = useState(project.paper.title || project.name)
  const [scope, setScope] = useState('project')
  const [role, setRole] = useState<'primary' | 'supplementary'>('primary')
  const [visuals, setVisuals] = useState<Record<string, ResearchFigure[]>>({})
  const [precise, setPrecise] = useState(false)
  const [suggestion, setSuggestion] = useState<{ revision: number; sections: Record<string, string> } | null>(
    null,
  )
  const [previous, setPrevious] = useState<Record<string, string>>({})
  const [sections, setSections] = useState<Record<string, string>>({ ...project.paper.sections })
  const [style, setStyle] = useState(String(project.paper.reference_style || 'apa7'))
  const [loadedProject, setLoadedProject] = useState(project.id)
  const [tab, setTab] = useState('results'),
    [status, setStatus] = useState<Status | null>(null)
  const [selected, setSelected] = useState(''),
    [replace, setReplace] = useState(''),
    [busy, setBusy] = useState(''),
    [dirty, setDirty] = useState(false)
  const base = `/projects/${project.id}`
  useEffect(() => {
    const d = savedDraft(project.id)
    const valid =
      d &&
      typeof d.title === 'string' &&
      d.sections &&
      typeof d.sections === 'object' &&
      Object.values(d.sections).every((v) => typeof v === 'string')
    setTitle(valid ? d.title : project.paper.title || project.name)
    setSections(valid ? d.sections : { ...project.paper.sections })
    setStyle(valid ? d.style : String(project.paper.reference_style || 'apa7'))
    setDirty(Boolean(valid))
    setTab('results')
    setScope('project')
    setVisuals({})
    setLoadedProject(project.id)
  }, [project.id])
  useEffect(() => {
    if (dirty && loadedProject === project.id) {
      try {
        sessionStorage.setItem('psy-paper-draft-' + project.id, JSON.stringify({ title, sections, style }))
      } catch {}
    }
  }, [title, sections, style, dirty, project.id, loadedProject])
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (dirty) e.preventDefault()
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', { detail: { projectId: project.id, source: 'paper', dirty } }),
    )
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, source: 'paper', dirty: false },
        }),
      )
    }
  }, [dirty, project.id])
  useEffect(() => {
    let current = true
    api<Status>(`${base}/paper/status`)
      .then((v) => {
        if (current) setStatus(v)
      })
      .catch((e) => notify(String(e.message || e), 'error'))
    return () => {
      current = false
    }
  }, [project.id, project.revision])
  const edit = (value: string) => {
    setSections((s) => ({ ...s, [tab]: value }))
    setDirty(true)
  }
  async function mutate(path: string, body: Record<string, unknown> = {}) {
    return api<Project>(`${base}${path}`, json({ revision: project.revision, ...body }))
  }
  async function action(name: string, fn: () => Promise<void>) {
    setBusy(name)
    try {
      await fn()
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusy('')
    }
  }
  const save = () =>
    action('save', async () => {
      const p = await mutate('/paper/save', { title, sections, reference_style: style })
      update(p)
      setDirty(false)
      setPrevious({})
      setSuggestion(null)
      try {
        sessionStorage.removeItem('psy-paper-draft-' + project.id)
      } catch {}
      notify('手稿已保存')
    })
  const draft = () =>
    action('draft', async () => {
      if (dirty) throw Error('请先保存手稿，再补充空白段落。')
      const p = await mutate('/paper/draft')
      update(p)
      setSections({ ...p.paper.sections })
      if (p.studies.length > 1) {
        const first = p.studies.find((s) => p.paper.sections[`study:${s.id}:results`]?.trim())
        if (first) {
          setScope(first.id)
          setTab(`study:${first.id}:results`)
        }
      }
      notify('已补充空白的方法与结果段落，原有文字保持完整')
    })
  const add = () =>
    action('ref', async () => {
      if (!selected) throw Error('请选择分析记录')
      const p = await mutate('/paper/refs', {
        run_id: selected,
        action: replace ? 'replace' : 'add',
        replace_id: replace,
        role,
      })
      update(p)
      setSelected('')
      setReplace('')
      notify('论文引用已更新，请核对受影响的文字')
    })
  const acknowledge = () =>
    action('ack', async () => {
      if (dirty) throw Error('请先保存当前编辑')
      update(await mutate('/paper/ack'))
      notify('已记录本次核对')
    })
  const available = status?.available_runs.filter((r) => r.status === 'success' && !r.stale) || []
  const selectedRun = available.find((r) => r.id === selected)
  const replaced = status?.refs.find((r) => r.id === replace)
  const chapterPart = tab.startsWith('study:') ? tab.split(':').at(-1) || 'results' : tab
  const order =
    scope === 'project'
      ? [
          ...new Set([
            ...Object.keys(labels),
            ...Object.keys(sections).filter((k) => !k.startsWith('study:')),
          ]),
        ]
      : ['methods', 'results', 'discussion'].map((k) => `study:${scope}:${k}`)
  const tabLabel = (key: string) =>
    key.startsWith('study:')
      ? { methods: '研究方法', results: '研究结果', discussion: '研究讨论' }[
          key.split(':').at(-1) as 'methods' | 'results' | 'discussion'
        ] || key
      : labels[key] || key
  const loadFigures = (run: RefRun) =>
    action('figure', async () => {
      const data = await api<ResearchFigure[]>(`${base}/runs/${run.id}/figures`)
      setVisuals((old) => ({ ...old, [run.id]: data }))
      if (!data.length) notify('此结果没有可生成的聚合图形，完整数值保留在结果表中')
    })
  const suggest = () =>
    action('suggest', async () => {
      setSuggestion(
        await api<{ revision: number; sections: Record<string, string> }>(base + '/paper/suggestions'),
      )
    })
  const replacement = suggestion?.revision === project.revision ? suggestion.sections[tab] : null
  function replaceDraft() {
    if (!replacement) return
    setPrevious((p) => ({ ...p, [tab]: sections[tab] ?? '' }))
    edit(replacement)
  }
  return (
    <div className="paper-page">
      <header className="page-heading">
        <div>
          <h1>把发现连成完整的研究。</h1>
          <p>每项结果有明确来源。更新数字时，保留你已经写下的思考。</p>
        </div>
        <span className={`pill ${dirty ? 'paper-amber' : ''}`}>
          <FileText size={14} />
          {dirty ? '有未保存编辑' : '本地手稿'}
        </span>
      </header>
      <section className="paper-layout">
        <div className="paper-editor panel">
          <div className="row paper-editor-head">
            <div>
              <h2>共同论文</h2>
            </div>
            <button className="btn primary" onClick={save} disabled={!!busy}>
              <Save size={16} />
              {busy === 'save' ? '保存中…' : '保存手稿'}
            </button>
          </div>
          <label className="field">
            <span>写作章节</span>
            <select
              value={scope}
              onChange={(e) => {
                const id = e.target.value
                setScope(id)
                setTab(id === 'project' ? 'introduction' : `study:${id}:methods`)
              }}
            >
              <option value="project">整篇论文 · 引言与总讨论</option>
              {project.studies.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name} · 独立方法与结果
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>论文标题</span>
            <input
              disabled={busy === 'save' || busy === 'draft'}
              value={title}
              onChange={(e) => {
                setTitle(e.target.value)
                setDirty(true)
              }}
              placeholder="为研究写下一个明确的标题"
              maxLength={500}
            />
          </label>
          <div className="paper-tabs" role="tablist" aria-label="论文段落">
            {order.map((k) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={tab === k}
                className={tab === k ? 'active' : ''}
                onClick={() => setTab(k)}
              >
                {tabLabel(k)}
                {sections[k]?.trim() && <span className="paper-dot" />}
              </button>
            ))}
          </div>
          <label className="paper-writing">
            <span className="sr-only">{tabLabel(tab)}</span>
            <textarea
              readOnly={busy === 'save' || busy === 'draft'}
              value={sections[tab] || ''}
              onChange={(e) => edit(e.target.value)}
              placeholder={
                chapterPart === 'results'
                  ? '选择右侧的分析记录后，可以补充空白结果段落。手动编辑的文字会完整保留。'
                  : '写下这一部分的内容。文献标记可从文献与选题工作区复制。'
              }
              spellCheck={false}
            />
          </label>
          <div className="paper-editor-foot row">
            <span className="muted">
              {(sections[tab] || '').length.toLocaleString()} 字符 ·{' '}
              {dirty ? '编辑暂存于当前浏览器，请保存到项目' : '自动生成仅补空段落'}
            </span>
            <button className="btn ghost" disabled={!!busy} onClick={draft}>
              <Sparkles size={16} />
              补充方法与结果
            </button>
          </div>
          {['methods', 'results'].includes(chapterPart) && !!status?.refs.length && (
            <div className="stack">
              <div className="row">
                <button className="btn" disabled={!!busy || !!status?.issues.length} onClick={suggest}>
                  对照当前引用
                </button>
                {tab in previous && (
                  <button
                    className="btn"
                    disabled={!!busy}
                    onClick={() => {
                      edit(previous[tab])
                      setPrevious((old) => {
                        const n = { ...old }
                        delete n[tab]
                        return n
                      })
                    }}
                  >
                    撤回本段替换
                  </button>
                )}
              </div>
              {replacement && (
                <section className="draft-compare">
                  <h3>
                    {replacement === sections[tab]
                      ? '本段与当前引用生成的文字一致'
                      : '根据当前引用生成的建议'}
                  </h3>
                  {replacement !== sections[tab] && (
                    <>
                      <p>上方是你的手稿。替换会移除本段原有文字，保存前可以撤回。</p>
                      <pre>{replacement}</pre>
                      <button className="btn" disabled={!!busy} onClick={replaceDraft}>
                        替换当前段落草稿
                      </button>
                    </>
                  )}
                  <button className="btn ghost" onClick={() => setSuggestion(null)}>
                    收起对照
                  </button>
                </section>
              )}
            </div>
          )}
        </div>
        <aside className="paper-side stack">
          <section className="panel paper-check">
            <div className="row">
              <h2>交付前核对</h2>
              <ShieldCheck size={20} />
            </div>
            {status?.synthetic_blocked && (
              <p className="paper-warning" role="alert">
                引用或手稿含合成演练数据。可预览草稿，正式导出前请移除演练结果并用真实数据重新核对。
              </p>
            )}
            <div className="paper-check-row">
              <span>手稿保存</span>
              <b className={dirty ? 'paper-amber' : ''}>{dirty ? '待保存' : '已保存'}</b>
            </div>
            <div className="paper-check-row">
              <span>采用的分析</span>
              <b>{status?.refs.length || 0} 组</b>
            </div>
            <div className="paper-check-row">
              <span>数据版本</span>
              <b className={status?.issues.length ? 'paper-amber' : ''}>
                {status?.issues.length ? '需要处理' : '引用一致'}
              </b>
            </div>
            <div className="paper-check-row">
              <span>分析与文献复核</span>
              <b className={status?.review_required ? 'paper-amber' : ''}>
                {status?.review_required ? '待核对' : '已核对'}
              </b>
            </div>
            {!!status?.missing_citations.length && (
              <p className="paper-warning">
                有 {status.missing_citations.length} 条正文文献标记未找到，请核对文献库。
              </p>
            )}
            {status?.issues.map((i) => (
              <div key={i.id} className="paper-warning">
                <AlertCircle size={15} />
                <span>{i.reason}</span>
              </div>
            ))}
            {status?.review_required && (
              <>
                <p className="muted">请对照下方结果表，核对手稿中的数字和解释。确认后可以导出。</p>
                <button
                  className="btn"
                  disabled={!!busy || dirty || !!status.issues.length || !!status.missing_citations.length}
                  onClick={acknowledge}
                >
                  <Check size={16} />
                  已核对手稿与当前引用
                </button>
              </>
            )}
          </section>
          <section className="panel">
            <div className="row">
              <h2>导出研究成果</h2>
              <Download size={18} />
            </div>
            <p className="muted">交付包包含论文、结果表、参数与复现脚本。原始答卷保持在项目内。</p>
            <label className="field">
              <span>参考文献体例</span>
              <select
                value={style}
                onChange={(e) => {
                  setStyle(e.target.value)
                  setDirty(true)
                }}
              >
                <option value="apa7">APA 7</option>
                <option value="gbt7714">GB/T 7714</option>
              </select>
            </label>
            <div className="paper-export-grid">
              {[
                ['docx', 'Word 论文'],
                ['zip', '研究交付包'],
                ['markdown', 'Markdown'],
                ['html', '网页预览'],
              ].map(([fmt, label]) => (
                <button
                  key={fmt}
                  className="btn"
                  disabled={!!busy || dirty || !status?.can_export}
                  onClick={() =>
                    action('export', async () => {
                      await download(
                        `${base}/exports/${fmt}`,
                        fmt === 'zip'
                          ? 'research-deliverable.zip'
                          : `manuscript.${fmt === 'markdown' ? 'md' : fmt}`,
                        json({ revision: project.revision }),
                      )
                      notify('研究成果已导出')
                    })
                  }
                >
                  <Download size={15} />
                  {label}
                </button>
              ))}
            </div>
            {!status?.drafted && <p className="muted">保存手稿并确认分析引用后，可用导出。</p>}
          </section>
        </aside>
      </section>
      <section className="panel paper-sources">
        <div className="section-heading">
          <div>
            <h2>论文采用的分析</h2>
          </div>
          <button className="btn ghost" onClick={() => navigate('analysis')}>
            前往统计工作区
            <ArrowRight size={16} />
          </button>
        </div>
        <div className="paper-ref-form">
          <label className="field">
            <span>选择成功分析</span>
            <select value={selected} onChange={(e) => setSelected(e.target.value)}>
              <option value="">按研究与运行时间选择</option>
              {available.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.study_name} · {r.result?.title || r.plan.method} ·{' '}
                  {new Date(r.created_at).toLocaleString('zh-CN')}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>采用方式</span>
            <select value={replace} onChange={(e) => setReplace(e.target.value)}>
              <option value="">保留现有，添加为补充分析</option>
              {status?.refs.map((r) => (
                <option key={r.id} value={r.id}>
                  替换 {r.study_name} · {r.result?.title || r.plan.method} · {r.id.slice(0, 8)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>分析角色</span>
            <select value={role} onChange={(e) => setRole(e.target.value as 'primary' | 'supplementary')}>
              <option value="primary">主要分析</option>
              <option value="supplementary">补充分析</option>
            </select>
          </label>
          <button className="btn" onClick={add} disabled={!!busy || !selected}>
            <Plus size={16} />
            {replace ? '替换引用' : '加入论文'}
          </button>
        </div>
        {selectedRun && (
          <div className="paper-compare">
            <div>
              <span className="eyebrow">拟采用</span>
              <h3>
                {selectedRun.study_name} · {selectedRun.result?.title}
              </h3>
              <p>{sampleScope(selectedRun.result)}</p>
              <p>{selectedRun.result?.summary}</p>
            </div>
            {replaced && (
              <div>
                <span className="eyebrow">当前引用</span>
                <h3>
                  {replaced.study_name} · {replaced.result?.title}
                </h3>
                <p>{sampleScope(replaced.result)}</p>
                <p>{replaced.result?.summary}</p>
              </div>
            )}
          </div>
        )}
        {!status?.refs.length && (
          <div className="paper-empty">
            <FileText size={30} />
            <h3>从一项分析开始写作</h3>
            <p>同一方法的不同模型可以分别保留，每项研究的结果都有独立来源。</p>
          </div>
        )}
        {status?.refs.some((run) =>
          run.result?.tables.some((table) =>
            table.rows.some((row) => row.some((v) => cells(v, false) !== cells(v, true))),
          ),
        ) && (
          <button className="btn ghost" aria-pressed={precise} onClick={() => setPrecise(!precise)}>
            {precise ? '简洁显示' : '显示记录精度'}
          </button>
        )}
        {status?.refs.map((run) => (
          <article className="paper-run" key={run.id}>
            <div className="row">
              <div>
                <span className="eyebrow">{run.study_name}</span>
                <h3>{run.result?.title || run.plan.method}</h3>
                <p className="muted">
                  {new Date(run.created_at).toLocaleString('zh-CN')} · 数据版本 {run.version_id.slice(0, 8)} ·{' '}
                  {sampleScope(run.result)}
                </p>
              </div>
              <div className="row">
                <label className="paper-role-label">
                  <span className="sr-only">{run.result?.title}的分析角色</span>
                  <select
                    value={run.citation_role || 'supplementary'}
                    disabled={!!busy}
                    onChange={(e) => {
                      const next = e.target.value
                      void action('role', async () => {
                        update(await mutate('/paper/refs', { run_id: run.id, action: 'role', role: next }))
                        notify('分析角色已更新，请复核对应章节')
                      })
                    }}
                  >
                    <option value="primary">主要分析</option>
                    <option value="supplementary">补充分析</option>
                  </select>
                </label>
                <span className={`pill ${run.stale ? 'paper-amber' : ''}`}>
                  {run.stale ? '版本已变化' : '有效结果'}
                </span>
                <button className="btn ghost" onClick={() => openRun?.(run)}>
                  查看来源
                </button>
                <button
                  className="btn ghost"
                  disabled={!!busy}
                  aria-label={`移除${run.result?.title || run.plan.method}引用`}
                  onClick={() =>
                    action('remove', async () => {
                      update(await mutate('/paper/refs', { run_id: run.id, action: 'remove' }))
                      notify('已移除论文引用，分析记录仍保留')
                    })
                  }
                >
                  <Trash2 size={16} />
                </button>
              </div>
            </div>
            {run.result?.summary && <p>{run.result.summary}</p>}
            {run.provenance && (
              <details className="paper-provenance">
                <summary>分析版本与处理链 · {run.provenance.dataset_name}</summary>
                {!run.provenance.chain_complete && (
                  <p className="paper-warning">历史处理链不完整，仅显示已经保存的记录。</p>
                )}
                <ol>
                  {run.provenance.chain.map((item, index) => (
                    <li key={item.version_id}>
                      <div>
                        <b>版本 {index + 1}</b>
                        <code>{item.version_id}</code>
                        <span>{item.rows ?? '—'} 行</span>
                      </div>
                      {item.steps.length > 0 && (
                        <ul>
                          {item.steps.map((s, i) => (
                            <li key={i}>
                              {s.step || '处理步骤'}
                              {s.excluded !== undefined ? ` · 排除 ${s.excluded}` : ''}
                              {s.remaining !== undefined ? ` · 剩余 ${s.remaining}` : ''}
                            </li>
                          ))}
                        </ul>
                      )}
                    </li>
                  ))}
                </ol>
                <p className="muted">{run.provenance.sharing_note}</p>
              </details>
            )}
            <div className="row paper-figure-actions">
              <button className="btn ghost" disabled={!!busy} onClick={() => loadFigures(run)}>
                查看结果图形
              </button>
              <span className="muted">图形仅使用已保存的汇总结果</span>
            </div>
            {visuals[run.id]?.map((f, i) => (
              <figure key={i} className="paper-inline-figure">
                <figcaption>{f.title}</figcaption>
                {f.data_url && <img src={f.data_url} alt={f.title} />}
                <p>{f.note}</p>
                <small>
                  {f.source}
                  {run.stale ? ' 当前数据版本已变化，此图为历史结果。' : ''}
                </small>
              </figure>
            ))}
            {run.result?.tables.map((t, i) => (
              <div className="paper-result-table" key={i}>
                <h4>{t.title}</h4>
                <div className="paper-table-scroll">
                  <table>
                    <thead>
                      <tr>
                        {t.columns.map((c, j) => (
                          <th key={j}>{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {t.rows.map((row, k) => (
                        <tr key={k}>
                          {row.map((v, j) => (
                            <td key={j} title={v == null ? undefined : String(v)}>
                              {cells(v, precise)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </article>
        ))}
      </section>
    </div>
  )
}
