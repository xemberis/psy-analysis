import { useEffect, useRef, useState } from 'react'
import {
  BookMarked,
  Check,
  Copy,
  Download,
  ExternalLink,
  FileUp,
  Plus,
  Save,
  Search,
  Trash2,
  X,
} from 'lucide-react'
import type { DeskProps, Project } from './types'
import { api, download, json } from './api'
import './paper.css'
import './literature-review.css'

interface Entry {
  id: string
  title: string
  authors: string[]
  year: string
  journal: string
  doi: string
  url: string
  abstract: string
  evidence: string
  locator: string
  note: string
  key: string
  source_level: string
  verified: boolean
  formatted?: string
  [key: string]: unknown
}
interface ReviewMatch {
  source: 'library' | 'incoming'
  position: number | null
  id: string
  title: string
  year: string
  authors: string[]
  doi: string
  reason: string
  journal?: string
  volume?: string
  issue?: string
  pages?: string
  has_evidence: boolean
  state: string
}
interface ReviewRow {
  index: number
  entry: Entry
  state: 'new' | 'duplicate' | 'review'
  reason: string
  matches: ReviewMatch[]
  selected_default: boolean
  key_change: { from: string; to: string } | null
  matches_more?: boolean
}
interface ImportReview {
  revision: number
  source_hash: string
  rows: ReviewRow[]
  counts: Record<'new' | 'duplicate' | 'review', number>
  text: string
  format: string
  filename: string
  selected: number[]
}
const blank = (): Entry => ({
  id: '',
  title: '',
  authors: [],
  year: '',
  journal: '',
  doi: '',
  url: '',
  abstract: '',
  evidence: '',
  locator: '',
  note: '',
  key: '',
  source_level: 'metadata',
  verified: false,
})

export default function Literature({ project, update, notify }: DeskProps) {
  const [items, setItems] = useState<Entry[]>([]),
    [search, setSearch] = useState(''),
    [active, setActive] = useState<Entry | null>(null),
    [authors, setAuthors] = useState(''),
    [busy, setBusy] = useState(false)
  const [readingFilter, setReadingFilter] = useState('all')
  const [importReview, setImportReview] = useState<ImportReview | null>(null)
  const [importPage, setImportPage] = useState(0)
  const file = useRef<HTMLInputElement>(null),
    base = `/projects/${project.id}`
  const editorRef = useRef<HTMLElement>(null)
  const reviewRef = useRef<HTMLElement>(null)
  const original = items.find((e) => e.id === active?.id)
  const editDirty = Boolean(
    active &&
    (JSON.stringify(active) !== JSON.stringify(original || blank()) ||
      authors !== (original?.authors || []).join('; ')),
  )
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, source: 'literature', dirty: editDirty || Boolean(importReview) },
      }),
    )
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, source: 'literature', dirty: false },
        }),
      )
    }
  }, [editDirty, importReview, project.id])
  useEffect(() => {
    let current = true
    api<Entry[]>(`${base}/literature/preview`)
      .then((v) => {
        if (current) setItems(v)
      })
      .catch((e) => notify(String(e.message || e), 'error'))
    return () => {
      current = false
    }
  }, [project.id, project.revision])
  useEffect(() => {
    setActive(null)
    setSearch('')
    setImportReview(null)
    setImportPage(0)
  }, [project.id])
  const edit = (entry: Entry) => {
    setActive({ ...entry })
    setAuthors(entry.authors.join('; '))
  }
  const patch = (key: string, value: unknown) => setActive((e) => (e ? { ...e, [key]: value } : null))
  async function task(fn: () => Promise<void>) {
    setBusy(true)
    try {
      await fn()
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const save = () =>
    task(async () => {
      if (!active?.title.trim()) throw Error('请填写文献标题')
      update(
        await api<Project>(
          `${base}/literature/add`,
          json({
            revision: project.revision,
            entry: {
              ...active,
              id: active.id || undefined,
              authors: authors
                .split(/[;；\n]/)
                .map((a) => a.trim())
                .filter(Boolean),
            },
          }),
        ),
      )
      setActive(null)
      notify('文献和证据已保存')
    })
  async function importFile(f: File) {
    await task(async () => {
      if (f.size > 2_000_000) throw Error('单次导入上限为 2 MB')
      const ext = f.name.split('.').pop()?.toLowerCase()
      const format = ext === 'bib' ? 'bibtex' : ext || 'ris'
      const data = await f.arrayBuffer()
      let text: string
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(data)
      } catch {
        text = new TextDecoder('gb18030', { fatal: true }).decode(data)
      }
      const preview = await api<Omit<ImportReview, 'text' | 'format' | 'filename' | 'selected'>>(
        `${base}/literature/review`,
        json({ revision: project.revision, format, text }),
      )
      setImportReview({
        ...preview,
        text,
        format,
        filename: f.name,
        selected: preview.rows.filter((r) => r.selected_default).map((r) => r.index),
      })
      setImportPage(0)
      requestAnimationFrame(() => reviewRef.current?.focus())
    })
  }
  const confirmImport = () =>
    task(async () => {
      if (!importReview || !importReview.selected.length) throw Error('请先选择需要新增的文献')
      if (importReview.revision !== project.revision) throw Error('文献库已更新，请重新核对这批文献')
      const { selected, source_hash, text, format, revision } = importReview
      update(
        await api<Project>(
          `${base}/literature/import`,
          json({ revision, selected, source_hash, text, format }),
        ),
      )
      setImportReview(null)
      notify(`已新增 ${selected.length} 篇文献，原有证据保持完整`)
    })
  const recheckImport = () =>
    task(async () => {
      if (!importReview) return
      const { text, format, filename } = importReview
      const preview = await api<Omit<ImportReview, 'text' | 'format' | 'filename' | 'selected'>>(
        `${base}/literature/review`,
        json({ revision: project.revision, format, text }),
      )
      setImportReview({
        ...preview,
        text,
        format,
        filename,
        selected: preview.rows.filter((r) => r.selected_default).map((r) => r.index),
      })
      setImportPage(0)
      notify('已按当前文献库重新核对，请确认本次选择')
    })
  const filtered = items.filter(
    (e) =>
      `${e.title} ${e.authors.join(' ')} ${e.year} ${e.note} ${e.abstract} ${e.evidence}`
        .toLowerCase()
        .includes(search.toLowerCase()) &&
      (readingFilter === 'all' ||
        (readingFilter === 'verified' && e.verified) ||
        readingFilter === e.source_level),
  )
  return (
    <div className="literature-page">
      <header className="page-heading">
        <div>
          <h1>让每个论点，都找得到依据。</h1>
          <p>项目内共享文献与阅读笔记，记录你实际核对过的来源。</p>
        </div>
        <div className="row">
          <button
            className="btn"
            disabled={busy || !items.length}
            onClick={() =>
              task(async () => {
                await download(
                  `${base}/literature/export/json`,
                  'literature-evidence.json',
                  json({ revision: project.revision }),
                )
                notify('文献与阅读证据已导出到本地')
              })
            }
          >
            <Download size={16} />
            导出证据库
          </button>
          <button
            className="btn ghost"
            disabled={busy || !items.length}
            onClick={() =>
              task(async () => {
                await download(
                  `${base}/literature/export/ris`,
                  'literature.ris',
                  json({ revision: project.revision }),
                )
                notify('RIS 题录已导出到本地')
              })
            }
          >
            导出 RIS
          </button>
          <button className="btn" disabled={busy} onClick={() => file.current?.click()}>
            <FileUp size={16} />
            导入文献
          </button>
          <button className="btn primary" onClick={() => edit(blank())}>
            <Plus size={16} />
            添加文献
          </button>
          <input
            ref={file}
            type="file"
            accept=".ris,.bib,.bibtex,.json"
            className="paper-file-input"
            aria-label="导入 RIS、BibTeX 或 JSON 文献"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void importFile(f)
              e.target.value = ''
            }}
          />
        </div>
      </header>
      <div className="literature-summary">
        <div>
          <BookMarked size={20} />
          <b>{items.length}</b>
          <span>篇项目文献</span>
        </div>
        <div>
          <Check size={19} />
          <b>{items.filter((e) => e.verified).length}</b>
          <span>篇已核对来源</span>
        </div>
        <p>支持 Zotero、EndNote、知网等工具导出的 RIS，以及 BibTeX 和 JSON。全部在本机处理。</p>
      </div>
      {importReview && (
        <section ref={reviewRef} tabIndex={-1} className="lit-review panel" aria-label="文献导入预览">
          <div className="row lit-review-heading">
            <div>
              <h2>核对这批文献</h2>
              <p>
                {importReview.filename} · 共 {importReview.rows.length} 条，尚未写入项目
              </p>
            </div>
            <button className="btn ghost" disabled={busy} onClick={() => setImportReview(null)}>
              <X size={16} />
              取消本批
            </button>
          </div>
          <div className="lit-review-counts">
            <span>
              <b>{importReview.counts.new}</b> 条可新增
            </span>
            <span>
              <b>{importReview.counts.duplicate}</b> 条高置信重复
            </span>
            <span>
              <b>{importReview.counts.review}</b> 条需对照
            </span>
          </div>
          <p className="lit-review-principle">
            只新增勾选的记录。重复条目默认跳过；如仍勾选，会作为独立记录保留，不会替换旧文献或覆盖阅读证据。
          </p>
          {importReview.revision !== project.revision && (
            <div className="lit-review-stale">
              <span>项目已更新，请按当前文献库重新核对。重新核对后将重置本批选择。</span>
              <button className="btn" disabled={busy} onClick={recheckImport}>
                重新核对
              </button>
            </div>
          )}
          <div className="row lit-review-tools">
            <div className="row">
              <button
                className="btn ghost small"
                disabled={busy}
                onClick={() =>
                  setImportReview((old) =>
                    old
                      ? { ...old, selected: old.rows.filter((r) => r.selected_default).map((r) => r.index) }
                      : old,
                  )
                }
              >
                仅选可新增条目
              </button>
              <button
                className="btn ghost small"
                disabled={busy}
                onClick={() => setImportReview((old) => (old ? { ...old, selected: [] } : old))}
              >
                全不选
              </button>
            </div>
            <span className="muted">已选 {importReview.selected.length} 条</span>
          </div>
          <div className="lit-review-rows">
            {importReview.rows.slice(importPage * 20, (importPage + 1) * 20).map((row) => (
              <article className={`lit-review-entry ${row.state}`} key={row.index}>
                <label className="lit-review-select">
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={importReview.selected.includes(row.index)}
                    onChange={(e) => {
                      const checked = e.target.checked
                      setImportReview((old) =>
                        old
                          ? {
                              ...old,
                              selected: checked
                                ? [...new Set([...old.selected, row.index])]
                                : old.selected.filter((i) => i !== row.index),
                            }
                          : old,
                      )
                    }}
                  />
                  <div>
                    <div className="row">
                      <span className="lit-review-number">第 {row.index + 1} 条</span>
                      <span className={`lit-review-state ${row.state}`}>
                        {row.state === 'new' ? '可新增' : row.state === 'duplicate' ? '高置信重复' : '需对照'}
                      </span>
                    </div>
                    <h3>{row.entry.title}</h3>
                    <p>
                      {row.entry.authors.join('、') || '作者未提供'} · {row.entry.year || '年份未提供'}
                      {row.entry.journal ? ' · ' + row.entry.journal : ''}
                    </p>
                    {row.entry.doi && <p className="lit-review-doi">DOI　{row.entry.doi}</p>}
                    {Boolean(row.entry.volume || row.entry.issue || row.entry.pages) && (
                      <p>
                        {[
                          row.entry.volume && `卷 ${String(row.entry.volume)}`,
                          row.entry.issue && `期 ${String(row.entry.issue)}`,
                          row.entry.pages && `页 ${String(row.entry.pages)}`,
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </p>
                    )}
                  </div>
                </label>
                <div className="lit-review-details">
                  <p>{row.reason}</p>
                  {row.key_change && (
                    <p>
                      引用键「{row.key_change.from}」已使用，本条若导入将使用「{row.key_change.to}
                      」。旧引用保持不变。
                    </p>
                  )}
                  {row.matches.length > 0 && (
                    <details>
                      <summary>查看匹配依据与已有记录（{row.matches.length}）</summary>
                      <div className="lit-review-matches">
                        {row.matches.map((match, i) => (
                          <section key={i}>
                            <span>
                              {match.source === 'library'
                                ? '项目已有文献'
                                : `导入文件第 ${(match.position ?? 0) + 1} 条`}
                            </span>
                            <h4>{match.title}</h4>
                            <p>
                              {match.authors.join('、') || '作者未提供'} · {match.year || '年份未提供'}
                            </p>
                            {(match.journal || match.volume || match.issue || match.pages) && (
                              <p>
                                {[
                                  match.journal,
                                  match.volume && `卷 ${match.volume}`,
                                  match.issue && `期 ${match.issue}`,
                                  match.pages && `页 ${match.pages}`,
                                ]
                                  .filter(Boolean)
                                  .join(' · ')}
                              </p>
                            )}
                            {match.doi && <p className="lit-review-doi">DOI　{match.doi}</p>}
                            <p className="lit-review-reason">{match.reason}</p>
                            {match.has_evidence && <small>已有阅读证据，导入不会覆盖。</small>}
                            {match.source === 'library' && (
                              <button
                                className="btn ghost small"
                                disabled={busy}
                                onClick={() => {
                                  const entry = items.find((e) => e.id === match.id)
                                  if (entry) {
                                    edit(entry)
                                    editorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                                  } else notify('请刷新文献列表后查看原记录', 'error')
                                }}
                              >
                                查看原阅读记录
                              </button>
                            )}
                          </section>
                        ))}
                      </div>
                      {row.matches_more && <p>这里只展示部分匹配记录，可以在下方文献库按标题继续核对。</p>}
                    </details>
                  )}
                  {(row.entry.evidence || row.entry.note) && (
                    <details>
                      <summary>本条包含的阅读证据与笔记</summary>
                      {row.entry.evidence && (
                        <blockquote>
                          {row.entry.evidence}
                          <footer>{row.entry.locator || '未提供定位'}</footer>
                        </blockquote>
                      )}
                      {row.entry.note && <p>{row.entry.note}</p>}
                    </details>
                  )}
                </div>
              </article>
            ))}
          </div>
          <div className="row lit-review-footer">
            <div className="row">
              <button
                className="btn ghost small"
                disabled={busy || importPage === 0}
                onClick={() => setImportPage((p) => p - 1)}
              >
                上一页
              </button>
              <span className="muted">
                第 {importPage + 1} / {Math.max(1, Math.ceil(importReview.rows.length / 20))} 页
              </span>
              <button
                className="btn ghost small"
                disabled={busy || (importPage + 1) * 20 >= importReview.rows.length}
                onClick={() => setImportPage((p) => p + 1)}
              >
                下一页
              </button>
            </div>
            <button
              className="btn primary"
              disabled={busy || !importReview.selected.length || importReview.revision !== project.revision}
              onClick={confirmImport}
            >
              <Plus size={16} />
              新增所选 {importReview.selected.length} 条
            </button>
          </div>
        </section>
      )}
      <div className="literature-layout">
        <section className="panel literature-list">
          <div className="literature-search">
            <Search size={17} />
            <input
              aria-label="搜索项目文献"
              placeholder="标题、作者或研究笔记"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select
              className="literature-filter"
              aria-label="筛选阅读记录"
              value={readingFilter}
              onChange={(e) => setReadingFilter(e.target.value)}
            >
              <option value="all">全部阅读记录</option>
              <option value="verified">已核对来源</option>
              <option value="metadata">仅题录</option>
              <option value="abstract">摘要</option>
              <option value="fulltext">全文</option>
            </select>
          </div>
          {!items.length && (
            <div className="paper-empty">
              <BookMarked size={34} />
              <h3>为这项研究建立文献起点</h3>
              <p>导入已有文献库，或先记下第一篇文章。原文证据与页码可以在阅读后补充。</p>
              <button className="btn" onClick={() => edit(blank())}>
                <Plus size={16} />
                添加第一篇文献
              </button>
            </div>
          )}
          {items.length > 0 && filtered.length === 0 && <p className="paper-empty">没有找到匹配文献。</p>}
          {filtered.map((e) => (
            <article key={e.id} className={`literature-entry ${active?.id === e.id ? 'selected' : ''}`}>
              <div className="row">
                <span className="eyebrow">
                  {e.year || '年份待核对'} ·{' '}
                  {e.source_level === 'fulltext'
                    ? '阅读全文'
                    : e.source_level === 'abstract'
                      ? '摘要阅读'
                      : '仅题录'}
                </span>
                {e.verified && (
                  <span className="literature-verified">
                    <Check size={13} />
                    来源已核对
                  </span>
                )}
              </div>
              <button className="literature-title" onClick={() => edit(e)}>
                {e.title}
              </button>
              <p className="muted">
                {e.authors.join('、') || '作者待补充'}
                {e.journal ? ' · ' + e.journal : ''}
              </p>
              {e.note && <p className="literature-note">{e.note}</p>}
              {e.evidence && (
                <blockquote>
                  {e.evidence}
                  <footer>{e.locator || '定位待补充'}</footer>
                </blockquote>
              )}
              <div className="row literature-entry-foot">
                <button className="btn ghost small" onClick={() => edit(e)}>
                  阅读与证据
                </button>
                <div className="row">
                  <button
                    className="btn ghost small"
                    onClick={() =>
                      task(async () => {
                        await navigator.clipboard.writeText(`[@${e.key || e.id}]`)
                        notify('已复制正文文献标记')
                      })
                    }
                  >
                    <Copy size={14} />
                    引用
                  </button>
                  {e.url && /^https?:\/\//i.test(e.url) && (
                    <a className="btn ghost small" href={e.url} target="_blank" rel="noreferrer">
                      <ExternalLink size={14} />
                      来源
                    </a>
                  )}
                </div>
              </div>
            </article>
          ))}
        </section>
        <aside className="literature-editor panel" ref={editorRef}>
          {!active ? (
            <div className="literature-guide">
              <h2>让阅读留下可以复查的记录</h2>
              <ol>
                <li>
                  <b>记录实际阅读范围</b>
                  <p>题录、摘要或全文，分别标记。</p>
                </li>
                <li>
                  <b>保留关键证据与位置</b>
                  <p>记录页码、章节或表格编号，随时回到原文核对。</p>
                </li>
                <li>
                  <b>连接到研究问题</b>
                  <p>写下这篇文献如何支持设计、方法或结果解释。</p>
                </li>
              </ol>
              <p className="muted">引文格式可在论文工作区切换。缺少的作者、年份和定位保持待补充状态。</p>
            </div>
          ) : (
            <>
              <div className="row">
                <h2>{active.id ? '编辑阅读记录' : '添加文献'}</h2>
                <button className="btn ghost" aria-label="关闭文献编辑" onClick={() => setActive(null)}>
                  <X size={18} />
                </button>
              </div>
              <label className="field">
                <span>文章标题</span>
                <textarea rows={2} value={active.title} onChange={(e) => patch('title', e.target.value)} />
              </label>
              <label className="field">
                <span>作者 · 多位用分号隔开</span>
                <input value={authors} onChange={(e) => setAuthors(e.target.value)} />
              </label>
              <div className="literature-pair">
                <label className="field">
                  <span>年份</span>
                  <input value={active.year} onChange={(e) => patch('year', e.target.value)} maxLength={10} />
                </label>
                <label className="field">
                  <span>期刊</span>
                  <input value={active.journal} onChange={(e) => patch('journal', e.target.value)} />
                </label>
              </div>
              <label className="field">
                <span>DOI</span>
                <input
                  value={active.doi}
                  onChange={(e) => patch('doi', e.target.value)}
                  placeholder="10.xxxx/xxxxx"
                />
              </label>
              <label className="field">
                <span>原文来源链接</span>
                <input
                  type="url"
                  value={active.url}
                  onChange={(e) => patch('url', e.target.value)}
                  placeholder="https://…"
                />
              </label>
              <label className="field">
                <span>引用键</span>
                <input
                  value={active.key}
                  onChange={(e) => patch('key', e.target.value)}
                  placeholder="如 sleep2026，用于正文引用"
                  maxLength={200}
                />
              </label>
              <div className="literature-bibliography-fields">
                {[
                  ['volume', '卷'],
                  ['issue', '期'],
                  ['pages', '页码'],
                ].map(([key, label]) => (
                  <label className="field" key={key}>
                    <span>{label}</span>
                    <input value={String(active[key] || '')} onChange={(e) => patch(key, e.target.value)} />
                  </label>
                ))}
              </div>
              <label className="field">
                <span>文献摘要</span>
                <textarea
                  rows={4}
                  value={active.abstract}
                  onChange={(e) => patch('abstract', e.target.value)}
                  placeholder="保存已获得的摘要，记录与全文阅读的区别"
                />
              </label>
              <label className="field">
                <span>实际阅读范围</span>
                <select value={active.source_level} onChange={(e) => patch('source_level', e.target.value)}>
                  <option value="metadata">仅题录</option>
                  <option value="abstract">摘要</option>
                  <option value="fulltext">全文</option>
                </select>
              </label>
              <label className="field">
                <span>原文证据或摘要</span>
                <textarea
                  rows={4}
                  value={active.evidence}
                  onChange={(e) => patch('evidence', e.target.value)}
                  placeholder="记录需要引用的证据，保留原意"
                />
              </label>
              <label className="field">
                <span>证据位置</span>
                <input
                  value={active.locator}
                  onChange={(e) => patch('locator', e.target.value)}
                  placeholder="页码、章节、表格编号"
                />
              </label>
              <label className="field">
                <span>与当前研究的关系</span>
                <textarea
                  rows={3}
                  value={active.note}
                  onChange={(e) => patch('note', e.target.value)}
                  placeholder="支持哪个假设，或对方法设计有什么启发"
                />
              </label>
              <label className="literature-check">
                <input
                  type="checkbox"
                  checked={active.verified}
                  onChange={(e) => patch('verified', e.target.checked)}
                />
                我已核对来源及上述证据
              </label>
              <div className="row">
                <button className="btn primary" disabled={busy} onClick={save}>
                  <Save size={16} />
                  保存阅读记录
                </button>
                {active.id && (
                  <button
                    className="btn ghost"
                    disabled={busy}
                    onClick={() =>
                      task(async () => {
                        update(
                          await api<Project>(
                            `${base}/literature/remove`,
                            json({ revision: project.revision, id: active.id }),
                          ),
                        )
                        setActive(null)
                        notify('已移除文献，论文中的原标记需重新核对')
                      })
                    }
                  >
                    <Trash2 size={16} />
                    移除
                  </button>
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  )
}
