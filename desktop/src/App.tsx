import { Component, type ErrorInfo, type ReactNode, Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Database,
  FileInput,
  FileText,
  FlaskConical,
  FolderOpen,
  House,
  LoaderCircle,
  Menu,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'
import { api, download, form, json } from './api'
import type { DesignTask, DeskProps, Mode, Page, Project, ProjectSummary, Run } from './types'
import Home, { relativeTime } from './Home'
import { atStudy, isEditableTarget, receiveProject, shouldPoll } from './shellState'
import './styles.css'

const Data = lazy(() => import('./Data'))
const Analysis = lazy(() => import('./Analysis'))
const Design = lazy(() => import('./Design'))
const Literature = lazy(() => import('./Literature'))
const Paper = lazy(() => import('./Paper'))

const pages = [
  { id: 'home', name: '研究概览', icon: House, hint: '从上次停下的地方继续' },
  { id: 'literature', name: '文献与证据', icon: BookOpen, hint: '整理问题、文献与来源' },
  { id: 'design', name: '问卷与实验', icon: FlaskConical, hint: '设计研究，准备本地采集' },
  { id: 'data', name: '数据与计分', icon: Database, hint: '数据版本、变量与清洗' },
  { id: 'analysis', name: '统计分析', icon: Activity, hint: '配置、诊断与复现' },
  { id: 'paper', name: '论文与交付', icon: FileText, hint: '连接多项研究的结果' },
] as const
const components = {
  home: Home,
  literature: Literature,
  design: Design,
  data: Data,
  analysis: Analysis,
  paper: Paper,
}
const modeNames: Record<Mode, string> = { manual: '手动操作', confirm: '关键决策确认', auto: '按规则自动' }
const modeHints: Record<Mode, string> = {
  manual: '由你发起每一步操作，系统提供检查和建议。',
  confirm: '系统预览处理差异，关键变更经你确认后采用。',
  auto: '使用已确认的规则执行。未覆盖的例外仍需核对。',
}
type Workspace = { pid: string; sid: string; page: Page; visited: Page[]; designTask?: DesignTask }
type Notice = { id: number; message: string; kind: 'ok' | 'error' }

function localGet(key: string) {
  try {
    return sessionStorage.getItem(key) ?? localStorage.getItem(key)
  } catch {
    return null
  }
}
function localSet(key: string, value: string) {
  try {
    sessionStorage.setItem(key, value)
    localStorage.setItem(key, value)
  } catch {
    /* The desktop remains usable when storage is disabled. */
  }
}
function savedDesignTask(id: string): DesignTask {
  const task = localGet('psy-design-task:' + id)
  return task === 'survey' || task === 'experiment' || task === 'receipts' ? task : 'protocol'
}
function savedPage(pid: string, sid: string): Page {
  const p = localGet(`psy-desk-page:${pid}:${sid}`)
  return pages.find((item) => item.id === p)?.id || 'home'
}
function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : '操作未完成，请重试。'
}

class PageBoundary extends Component<{ children: ReactNode; resetKey: string }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  componentDidCatch(_error: Error, _info: ErrorInfo) {
    /* No research content is logged. */
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.failed) this.setState({ failed: false })
  }
  render() {
    return this.state.failed ? (
      <section className="page-error panel">
        <CircleHelp size={25} />
        <h2>这个页面暂时没有打开</h2>
        <p>已保存的项目仍然保留。可以返回研究概览，或重新载入页面。</p>
        <div className="row" style={{ justifyContent: 'center' }}>
          <button className="btn primary" onClick={() => this.setState({ failed: false })}>
            重试此页面
          </button>
          <button className="btn" onClick={() => location.reload()}>
            重新载入
          </button>
        </div>
      </section>
    ) : (
      this.props.children
    )
  }
}

function Modal({
  title,
  children,
  close,
  wide = false,
}: {
  title: string
  children: ReactNode
  close: () => void
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    dialog?.showModal()
    return () => {
      dialog?.close()
    }
  }, [])
  return (
    <dialog
      ref={ref}
      className={`desk-dialog ${wide ? 'wide' : ''}`}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="dialog-heading">
        <h2>{title}</h2>
        <button className="icon-btn" aria-label="关闭对话框" onClick={close}>
          <X size={19} />
        </button>
      </div>
      {children}
    </dialog>
  )
}

export default function App() {
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [documents, setDocuments] = useState<Record<string, Project>>({})
  const [activeId, setActiveId] = useState<string | null>(null)
  const [workspaces, setWorkspaces] = useState<Record<string, Workspace>>({})
  const [loading, setLoading] = useState(true)
  const [action, setAction] = useState('')
  const actionLock = useRef(false)
  const navigationIntent = useRef(0)
  const [connectionIssue, setConnectionIssue] = useState('')
  const [remoteUpdates, setRemoteUpdates] = useState<Set<string>>(() => new Set())
  const [studySearch, setStudySearch] = useState('')
  const [managerLoading, setManagerLoading] = useState(false)
  const [startupError, setStartupError] = useState('')
  const [dialog, setDialog] = useState<'projects' | 'new' | 'study' | 'mode' | 'help' | null>(null)
  const [name, setName] = useState('')
  const [search, setSearch] = useState('')
  const [mobileNav, setMobileNav] = useState(false)
  const [requestedRuns, requestRun] = useState<Record<string, DeskProps['requestedRun']>>({})
  const [notices, setNotices] = useState<Notice[]>([])
  const [dirtyProjects, setDirtyProjects] = useState<Set<string>>(() => new Set())
  const dirtySources = useRef(new Map<string, string>())
  const fileInput = useRef<HTMLInputElement>(null)
  const uploadKind = useRef<'legacy' | 'restore'>('legacy')
  const docsRef = useRef(documents)
  const activeRef = useRef(activeId)
  const alive = useRef(true)
  const noticeCounter = useRef(0)
  useEffect(() => {
    docsRef.current = documents
  }, [documents])
  useEffect(() => {
    activeRef.current = activeId
  }, [activeId])
  useEffect(() => {
    function syncCloseGuard() {
      const py = (
        window as Window & { pywebview?: { api?: { set_unsaved?: (dirty: boolean) => Promise<void> } } }
      ).pywebview
      void py?.api?.set_unsaved?.(dirtySources.current.size > 0)
    }
    function record(event: Event) {
      const detail = (event as CustomEvent<{ projectId?: string; source?: string; dirty?: boolean }>).detail
      if (!detail?.projectId || !detail.source || typeof detail.dirty !== 'boolean') return
      const key = `${detail.projectId}:${detail.source}`
      if (detail.dirty) dirtySources.current.set(key, detail.projectId)
      else dirtySources.current.delete(key)
      document.documentElement.dataset.unsaved = String(dirtySources.current.size > 0)
      syncCloseGuard()
      setDirtyProjects(new Set(dirtySources.current.values()))
    }
    function leave(event: BeforeUnloadEvent) {
      if (dirtySources.current.size) {
        event.preventDefault()
        event.returnValue = ''
      }
    }
    window.addEventListener('psy-desk-dirty', record)
    window.addEventListener('beforeunload', leave)
    window.addEventListener('pywebviewready', syncCloseGuard)
    return () => {
      window.removeEventListener('psy-desk-dirty', record)
      window.removeEventListener('beforeunload', leave)
      window.removeEventListener('pywebviewready', syncCloseGuard)
    }
  }, [])

  const notify = useCallback((message: string, kind: 'ok' | 'error' = 'ok') => {
    const id = ++noticeCounter.current
    setNotices((old) => [...old.filter((item) => item.kind === 'error').slice(-2), { id, message, kind }])
    window.setTimeout(
      () => {
        if (alive.current) setNotices((old) => old.filter((item) => item.id !== id))
      },
      kind === 'error' ? 10000 : 4500,
    )
  }, [])

  const update = useCallback((next: Project, passive = false, activate?: string) => {
    const prior = docsRef.current[next.id]
    const accepted = atStudy(receiveProject(prior, next, passive), activate ?? prior?.active_study_id)
    if (accepted === prior) return
    docsRef.current = { ...docsRef.current, [next.id]: accepted }
    setDocuments(docsRef.current)
    if (prior && prior.revision === accepted.revision) return
    setProjects((old) =>
      [
        { id: accepted.id, name: accepted.name, updated_at: accepted.updated_at },
        ...old.filter((p) => p.id !== accepted.id),
      ].sort((a, b) => b.updated_at.localeCompare(a.updated_at)),
    )
    if (
      passive &&
      prior &&
      next.revision > prior.revision &&
      [...dirtySources.current.values()].includes(next.id)
    )
      setRemoteUpdates((old) => new Set([...old, next.id]))
  }, [])

  const remember = useCallback(
    (next: Project) => {
      update(next, false, next.active_study_id)
      setActiveId(next.id)
      activeRef.current = next.id
      localSet('psy-desk-project', next.id)
      const sid = next.active_study_id || next.studies[0]?.id
      if (!sid) return
      localSet('psy-desk-study:' + next.id, sid)
      const key = `${next.id}:${sid}`
      setWorkspaces((old) =>
        old[key]
          ? old
          : {
              ...old,
              [key]: { pid: next.id, sid, designTask: savedDesignTask(key), page: savedPage(next.id, sid), visited: [savedPage(next.id, sid)] },
            },
      )
    },
    [update],
  )

  const refresh = useCallback(
    async (id: string) => {
      const next = await api<Project>(`/projects/${id}`, { signal: AbortSignal.timeout(12000) })
      if (alive.current) {
        update(next, true)
        setConnectionIssue('')
      }
    },
    [update],
  )
  const initialize = useCallback(async () => {
    setLoading(true)
    setStartupError('')
    try {
      const response = await api<{
        projects: ProjectSummary[]
        location?: { pid: string; sid: string; page: Page }
      }>('/projects', { signal: AbortSignal.timeout(12000) })
      if (!alive.current) return
      setProjects(response.projects)
      const cursor = response.location
      const last = localGet('psy-desk-project') ?? cursor?.pid
      if (cursor && !localGet('psy-desk-page:' + cursor.pid + ':' + cursor.sid))
        localSet('psy-desk-page:' + cursor.pid + ':' + cursor.sid, cursor.page)
      if (last && response.projects.some((item) => item.id === last)) {
        const opened = await api<Project>(`/projects/${last}`, { signal: AbortSignal.timeout(12000) })
        const savedStudy = localGet('psy-desk-study:' + last) ?? (cursor?.pid === last ? cursor.sid : null)
        if (alive.current) remember(atStudy(opened, savedStudy))
      }
    } catch (error) {
      if (alive.current) setStartupError(errorMessage(error))
    } finally {
      if (alive.current) setLoading(false)
    }
  }, [remember])

  useEffect(() => {
    alive.current = true
    void initialize()
    return () => {
      alive.current = false
    }
  }, [initialize])

  useEffect(() => {
    let current = true
    const checked = new Map<string, number>()
    const failures = new Map<string, number>()
    const inflight = new Set<string>()
    const tick = () => {
      const now = Date.now()
      for (const p of Object.values(docsRef.current)) {
        const pending = p.studies.some((s) =>
          s.runs.some((r) => r.status === 'running' || r.status === 'queued'),
        )
        const visible = document.visibilityState === 'visible' && p.id === activeRef.current
        if (pending && p.id === activeRef.current) continue
        if (
          inflight.has(p.id) ||
          !shouldPoll(now, checked.get(p.id) || 0, pending, visible, failures.get(p.id))
        )
          continue
        checked.set(p.id, now)
        inflight.add(p.id)
        void api<Project | null>(`/projects/${p.id}?known_revision=${p.revision}`, {
          signal: AbortSignal.timeout(7000),
        })
          .then((next) => {
            if (!current || !alive.current) return
            failures.delete(p.id)
            if (next) update(next, true)
            if (p.id === activeRef.current) setConnectionIssue('')
          })
          .catch(() => {
            failures.set(p.id, (failures.get(p.id) || 0) + 1)
            if (current && p.id === activeRef.current)
              setConnectionIssue('暂时无法同步本机服务。草稿仍保留，将自动重试。')
          })
          .finally(() => {
            inflight.delete(p.id)
          })
      }
    }
    const timer = window.setInterval(tick, 1000)
    document.addEventListener('visibilitychange', tick)
    return () => {
      current = false
      clearInterval(timer)
      document.removeEventListener('visibilitychange', tick)
    }
  }, [update])

  useEffect(() => {
    if (dialog !== 'projects') return
    let current = true
    setManagerLoading(true)
    void api<{ projects: ProjectSummary[] }>('/projects', { signal: AbortSignal.timeout(12000) })
      .then((response) => {
        if (current) setProjects(response.projects)
      })
      .catch((error) => {
        if (current) notify(errorMessage(error), 'error')
      })
      .finally(() => {
        if (current) setManagerLoading(false)
      })
    return () => {
      current = false
    }
  }, [dialog, notify])

  const project = activeId ? documents[activeId] : undefined
  const study = project?.studies.find((s) => s.id === project.active_study_id) || project?.studies[0]
  const key = project && study ? `${project.id}:${study.id}` : ''
  const workspace = workspaces[key]
  const page = workspace?.page || 'home'
  useEffect(() => {
    if (!workspace) return
    const { pid, sid, page } = workspace
    void api('/location', { ...json({ pid, sid, page }), keepalive: true }).catch(() => {})
  }, [workspace])
  const pageInfo = pages.find((p) => p.id === page)!
  const dataset = study?.datasets.find((d) => d.id === study.active_dataset_id)
  const currentVersion = dataset?.versions.find((v) => v.id === dataset.active_version_id)
  const hasData = !!currentVersion
  useEffect(() => {
    if (!hasData) return
    // Only prepare the local worker after a data version is open.
    // No table, settings or project identifiers are sent.
    void api('/compute/prepare', json({})).catch(() => {})
  }, [project?.id, hasData])
  const pendingRuns =
    project?.studies.flatMap((s) => s.runs).filter((r) => r.status === 'queued' || r.status === 'running') ||
    []

  // Wake on commit rather than waiting for a throttled background window timer.
  useEffect(() => {
    if (!project || !pendingRuns.length) return
    const { id, revision } = project
    const stop = new AbortController()
    let retry = 0
    let timer: number | undefined
    const listen = async () => {
      try {
        const next = await api<Project | null>(`/projects/${id}?known_revision=${revision}&wait=true`, {
          signal: AbortSignal.any([stop.signal, AbortSignal.timeout(7000)]),
        })
        if (stop.signal.aborted || id !== activeRef.current) return
        retry = 0
        setConnectionIssue('')
        if (next && next.revision > revision) {
          update(next, true)
          return
        }
      } catch {
        if (stop.signal.aborted) return
        setConnectionIssue('暂时无法同步本机服务。草稿仍保留，将自动重试。')
        retry++
      }
      timer = window.setTimeout(listen, retry ? Math.min(15000, 700 * 2 ** retry) : 250)
    }
    void listen()
    return () => {
      stop.abort()
      clearTimeout(timer)
    }
  }, [project?.id, project?.revision, pendingRuns.length, update])

  const navigateFor = useCallback((pid: string, sid: string, target: Page, task?: DesignTask, withinDesign = false) => {
    const id = `${pid}:${sid}`
    localSet(`psy-desk-page:${pid}:${sid}`, target)
    if (task) localSet('psy-design-task:' + id, task)
    setWorkspaces((old) => {
      const prior = old[id] || { pid, sid, page: 'home' as Page, visited: [] }
      return {
        ...old,
        [id]: {
          ...prior,
          page: target,
          designTask: task ?? prior.designTask,
          visited: prior.visited.includes(target) ? prior.visited : [...prior.visited, target],
        },
      }
    })
    if (activeRef.current !== pid || docsRef.current[pid]?.active_study_id !== sid) return
    if (withinDesign) return // Preserve tab focus and notices during local task changes.
    // A completed action on the previous page should not cover the next action.
    setNotices((old) => old.filter((notice) => notice.kind === 'error'))
    setMobileNav(false)
    navigationIntent.current++
    window.scrollTo({ top: 0, behavior: 'instant' })
    requestAnimationFrame(() => {
      if (activeRef.current === pid) document.getElementById('main-content')?.focus({ preventScroll: true })
    })
  }, [])

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (document.querySelector('dialog[open]')) return
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setSearch('')
        setDialog('projects')
        return
      }
      if (event.key === 'Escape') {
        setMobileNav(false)
        return
      }
      if (
        !project ||
        !study ||
        isEditableTarget(event.target) ||
        !event.altKey ||
        event.ctrlKey ||
        event.metaKey
      )
        return
      const choice = pages[Number(event.key) - 1]
      if (choice) {
        event.preventDefault()
        navigateFor(project.id, study.id, choice.id)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => {
      window.removeEventListener('keydown', shortcut)
    }
  }, [project?.id, study?.id, navigateFor])

  async function perform(label: string, fn: () => Promise<void>) {
    if (actionLock.current) return false
    actionLock.current = true
    const source = activeRef.current
    setAction(label)
    try {
      await fn()
      return true
    } catch (error) {
      const message = errorMessage(error)
      if (/版本|冲突|revision|409/.test(message) && source) await refresh(source).catch(() => {})
      notify(message, 'error')
      return false
    } finally {
      actionLock.current = false
      if (alive.current) setAction('')
    }
  }
  async function openProject(id: string) {
    await perform('正在打开项目', async () => {
      const intent = ++navigationIntent.current
      const next = await api<Project>(`/projects/${id}`, { signal: AbortSignal.timeout(12000) })
      if (!alive.current || intent !== navigationIntent.current) {
        update(next, true)
        return
      }
      remember(atStudy(next, localGet('psy-desk-study:' + id)))
      setDialog(null)
    })
  }
  async function selectStudy(id: string, pid = project?.id) {
    if (!pid || activeRef.current !== pid || actionLock.current) return false
    const prior = docsRef.current[pid]
    if (!prior || !prior.studies.some((s) => s.id === id)) return false
    if (prior.active_study_id === id) return true
    navigationIntent.current++
    remember(atStudy(prior, id))
    setMobileNav(false)
    setNotices((old) => old.filter((notice) => notice.kind === 'error'))
    window.scrollTo({ top: 0, behavior: 'instant' })
    return true
  }
  function confirmDataSwitch(source: Project, sid: string) {
    return (
      !dirtySources.current.has(`${source.id}:data:${sid}`) ||
      window.confirm('这项研究还有未保存的数据处理设置。切换数据集将清除设置和预览。继续切换？')
    )
  }
  async function selectDataset(id: string) {
    if (!project || !study) return
    if (id !== study.active_dataset_id && !confirmDataSwitch(project, study.id)) return
    await perform('正在切换数据', async () => {
      const next = await api<Project>(
        `/projects/${project.id}/select`,
        json({ revision: project.revision, study_id: study.id, dataset_id: id }),
      )
      update(next)
    })
  }
  function openRun(run: Run, sourceId = project?.id) {
    const source = sourceId ? docsRef.current[sourceId] : undefined
    if (!source) return
    void perform('正在定位结果', async () => {
      if (source.studies.find((s) => s.id === run.study_id)?.active_dataset_id !== run.dataset_id) {
        if (!confirmDataSwitch(source, run.study_id)) return
        const next = await api<Project>(
          '/projects/' + source.id + '/select',
          json({
            revision: source.revision,
            study_id: run.study_id,
            dataset_id: run.dataset_id,
          }),
        )
        remember(next)
      } else if (source.active_study_id !== run.study_id) {
        remember(atStudy(source, run.study_id))
      }
      requestRun((old) => ({
        ...old,
        [source.id]: { id: run.id, study: run.study_id, dataset: run.dataset_id },
      }))
      navigateFor(source.id, run.study_id, 'analysis')
    })
  }
  function openCreate(kind: 'new' | 'study') {
    setName('')
    setDialog(kind)
  }
  async function create() {
    const clean = name.trim()
    if (!clean) return
    const creatingStudy = dialog === 'study'
    await perform(creatingStudy ? '正在添加研究' : '正在创建项目', async () => {
      const next =
        creatingStudy && project
          ? await api<Project>(
              `/projects/${project.id}/studies`,
              json({ revision: project.revision, name: clean }),
            )
          : await api<Project>('/projects', json({ name: clean }))
      remember(next)
      setDialog(null)
      notify(
        creatingStudy ? '研究已添加，原有数据和分析保持完整。' : '项目已创建，可以从研究问题或已有数据开始。',
      )
    })
  }
  async function demo() {
    await perform('正在准备示例', async () => {
      const next = await api<Project>('/demo', json({}))
      remember(next)
      setDialog(null)
      notify('已建立独立示例项目，数据均为合成样例。')
    })
  }
  function pickFile(kind: 'legacy' | 'restore') {
    uploadKind.current = kind
    if (fileInput.current) {
      fileInput.current.value = ''
      fileInput.current.accept = kind === 'restore' ? '.zip' : '.json,.zip'
      fileInput.current.click()
    }
  }
  async function importFile(file?: File) {
    if (!file) return
    const kind = uploadKind.current
    await perform(kind === 'restore' ? '正在恢复项目副本' : '正在迁移旧版副本', async () => {
      const data = new FormData()
      data.set('file', file)
      if (kind === 'legacy') data.set('name', file.name.replace(/\.(json|zip)$/i, ''))
      const next = await api<Project>(`/${kind}`, form(data))
      remember(next)
      setDialog(null)
      notify('已创建独立项目副本，原文件保留。')
    })
  }
  async function setMode(mode: Mode) {
    if (!project) return
    await perform('正在保存执行方式', async () => {
      update(await api<Project>(`/projects/${project.id}/mode`, json({ revision: project.revision, mode })))
      setDialog(null)
      notify(`此项目已切换为「${modeNames[mode]}」。`)
    })
  }
  function leaveProject() {
    setSearch('')
    setDialog('projects')
    setMobileNav(false)
  }

  const manager = (
    <div className="project-manager">
      <p className="manager-note">切换项目会保留本窗口的草稿。退出前请保存各项目中的修改。</p>
      <label className="project-search">
        <Search size={17} />
        <input
          aria-label="查找项目"
          autoFocus={dialog === 'projects'}
          placeholder="查找项目名称"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </label>
      {managerLoading && (
        <p className="muted" role="status">
          正在更新项目列表…
        </p>
      )}
      <div className="project-list">
        {projects
          .filter((p) => p.name.toLocaleLowerCase().includes(search.toLocaleLowerCase()))
          .map((p) => (
            <button
              className={`project-entry ${p.id === activeId ? 'current' : ''}`}
              key={p.id}
              disabled={!!action}
              onClick={() => void openProject(p.id)}
            >
              <span className="project-glyph">
                <FolderOpen size={21} />
              </span>
              <span>
                <strong>{p.name}</strong>
                <small>更新于{relativeTime(p.updated_at)}</small>
              </span>
              {p.id === activeId ? <span className="pill subtle">当前</span> : <ArrowRight size={17} />}
            </button>
          ))}
        {projects.filter((p) => p.name.toLocaleLowerCase().includes(search.toLocaleLowerCase())).length ===
          0 && (
          <div className="list-empty">
            {projects.length ? '没有找到这个项目。' : '第一个研究项目，从这里开始。'}
          </div>
        )}
      </div>
      <div className="manager-actions">
        <button className="btn" disabled={!!action} onClick={() => openCreate('new')}>
          <Plus size={16} />
          新建项目
        </button>
        <button className="btn ghost" disabled={!!action} onClick={() => pickFile('legacy')}>
          <FileInput size={16} />
          迁移旧项目
        </button>
        <button className="btn ghost" disabled={!!action} onClick={() => pickFile('restore')}>
          <Upload size={16} />
          恢复备份
        </button>
      </div>
    </div>
  )

  return (
    <>
      <input ref={fileInput} type="file" hidden onChange={(e) => void importFile(e.target.files?.[0])} />
      <a className="skip-link" href="#main-content">
        跳至主要内容
      </a>
      {loading ? (
        <div className="boot-screen">
          <div className="brand-mark">ψ</div>
          <h1>研究工作台</h1>
          <p>
            <LoaderCircle className="spin" size={16} />
            正在打开本地研究空间
          </p>
        </div>
      ) : !project || !study ? (
        <div className="launch-screen">
          <header className="launch-header">
            <div className="brand">
              <span className="brand-mark">ψ</span>
              <span>
                研究工作台<small>PSY-ANALYSIS</small>
              </span>
            </div>
            <span className="local-indicator">
              <ShieldCheck size={15} />
              本地优先
            </span>
          </header>
          <main className="launch-content" id="main-content" tabIndex={-1}>
            <div className="launch-intro">
              <h1>
                专注问题，
                <br />
                让研究自然连接。
              </h1>
              <p>
                文献、设计、数据与论文，在同一个研究空间里。
                <br />
                从一个问题开始，也可以直接带上你的数据。
              </p>
              <div className="row">
                <button
                  className="btn primary"
                  disabled={!!action || !!startupError}
                  onClick={() => openCreate('new')}
                >
                  <Plus size={18} />
                  建立研究项目
                </button>
                <button className="btn" disabled={!!action || !!startupError} onClick={() => void demo()}>
                  <Sparkles size={17} />
                  体验示例项目
                </button>
              </div>
              <div className="launch-principles">
                <span>
                  <Database size={15} />
                  原始记录保留
                </span>
                <span>
                  <LayersIcon />
                  多项研究协作
                </span>
                <span>
                  <CheckCircle2 size={15} />
                  结果可追溯
                </span>
              </div>
            </div>
            <section className="launch-projects">
              <div className="section-heading">
                <div>
                  <h2>你的研究项目</h2>
                </div>
                <FolderOpen size={19} />
              </div>
              {startupError ? (
                <div className="connection-error" role="alert">
                  <h3>本地服务暂时没有连接</h3>
                  <p>{startupError}</p>
                  <button className="btn" onClick={() => void initialize()}>
                    重新连接
                  </button>
                </div>
              ) : (
                manager
              )}
            </section>
          </main>
          <footer className="launch-footer">
            <span>研究数据保存在这台电脑上。</span>
            <button onClick={() => setDialog('help')}>
              了解工作台
              <ArrowRight size={14} />
            </button>
          </footer>
        </div>
      ) : (
        <div className="desk-app">
          <aside className={`sidebar ${mobileNav ? 'open' : ''}`}>
            <div className="sidebar-head">
              <button className="brand" onClick={leaveProject}>
                <span className="brand-mark">ψ</span>
                <span>
                  研究工作台<small>PSY-ANALYSIS</small>
                </span>
              </button>
              <button
                className="icon-btn mobile-close"
                aria-label="关闭导航"
                onClick={() => setMobileNav(false)}
              >
                <X size={19} />
              </button>
            </div>
            <button
              className="project-switch"
              onClick={() => {
                setSearch('')
                setDialog('projects')
              }}
            >
              <span className="project-switch-icon">
                <FolderOpen size={17} />
              </span>
              <span>
                <small>当前科研项目</small>
                <strong>{project.name}</strong>
              </span>
              <ChevronDown size={15} />
            </button>
            <div className="nav-label">研究工作区</div>
            <nav className="main-nav" aria-label="研究导航" title="Alt + 1–6 切换页面">
              {pages.map((item) => (
                <button
                  key={item.id}
                  className={item.id === page ? 'active' : ''}
                  aria-current={item.id === page ? 'page' : undefined}
                  onClick={() => navigateFor(project.id, study.id, item.id)}
                >
                  <item.icon size={18} />
                  <span>{item.name}</span>
                  {item.id === page && <span className="nav-current" />}
                </button>
              ))}
            </nav>
            {project.studies.length > 1 && (
              <div className="sidebar-studies">
                <div className="row">
                  <span className="nav-label">项目中的研究</span>
                  <button className="icon-btn" aria-label="添加研究" onClick={() => openCreate('study')}>
                    <Plus size={15} />
                  </button>
                </div>
                {project.studies.length > 5 && (
                  <label className="study-finder">
                    <Search size={14} />
                    <input
                      aria-label="查找研究"
                      placeholder="快速查找研究"
                      value={studySearch}
                      onChange={(e) => setStudySearch(e.target.value)}
                    />
                  </label>
                )}
                <div className="study-nav-list">
                  {project.studies
                    .filter((s) => s.name.toLocaleLowerCase().includes(studySearch.toLocaleLowerCase()))
                    .map((s) => (
                      <button
                        key={s.id}
                        className={s.id === study.id ? 'active' : ''}
                        onClick={() => void selectStudy(s.id)}
                        disabled={!!action}
                      >
                        <span className="study-nav-dot" aria-hidden="true" />
                        <strong>{s.name}</strong>
                      </button>
                    ))}
                  {studySearch &&
                    !project.studies.some((s) =>
                      s.name.toLocaleLowerCase().includes(studySearch.toLocaleLowerCase()),
                    ) && <p className="muted">没有匹配的研究。</p>}
                </div>
              </div>
            )}
            <div className="sidebar-bottom">
              <div className="local-storage">
                <ShieldCheck size={17} />
                <div>
                  <strong>你的本地研究空间</strong>
                  <span>数据与分析保存在本机</span>
                </div>
              </div>
              <div className="sidebar-tools">
                <button onClick={() => setDialog('help')}>
                  <CircleHelp size={16} />
                  使用说明
                </button>
                <button
                  disabled={!!action}
                  onClick={() =>
                    void perform('正在生成备份', async () => {
                      await download(`/projects/${project.id}/backup`, `${project.name}-备份.zip`)
                      notify('项目备份已生成。')
                    })
                  }
                >
                  <ArrowDownToLine size={16} />
                  备份项目
                </button>
              </div>
            </div>
          </aside>
          {mobileNav && (
            <button className="nav-scrim" aria-label="关闭导航" onClick={() => setMobileNav(false)} />
          )}
          <div className="main-column">
            <header className="topbar">
              <div className="topbar-title">
                <button
                  className="icon-btn mobile-menu"
                  aria-label="打开导航"
                  onClick={() => setMobileNav(true)}
                >
                  <Menu size={20} />
                </button>
                <span className="breadcrumb-project">
                  {project.name}
                  <span>/</span>
                </span>
                <strong>{pageInfo.name}</strong>
              </div>
              <div className="topbar-actions">
                {dirtyProjects.has(project.id) && (
                  <span className="unsaved-state">
                    <span />
                    有未保存草稿
                  </span>
                )}
                <button
                  className="icon-btn refresh-project"
                  aria-label="刷新项目状态"
                  title="刷新项目状态"
                  disabled={!!action}
                  onClick={() =>
                    void perform('正在刷新项目', async () => {
                      await refresh(project.id)
                      notify('项目状态已刷新，未保存的输入仍然保留。')
                    })
                  }
                >
                  <RefreshCw size={15} />
                </button>
                <span className="save-state">
                  {pendingRuns.length ? (
                    <>
                      <LoaderCircle size={13} className="spin" />
                      {pendingRuns.length} 项正在运行
                    </>
                  ) : (
                    <>
                      <Check size={14} />
                      已保存到本机
                    </>
                  )}
                </span>
                <button
                  className={`mode-switch ${project.mode}`}
                  onClick={() => setDialog('mode')}
                  title={modeHints[project.mode]}
                >
                  <span className="status-dot" />
                  {modeNames[project.mode]}
                  <ChevronDown size={13} />
                </button>
              </div>
            </header>
            <div className="contextbar">
              <div className="context-field">
                <span>当前研究</span>
                {project.studies.length > 1 ? (
                  <select
                    aria-label="当前研究"
                    value={study.id}
                    disabled={!!action}
                    onChange={(e) => void selectStudy(e.target.value)}
                  >
                    {project.studies.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <strong>{study.name}</strong>
                )}
                <button className="icon-btn" aria-label="添加研究" onClick={() => openCreate('study')}>
                  <Plus size={15} />
                </button>
              </div>
              {dataset && (
                <div className="context-field dataset-context">
                  <Database size={14} />
                  <select
                    aria-label="当前数据集"
                    value={dataset.id}
                    disabled={!!action}
                    onChange={(e) => void selectDataset(e.target.value)}
                  >
                    {study.datasets.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                      </option>
                    ))}
                  </select>
                  {currentVersion && (
                    <span>
                      {currentVersion.rows} 行 · {currentVersion.columns.length} 变量
                    </span>
                  )}
                </div>
              )}
            </div>
            <main className="main-content" id="main-content" tabIndex={-1}>
              {connectionIssue && (
                <div className="sync-banner warning" role="status">
                  <CircleHelp size={17} />
                  <span>{connectionIssue}</span>
                  <button
                    className="btn small"
                    disabled={!!action}
                    onClick={() => void perform('正在重新连接', () => refresh(project.id))}
                  >
                    重新连接
                  </button>
                </div>
              )}
              {remoteUpdates.has(project.id) && (
                <div className="sync-banner" role="status">
                  <RefreshCw size={16} />
                  <span>后台或其他窗口已更新项目记录。当前编辑草稿仍保留，保存前请核对变化。</span>
                  <button
                    className="icon-btn"
                    aria-label="关闭更新提示"
                    onClick={() =>
                      setRemoteUpdates((old) => {
                        const next = new Set(old)
                        next.delete(project.id)
                        return next
                      })
                    }
                  >
                    <X size={16} />
                  </button>
                </div>
              )}
              {Object.entries(workspaces).map(([sessionKey, session]) => {
                const doc = documents[session.pid]
                const selectedStudy = doc?.studies.find((s) => s.id === session.sid)
                if (!doc || !selectedStudy) return null
                const selectedData = selectedStudy.datasets.find(
                  (d) => d.id === selectedStudy.active_dataset_id,
                )
                const selectedVersion = selectedData?.versions.find(
                  (v) => v.id === selectedData.active_version_id,
                )
                const props: DeskProps = {
                  openRun: (run) => openRun(run, doc.id),
                  requestedRun: requestedRuns[doc.id],
                  project: doc,
                  study: selectedStudy,
                  dataset: selectedData,
                  version: selectedVersion,
                  update,
                  refresh: () => refresh(doc.id),
                  designTask: session.designTask,
                  navigate: (target, task) => navigateFor(doc.id, selectedStudy.id, target, task,
                    !!task && session.page === 'design' && target === 'design'),
                  notify,
                }
                return (
                  <div key={sessionKey} hidden={sessionKey !== key}>
                    {session.visited
                      .filter((visited) => visited !== 'paper' && visited !== 'literature')
                      .map((visited) => {
                        const PageComponent = components[visited]
                        return (
                          <div key={visited} hidden={visited !== page}>
                            <PageBoundary resetKey={sessionKey + visited}>
                              <Suspense fallback={<div className="empty-card">正在载入工作区…</div>}>
                                <PageComponent
                                  {...props}
                                  {...(visited === 'home'
                                    ? {
                                        addStudy: () => openCreate('study'),
                                        selectStudy: (id: string, target?: Page) =>
                                          void selectStudy(id, doc.id).then((ok) => {
                                            if (ok && target) navigateFor(doc.id, id, target)
                                          }),
                                      }
                                    : {})}
                                />
                              </Suspense>
                            </PageBoundary>
                          </div>
                        )
                      })}
                  </div>
                )
              })}
              {Object.values(documents).map((doc) => {
                const selectedStudy = doc.studies.find((s) => s.id === doc.active_study_id) || doc.studies[0]
                if (!selectedStudy) return null
                const selectedData = selectedStudy.datasets.find(
                    (d) => d.id === selectedStudy.active_dataset_id,
                  ),
                  selectedVersion = selectedData?.versions.find(
                    (v) => v.id === selectedData.active_version_id,
                  )
                const visited = new Set(
                  Object.values(workspaces)
                    .filter((w) => w.pid === doc.id)
                    .flatMap((w) => w.visited),
                )
                const props: DeskProps = {
                  openRun: (run) => openRun(run, doc.id),
                  requestedRun: requestedRuns[doc.id],
                  project: doc,
                  study: selectedStudy,
                  dataset: selectedData,
                  version: selectedVersion,
                  update,
                  refresh: () => refresh(doc.id),
                  navigate: (target) => navigateFor(doc.id, selectedStudy.id, target),
                  notify,
                }
                return (
                  <div key={`${doc.id}:shared`} hidden={doc.id !== activeId}>
                    {(['literature', 'paper'] as const)
                      .filter((p) => visited.has(p))
                      .map((sharedPage) => {
                        const PageComponent = components[sharedPage]
                        return (
                          <div key={sharedPage} hidden={page !== sharedPage}>
                            <PageBoundary resetKey={doc.id + sharedPage}>
                              <Suspense fallback={<div className="empty-card">正在载入工作区…</div>}>
                                <PageComponent {...props} />
                              </Suspense>
                            </PageBoundary>
                          </div>
                        )
                      })}
                  </div>
                )
              })}
            </main>
            <footer className="workspace-footer">
              <span>{pageInfo.hint}</span>
              <span>PSY-ANALYSIS · 本地研究工作台</span>
            </footer>
          </div>
        </div>
      )}
      <div className="toast-region" aria-live="polite">
        {notices.map((notice) => (
          <div
            className={`toast ${notice.kind}`}
            role={notice.kind === 'error' ? 'alert' : 'status'}
            key={notice.id}
          >
            {notice.kind === 'ok' ? <CheckCircle2 size={18} /> : <CircleHelp size={18} />}
            <span>{notice.message}</span>
            <button
              className="icon-btn"
              aria-label="关闭提示"
              onClick={() => setNotices((old) => old.filter((n) => n.id !== notice.id))}
            >
              <X size={15} />
            </button>
          </div>
        ))}
      </div>
      {action && (
        <div className="action-progress" role="status">
          <LoaderCircle size={15} className="spin" />
          {action}
        </div>
      )}
      {dialog === 'projects' && (
        <Modal
          title="切换研究项目"
          close={() => {
            if (!actionLock.current) setDialog(null)
          }}
          wide
        >
          {manager}
        </Modal>
      )}
      {(dialog === 'new' || dialog === 'study') && (
        <Modal
          title={dialog === 'new' ? '建立一个研究项目' : '添加一项研究'}
          close={() => {
            if (!actionLock.current) setDialog(null)
          }}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault()
              void create()
            }}
          >
            <p className="dialog-description">
              {dialog === 'new'
                ? '项目可以容纳多项问卷或实验研究，并共享文献和论文。'
                : '新研究独立保存数据与分析，共享这个项目的文献与论文。'}
            </p>
            <label className="field">
              {dialog === 'new' ? '项目名称' : '研究名称'}
              <input
                autoFocus
                required
                maxLength={120}
                value={name}
                placeholder={dialog === 'new' ? '例如，学习压力与睡眠质量' : '例如，研究二 · 行为实验'}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <div className="dialog-actions">
              <button className="btn" type="button" onClick={() => setDialog(null)}>
                取消
              </button>
              <button className="btn primary" disabled={!!action || !name.trim()} type="submit">
                {action ? <LoaderCircle size={15} className="spin" /> : <Plus size={16} />}创建
                {dialog === 'new' ? '项目' : '研究'}
              </button>
            </div>
          </form>
        </Modal>
      )}
      {dialog === 'mode' && project && (
        <Modal
          title="这个项目如何执行研究流程"
          close={() => {
            if (!actionLock.current) setDialog(null)
          }}
        >
          <p className="dialog-description">切换只影响后续操作。已经保存的数据、结果和手写内容都会保留。</p>
          <div className="mode-options">
            {(['manual', 'confirm', 'auto'] as Mode[]).map((m) => (
              <button
                key={m}
                className={project.mode === m ? 'selected' : ''}
                disabled={!!action}
                onClick={() => void setMode(m)}
              >
                <span className="mode-choice-dot">{project.mode === m && <Check size={12} />}</span>
                <div>
                  <strong>
                    {modeNames[m]}
                    {m === 'confirm' && <span className="pill subtle">推荐起点</span>}
                  </strong>
                  <p>{modeHints[m]}</p>
                </div>
                <ArrowRight size={17} />
              </button>
            ))}
          </div>
          <p className="mode-footnote">
            <ShieldCheck size={15} />
            自动化不会扩大外部服务、数据发送或费用授权。
          </p>
        </Modal>
      )}
      {dialog === 'help' && (
        <Modal
          title="关于研究工作台"
          close={() => {
            if (!actionLock.current) setDialog(null)
          }}
        >
          <div className="help-content">
            <p className="muted">正式版 · 桌面和浏览器共用本机项目。切换打开方式前，请先保存并退出工作台。</p>
            <p>一个项目可以包含多项研究。每项研究分别保存设计、数据与分析，共同使用文献库和论文。</p>
            <ol>
              <li>
                <strong>从任意一步开始。</strong>已有数据可以直接分析，有想法可以先整理文献与设计。
              </li>
              <li>
                <strong>保留每个版本。</strong>导入、清洗和计分形成新版本，分析记录标明来源。
              </li>
              <li>
                <strong>核对后进入论文。</strong>研究结果变化时，查看受影响的引用，再选择采用的版本。
              </li>
              <li>
                <strong>随时保留备份。</strong>使用左下角“备份项目”导出完整副本，通过“恢复备份”建立独立项目。
              </li>
            </ol>
            <p className="muted">外部平台数据通过文件导入。本地采集包和研究结果不要求上传到云端。</p>
          </div>
        </Modal>
      )}
    </>
  )
}

function LayersIcon() {
  return (
    <span className="mini-layers" aria-hidden="true">
      <FolderOpen size={15} />
    </span>
  )
}
