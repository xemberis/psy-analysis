import {
  Component,
  type ReactNode,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from 'react'
import {
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  Check,
  ClipboardList,
  FlaskConical,
  FolderOpen,
  FileText,
  ChevronDown,
  Play,
  Plus,
  RotateCcw,
  Save,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { api, download, json } from './api'
import type { DesignTask, DeskProps, Project } from './types'
import type { StroopDesignConfig } from './experiment/runtime/prng'
import Power, { type PowerPreset } from './Power'
import ItemReview from './ItemReview'
import { designSource, surveyDraft } from './legacyDesign'
import './design.css'

const ExperimentStudio = lazy(() => import('./experiment/ExperimentStudio'))
const PilotRunner = lazy(() => import('./experiment/PilotRunner'))
const BundleBuilder = lazy(() => import('./experiment/BundleBuilder'))

class ExperimentBoundary extends Component<
  { children: ReactNode; onReset: () => void },
  { failed: boolean }
> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div className="panel" role="alert">
        <h3>实验模块暂时未能加载</h3>
        <p className="muted">既有研究项目、问卷和统计分析不受影响。</p>
        <button
          type="button"
          className="btn"
          onClick={() => {
            this.setState({ failed: false })
            this.props.onReset()
          }}
        >
          返回研究设计
        </button>
      </div>
    )
  }
}

type Item = { id: string; text: string; min: number; max: number; reverse: boolean; dimension: string }
type Material = { id: string; name: string; data: string; mime?: string; width?: number; height?: number }
type Assignment = {
  mode: 'within' | 'participant' | 'fixed' | 'random'
  groups: string[]
  fixed_group?: string | null
}
type Trial = {
  condition: string
  stimulus: string
  key: string
  practice: boolean
  image_id?: string | null
  group?: string | null
}
type Design = {
  id: string
  version: string
  title: string
  kind: 'survey' | 'experiment' | 'bundle'
  engine?: string
  paradigm?: string
  instructions: string
  created_at: string
  items?: Item[]
  trials?: Trial[]
  formal_trials?: number
  practice_trials?: number
  blocks?: number
  colors?: { id: string; label: string; hex: string; key: string }[]
  timeout_ms?: number
  images?: Material[]
  assignment?: Assignment
  protocol_id?: string
}
type ProtocolVariable = { name: string; role: string; unit: string; definition: string }
type Evidence = {
  id: string
  title: string
  authors: string[]
  year: string
  journal: string
  doi: string
  evidence: string
  locator: string
  source_level: string
  verified: boolean
  abstract?: string
  note?: string
}
type Protocol = {
  id: string
  version: number
  title: string
  question: string
  hypotheses: string
  sample_rationale: string
  preregistration: string
  exclusion_criteria: string
  variables: ProtocolVariable[]
  literature_refs: string[]
  literature: Evidence[]
  created_at: string
  based_on?: string | null
}
type ProtocolDraft = {
  title: string
  question: string
  hypotheses: string
  sample_rationale: string
  preregistration: string
  exclusion_criteria: string
  variablesText: string
  literature_refs: string[]
}
const emptyProtocol = (): ProtocolDraft => ({
  title: '',
  question: '',
  hypotheses: '',
  sample_rationale: '',
  preregistration: '',
  exclusion_criteria: '',
  variablesText: '',
  literature_refs: [],
})
function protocolDraft(p: Protocol): ProtocolDraft {
  return {
    title: p.title,
    question: p.question,
    hypotheses: p.hypotheses,
    sample_rationale: p.sample_rationale,
    preregistration: p.preregistration,
    exclusion_criteria: p.exclusion_criteria,
    variablesText: p.variables.map((v) => `${v.name} | ${v.role} | ${v.unit} | ${v.definition}`).join('\n'),
    literature_refs: p.literature_refs.slice(),
  }
}
type Preview = { accepted: number; duplicates: number; interrupted: number; rows: number; reused_participants?: number }
type Draft = {
  title: string
  instructions: string
  kind: 'survey' | 'experiment'
  text: string
  low: number
  high: number
  timeout: number
  images: Material[]
  assignment: Assignment
  groupsText: string
}
const blank = (): Draft => ({
  title: '',
  instructions: '请根据您的实际情况完成任务。参加前请阅读研究者提供的研究说明。',
  kind: 'survey',
  text: '',
  low: 1,
  high: 5,
  timeout: 3000,
  images: [],
  assignment: { mode: 'within', groups: [] },
  groupsText: '组一\n组二',
})

function parsed(d: Draft): Item[] | Trial[] {
  const lines = d.text
    .split('\n')
    .map((x) => x.trim())
    .filter(Boolean)
  if (!lines.length) throw new Error('请先填写题目或试次内容')
  return d.kind === 'survey'
    ? lines.map((line, i) => {
        const cols = line.split('|').map((x) => x.trim())
        if (!cols[1]) throw new Error('请填写第 ' + (i + 1) + ' 道题的题干')
        return {
          id: cols[0] || `Q${i + 1}`,
          text: cols[1] || '',
          dimension: cols[2] || '总分',
          reverse: ['是', '反向', 'true', '1'].includes(cols[3] || ''),
          min: cols[4] ? Number(cols[4]) : d.low,
          max: cols[5] ? Number(cols[5]) : d.high,
        }
      })
    : lines.map((line) => {
        const cols = line.split('|').map((x) => x.trim())
        const stimulus = cols[1] || ''
        return {
          condition: cols[0] || '',
          stimulus: stimulus.startsWith('@') ? '' : stimulus,
          image_id: stimulus.startsWith('@') ? stimulus.slice(1) : null,
          key: (cols[2] || 'f').toLowerCase(),
          practice: ['练习', '是', 'true', '1'].includes(cols[3] || ''),
          group: cols[4] || null,
        }
      })
}

function ProtocolPanel({
  project,
  study,
  update,
  notify,
  active,
  powerPreset,
  onReturn,
}: Pick<DeskProps, 'project' | 'study' | 'update' | 'notify'> & {
  active: boolean
  powerPreset: PowerPreset | null
  onReturn: () => void
}) {
  const versions = (Array.isArray(study.protocols) ? study.protocols : []) as Protocol[]
  const initial = versions.find((p) => p.id === study.active_protocol_id) || versions.at(-1)
  const [view, setView] = useState(initial?.id || '')
  const [draft, setDraft] = useState<ProtocolDraft>(() =>
    initial ? protocolDraft(initial) : emptyProtocol(),
  )
  const [basedOn, setBasedOn] = useState<string | null>(initial?.id || null)
  const [editing, setEditing] = useState(!initial)
  const [dirty, setDirty] = useState(false)
  const [confirmed, setConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [warning, setWarning] = useState('')
  const [sources, setSources] = useState<Evidence[]>([])
  const [sourceError, setSourceError] = useState('')
  const key = `psy-protocol-draft-${project.id}-${study.id}`
  const record = versions.find((p) => p.id === view)
  const legacy = designSource(study.legacy_workspace)
  const liveProtocol = useRef({ editing, record })
  liveProtocol.current = { editing, record }
  const base = `/projects/${project.id}/studies/${study.id}`
  useEffect(() => {
    if (!active) return
    let alive = true
    api<Evidence[]>(`/projects/${project.id}/literature/preview`)
      .then((items) => {
        if (alive) {
          setSources(items)
          setSourceError('')
        }
      })
      .catch((e) => {
        if (alive) setSourceError(e instanceof Error ? e.message : '项目文献暂时无法读取')
      })
    return () => {
      alive = false
    }
  }, [project.id, project.revision, active])
  useEffect(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(key) || 'null')
      if (
        saved?.draft &&
        Object.keys(emptyProtocol())
          .filter((k) => k !== 'literature_refs')
          .every((k) => typeof saved.draft[k] === 'string') &&
        Array.isArray(saved.draft.literature_refs)
      ) {
        setDraft(saved.draft)
        setBasedOn(typeof saved.basedOn === 'string' ? saved.basedOn : null)
        setDirty(true)
        setEditing(true)
      }
    } catch {
      setWarning('研究方案草稿无法恢复，请核对后重新保存。')
    }
  }, [key])
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, source: `protocol-${study.id}`, dirty },
      }),
    )
    if (dirty) {
      try {
        sessionStorage.setItem(key, JSON.stringify({ draft, basedOn }))
        setWarning('')
      } catch {
        setWarning('研究方案草稿暂未缓存，请先保存新版本再关闭页面。')
      }
    }
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, source: `protocol-${study.id}`, dirty: false },
        }),
      )
    }
  }, [dirty, draft, basedOn, key, project.id, study.id])
  const patch = <K extends keyof ProtocolDraft>(field: K, value: ProtocolDraft[K]) => {
    setDraft((p) => ({ ...p, [field]: value }))
    setDirty(true)
    setConfirmed(false)
  }
  const save = async () => {
    setBusy(true)
    try {
      const variables = draft.variablesText
        .split('\n')
        .map((x) => x.trim())
        .filter(Boolean)
        .map((line) => {
          const [name = '', role = '', unit = '', definition = ''] = line.split('|').map((x) => x.trim())
          return { name, role, unit, definition }
        })
      const next = await api<Project>(
        `${base}/protocols`,
        json({ revision: project.revision, confirmed, based_on: basedOn, protocol: { ...draft, variables } }),
      )
      const savedStudy = next.studies.find((s) => s.id === study.id)
      const saved = ((savedStudy?.protocols || []) as Protocol[]).at(-1)
      if (!saved) throw new Error('未找到保存的方案，请刷新项目核对')
      update(next)
      setView(saved.id)
      setBasedOn(saved.id)
      setDraft(protocolDraft(saved))
      setDirty(false)
      setConfirmed(false)
      setEditing(false)
      try {
        sessionStorage.removeItem(key)
      } catch {}
      notify('研究方案已保存为新版本，旧版与文献证据快照保留')
    } catch (e) {
      notify(e instanceof Error ? e.message : '方案保存失败', 'error')
    } finally {
      setBusy(false)
    }
  }
  const startEdit = () => {
    if (record) {
      setDraft(protocolDraft(record))
      setBasedOn(record.id)
    } else {
      setDraft(emptyProtocol())
      setBasedOn(null)
    }
    setEditing(true)
    setDirty(true)
    setConfirmed(false)
  }
  const selectedSources = editing
    ? sources.filter((e) => draft.literature_refs.includes(e.id))
    : record?.literature || []
  const missing = editing ? draft.literature_refs.filter((id) => !sources.some((s) => s.id === id)) : []
  return (
    <section className="panel protocol-panel">
      <div className="row protocol-heading">
        <div>
          <h3>{editing ? '编写研究方案' : '已保存的研究方案'}</h3>
          <p className="muted">方案仅供研究者查看。可直接设计问卷或实验，稍后再补充方案。</p>
        </div>
        <div className="row">
          <span className="pill">{versions.length} 个版本</span>
          {!editing && (
            <button className="btn" onClick={startEdit}>
              <RotateCcw size={15} />
              基于此版修订
            </button>
          )}
        </div>
      </div>
      {legacy.proposals.length > 0 && (
        <details className="legacy-design">
          <summary>从旧项目继续研究方案</summary>
          <p className="muted">载入后请核对研究问题和样本依据，保存时会创建新版本。</p>
          {legacy.proposals.some((p) => p.label === '沿用实验方案') && (
            <>
              <p>{legacy.experimentType || '旧版实验'}只保存了设计摘要。试次、按键与刺激材料需重新填写。</p>
              {legacy.background && <p>原研究背景　{legacy.background}</p>}
            </>
          )}
          <div className="row">
            {legacy.proposals.map(({ label, ...fields }) => (
              <button
                key={label}
                className="btn"
                disabled={busy}
                onClick={() => {
                  if (dirty && !window.confirm('替换未保存的方案草稿？已保存版本会保留。')) return
                  setDraft({ ...emptyProtocol(), ...fields })
                  setBasedOn(null)
                  setDirty(true)
                  setConfirmed(false)
                  setEditing(true)
                  notify('已载入旧方案。请补全和核对后保存。')
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </details>
      )}
      <Power
        project={project}
        study={study}
        update={update}
        notify={notify}
        preset={powerPreset}
        onReturn={onReturn}
        onUse={(basis) => {
          const live = liveProtocol.current
          setDraft((prior) => {
            const next = !live.editing && live.record ? protocolDraft(live.record) : prior
            return {
              ...next,
              sample_rationale: next.sample_rationale.includes(basis)
                ? next.sample_rationale
                : [next.sample_rationale, basis].filter(Boolean).join('\n\n'),
            }
          })
          if (!live.editing && live.record) setBasedOn(live.record.id)
          setEditing(true)
          setDirty(true)
          setConfirmed(false)
        }}
      />
      {warning && (
        <p className="design-draft-warning" role="alert">
          {warning}
        </p>
      )}
      {!editing && record ? (
        <>
          <label className="field protocol-history">
            查看已保存版本
            <select aria-label="查看研究方案版本" value={view} onChange={(e) => setView(e.target.value)}>
              {versions
                .slice()
                .reverse()
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    版本 {p.version} · {p.title} · {new Date(p.created_at).toLocaleString()}
                  </option>
                ))}
            </select>
          </label>
          <div className="protocol-snapshot">
            <h4>{record.title}</h4>
            <dl>
              {(
                [
                  ['研究问题', record.question],
                  ['研究假设', record.hypotheses],
                  ['样本量依据', record.sample_rationale],
                  ['预注册编号或说明', record.preregistration],
                  ['排除标准', record.exclusion_criteria],
                ] as [string, string][]
              ).map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value || '待补充'}</dd>
                </div>
              ))}
            </dl>
            {record.variables.length > 0 && (
              <div className="protocol-variable-list">
                <h4>变量与单位</h4>
                {record.variables.map((v) => (
                  <div key={v.name}>
                    <strong>{v.name}</strong>
                    <span>{[v.role, v.unit].filter(Boolean).join(' · ') || '角色与单位待补充'}</span>
                    <p>{v.definition || '操作定义待补充'}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="protocol-form">
          <div className="protocol-fields">
            <label className="field">
              方案名称
              <input
                value={draft.title}
                maxLength={200}
                onChange={(e) => patch('title', e.target.value)}
                placeholder="可选，用于区分方案版本"
              />
            </label>
            <label className="field">
              研究问题
              <textarea
                aria-label="研究问题"
                rows={3}
                value={draft.question}
                maxLength={4000}
                onChange={(e) => patch('question', e.target.value)}
                placeholder="这项研究准备回答什么问题？"
              />
            </label>
            <label className="field">
              研究假设
              <textarea
                rows={3}
                value={draft.hypotheses}
                maxLength={12000}
                onChange={(e) => patch('hypotheses', e.target.value)}
                placeholder="可逐条记录方向、变量关系及验证方式；探索性研究可说明不设方向性假设"
              />
            </label>
            <label className="field">
              样本量依据
              <textarea
                aria-label="样本量依据"
                rows={3}
                value={draft.sample_rationale}
                maxLength={12000}
                onChange={(e) => patch('sample_rationale', e.target.value)}
                placeholder="目标人数、效应量来源、功效假设或实际约束，不自动补造依据"
              />
            </label>
          </div>
          <div className="protocol-fields">
            <label className="field">
              预注册编号或说明
              <textarea
                rows={2}
                value={draft.preregistration}
                maxLength={12000}
                onChange={(e) => patch('preregistration', e.target.value)}
                placeholder="填写已有编号、链接或尚未预注册的说明"
              />
              <small className="muted">这里只保存记录，不代替向注册平台正式提交。</small>
            </label>
            <label className="field">
              排除标准
              <textarea
                rows={3}
                value={draft.exclusion_criteria}
                maxLength={12000}
                onChange={(e) => patch('exclusion_criteria', e.target.value)}
                placeholder="区分参与者和试次排除，注明阈值、缺失和中断处理"
              />
            </label>
            <label className="field">
              变量、角色、单位与操作定义
              <textarea
                rows={5}
                value={draft.variablesText}
                onChange={(e) => patch('variablesText', e.target.value)}
                placeholder={
                  '压力得分 | 自变量 | 分 | 按量表规定计算均分\n反应时 | 因变量 | 毫秒 | 正确正式试次的被试内均值'
                }
              />
              <small className="muted">每行一项，格式为「名称 | 角色 | 单位 | 操作定义」。</small>
            </label>
          </div>
        </div>
      )}
      <div className="protocol-literature">
        <div className="row">
          <h4>
            <BookOpen size={16} /> {editing ? '选择项目文献' : '方案保存时的文献与证据'}
          </h4>
          <span className="muted">{editing ? draft.literature_refs.length : selectedSources.length} 篇</span>
        </div>
        {editing && sourceError && (
          <p role="alert" className="design-draft-warning">
            {sourceError}
          </p>
        )}
        {editing && sources.length === 0 && !sourceError && (
          <p className="muted">项目暂未添加文献，可先到文献工作区录入，方案仍能单独保存。</p>
        )}
        {editing && (
          <div className="protocol-literature-options">
            {sources.map((e) => (
              <label key={e.id}>
                <input
                  type="checkbox"
                  checked={draft.literature_refs.includes(e.id)}
                  onChange={(event) =>
                    patch(
                      'literature_refs',
                      event.target.checked
                        ? [...draft.literature_refs, e.id]
                        : draft.literature_refs.filter((id) => id !== e.id),
                    )
                  }
                />
                <span>
                  {e.title}
                  <small>
                    {e.authors.join('、') || '作者待补充'} · {e.year || '年份待补充'}
                  </small>
                </span>
              </label>
            ))}
          </div>
        )}
        {missing.map((id) => (
          <div className="protocol-missing" key={id}>
            <span>原关联文献已从项目移除 · {id}</span>
            <button
              className="btn ghost"
              onClick={() =>
                patch(
                  'literature_refs',
                  draft.literature_refs.filter((ref) => ref !== id),
                )
              }
            >
              取消关联
            </button>
          </div>
        ))}
        {selectedSources.map((e) => (
          <details className="protocol-evidence" key={e.id}>
            <summary>
              {e.title}
              <span>
                {e.source_level === 'fulltext' ? '全文' : e.source_level === 'abstract' ? '摘要' : '题录'} ·{' '}
                {e.verified ? '来源已核对' : '待核对'}
              </span>
            </summary>
            <p>
              {e.authors.join('、') || '作者待补充'} · {e.year || '年份待补充'}
              {e.journal ? ' · ' + e.journal : ''}
            </p>
            {e.doi && <p>DOI {e.doi}</p>}
            <blockquote>
              {e.evidence || e.abstract || '尚未记录原文证据，请勿据此补造研究结论。'}
              <footer>{e.locator || '证据定位待补充'}</footer>
            </blockquote>
            {e.note && <p>研究关系 · {e.note}</p>}
          </details>
        ))}
        {!editing && selectedSources.length === 0 && <p className="muted">该版本未关联文献。</p>}
      </div>
      {editing && (
        <div className="protocol-confirm">
          <label>
            <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
            我已核对上述记录，确认保存为新的方案版本。
          </label>
          <button
            className="btn primary"
            disabled={busy || !confirmed || !draft.question.trim() || missing.length > 0}
            onClick={() => void save()}
          >
            <Save size={16} />
            {busy ? '正在保存' : '确认保存方案版本'}
          </button>
        </div>
      )}
    </section>
  )
}

const tasks = [
  { id: 'protocol', name: '研究方案', icon: FileText },
  { id: 'survey', name: '问卷设计', icon: ClipboardList },
  { id: 'experiment', name: '行为实验', icon: FlaskConical },
  { id: 'receipts', name: '数据回收', icon: FolderOpen },
] as const

type EditorKind = Draft['kind']
type SavedDraft = Draft & { linkedProtocol?: string }

function readDraft(key: string, priorKey: string, kind: EditorKind) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) ?? sessionStorage.getItem(priorKey) ?? 'null')
    if (!saved || saved.kind !== kind) return {}
    if (
      typeof saved.title !== 'string' ||
      typeof saved.text !== 'string' ||
      !Array.isArray(saved.images) ||
      !saved.assignment ||
      typeof saved.groupsText !== 'string'
    )
      throw new Error()
    return { restored: saved as SavedDraft }
  } catch {
    return { warning: '本机草稿无法恢复，请核对设计内容。' }
  }
}

function useOperation(notify: DeskProps['notify']) {
  const [busy, setBusy] = useState(false)
  const attempt = async (fn: () => Promise<void>) => {
    setBusy(true)
    try {
      await fn()
    } catch (e) {
      notify(e instanceof Error ? e.message : '操作失败，请重试', 'error')
    } finally {
      setBusy(false)
    }
  }
  return { busy, attempt }
}

type DesignProps = Pick<DeskProps, 'project' | 'study' | 'update' | 'notify' | 'navigate'>

function DesignEditor({
  project,
  study,
  update,
  notify,
  kind,
  designs,
}: DesignProps & {
  kind: EditorKind
  designs: Design[]
}) {
  const { busy, attempt } = useOperation(notify)
  const { survey } = designSource(study.legacy_workspace)
  const protocols = (Array.isArray(study.protocols) ? study.protocols : []) as Protocol[]
  const base = `/projects/${project.id}/studies/${study.id}`
  const priorKey = `psy-design-draft-${project.id}-${study.id}`
  const draftKey = `${priorKey}-${kind}`
  const [{ restored, warning }] = useState(() => readDraft(draftKey, priorKey, kind))
  const [draft, setDraft] = useState<Draft>(() => restored ?? { ...blank(), kind })
  const [dirty, setDirty] = useState(!!restored)
  const [draftWarning, setDraftWarning] = useState(warning || '')
  const [expanded, setExpanded] = useState(true)
  const [protocol, setLinkedProtocol] = useState(restored?.linkedProtocol)
  const activeProtocol = typeof study.active_protocol_id === 'string' ? study.active_protocol_id : ''
  const linkedProtocol = protocol ?? activeProtocol
  const editor = useRef<HTMLElement>(null)
  const versions = useRef<HTMLElement>(null)
  const questions = useRef<HTMLTextAreaElement>(null)
  const questionId = useId()
  const focusEditor = () =>
    requestAnimationFrame(() => {
      editor.current?.querySelector('input')?.focus({ preventScroll: true })
      editor.current?.scrollIntoView({ block: 'start' })
    })

  // Older installations used a single key. Retire it only after its own editor
  // successfully caches or saves the draft; the other editor must not consume it.
  const clearPrior = useCallback(() => {
    const prior = sessionStorage.getItem(priorKey)
    if (prior && JSON.parse(prior)?.kind === kind) sessionStorage.removeItem(priorKey)
  }, [priorKey, kind])
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, source: `design-${study.id}-${kind}`, dirty },
      }),
    )
    if (dirty) {
      try {
        sessionStorage.setItem(draftKey, JSON.stringify({ ...draft, linkedProtocol }))
        clearPrior()
        setDraftWarning('')
      } catch {
        setDraftWarning('浏览器草稿空间不足，请先保存设计版本，关闭页面前不要丢弃未保存内容。')
      }
    }
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, source: `design-${study.id}-${kind}`, dirty: false },
        }),
      )
    }
  }, [dirty, draft, draftKey, project.id, study.id, linkedProtocol, kind, clearPrior])
  const change = <K extends keyof Draft>(k: K, v: Draft[K]) => {
    if (!dirty) setLinkedProtocol(linkedProtocol)
    setDraft((s) => ({ ...s, [k]: v }))
    setDirty(true)
  }
  const addQuestion = () => {
    const field = questions.current
    if (!field) return
    const prior = draft.text.trimEnd()
    const lines = prior.split('\n').filter((line) => line.trim())
    const ids = new Set(lines.map((line, i) => line.split('|')[0].trim().toUpperCase() || 'Q' + (i + 1)))
    let n = lines.length + 1
    while (ids.has('Q' + n)) n++
    // Reuse an unfinished row on a repeated tap, without adding a placeholder answer.
    const blank = /^Q\d+ \| (?= *\|)/m.exec(prior)
    const prefix = (prior ? prior + '\n' : '') + 'Q' + n + ' | '
    const offset = blank ? blank.index + blank[0].length : prefix.length
    if (!blank) change('text', prefix + ' | 总分 | 正向')
    field.focus()
    requestAnimationFrame(() => field.setSelectionRange(offset, offset))
  }
  const save = () =>
    attempt(async () => {
      const rows = parsed(draft)
      const assignment = {
        ...draft.assignment,
        groups: draft.groupsText
          .split('\n')
          .map((s) => s.trim())
          .filter(Boolean),
      }
      const next = await api<Project>(
        `${base}/designs`,
        json({
          revision: project.revision,
          protocol_id: linkedProtocol || null,
          design: {
            title: draft.title,
            kind: draft.kind,
            instructions: draft.instructions,
            ...(draft.kind === 'survey'
              ? { items: rows }
              : { trials: rows, timeout_ms: draft.timeout, images: draft.images, assignment }),
          },
        }),
      )
      update(next)
      setExpanded(false)
      setDirty(false)
      setLinkedProtocol(linkedProtocol)
      requestAnimationFrame(() => versions.current?.scrollIntoView({ block: 'nearest' }))
      try {
        sessionStorage.removeItem(draftKey)
        clearPrior()
      } catch {}
      notify('设计版本已保存，可以下载离线程序')
    })
  const edit = (d: Design) => {
    if (d.kind !== kind || (dirty && !window.confirm('替换未保存的设计草稿？已保存版本会保留。'))) return
    setDraft({
      title: d.title,
      instructions: d.instructions,
      kind: d.kind,
      low: d.items?.[0]?.min ?? 1,
      high: d.items?.[0]?.max ?? 5,
      timeout: d.timeout_ms ?? 3000,
      images: d.images || [],
      assignment: d.assignment || { mode: 'within', groups: [] },
      groupsText: d.assignment?.groups.join('\n') || '组一\n组二',
      text:
        d.kind === 'survey'
          ? (d.items || [])
              .map(
                (i) =>
                  `${i.id} | ${i.text} | ${i.dimension} | ${i.reverse ? '反向' : '正向'} | ${i.min} | ${i.max}`,
              )
              .join('\n')
          : (d.trials || [])
              .map(
                (t) =>
                  `${t.condition} | ${t.image_id ? '@' + t.image_id : t.stimulus} | ${t.key} | ${t.practice ? '练习' : '正式'} | ${t.group || ''}`,
              )
              .join('\n'),
    })
    setExpanded(true)
    setDirty(true)
    setLinkedProtocol(d.protocol_id || '')
    focusEditor()
  }
  const images = async (list: FileList | null) => {
    const chosen = Array.from(list || [])
    await attempt(async () => {
      const added: Material[] = []
      for (const file of chosen) {
        if (!['image/png', 'image/jpeg'].includes(file.type) || file.size > 256 * 1024)
          throw new Error('请选择单张不超过 256 KB 的 PNG 或 JPEG 图片')
        const data = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve(String(reader.result))
          reader.onerror = () => reject(new Error('图片读取失败'))
          reader.readAsDataURL(file)
        })
        let n = draft.images.length + added.length + 1
        while ([...draft.images, ...added].some((i) => i.id === 'image' + n)) n++
        added.push({ id: 'image' + n, name: file.name, data })
      }
      if ([...draft.images, ...added].reduce((n, i) => n + i.data.length, 0) > (2 * 1024 * 1024 * 4) / 3)
        throw new Error('设计图片总量不能超过 2 MB')
      change('images', [...draft.images, ...added])
    })
  }

  return (
    <div className="design-grid">
      <section ref={editor} className="panel design-editor">
        <div className="row">
          <h3>{kind === 'survey' ? '编辑问卷' : '编辑反应实验'}</h3>
          {dirty && <span className="muted">草稿未保存</span>}
          {kind === 'survey' && survey.items !== undefined && (
            <button
              className="btn"
              disabled={busy}
              onClick={() => {
                try {
                  const fields = surveyDraft(survey)
                  if (dirty && !window.confirm('替换未保存的设计草稿？已保存版本会保留。')) return
                  setDraft({ ...blank(), ...fields })
                  setExpanded(true)
                  setLinkedProtocol('')
                  setDirty(true)
                  notify('已载入旧问卷草稿')
                } catch (error) {
                  notify(error instanceof Error ? error.message : '旧问卷暂时无法读取', 'error')
                }
              }}
            >
              载入旧问卷草稿
            </button>
          )}
          {!expanded && !dirty && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setDraft({ ...blank(), kind })
                setLinkedProtocol(undefined)
                setExpanded(true)
                focusEditor()
              }}
            >
              <Plus size={15} />
              {kind === 'survey' ? '新建问卷' : '新建反应实验'}
            </button>
          )}
          <button
            type="button"
            className="btn ghost"
            aria-expanded={expanded}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? '收起编辑' : '展开编辑'}
          </button>
        </div>
        {draftWarning && (
          <p className="design-draft-warning" role="alert">
            {draftWarning}
          </p>
        )}
        {expanded && (
          <div className="stack">
            <label className="field">
              {kind === 'survey' ? '设计名称' : '反应实验名称'}
              <input
                value={draft.title}
                maxLength={200}
                placeholder={kind === 'survey' ? '例如 学习压力与睡眠量表' : '例如 词汇判断实验'}
                onChange={(e) => change('title', e.target.value)}
              />
            </label>
            {protocols.length > 0 && (
              <label className="field">
                关联研究方案版本
                <select
                  value={linkedProtocol}
                  onChange={(e) => {
                    setLinkedProtocol(e.target.value)
                    setDirty(true)
                  }}
                >
                  <option value="">暂不关联</option>
                  {protocols
                    .slice()
                    .reverse()
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        版本 {p.version} · {p.title}
                      </option>
                    ))}
                </select>
                <small className="muted">
                  关联只保留在研究内部，方案与文献证据不会进入参与者页面或回流文件。
                </small>
              </label>
            )}
            <label className="field">
              参与者说明
              <textarea
                rows={3}
                value={draft.instructions}
                maxLength={5000}
                onChange={(e) => change('instructions', e.target.value)}
              />
              <small className="muted">
                请填写研究目的、参与者权益、退出方式和联系途径，不预置未经确认的保密承诺。
              </small>
            </label>
            {draft.kind === 'survey' ? (
              <>
                <div className="design-number-row">
                  <label className="field">
                    最低分
                    <input
                      type="number"
                      min={0}
                      max={9}
                      value={draft.low}
                      onChange={(e) => change('low', Number(e.target.value))}
                    />
                  </label>
                  <label className="field">
                    最高分
                    <input
                      type="number"
                      min={1}
                      max={10}
                      value={draft.high}
                      onChange={(e) => change('high', Number(e.target.value))}
                    />
                  </label>
                </div>
                <div className="field">
                  <div className="row design-question-heading">
                    <label htmlFor={questionId}>题目，每行一道</label>
                    <button type="button" className="btn ghost" disabled={busy} onClick={addQuestion}>
                      <Plus size={15} />
                      添加题目
                    </button>
                  </div>
                  <textarea
                    ref={questions}
                    id={questionId}
                    className="design-lines"
                    rows={7}
                    value={draft.text}
                    onChange={(e) => change('text', e.target.value)}
                    placeholder={'Q1 | 我觉得难以放松 | 压力 | 正向\nQ2 | 我能从睡眠中恢复精力 | 睡眠 | 反向'}
                  />
                </div>
                <p className="design-format">
                  按「题号 | 题干 | 维度 | 正向或反向」填写，末尾可再加「| 最低分 |
                  最高分」覆盖单题量尺。回收保留原始分数，反向计分在数据工作区核对后进行。
                </p>
              </>
            ) : (
              <>
                <label className="field">
                  设计与分配方式
                  <select
                    value={draft.assignment.mode}
                    onChange={(e) =>
                      change('assignment', {
                        ...draft.assignment,
                        mode: e.target.value as Assignment['mode'],
                        fixed_group: e.target.value === 'fixed' ? draft.assignment.fixed_group : null,
                      })
                    }
                  >
                    <option value="within">被试内 · 所有人完成共同程序</option>
                    <option value="participant">被试间 · 参与者按安排选择组别</option>
                    <option value="fixed">被试间 · 研究者固定指定组别</option>
                    <option value="random">被试间 · 独立等概率随机分配</option>
                  </select>
                </label>
                {draft.assignment.mode !== 'within' && (
                  <>
                    <label className="field">
                      组别名称，每行一个
                      <textarea
                        rows={2}
                        value={draft.groupsText}
                        onChange={(e) => change('groupsText', e.target.value)}
                      />
                    </label>
                    {draft.assignment.mode === 'fixed' && (
                      <label className="field">
                        本次导出固定组别
                        <select
                          value={draft.assignment.fixed_group || ''}
                          onChange={(e) =>
                            change('assignment', { ...draft.assignment, fixed_group: e.target.value })
                          }
                        >
                          <option value="">请选择</option>
                          {draft.groupsText
                            .split('\n')
                            .map((s) => s.trim())
                            .filter(Boolean)
                            .map((s) => (
                              <option key={s}>{s}</option>
                            ))}
                        </select>
                      </label>
                    )}
                    <p className="design-format">
                      {draft.assignment.mode === 'random'
                        ? '每次新作答独立等概率分组，开始前保存分配记录，刷新与续答保留同组。不给出配额平衡或盲法保证。'
                        : '参与者选择与固定指定均不属于随机分配。固定组别需要分别保存对应版本后导出。'}
                    </p>
                  </>
                )}
                <div className="design-materials">
                  <div className="row">
                    <strong>图片素材</strong>
                    <label className="btn ghost design-image-upload">
                      添加本地图片
                      <input
                        type="file"
                        accept="image/png,image/jpeg"
                        multiple
                        aria-label="添加本地图片"
                        disabled={busy}
                        onChange={(e) => {
                          void images(e.target.files)
                          e.target.value = ''
                        }}
                      />
                    </label>
                  </div>
                  <p className="muted">
                    仅 PNG/JPEG，每张 256 KB 内，总量 2 MB
                    内。保存时校验像素和实际格式，图片直接内嵌离线程序。
                  </p>
                  {draft.images.map((i) => (
                    <div className="design-image" key={i.id}>
                      <img src={i.data} alt={i.name} />
                      <span>
                        <strong>@{i.id}</strong>
                        <small>{i.name}</small>
                      </span>
                      <button
                        className="btn ghost"
                        onClick={() =>
                          change(
                            'images',
                            draft.images.filter((x) => x.id !== i.id),
                          )
                        }
                      >
                        移除
                      </button>
                    </div>
                  ))}
                </div>
                <label className="field">
                  每试次超时（毫秒）
                  <input
                    type="number"
                    min={300}
                    max={60000}
                    step={100}
                    value={draft.timeout}
                    onChange={(e) => change('timeout', Number(e.target.value))}
                  />
                </label>
                <label className="field">
                  试次，按填写顺序执行
                  <textarea
                    className="design-lines"
                    rows={7}
                    value={draft.text}
                    onChange={(e) => change('text', e.target.value)}
                    placeholder={
                      '一致 | 红 | f | 练习\n一致 | @image1 | f | 正式 | 组一\n不一致 | 蓝 | j | 正式 | 组二'
                    }
                  />
                </label>
                <p className="design-format">
                  按「条件 | 文字或 @图片编号 | 正确按键 f/j | 练习或正式 |
                  被试组别」填写。末列留空表示所有组共有。记录实际组别、反应时、错误、超时与练习状态。精密计时需在目标设备校验。
                </p>
              </>
            )}
            <div className="row">
              <button
                className="btn primary"
                disabled={busy || !draft.title.trim() || !draft.text.trim()}
                onClick={save}
              >
                <Check size={16} />
                {busy ? '处理中' : '保存新设计版本'}
              </button>
              <span className="muted">保存新版本不会覆盖已有采集记录</span>
            </div>
          </div>
        )}
      </section>
      <aside className="stack">
        {kind === 'survey' && <ItemReview project={project} study={study} update={update} notify={notify} />}
        <section ref={versions} className="panel design-versions">
          <div className="row">
            <h3>{kind === 'survey' ? '已保存的问卷' : '已保存的反应实验'}</h3>
            <span className="pill">{designs.length}</span>
          </div>
          {designs.length === 0 ? (
            <div className="design-empty">
              {kind === 'survey' ? <ClipboardList size={28} /> : <FlaskConical size={28} />}
              <p>{kind === 'survey' ? '还没有保存的问卷' : '还没有保存的反应实验'}</p>
              <span className="muted">保存后可在这里下载离线程序</span>
            </div>
          ) : (
            designs
              .slice()
              .reverse()
              .map((d) => (
                <article key={d.id} className="design-version">
                  <div className="row">
                    <strong>{d.title}</strong>
                    <span className="pill">{d.kind === 'survey' ? '问卷' : '实验'}</span>
                  </div>
                  <p className="muted">
                    {d.kind === 'survey' ? `${d.items?.length} 道题目` : `${d.trials?.length} 个试次`} ·{' '}
                    {new Date(d.created_at).toLocaleDateString()} · {d.version.slice(0, 8)}
                    {d.protocol_id ? ' · 已关联内部方案' : ''}
                  </p>
                  <div className="row">
                    <button
                      className="btn primary"
                      disabled={busy}
                      onClick={() =>
                        attempt(async () => {
                          await download(
                            `${base}/designs/${d.id}/offline`,
                            'research-' + d.version.slice(0, 8) + '.html',
                          )
                          notify('已下载离线程序，正式采集前请先试答并回收一份记录')
                        })
                      }
                    >
                      <ArrowDownToLine size={15} />
                      离线程序
                    </button>
                    <button className="btn ghost" disabled={busy} onClick={() => edit(d)}>
                      <RotateCcw size={14} />
                      以此编辑
                    </button>
                  </div>
                </article>
              ))
          )}
        </section>
      </aside>
    </div>
  )
}

function ReceiptPanel({ project, study, update, navigate, notify }: DesignProps) {
  const { busy, attempt } = useOperation(notify)
  const base = `/projects/${project.id}/studies/${study.id}`
  const [files, setFiles] = useState<unknown[]>([])
  const [preview, setPreview] = useState<Preview | null>(null)
  const clearSelection = () => {
    setFiles([])
    setPreview(null)
  }
  const select = async (list: FileList | null) => {
    if (!list?.length) return
    const selected = Array.from(list)
    clearSelection()
    await attempt(async () => {
      if (selected.length > 500) throw new Error('一次最多选择 500 个结果文件')
      const content = []
      for (const file of selected) {
        if (file.size > 5 * 1024 * 1024) throw new Error(`${file.name} 超过 5 MB，请核对来源`)
        try {
          content.push(JSON.parse(await file.text()))
        } catch {
          throw new Error(`${file.name} 不是有效的 JSON 结果文件`)
        }
      }
      const checked = await api<Preview>(`${base}/receipts/preview`, json({ receipts: content }))
      setFiles(content)
      setPreview(checked)
    })
  }
  const commit = () =>
    attempt(async () => {
      const next = await api<Project>(
        `${base}/receipts`,
        json({ revision: project.revision, receipts: files }),
      )
      update(next)
      clearSelection()
      notify('本地记录已导入，原始记录和中断状态一并保留')
      navigate('data')
    })
  return (
    <div className="design-receipts stack">
      <section className="panel design-return">
        <div className="row">
          <h3>回收作答记录</h3>
          <FolderOpen size={19} />
        </div>
        <p className="muted">
          选择同一版本的问卷、实验或连测 JSON 文件。先核对新增、重复和中断记录，再确认导入。
        </p>
        <label className="design-upload">
          <Plus size={18} />
          <span>选择本地结果文件</span>
          <input
            type="file"
            accept=".json,application/json"
            multiple
            disabled={busy}
            aria-label="选择本地结果文件"
            onChange={(e) => {
              void select(e.target.files)
              e.target.value = ''
            }}
          />
        </label>
        {files.length > 0 && (
          <div className="row">
            <span className="muted">已选择 {files.length} 份文件</span>
            <button type="button" className="btn ghost" disabled={busy} onClick={clearSelection}>
              清除选择
            </button>
          </div>
        )}
        {preview && (
          <div className="design-preview" role="status">
            <div className="design-preview-numbers">
              <span>
                <strong>{preview.accepted}</strong>新增作答
              </span>
              <span>
                <strong>{preview.duplicates}</strong>重复文件
              </span>
              <span>
                <strong>{preview.interrupted}</strong>中断记录
              </span>
            </div>
            {preview.accepted === 0 && <p>没有可新增的记录，请核对文件是否已导入。</p>}
            {preview.reused_participants && (
              <p role="alert" className="design-draft-warning">
                有 {preview.reused_participants} 个匿名编号对应多份作答。按编号汇总会合并这些记录，请先核对是否为同一人。
              </p>
            )}
            {preview.interrupted > 0 && <p>中断记录会保留标记，分析前需明确是否纳入。</p>}
            <button className="btn primary" disabled={busy || preview.accepted === 0} onClick={commit}>
              确认导入 {preview.accepted} 份<ArrowRight size={15} />
            </button>
          </div>
        )}
      </section>
      <div className="design-footnote">
        <ShieldCheck size={17} />
        <span>作答文件只在本机处理。其他平台的表格请前往数据与计分导入。</span>
        <button className="btn ghost" onClick={() => navigate('data')}>
          导入外部数据
          <ArrowRight size={15} />
        </button>
      </div>
    </div>
  )
}

const paradigmNames: Record<StroopDesignConfig['paradigm'], string> = {
  stroop: 'Stroop 色词干扰',
  flanker: 'Flanker 侧翼冲突',
  go_nogo: 'Go/No-Go 反应抑制',
  n_back: 'N-back 工作记忆',
  recognition: '新旧词再认',
  custom_blocks: '自定义阶段',
  bundle: '问卷与实验连测',
}

export default function DesignPanel(props: DeskProps) {
  const { project, study, update, navigate, notify, designTask: task = 'protocol' } = props
  const { busy, attempt } = useOperation(notify)
  const prefix = useId()
  const tabList = useRef<HTMLDivElement>(null)
  const activeProtocol = typeof study.active_protocol_id === 'string' ? study.active_protocol_id : ''
  const [studioOpen, setStudioOpen] = useState(false)
  const [studioInitial, setStudioInitial] = useState<Partial<StroopDesignConfig> | null>(null)
  const [pilotDesign, setPilotDesign] = useState<StroopDesignConfig | null>(null)
  // The runner mounts a timeline in an effect. Expiring save notices must not restart it.
  const closePilot = useCallback(() => setPilotDesign(null), [])
  const [bundleOpen, setBundleOpen] = useState(false)
  const [powerPreset, setPowerPreset] = useState<PowerPreset | null>(null)
  const protocols = (Array.isArray(study.protocols) ? study.protocols : []) as Protocol[]
  const designs = (Array.isArray(study.designs) ? study.designs : []) as Design[]
  const jspsychDesigns = designs.filter(
    (d) => d.engine === 'jspsych_v8' && d.kind !== 'bundle',
  ) as unknown as StroopDesignConfig[]
  const bundleDesigns = designs.filter((d) => d.kind === 'bundle') as unknown as StroopDesignConfig[]
  const surveyDesigns = designs.filter((d) => d.kind === 'survey')
  const reactionDesigns = designs.filter((d) => d.kind === 'experiment' && d.engine !== 'jspsych_v8')
  const base = `/projects/${project.id}/studies/${study.id}`

  const modalOpen = studioOpen || !!pilotDesign || bundleOpen
  const panel = (id: DesignTask) => ({
    role: 'tabpanel',
    id: `${prefix}-panel-${id}`,
    'aria-labelledby': `${prefix}-tab-${id}`,
    hidden: task !== id,
    inert: modalOpen,
  })
  const choose = (id: DesignTask) => {
    if (task === id) return
    navigate('design', id)
    window.scrollTo({ top: 0, behavior: 'instant' })
  }
  return (
    <div className="design-view stack">
      <h2 className="sr-only">问卷与实验</h2>
      <div className="design-tabs" role="tablist" aria-label="设计与采集" ref={tabList} inert={modalOpen}>
        {tasks.map(({ id, name, icon: Icon }, index) => (
          <button
            type="button"
            key={id}
            id={`${prefix}-tab-${id}`}
            role="tab"
            aria-selected={task === id}
            aria-controls={`${prefix}-panel-${id}`}
            tabIndex={task === id ? 0 : -1}
            onClick={() => choose(id)}
            onKeyDown={(event) => {
              const next =
                event.key === 'Home'
                  ? 0
                  : event.key === 'End'
                    ? tasks.length - 1
                    : event.key === 'ArrowRight'
                      ? (index + 1) % tasks.length
                      : event.key === 'ArrowLeft'
                        ? (index + tasks.length - 1) % tasks.length
                        : -1
              if (next < 0) return
              event.preventDefault()
              tabList.current?.querySelectorAll('button')[next].focus()
              choose(tasks[next].id)
            }}
          >
            <Icon size={17} aria-hidden="true" />
            {name}
          </button>
        ))}
      </div>
      <div {...panel('protocol')}>
        <ProtocolPanel
          project={project}
          study={study}
          update={update}
          notify={notify}
          active={task === 'protocol'}
          powerPreset={powerPreset}
          onReturn={() => setPowerPreset(null)}
        />
      </div>
      <div {...panel('survey')}>
        <DesignEditor {...props} kind="survey" designs={surveyDesigns} />
      </div>
      <div {...panel('experiment')} className="stack">
        <section className="panel stack design-experiments" aria-label="经典实验范式">
          <div className="row design-experiment-heading">
            <div>
              <h3>行为实验工作室</h3>
              <p className="muted">
                {jspsychDesigns.length === 0
                  ? '工作室暂无实验。可从经典范式开始，也可自定义阶段。'
                  : 'Stroop、Flanker、Go/No-Go、N-back、再认及自定义阶段'}
              </p>
            </div>
            <div className="row">
              {surveyDesigns.length > 0 && jspsychDesigns.length > 0 && (
                <button type="button" className="btn" disabled={busy} onClick={() => setBundleOpen(true)}>
                  <Plus size={15} />
                  创建问卷+实验连测包
                </button>
              )}
              <button
                type="button"
                className="btn primary"
                disabled={busy}
                onClick={() => {
                  setStudioInitial({ protocol_id: activeProtocol || null })
                  setStudioOpen(true)
                }}
              >
                <Plus size={16} />
                新建行为实验
              </button>
            </div>
          </div>
          {jspsychDesigns.length > 0 && (
            <div className="stack">
              {jspsychDesigns
                .slice()
                .reverse()
                .map((exp) => {
                  const linkedDs = study.datasets.find(
                    (ds) => ds.collection_design_id === exp.id || ds.source_design_id === exp.id,
                  )
                  return (
                    <article key={exp.id} className="design-version">
                      <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                        <div>
                          <strong>{exp.title}</strong>
                          <p className="muted" style={{ margin: '4px 0 0' }}>
                            {paradigmNames[exp.paradigm] || exp.paradigm} ·{' '}
                            {exp.paradigm === 'recognition' ? '学习' : '练习'} {exp.practice_trials ?? 0} /
                            正式 {exp.formal_trials ?? 0} 试次 · {exp.blocks ?? 1} 区组 ·{' '}
                            {exp.version.slice(0, 8)}
                          </p>
                        </div>
                        <span className="pill">jsPsych 8</span>
                      </div>
                      <div className="row" style={{ flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn"
                          disabled={busy}
                          onClick={() => {
                            setStudioInitial(exp)
                            setStudioOpen(true)
                          }}
                        >
                          编辑实验
                        </button>
                        <button
                          type="button"
                          className="btn primary"
                          disabled={busy}
                          onClick={() => {
                            if (exp.paradigm === 'custom_blocks' && exp.stages?.slice(0, -1).some((s) => s.kind === 'ending')) {
                              notify('结束页后还有任务。请编辑实验，将结束页移至末尾并保存新版本。', 'error')
                              return
                            }
                            setPilotDesign(exp)
                          }}
                        >
                          <Play size={14} />
                          试跑预览
                        </button>
                        <button
                          type="button"
                          className="btn"
                          disabled={busy}
                          onClick={() =>
                            attempt(async () => {
                              await download(
                                `${base}/designs/${exp.id}/offline`,
                                `${exp.paradigm}-${exp.version.slice(0, 8)}.html`,
                              )
                              notify('已导出单文件断网程序（内置 jsPsych 8，零联网依赖）')
                            })
                          }
                        >
                          <ArrowDownToLine size={14} />
                          导出离线程序
                        </button>
                        <details className="design-extras">
                          <summary>
                            更多操作 <ChevronDown size={14} />
                          </summary>
                          <div className="row">
                            <button
                              type="button"
                              className="btn ghost"
                              disabled={busy}
                              onClick={() =>
                                attempt(async () => {
                                  await download(
                                    `${base}/designs/${exp.id}/jspsych-project`,
                                    `jspsych-project-${exp.version.slice(0, 8)}.zip`,
                                  )
                                  notify('已导出完整 jsPsych 8 本地可编辑工程包（ZIP，零 CDN）')
                                })
                              }
                            >
                              导出工程 ZIP
                            </button>
                            <button
                              type="button"
                              className="btn ghost"
                              disabled={busy}
                              onClick={() =>
                                attempt(async () => {
                                  const next = await api<Project>(
                                    `${base}/designs/${exp.id}/synthetic-dryrun`,
                                    json({ revision: project.revision, n_participants: 12 }),
                                  )
                                  update(next)
                                  notify(
                                    '已生成 12 名合成演练被试（与真实数据隔离），前往数据工作区体验一键汇总',
                                  )
                                  navigate('data')
                                })
                              }
                            >
                              <Sparkles size={14} />
                              生成演练数据（12 人）
                            </button>
                          </div>
                        </details>
                        {linkedDs && (
                          <button type="button" className="btn ghost" onClick={() => navigate('data')}>
                            查看数据
                            <ArrowRight size={14} />
                          </button>
                        )}
                      </div>
                    </article>
                  )
                })}
            </div>
          )}
          {bundleDesigns.length > 0 && (
            <div className="stack">
              {bundleDesigns
                .slice()
                .reverse()
                .map((b) => (
                  <article key={b.id} className="design-version">
                    <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                      <div>
                        <strong>{b.title}</strong>
                        <p className="muted" style={{ margin: '4px 0 0' }}>
                          一包连测：{b.survey_title || '问卷'} → {b.experiment_title || '行为实验'} ·{' '}
                          {b.version.slice(0, 8)}
                        </p>
                      </div>
                      <span className="pill">问卷+实验连测</span>
                    </div>
                    <div className="row">
                      <button
                        type="button"
                        className="btn primary"
                        disabled={busy}
                        onClick={() =>
                          attempt(async () => {
                            await download(
                              `${base}/designs/${b.id}/offline`,
                              `bundle-${b.version.slice(0, 8)}.html`,
                            )
                            notify('已导出单文件「问卷+实验」连测程序（共用同一匿名编号）')
                          })
                        }
                      >
                        <ArrowDownToLine size={14} />
                        导出连测离线程序
                      </button>
                    </div>
                  </article>
                ))}
            </div>
          )}
        </section>

        <details className="design-reaction">
          <summary>
            <ChevronDown size={16} />
            <span>基础反应实验</span>
            <span className="reaction-expand">展开配置</span>
            <span className="reaction-collapse">收起配置</span>
            <small>逐行编排文字或图片试次，可设置分组</small>
            {reactionDesigns.length > 0 && <span className="pill">{reactionDesigns.length} 个版本</span>}
          </summary>
          <DesignEditor {...props} kind="experiment" designs={reactionDesigns} />
        </details>
      </div>
      <div {...panel('receipts')}>
        <ReceiptPanel {...props} />
      </div>
      {bundleOpen && (
        <ExperimentBoundary onReset={() => setBundleOpen(false)}>
          <Suspense fallback={<div className="panel">正在加载一包连测配置…</div>}>
            <BundleBuilder
              project={project}
              study={study}
              surveys={surveyDesigns}
              experiments={jspsychDesigns}
              update={update}
              notify={notify}
              onClose={() => setBundleOpen(false)}
            />
          </Suspense>
        </ExperimentBoundary>
      )}
      {studioOpen && (
        <ExperimentBoundary onReset={() => setStudioOpen(false)}>
          <Suspense fallback={<div className="panel">正在加载行为实验工作室…</div>}>
            <ExperimentStudio
              project={project}
              study={study}
              initial={studioInitial}
              protocols={protocols}
              update={update}
              notify={notify}
              onClose={() => setStudioOpen(false)}
              onSavedAndPilot={(saved) => {
                setStudioOpen(false)
                setPilotDesign(saved)
              }}
              onOpenPower={setPowerPreset}
            />
          </Suspense>
        </ExperimentBoundary>
      )}
      {pilotDesign && (
        <ExperimentBoundary onReset={() => setPilotDesign(null)}>
          <Suspense fallback={<div className="panel">正在按需加载 jsPsych 8 试跑引擎…</div>}>
            <PilotRunner
              projectId={project.id}
              studyId={study.id}
              design={pilotDesign}
              onClose={closePilot}
              notify={notify}
            />
          </Suspense>
        </ExperimentBoundary>
      )}
    </div>
  )
}
