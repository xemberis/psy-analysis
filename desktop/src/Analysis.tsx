import { useState, useEffect, useRef } from 'react'
import { LoaderCircle, RefreshCw, Clock3, CheckCircle2, AlertCircle } from 'lucide-react'
import AnalysisTasks, { RequestElapsed } from './AnalysisTasks'
import { buildPlan, planIdentity, layoutOf, alignGroups } from './analysisState'
import type { DeskProps, Meta, Plan, Project, Run, RunResult, ResultTable } from './types'
import { api, json } from './api'
import { JsonField, ResultCharts, Scripts } from './AnalysisFields'
import ExperimentAnalysisCard, { type RecommendedAnalysis } from './experiment/ExperimentAnalysisCard'
import { isExternalBatch } from './shellState'
import './analysis.css'

export interface Field {
  example?: string
  help?: string
  key: string
  label: string
  type: 'number' | 'json' | 'select'
  default: unknown
  min?: number
  max?: number
  step?: number
  required?: boolean
  choices?: { value: unknown; label: string }[]
}
interface Method {
  id: string
  label: string
  category: string
  min_vars: number
  max_vars: number
  group_count: number
  description: string
  fields: Field[]
  layouts?: Record<'long' | 'wide', { min_vars: number; max_vars: number; group_count: number }>
}
type Profile = { name: string; kind: string; missing: number; unique: number }
const states = {
  queued: '排队中',
  running: '计算中',
  cancelled: '已取消',
  failed: '运行失败',
  success: '已完成',
  interrupted: '上次中断',
}
const intents: [RegExp, string][] = [
  [/不变性|mgcfa/i, 'measurement_invariance'],
  [/链式中介|串联中介/, 'serial_mediation'],
  [/调节.*中介|中介.*调节/, 'moderated_mediation'],
  [/分层回归/, 'hierarchical_regression'],
  [/有序.*回归/, 'ordinal_logistic'],
  [/多项.*回归|多分类/, 'multinomial_logistic'],
  [/逻辑回归|二分类|logistic/i, 'logistic'],
  [/混合.*方差/, 'mixed_anova'],
  [/多元方差/, 'manova'],
  [/双因素.*重复测量|两因素.*被试内|全被试内/, 'two_way_rm_anova'],
  [/重复测量/, 'repeated_anova'],
  [/双因素|两因素/, 'two_way_anova'],
  [/协方差/, 'ancova'],
  [/方差齐性/, 'levene_test'],
  [/正态/, 'normality_test'],
  [/单样本/, 'one_sample_ttest'],
  [/点二列/, 'point_biserial'],
  [/拟合优度/, 'chi_square_gof'],
  [/卡方/, 'chi_square'],
  [/重测/, 'test_retest'],
  [/分半/, 'split_half'],
  [/组内相关/, 'icc'],
  [/共同方法/, 'common_method_bias'],
  [/区分效度/, 'discriminant_validity'],
  [/效标/, 'criterion_validity'],
  [/内容效度/, 'cvi'],
  [/交叉滞后|clpm/i, 'clpm'],
  [/增长模型/, 'lgcm'],
  [/验证性因[素子]/, 'cfa'],
  [/探索性因[素子]/, 'efa'],
  [/结构方程/, 'sem'],
  [/多层|混合效应/, 'hlm'],
  [/元分析/, 'meta'],
  [/信号检测/, 'sdt'],
  [/偏相关/, 'partial_corr'],
  [/等级相关|spearman/i, 'spearman'],
  [/相关|关系|关联/, 'pearson'],
  [/配对|前后测/, 'paired_ttest'],
  [/方差分析/, 'anova'],
  [/两组|独立样本/, 'ttest'],
  [/回归|预测/, 'regression'],
  [/信度|一致性/, 'reliability'],
  [/描述|均值|平均/, 'descriptive'],
  [/中介/, 'mediation'],
  [/调节/, 'moderation'],
]
function optionsOf(m: Method, options: Meta = {}) {
  return Object.fromEntries(
    m.fields.map((f) => {
      const v = options[f.key] ?? f.default
      return [f.key, f.type === 'json' ? JSON.stringify(v) : v]
    }),
  )
}
function tableView(t: ResultTable, i: number) {
  return <TableDetail key={i} table={t} />
}
function shortValue(c: unknown) {
  if (c === null) return '—'
  if (typeof c !== 'number' || Number.isInteger(c)) return String(c)
  if (Math.abs(c) < 0.0001) return c.toExponential(3)
  const compact = Number(c.toPrecision(6))
  return Math.abs(compact) === 1 && Math.abs(c) < 1 ? String(c) : String(compact)
}
function plotCoefficient(value: unknown) {
  if (typeof value !== 'number') return '—'
  const compact = Number(value.toFixed(3))
  if (Math.abs(compact) === 1 && Math.abs(value) < 1) return compact < 0 ? '≈−1' : '≈1'
  if (compact === 0 && value !== 0) return '≈0'
  return String(compact)
}
function TableDetail({ table: t }: { table: ResultTable }) {
  const [precise, setPrecise] = useState(false)
  const rounded = t.rows.some((row) => row.some((c) => typeof c === 'number' && shortValue(c) !== String(c)))
  return (
    <section className="an-table">
      <div className="row an-split">
        <h3>{t.title}</h3>
        {rounded && (
          <button className="an-link" aria-pressed={precise} onClick={() => setPrecise(!precise)}>
            {precise ? '简洁显示' : '显示记录精度'}
          </button>
        )}
      </div>
      <div tabIndex={0} role="region" aria-label={t.title}>
        <table>
          <thead>
            <tr>
              {t.columns.map((s, j) => (
                <th key={j}>{s}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {t.rows.map((r, j) => (
              <tr key={j}>
                {r.map((c, k) => (
                  <td key={k} title={c === null ? undefined : String(c)}>
                    {precise && c !== null ? String(c) : shortValue(c)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
function CorrelationPlot({ result }: { result: RunResult }) {
  const pairs = result.tables.find((t) => t.columns.includes('相关系数'))
  if (!pairs) return null
  const idx = pairs.columns.indexOf('相关系数')
  const lo = pairs.columns.findIndex((c) => c.includes('CI 下限'))
  const hi = pairs.columns.findIndex((c) => c.includes('CI 上限'))
  const x = (n: number) => 160 + 154 * n
  return (
    <figure className="an-plot">
      <figcaption>相关系数{lo >= 0 && hi >= 0 ? '与置信区间' : ''} · 最多展示 10 对</figcaption>
      {pairs.rows.slice(0, 10).map((r, i) => (
        <div className="an-pair" key={i}>
          <span>
            {String(r[0])} × {String(r[1])}
          </span>
          <svg viewBox="0 0 320 26" aria-hidden>
            <path d="M6 13H314 M160 0V26" stroke="var(--border)" />
            {typeof r[lo] === 'number' && typeof r[hi] === 'number' && (
              <line
                x1={x(Number(r[lo]))}
                x2={x(Number(r[hi]))}
                y1="13"
                y2="13"
                stroke="#70ab91"
                strokeWidth="4"
                strokeLinecap="round"
              />
            )}
            {typeof r[idx] === 'number' && (
              <circle cx={x(Number(r[idx]))} cy="13" r="5.5" fill="var(--accent)" />
            )}
          </svg>
          <b title={r[idx] === null ? undefined : String(r[idx])}>{plotCoefficient(r[idx])}</b>
        </div>
      ))}
      <div className="an-pair">
        <span />
        <div className="an-axis">
          <span>−1</span>
          <span>0</span>
          <span>+1</span>
        </div>
      </div>
    </figure>
  )
}
function sample(result: RunResult) {
  const n = result.n_range
  return Array.isArray(n) && n[0] !== n[1] ? n.join('–') : (result.n ?? '未知')
}
function Output({
  record,
  base,
  adopt,
  adopted,
  disabled,
}: {
  record: Run
  base: string
  adopt: () => void
  adopted: boolean
  disabled: boolean
}) {
  const result = record.result
  if (!result) return null
  return (
    <div className="an-output">
      <div className="row an-split">
        <h2>{result.title}</h2>
        {record.stale ? (
          <span className="an-warn">历史结果 · 仅供核对</span>
        ) : (
          <button className="btn primary" disabled={disabled || adopted} onClick={adopt}>
            {adopted ? '已加入论文' : '加入论文'}
          </button>
        )}
      </div>
      <div className="an-scope">
        有效 N = {sample(result)} {String(result.unit ?? '')}　·　{record.plan.variables.join('、')}　
        {record.plan.groups?.join('、')}
      </div>
      <p className="an-summary">{result.summary}</p>
      {'suggestion' in record && (
        <details>
          <summary>规则生成的结果草稿</summary>
          <p>{String(record.suggestion)}</p>
          <small>这段文字留在分析记录中，尚未写入手稿。</small>
        </details>
      )}
      <CorrelationPlot result={result} />
      {!result.summary_only && (
        <ResultCharts url={base.split('/studies/')[0] + '/runs/' + record.id + '/figures'} />
      )}
      {result.warnings.map((w, i) => (
        <p key={i} className={w === result.precision ? 'muted' : 'an-warn'}>
          {w}
        </p>
      ))}
      {result.tables.map(tableView)}
      <details>
        <summary>输入、处理与软件版本</summary>
        <pre>
          {JSON.stringify(
            {
              数据版本: record.version_id,
              设置: record.plan,
              处理: result.preprocessing,
              统计量: result.statistics,
              内核: result.settings,
              软件: result.versions,
            },
            null,
            2,
          )}
        </pre>
      </details>
      {!result.summary_only && <Scripts url={base + '/runs/' + record.id} />}
    </div>
  )
}

type Attempt = {
  id: string
  plan: Plan
  sentAt: string
  phase: 'sending' | 'uncertain'
  editRevision: number
}
type Draft = {
  editRevision: number
  reapply: boolean
  method: string
  variables: string[]
  groups: string[]
  options: Meta
  advanced: boolean
  phrase: string
  selected: string
  compare: string
  edited: boolean
  proposed: boolean
}
type Cache = { drafts: Map<string, Draft>; attempts: Map<string, Attempt> }

export default function Analysis(props: DeskProps) {
  const cache = useRef<Cache>({ drafts: new Map(), attempts: new Map() })
  if (!props.dataset || !props.version)
    return (
      <div className="panel stack">
        <h2>先准备一份数据</h2>
        <p>导入表格或回收问卷与实验记录后，即可开始分析。</p>
        <div className="row">
          <button className="btn primary" onClick={() => props.navigate('data')}>
            导入数据
          </button>
          <button className="btn" onClick={() => props.navigate('design', 'protocol')}>
            设计研究
          </button>
        </div>
      </div>
    )
  return (
    <Workbench
      key={[props.project.id, props.study.id, props.dataset.id, props.version.id].join(':')}
      {...props}
      cache={cache.current}
    />
  )
}
function Workbench({
  project,
  study,
  dataset,
  version,
  update,
  notify,
  navigate,
  refresh,
  requestedRun,
  openRun,
  cache,
}: DeskProps & { cache: Cache }) {
  const ds = dataset!,
    v = version!
  const base = '/projects/' + project.id + '/studies/' + study.id
  const scope = [project.id, study.id, ds.id, v.id].join(':')
  const savedDraft = cache.drafts.get(scope)
  const history = study.runs.filter((r) => r.dataset_id === ds.id).reverse()
  const current = history.filter((r) => r.version_id === v.id && !r.stale)
  const busy = current.filter((r) => ['queued', 'running'].includes(r.status))
  const studyTasks = study.runs.filter((r) => r.status === 'queued' || r.status === 'running')
  const sendLock = useRef(false)
  const edits = useRef(savedDraft?.editRevision ?? 0)
  const liveRegion = useRef<HTMLDivElement>(null)
  const [edited, setEdited] = useState(savedDraft?.edited ?? false)
  const [metadataTry, setMetadataTry] = useState(0)
  const [attempt, setAttempt] = useState<Attempt | undefined>(cache.attempts.get(scope))
  const [optimistic, setOptimistic] = useState<Run | null>(null)
  const [methodQuery, setMethodQuery] = useState('')
  const [aliases, setAliases] = useState<Record<string, string>>({})
  const drafts = useRef<Record<string, { variables: string[]; groups: string[]; options: Meta }>>({})
  const [methods, setMethods] = useState<Method[]>([])
  const [profile, setProfile] = useState<Profile[]>([])
  const [recommendations, setRecommendations] = useState<{ scope: string; items: RecommendedAnalysis[] }>()
  const [error, setError] = useState('')
  const [advanced, setAdvanced] = useState(savedDraft?.advanced ?? false)
  const [phrase, setPhrase] = useState(savedDraft?.phrase ?? '')
  const [filter, setFilter] = useState('')
  const [method, setMethod] = useState('pearson')
  const [variables, setVars] = useState<string[]>([])
  const [groups, setGroups] = useState<string[]>([])
  const [options, setOptions] = useState<Meta>({})
  const [pending, setPending] = useState(false)
  const [selected, setSelected] = useState(savedDraft?.selected ?? '')
  const [compare, setCompare] = useState(savedDraft?.compare ?? '')
  const [proposed, setProposed] = useState(false)
  const [reapply, setReapply] = useState(savedDraft?.reapply ?? false)
  useEffect(() => {
    if (requestedRun?.study === study.id && requestedRun.dataset === ds.id) {
      setSelected(requestedRun.id)
      setCompare('')
    }
  }, [requestedRun])
  const rawMethod = methods.find((x) => x.id === method)
  const m = rawMethod ? layoutOf(rawMethod, variables, options) : undefined
  const latest = current.find((r) => r.status === 'success')
  const chosen = history.find((r) => r.id === selected) ?? latest
  const other = history.find((r) => r.id === compare && r.id !== chosen?.id)
  const tasks =
    optimistic &&
    !studyTasks.some((r) => r.id === optimistic.id) &&
    !study.runs.some((r) => r.id === optimistic.id && !['queued', 'running'].includes(r.status))
      ? [...studyTasks, optimistic]
      : studyTasks
  const localBusy = !!attempt && attempt.phase === 'sending'
  useEffect(() => {
    if ((tasks.length || attempt) && liveRegion.current && !liveRegion.current.closest('[hidden]'))
      liveRegion.current.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [!!tasks.length || !!attempt])
  function markEdited() {
    edits.current++
    setEdited(true)
  }
  function setAttemptState(next?: Attempt) {
    if (next) cache.attempts.set(scope, next)
    else cache.attempts.delete(scope)
    setAttempt(next)
  }
  useEffect(() => {
    if (optimistic && study.runs.some((r) => r.id === optimistic.id)) setOptimistic(null)
    if (!attempt) return
    const known = study.runs.find((r) => 'request_id' in r && r.request_id === attempt.id)
    if (known) {
      if (edits.current === attempt.editRevision) setEdited(false)
      setAttemptState()
      setSelected(known.id)
      setCompare('')
    }
  }, [study.runs, attempt?.id, attempt?.phase])
  useEffect(() => {
    const detail = { projectId: project.id, source: 'analysis:' + scope, dirty: edited || !!attempt }
    window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail }))
    return () => {
      window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail: { ...detail, dirty: false } }))
    }
  }, [edited, attempt, project.id, scope])
  useEffect(() => {
    if (!m) return
    cache.drafts.set(scope, {
      editRevision: edits.current,
      reapply,
      method,
      variables,
      groups,
      options,
      advanced,
      phrase,
      selected,
      compare,
      edited,
      proposed,
    })
  }, [
    scope,
    reapply,
    method,
    variables,
    groups,
    options,
    advanced,
    phrase,
    selected,
    compare,
    edited,
    proposed,
    m?.id,
  ])
  const label = (id: string) => methods.find((x) => x.id === id)?.label || id
  const runName = (r: Run) =>
    'V' +
    (ds.versions.findIndex((item) => item.id === r.version_id) + 1) +
    ' · ' +
    label(r.plan.method) +
    ' · ' +
    r.plan.variables.join('、') +
    ' · ' +
    new Date(r.created_at).toLocaleTimeString()
  useEffect(() => {
    let live = true
    Promise.all([
      api<Method[]>('/methods'),
      api<Record<string, string>>('/methods/compatibility').catch(() => ({})),
      api<{ profile: Profile[]; recommended_analyses?: RecommendedAnalysis[] }>(base + '/datasets/' + ds.id + '/versions/' + v.id + '?limit=1'),
    ])
      .then(([catalog, routes, preview]) => {
        if (!live) return
        if (!catalog.length) throw new Error('没有读取到可用方法，请重试或检查本机环境。')
        setError('')
        setProfile(preview.profile)
        setRecommendations({ scope, items: preview.recommended_analyses || [] })
        setAliases(routes)
        setMethods(catalog)
        const cached = cache.drafts.get(scope)
        const prev =
          cached && catalog.some((x) => x.id === cached.method)
            ? {
                method: cached.method,
                variables: cached.variables,
                groups: cached.groups,
                options: cached.options,
              }
            : current.find(
                (r) =>
                  ['queued', 'running', 'success'].includes(r.status) &&
                  catalog.some((x) => x.id === r.plan.method),
              )?.plan
        const nums = preview.profile
          .filter(
            (c) =>
              c.kind === 'number' &&
              !/^(id|编号|序号|参与者|被试编号|participant_id|duration_ms|design_version|trial_index|receipt_id)$/i.test(
                c.name,
              ),
          )
          .map((c) => c.name)
        const def =
          catalog.find((x) => x.id === (prev?.method ?? (nums.length >= 2 ? 'pearson' : 'descriptive'))) ??
          catalog.find((x) => x.id === 'descriptive') ??
          catalog[0]
        setMethod(def.id)
        const loadedOptions = cached?.method === def.id ? cached.options : optionsOf(def, prev?.options)
        setOptions(loadedOptions)
        const loadedVars = (prev?.variables ?? (project.mode === 'manual' ? [] : nums.slice(0, 2))).filter(
          (c) => v.columns.includes(c),
        )
        const loadedGroups = (prev?.groups ?? []).map((c) => (v.columns.includes(c) ? c : ''))
        const layout = layoutOf(def, loadedVars, loadedOptions)
        setGroups(
          def.id === 'mixed_anova' && layout.group_count === 1 && loadedGroups.length === 2
            ? [loadedGroups[1]]
            : loadedGroups,
        )
        setVars(loadedVars)
        setProposed(cached?.proposed ?? (!prev && project.mode !== 'manual' && nums.length > 0))
        if (!cached && layout.fields.some((f) => f.required)) setAdvanced(true)
      })
      .catch((e) => {
        if (live) setError(e.message)
      })
    return () => {
      live = false
    }
  }, [base, ds.id, v.id, metadataTry])
  function choose(id: string, plan?: Plan) {
    const next = methods.find((x) => x.id === id)
    if (!next) return notify('该历史方法需要在原工作台核对。', 'error')
    markEdited()
    drafts.current[method] = { variables, groups, options }
    const prior = plan ? undefined : drafts.current[id]
    const targetOptions = prior?.options ?? optionsOf(next, plan?.options)
    const incoming = (plan?.variables ?? prior?.variables ?? variables).filter((x) => v.columns.includes(x))
    const target = layoutOf(next, incoming, targetOptions)
    const nextVariables = incoming.slice(0, target.max_vars || Infinity)
    let nextGroups = (plan?.groups ?? prior?.groups ?? groups).map((x) => (v.columns.includes(x) ? x : ''))
    if (id === 'mixed_anova' && target.group_count === 1 && nextGroups.length === 2)
      nextGroups = [nextGroups[1]]
    setMethodQuery('')
    setMethod(id)
    setOptions(targetOptions)
    setProposed(false)
    setVars(nextVariables)
    setGroups(nextGroups.slice(0, target.group_count))
    if (plan && 'legacy' in plan)
      notify('已载入旧版可识别的字段。请对照历史设置核对角色、参数与编码后再运行。')
    if (target.fields.some((f) => f.required)) setAdvanced(true)
  }

  function interpret() {
    const match = intents.find(([pattern]) => pattern.test(phrase))
    const direct = methods.find((x) => phrase.toLowerCase().includes(x.label.toLowerCase()))
    const id =
      direct?.id ??
      match?.[1] ??
      aliases[phrase.trim().toLowerCase()] ??
      methods.find((x) => x.id === phrase.trim().toLowerCase())?.id
    if (!id) return notify('请写明分析目的，如相关、回归、信度、前后测，或直接选择方法。', 'error')
    const found: string[] = []
    let rest = phrase
    for (const col of [...v.columns].sort((a, b) => b.length - a.length)) {
      if (rest.includes(col)) {
        found.push(col)
        rest = rest.split(col).join(' ')
      }
    }
    found.sort((a, b) => phrase.indexOf(a) - phrase.indexOf(b))
    const target = methods.find((x) => x.id === id)
    const grouping = target?.group_count
      ? found
          .filter((c) => profile.some((p) => p.name === c && p.kind !== 'number'))
          .slice(0, target.group_count)
      : []
    choose(id, {
      method: id,
      variables: found.filter((c) => !grouping.includes(c)),
      groups: grouping,
      options: /ri[_-]?clpm|随机截距/i.test(phrase) ? { random_intercept: true } : {},
    })
    setProposed(true)
  }
  async function send(path: string, body: Meta, message?: string) {
    if (sendLock.current) return
    sendLock.current = true
    setPending(true)
    try {
      const next = await api<Project>(path, {
        ...json({ revision: project.revision, ...body }),
        signal: AbortSignal.timeout(30000),
      })
      update(next)
      if (message) notify(message)
      return next
    } catch (e) {
      notify((e as Error).message, 'error')
      await refresh().catch(() => {})
    } finally {
      sendLock.current = false
      setPending(false)
    }
  }
  async function executePlan(value: Plan, existing?: Attempt) {
    if (sendLock.current || busy.length || localBusy) return
    const tracked = existing ?? {
      id: crypto.randomUUID(),
      plan: value,
      sentAt: new Date().toISOString(),
      phase: 'sending' as const,
      editRevision: edits.current,
    }
    setAttemptState({ ...tracked, phase: 'sending' })
    const next = await send(base + '/runs', {
      dataset_id: ds.id,
      version_id: v.id,
      plan: tracked.plan,
      request_id: tracked.id,
    })
    if (!next) {
      setAttemptState({ ...tracked, phase: 'uncertain' })
      return
    }
    const record = next.studies
      .find((s) => s.id === study.id)
      ?.runs.find((r) => 'request_id' in r && r.request_id === tracked.id)
    if (!record) {
      setAttemptState({ ...tracked, phase: 'uncertain' })
      return
    }
    if (record.status === 'queued' || record.status === 'running') setOptimistic(record)
    setAttemptState()
    setSelected(record.id)
    setCompare('')
    if (edits.current === tracked.editRevision) {
      setEdited(false)
      setProposed(false)
    }
  }
  function submit(save = false) {
    if (!m || sendLock.current) return
    let value: Plan
    try {
      value = buildPlan(m, variables, groups, options)
    } catch (error) {
      notify((error as Error).message, 'error')
      return
    }
    if (save)
      void send(
        base + '/recipes',
        {
          dataset_id: ds.id,
          version_id: v.id,
          plan: value,
          reapply,
          name: m.label + ' · ' + variables.join('、').slice(0, 100),
        },
        '规则已保存。自动模式下适用于匹配的新版本。',
      )
    else if (!attempt) void executePlan(value)
  }

  function adopt(r: Run) {
    void send(
      '/projects/' + project.id + '/paper/refs',
      { run_id: r.id, action: 'add' },
      '已引用到论文，现有手稿保持原样。',
    )
  }
  function variable(name: string) {
    markEdited()
    setProposed(false)
    const nextVariables = variables.includes(name)
      ? variables.filter((x) => x !== name)
      : m?.max_vars === 1 && options.data_layout !== 'auto'
        ? [name]
        : [...variables, name]
    if (rawMethod && m) {
      const target = layoutOf(rawMethod, nextVariables, options)
      if (target.group_count !== m.group_count)
        setGroups(alignGroups(groups, m.group_count, target.group_count))
    }
    setVars(nextVariables)
  }

  if (error)
    return (
      <div role="alert" className="panel an-load-error">
        <AlertCircle size={22} />
        <h2>分析设置暂时没有加载</h2>
        <p>{error}</p>
        <div className="row">
          <button
            className="btn primary"
            onClick={() => {
              setError('')
              setMetadataTry((n) => n + 1)
            }}
          >
            <RefreshCw size={15} />
            重新读取
          </button>
          <button className="btn" onClick={() => navigate('data')}>
            前往数据与计分
          </button>
        </div>
      </div>
    )
  if (!m)
    return (
      <div role="status" className="panel an-loading">
        <LoaderCircle size={22} className="spin" />
        <div>
          <strong>读取变量与分析方法…</strong>
          <p>首次打开会同时准备本机计算环境，数据仍保留在当前项目。</p>
        </div>
      </div>
    )
  const planProblem = (() => {
    try {
      buildPlan(m, variables, groups, options)
      return ''
    } catch (error) {
      return (error as Error).message
    }
  })()
  const valid = !planProblem
  const recipes = (study.recipes ?? []).filter((r) => r.dataset_id === ds.id)
  const setField = (f: Field, val: unknown) => {
    markEdited()
    const nextOptions = { ...options, [f.key]: val }
    if (f.key === 'data_layout' && rawMethod) {
      const oldKind = m.group_count === 1 ? 'wide' : 'long'
      drafts.current[method + ':' + oldKind] = { variables, groups, options }
      const nextKind = val === 'wide' || (val === 'auto' && variables.length >= 2) ? 'wide' : 'long'
      const cached = drafts.current[method + ':' + nextKind]
      const nextVariables = cached?.variables ?? (nextKind === 'long' ? variables.slice(0, 1) : variables)
      const target = layoutOf(rawMethod, nextVariables, nextOptions)
      setVars(nextVariables)
      setGroups(cached?.groups ?? alignGroups(groups, m.group_count, target.group_count))
    }
    setOptions(nextOptions)
  }
  const available = profile.filter((c) => c.name.toLowerCase().includes(filter.toLowerCase()))
  const query = methodQuery.toLowerCase().trim()
  const results = methods.filter((x) =>
    [x.id, x.label, x.category, ...Object.keys(aliases).filter((k) => aliases[k] === x.id)].some((k) =>
      k.toLowerCase().includes(query),
    ),
  )
  const swap = (i: number) => {
    markEdited()
    const next = [...variables]
    ;[next[i - 1], next[i]] = [next[i], next[i - 1]]
    setVars(next)
    setProposed(false)
  }
  const status = current[0]
  const sameSettings = (() => {
    if (!chosen) return false
    try {
      const recorded = methods.find((item) => item.id === chosen.plan.method)
      if (!recorded) return false
      const saved = buildPlan(
        recorded,
        chosen.plan.variables,
        chosen.plan.groups ?? [],
        optionsOf(recorded, chosen.plan.options),
      )
      return planIdentity(buildPlan(m, variables, groups, options)) === planIdentity(saved)
    } catch {
      return false
    }
  })()
  const olderResult =
    !!chosen &&
    (!!busy.length || !!attempt || !sameSettings || chosen.version_id !== v.id || status?.id !== chosen.id)
  const versionNumber = ds.versions.findIndex((item) => item.id === v.id) + 1
  const fieldSummary = m.fields
    .filter((f) => ['confidence', 'missing_strategy'].includes(f.key))
    .map((f) => {
      const value = options[f.key] ?? f.default
      return f.label + ' ' + (f.choices?.find((c) => c.value === value)?.label ?? String(value))
    })
  return (
    <div className="an">
      <header className="page-heading row an-split">
        <div>
          <h1>统计分析</h1>
          <p>
            {ds.name}　·　版本 {ds.versions.indexOf(v) + 1}　·　{v.rows} 行，{v.columns.length} 列
          </p>
        </div>
        <div className="an-tabs">
          {['引导操作', '专业设置'].map((t, i) => (
            <button key={t} aria-pressed={advanced === Boolean(i)} onClick={() => setAdvanced(Boolean(i))}>
              {t}
            </button>
          ))}
        </div>
      </header>
      <div className="an-layout">
        {(!!tasks.length || !!attempt) && (
          <div className="an-live-state" ref={liveRegion}>
            {!!tasks.length && (
              <AnalysisTasks
                runs={tasks}
                datasets={study.datasets}
                currentDataset={ds.id}
                currentVersion={v.id}
                label={label}
                pending={pending}
                cancel={(run) => void send(base + '/runs/' + run.id + '/cancel', {}, '已取消任务。')}
                open={openRun}
              />
            )}
            {attempt && (
              <section className="panel an-submission" aria-label="分析提交状态">
                <div className="row">
                  <Clock3 size={19} />
                  <h2>{attempt.phase === 'sending' ? '正在提交分析任务' : '上次提交结果待核对'}</h2>
                </div>
                <p>
                  {label(attempt.plan.method)} · {ds.name} · 版本 {versionNumber}
                </p>
                {attempt.phase === 'sending' && <RequestElapsed started={attempt.sentAt} />}
                <p className="muted">
                  {attempt.phase === 'sending'
                    ? '请求已发送。任务确认后会显示排队或计算状态，请勿重复提交。'
                    : '请求可能已经到达本机服务。设置与请求编号已保留，核对或重试时会沿用原编号。'}
                </p>
                {attempt.phase === 'uncertain' && (
                  <div className="row">
                    <button
                      className="btn"
                      disabled={pending}
                      onClick={() =>
                        void refresh().catch((error) => notify((error as Error).message, 'error'))
                      }
                    >
                      核对任务状态
                    </button>
                    <button
                      className="btn primary"
                      disabled={pending}
                      onClick={() => void executePlan(attempt.plan, attempt)}
                    >
                      使用同一请求重试
                    </button>
                  </div>
                )}
              </section>
            )}
          </div>
        )}
        <section className="panel an-plan">
          <h2>分析设置</h2>
          {Boolean(ds.synthetic || v.summary?.synthetic || v.meta?.synthetic) && (
            <p role="status">含合成演练数据，结果仅供流程验证。</p>
          )}
          {!isExternalBatch(ds, v) && (
            <ExperimentAnalysisCard
              version={v}
              items={recommendations?.scope === scope ? recommendations.items : []}
              onSelect={(rec: RecommendedAnalysis) => {
                const target = methods.find((item) => item.id === rec.method)
                if (!target) return
                markEdited()
                setMethod(rec.method)
                setVars(rec.variables)
                setGroups(rec.groups || [])
                setOptions(optionsOf(target, rec.options || {}))
                setProposed(false)
                notify(`已载入「${rec.label}」设置，请核对后点击「确认并运行」`)
              }}
            />
          )}
          {!advanced && (
            <div className="an-phrase">
              <label htmlFor={'phrase-' + v.id}>用一句话生成设置 · 本地关键词匹配</label>
              <div className="row">
                <input
                  id={'phrase-' + v.id}
                  placeholder="例如，分析压力得分和睡眠时长的相关"
                  value={phrase}
                  onChange={(e) => {
                    markEdited()
                    setPhrase(e.target.value)
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.nativeEvent.isComposing) interpret()
                  }}
                />
                <button className="btn" disabled={!phrase.trim()} onClick={interpret}>
                  识别
                </button>
              </div>
            </div>
          )}
          <div className="an-search">
            <input
              type="search"
              aria-label="搜索统计方法"
              placeholder={'搜索 ' + methods.length + ' 种方法，例如 组内相关、SEM'}
              value={methodQuery}
              onChange={(e) => setMethodQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.nativeEvent.isComposing && results.length === 1)
                  choose(results[0].id)
                if (e.key === 'Escape') setMethodQuery('')
              }}
            />
            {query && (
              <div className="an-match">
                {results.map((r) => (
                  <button key={r.id} onClick={() => choose(r.id)}>
                    {r.label}
                    <small>{r.category}</small>
                  </button>
                ))}
                {!results.length && <p>没有匹配的方法。试试方法缩写或类别。</p>}
              </div>
            )}
          </div>
          <label>
            分析方法
            <select value={method} onChange={(e) => choose(e.target.value)}>
              {[...new Set(methods.map((x) => x.category))].map((c) => (
                <optgroup label={c} key={c}>
                  {methods
                    .filter((x) => x.category === c)
                    .map((x) => (
                      <option key={x.id} value={x.id}>
                        {x.label}
                      </option>
                    ))}
                </optgroup>
              ))}
            </select>
          </label>
          <p className="an-hint">{m.description}</p>
          {method === 'mixed_anova' && (
            <div className="an-data-layout">
              <label>
                数据布局
                <select
                  aria-label="混合方差数据布局"
                  value={String(options.data_layout ?? 'auto')}
                  onChange={(e) =>
                    setField(
                      m.fields.find((f) => f.key === 'data_layout') ?? {
                        key: 'data_layout',
                        label: '数据布局',
                        type: 'select',
                        default: 'auto',
                      },
                      e.target.value,
                    )
                  }
                >
                  <option value="auto">自动判定</option>
                  <option value="wide">宽表 · 每位被试一行</option>
                  <option value="long">长表 · 每个条件一行</option>
                </select>
              </label>
              <small>
                {m.group_count === 1
                  ? '当前按宽表处理。测量列的选取顺序就是组内条件顺序，只需另选一个组间列。'
                  : '当前按长表处理。请选择一个测量值列、组内条件列和组间列，并在专业设置指定被试编号。'}
              </small>
              {m.group_count === 2 && !advanced && (
                <button className="an-link" onClick={() => setAdvanced(true)}>
                  选择被试编号 →
                </button>
              )}
            </div>
          )}
          <div className="row an-split">
            <strong>分析变量 · {variables.length}</strong>
            <button
              className="an-link"
              disabled={!variables.length}
              onClick={() => {
                markEdited()
                setVars([])
                setProposed(false)
              }}
            >
              清空
            </button>
          </div>
          <div className="row an-chips">
            {variables.map((c, i) => (
              <span key={c}>
                {i > 0 && (
                  <button aria-label={'前移 ' + c} title="前移一位" onClick={() => swap(i)}>
                    ←
                  </button>
                )}
                <button title={'移除 ' + c} onClick={() => variable(c)}>
                  {i + 1}　{c}　×
                </button>
              </span>
            ))}
          </div>
          {proposed && <small className="an-warn">当前为建议设置，请核对变量顺序和研究设计。</small>}
          {profile.length > 8 && (
            <input
              aria-label="查找分析变量"
              type="search"
              placeholder="查找变量"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          )}
          <div className="an-vars">
            {available.map((c) => (
              <label key={c.name}>
                <input
                  type="checkbox"
                  checked={variables.includes(c.name)}
                  onChange={() => variable(c.name)}
                  disabled={
                    groups.includes(c.name) ||
                    (!variables.includes(c.name) && m.max_vars > 1 && variables.length >= m.max_vars)
                  }
                />
                <span>{c.name}</span>
                <small>
                  {c.kind === 'number' ? '数值' : '文本'}
                  {c.missing ? ' · 缺 ' + c.missing : ''}
                </small>
              </label>
            ))}
            {!available.length && <p>没有匹配的变量。</p>}
          </div>
          {Array.from({ length: m.group_count }, (_, i) => (
            <label key={i}>
              {method === 'mixed_anova'
                ? m.group_count === 1 || i === 1
                  ? '组间分组列'
                  : '组内条件列'
                : '分组变量 ' + (i + 1)}
              <select
                value={groups[i] ?? ''}
                onChange={(e) => {
                  markEdited()
                  const next = Array.from({ length: m.group_count }, (_, k) => groups[k] ?? '')
                  next[i] = e.target.value
                  setGroups(next)
                }}
              >
                <option value="">请选择分组列</option>
                {profile.map((c) => (
                  <option
                    key={c.name}
                    value={c.name}
                    disabled={variables.includes(c.name) || (groups.includes(c.name) && groups[i] !== c.name)}
                  >
                    {c.name} · {c.unique} 组
                  </option>
                ))}
              </select>
            </label>
          ))}
          {advanced ? (
            <section className="an-options">
              <strong>参数与缺失处理</strong>
              {!m.fields.length && <small>此方法使用固定参数，具体口径见结果说明。</small>}
              {m.fields
                .filter((f) => method !== 'mixed_anova' || f.key !== 'data_layout')
                .map((f) => (
                  <label key={f.key}>
                    {f.label}
                    {f.type === 'select' ? (
                      <select
                        value={String(options[f.key])}
                        onChange={(e) =>
                          setField(f, f.choices?.find((x) => String(x.value) === e.target.value)?.value)
                        }
                      >
                        {f.choices?.map((x) => (
                          <option key={String(x.value)} value={String(x.value)}>
                            {x.label}
                          </option>
                        ))}
                      </select>
                    ) : f.type === 'number' ? (
                      <input
                        type="number"
                        min={f.min}
                        max={f.max}
                        step={f.step ?? 'any'}
                        value={String(options[f.key])}
                        onChange={(e) => setField(f, e.target.value)}
                      />
                    ) : (
                      <JsonField
                        field={f}
                        raw={String(options[f.key])}
                        onChange={(value) => setField(f, value)}
                        variables={variables}
                        groups={groups}
                        columns={v.columns}
                      />
                    )}
                  </label>
                ))}
            </section>
          ) : (
            <button className="an-link" onClick={() => setAdvanced(true)}>
              调整参数与缺失处理 →
            </button>
          )}
          <div className="an-settings-check">
            <CheckCircle2 size={16} />
            <div>
              <strong>
                {label(method)} · {variables.length} 个分析变量
              </strong>
              <small>
                输入数据 {v.rows} 行 · 版本 {versionNumber}。实际有效 N 在结果中报告。
              </small>
              {!!fieldSummary.length && <small>{fieldSummary.join(' · ')}</small>}
            </div>
          </div>
          <button
            className="btn primary an-go"
            disabled={pending || !!busy.length || !!attempt || !!optimistic || !valid}
            onClick={() => submit()}
          >
            {busy.length || optimistic
              ? '任务进行中'
              : localBusy
                ? '正在提交…'
                : project.mode === 'confirm'
                  ? '确认并运行'
                  : '运行分析'}
          </button>
          {!valid && (
            <small className="an-validation" role="status">
              {planProblem}
            </small>
          )}
          <details open={recipes.length > 0 || project.mode === 'auto'}>
            <summary>自动分析规则 · {recipes.length}</summary>
            <p>
              自动模式下，新版本匹配时执行分析并生成结果草稿。字段或规则变化时暂停，结果始终由你决定是否采用。
            </p>
            {!!Object.keys(v.rules).length && (
              <label className="an-reapply">
                <input type="checkbox" checked={reapply} onChange={(e) => setReapply(e.target.checked)} />
                对新导入或回收的同格式原始数据，按本版本的完整步骤重新清洗和计分，保留原始表。
              </label>
            )}
            <button className="btn" disabled={!valid || pending} onClick={() => submit(true)}>
              保存为分析规则
            </button>
            {recipes.map((r) => (
              <div key={r.id} className="an-rule">
                <b>{r.name}</b>
                {'steps' in r && Array.isArray(r.steps) && (
                  <details>
                    <summary>含 {r.steps.length} 步自动处理</summary>
                    <pre>{JSON.stringify(r.steps, null, 2)}</pre>
                  </details>
                )}
                {'notice' in r && <p className="an-warn">{String(r.notice)}</p>}
                <div className="row">
                  <button className="an-link" onClick={() => choose(r.plan.method, r.plan)}>
                    载入设置
                  </button>
                  <button
                    className="an-link"
                    disabled={pending}
                    onClick={() =>
                      send(base + '/recipes/' + r.id + '/remove', {}, '规则已移除，历史结果已保留。')
                    }
                  >
                    移除规则
                  </button>
                </div>
              </div>
            ))}
          </details>
        </section>
        <div className="an-results">
          {status && ['failed', 'cancelled', 'interrupted'].includes(status.status) && (
            <div role="status" className="panel an-warn">
              {states[status.status]}　{status.error}
              <button className="an-link" onClick={() => choose(status.plan.method, status.plan)}>
                恢复设置
              </button>
            </div>
          )}
          {!!history.length && (
            <div className="panel an-history">
              <div className="row an-split">
                <strong>分析记录 · {history.length}</strong>
                {chosen && (
                  <button className="an-link" onClick={() => choose(chosen.plan.method, chosen.plan)}>
                    载入此设置
                  </button>
                )}
              </div>
              <select aria-label="分析记录" value={selected} onChange={(e) => setSelected(e.target.value)}>
                <option value="">本版本最近一次成功结果</option>
                {history.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.stale ? '历史 · ' : ''}
                    {states[r.status]} · {runName(r)}
                  </option>
                ))}
              </select>
              {chosen && history.filter((r) => r.result).length > 1 && (
                <select
                  aria-label="比较记录"
                  value={other?.id ?? ''}
                  onChange={(e) => setCompare(e.target.value)}
                >
                  <option value="">选择另一条结果比较</option>
                  {history
                    .filter((r) => r.id !== chosen.id && r.result)
                    .map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.stale ? '历史 · ' : ''}
                        {runName(r)}
                      </option>
                    ))}
                </select>
              )}
              {other?.result && (
                <div className="an-summary">
                  <b>
                    对照 · {other.stale ? '历史版本 · ' : ''}
                    {runName(other)}
                  </b>
                  <p>
                    N = {sample(other.result)} {String(other.result.unit ?? '')} · {other.result.summary}
                  </p>
                  <details>
                    <summary>查看对照表格</summary>
                    {other.result.tables.map(tableView)}
                  </details>
                </div>
              )}
            </div>
          )}
          {chosen?.result ? (
            <div className="panel">
              {olderResult && (
                <div className="an-result-provenance" role="status">
                  <AlertCircle size={16} />
                  <span>
                    {busy.length || attempt
                      ? '此前已完成的结果。本次任务尚未完成，以下数值不属于正在运行的任务。'
                      : chosen.version_id !== v.id
                        ? '以下为其他数据版本的已保存结果，请核对来源后使用。'
                        : !sameSettings
                          ? '以下为已保存的分析记录，当前设置与它不同。'
                          : '以下为此前成功的分析记录，并非最近一次任务生成的新结果。'}
                  </span>
                </div>
              )}
              <div className="an-caption">
                {selected ? '所选记录' : '本版本最近成功结果'} · {runName(chosen)}
              </div>
              <Output
                key={chosen.id}
                record={chosen}
                base={base}
                disabled={pending || !!busy.length || !!attempt}
                adopt={() => adopt(chosen)}
                adopted={project.paper.refs.includes(chosen.id)}
              />
              <button className="an-link" onClick={() => navigate('paper')}>
                查看论文与交付 →
              </button>
            </div>
          ) : (
            <div className="panel an-empty">
              <h2>
                {attempt
                  ? '等待任务确认'
                  : chosen
                    ? states[chosen.status]
                    : busy.length
                      ? '等待本次分析完成'
                      : '本版本尚无成功结果'}
              </h2>
              <p>
                {chosen?.error ??
                  (busy.length || attempt
                    ? '任务与输入版本已分别记录，完成后会显示这次运行的实际结果。'
                    : '在分析设置中核对变量与方法。运行后，这里会展示实际样本量、汇总表和诊断提示。')}
              </p>
              <div className="an-summary">
                <b>本次将使用 {variables.length} 个变量</b>
                {profile
                  .filter((c) => variables.includes(c.name) || groups.includes(c.name))
                  .map((c) => (
                    <div key={c.name} className="row an-split">
                      <span>{c.name}</span>
                      <span>
                        {c.unique} 个取值 · 缺失 {c.missing}
                      </span>
                    </div>
                  ))}
              </div>
              <button className="an-link" onClick={() => navigate('data')}>
                回到数据工作区 →
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
