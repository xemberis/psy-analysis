import { Suspense, lazy, useEffect, useRef, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronDown,
  Database,
  Download,
  FileSpreadsheet,
  History,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  Table2,
  Upload,
  X,
} from 'lucide-react'
import { api, download, form, json } from './api'
import { FormatPicker, RowReview, type ExportFormat, type Review } from './DataReview'
import type { Cell, Dataset, DeskProps, Meta, Project } from './types'
import { isExternalBatch } from './shellState'
import './data.css'

const TrialMetricsPanel = lazy(() => import('./experiment/TrialMetricsPanel'))
const DatasetMergeModal = lazy(() => import('./experiment/DatasetMergeModal'))

interface Profile {
  name: string
  dtype: string
  kind: string
  identifier?: boolean
  missing: number
  unique: number
  min?: Cell
  max?: Cell
  mean?: Cell
}
interface FramePreview {
  columns: string[]
  rows: Cell[][]
  total: number
  offset: number
  limit: number
  missing_cells: number
  profile: Profile[]
  warnings?: string[]
}
interface Summary {
  id_check?: { groups: number; rows: number; blank: number }
  original_n: number
  retained_n: number
  output_n: number
  excluded_n: number
  missing_cells: number
  warnings: string[]
  steps: { step: string; excluded?: number; affected?: number; remaining: number }[]
}
type PreviewResult = Review & { preview: FramePreview; summary: Summary }
const blank = {
  columns: [],
  rows: [],
  total: 0,
  offset: 0,
  limit: 50,
  missing_cells: 0,
  profile: [],
} as FramePreview
const cell = (v: Cell | undefined, identifier = false) =>
  v === null || v === undefined
    ? '—'
    : typeof v === 'boolean'
      ? v
        ? 'true'
        : 'false'
      : typeof v === 'number' && !identifier
        ? Number(v.toPrecision(8)).toString()
        : String(v)
const split = (v: string) =>
  v
    .split(/[,，\n]/)
    .map((s) => s.trim())
    .filter(Boolean)

export default function Data({ project, study, dataset, version, update, navigate, notify }: DeskProps) {
  const prefix = `/projects/${project.id}/studies/${study.id}`
  const identity = `${project.id}:${study.id}:${dataset?.id}:${version?.id}`
  const [frame, setFrame] = useState<FramePreview>(blank),
    [offset, setOffset] = useState(0),
    [loading, setLoading] = useState(false)
  const [view, setView] = useState<'data' | 'dictionary'>('data'),
    [query, setQuery] = useState(''),
    [error, setError] = useState('')
  const [showImport, setShowImport] = useState(false),
    [showMerge, setShowMerge] = useState(false),
    [busy, setBusy] = useState(false),
    [showRules, setShowRules] = useState(false)
  const [ruleTab, setRuleTab] = useState<
    'scale' | 'questionnaire' | 'filter' | 'trials' | 'advanced' | 'compute' | 'pivot' | 'dictionary'
  >('scale')
  const [prepared, setPrepared] = useState<PreviewResult | null>(null),
    [preparedRules, setPreparedRules] = useState<Meta | null>(null),
    [preparedRevision, setPreparedRevision] = useState(-1)
  const [scaleName, setScaleName] = useState('量表均分'),
    [items, setItems] = useState<string[]>([]),
    [reverse, setReverse] = useState<string[]>([])
  const [low, setLow] = useState('1'),
    [high, setHigh] = useState('5'),
    [minimum, setMinimum] = useState(''),
    [scoreMethod, setScoreMethod] = useState('mean')
  const [filterCol, setFilterCol] = useState(''),
    [filterOp, setFilterOp] = useState('gte'),
    [filterValue, setFilterValue] = useState('')
  const [qItems, setQItems] = useState<string[]>([]),
    [missingCodes, setMissingCodes] = useState(''),
    [duration, setDuration] = useState(''),
    [durationUnit, setDurationUnit] = useState('s'),
    [minSeconds, setMinSeconds] = useState('60')
  const [completedOnly, setCompletedOnly] = useState(false),
    [completedColumn, setCompletedColumn] = useState(''),
    [completedValue, setCompletedValue] = useState('completed'),
    [longstring, setLongstring] = useState('0')
  const [showExport, setShowExport] = useState(false)
  const [exportFormat, setExportFormat] = useState<ExportFormat>('parquet')
  const [exportError, setExportError] = useState('')
  const [maxMissing, setMaxMissing] = useState('')
  const [idColumn, setIdColumn] = useState('')
  const [duplicatePolicy, setDuplicatePolicy] = useState('review')
  const [attentionColumn, setAttentionColumn] = useState(''),
    [attentionExpected, setAttentionExpected] = useState('')
  const [subject, setSubject] = useState(''),
    [condition, setCondition] = useState(''),
    [rt, setRt] = useState(''),
    [correct, setCorrect] = useState(''),
    [phase, setPhase] = useState(''),
    [phaseValue, setPhaseValue] = useState('test')
  const [practice, setPractice] = useState(''),
    [timeout, setTimeoutColumn] = useState(''),
    [status, setStatus] = useState('')
  const [minRT, setMinRT] = useState('150'),
    [maxRT, setMaxRT] = useState('3000'),
    [unit, setUnit] = useState('ms'),
    [aggregate, setAggregate] = useState(true),
    [trim, setTrim] = useState('none')
  const [advanced, setAdvanced] = useState('{\n  "rename": {},\n  "missing_values": {}\n}')
  const [computeOp, setComputeOp] = useState('center'),
    [computeName, setComputeName] = useState(''),
    [computeCols, setComputeCols] = useState<string[]>([]),
    [computeConstant, setComputeConstant] = useState('1'),
    [recodeText, setRecodeText] = useState(''),
    [recodeRest, setRecodeRest] = useState('keep')
  const [pivotSubject, setPivotSubject] = useState(''),
    [pivotCondition, setPivotCondition] = useState(''),
    [pivotValue, setPivotValue] = useState(''),
    [pivotMethod, setPivotMethod] = useState('mean'),
    [trialWide, setTrialWide] = useState(false)
  const [dictColumn, setDictColumn] = useState(''),
    [dictLabel, setDictLabel] = useState(''),
    [dictRole, setDictRole] = useState('continuous'),
    [dictLow, setDictLow] = useState(''),
    [dictHigh, setDictHigh] = useState(''),
    [dictUnit, setDictUnit] = useState('')
  const [autoPreview, setAutoPreview] = useState(true),
    [previewing, setPreviewing] = useState(false)
  const identityRef = useRef(identity)
  const impact = useRef<HTMLDivElement>(null)
  const prep = useRef<HTMLElement>(null)
  identityRef.current = identity
  const generation = useRef(0)
  const trialIdentity = useRef('')
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, studyId: study.id, source: `data:${study.id}`, dirty: showRules },
      }),
    )
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, studyId: study.id, source: `data:${study.id}`, dirty: false },
        }),
      )
    }
  }, [showRules, project.id, study.id])
  useEffect(() => {
    generation.current++
    setOffset(0)
    setFrame(blank)
    setPrepared(null)
    setPreparedRules(null)
    setItems([])
    setReverse([])
    setShowRules(false)
    setShowImport(false)
    setShowExport(false)
    setError('')
    setQuery('')
    setView('data')
    setRuleTab('scale')
    setFilterCol('')
    setFilterOp('gte')
    setFilterValue('')
    setAdvanced('{\n  "rename": {},\n  "missing_values": {}\n}')
    setScaleName('量表均分')
    setLow('1')
    setHigh('5')
    setMinimum('')
    setScoreMethod('mean')
    setQItems([])
    setMaxMissing('')
    setIdColumn('')
    setDuplicatePolicy('review')
    setMissingCodes('')
    setDuration('')
    setDurationUnit('s')
    setMinSeconds('60')
    setCompletedOnly(false)
    setCompletedColumn('')
    setCompletedValue('completed')
    setLongstring('0')
    setAttentionColumn('')
    setAttentionExpected('')
    setSubject('')
    setRt('')
    setCondition('')
    setCorrect('')
    setPractice('')
    setTimeoutColumn('')
    setStatus('')
    setPhase('')
    setPhaseValue('test')
    setMinRT('150')
    setMaxRT('3000')
    setUnit('ms')
    setAggregate(true)
    setTrim('none')
    setComputeOp('center')
    setComputeName('')
    setComputeCols([])
    setComputeConstant('1')
    setRecodeText('')
    setRecodeRest('keep')
    setPivotSubject('')
    setPivotCondition('')
    setPivotValue('')
    setPivotMethod('mean')
    setTrialWide(false)
    setDictColumn('')
    setDictLabel('')
    setDictRole('continuous')
    setDictLow('')
    setDictHigh('')
    setDictUnit('')
    setAutoPreview(true)
  }, [identity])
  useEffect(() => {
    let current = true
    if (!dataset || !version) {
      setFrame(blank)
      return
    }
    setLoading(true)
    setError('')
    api<FramePreview>(`${prefix}/datasets/${dataset.id}/versions/${version.id}?offset=${offset}&limit=50`)
      .then((p) => {
        if (current) {
          setFrame(p)
          if (trialIdentity.current !== identity) {
            trialIdentity.current = identity
            const found = (names: string[]) => names.find((n) => p.columns.includes(n)) || ''
            setSubject(found(['participant_id', 'subject_id', 'subject', 'id', '编号']))
            setPivotSubject(found(['participant_id', 'subject_id', 'subject', 'id', '编号']))
            setPivotCondition(found(['condition', '条件']))
            setPivotValue(found(['Mean_RT', 'rt_ms', 'rt', '反应时_ms', '反应时']))
            setRt(found(['rt_ms', 'rt', '反应时_ms', '反应时']))
            setCondition(found(['condition', '条件']))
            setCorrect(found(['correct']))
            setPractice(found(['practice']))
            setTimeoutColumn(found(['timed_out']))
            setStatus(found(['collection_status']))
            setPhase('')
            setPhaseValue('test')
            const dur = found(['duration_ms', 'duration', '时长', '作答用时', '填写所用时间'])
            setDuration(dur)
            setDurationUnit(dur.endsWith('_ms') ? 'ms' : 's')
            const completion = found(['collection_status'])
            setCompletedColumn(completion)
            setCompletedOnly(!!completion)
          }
        }
      })
      .catch((e) => {
        if (current) setError(String(e.message || e))
      })
      .finally(() => {
        if (current) setLoading(false)
      })
    return () => {
      current = false
    }
  }, [identity, offset])
  useEffect(() => {
    if (project.revision !== preparedRevision && prepared) setPrepared(null)
  }, [project.revision])
  const invalidate = () => {
    generation.current++
    setPrepared(null)
    setPreparedRules(null)
  }
  const numeric = frame.profile.filter((c) => c.kind === 'number').map((c) => c.name)
  const columns = frame.columns
  const toggleItem = (c: string) => {
    invalidate()
    setItems((prev) => (prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c]))
    setReverse((prev) => prev.filter((x) => x !== c))
  }
  const rules = (): Meta => {
    if (ruleTab === 'compute') {
      if (!computeName.trim() || !computeCols.length) throw new Error('请填写新列名并选择来源变量。')
      if (computeOp === 'recode') {
        const parse = (v: string) =>
          v.trim() === 'null' ? null : v.trim() !== '' && Number.isFinite(Number(v)) ? Number(v) : v.trim()
        const mapping = recodeText
          .split('\n')
          .filter((s) => s.trim())
          .map((line) => {
            const parts = line.split('=')
            if (parts.length !== 2) throw new Error('每行重编码请写成 原值 = 新值。')
            return {
              from:
                frame.profile.find((p) => p.name === computeCols[0])?.kind === 'number'
                  ? parse(parts[0])
                  : parts[0].trim(),
              to: parse(parts[1]),
            }
          })
        return {
          recode: [{ column: computeCols[0], name: computeName.trim(), mapping, otherwise: recodeRest }],
        }
      }
      return {
        compute: [
          {
            name: computeName.trim(),
            columns: computeCols,
            op: computeOp,
            constant: Number(computeConstant),
            min: Number(low),
            max: Number(high),
          },
        ],
      }
    }
    if (ruleTab === 'pivot')
      return {
        pivot: {
          subject: pivotSubject,
          condition: pivotCondition,
          value: pivotValue,
          aggregation: pivotMethod,
        },
      }
    if (ruleTab === 'dictionary') {
      if (!dictColumn) throw new Error('请先选择要编辑的变量。')
      const entry: Meta = {
        ...(dictionary[dictColumn] || {}),
        label: dictLabel,
        role: dictRole,
        unit: dictUnit,
      }
      if (dictLow.trim() || dictHigh.trim()) {
        if (!dictLow.trim() || !dictHigh.trim()) throw new Error('合法范围需同时填写上下限。')
        entry.min = Number(dictLow)
        entry.max = Number(dictHigh)
      } else {
        delete entry.min
        delete entry.max
      }
      return { dictionary: { ...dictionary, [dictColumn]: entry } }
    }
    if (ruleTab === 'advanced') {
      const r = JSON.parse(advanced)
      if (!r || typeof r !== 'object' || Array.isArray(r)) throw new Error('规则应为 JSON 对象。')
      return r
    }
    if (ruleTab === 'scale') {
      if (!low.trim() || !high.trim()) throw new Error('请填写量尺的最小值和最大值。')
      return {
        scales: [
          {
            name: scaleName.trim(),
            items,
            reverse,
            min: Number(low),
            max: Number(high),
            method: scoreMethod,
            min_answered: minimum ? Number(minimum) : items.length,
          },
        ],
      }
    }
    if (ruleTab === 'filter') {
      if (filterOp !== 'notna' && !filterValue.trim()) throw new Error('请填写用于筛选的条件值。')
      return {
        filters: [
          {
            column: filterCol,
            op: filterOp,
            value:
              filterOp === 'notna'
                ? null
                : ['gte', 'lte'].includes(filterOp) ||
                    frame.profile.find((c) => c.name === filterCol)?.kind === 'number'
                  ? Number(filterValue)
                  : filterValue,
          },
        ],
      }
    }
    if (ruleTab === 'questionnaire') {
      const missing = split(missingCodes)
      if ((missing.length || Number(longstring) > 0 || maxMissing !== '') && !qItems.length)
        throw new Error('请先选择用于缺失与规律作答检查的题目。')
      if (
        maxMissing !== '' &&
        (!Number.isInteger(Number(maxMissing)) ||
          Number(maxMissing) < 0 ||
          Number(maxMissing) > qItems.length)
      )
        throw new Error(`允许缺失题数应为 0 到 ${qItems.length} 的整数。`)
      if (!longstring.trim() || !Number.isInteger(Number(longstring)) || Number(longstring) < 0)
        throw new Error('连续同值题数应为非负整数，0 表示不检查。')
      if (duration && (!minSeconds.trim() || !Number.isFinite(Number(minSeconds)) || Number(minSeconds) < 0))
        throw new Error('请填写非负的最短作答秒数。')
      if (completedOnly && (!completedColumn || !completedValue.trim()))
        throw new Error('请选择完成状态列并填写有效的完成编码。')
      if (attentionColumn && !attentionExpected.trim()) throw new Error('请填写注意力检查题的预期答案。')
      const code = (c: string, v: string) =>
        frame.profile.find((p) => p.name === c)?.kind === 'number' &&
        v.trim() !== '' &&
        Number.isFinite(Number(v))
          ? Number(v)
          : v
      return {
        missing_values: missing.length
          ? Object.fromEntries(qItems.map((c) => [c, missing.map((v) => code(c, v))]))
          : {},
        questionnaire: {
          max_missing: maxMissing !== '' ? Number(maxMissing) : undefined,
          id_column: idColumn || undefined,
          duplicate_policy: idColumn ? duplicatePolicy : undefined,
          completed_only: completedOnly,
          completed_column: completedColumn || undefined,
          completed_value: code(completedColumn, completedValue),
          duration: duration || undefined,
          duration_unit: durationUnit,
          min_seconds: Number(minSeconds),
          items: qItems,
          max_longstring: Number(longstring),
          attention: attentionColumn
            ? [{ column: attentionColumn, expected: code(attentionColumn, attentionExpected) }]
            : [],
        },
      }
    }
    if (!minRT.trim() || !maxRT.trim()) throw new Error('请填写反应时的上下限。')
    return {
      trials: {
        subject,
        condition: condition || undefined,
        rt,
        correct: correct || null,
        phase: phase || undefined,
        phase_value: phaseValue,
        practice: practice || null,
        timed_out: timeout || null,
        status: status || null,
        min_rt: Number(minRT),
        max_rt: Number(maxRT),
        trim,
        threshold: 3,
        aggregate: aggregate && !trialWide,
        unit,
      },
      ...(trialWide ? { pivot: { subject, condition, value: rt, aggregation: 'mean' } } : {}),
    }
  }
  const runPreview = async () => {
    if (!dataset || !version) return
    const original = identity
    const token = ++generation.current
    try {
      const r = rules()
      setBusy(true)
      setError('')
      const result = await api<PreviewResult>(
        `${prefix}/preview-transform`,
        json({ revision: project.revision, dataset_id: dataset.id, version_id: version.id, rules: r }),
      )
      if (identityRef.current !== original || generation.current !== token) return
      setPrepared(result)
      setPreparedRules(r)
      setPreparedRevision(project.revision)
    } catch (e) {
      if (identityRef.current === original && generation.current === token) setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    if (!showRules || ruleTab !== 'questionnaire' || !autoPreview || !dataset || !version || loading) return
    let current = true
    const token = ++generation.current,
      sourceIdentity = identity
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      if (!current || generation.current !== token) return
      try {
        const r = rules()
        setPreviewing(true)
        setError('')
        const result = await api<PreviewResult>(`${prefix}/preview-transform`, {
          ...json({ revision: project.revision, dataset_id: dataset.id, version_id: version.id, rules: r }),
          signal: controller.signal,
        })
        if (!current || identityRef.current !== sourceIdentity || generation.current !== token) return
        setPrepared(result)
        setPreparedRules(r)
        setPreparedRevision(project.revision)
      } catch (e) {
        if (current && generation.current === token) setError((e as Error).message)
      } finally {
        if (current) setPreviewing(false)
      }
    }, 450)
    return () => {
      current = false
      controller.abort()
      window.clearTimeout(timer)
      setPreviewing(false)
    }
  }, [
    showRules,
    ruleTab,
    autoPreview,
    identity,
    project.revision,
    loading,
    missingCodes,
    duration,
    durationUnit,
    minSeconds,
    completedOnly,
    completedColumn,
    completedValue,
    longstring,
    qItems,
    attentionColumn,
    attentionExpected,
    maxMissing,
    idColumn,
    duplicatePolicy,
  ])
  const commit = async () => {
    if (
      !prepared?.summary.output_n ||
      !preparedRules ||
      !dataset ||
      !version ||
      preparedRevision !== project.revision
    )
      return
    try {
      setBusy(true)
      const next = await api<Project>(
        `${prefix}/transform`,
        json({
          revision: project.revision,
          dataset_id: dataset.id,
          version_id: version.id,
          rules: preparedRules,
        }),
      )
      update(next)
      setPrepared(null)
      setShowRules(false)
      notify('已保存新的数据版本。原始数据保留，相关旧结果需要复核。')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const select = async (did: string, vid?: string) => {
    if (showRules && !window.confirm('切换后会清除未保存的数据处理设置和预览。继续切换？')) return
    try {
      setBusy(true)
      const next = await api<Project>(
        `/projects/${project.id}/select`,
        json({
          revision: project.revision,
          study_id: study.id,
          dataset_id: did,
          ...(vid ? { version_id: vid } : {}),
        }),
      )
      update(next)
      notify('已切换数据版本。分析结果以各自引用的版本为准。')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const exportData = async () => {
    if (!dataset || !version) return
    try {
      setBusy(true)
      setExportError('')
      const ordinal = dataset.versions.findIndex((v) => v.id === version.id) + 1
      await download(
        `${prefix}/datasets/${dataset.id}/versions/${version.id}/export?format=${exportFormat}`,
        `${dataset.name.slice(0, 70)}-第${ordinal}版.${exportFormat}`,
      )
      setShowExport(false)
      notify('已发起逐行数据下载。请按研究资料的授权范围保管。')
    } catch (e) {
      setExportError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const parentNumber =
    dataset && version?.parent_id ? dataset.versions.findIndex((v) => v.id === version.parent_id) + 1 : 0
  const savedExclusions = async () => {
    if (!dataset || !version) return
    setBusy(true)
    try {
      await download(
        `${prefix}/datasets/${dataset.id}/versions/${version.id}/exclusions.csv`,
        `第${parentNumber}版处理-排除明细.csv`,
      )
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }
  const rows = frame.rows,
    visible = columns
      .map((c, i) => ({ c, i }))
      .filter((x) => !query || x.c.toLowerCase().includes(query.toLowerCase()))
  const dictionary = (version?.summary?.dictionary || version?.meta?.dictionary || {}) as Record<
    string,
    {
      min?: number
      max?: number
      reverse?: boolean
      dimension?: string
      label?: string
      role?: string
      unit?: string
    }
  >
  const historySteps = Array.isArray(version?.summary.steps)
    ? (version!.summary.steps as Summary['steps'])
    : []
  const historyWarnings = Array.isArray(version?.summary.warnings)
    ? (version!.summary.warnings as unknown[]).filter((v): v is string => typeof v === 'string')
    : []
  const fromDictionary = () => {
    const grouped: Record<string, string[]> = {}
    Object.entries(dictionary).forEach(([c, d]) => {
      if (columns.includes(c)) {
        const key = d.dimension || '问卷量表'
        ;(grouped[key] ||= []).push(c)
      }
    })
    const inconsistent = Object.values(grouped).some((cols) =>
      cols.some(
        (c) => dictionary[c].min !== dictionary[cols[0]].min || dictionary[c].max !== dictionary[cols[0]].max,
      ),
    )
    if (inconsistent) {
      notify('同一维度的量尺范围不同，请在高级规则中明确每题的计分方式。', 'error')
      return
    }
    const scales = Object.entries(grouped).map(([name, cols]) => {
      const first = dictionary[cols[0]]
      return {
        name: name + '均分',
        items: cols,
        reverse: cols.filter((c) => dictionary[c].reverse),
        min: first.min,
        max: first.max,
        min_answered: cols.length,
        method: 'mean',
      }
    })
    setAdvanced(
      JSON.stringify(
        {
          questionnaire: columns.includes('collection_status') ? { completed_only: true } : {},
          scales,
          dictionary,
        },
        null,
        2,
      ),
    )
    setRuleTab('advanced')
    setShowRules(true)
    invalidate()
  }
  const choose = (
    label: string,
    value: string,
    set: (s: string) => void,
    opts = columns,
    empty = '不使用',
  ) => (
    <label className="dt-field">
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => {
          set(e.target.value)
          invalidate()
        }}
      >
        <option value="">{empty}</option>
        {opts.map((c) => (
          <option key={c}>{c}</option>
        ))}
      </select>
    </label>
  )
  return (
    <div className="dt-root">
      <div className="dt-heading">
        <div>
          <div className="dt-eyebrow">研究数据 / {study.name}</div>
          <h1>数据与计分</h1>
          <p>保留每次处理，从原始作答到分析用表都能回查。</p>
        </div>
        <div className="row">
          {study.datasets.length >= 2 && (
            <button type="button" className="btn" onClick={() => setShowMerge(true)}>
              按编号合并数据表
            </button>
          )}
          <button className="btn primary" onClick={() => setShowImport(true)}>
            <Upload size={16} />
            导入数据
          </button>
        </div>
      </div>
      {showMerge && (
        <Suspense fallback={<div className="panel">正在加载数据合并工具…</div>}>
          <DatasetMergeModal
            project={project}
            study={study}
            update={update}
            notify={notify}
            onClose={() => setShowMerge(false)}
          />
        </Suspense>
      )}
      {error && (
        <div className="dt-alert" role="alert">
          {error}
          <button aria-label="关闭错误" onClick={() => setError('')}>
            <X size={16} />
          </button>
        </div>
      )}
      {!dataset || !version ? (
        <div className="dt-empty panel">
          <span className="dt-empty-icon">
            <FileSpreadsheet size={34} />
          </span>
          <h2>把第一份数据放进来</h2>
          <p>导入问卷、实验记录或已有统计表，再定义变量和分析。</p>
          <button className="btn primary" onClick={() => setShowImport(true)}>
            <Plus size={16} />
            选择数据文件
          </button>
          <small>CSV · Excel · SPSS · jsPsych · Word 表格</small>
        </div>
      ) : (
        <>
          <div className="dt-toolbar panel">
            <div className="dt-select-group">
              <Database size={16} />
              <select
                aria-label="当前数据集"
                value={dataset.id}
                disabled={busy}
                onChange={(e) => void select(e.target.value)}
              >
                {study.datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
              <span className="dt-separator" />
              <History size={15} />
              <select
                aria-label="当前数据版本"
                value={version.id}
                disabled={busy}
                onChange={(e) => void select(dataset.id, e.target.value)}
              >
                {dataset.versions.map((v, i) => (
                  <option key={v.id} value={v.id}>
                    第 {i + 1} 版 · {v.rows} 行{i === 0 ? ' · 原始导入' : ''}
                  </option>
                ))}
              </select>
            </div>
            <div className="dt-toolbar-actions">
              <button
                className="btn"
                onClick={() => {
                  if (!showRules || ruleTab !== 'questionnaire') invalidate()
                  setShowRules(true)
                  setRuleTab('questionnaire')
                  requestAnimationFrame(() => prep.current?.focus())
                }}
              >
                问卷清洗
              </button>
              <button
                className="btn"
                onClick={() => {
                  setExportError('')
                  setShowExport(true)
                }}
              >
                <Download size={15} />
                导出此版数据
              </button>
              <button
                className={`btn ${showRules ? 'primary' : ''}`}
                onClick={() => {
                  setShowRules((v) => !v)
                  setPrepared(null)
                }}
              >
                <Settings2 size={15} />
                处理与计分
              </button>
              <button className="btn" onClick={() => navigate('analysis')}>
                开始分析
                <ArrowRight size={15} />
              </button>
            </div>
          </div>
          <div className="dt-stats">
            <span>
              <b>{frame.total.toLocaleString()}</b> 条记录
            </span>
            <span>
              <b>{columns.length}</b> 个变量
            </span>
            <span>
              <b>{frame.missing_cells.toLocaleString()}</b> 个缺失单元格
            </span>
            <span className="dt-stats-end">
              <Check size={13} />
              原始版本保留
            </span>
          </div>
          {historySteps.length > 0 && (
            <details className="dt-version-audit">
              <summary>本版处理记录 · {historySteps.length} 步</summary>
              <div className="dt-audit-summary">
                原始 {String(version.summary.original_n ?? '—')} 条 · 保留{' '}
                {String(version.summary.retained_n ?? '—')} 条 · 输出 {version.rows} 行
              </div>
              {historySteps.map((s, i) => (
                <div className="dt-audit-row" key={i}>
                  <span>{s.step}</span>
                  <span>
                    {s.excluded !== undefined
                      ? `排除 ${s.excluded} 条`
                      : s.affected !== undefined
                        ? `影响 ${s.affected} 项`
                        : ''}{' '}
                    · 剩余 {s.remaining} 行
                  </span>
                </div>
              ))}
              {historyWarnings.map((w, i) => (
                <p className="dt-warning" key={i}>
                  {w}
                </p>
              ))}
              {parentNumber > 0 && (
                <div className="dt-review-heading dt-history-actions">
                  <button
                    type="button"
                    className="btn small"
                    disabled={busy}
                    onClick={() => void select(dataset.id, version.parent_id)}
                  >
                    <History size={14} />
                    切回来源版本（第 {parentNumber} 版）
                  </button>
                  {Number(version.summary.excluded_n) > 0 && (
                    <button
                      type="button"
                      className="btn small"
                      disabled={busy}
                      onClick={() => void savedExclusions()}
                    >
                      <Download size={14} />
                      下载本版排除明细
                    </button>
                  )}
                </div>
              )}
            </details>
          )}
          {frame.warnings?.map((w, i) => (
            <div className="dt-warning dt-row-spread" key={i}>
              <span>{w}</span>
              <button
                className="btn"
                onClick={() => {
                  setFilterCol('collection_status')
                  setFilterOp('eq')
                  setFilterValue('completed')
                  setRuleTab('filter')
                  setShowRules(true)
                  invalidate()
                }}
              >
                预览仅保留已完成
              </button>
            </div>
          ))}
          {dataset &&
            version &&
            !isExternalBatch(dataset, version) &&
            (Boolean((version.summary as Meta)?.design_contract) || dataset.collection_engine === 'jspsych_v8') && (
              <Suspense fallback={null}>
                <TrialMetricsPanel
                  project={project}
                  study={study}
                  dataset={dataset}
                  version={version}
                  update={update}
                  navigate={navigate}
                  notify={notify}
                />
              </Suspense>
            )}
          {dataset?.synthetic && (!dataset.source_design_id || (version && isExternalBatch(dataset, version))) && (
            <p className="panel" role="status">含合成演练数据，仅可用于流程验证，不能用于真实结论。</p>
          )}
          {Object.keys(dictionary).length > 0 && (
            <div className="dt-dictionary-note">
              <span>
                <Check size={14} /> 已带入 {Object.keys(dictionary).length}{' '}
                题的量尺字典，包含反向题和维度信息。
              </span>
              <button className="btn" onClick={fromDictionary}>
                按字典准备计分
              </button>
            </div>
          )}
          {showRules && (
            <section className="dt-prep panel" ref={prep} tabIndex={-1} aria-label="准备分析用的数据">
              <header>
                <div>
                  <h2>准备分析用的数据</h2>
                  <p>先查看处理影响，核对后保存为新版本。</p>
                </div>
                <button
                  className="dt-icon-btn"
                  aria-label="关闭处理面板"
                  onClick={() => {
                    setShowRules(false)
                    setPrepared(null)
                  }}
                >
                  <X size={18} />
                </button>
              </header>
              <div className="dt-prep-tabs" role="tablist" aria-label="数据处理类型">
                {(
                  [
                    ['scale', '量表计分'],
                    ['questionnaire', '问卷清洗'],
                    ['filter', '样本筛选'],
                    ['trials', '实验试次'],
                    ['compute', '计算与重编码'],
                    ['pivot', '长表转宽表'],
                    ['dictionary', '变量属性'],
                    ['advanced', '字段与高级规则'],
                  ] as const
                ).map(([key, title]) => (
                  <button
                    key={key}
                    role="tab"
                    aria-selected={ruleTab === key}
                    onClick={() => {
                      if (ruleTab === key) return
                      setRuleTab(key)
                      invalidate()
                    }}
                  >
                    {title}
                  </button>
                ))}
              </div>
              {ruleTab === 'scale' && (
                <div className="dt-rule-layout">
                  <div>
                    <label className="dt-field">
                      新维度列名
                      <input
                        value={scaleName}
                        onChange={(e) => {
                          setScaleName(e.target.value)
                          invalidate()
                        }}
                        placeholder="例如：睡眠质量均分"
                      />
                    </label>
                    <div className="dt-fields-2">
                      <label className="dt-field">
                        量尺最小值
                        <input
                          type="number"
                          value={low}
                          onChange={(e) => {
                            setLow(e.target.value)
                            invalidate()
                          }}
                        />
                      </label>
                      <label className="dt-field">
                        量尺最大值
                        <input
                          type="number"
                          value={high}
                          onChange={(e) => {
                            setHigh(e.target.value)
                            invalidate()
                          }}
                        />
                      </label>
                    </div>
                    <div className="dt-fields-2">
                      <label className="dt-field">
                        计分方式
                        <select
                          value={scoreMethod}
                          onChange={(e) => {
                            setScoreMethod(e.target.value)
                            invalidate()
                          }}
                        >
                          <option value="mean">有效题目均分</option>
                          <option value="sum">有效题目总分</option>
                        </select>
                      </label>
                      <label className="dt-field">
                        最低有效答题数
                        <input
                          type="number"
                          min={1}
                          max={items.length || 1}
                          placeholder={`全部 ${items.length} 题`}
                          value={minimum}
                          onChange={(e) => {
                            setMinimum(e.target.value)
                            invalidate()
                          }}
                        />
                      </label>
                    </div>
                    <p className="dt-help">默认要求全部选中题目有效。缺题规则应以量表手册为准。</p>
                  </div>
                  <div>
                    <div className="dt-item-label">
                      <span>选择维度题目</span>
                      <span>反向题</span>
                    </div>
                    <div className="dt-item-list">
                      {columns.map((c) => (
                        <div className="dt-item" key={c}>
                          <label>
                            <input
                              type="checkbox"
                              checked={items.includes(c)}
                              onChange={() => toggleItem(c)}
                            />
                            <span>{c}</span>
                          </label>
                          <input
                            type="checkbox"
                            aria-label={`${c} 为反向题`}
                            disabled={!items.includes(c)}
                            checked={reverse.includes(c)}
                            onChange={() => {
                              setReverse((v) => (v.includes(c) ? v.filter((x) => x !== c) : [...v, c]))
                              invalidate()
                            }}
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
              {ruleTab === 'questionnaire' && (
                <div className="dt-questionnaire">
                  <div className="dt-live-preview">
                    <label>
                      <input
                        type="checkbox"
                        checked={autoPreview}
                        onChange={(e) => setAutoPreview(e.target.checked)}
                      />
                      设置变化后自动预览
                    </label>
                    <span role="status" aria-atomic="true">
                      {previewing
                        ? '正在核对排除情况…'
                        : prepared
                          ? `保留 ${prepared.summary.retained_n} / ${prepared.summary.original_n} 条 · 排除 ${prepared.summary.excluded_n} 条`
                          : autoPreview
                            ? '修改下方规则，核对后保存新版本'
                            : '自动预览已关闭，修改后请手动预览'}
                    </span>
                    {prepared && !previewing && (
                      <button
                        className="btn"
                        onClick={() => {
                          impact.current?.focus({ preventScroll: true })
                          impact.current?.scrollIntoView({ block: 'start' })
                        }}
                      >
                        查看排除明细
                      </button>
                    )}
                  </div>
                  <div className="dt-rule-layout">
                    <div>
                      <h3>缺失与完成状态</h3>
                      <label className="dt-field">
                        特殊缺失编码
                        <input
                          value={missingCodes}
                          onChange={(e) => {
                            setMissingCodes(e.target.value)
                            invalidate()
                          }}
                          placeholder="例如：99, 999, 未作答"
                        />
                        <small>仅应用到右侧选中的题目。按原列类型区分数字与文本，原文件保留。</small>
                      </label>
                      <label className="dt-check-line dt-check-top">
                        <input
                          type="checkbox"
                          checked={completedOnly}
                          onChange={(e) => {
                            setCompletedOnly(e.target.checked)
                            invalidate()
                          }}
                        />
                        仅保留已完成的问卷
                      </label>
                      {completedOnly && (
                        <div className="dt-fields-2">
                          {choose('完成状态列', completedColumn, setCompletedColumn, columns, '选择状态列')}
                          <label className="dt-field">
                            完成状态编码
                            <input
                              value={completedValue}
                              onChange={(e) => {
                                setCompletedValue(e.target.value)
                                invalidate()
                              }}
                              placeholder="completed"
                            />
                          </label>
                        </div>
                      )}
                      {!columns.includes('collection_status') && !completedColumn && (
                        <p className="dt-help">
                          未发现离线采集完成标记。外部问卷如有完成状态列，请明确对应；否则不判断完成状态。
                        </p>
                      )}
                      <h3>作答用时</h3>
                      {choose(
                        '作答时长列',
                        duration,
                        (v) => {
                          setDuration(v)
                          setDurationUnit(v.endsWith('_ms') ? 'ms' : 's')
                        },
                        columns,
                        '不检查时长',
                      )}
                      {duration && (
                        <div className="dt-fields-2">
                          <label className="dt-field">
                            原列的时长单位
                            <select
                              aria-label="原列的时长单位"
                              value={durationUnit}
                              onChange={(e) => {
                                setDurationUnit(e.target.value)
                                invalidate()
                              }}
                            >
                              <option value="s">秒 / 中文用时文本</option>
                              <option value="ms">毫秒 ms</option>
                            </select>
                          </label>
                          <label className="dt-field">
                            最短作答时间（秒）
                            <input
                              type="number"
                              min="0"
                              value={minSeconds}
                              onChange={(e) => {
                                setMinSeconds(e.target.value)
                                invalidate()
                              }}
                            />
                          </label>
                        </div>
                      )}
                      {duration && (
                        <p className="dt-help">
                          {durationUnit === 'ms'
                            ? '原列数值会先除以 1000，再与秒数阈值比较。'
                            : '支持数字秒数、125秒、2分15秒等格式。'}{' '}
                          未解析的时长不计入有效问卷，并显示排除情况。
                        </p>
                      )}
                      <h3>注意力与规律作答</h3>
                      <div className="dt-fields-2">
                        {choose(
                          '注意力检查题（可选）',
                          attentionColumn,
                          setAttentionColumn,
                          columns,
                          '不检查',
                        )}
                        <label className="dt-field">
                          预期正确答案
                          <input
                            value={attentionExpected}
                            onChange={(e) => {
                              setAttentionExpected(e.target.value)
                              invalidate()
                            }}
                            placeholder="例如：3 或 同意"
                          />
                        </label>
                      </div>
                      <label className="dt-field">
                        允许的最大连续同值题数
                        <input
                          type="number"
                          min="0"
                          step="1"
                          value={longstring}
                          onChange={(e) => {
                            setLongstring(e.target.value)
                            invalidate()
                          }}
                        />
                        <small>0 表示不检查。超过阈值的答卷排除，题目顺序按右侧勾选顺序。</small>
                      </label>
                    </div>
                    <div>
                      <h3>重复提交</h3>
                      {choose(
                        '问卷编号列',
                        idColumn,
                        (v) => {
                          setIdColumn(v)
                          setDuplicatePolicy('review')
                        },
                        columns,
                        '不检查重复编号',
                      )}
                      {idColumn && (
                        <>
                          <label className="dt-field">
                            重复编号处理
                            <select
                              value={duplicatePolicy}
                              onChange={(e) => {
                                setDuplicatePolicy(e.target.value)
                                invalidate()
                              }}
                            >
                              <option value="review">仅提示，保留所有记录</option>
                              <option value="first">保留首条合格记录</option>
                              <option value="last">保留末条合格记录</option>
                            </select>
                          </label>
                          <p className="dt-help">
                            先应用其他条件，再按当前行序检查。忽略编号两端空格，空编号分别保留。追踪研究请先确认是否为多次测量。
                          </p>
                          {prepared?.summary.id_check && (
                            <p className="dt-id-result" role="status">
                              {prepared.summary.id_check.groups} 组重复编号，涉及{' '}
                              {prepared.summary.id_check.rows} 条记录
                            </p>
                          )}
                        </>
                      )}
                      <h3>缺失与规律作答</h3>
                      <label className="dt-field">
                        最多允许缺失题数
                        <input
                          type="number"
                          min="0"
                          step="1"
                          max={qItems.length || undefined}
                          placeholder="留空不限制"
                          value={maxMissing}
                          onChange={(e) => {
                            setMaxMissing(e.target.value)
                            invalidate()
                          }}
                        />
                        <small>先转换特殊缺失编码，再统计下方所选题目。填 0 只保留全部已答的记录。</small>
                      </label>
                      <div className="dt-item-label">
                        <span>题目范围 · 已选 {qItems.length}</span>
                        {qItems.length > 0 && (
                          <button
                            className="dt-inline-btn"
                            onClick={() => {
                              setQItems([])
                              invalidate()
                            }}
                          >
                            清空选择
                          </button>
                        )}
                        <button
                          className="dt-inline-btn"
                          onClick={() => {
                            setQItems(
                              numeric.filter(
                                (c) =>
                                  ![idColumn, completedColumn, duration, attentionColumn, subject].includes(
                                    c,
                                  ),
                              ),
                            )
                            invalidate()
                          }}
                        >
                          选数值题
                        </button>
                      </div>
                      <div className="dt-item-list">
                        {columns.map((c) => (
                          <div className="dt-item" key={c}>
                            <label>
                              <input
                                type="checkbox"
                                checked={qItems.includes(c)}
                                onChange={() => {
                                  setQItems((prev) =>
                                    prev.includes(c) ? prev.filter((v) => v !== c) : [...prev, c],
                                  )
                                  invalidate()
                                }}
                              />
                              <span>{c}</span>
                            </label>
                            <span className="muted">{qItems.includes(c) ? qItems.indexOf(c) + 1 : ''}</span>
                          </div>
                        ))}
                      </div>
                      <p className="dt-help">请核对并排除编号、时长等辅助列。检查顺序与勾选顺序相同。</p>
                    </div>
                  </div>
                </div>
              )}
              {ruleTab === 'filter' && (
                <div className="dt-filter-row">
                  {choose('筛选变量', filterCol, setFilterCol, columns, '选择变量')}
                  <label className="dt-field">
                    保留满足条件的记录
                    <select
                      value={filterOp}
                      onChange={(e) => {
                        setFilterOp(e.target.value)
                        invalidate()
                      }}
                    >
                      <option value="gte">大于或等于</option>
                      <option value="lte">小于或等于</option>
                      <option value="eq">等于</option>
                      <option value="ne">不等于</option>
                      <option value="notna">不缺失</option>
                    </select>
                  </label>
                  {filterOp !== 'notna' && (
                    <label className="dt-field">
                      条件值
                      <input
                        value={filterValue}
                        onChange={(e) => {
                          setFilterValue(e.target.value)
                          invalidate()
                        }}
                        placeholder="输入阈值或选项"
                      />
                    </label>
                  )}
                </div>
              )}
              {ruleTab === 'trials' && (
                <div>
                  <div className="dt-fields-3">
                    {choose('被试编号', subject, setSubject, columns, '选择编号列')}
                    {choose('反应时', rt, setRt, numeric.length ? numeric : columns, '选择反应时列')}
                    {choose('实验条件', condition, setCondition)}
                  </div>
                  <div className="dt-fields-3">
                    {choose('正确性列（1 / true = 正确）', correct, setCorrect)}
                    {choose('试次阶段', phase, setPhase)}
                    <label className="dt-field">
                      正式阶段编码
                      <input
                        value={phaseValue}
                        onChange={(e) => {
                          setPhaseValue(e.target.value)
                          invalidate()
                        }}
                        placeholder="test"
                      />
                    </label>
                  </div>
                  <div className="dt-fields-3">
                    {choose('练习标记（true = 练习）', practice, setPractice, columns, '不检查练习')}
                    {choose('超时标记（true = 超时）', timeout, setTimeoutColumn, columns, '不检查超时')}
                    {choose('采集状态（completed = 完成）', status, setStatus, columns, '不检查完成状态')}
                  </div>
                  <div className="dt-fields-3">
                    <label className="dt-field">
                      反应时下限
                      <input
                        type="number"
                        value={minRT}
                        onChange={(e) => {
                          setMinRT(e.target.value)
                          invalidate()
                        }}
                      />
                    </label>
                    <label className="dt-field">
                      反应时上限
                      <input
                        type="number"
                        value={maxRT}
                        onChange={(e) => {
                          setMaxRT(e.target.value)
                          invalidate()
                        }}
                      />
                    </label>
                    <label className="dt-field">
                      数据中的时间单位
                      <select
                        value={unit}
                        onChange={(e) => {
                          const next = e.target.value
                          if (next !== unit) {
                            const factor = next === 's' ? 0.001 : 1000
                            setMinRT((v) => String(Number(v) * factor))
                            setMaxRT((v) => String(Number(v) * factor))
                          }
                          setUnit(next)
                          invalidate()
                        }}
                      >
                        <option value="ms">毫秒 ms</option>
                        <option value="s">秒 s</option>
                      </select>
                    </label>
                  </div>
                  <div className="dt-fields-2">
                    <label className="dt-field">
                      个体 × 条件极端值规则
                      <select
                        value={trim}
                        onChange={(e) => {
                          setTrim(e.target.value)
                          invalidate()
                        }}
                      >
                        <option value="none">不做个体内截尾</option>
                        <option value="sd">均值 ± 3 SD</option>
                        <option value="mad">中位数 ± 3 MAD</option>
                      </select>
                    </label>
                    <label className="dt-check-line">
                      <input
                        type="checkbox"
                        checked={aggregate}
                        onChange={(e) => {
                          setAggregate(e.target.checked)
                          invalidate()
                        }}
                      />
                      汇总为被试 × 条件的平均反应时
                    </label>
                  </div>
                  <label className="dt-check-line">
                    <input
                      type="checkbox"
                      checked={trialWide}
                      onChange={(e) => {
                        setTrialWide(e.target.checked)
                        invalidate()
                      }}
                    />
                    直接展开条件为宽表，供配对检验使用
                  </label>
                  {trialWide && (
                    <p className="dt-help">
                      请指定实验条件列。每名被试一行，每个条件一列，采用有效试次均值；缺失条件保留为空，并在预览中提示。
                    </p>
                  )}
                  <p className="dt-help">
                    已识别的离线采集标记默认选中，仅保留正式、未超时、正确且已完成的记录。外部文件请手动对应字段；未选择的标记不参与检查，具体限制会列在预览中。时间边界使用原始列单位，原始试次保留。
                  </p>
                </div>
              )}
              {ruleTab === 'compute' && (
                <div className="dt-rule-layout">
                  <div>
                    <label className="dt-field">
                      计算方式
                      <select
                        aria-label="计算方式"
                        value={computeOp}
                        onChange={(e) => {
                          setComputeOp(e.target.value)
                          invalidate()
                        }}
                      >
                        <option value="center">均值中心化 x − M</option>
                        <option value="zscore">Z 标准化（样本 SD）</option>
                        <option value="log1p">对数 ln(x + 1)</option>
                        <option value="reverse">反向计分</option>
                        <option value="mean">多列均分（全有效）</option>
                        <option value="sum">多列总分（全有效）</option>
                        <option value="product">乘积 / 交互项</option>
                        <option value="difference">差值（第 1 列 − 第 2 列）</option>
                        <option value="ratio">比值（第 1 列 / 第 2 列）</option>
                        <option value="add_constant">加常数</option>
                        <option value="multiply_constant">乘常数</option>
                        <option value="recode">按原值重编码</option>
                      </select>
                    </label>
                    <label className="dt-field">
                      生成的新列名
                      <input
                        value={computeName}
                        onChange={(e) => {
                          setComputeName(e.target.value)
                          invalidate()
                        }}
                        placeholder="例如：压力_Z、分组编码"
                      />
                    </label>
                    {['add_constant', 'multiply_constant'].includes(computeOp) && (
                      <label className="dt-field">
                        常数
                        <input
                          type="number"
                          value={computeConstant}
                          onChange={(e) => {
                            setComputeConstant(e.target.value)
                            invalidate()
                          }}
                        />
                      </label>
                    )}
                    {computeOp === 'reverse' && (
                      <div className="dt-fields-2">
                        <label className="dt-field">
                          量尺下限
                          <input
                            type="number"
                            value={low}
                            onChange={(e) => {
                              setLow(e.target.value)
                              invalidate()
                            }}
                          />
                        </label>
                        <label className="dt-field">
                          量尺上限
                          <input
                            type="number"
                            value={high}
                            onChange={(e) => {
                              setHigh(e.target.value)
                              invalidate()
                            }}
                          />
                        </label>
                      </div>
                    )}
                    {computeOp === 'recode' && (
                      <>
                        <label className="dt-field">
                          原值 = 新值（每行一条）
                          <textarea
                            value={recodeText}
                            onChange={(e) => {
                              setRecodeText(e.target.value)
                              invalidate()
                            }}
                            placeholder={'男 = 0\n女 = 1'}
                          />
                        </label>
                        <label className="dt-field">
                          未匹配的值
                          <select
                            value={recodeRest}
                            onChange={(e) => {
                              setRecodeRest(e.target.value)
                              invalidate()
                            }}
                          >
                            <option value="keep">保留原值</option>
                            <option value="missing">记为缺失</option>
                          </select>
                        </label>
                      </>
                    )}
                    <p className="dt-help">
                      只执行所列的受控运算。来源列不覆盖，分母为零等情况在预览中提示。顺序敏感的运算按右侧点击顺序使用变量。
                    </p>
                  </div>
                  <div>
                    <div className="dt-item-label">
                      <span>来源变量（按顺序勾选）</span>
                      <span>{computeCols.length} 个</span>
                    </div>
                    <div className="dt-item-list">
                      {columns.map((c) => (
                        <div className="dt-item" key={c}>
                          <label>
                            <input
                              type="checkbox"
                              checked={computeCols.includes(c)}
                              onChange={() => {
                                setComputeCols((prev) =>
                                  prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c],
                                )
                                invalidate()
                              }}
                            />
                            <span>{c}</span>
                          </label>
                          <span className="muted">
                            {computeCols.includes(c) ? computeCols.indexOf(c) + 1 : ''}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
              {ruleTab === 'pivot' && (
                <div>
                  <div className="dt-fields-3">
                    {choose('宽表的被试编号', pivotSubject, setPivotSubject, columns, '选择编号')}
                    {choose('展开为列的条件', pivotCondition, setPivotCondition, columns, '选择条件')}
                    {choose('放入单元格的数值', pivotValue, setPivotValue, columns, '选择数值列')}
                  </div>
                  <label className="dt-field">
                    同一被试与条件有多次记录时
                    <select
                      aria-label="重复试次汇总方式"
                      value={pivotMethod}
                      onChange={(e) => {
                        setPivotMethod(e.target.value)
                        invalidate()
                      }}
                    >
                      <option value="mean">计算均值</option>
                      <option value="median">计算中位数</option>
                      <option value="error">报错并要求先核对</option>
                      <option value="first">保留第一条</option>
                    </select>
                  </label>
                  <p className="dt-help">
                    每行对应一名被试，每个条件生成一列。编号保留文本格式。缺失条件保留为空值；生成后可直接在统计分析中选择两个条件做配对检验。
                  </p>
                </div>
              )}
              {ruleTab === 'dictionary' && (
                <div>
                  {choose(
                    '编辑的变量',
                    dictColumn,
                    (c) => {
                      setDictColumn(c)
                      const e = dictionary[c] || {}
                      setDictLabel(e.label || '')
                      setDictRole(e.role || 'continuous')
                      setDictLow(e.min === undefined ? '' : String(e.min))
                      setDictHigh(e.max === undefined ? '' : String(e.max))
                      setDictUnit(e.unit || '')
                    },
                    columns,
                    '选择变量',
                  )}
                  <div className="dt-fields-3">
                    <label className="dt-field">
                      显示说明
                      <input
                        value={dictLabel}
                        onChange={(e) => {
                          setDictLabel(e.target.value)
                          invalidate()
                        }}
                      />
                    </label>
                    <label className="dt-field">
                      测量属性
                      <select
                        value={dictRole}
                        onChange={(e) => {
                          setDictRole(e.target.value)
                          invalidate()
                        }}
                      >
                        <option value="continuous">连续数值</option>
                        <option value="ordinal">有序分类</option>
                        <option value="nominal">无序分类</option>
                        <option value="identifier">被试编号</option>
                      </select>
                    </label>
                    <label className="dt-field">
                      单位
                      <input
                        value={dictUnit}
                        onChange={(e) => {
                          setDictUnit(e.target.value)
                          invalidate()
                        }}
                        placeholder="ms、秒、分…"
                      />
                    </label>
                  </div>
                  <div className="dt-fields-2">
                    <label className="dt-field">
                      合法下限（可选）
                      <input
                        type="number"
                        value={dictLow}
                        onChange={(e) => {
                          setDictLow(e.target.value)
                          invalidate()
                        }}
                      />
                    </label>
                    <label className="dt-field">
                      合法上限（可选）
                      <input
                        type="number"
                        value={dictHigh}
                        onChange={(e) => {
                          setDictHigh(e.target.value)
                          invalidate()
                        }}
                      />
                    </label>
                  </div>
                  <p className="dt-help">
                    变量属性随新版本保存。声明范围不会自动删除数据或改变列类型，越界值请在清洗步骤中明确处理。
                  </p>
                </div>
              )}
              {ruleTab === 'advanced' && (
                <div>
                  <p className="dt-help">可组合字段映射、缺失编码、反向计分和筛选。规则随数据版本保存。</p>
                  <textarea
                    className="dt-code"
                    spellCheck={false}
                    aria-label="JSON 数据处理规则"
                    value={advanced}
                    onChange={(e) => {
                      setAdvanced(e.target.value)
                      invalidate()
                    }}
                  />
                  <details className="dt-rules-help">
                    <summary>查看规则示例</summary>
                    <pre>
                      {
                        '{\n  "rename": {"Q1": "压力1"},\n  "missing_values": {"压力1": [99, 999]},\n  "reverse": [{"column": "Q2", "min": 1, "max": 7}],\n  "filters": [{"column": "年龄", "op": "gte", "value": 18}]\n}'
                      }
                    </pre>
                  </details>
                </div>
              )}
              <div className="dt-prep-footer">
                <span className="dt-help">
                  {prepared ? '预览已就绪，原始数据尚未改变。' : '当前设置只作用于新的数据版本。'}
                </span>
                <button
                  className="btn primary"
                  disabled={busy || previewing}
                  onClick={() => void runPreview()}
                >
                  {busy ? <RefreshCw className="dt-spin" size={15} /> : <Search size={15} />}预览处理影响
                </button>
              </div>
              {prepared && (
                <div
                  className="dt-impact"
                  tabIndex={-1}
                  ref={impact}
                  role="region"
                  aria-label="处理影响和排除明细"
                >
                  <div className="dt-impact-head">
                    <div>
                      <h3>这次处理会改变什么</h3>
                      <p>
                        {prepared.summary.output_n
                          ? '核对下方记录，再保存新版本。'
                          : '没有保留可用记录，请调整规则后再保存。当前版本未改变。'}
                      </p>
                    </div>
                    <button
                      className="btn primary"
                      disabled={
                        busy ||
                        previewing ||
                        !prepared.summary.output_n ||
                        preparedRevision !== project.revision
                      }
                      onClick={() => void commit()}
                    >
                      <Check size={15} />
                      保存为新版本
                    </button>
                  </div>
                  <div className="dt-impact-numbers">
                    <span>
                      原始记录<strong>{prepared.summary.original_n}</strong>
                    </span>
                    <ArrowRight size={17} />
                    <span>
                      保留记录<strong>{prepared.summary.retained_n}</strong>
                    </span>
                    <span>
                      排除<strong>{prepared.summary.excluded_n}</strong>
                    </span>
                    <span>
                      输出行<strong>{prepared.summary.output_n}</strong>
                    </span>
                  </div>
                  {prepared.summary.steps.map((s, i) => (
                    <div className="dt-audit-row" key={i}>
                      <span>{s.step}</span>
                      <span>
                        {s.excluded !== undefined
                          ? `排除 ${s.excluded} 条`
                          : s.affected !== undefined
                            ? `影响 ${s.affected} 格`
                            : ''}{' '}
                        · 剩余 {s.remaining} 行
                      </span>
                    </div>
                  ))}
                  {prepared.summary.warnings.map((w, i) => (
                    <p className="dt-warning" key={i}>
                      {w}
                    </p>
                  ))}
                  {preparedRules && (
                    <RowReview
                      key={JSON.stringify(preparedRules)}
                      review={prepared}
                      base={prefix}
                      versionUrl={`${prefix}/datasets/${dataset.id}/versions/${version.id}`}
                      duplicateCount={prepared.summary.id_check?.rows ?? 0}
                      body={{
                        revision: preparedRevision,
                        dataset_id: dataset.id,
                        version_id: version.id,
                        rules: preparedRules,
                      }}
                    />
                  )}
                  {prepared.summary.output_n > 0 && (
                    <h4 className="dt-preview-title">处理后预览 · 前 {prepared.preview.rows.length} 行</h4>
                  )}
                  <DataTable
                    frame={prepared.preview}
                    columns={prepared.preview.columns.map((c, i) => ({ c, i }))}
                    small
                  />
                  <p className="dt-help">
                    采用新版本后，基于其他数据版本的分析仍可回查，正式论文引用需重新核对。
                  </p>
                </div>
              )}
            </section>
          )}
          <section className="dt-grid-panel panel">
            <div className="dt-grid-toolbar">
              <div className="dt-view-tabs">
                <button aria-pressed={view === 'data'} onClick={() => setView('data')}>
                  <Table2 size={15} />
                  数据视图
                </button>
                <button aria-pressed={view === 'dictionary'} onClick={() => setView('dictionary')}>
                  <Settings2 size={15} />
                  变量字典
                </button>
              </div>
              <label className="dt-search">
                <Search size={15} />
                <input
                  aria-label="搜索变量"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="查找变量…"
                />
              </label>
            </div>
            {loading ? (
              <div className="dt-loading">
                <RefreshCw size={18} className="dt-spin" />
                正在读取这一版数据…
              </div>
            ) : view === 'data' ? (
              <DataTable frame={frame} columns={visible} />
            ) : (
              <div className="dt-table-wrap">
                <table className="dt-table dt-dictionary">
                  <thead>
                    <tr>
                      <th>变量名 / 说明</th>
                      <th>数据类型</th>
                      <th>有效 / 缺失</th>
                      <th>不同取值</th>
                      <th>观察范围 / 合法范围</th>
                    </tr>
                  </thead>
                  <tbody>
                    {frame.profile
                      .filter((c) => !query || c.name.toLowerCase().includes(query.toLowerCase()))
                      .map((c) => (
                        <tr key={c.name}>
                          <td>
                            <strong>{c.name}</strong>
                            {dictionary[c.name]?.label && <small>{dictionary[c.name].label}</small>}
                          </td>
                          <td>
                            <span className={`dt-type ${c.kind === 'number' ? 'numeric' : ''}`}>
                              {c.kind === 'number' ? '数值' : '文本'}
                            </span>
                            <small>{c.dtype}</small>
                          </td>
                          <td>
                            {frame.total - c.missing}
                            <span className="muted"> / {c.missing}</span>
                          </td>
                          <td>{c.unique}</td>
                          <td className={c.identifier ? 'dt-identifier-range' : undefined}>
                            {c.kind === 'number' ? `${cell(c.min, c.identifier)} — ${cell(c.max, c.identifier)}` : '—'}
                            {dictionary[c.name]?.min !== undefined && (
                              <small>
                                合法 {dictionary[c.name].min} — {dictionary[c.name].max}{' '}
                                {dictionary[c.name].unit || ''}
                              </small>
                            )}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="dt-pagination">
              <span>
                {view === 'data' && rows.length
                  ? `第 ${offset + 1}–${Math.min(offset + rows.length, frame.total)} 行，共 ${frame.total} 行`
                  : `共 ${columns.length} 个变量`}
              </span>
              <div>
                <button
                  aria-label="上一页"
                  disabled={loading || offset === 0 || view !== 'data'}
                  onClick={() => setOffset((n) => Math.max(0, n - 50))}
                >
                  <ArrowLeft size={15} />
                </button>
                <button
                  aria-label="下一页"
                  disabled={loading || offset + rows.length >= frame.total || view !== 'data'}
                  onClick={() => setOffset((n) => n + 50)}
                >
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>
          </section>
        </>
      )}
      {showExport && dataset && version && (
        <div
          className="dt-modal-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget && !busy) setShowExport(false)
          }}
        >
          <section
            className="dt-import-dialog dt-export-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="dt-export-title"
            onKeyDown={(e) => {
              if (e.key === 'Escape' && !busy) setShowExport(false)
            }}
          >
            <header>
              <div>
                <span className="dt-eyebrow">另存逐行研究数据</span>
                <h2 id="dt-export-title">导出此版数据</h2>
              </div>
              <button
                className="dt-icon-btn"
                aria-label="关闭数据导出"
                disabled={busy}
                onClick={() => setShowExport(false)}
              >
                <X size={19} />
              </button>
            </header>
            <div className="dt-dialog-body">
              <p>
                即将另存「{dataset.name}」第 {dataset.versions.findIndex((v) => v.id === version.id) + 1} 版的{' '}
                <strong>
                  {version.rows} 行 × {version.columns.length} 列
                </strong>
                数据。
              </p>
              <FormatPicker
                value={exportFormat}
                change={(f) => {
                  setExportFormat(f)
                  setExportError('')
                }}
                disabled={busy}
              />
              <div className="dt-warning">
                这是逐行数据文件，可能包含答卷、被试编号等研究资料。它不会自动匿名化，也不属于论文交付包。请按参与者授权范围保管和分享。
              </div>
              {exportError && (
                <p className="dt-warning" role="alert">
                  {exportError}
                </p>
              )}
            </div>
            <footer>
              <button className="btn" autoFocus disabled={busy} onClick={() => setShowExport(false)}>
                取消
              </button>
              <button className="btn primary" disabled={busy} onClick={() => void exportData()}>
                <Download size={15} />
                确认另存逐行数据
              </button>
            </footer>
          </section>
        </div>
      )}
      {showImport && (
        <ImportDialog
          key={identity}
          studyId={study.id}
          datasets={study.datasets}
          activeDataset={dataset?.id}
          {...{ prefix, project, identity, identityRef, update, notify }}
          close={() => setShowImport(false)}
        />
      )}
    </div>
  )
}

function DataTable({
  frame,
  columns,
  small = false,
}: {
  frame: FramePreview
  columns: { c: string; i: number }[]
  small?: boolean
}) {
  const profiles = new Map(frame.profile?.map((profile) => [profile.name, profile]))
  return (
    <div className={`dt-table-wrap ${small ? 'dt-small-table' : ''}`}>
      <table className="dt-table">
        <thead>
          <tr>
            <th className="dt-row-index">#</th>
            {columns.map(({ c }) => (
              <th key={c}>
                {c}
                <span>{profiles.get(c)?.kind === 'number' ? '123' : 'Aa'}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {frame.rows.map((row, i) => (
            <tr key={i}>
              <td className="dt-row-index">{(frame.offset || 0) + i + 1}</td>
              {columns.map(({ c, i: col }) => {
                const text = cell(row[col], profiles.get(c)?.identifier)
                return (
                  <td key={c} className={row[col] === null ? 'dt-missing' : ''} title={text}>
                    {text}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {!frame.rows.length && <div className="dt-no-rows">当前规则没有保留任何记录，请调整后再预览。</div>}
    </div>
  )
}

function ImportDialog({
  prefix,
  project,
  identity,
  identityRef,
  update,
  notify,
  close,
  datasets,
  activeDataset,
  studyId,
}: {
  studyId: string
  datasets: Dataset[]
  activeDataset?: string
  prefix: string
  project: DeskProps['project']
  identity: string
  identityRef: React.RefObject<string>
  update: DeskProps['update']
  notify: DeskProps['notify']
  close: () => void
}) {
  const [file, setFile] = useState<File | null>(null),
    [name, setName] = useState(''),
    [textCols, setTextCols] = useState(''),
    [sheet, setSheet] = useState(''),
    [mapping, setMapping] = useState<Record<string, string>>({})
  const [candidate, setCandidate] = useState<{ preview: FramePreview; meta: Meta } | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const [target, setTarget] = useState('')
  const [mappingName, setMappingName] = useState(''),
    [templateId, setTemplateId] = useState(''),
    [expectedColumns, setExpectedColumns] = useState<string[] | null>(null)
  const [standardJsPsych, setStandardJsPsych] = useState(false)
  const supportsJsPsych = !!file && /\.(csv|tsv|jsonl?)$/i.test(file.name)
  const jsonTrials = standardJsPsych && !!file && /\.jsonl?$/i.test(file.name)
  const savedMappings = (project.studies.find((s) => s.id === studyId)?.import_mappings || []) as {
    id: string
    name: string
    source_columns: string[]
    options: { rename?: Record<string, string>; text_columns?: string[]; sheet_name?: string; jspsych_standard?: boolean }
  }[]
  const [ready, setReady] = useState(false),
    [sourceColumns, setSourceColumns] = useState<string[]>([])
  const generation = useRef(0),
    dialogRef = useRef<HTMLElement>(null)
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, studyId, source: `data-import:${studyId}`, dirty: !!file },
      }),
    )
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, studyId, source: `data-import:${studyId}`, dirty: false },
        }),
      )
    }
  }, [file, project.id, studyId])
  const invalidate = () => {
    generation.current++
    setReady(false)
  }
  useEffect(() => {
    setReady(false)
  }, [project.revision])
  useEffect(() => {
    const prior = document.activeElement as HTMLElement | null
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !busy) close()
      if (e.key === 'Tab') {
        const nodes = Array.from(
          dialogRef.current?.querySelectorAll<HTMLElement>(
            'button:not(:disabled),input:not(:disabled),select:not(:disabled),summary',
          ) || [],
        ).filter((el) => el.offsetParent !== null)
        const first = nodes[0],
          last = nodes[nodes.length - 1]
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault()
          last?.focus()
        }
        if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault()
          first?.focus()
        }
      }
    }
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('keydown', key)
      prior?.focus()
    }
  }, [busy])
  const importOptions = {
    text_columns: jsonTrials ? [] : split(textCols),
    ...(sheet ? { sheet_name: sheet } : {}),
    ...(standardJsPsych ? { jspsych_standard: true } : {}),
    rename: Object.fromEntries(Object.entries(mapping).filter(([a, b]) => a !== b)),
  }
  const payload = () => {
    const f = new FormData()
    if (file) f.set('file', file)
    f.set('revision', String(project.revision))
    if (target) f.set('dataset_id', target)
    f.set('name', name || file?.name || '导入数据')
    f.set(
      'options',
      JSON.stringify({
        ...importOptions,
        ...(expectedColumns ? { expected_columns: expectedColumns } : {}),
      }),
    )
    return f
  }
  const previewImport = async () => {
    if (!file) return
    const token = ++generation.current
    try {
      setBusy(true)
      setError('')
      setReady(false)
      const data = await api<{ preview: FramePreview; meta: Meta }>(
        `${prefix}/import-preview`,
        form(payload()),
      )
      if (token !== generation.current) return
      setCandidate(data)
      setSourceColumns((prev) =>
        prev.length
          ? prev
          : Array.isArray(data.meta.source_columns)
            ? (data.meta.source_columns as string[])
            : data.preview.columns,
      )
      setReady(true)
    } catch (e) {
      if (token === generation.current) setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const submit = async () => {
    if (!file || !candidate || !ready) return
    try {
      setBusy(true)
      const next = await api<Project>(`${prefix}/import`, form(payload()))
      if (identityRef.current === identity) {
        update(next)
        notify('数据已导入，已有研究数据保持完整。')
        close()
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const sheets = Array.isArray(candidate?.meta.sheets) ? (candidate!.meta.sheets as string[]) : []
  const saveMapping = async () => {
    if (!ready || !candidate || !mappingName.trim()) return
    try {
      setBusy(true)
      setError('')
      const next = await api<Project>(
        `${prefix}/import-mappings`,
        json({
          revision: project.revision,
          name: mappingName.trim(),
          source_columns: sourceColumns,
          options: importOptions,
        }),
      )
      update(next)
      notify('导入字段映射已保存在当前研究，可用于下一批文件。')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div
      className="dt-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busy) close()
      }}
    >
      <section
        ref={dialogRef}
        className="dt-import-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="dt-import-title"
      >
        <header>
          <div>
            <span className="dt-eyebrow">导入到当前研究</span>
            <h2 id="dt-import-title">导入研究数据</h2>
          </div>
          <button className="dt-icon-btn" aria-label="关闭导入" disabled={busy} onClick={close}>
            <X size={20} />
          </button>
        </header>
        <div className="dt-dialog-body">
          {savedMappings.length > 0 && (
            <label className="dt-field">
              复用本研究的导入映射
              <select
                aria-label="复用导入映射"
                value={templateId}
                onChange={(e) => {
                  const id = e.target.value
                  setTemplateId(id)
                  const m = savedMappings.find((x) => x.id === id)
                  setMapping(m?.options.rename || {})
                  setStandardJsPsych(m?.options.jspsych_standard === true)
                  setError('')
                  setTextCols(m?.options.text_columns?.join(', ') || '')
                  setSheet(m?.options.sheet_name || '')
                  setExpectedColumns(m?.source_columns || null)
                  setSourceColumns([])
                  setCandidate(null)
                  invalidate()
                }}
              >
                <option value="">不复用，重新核对字段</option>
                {savedMappings.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
              <small>复用只限当前研究。文件字段不同会阻止导入，需重新核对。</small>
            </label>
          )}
          <label className="dt-upload-zone">
            <Upload size={24} />
            <strong>{file ? file.name : '选择数据文件'}</strong>
            <span>文件保留在本机 · 最大 50 MB</span>
            <input
              type="file"
              accept=".csv,.tsv,.xlsx,.xls,.sav,.json,.jsonl,.docx,.md,.markdown"
              onChange={(e) => {
                const f = e.target.files?.[0]
                setFile(f || null)
                setName(f?.name.replace(/\.[^.]+$/, '') || '')
                const selected = savedMappings.find((m) => m.id === templateId)
                setStandardJsPsych(selected?.options.jspsych_standard === true)
                setError('')
                setMapping(selected?.options.rename || {})
                setSheet(selected?.options.sheet_name || '')
                setSourceColumns([])
                setCandidate(null)
                invalidate()
              }}
            />
          </label>
          {(supportsJsPsych || standardJsPsych) && (
            <div className="dt-field">
              <label className="dt-check-line">
                <input
                  type="checkbox"
                  checked={standardJsPsych}
                  disabled={busy}
                  onChange={(e) => {
                    setStandardJsPsych(e.target.checked)
                    setTemplateId('')
                    setExpectedColumns(null)
                    setMapping({})
                    setSheet('')
                    setSourceColumns([])
                    setCandidate(null)
                    setError('')
                    invalidate()
                  }}
                />
                标准 jsPsych 7/8 格式
              </label>
              {standardJsPsych && (
                <small>
                  {file && !supportsJsPsych
                    ? '请改选 CSV、TSV、JSON 或 JSONL，或取消标准格式。'
                    : '外部试次表会统一编号和反应时列名，保留未作答行。本机离线结果请到“问卷与实验 → 数据回收”核验。'}
                </small>
              )}
            </div>
          )}
          <label className="dt-field">
            导入方式
            <select
              value={target}
              onChange={(e) => {
                setTarget(e.target.value)
                invalidate()
              }}
            >
              <option value="">创建独立数据集（保留全部现有数据）</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  新增到「{d.name}」的版本{d.id === activeDataset ? ' · 当前' : ''}
                </option>
              ))}
            </select>
            {target && <small>保留历史版本。新文件作为独立来源，不沿用原实验说明。已保存的分析规则可用于新一批数据。</small>}
          </label>
          <div className="dt-fields-2">
            <label className="dt-field">
              数据集名称
              <input
                autoFocus
                value={name}
                onChange={(e) => {
                  setName(e.target.value)
                  invalidate()
                }}
                placeholder="例如：研究一原始答卷"
              />
            </label>
            <label className="dt-field">
              按文本保留的编号列
              <input
                disabled={jsonTrials}
                value={textCols}
                onChange={(e) => {
                  setTextCols(e.target.value)
                  invalidate()
                }}
                placeholder="编号, participant_id"
              />
              <small>{jsonTrials ? 'JSON 中的编号按原文件类型导入。' : standardJsPsych
                ? '常用被试编号自动按文本保留。其他列请填原始列名。'
                : '避免 001 被转换为 1，多个列名用逗号分隔。'}</small>
            </label>
          </div>
          {sheets.length > 1 && (
            <label className="dt-field">
              工作表
              <select
                value={sheet}
                onChange={(e) => {
                  setSheet(e.target.value)
                  setSourceColumns([])
                  setMapping({})
                  invalidate()
                }}
              >
                <option value="">第一个工作表</option>
                {sheets.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
          )}
          {error && (
            <p className="dt-warning" role="alert">
              {error}
            </p>
          )}
          {candidate && (
            <div className="dt-import-preview">
              <div className="dt-row-spread">
                <strong>导入预览</strong>
                <span className="muted">
                  {candidate.preview.total} 行 · {candidate.preview.columns.length} 列
                </span>
              </div>
              {standardJsPsych && !!(candidate.meta.rt_quality as Meta | undefined)?.missing && (
                <p>原始反应时为空 {String((candidate.meta.rt_quality as Meta).missing)} 行，未自动填入时长。</p>
              )}
              {standardJsPsych && Array.isArray(candidate.meta.warnings) && candidate.meta.warnings.map((warning, i) => (
                <p key={i} className="dt-warning" role="alert">{String(warning)}</p>
              ))}
              <div className="dt-save-mapping">
                <label className="dt-field">
                  保存为本研究的导入映射
                  <input
                    value={mappingName}
                    onChange={(e) => setMappingName(e.target.value)}
                    placeholder="例如：问卷星七点量表导出"
                    maxLength={100}
                  />
                </label>
                <button
                  className="btn"
                  disabled={!ready || !mappingName.trim() || busy}
                  onClick={() => void saveMapping()}
                >
                  保存字段映射
                </button>
              </div>
              <details>
                <summary>
                  <ChevronDown size={14} />
                  调整字段名称
                </summary>
                <div className="dt-mapping">
                  {sourceColumns.map((c) => (
                    <label key={c}>
                      <span>{c}</span>
                      <ArrowRight size={13} />
                      <input
                        aria-label={`${c} 的新列名`}
                        value={mapping[c] ?? c}
                        onChange={(e) => {
                          setMapping((m) => ({ ...m, [c]: e.target.value }))
                          invalidate()
                        }}
                      />
                    </label>
                  ))}
                </div>
              </details>
              {standardJsPsych && candidate.preview.columns.length > 3 && (
                <small className="dt-preview-swipe muted">左右滑动表格可查看其余字段。</small>
              )}
              <DataTable
                frame={candidate.preview}
                columns={candidate.preview.columns.map((c, i) => ({ c, i }))}
                small
              />
            </div>
          )}
        </div>
        <footer>
          <p>
            {candidate && !ready
              ? '设置已更改，请重新预览后再确认。'
              : '预览后核对字段和编号，再添加到当前研究。'}
          </p>
          <div>
            <button className="btn" disabled={!file || busy || (standardJsPsych && !supportsJsPsych)} onClick={() => void previewImport()}>
              {busy ? <RefreshCw size={15} className="dt-spin" /> : <Search size={15} />}预览文件
            </button>
            <button
              className="btn primary"
              disabled={!candidate || !ready || busy}
              onClick={() => void submit()}
            >
              <Check size={15} />
              确认导入
            </button>
          </div>
        </footer>
      </section>
    </div>
  )
}
