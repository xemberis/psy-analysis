import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, Calculator, Download, Save } from 'lucide-react'
import { api, download, json } from './api'
import type { DeskProps, Project } from './types'
import './power.css'

type Settings = {
  method: string
  mode: string
  effect: number
  alpha: number
  power: number
  n: number
  groups: number
  measurements: number
  predictors: number
  df: number
  ratio: number
  correlation: number
  loss_rate: number
  a: number
  b: number
  design: string
  effect_source: string
}
type Method = {
  id: string
  label: string
  effect_label: string
  default_effect: number
  modes: { value: string; label: string }[]
}
type Point = { x: number; y: number | null; low?: number; high?: number; solved?: boolean }
type Result = {
  label: string
  mode: string
  solved: boolean
  primary: number | null
  required_n: number | null
  recruit_n: number | null
  actual_power: number | null
  settings: Settings
  assumptions?: string
  failure_reason?: string
  group_sizes: number[]
  power_curve: Point[]
  curve_effect?: number | null
  sample_curve: Point[]
  basis: string
  notes: string[]
  point?: { n: number; power: number; group_sizes?: number[]; mc_low?: number; mc_high?: number } | null
}
type Saved = { id: string; created_at: string; settings: Settings; result: Result }
const defaults = (): Settings => ({
  method: 'independent_t',
  mode: 'sample_size',
  effect: 0.5,
  alpha: 0.05,
  power: 0.8,
  n: 100,
  groups: 3,
  measurements: 3,
  predictors: 3,
  df: 1,
  ratio: 1,
  correlation: 0.5,
  loss_rate: 0,
  a: 0.3,
  b: 0.3,
  design: '2x2',
  effect_source: '',
})
const precise = (n: number | null | undefined, digits = 3) =>
  typeof n === 'number' ? n.toLocaleString(undefined, { maximumFractionDigits: digits }) : '未求解'

function Curve({
  points,
  title,
  probability = false,
  target,
}: {
  points: Point[]
  title: string
  probability?: boolean
  target?: number
}) {
  const valid = points.filter((p) => p.y !== null && Number.isFinite(p.y)) as (Point & { y: number })[]
  if (!valid.length) return <p className="muted">该设置没有可显示的曲线点。</p>
  const width = 500,
    height = 175,
    left = 48,
    right = 16,
    top = 17,
    bottom = 32
  const minX = Math.min(...valid.map((p) => p.x)),
    maxX = Math.max(...valid.map((p) => p.x)),
    maxY = probability ? 1 : Math.max(...valid.map((p) => p.y), 1) * 1.05
  const x = (n: number) => left + ((n - minX) / (maxX - minX || 1)) * (width - left - right),
    y = (n: number) => height - bottom - (n / maxY) * (height - top - bottom)
  const segments: string[] = []
  let segment = ''
  points.forEach((p) => {
    if (p.y === null) {
      if (segment) segments.push(segment)
      segment = ''
    } else segment += (segment ? ' ' : '') + x(p.x) + ',' + y(p.y)
  })
  if (segment) segments.push(segment)
  return (
    <figure className="power-curve">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={left} x2={width - right} y1={y(maxY * f)} y2={y(maxY * f)} className="power-grid" />
            <text x={left - 8} y={y(maxY * f) + 4} textAnchor="end">
              {probability ? `${Math.round(maxY * f * 100)}%` : precise(maxY * f, 0)}
            </text>
          </g>
        ))}
        {target !== undefined && (
          <line x1={left} x2={width - right} y1={y(target)} y2={y(target)} className="power-target" />
        )}
        {segments.map((path, i) => (
          <polyline key={i} points={path} className="power-line" />
        ))}
        {valid.map((p, i) => (
          <g key={i}>
            {p.low !== undefined && p.high !== undefined && (
              <line x1={x(p.x)} x2={x(p.x)} y1={y(p.low)} y2={y(p.high)} className="power-interval" />
            )}
            <circle cx={x(p.x)} cy={y(p.y)} r="3.4" className="power-dot">
              <title>
                {precise(p.x)} → {probability ? `${(p.y * 100).toFixed(2)}%` : precise(p.y, 0)}
              </title>
            </circle>
          </g>
        ))}
        {[minX, (minX + maxX) / 2, maxX].map((n, i) => (
          <text key={i} x={x(n)} y={height - 12} textAnchor="middle">
            {precise(n, probability ? 0 : 3)}
          </text>
        ))}
      </svg>
      <div className="power-axis-label">
        {probability ? '横轴：计划有效人数 N · 纵轴：理论功效' : '横轴：假设效应量 · 纵轴：所需有效人数'}
        {target !== undefined ? ' · 虚线为目标功效' : ''}
      </div>
    </figure>
  )
}

export type PowerPreset = {
  method: string
  measurements?: number
  effect?: number
  note: string
}

type PlannerProps = Pick<DeskProps, 'project' | 'study' | 'update' | 'notify'> & {
  onUse: (basis: string) => void
  preset?: PowerPreset | null
}

export default function Power({ preset, onReturn, ...props }: PlannerProps & { onReturn: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    if (!element) return
    element.showModal()
    return () => element.close()
  }, [preset])
  return (
    <>
      <Planner {...props} />
      {preset && createPortal(
        <dialog className="experiment-power" ref={dialog} aria-label="实验样本量规划"
          onCancel={(event) => { event.preventDefault(); onReturn() }}>
          <header>
            <strong>实验样本量规划</strong>
            <button type="button" className="btn" onClick={onReturn}>返回实验编辑</button>
          </header>
          <Planner {...props} preset={preset} />
        </dialog>,
        document.body,
      )}
    </>
  )
}

function Planner({ project, study, update, notify, onUse, preset }: PlannerProps) {
  const initialSettings = (): Settings => {
    const base = defaults()
    if (!preset) return base
    return { ...base, method: preset.method, measurements: preset.measurements ?? base.measurements,
      effect: preset.effect ?? base.effect }
  }
  const [s, setSettings] = useState<Settings>(initialSettings),
    [methods, setMethods] = useState<Method[]>([]),
    [result, setResult] = useState<Result | null>(null)
  const [busy, setBusy] = useState(false),
    [dirty, setDirty] = useState(false),
    [savedId, setSavedId] = useState(''),
    [warning, setWarning] = useState('')
  const plans = (Array.isArray(study.power_plans) ? study.power_plans : []) as Saved[]
  const base = `/projects/${project.id}/studies/${study.id}/power`,
    key = `psy-power-draft-${project.id}-${study.id}`
  const method = methods.find((m) => m.id === s.method),
    mediation = s.method === 'mediation_mc'
  // The hidden effect is not an input to a sensitivity calculation.
  const inputs = s.mode === 'sensitivity' ? { ...s, effect: method?.default_effect ?? 0.5 } : s
  useEffect(() => {
    let alive = true
    api<Method[]>(`${base}/catalog`)
      .then((m) => {
        if (alive) setMethods(m)
      })
      .catch((e) => {
        if (alive) setWarning(e instanceof Error ? e.message : '无法读取规划方法')
      })
    return () => {
      alive = false
    }
  }, [base])
  useEffect(() => {
    if (preset) return
    try {
      const draft = JSON.parse(sessionStorage.getItem(key) || 'null')
      if (draft && typeof draft.method === 'string' && typeof draft.n === 'number') {
        setSettings({ ...defaults(), ...draft })
        setDirty(true)
      }
    } catch {
      setWarning('规划草稿无法恢复，请核对输入。')
    }
  }, [key, preset])
  useEffect(() => {
    if (preset) return
    window.dispatchEvent(
      new CustomEvent('psy-desk-dirty', {
        detail: { projectId: project.id, source: `power-${study.id}`, dirty },
      }),
    )
    if (dirty) {
      try {
        sessionStorage.setItem(key, JSON.stringify(s))
      } catch {
        setWarning('输入草稿暂未缓存，请先保存规划。')
      }
    }
    return () => {
      window.dispatchEvent(
        new CustomEvent('psy-desk-dirty', {
          detail: { projectId: project.id, source: `power-${study.id}`, dirty: false },
        }),
      )
    }
  }, [s, dirty, key, project.id, study.id, preset])
  const patch = <K extends keyof Settings>(field: K, value: Settings[K]) => {
    setSettings((p) => ({ ...p, [field]: value }))
    setResult(null)
    setSavedId('')
    setDirty(true)
  }
  const task = async (fn: () => Promise<void>) => {
    setBusy(true)
    if (preset) setWarning('')
    try {
      await fn()
    } catch (e) {
      const message = e instanceof Error ? e.message : '规划操作失败'
      if (preset) setWarning(message)
      else notify(message, 'error')
    } finally {
      setBusy(false)
    }
  }
  const calculate = () =>
    task(async () => {
      setResult(await api<Result>(`${base}/preview`, json({ settings: inputs })))
      setSavedId('')
      setDirty(true)
    })
  const save = (use = false) =>
    task(async () => {
      if (savedId && result) {
        if (use) onUse(result.basis)
        return
      }
      const next = await api<Project>(base, json({ revision: project.revision, settings: inputs })),
        latest = ((next.studies.find((v) => v.id === study.id)?.power_plans || []) as Saved[]).at(-1)
      if (!latest) throw new Error('保存结果未找到，请刷新项目核对')
      update(next)
      setResult(latest.result)
      setSavedId(latest.id)
      setDirty(false)
      try {
        if (!preset) sessionStorage.removeItem(key)
      } catch {}
      if (use) onUse(latest.result.basis)
      notify(use ? '规划已保存，并加入方案的样本量依据草稿' : '样本规划已保存，旧记录保留')
    })
  const choose = (id: string) => {
    const row = plans.find((p) => p.id === id)
    if (row) {
      setSettings(row.settings)
      setResult(row.result)
      setSavedId(id)
      setDirty(false)
    }
  }
  const input = (field: keyof Settings, label: string, min: number, max: number, step = 1) => (
    <label className="field">
      {label}
      <input
        aria-label={label}
        type="number"
        min={min}
        max={max}
        step={step}
        value={s[field] as number}
        onChange={(e) => patch(field, Number(e.target.value))}
      />
    </label>
  )
  return (
    <details className="power-planner" open={preset ? true : undefined}>
      <summary>
        <Calculator size={17} />
        <span>样本量与检验力规划</span>
        <small>{plans.length ? `${plans.length} 份已保存规划` : '先设定假设，再看需要多少人'}</small>
      </summary>
      <div className="power-content">
        <p className="power-intro">
          基于预先设定的效应量与统计假设计算，不读取研究数据。人数和功效均为规划值。
        </p>
        {preset && (
          <p className="power-intro">
            {preset.note} 返回时保留实验草稿，试算结果需另行保存。
          </p>
        )}
        {!preset && warning && (
          <p className="power-warning" role="alert">
            {warning}
          </p>
        )}
        {!preset && plans.length > 0 && (
          <label className="field power-history">
            查看已保存规划
            <select
              aria-label="查看已保存规划"
              value={savedId}
              disabled={busy || dirty}
              onChange={(e) => choose(e.target.value)}
            >
              <option value="">当前输入</option>
              {plans
                .slice()
                .reverse()
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.result.label} · {new Date(p.created_at).toLocaleString()}
                  </option>
                ))}
            </select>
            {dirty && <small>保存当前输入后可切换历史规划。</small>}
          </label>
        )}
        <fieldset className="power-inputs" disabled={busy}>
          <label className="field">
            规划方法
            <select
              aria-label="规划方法"
              value={s.method}
              onChange={(e) => {
                const m = methods.find((v) => v.id === e.target.value)
                setSettings((p) => ({
                  ...p,
                  method: e.target.value,
                  effect: m?.default_effect ?? 0.5,
                  mode: 'sample_size',
                }))
                setResult(null)
                setSavedId('')
                setDirty(true)
              }}
            >
              {!s.method && <option value="" disabled>请选择规划方法</option>}
              {methods.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            计算目标
            <select aria-label="计算目标" value={s.mode} onChange={(e) => patch('mode', e.target.value)}>
              {method?.modes.map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
          {!mediation &&
            s.mode !== 'sensitivity' &&
            input(
              'effect',
              method?.effect_label || '假设效应量',
              s.method === 'correlation' ? -0.999 : 0,
              s.method === 'correlation' ? 0.999 : 5,
              0.01,
            )}
          {input('alpha', '显著性水平 α', 0.000001, 0.499, 0.001)}
          {input('power', '目标检验力 1−β', 0.01, 0.9999, 0.01)}
          {(s.mode !== 'sample_size' || mediation) &&
            input('n', '计划有效人数 N', mediation ? 30 : 2, mediation ? 1000 : 50000, mediation ? 10 : 1)}
          {s.method === 'independent_t' && input('ratio', '分组比 n₂/n₁', 0.05, 20, 0.1)}
          {['oneway_anova', 'mixed_anova'].includes(s.method) && input('groups', '独立组数', 2, 20)}
          {['rm_anova', 'mixed_anova'].includes(s.method) && (
            <>
              {input('measurements', '每人测量次数', 2, 20)}
              {input('correlation', '预期重复测量相关 ρ', -0.999, 0.999, 0.05)}
            </>
          )}
          {s.method === 'factorial' && (
            <label className="field">
              因素水平
              <input
                value={s.design}
                onChange={(e) => patch('design', e.target.value)}
                placeholder="2x2 或 2x3x2"
              />
            </label>
          )}
          {s.method === 'multiple_regression' && input('predictors', '预测变量数（不含截距）', 1, 100)}
          {s.method === 'chisq' && input('df', '检验自由度', 1, 100)}
          {mediation && (
            <>
              {input('a', '标准化路径 a', -0.95, 0.95, 0.05)}
              {input('b', '标准化路径 b', -0.95, 0.95, 0.05)}
            </>
          )}
          {s.mode === 'sample_size' && input('loss_rate', '预设失访/无效比例（0—0.8）', 0, 0.8, 0.05)}
          <label className="field power-source">
            效应量来源或最小有意义效应
            <textarea
              rows={2}
              value={s.effect_source}
              maxLength={2000}
              onChange={(e) => patch('effect_source', e.target.value)}
              placeholder="记录参考文献、预实验或最小有意义差异，Cohen 惯例不能代替依据。"
            />
          </label>
        </fieldset>
        <div className="row power-actions">
          <button className="btn primary" disabled={busy || !method} onClick={calculate}>
            <Calculator size={16} />
            {busy ? '正在计算' : '计算并查看曲线'}
          </button>
          {mediation && (
            <button
              className="btn"
              disabled={busy}
              onClick={() =>
                task(() => download(`${base}/notebook`, 'mediation-planning.ipynb', json({ settings: s })))
              }
            >
              <Download size={15} />
              自定义计算单
            </button>
          )}
          <button
            className="btn ghost"
            disabled={busy || !dirty}
            onClick={() => {
              setSettings(initialSettings())
              setResult(null)
              setDirty(false)
              setSavedId('')
              try {
                if (!preset) sessionStorage.removeItem(key)
              } catch {}
            }}
          >
            还原输入
          </button>
        </div>
        {preset && warning && <p className="power-warning" role="alert">{warning}</p>}
        {mediation && (
          <p className="power-limit">
            中介复用合成模拟参考表，不在本页执行大批模拟。a/b=.05 至 .9、步长 .05，N=30 至 1000、步长
            10，α=.05/.01/.001。其他组合可下载精确输入计算单，运行前核对云端额度。
          </p>
        )}
        {result && (
          <section className="power-result" aria-live="polite">
            <div className="power-result-head">
              <div>
                <span>
                  {result.mode === 'sample_size'
                    ? '规划所需有效人数'
                    : result.mode === 'sensitivity'
                      ? '可检出的最小效应'
                      : '给定人数下的理论功效'}
                </span>
                <strong>
                  {result.mode === 'achieved' && result.primary !== null
                    ? `${(result.primary * 100).toFixed(1)}%`
                    : precise(result.primary, result.mode === 'sample_size' ? 0 : 4)}
                </strong>
              </div>
              <div>
                <span>{result.mode === 'sample_size' ? '含预设损耗的拟招募人数' : '实际用于计算的人数'}</span>
                <strong>
                  {precise(result.mode === 'sample_size' ? result.recruit_n : (result.point?.n ?? null), 0)}
                </strong>
              </div>
              <span className="pill">假设下的规划值</span>
            </div>
            {!result.solved && (
              <p className="power-warning">{result.failure_reason || '当前设置未获得可靠结果'}</p>
            )}
            {result.mode === 'sample_size' && result.group_sizes.length > 0 && (
              <p className="muted">先验分配人数 · {result.group_sizes.join(' / ')}</p>
            )}
            {result.point?.group_sizes &&
              result.point.group_sizes.length > 0 &&
              result.mode !== 'sample_size' && (
                <p className="muted">
                  给定人数的实际整数分配 · {result.point.group_sizes.join(' / ')}
                  {result.point.n !== s.n ? `，计划 ${s.n} 人，按等组使用 ${result.point.n} 人` : ''}
                </p>
              )}
            {result.point?.mc_low !== undefined && result.point?.mc_high !== undefined && (
              <p>
                在计划有效人数 {result.point.n} 下，模拟误差的 95% 区间为{' '}
                {(result.point.mc_low * 100).toFixed(2)}% 至 {(result.point.mc_high * 100).toFixed(2)}
                %，只表示模拟次数引起的误差。
              </p>
            )}
            <div className="power-charts">
              <Curve
                points={result.power_curve}
                title={
                  result.mode === 'sensitivity' && result.curve_effect != null
                    ? `人数与理论功效 · 按可检出效应 ${precise(result.curve_effect, 4)} 计算`
                    : '人数与理论功效'
                }
                probability
                target={s.power}
              />
              {result.sample_curve.length > 0 && (
                <Curve points={result.sample_curve} title="效应假设与所需人数" />
              )}
            </div>
            <details className="power-values">
              <summary>查看曲线数值与计算前提</summary>
              <div className="power-tables">
                <table>
                  <caption>人数与理论功效</caption>
                  <thead>
                    <tr>
                      <th>计划人数</th>
                      <th>理论功效</th>
                      <th>模拟区间</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.power_curve.map((p, i) => (
                      <tr key={i}>
                        <td>{p.x}</td>
                        <td>{p.y === null ? '未解' : `${(p.y * 100).toFixed(2)}%`}</td>
                        <td>
                          {p.low !== undefined && p.high !== undefined
                            ? `${(p.low * 100).toFixed(2)}%—${(p.high * 100).toFixed(2)}%`
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {result.sample_curve.length > 0 && (
                  <table>
                    <caption>效应假设与所需人数</caption>
                    <thead>
                      <tr>
                        <th>效应量</th>
                        <th>所需人数</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.sample_curve.map((p, i) => (
                        <tr key={i}>
                          <td>{precise(p.x)}</td>
                          <td>{precise(p.y, 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
              <p>{result.assumptions}</p>
            </details>
            <ul className="power-notes">
              {result.notes.map((note, i) => (
                <li key={i}>{note}</li>
              ))}
            </ul>
            <div className="power-basis">{result.basis}</div>
            <div className="row power-actions">
              <button className="btn" disabled={busy || !!savedId} onClick={() => void save()}>
                <Save size={15} />
                {savedId ? '已保存' : '保存本次规划'}
              </button>
              <button
                className="btn primary"
                disabled={busy || !result.solved}
                onClick={() => void save(true)}
              >
                保存并加入样本量依据
                <ArrowRight size={15} />
              </button>
            </div>
          </section>
        )}
      </div>
    </details>
  )
}
