import { useEffect, useState } from 'react'
import { ArrowLeft, Calculator, Check, Play, Plus, Save, Trash2 } from 'lucide-react'
import { api, json } from '../api'
import type { Project, Study } from '../types'
import type { StroopColor, StroopDesignConfig } from './runtime/prng'
import './experiment.css'

const DEFAULT_COLORS: StroopColor[] = [
  { id: 'red', label: '红', hex: '#ff5c5c', key: 'd' },
  { id: 'green', label: '绿', hex: '#4cd964', key: 'f' },
  { id: 'blue', label: '蓝', hex: '#4da6ff', key: 'j' },
  { id: 'yellow', label: '黄', hex: '#ffd43b', key: 'k' },
]

interface CheckResult {
  total_trials: number
  practice_trials: number
  formal_trials: number
  estimated_minutes: number
  blocks: { block: number; total: number; congruent: number; incongruent: number; adjacent_repeats: number }[]
  contrast: { id: string; label: string; hex: string; key: string; contrast_ratio: number; accessible: boolean }[]
  warnings: string[]
  sample_trials: {
    trial_id: string
    block: number
    condition: string
    word_label: string
    color_label: string
    color_hex: string
    correct_response: string
    iti_ms: number
  }[]
}

export interface ExperimentStudioProps {
  project: Project
  study: Study
  initial?: Partial<StroopDesignConfig> | null
  protocols: { id: string; version: number; title: string }[]
  update: (next: Project) => void
  notify: (message: string, kind?: 'ok' | 'error') => void
  onClose: () => void
  onSavedAndPilot?: (design: StroopDesignConfig) => void
  onOpenPower?: () => void
}

export default function ExperimentStudio({
  project,
  study,
  initial,
  protocols,
  update,
  notify,
  onClose,
  onSavedAndPilot,
  onOpenPower,
}: ExperimentStudioProps) {
  const [title, setTitle] = useState(initial?.title || 'Stroop 色词干扰实验')
  const [instructions, setInstructions] = useState(
    initial?.instructions ||
      '屏幕中央将依次出现彩色汉字。请忽略汉字本身的字义，尽可能又快又准地根据汉字的墨水颜色按下对应按键。',
  )
  const [protocolId, setProtocolId] = useState(initial?.protocol_id || '')
  const [colors, setColors] = useState<StroopColor[]>(
    initial?.colors?.length ? initial.colors.map((c) => ({ ...c })) : DEFAULT_COLORS.map((c) => ({ ...c })),
  )
  const [canvasTheme, setCanvasTheme] = useState<'dark' | 'light'>(initial?.canvas_theme || 'dark')
  const [congruentRatio, setCongruentRatio] = useState(initial?.congruent_ratio ?? 0.5)
  const [practiceTrials, setPracticeTrials] = useState(initial?.practice_trials ?? 16)
  const [formalTrials, setFormalTrials] = useState(initial?.formal_trials ?? 160)
  const [blocks, setBlocks] = useState(initial?.blocks ?? 4)
  const [fixationMs, setFixationMs] = useState(initial?.fixation_ms ?? 500)
  const [timeoutMs, setTimeoutMs] = useState(initial?.timeout_ms ?? 2000)
  const [itiMinMs, setItiMinMs] = useState(initial?.iti_min_ms ?? 500)
  const [itiMaxMs, setItiMaxMs] = useState(initial?.iti_max_ms ?? 800)
  const [practiceFeedback, setPracticeFeedback] = useState(initial?.practice_feedback ?? true)
  const [showKeyHints, setShowKeyHints] = useState<'always' | 'practice_only' | 'none'>(
    initial?.show_key_hints || 'practice_only',
  )
  const [noImmediateRepeat, setNoImmediateRepeat] = useState(initial?.no_immediate_repeat ?? true)
  const [allowCustomPid, setAllowCustomPid] = useState(initial?.allow_custom_pid ?? true)
  const [check, setCheck] = useState<CheckResult | null>(null)
  const [checkError, setCheckError] = useState('')
  const [busy, setBusy] = useState(false)

  const base = `/projects/${project.id}/studies/${study.id}`

  const payload = {
    kind: 'experiment' as const,
    engine: 'jspsych_v8' as const,
    paradigm: 'stroop' as const,
    title,
    instructions,
    colors,
    canvas_theme: canvasTheme,
    congruent_ratio: congruentRatio,
    practice_trials: practiceTrials,
    formal_trials: formalTrials,
    blocks,
    fixation_ms: fixationMs,
    timeout_ms: timeoutMs,
    iti_min_ms: itiMinMs,
    iti_max_ms: itiMaxMs,
    practice_feedback: practiceFeedback,
    show_key_hints: showKeyHints,
    no_immediate_repeat: noImmediateRepeat,
    allow_custom_pid: allowCustomPid,
  }

  useEffect(() => {
    let alive = true
    const timer = window.setTimeout(() => {
      api<{ check: CheckResult }>(`${base}/experiments/check`, json({ design: payload }))
        .then((res) => {
          if (alive) {
            setCheck(res.check)
            setCheckError('')
          }
        })
        .catch((err) => {
          if (alive) {
            setCheck(null)
            setCheckError(err instanceof Error ? err.message : '参数检查未通过')
          }
        })
    }, 260)
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [JSON.stringify(payload), base])

  const saveDesign = async (thenPilot = false) => {
    setBusy(true)
    try {
      const next = await api<Project>(
        `${base}/designs`,
        json({
          revision: project.revision,
          protocol_id: protocolId || null,
          design: payload,
        }),
      )
      update(next)
      const savedStudy = next.studies.find((s) => s.id === study.id)
      const designs = (savedStudy?.designs || []) as StroopDesignConfig[]
      const saved = designs[designs.length - 1]
      notify('Stroop 实验版本已保存，可直接试跑、合成干跑或导出离线程序')
      if (thenPilot && saved && onSavedAndPilot) {
        onSavedAndPilot(saved)
      } else {
        onClose()
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : '保存实验失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  const updateColor = (index: number, patch: Partial<StroopColor>) => {
    setColors((old) => old.map((c, i) => (i === index ? { ...c, ...patch } : c)))
  }

  const addColor = () => {
    if (colors.length >= 6) return
    const n = colors.length + 1
    setColors((old) => [...old, { id: `color${n}`, label: `色${n}`, hex: '#c084fc', key: String(n) }])
  }

  return (
    <div className="exp-studio-backdrop" role="dialog" aria-modal="true" aria-label="Stroop 实验工作室">
      <header className="exp-studio-bar">
        <div className="row">
          <button type="button" className="btn ghost" onClick={onClose}>
            <ArrowLeft size={16} />
            返回研究
          </button>
          <div>
            <strong>Stroop 色词干扰实验 · jsPsych 8 工作室</strong>
            <small className="muted" style={{ display: 'block' }}>
              设计即契约：保存后自动衔接试跑、多指标汇总、配对 t 检验与论文方法段
            </small>
          </div>
        </div>
        <div className="row">
          {onOpenPower && (
            <button type="button" className="btn ghost" onClick={onOpenPower}>
              <Calculator size={15} />
              顺手算样本量
            </button>
          )}
          <button
            type="button"
            className="btn"
            disabled={busy || !!checkError}
            onClick={() => void saveDesign(true)}
          >
            <Play size={15} />
            保存并试跑
          </button>
          <button
            type="button"
            className="btn primary"
            disabled={busy || !!checkError}
            onClick={() => void saveDesign(false)}
          >
            <Save size={15} />
            {busy ? '正在保存…' : '保存实验版本'}
          </button>
        </div>
      </header>

      <div className="exp-studio-body">
        <section className="stack">
          <div className="panel stack">
            <h3>基础信息与指导语</h3>
            <label className="field">
              实验名称
              <input value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} />
            </label>
            {protocols.length > 0 && (
              <label className="field">
                关联内部研究方案（可选，不进入离线程序）
                <select value={protocolId} onChange={(e) => setProtocolId(e.target.value)}>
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
              </label>
            )}
            <label className="field">
              参与者指导语
              <textarea
                rows={3}
                value={instructions}
                maxLength={5000}
                onChange={(e) => setInstructions(e.target.value)}
              />
            </label>
          </div>

          <div className="panel stack">
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <h3>刺激颜色、按键映射与画布对比度</h3>
              <div className="row">
                <select
                  aria-label="画布背景主题"
                  value={canvasTheme}
                  onChange={(e) => setCanvasTheme(e.target.value as 'dark' | 'light')}
                >
                  <option value="dark">深色中性画布（推荐，黄字更清晰）</option>
                  <option value="light">浅色白色画布</option>
                </select>
                {colors.length < 6 && (
                  <button type="button" className="btn ghost small" onClick={addColor}>
                    <Plus size={14} />
                    添加颜色
                  </button>
                )}
              </div>
            </div>
            {colors.map((c, idx) => {
              const info = check?.contrast.find((item) => item.id === c.id)
              return (
                <div className="exp-color-row" key={`${c.id}-${idx}`}>
                  <input
                    type="color"
                    aria-label={`选择${c.label}色值`}
                    value={c.hex}
                    onChange={(e) => updateColor(idx, { hex: e.target.value })}
                  />
                  <input
                    aria-label="颜色文字"
                    value={c.label}
                    maxLength={12}
                    onChange={(e) => updateColor(idx, { label: e.target.value })}
                    placeholder="颜色字"
                  />
                  <input
                    aria-label="对应按键"
                    value={c.key}
                    maxLength={1}
                    onChange={(e) => updateColor(idx, { key: e.target.value.toLowerCase() })}
                    placeholder="按键"
                  />
                  <span>
                    {info ? (
                      <span className={info.accessible ? 'exp-badge-ok' : 'exp-badge-warn'}>
                        {info.contrast_ratio}:1
                      </span>
                    ) : (
                      '—'
                    )}
                  </span>
                  {colors.length > 2 && (
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label="删除颜色"
                      onClick={() => setColors((old) => old.filter((_, i) => i !== idx))}
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              )
            })}
          </div>

          <div className="panel stack">
            <h3>试次结构与时间控制</h3>
            <div className="exp-grid-3">
              <label className="field">
                练习试次数
                <input
                  type="number"
                  min={0}
                  max={80}
                  value={practiceTrials}
                  onChange={(e) => setPracticeTrials(Number(e.target.value))}
                />
              </label>
              <label className="field">
                正式试次数
                <input
                  type="number"
                  min={8}
                  max={600}
                  value={formalTrials}
                  onChange={(e) => setFormalTrials(Number(e.target.value))}
                />
              </label>
              <label className="field">
                正式区组数
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={blocks}
                  onChange={(e) => setBlocks(Number(e.target.value))}
                />
              </label>
            </div>
            <div className="exp-grid-3">
              <label className="field">
                一致条件比例
                <input
                  type="number"
                  min={0.2}
                  max={0.8}
                  step={0.05}
                  value={congruentRatio}
                  onChange={(e) => setCongruentRatio(Number(e.target.value))}
                />
              </label>
              <label className="field">
                注视点时长（ms）
                <input
                  type="number"
                  min={100}
                  max={3000}
                  step={50}
                  value={fixationMs}
                  onChange={(e) => setFixationMs(Number(e.target.value))}
                />
              </label>
              <label className="field">
                最长反应时限（ms）
                <input
                  type="number"
                  min={300}
                  max={10000}
                  step={100}
                  value={timeoutMs}
                  onChange={(e) => setTimeoutMs(Number(e.target.value))}
                />
              </label>
            </div>
            <div className="exp-grid-3">
              <label className="field">
                试次间隔下限（ms）
                <input
                  type="number"
                  min={0}
                  max={5000}
                  step={50}
                  value={itiMinMs}
                  onChange={(e) => setItiMinMs(Number(e.target.value))}
                />
              </label>
              <label className="field">
                试次间隔上限（ms）
                <input
                  type="number"
                  min={0}
                  max={5000}
                  step={50}
                  value={itiMaxMs}
                  onChange={(e) => setItiMaxMs(Number(e.target.value))}
                />
              </label>
              <label className="field">
                按键提示显示策略
                <select
                  value={showKeyHints}
                  onChange={(e) => setShowKeyHints(e.target.value as 'always' | 'practice_only' | 'none')}
                >
                  <option value="practice_only">仅练习阶段显示</option>
                  <option value="always">全程显示</option>
                  <option value="none">不显示</option>
                </select>
              </label>
            </div>
            <div className="exp-check-grid">
              <label>
                <input
                  type="checkbox"
                  checked={practiceFeedback}
                  onChange={(e) => setPracticeFeedback(e.target.checked)}
                />
                练习阶段显示正误反馈
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={noImmediateRepeat}
                  onChange={(e) => setNoImmediateRepeat(e.target.checked)}
                />
                约束相邻试次不同字、不同墨水色
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={allowCustomPid}
                  onChange={(e) => setAllowCustomPid(e.target.checked)}
                />
                允许输入/预设匿名研究编号（便于后续与问卷拼接）
              </label>
            </div>
          </div>
        </section>

        <aside className="stack">
          <div className="panel stack">
            <h3>设计检查与预期序列</h3>
            {checkError ? (
              <p className="design-draft-warning" role="alert">
                {checkError}
              </p>
            ) : check ? (
              <>
                <div className="exp-stat-strip">
                  <span>
                    总试次<strong>{check.total_trials}</strong>
                  </span>
                  <span>
                    练习 / 正式
                    <strong>
                      {check.practice_trials} / {check.formal_trials}
                    </strong>
                  </span>
                  <span>
                    预计时长<strong>约 {check.estimated_minutes} 分钟</strong>
                  </span>
                </div>
                {check.warnings.map((w, i) => (
                  <p key={i} className="muted" style={{ margin: 0, fontSize: 13 }}>
                    · {w}
                  </p>
                ))}
                <div className="exp-table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>区组</th>
                        <th>总数</th>
                        <th>一致</th>
                        <th>不一致</th>
                        <th>相邻重复</th>
                      </tr>
                    </thead>
                    <tbody>
                      {check.blocks.map((b) => (
                        <tr key={b.block}>
                          <td>第 {b.block} 区组</td>
                          <td>{b.total}</td>
                          <td>{b.congruent}</td>
                          <td>{b.incongruent}</td>
                          <td>{b.adjacent_repeats}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <details open>
                  <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 14 }}>
                    样例正式试次序列预览（前 8 条）
                  </summary>
                  <div className="exp-table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>编号</th>
                          <th>条件</th>
                          <th>呈现</th>
                          <th>正确键</th>
                          <th>间隔</th>
                        </tr>
                      </thead>
                      <tbody>
                        {check.sample_trials.slice(0, 8).map((t) => (
                          <tr key={t.trial_id}>
                            <td>{t.trial_id}</td>
                            <td>{t.condition}</td>
                            <td style={{ color: t.color_hex, fontWeight: 700, background: canvasTheme === 'dark' ? '#1f2428' : '#fff' }}>
                              {t.word_label}（{t.color_label}）
                            </td>
                            <td>{t.correct_response.toUpperCase()}</td>
                            <td>{t.iti_ms} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              </>
            ) : (
              <p className="muted">正在检查设计参数…</p>
            )}
          </div>
          <div className="panel stack">
            <h3>
              <Check size={15} /> 自动附带的研究契约
            </h3>
            <p className="muted" style={{ margin: 0, fontSize: 13 }}>
              保存后系统将自动绑定：① 服务端随机序列真值核验；② 一键多指标汇总（一致/不一致平均 RT、Stroop 干扰效应、正确率、遗漏率、切屏次数）；③ 统计页「配对样本 t 检验」建议套餐；④ 论文方法段参数与排除计数草稿。
            </p>
          </div>
        </aside>
      </div>
    </div>
  )
}
