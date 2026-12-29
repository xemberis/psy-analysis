import { useEffect, useState } from 'react'
import { ArrowLeft, Calculator, Check, Play, Plus, Save, Trash2, Upload } from 'lucide-react'
import { api, form, json } from '../api'
import type { Project, Study } from '../types'
import type { CustomStimulusItem, StroopColor, StroopDesignConfig } from './runtime/prng'
import './experiment.css'

const DEFAULT_COLORS: StroopColor[] = [
  { id: 'red', label: '红', hex: '#ff5c5c', key: 'd' },
  { id: 'green', label: '绿', hex: '#4cd964', key: 'f' },
  { id: 'blue', label: '蓝', hex: '#4da6ff', key: 'j' },
  { id: 'yellow', label: '黄', hex: '#ffd43b', key: 'k' },
]

const PARADIGM_META: { id: StroopDesignConfig['paradigm']; label: string; title: string; instr: string }[] = [
  {
    id: 'stroop',
    label: 'Stroop 色词/情绪词',
    title: 'Stroop 色词干扰实验',
    instr: '屏幕中央将依次出现彩色汉字。请忽略字义，尽可能又快又准地根据墨水颜色按下对应按键。',
  },
  {
    id: 'flanker',
    label: 'Flanker 侧翼冲突',
    title: 'Flanker 箭头侧翼冲突实验',
    instr: '屏幕中央将出现一排箭头。请忽略两侧箭头，尽可能又快又准地判断正中间箭头的方向并按键。',
  },
  {
    id: 'go_nogo',
    label: 'Go/No-Go 反应抑制',
    title: 'Go/No-Go 反应抑制实验',
    instr: '看到 Go 刺激时请尽快按下反应键；看到 No-Go 刺激时请抑制冲动、不要按任何键。',
  },
  {
    id: 'n_back',
    label: 'N-back 工作记忆',
    title: '2-back 工作记忆刷新实验',
    instr: '屏幕将依次出现单个字母。请判断当前字母是否与前第 N 个出现的字母相同，相同请按目标键。',
  },
  {
    id: 'recognition',
    label: '再认记忆（学习+测验）',
    title: '词语学习与再认记忆实验',
    instr: '本实验分为学习与测验两阶段。请先记住学习阶段出现的词语，随后在测验阶段判断每个词是旧词还是新词。',
  },
  {
    id: 'custom_blocks',
    label: '自定义积木编排',
    title: '自定义多阶段行为实验',
    instr: '请按屏幕提示依次完成各阶段任务。',
  },
]

const DEFAULT_CUSTOM_STAGES = [
  { id: 'st_1', kind: 'instructions', title: '实验指导语', body: '欢迎参加本实验，请尽量又快又准地按键作答。', button_text: '进入练习' },
  {
    id: 'st_2',
    kind: 'trial_block',
    title: '正式试次区组',
    practice: false,
    randomize: true,
    repetitions: 2,
    fixation_ms: 500,
    timeout_ms: 2000,
    iti_ms: 500,
    trials: [
      { id: 'cb_1', stimulus: '积极词', condition: '积极', correct_key: 'f' },
      { id: 'cb_2', stimulus: '消极词', condition: '消极', correct_key: 'j' },
    ],
  },
  { id: 'st_3', kind: 'ending', title: '实验结束', body: '感谢参与！', button_text: '完成' },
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
    correct_response: string | null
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
  const [paradigm, setParadigm] = useState<StroopDesignConfig['paradigm']>(initial?.paradigm || 'stroop')
  const [title, setTitle] = useState(initial?.title || 'Stroop 色词干扰实验')
  const [instructions, setInstructions] = useState(initial?.instructions || PARADIGM_META[0].instr)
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
  const [customStimuli, setCustomStimuli] = useState<CustomStimulusItem[]>(initial?.custom_stimuli || [])

  // Flanker / Go-NoGo / N-back / Recognition specific params
  const [leftKey, setLeftKey] = useState(initial?.left_key || 'f')
  const [rightKey, setRightKey] = useState(initial?.right_key || 'j')
  const [includeNeutral, setIncludeNeutral] = useState(Boolean(initial?.include_neutral))
  const [goStimulus, setGoStimulus] = useState(initial?.go_stimulus || '●')
  const [nogoStimulus, setNogoStimulus] = useState(initial?.nogo_stimulus || '▲')
  const [goKey, setGoKey] = useState(initial?.go_key || 'j')
  const [goRatio, setGoRatio] = useState(initial?.go_ratio ?? 0.75)
  const [nLevel, setNLevel] = useState(initial?.n_level ?? 2)
  const [targetRatio, setTargetRatio] = useState(initial?.target_ratio ?? 0.3)
  const [targetKey, setTargetKey] = useState(initial?.target_key || 'j')
  const [nontargetKey, setNontargetKey] = useState(initial?.nontarget_key ?? 'f')
  const [oldKey, setOldKey] = useState(initial?.old_key || 'f')
  const [newKey, setNewKey] = useState(initial?.new_key || 'j')
  const [studyDurationMs, setStudyDurationMs] = useState(initial?.study_duration_ms ?? 1200)
  const [customStages, setCustomStages] = useState<Record<string, unknown>[]>(
    initial?.stages?.length ? initial.stages : DEFAULT_CUSTOM_STAGES,
  )

  const [check, setCheck] = useState<CheckResult | null>(null)
  const [checkError, setCheckError] = useState('')
  const [busy, setBusy] = useState(false)

  const base = `/projects/${project.id}/studies/${study.id}`

  const switchParadigm = (nextP: StroopDesignConfig['paradigm']) => {
    setParadigm(nextP)
    const meta = PARADIGM_META.find((m) => m.id === nextP)
    if (meta && !initial?.id) {
      setTitle(meta.title)
      setInstructions(meta.instr)
    }
    setCustomStimuli([])
    if (nextP === 'flanker') {
      setPracticeTrials(12)
      setFormalTrials(96)
      setBlocks(2)
    } else if (nextP === 'go_nogo') {
      setPracticeTrials(12)
      setFormalTrials(80)
      setBlocks(2)
    } else if (nextP === 'n_back') {
      setPracticeTrials(12)
      setFormalTrials(60)
      setBlocks(2)
    } else if (nextP === 'stroop') {
      setPracticeTrials(16)
      setFormalTrials(160)
      setBlocks(4)
    }
  }

  const payload = {
    kind: 'experiment' as const,
    engine: 'jspsych_v8' as const,
    paradigm,
    title,
    instructions,
    canvas_theme: canvasTheme,
    fixation_ms: fixationMs,
    timeout_ms: timeoutMs,
    iti_min_ms: itiMinMs,
    iti_max_ms: itiMaxMs,
    practice_feedback: practiceFeedback,
    show_key_hints: showKeyHints,
    allow_custom_pid: allowCustomPid,
    ...(paradigm === 'stroop'
      ? {
          colors,
          congruent_ratio: congruentRatio,
          practice_trials: practiceTrials,
          formal_trials: formalTrials,
          blocks,
          no_immediate_repeat: noImmediateRepeat,
          custom_stimuli: customStimuli,
        }
      : paradigm === 'flanker'
        ? {
            left_key: leftKey,
            right_key: rightKey,
            include_neutral: includeNeutral,
            congruent_ratio: congruentRatio,
            practice_trials: practiceTrials,
            formal_trials: formalTrials,
            blocks,
          }
        : paradigm === 'go_nogo'
          ? {
              go_stimulus: goStimulus,
              nogo_stimulus: nogoStimulus,
              go_key: goKey,
              go_ratio: goRatio,
              practice_trials: practiceTrials,
              formal_trials: formalTrials,
              blocks,
            }
          : paradigm === 'n_back'
            ? {
                n_level: nLevel,
                target_ratio: targetRatio,
                target_key: targetKey,
                nontarget_key: nontargetKey || null,
                practice_trials: practiceTrials,
                formal_trials: formalTrials,
                blocks,
              }
            : paradigm === 'recognition'
              ? {
                  old_key: oldKey,
                  new_key: newKey,
                  study_duration_ms: studyDurationMs,
                  custom_stimuli: customStimuli,
                }
              : {
                  stages: customStages,
                }),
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

  const uploadStimuli = async (file?: File) => {
    if (!file) return
    setBusy(true)
    try {
      const fd = new FormData()
      fd.set('file', file)
      fd.set('paradigm', paradigm)
      const res = await api<{ stimuli: CustomStimulusItem[]; count: number; conditions: string[] }>(
        `${base}/experiments/parse-stimuli`,
        form(fd),
      )
      setCustomStimuli(res.stimuli)
      notify(`已导入 ${res.count} 条刺激材料（条件：${res.conditions.join('、')}）`)
    } catch (err) {
      notify(err instanceof Error ? err.message : '刺激表导入失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  const saveDesign = async (thenPilot = false) => {
    setBusy(true)
    try {
      const next = await api<Project>(
        `${base}/designs`,
        json({ revision: project.revision, protocol_id: protocolId || null, design: payload }),
      )
      update(next)
      const savedStudy = next.studies.find((s) => s.id === study.id)
      const designs = (savedStudy?.designs || []) as StroopDesignConfig[]
      const saved = designs[designs.length - 1]
      notify('实验版本已保存，可直接试跑、合成干跑或导出离线程序')
      if (thenPilot && saved && onSavedAndPilot) onSavedAndPilot(saved)
      else onClose()
    } catch (err) {
      notify(err instanceof Error ? err.message : '保存实验失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  const updateColor = (index: number, patch: Partial<StroopColor>) => {
    setColors((old) => old.map((c, i) => (i === index ? { ...c, ...patch } : c)))
  }

  return (
    <div className="exp-studio-backdrop" role="dialog" aria-modal="true" aria-label="行为实验工作室">
      <header className="exp-studio-bar">
        <div className="row">
          <button type="button" className="btn ghost" onClick={onClose}>
            <ArrowLeft size={16} />
            返回研究
          </button>
          <div>
            <strong>行为实验工作室 · jsPsych 8</strong>
            <small className="muted" style={{ display: 'block' }}>
              支持 5 大经典范式与自定义刺激词表导入，保存后自动衔接试跑、多指标汇总、SDT 与论文草稿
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
          <button type="button" className="btn" disabled={busy || !!checkError} onClick={() => void saveDesign(true)}>
            <Play size={15} />
            保存并试跑
          </button>
          <button type="button" className="btn primary" disabled={busy || !!checkError} onClick={() => void saveDesign(false)}>
            <Save size={15} />
            {busy ? '正在保存…' : '保存实验版本'}
          </button>
        </div>
      </header>

      <div className="exp-studio-body">
        <section className="stack">
          <div className="panel stack">
            <h3>选择实验范式</h3>
            <div className="row" style={{ flexWrap: 'wrap' }}>
              {PARADIGM_META.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`btn small ${paradigm === m.id ? 'primary' : ''}`}
                  onClick={() => switchParadigm(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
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
              <textarea rows={3} value={instructions} maxLength={5000} onChange={(e) => setInstructions(e.target.value)} />
            </label>
          </div>

          {paradigm === 'stroop' && (
            <div className="panel stack">
              <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                <h3>刺激颜色、按键映射与自定义情绪词表</h3>
                <div className="row">
                  <select value={canvasTheme} onChange={(e) => setCanvasTheme(e.target.value as 'dark' | 'light')}>
                    <option value="dark">深色中性画布（推荐）</option>
                    <option value="light">浅色白色画布</option>
                  </select>
                  <label className="btn ghost small">
                    <Upload size={14} />
                    导入 Excel/CSV 词表
                    <input
                      type="file"
                      accept=".csv,.tsv,.xlsx,.xls"
                      hidden
                      onChange={(e) => {
                        void uploadStimuli(e.target.files?.[0])
                        e.target.value = ''
                      }}
                    />
                  </label>
                  {colors.length < 6 && (
                    <button
                      type="button"
                      className="btn ghost small"
                      onClick={() =>
                        setColors((old) => [...old, { id: `color${old.length + 1}`, label: `色${old.length + 1}`, hex: '#c084fc', key: String(old.length + 1) }])
                      }
                    >
                      <Plus size={14} />
                      添加颜色
                    </button>
                  )}
                </div>
              </div>
              {customStimuli.length > 0 && (
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <span className="exp-badge-ok">已载入 {customStimuli.length} 条自定义刺激词（情绪/自定义 Stroop）</span>
                  <button type="button" className="btn ghost small" onClick={() => setCustomStimuli([])}>
                    恢复经典色词
                  </button>
                </div>
              )}
              {colors.map((c, idx) => {
                const info = check?.contrast.find((item) => item.id === c.id)
                return (
                  <div className="exp-color-row" key={`${c.id}-${idx}`}>
                    <input type="color" value={c.hex} onChange={(e) => updateColor(idx, { hex: e.target.value })} />
                    <input value={c.label} maxLength={12} onChange={(e) => updateColor(idx, { label: e.target.value })} />
                    <input value={c.key} maxLength={1} onChange={(e) => updateColor(idx, { key: e.target.value.toLowerCase() })} />
                    <span>
                      {info ? <span className={info.accessible ? 'exp-badge-ok' : 'exp-badge-warn'}>{info.contrast_ratio}:1</span> : '—'}
                    </span>
                    {colors.length > 2 && (
                      <button type="button" className="icon-btn" onClick={() => setColors((old) => old.filter((_, i) => i !== idx))}>
                        <Trash2 size={14} />
                      </button>
                    )}
                  </div>
                )
              })}
            </div>
          )}

          {paradigm === 'flanker' && (
            <div className="panel stack">
              <h3>Flanker 侧翼冲突参数</h3>
              <div className="exp-grid-3">
                <label className="field">向左按键<input maxLength={1} value={leftKey} onChange={(e) => setLeftKey(e.target.value.toLowerCase())} /></label>
                <label className="field">向右按键<input maxLength={1} value={rightKey} onChange={(e) => setRightKey(e.target.value.toLowerCase())} /></label>
                <label className="field">一致条件比例<input type="number" step={0.05} min={0.2} max={0.8} value={congruentRatio} onChange={(e) => setCongruentRatio(Number(e.target.value))} /></label>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 14 }}>
                <input type="checkbox" checked={includeNeutral} onChange={(e) => setIncludeNeutral(e.target.checked)} />
                包含中性条件（--&lt;-- / --&gt;--）
              </label>
            </div>
          )}

          {paradigm === 'go_nogo' && (
            <div className="panel stack">
              <h3>Go/No-Go 反应抑制参数</h3>
              <div className="exp-grid-2">
                <label className="field">Go 刺激（需按键）<input maxLength={20} value={goStimulus} onChange={(e) => setGoStimulus(e.target.value)} /></label>
                <label className="field">No-Go 刺激（抑制不按）<input maxLength={20} value={nogoStimulus} onChange={(e) => setNogoStimulus(e.target.value)} /></label>
              </div>
              <div className="exp-grid-2">
                <label className="field">Go 反应键<input maxLength={1} value={goKey} onChange={(e) => setGoKey(e.target.value.toLowerCase())} /></label>
                <label className="field">Go 试次比例（0.5–0.9）<input type="number" step={0.05} min={0.5} max={0.9} value={goRatio} onChange={(e) => setGoRatio(Number(e.target.value))} /></label>
              </div>
            </div>
          )}

          {paradigm === 'n_back' && (
            <div className="panel stack">
              <h3>N-back 工作记忆参数</h3>
              <div className="exp-grid-2">
                <label className="field">
                  负荷阶数 N
                  <select value={nLevel} onChange={(e) => setNLevel(Number(e.target.value))}>
                    <option value={1}>1-back</option>
                    <option value={2}>2-back</option>
                    <option value={3}>3-back</option>
                  </select>
                </label>
                <label className="field">目标比例（0.2–0.5）<input type="number" step={0.05} min={0.2} max={0.5} value={targetRatio} onChange={(e) => setTargetRatio(Number(e.target.value))} /></label>
              </div>
              <div className="exp-grid-2">
                <label className="field">目标按键<input maxLength={1} value={targetKey} onChange={(e) => setTargetKey(e.target.value.toLowerCase())} /></label>
                <label className="field">非目标按键（留空表示不按键抑制）<input maxLength={1} value={nontargetKey || ''} onChange={(e) => setNontargetKey(e.target.value.toLowerCase())} /></label>
              </div>
            </div>
          )}

          {paradigm === 'recognition' && (
            <div className="panel stack">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <h3>再认记忆实验参数与词表</h3>
                <label className="btn ghost small">
                  <Upload size={14} />
                  导入 Excel/CSV 新旧词表
                  <input
                    type="file"
                    accept=".csv,.tsv,.xlsx,.xls"
                    hidden
                    onChange={(e) => {
                      void uploadStimuli(e.target.files?.[0])
                      e.target.value = ''
                    }}
                  />
                </label>
              </div>
              {customStimuli.length > 0 && (
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <span className="exp-badge-ok">已载入 {customStimuli.length} 条自定义新旧词</span>
                  <button type="button" className="btn ghost small" onClick={() => setCustomStimuli([])}>恢复内置 24 词</button>
                </div>
              )}
              <div className="exp-grid-3">
                <label className="field">旧词按键<input maxLength={1} value={oldKey} onChange={(e) => setOldKey(e.target.value.toLowerCase())} /></label>
                <label className="field">新词按键<input maxLength={1} value={newKey} onChange={(e) => setNewKey(e.target.value.toLowerCase())} /></label>
                <label className="field">学习阶段每词时长（ms）<input type="number" step={100} min={400} max={5000} value={studyDurationMs} onChange={(e) => setStudyDurationMs(Number(e.target.value))} /></label>
              </div>
            </div>
          )}

          {paradigm === 'custom_blocks' && (
            <div className="panel stack">
              <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                <h3>轻量积木式阶段编排（{customStages.length} 个阶段）</h3>
                <div className="row">
                  <button
                    type="button"
                    className="btn ghost small"
                    onClick={() =>
                      setCustomStages((old) => [
                        ...old,
                        {
                          id: `st_${Date.now()}`,
                          kind: 'trial_block',
                          title: `区组 ${old.length + 1}`,
                          practice: false,
                          randomize: true,
                          repetitions: 1,
                          fixation_ms: 500,
                          timeout_ms: 2000,
                          iti_ms: 500,
                          trials: [
                            { id: `t_${Date.now()}_1`, stimulus: '刺激A', condition: '条件A', correct_key: 'f' },
                            { id: `t_${Date.now()}_2`, stimulus: '刺激B', condition: '条件B', correct_key: 'j' },
                          ],
                        },
                      ])
                    }
                  >
                    <Plus size={14} /> 添加试次区组
                  </button>
                  <button
                    type="button"
                    className="btn ghost small"
                    onClick={() =>
                      setCustomStages((old) => [
                        ...old,
                        { id: `st_${Date.now()}`, kind: 'rest', title: '区组休息', body: '请稍作休息，准备好后继续。', button_text: '继续' },
                      ])
                    }
                  >
                    <Plus size={14} /> 添加休息页
                  </button>
                </div>
              </div>
              {customStages.map((st, idx) => (
                <div key={String(st.id || idx)} className="design-version">
                  <div className="row" style={{ justifyContent: 'space-between' }}>
                    <strong>
                      {idx + 1}. [{String(st.kind)}] {String(st.title || '')}
                    </strong>
                    <div className="row">
                      {idx > 0 && (
                        <button
                          type="button"
                          className="btn ghost small"
                          onClick={() =>
                            setCustomStages((old) => {
                              const arr = old.slice()
                              ;[arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]]
                              return arr
                            })
                          }
                        >
                          上移
                        </button>
                      )}
                      {idx < customStages.length - 1 && (
                        <button
                          type="button"
                          className="btn ghost small"
                          onClick={() =>
                            setCustomStages((old) => {
                              const arr = old.slice()
                              ;[arr[idx + 1], arr[idx]] = [arr[idx], arr[idx + 1]]
                              return arr
                            })
                          }
                        >
                          下移
                        </button>
                      )}
                      {customStages.length > 1 && (
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => setCustomStages((old) => old.filter((_, i) => i !== idx))}
                        >
                          <Trash2 size={14} />
                        </button>
                      )}
                    </div>
                  </div>
                  {st.kind === 'trial_block' && (
                    <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
                      {(st.trials as unknown[])?.length || 0} 条刺激 × {Number(st.repetitions || 1)} 轮 ·{' '}
                      {st.practice ? '练习' : '正式'} · {st.randomize !== false ? '随机呈现' : '顺序呈现'}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}

          <div className="panel stack">
            <h3>试次结构与时间控制</h3>
            {paradigm !== 'recognition' && paradigm !== 'custom_blocks' && (
              <div className="exp-grid-3">
                <label className="field">练习试次数<input type="number" min={0} max={80} value={practiceTrials} onChange={(e) => setPracticeTrials(Number(e.target.value))} /></label>
                <label className="field">正式试次数<input type="number" min={8} max={600} value={formalTrials} onChange={(e) => setFormalTrials(Number(e.target.value))} /></label>
                <label className="field">正式区组数<input type="number" min={1} max={12} value={blocks} onChange={(e) => setBlocks(Number(e.target.value))} /></label>
              </div>
            )}
            <div className="exp-grid-3">
              <label className="field">注视点（ms）<input type="number" min={100} max={3000} step={50} value={fixationMs} onChange={(e) => setFixationMs(Number(e.target.value))} /></label>
              <label className="field">最长反应时（ms）<input type="number" min={300} max={10000} step={100} value={timeoutMs} onChange={(e) => setTimeoutMs(Number(e.target.value))} /></label>
              <label className="field">
                按键提示
                <select value={showKeyHints} onChange={(e) => setShowKeyHints(e.target.value as 'always' | 'practice_only' | 'none')}>
                  <option value="practice_only">仅练习显示</option>
                  <option value="always">全程显示</option>
                  <option value="none">不显示</option>
                </select>
              </label>
            </div>
            <div className="exp-grid-2">
              <label className="field">试次间隔下限（ms）<input type="number" min={0} max={5000} step={50} value={itiMinMs} onChange={(e) => setItiMinMs(Number(e.target.value))} /></label>
              <label className="field">试次间隔上限（ms）<input type="number" min={0} max={5000} step={50} value={itiMaxMs} onChange={(e) => setItiMaxMs(Number(e.target.value))} /></label>
            </div>
            <div className="exp-check-grid">
              <label><input type="checkbox" checked={practiceFeedback} onChange={(e) => setPracticeFeedback(e.target.checked)} />练习阶段显示正误反馈</label>
              {paradigm === 'stroop' && (
                <label><input type="checkbox" checked={noImmediateRepeat} onChange={(e) => setNoImmediateRepeat(e.target.checked)} />防相邻重复</label>
              )}
              <label><input type="checkbox" checked={allowCustomPid} onChange={(e) => setAllowCustomPid(e.target.checked)} />允许自定义匿名研究编号</label>
            </div>
          </div>
        </section>

        <aside className="stack">
          <div className="panel stack">
            <h3>设计检查与预期序列</h3>
            {checkError ? (
              <p className="design-draft-warning" role="alert">{checkError}</p>
            ) : check ? (
              <>
                <div className="exp-stat-strip">
                  <span>总试次<strong>{check.total_trials}</strong></span>
                  <span>练习/学习 vs 正式<strong>{check.practice_trials} / {check.formal_trials}</strong></span>
                  <span>预计时长<strong>约 {check.estimated_minutes} 分钟</strong></span>
                </div>
                {check.warnings.map((w, i) => (
                  <p key={i} className="muted" style={{ margin: 0, fontSize: 13 }}>· {w}</p>
                ))}
                <details open>
                  <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 14 }}>样例正式试次预览（前 8 条）</summary>
                  <div className="exp-table-wrap">
                    <table>
                      <thead><tr><th>编号</th><th>条件</th><th>刺激</th><th>正确键</th><th>间隔</th></tr></thead>
                      <tbody>
                        {check.sample_trials.slice(0, 8).map((t) => (
                          <tr key={t.trial_id}>
                            <td>{t.trial_id}</td>
                            <td>{t.condition}</td>
                            <td style={{ color: t.color_hex, fontWeight: 700, background: canvasTheme === 'dark' ? '#1f2428' : '#fff' }}>{t.word_label}</td>
                            <td>{t.correct_response ? t.correct_response.toUpperCase() : '不按'}</td>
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
            <h3><Check size={15} /> 自动附带的研究契约</h3>
            <p className="muted" style={{ margin: 0, fontSize: 13 }}>
              保存后自动支持：离线刷新断点续答、服务端随机序列真值核验、一键多指标汇总（含逐被试 SDT d&apos;/c）、统计页推荐分析套餐与论文活体方法段草稿。
            </p>
          </div>
        </aside>
      </div>
    </div>
  )
}
