import { initJsPsych } from 'jspsych'
import jsPsychHtmlKeyboardResponse from '@jspsych/plugin-html-keyboard-response'
import jsPsychHtmlButtonResponse from '@jspsych/plugin-html-button-response'
import {
  generateExperimentSchedule,
  type StroopDesignConfig,
  type StroopReceiptV2,
  type StroopTrialRecord,
} from './prng'

export interface RunStroopOptions {
  container: HTMLElement
  projectId: string
  studyId: string
  design: StroopDesignConfig
  quickPilot?: boolean
  presetParticipantId?: string
  skipIntro?: boolean
  enableCheckpoint?: boolean
  onFinish: (receipt: StroopReceiptV2) => void
  onExit?: () => void
}

interface Checkpoint {
  participant_id: string
  receipt_id: string
  seed: number
  record_revision: number
  trials: StroopTrialRecord[]
  blur_count: number
  visibility_hidden_count: number
  elapsed_ms: number
  started_at: string
  finished: boolean
}

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
}

function randomId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID().replaceAll('-', '')
  }
  const buf = new Uint8Array(16)
  crypto.getRandomValues(buf)
  return Array.from(buf, (b) => b.toString(16).padStart(2, '0')).join('')
}

function randomSeed(): number {
  const buf = new Uint32Array(1)
  crypto.getRandomValues(buf)
  return buf[0] || 2026
}

function readUrlPid(): string {
  try {
    const raw = new URLSearchParams(window.location.search).get('pid') || ''
    return /^[A-Za-z0-9_-]{2,40}$/.test(raw) ? raw : ''
  } catch {
    return ''
  }
}

function estimateFps(): Promise<number | null> {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame !== 'function') {
      resolve(null)
      return
    }
    const times: number[] = []
    const step = (now: number) => {
      times.push(now)
      if (times.length >= 16) {
        const dt = (times[times.length - 1] - times[0]) / (times.length - 1)
        const fps = dt > 0 ? Math.round(1000 / dt) : null
        resolve(fps && fps >= 15 && fps <= 300 ? fps : null)
      } else {
        requestAnimationFrame(step)
      }
    }
    requestAnimationFrame(step)
  })
}

function allowedKeysFor(design: StroopDesignConfig): string[] {
  switch (design.paradigm) {
    case 'stroop': {
      const keys = new Set((design.colors || []).map((c) => c.key))
      for (const st of design.custom_stimuli || []) {
        if (st.correct_key) keys.add(st.correct_key)
      }
      return [...keys]
    }
    case 'flanker':
      return [design.left_key || 'f', design.right_key || 'j']
    case 'go_nogo':
      return [design.go_key || 'j']
    case 'n_back':
      return design.nontarget_key ? [design.target_key || 'j', design.nontarget_key] : [design.target_key || 'j']
    case 'recognition':
      return [design.old_key || 'f', design.new_key || 'j']
    case 'custom_blocks': {
      const keys = new Set<string>()
      for (const st of (design.stages || []) as { kind: string; trials?: { correct_key?: string | null }[] }[]) {
        if (st.kind === 'trial_block') {
          for (const t of st.trials || []) {
            if (t.correct_key) keys.add(t.correct_key.toLowerCase())
          }
        }
      }
      return keys.size ? [...keys] : ['f', 'j']
    }
    default:
      return ['f', 'j']
  }
}

function keyLegendHtmlFor(design: StroopDesignConfig): string {
  if (design.paradigm === 'stroop') {
    return `<div class="psy-key-legend">${(design.colors || [])
      .map(
        (c) =>
          `<span class="psy-key-chip"><kbd>${escapeHtml(c.key.toUpperCase())}</kbd><span class="psy-key-dot" style="background:${escapeHtml(c.hex)}"></span>${escapeHtml(c.label)}</span>`,
      )
      .join('')}</div>`
  }
  if (design.paradigm === 'flanker') {
    return `<div class="psy-key-legend"><span class="psy-key-chip"><kbd>${escapeHtml((design.left_key || 'f').toUpperCase())}</kbd>向左（&lt;）</span><span class="psy-key-chip"><kbd>${escapeHtml((design.right_key || 'j').toUpperCase())}</kbd>向右（&gt;）</span></div>`
  }
  if (design.paradigm === 'go_nogo') {
    return `<div class="psy-key-legend"><span class="psy-key-chip"><kbd>${escapeHtml((design.go_key || 'j').toUpperCase())}</kbd>Go（${escapeHtml(design.go_stimulus || '●')}）</span><span class="psy-key-chip">不按键：No-Go（${escapeHtml(design.nogo_stimulus || '▲')}）</span></div>`
  }
  if (design.paradigm === 'n_back') {
    const nt = design.nontarget_key
      ? `<span class="psy-key-chip"><kbd>${escapeHtml(design.nontarget_key.toUpperCase())}</kbd>非目标</span>`
      : '<span class="psy-key-chip">非目标不按键</span>'
    return `<div class="psy-key-legend"><span class="psy-key-chip"><kbd>${escapeHtml((design.target_key || 'j').toUpperCase())}</kbd>与前第 ${design.n_level ?? 2} 个相同</span>${nt}</div>`
  }
  if (design.paradigm === 'recognition') {
    return `<div class="psy-key-legend"><span class="psy-key-chip"><kbd>${escapeHtml((design.old_key || 'f').toUpperCase())}</kbd>旧词（学过）</span><span class="psy-key-chip"><kbd>${escapeHtml((design.new_key || 'j').toUpperCase())}</kbd>新词（未学过）</span></div>`
  }
  const keys = allowedKeysFor(design)
  return `<div class="psy-key-legend">${keys.map((k) => `<span class="psy-key-chip"><kbd>${escapeHtml(k.toUpperCase())}</kbd></span>`).join('')}</div>`
}

export function mountStroopRunner(options: RunStroopOptions): () => void {
  const {
    container,
    projectId,
    studyId,
    design,
    quickPilot = false,
    presetParticipantId,
    skipIntro = false,
    enableCheckpoint = false,
    onFinish,
    onExit,
  } = options
  const themeClass = design.canvas_theme === 'light' ? 'psy-exp-light' : 'psy-exp-dark'
  const storageKey = `psy-v2-ckpt:${projectId}:${studyId}:${design.version}`
  let destroyed = false
  let blurCount = 0
  let visHiddenCount = 0
  let estimatedFps: number | null = null
  let activeJsPsych: ReturnType<typeof initJsPsych> | null = null
  let finalized = false

  const readCheckpoint = (): Checkpoint | null => {
    if (!enableCheckpoint || quickPilot) return null
    try {
      const raw = JSON.parse(localStorage.getItem(storageKey) || 'null')
      if (
        raw &&
        !raw.finished &&
        typeof raw.seed === 'number' &&
        typeof raw.receipt_id === 'string' &&
        Array.isArray(raw.trials) &&
        raw.trials.length > 0
      ) {
        return raw as Checkpoint
      }
    } catch {
      /* storage unavailable */
    }
    return null
  }
  const saveCheckpoint = (ckpt: Checkpoint) => {
    if (!enableCheckpoint || quickPilot) return
    try {
      localStorage.setItem(storageKey, JSON.stringify(ckpt))
    } catch {
      /* ignore */
    }
  }
  const clearCheckpoint = () => {
    if (!enableCheckpoint) return
    try {
      localStorage.removeItem(storageKey)
    } catch {
      /* ignore */
    }
  }

  const onBlur = () => {
    blurCount++
  }
  const onVisChange = () => {
    if (document.hidden) visHiddenCount++
  }
  void estimateFps().then((fps) => {
    estimatedFps = fps
  })

  const cleanup = () => {
    destroyed = true
    window.removeEventListener('blur', onBlur)
    document.removeEventListener('visibilitychange', onVisChange)
    try {
      activeJsPsych?.abortExperiment()
    } catch {
      /* ignore */
    }
    activeJsPsych = null
  }

  const keyLegendHtml = keyLegendHtmlFor(design)
  const existingCkpt = readCheckpoint()
  const presetPid = presetParticipantId || (design.allow_custom_pid ? readUrlPid() : '')

  container.innerHTML = `
    <div class="psy-exp-shell ${themeClass}">
      <div class="psy-exp-card" id="psy-exp-intro">
        <div class="psy-exp-badge">${quickPilot ? '快速试跑模式 · 仅少量试次' : '本地离线行为实验 · jsPsych 8'}</div>
        <h1>${escapeHtml(design.title)}</h1>
        <p class="psy-exp-instructions">${escapeHtml(design.instructions)}</p>
        <div class="psy-exp-box">
          <strong>按键说明</strong>
          ${keyLegendHtml}
          <p class="psy-exp-muted">最长反应时限 ${design.timeout_ms ?? 2000} ms</p>
        </div>
        ${
          existingCkpt
            ? `<div class="psy-exp-box" id="psy-resume-box">
                <strong>发现未完成的本机断点记录</strong>
                <p class="psy-exp-muted">编号 ${escapeHtml(existingCkpt.participant_id)} · 已完成 ${existingCkpt.trials.length} 个试次。可无缝续答，也可清除后重新开始。</p>
                <div class="psy-exp-actions">
                  <button type="button" id="psy-resume-btn" class="psy-btn-primary">从第 ${existingCkpt.trials.length + 1} 试次继续作答</button>
                  <button type="button" id="psy-forget-btn" class="psy-btn-ghost">清除草稿重新开始</button>
                </div>
              </div>`
            : ''
        }
        ${
          design.allow_custom_pid && !presetParticipantId
            ? `<label class="psy-exp-pid">
                <span>匿名研究编号（可选，留空自动生成）</span>
                <input id="psy-pid-input" type="text" maxlength="40" placeholder="例如 S001（请勿填写姓名、学号或手机号）" value="${escapeHtml(presetPid)}" />
              </label>`
            : ''
        }
        <label class="psy-exp-consent">
          <input id="psy-consent-check" type="checkbox" ${skipIntro ? 'checked' : ''} />
          <span>我已阅读上述研究说明，了解可随时中断并保存记录，同意参加本次任务。</span>
        </label>
        <p id="psy-intro-error" class="psy-exp-error" role="alert"></p>
        <div class="psy-exp-actions">
          <button type="button" id="psy-start-btn" class="psy-btn-primary">开始实验</button>
          ${onExit ? '<button type="button" id="psy-cancel-btn" class="psy-btn-ghost">返回工作台</button>' : ''}
        </div>
      </div>
      <div id="psy-stage-wrap" class="psy-stage-wrap" hidden>
        <header class="psy-stage-bar">
          <span id="psy-stage-progress">准备中</span>
          <div class="psy-stage-actions">
            <button type="button" id="psy-abort-btn" class="psy-btn-ghost">保存中断记录</button>
          </div>
        </header>
        <div id="psy-jspsych-target" class="psy-jspsych-target"></div>
      </div>
    </div>
  `

  const cancelBtn = container.querySelector('#psy-cancel-btn') as HTMLButtonElement | null
  if (cancelBtn && onExit) {
    cancelBtn.onclick = () => {
      cleanup()
      onExit()
    }
  }

  const startSession = (resumeCkpt: Checkpoint | null) => {
    const errEl = container.querySelector('#psy-intro-error') as HTMLElement
    const consentEl = container.querySelector('#psy-consent-check') as HTMLInputElement
    const pidInput = container.querySelector('#psy-pid-input') as HTMLInputElement | null
    errEl.textContent = ''
    if (!resumeCkpt && !skipIntro && !consentEl.checked) {
      errEl.textContent = '请先勾选确认知情同意后再开始实验。'
      return
    }
    let participantId = resumeCkpt?.participant_id || presetParticipantId || 'P_' + randomId().slice(0, 12)
    if (!resumeCkpt && pidInput && pidInput.value.trim()) {
      const candidate = pidInput.value.trim()
      if (!/^[A-Za-z0-9_-]{2,40}$/.test(candidate)) {
        errEl.textContent = '匿名编号仅支持 2–40 位英文字母、数字、下划线或短横线，请勿填写姓名。'
        return
      }
      participantId = candidate
    }

    const receiptId = resumeCkpt?.receipt_id || 'R_' + randomId().slice(0, 16)
    const seed = resumeCkpt?.seed || randomSeed()
    const recordRevision = (resumeCkpt?.record_revision || 0) + 1
    const schedule = generateExperimentSchedule(design, seed, quickPilot)
    const records: StroopTrialRecord[] = resumeCkpt ? resumeCkpt.trials.slice() : []
    const baseElapsed = resumeCkpt?.elapsed_ms || 0
    blurCount = resumeCkpt?.blur_count || 0
    visHiddenCount = resumeCkpt?.visibility_hidden_count || 0
    const startedAt = resumeCkpt?.started_at || new Date().toISOString()
    const startWall = performance.now()

    const introEl = container.querySelector('#psy-exp-intro') as HTMLElement
    const stageWrap = container.querySelector('#psy-stage-wrap') as HTMLElement
    const progressEl = container.querySelector('#psy-stage-progress') as HTMLElement
    const targetEl = container.querySelector('#psy-jspsych-target') as HTMLElement
    const abortBtn = container.querySelector('#psy-abort-btn') as HTMLButtonElement

    introEl.hidden = true
    stageWrap.hidden = false
    window.addEventListener('blur', onBlur)
    document.addEventListener('visibilitychange', onVisChange)

    const persistState = (finished: boolean) => {
      saveCheckpoint({
        participant_id: participantId,
        receipt_id: receiptId,
        seed,
        record_revision: recordRevision,
        trials: records,
        blur_count: blurCount,
        visibility_hidden_count: visHiddenCount,
        elapsed_ms: baseElapsed + Math.max(0, Math.round(performance.now() - startWall)),
        started_at: startedAt,
        finished,
      })
    }

    const finalize = (status: 'completed' | 'interrupted') => {
      if (finalized || destroyed) return
      finalized = true
      window.removeEventListener('blur', onBlur)
      document.removeEventListener('visibilitychange', onVisChange)
      if (status === 'completed') clearCheckpoint()
      else persistState(false)
      const receipt: StroopReceiptV2 = {
        schema: 'psy-local-v2',
        engine: 'jspsych_v8',
        paradigm: design.paradigm,
        project_id: projectId,
        study_id: studyId,
        design_id: design.id,
        design_version: design.version,
        participant_id: participantId,
        receipt_id: receiptId,
        record_revision: recordRevision,
        status,
        seed,
        duration_ms: baseElapsed + Math.max(0, Math.round(performance.now() - startWall)),
        ...(quickPilot ? { quick_pilot: true } : {}),
        runtime_meta: {
          jspsych_version: '8.5.0',
          blur_count: blurCount,
          visibility_hidden_count: visHiddenCount,
          estimated_fps: estimatedFps,
        },
        started_at: startedAt,
        exported_at: new Date().toISOString(),
        trials: records,
      }
      onFinish(receipt)
    }

    const remaining = schedule.slice(records.length)
    if (remaining.length === 0) {
      finalize('completed')
      return
    }

    const jsPsych = initJsPsych({
      display_element: targetEl,
      on_finish: () => {
        if (!finalized) {
          finalize(records.length === schedule.length ? 'completed' : 'interrupted')
        }
      },
    })
    activeJsPsych = jsPsych

    abortBtn.onclick = () => {
      if (records.length === 0) {
        if (onExit) {
          cleanup()
          onExit()
        }
        return
      }
      try {
        jsPsych.abortExperiment()
      } catch {
        /* ignore */
      }
      finalize('interrupted')
    }

    const allowedKeys = allowedKeysFor(design)
    const timeline: Record<string, unknown>[] = []
    let lastBlock: number | null = records.length ? records[records.length - 1].block : null
    let lastPhase: string | null = null

    for (const trial of remaining) {
      if (lastPhase === 'study' && trial.phase === 'test') {
        timeline.push({
          type: jsPsychHtmlButtonResponse,
          stimulus: `<div class="psy-break-card"><h2>学习阶段结束</h2><p>接下来进入再认测验阶段，请判断每个词是刚才学过的旧词，还是未出现过的新词。</p>${keyLegendHtml}</div>`,
          choices: ['开始再认测验'],
        })
      } else if (lastBlock !== null && trial.block !== lastBlock) {
        if (lastBlock === 0 && !trial.practice) {
          timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: `<div class="psy-break-card"><h2>练习阶段结束</h2><p>接下来进入正式实验，请尽量又快又准地作答。</p>${design.show_key_hints !== 'none' ? keyLegendHtml : ''}</div>`,
            choices: ['开始正式实验'],
          })
        } else if (lastBlock > 0 && trial.block > lastBlock) {
          timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: `<div class="psy-break-card"><h2>第 ${lastBlock} 区组完成</h2><p>可以短暂休息几秒，准备好后点击下方按钮继续。</p>${design.show_key_hints === 'always' ? keyLegendHtml : ''}</div>`,
            choices: ['继续下一区组'],
          })
        }
      }
      lastBlock = trial.block
      lastPhase = trial.phase || null

      const fixMs = trial.fixation_ms ?? design.fixation_ms ?? 500
      timeline.push({
        type: jsPsychHtmlKeyboardResponse,
        stimulus: '<div class="psy-fixation">+</div>',
        choices: 'NO_KEYS',
        trial_duration: fixMs,
        on_start: () => {
          progressEl.textContent =
            trial.phase === 'study'
              ? `学习阶段 · ${trial.trial_index + 1} / ${schedule.length}`
              : trial.practice
                ? `练习阶段 · ${trial.trial_index + 1} / ${schedule.length}`
                : `正式区组 ${trial.block} · 进度 ${trial.trial_index + 1} / ${schedule.length}`
        },
      })

      const textToShow = trial.display_text || trial.word_label
      if (trial.phase === 'study') {
        const studyMs = design.study_duration_ms ?? 1200
        timeline.push({
          type: jsPsychHtmlKeyboardResponse,
          stimulus: `<div class="psy-stroop-stage"><div class="psy-stroop-word" style="color:${escapeHtml(trial.color_hex)}">${escapeHtml(textToShow)}</div><p class="psy-exp-muted">请记住这个词语</p></div>`,
          choices: 'NO_KEYS',
          trial_duration: studyMs,
          on_finish: () => {
            records.push({
              trial_id: trial.trial_id,
              trial_index: trial.trial_index,
              block: trial.block,
              practice: trial.practice,
              stimulus_id: trial.stimulus_id,
              response: null,
              rt_ms: studyMs,
            })
            persistState(false)
          },
        })
      } else {
        const timeoutMs = trial.timeout_ms ?? design.timeout_ms ?? 2000
        const showHints =
          design.show_key_hints === 'always' ||
          (design.show_key_hints === 'practice_only' && trial.practice)
        timeline.push({
          type: jsPsychHtmlKeyboardResponse,
          stimulus: `<div class="psy-stroop-stage"><div class="psy-stroop-word" style="color:${escapeHtml(trial.color_hex)}">${escapeHtml(textToShow)}</div>${showHints ? keyLegendHtml : ''}</div>`,
          choices: allowedKeys,
          trial_duration: timeoutMs,
          on_finish: (data: { response?: string | null; rt?: number | null }) => {
            const resp = typeof data.response === 'string' ? data.response.toLowerCase() : null
            const rtMs =
              resp === null
                ? timeoutMs
                : Math.min(timeoutMs, Math.max(0, Math.round((data.rt ?? 0) * 1000) / 1000))
            records.push({
              trial_id: trial.trial_id,
              trial_index: trial.trial_index,
              block: trial.block,
              practice: trial.practice,
              stimulus_id: trial.stimulus_id,
              response: resp,
              rt_ms: rtMs,
            })
            persistState(false)
          },
        })

        if (trial.practice && design.practice_feedback) {
          timeline.push({
            type: jsPsychHtmlKeyboardResponse,
            stimulus: () => {
              const last = records[records.length - 1]
              if (trial.correct_response === null) {
                return !last || last.response === null
                  ? '<div class="psy-feedback psy-fb-ok">正确抑制</div>'
                  : '<div class="psy-feedback psy-fb-err">虚报（此试次不应按键）</div>'
              }
              if (!last || last.response === null) {
                return '<div class="psy-feedback psy-fb-timeout">超时，请更快按键</div>'
              }
              return last.response === trial.correct_response
                ? '<div class="psy-feedback psy-fb-ok">正确</div>'
                : `<div class="psy-feedback psy-fb-err">错误（应按 ${escapeHtml(trial.correct_response.toUpperCase())}）</div>`
            },
            choices: 'NO_KEYS',
            trial_duration: 380,
          })
        }
      }

      if (trial.iti_ms > 0) {
        timeline.push({
          type: jsPsychHtmlKeyboardResponse,
          stimulus: '<div class="psy-blank"></div>',
          choices: 'NO_KEYS',
          trial_duration: trial.iti_ms,
        })
      }
    }

    void jsPsych.run(timeline as Parameters<typeof jsPsych.run>[0])
  }

  const startBtn = container.querySelector('#psy-start-btn') as HTMLButtonElement
  startBtn.onclick = () => {
    clearCheckpoint()
    startSession(null)
  }

  const resumeBtn = container.querySelector('#psy-resume-btn') as HTMLButtonElement | null
  if (resumeBtn && existingCkpt) {
    resumeBtn.onclick = () => startSession(existingCkpt)
  }
  const forgetBtn = container.querySelector('#psy-forget-btn') as HTMLButtonElement | null
  if (forgetBtn) {
    forgetBtn.onclick = () => {
      clearCheckpoint()
      const box = container.querySelector('#psy-resume-box') as HTMLElement | null
      if (box) box.remove()
    }
  }

  if (skipIntro) {
    startSession(null)
  }

  return cleanup
}

export const mountExperimentRunner = mountStroopRunner
