import { initJsPsych } from 'jspsych'
import jsPsychHtmlKeyboardResponse from '@jspsych/plugin-html-keyboard-response'
import jsPsychHtmlButtonResponse from '@jspsych/plugin-html-button-response'
import {
  generateStroopSchedule,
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
  onFinish: (receipt: StroopReceiptV2) => void
  onExit?: () => void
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

export function mountStroopRunner(options: RunStroopOptions): () => void {
  const { container, projectId, studyId, design, quickPilot = false, onFinish, onExit } = options
  const themeClass = design.canvas_theme === 'light' ? 'psy-exp-light' : 'psy-exp-dark'
  let destroyed = false
  let blurCount = 0
  let visHiddenCount = 0
  let estimatedFps: number | null = null
  let activeJsPsych: ReturnType<typeof initJsPsych> | null = null
  let finalized = false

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

  const keyLegendHtml = `<div class="psy-key-legend">${design.colors
    .map(
      (c) =>
        `<span class="psy-key-chip"><kbd>${escapeHtml(c.key.toUpperCase())}</kbd><span class="psy-key-dot" style="background:${escapeHtml(c.hex)}"></span>${escapeHtml(c.label)}</span>`,
    )
    .join('')}</div>`

  const presetPid = design.allow_custom_pid ? readUrlPid() : ''
  const practiceCount = quickPilot ? Math.min(4, design.practice_trials) : design.practice_trials
  const formalCount = quickPilot ? Math.min(8, design.formal_trials) : design.formal_trials

  container.innerHTML = `
    <div class="psy-exp-shell ${themeClass}">
      <div class="psy-exp-card" id="psy-exp-intro">
        <div class="psy-exp-badge">${quickPilot ? '快速试跑模式 · 仅少量试次' : '本地离线行为实验 · jsPsych 8'}</div>
        <h1>${escapeHtml(design.title)}</h1>
        <p class="psy-exp-instructions">${escapeHtml(design.instructions)}</p>
        <div class="psy-exp-box">
          <strong>按键说明（请按汉字的墨水颜色按键，忽略字义）</strong>
          ${keyLegendHtml}
          <p class="psy-exp-muted">练习 ${practiceCount} 试次 · 正式 ${formalCount} 试次 · 最长反应时限 ${design.timeout_ms} ms</p>
        </div>
        ${
          design.allow_custom_pid
            ? `<label class="psy-exp-pid">
                <span>匿名研究编号（可选，留空自动生成）</span>
                <input id="psy-pid-input" type="text" maxlength="40" placeholder="例如 S001（请勿填写姓名、学号或手机号）" value="${escapeHtml(presetPid)}" />
              </label>`
            : ''
        }
        <label class="psy-exp-consent">
          <input id="psy-consent-check" type="checkbox" />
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

  const startBtn = container.querySelector('#psy-start-btn') as HTMLButtonElement
  const errEl = container.querySelector('#psy-intro-error') as HTMLElement
  const consentEl = container.querySelector('#psy-consent-check') as HTMLInputElement
  const pidInput = container.querySelector('#psy-pid-input') as HTMLInputElement | null

  startBtn.onclick = () => {
    errEl.textContent = ''
    if (!consentEl.checked) {
      errEl.textContent = '请先勾选确认知情同意后再开始实验。'
      return
    }
    let participantId = 'P_' + randomId().slice(0, 12)
    if (pidInput && pidInput.value.trim()) {
      const candidate = pidInput.value.trim()
      if (!/^[A-Za-z0-9_-]{2,40}$/.test(candidate)) {
        errEl.textContent = '匿名编号仅支持 2–40 位英文字母、数字、下划线或短横线，请勿填写姓名。'
        return
      }
      participantId = candidate
    }

    const receiptId = 'R_' + randomId().slice(0, 16)
    const seed = randomSeed()
    const schedule = generateStroopSchedule(design, seed, quickPilot)
    const startedAt = new Date().toISOString()
    const startWall = performance.now()
    const records: StroopTrialRecord[] = []

    const introEl = container.querySelector('#psy-exp-intro') as HTMLElement
    const stageWrap = container.querySelector('#psy-stage-wrap') as HTMLElement
    const progressEl = container.querySelector('#psy-stage-progress') as HTMLElement
    const targetEl = container.querySelector('#psy-jspsych-target') as HTMLElement
    const abortBtn = container.querySelector('#psy-abort-btn') as HTMLButtonElement

    introEl.hidden = true
    stageWrap.hidden = false
    window.addEventListener('blur', onBlur)
    document.addEventListener('visibilitychange', onVisChange)

    const finalize = (status: 'completed' | 'interrupted') => {
      if (finalized || destroyed) return
      finalized = true
      window.removeEventListener('blur', onBlur)
      document.removeEventListener('visibilitychange', onVisChange)
      const receipt: StroopReceiptV2 = {
        schema: 'psy-local-v2',
        engine: 'jspsych_v8',
        paradigm: 'stroop',
        project_id: projectId,
        study_id: studyId,
        design_id: design.id,
        design_version: design.version,
        participant_id: participantId,
        receipt_id: receiptId,
        record_revision: 1,
        status,
        seed,
        duration_ms: Math.max(0, Math.round(performance.now() - startWall)),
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

    const allowedKeys = design.colors.map((c) => c.key)
    const timeline: Record<string, unknown>[] = []
    let lastBlock: number | null = null

    for (const trial of schedule) {
      if (lastBlock !== null && trial.block !== lastBlock) {
        if (lastBlock === 0 && !trial.practice) {
          timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: `<div class="psy-break-card"><h2>练习阶段结束</h2><p>接下来进入正式实验（共 ${quickPilot ? 1 : design.blocks} 个区组），请尽量又快又准地按颜色对应键作答。</p>${design.show_key_hints !== 'none' ? keyLegendHtml : ''}</div>`,
            choices: ['开始正式实验'],
          })
        } else if (lastBlock > 0 && trial.block > lastBlock) {
          timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: `<div class="psy-break-card"><h2>第 ${lastBlock} / ${design.blocks} 区组完成</h2><p>可以短暂休息几秒，准备好后点击下方按钮继续。</p>${design.show_key_hints === 'always' ? keyLegendHtml : ''}</div>`,
            choices: ['继续下一区组'],
          })
        }
      }
      lastBlock = trial.block

      timeline.push({
        type: jsPsychHtmlKeyboardResponse,
        stimulus: '<div class="psy-fixation">+</div>',
        choices: 'NO_KEYS',
        trial_duration: design.fixation_ms,
        on_start: () => {
          progressEl.textContent = trial.practice
            ? `练习阶段 · ${trial.trial_index + 1} / ${practiceCount}`
            : `正式区组 ${trial.block}/${quickPilot ? 1 : design.blocks} · 进度 ${trial.trial_index + 1} / ${schedule.length}`
        },
      })

      const showHints =
        design.show_key_hints === 'always' ||
        (design.show_key_hints === 'practice_only' && trial.practice)

      timeline.push({
        type: jsPsychHtmlKeyboardResponse,
        stimulus: `<div class="psy-stroop-stage"><div class="psy-stroop-word" style="color:${escapeHtml(trial.color_hex)}">${escapeHtml(trial.word_label)}</div>${showHints ? keyLegendHtml : ''}</div>`,
        choices: allowedKeys,
        trial_duration: design.timeout_ms,
        on_finish: (data: { response?: string | null; rt?: number | null }) => {
          const resp = typeof data.response === 'string' ? data.response.toLowerCase() : null
          const rtMs =
            resp === null
              ? design.timeout_ms
              : Math.min(design.timeout_ms, Math.max(0, Math.round((data.rt ?? 0) * 1000) / 1000))
          records.push({
            trial_id: trial.trial_id,
            trial_index: trial.trial_index,
            block: trial.block,
            practice: trial.practice,
            stimulus_id: trial.stimulus_id,
            response: resp,
            rt_ms: rtMs,
          })
        },
      })

      if (trial.practice && design.practice_feedback) {
        timeline.push({
          type: jsPsychHtmlKeyboardResponse,
          stimulus: () => {
            const last = records[records.length - 1]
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

  return cleanup
}
