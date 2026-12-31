import { initJsPsych } from 'jspsych'
import jsPsychHtmlKeyboardResponse from '@jspsych/plugin-html-keyboard-response'
import jsPsychHtmlButtonResponse from '@jspsych/plugin-html-button-response'
import {
  generateExperimentSchedule,
  type StageEvent,
  type StroopDesignConfig,
  type StroopReceiptV2,
  type StroopTrialRecord,
} from './prng'

export interface RunStroopOptions {
  container: HTMLElement
  projectId: string
  studyId: string
  design: StroopDesignConfig
  pilot?: boolean
  quickPilot?: boolean
  presetParticipantId?: string
  skipIntro?: boolean
  enableCheckpoint?: boolean
  onFinish: (receipt: StroopReceiptV2) => void
  onExit?: () => void
}

interface Checkpoint {
  stage_events?: StageEvent[]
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

type CustomStage = {
  id: string
  kind: string
  title: string
  body?: string
  button_text?: string
  items?: { id: string; text: string; min: number; max: number }[]
}

function stagePage(
  stage: CustomStage,
  afterTrials: number,
  target: HTMLElement,
  progress: HTMLElement,
  done: (event: StageEvent) => void,
) {
  const items = stage.items || []
  const inputs = items.map((item) => {
    const options = Array.from({ length: item.max - item.min + 1 }, (_, i) =>
      '<option>' + (item.min + i) + '</option>',
    ).join('')
    return '<label>' + escapeHtml(item.text) +
      '<select required><option value="">请选择</option>' + options + '</select></label>'
  }).join('')
  const answers: Record<string, number> = Object.create(null)
  return {
    type: jsPsychHtmlButtonResponse,
    stimulus: '<section class="psy-break-card psy-custom-page"><h2>' + escapeHtml(stage.title) +
      '</h2><p>' + escapeHtml(stage.body || '') + '</p>' + inputs + '</section>',
    choices: [escapeHtml(stage.button_text || '继续')],
    on_load: () => {
      progress.textContent = stage.title
      const button = target.querySelector<HTMLButtonElement>('.jspsych-btn')!
      const selects = Array.from(target.querySelectorAll<HTMLSelectElement>('.psy-custom-page select'))
      button.disabled = items.length > 0
      selects.forEach((field, i) => {
        field.onchange = () => {
          if (field.value === '') delete answers[items[i].id]
          else answers[items[i].id] = Number(field.value)
          button.disabled = Object.keys(answers).length !== items.length
        }
      })
    },
    on_finish: (data: { response?: number }) => {
      if (data.response === 0) done({ stage_id: stage.id, kind: stage.kind, after_trials: afterTrials, answers })
    },
  }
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
      return [...keys]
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
  if (keys.length === 0) return '<div class="psy-key-legend"><span class="psy-key-chip">不按键</span></div>'
  return `<div class="psy-key-legend">${keys.map((k) => `<span class="psy-key-chip"><kbd>${escapeHtml(k.toUpperCase())}</kbd></span>`).join('')}</div>`
}

export function mountStroopRunner(options: RunStroopOptions): () => void {
  const {
    container,
    projectId,
    studyId,
    design,
    pilot = false,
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
  let pausedAnonymousId: string | undefined

  // Explicit codes can resume across tabs. Unlabelled sessions stay in this tab only.
  const checkpointStore = (pid: string) => (pid ? localStorage : sessionStorage)
  const checkpointKey = (pid: string) => (pid ? storageKey + ':' + pid : storageKey)
  const readCheckpoint = (pid: string): Checkpoint | null => {
    if (!enableCheckpoint || quickPilot || (pid && !/^[A-Za-z0-9_-]{2,40}$/.test(pid))) return null
    try {
      const reloaded = (performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming)?.type === 'reload'
      if (!pid && !reloaded && !pausedAnonymousId) {
        return null
      }
      // Read a pre-upgrade checkpoint only after the participant enters its exact code.
      const saved = checkpointStore(pid).getItem(checkpointKey(pid)) ?? (pid ? localStorage.getItem(storageKey) : null)
      const raw = JSON.parse(saved || 'null')
      if (
        raw &&
        (pid || reloaded || raw.receipt_id === pausedAnonymousId) &&
        typeof raw.participant_id === 'string' &&
        (pid ? raw.participant_id === pid : /^P_[a-f0-9]{12}$/.test(raw.participant_id)) &&
        !raw.finished &&
        typeof raw.seed === 'number' &&
        typeof raw.receipt_id === 'string' &&
        Array.isArray(raw.trials) &&
        (design.paradigm !== 'custom_blocks' || Array.isArray(raw.stage_events)) &&
        (raw.trials.length > 0 || raw.stage_events?.length > 0)
      ) {
        return raw as Checkpoint
      }
    } catch {
      /* storage unavailable */
    }
    return null
  }
  const clearLegacy = (pid: string) => {
    if (pid && JSON.parse(localStorage.getItem(storageKey) || 'null')?.participant_id === pid) {
      localStorage.removeItem(storageKey)
    }
  }
  const saveCheckpoint = (pid: string, ckpt: Checkpoint) => {
    if (!enableCheckpoint || quickPilot) return
    try {
      checkpointStore(pid).setItem(checkpointKey(pid), JSON.stringify(ckpt))
      clearLegacy(pid)
    } catch {
      /* storage unavailable */
    }
  }
  const clearCheckpoint = (pid: string) => {
    if (!enableCheckpoint || quickPilot) return
    try {
      checkpointStore(pid).removeItem(checkpointKey(pid))
      clearLegacy(pid)
    } catch {
      /* storage unavailable */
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
  const presetPid = presetParticipantId || (design.allow_custom_pid ? readUrlPid() : '')

  container.innerHTML = `
    <div class="psy-exp-shell ${themeClass}">
      <div class="psy-exp-card" id="psy-exp-intro">
        <div class="psy-exp-badge">${quickPilot ? '快速试跑模式 · 仅少量试次' : pilot ? '完整试跑 · 不计入正式样本' : '本地离线行为实验 · jsPsych 8'}</div>
        <h1>${escapeHtml(design.title)}</h1>
        <p class="psy-exp-instructions">${escapeHtml(design.instructions)}</p>
        <div class="psy-exp-box">
          <strong>按键说明</strong>
          ${design.paradigm === 'n_back' ? '<p>每个区组重新开始记忆，前 ' + (design.n_level ?? 2) + ' 个字符按非目标处理。</p>' : ''}
          ${keyLegendHtml}
          <p class="psy-exp-muted">最长反应时限 ${design.timeout_ms ?? 2000} ms</p>
        </div>
        ${
          design.allow_custom_pid && !presetParticipantId
            ? `<label class="psy-exp-pid">
                <span>匿名研究编号（可选，留空自动生成）</span>
                <input id="psy-pid-input" type="text" maxlength="40" placeholder="例如 S001" value="${escapeHtml(presetPid)}" />
                <small>请勿填写姓名、学号或手机号。</small>
              </label>`
            : ''
        }
        <div id="psy-resume-slot"></div>
        <label class="psy-exp-consent">
          <input id="psy-consent-check" type="checkbox" ${skipIntro ? 'checked' : ''} />
          <span>我已阅读上述研究说明，了解可随时退出，完成至少一个试次后可保存中断记录，同意参加本次任务。</span>
        </label>
        <p id="psy-stop-notice" role="status" tabindex="-1" hidden></p>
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

  const pidInput = container.querySelector<HTMLInputElement>('#psy-pid-input')
  const consentEl = container.querySelector<HTMLInputElement>('#psy-consent-check')!
  const errEl = container.querySelector<HTMLElement>('#psy-intro-error')!
  const stopNotice = container.querySelector<HTMLElement>('#psy-stop-notice')!
  const currentPid = () => pidInput?.value.trim() ?? presetPid

  const startSession = (resumeCkpt: Checkpoint | null) => {
    let finalized = false
    errEl.textContent = ''
    const pid = currentPid()
    if (!skipIntro && !consentEl.checked) {
      errEl.textContent = '请先勾选确认知情同意后再开始实验。'
      return
    }
    if (pid && !/^[A-Za-z0-9_-]{2,40}$/.test(pid)) {
      errEl.textContent = '匿名编号仅支持 2–40 位英文字母、数字、下划线或短横线，请勿填写姓名。'
      return
    }
    if (resumeCkpt && pid && resumeCkpt.participant_id !== pid) return
    const participantId = resumeCkpt?.participant_id || pid || 'P_' + randomId().slice(0, 12)
    if (!resumeCkpt) clearCheckpoint(pid)

    const receiptId = resumeCkpt?.receipt_id || 'R_' + randomId().slice(0, 16)
    const seed = resumeCkpt?.seed ?? randomSeed()
    const recordRevision = (resumeCkpt?.record_revision || 0) + 1
    const schedule = generateExperimentSchedule(design, seed, quickPilot)
    const records: StroopTrialRecord[] = resumeCkpt ? resumeCkpt.trials.slice() : []
    const custom = design.paradigm === 'custom_blocks'
    const events = resumeCkpt?.stage_events?.slice() || []
    const pages = new Map<number, CustomStage[]>()
    let pageCount = 0
    if (custom) {
      let position = 0
      for (const stage of (design.stages || []) as CustomStage[]) {
        if (stage.kind === 'trial_block') {
          while (position < schedule.length && schedule[position].stage_id === stage.id) position++
        } else if (pageCount++ >= events.length) {
          const group = pages.get(position) || []
          group.push(stage)
          pages.set(position, group)
        }
      }
    }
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
    stopNotice.hidden = true
    stageWrap.hidden = false
    window.addEventListener('blur', onBlur)
    document.addEventListener('visibilitychange', onVisChange)

    const persistState = (finished: boolean) => {
      saveCheckpoint(pid, {
        participant_id: participantId,
        receipt_id: receiptId,
        seed,
        record_revision: recordRevision,
        trials: records,
        ...(custom ? { stage_events: events } : {}),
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
      if (status === 'completed') clearCheckpoint(pid)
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
        ...(pilot || quickPilot ? { pilot: true, quick_pilot: quickPilot } : {}),
        runtime_meta: {
          jspsych_version: '8.5.0',
          blur_count: blurCount,
          visibility_hidden_count: visHiddenCount,
          estimated_fps: estimatedFps,
        },
        started_at: startedAt,
        exported_at: new Date().toISOString(),
        trials: records,
        ...(custom ? { stage_events: events } : {}),
      }
      onFinish(receipt)
    }

    const remaining = schedule.slice(records.length)
    if (remaining.length === 0 && events.length === pageCount) {
      finalize('completed')
      return
    }

    const jsPsych = initJsPsych({
      display_element: targetEl,
      on_finish: () => {
        if (!finalized) {
          finalize(records.length === schedule.length && events.length === pageCount ? 'completed' : 'interrupted')
        }
      },
    })
    activeJsPsych = jsPsych

    abortBtn.onclick = () => {
      if (records.length === 0) {
        if (onExit) {
          cleanup()
          onExit()
          return
        }
        // Stop this run without creating a zero-trial receipt. Keep the bundle's
        // completed questionnaire in its parent and any saved pre-trial pages.
        finalized = true
        window.removeEventListener('blur', onBlur)
        document.removeEventListener('visibilitychange', onVisChange)
        jsPsych.abortExperiment()
        activeJsPsych = null
        targetEl.replaceWith(targetEl.cloneNode(false))
        stageWrap.hidden = true
        introEl.hidden = false
        consentEl.checked = false
        pausedAnonymousId = !pid && events.length ? receiptId : undefined
        showResume()
        stopNotice.textContent = '实验已停止。尚未完成首个试次，未生成结果文件。' +
          (readCheckpoint(pid) ? '已保留本机进度，重新确认同意后可续答。' : '重新开始前请再次确认同意。')
        stopNotice.hidden = false
        stopNotice.focus()
        return
      }
      finalize('interrupted')
      try {
        jsPsych.abortExperiment()
      } catch {
        /* ignore */
      }
    }

    const allowedKeys = allowedKeysFor(design)
    const singleKey = design.paradigm === 'go_nogo' || (design.paradigm === 'n_back' && !design.nontarget_key)
    const timeline: Record<string, unknown>[] = []
    let lastBlock: number | null = records.length ? records[records.length - 1].block : null
    let lastPhase = schedule[records.length - 1]?.phase ?? null

    const appendPages = (position: number) => {
      for (const stage of pages.get(position) || []) {
        timeline.push(stagePage(stage, position, targetEl, progressEl, (event) => {
          if (finalized || destroyed) return
          events.push(event)
          persistState(false)
        }))
      }
    }
    for (const trial of remaining) {
      appendPages(trial.trial_index)
      if (lastPhase === 'study' && trial.phase === 'test') {
        timeline.push({
          type: jsPsychHtmlButtonResponse,
          stimulus: `<div class="psy-break-card"><h2>学习阶段结束</h2><p>接下来进入再认测验阶段，请判断每个词是刚才学过的旧词，还是未出现过的新词。</p>${keyLegendHtml}</div>`,
          choices: ['开始再认测验'],
        })
      } else if (!custom && lastBlock !== null && trial.block !== lastBlock) {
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
            if (finalized || destroyed) return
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
        const captureAnyKey = singleKey || (custom && trial.correct_response === null)
        const showHints =
          design.show_key_hints === 'always' ||
          (design.show_key_hints === 'practice_only' && trial.practice)
        timeline.push({
          type: jsPsychHtmlKeyboardResponse,
          stimulus: `<div class="psy-stroop-stage"><div class="psy-stroop-word" style="color:${escapeHtml(trial.color_hex)}">${escapeHtml(textToShow)}</div>${showHints ? keyLegendHtml : ''}</div>`,
          // Inhibition means no key at all. Do not store the identity of unrelated keys.
          choices: captureAnyKey ? 'ALL_KEYS' : allowedKeys,
          // Hide only the stimulus. The keyboard remains active until the response deadline.
          ...(design.paradigm === 'n_back'
            ? { stimulus_duration: Math.min(design.stimulus_ms ?? 500, timeoutMs) }
            : {}),
          trial_duration: timeoutMs,
          on_finish: (data: { response?: string | null; rt?: number | null }) => {
            if (finalized || destroyed) return
            const pressed = typeof data.response === 'string' ? data.response.toLowerCase() : null
            const resp = captureAnyKey && pressed !== null && !allowedKeys.includes(pressed) ? 'other' : pressed
            const rtMs =
              resp === null
                ? null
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

    appendPages(schedule.length)
    void jsPsych.run(timeline as Parameters<typeof jsPsych.run>[0])
  }

  const startBtn = container.querySelector<HTMLButtonElement>('#psy-start-btn')!
  const slot = container.querySelector<HTMLElement>('#psy-resume-slot')!
  const showResume = () => {
    const pid = currentPid()
    const checkpoint = readCheckpoint(pid)
    slot.replaceChildren()
    startBtn.hidden = Boolean(pid && checkpoint)
    startBtn.textContent = checkpoint ? '开始新作答' : '开始实验'
    if (!checkpoint) return
    slot.innerHTML = `
      <div class="psy-exp-box" id="psy-resume-box">
        <strong>${pid ? '此编号有未完成的作答' : '本标签页有未完成的匿名作答'}</strong>
        <p class="psy-exp-muted">已完成 ${checkpoint.trials.length} 个试次。仅限本人续答。${pid ? '换人请更换编号或留空开始新作答。' : '换人请选择开始新作答。'}</p>
        <div class="psy-exp-actions">
          <button type="button" id="psy-resume-btn" class="psy-btn-primary">从上次进度继续作答</button>
          <button type="button" id="psy-forget-btn" class="psy-btn-ghost">清除这份进度</button>
        </div>
      </div>`
    slot.querySelector<HTMLButtonElement>('#psy-resume-btn')!.onclick = () => {
      const saved = readCheckpoint(currentPid())
      if (currentPid() !== pid || saved?.receipt_id !== checkpoint.receipt_id) {
        showResume()
        return
      }
      startSession(saved)
    }
    slot.querySelector<HTMLButtonElement>('#psy-forget-btn')!.onclick = () => {
      if (currentPid() === pid && readCheckpoint(pid)?.receipt_id === checkpoint.receipt_id) clearCheckpoint(pid)
      showResume()
    }
  }
  if (enableCheckpoint && !quickPilot) {
    showResume()
    pidInput?.addEventListener('input', () => {
      stopNotice.hidden = true
      consentEl.checked = false
      errEl.textContent = ''
      showResume()
    })
  }
  startBtn.onclick = () => {
    if (currentPid() && readCheckpoint(currentPid())) {
      showResume()
      errEl.textContent = '此编号有未完成的记录，请确认是本人后续答，或更换编号。需要重做时请先清除这份进度。'
      return
    }
    startSession(null)
  }

  if (skipIntro) {
    startSession(null)
  }

  return cleanup
}

export const mountExperimentRunner = mountStroopRunner
