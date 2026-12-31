import { mountExperimentRunner } from './stroopRunner'
import type { StroopDesignConfig, StroopReceiptV2 } from './prng'

interface OfflineConfig {
  project_id: string
  study_id: string
  design: StroopDesignConfig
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

function triggerDownload(payload: unknown, filename: string) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 4000)
}

function runBundle(root: HTMLElement, config: OfflineConfig) {
  const bundle = config.design
  const survey = bundle.survey_design
  const exp = bundle.experiment_design
  if (!survey || !exp) return
  const themeClass = exp.canvas_theme === 'light' ? 'psy-exp-light' : 'psy-exp-dark'
  const urlPid = (() => {
    try {
      const p = new URLSearchParams(window.location.search).get('pid') || ''
      return /^[A-Za-z0-9_-]{2,40}$/.test(p) ? p : ''
    } catch {
      return ''
    }
  })()

  root.innerHTML = `
    <div class="psy-exp-shell ${themeClass}">
      <div class="psy-exp-card">
        <div class="psy-exp-badge">一包连测 · 第 1/2 步：问卷作答</div>
        <h1>${escapeHtml(bundle.title)}</h1>
        <p class="psy-exp-instructions">${escapeHtml(bundle.instructions)}</p>
        ${
          bundle.allow_custom_pid !== false
            ? `<label class="psy-exp-pid">
                <span>匿名研究编号（问卷与实验自动共用，留空自动生成）</span>
                <input id="psy-bundle-pid" type="text" maxlength="40" placeholder="例如 S001（禁填姓名、学号）" value="${escapeHtml(urlPid)}" />
              </label>`
            : ''
        }
        <form id="psy-bundle-survey" class="psy-bundle-survey">
          <h2>${escapeHtml(survey.title)}</h2>
          <p class="psy-exp-instructions">${escapeHtml(survey.instructions || '')}</p>
          ${survey.items
            .map((item, idx) => {
              const opts = []
              for (let v = item.min; v <= item.max; v++) {
                opts.push(
                  `<label class="psy-key-chip"><input type="radio" name="${escapeHtml(item.id)}" value="${v}" /> ${v}</label>`,
                )
              }
              return `<div class="psy-exp-box"><strong>${idx + 1}. ${escapeHtml(item.text)}</strong><div class="psy-key-legend" style="justify-content:flex-start">${opts.join('')}</div></div>`
            })
            .join('')}
        </form>
        <p id="psy-bundle-err" class="psy-exp-error" role="alert"></p>
        <div class="psy-exp-actions">
          <button type="button" id="psy-bundle-next" class="psy-btn-primary">完成问卷，进入行为实验 →</button>
        </div>
      </div>
    </div>
  `

  const startSurveyWall = performance.now()
  const surveyStartedAt = new Date().toISOString()
  const nextBtn = root.querySelector('#psy-bundle-next') as HTMLButtonElement
  const errEl = root.querySelector('#psy-bundle-err') as HTMLElement

  nextBtn.onclick = () => {
    errEl.textContent = ''
    let participantId = 'P_' + randomId().slice(0, 12)
    const pidInput = root.querySelector('#psy-bundle-pid') as HTMLInputElement | null
    if (pidInput && pidInput.value.trim()) {
      const cand = pidInput.value.trim()
      if (!/^[A-Za-z0-9_-]{2,40}$/.test(cand)) {
        errEl.textContent = '匿名编号仅支持 2–40 位英文字母、数字、下划线或短横线。'
        return
      }
      participantId = cand
    }

    const answers: Record<string, number> = {}
    for (const item of survey.items) {
      const checked = root.querySelector(`input[name="${CSS.escape(item.id)}"]:checked`) as HTMLInputElement | null
      if (!checked) {
        errEl.textContent = `请先完成全部问卷题目（缺少 ${item.id}）。`
        return
      }
      answers[item.id] = Number(checked.value)
    }

    const surveyReceipt = {
      schema: 'psy-local-v1',
      project_id: config.project_id,
      study_id: config.study_id,
      design_id: survey.id,
      design_version: survey.version,
      participant_id: participantId,
      receipt_id: 'RS_' + randomId().slice(0, 15),
      record_revision: 1,
      status: 'completed',
      started_at: surveyStartedAt,
      exported_at: new Date().toISOString(),
      duration_ms: Math.max(0, Math.round(performance.now() - startSurveyWall)),
      answers,
      trials: [],
    }

    mountExperimentRunner({
      container: root,
      projectId: config.project_id,
      studyId: config.study_id,
      design: exp,
      presetParticipantId: participantId,
      skipIntro: false,
      enableCheckpoint: false,
      onFinish: (expReceipt: StroopReceiptV2) => {
        const bundleReceipt = {
          schema: 'psy-local-bundle-v1',
          project_id: config.project_id,
          study_id: config.study_id,
          bundle_id: bundle.id,
          bundle_version: bundle.version,
          participant_id: participantId,
          exported_at: new Date().toISOString(),
          survey_receipt: surveyReceipt,
          experiment_receipt: expReceipt,
        }
        const filename = `bundle_${participantId}_${bundle.id.slice(0, 8)}.json`
        triggerDownload(bundleReceipt, filename)
        const completed = expReceipt.status === 'completed'
        root.innerHTML = `
          <div class="psy-exp-shell ${themeClass}">
            <div class="psy-exp-card">
              <div class="psy-exp-badge">${completed ? '连测全部完成' : '已生成连测中断记录'}</div>
              <h1>问卷已完成，实验${completed ? '已完成' : '已中断'}</h1>
              <p class="psy-exp-instructions">已记录 ${expReceipt.trials.length} 个试次。问卷和实验记录已打包下载（匿名编号 ${escapeHtml(participantId)}），请将 JSON 文件交回研究者。</p>
              ${completed ? '' : '<p class="psy-exp-instructions">本次连测未全部完成。请保留中断文件，如需重新作答，请先联系研究者。开始新作答不会接续本次进度。</p>'}
              <div class="psy-exp-actions">
                <button type="button" id="psy-redownload" class="psy-btn-primary">再次下载连测结果 JSON</button>
                <button type="button" id="psy-restart" class="psy-btn-ghost">开始新的匿名作答</button>
              </div>
            </div>
          </div>
        `
        const redownload = root.querySelector('#psy-redownload') as HTMLButtonElement | null
        const restart = root.querySelector('#psy-restart') as HTMLButtonElement | null
        if (redownload) redownload.onclick = () => triggerDownload(bundleReceipt, filename)
        if (restart) restart.onclick = () => window.location.reload()
      },
    })
  }
}

function bootstrap() {
  const root = document.getElementById('psy-experiment-root')
  const raw = document.getElementById('study-config')?.textContent
  if (!root || !raw) return
  const config = JSON.parse(raw) as OfflineConfig
  if (config.design.kind === 'bundle') {
    runBundle(root, config)
    return
  }
  const themeClass = config.design.canvas_theme === 'light' ? 'psy-exp-light' : 'psy-exp-dark'

  mountExperimentRunner({
    container: root,
    projectId: config.project_id,
    studyId: config.study_id,
    design: config.design,
    enableCheckpoint: true,
    onFinish: (receipt: StroopReceiptV2) => {
      const filename = `${config.design.paradigm}_${receipt.participant_id}_${receipt.receipt_id.slice(0, 10)}.json`
      triggerDownload(receipt, filename)
      const isCompleted = receipt.status === 'completed'
      root.innerHTML = `
        <div class="psy-exp-shell ${themeClass}">
          <div class="psy-exp-card">
            <div class="psy-exp-badge">${isCompleted ? '实验已完成' : '已保存中断记录'}</div>
            <h1>${isCompleted ? '感谢参与本次实验' : '中断记录已生成'}</h1>
            <p class="psy-exp-instructions">
              已记录 ${receipt.trials.length} 个试次（匿名编号：${escapeHtml(receipt.participant_id)}）。
              结果文件（JSON）已自动下载，请将其交回研究者导入分析系统。
            </p>
            <div class="psy-exp-actions">
              <button type="button" id="psy-redownload" class="psy-btn-primary">再次下载结果 JSON</button>
              <button type="button" id="psy-restart" class="psy-btn-ghost">开始新的匿名作答</button>
            </div>
          </div>
        </div>
      `
      const redownload = root.querySelector('#psy-redownload') as HTMLButtonElement | null
      const restart = root.querySelector('#psy-restart') as HTMLButtonElement | null
      if (redownload) redownload.onclick = () => triggerDownload(receipt, filename)
      if (restart) restart.onclick = () => window.location.reload()
    },
  })
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap)
} else {
  bootstrap()
}
