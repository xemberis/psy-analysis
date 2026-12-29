import { mountStroopRunner } from './stroopRunner'
import type { StroopDesignConfig, StroopReceiptV2 } from './prng'

interface OfflineConfig {
  project_id: string
  study_id: string
  design: StroopDesignConfig
}

function triggerDownload(receipt: StroopReceiptV2) {
  const blob = new Blob([JSON.stringify(receipt, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `stroop_${receipt.participant_id}_${receipt.receipt_id.slice(0, 10)}.json`
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 4000)
}

function bootstrap() {
  const root = document.getElementById('psy-experiment-root')
  const raw = document.getElementById('study-config')?.textContent
  if (!root || !raw) return
  const config = JSON.parse(raw) as OfflineConfig
  const themeClass = config.design.canvas_theme === 'light' ? 'psy-exp-light' : 'psy-exp-dark'

  mountStroopRunner({
    container: root,
    projectId: config.project_id,
    studyId: config.study_id,
    design: config.design,
    onFinish: (receipt) => {
      triggerDownload(receipt)
      const isCompleted = receipt.status === 'completed'
      root.innerHTML = `
        <div class="psy-exp-shell ${themeClass}">
          <div class="psy-exp-card">
            <div class="psy-exp-badge">${isCompleted ? '实验已完成' : '已保存中断记录'}</div>
            <h1>${isCompleted ? '感谢参与本次实验' : '中断记录已生成'}</h1>
            <p class="psy-exp-instructions">
              已记录 ${receipt.trials.length} 个试次（匿名编号：${receipt.participant_id}）。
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
      if (redownload) redownload.onclick = () => triggerDownload(receipt)
      if (restart) restart.onclick = () => window.location.reload()
    },
  })
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap)
} else {
  bootstrap()
}
