import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, CheckCircle2, RotateCcw } from 'lucide-react'
import 'jspsych/css/jspsych.css'
import './runtime/runner.css'
import './experiment.css'
import { api, json } from '../api'
import { mountStroopRunner } from './runtime/stroopRunner'
import type { StroopDesignConfig, StroopReceiptV2 } from './runtime/prng'

interface PilotReport {
  verified: boolean
  quick_pilot: boolean
  formal_trials: number
  formal_accuracy: number | null
  mean_correct_rt_ms: number | null
  by_condition: {
    condition: string
    trials: number
    accuracy: number
    mean_rt_ms: number | null
    timeouts: number
  }[]
  quality: { blur_count: number; visibility_hidden_count: number; estimated_fps: number | null }
  trials: {
    trial_id: string
    block: number
    practice: boolean
    condition: string
    word_label: string
    ink_color: string
    response: string | null
    correct_response: string | null
    outcome: string
    rt_ms: number | null
  }[]
}

export interface PilotRunnerProps {
  projectId: string
  studyId: string
  design: StroopDesignConfig
  onClose: () => void
  notify: (message: string, kind?: 'ok' | 'error') => void
}

export default function PilotRunner({ projectId, studyId, design, onClose, notify }: PilotRunnerProps) {
  const [quickPilot, setQuickPilot] = useState(true)
  const [runKey, setRunKey] = useState(0)
  const [report, setReport] = useState<PilotReport | null>(null)
  const [verifying, setVerifying] = useState(false)
  const [error, setError] = useState('')
  const stageRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (report || verifying || !stageRef.current) return
    const cleanup = mountStroopRunner({
      container: stageRef.current,
      projectId,
      studyId,
      design,
      pilot: true,
      quickPilot,
      onExit: onClose,
      onFinish: (receipt: StroopReceiptV2) => {
        setVerifying(true)
        setError('')
        api<PilotReport>(
          `/projects/${projectId}/studies/${studyId}/designs/${design.id}/pilot-receipt`,
          json({ receipt, quick_pilot: quickPilot }),
        )
          .then((res) => {
            setReport(res)
            notify('试跑记录已通过服务端真值核验（不计入正式样本）')
          })
          .catch((err) => {
            const msg = err instanceof Error ? err.message : '试跑核验失败'
            setError(msg)
            notify(msg, 'error')
          })
          .finally(() => setVerifying(false))
      },
    })
    return cleanup
  }, [projectId, studyId, design, quickPilot, runKey, report, verifying, onClose, notify])

  return (
    <div className="exp-pilot-backdrop" role="dialog" aria-modal="true" aria-label="本机实验试跑">
      <header className="exp-studio-bar">
        <div className="row">
          <button type="button" className="btn ghost" onClick={onClose}>
            <ArrowLeft size={16} />
            退出试跑
          </button>
          <strong>本机试跑 · {design.title}</strong>
          <span className="pill subtle">试跑不写入正式样本</span>
        </div>
        {!report && !verifying && (
          <div className="row">
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 14 }}>
              <input
                type="checkbox"
                checked={quickPilot}
                onChange={(e) => {
                  setQuickPilot(e.target.checked)
                  setRunKey((k) => k + 1)
                }}
              />
              快速试跑（最多 4 练习 + 8 正式）
            </label>
          </div>
        )}
      </header>

      {verifying ? (
        <div className="exp-pilot-report">
          <p>正在服务端按随机种子重建试次并核验试跑记录…</p>
        </div>
      ) : error ? (
        <div className="exp-pilot-report stack">
          <p className="design-draft-warning" role="alert">
            {error}
          </p>
          <div className="row">
            <button
              type="button"
              className="btn primary"
              onClick={() => {
                setError('')
                setReport(null)
                setRunKey((k) => k + 1)
              }}
            >
              <RotateCcw size={15} />
              重新试跑
            </button>
            <button type="button" className="btn" onClick={onClose}>
              返回研究
            </button>
          </div>
        </div>
      ) : report ? (
        <div className="exp-pilot-report stack">
          <div className="panel stack">
            <div className="row">
              <CheckCircle2 size={20} color="#126e5c" />
              <h3>试跑已通过服务端真值核验</h3>
              <span className="exp-badge-ok">{report.quick_pilot ? '快速试跑' : '完整试跑'}</span>
            </div>
            <div className="exp-stat-strip">
              <span>
                正式试次<strong>{report.formal_trials}</strong>
              </span>
              <span>
                正式正确率
                <strong>
                  {report.formal_accuracy !== null ? `${(report.formal_accuracy * 100).toFixed(1)}%` : '—'}
                </strong>
              </span>
              <span>
                平均正确 RT
                <strong>{report.mean_correct_rt_ms !== null ? `${report.mean_correct_rt_ms} ms` : '—'}</strong>
              </span>
              <span>
                切屏 / 失焦
                <strong>
                  {report.quality.visibility_hidden_count} / {report.quality.blur_count}
                </strong>
              </span>
              <span>
                估算刷新率<strong>{report.quality.estimated_fps ? `${report.quality.estimated_fps} Hz` : '—'}</strong>
              </span>
            </div>
            <div className="exp-table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>条件</th>
                    <th>试次数</th>
                    <th>正确率</th>
                    <th>平均正确 RT</th>
                    <th>超时</th>
                  </tr>
                </thead>
                <tbody>
                  {report.by_condition.map((row) => (
                    <tr key={row.condition}>
                      <td>{row.condition}</td>
                      <td>{row.trials}</td>
                      <td>{(row.accuracy * 100).toFixed(1)}%</td>
                      <td>{row.mean_rt_ms !== null ? `${row.mean_rt_ms} ms` : '—'}</td>
                      <td>{row.timeouts}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <details>
              <summary style={{ cursor: 'pointer', fontSize: 14, fontWeight: 600 }}>
                查看试次明细（前 {report.trials.length} 条）
              </summary>
              <div className="exp-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>试次</th>
                      <th>阶段</th>
                      <th>条件</th>
                      <th>刺激</th>
                      <th>按键</th>
                      <th>正确键</th>
                      <th>判定</th>
                      <th>RT (ms)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.trials.map((t) => (
                      <tr key={t.trial_id}>
                        <td>{t.trial_id}</td>
                        <td>{t.practice ? '练习' : `区组 ${t.block}`}</td>
                        <td>{t.condition}</td>
                        <td>
                          {t.word_label}（{t.ink_color}）
                        </td>
                        <td>{t.response ? t.response.toUpperCase() : '无'}</td>
                        <td>{t.correct_response?.toUpperCase() ?? '不按键'}</td>
                        <td>{t.outcome}</td>
                        <td>{t.rt_ms ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
            <div className="row">
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setReport(null)
                  setRunKey((k) => k + 1)
                }}
              >
                <RotateCcw size={15} />
                再试跑一次
              </button>
              <button type="button" className="btn primary" onClick={onClose}>
                返回研究
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div key="experiment-runtime" ref={stageRef} className="exp-pilot-stage" />
      )}
    </div>
  )
}
