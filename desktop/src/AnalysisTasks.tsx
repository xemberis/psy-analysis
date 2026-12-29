import { useEffect, useRef, useState } from 'react'
import { Clock3, LoaderCircle, ArrowRight, Square, Database } from 'lucide-react'
import { api } from './api'
import { elapsedTime } from './analysisState'
import type { Dataset, Run } from './types'

type Compute = { state: 'idle' | 'preparing' | 'ready' | 'running'; active: boolean }

export default function AnalysisTasks({
  runs,
  datasets,
  currentDataset,
  currentVersion,
  label,
  pending,
  cancel,
  open,
}: {
  runs: Run[]
  datasets: Dataset[]
  currentDataset: string
  currentVersion: string
  label: (method: string) => string
  pending: boolean
  cancel: (run: Run) => void
  open?: (run: Run) => void
}) {
  const root = useRef<HTMLElement>(null)
  const [visible, setVisible] = useState(true)
  const [now, setNow] = useState(Date.now())
  const [compute, setCompute] = useState<Compute | null>(null)
  useEffect(() => {
    const observer = new IntersectionObserver((entries) =>
      setVisible(entries.some((entry) => entry.isIntersecting)),
    )
    if (root.current) observer.observe(root.current)
    return () => observer.disconnect()
  }, [runs.length > 0])
  useEffect(() => {
    if (!runs.length || !visible) return
    setNow(Date.now())
    let live = true,
      checking = false
    const controller = new AbortController()
    const check = async () => {
      if (checking || document.visibilityState !== 'visible') return
      checking = true
      try {
        const value = await api<Compute>('/compute/status', { signal: controller.signal })
        if (live) setCompute(value)
      } catch {
        /* Per-run status remains the source of truth while the optional process indicator is unavailable. */
      } finally {
        checking = false
      }
    }
    void check()
    const clock = window.setInterval(() => {
      if (document.visibilityState === 'visible') setNow(Date.now())
    }, 1000)
    const timer = window.setInterval(() => void check(), 2500)
    return () => {
      live = false
      controller.abort()
      clearInterval(clock)
      clearInterval(timer)
    }
  }, [runs.length > 0, visible])
  if (!runs.length) return null
  return (
    <section className="an-task-queue panel" ref={root} aria-label="分析任务">
      <div className="row an-split">
        <div className="an-task-title">
          <LoaderCircle size={19} className="spin" />
          <h2>分析正在进行</h2>
        </div>
        <span className="pill">{runs.length} 项任务</span>
      </div>
      <p className="muted">可以继续调整设置，或切换页面。已完成的结果会单独保留。</p>
      {runs.map((run) => {
        const data = datasets.find((item) => item.id === run.dataset_id)
        const number = data?.versions.findIndex((version) => version.id === run.version_id)
        const current = run.dataset_id === currentDataset && run.version_id === currentVersion
        const started =
          'started_at' in run && typeof run.started_at === 'string' ? run.started_at : run.created_at
        return (
          <article className="an-task-item" key={run.id}>
            <div className="row an-split">
              <strong>{label(run.plan.method)}</strong>
              <span className="an-task-stage" role="status">
                {run.status === 'queued' ? <Clock3 size={14} /> : <LoaderCircle size={14} className="spin" />}
                {run.status === 'queued' ? '排队中' : '计算中'}
              </span>
            </div>
            <div className="an-task-source">
              <Database size={14} />
              <span>
                {data?.name ?? '原数据集'} ·{' '}
                {typeof number === 'number' && number >= 0 ? '版本 ' + (number + 1) : run.version_id}
              </span>
              <span className={current ? 'pill subtle' : 'pill warning'}>
                {current ? '当前数据版本' : '其他数据版本'}
              </span>
            </div>
            <div className="an-task-variables">
              {run.plan.variables.join('、')}
              {run.plan.groups?.length ? ' · 分组 ' + run.plan.groups.join('、') : ''}
            </div>
            <div className="row an-split">
              <span className="an-task-time" role="timer" aria-live="off">
                {run.status === 'queued' ? '已等待 ' : '已计算 '}
                {elapsedTime(started, now)}
              </span>
              <div className="row">
                {!current && open && (
                  <button className="an-link" onClick={() => open(run)}>
                    查看此任务
                    <ArrowRight size={13} />
                  </button>
                )}
                <button className="btn small" disabled={pending} onClick={() => cancel(run)}>
                  <Square size={12} />
                  取消任务
                </button>
              </div>
            </div>
          </article>
        )
      })}
      {compute?.state === 'preparing' && (
        <p className="an-compute-note" role="status">
          本机正在准备统计环境。首次运行会加载计算依赖，任务和数据版本已记录。
        </p>
      )}
    </section>
  )
}

export function RequestElapsed({ started }: { started: string }) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') setNow(Date.now())
    }, 1000)
    return () => clearInterval(timer)
  }, [])
  return (
    <span className="an-task-time" role="timer" aria-live="off">
      请求已等待 {elapsedTime(started, now)}
    </span>
  )
}
