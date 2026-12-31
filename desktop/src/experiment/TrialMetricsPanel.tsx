import { useState } from 'react'
import { ArrowRight, Check, RefreshCw, Trash2 } from 'lucide-react'
import { api, json } from '../api'
import type { Dataset, Meta, Page, Project, Study, Version } from '../types'
import './experiment.css'

interface TrialMetricsPanelProps {
  project: Project
  study: Study
  dataset: Dataset
  version: Version
  update: (next: Project) => void
  navigate: (page: Page) => void
  notify: (message: string, kind?: 'ok' | 'error') => void
}

interface PreviewResp {
  preview: { columns: string[]; rows: unknown[][]; total: number }
  summary: {
    original_n: number
    retained_n: number
    output_n: number
    trial_metrics_summary?: {
      collected_participants: number
      collected_receipts?: number
      interrupted_receipts?: number
      included_participants: number
      repeated_participants: number
      completed_participants: number
      interrupted_participants: number
      formal_trials_total: number
      rt_retained_trials: number
      rt_excluded_incorrect: number
      rt_excluded_timeout: number
      rt_excluded_range: number
      rt_excluded_trimmed: number
    }
  }
}

export default function TrialMetricsPanel({
  project,
  study,
  dataset,
  version,
  update,
  navigate,
  notify,
}: TrialMetricsPanelProps) {
  const summary = (version.summary || {}) as Meta
  const contract = (summary.design_contract || {}) as {
    recommended_cleaning?: Record<string, unknown>
  }
  const rec = contract.recommended_cleaning || {}
  const isRawTrialTable = version.columns.includes('rt_ms') && version.columns.includes('trial_id')
  const isSynthetic = Boolean(dataset.synthetic || summary.synthetic)
  const canClear = dataset.versions[0]?.summary?.source === 'synthetic_dryrun' &&
    !dataset.versions.some((v) => v.meta?.source_type)
  const priorRuleVersion = [...dataset.versions]
    .reverse()
    .find((v) => v.rules && typeof (v.rules as Meta).trial_metrics === 'object')

  const [completedOnly, setCompletedOnly] = useState(rec.completed_only !== false)
  const [repeatPolicy, setRepeatPolicy] = useState('error')
  const [excludePractice, setExcludePractice] = useState(rec.exclude_practice !== false)
  const [requireCorrect, setRequireCorrect] = useState(rec.require_correct_for_rt !== false)
  const [minRt, setMinRt] = useState(String(rec.min_rt ?? 200))
  const [maxRt, setMaxRt] = useState(String(rec.max_rt ?? 2000))
  const [trim, setTrim] = useState(String(rec.trim ?? 'none'))
  const [threshold, setThreshold] = useState(String(rec.threshold ?? 3))
  const [withMedian, setWithMedian] = useState(true)
  const recMetrics = Array.isArray(rec.metrics) ? (rec.metrics as string[]) : []
  const recDiffs = Array.isArray(rec.differences) ? (rec.differences as { name: string; left: string; right: string }[]) : []
  const [withSdt, setWithSdt] = useState(recMetrics.includes('sdt'))
  const [withEffect, setWithEffect] = useState(recDiffs.length > 0 || summary.paradigm === 'stroop' || summary.paradigm === 'flanker')
  const [preview, setPreview] = useState<PreviewResp | null>(null)
  const [busy, setBusy] = useState(false)

  const base = `/projects/${project.id}/studies/${study.id}`

  const buildRules = () => ({
    trial_metrics: {
      subject: 'participant_id',
      condition: 'condition',
      rt: 'rt_ms',
      correct: 'correct',
      practice: 'practice',
      timed_out: 'timed_out',
      status: 'collection_status',
      blur: 'visibility_hidden_count',
      completed_only: completedOnly,
      repeat_policy: repeatPolicy,
      exclude_practice: excludePractice,
      require_correct_for_rt: requireCorrect,
      min_rt: Number(minRt),
      max_rt: Number(maxRt),
      unit: 'ms',
      trim,
      threshold: Number(threshold),
      metrics: [
        'rt_mean',
        ...(withMedian ? ['rt_median'] : []),
        'accuracy',
        'omission_rate',
        ...(withSdt ? ['sdt'] : []),
        'valid_trials',
        'blur_count',
      ],
      differences: withEffect
        ? recDiffs.length
          ? recDiffs
          : [{ name: summary.paradigm === 'flanker' ? 'Flanker干扰效应_ms' : 'Stroop干扰效应_ms', left: '不一致_平均RT', right: '一致_平均RT' }]
        : [],
    },
  })

  const runPreview = async (customRules?: Record<string, unknown>) => {
    setBusy(true)
    try {
      const res = await api<PreviewResp>(
        `${base}/preview-transform`,
        json({
          revision: project.revision,
          dataset_id: dataset.id,
          version_id: version.id,
          rules: customRules || buildRules(),
        }),
      )
      setPreview(res)
    } catch (err) {
      notify(err instanceof Error ? err.message : '预览汇总失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  const commit = async (customRules?: Record<string, unknown>) => {
    setBusy(true)
    try {
      const next = await api<Project>(
        `${base}/transform`,
        json({
          revision: project.revision,
          dataset_id: dataset.id,
          version_id: version.id,
          rules: customRules || buildRules(),
        }),
      )
      update(next)
      setPreview(null)
      notify('已生成被试级多指标分析宽表（原始试次保留为上一版本）')
    } catch (err) {
      notify(err instanceof Error ? err.message : '生成宽表失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  const removeSynthetic = async () => {
    if (!window.confirm('确认清理这份合成演练数据集及其未引用分析？真实研究数据不受影响。')) return
    setBusy(true)
    try {
      const next = await api<Project>(
        `${base}/datasets/${dataset.id}/remove-synthetic`,
        json({ revision: project.revision }),
      )
      update(next)
      notify('已清理合成演练数据集')
    } catch (err) {
      notify(err instanceof Error ? err.message : '清理失败', 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="exp-metrics-card">
      {isSynthetic && (
        <div className="exp-synthetic-banner" role="status">
          <span>
            <strong>合成演练数据（非真实被试）</strong> · 仅用于提前验证清洗、统计分析与论文草稿流程，禁用于真实结论。
          </span>
          {canClear && (
            <button type="button" className="btn small" disabled={busy} onClick={() => void removeSynthetic()}>
              <Trash2 size={14} />
              清理合成演示数据
            </button>
          )}
        </div>
      )}

      {!isRawTrialTable ? (
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <div>
            <strong>已生成实验分析宽表</strong>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
              包含 {version.rows} 名被试、{version.columns.length} 列指标（RT 与正确率按分规则汇总，原始试次保留在历史版本中）。
            </p>
          </div>
          <button type="button" className="btn primary" onClick={() => navigate('analysis')}>
            前往统计分析
            <ArrowRight size={15} />
          </button>
        </div>
      ) : (
        <div className="stack">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div>
              <strong>{String(summary.design_title || dataset.name)} · 一站式实验数据检查与多指标汇总</strong>
              <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
                原始试次表永久保留。下方规则经你确认后，一次同时产出各条件平均 RT、正确率、遗漏率、Stroop 干扰效应与切屏质控列。
              </p>
            </div>
            {priorRuleVersion && (
              <button
                type="button"
                className="btn"
                disabled={busy}
                onClick={() => void commit(priorRuleVersion.rules as Record<string, unknown>)}
              >
                <RefreshCw size={14} />
                沿用上次确认规则一键更新
              </button>
            )}
          </div>

          <div className="exp-check-grid">
            <label>
              <input
                type="checkbox"
                checked={excludePractice}
                onChange={(e) => {
                  setExcludePractice(e.target.checked)
                  setPreview(null)
                }}
              />
              排除练习试次
            </label>
            <label>
              <input
                type="checkbox"
                checked={completedOnly}
                onChange={(e) => {
                  setCompletedOnly(e.target.checked)
                  setPreview(null)
                }}
              />
              仅保留已完成作答
            </label>
            <label>
              <input
                type="checkbox"
                checked={requireCorrect}
                onChange={(e) => {
                  setRequireCorrect(e.target.checked)
                  setPreview(null)
                }}
              />
              RT 分析仅保留正确试次（正确率仍用全部正式试次作分母）
            </label>
            <label>
              <input
                type="checkbox"
                checked={withEffect}
                onChange={(e) => {
                  setWithEffect(e.target.checked)
                  setPreview(null)
                }}
              />
              自动计算 Stroop 干扰效应（不一致 − 一致）
            </label>
            <label>
              <input
                type="checkbox"
                checked={withSdt}
                onChange={(e) => {
                  setWithSdt(e.target.checked)
                  setPreview(null)
                }}
              />
              计算逐被试信号检测指标（d&apos; / c / 击中率 / 虚报率）
            </label>
            <label>
              <input
                type="checkbox"
                checked={withMedian}
                onChange={(e) => {
                  setWithMedian(e.target.checked)
                  setPreview(null)
                }}
              />
              同时输出中位 RT
            </label>
          </div>

          <div className="exp-grid-3">
            <label className="field">
              RT 下限（ms）
              <input
                type="number"
                value={minRt}
                onChange={(e) => {
                  setMinRt(e.target.value)
                  setPreview(null)
                }}
              />
            </label>
            <label className="field">
              RT 上限（ms）
              <input
                type="number"
                value={maxRt}
                onChange={(e) => {
                  setMaxRt(e.target.value)
                  setPreview(null)
                }}
              />
            </label>
            <label className="field">
              个体 × 条件极端值截尾
              <select
                value={trim}
                onChange={(e) => {
                  setTrim(e.target.value)
                  setPreview(null)
                }}
              >
                <option value="none">不截尾</option>
                <option value="sd">均值 ± {threshold} SD</option>
                <option value="mad">中位数 ± {threshold} MAD</option>
              </select>
            </label>
          </div>
          {trim !== 'none' && (
            <label className="field" style={{ maxWidth: 180 }}>
              截尾系数
              <input
                type="number"
                step="0.5"
                min="1"
                value={threshold}
                onChange={(e) => {
                  setThreshold(e.target.value)
                  setPreview(null)
                }}
              />
            </label>
          )}

          <div className="row">
            {version.columns.includes('receipt_id') && (
              <label className="field">
                同号多份作答
                <select value={repeatPolicy} onChange={(e) => { setRepeatPolicy(e.target.value); setPreview(null) }}>
                  <option value="error">多份可纳入时暂停</option>
                  <option value="exclude">排除这些编号的全部记录</option>
                  <option value="pool">同一人多次测量，合并试次</option>
                </select>
              </label>
            )}
            <button type="button" className="btn" disabled={busy} onClick={() => void runPreview()}>
              预览排除与汇总结果
            </button>
            <button type="button" className="btn primary" disabled={busy} onClick={() => void commit()}>
              <Check size={15} />
              确认生成分析宽表
            </button>
          </div>

          {preview?.summary.trial_metrics_summary && (
            <div className="panel" style={{ background: '#ffffff' }}>
              <div className="exp-stat-strip" style={{ marginTop: 0 }}>
                {preview.summary.trial_metrics_summary.collected_receipts != null && (
                  <span>回收 / 中断（份）<strong>{preview.summary.trial_metrics_summary.collected_receipts} / {preview.summary.trial_metrics_summary.interrupted_receipts}</strong></span>
                )}
                <span>独立编号<strong>{preview.summary.trial_metrics_summary.collected_participants}</strong></span>
                <span>至少完成一次（人）<strong>{preview.summary.trial_metrics_summary.completed_participants}</strong></span>
                <span>最终纳入（人）<strong>{preview.summary.trial_metrics_summary.included_participants}</strong></span>
                {preview.summary.trial_metrics_summary.repeated_participants > 0 && (
                  <span>同号多份（人）<strong>{preview.summary.trial_metrics_summary.repeated_participants}</strong></span>
                )}
                <span>
                  有效正式试次<strong>{preview.summary.trial_metrics_summary.formal_trials_total}</strong>
                </span>
                <span>
                  RT 保留试次<strong>{preview.summary.trial_metrics_summary.rt_retained_trials}</strong>
                </span>
                <span>
                  RT 剔除（错/超时/范围/截尾）
                  <strong>
                    {preview.summary.trial_metrics_summary.rt_excluded_incorrect} /{' '}
                    {preview.summary.trial_metrics_summary.rt_excluded_timeout} /{' '}
                    {preview.summary.trial_metrics_summary.rt_excluded_range} /{' '}
                    {preview.summary.trial_metrics_summary.rt_excluded_trimmed}
                  </strong>
                </span>
              </div>
              <p className="muted" style={{ margin: 0, fontSize: 13 }}>
                将生成 {preview.preview.total} 名被试 × {preview.preview.columns.length} 列：{preview.preview.columns.join('、')}
              </p>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
