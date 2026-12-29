import { useEffect, useState } from 'react'
import { Download, X } from 'lucide-react'
import { api, download, json } from './api'
import type { Cell, Meta } from './types'

export type Review = {
  exclusions: { step: string; count: number; rows: number[] }[]
  duplicate_rows?: number[]
}
type Row = { columns: string[]; rows: Cell[][] }

export function RowReview({
  review,
  base,
  versionUrl,
  body,
  duplicateCount,
}: {
  review: Review
  base: string
  versionUrl: string
  body: Meta
  duplicateCount: number
}) {
  const [selected, select] = useState<number | null>(null)
  const [row, setRow] = useState<Row | null>(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  useEffect(() => {
    if (selected === null) return
    const controller = new AbortController()
    api<Row>(`${versionUrl}?offset=${selected - 1}&limit=1`, { signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) setRow(result)
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message)
      })
    return () => controller.abort()
  }, [selected, versionUrl])

  async function save() {
    setSaving(true)
    setError('')
    try {
      await download(base + '/exclusions.csv', '问卷与数据排除明细.csv', json(body))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const groups = review.duplicate_rows?.length
    ? [
        { step: '重复编号涉及的记录（含保留项）', count: duplicateCount, rows: review.duplicate_rows },
        ...review.exclusions,
      ]
    : review.exclusions
  if (!groups.length) return null
  return (
    <section className="dt-row-review" aria-label="核对原始行">
      <div className="dt-review-heading">
        <strong>按行核对</strong>
        {review.exclusions.length > 0 && (
          <button className="btn small" type="button" disabled={saving} onClick={() => void save()}>
            <Download size={14} />
            {saving ? '正在生成…' : '下载排除明细 CSV'}
          </button>
        )}
      </div>
      <p className="dt-help">
        点击行号查看处理前的数据。行号从当前版本的第一条记录起算，不含表头。
        {review.exclusions.length > 0 && '下载文件只列行号和首次排除原因，不含答案。'}
      </p>
      {groups.map(({ step, count, rows }, i) => (
        <details key={i} className="dt-review-group">
          <summary>
            {step} · {count} 条
          </summary>
          <div className="dt-row-numbers">
            {rows.map((n) => (
              <button
                key={n}
                type="button"
                aria-label={`查看第 ${n} 行`}
                aria-pressed={selected === n}
                onClick={() => {
                  setError('')
                  setRow(null)
                  select(selected === n ? null : n)
                }}
              >
                {n}
              </button>
            ))}
          </div>
          {count > rows.length && <p className="dt-help">此处仅列前 {rows.length} 条。</p>}
        </details>
      ))}
      {error && (
        <p className="dt-warning" role="alert">
          {error}
        </p>
      )}
      {selected !== null && (
        <div className="dt-original-row" aria-live="polite">
          <div className="dt-review-heading">
            <b>处理前 · 第 {selected} 行</b>
            <button
              type="button"
              className="dt-icon-btn"
              aria-label="收起原始行"
              onClick={() => {
                select(null)
                setRow(null)
              }}
            >
              <X size={16} />
            </button>
          </div>
          {row?.rows[0] ? (
            <dl>
              {row.columns.map((name, i) => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd>{row.rows[0][i] == null ? '缺失' : String(row.rows[0][i])}</dd>
                </div>
              ))}
            </dl>
          ) : (
            !error && '正在读取…'
          )}
        </div>
      )}
    </section>
  )
}

export type ExportFormat = 'parquet' | 'xlsx' | 'csv'
const formats: [ExportFormat, string, string][] = [
  ['xlsx', 'Excel 工作簿', '适合查看和编辑。文本编号保留前导零，公式样式的答案按原文保存。'],
  [
    'csv',
    'CSV 表格',
    '适合导入其他分析工具。使用 UTF-8 编码。为避免表格软件执行公式，部分文本前会加单引号。含前导零的编号请按文本导入。',
  ],
  ['parquet', 'Parquet 数据文件', '适合后续计算和精确复用。保留当前版本的列类型和缺失值。'],
]

export function FormatPicker({
  value,
  change,
  disabled,
}: {
  value: ExportFormat
  change: (f: ExportFormat) => void
  disabled: boolean
}) {
  return (
    <fieldset className="dt-format" disabled={disabled}>
      <legend>文件格式</legend>
      <div>
        {formats.map(([id, label]) => (
          <label key={id}>
            <input type="radio" name="export-format" checked={value === id} onChange={() => change(id)} />
            <span>{label}</span>
          </label>
        ))}
      </div>
      <p className="dt-help">{formats.find(([id]) => id === value)?.[2]}</p>
    </fieldset>
  )
}
