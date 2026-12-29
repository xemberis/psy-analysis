import { useState } from 'react'
import type { Field } from './Analysis'
import { api, download, json } from './api'

export function JsonField({
  field,
  raw,
  onChange,
  variables,
  groups,
  columns,
}: {
  field: Field
  raw: string
  onChange: (value: string) => void
  variables: string[]
  groups: string[]
  columns: string[]
}) {
  const key = field.key
  const available = columns.filter((c) => !variables.includes(c) && !groups.includes(c))
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch {
    value = undefined
  }
  const list = Array.isArray(value) ? value : []
  const pool =
    key === 'covariates'
      ? available
      : key === 'random_slopes'
        ? variables.slice(1)
        : ['x_waves', 'y_waves'].includes(key)
          ? variables
          : []
  const change = (v: unknown) => onChange(JSON.stringify(v))
  if (key === 'subject')
    return (
      <select
        aria-label={field.label}
        required={field.required}
        value={String(value ?? '')}
        onChange={(e) => change(e.target.value)}
      >
        <option value="">{field.required ? '请选择被试编号列' : '不指定（当前布局可选）'}</option>
        {available.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
    )
  const templates: Record<string, unknown> = {
    factor_structure: { F1: variables },
    structural_paths: ['F2 ~ F1'],
    blocks: variables.slice(1).map((c) => [c]),
    time_scores: variables.map((_, i) => i),
  }
  const preset = templates[key]
  return (
    <>
      {!!pool.length && (
        <span className="an-field-pick">
          {pool.map((c) => (
            <button
              type="button"
              key={c}
              aria-pressed={list.includes(c)}
              onClick={() => change(list.includes(c) ? list.filter((x) => x !== c) : [...list, c])}
            >
              {list.includes(c) ? list.indexOf(c) + 1 + ' · ' : ''}
              {c}
            </button>
          ))}
        </span>
      )}
      {preset !== undefined && variables.length > 0 && (
        <button type="button" className="an-link" onClick={() => change(preset)}>
          {key === 'factor_structure'
            ? '将所选题项填作一个因子'
            : key === 'blocks'
              ? '按所选顺序每步加入一列'
              : key === 'time_scores'
                ? '按等间距填入时间'
                : '填入示例路径'}
        </button>
      )}
      <textarea
        rows={key === 'factor_structure' ? 3 : 2}
        value={raw}
        aria-label={field.label}
        aria-invalid={value === undefined}
        onChange={(e) => onChange(e.target.value)}
      />
      {value === undefined && (
        <small role="alert" className="an-warn">
          请检查双引号、逗号和括号。
        </small>
      )}
      {field.help && <small>{field.help}</small>}
      <small>JSON 格式，例如 {field.example ?? JSON.stringify(preset ?? [pool[0] ?? '列名'])}</small>
    </>
  )
}

type Chart = { title: string; source: string; note: string; data_url: string; filename: string }
export function ResultCharts({ url }: { url: string }) {
  const [charts, setCharts] = useState<Chart[]>()
  const [status, setStatus] = useState('')
  async function load() {
    setStatus('正在生成图形…')
    try {
      const items = await api<Chart[]>(url)
      setCharts(items)
      setStatus(items.length ? '' : '此结果请以表格为准。')
    } catch (e) {
      setStatus((e as Error).message)
    }
  }
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open && !charts) void load()
      }}
    >
      <summary>预览论文图形</summary>
      {status && <p role="status">{status}</p>}
      {charts?.map((fig, i) => (
        <figure className="an-chart" key={i}>
          <img src={fig.data_url} alt={fig.title} loading="lazy" />
          <figcaption>
            {fig.title}　
            <a href={fig.data_url} download={fig.filename}>
              下载图片
            </a>
          </figcaption>
          <small>
            {fig.note} {fig.source}
          </small>
        </figure>
      ))}
    </details>
  )
}

export function Scripts({ url }: { url: string }) {
  const [code, setCode] = useState(''),
    [lang, setLang] = useState(''),
    [status, setStatus] = useState(''),
    [busy, setBusy] = useState(false)
  async function syntax(language: string) {
    setCode('')
    setStatus('')
    setBusy(true)
    try {
      setCode((await api<{ code: string }>(url + '/syntax/' + language)).code)
      setLang(language)
    } catch (e) {
      setStatus((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  function save() {
    const blob = URL.createObjectURL(new Blob([code], { type: 'text/plain;charset=UTF-8' }))
    const a = document.createElement('a')
    a.href = blob
    a.download = lang === 'r' ? 'check.R' : 'replay.py'
    a.click()
    setTimeout(() => URL.revokeObjectURL(blob), 60000)
  }
  return (
    <details>
      <summary>复现脚本</summary>
      <p>Python 在同版工作台环境重算。R 供独立核对，支持范围和统计口径见脚本。</p>
      <div className="row">
        <button className="btn" disabled={busy} onClick={() => syntax('python')}>
          查看 Python
        </button>
        <button className="btn" disabled={busy} onClick={() => syntax('r')}>
          查看 R
        </button>
        {code && (
          <button className="btn" onClick={save}>
            下载脚本
          </button>
        )}
      </div>
      {status && <p role="status">{status}</p>}
      {code && (
        <>
          <pre>{code}</pre>
          {lang === 'r' && (
            <details>
              <summary>另存本次分析用到的数据列</summary>
              <p>包含逐行观测和组别，取自本次运行的原版本。仅供本地 R 复算，请妥善保管，不随论文交付。</p>
              <button
                className="btn"
                onClick={() =>
                  download(url + '/r-input', 'data.csv', json({})).catch((e) => setStatus(e.message))
                }
              >
                确认另存 data.csv
              </button>
            </details>
          )}
        </>
      )}
    </details>
  )
}
