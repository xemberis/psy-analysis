import './item-review.css'
import { useState } from 'react'
import type { DeskProps, Project } from './types'
import { api, json } from './api'

interface Survey {
  id: string
  title: string
  version: string
  kind: string
}
interface Check {
  item_idx: number
  text: string
  dimension: string
  flags: string[]
  reverse: boolean
  relevance?: number
  suggestion?: string
}
interface Review {
  fingerprint: string
  prompt: string
  rows: Check[]
  role_name: string
}
interface Saved extends Review {
  id: string
  source: string
  design_id: string
  construct: string
  definition: string
  created_at: string
}

function Checklist({ rows }: { rows: Check[] }) {
  return (
    <div className="review-list">
      <strong>
        建议复核 {rows.filter((r) => r.flags.length || (r.relevance ?? 4) < 3).length} / {rows.length} 题
      </strong>
      {rows.map((r) => (
        <div key={r.item_idx}>
          <span>
            {r.item_idx}. {r.text}
          </span>
          <small>
            {[r.dimension, r.reverse ? '反向计分' : '', ...r.flags].filter(Boolean).join(' · ') ||
              '规则未提示'}
          </small>
          {r.relevance && (
            <p>
              相关性 {r.relevance} / 4　{r.suggestion}
            </p>
          )}
        </div>
      ))}
    </div>
  )
}

export default function ItemReview({
  project,
  study,
  notify,
  update,
}: Pick<DeskProps, 'project' | 'study' | 'notify' | 'update'>) {
  const surveys = ((study.designs ?? []) as Survey[]).filter((d) => d.kind === 'survey').reverse()
  const [id, setId] = useState('')
  const survey = surveys.find((d) => d.id === id) ?? surveys[0]
  const [name, setName] = useState(''),
    [definition, setDefinition] = useState(''),
    [role, setRole] = useState('measurement')
  const [check, setCheck] = useState<Review>(),
    [text, setText] = useState(''),
    [source, setSource] = useState('')
  const [pending, setPending] = useState(false)
  if (!survey) return null
  const records = ((study.item_reviews ?? []) as Saved[]).filter((r) => r.design_id === survey.id).reverse()
  const base = '/projects/' + project.id + '/studies/' + study.id + '/item-review'
  const spec = { design_id: survey.id, construct: name.trim() || survey.title, definition, role }
  const clear = () => {
    setCheck(undefined)
    setText('')
    setSource('')
  }
  async function assess(save: boolean) {
    setPending(true)
    try {
      if (!save) {
        setCheck(await api<Review>(base + '/preview', json(spec)))
        setId(survey.id)
        return
      }
      const ratings = text.trim() ? JSON.parse(text) : null
      if (text.trim() && !ratings) throw Error('请核对评阅结果格式。')
      update(
        await api<Project>(
          base,
          json({ ...spec, revision: project.revision, source, ratings, fingerprint: check?.fingerprint }),
        ),
      )
      notify('已保存评阅记录，问卷题项保持原样。')
      clear()
    } catch (e) {
      notify(
        e instanceof SyntaxError ? '请粘贴完整的 JSON 评阅对象，去掉代码围栏。' : (e as Error).message,
        'error',
      )
    } finally {
      setPending(false)
    }
  }
  return (
    <details className="panel desk-review">
      <summary>题项评阅 · {records.length} 份记录</summary>
      <p>核对已保存问卷的措辞和量尺。规则检查和 AI 建议均需研究者复核，不能替代专家内容效度评定。</p>
      <fieldset disabled={pending}>
        <label>
          待评问卷
          <select
            value={survey.id}
            onChange={(e) => {
              setId(e.target.value)
              clear()
            }}
          >
            {surveys.map((d) => (
              <option value={d.id} key={d.id}>
                {d.title} · {d.version.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
        <label>
          构念名称
          <input
            maxLength={180}
            placeholder={survey.title}
            value={name}
            onChange={(e) => {
              setName(e.target.value)
              clear()
            }}
          />
        </label>
        <label>
          构念与维度定义
          <textarea
            value={definition}
            maxLength={4000}
            onChange={(e) => {
              setDefinition(e.target.value)
              clear()
            }}
          />
        </label>
        <label>
          评阅角度
          <select
            value={role}
            onChange={(e) => {
              setRole(e.target.value)
              clear()
            }}
          >
            <option value="measurement">心理测量</option>
            <option value="linguistic">语言表达</option>
            <option value="applied">应用场景</option>
            <option value="clinical">临床实践</option>
          </select>
        </label>
        <button className="btn" type="button" onClick={() => assess(false)}>
          本地检查题项
        </button>
        {check && (
          <>
            <Checklist rows={check.rows} />
            <details>
              <summary>导入 AI 辅助评阅</summary>
              <p>
                下方指令只包含题项、构念、定义与校验信息。工作台不会发送或调用模型。仅在获准环境中使用，避免泄露未发表材料。
              </p>
              <label>
                评阅指令
                <textarea readOnly rows={5} value={check.prompt} onFocus={(e) => e.target.select()} />
              </label>
              <label>
                评阅来源
                <input
                  placeholder="模型名称及版本"
                  maxLength={120}
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                />
              </label>
              <label>
                评阅结果 JSON
                <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} />
              </label>
            </details>
            <button type="button" className="btn primary" onClick={() => assess(true)}>
              {text.trim() ? '核对并保存评阅' : '保存检查记录'}
            </button>
          </>
        )}
      </fieldset>
      {records.map((r) => (
        <details key={r.id}>
          <summary>
            {r.construct} · {r.source} · {r.role_name}
          </summary>
          <small>{new Date(r.created_at).toLocaleString()}</small>
          <p>{r.definition}</p>
          <Checklist rows={r.rows} />
        </details>
      ))}
    </details>
  )
}
