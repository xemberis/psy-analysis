import { useState } from 'react'
import { Plus, Trash2, Undo2 } from 'lucide-react'

type Stage = Record<string, unknown>
type PageKind = 'instructions' | 'survey_mini' | 'rest' | 'ending'
type MiniItem = { id: string; text: string; min: number | null; max: number | null }
type Trial = {
  id: string
  stimulus: string
  condition: string
  correct_key: string | null
  color_hex?: string
}

const names: Record<string, string> = {
  instructions: '指导语',
  survey_mini: '简短问卷',
  trial_block: '试次区组',
  rest: '休息页',
  ending: '结束页',
}

function newItem(items: MiniItem[]): MiniItem {
  let n = 1
  while (items.some((item) => item.id === 'M' + n)) n++
  return { id: 'M' + n, text: '', min: 1, max: 7 }
}

export function newStagePage(kind: PageKind, id: string): Stage {
  switch (kind) {
    case 'instructions':
      return {
        id,
        kind,
        title: '实验指导语',
        body: '欢迎参加本实验，请尽量又快又准地按键作答。',
        button_text: '开始作答',
      }
    case 'rest':
      return { id, kind, title: '区组休息', body: '请稍作休息，准备好后继续。', button_text: '继续' }
    case 'ending':
      return { id, kind, title: '实验结束', body: '感谢参与！', button_text: '完成' }
    case 'survey_mini':
      return {
        id,
        kind,
        title: '简短问卷',
        body: '请逐题选择最符合你当前状态的选项。',
        button_text: '继续',
        items: [newItem([])],
      }
  }
}

function PageFields({ stage, update }: { stage: Stage; update: (patch: Stage) => void }) {
  const items = stage.kind === 'survey_mini' ? (stage.items as MiniItem[]) : null
  const changeItem = (i: number, patch: Partial<MiniItem>) =>
    update({ items: items?.map((item, index) => (index === i ? { ...item, ...patch } : item)) })

  return (
    <details className="exp-trial-editor">
      <summary>
        {items ? '编辑简短问卷 · ' + items.length + ' 题' : '编辑' + names[String(stage.kind)] + '内容'}
      </summary>
      <div className="stack">
        <div className="exp-grid-2">
          <label className="field">
            页面标题
            <input
              maxLength={120}
              value={String(stage.title ?? '')}
              onChange={(e) => update({ title: e.target.value })}
            />
          </label>
          <label className="field">
            按钮文字
            <input
              maxLength={40}
              placeholder="继续"
              value={String(stage.button_text ?? '继续')}
              onChange={(e) => update({ button_text: e.target.value })}
            />
          </label>
        </div>
        <label className="field">
          页面说明
          <textarea
            rows={3}
            maxLength={3000}
            value={String(stage.body ?? '')}
            onChange={(e) => update({ body: e.target.value })}
          />
        </label>
        {items && (
          <>
            <p className="muted">每页 1–10 题，均为必答。量尺用 0–10 的整数，含上下限。</p>
            {items.map((item, i) => (
              <div className="exp-mini-row" key={item.id}>
                <label className="field">
                  {i + 1}. 题干
                  <input
                    required
                    value={item.text}
                    maxLength={300}
                    placeholder="填写题目"
                    onChange={(e) => changeItem(i, { text: e.target.value })}
                  />
                </label>
                {(['min', 'max'] as const).map((field) => (
                  <label key={field} className="field">
                    {field === 'min' ? '量尺下限' : '量尺上限'}
                    <input
                      type="number"
                      required
                      min={0}
                      max={10}
                      step={1}
                      value={item[field] ?? ''}
                      onChange={(e) =>
                        changeItem(i, { [field]: e.target.value === '' ? null : Number(e.target.value) })
                      }
                    />
                  </label>
                ))}
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={'删除第 ' + (i + 1) + ' 题'}
                  disabled={items.length <= 1}
                  onClick={() => update({ items: items.filter((_, n) => i !== n) })}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}
            <button
              type="button"
              className="btn small"
              disabled={items.length >= 10}
              onClick={() => update({ items: [...items, newItem(items)] })}
            >
              <Plus size={14} />
              添加题目
            </button>
          </>
        )}
      </div>
    </details>
  )
}

function newTrial(stimulus = '', condition = '默认', correct_key = 'f'): Trial {
  return { id: crypto.randomUUID(), stimulus, condition, correct_key }
}

function TrialRows({ stage, update }: { stage: Stage; update: (patch: Stage) => void }) {
  const trials = stage.trials as Trial[]
  const change = (i: number, patch: Partial<Trial>) =>
    update({ trials: trials.map((trial, index) => (index === i ? { ...trial, ...patch } : trial)) })

  return (
    <details className="exp-trial-editor">
      <summary>
        编辑刺激与按键 · {trials.length} 条 × {String(stage.repetitions)} 轮
      </summary>
      <div className="stack">
        <div className="exp-grid-2">
          <label className="field">
            区组名称
            <input
              maxLength={120}
              value={String(stage.title)}
              onChange={(e) => update({ title: e.target.value })}
            />
          </label>
          <label className="field">
            重复轮数
            <input
              type="number"
              min={1}
              max={10}
              value={Number(stage.repetitions) || ''}
              onChange={(e) => update({ repetitions: Number(e.target.value) })}
            />
          </label>
        </div>
        <div className="exp-check-grid">
          <label>
            <input
              type="checkbox"
              checked={stage.randomize !== false}
              onChange={(e) => update({ randomize: e.target.checked })}
            />
            随机呈现
          </label>
          <label>
            <input
              type="checkbox"
              checked={!!stage.practice}
              onChange={(e) => update({ practice: e.target.checked })}
            />
            练习区组
          </label>
        </div>
        <p className="muted">正确键填一个英文字母或数字。留空表示应当不按键。</p>
        <div className="exp-trials">
          {trials.map((trial, i) => (
            <div className="exp-trial-row" role="group" aria-label={'第 ' + (i + 1) + ' 条刺激'} key={trial.id}>
              <label className="field">
                {i + 1}. 刺激内容
                <input
                  value={trial.stimulus}
                  required
                  maxLength={120}
                  placeholder="输入刺激文字"
                  onChange={(e) => change(i, { stimulus: e.target.value })}
                />
              </label>
              <label className="field">
                条件
                <input
                  value={trial.condition}
                  maxLength={40}
                  placeholder="默认"
                  onChange={(e) => change(i, { condition: e.target.value })}
                />
              </label>
              <label className="field">
                正确键
                <input
                  value={trial.correct_key ?? ''}
                  maxLength={1}
                  pattern="[a-zA-Z0-9]"
                  placeholder="不按键"
                  autoCapitalize="off"
                  onChange={(e) => change(i, { correct_key: e.target.value.toLowerCase() || null })}
                />
              </label>
              <button
                type="button"
                className="icon-btn"
                aria-label={'删除第 ' + (i + 1) + ' 条刺激'}
                disabled={trials.length === 1}
                onClick={() => update({ trials: trials.filter((_, index) => i !== index) })}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
        <button
          type="button"
          className="btn small"
          disabled={trials.length >= 100}
          onClick={() => update({ trials: [...trials, newTrial()] })}
        >
          <Plus size={14} />
          添加刺激
        </button>
        <div className="exp-grid-3">
          {(
            [
              ['fixation_ms', '注视点（ms）', 100, 3000],
              ['timeout_ms', '最长反应时（ms）', 300, 10000],
              ['iti_ms', '试次间隔（ms）', 0, 5000],
            ] as const
          ).map(([field, label, min, max]) => (
            <label className="field" key={field}>
              {label}
              <input
                type="number"
                value={String(stage[field] ?? '')}
                min={min}
                max={max}
                onChange={(e) => update({ [field]: e.target.value === '' ? null : Number(e.target.value) })}
              />
            </label>
          ))}
        </div>
      </div>
    </details>
  )
}

export default function CustomStageEditor({
  stages,
  onChange,
}: {
  stages: Stage[]
  onChange: (next: Stage[]) => void
}) {
  const ending = stages.findIndex((s) => s.kind === 'ending')
  const invalid = ending !== -1 && ending !== stages.length - 1
  const [removed, setRemoved] = useState<{ stage: Stage; index: number } | null>(null)
  const insert = (kind: 'trial_block' | PageKind) => {
    if (stages.length >= 12 || (kind === 'ending' && ending !== -1)) return
    const index = kind === 'instructions' ? 0 : ending === -1 ? stages.length : ending
    const id = crypto.randomUUID()
    const stage =
      kind !== 'trial_block'
        ? newStagePage(kind, id)
        : {
            id,
            kind,
            title: '区组 ' + (1 + stages.filter((s) => s.kind === 'trial_block').length),
            practice: false,
            randomize: true,
            repetitions: 1,
            fixation_ms: 500,
            timeout_ms: 2000,
            iti_ms: 500,
            trials: [newTrial('刺激A', '条件A', 'f'), newTrial('刺激B', '条件B', 'j')],
          }
    onChange([...stages.slice(0, index), stage, ...stages.slice(index)])
    setRemoved(null)
  }
  const restore = () => {
    if (!removed) return
    const beforeEnd = ending === -1 ? stages.length : ending
    const index = removed.stage.kind === 'ending' ? stages.length : Math.min(removed.index, beforeEnd)
    onChange([...stages.slice(0, index), removed.stage, ...stages.slice(index)])
    setRemoved(null)
  }
  const move = (index: number, to: number) => {
    const next = [...stages]
    const [stage] = next.splice(index, 1)
    next.splice(to, 0, stage)
    onChange(next)
  }
  return (
    <section className="panel stack exp-stage-editor" aria-label="自定义阶段">
      <div className="row">
        <h3>阶段编排（{stages.length} / 12）</h3>
        <div className="row">
          <button
            type="button"
            className="btn small"
            disabled={stages.length >= 12}
            onClick={() => insert('trial_block')}
          >
            <Plus size={14} />
            添加试次区组
          </button>
          <button
            type="button"
            className="btn ghost small"
            disabled={stages.length >= 12}
            onClick={() => insert('rest')}
          >
            <Plus size={14} />
            添加休息页
          </button>
          <select
            aria-label="添加其他阶段"
            value=""
            disabled={stages.length >= 12}
            onChange={(e) => insert(e.target.value as PageKind)}
          >
            <option value="" disabled>
              添加其他阶段
            </option>
            <option value="instructions">添加指导页</option>
            <option value="survey_mini">添加简短问卷</option>
            <option value="ending" disabled={ending !== -1}>
              添加结束页
            </option>
          </select>
        </div>
      </div>
      {removed && (
        <div className="row" role="status">
          已删除「{String(removed.stage.title || names[String(removed.stage.kind)])}」
          <button type="button" className="btn ghost small" onClick={restore}>
            <Undo2 size={14} /> 撤销删除
          </button>
        </div>
      )}
      {invalid && (
        <div className="design-draft-warning" role="alert">
          结束页后仍有其他阶段。请将结束页移至末尾，删除重复的结束页，再保存新版本。
          <button type="button" className="btn small" onClick={() => move(ending, stages.length - 1)}>
            结束页移至末尾
          </button>
        </div>
      )}
      {stages.map((stage, i) => {
        const isEnd = stage.kind === 'ending'
        const title = String(stage.title ?? '')
        const kind = names[String(stage.kind)]
        const update = (patch: Stage) => onChange(stages.map((s, index) => (index === i ? { ...s, ...patch } : s)))
        return (
          <div className="design-version" key={String(stage.id)}>
            <div className="row exp-stage-title">
              <strong>
                {i + 1}. {title || kind}
              </strong>
              {stage.kind === 'trial_block' && (
                <span className="muted">
                  {stage.practice ? '练习' : '正式'} · {stage.randomize === false ? '顺序' : '随机'}
                </span>
              )}
              {isEnd && <span className="muted">结束页</span>}
              <div className="row">
                {!isEnd && i > 0 && stages[i - 1].kind !== 'ending' && (
                  <button type="button" className="btn ghost small" onClick={() => move(i, i - 1)}>
                    上移
                  </button>
                )}
                {!isEnd && i + 1 < stages.length && stages[i + 1].kind !== 'ending' && (
                  <button type="button" className="btn ghost small" onClick={() => move(i, i + 1)}>
                    下移
                  </button>
                )}
                {stages.length > 1 && (
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label={'删除阶段 ' + (i + 1) + ' ' + title}
                    onClick={() => {
                      setRemoved({ stage, index: i })
                      onChange(stages.filter((_, idx) => i !== idx))
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </div>
            </div>
            {stage.kind === 'trial_block' ? (
              <TrialRows stage={stage} update={update} />
            ) : (
              <PageFields stage={stage} update={update} />
            )}
          </div>
        )
      })}
    </section>
  )
}
