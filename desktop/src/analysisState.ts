import type { Meta, Plan } from './types'

type Field = {
  key: string
  label: string
  type: 'number' | 'json' | 'select'
  default: unknown
  min?: number
  max?: number
  required?: boolean
  choices?: { value: unknown; label: string }[]
}
type Method = {
  id: string
  min_vars: number
  max_vars: number
  group_count: number
  fields: Field[]
  layouts?: Record<'wide' | 'long', { min_vars: number; max_vars: number; group_count: number }>
}

export function layoutOf<T extends Method>(method: T, variables: string[], options: Meta): T {
  if (method.id !== 'mixed_anova') return method
  const specified = options.data_layout ?? 'auto'
  const wide = specified === 'wide' || (specified === 'auto' && variables.length >= 2)
  const limits =
    method.layouts?.[wide ? 'wide' : 'long'] ??
    (wide ? { min_vars: 2, max_vars: 30, group_count: 1 } : { min_vars: 1, max_vars: 1, group_count: 2 })
  return {
    ...method,
    ...limits,
    fields: method.fields.map((field) => (field.key === 'subject' ? { ...field, required: !wide } : field)),
  }
}

export function alignGroups(groups: string[], oldCount: number, newCount: number) {
  if (oldCount === 2 && newCount === 1) return [groups[1] ?? '']
  if (oldCount === 1 && newCount === 2) return ['', groups[0] ?? '']
  return Array.from({ length: newCount }, (_, i) => groups[i] ?? '')
}

export function buildPlan(method: Method, variables: string[], groups: string[], options: Meta): Plan {
  method = layoutOf(method, variables, options)
  if (variables.length < method.min_vars) throw new Error('至少选择 ' + method.min_vars + ' 个分析变量。')
  if (method.max_vars > 0 && variables.length > method.max_vars)
    throw new Error('此方法最多选择 ' + method.max_vars + ' 个分析变量。')
  if (groups.filter(Boolean).length !== method.group_count)
    throw new Error('请选好 ' + method.group_count + ' 个分组变量。')
  if (new Set([...variables, ...groups]).size !== variables.length + groups.length)
    throw new Error('分析变量和分组变量不能重复。')
  const settings: Meta = {}
  for (const field of method.fields) {
    let value = options[field.key] ?? field.default
    if (field.type === 'json') {
      try {
        value = options[field.key] !== undefined && typeof value === 'string' ? JSON.parse(value) : value
      } catch {
        throw new Error(field.label + ' 的格式不正确。')
      }
      if (
        field.required &&
        (value == null || value === '' || (typeof value === 'object' && !Object.keys(value).length))
      )
        throw new Error('请填写' + field.label + '。')
    }
    if (field.type === 'number') {
      if (
        value === '' ||
        value === null ||
        !Number.isFinite(Number(value)) ||
        Number(value) < (field.min ?? -Infinity) ||
        Number(value) > (field.max ?? Infinity)
      )
        throw new Error('请检查' + field.label + '的数值范围。')
      value = Number(value)
    }
    if (
      field.type === 'select' &&
      field.choices?.length &&
      !field.choices.some((choice) => choice.value === value)
    )
      throw new Error('请重新选择' + field.label + '。')
    settings[field.key] = value
  }
  return { method: method.id, variables: [...variables], groups: [...groups], options: settings }
}

export function planIdentity(plan: Plan): string {
  function sort(value: unknown): unknown {
    if (Array.isArray(value)) return value.map(sort)
    if (value && typeof value === 'object')
      return Object.fromEntries(
        Object.entries(value)
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([key, next]) => [key, sort(next)]),
      )
    return value
  }
  return JSON.stringify(sort({ ...plan, groups: plan.groups ?? [], options: plan.options ?? {} }))
}

export function elapsedTime(created: string, now = Date.now()) {
  const parsed = Date.parse(created)
  if (!Number.isFinite(parsed)) return '计时待同步'
  const seconds = Math.max(0, Math.floor((now - parsed) / 1000))
  const minutes = Math.floor(seconds / 60)
  return minutes ? minutes + ' 分 ' + String(seconds % 60).padStart(2, '0') + ' 秒' : seconds + ' 秒'
}
