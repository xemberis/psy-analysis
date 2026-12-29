/**
 * Cross-language deterministic PRNG & Stroop schedule generator.
 * Must stay bit-for-bit identical to src/desk/experiment/stroop.py.
 */

export interface StroopColor {
  id: string
  label: string
  hex: string
  key: string
}

export interface StroopDesignConfig {
  id: string
  version: string
  kind: 'experiment'
  engine: 'jspsych_v8'
  paradigm: 'stroop'
  spec_version: number
  title: string
  instructions: string
  created_at?: string
  colors: StroopColor[]
  canvas_theme: 'dark' | 'light'
  congruent_ratio: number
  practice_trials: number
  formal_trials: number
  blocks: number
  fixation_ms: number
  timeout_ms: number
  iti_min_ms: number
  iti_max_ms: number
  practice_feedback: boolean
  show_key_hints: 'always' | 'practice_only' | 'none'
  no_immediate_repeat: boolean
  allow_custom_pid: boolean
  randomization?: { mode: string; no_immediate_repeat: boolean }
  protocol_id?: string | null
  design_contract?: Record<string, unknown>
}

export interface ScheduledStroopTrial {
  trial_id: string
  trial_index: number
  block: number
  practice: boolean
  stimulus_id: string
  word_id: string
  word_label: string
  color_id: string
  color_label: string
  color_hex: string
  condition: '一致' | '不一致'
  congruency: 'congruent' | 'incongruent'
  correct_response: string
  iti_ms: number
}

export interface StroopTrialRecord {
  trial_id: string
  trial_index: number
  block: number
  practice: boolean
  stimulus_id: string
  response: string | null
  rt_ms: number
}

export interface StroopReceiptV2 {
  schema: 'psy-local-v2'
  engine: 'jspsych_v8'
  paradigm: 'stroop'
  project_id: string
  study_id: string
  design_id: string
  design_version: string
  participant_id: string
  receipt_id: string
  record_revision: number
  status: 'completed' | 'interrupted'
  seed: number
  duration_ms: number
  quick_pilot?: boolean
  synthetic?: boolean
  runtime_meta: {
    jspsych_version: string
    blur_count: number
    visibility_hidden_count: number
    estimated_fps: number | null
  }
  started_at: string
  exported_at: string
  trials: StroopTrialRecord[]
}

export function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = ((t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t) >>> 0
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function shuffle<T>(items: T[], rng: () => number): T[] {
  const arr = items.slice()
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    const tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
  }
  return arr
}

function conflicts(a: [StroopColor, StroopColor], b: [StroopColor, StroopColor]): boolean {
  return a[0].id === b[0].id || a[1].id === b[1].id
}

function repairNoRepeat(seq: [StroopColor, StroopColor][]): [StroopColor, StroopColor][] {
  const arr = seq.slice()
  const n = arr.length
  for (let pass = 0; pass < 8; pass++) {
    let changed = false
    for (let i = 1; i < n; i++) {
      if (!conflicts(arr[i - 1], arr[i])) continue
      const candidates: number[] = []
      for (let j = i + 1; j < n; j++) candidates.push(j)
      for (let j = 0; j < Math.max(0, i - 1); j++) candidates.push(j)
      for (const j of candidates) {
        const ai = arr[i]
        const aj = arr[j]
        if (conflicts(arr[i - 1], aj)) continue
        if (i + 1 < n && j !== i + 1 && conflicts(aj, arr[i + 1])) continue
        if (j > 0 && j - 1 !== i && conflicts(arr[j - 1], ai)) continue
        if (j + 1 < n && j + 1 !== i && conflicts(ai, arr[j + 1])) continue
        arr[i] = aj
        arr[j] = ai
        changed = true
        break
      }
    }
    if (!changed) break
  }
  return arr
}

function sampleBalancedPairs(
  pool: [StroopColor, StroopColor][],
  count: number,
  rng: () => number,
): [StroopColor, StroopColor][] {
  if (count <= 0 || pool.length === 0) return []
  const full = Math.floor(count / pool.length)
  const rem = count % pool.length
  const picked: [StroopColor, StroopColor][] = []
  for (let k = 0; k < full; k++) picked.push(...pool)
  if (rem > 0) picked.push(...shuffle(pool, rng).slice(0, rem))
  return picked
}

function buildBlock(
  design: StroopDesignConfig,
  count: number,
  block: number,
  practice: boolean,
  rng: () => number,
  startIndex: number,
): ScheduledStroopTrial[] {
  const colors = design.colors
  const congruentPool: [StroopColor, StroopColor][] = colors.map((c) => [c, c])
  const incongruentPool: [StroopColor, StroopColor][] = []
  for (const w of colors) {
    for (const ink of colors) {
      if (w.id !== ink.id) incongruentPool.push([w, ink])
    }
  }
  let nCong = Math.floor(count * design.congruent_ratio + 0.5)
  nCong = Math.max(0, Math.min(count, nCong))
  const nIncong = count - nCong

  let pairs = [
    ...sampleBalancedPairs(congruentPool, nCong, rng),
    ...sampleBalancedPairs(incongruentPool, nIncong, rng),
  ]
  pairs = shuffle(pairs, rng)
  if (design.no_immediate_repeat && colors.length >= 3) {
    pairs = repairNoRepeat(pairs)
  }

  const itiMin = design.iti_min_ms
  const itiMax = design.iti_max_ms
  const span = itiMax - itiMin + 1
  return pairs.map(([word, ink], offset) => {
    const itiMs = span <= 1 ? itiMin : itiMin + Math.floor(rng() * span)
    const isCong = word.id === ink.id
    const pad = String(offset + 1).padStart(3, '0')
    const trialId = practice ? `P${pad}` : `B${block}_T${pad}`
    return {
      trial_id: trialId,
      trial_index: startIndex + offset,
      block,
      practice,
      stimulus_id: `w_${word.id}__c_${ink.id}`,
      word_id: word.id,
      word_label: word.label,
      color_id: ink.id,
      color_label: ink.label,
      color_hex: ink.hex,
      condition: isCong ? '一致' : '不一致',
      congruency: isCong ? 'congruent' : 'incongruent',
      correct_response: ink.key,
      iti_ms: itiMs,
    }
  })
}

export function generateStroopSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const practiceN = quickPilot ? Math.min(4, design.practice_trials) : design.practice_trials
  const formalN = quickPilot ? Math.min(8, design.formal_trials) : design.formal_trials
  const blocks = quickPilot ? 1 : design.blocks

  const schedule: ScheduledStroopTrial[] = []
  if (practiceN > 0) {
    schedule.push(...buildBlock(design, practiceN, 0, true, rng, schedule.length))
  }
  const base = Math.floor(formalN / blocks)
  const rem = formalN % blocks
  for (let b = 1; b <= blocks; b++) {
    const blockCount = base + (b <= rem ? 1 : 0)
    schedule.push(...buildBlock(design, blockCount, b, false, rng, schedule.length))
  }
  return schedule
}
