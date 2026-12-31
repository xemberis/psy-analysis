/**
 * Cross-language deterministic PRNG & schedule generators for all jsPsych 8 paradigms.
 * Must stay bit-for-bit identical to src/desk/experiment/stroop.py & paradigms.py.
 */

export interface StroopColor {
  id: string
  label: string
  hex: string
  key: string
}

export interface CustomStimulusItem {
  id: string
  word: string
  condition: string
  item_type?: 'old' | 'new'
  correct_key?: string | null
  color_hex?: string
}

export interface StroopDesignConfig {
  id: string
  version: string
  kind: 'experiment' | 'bundle'
  engine: 'jspsych_v8'
  paradigm: 'stroop' | 'flanker' | 'go_nogo' | 'n_back' | 'recognition' | 'custom_blocks' | 'bundle'
  spec_version?: number
  title: string
  instructions: string
  created_at?: string
  colors?: StroopColor[]
  canvas_theme?: 'dark' | 'light'
  congruent_ratio?: number
  practice_trials?: number
  formal_trials?: number
  blocks?: number
  fixation_ms?: number
  timeout_ms?: number
  iti_min_ms?: number
  iti_max_ms?: number
  practice_feedback?: boolean
  show_key_hints?: 'always' | 'practice_only' | 'none'
  no_immediate_repeat?: boolean
  allow_custom_pid?: boolean
  custom_stimuli?: CustomStimulusItem[]
  // Flanker
  left_key?: string
  right_key?: string
  include_neutral?: boolean
  // Go/No-Go
  go_stimulus?: string
  nogo_stimulus?: string
  go_key?: string
  go_ratio?: number
  // N-back
  n_level?: number
  letters?: string[]
  target_ratio?: number
  target_key?: string
  nontarget_key?: string | null
  stimulus_ms?: number
  // Recognition
  old_key?: string
  new_key?: string
  study_duration_ms?: number
  // Custom blocks (Phase 3)
  stages?: Record<string, unknown>[]
  // Bundle
  survey_design_id?: string
  experiment_design_id?: string
  survey_title?: string
  experiment_title?: string
  survey_design?: {
    id: string
    version: string
    title: string
    instructions: string
    items: { id: string; text: string; min: number; max: number; reverse?: boolean; dimension?: string }[]
  }
  experiment_design?: StroopDesignConfig
  randomization?: { mode: string; no_immediate_repeat?: boolean }
  protocol_id?: string | null
  design_contract?: Record<string, unknown>
}

export interface ScheduledStroopTrial {
  trial_id: string
  trial_index: number
  block: number
  practice: boolean
  phase?: string
  stage_id?: string
  stimulus_id: string
  word_id?: string
  word_label: string
  display_text?: string
  color_id?: string
  color_label: string
  color_hex: string
  condition: string
  congruency: string
  is_target?: boolean
  correct_response: string | null
  iti_ms: number
  timeout_ms?: number
  fixation_ms?: number
}

export interface StroopTrialRecord {
  trial_id: string
  trial_index: number
  block: number
  practice: boolean
  stimulus_id: string
  response: string | null
  rt_ms: number | null
}

export interface StageEvent {
  stage_id: string
  kind: string
  after_trials: number
  answers: Record<string, number>
}

export interface StroopReceiptV2 {
  stage_events?: StageEvent[]
  schema: 'psy-local-v2'
  engine: 'jspsych_v8'
  paradigm: string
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
  pilot?: boolean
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

export const DEFAULT_RECOGNITION_WORDS: CustomStimulusItem[] = [
  { id: 'rec_01', word: '山峰', item_type: 'old', condition: '中性' },
  { id: 'rec_02', word: '书桌', item_type: 'old', condition: '中性' },
  { id: 'rec_03', word: '晨雾', item_type: 'old', condition: '中性' },
  { id: 'rec_04', word: '钟表', item_type: 'old', condition: '中性' },
  { id: 'rec_05', word: '河流', item_type: 'old', condition: '中性' },
  { id: 'rec_06', word: '窗户', item_type: 'old', condition: '中性' },
  { id: 'rec_07', word: '雨伞', item_type: 'old', condition: '中性' },
  { id: 'rec_08', word: '街道', item_type: 'old', condition: '中性' },
  { id: 'rec_09', word: '森林', item_type: 'old', condition: '中性' },
  { id: 'rec_10', word: '灯塔', item_type: 'old', condition: '中性' },
  { id: 'rec_11', word: '火车', item_type: 'old', condition: '中性' },
  { id: 'rec_12', word: '茶杯', item_type: 'old', condition: '中性' },
  { id: 'rec_13', word: '桥梁', item_type: 'new', condition: '中性' },
  { id: 'rec_14', word: '信封', item_type: 'new', condition: '中性' },
  { id: 'rec_15', word: '海浪', item_type: 'new', condition: '中性' },
  { id: 'rec_16', word: '铅笔', item_type: 'new', condition: '中性' },
  { id: 'rec_17', word: '云朵', item_type: 'new', condition: '中性' },
  { id: 'rec_18', word: '钥匙', item_type: 'new', condition: '中性' },
  { id: 'rec_19', word: '花园', item_type: 'new', condition: '中性' },
  { id: 'rec_20', word: '台阶', item_type: 'new', condition: '中性' },
  { id: 'rec_21', word: '微风', item_type: 'new', condition: '中性' },
  { id: 'rec_22', word: '地图', item_type: 'new', condition: '中性' },
  { id: 'rec_23', word: '月光', item_type: 'new', condition: '中性' },
  { id: 'rec_24', word: '背包', item_type: 'new', condition: '中性' },
]

export function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = ((t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t) >>> 0
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function shuffle<T>(items: T[], rng: () => number): T[] {
  const arr = items.slice()
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    const tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
  }
  return arr
}

function sampleIti(design: StroopDesignConfig, rng: () => number): number {
  const lo = design.iti_min_ms ?? 500
  const hi = design.iti_max_ms ?? 800
  const span = hi - lo + 1
  return span <= 1 ? lo : lo + Math.floor(rng() * span)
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

function finishNoRepeat(
  pairs: [StroopColor, StroopColor][],
  congruent: [StroopColor, StroopColor][],
  incongruent: [StroopColor, StroopColor][],
  rng: () => number,
) {
  for (let pass = 0; pass < 6; pass++) {
    if (!pairs.some((p, i) => i > 0 && conflicts(pairs[i - 1], p))) return pairs
    pairs = repairNoRepeat(shuffle(pairs, rng))
  }
  const counts = new Map<string, number>()
  const key = ([w, c]: [StroopColor, StroopColor]) => w.id + ':' + c.id
  const count = (p: [StroopColor, StroopColor]) => counts.get(key(p)) || 0
  for (const p of pairs) counts.set(key(p), count(p) + 1)
  for (let i = 1; i < pairs.length; i++) {
    if (!conflicts(pairs[i - 1], pairs[i])) continue
    const current = pairs[i]
    counts.set(key(current), count(current) - 1)
    const pool = current[0].id === current[1].id ? congruent : incongruent
    const candidates = shuffle(pool.filter((p) => !conflicts(pairs[i - 1], p)), rng)
    const chosen = candidates.reduce((a, b) => count(b) < count(a) ? b : a)
    counts.set(key(chosen), count(chosen) + 1)
    pairs[i] = chosen
  }
  return pairs
}

function sampleBalanced<T>(pool: T[], count: number, rng: () => number): T[] {
  if (count <= 0 || pool.length === 0) return []
  const full = Math.floor(count / pool.length)
  const rem = count % pool.length
  const picked: T[] = []
  for (let k = 0; k < full; k++) picked.push(...pool)
  if (rem > 0) picked.push(...shuffle(pool, rng).slice(0, rem))
  return picked
}

export function generateStroopSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const colors = design.colors || []
  const practiceN = quickPilot ? Math.min(4, design.practice_trials ?? 16) : (design.practice_trials ?? 16)
  const formalN = quickPilot ? Math.min(8, design.formal_trials ?? 160) : (design.formal_trials ?? 160)
  const blocks = quickPilot ? 1 : (design.blocks ?? 4)

  if (design.custom_stimuli && design.custom_stimuli.length > 0) {
    const stimuli = design.custom_stimuli
    const buildSeq = (count: number, block: number, practice: boolean, startIdx: number): ScheduledStroopTrial[] => {
      const picked = shuffle(sampleBalanced(stimuli, count, rng), rng)
      return picked.map((st, offset) => {
        let ink = colors[Math.floor(rng() * colors.length)]
        if (st.color_hex) {
          const matched = colors.find((c) => c.hex === st.color_hex)
          if (matched) ink = matched
        }
        const pad = String(offset + 1).padStart(3, '0')
        return {
          trial_id: practice ? `P${pad}` : `B${block}_T${pad}`,
          trial_index: startIdx + offset,
          block,
          practice,
          phase: practice ? 'practice' : 'formal',
          stimulus_id: `${st.id}__c_${ink.id}`,
          word_id: st.id,
          word_label: st.word,
          display_text: st.word,
          color_id: ink.id,
          color_label: ink.label,
          color_hex: st.color_hex || ink.hex,
          condition: st.condition,
          congruency: st.condition,
          correct_response: st.correct_key || ink.key,
          iti_ms: sampleIti(design, rng),
        }
      })
    }
    const schedule: ScheduledStroopTrial[] = []
    if (practiceN > 0) schedule.push(...buildSeq(practiceN, 0, true, schedule.length))
    const base = Math.floor(formalN / blocks)
    const rem = formalN % blocks
    for (let b = 1; b <= blocks; b++) {
      schedule.push(...buildSeq(base + (b <= rem ? 1 : 0), b, false, schedule.length))
    }
    return schedule
  }

  const buildBlock = (count: number, block: number, practice: boolean, startIdx: number): ScheduledStroopTrial[] => {
    const congruentPool: [StroopColor, StroopColor][] = colors.map((c) => [c, c])
    const incongruentPool: [StroopColor, StroopColor][] = []
    for (const w of colors) {
      for (const ink of colors) {
        if (w.id !== ink.id) incongruentPool.push([w, ink])
      }
    }
    let nCong = Math.floor(count * (design.congruent_ratio ?? 0.5) + 0.5)
    nCong = Math.max(0, Math.min(count, nCong))
    if ((design.spec_version ?? 1) >= 2 && count >= 2) nCong = Math.max(1, Math.min(count - 1, nCong))
    const nIncong = count - nCong
    let pairs = shuffle(
      [...sampleBalanced(congruentPool, nCong, rng), ...sampleBalanced(incongruentPool, nIncong, rng)],
      rng,
    )
    if (design.no_immediate_repeat && colors.length >= 3) {
      pairs = repairNoRepeat(pairs)
      if ((design.spec_version ?? 1) >= 2) pairs = finishNoRepeat(pairs, congruentPool, incongruentPool, rng)
    }
    return pairs.map(([word, ink], offset) => {
      const isCong = word.id === ink.id
      const pad = String(offset + 1).padStart(3, '0')
      return {
        trial_id: practice ? `P${pad}` : `B${block}_T${pad}`,
        trial_index: startIdx + offset,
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
        iti_ms: sampleIti(design, rng),
      }
    })
  }

  const schedule: ScheduledStroopTrial[] = []
  if (practiceN > 0) schedule.push(...buildBlock(practiceN, 0, true, schedule.length))
  const base = Math.floor(formalN / blocks)
  const rem = formalN % blocks
  for (let b = 1; b <= blocks; b++) {
    schedule.push(...buildBlock(base + (b <= rem ? 1 : 0), b, false, schedule.length))
  }
  return schedule
}

export function generateFlankerSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const practiceN = quickPilot ? Math.min(4, design.practice_trials ?? 12) : (design.practice_trials ?? 12)
  const formalN = quickPilot ? Math.min(8, design.formal_trials ?? 96) : (design.formal_trials ?? 96)
  const blocks = quickPilot ? 1 : (design.blocks ?? 2)
  const leftKey = design.left_key || 'f'
  const rightKey = design.right_key || 'j'
  const includeNeutral = Boolean(design.include_neutral)
  const ink = design.canvas_theme === 'light' ? '#173b38' : '#edf2f0'

  type Item = [string, string, string, string, string]
  const congPool: Item[] = [
    ['flk_cl', '<<<<<', '一致', 'congruent', leftKey],
    ['flk_cr', '>>>>>', '一致', 'congruent', rightKey],
  ]
  const incongPool: Item[] = [
    ['flk_il', '>><>>', '不一致', 'incongruent', leftKey],
    ['flk_ir', '<<><<', '不一致', 'incongruent', rightKey],
  ]
  const neutPool: Item[] = [
    ['flk_nl', '--<--', '中性', 'neutral', leftKey],
    ['flk_nr', '-->--', '中性', 'neutral', rightKey],
  ]

  const buildBlock = (count: number, block: number, practice: boolean, startIdx: number): ScheduledStroopTrial[] => {
    let nCong: number
    let nIncong: number
    let nNeut: number
    if ((design.spec_version ?? 1) >= 2) {
      nNeut = includeNeutral && count >= 3 ? Math.floor(count / 3 + 0.5) : 0
      const directional = count - nNeut
      nCong = Math.floor(directional * (design.congruent_ratio ?? 0.5) + 0.5)
      if (directional >= 2) nCong = Math.max(1, Math.min(directional - 1, nCong))
      nIncong = directional - nCong
    } else if (includeNeutral) {
      nCong = Math.floor(count / 3 + 0.5)
      nIncong = Math.floor(count / 3 + 0.5)
      nNeut = Math.max(0, count - nCong - nIncong)
    } else {
      nCong = Math.floor(count * (design.congruent_ratio ?? 0.5) + 0.5)
      nIncong = count - nCong
      nNeut = 0
    }
    const items = shuffle(
      [
        ...sampleBalanced(congPool, nCong, rng),
        ...sampleBalanced(incongPool, nIncong, rng),
        ...sampleBalanced(neutPool, nNeut, rng),
      ],
      rng,
    )
    return items.map(([sid, text, cond, cong, key], offset) => {
      const pad = String(offset + 1).padStart(3, '0')
      return {
        trial_id: practice ? `P${pad}` : `B${block}_T${pad}`,
        trial_index: startIdx + offset,
        block,
        practice,
        phase: practice ? 'practice' : 'formal',
        stimulus_id: sid,
        word_label: text,
        display_text: text,
        color_label: '默认',
        color_hex: ink,
        condition: cond,
        congruency: cong,
        correct_response: key,
        iti_ms: sampleIti(design, rng),
      }
    })
  }

  const schedule: ScheduledStroopTrial[] = []
  if (practiceN > 0) schedule.push(...buildBlock(practiceN, 0, true, schedule.length))
  const base = Math.floor(formalN / blocks)
  const rem = formalN % blocks
  for (let b = 1; b <= blocks; b++) {
    schedule.push(...buildBlock(base + (b <= rem ? 1 : 0), b, false, schedule.length))
  }
  return schedule
}

export function generateGoNoGoSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const practiceN = quickPilot ? Math.min(4, design.practice_trials ?? 12) : (design.practice_trials ?? 12)
  const formalN = quickPilot ? Math.min(8, design.formal_trials ?? 80) : (design.formal_trials ?? 80)
  const blocks = quickPilot ? 1 : (design.blocks ?? 2)
  const goStim = design.go_stimulus || '●'
  const nogoStim = design.nogo_stimulus || '▲'
  const goKey = design.go_key || 'j'
  const goHex = design.canvas_theme === 'light' ? '#126e5c' : '#4cd964'
  const nogoHex = design.canvas_theme === 'light' ? '#b53420' : '#ff5c5c'

  const buildBlock = (count: number, block: number, practice: boolean, startIdx: number): ScheduledStroopTrial[] => {
    let nGo = Math.floor(count * (design.go_ratio ?? 0.75) + 0.5)
    nGo = count >= 2 ? Math.max(1, Math.min(count - 1, nGo)) : count
    const nNogo = count - nGo
    const items = shuffle([...Array(nGo).fill('go'), ...Array(nNogo).fill('nogo')], rng)
    return items.map((kind, offset) => {
      const isGo = kind === 'go'
      const pad = String(offset + 1).padStart(3, '0')
      return {
        trial_id: practice ? `P${pad}` : `B${block}_T${pad}`,
        trial_index: startIdx + offset,
        block,
        practice,
        phase: practice ? 'practice' : 'formal',
        stimulus_id: isGo ? 'gng_go' : 'gng_nogo',
        word_label: isGo ? goStim : nogoStim,
        display_text: isGo ? goStim : nogoStim,
        color_label: isGo ? 'Go' : 'No-Go',
        color_hex: isGo ? goHex : nogoHex,
        condition: isGo ? 'Go' : 'No-Go',
        congruency: isGo ? 'target' : 'nontarget',
        is_target: isGo,
        correct_response: isGo ? goKey : null,
        iti_ms: sampleIti(design, rng),
      }
    })
  }

  const schedule: ScheduledStroopTrial[] = []
  if (practiceN > 0) schedule.push(...buildBlock(practiceN, 0, true, schedule.length))
  const base = Math.floor(formalN / blocks)
  const rem = formalN % blocks
  for (let b = 1; b <= blocks; b++) {
    schedule.push(...buildBlock(base + (b <= rem ? 1 : 0), b, false, schedule.length))
  }
  return schedule
}

export function generateNBackSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const nLevel = design.n_level ?? 2
  const letters = design.letters || ['B', 'C', 'D', 'F', 'G', 'H', 'J', 'K']
  const targetKey = design.target_key || 'j'
  const nontargetKey = design.nontarget_key ?? null
  const practiceN = quickPilot ? Math.min(6, design.practice_trials ?? 12) : (design.practice_trials ?? 12)
  const formalN = quickPilot ? Math.min(10, design.formal_trials ?? 60) : (design.formal_trials ?? 60)
  const blocks = quickPilot ? 1 : (design.blocks ?? 2)
  const ink = design.canvas_theme === 'light' ? '#173b38' : '#edf2f0'

  const buildBlock = (count: number, block: number, practice: boolean, startIdx: number): ScheduledStroopTrial[] => {
    const eligible = Math.max(0, count - nLevel)
    let nTargets = Math.floor(eligible * (design.target_ratio ?? 0.3) + 0.5)
    nTargets = Math.max(0, Math.min(eligible, nTargets))
    const current = (design.spec_version ?? 1) >= 2
    if (current && eligible >= 2) nTargets = Math.max(1, nTargets)
    const flags = [
      ...Array(current ? Math.min(count, nLevel) : nLevel).fill(false),
      ...shuffle([...Array(nTargets).fill(true), ...Array(eligible - nTargets).fill(false)], rng),
    ]
    const seq: string[] = []
    return flags.map((isTarget, offset) => {
      let letter: string
      if (isTarget && offset >= nLevel) {
        letter = seq[offset - nLevel]
      } else {
        const forbidden = offset >= nLevel ? seq[offset - nLevel] : null
        const choices = letters.filter((ch) => ch !== forbidden)
        const pool = choices.length ? choices : letters
        letter = pool[Math.floor(rng() * pool.length)]
      }
      seq.push(letter)
      const pad = String(offset + 1).padStart(3, '0')
      return {
        trial_id: practice ? `P${pad}` : `B${block}_T${pad}`,
        trial_index: startIdx + offset,
        block,
        practice,
        phase: practice ? 'practice' : 'formal',
        stimulus_id: `nb${nLevel}_${letter}_${isTarget ? 'T' : 'N'}`,
        word_label: letter,
        display_text: letter,
        color_label: '默认',
        color_hex: ink,
        condition: isTarget ? '目标' : '非目标',
        congruency: isTarget ? 'target' : 'nontarget',
        is_target: isTarget,
        correct_response: isTarget ? targetKey : nontargetKey,
        iti_ms: sampleIti(design, rng),
      }
    })
  }

  const schedule: ScheduledStroopTrial[] = []
  if (practiceN > 0) schedule.push(...buildBlock(practiceN, 0, true, schedule.length))
  const base = Math.floor(formalN / blocks)
  const rem = formalN % blocks
  for (let b = 1; b <= blocks; b++) {
    schedule.push(...buildBlock(base + (b <= rem ? 1 : 0), b, false, schedule.length))
  }
  return schedule
}

export function generateRecognitionSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const items = design.custom_stimuli?.length ? design.custom_stimuli : DEFAULT_RECOGNITION_WORDS
  let oldItems = items.filter((x) => x.item_type === 'old')
  let newItems = items.filter((x) => x.item_type === 'new')
  if (quickPilot) {
    oldItems = oldItems.slice(0, 4)
    newItems = newItems.slice(0, 4)
  }
  const ink = design.canvas_theme === 'light' ? '#173b38' : '#edf2f0'
  const oldKey = design.old_key || 'f'
  const newKey = design.new_key || 'j'

  const studyOrder = shuffle(oldItems, rng)
  const testOrder = shuffle([...oldItems, ...newItems], rng)
  const schedule: ScheduledStroopTrial[] = []

  studyOrder.forEach((item, offset) => {
    schedule.push({
      trial_id: `S${String(offset + 1).padStart(3, '0')}`,
      trial_index: schedule.length,
      block: 0,
      practice: true,
      phase: 'study',
      stimulus_id: `study_${item.id}`,
      word_label: item.word,
      display_text: item.word,
      color_label: '学习',
      color_hex: ink,
      condition: item.condition || '学习',
      congruency: 'study',
      is_target: true,
      correct_response: null,
      iti_ms: sampleIti(design, rng),
    })
  })

  testOrder.forEach((item, offset) => {
    const isOld = item.item_type === 'old'
    schedule.push({
      trial_id: `T${String(offset + 1).padStart(3, '0')}`,
      trial_index: schedule.length,
      block: 1,
      practice: false,
      phase: 'test',
      stimulus_id: `test_${item.id}`,
      word_label: item.word,
      display_text: item.word,
      color_label: isOld ? '旧词' : '新词',
      color_hex: ink,
      condition: isOld ? '旧词' : '新词',
      congruency: isOld ? 'target' : 'nontarget',
      is_target: isOld,
      correct_response: isOld ? oldKey : newKey,
      iti_ms: sampleIti(design, rng),
    })
  })
  return schedule
}

export function generateCustomBlocksSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  const rng = mulberry32(seed)
  const stages = (design.stages || []) as {
    id: string
    kind: string
    title?: string
    practice?: boolean
    randomize?: boolean
    repetitions?: number
    fixation_ms?: number
    timeout_ms?: number
    iti_ms?: number
    trials?: { id?: string; stimulus: string; condition: string; correct_key?: string | null; color_hex?: string }[]
  }[]
  const ink = design.canvas_theme === 'light' ? '#173b38' : '#edf2f0'
  const schedule: ScheduledStroopTrial[] = []
  let blockNo = 0

  for (const stage of stages) {
    if (stage.kind !== 'trial_block') continue
    blockNo++
    const isPractice = Boolean(stage.practice)
    const reps = quickPilot ? 1 : Math.max(1, stage.repetitions || 1)
    const rawTrials = stage.trials || []
    let expanded: typeof rawTrials = []
    for (let r = 0; r < reps; r++) expanded.push(...rawTrials)
    if (stage.randomize !== false) expanded = shuffle(expanded, rng)
    if (quickPilot) expanded = expanded.slice(0, 6)

    expanded.forEach((tr, offset) => {
      const pad = String(offset + 1).padStart(3, '0')
      schedule.push({
        trial_id: isPractice ? `P${blockNo}_${pad}` : `B${blockNo}_T${pad}`,
        trial_index: schedule.length,
        stage_id: stage.id,
        block: isPractice ? 0 : blockNo,
        practice: isPractice,
        phase: isPractice ? 'practice' : 'formal',
        stimulus_id: tr.id || `cb_${blockNo}_${offset + 1}`,
        word_label: tr.stimulus,
        display_text: tr.stimulus,
        color_label: '自定义',
        color_hex: tr.color_hex || ink,
        condition: tr.condition,
        congruency: tr.condition,
        correct_response: tr.correct_key ?? null,
        iti_ms: stage.iti_ms ?? design.iti_min_ms ?? 500,
        timeout_ms: stage.timeout_ms ?? design.timeout_ms ?? 2000,
        fixation_ms: stage.fixation_ms ?? design.fixation_ms ?? 500,
      })
    })
  }
  return schedule
}

export function generateExperimentSchedule(
  design: StroopDesignConfig,
  seed: number,
  quickPilot = false,
): ScheduledStroopTrial[] {
  switch (design.paradigm) {
    case 'stroop':
      return generateStroopSchedule(design, seed, quickPilot)
    case 'flanker':
      return generateFlankerSchedule(design, seed, quickPilot)
    case 'go_nogo':
      return generateGoNoGoSchedule(design, seed, quickPilot)
    case 'n_back':
      return generateNBackSchedule(design, seed, quickPilot)
    case 'recognition':
      return generateRecognitionSchedule(design, seed, quickPilot)
    case 'custom_blocks':
      return generateCustomBlocksSchedule(design, seed, quickPilot)
    default:
      return generateStroopSchedule(design, seed, quickPilot)
  }
}
