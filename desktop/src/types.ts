export type DesignTask = 'protocol' | 'survey' | 'experiment' | 'receipts'
export type Page = 'home' | 'literature' | 'design' | 'data' | 'analysis' | 'paper'
export type Mode = 'manual' | 'confirm' | 'auto'
export type Cell = number | string | null | boolean
export type Meta = Record<string, unknown>
export interface Version {
  id: string
  parent_id?: string
  asset: string
  created_at: string
  rows: number
  columns: string[]
  rules: Meta
  summary: Meta
  meta?: Meta
}
export interface Dataset {
  id: string
  name: string
  active_version_id: string
  versions: Version[]
  synthetic?: boolean
  collection_engine?: string
  collection_design_id?: string
  source_design_id?: string
}
export interface Plan {
  method: string
  variables: string[]
  groups?: string[]
  options?: Meta
}
export interface ResultTable {
  title: string
  columns: string[]
  rows: Cell[][]
}
export interface RunResult {
  title: string
  n: number
  tables: ResultTable[]
  summary: string
  warnings: string[]
  [key: string]: unknown
}
export interface Run {
  id: string
  study_id: string
  dataset_id: string
  version_id: string
  created_at: string
  plan: Plan
  status: 'queued' | 'running' | 'success' | 'failed' | 'cancelled' | 'interrupted'
  result: RunResult | null
  stale?: boolean
  error?: string
  finished_at?: string
  progress?: string
}
export interface Study {
  id: string
  name: string
  active_dataset_id: string | null
  datasets: Dataset[]
  runs: Run[]
  recipes?: Recipe[]
  [key: string]: unknown
}
export interface Recipe {
  id: string
  name: string
  dataset_id: string
  plan: Plan
  enabled: boolean
  created_at: string
}
export interface ProjectSummary {
  id: string
  name: string
  updated_at: string
}
export interface Project extends ProjectSummary {
  revision: number
  mode: Mode
  active_study_id: string
  studies: Study[]
  paper: { title: string; sections: Record<string, string>; refs: string[]; [key: string]: unknown }
  literature: Meta[]
  [key: string]: unknown
}
export interface DeskProps {
  openRun?: (run: Run) => void
  requestedRun?: { id: string; dataset: string; study: string }
  project: Project
  study: Study
  dataset?: Dataset
  version?: Version
  refresh: () => Promise<void>
  update: (next: Project) => void
  designTask?: DesignTask
  navigate: (page: Page, task?: DesignTask) => void
  notify: (message: string, kind?: 'ok' | 'error') => void
}
