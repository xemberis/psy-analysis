import type { Dataset, Project, Version } from './types'

/** An external upload starts a new source even in an older collection dataset. */
export function isExternalBatch(dataset: Dataset, version: Version): boolean {
  const seen = new Set<string>()
  let cursor: Version | undefined = version
  while (cursor && !seen.has(cursor.id)) {
    if (cursor.summary?.kind === 'import') return true
    seen.add(cursor.id)
    const parent: string | undefined = cursor.parent_id
    cursor = parent ? dataset.versions.find((v) => v.id === parent) : undefined
  }
  return false
}

/** The current study belongs to this window. Browsing does not edit research data. */
export function atStudy(project: Project, id: string | null | undefined): Project {
  if (!id || project.active_study_id === id || !project.studies.some((s) => s.id === id)) return project
  return { ...project, active_study_id: id }
}

/** Passive refreshes update research content without moving this window's cursor. */
export function receiveProject(previous: Project | undefined, incoming: Project, passive = false): Project {
  if (!previous) return incoming
  if (incoming.revision < previous.revision) return previous
  if (passive && incoming.revision === previous.revision) return previous
  if (!passive) return incoming
  const activeStudy = incoming.studies.some((s) => s.id === previous.active_study_id)
    ? previous.active_study_id
    : incoming.active_study_id
  return {
    ...incoming,
    active_study_id: activeStudy,
    studies: incoming.studies.map((study) => {
      const prior = previous.studies.find((s) => s.id === study.id)
      if (!prior) return study
      const selected = study.datasets.find((d) => d.id === prior.active_dataset_id)
      return {
        ...study,
        active_dataset_id: selected?.id ?? study.active_dataset_id,
        datasets: study.datasets.map((data) => {
          const old = prior.datasets.find((d) => d.id === data.id)
          return old && data.versions.some((v) => v.id === old.active_version_id)
            ? { ...data, active_version_id: old.active_version_id }
            : data
        }),
      }
    }),
  }
}

export function isEditableTarget(target: EventTarget | null) {
  return target instanceof HTMLElement && !!target.closest('input,textarea,select,[contenteditable="true"]')
}

export function shouldPoll(now: number, last: number, pending: boolean, visible: boolean, failures = 0) {
  const base = visible ? (pending ? 250 : 9000) : pending ? 7000 : 30000
  const delay = failures ? Math.max(1400, base) * 2 ** Math.min(failures, 3) : base
  return now - last >= Math.min(30000, delay)
}
