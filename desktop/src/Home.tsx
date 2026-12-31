import {
  ArrowRight,
  BookOpen,
  CheckCheck,
  Clock3,
  Database,
  FlaskConical,
  FolderOpen,
  Layers3,
  Plus,
  RotateCcw,
} from 'lucide-react'
import QuickAnalysis from './QuickAnalysis'
import LegacyArchive from './LegacyArchive'
import { api, download, json } from './api'
import { useEffect, useState } from 'react'
import type { Project } from './types'
import type { DeskProps, Page, Study } from './types'

type Props = DeskProps & { addStudy?: () => void; selectStudy?: (id: string, page?: Page) => void }

export function relativeTime(value?: string) {
  if (!value) return '尚未记录'
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) return '时间待核对'
  const minutes = Math.max(0, Math.floor((Date.now() - date.getTime()) / 60000))
  if (minutes < 1) return '刚刚'
  if (minutes < 60) return `${minutes} 分钟前`
  if (minutes < 1440) return `${Math.floor(minutes / 60)} 小时前`
  return date.toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' })
}

const statusLabel: Record<string, string> = {
  queued: '等待运行',
  running: '正在计算',
  success: '已完成',
  failed: '运行失败',
  cancelled: '已取消',
  interrupted: '待重新运行',
}

export default function Home(props: Props) {
  const { project, study, dataset, version, navigate, addStudy, selectStudy, notify, openRun } = props
  const [names, setNames] = useState<string[] | null>(null)
  const [saving, setSaving] = useState(false)
  const [search, setSearch] = useState('')
  const [nameRevision, setNameRevision] = useState(-1)
  useEffect(() => {
    const detail = { projectId: project.id, source: 'home-name:' + study.id, dirty: !!names }
    window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail }))
    return () => {
      window.dispatchEvent(new CustomEvent('psy-desk-dirty', { detail: { ...detail, dirty: false } }))
    }
  }, [names, project.id, project.name, study.id, study.name])
  async function rename() {
    if (!names || saving) return
    setSaving(true)
    try {
      if (nameRevision !== project.revision)
        throw new Error('项目已有更新，请取消后重新核对名称。草稿仍然保留。')
      props.update(
        await api<Project>(
          '/projects/' + project.id + '/rename',
          json({
            revision: project.revision,
            project_name: names[0].trim(),
            study_id: study.id,
            study_name: names[1].trim(),
          }),
        ),
      )
      setNames(null)
      notify('名称已更新，已写入论文的文字请自行核对。')
    } catch (error) {
      notify((error as Error).message, 'error')
    } finally {
      setSaving(false)
    }
  }
  const runs = project.studies
    .flatMap((s) => s.runs.map((run) => ({ ...run, studyName: s.name })))
    .sort((a, b) => b.created_at.localeCompare(a.created_at))
  const successful = runs.filter((run) => run.status === 'success')
  const outdated = runs.filter((run) => run.stale).length
  const pending = runs.filter((run) => ['queued', 'running'].includes(run.status)).length
  const cited = new Set(project.paper.refs)
  const outdatedRefs = successful.filter((run) => run.stale && cited.has(run.id))
  const firstReview = outdatedRefs.find((run) => run.study_id === study.id && run.dataset_id === dataset?.id)
  const interrupted = runs.filter((run) => ['interrupted', 'failed', 'cancelled'].includes(run.status))
  const visibleStudies = project.studies.filter((item) =>
    item.name.toLocaleLowerCase().includes(search.toLocaleLowerCase()),
  )
  async function studyBackup() {
    if (
      !window.confirm(
        '备份当前研究的设计、逐行数据和分析记录？不含共用文献、整篇手稿和其他研究。恢复后默认使用关键决策确认模式。',
      )
    )
      return
    try {
      await download(
        '/projects/' + project.id + '/studies/' + study.id + '/backup',
        study.name + '-单项研究.zip',
      )
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }
  const jspsychDesigns = (Array.isArray(study.designs) ? study.designs : []).filter(
    (d) => typeof d === 'object' && d !== null && (d as { engine?: string }).engine === 'jspsych_v8',
  )
  const next = firstReview
    ? {
        title: '核对论文引用的历史结果',
        detail: `「${firstReview.result?.title || firstReview.plan.method}」使用了旧数据。查看原结果后，可载入设置，在当前版本重新分析。`,
        button: '核对分析记录',
        page: 'analysis' as const,
      }
    : !dataset && jspsychDesigns.length > 0
      ? {
          title: '试跑或导出你的行为实验',
          detail: `当前研究已保存 ${jspsychDesigns.length} 个 jsPsych 实验设计，可直接本机试跑、合成干跑或导出离线程序采集数据。`,
          button: '前往实验与采集',
          page: 'design' as const,
        }
    : !dataset
      ? {
          title: '给研究加入第一份数据',
          detail: '导入问卷、实验记录或已有数据，从原始记录开始。',
          button: '导入研究数据',
          page: 'data' as const,
        }
      : !study.runs.some((run) => run.dataset_id === dataset.id && run.status === 'success' && !run.stale)
        ? {
            title: '选择变量，开始分析',
            detail: '选好变量，核对方法与样本。每次分析都会留下独立记录。',
            button: '开始统计分析',
            page: 'analysis' as const,
          }
        : {
            title: '把研究结果写进论文',
            detail: '从已完成的分析中选择结果，核对图表来源，继续你的写作。',
            button: '打开论文工作区',
            page: 'paper' as const,
          }

  return (
    <div className="home-page">
      <header className="page-heading home-heading">
        <div>
          <h1>{project.name}</h1>
          <div className="row">
            <p>当前研究 · {study.name}</p>
            <button
              className="btn ghost small"
              onClick={() => {
                setNameRevision(project.revision)
                setNames([project.name, study.name])
              }}
            >
              修改名称
            </button>
          </div>
        </div>
        <div className="home-date">
          <span>{new Date().toLocaleDateString('zh-CN', { month: 'long', day: 'numeric' })}</span>
          <span>{new Date().toLocaleDateString('zh-CN', { weekday: 'long' })}</span>
        </div>
      </header>

      {names && (
        <form
          className="panel home-rename-form"
          onSubmit={(e) => {
            e.preventDefault()
            void rename()
          }}
        >
          {['项目名称', '研究名称'].map((label, i) => (
            <label className="field" key={label}>
              {label}
              <input
                required
                maxLength={200}
                value={names[i]}
                onChange={(e) => setNames(names.map((n, index) => (i === index ? e.target.value : n)))}
              />
            </label>
          ))}
          <button type="submit" className="btn primary" disabled={saving || names.some((n) => !n.trim())}>
            保存名称
          </button>
          <button type="button" className="btn" disabled={saving} onClick={() => setNames(null)}>
            取消
          </button>
        </form>
      )}
      <section className="continue-panel" aria-label="继续当前研究">
        <div className="continue-copy">
          <span className="overline">
            <span className="status-dot" />
            继续当前研究 · {study.name}
          </span>
          <h2>{next.title}</h2>
          <p>{next.detail}</p>
          <div className="row">
            <button
              className="btn primary"
              onClick={() => (firstReview && openRun ? openRun(firstReview) : navigate(next.page, next.page === 'design' ? 'experiment' : undefined))}
            >
              {next.button}
              <ArrowRight size={17} />
            </button>
            <QuickAnalysis {...props} />
          </div>
        </div>
      </section>

      <LegacyArchive key={study.id} {...props} />
      {outdatedRefs.length > (firstReview ? 1 : 0) && (
        <details className="home-reference-check">
          <summary>论文中有 {outdatedRefs.length} 条引用使用了历史数据，查看来源</summary>
          <div className="activity-list">
            {outdatedRefs.map((run) => {
              const data = project.studies
                .find((s) => s.id === run.study_id)
                ?.datasets.find((d) => d.id === run.dataset_id)
              const n = data?.versions.findIndex((v) => v.id === run.version_id) ?? -1
              return (
                <button
                  className="activity-item"
                  key={run.id}
                  onClick={() => (openRun ? openRun(run) : navigate('analysis'))}
                >
                  <span className="activity-dot warning" />
                  <div>
                    <strong>{run.result?.title || run.plan.method}</strong>
                    <span className="muted">
                      {run.studyName} · {data?.name || '历史数据'}
                      {n >= 0 ? ` · 第 ${n + 1} 版` : ''}
                    </span>
                  </div>
                  <ArrowRight size={15} />
                </button>
              )
            })}
          </div>
        </details>
      )}
      {!!interrupted.length && (
        <section className="resume-strip" aria-label="待恢复的分析">
          <div>
            <RotateCcw size={19} />
            <span>
              <strong>{interrupted.length} 项分析可继续核对</strong>
              <small>已有成功结果保留，可载入原设置后重新运行。</small>
            </span>
          </div>
          <button
            className="btn small"
            onClick={() => (openRun ? openRun(interrupted[0]) : navigate('analysis'))}
          >
            查看待恢复分析
            <ArrowRight size={15} />
          </button>
        </section>
      )}
      <div className="home-metrics" aria-label="项目概况">
        <div>
          <Layers3 size={18} />
          <span>研究</span>
          <strong>{project.studies.length}</strong>
        </div>
        <div>
          <Database size={18} />
          <span>数据集</span>
          <strong>{project.studies.reduce((n, s) => n + s.datasets.length, 0)}</strong>
        </div>
        <div>
          <CheckCheck size={18} />
          <span>成功分析</span>
          <strong>{successful.length}</strong>
        </div>
        <div className={outdated ? 'metric-warning' : ''}>
          <RotateCcw size={18} />
          <span>待复核结果</span>
          <strong>{outdated}</strong>
        </div>
      </div>

      <div className="home-columns">
        <section className="study-section">
          <div className="section-heading">
            <div>
              <h2>{project.studies.length > 1 ? '项目中的研究' : '当前研究资料'}</h2>
            </div>
            {addStudy && (
              <button className="btn ghost small" onClick={addStudy}>
                <Plus size={16} />
                添加研究
              </button>
            )}
          </div>
          {project.studies.length > 4 && (
            <label className="home-study-search">
              <span>查找研究</span>
              <input placeholder="输入研究名称" value={search} onChange={(e) => setSearch(e.target.value)} />
            </label>
          )}
          {project.studies.length > 1 ? (
            <div className="study-list">
              {visibleStudies.map((item: Study) => {
                const active = item.id === study.id
                const current = item.datasets.find((d) => d.id === item.active_dataset_id)
                const currentVersion = current?.versions.find((v) => v.id === current.active_version_id)
                return (
                  <button
                    className={`study-item ${active ? 'selected' : ''}`}
                    key={item.id}
                    onClick={() => selectStudy?.(item.id)}
                    aria-current={active ? 'true' : undefined}
                  >
                    <span className="study-bullet" aria-hidden="true" />
                    <div>
                      <div className="study-item-title">
                        {item.name}
                        {active && <span className="pill subtle">当前</span>}
                      </div>
                      <span className="muted">
                        {item.datasets.length
                          ? `${item.datasets.length} 份数据 · ${currentVersion?.rows ?? 0} 行当前记录`
                          : '尚未添加数据'}
                        <span className="dot-separator">·</span>
                        {item.runs.filter((r) => r.status === 'success').length} 次成功分析
                      </span>
                    </div>
                    <ArrowRight size={17} />
                  </button>
                )
              })}
              {!visibleStudies.length && <p className="muted study-no-results">没有匹配的研究。</p>}
            </div>
          ) : (
            <div className="single-study-details">
              <div>
                <span>当前数据</span>
                <strong>{dataset?.name || '尚未添加数据'}</strong>
              </div>
              <div>
                <span>保留版本</span>
                <strong>{dataset ? dataset.versions.length + ' 个版本' : '原始记录将独立保留'}</strong>
              </div>
              <div>
                <span>结果来源</span>
                <strong>
                  {study.runs.some((run) => run.status === 'success')
                    ? '每次分析独立记录'
                    : '完成分析后可回查'}
                </strong>
              </div>
              <button className="btn ghost small" onClick={() => navigate('data')}>
                查看数据与版本
                <ArrowRight size={15} />
              </button>
            </div>
          )}
          <div className="research-principle">
            <FolderOpen size={17} />
            <p>不同研究独立保存数据与分析，共享文献和论文。</p>
          </div>
          <button className="btn ghost small" onClick={studyBackup}>
            单独备份当前研究
          </button>
        </section>
        <section className="activity-section">
          <div className="section-heading">
            <div>
              <h2>最近的研究记录</h2>
            </div>
            {pending > 0 && <span className="pill busy">{pending} 项进行中</span>}
          </div>
          {runs.length ? (
            <div className="activity-list">
              {runs.slice(0, 5).map((run) => (
                <button
                  className="activity-item"
                  key={run.id}
                  onClick={() => {
                    if (openRun) openRun(run)
                    else navigate('analysis')
                  }}
                >
                  <span
                    className={`activity-dot ${run.stale ? 'warning' : run.status === 'success' ? 'success' : ''}`}
                  />
                  <div>
                    <strong>{run.result?.title || run.plan.method}</strong>
                    <span className="muted">
                      {run.studyName} · {run.stale ? '输入已变更' : statusLabel[run.status] || run.status}
                    </span>
                  </div>
                  <time>{relativeTime(run.created_at)}</time>
                </button>
              ))}
            </div>
          ) : (
            <div className="activity-empty">
              <Clock3 size={25} />
              <h3>研究记录会在这里出现</h3>
              <p>完成第一次分析后，可以随时回看方法、数据版本与结果。</p>
            </div>
          )}
        </section>
      </div>

      <section className="home-shortcuts" aria-label="快速开始">
        <button onClick={() => navigate('literature')}>
          <BookOpen size={20} />
          <div>
            <strong>整理文献与证据</strong>
            <span>把研究问题与来源放在一起</span>
          </div>
          <ArrowRight size={16} />
        </button>
        <button onClick={() => navigate('design')}>
          <FlaskConical size={20} />
          <div>
            <strong>设计问卷或实验</strong>
            <span>保存方案，准备本地采集</span>
          </div>
          <ArrowRight size={16} />
        </button>
        <button onClick={() => navigate('data')}>
          <Database size={20} />
          <div>
            <strong>检查数据与计分</strong>
            <span>
              {version ? `${version.rows} 行 · ${version.columns.length} 个变量` : '预览、清洗并保留原始记录'}
            </span>
          </div>
          <ArrowRight size={16} />
        </button>
      </section>
    </div>
  )
}
