import { ArrowRight, Sparkles } from 'lucide-react'
import type { Meta, Version } from '../types'

export interface RecommendedAnalysis {
  id: string
  label: string
  role: 'primary' | 'supplementary'
  method: string
  variables: string[]
  groups?: string[]
  options?: Meta
}

export default function ExperimentAnalysisCard({
  version,
  onSelect,
}: {
  version: Version
  onSelect: (rec: RecommendedAnalysis) => void
}) {
  const summary = (version.summary || {}) as Meta
  const contract = summary.design_contract as { recommended_analyses?: RecommendedAnalysis[] } | undefined
  const items = (contract?.recommended_analyses || []).filter((item) =>
    item.variables.every((v) => version.columns.includes(v)),
  )
  if (!items.length) return null
  return (
    <section
      className="exp-analysis-card"
      style={{
        border: '1px solid #b9d7ce',
        background: '#f6fbf9',
        borderRadius: 12,
        padding: '12px 16px',
        marginBottom: 14,
      }}
    >
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <Sparkles size={15} />
          来自《{String(summary.design_title || '行为实验')}》的建议分析套餐
        </strong>
        <span className="muted" style={{ fontSize: 12 }}>
          点击载入设置，经你核对后点「确认并运行」
        </span>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 10 }}>
        {items.map((item) => (
          <div
            key={item.id}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
              flexWrap: 'wrap',
              padding: '8px 12px',
              background: '#fff',
              border: '1px solid #d9e4df',
              borderRadius: 9,
            }}
          >
            <div>
              <span className="pill subtle" style={{ marginRight: 8 }}>
                {item.role === 'primary' ? '主分析' : '补充分析'}
              </span>
              <strong>{item.label}</strong>
              <span className="muted" style={{ marginLeft: 8, fontSize: 12 }}>
                {item.variables.join(' vs ')}
              </span>
            </div>
            <button type="button" className="btn small primary" onClick={() => onSelect(item)}>
              载入设置并核对
              <ArrowRight size={14} />
            </button>
          </div>
        ))}
      </div>
    </section>
  )
}
