import { useMemo, useRef } from 'react'
import { Download } from 'lucide-react'
import type { PathEdge } from '../../api/types'
import { useDebuggerStore } from '../../state/session'

interface CircuitDiagramProps {
  edges: PathEdge[]
  title?: string
}

export function CircuitDiagram({ edges, title = 'Discovered Causal Circuit Graph' }: CircuitDiagramProps) {
  const svgRef = useRef<SVGSVGElement | null>(null)
  const { selectNode, setActiveTab } = useDebuggerStore()

  const layout = useMemo(() => {
    const kept = edges.slice(0, 14)
    const nodesSet = new Set<string>()
    for (const e of kept) {
      nodesSet.add(e.source)
      nodesSet.add(e.target)
    }
    const getLayer = (id: string) => {
      if (id === 'logits') return 999
      const m = /^blocks\.(\d+)\./.exec(id)
      return m ? Number(m[1]) : -1
    }
    const byLayer = new Map<number, string[]>()
    for (const id of nodesSet) {
      const l = getLayer(id)
      const list = byLayer.get(l) ?? []
      list.push(id)
      byLayer.set(l, list)
    }
    const layerKeys = Array.from(byLayer.keys()).sort((a, b) => a - b)
    const width = 760
    const height = 270
    const padX = 76
    const colSpan = Math.max(1, layerKeys.length - 1)
    const pos = new Map<string, { x: number; y: number; layer: number }>()

    layerKeys.forEach((lk, ci) => {
      const list = (byLayer.get(lk) ?? []).sort()
      const x = layerKeys.length === 1 ? width / 2 : padX + (ci / colSpan) * (width - 2 * padX)
      const rowGap = height / (list.length + 1)
      list.forEach((id, ri) => {
        pos.set(id, { x, y: rowGap * (ri + 1), layer: lk })
      })
    })
    const maxAbs = Math.max(0.01, ...kept.map((e) => Math.abs(e.effect)))
    return { kept, pos, width, height, maxAbs }
  }, [edges])

  const downloadSvg = () => {
    if (!svgRef.current) return
    const xml = new XMLSerializer().serializeToString(svgRef.current)
    const blob = new Blob([xml], { type: 'image/svg+xml' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'rexdbg_circuit_diagram.svg'
    a.click()
    URL.revokeObjectURL(url)
  }

  if (!edges.length) return null

  return (
    <div className="cockpit-card studio-panel" data-testid="circuit-diagram-svg">
      <div className="studio-panel-head">
        <strong>{title}</strong>
        <button style={{ fontSize: 10, padding: '2px 8px' }} onClick={downloadSvg}>
          <Download size={10} /> SVG
        </button>
      </div>
      <div style={{ width: '100%', overflowX: 'auto' }}>
        <svg ref={svgRef} viewBox={`0 0 ${layout.width} ${layout.height}`} style={{ width: '100%', minWidth: 520, height: 250, background: 'rgba(7,11,20,0.85)', borderRadius: 8, border: '1px solid #23334c' }}>
          <defs>
            <marker id="arr-pos" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
              <polygon points="0 0, 7 3.5, 0 7" fill="#ef4444" />
            </marker>
            <marker id="arr-neg" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
              <polygon points="0 0, 7 3.5, 0 7" fill="#38bdf8" />
            </marker>
          </defs>
          {layout.kept.map((e, i) => {
            const p1 = layout.pos.get(e.source)
            const p2 = layout.pos.get(e.target)
            if (!p1 || !p2) return null
            const strength = Math.max(0.2, Math.abs(e.effect) / layout.maxAbs)
            const color = e.effect >= 0 ? '#ef4444' : '#38bdf8'
            const mx = (p1.x + p2.x) / 2
            return (
              <path
                key={i}
                d={`M ${p1.x + 36} ${p1.y} C ${mx} ${p1.y}, ${mx} ${p2.y}, ${p2.x - 42} ${p2.y}`}
                fill="none"
                stroke={color}
                strokeOpacity={0.3 + 0.65 * strength}
                strokeWidth={1.1 + 3.2 * strength}
                markerEnd={e.effect >= 0 ? 'url(#arr-pos)' : 'url(#arr-neg)'}
              >
                <title>{`${e.source} → ${e.target}: ${e.effect.toFixed(4)}`}</title>
              </path>
            )
          })}
          {Array.from(layout.pos.entries()).map(([id, p]) => {
            const isLogits = id === 'logits'
            const isHead = id.includes('.head.')
            const label = isLogits ? 'LOGITS' : id.replace('blocks.', 'L').replace('.head.', '.H')
            return (
              <g
                key={id}
                style={{ cursor: isLogits ? 'default' : 'pointer' }}
                onClick={() => {
                  if (!isLogits) {
                    const targetNode = isHead ? id.replace(/\.head\.\d+$/, '.attn') : id
                    selectNode(targetNode)
                    setActiveTab('debugger')
                  }
                }}
              >
                <rect
                  x={p.x - 38}
                  y={p.y - 14}
                  width={76}
                  height={28}
                  rx={6}
                  fill={isLogits ? '#0f293a' : isHead ? '#1e1b4b' : '#132036'}
                  stroke={isLogits ? '#22c55e' : isHead ? '#a78bfa' : '#38bdf8'}
                  strokeWidth={1.4}
                />
                <text x={p.x} y={p.y + 4} textAnchor="middle" fill="#e2e8f0" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  {label}
                </text>
              </g>
            )
          })}
        </svg>
      </div>
    </div>
  )
}
