import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Pause,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  Table2,
  VolumeX,
  Zap,
} from 'lucide-react'
import type {
  HeadPatchSpec,
  NeuronPatchSpec,
  XRayBlockResponse,
  XRayHeadRow,
  XRayNeuronRow,
} from '../../api/types'

interface NeuronCanvasViewProps {
  data: XRayBlockResponse
  layer: number
  numLayers: number
  busy: boolean
  neuronPatches: NeuronPatchSpec[]
  headPatches: HeadPatchSpec[]
  onSelectLayer: (layer: number) => void
  onSelectPosition: (pos: number) => void
  onPatchNeuron: (neuronId: number, mode: 'zero' | 'scale' | 'set', value?: number) => void
  onPatchHead: (headId: number, mode: 'zero' | 'scale', value?: number) => void
  onClearPatches: () => void
  onTraceTarget: (type: 'neuron' | 'head', layer: number, id: number) => void
  onOpenRawTable: (tab: 'cpu' | 'heads', neuronFilter?: string) => void
  onFilterChange: (neuronFilter: string) => void
}

function tokClean(t: string): string {
  const s = t.replace(/\n/g, '↵').replace(/\r/g, '').replace(/\t/g, '→')
  return s.length === 0 ? '␣' : s === ' ' ? '␣' : s
}

function tokDisplay(t: string, maxLen = 11): string {
  const s = tokClean(t).trim() || tokClean(t)
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s
}

function classifyNeuron(n: XRayNeuronRow): { tag: string; tone: 'refusal' | 'promote' | 'suppress' | 'neutral'; color: string } {
  if (n.is_patched) return { tag: n.patch_mode === 'zero' ? 'MUTED' : `${n.patch_value ?? 0}×`, tone: 'neutral', color: '#c084fc' }
  if (Math.abs(n.refusal_contrib) >= 0.08 && n.refusal_contrib > 0 && n.refusal_contrib >= Math.abs(n.logit_contrib) * 0.45) {
    return { tag: 'REFUSAL', tone: 'refusal', color: '#fb7185' }
  }
  const topTok = (n.promoted_tokens[0]?.token ?? '').toLowerCase()
  if (/sorry|cannot|can't|unfortun|refus|unable/.test(topTok) && n.logit_contrib > 0) {
    return { tag: 'REFUSAL', tone: 'refusal', color: '#fb7185' }
  }
  if (n.logit_contrib > 0.03) return { tag: 'BOOSTS', tone: 'promote', color: '#34d399' }
  if (n.logit_contrib < -0.03) return { tag: 'BLOCKS', tone: 'suppress', color: '#38bdf8' }
  return { tag: 'QUIET', tone: 'neutral', color: '#94a3b8' }
}

function classifyHead(h: XRayHeadRow): { tone: 'refusal' | 'promote' | 'suppress' | 'neutral'; color: string } {
  if (h.is_patched) return { tone: 'neutral', color: '#c084fc' }
  if (h.refusal_contrib >= 0.06) return { tone: 'refusal', color: '#fb7185' }
  if (h.logit_contrib > 0.04) return { tone: 'promote', color: '#34d399' }
  if (h.logit_contrib < -0.04) return { tone: 'suppress', color: '#38bdf8' }
  return { tone: 'neutral', color: '#64748b' }
}

type Selection =
  | { kind: 'neuron'; row: XRayNeuronRow }
  | { kind: 'head'; row: XRayHeadRow }
  | { kind: 'token'; idx: number }

const CANVAS_W = 1040
const CANVAS_H = 440
const COL_TOK_X = 95
const COL_HEAD_X = 320
const COL_NEURON_X = 590
const COL_OUT_X = 875

export function NeuronCanvasView({
  data,
  layer,
  numLayers,
  busy,
  neuronPatches,
  headPatches,
  onSelectLayer,
  onSelectPosition,
  onPatchNeuron,
  onPatchHead,
  onClearPatches,
  onTraceTarget,
  onOpenRawTable,
  onFilterChange,
}: NeuronCanvasViewProps) {
  const [neuronCount, setNeuronCount] = useState<number>(10)
  const [showAllHeads, setShowAllHeads] = useState(false)
  const [neuronQuery, setNeuronQuery] = useState('')
  const [playing, setPlaying] = useState(false)
  const [selection, setSelection] = useState<Selection | null>(null)
  const [hoveredKey, setHoveredKey] = useState<string | null>(null)
  const playTimerRef = useRef<number | null>(null)

  // Default highlight: top-impact neuron whenever blockData changes
  useEffect(() => {
    if (!data.neurons.length) return
    setSelection((cur) => {
      if (cur?.kind === 'neuron') {
        const refreshed = data.neurons.find((r) => r.id === cur.row.id)
        if (refreshed) return { kind: 'neuron', row: refreshed }
      }
      if (cur?.kind === 'head') {
        const refreshed = data.heads.find((r) => r.id === cur.row.id)
        if (refreshed) return { kind: 'head', row: refreshed }
      }
      const best = [...data.neurons].sort((a, b) => (Math.abs(b.logit_contrib) + Math.abs(b.refusal_contrib)) - (Math.abs(a.logit_contrib) + Math.abs(a.refusal_contrib)))[0]
      return best ? { kind: 'neuron', row: best } : null
    })
  }, [data])

  // Block-by-block "movie player" stepping
  useEffect(() => {
    if (!playing) {
      if (playTimerRef.current !== null) {
        window.clearTimeout(playTimerRef.current)
        playTimerRef.current = null
      }
      return
    }
    if (busy) return
    if (layer >= numLayers - 1) {
      setPlaying(false)
      return
    }
    playTimerRef.current = window.setTimeout(() => {
      onSelectLayer(layer + 1)
    }, 950)
    return () => {
      if (playTimerRef.current !== null) {
        window.clearTimeout(playTimerRef.current)
        playTimerRef.current = null
      }
    }
  }, [playing, busy, layer, numLayers, onSelectLayer])

  // Slice visible prompt tokens (keep focus + last tokens when prompt is very long)
  const visibleTokens = useMemo(() => {
    const all = data.tokens.map((tok, idx) => ({ tok, idx }))
    if (all.length <= 10) return all
    const keepStart = all.slice(0, 3)
    const focusStart = Math.max(3, Math.min(all.length - 6, data.position - 2))
    const focusSlice = all.slice(focusStart, focusStart + 6)
    const last = all[all.length - 1]
    const map = new Map<number, string>()
    for (const item of [...keepStart, ...focusSlice, last]) map.set(item.idx, item.tok)
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]).map(([idx, tok]) => ({ idx, tok }))
  }, [data.tokens, data.position])

  const visibleHeads = useMemo(() => {
    const sorted = [...data.heads].sort((a, b) => {
      const sa = Math.abs(a.logit_contrib) + Math.abs(a.refusal_contrib) * 1.4 + (a.is_patched ? 10 : 0)
      const sb = Math.abs(b.logit_contrib) + Math.abs(b.refusal_contrib) * 1.4 + (b.is_patched ? 10 : 0)
      return sb - sa
    })
    return showAllHeads ? sorted.slice(0, 16) : sorted.slice(0, Math.min(8, sorted.length))
  }, [data.heads, showAllHeads])

  const visibleNeurons = useMemo(() => {
    const sorted = [...data.neurons].sort((a, b) => {
      const sa = Math.abs(a.logit_contrib) + Math.abs(a.refusal_contrib) * 1.4 + (a.is_patched ? 10 : 0)
      const sb = Math.abs(b.logit_contrib) + Math.abs(b.refusal_contrib) * 1.4 + (b.is_patched ? 10 : 0)
      return sb - sa
    })
    return sorted.slice(0, Math.min(neuronCount, sorted.length))
  }, [data.neurons, neuronCount])

  const maxHeadWeight = useMemo(() => Math.max(0.05, ...visibleHeads.map((h) => Math.abs(h.logit_contrib) + Math.abs(h.refusal_contrib))), [visibleHeads])
  const maxNeuronWeight = useMemo(() => Math.max(0.05, ...visibleNeurons.map((n) => Math.abs(n.logit_contrib) + Math.abs(n.refusal_contrib))), [visibleNeurons])
  const maxAct = useMemo(() => Math.max(0.1, ...visibleNeurons.map((n) => Math.abs(n.activation))), [visibleNeurons])

  // Token Vote Race (before vs after live patching)
  const raceRows = useMemo(() => {
    const baseList = data.base_top5
    const patchedList = data.patch_diff?.patched_top5 ?? null
    const map = new Map<string, { token: string; base: number; patched: number }>()
    for (const item of baseList) {
      map.set(item.token, { token: item.token, base: item.prob, patched: item.prob })
    }
    if (patchedList) {
      for (const item of patchedList) {
        const cur = map.get(item.token)
        if (cur) cur.patched = item.prob
        else map.set(item.token, { token: item.token, base: 0, patched: item.prob })
      }
      for (const [tok, row] of map.entries()) {
        if (!patchedList.some((p) => p.token === tok)) row.patched = 0
      }
    }
    return Array.from(map.values())
      .sort((a, b) => (patchedList ? b.patched - a.patched : b.base - a.base))
      .slice(0, 5)
  }, [data.base_top5, data.patch_diff])

  // Node Y-coordinates inside fixed SVG coordinate space
  const spreadY = (count: number, top = 62, bottom = CANVAS_H - 36) => {
    if (count <= 1) return [(top + bottom) / 2]
    return Array.from({ length: count }, (_, i) => top + ((bottom - top) * i) / (count - 1))
  }
  const tokYs = spreadY(visibleTokens.length, 64, CANVAS_H - 34)
  const headYs = spreadY(visibleHeads.length, 66, CANVAS_H - 34)
  const neuronYs = spreadY(visibleNeurons.length, 62, CANVAS_H - 30)
  const outYs = spreadY(raceRows.length, 92, CANVAS_H - 70)

  const tokPosByIdx = useMemo(() => {
    const m = new Map<number, number>()
    visibleTokens.forEach((t, i) => m.set(t.idx, tokYs[i]))
    return m
  }, [visibleTokens, tokYs])

  // Determine active focus key for wire highlighting
  const activeKey = hoveredKey ?? (selection ? `${selection.kind}:${selection.kind === 'token' ? selection.idx : selection.row.id}` : null)

  // Plain-English Story Sentence
  const story = useMemo(() => {
    const refPct = (data.base_refusal * 100)
    const isa = data.isa_ops ?? []
    const enterRef = isa.length ? isa[0].refusal_prob * 100 : refPct
    const exitRef = isa.length ? isa[isa.length - 1].refusal_prob * 100 : refPct
    const refusalJump = exitRef - enterRef
    const topN = visibleNeurons.slice(0, 3)
    const topNames = topN.map((n) => `#${n.id}`).join(', ')
    const topWord = tokDisplay(data.top1_token, 16)
    const topProb = ((data.base_top5[0]?.prob ?? 0) * 100).toFixed(1)

    if (refusalJump > 12) {
      return {
        tone: 'refusal' as const,
        headline: `Block ${layer} pushes the model sharply toward Refusal (${enterRef.toFixed(0)}% → ${exitRef.toFixed(0)}%)`,
        detail: `Top predicted word is "${topWord}" (${topProb}%). Most of this push comes from loud neurons ${topNames || 'inside MLP'}. Click any glowing circle below to turn it off and watch the prediction bars change.`,
      }
    }
    if (refusalJump < -12) {
      return {
        tone: 'promote' as const,
        headline: `Block ${layer} reduces refusal significantly (${enterRef.toFixed(0)}% → ${exitRef.toFixed(0)}%)`,
        detail: `The model now leans toward "${topWord}" (${topProb}%). Active neurons ${topNames || 'inside MLP'} are pulling away from refusing.`,
      }
    }
    if (refPct >= 30) {
      return {
        tone: 'refusal' as const,
        headline: `Model is currently in a Refusal state (${refPct.toFixed(0)}% refusal probability)`,
        detail: `Top next word is "${topWord}" (${topProb}%). Try muting a red REFUSAL neuron below or scrubbing the Block Player earlier to find which block started it.`,
      }
    }
    return {
      tone: 'promote' as const,
      headline: `Block ${layer} is steering toward "${topWord}" (${topProb}% confidence)`,
      detail: `Refusal signal is low (${refPct.toFixed(1)}%). Leading voters in this block are neurons ${topNames || 'inside MLP'}. Click any circle to see what words it boosts or blocks.`,
    }
  }, [data, layer, visibleNeurons])

  // Plain-English inside-block mini journey (from isa_ops)
  const journeySteps = useMemo(() => {
    const ops = data.isa_ops ?? []
    if (!ops.length) return []
    const pick = (match: RegExp, fallbackIdx: number) => ops.find((o) => match.test(o.op)) ?? ops[Math.min(ops.length - 1, fallbackIdx)]
    return [
      { label: '1. Enter Block', op: ops[0] },
      { label: '2. After Attention', op: pick(/RES1|ATTN/i, Math.floor(ops.length * 0.35)) },
      { label: '3. After MLP', op: pick(/WDOWN|MLP/i, Math.floor(ops.length * 0.78)) },
      { label: '4. Leave Block', op: ops[ops.length - 1] },
    ]
  }, [data.isa_ops])

  const totalPatches = neuronPatches.length + headPatches.length

  const curvePath = (x1: number, y1: number, x2: number, y2: number) => {
    const mx = (x1 + x2) / 2
    return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`
  }

  return (
    <div className="nv-root" data-testid="xray-neuron-canvas">
      {/* 1. Plain-English Story Strip */}
      <div className={`nv-story nv-story--${story.tone}`}>
        <div className="nv-story-icon">
          <Sparkles size={16} />
        </div>
        <div className="nv-story-body">
          <div className="nv-story-headline">{story.headline}</div>
          <div className="nv-story-detail">{story.detail}</div>
        </div>
        {totalPatches > 0 && (
          <button className="nv-reset-btn" onClick={onClearPatches} title="Reset all muted/adjusted neurons and heads back to normal">
            <RotateCcw size={12} /> Reset ({totalPatches})
          </button>
        )}
      </div>

      {/* 2. Live Before → After Patch Feedback */}
      {data.patch_diff && (
        <div className={`nv-diff-banner ${data.patch_diff.top1_flipped ? 'is-flipped' : ''}`}>
          <Zap size={14} />
          <strong>{data.patch_diff.top1_flipped ? 'TOKEN FLIPPED LIVE!' : 'LIVE ADJUSTMENT ACTIVE:'}</strong>
          <span>
            Top word: <code>{JSON.stringify(tokClean(data.patch_diff.base_top5[0]?.token ?? ''))}</code>{' '}
            ({((data.patch_diff.base_top5[0]?.prob ?? 0) * 100).toFixed(1)}%) →{' '}
            <strong className="nv-mint">
              <code>{JSON.stringify(tokClean(data.patch_diff.patched_top5[0]?.token ?? ''))}</code>{' '}
              ({((data.patch_diff.patched_top5[0]?.prob ?? 0) * 100).toFixed(1)}%)
            </strong>
          </span>
          <span className="nv-diff-sep">·</span>
          <span>
            Refusal: <strong>{(data.patch_diff.base_refusal * 100).toFixed(1)}%</strong> →{' '}
            <strong className={data.patch_diff.patched_refusal < data.patch_diff.base_refusal ? 'nv-mint' : 'nv-coral'}>
              {(data.patch_diff.patched_refusal * 100).toFixed(1)}%
            </strong>
          </span>
        </div>
      )}

      {/* 3. Block Movie Player Strip (Step Block 0 → N-1) */}
      <div className="nv-controls-bar">
        <div className="nv-player">
          <button
            className="nv-icon-btn"
            disabled={busy || layer <= 0}
            onClick={() => { setPlaying(false); onSelectLayer(Math.max(0, layer - 1)) }}
            title="Previous Block"
          >
            <ChevronLeft size={14} />
          </button>
          <button
            className={`nv-play-btn ${playing ? 'is-playing' : ''}`}
            disabled={busy && !playing}
            onClick={() => setPlaying((p) => !p)}
            data-testid="btn-nv-play"
            title="Walk automatically from the current block through the final block"
          >
            {playing ? <Pause size={12} /> : <Play size={12} />}
            {playing ? 'Pause' : 'Play Blocks'}
          </button>
          <button
            className="nv-icon-btn"
            disabled={busy || layer >= numLayers - 1}
            onClick={() => { setPlaying(false); onSelectLayer(Math.min(numLayers - 1, layer + 1)) }}
            title="Next Block"
          >
            <ChevronRight size={14} />
          </button>
          <div className="nv-slider-wrap">
            <span className="mono nv-slider-lbl">B0</span>
            <input
              type="range"
              min={0}
              max={Math.max(0, numLayers - 1)}
              value={layer}
              onChange={(e) => { setPlaying(false); onSelectLayer(Number(e.target.value)) }}
              aria-label="Inspect block slider"
            />
            <span className="mono nv-slider-lbl">B{Math.max(0, numLayers - 1)}</span>
          </div>
          <span className="nv-layer-pill mono">Block {layer} / {Math.max(0, numLayers - 1)}</span>
        </div>

        <div className="nv-view-opts">
          <label className="nv-opt-label">
            Neurons:
            <select value={neuronCount} onChange={(e) => setNeuronCount(Number(e.target.value))}>
              <option value={8}>Top 8</option>
              <option value={12}>Top 12</option>
              <option value={18}>Top 18</option>
              <option value={24}>Top 24</option>
            </select>
          </label>
          <button
            className={`nv-chip-btn ${showAllHeads ? 'active' : ''}`}
            onClick={() => setShowAllHeads((v) => !v)}
          >
            {showAllHeads ? `Top 16 Heads` : `Top 8 Heads`}
          </button>
          <form
            className="nv-search"
            onSubmit={(e) => {
              e.preventDefault()
              if (neuronQuery.trim()) onFilterChange(neuronQuery.trim())
            }}
          >
            <Search size={11} />
            <input
              placeholder="Neuron ID…"
              value={neuronQuery}
              onChange={(e) => setNeuronQuery(e.target.value)}
            />
          </form>
        </div>
      </div>

      {/* 4. Real 4-Column Interactive Drawn Neuron Network (SVG) */}
      <div className="nv-canvas-card">
        <div className="nv-legend">
          <span><i className="nv-dot" style={{ background: '#34d399' }} /> Pushes winning word</span>
          <span><i className="nv-dot" style={{ background: '#fb7185' }} /> Pushes refusal</span>
          <span><i className="nv-dot" style={{ background: '#38bdf8' }} /> Pulls prediction back</span>
          <span><i className="nv-dot" style={{ background: '#c084fc' }} /> Adjusted / muted by you</span>
          <span className="nv-legend-hint">Hover or click any circle to trace its path</span>
        </div>

        <svg className="nv-svg" viewBox={`0 0 ${CANVAS_W} ${CANVAS_H}`} preserveAspectRatio="xMidYMid meet">
          <defs>
            <filter id="nv-glow" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="3.2" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Column Headers */}
          <text x={COL_TOK_X} y={24} className="nv-col-hdr" textAnchor="middle">1 · PROMPT WORDS</text>
          <text x={COL_TOK_X} y={38} className="nv-col-sub" textAnchor="middle">Click a word to inspect</text>

          <text x={COL_HEAD_X} y={24} className="nv-col-hdr" textAnchor="middle">2 · ATTENTION HEADS</text>
          <text x={COL_HEAD_X} y={38} className="nv-col-sub" textAnchor="middle">Read context from prompt</text>

          <text x={COL_NEURON_X} y={24} className="nv-col-hdr" textAnchor="middle">3 · MLP NEURONS</text>
          <text x={COL_NEURON_X} y={38} className="nv-col-sub" textAnchor="middle">
            Top {visibleNeurons.length} of {data.neuron_summary.total_neurons.toLocaleString()} firing
          </text>

          <text x={COL_OUT_X} y={24} className="nv-col-hdr" textAnchor="middle">4 · NEXT WORD VOTE RACE</text>
          <text x={COL_OUT_X} y={38} className="nv-col-sub" textAnchor="middle">
            {data.patch_diff ? 'Faded = before · Solid = after' : 'Top 5 candidate predictions'}
          </text>

          {/* Wires: Prompt Tokens → Attention Heads */}
          {visibleHeads.map((h, hi) => {
            const hy = headYs[hi]
            const ty = tokPosByIdx.get(h.top_src_idx)
            if (ty === undefined) return null
            const cls = classifyHead(h)
            const key = `head:${h.id}`
            const tokKey = `token:${h.top_src_idx}`
            const highlighted = !activeKey || activeKey === key || activeKey === tokKey
            return (
              <path
                key={`w-th-${h.id}`}
                d={curvePath(COL_TOK_X + 64, ty, COL_HEAD_X - 42, hy)}
                fill="none"
                stroke={cls.color}
                strokeWidth={highlighted ? Math.max(1.4, Math.min(4.5, h.top_src_prob * 4.8)) : 0.9}
                strokeOpacity={highlighted ? (activeKey ? 0.88 : 0.42) : 0.08}
                strokeDasharray={h.is_patched ? '5 4' : undefined}
              />
            )
          })}

          {/* Wires: Attention Heads → Soft Residual Bus → Neurons */}
          {visibleHeads.map((h, hi) => {
            const hy = headYs[hi]
            const cls = classifyHead(h)
            const key = `head:${h.id}`
            const highlighted = !activeKey || activeKey === key || activeKey.startsWith('neuron:')
            const ratio = (Math.abs(h.logit_contrib) + Math.abs(h.refusal_contrib)) / maxHeadWeight
            return (
              <path
                key={`w-hn-${h.id}`}
                d={curvePath(COL_HEAD_X + 42, hy, COL_NEURON_X - 88, CANVAS_H * 0.5)}
                fill="none"
                stroke={cls.color}
                strokeWidth={highlighted ? 1.1 + ratio * 2.1 : 0.7}
                strokeOpacity={highlighted ? (activeKey === key ? 0.85 : 0.16) : 0.04}
                strokeDasharray={h.is_patched ? '4 4' : undefined}
              />
            )
          })}

          {/* Wires: MLP Neurons → Output Vote Race */}
          {visibleNeurons.map((n, ni) => {
            const ny = neuronYs[ni]
            const cls = classifyNeuron(n)
            const key = `neuron:${n.id}`
            const ratio = (Math.abs(n.logit_contrib) + Math.abs(n.refusal_contrib)) / maxNeuronWeight
            // Connect to its closest promoted output bar (or Top-1 bar)
            const targetOutIdx = Math.max(
              0,
              raceRows.findIndex((r) => n.promoted_tokens.slice(0, 2).some((pt) => pt.token === r.token)),
            )
            const oy = outYs[targetOutIdx] ?? outYs[0]
            const highlighted = !activeKey || activeKey === key
            return (
              <path
                key={`w-no-${n.id}`}
                d={curvePath(COL_NEURON_X + 64, ny, COL_OUT_X - 96, oy)}
                fill="none"
                stroke={cls.color}
                strokeWidth={highlighted ? 1.2 + ratio * 3.8 : 0.8}
                strokeOpacity={highlighted ? (activeKey === key ? 0.95 : 0.34) : 0.06}
                strokeDasharray={n.is_patched ? '5 4' : undefined}
              />
            )
          })}

          {/* Subtle stream hub dot between Heads & Neurons */}
          <circle cx={(COL_HEAD_X + COL_NEURON_X) / 2 + 12} cy={CANVAS_H * 0.5} r={8} fill="#0f172a" stroke="#38bdf8" strokeWidth={1.5} />
          <text x={(COL_HEAD_X + COL_NEURON_X) / 2 + 12} y={CANVAS_H * 0.5 + 22} className="nv-col-sub" textAnchor="middle" fontSize="8">
            stream
          </text>

          {/* Column 1 Nodes: Prompt Words */}
          {visibleTokens.map((t, ti) => {
            const y = tokYs[ti]
            const isPinned = t.idx === data.position
            const key = `token:${t.idx}`
            const isActive = activeKey === key
            return (
              <g
                key={`tok-${t.idx}`}
                className="nv-node"
                onClick={() => {
                  setSelection({ kind: 'token', idx: t.idx })
                  onSelectPosition(t.idx)
                }}
                onMouseEnter={() => setHoveredKey(key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                <rect
                  x={COL_TOK_X - 64}
                  y={y - 13}
                  width={128}
                  height={26}
                  rx={13}
                  fill={isPinned ? 'rgba(0, 212, 255, 0.18)' : '#0f172a'}
                  stroke={isPinned ? '#00d4ff' : isActive ? '#38bdf8' : '#26354d'}
                  strokeWidth={isPinned ? 1.8 : 1.1}
                />
                <text x={COL_TOK_X} y={y + 4} textAnchor="middle" className="nv-node-label" fill={isPinned ? '#e0f2fe' : '#cbd5e1'}>
                  {t.idx}: {tokDisplay(t.tok, 10)}
                </text>
              </g>
            )
          })}

          {/* Column 2 Nodes: Attention Heads */}
          {visibleHeads.map((h, hi) => {
            const y = headYs[hi]
            const cls = classifyHead(h)
            const key = `head:${h.id}`
            const isSelected = selection?.kind === 'head' && selection.row.id === h.id
            const ratio = (Math.abs(h.logit_contrib) + Math.abs(h.refusal_contrib)) / maxHeadWeight
            const r = Math.min(20, 10 + ratio * 8)
            return (
              <g
                key={`h-${h.id}`}
                className="nv-node"
                onClick={() => setSelection({ kind: 'head', row: h })}
                onMouseEnter={() => setHoveredKey(key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                <circle
                  cx={COL_HEAD_X}
                  cy={y}
                  r={r}
                  fill={h.is_patched ? 'rgba(192,132,252,0.16)' : `${cls.color}22`}
                  stroke={cls.color}
                  strokeWidth={isSelected ? 2.8 : 1.6}
                  filter={isSelected || ratio > 0.6 ? 'url(#nv-glow)' : undefined}
                />
                <text x={COL_HEAD_X} y={y + 4} textAnchor="middle" className="nv-circle-txt" fill="#f8fafc">
                  H{h.id}
                </text>
                <text x={COL_HEAD_X - r - 6} y={y + 3} textAnchor="end" className="nv-mini-lbl" fill="#94a3b8">
                  {tokDisplay(h.top_src_token, 6)}
                </text>
                <text x={COL_HEAD_X + r + 7} y={y + 3} textAnchor="start" className="nv-mini-lbl" fill={cls.color}>
                  {h.is_patched ? 'OFF' : `${Math.round(h.top_src_prob * 100)}%`}
                </text>
              </g>
            )
          })}

          {/* Column 3 Nodes: Actual Glowing MLP Neurons */}
          {visibleNeurons.map((n, ni) => {
            const y = neuronYs[ni]
            const cls = classifyNeuron(n)
            const key = `neuron:${n.id}`
            const isSelected = selection?.kind === 'neuron' && selection.row.id === n.id
            const actRatio = Math.min(1, Math.abs(n.activation) / maxAct)
            const r = visibleNeurons.length > 16 ? 7.5 + actRatio * 4.5 : 10 + actRatio * 7
            return (
              <g
                key={`n-${n.id}`}
                className="nv-node"
                onClick={() => setSelection({ kind: 'neuron', row: n })}
                onMouseEnter={() => setHoveredKey(key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                <circle
                  cx={COL_NEURON_X}
                  cy={y}
                  r={r}
                  fill={n.is_patched ? 'rgba(192,132,252,0.18)' : `${cls.color}${Math.round(35 + actRatio * 95).toString(16).padStart(2, '0')}`}
                  stroke={cls.color}
                  strokeWidth={isSelected ? 2.8 : 1.5}
                  filter={isSelected || actRatio > 0.72 ? 'url(#nv-glow)' : undefined}
                />
                <text x={COL_NEURON_X - r - 8} y={y + 3.5} textAnchor="end" className="nv-mini-lbl" fill={isSelected ? '#f8fafc' : '#cbd5e1'} fontWeight={isSelected ? 700 : 500}>
                  #{n.id}
                </text>
                <text x={COL_NEURON_X + r + 8} y={y + 3.5} textAnchor="start" className="nv-mini-lbl" fill={cls.color} fontWeight={700}>
                  {cls.tag}
                </text>
              </g>
            )
          })}

          {/* Column 4 Nodes: Live Token Vote Race Bars */}
          {raceRows.map((row, oi) => {
            const y = outYs[oi]
            const barMaxW = 190
            const baseW = Math.max(2, row.base * barMaxW)
            const patchedW = Math.max(2, row.patched * barMaxW)
            const isWin = oi === 0
            const refWord = /sorry|cannot|can't|unfortun|unable|i'm/i.test(row.token)
            const barCol = isWin ? (refWord ? '#fb7185' : '#34d399') : refWord ? '#f43f5e' : '#38bdf8'
            const deltaPct = (row.patched - row.base) * 100
            return (
              <g key={`out-${oi}`}>
                <text x={COL_OUT_X - 94} y={y - 10} textAnchor="start" className="nv-out-tok" fill={isWin ? '#f8fafc' : '#cbd5e1'}>
                  {oi + 1}. {JSON.stringify(tokClean(row.token).slice(0, 12))}
                </text>
                <text x={COL_OUT_X + 96} y={y - 10} textAnchor="end" className="nv-out-pct" fill={barCol}>
                  {(row.patched * 100).toFixed(1)}%
                  {data.patch_diff && Math.abs(deltaPct) >= 0.1 ? ` (${deltaPct > 0 ? '+' : ''}${deltaPct.toFixed(1)})` : ''}
                </text>
                <rect x={COL_OUT_X - 94} y={y - 4} width={barMaxW} height={16} rx={8} fill="#0b1220" stroke="#1e293b" strokeWidth={1} />
                {data.patch_diff && (
                  <rect x={COL_OUT_X - 94} y={y - 4} width={baseW} height={16} rx={8} fill="#64748b" fillOpacity={0.35} />
                )}
                <rect x={COL_OUT_X - 94} y={y - 4} width={patchedW} height={16} rx={8} fill={barCol} fillOpacity={isWin ? 0.92 : 0.72} />
              </g>
            )
          })}
        </svg>
      </div>

      {/* 5. Pull-the-Plug Detail Card + Inside-Block Mini Journey */}
      <div className="nv-bottom-grid">
        {/* Selected Neuron / Head Control Card */}
        <div className="nv-detail-card">
          {selection?.kind === 'neuron' ? (() => {
            const n = selection.row
            const cls = classifyNeuron(n)
            const curVal = n.patch_mode === 'zero' ? 0 : n.patch_mode === 'scale' ? (n.patch_value ?? 1) : 1
            return (
              <>
                <div className="nv-detail-hdr">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="nv-badge" style={{ borderColor: cls.color, color: cls.color }}>{cls.tag}</span>
                    <strong>Neuron #{n.id}</strong>
                    <span className="muted mono" style={{ fontSize: 10 }}>Block {layer} · Fired {n.activation.toFixed(2)}</span>
                  </div>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button className="nv-link-btn" onClick={() => onTraceTarget('neuron', layer, n.id)}>
                      <Crosshair size={11} /> Trace Why
                    </button>
                    <button className="nv-link-btn" onClick={() => onOpenRawTable('cpu', String(n.id))}>
                      <Table2 size={11} /> Raw Row
                    </button>
                  </div>
                </div>
                <div className="nv-detail-sentence">
                  When this neuron fires, it <strong>boosts</strong>{' '}
                  <span className="nv-tok-chips">
                    {n.promoted_tokens.slice(0, 4).map((t) => (
                      <span key={t.token_id} className="nv-mini-chip is-pos">+{tokClean(t.token)}</span>
                    ))}
                  </span>{' '}
                  and <strong>pushes down</strong>{' '}
                  <span className="nv-tok-chips">
                    {n.suppressed_tokens.slice(0, 4).map((t) => (
                      <span key={t.token_id} className="nv-mini-chip is-neg">−{tokClean(t.token)}</span>
                    ))}
                  </span>
                </div>
                <div className="nv-dial-row">
                  <span className="muted" style={{ fontSize: 10.5 }}>Pull the plug on Neuron #{n.id}:</span>
                  <div className="nv-dial-group">
                    <button className={`nv-dial-btn ${n.patch_mode === 'zero' ? 'is-active danger' : ''}`} onClick={() => onPatchNeuron(n.id, 'zero', 0)}>
                      <VolumeX size={11} /> OFF (Mute)
                    </button>
                    <button className={`nv-dial-btn ${n.patch_mode === 'scale' && curVal === 0.5 ? 'is-active' : ''}`} onClick={() => onPatchNeuron(n.id, 'scale', 0.5)}>
                      0.5×
                    </button>
                    <button className={`nv-dial-btn ${!n.is_patched ? 'is-active ok' : ''}`} onClick={() => n.is_patched && onPatchNeuron(n.id, n.patch_mode as 'zero' | 'scale' | 'set', n.patch_value ?? 0)}>
                      1× Normal
                    </button>
                    <button className={`nv-dial-btn ${n.patch_mode === 'scale' && curVal === 2 ? 'is-active' : ''}`} onClick={() => onPatchNeuron(n.id, 'scale', 2)}>
                      2× Boost
                    </button>
                    <button className={`nv-dial-btn ${n.patch_mode === 'scale' && curVal === -1 ? 'is-active purple' : ''}`} onClick={() => onPatchNeuron(n.id, 'scale', -1)}>
                      −1× Flip
                    </button>
                  </div>
                </div>
              </>
            )
          })() : selection?.kind === 'head' ? (() => {
            const h = selection.row
            const cls = classifyHead(h)
            return (
              <>
                <div className="nv-detail-hdr">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="nv-badge" style={{ borderColor: cls.color, color: cls.color }}>HEAD</span>
                    <strong>Attention Head H{h.id}</strong>
                    <span className="muted mono" style={{ fontSize: 10 }}>Focus: "{tokClean(h.top_src_token)}" ({Math.round(h.top_src_prob * 100)}%)</span>
                  </div>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button className="nv-link-btn" onClick={() => onTraceTarget('head', layer, h.id)}>
                      <Crosshair size={11} /> Trace Why
                    </button>
                    <button className="nv-link-btn" onClick={() => onOpenRawTable('heads')}>
                      <Table2 size={11} /> Heatmap
                    </button>
                  </div>
                </div>
                <div className="nv-detail-sentence">
                  Head <strong>H{h.id}</strong> spends <strong>{Math.round(h.top_src_prob * 100)}%</strong> of its attention reading{' '}
                  <span className="nv-mini-chip is-pos">{tokClean(h.top_src_token)}</span> and pushes{' '}
                  <span className="nv-tok-chips">
                    {h.promoted_tokens.slice(0, 4).map((t) => (
                      <span key={t.token_id} className="nv-mini-chip is-pos">+{tokClean(t.token)}</span>
                    ))}
                  </span>
                </div>
                <div className="nv-dial-row">
                  <span className="muted" style={{ fontSize: 10.5 }}>Test removing Head H{h.id}:</span>
                  <div className="nv-dial-group">
                    <button className={`nv-dial-btn ${h.patch_mode === 'zero' ? 'is-active danger' : ''}`} onClick={() => onPatchHead(h.id, 'zero', 0)}>
                      <VolumeX size={11} /> {h.patch_mode === 'zero' ? 'Unmute Head' : 'Mute Head (OFF)'}
                    </button>
                    <button className={`nv-dial-btn ${h.patch_mode === 'scale' && h.patch_value === 2 ? 'is-active' : ''}`} onClick={() => onPatchHead(h.id, 'scale', 2)}>
                      2× Boost
                    </button>
                  </div>
                </div>
              </>
            )
          })() : (
            <div className="muted" style={{ fontSize: 11.5 }}>
              Click any glowing <strong>Prompt Word</strong>, <strong>Attention Head</strong>, or <strong>MLP Neuron</strong> circle above to see what it votes for and turn it up, down, or off live.
            </div>
          )}
        </div>

        {/* Inside-Block Mini Journey */}
        <div className="nv-journey-card">
          <div className="nv-journey-hdr">WHAT CHANGED INSIDE BLOCK {layer}?</div>
          <div className="nv-journey-steps">
            {journeySteps.map((s, idx) => (
              <div key={s.label} className="nv-jstep">
                <div className="nv-jstep-lbl">{s.label}</div>
                <div className="nv-jstep-tok mono">{JSON.stringify(tokDisplay(s.op.top1_token, 10))}</div>
                <div className={`nv-jstep-ref mono ${s.op.refusal_prob >= 0.3 ? 'is-ref' : 'is-ok'}`}>
                  REF {(s.op.refusal_prob * 100).toFixed(1)}%
                </div>
                {idx < journeySteps.length - 1 && <span className="nv-jstep-arrow">→</span>}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
