import { memo, useEffect, useMemo, useRef } from 'react'
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { FolderOpen, FolderPlus, Power } from 'lucide-react'
import type { ArchitectureSpec } from '../../api/types'
import {
  isBlockFullyDisabled,
  isNodeEffectivelyDisabled,
  reconstructAtSeq,
  useDebuggerStore,
} from '../../state/session'

interface BoundaryNodeData extends Record<string, unknown> {
  label: string
  shortLabel: string
  kind: string
  opLabel?: string
  detail?: string
  archSpec?: ArchitectureSpec
  index: number
  shapeText: string
  blockId: string | null
  collapsed?: boolean
  childCount?: number
  targetPos?: Position
  sourcePos?: Position
}

interface ChassisNodeData extends Record<string, unknown> {
  blockId: string
  blockIndex: number
  collapsed: boolean
  childCount: number
  archSpec?: ArchitectureSpec
}

function formatShape(shape: (number | null)[] | undefined, runtimeShape?: number[]): string {
  const s = runtimeShape && runtimeShape.length ? runtimeShape : shape
  if (!s || s.length === 0) return ''
  return `[${s.map((d) => (d === null ? 'T' : d)).join(' × ')}]`
}

function TensorVisualGlyph({
  label,
  kind,
  archSpec,
  shapeText,
  detail,
}: {
  label: string
  kind: string
  archSpec?: ArchitectureSpec
  shapeText: string
  detail?: string
}) {
  const isRope = Boolean(archSpec?.pos_encoding?.startsWith('RoPE'))
  const heads = archSpec?.heads ?? 4
  const kvHeads = archSpec?.kv_heads ?? heads
  const headBadge = kvHeads !== heads ? `${heads}Q/${kvHeads}K` : `${heads}H`
  if (label.endsWith('.qkv')) {
    return (
      <div className="tensor-glyph-qkv" title={detail || (isRope ? 'Q / K / V projection + RoPE(Q,K)' : 'Split Q / K / V projection tensor')}>
        <span className="qkv-cube q">Q</span>
        <span className="qkv-cube k">K</span>
        <span className="qkv-cube v">V</span>
        {isRope && (
          <span
            style={{
              fontSize: 8,
              fontWeight: 700,
              color: '#ddd6fe',
              background: 'rgba(139, 92, 246, 0.25)',
              border: '1px solid rgba(167, 139, 250, 0.45)',
              borderRadius: 3,
              padding: '1px 3px',
              marginLeft: 2,
            }}
          >
            RoPE
          </span>
        )}
      </div>
    )
  }
  if (kind === 'attention_probs' || label.endsWith('.probs')) {
    return (
      <div className="tensor-glyph-attn" title={detail || `${headBadge} causal attention matrix`}>
        <div className="attn-mini-grid">
          <span className="c on" /><span className="c off" /><span className="c off" /><span className="c off" />
          <span className="c on" /><span className="c on" /><span className="c off" /><span className="c off" />
          <span className="c on" /><span className="c on" /><span className="c on" /><span className="c off" />
          <span className="c on" /><span className="c on" /><span className="c on" /><span className="c on" />
        </div>
        <span className="tensor-stack-tag">{headBadge}</span>
      </div>
    )
  }
  if (kind === 'residual') {
    return (
      <div className="tensor-glyph-res" title={detail || 'Residual stream addition (x + delta)'}>
        <span>⊕</span>
      </div>
    )
  }
  if (kind === 'gelu' || label.endsWith('.expand')) {
    return (
      <div className="tensor-glyph-bars" title={detail || `${archSpec?.activation ?? 'MLP'} expanded tensor ${shapeText}`}>
        <span style={{ height: 6 }} />
        <span style={{ height: 12 }} />
        <span style={{ height: 16 }} />
        <span style={{ height: 10 }} />
        <span style={{ height: 14 }} />
        <span style={{ height: 8 }} />
      </div>
    )
  }
  if (kind === 'embedding') {
    return (
      <div className="tensor-glyph-matrix" title={detail || (isRope ? 'Token embedding tensor (RoPE inside Q/K)' : 'Token + Position embedding tensor')}>
        <span /><span /><span /><span />
        <span /><span /><span /><span />
      </div>
    )
  }
  if (label === 'logits') {
    return (
      <div className="tensor-glyph-logits" title={detail || 'Output vocabulary logits'}>
        <span style={{ width: '35%' }} />
        <span style={{ width: '90%' }} />
        <span style={{ width: '55%' }} />
      </div>
    )
  }
  return (
    <div className="tensor-glyph-slab" title={detail || `${kind} tensor`}>
      <span /><span /><span />
    </div>
  )
}

const BlockChassisNode = memo(({ data }: NodeProps<Node<ChassisNodeData>>) => {
  const toggleBlockCollapse = useDebuggerStore((s) => s.toggleBlockCollapse)
  const toggleDisabledTarget = useDebuggerStore((s) => s.toggleDisabledTarget)
  const disabledTargets = useDebuggerStore((s) => s.disabledTargets)
  const session = useDebuggerStore((s) => s.session)

  const live = session?.live ?? true
  const runtimeMap = useMemo(() => {
    if (!session) return {}
    if (live) return session.nodeStates
    return reconstructAtSeq(session.events, session.selectedSeq ?? session.lastSeq)
  }, [session, live])

  const blockOut = runtimeMap[`${data.blockId}.out`]
  const blockPaused = Object.values(runtimeMap).some(
    (st) => st.node.startsWith(`${data.blockId}.`) && st.status === 'paused',
  )
  const blockEdited = Object.values(runtimeMap).some(
    (st) => st.node.startsWith(`${data.blockId}.`) && st.edited,
  )
  const blockBypassed = isBlockFullyDisabled(disabledTargets, data.blockId)
  const attnOff = isNodeEffectivelyDisabled(disabledTargets, `${data.blockId}.attn`)
  const mlpOff = isNodeEffectivelyDisabled(disabledTargets, `${data.blockId}.mlp`)
  const anyOff = blockBypassed || attnOff || mlpOff

  return (
    <div
      className={`block-chassis ${blockPaused ? 'is-paused' : ''} ${blockEdited ? 'is-edited' : ''} ${blockBypassed ? 'is-bypassed' : ''}`}
      data-testid={`chassis-${data.blockId}`}
    >
      <div className="block-chassis-header">
        <div className="block-chassis-title">
          <span className="block-index-chip">B{data.blockIndex}</span>
          <span className="mono">TRANSFORMER BLOCK {data.blockIndex}</span>
          {blockPaused && <span className="pill warn">PAUSED</span>}
          {blockEdited && <span className="pill purple">EDITED</span>}
          {blockBypassed ? (
            <span className="pill warn" style={{ fontSize: 9 }}>BYPASSED</span>
          ) : (
            <>
              {attnOff && <span className="pill warn" style={{ fontSize: 9 }}>ATTN OFF</span>}
              {mlpOff && <span className="pill warn" style={{ fontSize: 9 }}>MLP OFF</span>}
            </>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, pointerEvents: 'auto' }}>
          {blockOut?.stats?.l2 !== null && blockOut?.stats?.l2 !== undefined && (
            <span className="mono muted" style={{ fontSize: 10 }}>
              out L2: {blockOut.stats.l2.toFixed(2)}
            </span>
          )}
          <button
            className={`subblock-chip ${attnOff ? 'is-off' : ''}`}
            data-testid={`subblock-power-${data.blockId}.attn_branch`}
            onClick={(e) => {
              e.stopPropagation()
              toggleDisabledTarget(`${data.blockId}.attn_branch`)
            }}
            title={attnOff ? `Enable Attention in ${data.blockId}` : `Turn off Attention in ${data.blockId}`}
          >
            ATTN
          </button>
          <button
            className={`subblock-chip ${mlpOff ? 'is-off' : ''}`}
            data-testid={`subblock-power-${data.blockId}.mlp_branch`}
            onClick={(e) => {
              e.stopPropagation()
              toggleDisabledTarget(`${data.blockId}.mlp_branch`)
            }}
            title={mlpOff ? `Enable MLP in ${data.blockId}` : `Turn off MLP in ${data.blockId}`}
          >
            MLP
          </button>
          <button
            className={`power-switch-btn ${blockBypassed ? 'is-off' : ''}`}
            data-testid={`block-power-${data.blockId}`}
            onClick={(e) => {
              e.stopPropagation()
              toggleDisabledTarget(data.blockId)
            }}
            title={blockBypassed ? `Turn ON whole ${data.blockId}` : `Turn OFF (bypass) whole ${data.blockId}`}
          >
            <span className="power-led" />
            <Power size={10} />
            {blockBypassed ? 'OFF' : 'ON'}
          </button>
          <button
            className="chassis-toggle-btn"
            onClick={(e) => {
              e.stopPropagation()
              toggleBlockCollapse(data.blockId)
            }}
          >
            {data.collapsed ? `Expand (${data.childCount})` : 'Collapse'}
          </button>
        </div>
      </div>
      <div className="block-chassis-lanes">
        <span className="lane-tag residual-tag">
          {anyOff ? 'RESIDUAL PASSTHROUGH' : 'RESIDUAL STREAM'}
        </span>
        <span className="lane-tag compute-tag">
          {blockBypassed
            ? 'ATTN + MLP BYPASSED'
            : data.archSpec
            ? `${data.archSpec.norm_type} · ${data.archSpec.attn_type} · ${data.archSpec.mlp_type}`
            : 'ATTN + MLP TENSORS'}
        </span>
      </div>
    </div>
  )
})

const TensorBlockNode = memo(({ data, selected }: NodeProps<Node<BoundaryNodeData>>) => {
  const session = useDebuggerStore((s) => s.session)
  const breakpoints = useDebuggerStore((s) => s.breakpoints)
  const disabledTargets = useDebuggerStore((s) => s.disabledTargets)
  const toggleDisabledTarget = useDebuggerStore((s) => s.toggleDisabledTarget)
  const toggleBreakpoint = useDebuggerStore((s) => s.toggleBreakpoint)
  const toggleBlockCollapse = useDebuggerStore((s) => s.toggleBlockCollapse)
  const graphDiffMap = useDebuggerStore((s) => s.graphDiffMap)

  const nodeId = data.label
  const diffVal = graphDiffMap[nodeId]
  const diffMax = useMemo(() => {
    const vals = Object.values(graphDiffMap)
    return vals.length ? Math.max(1e-6, ...vals.map((v) => Math.abs(v))) : 1
  }, [graphDiffMap])
  const diffIntensity = diffVal !== undefined ? Math.min(1, Math.abs(diffVal) / diffMax) : 0
  const live = session?.live ?? true
  const runtimeMap = useMemo(() => {
    if (!session) return {}
    if (live) return session.nodeStates
    return reconstructAtSeq(session.events, session.selectedSeq ?? session.lastSeq)
  }, [session, live])

  const rt = runtimeMap[nodeId]
  const hasBp = Boolean(breakpoints[nodeId])
  const isCollapsedBlock = Boolean(data.collapsed && data.blockId)
  const isDisabled = isCollapsedBlock
    ? isBlockFullyDisabled(disabledTargets, data.blockId!)
    : isNodeEffectivelyDisabled(disabledTargets, nodeId)
  const isPassthrough =
    !isCollapsedBlock &&
    (Boolean(rt?.bypassedStage) ||
      (nodeId.endsWith('.res1') && isNodeEffectivelyDisabled(disabledTargets, nodeId.replace(/\.res1$/, '.attn'))) ||
      (nodeId.endsWith('.out') && isNodeEffectivelyDisabled(disabledTargets, nodeId.replace(/\.out$/, '.mlp'))))
  const canTogglePower =
    isCollapsedBlock ||
    (nodeId !== 'logits' && !nodeId.endsWith('.res1') && !nodeId.endsWith('.out'))
  const statusClass = rt ? `status-${rt.status}` : ''
  const kindClass = `kind-${data.kind}`
  const l2 = rt?.stats?.l2
  const l2Pct = l2 !== null && l2 !== undefined ? Math.min(100, Math.max(l2 > 0 ? 8 : 0, (l2 / 24) * 100)) : 0
  const shapeStr = formatShape(undefined, rt?.shape) || data.shapeText

  return (
    <div
      className={`tensor-block ${kindClass} ${selected ? 'selected' : ''} ${statusClass} ${isDisabled ? 'is-bypassed' : ''} ${isPassthrough ? 'is-passthrough' : ''}`}
      data-testid={`graph-node-${nodeId}`}
      style={
        diffVal !== undefined
          ? {
              borderColor: `rgba(248, 113, 113, ${0.45 + 0.55 * diffIntensity})`,
              boxShadow: `3px 3px 0 #1f0d12, 0 0 ${10 + 16 * diffIntensity}px rgba(239, 68, 68, ${0.2 + 0.5 * diffIntensity})`,
            }
          : undefined
      }
    >
      <Handle
        type="target"
        position={data.targetPos ?? Position.Top}
        className="tensor-handle"
      />

      {/* 3D Isometric depth layers */}
      <div className="tensor-3d-top" />
      <div className="tensor-3d-side" />

      <div className="tensor-block-inner">
        <div className="tensor-block-top">
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, minWidth: 0 }}>
            <span className="tensor-idx mono">#{data.index}</span>
            <span className="tensor-name mono" title={nodeId}>
              {data.shortLabel}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            {canTogglePower && (
              <button
                className={`mini-power-btn ${isDisabled ? 'is-off' : ''}`}
                data-testid={isCollapsedBlock ? `block-power-${data.blockId}` : `node-power-${nodeId}`}
                onClick={(e) => {
                  e.stopPropagation()
                  toggleDisabledTarget(isCollapsedBlock ? data.blockId! : nodeId)
                }}
                title={
                  isCollapsedBlock
                    ? isDisabled
                      ? `Turn ON whole ${data.blockId}`
                      : `Turn OFF whole ${data.blockId}`
                    : isDisabled
                    ? `Enable ${nodeId}`
                    : `Bypass/Mute ${nodeId}`
                }
              >
                <Power size={9} />
              </button>
            )}
            <button
              className={`bp-dot ${hasBp ? 'active' : ''}`}
              onClick={(e) => {
                e.stopPropagation()
                toggleBreakpoint(nodeId)
              }}
              title={hasBp ? `Remove breakpoint on ${nodeId}` : `Add breakpoint on ${nodeId}`}
            />
            {rt?.status === 'paused' && <span className="pill warn" style={{ padding: '1px 5px', fontSize: 9 }}>PAUSED</span>}
            {rt?.edited && <span className="pill purple" style={{ padding: '1px 5px', fontSize: 9 }}>EDITED</span>}
            {isDisabled && <span className="pill warn" style={{ padding: '1px 5px', fontSize: 9 }}>OFF</span>}
            {!isDisabled && isPassthrough && <span className="pill purple" style={{ padding: '1px 5px', fontSize: 9 }}>SKIP</span>}
            {diffVal !== undefined && (
              <span
                className="pill danger mono"
                data-testid={`diff-badge-${nodeId}`}
                style={{ padding: '1px 4px', fontSize: 8.5 }}
                title={`Attribution / diff score: ${diffVal.toFixed(4)}`}
              >
                Δ{diffVal.toFixed(2)}
              </span>
            )}
          </div>
        </div>

        <div className="tensor-block-body">
          <TensorVisualGlyph
            label={nodeId}
            kind={data.kind}
            archSpec={data.archSpec}
            shapeText={shapeStr}
            detail={data.detail}
          />
          <div className="tensor-meta">
            <span className="tensor-kind-label" title={data.detail || data.opLabel || data.kind}>
              {data.opLabel ?? data.kind.replace('_', ' ')}
            </span>
            {shapeStr && <span className="tensor-shape mono">{shapeStr}</span>}
          </div>
        </div>

        <div className="tensor-block-footer">
          <div className="tensor-energy-track" title={l2 !== null && l2 !== undefined ? `L2 norm ${l2.toFixed(4)}` : 'Not run yet'}>
            <div className="tensor-energy-fill" style={{ width: `${l2Pct}%` }} />
          </div>
          <span className="mono tensor-l2">
            {l2 !== null && l2 !== undefined ? `L2 ${l2.toFixed(2)}` : isDisabled ? 'bypass' : 'idle'}
          </span>
        </div>

        {data.collapsed && data.blockId && (
          <div style={{ marginTop: 4, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
            <span className="mono muted" style={{ fontSize: 9 }}>
              {isDisabled ? 'WHOLE BLOCK OFF' : 'Collapsed'}
            </span>
            <button
              className="chassis-toggle-btn"
              onClick={(e) => {
                e.stopPropagation()
                toggleBlockCollapse(data.blockId!)
              }}
            >
              Expand {data.blockId} ({data.childCount})
            </button>
          </div>
        )}
      </div>

      <Handle
        type="source"
        position={data.sourcePos ?? Position.Bottom}
        className="tensor-handle"
      />
    </div>
  )
})

const nodeTypes = {
  tensorBlock: TensorBlockNode,
  blockChassis: BlockChassisNode,
}

export function ExecutionGraph() {
  const modelGraph = useDebuggerStore((s) => s.modelGraph)
  const collapsedBlocks = useDebuggerStore((s) => s.collapsedBlocks)
  const disabledTargets = useDebuggerStore((s) => s.disabledTargets)
  const graphDiffMap = useDebuggerStore((s) => s.graphDiffMap)
  const setGraphDiffMap = useDebuggerStore((s) => s.setGraphDiffMap)
  const inbox = useDebuggerStore((s) => s.inbox)
  const importingModel = useDebuggerStore((s) => s.importingModel)
  const selectedNode = useDebuggerStore((s) => s.session?.selectedNode)
  const selectNode = useDebuggerStore((s) => s.selectNode)
  const browseAndLoadModel = useDebuggerStore((s) => s.browseAndLoadModel)
  const importInboxCandidate = useDebuggerStore((s) => s.importInboxCandidate)
  const graphContainerRef = useRef<HTMLDivElement | null>(null)
  const rfRef = useRef<Pick<ReactFlowInstance, 'getViewport' | 'setViewport'> | null>(null)

  const hasGraph = Boolean(modelGraph)
  useEffect(() => {
    const el = graphContainerRef.current
    if (!el || !hasGraph) return
    const onWheel = (e: WheelEvent) => {
      const rf = rfRef.current
      if (!rf) return
      if (e.target instanceof Element && e.target.closest('.nowheel')) return
      e.preventDefault()
      e.stopPropagation()

      const rawDelta =
        e.deltaMode === 1 ? e.deltaY * 28 : e.deltaMode === 2 ? e.deltaY * 240 : e.deltaY
      if (!rawDelta) return

      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const vp = rf.getViewport()
      // ~3x d3-zoom's default 0.002 factor for snappy mouse-wheel and trackpad zooming
      const mult = e.ctrlKey ? 0.01 : 0.006
      const nextZoom = Math.min(2.5, Math.max(0.08, vp.zoom * Math.pow(2, -rawDelta * mult)))
      const ratio = nextZoom / vp.zoom
      void rf.setViewport({
        x: mx - (mx - vp.x) * ratio,
        y: my - (my - vp.y) * ratio,
        zoom: nextZoom,
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false, capture: true })
    return () => el.removeEventListener('wheel', onWheel, { capture: true })
  }, [hasGraph])

  const { layoutNodes, layoutEdges } = useMemo(() => {
    if (!modelGraph) {
      return {
        layoutNodes: [] as Node<BoundaryNodeData | ChassisNodeData>[],
        layoutEdges: [] as Edge[],
      }
    }

    const nodesOut: Node<BoundaryNodeData | ChassisNodeData>[] = []
    const hiddenRedirect = new Map<string, string>()

    const rootX = 80
    const computeX = 355
    const chassisW = 540
    const expandedChassisH = 560

    const byId = new Map(modelGraph.nodes.map((n) => [n.id, n]))
    const archSpec = modelGraph.capabilities?.arch_spec
    const blockIds = Array.from(
      new Set(modelGraph.nodes.map((n) => n.parent).filter((p): p is string => Boolean(p))),
    )

    const makeShapeStr = (shape: (number | null)[]) =>
      `[${shape.map((d) => (d === null ? 'T' : d)).join(' × ')}]`

    let cursorY = 56

    const embedNode = byId.get('embed')
    if (embedNode) {
      nodesOut.push({
        id: embedNode.id,
        type: 'tensorBlock',
        position: { x: rootX, y: cursorY },
        zIndex: 2,
        data: {
          label: embedNode.id,
          shortLabel: 'embed',
          kind: embedNode.kind,
          opLabel: embedNode.op_label,
          detail: embedNode.detail,
          archSpec,
          index: embedNode.index,
          shapeText: makeShapeStr(embedNode.shape),
          blockId: null,
        },
      })
      cursorY += 126
    }

    for (let bIdx = 0; bIdx < blockIds.length; bIdx += 1) {
      const blockId = blockIds[bIdx]
      const children = modelGraph.nodes.filter((n) => n.parent === blockId)
      const isCollapsed = Boolean(collapsedBlocks[blockId])

      if (isCollapsed) {
        const rep = children[children.length - 1]
        for (const ch of children) {
          if (rep && ch.id !== rep.id) hiddenRedirect.set(ch.id, rep.id)
        }
        if (rep) {
          nodesOut.push({
            id: rep.id,
            type: 'tensorBlock',
            position: { x: rootX, y: cursorY },
            zIndex: 2,
            data: {
              label: rep.id,
              shortLabel: `${blockId} (${children.length} ops)`,
              kind: 'residual',
              opLabel: archSpec ? `${archSpec.norm_type} · ${archSpec.activation}` : 'Residual Block',
              detail: archSpec ? `${archSpec.attn_type} · ${archSpec.mlp_type}` : undefined,
              archSpec,
              index: rep.index,
              shapeText: makeShapeStr(rep.shape),
              blockId,
              collapsed: true,
              childCount: children.length,
            },
          })
        }
        cursorY += 136
        continue
      }

      // Expanded Block Chassis backdrop
      const chassisX = 36
      const chassisY = cursorY
      nodesOut.push({
        id: `chassis-${blockId}`,
        type: 'blockChassis',
        position: { x: chassisX, y: chassisY },
        zIndex: 0,
        selectable: false,
        draggable: false,
        style: { width: chassisW, height: expandedChassisH, pointerEvents: 'none' },
        data: {
          blockId,
          blockIndex: bIdx,
          collapsed: false,
          childCount: children.length,
          archSpec,
        },
      })

      // Top-down 3-lane flow: Residual stream down left, Attention down center, MLP down right
      const cleanGrid: Record<string, { x: number; y: number }> = {
        [`${blockId}.ln1`]: { x: 300, y: chassisY + 56 },
        [`${blockId}.qkv`]: { x: 300, y: chassisY + 148 },
        [`${blockId}.probs`]: { x: 300, y: chassisY + 240 },
        [`${blockId}.attn`]: { x: 300, y: chassisY + 332 },
        [`${blockId}.res1`]: { x: rootX, y: chassisY + 332 },
        [`${blockId}.ln2`]: { x: 300, y: chassisY + 426 },
        [`${blockId}.expand`]: { x: 525, y: chassisY + 426 },
        [`${blockId}.mlp`]: { x: 525, y: chassisY + 518 },
        [`${blockId}.out`]: { x: rootX, y: chassisY + 518 },
      }

      // Adjust chassis width cleanly for the 3-lane block (Residual + Attn + MLP)
      const chIdx = nodesOut.length - 1
      nodesOut[chIdx] = {
        ...nodesOut[chIdx],
        style: { width: 715, height: 618 },
      }

      for (const ch of children) {
        const pt = cleanGrid[ch.id] ?? { x: computeX, y: chassisY + 60 }
        nodesOut.push({
          id: ch.id,
          type: 'tensorBlock',
          position: pt,
          zIndex: 2,
          data: {
            label: ch.id,
            shortLabel: ch.id.replace(`${blockId}.`, ''),
            kind: ch.kind,
            opLabel: ch.op_label,
            detail: ch.detail,
            archSpec,
            index: ch.index,
            shapeText: makeShapeStr(ch.shape),
            blockId: null,
          },
        })
      }

      cursorY += 654
    }

    const finalNorm = byId.get('final_norm')
    if (finalNorm) {
      nodesOut.push({
        id: finalNorm.id,
        type: 'tensorBlock',
        position: { x: rootX, y: cursorY },
        zIndex: 2,
        data: {
          label: finalNorm.id,
          shortLabel: 'final_norm',
          kind: finalNorm.kind,
          opLabel: finalNorm.op_label,
          detail: finalNorm.detail,
          archSpec,
          index: finalNorm.index,
          shapeText: makeShapeStr(finalNorm.shape),
          blockId: null,
        },
      })
      cursorY += 126
    }

    const logitsNode = byId.get('logits')
    if (logitsNode) {
      nodesOut.push({
        id: logitsNode.id,
        type: 'tensorBlock',
        position: { x: rootX, y: cursorY },
        zIndex: 2,
        data: {
          label: logitsNode.id,
          shortLabel: 'logits',
          kind: logitsNode.kind,
          opLabel: logitsNode.op_label,
          detail: logitsNode.detail,
          archSpec,
          index: logitsNode.index,
          shapeText: makeShapeStr(logitsNode.shape),
          blockId: null,
        },
      })
    }

    const mappedEdges: Edge[] = []
    const seenEdge = new Set<string>()
    for (const e of modelGraph.edges) {
      const src = hiddenRedirect.get(e.source) ?? e.source
      const tgt = hiddenRedirect.get(e.target) ?? e.target
      if (src === tgt) continue
      const key = `${src}->${tgt}:${e.kind}`
      if (seenEdge.has(key)) continue
      seenEdge.add(key)
      const isSkip = e.kind === 'skip'
      const targetDisabled = isNodeEffectivelyDisabled(disabledTargets, tgt)
      mappedEdges.push({
        id: key,
        source: src,
        target: tgt,
        type: 'smoothstep',
        zIndex: 1,
        animated: isSkip,
        style: isSkip
          ? { stroke: '#a78bfa', strokeDasharray: '6 3', strokeWidth: 2 }
          : targetDisabled
          ? { stroke: 'rgba(245, 158, 11, 0.35)', strokeDasharray: '4 4', strokeWidth: 1.4 }
          : { stroke: '#38bdf8', strokeWidth: 1.75 },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: isSkip ? '#a78bfa' : targetDisabled ? '#f59e0b' : '#38bdf8',
        },
      })
    }

    return { layoutNodes: nodesOut, layoutEdges: mappedEdges }
  }, [modelGraph, collapsedBlocks, disabledTargets])

  const nodesWithSelection = useMemo(
    () => layoutNodes.map((n) => ({ ...n, selected: n.id === selectedNode })),
    [layoutNodes, selectedNode],
  )

  if (!modelGraph) {
    return (
      <div
        style={{
          flex: 1,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          padding: 24,
        }}
      >
        <div className="cockpit-card" style={{ width: 520, maxWidth: '94vw', padding: 20, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <strong style={{ fontSize: 15, color: '#e0f2fe' }}>No Active Model in Workspace</strong>
            <span className="pill accent">3-D Tensor Debugger</span>
          </div>
          <div className="muted" style={{ fontSize: 12, lineHeight: 1.5 }}>
            Load any downloaded HuggingFace model folder (such as <span className="mono">gpt2-small</span>,{' '}
            <span className="mono">tinyllama-1.1b</span>, or <span className="mono">qwen2.5-3b-instruct</span>) or switch to your pre-trained <span className="mono">archive-v1</span> workspace.
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {window.rexdbgDesktop && (
              <button
                className="primary"
                data-testid="btn-canvas-load-model"
                disabled={importingModel}
                onClick={() => void browseAndLoadModel()}
              >
                <FolderPlus size={14} />
                {importingModel ? 'Loading Model...' : 'Load Model Folder...'}
              </button>
            )}
            {window.rexdbgDesktop && (
              <button onClick={() => void window.rexdbgDesktop?.selectWorkspaceFolder()}>
                <FolderOpen size={14} />
                Open Workspace Folder...
              </button>
            )}
          </div>

          {inbox.length > 0 && (
            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div className="section-title" style={{ marginBottom: 2 }}>
                <span>Available in Inbox ({inbox.length})</span>
              </div>
              {inbox.map((cand) => (
                <div key={cand.candidate_id} className="tree-row" style={{ border: '1px solid var(--border)', padding: '6px 8px' }}>
                  <div>
                    <div className="mono" style={{ fontSize: 12, fontWeight: 600 }}>{cand.display}</div>
                    {cand.architecture && <div className="mono muted" style={{ fontSize: 10 }}>{cand.architecture}</div>}
                  </div>
                  <button
                    className="primary"
                    disabled={!cand.valid || cand.registered || importingModel}
                    onClick={() => void importInboxCandidate(cand.candidate_id)}
                  >
                    {cand.registered ? 'Loaded' : 'Load Model'}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    )
  }

  const archSpec = modelGraph.capabilities?.arch_spec
  const diffNodeCount = Object.keys(graphDiffMap).length

  return (
    <div
      ref={graphContainerRef}
      style={{ position: 'relative', flex: 1, width: '100%', height: '100%' }}
      data-testid="execution-graph"
    >
      {diffNodeCount > 0 && (
        <div
          data-testid="graph-diff-overlay-bar"
          style={{
            position: 'absolute',
            right: 12,
            top: 12,
            zIndex: 9,
            background: 'rgba(30, 12, 18, 0.92)',
            border: '1px solid rgba(248, 113, 113, 0.55)',
            borderRadius: 7,
            padding: '4px 9px',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 10.5,
            color: '#fecaca',
          }}
        >
          <span className="mono">Diff Overlay: {diffNodeCount} node(s)</span>
          <button
            data-testid="btn-clear-diff-overlay"
            style={{ fontSize: 10, padding: '1px 7px' }}
            onClick={() => setGraphDiffMap({})}
          >
            Clear
          </button>
        </div>
      )}
      {archSpec && (
        <div
          data-testid="graph-arch-banner"
          className="mono"
          style={{
            position: 'absolute',
            left: 12,
            bottom: 12,
            zIndex: 8,
            pointerEvents: 'none',
            background: 'rgba(10, 16, 28, 0.86)',
            backdropFilter: 'blur(8px)',
            border: '1px solid rgba(56, 189, 248, 0.25)',
            borderRadius: 7,
            padding: '4px 10px',
            fontSize: 10,
            color: '#94a3b8',
            display: 'flex',
            gap: 10,
            flexWrap: 'wrap',
          }}
        >
          <span>Norm: <strong style={{ color: '#e2e8f0' }}>{archSpec.norm_type}</strong></span>
          <span>Act: <strong style={{ color: '#e2e8f0' }}>{archSpec.activation}</strong></span>
          <span>Pos: <strong style={{ color: '#ddd6fe' }}>{archSpec.pos_encoding}</strong></span>
          <span>Attn: <strong style={{ color: '#bae6fd' }}>{archSpec.attn_type}</strong></span>
          <span>MLP: <strong style={{ color: '#86efac' }}>{archSpec.mlp_type}</strong></span>
        </div>
      )}
      <ReactFlow
        nodes={nodesWithSelection}
        edges={layoutEdges}
        nodeTypes={nodeTypes}
        onInit={(inst) => {
          rfRef.current = inst
        }}
        onNodeClick={(_evt, node) => {
          if (node.type === 'tensorBlock') selectNode(node.id)
        }}
        fitView
        fitViewOptions={{ padding: 0.14 }}
        minZoom={0.08}
        maxZoom={2.5}
        proOptions={{ hideAttribution: true }}
      >
        <Background color="#1a2436" gap={20} size={1.2} />
        <Controls />
      </ReactFlow>
    </div>
  )
}
