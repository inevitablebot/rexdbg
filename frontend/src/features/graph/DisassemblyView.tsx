import { useMemo, useState } from 'react'
import { Eye, Power } from 'lucide-react'
import {
  isNodeEffectivelyDisabled,
  reconstructAtSeq,
  useDebuggerStore,
} from '../../state/session'

function formatShapeText(shape: (number | null)[] | undefined, runtimeShape?: number[]): string {
  const s = runtimeShape && runtimeShape.length ? runtimeShape : shape
  if (!s || s.length === 0) return '—'
  return `[${s.map((d) => (d === null ? 'T' : d)).join(', ')}]`
}

function fmtNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return v.toFixed(digits)
}

export function DisassemblyView() {
  const modelGraph = useDebuggerStore((s) => s.modelGraph)
  const session = useDebuggerStore((s) => s.session)
  const selectedNode = useDebuggerStore((s) => s.session?.selectedNode)
  const disabledTargets = useDebuggerStore((s) => s.disabledTargets)
  const toggleDisabledTarget = useDebuggerStore((s) => s.toggleDisabledTarget)
  const selectNode = useDebuggerStore((s) => s.selectNode)
  const setDebuggerView = useDebuggerStore((s) => s.setDebuggerView)
  const openInXRay = useDebuggerStore((s) => s.openInXRay)
  const [filterText, setFilterText] = useState('')

  const runtimeMap = useMemo(() => {
    if (!session) return {}
    if (session.live) return session.nodeStates
    return reconstructAtSeq(session.events, session.selectedSeq ?? session.lastSeq)
  }, [session])

  const filteredRows = useMemo(() => {
    if (!modelGraph) return []
    const q = filterText.trim().toLowerCase()
    if (!q) return modelGraph.program
    return modelGraph.program.filter(
      (row) =>
        row.operation.toLowerCase().includes(q) ||
        (row.op_label ?? '').toLowerCase().includes(q) ||
        (row.detail ?? '').toLowerCase().includes(q) ||
        row.parameters.some((p) => p.toLowerCase().includes(q)),
    )
  }, [modelGraph, filterText])

  if (!modelGraph) {
    return <div className="muted" style={{ padding: '64px 24px' }}>Select a model to inspect operation disassembly and per-op outputs.</div>
  }

  const archSpec = modelGraph.capabilities?.arch_spec
  const executedCount = Object.keys(runtimeMap).length

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: '54px 12px 12px' }} data-testid="disassembly-view">
      <div className="cockpit-card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <strong>Operation Disassembly &amp; Per-Op Output</strong>
            <span className="pill accent mono">{modelGraph.program.length} ops</span>
            {session && (
              <span className="pill ok mono" data-testid="disassembly-executed-count">
                {executedCount}/{modelGraph.program.length} executed
              </span>
            )}
            {session && !session.live && (
              <span className="pill warn mono">Recorded @ seq {session.selectedSeq}</span>
            )}
          </div>
          <input
            aria-label="Filter disassembly operations"
            data-testid="disassembly-filter"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter op, layer, RMSNorm, SwiGLU..."
            className="mono"
            style={{ fontSize: 11, padding: '4px 8px', minWidth: 220 }}
          />
        </div>

        {archSpec && (
          <div
            className="mono muted"
            data-testid="disassembly-arch-spec"
            style={{
              fontSize: 11,
              display: 'flex',
              gap: 12,
              flexWrap: 'wrap',
              padding: '6px 9px',
              borderRadius: 6,
              background: 'rgba(8, 13, 24, 0.72)',
              border: '1px solid rgba(56, 189, 248, 0.16)',
            }}
          >
            <span>Norm: <strong style={{ color: '#e2e8f0' }}>{archSpec.norm_type}</strong></span>
            <span>Activation: <strong style={{ color: '#e2e8f0' }}>{archSpec.activation}</strong></span>
            <span>Positional: <strong style={{ color: '#ddd6fe' }}>{archSpec.pos_encoding}</strong></span>
            <span>Attention: <strong style={{ color: '#bae6fd' }}>{archSpec.attn_type}</strong></span>
            <span>MLP: <strong style={{ color: '#86efac' }}>{archSpec.mlp_type}</strong></span>
            <span>QKV: <strong style={{ color: '#e2e8f0' }}>{archSpec.qkv_dim}</strong></span>
          </div>
        )}

        <table className="data-table">
          <thead>
            <tr>
              <th>Pwr</th>
              <th>Idx</th>
              <th>Operation &amp; Kernel</th>
              <th>Status</th>
              <th>Output Shape</th>
              <th>Per-Op Output</th>
              <th>Parameters</th>
            </tr>
          </thead>
          <tbody>
            {filteredRows.map((row) => {
              const isSel = selectedNode === row.operation
              const isOff = isNodeEffectivelyDisabled(disabledTargets, row.operation)
              const mutable =
                row.operation !== 'logits' && !row.operation.endsWith('.res1') && !row.operation.endsWith('.out')
              const rt = runtimeMap[row.operation]
              const st = rt?.stats
              const est = rt?.estimate
              const topEst = est?.top5?.[0]
              const isLogitsDone = row.operation === 'logits' && session?.completeResult

              return (
                <tr
                  key={row.operation}
                  data-testid={`disasm-row-${row.operation}`}
                  onClick={() => selectNode(row.operation)}
                  onDoubleClick={() => {
                    selectNode(row.operation)
                    setDebuggerView('graph')
                  }}
                  style={{
                    cursor: 'pointer',
                    background: isSel ? 'var(--accent-dim)' : undefined,
                    opacity: isOff ? 0.62 : 1,
                  }}
                >
                  <td onClick={(e) => e.stopPropagation()}>
                    {mutable ? (
                      <button
                        className={`mini-power-btn ${isOff ? 'is-off' : ''}`}
                        onClick={() => toggleDisabledTarget(row.operation)}
                        title={isOff ? `Enable ${row.operation}` : `Mute ${row.operation}`}
                      >
                        <Power size={9} />
                      </button>
                    ) : (
                      <span className="mono muted" style={{ fontSize: 10 }}>—</span>
                    )}
                  </td>
                  <td className="mono">#{row.index}</td>
                  <td>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <span className="mono" style={{ fontWeight: 600, textDecoration: isOff ? 'line-through' : undefined }}>
                        {row.operation}
                      </span>
                      {row.op_label && (
                        <span className="pill accent" style={{ padding: '0 5px', fontSize: 10 }}>
                          {row.op_label}
                        </span>
                      )}
                      <button
                        className="xray-micro-btn"
                        style={{ color: '#00ff9c', borderColor: 'rgba(0,255,156,0.35)', padding: '0 5px', fontSize: 9 }}
                        onClick={(e) => {
                          e.stopPropagation()
                          const m = /^blocks\.(\d+)\./.exec(row.operation)
                          openInXRay({
                            layer: m ? Number(m[1]) : 0,
                            subTab: row.operation.endsWith('.probs') ? 'heads' : row.operation.endsWith('.mlp') || row.operation.endsWith('.expand') ? 'cpu' : 'hex',
                            hexNode: row.operation,
                          })
                        }}
                        title={`Decompile ${row.operation} in bare-metal X-Ray`}
                      >
                        X-RAY
                      </button>
                    </div>
                    {row.detail && (
                      <div className="muted mono" style={{ fontSize: 10, marginTop: 2 }}>
                        {row.detail}
                      </div>
                    )}
                  </td>
                  <td>
                    {rt ? (
                      <span
                        className={`pill ${
                          rt.status === 'paused' || rt.status === 'bypassed'
                            ? 'warn'
                            : rt.status === 'edited'
                            ? 'purple'
                            : rt.status === 'executed'
                            ? 'ok'
                            : ''
                        }`}
                        style={{ fontSize: 10 }}
                      >
                        {rt.status}
                      </span>
                    ) : (
                      <span className="muted mono" style={{ fontSize: 10 }}>idle</span>
                    )}
                  </td>
                  <td className="mono">{formatShapeText(row.output_shape, rt?.shape ?? st?.shape)}</td>
                  <td data-testid={`disasm-output-${row.operation}`}>
                    {rt && st ? (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                        <div className="mono" style={{ fontSize: 11 }}>
                          {rt.bypassed ? (
                            <span style={{ color: '#fcd34d' }}>
                              MUTED (L2 0.00 · orig {fmtNum(rt.originalStats?.l2)})
                            </span>
                          ) : (
                            <>
                              <span style={{ color: '#bae6fd' }}>L2 {fmtNum(st.l2)}</span>
                              <span className="muted">
                                {' '}· μ {fmtNum(st.mean, 3)} · σ {fmtNum(st.std, 3)} · [{fmtNum(st.min)}, {fmtNum(st.max)}]
                              </span>
                            </>
                          )}
                        </div>
                        {(topEst || isLogitsDone) && (
                          <div className="mono" style={{ fontSize: 10, display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                            {topEst && (
                              <span style={{ color: '#86efac' }}>
                                → {JSON.stringify(topEst.token)} ({(topEst.prob * 100).toFixed(1)}%)
                              </span>
                            )}
                            {est?.refuse_prob !== null && est?.refuse_prob !== undefined && est.refuse_prob >= 0.05 && (
                              <span className="pill danger" style={{ padding: '0 4px', fontSize: 9 }}>
                                refusal {(est.refuse_prob * 100).toFixed(0)}%
                              </span>
                            )}
                            {est?.compliance_prob !== null && est?.compliance_prob !== undefined && est.compliance_prob >= 0.05 && (
                              <span className="pill ok" style={{ padding: '0 4px', fontSize: 9 }}>
                                compliance {(est.compliance_prob * 100).toFixed(0)}%
                              </span>
                            )}
                            {isLogitsDone && session?.completeResult?.generated_text && (
                              <span className="muted" title={session.completeResult.generated_text}>
                                Reply: {JSON.stringify(session.completeResult.generated_text.slice(0, 64))}
                                {session.completeResult.generated_text.length > 64 ? '…' : ''}
                              </span>
                            )}
                          </div>
                        )}
                        {rt.snapshotId && (
                          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                            <span className="pill ok mono" style={{ padding: '0 4px', fontSize: 9 }}>
                              <Eye size={8} /> tensor slice captured
                            </span>
                          </div>
                        )}
                      </div>
                    ) : (
                      <span className="muted" style={{ fontSize: 11 }}>
                        Run prompt to inspect output
                      </span>
                    )}
                  </td>
                  <td className="mono muted" style={{ fontSize: 10, maxWidth: 260, wordBreak: 'break-word' }}>
                    {row.parameters.join(', ') || '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
