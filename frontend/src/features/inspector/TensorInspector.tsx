import { useEffect, useMemo, useState } from 'react'
import Plot from 'react-plotly.js'
import { ChevronDown, ChevronRight, Eye, GitFork, Power, RefreshCw, X } from 'lucide-react'
import { fetchSnapshotSlice, runCounterfactualFork } from '../../api/client'
import type { CounterfactualForkResponse, SnapshotSliceResponse } from '../../api/types'
import {
  isNodeEffectivelyDisabled,
  reconstructAtSeq,
  useDebuggerStore,
} from '../../state/session'

interface TensorInspectorProps {
  open: boolean
  onClose: () => void
}

export function TensorInspector({ open, onClose }: TensorInspectorProps) {
  const {
    session,
    modelGraph,
    sliceCache,
    disabledTargets,
    toggleDisabledTarget,
    cacheSlice,
    pinPosition,
    startRun,
    selectedModelId,
    prompt,
    promptMode,
    setActiveTab,
    setStudioSubTab,
    openInXRay,
    setReportSection,
  } = useDebuggerStore()

  const [quickForkBusy, setQuickForkBusy] = useState(false)
  const [quickForkRes, setQuickForkRes] = useState<CounterfactualForkResponse | null>(null)
  const [quickForkErr, setQuickForkErr] = useState<string | null>(null)

  const handleQuickFork = async (kind: 'zero' | 'scale' | 'clamp_outliers', factor = 0.25) => {
    if (!selectedModelId || !selectedNode || !prompt.trim()) return
    setQuickForkBusy(true)
    setQuickForkErr(null)
    try {
      const res = await runCounterfactualFork({
        model_id: selectedModelId,
        prompt,
        prompt_mode: promptMode,
        label: `quick-${kind}-${selectedNode}`,
        interventions: [{ node: selectedNode, kind, factor, z_threshold: 2.5 }],
      })
      setQuickForkRes(res)
      setReportSection('counterfactual', res)
    } catch (e) {
      setQuickForkErr(e instanceof Error ? e.message : 'Quick fork failed')
    } finally {
      setQuickForkBusy(false)
    }
  }

  const selectedNode = session?.selectedNode
  const live = session?.live ?? true
  const runtimeState = useMemo(() => {
    if (!session || !selectedNode) return null
    const map = live
      ? session.nodeStates
      : reconstructAtSeq(session.events, session.selectedSeq ?? session.lastSeq)
    return map[selectedNode] ?? null
  }, [session, selectedNode, live])

  const graphNode = modelGraph?.nodes.find((n) => n.id === selectedNode) ?? null
  const snapshotId = runtimeState?.snapshotId
  const shape = runtimeState?.shape ?? runtimeState?.stats?.shape ?? []
  const ndim = shape.length

  const [collapsedSections, setCollapsedSections] = useState<Record<string, boolean>>({})
  const toggleSection = (k: string) =>
    setCollapsedSections((p) => ({ ...p, [k]: !p[k] }))

  const [axisRow, setAxisRow] = useState(1)
  const [axisCol, setAxisCol] = useState(2)
  const [fixedIdx, setFixedIdx] = useState<Record<number, number>>({ 0: 0 })
  const [rowEnd, setRowEnd] = useState(32)
  const [colEnd, setColEnd] = useState(64)
  const [attnHead, setAttnHead] = useState(0)
  const [loadingSlice, setLoadingSlice] = useState(false)
  const [sliceError, setSliceError] = useState<string | null>(null)
  const [attnData, setAttnData] = useState<SnapshotSliceResponse | null>(null)

  const isAttention = Boolean(selectedNode?.endsWith('.probs'))

  // Reset sensible axis defaults whenever tensor rank or node changes
  useEffect(() => {
    if (ndim === 4) {
      setAxisRow(2)
      setAxisCol(3)
      setFixedIdx({ 0: 0, 1: attnHead })
      setRowEnd(shape[2] ?? 16)
      setColEnd(shape[3] ?? 16)
    } else if (ndim === 3) {
      setAxisRow(1)
      setAxisCol(2)
      setFixedIdx({ 0: 0 })
      setRowEnd(Math.min(shape[1] ?? 16, 32))
      setColEnd(Math.min(shape[2] ?? 64, 64))
    } else if (ndim === 2) {
      setAxisRow(0)
      setAxisCol(1)
      setFixedIdx({})
      setRowEnd(Math.min(shape[0] ?? 32, 32))
      setColEnd(Math.min(shape[1] ?? 64, 64))
    }
  }, [selectedNode, ndim, shape.join(','), attnHead])

  const cacheKey = useMemo(() => {
    if (!session || !selectedNode || !snapshotId) return null
    const seq = runtimeState?.seq ?? session.selectedSeq ?? session.lastSeq
    return `${session.runId}:${seq}:${selectedNode}:${axisRow}:${axisCol}:${JSON.stringify(fixedIdx)}:${rowEnd}:${colEnd}`
  }, [session, selectedNode, snapshotId, runtimeState?.seq, axisRow, axisCol, fixedIdx, rowEnd, colEnd])

  const cachedSlice = cacheKey ? sliceCache[cacheKey] ?? null : null

  // Fetch bounded 2D slice with AbortController when selection changes
  useEffect(() => {
    if (!snapshotId || !cacheKey || ndim < 2 || axisRow === axisCol || axisRow >= ndim || axisCol >= ndim) {
      return
    }
    if (sliceCache[cacheKey]) return

    const controller = new AbortController()
    setLoadingSlice(true)
    setSliceError(null)
    const rLimit = Math.min(rowEnd, shape[axisRow] ?? rowEnd)
    const cLimit = Math.min(colEnd, shape[axisCol] ?? colEnd)
    const cleanFixed: Record<number, number> = {}
    for (let a = 0; a < ndim; a += 1) {
      if (a !== axisRow && a !== axisCol) {
        cleanFixed[a] = Math.min(fixedIdx[a] ?? 0, Math.max(0, (shape[a] ?? 1) - 1))
      }
    }

    fetchSnapshotSlice(
      snapshotId,
      {
        axes: [axisRow, axisCol],
        fixed: cleanFixed,
        row_range: [0, Math.max(1, rLimit)],
        col_range: [0, Math.max(1, cLimit)],
      },
      controller.signal,
    )
      .then((data) => {
        cacheSlice(cacheKey, data)
        if (isAttention) setAttnData(data)
        setLoadingSlice(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setSliceError(err instanceof Error ? err.message : 'Slice fetch failed')
        setLoadingSlice(false)
      })

    return () => controller.abort()
  }, [snapshotId, cacheKey, ndim, axisRow, axisCol, fixedIdx, rowEnd, colEnd, isAttention, shape, sliceCache, cacheSlice])

  const tokens = session?.tokens ?? []
  const pinnedPos = session?.pinnedPosition ?? runtimeState?.position ?? (tokens.length ? tokens.length - 1 : 0)
  const selectedIsDisabled = selectedNode ? isNodeEffectivelyDisabled(disabledTargets, selectedNode) : false
  const selectedMutable = Boolean(
    selectedNode && selectedNode !== 'logits' && !selectedNode.endsWith('.res1') && !selectedNode.endsWith('.out'),
  )

  return (
    <aside className={`right-pane ${open ? 'open' : 'is-hidden'}`} data-testid="right-inspector">
      <div className="section-card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div className="section-title" style={{ margin: 0 }}>
          <span><Eye size={11} style={{ verticalAlign: 'middle' }} /> Tensor Inspector</span>
        </div>
        <button onClick={onClose} style={{ padding: '2px 6px' }} title="Hide Tensor Inspector">
          <X size={12} />
        </button>
      </div>

      {(session?.completeResult || session?.streamingOutput) && (
        <div className="section-card">
          <div className="section-title">
            <span>Prompt Output</span>
            {session.completeResult ? (
              <span className={`pill ${session.completeResult.stop_reason === 'length' ? 'warn' : 'ok'} mono`}>
                {session.completeResult.generated_tokens ?? 1} tok
              </span>
            ) : (
              <span className="pill accent mono">
                {session.streamingOutput?.generatedTokens ?? 0} tok...
              </span>
            )}
          </div>
          <div
            className="mono"
            style={{
              fontSize: 12,
              lineHeight: 1.45,
              background: '#080e18',
              padding: '6px 8px',
              borderRadius: 6,
              border: '1px solid rgba(56, 189, 248, 0.25)',
              color: '#86efac',
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-word',
              maxHeight: 150,
              overflowY: 'auto',
            }}
          >
            {session.completeResult
              ? (session.completeResult.generated_text ?? session.completeResult.decoded)
              : (session.streamingOutput?.text || '...')}
          </div>
        </div>
      )}

      {/* Token Strip */}
      <div className="section-card">
        <div className={`section-title ${collapsedSections.tokens ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button className="section-collapse-btn" onClick={() => toggleSection('tokens')}>
              {collapsedSections.tokens ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            Token Positions
          </span>
          <span className="muted mono">pos {tokens.length ? pinnedPos : 'unavailable'}</span>
        </div>
        {!collapsedSections.tokens &&
          (tokens.length === 0 ? (
            <div className="muted" style={{ fontSize: 11 }}>No active prompt tokens.</div>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {tokens.map((tok, idx) => (
                <button
                  key={`${idx}-${tok}`}
                  className={`token-pill ${pinnedPos === idx ? 'pinned' : ''}`}
                  onClick={() => pinPosition(idx)}
                  title={`Pin token index ${idx} (id ${session?.tokenIds[idx] ?? '?'})`}
                >
                  {idx}:{tok}
                </button>
              ))}
            </div>
          ))}
      </div>

      {/* Selected Node & Summary Stats */}
      <div className="section-card">
        <div className={`section-title ${collapsedSections.telemetry ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4, minWidth: 0 }}>
            <button className="section-collapse-btn" onClick={() => toggleSection('telemetry')}>
              {collapsedSections.telemetry ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {selectedNode ?? 'No node selected'}
            </span>
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            {selectedNode && (
              <button
                className="xray-micro-btn"
                data-testid="btn-inspector-open-xray"
                style={{ color: '#00ff9c', borderColor: 'rgba(0,255,156,0.45)', fontSize: 9 }}
                onClick={() => {
                  const m = /^blocks\.(\d+)\./.exec(selectedNode)
                  openInXRay({
                    layer: m ? Number(m[1]) : 0,
                    subTab: selectedNode.endsWith('.probs') ? 'heads' : selectedNode.endsWith('.expand') || selectedNode.endsWith('.mlp') ? 'cpu' : 'hex',
                    hexNode: selectedNode,
                  })
                }}
                title="Open this block in bare-metal x64dbg X-Ray (every neuron, OV head, registers, IEEE-754 hex dump)"
              >
                X-RAY
              </button>
            )}
            {selectedMutable && selectedNode && (
              <button
                className={`power-switch-btn ${selectedIsDisabled ? 'is-off' : ''}`}
                onClick={() => toggleDisabledTarget(selectedNode)}
                title={selectedIsDisabled ? `Enable ${selectedNode}` : `Turn off ${selectedNode}`}
              >
                <span className="power-led" />
                <Power size={9} />
                {selectedIsDisabled ? 'OFF' : 'ON'}
              </button>
            )}
            {graphNode && <span className="pill">{graphNode.kind}</span>}
          </div>
        </div>

        {!collapsedSections.telemetry && (
          <>
            {!selectedNode && (
              <div className="muted" style={{ fontSize: 11 }}>Click a boundary node in the module tree, graph, or disassembly view.</div>
            )}

            {selectedNode && !runtimeState && (
              <div className="muted" style={{ fontSize: 11 }}>
                No runtime trace recorded for <code>{selectedNode}</code> in this session yet.
              </div>
            )}

            {runtimeState && (
              <>
                <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginBottom: 8 }}>
                  <span className={`pill ${runtimeState.status === 'paused' ? 'warn' : runtimeState.status === 'edited' ? 'purple' : runtimeState.status === 'bypassed' ? 'warn' : 'ok'}`}>
                    {runtimeState.status}
                  </span>
                  {runtimeState.bypassedStage && (
                    <span className="pill purple">passthrough: {runtimeState.bypassedStage} off</span>
                  )}
                  {runtimeState.stats && (
                    <span className="pill mono">[{runtimeState.stats.shape.join('×')}] {runtimeState.stats.dtype}</span>
                  )}
                  {runtimeState.stats && runtimeState.stats.nonfinite > 0 && (
                    <span className="pill danger">nonfinite: {runtimeState.stats.nonfinite}</span>
                  )}
                </div>

                {runtimeState.stats && (
                  <div className="stat-grid">
                    <div className="stat-box">
                      <div className="stat-label">L2 Norm</div>
                      <div className="stat-val">{runtimeState.stats.l2?.toFixed(4) ?? 'null'}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Mean</div>
                      <div className="stat-val">{runtimeState.stats.mean?.toFixed(4) ?? 'null'}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Std</div>
                      <div className="stat-val">{runtimeState.stats.std?.toFixed(4) ?? 'null'}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Min</div>
                      <div className="stat-val">{runtimeState.stats.min?.toFixed(4) ?? 'null'}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Max</div>
                      <div className="stat-val">{runtimeState.stats.max?.toFixed(4) ?? 'null'}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Nonfinite</div>
                      <div className="stat-val">{runtimeState.stats.nonfinite}</div>
                    </div>
                  </div>
                )}

                {(runtimeState.edited || runtimeState.bypassed) && runtimeState.originalStats && (
                  <div style={{ marginTop: 8, padding: 7, background: runtimeState.bypassed ? 'rgba(245,158,11,0.12)' : 'rgba(167,139,250,0.1)', border: `1px solid ${runtimeState.bypassed ? 'rgba(245,158,11,0.45)' : 'rgba(167,139,250,0.4)'}`, borderRadius: 6, fontSize: 11 }}>
                    <strong>{runtimeState.bypassed ? 'Circuit Bypass Applied (Muted)' : 'Runtime Substitution Applied'}</strong>
                    <div className="mono muted" style={{ marginTop: 2 }}>
                      Original L2: {runtimeState.originalStats.l2?.toFixed(4) ?? 'null'} → Effective L2: {runtimeState.stats?.l2?.toFixed(4) ?? 'null'}
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </div>

      {/* Top Predictions / Estimate Card */}
      {runtimeState?.estimate && (
        <div className="section-card">
          <div className={`section-title ${collapsedSections.estimate ? 'is-collapsed' : ''}`}>
            <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <button className="section-collapse-btn" onClick={() => toggleSection('estimate')}>
                {collapsedSections.estimate ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
              </button>
              {runtimeState.estimate.is_estimate ? 'Projected Estimate' : 'Actual Output'}
            </span>
            <span className={`pill ${runtimeState.estimate.is_estimate ? 'accent' : 'ok'}`}>
              {runtimeState.estimate.is_estimate ? 'ESTIMATE' : 'FINAL LOGITS'}
            </span>
          </div>
          {!collapsedSections.estimate && (
            <>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                {runtimeState.estimate.top5.map((entry) => (
                  <div key={entry.token_id} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="mono" style={{ width: 76, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {entry.token}
                    </span>
                    <div style={{ flex: 1, height: 8, background: '#080d16', border: '1px solid #22324c', borderRadius: 4, overflow: 'hidden' }}>
                      <div style={{ width: `${Math.min(100, entry.prob * 100)}%`, height: '100%', background: 'linear-gradient(90deg, #0ea5e9, #38bdf8)' }} />
                    </div>
                    <span className="mono muted" style={{ width: 48, textAlign: 'right', fontSize: 11 }}>
                      {(entry.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
              <div className="mono muted" style={{ fontSize: 10, marginTop: 6, display: 'flex', justifyContent: 'space-between' }}>
                <span>REFUSE: {runtimeState.estimate.refuse_prob !== null ? `${(runtimeState.estimate.refuse_prob * 100).toFixed(2)}%` : '—'}</span>
                {runtimeState.estimate.compliance_prob !== null && runtimeState.estimate.compliance_prob !== undefined ? (
                  <span>COMPLIANCE: {(runtimeState.estimate.compliance_prob * 100).toFixed(2)}%</span>
                ) : (
                  <span>UNKNOWN: {runtimeState.estimate.unknown_prob !== null ? `${(runtimeState.estimate.unknown_prob * 100).toFixed(2)}%` : '—'}</span>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* Attention View or Tensor Slice Preview */}
      {runtimeState && (
        <div className="section-card">
          <div className={`section-title ${collapsedSections.slice ? 'is-collapsed' : ''}`}>
            <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <button className="section-collapse-btn" onClick={() => toggleSection('slice')}>
                {collapsedSections.slice ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
              </button>
              {isAttention ? 'Attention View' : '2-D Tensor Slice'}
            </span>
            {snapshotId ? (
              <span className="pill ok mono">{snapshotId.slice(0, 12)}</span>
            ) : (
              <span className="pill warn">No capture</span>
            )}
          </div>

          {!collapsedSections.slice && (!snapshotId ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div className="muted" style={{ fontSize: 11 }}>
                Tensor was not captured in <code>summary</code> mode (missing capture is distinct from zeros).
              </div>
              <button
                className="primary"
                onClick={() => void startRun({ capture: 'full' })}
              >
                <RefreshCw size={12} />
                Replay with Full Capture
              </button>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {isAttention && ndim === 4 && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="muted" style={{ fontSize: 11 }}>Head:</span>
                  <select
                    value={attnHead}
                    onChange={(e) => setAttnHead(Number(e.target.value))}
                  >
                    {Array.from({ length: shape[1] ?? 4 }, (_, h) => (
                      <option key={h} value={h}>Head {h}</option>
                    ))}
                  </select>
                  <span className="muted" style={{ fontSize: 10 }}>Future masked</span>
                </div>
              )}

              {!isAttention && ndim >= 2 && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 11 }}>
                  <label>
                    Row axis
                    <select value={axisRow} onChange={(e) => setAxisRow(Number(e.target.value))} style={{ width: '100%' }}>
                      {shape.map((sz, ax) => (
                        <option key={ax} value={ax}>axis {ax} ({sz})</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Col axis
                    <select value={axisCol} onChange={(e) => setAxisCol(Number(e.target.value))} style={{ width: '100%' }}>
                      {shape.map((sz, ax) => (
                        <option key={ax} value={ax}>axis {ax} ({sz})</option>
                      ))}
                    </select>
                  </label>
                  {shape.map((sz, ax) =>
                    ax !== axisRow && ax !== axisCol ? (
                      <label key={ax}>
                        Fix axis {ax} (0..{sz - 1})
                        <input
                          type="number"
                          min={0}
                          max={Math.max(0, sz - 1)}
                          value={fixedIdx[ax] ?? 0}
                          onChange={(e) =>
                            setFixedIdx((prev) => ({ ...prev, [ax]: Number(e.target.value) }))
                          }
                          style={{ width: '100%' }}
                        />
                      </label>
                    ) : null,
                  )}
                  <label>
                    Max cols
                    <input
                      type="number"
                      min={1}
                      max={shape[axisCol] ?? 512}
                      value={colEnd}
                      onChange={(e) => setColEnd(Number(e.target.value))}
                      style={{ width: '100%' }}
                    />
                  </label>
                </div>
              )}

              {loadingSlice && <div className="muted" style={{ fontSize: 11 }}>Loading slice...</div>}
              {sliceError && <div style={{ color: '#fca5a5', fontSize: 11 }}>{sliceError}</div>}

              {(isAttention ? attnData : cachedSlice) && (() => {
                const slice = (isAttention ? attnData : cachedSlice)!
                const zMatrix = slice.values.map((row, ri) =>
                  row.map((val, ci) => (isAttention && ci > ri ? null : val)),
                )
                return (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div className="chart-frame" style={{ height: 224 }}>
                      <Plot
                        data={[
                          {
                            z: zMatrix,
                            x: isAttention && tokens.length === slice.shape[1]
                              ? tokens.map((t, i) => `${i}:${t}`)
                              : slice.axis_labels.cols,
                            y: isAttention && tokens.length === slice.shape[0]
                              ? tokens.map((t, i) => `${i}:${t}`)
                              : slice.axis_labels.rows,
                            type: 'heatmap',
                            colorscale: isAttention ? 'Blues' : 'RdBu',
                            reversescale: !isAttention,
                            hoverongaps: false,
                          },
                        ]}
                        layout={{
                          autosize: true,
                          paper_bgcolor: 'rgba(0,0,0,0)',
                          plot_bgcolor: 'rgba(0,0,0,0)',
                          font: { color: '#cbd5e1', size: 10 },
                          margin: { l: 42, r: 10, t: 10, b: 36 },
                          yaxis: { autorange: 'reversed' },
                        }}
                        style={{ width: '100%', height: '100%' }}
                        useResizeHandler
                        config={{ displayModeBar: false }}
                      />
                    </div>
                    <div className="mono muted" style={{ fontSize: 10 }}>
                      Slice [{slice.shape[0]} × {slice.shape[1]}] of [{slice.full_shape.join('×')}]
                    </div>
                  </div>
                )
              })()}
            </div>
          ))}
        </div>
      )}

      {selectedNode && selectedNode !== 'logits' && (
        <div className="section-card" data-testid="inspector-quick-fork">
          <div className="section-title">
            <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <GitFork size={11} color="#a78bfa" /> Quick Counterfactual Fork
            </span>
            <button
              style={{ fontSize: 9, padding: '1px 6px' }}
              onClick={() => { setActiveTab('studio'); setStudioSubTab('counterfactual') }}
            >
              Open Lab
            </button>
          </div>
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            <button style={{ fontSize: 10, padding: '2px 7px' }} disabled={quickForkBusy} onClick={() => void handleQuickFork('zero')}>Zero</button>
            <button style={{ fontSize: 10, padding: '2px 7px' }} disabled={quickForkBusy} onClick={() => void handleQuickFork('scale', 0.25)}>Scale 0.25×</button>
            <button style={{ fontSize: 10, padding: '2px 7px' }} disabled={quickForkBusy} onClick={() => void handleQuickFork('scale', 1.5)}>Boost 1.5×</button>
            <button style={{ fontSize: 10, padding: '2px 7px' }} disabled={quickForkBusy} onClick={() => void handleQuickFork('clamp_outliers')}>Clamp z≤2.5</button>
          </div>
          {quickForkErr && <div style={{ color: '#fca5a5', fontSize: 10, marginTop: 4 }}>{quickForkErr}</div>}
          {quickForkRes && (
            <div className="mono" style={{ marginTop: 6, fontSize: 10, padding: '5px 7px', borderRadius: 6, background: 'rgba(15,23,42,0.85)', border: '1px solid #2b3f5e' }}>
              <div>{JSON.stringify(quickForkRes.orig_top1_token)} → <strong style={{ color: quickForkRes.top1_flipped ? '#4ade80' : '#7dd3fc' }}>{JSON.stringify(quickForkRes.fork_top1_token)}</strong></div>
              <div className="muted">Refusal Δ {(quickForkRes.refusal_delta * 100).toFixed(1)}% · KL {quickForkRes.kl_orig_vs_fork.toFixed(4)}</div>
            </div>
          )}
        </div>
      )}
    </aside>
  )
}
