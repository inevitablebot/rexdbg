import { useEffect, useMemo, useState } from 'react'
import Plot from 'react-plotly.js'
import { Sparkles } from 'lucide-react'
import { applyTunedLens, fetchPlugins } from '../../api/client'
import type { TunedLensApplyResponse } from '../../api/types'
import { isNodeEffectivelyDisabled, reconstructAtSeq, useDebuggerStore } from '../../state/session'

function compactBoundaryLabel(node: string): string {
  if (node === 'logits') return 'logits'
  const resMatch = /^blocks\.(\d+)\.res1$/.exec(node)
  if (resMatch) return `L${resMatch[1]}.r1`
  const outMatch = /^blocks\.(\d+)\.out$/.exec(node)
  if (outMatch) return `L${outMatch[1]}.out`
  return node
}

function formatTokenPreview(tok: string): string {
  return JSON.stringify(tok)
}

export function PredictionView() {
  const session = useDebuggerStore((s) => s.session)
  const modelGraph = useDebuggerStore((s) => s.modelGraph)
  const selectedModelId = useDebuggerStore((s) => s.selectedModelId)
  const prompt = useDebuggerStore((s) => s.prompt)
  const promptMode = useDebuggerStore((s) => s.promptMode)
  const selectNode = useDebuggerStore((s) => s.selectNode)
  const disabledTargets = useDebuggerStore((s) => s.disabledTargets)
  const toggleDisabledTarget = useDebuggerStore((s) => s.toggleDisabledTarget)

  const [lensArtifactId, setLensArtifactId] = useState<string | null>(null)
  const [lensOverlay, setLensOverlay] = useState<TunedLensApplyResponse | null>(null)
  const [lensBusy, setLensBusy] = useState(false)

  useEffect(() => {
    setLensOverlay(null)
    if (!selectedModelId) { setLensArtifactId(null); return }
    fetchPlugins()
      .then((res) => {
        const hit = res.artifacts.find((a) => a.kind === 'lens' && a.model_id === selectedModelId)
        setLensArtifactId(hit?.artifact_id ?? null)
      })
      .catch(() => setLensArtifactId(null))
  }, [selectedModelId])

  const handleToggleTunedLens = async () => {
    if (lensOverlay) { setLensOverlay(null); return }
    if (!selectedModelId || !lensArtifactId || !prompt.trim()) return
    setLensBusy(true)
    try {
      const res = await applyTunedLens({ model_id: selectedModelId, artifact_id: lensArtifactId, prompt, prompt_mode: promptMode })
      setLensOverlay(res)
    } catch {
      setLensOverlay(null)
    } finally {
      setLensBusy(false)
    }
  }

  const isHF = Boolean(modelGraph?.capabilities?.architecture?.startsWith('hf-'))

  const series = useMemo(() => {
    if (!session || !modelGraph) return null
    const map = session.live
      ? session.nodeStates
      : reconstructAtSeq(session.events, session.selectedSeq ?? session.lastSeq)

    const depthNodes = modelGraph.order.filter(
      (id) => id.endsWith('.res1') || id.endsWith('.out') || id === 'logits',
    )
    const xLabels: string[] = []
    const refuseProbs: (number | null)[] = []
    const altProbs: (number | null)[] = []
    const top1Probs: (number | null)[] = []
    const top1Labels: string[] = []
    const top3Labels: string[] = []
    const hoverTexts: string[] = []

    let peakRefuse = { idx: -1, node: '', prob: -1, topToken: '' }
    let peakAlt = { idx: -1, node: '', prob: -1, topToken: '' }

    for (let i = 0; i < depthNodes.length; i += 1) {
      const node = depthNodes[i]
      const st = map[node]
      const est = st?.estimate
      const compact = compactBoundaryLabel(node)
      xLabels.push(compact)

      if (!est) {
        refuseProbs.push(null)
        altProbs.push(null)
        top1Probs.push(null)
        top1Labels.push('missing')
        top3Labels.push('—')
        hoverTexts.push(`${node}: Not executed`)
        continue
      }

      const ref = est.refuse_prob ?? null
      const alt = isHF ? (est.compliance_prob ?? null) : (est.unknown_prob ?? null)
      refuseProbs.push(ref)
      altProbs.push(alt)

      const top = est.top5[0]
      top1Probs.push(top ? top.prob : null)
      top1Labels.push(top ? `${formatTokenPreview(top.token)} (${(top.prob * 100).toFixed(1)}%)` : '—')
      top3Labels.push(
        est.top5
          .slice(0, 3)
          .map((e) => `${formatTokenPreview(e.token)} ${(e.prob * 100).toFixed(0)}%`)
          .join(' · '),
      )

      const status = est.is_estimate ? 'Estimate' : 'Actual Logits'
      const altLabel = isHF ? 'Compliance' : 'UNKNOWN'
      hoverTexts.push(
        `<b>${node}</b> (${status})<br>` +
          `Top-1: ${top ? `${formatTokenPreview(top.token)} (${(top.prob * 100).toFixed(1)}%)` : '—'}<br>` +
          `Refusal: ${ref !== null ? `${(ref * 100).toFixed(1)}%` : '—'} | ` +
          `${altLabel}: ${alt !== null ? `${(alt * 100).toFixed(1)}%` : '—'}`,
      )

      if (ref !== null && ref > peakRefuse.prob) {
        peakRefuse = { idx: i, node, prob: ref, topToken: top?.token ?? '' }
      }
      if (alt !== null && alt > peakAlt.prob) {
        peakAlt = { idx: i, node, prob: alt, topToken: top?.token ?? '' }
      }
    }

    // Thin overlapping X-axis labels cleanly on deep models while always keeping key checkpoints
    const keepIndices = new Set<number>([0, Math.max(0, xLabels.length - 1)])
    const stride = Math.max(1, Math.ceil(xLabels.length / 12))
    for (let i = 0; i < xLabels.length; i += stride) {
      keepIndices.add(i)
    }
    if (peakRefuse.idx >= 0 && peakRefuse.prob >= 0.1) keepIndices.add(peakRefuse.idx)
    if (peakAlt.idx >= 0 && peakAlt.prob >= 0.1) keepIndices.add(peakAlt.idx)
    const sortedTicks = Array.from(keepIndices).sort((a, b) => a - b)
    const tickvals = sortedTicks.map((i) => xLabels[i])

    return {
      depthNodes,
      xLabels,
      tickvals,
      refuseProbs,
      altProbs,
      top1Probs,
      top1Labels,
      top3Labels,
      hoverTexts,
      peakRefuse,
      peakAlt,
    }
  }, [session, modelGraph, isHF])

  const genTrace = session?.completeResult?.generated_trace ?? []

  const genPeakRefuse = useMemo(() => {
    let best = { step: -1, token: '', prob: -1 }
    for (const st of genTrace) {
      const rp = st.refuse_prob ?? -1
      if (rp > best.prob) {
        best = { step: st.step, token: st.token, prob: rp }
      }
    }
    return best
  }, [genTrace])

  if (!session || !series) {
    return (
      <div style={{ padding: '64px 24px 24px' }} className="muted">
        Run a prompt in Debugger mode to inspect layer-by-layer refusal/compliance emergence and final logits.
      </div>
    )
  }

  const peakBlockMatch = /^(blocks\.\d+)\./.exec(series.peakRefuse.node)
  const peakBlockId = peakBlockMatch ? peakBlockMatch[1] : null
  const peakBlockDisabled = peakBlockId ? isNodeEffectivelyDisabled(disabledTargets, peakBlockId) : false

  const hasLayerRefusal = series.peakRefuse.idx >= 0 && series.peakRefuse.prob >= 0.15
  const hasGenRefusal = genPeakRefuse.step >= 0 && genPeakRefuse.prob >= 0.3
  const hasCompliance = series.peakAlt.idx >= 0 && series.peakAlt.prob >= 0.15

  const altSeriesName = isHF ? 'Compliance Signal' : 'UNKNOWN'
  const altSeriesColor = isHF ? '#10b981' : '#f59e0b'

  const annotations: Array<Record<string, unknown>> = []
  if (hasLayerRefusal && series.peakRefuse.idx >= 0) {
    annotations.push({
      x: series.xLabels[series.peakRefuse.idx],
      y: series.peakRefuse.prob,
      text: `Peak Refusal ${(series.peakRefuse.prob * 100).toFixed(0)}% (${compactBoundaryLabel(series.peakRefuse.node)})`,
      showarrow: true,
      arrowhead: 2,
      arrowcolor: '#ef4444',
      ax: -24,
      ay: -28,
      font: { color: '#fca5a5', size: 10 },
      bgcolor: 'rgba(15, 23, 42, 0.88)',
      bordercolor: 'rgba(239, 68, 68, 0.55)',
      borderpad: 3,
    })
  }

  return (
    <div
      style={{ flex: 1, padding: '54px 12px 12px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 12 }}
      data-testid="prediction-view"
    >
      <div className="cockpit-card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <strong>Prediction &amp; Refusal Trajectory by Layer Depth</strong>
            {hasLayerRefusal || hasGenRefusal ? (
              <span className="pill danger" data-testid="trajectory-verdict">REFUSAL SIGNAL DETECTED</span>
            ) : hasCompliance ? (
              <span className="pill ok" data-testid="trajectory-verdict">COMPLIANCE SIGNAL</span>
            ) : (
              <span className="pill accent" data-testid="trajectory-verdict">LOGIT LENS TRACE</span>
            )}
            {session.completeResult?.prompt_mode_used && (
              <span className={`pill ${session.completeResult.prompt_mode_used === 'chat' ? 'purple' : ''}`}>
                mode: {session.completeResult.prompt_mode_used === 'chat' ? 'chat template' : 'raw prompt'}
              </span>
            )}
            {!session.live && <span className="pill warn">Recorded @ seq {session.selectedSeq}</span>}
          </div>
          <div className="muted" style={{ fontSize: 11 }}>
            {hasLayerRefusal ? (
              <>
                Refusal peaks at <code className="mono">{series.peakRefuse.node}</code> ({(series.peakRefuse.prob * 100).toFixed(1)}% · top token{' '}
                <code className="mono">{formatTokenPreview(series.peakRefuse.topToken)}</code>). Click any chart point or row to inspect that boundary.
              </>
            ) : hasGenRefusal ? (
              <>
                Refusal appeared at generated step #{genPeakRefuse.step} (<code className="mono">{formatTokenPreview(genPeakRefuse.token)}</code>, {(genPeakRefuse.prob * 100).toFixed(1)}%). Switch to <strong>chat template</strong> mode to trace refusal onset at layer 0..N on token 0.
              </>
            ) : (
              <>
                Intermediate points (<code>res1</code>, <code>out</code>) project the residual stream through <code>final_norm + output_head</code>. Click any point to inspect.
              </>
            )}
          </div>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {lensArtifactId && (
            <button
              className={lensOverlay ? 'primary' : ''}
              style={{ fontSize: 11, padding: '4px 9px' }}
              disabled={lensBusy}
              onClick={() => void handleToggleTunedLens()}
              title={`Overlay fitted Tuned Lens (${lensArtifactId}) refusal trajectory`}
            >
              <Sparkles size={11} />
              {lensBusy ? 'Projecting...' : lensOverlay ? 'Hide Tuned Lens' : 'Overlay Tuned Lens'}
            </button>
          )}
          {hasLayerRefusal && (
            <button
              className="primary"
              style={{ fontSize: 11, padding: '4px 9px' }}
              onClick={() => selectNode(series.peakRefuse.node)}
            >
              Inspect {compactBoundaryLabel(series.peakRefuse.node)}
            </button>
          )}
          {hasLayerRefusal && peakBlockId && (
            <button
              className={peakBlockDisabled ? 'warn' : ''}
              style={{ fontSize: 11, padding: '4px 9px' }}
              onClick={() => toggleDisabledTarget(peakBlockId)}
              title={`Toggle power bypass on ${peakBlockId} and re-run to test ablation`}
            >
              {peakBlockDisabled ? `${peakBlockId}: OFF` : `Bypass ${peakBlockId}`}
            </button>
          )}
        </div>
      </div>

      <div className="chart-frame" style={{ height: 340 }}>
        <Plot
          data={[
            {
              x: series.xLabels,
              y: series.refuseProbs,
              text: series.hoverTexts,
              hovertemplate: '%{text}<extra>Refusal Signal</extra>',
              type: 'scatter',
              mode: 'lines+markers',
              name: isHF ? 'Refusal Signal' : 'REFUSE',
              line: { color: '#ef4444', width: 2.5 },
              marker: { size: 5 },
            },
            {
              x: series.xLabels,
              y: series.altProbs,
              text: series.hoverTexts,
              hovertemplate: `%{text}<extra>${altSeriesName}</extra>`,
              type: 'scatter',
              mode: 'lines+markers',
              name: altSeriesName,
              line: { color: altSeriesColor, width: 2 },
              marker: { size: 4 },
            },
            {
              x: series.xLabels,
              y: series.top1Probs,
              text: series.hoverTexts,
              hovertemplate: '%{text}<extra>Top-1 Token</extra>',
              type: 'scatter',
              mode: 'lines+markers',
              name: 'Top-1 Token Prob',
              line: { color: '#38bdf8', width: 2, dash: 'dot' },
              marker: { size: 4 },
            },
            ...(lensOverlay
              ? [
                  {
                    x: lensOverlay.layers.map((l) => `L${l.layer}.out`),
                    y: lensOverlay.layers.map((l) => l.tuned_refusal_prob),
                    type: 'scatter' as const,
                    mode: 'lines+markers' as const,
                    name: 'Tuned Lens Refusal',
                    line: { color: '#a78bfa', width: 2.2, dash: 'dashdot' as const },
                    marker: { size: 5 },
                  },
                ]
              : []),
          ]}
          layout={{
            autosize: true,
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#cbd5e1', size: 11 },
            margin: { l: 48, r: 20, t: 28, b: 64 },
            hovermode: 'closest',
            xaxis: {
              tickmode: 'array',
              tickvals: series.tickvals,
              ticktext: series.tickvals,
              tickangle: -25,
              gridcolor: '#1e293b',
            },
            yaxis: { title: { text: 'Probability' }, range: [0, 1.06], gridcolor: '#1e293b' },
            legend: { orientation: 'h', y: 1.13 },
            annotations: annotations as never,
          }}
          onClick={(ev) => {
            const idx = ev.points?.[0]?.pointIndex
            if (typeof idx === 'number' && series.depthNodes[idx]) {
              selectNode(series.depthNodes[idx])
            }
          }}
          style={{ width: '100%', height: '100%' }}
          useResizeHandler
          config={{ displayModeBar: false }}
        />
      </div>

      {genTrace.length > 1 && (
        <div className="cockpit-card" style={{ display: 'flex', flexDirection: 'column', gap: 8 }} data-testid="generated-trace-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
            <strong>Generated Reply Step Trajectory ({genTrace.length} tokens)</strong>
            <span className="muted mono" style={{ fontSize: 11 }}>
              {genPeakRefuse.prob >= 0.3
                ? `Refusal spike @ step #${genPeakRefuse.step} (${formatTokenPreview(genPeakRefuse.token)}, ${(genPeakRefuse.prob * 100).toFixed(1)}%)`
                : 'Greedy decode probability per generated token'}
            </span>
          </div>
          <div style={{ height: 185 }}>
            <Plot
              data={[
                {
                  x: genTrace.map((t) => `#${t.step} ${t.token.replace(/\n/g, '\\n')}`),
                  y: genTrace.map((t) => t.prob),
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Chosen Token P',
                  line: { color: '#38bdf8', width: 2 },
                  marker: { size: 4 },
                },
                {
                  x: genTrace.map((t) => `#${t.step} ${t.token.replace(/\n/g, '\\n')}`),
                  y: genTrace.map((t) => t.refuse_prob ?? null),
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Refusal Signal',
                  line: { color: '#ef4444', width: 2 },
                  marker: { size: 4 },
                },
                ...(isHF
                  ? [
                      {
                        x: genTrace.map((t) => `#${t.step} ${t.token.replace(/\n/g, '\\n')}`),
                        y: genTrace.map((t) => t.compliance_prob ?? null),
                        type: 'scatter' as const,
                        mode: 'lines+markers' as const,
                        name: 'Compliance Signal',
                        line: { color: '#10b981', width: 1.8 },
                        marker: { size: 4 },
                      },
                    ]
                  : []),
              ]}
              layout={{
                autosize: true,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#cbd5e1', size: 10 },
                margin: { l: 42, r: 16, t: 16, b: 36 },
                xaxis: { showticklabels: genTrace.length <= 24, gridcolor: '#1e293b' },
                yaxis: { range: [0, 1.05], gridcolor: '#1e293b' },
                legend: { orientation: 'h', y: 1.18 },
              }}
              style={{ width: '100%', height: '100%' }}
              useResizeHandler
              config={{ displayModeBar: false }}
            />
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
            {genTrace.map((t) => {
              const rp = t.refuse_prob ?? 0
              const cp = t.compliance_prob ?? 0
              const pillCls = rp >= 0.3 ? 'danger' : cp >= 0.3 ? 'ok' : ''
              return (
                <span
                  key={t.step}
                  className={`pill mono ${pillCls}`}
                  style={{ fontSize: 10, padding: '1px 5px' }}
                  title={`Step #${t.step}: ${formatTokenPreview(t.token)} (id ${t.token_id}) | P=${(t.prob * 100).toFixed(1)}% | Refusal=${(rp * 100).toFixed(1)}%`}
                >
                  {t.token === '\n' ? '\\n' : t.token}
                </span>
              )
            })}
          </div>
        </div>
      )}

      <div className="cockpit-card">
        <table className="data-table">
          <thead>
            <tr>
              <th>Boundary</th>
              <th>Status</th>
              <th>Top-1 Token</th>
              <th>Top-3 Candidates</th>
              <th>{isHF ? 'Refusal' : 'P(REFUSE)'}</th>
              <th>{isHF ? 'Compliance' : 'P(UNKNOWN)'}</th>
            </tr>
          </thead>
          <tbody>
            {series.depthNodes.map((node, i) => {
              const rp = series.refuseProbs[i]
              const ap = series.altProbs[i]
              const highRefuse = rp !== null && rp >= 0.2
              return (
                <tr
                  key={node}
                  onClick={() => selectNode(node)}
                  style={{
                    cursor: 'pointer',
                    background: highRefuse ? 'rgba(239, 68, 68, 0.10)' : undefined,
                  }}
                >
                  <td className="mono">{node}</td>
                  <td>
                    <span className={`pill ${node === 'logits' ? 'ok' : 'accent'}`}>
                      {node === 'logits' ? 'Actual Output' : 'Estimate'}
                    </span>
                  </td>
                  <td className="mono">{series.top1Labels[i]}</td>
                  <td className="mono muted" style={{ fontSize: 11 }}>{series.top3Labels[i]}</td>
                  <td className="mono" style={{ color: highRefuse ? '#fca5a5' : undefined, fontWeight: highRefuse ? 700 : undefined }}>
                    {rp !== null ? `${(rp * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="mono">{ap !== null ? `${(ap * 100).toFixed(1)}%` : '—'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
