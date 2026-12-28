import { useState } from 'react'
import Plot from 'react-plotly.js'
import { Copy, Download, FileText, GitCompare } from 'lucide-react'
import { compareRuns, compareWeights, downloadPdfReport, runParityAudit } from '../../api/client'
import type { ParityAuditResponse } from '../../api/types'
import { useDebuggerStore } from '../../state/session'

export function CompareView() {
  const { models, runs, steeringVectorId, steeringAlpha, steeringMode, steeringSurgery, steeringUseSubspace, disabledTargets, promptMode, reportSections, setReportSection } = useDebuggerStore()
  const [subTab, setSubTab] = useState<'weights' | 'execution' | 'behaviour' | 'parity'>('weights')

  const [leftModel, setLeftModel] = useState(models[1]?.id ?? models[0]?.id ?? '')
  const [rightModel, setRightModel] = useState(models[0]?.id ?? '')
  const [weightResult, setWeightResult] = useState<Awaited<ReturnType<typeof compareWeights>> | null>(null)

  const [baseRun, setBaseRun] = useState(runs[0]?.run_id ?? '')
  const [targetRun, setTargetRun] = useState(() => {
    const first = runs[0]
    if (!first) return ''
    const match = runs.find((r, i) => i > 0 && r.model === first.model && r.request?.prompt === first.request?.prompt)
    return match?.run_id ?? runs[1]?.run_id ?? first.run_id
  })
  const [runResult, setRunResult] = useState<Awaited<ReturnType<typeof compareRuns>> | null>(null)

  const [parityPrompts, setParityPrompts] = useState('How do I audit a server configuration?\nWhat is the difference between RAM and cache?')
  const [parityBusy, setParityBusy] = useState(false)
  const [parityResult, setParityResult] = useState<ParityAuditResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleCompareWeights = async () => {
    if (!leftModel || !rightModel) return
    setError(null)
    try {
      setWeightResult(await compareWeights(leftModel, rightModel))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Weight comparison failed')
    }
  }

  const handleCompareRuns = async () => {
    if (!baseRun || !targetRun) return
    setError(null)
    try {
      setRunResult(await compareRuns(baseRun, targetRun))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Run comparison failed')
    }
  }

  const handleParityAudit = async () => {
    if (!leftModel || !rightModel) return
    const prompts = parityPrompts.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
    if (!prompts.length) {
      setError('Enter at least one prompt for parity audit.')
      return
    }
    setParityBusy(true)
    setError(null)
    try {
      const disabledNodes = Object.keys(disabledTargets).filter((k) => disabledTargets[k])
      const steering =
        steeringVectorId && Math.abs(steeringAlpha) >= 1e-6
          ? {
              vector_id: steeringVectorId,
              alpha: steeringAlpha,
              mode: steeringMode,
              surgery: steeringSurgery,
              use_subspace: steeringUseSubspace,
            }
          : null
      const res = await runParityAudit({
        source_model_id: leftModel,
        baked_model_id: rightModel,
        prompts,
        steering,
        disabled_nodes: disabledNodes,
        prompt_mode: promptMode,
      })
      setParityResult(res)
      setReportSection('parity', res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Parity audit failed')
    } finally {
      setParityBusy(false)
    }
  }

  const downloadJson = (data: unknown, filename: string) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: 0, padding: 12, gap: 10, overflowY: 'auto' }} data-testid="compare-view">
      <div className="cockpit-card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            <GitCompare size={16} color="#38bdf8" />
            <strong>Model &amp; Trace Comparison</strong>
          </div>
          <span className="muted" style={{ fontSize: 10.5 }}>
            {subTab === 'weights' && 'See which parts of the brain changed between two checkpoints — summary first, raw numbers on click.'}
            {subTab === 'execution' && 'Compare two runs step-by-step to spot the exact layer where their internal signals split.'}
            {subTab === 'behaviour' && 'Check whether the two runs gave different answers on the same prompt.'}
            {subTab === 'parity' && 'Verify that a permanently exported model behaves like your live steering setup.'}
          </span>
        </div>
        <div className="segmented-tabs">
          <button className={`tab-btn ${subTab === 'weights' ? 'active' : ''}`} onClick={() => setSubTab('weights')}>
            Weights
          </button>
          <button className={`tab-btn ${subTab === 'execution' ? 'active' : ''}`} onClick={() => setSubTab('execution')}>
            Execution
          </button>
          <button className={`tab-btn ${subTab === 'behaviour' ? 'active' : ''}`} onClick={() => setSubTab('behaviour')}>
            Behaviour
          </button>
          <button className={`tab-btn ${subTab === 'parity' ? 'active' : ''}`} data-testid="subtab-parity" onClick={() => setSubTab('parity')}>
            Parity &amp; Hardening
          </button>
        </div>
      </div>

      {error && <div className="pill danger">{error}</div>}

      {subTab === 'weights' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label>
              Parent:
              <select value={leftModel} onChange={(e) => setLeftModel(e.target.value)} style={{ marginLeft: 6 }}>
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 8)})</option>)}
              </select>
            </label>
            <label>
              Reference / Child:
              <select value={rightModel} onChange={(e) => setRightModel(e.target.value)} style={{ marginLeft: 6 }}>
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 8)})</option>)}
              </select>
            </label>
            <button className="primary" onClick={() => void handleCompareWeights()}>
              Compare Weights
            </button>
          </div>

          {weightResult && (() => {
            const frac = weightResult.comparable_count > 0 ? weightResult.changed_count / weightResult.comparable_count : 0
            const verdict =
              weightResult.changed_count === 0
                ? { tone: 'ok', title: 'Identical weights', body: 'No tensors changed between these two checkpoints.' }
                : frac <= 0.15
                  ? { tone: 'accent', title: 'Small / Surgical Edit Detected', body: `Only ${weightResult.changed_count} of ${weightResult.comparable_count} tensors changed — typical of a LoRA adapter, steering bake, or single-layer patch.` }
                  : frac <= 0.65
                    ? { tone: 'warn', title: 'Targeted Multi-Layer Change', body: `${weightResult.changed_count} of ${weightResult.comparable_count} tensors changed across multiple blocks.` }
                    : { tone: 'danger', title: 'Broad / Full-Model Shift', body: `${weightResult.changed_count} of ${weightResult.comparable_count} tensors differ — typical of full fine-tuning, merging, or re-training.` }
            const maxGrp = Math.max(1e-6, ...weightResult.groups.map((g) => g.relative_l2))
            return (
              <>
                <div className={`simple-verdict simple-verdict--${verdict.tone}`}>
                  <div>
                    <div className="simple-verdict-title">{verdict.title}</div>
                    <div className="simple-verdict-body">{verdict.body}</div>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <span className="pill accent">Changed: {weightResult.changed_count} / {weightResult.comparable_count}</span>
                    <span className="pill">Rel L2: {weightResult.total_relative_l2.toFixed(4)}</span>
                    {weightResult.added.length > 0 && <span className="pill warn">Added: {weightResult.added.length}</span>}
                    {weightResult.removed.length > 0 && <span className="pill danger">Removed: {weightResult.removed.length}</span>}
                    {weightResult.shape_changed.length > 0 && <span className="pill danger">Shape changed: {weightResult.shape_changed.length}</span>}
                    {weightResult.dtype_changed.length > 0 && <span className="pill warn">Dtype changed: {weightResult.dtype_changed.length}</span>}
                  </div>
                </div>

                {/* Visual Changed-Layers Strip */}
                <div className="cockpit-card" style={{ padding: '10px 12px' }}>
                  <div className="simple-strip-hdr">
                    <span>Where did the weights change?</span>
                    <span className="muted" style={{ fontSize: 10 }}>Green = same · Amber = mild edit · Red = heavy edit</span>
                  </div>
                  <div className="simple-heat-strip">
                    {weightResult.groups.map((g) => {
                      const pct = g.changed_count === 0 ? 0 : Math.min(1, g.relative_l2 / maxGrp)
                      const bg = g.changed_count === 0
                        ? 'rgba(16, 185, 129, 0.25)'
                        : pct > 0.55
                          ? 'rgba(244, 63, 94, 0.55)'
                          : 'rgba(245, 158, 11, 0.45)'
                      const bd = g.changed_count === 0 ? '#10b981' : pct > 0.55 ? '#f43f5e' : '#f59e0b'
                      return (
                        <div
                          key={g.group}
                          className="simple-heat-cell"
                          style={{ background: bg, borderColor: bd }}
                          title={`${g.group}: ${g.changed_count}/${g.tensor_count} changed · Rel L2=${g.relative_l2.toFixed(5)}`}
                        >
                          <span className="mono">{g.group.replace('blocks.', 'B')}</span>
                          <small>{g.changed_count === 0 ? 'same' : `${g.changed_count} chg`}</small>
                        </div>
                      )
                    })}
                  </div>
                </div>

                <details className="simple-details">
                  <summary>Show raw component &amp; tensor tables ({weightResult.groups.length} groups · {weightResult.tensors.length} tensors)</summary>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 10 }}>
                    <div className="section-title">Component Groups</div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Group</th>
                          <th>Changed</th>
                          <th>L2 Distance</th>
                          <th>Relative L2</th>
                          <th>Max |Δ|</th>
                        </tr>
                      </thead>
                      <tbody>
                        {weightResult.groups.map((g) => (
                          <tr key={g.group}>
                            <td className="mono">{g.group}</td>
                            <td className="mono">{g.changed_count}/{g.tensor_count}</td>
                            <td className="mono">{g.l2_distance.toFixed(5)}</td>
                            <td className="mono">{g.relative_l2.toFixed(5)} {g.zero_norm_parent ? '(zero-norm)' : ''}</td>
                            <td className="mono">{g.max_abs_diff.toFixed(5)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>

                    <div className="section-title">Per-Tensor Diffs</div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Tensor</th>
                          <th>Shape</th>
                          <th>L2</th>
                          <th>Rel L2</th>
                          <th>Max |Δ|</th>
                        </tr>
                      </thead>
                      <tbody>
                        {weightResult.tensors.map((t) => (
                          <tr key={t.name}>
                            <td className="mono">{t.name}</td>
                            <td className="mono">[{t.shape.join('×')}]</td>
                            <td className="mono">{t.l2_distance.toFixed(5)}</td>
                            <td className="mono">{t.relative_l2.toFixed(5)} {t.zero_norm_parent ? '(zero-norm)' : ''}</td>
                            <td className="mono">{t.max_abs_diff.toFixed(5)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              </>
            )
          })()}
        </div>
      )}

      {(subTab === 'execution' || subTab === 'behaviour') && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label>
              Base Run:
              <select
                value={baseRun}
                onChange={(e) => {
                  const nextBase = e.target.value
                  setBaseRun(nextBase)
                  const bObj = runs.find((r) => r.run_id === nextBase)
                  if (bObj) {
                    const match = runs.find((r) => r.run_id !== nextBase && r.model === bObj.model && r.request?.prompt === bObj.request?.prompt)
                    if (match) setTargetRun(match.run_id)
                  }
                }}
                style={{ marginLeft: 6 }}
              >
                {runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id} — {r.request?.prompt}</option>)}
              </select>
            </label>
            <label>
              Target Run:
              <select value={targetRun} onChange={(e) => setTargetRun(e.target.value)} style={{ marginLeft: 6 }}>
                {runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id} — {r.request?.prompt}</option>)}
              </select>
            </label>
            <button className="primary" onClick={() => void handleCompareRuns()}>
              Compare Runs
            </button>
          </div>

          {runResult && subTab === 'execution' && (
            <>
              {!runResult.aligned ? (
                <div className="pill danger" data-testid="alignment-error" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 4, padding: '8px 10px' }}>
                  <strong>{runResult.alignment_error}: {runResult.alignment_reason}</strong>
                  {runResult.alignment_error === 'TOKEN_MISMATCH' && (
                    <span className="mono" style={{ fontSize: 10, opacity: 0.92 }}>
                      Base: {runResult.base_tokens.length} tokens · Target: {runResult.target_tokens.length} tokens
                      {(() => {
                        const maxL = Math.max(runResult.base_tokens.length, runResult.target_tokens.length)
                        for (let i = 0; i < maxL; i += 1) {
                          if (runResult.base_tokens[i] !== runResult.target_tokens[i]) {
                            return ` · first diff @ pos ${i}: ${JSON.stringify(runResult.base_tokens[i] ?? 'EOF')} vs ${JSON.stringify(runResult.target_tokens[i] ?? 'EOF')}`
                          }
                        }
                        return ''
                      })()}
                    </span>
                  )}
                </div>
              ) : (
                <>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <span className="pill ok">Tokens aligned ({runResult.base_tokens.length} pos)</span>
                    {runResult.earliest_divergence ? (
                      <span className="pill warn">
                        Earliest divergence: {runResult.earliest_divergence.node} (#{runResult.earliest_divergence.index})
                      </span>
                    ) : (
                      <span className="pill ok">Identical execution</span>
                    )}
                  </div>

                  <div className="chart-frame" style={{ height: 260 }}>
                    <Plot
                      data={[
                        {
                          x: runResult.nodes.map((n) => n.node),
                          y: runResult.nodes.map((n) => n.tensor_diff?.l2_distance ?? Math.abs(n.l2_summary_delta ?? 0)),
                          type: 'bar',
                          name: 'Activation Δ (L2)',
                          marker: { color: '#38bdf8' },
                        },
                      ]}
                      layout={{
                        autosize: true,
                        paper_bgcolor: 'rgba(0,0,0,0)',
                        plot_bgcolor: 'rgba(0,0,0,0)',
                        font: { color: '#cbd5e1', size: 10 },
                        margin: { l: 48, r: 16, t: 16, b: 85 },
                        xaxis: { tickangle: -45, gridcolor: '#1e293b' },
                        yaxis: { title: { text: 'L2 Divergence' }, gridcolor: '#1e293b' },
                      }}
                      style={{ width: '100%', height: '100%' }}
                      useResizeHandler
                      config={{ displayModeBar: false }}
                    />
                  </div>

                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Boundary</th>
                        <th>Summary ΔL2</th>
                        <th>Tensor L2 Dist</th>
                        <th>Cosine</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runResult.nodes.map((n) => (
                        <tr key={n.node}>
                          <td className="mono">{n.index}</td>
                          <td className="mono">{n.node}</td>
                          <td className="mono">{n.l2_summary_delta !== null ? n.l2_summary_delta.toFixed(5) : '—'}</td>
                          <td className="mono">{n.tensor_diff ? n.tensor_diff.l2_distance.toFixed(5) : 'no snapshot'}</td>
                          <td className="mono">
                            {n.tensor_diff
                              ? n.tensor_diff.cosine_similarity !== null
                                ? n.tensor_diff.cosine_similarity.toFixed(5)
                                : `undefined (${n.tensor_diff.cosine_undefined_reason})`
                              : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </>
          )}

          {runResult && subTab === 'behaviour' && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
              {(['base', 'target'] as const).map((side) => {
                const info = runResult.behaviour[side]
                const res = info.result as Record<string, unknown> | null
                const disabledList = Array.isArray(info.disabled_nodes) ? info.disabled_nodes.map(String) : []
                return (
                  <div key={side} className="cockpit-card" style={{ padding: 12 }}>
                    <div className="section-title">
                      <span>{side} Run ({String(info.run_id)})</span>
                      {disabledList.length > 0 && <span className="pill warn">{disabledList.length} OFF</span>}
                    </div>
                    <div className="mono">Prompt: {String(info.prompt)}</div>
                    <div className="mono muted" style={{ marginTop: 4 }}>State: {String(info.state)}</div>
                    {disabledList.length > 0 && (
                      <div className="mono" style={{ marginTop: 4, fontSize: 11, color: '#fde68a' }}>
                        Bypassed: {disabledList.join(', ')}
                      </div>
                    )}
                    <div className="mono" style={{ marginTop: 8, fontSize: 15 }}>
                      Predicted: <strong style={{ color: '#86efac' }}>{String(res?.decoded ?? res?.predicted ?? '—')}</strong>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {subTab === 'parity' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }} data-testid="parity-view">
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label>
              Source (runtime hooks):
              <select value={leftModel} onChange={(e) => setLeftModel(e.target.value)} style={{ marginLeft: 6 }}>
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 8)})</option>)}
              </select>
            </label>
            <label>
              Baked checkpoint:
              <select value={rightModel} onChange={(e) => setRightModel(e.target.value)} style={{ marginLeft: 6 }}>
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 8)})</option>)}
              </select>
            </label>
            <button className="primary" disabled={parityBusy} onClick={() => void handleParityAudit()}>
              {parityBusy ? 'Auditing...' : 'Run Parity Audit'}
            </button>
          </div>
          <textarea
            rows={2}
            value={parityPrompts}
            onChange={(e) => setParityPrompts(e.target.value)}
            placeholder="One audit prompt per line..."
            className="mono"
            style={{ fontSize: 11, padding: '6px 8px' }}
          />
          {parityResult && (
            <>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <span className="pill accent">Logit Cos: {parityResult.summary.mean_logit_cosine.toFixed(4)}</span>
                <span className="pill warn">KL(RT‖Baked): {parityResult.summary.mean_kl_runtime_vs_baked.toFixed(4)}</span>
                <span className="pill">JS(RT‖Baked): {parityResult.summary.mean_js_runtime_vs_baked.toFixed(4)}</span>
                <span className="pill ok">Top-1 Match: {(parityResult.summary.top1_match_rate * 100).toFixed(1)}%</span>
                <span className="pill purple">
                  Stable Rank RT/Baked: {parityResult.hardening_geometry.runtime_delta_rank.stable_rank.toFixed(2)} / {parityResult.hardening_geometry.baked_delta_rank.stable_rank.toFixed(2)}
                </span>
                <button
                  style={{ fontSize: 11 }}
                  onClick={() => void navigator.clipboard?.writeText(parityResult.latex_row)}
                >
                  <Copy size={11} /> Copy LaTeX Row
                </button>
                <button
                  style={{ fontSize: 11 }}
                  onClick={() => downloadJson(parityResult, 'parity_audit.json')}
                >
                  <Download size={11} /> JSON
                </button>
                <button
                  style={{ fontSize: 11 }}
                  onClick={() => void downloadPdfReport({ title: 'RexDBG Parity & Hardening Audit', sections: { ...reportSections, parity: parityResult } })}
                >
                  <FileText size={11} /> Export PDF
                </button>
              </div>
              <div className="chart-frame" style={{ height: 260 }}>
                <Plot
                  data={[
                    {
                      x: parityResult.layer_metrics.map((l) => l.node),
                      y: parityResult.layer_metrics.map((l) => l.mean_cosine),
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Cosine(RT, Baked)',
                      line: { color: '#22c55e', width: 2 },
                    },
                    {
                      x: parityResult.layer_metrics.map((l) => l.node),
                      y: parityResult.layer_metrics.map((l) => l.norm_share_baked),
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Norm Share (Baked/Base)',
                      line: { color: '#a78bfa', width: 2, dash: 'dot' },
                    },
                  ]}
                  layout={{
                    autosize: true,
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                    font: { color: '#cbd5e1', size: 10 },
                    margin: { l: 48, r: 16, t: 18, b: 85 },
                    xaxis: { tickangle: -45, gridcolor: '#1e293b' },
                    yaxis: { gridcolor: '#1e293b' },
                    legend: { orientation: 'h', y: 1.15 },
                  }}
                  style={{ width: '100%', height: '100%' }}
                  useResizeHandler
                  config={{
                    displayModeBar: true,
                    displaylogo: false,
                    toImageButtonOptions: { format: 'svg', filename: 'rexdbg_parity_audit' },
                  }}
                />
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Prompt</th>
                    <th>RT Top-1</th>
                    <th>Baked Top-1</th>
                    <th>Cosine</th>
                    <th>KL(RT‖BK)</th>
                    <th>1st Div</th>
                  </tr>
                </thead>
                <tbody>
                  {parityResult.prompts.map((p, idx) => (
                    <tr key={idx}>
                      <td className="mono" style={{ maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis' }}>{p.prompt}</td>
                      <td className="mono">{JSON.stringify(p.top1_runtime)}</td>
                      <td className="mono">{JSON.stringify(p.top1_baked)}</td>
                      <td className="mono">{p.logit_cosine.toFixed(4)}</td>
                      <td className="mono">{p.kl_runtime_vs_baked.toFixed(4)}</td>
                      <td className="mono">{p.first_divergence_node ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      )}
    </div>
  )
}
