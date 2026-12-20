import { useState } from 'react'
import Plot from 'react-plotly.js'
import { GitCompare } from 'lucide-react'
import { compareRuns, compareWeights } from '../../api/client'
import { useDebuggerStore } from '../../state/session'

export function CompareView() {
  const { models, runs } = useDebuggerStore()
  const [subTab, setSubTab] = useState<'weights' | 'execution' | 'behaviour'>('weights')

  const [leftModel, setLeftModel] = useState(models[1]?.id ?? models[0]?.id ?? '')
  const [rightModel, setRightModel] = useState(models[0]?.id ?? '')
  const [weightResult, setWeightResult] = useState<Awaited<ReturnType<typeof compareWeights>> | null>(null)

  const [baseRun, setBaseRun] = useState(runs[0]?.run_id ?? '')
  const [targetRun, setTargetRun] = useState(runs[1]?.run_id ?? runs[0]?.run_id ?? '')
  const [runResult, setRunResult] = useState<Awaited<ReturnType<typeof compareRuns>> | null>(null)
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

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: 0, padding: 12, gap: 10, overflowY: 'auto' }} data-testid="compare-view">
      <div className="cockpit-card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <GitCompare size={16} color="#38bdf8" />
          <strong>Model &amp; Trace Comparison</strong>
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

          {weightResult && (
            <>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <span className="pill accent">Changed: {weightResult.changed_count} / {weightResult.comparable_count}</span>
                <span className="pill">Total L2: {weightResult.total_l2_distance.toFixed(4)}</span>
                <span className="pill">Relative L2: {weightResult.total_relative_l2.toFixed(4)}</span>
                {weightResult.added.length > 0 && <span className="pill warn">Added: {weightResult.added.length}</span>}
                {weightResult.removed.length > 0 && <span className="pill danger">Removed: {weightResult.removed.length}</span>}
                {weightResult.shape_changed.length > 0 && <span className="pill danger">Shape changed: {weightResult.shape_changed.length}</span>}
                {weightResult.dtype_changed.length > 0 && <span className="pill warn">Dtype changed: {weightResult.dtype_changed.length}</span>}
              </div>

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
            </>
          )}
        </div>
      )}

      {(subTab === 'execution' || subTab === 'behaviour') && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label>
              Base Run:
              <select value={baseRun} onChange={(e) => setBaseRun(e.target.value)} style={{ marginLeft: 6 }}>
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
                <div className="pill danger" data-testid="alignment-error">
                  {runResult.alignment_error}: {runResult.alignment_reason}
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
    </div>
  )
}
