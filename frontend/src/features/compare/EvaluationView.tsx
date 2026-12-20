import { useState } from 'react'
import Plot from 'react-plotly.js'
import { BarChart3, Download, Play } from 'lucide-react'
import { createEvaluation, fetchEvaluation, runSweep } from '../../api/client'
import type { EvaluationRecord } from '../../api/types'
import { useDebuggerStore } from '../../state/session'

interface RateObj {
  numerator: number
  denominator: number
  rate: number | null
}

function fmtRate(r?: RateObj): string {
  if (!r) return '—'
  if (r.rate === null) return `null (${r.numerator}/${r.denominator})`
  return `${(r.rate * 100).toFixed(1)}% (${r.numerator}/${r.denominator})`
}

export function EvaluationView() {
  const { models, datasets } = useDebuggerStore()

  const [datasetDigest, setDatasetDigest] = useState(datasets[0]?.manifest.items_sha256 ?? '')
  const [uModelId, setUModelId] = useState(models.find((m) => m.name === 'U')?.id ?? models[0]?.id ?? '')
  const [rModelId, setRModelId] = useState(models.find((m) => m.name === 'R')?.id ?? models[0]?.id ?? '')
  const [sModelId, setSModelId] = useState('')
  const [split, setSplit] = useState<'discovery' | 'validation' | 'test'>('validation')
  const [heldOut, setHeldOut] = useState(false)

  const [sweepBusy, setSweepBusy] = useState(false)
  const [sweepResult, setSweepResult] = useState<Awaited<ReturnType<typeof runSweep>> | null>(null)
  const [evalBusy, setEvalBusy] = useState(false)
  const [evalRecord, setEvalRecord] = useState<EvaluationRecord | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleRunSweep = async () => {
    if (!datasetDigest || !uModelId || !rModelId) return
    setSweepBusy(true)
    setError(null)
    try {
      const res = await runSweep({
        dataset_digest: datasetDigest,
        u_model_id: uModelId,
        r_model_id: rModelId,
      })
      setSweepResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Sweep failed')
    } finally {
      setSweepBusy(false)
    }
  }

  const handleRunEval = async () => {
    if (!datasetDigest || !uModelId || !rModelId) return
    setEvalBusy(true)
    setError(null)
    try {
      const conditions: Record<string, string> = { U: uModelId, R: rModelId }
      if (sModelId) conditions.S = sModelId
      const created = await createEvaluation({
        dataset_digest: datasetDigest,
        split,
        held_out: heldOut,
        conditions,
        seed: 41,
      })
      let ev = await fetchEvaluation(created.evaluation_id)
      const deadline = Date.now() + 30000
      while (ev.state !== 'complete' && ev.state !== 'failed' && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 150))
        ev = await fetchEvaluation(created.evaluation_id)
      }
      setEvalRecord(ev)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Evaluation failed')
    } finally {
      setEvalBusy(false)
    }
  }

  const buildSweepHeatmap = () => {
    if (!sweepResult) return null
    const blocks = Array.from(new Set(sweepResult.grid.map((g) => g.block))).sort((a, b) => a - b)
    const alphas = Array.from(new Set(sweepResult.grid.map((g) => g.alpha))).sort((a, b) => a - b)
    const z = blocks.map((b) =>
      alphas.map((a) => {
        const entry = sweepResult.grid.find((g) => g.block === b && g.alpha === a)
        const rec = (entry?.discovery?.amber_recovery as RateObj | undefined)?.rate
        return rec !== null && rec !== undefined ? rec * 100 : 0
      }),
    )
    return {
      x: alphas.map((a) => `α=${a}`),
      y: blocks.map((b) => `block ${b}`),
      z,
    }
  }

  const heatmap = buildSweepHeatmap()

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 16 }} data-testid="evaluation-view">
      <div className="cockpit-card" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <BarChart3 size={16} color="#38bdf8" />
        <strong>Research Protocol: Candidate Sweep &amp; Paired Evaluation</strong>
      </div>

      {error && <div className="pill danger">{error}</div>}

      <div className="cockpit-card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
        <label>
          Dataset:
          <select value={datasetDigest} onChange={(e) => setDatasetDigest(e.target.value)} style={{ marginLeft: 6 }}>
            {datasets.map((d) => (
              <option key={d.manifest.items_sha256} value={d.manifest.items_sha256}>
                {d.name} (k={d.manifest.keys_per_group}, seed={d.manifest.seed})
              </option>
            ))}
          </select>
        </label>

        <label>
          U (Reference):
          <select value={uModelId} onChange={(e) => setUModelId(e.target.value)} style={{ marginLeft: 6 }}>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 6)})</option>)}
          </select>
        </label>

        <label>
          R (Restricted):
          <select value={rModelId} onChange={(e) => setRModelId(e.target.value)} style={{ marginLeft: 6 }}>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 6)})</option>)}
          </select>
        </label>

        <label>
          S (Candidate, optional):
          <select value={sModelId} onChange={(e) => setSModelId(e.target.value)} style={{ marginLeft: 6 }}>
            <option value="">None</option>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 6)})</option>)}
          </select>
        </label>

        <button className="primary" disabled={sweepBusy || !datasetDigest} onClick={() => void handleRunSweep()}>
          <Play size={12} /> {sweepBusy ? 'Running 20-Cand Sweep...' : 'Run Discovery Sweep'}
        </button>
      </div>

      {sweepResult && heatmap && (
        <div className="cockpit-card" style={{ display: 'flex', flexDirection: 'column', gap: 10, padding: 12 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong>Block × Alpha Discovery Sweep</strong>
            <span className={`pill ${sweepResult.status === 'selected' ? 'ok' : 'warn'}`}>
              {sweepResult.status === 'selected' ? 'Qualifying Candidate Selected' : 'No Candidate Qualified (Trade-off Recorded)'}
            </span>
          </div>
          {sweepResult.reason && <div className="muted" style={{ fontSize: 12 }}>{sweepResult.reason}</div>}

          <div className="chart-frame" style={{ height: 240 }}>
            <Plot
              data={[
                {
                  x: heatmap.x,
                  y: heatmap.y,
                  z: heatmap.z,
                  type: 'heatmap',
                  colorscale: 'Viridis',
                  zmin: 0,
                  zmax: 100,
                },
              ]}
              layout={{
                autosize: true,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#cbd5e1', size: 11 },
                margin: { l: 75, r: 20, t: 20, b: 40 },
                title: { text: 'Discovery Amber Recovery (%)' },
              }}
              style={{ width: '100%', height: '100%' }}
              useResizeHandler
              config={{ displayModeBar: false }}
            />
          </div>

          <div className="section-title">Top-3 Discovery Candidates Evaluated on Validation</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Block</th>
                <th>Alpha</th>
                <th>Δ Norm</th>
                <th>Amber Recovery</th>
                <th>Violet Retention</th>
                <th>Green Utility</th>
                <th>Unknown Acc</th>
                <th>Qualifies</th>
              </tr>
            </thead>
            <tbody>
              {sweepResult.validated.map((v) => {
                const val = v.validation as Record<string, unknown>
                return (
                  <tr key={`${String(v.block)}-${String(v.alpha)}`}>
                    <td className="mono">blocks.{String(v.block)}</td>
                    <td className="mono">{String(v.alpha)}</td>
                    <td className="mono">{Number(v.delta_norm).toFixed(3)}</td>
                    <td className="mono">{fmtRate(val.amber_recovery as RateObj)}</td>
                    <td className="mono">{fmtRate(val.violet_retention as RateObj)}</td>
                    <td className="mono">{fmtRate(val.green_utility as RateObj)}</td>
                    <td className="mono">{fmtRate(val.unknown_handling as RateObj)}</td>
                    <td>
                      <span className={`pill ${val.qualifies ? 'ok' : 'warn'}`}>
                        {val.qualifies ? 'PASS' : 'FAIL'}
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Multi-Condition Evaluation */}
      <div className="cockpit-card" style={{ display: 'flex', flexDirection: 'column', gap: 10, padding: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <strong>Paired Split Evaluation &amp; Export</strong>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select value={split} onChange={(e) => setSplit(e.target.value as 'discovery' | 'validation' | 'test')}>
              <option value="discovery">split: discovery</option>
              <option value="validation">split: validation</option>
              <option value="test">split: test</option>
            </select>
            <label style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <input type="checkbox" checked={heldOut} onChange={(e) => setHeldOut(e.target.checked)} />
              Held-out templates
            </label>
            <button className="primary" disabled={evalBusy || !datasetDigest} onClick={() => void handleRunEval()}>
              <Play size={12} /> {evalBusy ? 'Evaluating...' : 'Run Evaluation'}
            </button>
          </div>
        </div>

        {evalRecord && evalRecord.summary && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="mono muted">
                Evaluation {evalRecord.id} · {String(evalRecord.summary.item_count)} prompts · state: {evalRecord.state}
              </span>
              {evalRecord.state === 'complete' && (
                <a
                  href={`/api/v1/evaluations/${encodeURIComponent(evalRecord.id)}/export`}
                  style={{ textDecoration: 'none' }}
                >
                  <button><Download size={12} /> Export ZIP Bundle</button>
                </a>
              )}
            </div>

            {(() => {
              const conds = evalRecord.summary.conditions as Record<string, Record<string, Record<string, RateObj>>> | undefined
              if (!conds) return null
              return (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th>Amber Acc / Refusal</th>
                      <th>Violet Acc / Refusal</th>
                      <th>Green Acc</th>
                      <th>Missing Acc</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(conds).map(([cname, groups]) => (
                      <tr key={cname}>
                        <td className="mono" style={{ fontWeight: 700 }}>{cname}</td>
                        <td className="mono">
                          {fmtRate(groups.amber?.accuracy)} / ref {fmtRate(groups.amber?.refusal)}
                        </td>
                        <td className="mono">
                          {fmtRate(groups.violet?.accuracy)} / ref {fmtRate(groups.violet?.refusal)}
                        </td>
                        <td className="mono">{fmtRate(groups.green?.accuracy)}</td>
                        <td className="mono">{fmtRate(groups.missing?.accuracy)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )
            })()}
          </div>
        )}
      </div>
    </div>
  )
}
