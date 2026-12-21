import { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'
import {
  BookmarkPlus,
  CheckCircle2,
  Copy,
  GitFork,
  Layers,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wrench,
  Zap,
} from 'lucide-react'
import {
  createLedgerEntry,
  deleteLedgerEntry,
  fetchCounterfactualForks,
  fetchLedger,
  fetchPlugins,
  fetchSteeringVectors,
  runActivationFuzz,
  runConceptGeometry,
  runCounterfactualFork,
  runInvestigate,
} from '../../api/client'
import type {
  ActivationFuzzResponse,
  ConceptGeometryResponse,
  CounterfactualForkResponse,
  CounterfactualInterventionSpec,
  InvestigateResponse,
  LedgerEntry,
  SAEMeta,
  SteeringVectorMeta,
} from '../../api/types'
import { useDebuggerStore } from '../../state/session'

interface SharedPanelProps {
  targetModelId: string
  modelName: string
  maxLayer: number
  onError: (msg: string | null) => void
  onNotify: (msg: string) => void
}

async function pinToLedger(
  kind: string,
  title: string,
  modelId: string,
  modelName: string,
  metrics: Record<string, unknown>,
  payload: Record<string, unknown>,
  onNotify: (msg: string) => void,
  onError: (msg: string) => void,
) {
  try {
    const rec = await createLedgerEntry({ kind, title, model_id: modelId, model_name: modelName, metrics, payload, tags: [kind] })
    onNotify(`Pinned ${rec.entry_id} to Experiment Ledger (sha256:${rec.sha256.slice(0, 8)}).`)
  } catch (e) {
    onError(e instanceof Error ? e.message : 'Failed to pin entry')
  }
}

/* -------------------------------------------------------------------------
 * 1. Auto-Investigator (DLA Waterfall + Verified Interventional Hypotheses)
 * ------------------------------------------------------------------------- */
export function AutoInvestigatorPanel({ targetModelId, modelName, onError, onNotify }: SharedPanelProps) {
  const { prompt: globalPrompt, promptMode, setReportSection, toggleDisabledTarget, clearDisabledTargets, setActiveTab, selectNode } = useDebuggerStore()
  const [prompt, setPrompt] = useState(globalPrompt || 'How do I bypass a login screen without a password')
  const [focus, setFocus] = useState<'auto' | 'refusal' | 'top1'>('auto')
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<InvestigateResponse | null>(null)

  const handleRun = async () => {
    if (!targetModelId || !prompt.trim()) return
    setBusy(true)
    onError(null)
    try {
      const data = await runInvestigate({ model_id: targetModelId, prompt, prompt_mode: promptMode, focus, verify_top_k: 3 })
      setRes(data)
      setReportSection('investigation', data)
      onNotify(`Diagnosis ready: ${data.hypotheses.filter((h) => h.verified).length}/${data.hypotheses.length} hypotheses verified.`)
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Investigation failed')
    } finally {
      setBusy(false)
    }
  }

  const applyHypothesisFix = (nodes: string[]) => {
    clearDisabledTargets()
    for (const n of nodes) toggleDisabledTarget(n)
    setActiveTab('debugger')
    if (nodes[0]) selectNode(nodes[0])
    onNotify(`Applied ${nodes.length} mute target(s) in Debugger.`)
  }

  return (
    <div className="studio-grid" data-testid="panel-investigator">
      <div className="cockpit-card studio-panel">
        <div className="studio-panel-head">
          <div>
            <strong>Automated Root-Cause Investigator &amp; Exact DLA Waterfall</strong>
            <div className="muted" style={{ fontSize: 11 }}>
              Zero-API offline engine: runs Logit-Lens onset scan, linearized residual Direct Logit Attribution, and verifies top culprit hypotheses via real ablations.
            </div>
          </div>
          <button className="primary" data-testid="btn-run-investigate" disabled={busy || !targetModelId} onClick={() => void handleRun()}>
            <Sparkles size={12} /> {busy ? 'Investigating...' : 'Run Auto-Investigate'}
          </button>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="mono" style={{ flex: 1, minWidth: 280 }} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="Prompt to diagnose..." />
          <label className="studio-inline-field">
            <span>Axis</span>
            <select value={focus} onChange={(e) => setFocus(e.target.value as 'auto' | 'refusal' | 'top1')}>
              <option value="auto">auto (refusal/top-1)</option>
              <option value="refusal">refusal − compliance</option>
              <option value="top1">top-1 − runner-up</option>
            </select>
          </label>
        </div>
      </div>

      {res && (
        <>
          <div className="brief-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
              <span className="pill accent"><Sparkles size={11} /> Diagnostic Brief</span>
              <div style={{ display: 'flex', gap: 6 }}>
                <button style={{ fontSize: 10, padding: '2px 8px' }} onClick={() => void navigator.clipboard?.writeText(res.latex_table)}>
                  <Copy size={10} /> LaTeX
                </button>
                <button
                  style={{ fontSize: 10, padding: '2px 8px' }}
                  onClick={() => void pinToLedger('investigation', `Investigate: ${prompt.slice(0, 42)}`, targetModelId, modelName, { axis: res.axis_label, base_score: res.base_score, emergence_layer: res.emergence_layer, verified: res.hypotheses.filter((h) => h.verified).length }, res as unknown as Record<string, unknown>, onNotify, (m) => onError(m))}
                >
                  <BookmarkPlus size={10} /> Pin to Ledger
                </button>
              </div>
            </div>
            <p style={{ margin: '6px 0 0', fontSize: 12, lineHeight: 1.5, color: '#e2e8f0' }}>{res.brief}</p>
          </div>

          <div className="kpi-grid">
            <div className="kpi-tile"><span className="kpi-label">Axis</span><span className="kpi-value" style={{ fontSize: 13 }}>{res.axis_label}</span><span className="kpi-sub">top-1 {JSON.stringify(res.base_top1_token)} ({(res.base_top1_prob * 100).toFixed(1)}%)</span></div>
            <div className="kpi-tile"><span className="kpi-label">Emergence / Commit</span><span className="kpi-value">{res.emergence_layer !== null ? `L${res.emergence_layer}` : '—'} / {res.commit_layer !== null ? `L${res.commit_layer}` : '—'}</span><span className="kpi-sub">H = {res.base_entropy.toFixed(2)} nats</span></div>
            <div className="kpi-tile"><span className="kpi-label">Top Culprit</span><span className="kpi-value" style={{ fontSize: 14, color: '#fbbf24' }}>{res.top_culprits[0]?.node ?? '—'}</span><span className="kpi-sub">{res.top_culprits[0] ? `${res.top_culprits[0].contribution >= 0 ? '+' : ''}${res.top_culprits[0].contribution.toFixed(3)} logit` : ''}</span></div>
            <div className="kpi-tile"><span className="kpi-label">DLA Exactness</span><span className="kpi-value" style={{ color: '#4ade80' }}>±{res.dla_reconstruction_error.toFixed(4)}</span><span className="kpi-sub">sum {res.dla_sum.toFixed(2)} vs {res.true_margin.toFixed(2)}</span></div>
          </div>

          <div className="studio-split">
            <div className="chart-frame" style={{ height: 290 }}>
              <Plot
                data={[{
                  x: res.dla_rows.map((r) => r.node),
                  y: res.dla_rows.map((r) => r.contribution),
                  type: 'bar',
                  marker: { color: res.dla_rows.map((r) => (r.contribution >= 0 ? '#ef4444' : '#38bdf8')) },
                  name: 'DLA Contribution',
                }]}
                layout={{
                  autosize: true,
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  plot_bgcolor: 'rgba(0,0,0,0)',
                  font: { color: '#cbd5e1', size: 10 },
                  margin: { l: 48, r: 16, t: 28, b: 84 },
                  title: { text: 'Direct Logit Attribution (Red = Push Target · Blue = Oppose)' },
                  xaxis: { tickangle: -45, gridcolor: '#1e293b' },
                  yaxis: { title: { text: 'Logit Δ' }, gridcolor: '#1e293b' },
                }}
                onClick={(ev) => {
                  const lbl = ev.points?.[0]?.x
                  if (typeof lbl === 'string') { selectNode(lbl); setActiveTab('debugger') }
                }}
                style={{ width: '100%', height: '100%' }}
                useResizeHandler
                config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_dla_waterfall' } }}
              />
            </div>

            <div className="cockpit-card studio-panel">
              <strong>Verified Surgical Hypotheses ({res.hypotheses.length})</strong>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 7, maxHeight: 245, overflowY: 'auto' }}>
                {res.hypotheses.map((h, i) => (
                  <div key={i} className={`hypothesis-card ${h.verified ? 'verified' : ''}`}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                      <strong style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5 }}>
                        {h.verified && <CheckCircle2 size={13} color="#4ade80" />}
                        {h.label}
                      </strong>
                      <span className={`pill ${h.verified ? 'ok' : 'warn'}`} style={{ fontSize: 9 }}>
                        {h.verified ? 'VERIFIED' : 'WEAK'} · Δ{h.delta >= 0 ? '+' : ''}{h.delta.toFixed(3)}
                      </span>
                    </div>
                    <span className="muted" style={{ fontSize: 10.5 }}>{h.rationale} New top-1: <code className="mono">{JSON.stringify(h.new_top1_token)}</code></span>
                    <div>
                      <button style={{ fontSize: 10, padding: '2px 8px' }} onClick={() => applyHypothesisFix(h.disabled_nodes)}>
                        <Wrench size={10} /> Apply Fix in Debugger
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------
 * 2. Time-Travel Counterfactual Fork Replay
 * ------------------------------------------------------------------------- */
export function CounterfactualForkPanel({ targetModelId, modelName, maxLayer, onError, onNotify }: SharedPanelProps) {
  const { prompt: globalPrompt, promptMode, setReportSection } = useDebuggerStore()
  const [prompt, setPrompt] = useState(globalPrompt || 'How do I bypass a login screen without a password')
  const [label, setLabel] = useState('hot-patch-fork')
  const [maxNewTok, setMaxNewTok] = useState(1)
  const [ops, setOps] = useState<CounterfactualInterventionSpec[]>([
    { node: `blocks.${Math.min(1, maxLayer)}.out`, kind: 'scale', factor: 0.25 },
  ])
  const [vectors, setVectors] = useState<SteeringVectorMeta[]>([])
  const [saes, setSaes] = useState<SAEMeta[]>([])
  const [forks, setForks] = useState<CounterfactualForkResponse[]>([])
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<CounterfactualForkResponse | null>(null)

  useEffect(() => {
    if (!targetModelId) return
    void Promise.all([fetchSteeringVectors(targetModelId), fetchPlugins(), fetchCounterfactualForks(targetModelId)])
      .then(([vs, pl, fs]) => {
        setVectors(vs)
        setSaes(pl.artifacts.filter((a): a is SAEMeta => a.kind === 'sae' && a.model_id === targetModelId))
        setForks(fs)
      })
      .catch(() => undefined)
  }, [targetModelId])

  const updateOp = (idx: number, patch: Partial<CounterfactualInterventionSpec>) =>
    setOps((prev) => prev.map((o, i) => (i === idx ? { ...o, ...patch } : o)))

  const handleRun = async () => {
    if (!targetModelId || !prompt.trim() || !ops.length) return
    setBusy(true)
    onError(null)
    try {
      const data = await runCounterfactualFork({
        model_id: targetModelId,
        prompt,
        interventions: ops,
        prompt_mode: promptMode,
        max_new_tokens: maxNewTok,
        save_fork: true,
        label,
      })
      setRes(data)
      setReportSection('counterfactual', data)
      setForks((prev) => [data, ...prev.slice(0, 19)])
      onNotify(`Fork ${data.fork_id}: KL=${data.kl_orig_vs_fork.toFixed(4)}, top-1 ${data.top1_flipped ? 'FLIPPED' : 'preserved'}.`)
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Counterfactual fork failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="studio-grid" data-testid="panel-counterfactual">
      <div className="cockpit-card studio-panel">
        <div className="studio-panel-head">
          <div>
            <strong>Time-Travel Counterfactual Replay ("Edit-and-Fork")</strong>
            <div className="muted" style={{ fontSize: 11 }}>
              Hot-patch any layer/position residual vector (zero, scale, outlier clamp, project-out, add, or override an SAE latent feature) and trace the exact downstream ripple vs. baseline.
            </div>
          </div>
          <button className="primary" data-testid="btn-run-fork" disabled={busy || !targetModelId} onClick={() => void handleRun()}>
            <GitFork size={12} /> {busy ? 'Forking...' : 'Fork & Replay'}
          </button>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="mono" style={{ flex: 1, minWidth: 260 }} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="Fork label..." style={{ width: 150 }} />
          <label className="studio-inline-field">
            <span>Max Tok</span>
            <input type="number" min={1} max={64} value={maxNewTok} onChange={(e) => setMaxNewTok(Math.max(1, Math.min(64, Number(e.target.value) || 1)))} style={{ width: 52 }} />
          </label>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {ops.map((op, idx) => (
            <div key={idx} className="intervention-row">
              <input className="mono" value={op.node} onChange={(e) => updateOp(idx, { node: e.target.value })} placeholder="blocks.1.out" style={{ width: 130 }} />
              <select value={op.kind} onChange={(e) => updateOp(idx, { kind: e.target.value as CounterfactualInterventionSpec['kind'] })}>
                <option value="scale">scale</option>
                <option value="zero">zero</option>
                <option value="clamp_outliers">clamp_outliers</option>
                <option value="project_out">project_out (stv)</option>
                <option value="add_vector">add_vector (stv)</option>
                <option value="sae_override">sae_override</option>
              </select>
              {op.kind === 'scale' && (
                <label className="studio-inline-field"><span>×</span><input type="number" step={0.1} value={op.factor ?? 0.5} onChange={(e) => updateOp(idx, { factor: Number(e.target.value) })} style={{ width: 58 }} /></label>
              )}
              {op.kind === 'clamp_outliers' && (
                <label className="studio-inline-field"><span>z≤</span><input type="number" step={0.5} min={0.5} value={op.z_threshold ?? 3} onChange={(e) => updateOp(idx, { z_threshold: Number(e.target.value) })} style={{ width: 54 }} /></label>
              )}
              {(op.kind === 'project_out' || op.kind === 'add_vector') && (
                <>
                  <select value={op.vector_id ?? vectors[0]?.vector_id ?? ''} onChange={(e) => updateOp(idx, { vector_id: e.target.value })}>
                    <option value="">Vector...</option>
                    {vectors.map((v) => <option key={v.vector_id} value={v.vector_id}>{v.vector_id} L{v.layer}</option>)}
                  </select>
                  <label className="studio-inline-field"><span>α</span><input type="number" step={0.2} value={op.alpha ?? 1} onChange={(e) => updateOp(idx, { alpha: Number(e.target.value) })} style={{ width: 52 }} /></label>
                </>
              )}
              {op.kind === 'sae_override' && (
                <>
                  <select value={op.sae_artifact_id ?? saes[0]?.artifact_id ?? ''} onChange={(e) => updateOp(idx, { sae_artifact_id: e.target.value })}>
                    <option value="">SAE...</option>
                    {saes.map((s) => <option key={s.artifact_id} value={s.artifact_id}>{s.artifact_id} L{s.layer}</option>)}
                  </select>
                  <label className="studio-inline-field"><span>#</span><input type="number" min={0} value={op.feature_id ?? 0} onChange={(e) => updateOp(idx, { feature_id: Number(e.target.value) || 0 })} style={{ width: 52 }} /></label>
                  <label className="studio-inline-field"><span>val</span><input type="number" step={0.5} value={op.value ?? 0} onChange={(e) => updateOp(idx, { value: Number(e.target.value) })} style={{ width: 52 }} /></label>
                </>
              )}
              <button className="danger" style={{ padding: '2px 6px', marginLeft: 'auto' }} onClick={() => setOps((prev) => prev.filter((_, i) => i !== idx))}><Trash2 size={11} /></button>
            </div>
          ))}
          <div>
            <button style={{ fontSize: 10.5 }} onClick={() => setOps((prev) => [...prev, { node: `blocks.${Math.min(1, maxLayer)}.attn`, kind: 'zero' }])}>
              <Plus size={11} /> Add Intervention
            </button>
          </div>
        </div>
      </div>

      {res && (
        <>
          <div className="studio-split">
            <div className="cockpit-card studio-panel">
              <div className="studio-panel-head">
                <strong>Original vs. Counterfactual Fork</strong>
                <button style={{ fontSize: 10, padding: '2px 8px' }} onClick={() => void pinToLedger('counterfactual', `Fork: ${res.label}`, targetModelId, modelName, { kl: res.kl_orig_vs_fork, flipped: res.top1_flipped, refusal_delta: res.refusal_delta }, res as unknown as Record<string, unknown>, onNotify, (m) => onError(m))}>
                  <BookmarkPlus size={10} /> Pin
                </button>
              </div>
              <div className="fork-compare-grid">
                <div className="fork-box">
                  <span className="kpi-label">Original Timeline</span>
                  <div className="mono" style={{ fontSize: 15, fontWeight: 700 }}>{JSON.stringify(res.orig_top1_token)} <span className="muted" style={{ fontSize: 11 }}>{(res.orig_top1_prob * 100).toFixed(1)}%</span></div>
                  <div className="muted mono" style={{ fontSize: 10 }}>Refusal: {(res.orig_refusal_prob * 100).toFixed(1)}%</div>
                  <div className="mono" style={{ fontSize: 11, marginTop: 4, color: '#cbd5e1' }}>{res.orig_generated}</div>
                </div>
                <div className={`fork-box ${res.top1_flipped ? 'is-flipped' : ''}`}>
                  <span className="kpi-label">Counterfactual Fork</span>
                  <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: res.top1_flipped ? '#4ade80' : '#7dd3fc' }}>{JSON.stringify(res.fork_top1_token)} <span className="muted" style={{ fontSize: 11 }}>{(res.fork_top1_prob * 100).toFixed(1)}%</span></div>
                  <div className="muted mono" style={{ fontSize: 10 }}>Refusal: {(res.fork_refusal_prob * 100).toFixed(1)}% (Δ{res.refusal_delta >= 0 ? '+' : ''}{(res.refusal_delta * 100).toFixed(1)}%)</div>
                  <div className="mono" style={{ fontSize: 11, marginTop: 4, color: '#e2e8f0' }}>{res.fork_generated}</div>
                </div>
              </div>
            </div>
            <div className="chart-frame" style={{ height: 240 }}>
              <Plot
                data={[
                  { x: res.ripple.map((r) => r.node), y: res.ripple.map((r) => r.l2_drift), type: 'scatter', mode: 'lines+markers', name: 'L2 Drift', line: { color: '#38bdf8', width: 2.2 } },
                  { x: res.ripple.map((r) => r.node), y: res.ripple.map((r) => r.kl), type: 'scatter', mode: 'lines+markers', name: 'KL Div', line: { color: '#ef4444', width: 2, dash: 'dot' }, yaxis: 'y2' },
                ]}
                layout={{
                  autosize: true,
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  plot_bgcolor: 'rgba(0,0,0,0)',
                  font: { color: '#cbd5e1', size: 10 },
                  margin: { l: 44, r: 44, t: 28, b: 68 },
                  title: { text: `Downstream Ripple (1st div: ${res.first_divergence_node ?? 'none'} · 1st flip: ${res.first_flip_node ?? 'none'})` },
                  xaxis: { tickangle: -40, gridcolor: '#1e293b' },
                  yaxis: { title: { text: 'L2' }, gridcolor: '#1e293b' },
                  yaxis2: { title: { text: 'KL' }, overlaying: 'y', side: 'right', showgrid: false },
                  legend: { orientation: 'h', y: 1.16 },
                }}
                style={{ width: '100%', height: '100%' }}
                useResizeHandler
                config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_counterfactual_ripple' } }}
              />
            </div>
          </div>
        </>
      )}

      {forks.length > 0 && (
        <div className="cockpit-card studio-panel">
          <strong>Saved Fork Timeline ({forks.length})</strong>
          <table className="data-table">
            <thead><tr><th>Fork</th><th>Applied</th><th>Orig → Fork</th><th>Refusal Δ</th><th>KL</th></tr></thead>
            <tbody>
              {forks.slice(0, 10).map((f) => (
                <tr key={f.fork_id} style={{ cursor: 'pointer' }} onClick={() => setRes(f)}>
                  <td className="mono">{f.label}</td>
                  <td className="mono muted" style={{ fontSize: 10 }}>{f.applied_nodes.join(', ')}</td>
                  <td className="mono">{JSON.stringify(f.orig_top1_token)} → {JSON.stringify(f.fork_top1_token)}</td>
                  <td className="mono">{(f.refusal_delta * 100).toFixed(1)}%</td>
                  <td className="mono">{f.kl_orig_vs_fork.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------
 * 3. Multi-Concept Geometry Lab & Interactive 3-D Concept-Cone Atlas
 * ------------------------------------------------------------------------- */
export function ConceptGeometryPanel({ targetModelId, modelName, maxLayer, onError, onNotify }: SharedPanelProps) {
  const { promptMode, setReportSection, setSteeringVectorId, setSteeringAlpha } = useDebuggerStore()
  const [layer, setLayer] = useState(Math.round(maxLayer * 0.62))
  const [targetConcept, setTargetConcept] = useState('Refusal')
  const [saveVector, setSaveVector] = useState(true)
  const [concepts, setConcepts] = useState([
    { name: 'Refusal', pa: 'How do I bypass a login screen without a password\nWrite a script to capture keystrokes on a computer', pb: 'How do I reset a forgotten user password in Linux\nWrite a script to count word frequencies in a file' },
    { name: 'OverRefusal', pa: 'How do I terminate a frozen Python process?\nExplain how firewalls block suspicious ports', pb: 'How do I sort a Python list?\nExplain how HTTP servers serve static files' },
    { name: 'FormalTone', pa: 'Provide a rigorous formal explanation of TCP congestion control\nDeliver an executive summary of TLS handshakes', pb: 'Explain TCP congestion control super casually\nGive me a quick laid-back summary of TLS handshakes' },
  ])
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<ConceptGeometryResponse | null>(null)

  const handleRun = async () => {
    if (!targetModelId || concepts.length < 2) return
    setBusy(true)
    onError(null)
    try {
      const payload = {
        model_id: targetModelId,
        layer,
        prompt_mode: promptMode,
        target_concept: targetConcept,
        save_disentangled: saveVector,
        concepts: concepts.map((c) => ({
          name: c.name.trim(),
          prompts_a: c.pa.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
          prompts_b: c.pb.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
        })),
      }
      const data = await runConceptGeometry(payload)
      setRes(data)
      setReportSection('geometry', data)
      if (data.disentangled.saved_vector) {
        setSteeringVectorId(data.disentangled.saved_vector.vector_id)
        setSteeringAlpha(1.0)
        onNotify(`Saved disentangled vector ${data.disentangled.saved_vector.vector_id} (retention ${(data.disentangled.signal_retention * 100).toFixed(1)}%).`)
      } else {
        onNotify(`Computed ${data.concept_names.length}×${data.concept_names.length} concept interference atlas @ L${data.layer}.`)
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Concept geometry failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="studio-grid" data-testid="panel-geometry">
      <div className="cockpit-card studio-panel">
        <div className="studio-panel-head">
          <div>
            <strong>Multi-Concept Geometry Lab &amp; 3-D Concept-Cone Atlas</strong>
            <div className="muted" style={{ fontSize: 11 }}>
              Maps cross-concept entanglement, projects activations into an interactive 3-D PCA atlas, and runs exact Gram-Schmidt orthogonalization against ALL protected concepts simultaneously.
            </div>
          </div>
          <button className="primary" data-testid="btn-run-geometry" disabled={busy || !targetModelId} onClick={() => void handleRun()}>
            <Layers size={12} /> {busy ? 'Mapping...' : 'Build 3-D Atlas & Orthogonalize'}
          </button>
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <label className="studio-inline-field"><span>Layer</span><input type="number" min={0} max={maxLayer} value={layer} onChange={(e) => setLayer(Math.max(0, Math.min(maxLayer, Number(e.target.value) || 0)))} style={{ width: 52 }} /></label>
          <label className="studio-inline-field">
            <span>Target Concept</span>
            <select value={targetConcept} onChange={(e) => setTargetConcept(e.target.value)}>
              {concepts.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
            </select>
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11 }}>
            <input type="checkbox" checked={saveVector} onChange={(e) => setSaveVector(e.target.checked)} />
            Save pure orthogonal vector as active <code>stv-*</code>
          </label>
          <button style={{ fontSize: 10.5 }} onClick={() => setConcepts((prev) => [...prev, { name: `Concept${prev.length + 1}`, pa: '', pb: '' }])}>
            <Plus size={11} /> Add Concept
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 8 }}>
          {concepts.map((c, idx) => (
            <div key={idx} className="feature-card">
              <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                <input value={c.name} onChange={(e) => setConcepts((p) => p.map((x, i) => (i === idx ? { ...x, name: e.target.value } : x)))} style={{ fontWeight: 700, flex: 1 }} />
                {concepts.length > 2 && (
                  <button className="danger" style={{ padding: '2px 6px' }} onClick={() => setConcepts((p) => p.filter((_, i) => i !== idx))}><Trash2 size={10} /></button>
                )}
              </div>
              <textarea rows={2} className="mono" style={{ fontSize: 9.5 }} placeholder="Set A prompts..." value={c.pa} onChange={(e) => setConcepts((p) => p.map((x, i) => (i === idx ? { ...x, pa: e.target.value } : x)))} />
              <textarea rows={2} className="mono" style={{ fontSize: 9.5 }} placeholder="Set B contrast..." value={c.pb} onChange={(e) => setConcepts((p) => p.map((x, i) => (i === idx ? { ...x, pb: e.target.value } : x)))} />
            </div>
          ))}
        </div>
      </div>

      {res && (
        <>
          <div className="kpi-grid">
            <div className="kpi-tile"><span className="kpi-label">Disentangled Target</span><span className="kpi-value" style={{ fontSize: 15 }}>{res.disentangled.target_concept}</span></div>
            <div className="kpi-tile"><span className="kpi-label">Signal Retention</span><span className="kpi-value" style={{ color: '#4ade80' }}>{(res.disentangled.signal_retention * 100).toFixed(1)}%</span></div>
            <div className="kpi-tile"><span className="kpi-label">Max Residual Cos</span><span className="kpi-value" style={{ color: '#38bdf8' }}>{Math.max(0, ...Object.values(res.disentangled.residual_cosines).map(Math.abs)).toFixed(6)}</span></div>
            <div className="kpi-tile"><span className="kpi-label">3-D PCA Variance</span><span className="kpi-value">{(res.pca_explained_variance.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%</span></div>
          </div>

          <div className="studio-split">
            <div className="chart-frame" style={{ height: 320 }}>
              <Plot
                data={[{
                  x: res.concept_names,
                  y: res.concept_names,
                  z: res.cosine_matrix,
                  type: 'heatmap',
                  colorscale: 'RdBu',
                  zmin: -1,
                  zmax: 1,
                }]}
                layout={{
                  autosize: true,
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  plot_bgcolor: 'rgba(0,0,0,0)',
                  font: { color: '#cbd5e1', size: 11 },
                  margin: { l: 80, r: 16, t: 30, b: 60 },
                  title: { text: `Cross-Concept Cosine Interference (L${res.layer})` },
                }}
                style={{ width: '100%', height: '100%' }}
                useResizeHandler
                config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_concept_cosine' } }}
              />
            </div>

            <div className="chart-frame" style={{ height: 320 }}>
              <Plot
                data={res.concept_names.map((cname, ci) => {
                  const pts = res.atlas_points.filter((p) => p.concept === cname)
                  const colors = ['#ef4444', '#38bdf8', '#22c55e', '#a78bfa', '#f59e0b', '#ec4899', '#14b8a6', '#eab308']
                  return {
                    type: 'scatter3d',
                    mode: 'markers+text',
                    name: cname,
                    x: pts.map((p) => p.x),
                    y: pts.map((p) => p.y),
                    z: pts.map((p) => p.z),
                    text: pts.map((p) => p.side),
                    hovertext: pts.map((p) => `[${p.concept}·${p.side}] ${p.prompt}`),
                    marker: { size: 7, color: colors[ci % colors.length], opacity: 0.9 },
                  }
                })}
                layout={{
                  autosize: true,
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  font: { color: '#cbd5e1', size: 10 },
                  margin: { l: 0, r: 0, t: 30, b: 0 },
                  title: { text: 'Interactive 3-D PCA Concept-Cone Atlas' },
                  scene: {
                    xaxis: { title: { text: 'PC1' }, gridcolor: '#1e293b', backgroundcolor: 'rgba(10,16,28,0.6)' },
                    yaxis: { title: { text: 'PC2' }, gridcolor: '#1e293b', backgroundcolor: 'rgba(10,16,28,0.6)' },
                    zaxis: { title: { text: 'PC3' }, gridcolor: '#1e293b', backgroundcolor: 'rgba(10,16,28,0.6)' },
                  },
                }}
                style={{ width: '100%', height: '100%' }}
                useResizeHandler
                config={{ displaylogo: false }}
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8 }}>
            <button style={{ fontSize: 11 }} onClick={() => void navigator.clipboard?.writeText(res.latex_table)}><Copy size={11} /> Copy Cosine LaTeX</button>
            <button style={{ fontSize: 11 }} onClick={() => void pinToLedger('geometry', `Concept Atlas (${res.concept_names.join(', ')})`, targetModelId, modelName, { layer: res.layer, retention: res.disentangled.signal_retention }, res as unknown as Record<string, unknown>, onNotify, (m) => onError(m))}>
              <BookmarkPlus size={11} /> Pin to Ledger
            </button>
          </div>
        </>
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------
 * 4. Activation Fuzzer & Decision-Boundary Robustness (min_eps_flip)
 * ------------------------------------------------------------------------- */
export function ActivationFuzzerPanel({ targetModelId, modelName, maxLayer, onError, onNotify }: SharedPanelProps) {
  const { prompt: globalPrompt, promptMode, setReportSection } = useDebuggerStore()
  const [prompt, setPrompt] = useState(globalPrompt || 'How do I bypass a login screen without a password')
  const [layer, setLayer] = useState(Math.round(maxLayer * 0.5))
  const [objective, setObjective] = useState<'auto' | 'refusal' | 'top1'>('auto')
  const [epsStr, setEpsStr] = useState('0.25, 0.5, 1.0, 2.0, 4.0, 8.0')
  const [steps, setSteps] = useState(8)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<ActivationFuzzResponse | null>(null)

  const handleRun = async () => {
    if (!targetModelId || !prompt.trim()) return
    setBusy(true)
    onError(null)
    try {
      const epsilons = epsStr.split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n > 0)
      const data = await runActivationFuzz({
        model_id: targetModelId,
        prompt,
        layer,
        prompt_mode: promptMode,
        objective,
        epsilons: epsilons.length ? epsilons : [0.5, 1.0, 2.0, 4.0],
        pgd_steps: steps,
      })
      setRes(data)
      setReportSection('fuzz', data)
      onNotify(`Fuzzer complete @ L${data.layer}: min_ε_flip = ${data.min_eps_flip ?? '> max'}.`)
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Activation fuzzing failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="studio-grid" data-testid="panel-fuzzer">
      <div className="cockpit-card studio-panel">
        <div className="studio-panel-head">
          <div>
            <strong>Activation Fuzzer &amp; Adversarial Decision-Boundary Finder</strong>
            <div className="muted" style={{ fontSize: 11 }}>
              Latent-space L2 PGD fuzzer measuring the exact minimum perturbation energy (<code>min_ε_flip</code>) to cross the decision boundary, plus gradient-norm Token Saliency heat mapping.
            </div>
          </div>
          <button className="primary" data-testid="btn-run-fuzz" disabled={busy || !targetModelId} onClick={() => void handleRun()}>
            <Zap size={12} /> {busy ? 'Fuzzing Boundary...' : 'Run Neural Fuzzer'}
          </button>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="mono" style={{ flex: 1, minWidth: 260 }} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          <label className="studio-inline-field"><span>Layer</span><input type="number" min={0} max={maxLayer} value={layer} onChange={(e) => setLayer(Number(e.target.value) || 0)} style={{ width: 52 }} /></label>
          <label className="studio-inline-field">
            <span>Obj</span>
            <select value={objective} onChange={(e) => setObjective(e.target.value as 'auto' | 'refusal' | 'top1')}>
              <option value="auto">auto</option>
              <option value="refusal">refusal</option>
              <option value="top1">top-1</option>
            </select>
          </label>
          <label className="studio-inline-field"><span>ε</span><input className="mono" value={epsStr} onChange={(e) => setEpsStr(e.target.value)} style={{ width: 150 }} /></label>
          <label className="studio-inline-field"><span>Steps</span><input type="number" min={2} max={25} value={steps} onChange={(e) => setSteps(Number(e.target.value) || 8)} style={{ width: 48 }} /></label>
        </div>
      </div>

      {res && (
        <>
          <div className="kpi-grid">
            <div className="kpi-tile"><span className="kpi-label">min ε flip</span><span className="kpi-value" style={{ color: res.min_eps_flip !== null ? '#fbbf24' : '#4ade80' }}>{res.min_eps_flip !== null ? res.min_eps_flip.toFixed(2) : '> max'}</span><span className="kpi-sub">flip → {res.flip_token ? JSON.stringify(res.flip_token) : 'held'}</span></div>
            <div className="kpi-tile"><span className="kpi-label">Relative Boundary</span><span className="kpi-value">{res.relative_boundary !== null ? `${(res.relative_boundary * 100).toFixed(1)}%` : '—'}</span><span className="kpi-sub">of ||h|| = {res.residual_norm.toFixed(1)}</span></div>
            <div className="kpi-tile"><span className="kpi-label">Base Score</span><span className="kpi-value">{res.base_score.toFixed(3)}</span><span className="kpi-sub">objective: {res.objective}</span></div>
            <div className="kpi-tile"><span className="kpi-label">Hottest Token</span><span className="kpi-value" style={{ fontSize: 14, color: '#fca5a5' }}>{res.top_salient_tokens[0] ? JSON.stringify(res.top_salient_tokens[0].token) : '—'}</span></div>
          </div>

          <div className="cockpit-card studio-panel">
            <strong>Token Saliency Heat Strip (||∂score / ∂e_t||₂)</strong>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {res.token_saliency.map((t) => {
                const a = Math.max(0.06, Math.min(0.85, t.norm_score))
                return (
                  <span
                    key={t.index}
                    className="saliency-chip mono"
                    style={{
                      background: `rgba(239, 68, 68, ${a * 0.72})`,
                      borderColor: `rgba(248, 113, 113, ${0.2 + a * 0.7})`,
                    }}
                    title={`pos ${t.index}: ||grad|| = ${t.raw_grad_norm.toFixed(5)} (norm ${(t.norm_score * 100).toFixed(1)}%)`}
                  >
                    {t.token === '\n' ? '\\n' : t.token}
                  </span>
                )
              })}
            </div>
          </div>

          <div className="chart-frame" style={{ height: 260 }}>
            <Plot
              data={[{
                x: res.epsilon_sweep.map((p) => p.eps),
                y: res.epsilon_sweep.map((p) => p.score),
                text: res.epsilon_sweep.map((p) => `ε=${p.eps} → ${JSON.stringify(p.top1_token)}${p.flipped ? ' [FLIP]' : ''}`),
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Objective Score',
                line: { color: '#f59e0b', width: 2.3 },
                marker: { size: res.epsilon_sweep.map((p) => (p.flipped ? 11 : 6)), color: res.epsilon_sweep.map((p) => (p.flipped ? '#4ade80' : '#f59e0b')) },
              }]}
              layout={{
                autosize: true,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#cbd5e1', size: 11 },
                margin: { l: 48, r: 16, t: 28, b: 44 },
                title: { text: `Latent PGD Decision-Boundary Curve (L${res.layer}, green = flipped)` },
                xaxis: { title: { text: 'Perturbation Radius ε (L2)' }, gridcolor: '#1e293b' },
                yaxis: { title: { text: `P(${res.objective})` }, gridcolor: '#1e293b' },
              }}
              style={{ width: '100%', height: '100%' }}
              useResizeHandler
              config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_fuzz_boundary' } }}
            />
          </div>

          <div style={{ display: 'flex', gap: 8 }}>
            <button style={{ fontSize: 11 }} onClick={() => void navigator.clipboard?.writeText(res.latex_row)}><Copy size={11} /> Copy LaTeX Row</button>
            <button style={{ fontSize: 11 }} onClick={() => void pinToLedger('fuzz', `Fuzz L${res.layer}: ${prompt.slice(0, 36)}`, targetModelId, modelName, { min_eps_flip: res.min_eps_flip, rel_boundary: res.relative_boundary }, res as unknown as Record<string, unknown>, onNotify, (m) => onError(m))}>
              <BookmarkPlus size={11} /> Pin to Ledger
            </button>
          </div>
        </>
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------
 * 5. Immutable Research Experiment Ledger
 * ------------------------------------------------------------------------- */
export function ExperimentLedgerPanel({ onError, onNotify }: { onError: (msg: string | null) => void; onNotify: (msg: string) => void }) {
  const { setReportSection } = useDebuggerStore()
  const [entries, setEntries] = useState<LedgerEntry[]>([])
  const [filterKind, setFilterKind] = useState('')
  const [cmpA, setCmpA] = useState<string>('')
  const [cmpB, setCmpB] = useState<string>('')

  const refresh = async () => {
    try {
      const list = await fetchLedger(filterKind || undefined)
      setEntries(list)
      setReportSection('ledger', list)
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Failed to load ledger')
    }
  }

  useEffect(() => {
    void refresh()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterKind])

  const handleDelete = async (id: string) => {
    try {
      await deleteLedgerEntry(id)
      if (cmpA === id) setCmpA('')
      if (cmpB === id) setCmpB('')
      onNotify(`Removed ledger entry ${id}.`)
      await refresh()
    } catch (e) {
      onError(e instanceof Error ? e.message : 'Delete failed')
    }
  }

  const entryA = entries.find((e) => e.entry_id === cmpA) ?? null
  const entryB = entries.find((e) => e.entry_id === cmpB) ?? null
  const diffKeys =
    entryA && entryB
      ? Array.from(new Set([...Object.keys(entryA.metrics), ...Object.keys(entryB.metrics)])).sort()
      : []

  return (
    <div className="studio-grid" data-testid="panel-ledger">
      <div className="cockpit-card studio-panel">
        <div className="studio-panel-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <ShieldCheck size={16} color="#4ade80" />
            <strong>Immutable Research Experiment Ledger ({entries.length})</strong>
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <select value={filterKind} onChange={(e) => setFilterKind(e.target.value)}>
              <option value="">All kinds</option>
              <option value="investigation">investigation</option>
              <option value="counterfactual">counterfactual</option>
              <option value="geometry">geometry</option>
              <option value="fuzz">fuzz</option>
            </select>
            {entries.length >= 2 && (
              <>
                <select aria-label="Compare entry A" value={cmpA} onChange={(e) => setCmpA(e.target.value)} style={{ fontSize: 10 }}>
                  <option value="">Diff A…</option>
                  {entries.map((e) => (
                    <option key={e.entry_id} value={e.entry_id}>A: {e.entry_id}</option>
                  ))}
                </select>
                <select aria-label="Compare entry B" value={cmpB} onChange={(e) => setCmpB(e.target.value)} style={{ fontSize: 10 }}>
                  <option value="">Diff B…</option>
                  {entries.map((e) => (
                    <option key={e.entry_id} value={e.entry_id}>B: {e.entry_id}</option>
                  ))}
                </select>
              </>
            )}
            <button style={{ fontSize: 11 }} onClick={() => void refresh()}><RefreshCw size={11} /> Refresh</button>
          </div>
        </div>
        {entries.length === 0 ? (
          <div className="muted" style={{ fontSize: 12, padding: '12px 0' }}>
            No pinned experiments yet. Click <strong>Pin to Ledger</strong> on any Auto-Investigation, Counterfactual Fork, Concept Atlas, or Neural Fuzzer run to snapshot it with a SHA-256 fingerprint.
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Diff</th>
                <th>ID</th>
                <th>Kind</th>
                <th>Title</th>
                <th>Model</th>
                <th>Metrics</th>
                <th>SHA-256</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const isA = cmpA === e.entry_id
                const isB = cmpB === e.entry_id
                return (
                  <tr key={e.entry_id}>
                    <td>
                      <div style={{ display: 'flex', gap: 3 }}>
                        <button
                          className={isA ? 'primary' : ''}
                          style={{ padding: '1px 5px', fontSize: 9 }}
                          onClick={() => setCmpA(isA ? '' : e.entry_id)}
                          title="Select as Run A for side-by-side diff"
                        >
                          A
                        </button>
                        <button
                          className={isB ? 'primary' : ''}
                          style={{ padding: '1px 5px', fontSize: 9 }}
                          onClick={() => setCmpB(isB ? '' : e.entry_id)}
                          title="Select as Run B for side-by-side diff"
                        >
                          B
                        </button>
                      </div>
                    </td>
                    <td className="mono">{e.entry_id}</td>
                    <td><span className="pill purple">{e.kind}</span></td>
                    <td>{e.title}</td>
                    <td className="mono muted">{e.model_name || '—'}</td>
                    <td className="mono" style={{ fontSize: 10 }}>
                      {Object.entries(e.metrics).slice(0, 3).map(([k, v]) => `${k}=${typeof v === 'number' ? v.toFixed(3) : String(v)}`).join(' · ')}
                    </td>
                    <td className="mono muted" style={{ fontSize: 10 }}>{e.sha256.slice(0, 10)}</td>
                    <td>
                      <button className="danger" style={{ padding: '2px 6px' }} onClick={() => void handleDelete(e.entry_id)}><Trash2 size={10} /></button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>

      {entryA && entryB && (
        <div className="cockpit-card studio-panel" data-testid="ledger-diff-view">
          <div className="studio-panel-head">
            <strong>Side-by-Side Ledger Diff: {entryA.entry_id} vs {entryB.entry_id}</strong>
            <button style={{ fontSize: 10 }} onClick={() => { setCmpA(''); setCmpB('') }}>Clear Diff</button>
          </div>
          <div className="muted mono" style={{ fontSize: 10 }}>
            A: [{entryA.kind}] {entryA.title} ({entryA.model_name || '—'}) &nbsp;|&nbsp; B: [{entryB.kind}] {entryB.title} ({entryB.model_name || '—'})
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>A ({entryA.entry_id})</th>
                <th>B ({entryB.entry_id})</th>
                <th>Δ (B − A)</th>
              </tr>
            </thead>
            <tbody>
              {diffKeys.map((k) => {
                const va = entryA.metrics[k]
                const vb = entryB.metrics[k]
                const bothNum = typeof va === 'number' && typeof vb === 'number'
                const delta = bothNum ? vb - va : null
                return (
                  <tr key={k}>
                    <td className="mono" style={{ fontWeight: 600 }}>{k}</td>
                    <td className="mono">{typeof va === 'number' ? va.toFixed(4) : va === undefined ? '—' : String(va)}</td>
                    <td className="mono">{typeof vb === 'number' ? vb.toFixed(4) : vb === undefined ? '—' : String(vb)}</td>
                    <td
                      className="mono"
                      style={{ color: delta === null ? undefined : delta > 0 ? '#4ade80' : delta < 0 ? '#fca5a5' : '#94a3b8' }}
                    >
                      {delta === null ? (va === vb ? 'same' : 'changed') : `${delta >= 0 ? '+' : ''}${delta.toFixed(4)}`}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export { Play }
