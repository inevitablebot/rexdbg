import { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Copy,
  FileSearch,
  GitCompare,
  Play,
  Plus,
  ShieldAlert,
  Sparkles,
  Trash2,
} from 'lucide-react'
import {
  fetchRexSigRules,
  runDecompileBlock,
  runForwardTaint,
  runRexSigScan,
  runSpectralBinDiff,
  saveRexSigRule,
} from '../../api/client'
import type {
  DecompileBlockResponse,
  ForwardTaintResponse,
  RexSigRule,
  RexSigScanResponse,
  SpectralBinDiffResponse,
} from '../../api/types'
import { useDebuggerStore } from '../../state/session'

interface SharedREProps {
  modelId: string
  layer: number
  prompt: string
  tokens: string[]
  onJumpToNeuron: (layer: number, neuronId: number) => void
  onJumpToHead: (layer: number, headId: number) => void
  onSymbolsChanged: () => void
  onError: (msg: string | null) => void
  onNotify: (msg: string) => void
}

function tokRepr(t: string): string {
  return t.replace(/\n/g, '\\n').replace(/\r/g, '\\r').replace(/\t/g, '\\t')
}

/* =========================================================================
 * 1. Neural FLIRT / YARA (.rexsig) Offline Circuit & Scar Scanner
 * ========================================================================= */
export function RexSigPanel({ modelId, onJumpToHead, onSymbolsChanged, onError, onNotify }: SharedREProps) {
  const { xrayCache, patchXRayCache } = useDebuggerStore()
  const [rules, setRules] = useState<RexSigRule[]>([])
  const [runProbes, setRunProbes] = useState(true)
  const [autoLabel, setAutoLabel] = useState(true)
  const [busy, setBusy] = useState(false)
  const res: RexSigScanResponse | null = xrayCache[modelId]?.rexsigRes ?? null
  const setRes = (v: RexSigScanResponse | null) => patchXRayCache(modelId, { rexsigRes: v })
  const [newRuleId, setNewRuleId] = useState('custom::strict_scar')
  const [newRuleThr, setNewRuleThr] = useState(5.0)
  const [newRuleDesc, setNewRuleDesc] = useState('Custom MP spectral spike alert rule')

  useEffect(() => {
    void fetchRexSigRules().then(setRules).catch(() => undefined)
  }, [])

  const handleScan = async () => {
    if (!modelId) return
    setBusy(true); onError(null)
    try {
      const r = await runRexSigScan({ model_id: modelId, run_microprobes: runProbes, auto_label_symbols: autoLabel })
      setRes(r)
      if (autoLabel && r.auto_labeled > 0) onSymbolsChanged()
      onNotify(`FLIRT scan complete: ${r.total_findings} hit(s), tamper risk ${r.tamper_risk_score}/100${r.auto_labeled ? `, labeled ${r.auto_labeled} symbols` : ''}.`)
    } catch (e) { onError(e instanceof Error ? e.message : 'RexSig scan failed') } finally { setBusy(false) }
  }

  const handleAddRule = async () => {
    try {
      await saveRexSigRule({
        id: newRuleId,
        category: 'custom',
        description: newRuleDesc,
        severity: 'medium',
        threshold: newRuleThr,
        tier: 1,
      })
      setRules(await fetchRexSigRules())
      onNotify(`Saved custom .rexsig rule ${newRuleId}.`)
    } catch (e) { onError(e instanceof Error ? e.message : 'Rule save failed') }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }} data-testid="panel-rexsig">
      <div className="xray-panel">
        <div className="xray-panel-head">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <FileSearch size={13} color="#00ff9c" /> Neural FLIRT / YARA Offline Scanner (.rexsig — Zero SAEs Required)
          </span>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label style={{ fontSize: 10, display: 'flex', gap: 4, alignItems: 'center' }}>
              <input type="checkbox" checked={runProbes} onChange={(e) => setRunProbes(e.target.checked)} /> Micro-Probes
            </label>
            <label style={{ fontSize: 10, display: 'flex', gap: 4, alignItems: 'center' }}>
              <input type="checkbox" checked={autoLabel} onChange={(e) => setAutoLabel(e.target.checked)} /> Auto-Label Symbols
            </label>
            <button className="primary" data-testid="btn-run-rexsig" disabled={busy || !modelId} onClick={() => void handleScan()}>
              <Sparkles size={12} /> {busy ? 'Scanning...' : 'SCAN MODEL'}
            </button>
          </div>
        </div>
        <div className="muted mono" style={{ fontSize: 10 }}>
          Tier 1: Marchenko–Pastur spectral scars (abliteration), LoRA rank staircase knees, frankenmerge seams, OV copy eigenstructure. Tier 2: synthetic repeated-sequence induction/previous-token/sink fingerprints.
        </div>
      </div>

      {res && (
        <>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <span className={`pill ${res.tamper_risk_score >= 50 ? 'danger' : res.tamper_risk_score > 0 ? 'warn' : 'ok'} mono`}>
              TAMPER RISK: {res.tamper_risk_score}/100
            </span>
            <span className="pill accent mono">RULES: {res.rules_checked}</span>
            <span className="pill ok mono">FINDINGS: {res.total_findings}</span>
            <span className="pill purple mono">AUTO-LABELED: {res.auto_labeled}</span>
          </div>

          <div className="xray-split-top">
            <div className="xray-panel">
              <div className="xray-panel-head"><span>Signature Hits ({res.findings.length})</span></div>
              {res.findings.length === 0 ? (
                <div className="muted mono" style={{ padding: 12, fontSize: 11 }}>Clean baseline — no tamper scars or threshold-exceeding circuit signatures triggered.</div>
              ) : (
                <div style={{ maxHeight: 330, overflowY: 'auto' }}>
                  <table className="xray-table">
                    <thead><tr><th>Severity</th><th>Rule</th><th>Target</th><th>Symbol</th><th>Conf</th><th>Evidence</th><th /></tr></thead>
                    <tbody>
                      {res.findings.map((f, i) => (
                        <tr key={`${f.rule_id}-${f.target_id}-${i}`}>
                          <td><span className={`pill ${f.severity === 'high' ? 'danger' : f.severity === 'medium' ? 'warn' : 'accent'}`} style={{ fontSize: 9 }}>{f.severity}</span></td>
                          <td style={{ color: '#00e5ff' }}>{f.rule_id}</td>
                          <td>{f.target_id}</td>
                          <td><span className="xray-sym-badge">{f.symbol_label}</span></td>
                          <td>{(f.confidence * 100).toFixed(0)}%</td>
                          <td className="muted" style={{ fontSize: 9.5 }}>{f.evidence}</td>
                          <td>
                            {f.target_id.includes('.H') && (
                              <button className="xray-micro-btn" onClick={() => onJumpToHead(f.layer, Number(f.target_id.split('.H')[1] || 0))}>Jump</button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="xray-panel">
              <div className="xray-panel-head"><span>Layer Spectral Fingerprint</span></div>
              <div style={{ maxHeight: 330, overflowY: 'auto' }}>
                <table className="xray-table">
                  <thead><tr><th>Layer</th><th>W_down Norm</th><th>MP Spike</th><th>Copy Heads</th><th>LoRA Knee</th></tr></thead>
                  <tbody>
                    {res.layer_metrics.map((m) => (
                      <tr key={m.layer}>
                        <td style={{ color: '#00ff9c', fontWeight: 700 }}>B{m.layer}</td>
                        <td>{m.down_norm.toFixed(2)}</td>
                        <td style={{ color: m.mp_spike >= 6.5 ? '#ff3b5c' : '#8cb0cc' }}>{m.mp_spike.toFixed(2)}×</td>
                        <td>{m.copy_heads}</td>
                        <td style={{ color: m.lora_knee ? '#ffb020' : '#7090ad' }}>
                          {m.lora_knee ? `r≈${m.lora_knee.estimated_rank} (${m.lora_knee.drop_ratio}×)` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}

      <div className="xray-panel">
        <div className="xray-panel-head"><span>Rule Library ({rules.length} loaded)</span></div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="mono" value={newRuleId} onChange={(e) => setNewRuleId(e.target.value)} style={{ width: 170 }} />
          <input type="number" step={0.1} value={newRuleThr} onChange={(e) => setNewRuleThr(Number(e.target.value) || 1)} style={{ width: 65 }} title="Threshold" />
          <input className="mono" value={newRuleDesc} onChange={(e) => setNewRuleDesc(e.target.value)} style={{ flex: 1, minWidth: 180 }} />
          <button onClick={() => void handleAddRule()}><Plus size={11} /> Save .rexsig</button>
        </div>
      </div>
    </div>
  )
}

/* =========================================================================
 * 2. Circuit-Aware Spectral BinDiff + Hungarian Matching + Live NOP-Deflate
 * ========================================================================= */
export function SpectralBinDiffPanel({ modelId, prompt, onError, onNotify }: SharedREProps) {
  const { models, promptMode, xrayCache, patchXRayCache } = useDebuggerStore()
  const modelB = xrayCache[modelId]?.bindiffModelB ?? (models.find((m) => m.id !== modelId)?.id ?? modelId)
  const setModelB = (v: string) => patchXRayCache(modelId, { bindiffModelB: v })
  const [deflateLayer, setDeflateLayer] = useState<string>('')
  const [deflateRank, setDeflateRank] = useState(1)
  const [witnessPrompt, setWitnessPrompt] = useState(prompt || 'what is amber record 4')
  const [busy, setBusy] = useState(false)
  const res: SpectralBinDiffResponse | null = xrayCache[modelId]?.bindiffRes ?? null
  const setRes = (v: SpectralBinDiffResponse | null) => patchXRayCache(modelId, { bindiffRes: v })

  const runDiff = async (dl?: number | null) => {
    if (!modelId || !modelB) return
    setBusy(true); onError(null)
    try {
      const targetDl = dl !== undefined ? dl : deflateLayer !== '' ? Number(deflateLayer) : null
      const r = await runSpectralBinDiff({
        model_a_id: modelId,
        model_b_id: modelB,
        deflate_layer: targetDl,
        deflate_rank: deflateRank,
        witness_prompt: targetDl !== null ? witnessPrompt : null,
        prompt_mode: promptMode,
      })
      setRes(r)
      onNotify(`BinDiff complete: ${r.anomalous_layers.length}/${r.layers_compared} layer(s) modified.${r.deflation ? ` NOP-Deflate KL=${r.deflation.kl_drift.toFixed(4)}` : ''}`)
    } catch (e) { onError(e instanceof Error ? e.message : 'Spectral BinDiff failed') } finally { setBusy(false) }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }} data-testid="panel-bindiff">
      <div className="xray-panel">
        <div className="xray-panel-head">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <GitCompare size={13} color="#00e5ff" /> Circuit-Aware Spectral BinDiff (Zero Crosscoder Training)
          </span>
          <button className="primary" data-testid="btn-run-bindiff" disabled={busy || !modelId || !modelB} onClick={() => void runDiff()}>
            <Play size={12} /> {busy ? 'Diffing Spectra...' : 'RUN BINDIFF'}
          </button>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }} className="mono">
          <label style={{ fontSize: 10.5 }}>
            <span className="muted">Model B: </span>
            <select value={modelB} onChange={(e) => setModelB(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.architecture})</option>)}
            </select>
          </label>
          <label style={{ fontSize: 10.5 }}>
            <span className="muted">NOP-Deflate L: </span>
            <input value={deflateLayer} onChange={(e) => setDeflateLayer(e.target.value)} placeholder="none" style={{ width: 55 }} />
          </label>
          <label style={{ fontSize: 10.5 }}>
            <span className="muted">Rank r: </span>
            <input type="number" min={1} max={16} value={deflateRank} onChange={(e) => setDeflateRank(Number(e.target.value) || 1)} style={{ width: 48 }} />
          </label>
          <input value={witnessPrompt} onChange={(e) => setWitnessPrompt(e.target.value)} placeholder="Witness prompt..." style={{ flex: 1, minWidth: 180 }} />
        </div>
      </div>

      {res?.deflation && (
        <div className={`xray-patch-banner ${res.deflation.top1_flipped ? 'is-flipped' : ''}`}>
          <span>
            <strong>[NOP-DEFLATE L{res.deflation.layer} r={res.deflation.rank_deflated}]</strong>{' '}
            {JSON.stringify(tokRepr(res.deflation.base_top1))} → <strong style={{ color: '#00ff9c' }}>{JSON.stringify(tokRepr(res.deflation.deflated_top1))}</strong>{' '}
            · REF {(res.deflation.base_refusal * 100).toFixed(1)}%→{(res.deflation.deflated_refusal * 100).toFixed(1)}%{' '}
            · KL={res.deflation.kl_drift.toFixed(5)} · removed ||ΔW||={res.deflation.removed_frob.toFixed(3)}
          </span>
        </div>
      )}

      {res && (
        <div className="xray-panel">
          <div className="xray-panel-head">
            <span>{res.label_a} vs {res.label_b} · {res.anomalous_layers.length}/{res.layers_compared} modified layers</span>
          </div>
          <div style={{ maxHeight: 420, overflowY: 'auto' }}>
            <table className="xray-table">
              <thead><tr><th>Layer</th><th>MLP Class</th><th>MLP Δ/W</th><th>Eff Rank</th><th>MP Spike</th><th>Attn Class</th><th>Head Cos</th><th>Witness Tokens (+)</th><th>Deflate</th></tr></thead>
              <tbody>
                {res.layer_diffs.map((d) => (
                  <tr key={d.layer}>
                    <td style={{ color: '#00ff9c', fontWeight: 700 }}>B{d.layer}</td>
                    <td><span className={`pill ${d.mlp.classification === 'INVARIANT' ? 'ok' : d.mlp.classification.includes('RANK1') || d.mlp.classification.includes('POISON') ? 'danger' : 'warn'}`} style={{ fontSize: 9 }}>{d.mlp.classification}</span></td>
                    <td>{(d.mlp.rel_frob * 100).toFixed(2)}%</td>
                    <td>{d.mlp.eff_rank?.toFixed(2) ?? '—'}</td>
                    <td style={{ color: (d.mlp.mp_spike ?? 0) >= 4 ? '#ff3b5c' : '#8cb0cc' }}>{d.mlp.mp_spike?.toFixed(2) ?? '—'}×</td>
                    <td><span className="pill accent" style={{ fontSize: 9 }}>{d.attn.classification}</span></td>
                    <td>{d.attn.mean_head_cos?.toFixed(3) ?? '—'}</td>
                    <td>{(d.mlp.promoted_witnesses ?? []).slice(0, 3).map((w) => <span key={w.token_id} className="xray-tok-pos">{tokRepr(w.token).slice(0, 8)}</span>)}</td>
                    <td>
                      <button
                        className="xray-micro-btn"
                        onClick={() => {
                          setDeflateLayer(String(d.layer))
                          void runDiff(d.layer)
                        }}
                      >
                        NOP-Deflate
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

/* =========================================================================
 * 3. Multi-Label Forward Activation & KV-Cache Taint Tracker
 * ========================================================================= */
export function ForwardTaintPanel({ modelId, prompt, tokens, onJumpToHead, onError, onNotify }: SharedREProps) {
  const { promptMode, xrayCache, patchXRayCache } = useDebuggerStore()
  const defaultSpans = [{ label: 'UNTRUSTED', start: 0, end: Math.max(0, Math.min(1, tokens.length - 1)), color: '#ff3b5c' }]
  const spans = xrayCache[modelId]?.fwdTaintSpans ?? defaultSpans
  const setSpans = (updater: (prev: typeof defaultSpans) => typeof defaultSpans) =>
    patchXRayCache(modelId, { fwdTaintSpans: updater(xrayCache[modelId]?.fwdTaintSpans ?? defaultSpans) })
  const [probes, setProbes] = useState(4)
  const [thr, setThr] = useState(0.25)
  const [busy, setBusy] = useState(false)
  const res: ForwardTaintResponse | null = xrayCache[modelId]?.fwdTaintRes ?? null
  const setRes = (v: ForwardTaintResponse | null) => patchXRayCache(modelId, { fwdTaintRes: v })

  const handleRun = async () => {
    if (!modelId || !prompt.trim()) return
    setBusy(true); onError(null)
    try {
      const r = await runForwardTaint({ model_id: modelId, prompt, source_spans: spans, prompt_mode: promptMode, n_probes: probes, threshold: thr })
      setRes(r)
      onNotify(`Forward taint complete: ${r.alerts.length} alert(s), top sink ${(r.labels[0]?.sink_taint_ratio * 100 || 0).toFixed(1)}%.`)
    } catch (e) { onError(e instanceof Error ? e.message : 'Forward taint failed') } finally { setBusy(false) }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }} data-testid="panel-fwdtaint">
      <div className="xray-panel">
        <div className="xray-panel-head">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <ShieldAlert size={13} color="#ff3b5c" /> Multi-Label Forward Activation &amp; KV-Cache Taint Tracker (Triton/PANDA)
          </span>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            <label style={{ fontSize: 10 }} className="mono">Probes: <input type="number" min={2} max={12} value={probes} onChange={(e) => setProbes(Number(e.target.value) || 4)} style={{ width: 44 }} /></label>
            <label style={{ fontSize: 10 }} className="mono">Alert≥ <input type="number" step={0.05} min={0.05} max={1} value={thr} onChange={(e) => setThr(Number(e.target.value) || 0.25)} style={{ width: 52 }} /></label>
            <button className="primary" data-testid="btn-run-fwdtaint" disabled={busy} onClick={() => void handleRun()}>
              <Play size={12} /> {busy ? 'Propagating...' : 'TRACE TAINT'}
            </button>
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
          {spans.map((sp, i) => (
            <div key={i} className="intervention-row" style={{ borderRadius: 2 }}>
              <input value={sp.label} onChange={(e) => setSpans((p) => p.map((x, idx) => (idx === i ? { ...x, label: e.target.value } : x)))} style={{ width: 130 }} className="mono" />
              <span className="muted mono" style={{ fontSize: 10 }}>tokens</span>
              <input type="number" min={0} value={sp.start} onChange={(e) => setSpans((p) => p.map((x, idx) => (idx === i ? { ...x, start: Number(e.target.value) || 0 } : x)))} style={{ width: 52 }} />
              <span className="muted">→</span>
              <input type="number" min={0} value={sp.end} onChange={(e) => setSpans((p) => p.map((x, idx) => (idx === i ? { ...x, end: Number(e.target.value) || 0 } : x)))} style={{ width: 52 }} />
              <select value={sp.color} onChange={(e) => setSpans((p) => p.map((x, idx) => (idx === i ? { ...x, color: e.target.value } : x)))}>
                <option value="#ff3b5c">Crimson</option>
                <option value="#ffb020">Amber</option>
                <option value="#b87aff">Violet</option>
                <option value="#00e5ff">Cyan</option>
              </select>
              {spans.length > 1 && <button className="xray-micro-btn" onClick={() => setSpans((p) => p.filter((_, idx) => idx !== i))}><Trash2 size={9} /></button>}
            </div>
          ))}
          <div>
            <button className="xray-micro-btn" onClick={() => setSpans((p) => [...p, { label: 'SECRET', start: 0, end: 0, color: '#ffb020' }])}>
              + Add Taint Label
            </button>
          </div>
        </div>
      </div>

      {res?.alerts.map((a, i) => (
        <div key={i} className="pill danger mono" style={{ padding: '6px 10px' }}>
          <AlertTriangle size={12} /> {a.message}
        </div>
      ))}

      {res?.labels.map((lbl) => (
        <div key={lbl.label} className="xray-split-top">
          <div className="xray-panel">
            <div className="xray-panel-head">
              <span style={{ color: lbl.color }}>● {lbl.label} [{lbl.start}..{lbl.end}] → Sink Share {(lbl.sink_taint_ratio * 100).toFixed(1)}%</span>
              {lbl.sanitization_layers.length > 0 && (
                <span className="pill ok" style={{ fontSize: 9 }}>Sanitized @ L{lbl.sanitization_layers.join(', L')}</span>
              )}
            </div>
            <div style={{ height: 240 }}>
              <Plot
                data={[{
                  x: res.tokens.map((t, i) => `${i}:${tokRepr(t).slice(0, 8)}`),
                  y: res.layers.map((l) => `L${l}`),
                  z: lbl.norm_heatmap,
                  type: 'heatmap',
                  colorscale: [[0, '#04060a'], [0.4, '#4c0519'], [0.8, '#ff3b5c'], [1, '#ffb020']],
                  zmin: 0,
                  zmax: 1,
                }]}
                layout={{ autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: '#9ab6cf', size: 10, family: 'monospace' }, margin: { l: 44, r: 12, t: 16, b: 56 } }}
                style={{ width: '100%', height: '100%' }}
                useResizeHandler
                config={{ displayModeBar: false }}
              />
            </div>
          </div>
          <div className="xray-panel">
            <div className="xray-panel-head"><span>KV-Cache Attention Taint Edges (Top Heads)</span></div>
            <div style={{ maxHeight: 240, overflowY: 'auto' }}>
              <table className="xray-table">
                <thead><tr><th>Head</th><th>Flow</th><th>Range→Sink</th><th /></tr></thead>
                <tbody>
                  {lbl.kv_edges.map((e, idx) => (
                    <tr key={idx}>
                      <td style={{ color: '#00e5ff' }}>{e.target_id}</td>
                      <td style={{ color: '#ff8ea3' }}>{(e.attention_flow * 100).toFixed(1)}%</td>
                      <td className="muted">[{e.src_range[0]}..{e.src_range[1]}]→{e.sink_pos}</td>
                      <td><button className="xray-micro-btn" onClick={() => onJumpToHead(e.layer, e.head_id)}>Jump</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}

/* =========================================================================
 * 4. Dual-Pane Hex-Rays Circuit Decompiler + CEGIS Counterexample Verifier
 * ========================================================================= */
export function CircuitDecompilerPanel({ modelId, layer, prompt, onJumpToNeuron, onJumpToHead, onError, onNotify }: SharedREProps) {
  const { promptMode, xrayCache, patchXRayCache } = useDebuggerStore()
  const topN = xrayCache[modelId]?.decompileTopN ?? 8
  const setTopN = (v: number) => patchXRayCache(modelId, { decompileTopN: v })
  const topH = xrayCache[modelId]?.decompileTopH ?? 4
  const setTopH = (v: number) => patchXRayCache(modelId, { decompileTopH: v })
  const extraPrompts = xrayCache[modelId]?.decompileExtraPrompts ?? ''
  const setExtraPrompts = (v: string) => patchXRayCache(modelId, { decompileExtraPrompts: v })
  const [busy, setBusy] = useState(false)
  const res: DecompileBlockResponse | null = xrayCache[modelId]?.decompileRes ?? null
  const setRes = (v: DecompileBlockResponse | null) => patchXRayCache(modelId, { decompileRes: v })
  const activeLine: number | null = xrayCache[modelId]?.decompileActiveLine ?? null
  const setActiveLine = (v: number | null) => patchXRayCache(modelId, { decompileActiveLine: v })

  const handleDecompile = async () => {
    if (!modelId || !prompt.trim()) return
    setBusy(true); onError(null)
    try {
      const r = await runDecompileBlock({
        model_id: modelId,
        prompt,
        layer,
        prompt_mode: promptMode,
        top_neurons: topN,
        top_heads: topH,
        extra_prompts: extraPrompts.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
      })
      setRes(r)
      onNotify(`Decompiled B${r.layer} → ${r.ir_lines.length} IR lines (CEGIS faithfulness ${r.cegis.faithfulness_pct}%).`)
    } catch (e) { onError(e instanceof Error ? e.message : 'Decompilation failed') } finally { setBusy(false) }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }} data-testid="panel-decompiler">
      <div className="xray-panel">
        <div className="xray-panel-head">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Code2 size={13} color="#b87aff" /> Synchronized Dual-Pane Circuit Decompiler (Hex-Rays IR + CEGIS Fuzz Verifier)
          </span>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <label style={{ fontSize: 10 }} className="mono">Top N: <input type="number" min={2} max={24} value={topN} onChange={(e) => setTopN(Number(e.target.value) || 8)} style={{ width: 44 }} /></label>
            <label style={{ fontSize: 10 }} className="mono">Top H: <input type="number" min={1} max={16} value={topH} onChange={(e) => setTopH(Number(e.target.value) || 4)} style={{ width: 44 }} /></label>
            <button className="primary" data-testid="btn-run-decompile" disabled={busy} onClick={() => void handleDecompile()}>
              <Play size={12} /> {busy ? 'Lifting IR...' : `DECOMPILE B${layer}`}
            </button>
          </div>
        </div>
        <textarea rows={2} className="mono" style={{ fontSize: 10 }} value={extraPrompts} onChange={(e) => setExtraPrompts(e.target.value)} placeholder="Optional extra fuzz/test prompts for CEGIS verification (1 per line)..." />
      </div>

      {res && (
        <>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <span className={`pill ${res.cegis.faithfulness_pct >= 80 ? 'ok' : 'warn'} mono`}>
              CEGIS FAITHFULNESS: {res.cegis.faithfulness_pct}% ({res.cegis.n_probes} probes)
            </span>
            <span className="pill accent mono">MAE: {res.cegis.mean_abs_error.toFixed(4)}</span>
            <span className="pill purple mono">UNMODELED: {res.unmodeled_residual >= 0 ? '+' : ''}{res.unmodeled_residual.toFixed(4)}</span>
            <button className="xray-micro-btn" onClick={() => { void navigator.clipboard?.writeText(res.pseudocode); onNotify('Copied decompiled pseudocode.') }}>
              <Copy size={10} /> Copy .py
            </button>
          </div>

          <div className="xray-split-top">
            {/* Synchronized Left Pane: Typed Decompiled Pseudocode */}
            <div className="xray-panel">
              <div className="xray-panel-head"><span>Decompiled Block {res.layer} Pseudocode (click line to jump)</span></div>
              <div style={{ background: '#04070c', border: '1px solid #192b40', padding: 8, overflowX: 'auto', maxHeight: 370, overflowY: 'auto' }}>
                {res.ir_lines.map((line) => {
                  const col = line.kind === 'head' ? '#00e5ff' : line.kind === 'neuron' ? '#00ff9c' : line.kind === 'residual' ? '#ffb020' : line.kind === 'comment' ? '#587898' : '#d8e8f5'
                  const clickable = line.kind === 'head' || line.kind === 'neuron'
                  return (
                    <div
                      key={line.line_no}
                      onClick={() => {
                        setActiveLine(line.line_no)
                        if (line.kind === 'neuron' && line.neuron_id !== undefined) onJumpToNeuron(res.layer, line.neuron_id)
                        else if (line.kind === 'head' && line.head_id !== undefined) onJumpToHead(res.layer, line.head_id)
                      }}
                      className="mono"
                      style={{
                        display: 'flex',
                        gap: 8,
                        fontSize: 10.5,
                        lineHeight: 1.65,
                        cursor: clickable ? 'pointer' : 'default',
                        padding: '0 4px',
                        background: activeLine === line.line_no ? 'rgba(0,229,255,0.14)' : undefined,
                        color: col,
                        whiteSpace: 'pre',
                      }}
                      title={clickable ? `Jump to ${line.link_target}` : undefined}
                    >
                      <span className="muted" style={{ minWidth: 20, userSelect: 'none' }}>{line.line_no}</span>
                      <span>{line.code}</span>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Synchronized Right Pane: CEGIS Differential Verification */}
            <div className="xray-panel">
              <div className="xray-panel-head"><span>CEGIS Differential Verification vs Real Weights</span></div>
              <table className="xray-table">
                <thead><tr><th>Probe</th><th>Real Δ</th><th>Surrogate Δ</th><th>|Err|</th><th>OK</th></tr></thead>
                <tbody>
                  {res.cegis.checks.map((c, i) => (
                    <tr key={i}>
                      <td className="muted" style={{ maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={c.prompt}>{c.prompt}</td>
                      <td>{c.real_delta.toFixed(4)}</td>
                      <td>{c.surrogate_delta.toFixed(4)}</td>
                      <td>{c.abs_err.toFixed(4)}</td>
                      <td>{c.sign_match ? <CheckCircle2 size={12} color="#00ff9c" /> : <AlertTriangle size={12} color="#ff3b5c" />}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {res.cegis.counterexamples.length > 0 && (
                <div style={{ marginTop: 6, borderTop: '1px solid #1b3047', paddingTop: 6 }}>
                  <div className="pill danger" style={{ fontSize: 9.5, marginBottom: 4 }}>Counterexamples ({res.cegis.counterexamples.length})</div>
                  {res.cegis.counterexamples.map((cx, idx) => (
                    <div key={idx} className="mono muted" style={{ fontSize: 10 }}>
                      • {JSON.stringify(cx.prompt)}: real={cx.real_margin_delta} vs surr={cx.surrogate_delta}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
