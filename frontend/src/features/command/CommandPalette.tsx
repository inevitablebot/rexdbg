import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  BarChart3,
  Cpu,
  FileText,
  FlaskConical,
  GitBranch,
  GitCompare,
  GitFork,
  Play,
  Puzzle,
  Search,
  ShieldAlert,
} from 'lucide-react'
import { downloadPdfReport } from '../../api/client'
import { useDebuggerStore } from '../../state/session'

interface PaletteItem {
  id: string
  group: string
  label: string
  hint?: string
  icon: React.ReactNode
  run: () => void
}

export function CommandPalette() {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    setActiveTab,
    openInXRay,
    setStudioSubTab,
    setDebuggerView,
    setBranchDrawerOpen,
    models,
    selectedModelId,
    selectModel,
    startRun,
    reportSections,
  } = useDebuggerStore()

  const [query, setQuery] = useState('')
  const [cursor, setCursor] = useState(0)
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCommandPaletteOpen(!useDebuggerStore.getState().commandPaletteOpen)
      } else if (e.key === 'Escape' && useDebuggerStore.getState().commandPaletteOpen) {
        e.preventDefault()
        setCommandPaletteOpen(false)
      }
    }
    window.addEventListener('keydown', onGlobalKey)
    return () => window.removeEventListener('keydown', onGlobalKey)
  }, [setCommandPaletteOpen])

  useEffect(() => {
    if (commandPaletteOpen) {
      setQuery('')
      setCursor(0)
      window.setTimeout(() => inputRef.current?.focus(), 10)
    }
  }, [commandPaletteOpen])

  const items = useMemo<PaletteItem[]>(() => {
    const close = () => setCommandPaletteOpen(false)
    const activeModel = models.find((m) => m.id === selectedModelId)
    const base: PaletteItem[] = [
      { id: 'act-run', group: 'Actions', label: 'Run Current Prompt', hint: 'F5', icon: <Play size={14} />, run: () => { close(); void startRun() } },
      { id: 'act-branch', group: 'Actions', label: 'Open Branch & Intervention Editor', icon: <GitBranch size={14} />, run: () => { close(); setBranchDrawerOpen(true) } },
      { id: 'act-pdf', group: 'Actions', label: 'Export Unified Research PDF Report', icon: <FileText size={14} />, run: () => { close(); void downloadPdfReport({ title: `RexDBG Report — ${activeModel?.name ?? 'Workspace'}`, model_name: activeModel?.name ?? '', sections: reportSections }) } },
      { id: 'nav-dbg', group: 'Navigate', label: 'Debugger Workspace', icon: <Cpu size={14} />, run: () => { close(); setActiveTab('debugger') } },
      { id: 'xr-cpu', group: 'X-Ray (x64dbg)', label: 'Block X-Ray: Every-Neuron Decompiler & Registers', icon: <Cpu size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'cpu' }) } },
      { id: 'xr-heads', group: 'X-Ray (x64dbg)', label: 'Attention Head OV Circuit X-Ray', icon: <Activity size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'heads' }) } },
      { id: 'xr-hex', group: 'X-Ray (x64dbg)', label: 'IEEE-754 Hex & Float32 Tensor Dump', icon: <FileText size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'hex' }) } },
      { id: 'xr-taint', group: 'X-Ray (x64dbg)', label: 'Backward Dataflow Taint Slicer', icon: <ShieldAlert size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'taint' }) } },
      { id: 'xr-mem', group: 'X-Ray (x64dbg)', label: 'Virtual Model Memory Map (Weights & Addresses)', icon: <BarChart3 size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'memmap' }) } },
      { id: 'xr-sym', group: 'X-Ray (x64dbg)', label: 'RE Symbols Table & Active Patch Bay', icon: <GitBranch size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'symbols' }) } },
      { id: 'xr-sig', group: 'X-Ray (Novel RE)', label: 'Neural FLIRT / YARA (.rexsig) Offline Scanner', icon: <ShieldAlert size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'rexsig' }) } },
      { id: 'xr-bdf', group: 'X-Ray (Novel RE)', label: 'Circuit-Aware Spectral BinDiff & NOP-Deflate', icon: <GitCompare size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'bindiff' }) } },
      { id: 'xr-ftn', group: 'X-Ray (Novel RE)', label: 'Multi-Label Forward Activation & KV Taint Tracker', icon: <Activity size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'fwdtaint' }) } },
      { id: 'xr-dec', group: 'X-Ray (Novel RE)', label: 'Dual-Pane Hex-Rays Circuit Decompiler (CEGIS)', icon: <FlaskConical size={14} />, run: () => { close(); openInXRay({ layer: 0, subTab: 'decompiler' }) } },
      { id: 'nav-graph', group: 'Navigate', label: 'Execution Graph View', icon: <Activity size={14} />, run: () => { close(); setActiveTab('debugger'); setDebuggerView('graph') } },
      { id: 'nav-pred', group: 'Navigate', label: 'Prediction Trajectory (Logit / Tuned Lens)', icon: <Activity size={14} />, run: () => { close(); setActiveTab('debugger'); setDebuggerView('prediction') } },
      { id: 'nav-dis', group: 'Navigate', label: 'Disassembly View', icon: <Cpu size={14} />, run: () => { close(); setActiveTab('debugger'); setDebuggerView('disassembly') } },
      { id: 'nav-cmp', group: 'Navigate', label: 'Compare Models, Runs & Parity Audit', icon: <GitCompare size={14} />, run: () => { close(); setActiveTab('compare') } },
      { id: 'nav-eval', group: 'Navigate', label: 'Evaluate & Automated Pareto Sweep', icon: <BarChart3 size={14} />, run: () => { close(); setActiveTab('evaluate') } },
      { id: 'st-inv', group: 'Research Studio', label: 'Auto-Investigator & DLA Waterfall', icon: <Activity size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('investigator') } },
      { id: 'st-cfk', group: 'Research Studio', label: 'Time-Travel Counterfactual Fork Replay', icon: <GitFork size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('counterfactual') } },
      { id: 'st-geo', group: 'Research Studio', label: 'Multi-Concept Geometry Lab (3-D PCA Atlas)', icon: <FlaskConical size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('geometry') } },
      { id: 'st-fuzz', group: 'Research Studio', label: 'Neural Fuzzer & Token Saliency (min_ε_flip)', icon: <ShieldAlert size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('fuzzer') } },
      { id: 'st-atp', group: 'Research Studio', label: 'AtP / EAP-IG / Differentiable Edge-Mask', icon: <Activity size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('attribution') } },
      { id: 'st-ctrl', group: 'Research Studio', label: 'Optimal Ablation, Null Controls & Benchmark Suites', icon: <ShieldAlert size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('controls') } },
      { id: 'st-comp', group: 'Research Studio', label: 'Compression & Quantization-Aware Refusal Audit', icon: <BarChart3 size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('compression') } },
      { id: 'st-align', group: 'Research Studio', label: 'Cross-Checkpoint CKA & Procrustes Alignment', icon: <GitCompare size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('alignment') } },
      { id: 'st-mt', group: 'Research Studio', label: 'Multi-Turn KV-Cache Refusal Re-Emergence Tracer', icon: <Activity size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('multiturn') } },
      { id: 'st-patch', group: 'Research Studio', label: 'Head Path Patching & Minimal-Circuit Pruning', icon: <FlaskConical size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('patching') } },
      { id: 'st-bench', group: 'Research Studio', label: 'DeepRefusal / Extended-Refusal Benchmark', icon: <ShieldAlert size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('benchmark') } },
      { id: 'st-plug', group: 'Research Studio', label: 'Plugins: Tuned Lens, SAE Explorer, DAS', icon: <Puzzle size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('plugins') } },
      { id: 'st-delta', group: 'Research Studio', label: 'Lightweight HF Delta / LoRA-Rank-k Branches', icon: <GitFork size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('delta') } },
      { id: 'st-led', group: 'Research Studio', label: 'Immutable Research Experiment Ledger', icon: <FileText size={14} />, run: () => { close(); setActiveTab('studio'); setStudioSubTab('ledger') } },
    ]
    for (const m of models) {
      base.push({
        id: `mod-${m.id}`,
        group: 'Switch Model',
        label: m.name,
        hint: `${m.architecture} · ${m.config.layers}L`,
        icon: <Cpu size={14} />,
        run: () => { close(); void selectModel(m.id) },
      })
    }
    return base
  }, [models, openInXRay, reportSections, selectModel, selectedModelId, setActiveTab, setBranchDrawerOpen, setCommandPaletteOpen, setDebuggerView, setStudioSubTab, startRun])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return items
    return items.filter((it) => `${it.group} ${it.label} ${it.hint ?? ''}`.toLowerCase().includes(q))
  }, [items, query])

  if (!commandPaletteOpen) return null

  return (
    <div className="palette-backdrop" onClick={() => setCommandPaletteOpen(false)} data-testid="command-palette">
      <div className="palette-modal" onClick={(e) => e.stopPropagation()}>
        <div className="palette-input-row">
          <Search size={15} color="#38bdf8" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => { setQuery(e.target.value); setCursor(0) }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown') {
                e.preventDefault()
                setCursor((c) => Math.min(filtered.length - 1, c + 1))
              } else if (e.key === 'ArrowUp') {
                e.preventDefault()
                setCursor((c) => Math.max(0, c - 1))
              } else if (e.key === 'Enter' && filtered[cursor]) {
                e.preventDefault()
                filtered[cursor].run()
              }
            }}
            placeholder="Jump to tool, model, view, or action..."
            className="palette-input"
          />
          <span className="kbd">Esc</span>
        </div>
        <div className="palette-list">
          {filtered.length === 0 ? (
            <div className="muted" style={{ padding: 14, textAlign: 'center', fontSize: 12 }}>No matching commands.</div>
          ) : (
            filtered.map((it, idx) => (
              <button
                key={it.id}
                className={`palette-item ${idx === cursor ? 'active' : ''}`}
                onMouseEnter={() => setCursor(idx)}
                onClick={it.run}
              >
                <span style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
                  <span style={{ color: idx === cursor ? '#38bdf8' : 'var(--text-muted)', display: 'flex' }}>{it.icon}</span>
                  <span>{it.label}</span>
                </span>
                <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  {it.hint && <span className="mono muted" style={{ fontSize: 10 }}>{it.hint}</span>}
                  <span className="pill" style={{ fontSize: 9, padding: '1px 6px' }}>{it.group}</span>
                </span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  )
}
