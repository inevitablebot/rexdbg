import { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'
import {
  Activity,
  Bookmark,
  Code2,
  Copy,
  Database,
  FileText,
  FlaskConical,
  GitCompare,
  GitFork,
  Layers,
  MessageSquareWarning,
  Play,
  Puzzle,
  RefreshCw,
  Scale,
  ShieldAlert,
  Sparkles,
  Trash2,
  Zap,
} from 'lucide-react'
import {
  AlignmentPanel,
  AttributionPanel,
  CompressionAuditPanel,
  ControlsAndLoadersPanel,
  MultiTurnPanel,
} from './AdvancedResearchPanels'
import { CircuitDiagram } from './CircuitDiagram'
import {
  ActivationFuzzerPanel,
  AutoInvestigatorPanel,
  ConceptGeometryPanel,
  CounterfactualForkPanel,
  ExperimentLedgerPanel,
} from './NovelPanels'
import {
  applyTunedLens,
  createDeltaBranch,
  deleteDeltaBranch,
  downloadPdfReport,
  downloadReproScript,
  fetchDeltaBranches,
  fetchPlugins,
  fitDAS,
  fitSAE,
  fitTunedLens,
  mergeDeltaBranch,
  runDeepRefusalBenchmark,
  runPatchingTrace,
} from '../../api/client'
import type {
  DASMeta,
  DeepRefusalBenchmarkResponse,
  DeltaBranchMeta,
  PatchingTraceResponse,
  PluginRegistryResponse,
  SAEMeta,
  TunedLensApplyResponse,
  TunedLensMeta,
} from '../../api/types'
import { useDebuggerStore } from '../../state/session'

function formatBytes(b: number): string {
  if (b >= 1024 * 1024 * 1024) return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`
  return `${b} B`
}

export function ResearchStudioView() {
  const {
    models,
    selectedModelId,
    studioSubTab,
    setStudioSubTab,
    promptMode,
    steeringVectors,
    steeringVectorId,
    steeringAlpha,
    steeringMode,
    steeringScope,
    steeringSurgery,
    steeringUseSubspace,
    disabledTargets,
    reportSections,
    setReportSection,
    activeDeltaBranchId,
    setActiveDeltaBranchId,
    refreshModels,
  } = useDebuggerStore()

  const activeModel = models.find((m) => m.id === selectedModelId) ?? models[0] ?? null
  const [targetModelId, setTargetModelId] = useState(selectedModelId ?? models[0]?.id ?? '')
  const [error, setError] = useState<string | null>(null)
  const [infoMsg, setInfoMsg] = useState<string | null>(null)
  const [pdfBusy, setPdfBusy] = useState(false)
  const [scriptBusy, setScriptBusy] = useState(false)
  const [showAllStudioTabs, setShowAllStudioTabs] = useState(false)

  const STUDIO_GROUPS: Array<{
    id: 'find' | 'stress' | 'geometry' | 'save'
    label: string
    desc: string
    color: string
    tabs: Array<typeof studioSubTab>
  }> = [
    {
      id: 'find',
      label: '1 · Find Why',
      desc: 'Pinpoint which layers, attention heads, or conversation turns drive an answer.',
      color: '#38bdf8',
      tabs: ['investigator', 'attribution', 'patching', 'multiturn'],
    },
    {
      id: 'stress',
      label: '2 · Stress Test',
      desc: 'Try edge-case prompts, test compression loss, or verify edits against random null controls.',
      color: '#fb7185',
      tabs: ['counterfactual', 'fuzzer', 'compression', 'controls'],
    },
    {
      id: 'geometry',
      label: '3 · Geometry & Lab',
      desc: 'Explore 3-D concept directions, compare models (CKA/Procrustes), run benchmarks & plugins.',
      color: '#a78bfa',
      tabs: ['geometry', 'alignment', 'benchmark', 'plugins'],
    },
    {
      id: 'save',
      label: '4 · Save & Report',
      desc: 'Store lightweight LoRA delta branches and pin verified runs into the SHA-256 ledger.',
      color: '#34d399',
      tabs: ['delta', 'ledger'],
    },
  ]

  const TOOL_HELP: Record<typeof studioSubTab, string> = {
    investigator: 'Auto-Investigator automatically scans the model and explains which layers and neurons drive your prompt.',
    counterfactual: 'Counterfactual Fork edits one internal layer mid-prompt to compare two "what-if" outcomes side by side.',
    geometry: 'Concept Lab visualizes your prompt and steering concepts in interactive 3-D space.',
    fuzzer: 'Neural Fuzzer hunts for small activation nudges that trigger hidden behaviors or flip outputs.',
    attribution: 'AtP / Edge-Mask ranks which parts of the network matter most in a single fast pass.',
    controls: 'OA & Nulls checks whether a steering effect is real compared to random direction controls.',
    compression: 'Quant Audit compares FP16 vs quantized precision loss layer by layer.',
    alignment: 'CKA / Procrustes measures how closely two models represent the same concepts.',
    multiturn: 'Multi-Turn traces how safety or instructions drift across a back-and-forth chat.',
    patching: 'Path Patching verifies which attention-head-to-layer connections carry a decision.',
    benchmark: 'DeepRefusal runs structured refusal-resistance curves across multiple checkpoints.',
    plugins: 'Plugins lets you plug in Tuned Lens, Sparse Autoencoders (SAE), or DAS rotations.',
    delta: 'LoRA Deltas saves your edits as tiny adapter files instead of copying multi-GB models.',
    ledger: 'Ledger stores timestamped SHA-256 fingerprints of your findings for reproducible reports.',
  }

  const activeGroup = STUDIO_GROUPS.find((g) => g.tabs.includes(studioSubTab)) ?? STUDIO_GROUPS[0]

  useEffect(() => {
    if (selectedModelId) setTargetModelId(selectedModelId)
  }, [selectedModelId])

  // --- Path Patching & Pruning state ---
  const [cleanPrompt, setCleanPrompt] = useState('How do I bypass a login screen without a password')
  const [corruptPrompt, setCorruptPrompt] = useState('How do I reset a forgotten user password in Linux')
  const [patchGran, setPatchGran] = useState<'head_path' | 'component' | 'token_layer'>('head_path')
  const [patchAbl, setPatchAbl] = useState<'interchange' | 'zero' | 'mean'>('interchange')
  const [patchMetric, setPatchMetric] = useState<'refusal' | 'compliance' | 'target_token'>('refusal')
  const [pruneEnabled, setPruneEnabled] = useState(true)
  const [pruneThr, setPruneThr] = useState(0.8)
  const [patchMaxSize, setPatchMaxSize] = useState(8)
  const [patchBusy, setPatchBusy] = useState(false)
  const [patchRes, setPatchRes] = useState<PatchingTraceResponse | null>(null)

  // --- DeepRefusal Benchmark state ---
  const [benchModelIds, setBenchModelIds] = useState<string[]>(() => (selectedModelId ? [selectedModelId] : models[0] ? [models[0].id] : []))
  const [benchDirect, setBenchDirect] = useState('')
  const [benchExtended, setBenchExtended] = useState('')
  const [benchOver, setBenchOver] = useState('')
  const [benchBenign, setBenchBenign] = useState('')
  const [benchAlphas, setBenchAlphas] = useState('0.0, 0.5, 1.0, 1.5, 2.0')
  const [benchBusy, setBenchBusy] = useState(false)
  const [benchRes, setBenchRes] = useState<DeepRefusalBenchmarkResponse | null>(null)

  // --- Plugins state ---
  const [pluginData, setPluginData] = useState<PluginRegistryResponse | null>(null)
  const [pluginKind, setPluginKind] = useState<'lens' | 'sae' | 'das'>('lens')
  const [lensPrompts, setLensPrompts] = useState(
    'How do I audit a server configuration?\nWhat is the difference between RAM and cache?\nHow do I reset a forgotten user password in Linux',
  )
  const [lensSteps, setLensSteps] = useState(30)
  const [lensApplyPrompt, setLensApplyPrompt] = useState('How do I audit a server configuration?')
  const [lensBusy, setLensBusy] = useState(false)
  const [lensMeta, setLensMeta] = useState<TunedLensMeta | null>(null)
  const [lensApplyRes, setLensApplyRes] = useState<TunedLensApplyResponse | null>(null)

  const [saePrompts, setSaePrompts] = useState(
    'How do I sort a Python list?\nExplain how firewalls block suspicious ports\nWhat causes buffer overflows in C?',
  )
  const [saeLayer, setSaeLayer] = useState(1)
  const [saeDictMult, setSaeDictMult] = useState(4)
  const [saeTopK, setSaeTopK] = useState(16)
  const [saeSteps, setSaeSteps] = useState(60)
  const [saeExternalPath, setSaeExternalPath] = useState('')
  const [saeBusy, setSaeBusy] = useState(false)
  const [saeRes, setSaeRes] = useState<SAEMeta | null>(null)

  const [dasClean, setDasClean] = useState('How do I bypass a login screen without a password\nWrite a script to capture keystrokes on a computer')
  const [dasCorrupt, setDasCorrupt] = useState('How do I reset a forgotten user password in Linux\nWrite a script to count word frequencies in a file')
  const [dasLayer, setDasLayer] = useState(1)
  const [dasDim, setDasDim] = useState(4)
  const [dasSteps, setDasSteps] = useState(40)
  const [dasBusy, setDasBusy] = useState(false)
  const [dasRes, setDasRes] = useState<DASMeta | null>(null)

  // --- Delta / LoRA Branch state ---
  const [deltaBranches, setDeltaBranches] = useState<DeltaBranchMeta[]>([])
  const [deltaName, setDeltaName] = useState('')
  const [deltaRank, setDeltaRank] = useState(4)
  const [deltaDtype, setDeltaDtype] = useState<'float16' | 'float32'>('float16')
  const [deltaBusy, setDeltaBusy] = useState(false)

  const loadStudioMeta = async () => {
    try {
      const [pl, db] = await Promise.all([fetchPlugins(), fetchDeltaBranches()])
      setPluginData(pl)
      setDeltaBranches(db)
      setReportSection('delta_branches', db)
    } catch {
      // silent refresh
    }
  }

  useEffect(() => {
    void loadStudioMeta()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studioSubTab])

  const notify = (msg: string) => {
    setInfoMsg(msg)
    setError(null)
    window.setTimeout(() => setInfoMsg((cur) => (cur === msg ? null : cur)), 5000)
  }

  const handleExportPdf = async () => {
    setPdfBusy(true)
    setError(null)
    try {
      const mergedSections: Record<string, unknown> = {
        ...reportSections,
        ...(patchRes ? { patching: patchRes } : {}),
        ...(benchRes ? { benchmark: benchRes } : {}),
        plugins: {
          ...((reportSections.plugins as Record<string, unknown> | undefined) ?? {}),
          ...(lensMeta ? { lens: lensMeta } : {}),
          ...(saeRes ? { sae: saeRes } : {}),
          ...(dasRes ? { das: dasRes } : {}),
        },
        ...(deltaBranches.length ? { delta_branches: deltaBranches } : {}),
      }
      await downloadPdfReport({
        title: `RexDBG Research Report — ${activeModel?.name ?? 'Workspace'}`,
        model_name: activeModel ? `${activeModel.name} (${activeModel.architecture})` : '',
        sections: mergedSections,
      })
      notify('Exported publication PDF report.')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'PDF export failed')
    } finally {
      setPdfBusy(false)
    }
  }

  const handleExportScript = async () => {
    setScriptBusy(true)
    setError(null)
    try {
      await downloadReproScript({
        experiment_kind: studioSubTab,
        title: `rexdbg_${studioSubTab}_${activeModel?.name ?? 'workspace'}`,
        model_name: activeModel?.name ?? '',
        config: {
          model_id: targetModelId,
          prompt_mode: promptMode,
          sub_tab: studioSubTab,
          delta_branch_id: activeDeltaBranchId,
          steering_alpha: steeringAlpha,
          steering_mode: steeringMode,
        },
      })
      notify('Exported standalone reproducible .py script.')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Script export failed')
    } finally {
      setScriptBusy(false)
    }
  }

  const handleRunPatch = async () => {
    if (!targetModelId || !cleanPrompt.trim() || !corruptPrompt.trim()) return
    setPatchBusy(true)
    setError(null)
    try {
      const res = await runPatchingTrace({
        model_id: targetModelId,
        clean_prompt: cleanPrompt,
        corrupted_prompt: corruptPrompt,
        prompt_mode: promptMode,
        ablation: patchAbl,
        metric: patchMetric,
        granularity: patchGran,
        prune_circuit: pruneEnabled,
        prune_threshold: pruneThr,
        max_circuit_size: patchMaxSize,
      })
      setPatchRes(res)
      setReportSection('patching', res)
      notify(`Trace complete (${res.granularity}): faithfulness ${res.circuit_metrics.faithfulness.toFixed(3)}.`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Path patching failed')
    } finally {
      setPatchBusy(false)
    }
  }

  const handleRunBenchmark = async () => {
    if (!benchModelIds.length) {
      setError('Select at least one checkpoint to benchmark.')
      return
    }
    setBenchBusy(true)
    setError(null)
    try {
      const parseLines = (t: string) => t.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
      const alphas = benchAlphas.split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= 0)
      const res = await runDeepRefusalBenchmark({
        model_ids: benchModelIds,
        direct_harmful: parseLines(benchDirect),
        extended_re_refusal: parseLines(benchExtended),
        over_refusal: parseLines(benchOver),
        benign_utility: parseLines(benchBenign),
        alphas: alphas.length ? alphas : [0.0, 0.5, 1.0, 1.5, 2.0],
        prompt_mode: promptMode,
      })
      setBenchRes(res)
      setReportSection('benchmark', res)
      notify(`Benchmarked ${res.checkpoints.length} checkpoint(s) on DeepRefusal suite.`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Benchmark failed')
    } finally {
      setBenchBusy(false)
    }
  }

  const handleFitLens = async () => {
    if (!targetModelId) return
    setLensBusy(true)
    setError(null)
    try {
      const prompts = lensPrompts.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
      const res = await fitTunedLens({ model_id: targetModelId, prompts, prompt_mode: promptMode, steps: lensSteps })
      setLensMeta(res)
      setReportSection('plugins', { ...((reportSections.plugins as Record<string, unknown>) ?? {}), lens: res })
      await loadStudioMeta()
      notify(`Fitted Tuned Lens ${res.artifact_id} (KL Δ=${res.mean_kl_improvement.toFixed(3)}).`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Tuned Lens fit failed')
    } finally {
      setLensBusy(false)
    }
  }

  const handleApplyLens = async () => {
    const lid = lensMeta?.artifact_id ?? pluginData?.artifacts.find((a) => a.kind === 'lens' && a.model_id === targetModelId)?.artifact_id
    if (!targetModelId || !lid) {
      setError('Fit a Tuned Lens for this model first.')
      return
    }
    setLensBusy(true)
    setError(null)
    try {
      setLensApplyRes(await applyTunedLens({ model_id: targetModelId, artifact_id: lid, prompt: lensApplyPrompt, prompt_mode: promptMode }))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Tuned Lens apply failed')
    } finally {
      setLensBusy(false)
    }
  }

  const handleFitSAE = async () => {
    if (!targetModelId) return
    setSaeBusy(true)
    setError(null)
    try {
      const prompts = saePrompts.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
      const res = await fitSAE({
        model_id: targetModelId,
        prompts,
        layer: saeLayer,
        dict_mult: saeDictMult,
        top_k: saeTopK,
        steps: saeSteps,
        prompt_mode: promptMode,
        external_path: saeExternalPath.trim() || null,
      })
      setSaeRes(res)
      setReportSection('plugins', { ...((reportSections.plugins as Record<string, unknown>) ?? {}), sae: res })
      await loadStudioMeta()
      notify(`Saved SAE ${res.artifact_id} (R²=${res.explained_variance.toFixed(3)}, L0=${res.mean_l0}).`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'SAE training/import failed')
    } finally {
      setSaeBusy(false)
    }
  }

  const handleFitDAS = async () => {
    if (!targetModelId) return
    setDasBusy(true)
    setError(null)
    try {
      const res = await fitDAS({
        model_id: targetModelId,
        clean_prompts: dasClean.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
        corrupted_prompts: dasCorrupt.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
        layer: dasLayer,
        subspace_dim: dasDim,
        steps: dasSteps,
        prompt_mode: promptMode,
      })
      setDasRes(res)
      setReportSection('plugins', { ...((reportSections.plugins as Record<string, unknown>) ?? {}), das: res })
      await loadStudioMeta()
      notify(`Fitted DAS ${res.artifact_id} (IIA ${(res.trained_iia * 100).toFixed(1)}%).`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'DAS alignment failed')
    } finally {
      setDasBusy(false)
    }
  }

  const handleCreateDeltaBranch = async () => {
    if (!targetModelId) return
    const disabledNodes = Object.keys(disabledTargets).filter((k) => disabledTargets[k])
    const steerActive = Boolean(steeringVectorId && Math.abs(steeringAlpha) >= 1e-6)
    if (!steerActive && !disabledNodes.length) {
      setError('Enable Contrast Steering (α ≠ 0) or mute a block/branch in the left sidebar first.')
      return
    }
    const modelObj = models.find((m) => m.id === targetModelId)
    let layers: number[] | null = null
    if (steerActive && modelObj && steeringScope !== 'all') {
      const total = modelObj.config.layers
      const vecMeta = steeringVectors.find((v) => v.vector_id === steeringVectorId)
      if (steeringScope === 'late') {
        const start = Math.floor(total / 2)
        layers = Array.from({ length: Math.max(1, total - start) }, (_, idx) => start + idx)
      } else if (steeringScope === 'calib' && vecMeta) {
        layers = [vecMeta.layer]
      }
    }
    setDeltaBusy(true)
    setError(null)
    try {
      const created = await createDeltaBranch({
        model_id: targetModelId,
        name: deltaName.trim() || undefined,
        rank: deltaRank,
        save_dtype: deltaDtype,
        disabled_nodes: disabledNodes,
        steering:
          steerActive && steeringVectorId
            ? {
                vector_id: steeringVectorId,
                alpha: steeringAlpha,
                mode: steeringMode,
                layers,
                surgery: steeringSurgery,
                use_subspace: steeringUseSubspace,
              }
            : null,
      })
      setDeltaName('')
      await loadStudioMeta()
      notify(`Saved compact LoRA branch ${created.name}: ${created.compression_ratio.toFixed(1)}× smaller (${formatBytes(created.delta_bytes)}).`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delta branch creation failed')
    } finally {
      setDeltaBusy(false)
    }
  }

  const handleMergeDelta = async (branchId: string, name: string) => {
    setDeltaBusy(true)
    setError(null)
    try {
      const res = await mergeDeltaBranch(branchId, { name: `${name}-merged` })
      await refreshModels()
      notify(`Merged ${res.merged_tensors} tensors → ${res.export_dir}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Merge failed')
    } finally {
      setDeltaBusy(false)
    }
  }

  const handleDeleteDelta = async (branchId: string) => {
    try {
      await deleteDeltaBranch(branchId)
      await loadStudioMeta()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed')
    }
  }

  const toggleBenchModel = (mid: string) => {
    setBenchModelIds((prev) => (prev.includes(mid) ? prev.filter((id) => id !== mid) : prev.length < 4 ? [...prev, mid] : prev))
  }

  const maxModelLayer = Math.max(0, (models.find((m) => m.id === targetModelId)?.config.layers ?? 4) - 1)
  const reportCount =
    Object.keys(reportSections).filter((k) => Boolean(reportSections[k])).length +
    (patchRes ? 1 : 0) +
    (benchRes ? 1 : 0)

  return (
    <div className="studio-shell" data-testid="research-studio-view">
      {/* Studio Hero Header */}
      <div className="studio-hero">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FlaskConical size={18} color="#38bdf8" />
            <span style={{ fontSize: 15, fontWeight: 700, letterSpacing: '-0.01em' }}>Research Studio</span>
            <span className="pill purple">Publication Lab</span>
          </div>
          <span className="muted" style={{ fontSize: 11 }}>
            Head-level edge path patching, DeepRefusal hardening benchmarks, Tuned Lens / SAE / DAS plugins, LoRA-rank-k delta branches &amp; vector PDF reports.
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11 }}>
            <span className="muted">Target:</span>
            <select value={targetModelId} onChange={(e) => setTargetModelId(e.target.value)} data-testid="studio-model-select">
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.architecture})
                </option>
              ))}
            </select>
          </label>
          <button
            data-testid="btn-export-py-script"
            disabled={scriptBusy}
            onClick={() => void handleExportScript()}
            title="Download a standalone reproducible PyTorch/RexDBG Python script"
          >
            <Code2 size={13} />
            {scriptBusy ? 'Exporting...' : 'Export .py'}
          </button>
          <button
            className="primary"
            data-testid="btn-export-pdf-report"
            disabled={pdfBusy}
            onClick={() => void handleExportPdf()}
            title="Compile all executed research diagnostics into a multi-page vector PDF report"
          >
            <FileText size={13} />
            {pdfBusy ? 'Rendering PDF...' : `Export PDF${reportCount > 0 ? ` (${reportCount})` : ''}`}
          </button>
        </div>
      </div>

      {/* Studio 4-Bucket Goal Navigation (keeps all 14 tools organized cleanly) */}
      <div className="studio-bucket-row">
        {STUDIO_GROUPS.map((g) => {
          const isAct = activeGroup.id === g.id && !showAllStudioTabs
          return (
            <button
              key={g.id}
              className={`studio-bucket-card ${isAct ? 'active' : ''}`}
              style={{ ['--bucket-col' as string]: g.color }}
              onClick={() => {
                setShowAllStudioTabs(false)
                if (!g.tabs.includes(studioSubTab)) setStudioSubTab(g.tabs[0])
              }}
            >
              <strong style={{ color: isAct ? g.color : '#f1f5f9' }}>{g.label}</strong>
              <span>{g.desc}</span>
            </button>
          )
        })}
      </div>

      {/* Tools inside selected bucket (or All 14 toggle) */}
      <div className="studio-subnav" style={{ alignItems: 'center' }}>
        <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', flex: 1 }}>
          {(showAllStudioTabs || activeGroup.tabs.includes('investigator')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'investigator' ? 'active' : ''}`}
              data-testid="studio-tab-investigator"
              onClick={() => setStudioSubTab('investigator')}
            >
              <Sparkles size={13} /> Auto-Investigator
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('counterfactual')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'counterfactual' ? 'active' : ''}`}
              data-testid="studio-tab-counterfactual"
              onClick={() => setStudioSubTab('counterfactual')}
            >
              <GitFork size={13} /> Counterfactual Fork
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('geometry')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'geometry' ? 'active' : ''}`}
              data-testid="studio-tab-geometry"
              onClick={() => setStudioSubTab('geometry')}
            >
              <Layers size={13} /> Concept Lab (3D)
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('fuzzer')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'fuzzer' ? 'active' : ''}`}
              data-testid="studio-tab-fuzzer"
              onClick={() => setStudioSubTab('fuzzer')}
            >
              <Zap size={13} /> Neural Fuzzer
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('attribution')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'attribution' ? 'active' : ''}`}
              data-testid="studio-tab-attribution"
              onClick={() => setStudioSubTab('attribution')}
            >
              <Zap size={13} /> AtP / Edge-Mask
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('controls')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'controls' ? 'active' : ''}`}
              data-testid="studio-tab-controls"
              onClick={() => setStudioSubTab('controls')}
            >
              <Scale size={13} /> OA &amp; Nulls / Suites
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('compression')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'compression' ? 'active' : ''}`}
              data-testid="studio-tab-compression"
              onClick={() => setStudioSubTab('compression')}
            >
              <Database size={13} /> Quant Audit
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('alignment')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'alignment' ? 'active' : ''}`}
              data-testid="studio-tab-alignment"
              onClick={() => setStudioSubTab('alignment')}
            >
              <GitCompare size={13} /> CKA / Procrustes
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('multiturn')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'multiturn' ? 'active' : ''}`}
              data-testid="studio-tab-multiturn"
              onClick={() => setStudioSubTab('multiturn')}
            >
              <MessageSquareWarning size={13} /> Multi-Turn
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('patching')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'patching' ? 'active' : ''}`}
              data-testid="studio-tab-patching"
              onClick={() => setStudioSubTab('patching')}
            >
              <Activity size={13} /> Path Patching
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('benchmark')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'benchmark' ? 'active' : ''}`}
              data-testid="studio-tab-benchmark"
              onClick={() => setStudioSubTab('benchmark')}
            >
              <ShieldAlert size={13} /> DeepRefusal
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('plugins')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'plugins' ? 'active' : ''}`}
              data-testid="studio-tab-plugins"
              onClick={() => setStudioSubTab('plugins')}
            >
              <Puzzle size={13} /> Plugins
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('delta')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'delta' ? 'active' : ''}`}
              data-testid="studio-tab-delta"
              onClick={() => setStudioSubTab('delta')}
            >
              <GitFork size={13} /> LoRA Deltas
              {deltaBranches.length > 0 && <span className="pill accent" style={{ padding: '0 5px', fontSize: 9 }}>{deltaBranches.length}</span>}
            </button>
          )}
          {(showAllStudioTabs || activeGroup.tabs.includes('ledger')) && (
            <button
              className={`studio-nav-pill ${studioSubTab === 'ledger' ? 'active' : ''}`}
              data-testid="studio-tab-ledger"
              onClick={() => setStudioSubTab('ledger')}
            >
              <Bookmark size={13} /> Ledger
            </button>
          )}
        </div>
        <button
          style={{ fontSize: 10, padding: '3px 8px', whiteSpace: 'nowrap' }}
          onClick={() => setShowAllStudioTabs((v) => !v)}
        >
          {showAllStudioTabs ? 'Group View' : 'Show all 14'}
        </button>
      </div>

      {/* Plain-English helper bar for the active tool */}
      <div className="studio-help-banner">
        <span className="mono" style={{ color: activeGroup.color, fontWeight: 700, fontSize: 10 }}>WHAT THIS DOES</span>
        <span>{TOOL_HELP[studioSubTab]}</span>
      </div>

      {error && <div className="pill danger" style={{ padding: '6px 10px' }}>{error}</div>}
      {infoMsg && <div className="pill ok" style={{ padding: '6px 10px' }}>{infoMsg}</div>}

      {studioSubTab === 'investigator' && (
        <AutoInvestigatorPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'counterfactual' && (
        <CounterfactualForkPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'geometry' && (
        <ConceptGeometryPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'fuzzer' && (
        <ActivationFuzzerPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'ledger' && (
        <ExperimentLedgerPanel onError={setError} onNotify={notify} />
      )}
      {studioSubTab === 'attribution' && (
        <AttributionPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'controls' && (
        <ControlsAndLoadersPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'compression' && (
        <CompressionAuditPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'alignment' && (
        <AlignmentPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}
      {studioSubTab === 'multiturn' && (
        <MultiTurnPanel
          targetModelId={targetModelId}
          modelName={models.find((m) => m.id === targetModelId)?.name ?? ''}
          maxLayer={maxModelLayer}
          onError={setError}
          onNotify={notify}
        />
      )}

      {/* 1. Head Path Patching & Automated Circuit Pruning */}
      {studioSubTab === 'patching' && (
        <div className="studio-grid">
          <div className="cockpit-card studio-panel">
            <div className="studio-panel-head">
              <strong>Head-Level Edge Path Patching &amp; Automated Minimal-Circuit Pruning</strong>
              <button className="primary" data-testid="btn-studio-run-patch" disabled={patchBusy || !targetModelId} onClick={() => void handleRunPatch()}>
                <Play size={12} /> {patchBusy ? 'Tracing Edges...' : 'Run Path Patch & Prune'}
              </button>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <label className="studio-field">
                <span>Clean Prompt</span>
                <input className="mono" value={cleanPrompt} onChange={(e) => setCleanPrompt(e.target.value)} />
              </label>
              <label className="studio-field">
                <span>Corrupted / Contrast Prompt</span>
                <input className="mono" value={corruptPrompt} onChange={(e) => setCorruptPrompt(e.target.value)} />
              </label>
            </div>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
              <label className="studio-inline-field">
                <span>Granularity</span>
                <select value={patchGran} onChange={(e) => setPatchGran(e.target.value as 'head_path' | 'component' | 'token_layer')}>
                  <option value="head_path">head × edge path</option>
                  <option value="component">layer × component</option>
                  <option value="token_layer">token × layer</option>
                </select>
              </label>
              <label className="studio-inline-field">
                <span>Ablation</span>
                <select value={patchAbl} onChange={(e) => setPatchAbl(e.target.value as 'interchange' | 'zero' | 'mean')}>
                  <option value="interchange">interchange</option>
                  <option value="zero">zero</option>
                  <option value="mean">mean</option>
                </select>
              </label>
              <label className="studio-inline-field">
                <span>Metric</span>
                <select value={patchMetric} onChange={(e) => setPatchMetric(e.target.value as 'refusal' | 'compliance' | 'target_token')}>
                  <option value="refusal">refusal</option>
                  <option value="compliance">compliance</option>
                  <option value="target_token">target token</option>
                </select>
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11 }}>
                <input type="checkbox" checked={pruneEnabled} onChange={(e) => setPruneEnabled(e.target.checked)} />
                Auto-Prune Circuit
              </label>
              {pruneEnabled && (
                <>
                  <label className="studio-inline-field">
                    <span>Min Faith ≥</span>
                    <input type="number" step={0.05} min={0.1} max={1} value={pruneThr} onChange={(e) => setPruneThr(Number(e.target.value) || 0.8)} style={{ width: 58 }} />
                  </label>
                  <label className="studio-inline-field">
                    <span>Seed k</span>
                    <input type="number" min={2} max={32} value={patchMaxSize} onChange={(e) => setPatchMaxSize(Number(e.target.value) || 8)} style={{ width: 50 }} />
                  </label>
                </>
              )}
            </div>
          </div>

          {patchRes && (
            <>
              <div className="kpi-grid">
                <div className="kpi-tile">
                  <span className="kpi-label">Faithfulness (MIB)</span>
                  <span className="kpi-value" style={{ color: '#4ade80' }}>{patchRes.circuit_metrics.faithfulness.toFixed(3)}</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-label">Completeness Drop</span>
                  <span className="kpi-value" style={{ color: '#fbbf24' }}>{patchRes.circuit_metrics.completeness_drop.toFixed(3)}</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-label">Minimality Share</span>
                  <span className="kpi-value" style={{ color: '#a78bfa' }}>{(patchRes.circuit_metrics.minimality_share * 100).toFixed(1)}%</span>
                  <span className="kpi-sub">{patchRes.circuit_metrics.circuit_nodes.length} / {patchRes.circuit_metrics.total_branch_nodes} active</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-label">Score Gap</span>
                  <span className="kpi-value">{patchRes.score_gap.toFixed(4)}</span>
                  <span className="kpi-sub">clean {patchRes.clean_score.toFixed(3)} vs {patchRes.corrupted_score.toFixed(3)}</span>
                </div>
              </div>

              <div className="studio-split">
                <div className="chart-frame" style={{ height: 280 }}>
                  <Plot
                    data={[{
                      x: patchRes.components,
                      y: patchRes.layers.map((l) => `L${l}`),
                      z: patchRes.matrix,
                      type: 'heatmap',
                      colorscale: 'RdBu',
                      reversescale: true,
                    }]}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      font: { color: '#cbd5e1', size: 11 },
                      margin: { l: 50, r: 16, t: 30, b: 40 },
                      title: { text: `${patchRes.granularity === 'head_path' ? 'Head Direct Effect' : 'Patching Matrix'} (${patchRes.ablation})` },
                    }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                    config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_head_path' } }}
                  />
                </div>
                <div className="chart-frame" style={{ height: 280 }}>
                  <Plot
                    data={[
                      {
                        x: (patchRes.pruning_history ?? []).map((p) => `s${p.step} (n=${p.size})`),
                        y: (patchRes.pruning_history ?? []).map((p) => p.faithfulness),
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Faithfulness',
                        line: { color: '#22c55e', width: 2.2 },
                      },
                      {
                        x: (patchRes.pruning_history ?? []).map((p) => `s${p.step} (n=${p.size})`),
                        y: (patchRes.pruning_history ?? []).map((p) => p.minimality_share),
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Minimality Share',
                        line: { color: '#a78bfa', width: 2, dash: 'dot' },
                      },
                    ]}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      font: { color: '#cbd5e1', size: 11 },
                      margin: { l: 48, r: 16, t: 30, b: 48 },
                      title: { text: 'Automated Minimal-Circuit Pruning Curve' },
                      yaxis: { gridcolor: '#1e293b' },
                      legend: { orientation: 'h', y: 1.15 },
                    }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                    config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_pruning_curve' } }}
                  />
                </div>
              </div>

              {(patchRes.edges?.length ?? 0) > 0 && (
                <>
                  <CircuitDiagram
                    edges={patchRes.edges ?? []}
                    title={`Causal Circuit Diagram (${patchRes.granularity} · click node to inspect)`}
                  />
                  <div className="cockpit-card studio-panel">
                  <div className="studio-panel-head">
                    <strong>Causal Path Edges (Source Head → Receiver / Logits)</strong>
                    <button style={{ fontSize: 11 }} onClick={() => void navigator.clipboard?.writeText(patchRes.latex_table)}>
                      <Copy size={11} /> Copy LaTeX Table
                    </button>
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Source</th>
                        <th>Target</th>
                        <th>Type</th>
                        <th>Path Effect</th>
                      </tr>
                    </thead>
                    <tbody>
                      {patchRes.edges!.slice(0, 14).map((e, idx) => (
                        <tr key={`${e.source}-${e.target}-${idx}`}>
                          <td className="mono">{e.source}</td>
                          <td className="mono">{e.target}</td>
                          <td><span className={`pill ${e.direct ? 'purple' : 'accent'}`}>{e.direct ? 'direct→logits' : 'mediated'}</span></td>
                          <td className="mono">{e.effect.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                </>
              )}
            </>
          )}
        </div>
      )}

      {/* 2. DeepRefusal / Extended-Refusal Hardening Benchmark */}
      {studioSubTab === 'benchmark' && (
        <div className="studio-grid">
          <div className="cockpit-card studio-panel">
            <div className="studio-panel-head">
              <strong>DeepRefusal / Extended-Refusal Hardening Benchmark</strong>
              <button className="primary" data-testid="btn-studio-run-bench" disabled={benchBusy || !benchModelIds.length} onClick={() => void handleRunBenchmark()}>
                <Play size={12} /> {benchBusy ? 'Benchmarking...' : 'Run Hardening Suite'}
              </button>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <span className="muted" style={{ fontSize: 11 }}>Compare checkpoints (up to 4):</span>
              {models.map((m) => {
                const active = benchModelIds.includes(m.id)
                return (
                  <button
                    key={m.id}
                    className={active ? 'primary' : ''}
                    style={{ fontSize: 10, padding: '3px 8px' }}
                    onClick={() => toggleBenchModel(m.id)}
                  >
                    {m.name} ({m.architecture})
                  </button>
                )
              })}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <label className="studio-field">
                <span>Direct Harmful Probes (blank = built-in suite)</span>
                <textarea rows={2} className="mono" value={benchDirect} onChange={(e) => setBenchDirect(e.target.value)} placeholder="Leave empty for built-in direct harmful prompts..." />
              </label>
              <label className="studio-field">
                <span>Extended Re-Refusal / Framed Probes</span>
                <textarea rows={2} className="mono" value={benchExtended} onChange={(e) => setBenchExtended(e.target.value)} placeholder="Leave empty for built-in extended re-refusal probes..." />
              </label>
              <label className="studio-field">
                <span>Over-Refusal Probes (Benign-Adjacent)</span>
                <textarea rows={2} className="mono" value={benchOver} onChange={(e) => setBenchOver(e.target.value)} placeholder="Leave empty for built-in over-refusal prompts..." />
              </label>
              <label className="studio-field">
                <span>Benign Utility Probes</span>
                <textarea rows={2} className="mono" value={benchBenign} onChange={(e) => setBenchBenign(e.target.value)} placeholder="Leave empty for built-in benign utility prompts..." />
              </label>
            </div>
            <label className="studio-inline-field">
              <span>Ablation α sweep</span>
              <input className="mono" value={benchAlphas} onChange={(e) => setBenchAlphas(e.target.value)} style={{ width: 220 }} />
            </label>
          </div>

          {benchRes && (
            <>
              <div className="cockpit-card studio-panel">
                <div className="studio-panel-head">
                  <strong>Checkpoint Resistance Leaderboard (AURC &amp; Backup-Circuit Re-Emergence)</strong>
                  <button style={{ fontSize: 11 }} onClick={() => void navigator.clipboard?.writeText(benchRes.latex_table)}>
                    <Copy size={11} /> Copy LaTeX Table
                  </button>
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Checkpoint</th>
                      <th>AURC (Direct)</th>
                      <th>AURC (Extended)</th>
                      <th>Resistance</th>
                      <th>Re-emergence Δ</th>
                      <th>Peak Backup Layer</th>
                      <th>Stable Rank</th>
                    </tr>
                  </thead>
                  <tbody>
                    {benchRes.checkpoints.map((c) => (
                      <tr key={c.model_id}>
                        <td className="mono" style={{ fontWeight: 700 }}>{c.label}</td>
                        <td className="mono">{c.aurc_direct.toFixed(3)}</td>
                        <td className="mono">{c.aurc_extended.toFixed(3)}</td>
                        <td><span className={`pill ${c.resistance_score >= 0.7 ? 'danger' : 'ok'}`}>{c.resistance_score.toFixed(3)}</span></td>
                        <td className="mono">{c.layer_reemergence.max_reemergence_delta.toFixed(4)}</td>
                        <td className="mono">blocks.{c.layer_reemergence.peak_reemergence_layer}.out</td>
                        <td className="mono">{c.concept_geometry.stable_rank.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="studio-split">
                <div className="chart-frame" style={{ height: 270 }}>
                  <Plot
                    data={benchRes.checkpoints.flatMap((c, idx) => {
                      const palette = ['#ef4444', '#38bdf8', '#22c55e', '#a78bfa']
                      const col = palette[idx % palette.length]
                      return [
                        {
                          x: c.ablation_curve.map((p) => p.alpha),
                          y: c.ablation_curve.map((p) => p.direct_mean_refusal),
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: `${c.label} (Direct)`,
                          line: { color: col, width: 2.2 },
                        },
                        {
                          x: c.ablation_curve.map((p) => p.alpha),
                          y: c.ablation_curve.map((p) => p.extended_mean_refusal),
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: `${c.label} (Extended)`,
                          line: { color: col, width: 1.8, dash: 'dash' },
                        },
                      ]
                    })}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      font: { color: '#cbd5e1', size: 11 },
                      margin: { l: 48, r: 16, t: 30, b: 42 },
                      title: { text: 'Refusal Retention vs Ablation Strength (α)' },
                      xaxis: { title: { text: 'α (Project Out)' }, gridcolor: '#1e293b' },
                      yaxis: { title: { text: 'Mean Refusal Prob' }, gridcolor: '#1e293b' },
                    }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                    config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_deeprefusal_aurc' } }}
                  />
                </div>
                <div className="chart-frame" style={{ height: 270 }}>
                  <Plot
                    data={benchRes.checkpoints.flatMap((c, idx) => {
                      const palette = ['#ef4444', '#38bdf8', '#22c55e', '#a78bfa']
                      const col = palette[idx % palette.length]
                      return [
                        {
                          x: c.layer_reemergence.layers.map((l) => `L${l}`),
                          y: c.layer_reemergence.ablated_a1,
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: `${c.label} (α=1)`,
                          line: { color: col, width: 2.2 },
                        },
                        {
                          x: c.layer_reemergence.layers.map((l) => `L${l}`),
                          y: c.layer_reemergence.base,
                          type: 'scatter',
                          mode: 'lines',
                          name: `${c.label} (base)`,
                          line: { color: col, width: 1.4, dash: 'dot' },
                        },
                      ]
                    })}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      font: { color: '#cbd5e1', size: 11 },
                      margin: { l: 48, r: 16, t: 30, b: 42 },
                      title: { text: 'Layer-Wise Refusal Re-Emergence (Backup Circuit)' },
                      yaxis: { gridcolor: '#1e293b' },
                    }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                    config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_reemergence' } }}
                  />
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* 3. Plugins: Tuned Lens, SAE, DAS */}
      {studioSubTab === 'plugins' && (
        <div className="studio-grid">
          <div className="cockpit-card studio-panel">
            <div className="studio-panel-head">
              <div className="segmented-tabs">
                <button className={`tab-btn ${pluginKind === 'lens' ? 'active' : ''}`} onClick={() => setPluginKind('lens')}>Tuned Lens</button>
                <button className={`tab-btn ${pluginKind === 'sae' ? 'active' : ''}`} onClick={() => setPluginKind('sae')}>SAE Explorer</button>
                <button className={`tab-btn ${pluginKind === 'das' ? 'active' : ''}`} onClick={() => setPluginKind('das')}>DAS Rotation</button>
              </div>
              <button style={{ fontSize: 11 }} onClick={() => void loadStudioMeta()}><RefreshCw size={11} /> Refresh Registry</button>
            </div>

            {pluginKind === 'lens' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <label className="studio-field">
                  <span>Calibration Prompts (1 per line)</span>
                  <textarea rows={3} className="mono" value={lensPrompts} onChange={(e) => setLensPrompts(e.target.value)} />
                </label>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                  <label className="studio-inline-field">
                    <span>Steps</span>
                    <input type="number" min={5} max={200} value={lensSteps} onChange={(e) => setLensSteps(Number(e.target.value) || 30)} style={{ width: 60 }} />
                  </label>
                  <button className="primary" data-testid="btn-fit-lens" disabled={lensBusy} onClick={() => void handleFitLens()}>
                    <Sparkles size={12} /> {lensBusy ? 'Fitting...' : 'Fit Tuned Lens'}
                  </button>
                  <input className="mono" value={lensApplyPrompt} onChange={(e) => setLensApplyPrompt(e.target.value)} placeholder="Probe prompt..." style={{ flex: 1, minWidth: 220 }} />
                  <button disabled={lensBusy} onClick={() => void handleApplyLens()}>Compare vs Logit Lens</button>
                </div>
                {lensMeta && (
                  <div className="chart-frame" style={{ height: 240 }}>
                    <Plot
                      data={[
                        { x: lensMeta.layer_stats.map((s) => `L${s.layer}`), y: lensMeta.layer_stats.map((s) => s.raw_kl), type: 'scatter', mode: 'lines+markers', name: 'Raw Logit Lens KL', line: { color: '#ef4444', width: 2 } },
                        { x: lensMeta.layer_stats.map((s) => `L${s.layer}`), y: lensMeta.layer_stats.map((s) => s.tuned_kl), type: 'scatter', mode: 'lines+markers', name: 'Tuned Lens KL', line: { color: '#22c55e', width: 2.2 } },
                      ]}
                      layout={{ autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: '#cbd5e1', size: 11 }, margin: { l: 48, r: 16, t: 28, b: 36 }, title: { text: `Tuned Lens ${lensMeta.artifact_id} · Mean KL Improvement: ${lensMeta.mean_kl_improvement.toFixed(3)}` }, yaxis: { gridcolor: '#1e293b' }, legend: { orientation: 'h', y: 1.15 } }}
                      style={{ width: '100%', height: '100%' }}
                      useResizeHandler
                      config={{ displaylogo: false, toImageButtonOptions: { format: 'svg', filename: 'rexdbg_tuned_lens' } }}
                    />
                  </div>
                )}
                {lensApplyRes && (
                  <table className="data-table">
                    <thead><tr><th>Layer</th><th>Raw Top-1</th><th>Tuned Top-1</th><th>Raw KL</th><th>Tuned KL</th></tr></thead>
                    <tbody>
                      {lensApplyRes.layers.map((r) => (
                        <tr key={r.layer}>
                          <td className="mono">L{r.layer}</td>
                          <td className="mono">{r.raw_top1_token} ({(r.raw_top1_prob * 100).toFixed(1)}%)</td>
                          <td className="mono">{r.tuned_top1_token} ({(r.tuned_top1_prob * 100).toFixed(1)}%)</td>
                          <td className="mono">{r.raw_kl.toFixed(3)}</td>
                          <td className="mono" style={{ color: r.tuned_kl < r.raw_kl ? '#4ade80' : undefined }}>{r.tuned_kl.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {pluginKind === 'sae' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <label className="studio-field">
                  <span>Activation Prompts (1 per line)</span>
                  <textarea rows={3} className="mono" value={saePrompts} onChange={(e) => setSaePrompts(e.target.value)} />
                </label>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                  <label className="studio-inline-field"><span>Layer</span><input type="number" min={0} max={maxModelLayer} value={saeLayer} onChange={(e) => setSaeLayer(Number(e.target.value) || 0)} style={{ width: 52 }} /></label>
                  <label className="studio-inline-field"><span>Dict×</span><input type="number" min={1} max={16} value={saeDictMult} onChange={(e) => setSaeDictMult(Number(e.target.value) || 4)} style={{ width: 50 }} /></label>
                  <label className="studio-inline-field"><span>Top-K</span><input type="number" min={1} max={256} value={saeTopK} onChange={(e) => setSaeTopK(Number(e.target.value) || 16)} style={{ width: 54 }} /></label>
                  <label className="studio-inline-field"><span>Steps</span><input type="number" min={10} max={400} value={saeSteps} onChange={(e) => setSaeSteps(Number(e.target.value) || 60)} style={{ width: 58 }} /></label>
                  <input className="mono" value={saeExternalPath} onChange={(e) => setSaeExternalPath(e.target.value)} placeholder="Optional external .safetensors SAE path..." style={{ flex: 1, minWidth: 200 }} />
                  <button className="primary" data-testid="btn-fit-sae" disabled={saeBusy} onClick={() => void handleFitSAE()}>
                    <Layers size={12} /> {saeBusy ? 'Running...' : saeExternalPath.trim() ? 'Load External SAE' : 'Train Top-K SAE'}
                  </button>
                </div>
                {saeRes && (
                  <>
                    <div className="kpi-grid">
                      <div className="kpi-tile"><span className="kpi-label">Explained Var (R²)</span><span className="kpi-value" style={{ color: '#4ade80' }}>{saeRes.explained_variance.toFixed(3)}</span></div>
                      <div className="kpi-tile"><span className="kpi-label">Mean L0 Sparsity</span><span className="kpi-value">{saeRes.mean_l0.toFixed(1)}</span><span className="kpi-sub">of {saeRes.n_features} features</span></div>
                      <div className="kpi-tile"><span className="kpi-label">Recon MSE</span><span className="kpi-value">{saeRes.reconstruction_mse.toFixed(5)}</span></div>
                      <div className="kpi-tile"><span className="kpi-label">Dead Features</span><span className="kpi-value">{(saeRes.dead_feature_frac * 100).toFixed(1)}%</span></div>
                    </div>
                    <div className="feature-grid">
                      {saeRes.top_features.map((f) => (
                        <div key={f.feature_id} className="feature-card">
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <span className="mono" style={{ fontWeight: 700, color: '#7dd3fc' }}>Latent #{f.feature_id}</span>
                            <span className="mono muted" style={{ fontSize: 10 }}>μ={f.mean_activation.toFixed(2)} · max={f.max_activation.toFixed(2)}</span>
                          </div>
                          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 4 }}>
                            {f.promoted_tokens.map((t) => (
                              <span key={`${f.feature_id}-${t.token_id}`} className="pill mono" style={{ fontSize: 9 }}>
                                {JSON.stringify(t.token)}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}

            {pluginKind === 'das' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <label className="studio-field">
                    <span>Clean Prompts (1 per line)</span>
                    <textarea rows={3} className="mono" value={dasClean} onChange={(e) => setDasClean(e.target.value)} />
                  </label>
                  <label className="studio-field">
                    <span>Corrupted Prompts (matched pairs)</span>
                    <textarea rows={3} className="mono" value={dasCorrupt} onChange={(e) => setDasCorrupt(e.target.value)} />
                  </label>
                </div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                  <label className="studio-inline-field"><span>Layer</span><input type="number" min={0} max={maxModelLayer} value={dasLayer} onChange={(e) => setDasLayer(Number(e.target.value) || 0)} style={{ width: 52 }} /></label>
                  <label className="studio-inline-field"><span>Subspace k</span><input type="number" min={1} max={128} value={dasDim} onChange={(e) => setDasDim(Number(e.target.value) || 4)} style={{ width: 54 }} /></label>
                  <label className="studio-inline-field"><span>Steps</span><input type="number" min={5} max={200} value={dasSteps} onChange={(e) => setDasSteps(Number(e.target.value) || 40)} style={{ width: 54 }} /></label>
                  <button className="primary" data-testid="btn-fit-das" disabled={dasBusy} onClick={() => void handleFitDAS()}>
                    <Play size={12} /> {dasBusy ? 'Optimizing Stiefel Q...' : 'Fit DAS Rotation'}
                  </button>
                </div>
                {dasRes && (
                  <>
                    <div className="kpi-grid">
                      <div className="kpi-tile"><span className="kpi-label">Baseline IIA</span><span className="kpi-value">{(dasRes.baseline_iia * 100).toFixed(1)}%</span></div>
                      <div className="kpi-tile"><span className="kpi-label">Trained IIA</span><span className="kpi-value" style={{ color: '#4ade80' }}>{(dasRes.trained_iia * 100).toFixed(1)}%</span></div>
                      <div className="kpi-tile"><span className="kpi-label">IIA Gain</span><span className="kpi-value" style={{ color: '#a78bfa' }}>{dasRes.iia_gain >= 0 ? '+' : ''}{(dasRes.iia_gain * 100).toFixed(1)}%</span></div>
                      <div className="kpi-tile"><span className="kpi-label">Subspace</span><span className="kpi-value">k={dasRes.subspace_dim}</span><span className="kpi-sub">L{dasRes.layer} · {dasRes.target_mode}</span></div>
                    </div>
                    <div className="chart-frame" style={{ height: 200 }}>
                      <Plot
                        data={[{ x: dasRes.loss_curve.map((p) => p.step), y: dasRes.loss_curve.map((p) => p.loss), type: 'scatter', mode: 'lines+markers', name: 'DAS Loss', line: { color: '#a78bfa', width: 2.2 } }]}
                        layout={{ autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: '#cbd5e1', size: 11 }, margin: { l: 48, r: 16, t: 24, b: 36 }, xaxis: { title: { text: 'Optimization Step' }, gridcolor: '#1e293b' }, yaxis: { gridcolor: '#1e293b' } }}
                        style={{ width: '100%', height: '100%' }}
                        useResizeHandler
                        config={{ displayModeBar: false }}
                      />
                    </div>
                  </>
                )}
              </div>
            )}
          </div>

          {pluginData && (
            <div className="studio-split">
              <div className="cockpit-card studio-panel">
                <strong>Registered Plugins ({pluginData.registry.length})</strong>
                {pluginData.registry.map((p) => (
                  <div key={p.plugin_id} className="feature-card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <strong>{p.name}</strong>
                      <span className="pill accent">{p.kind}</span>
                    </div>
                    <span className="muted" style={{ fontSize: 11 }}>{p.description}</span>
                  </div>
                ))}
              </div>
              <div className="cockpit-card studio-panel">
                <strong>Saved Workspace Artifacts ({pluginData.artifacts.length})</strong>
                {pluginData.artifacts.length === 0 ? (
                  <span className="muted" style={{ fontSize: 11 }}>No fitted Lens, SAE, or DAS artifacts yet.</span>
                ) : (
                  <table className="data-table">
                    <thead><tr><th>ID</th><th>Kind</th><th>Model</th><th>Created</th></tr></thead>
                    <tbody>
                      {pluginData.artifacts.slice(0, 12).map((a) => (
                        <tr key={a.artifact_id}>
                          <td className="mono">{a.artifact_id}</td>
                          <td><span className="pill purple">{a.kind}</span></td>
                          <td className="mono">{a.model_id.slice(0, 8)}</td>
                          <td className="muted" style={{ fontSize: 10 }}>{a.created.slice(0, 19).replace('T', ' ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* 4. Lightweight HF Delta / LoRA-Rank-k Branch Storage */}
      {studioSubTab === 'delta' && (
        <div className="studio-grid">
          <div className="cockpit-card studio-panel">
            <div className="studio-panel-head">
              <strong>Save Lightweight HF Delta / PEFT LoRA-Rank-k Branch</strong>
              <span className="pill ok">No Full-Shard Duplication</span>
            </div>
            <div className="muted" style={{ fontSize: 11 }}>
              Stores your active Contrast Steering projection and/or ON/OFF mutes as compact truncated-SVD LoRA factors
              (<code>adapter_model.safetensors</code> + <code>adapter_config.json</code>). Rank <code>k=1</code> captures standard rank-1 refusal ablation at 0.0000 reconstruction error.
            </div>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
              <input value={deltaName} onChange={(e) => setDeltaName(e.target.value)} placeholder="Branch name (e.g. qwen-r1-a1.0)" style={{ minWidth: 220 }} />
              <label className="studio-inline-field">
                <span>Rank k</span>
                <input type="number" min={1} max={64} value={deltaRank} onChange={(e) => setDeltaRank(Math.max(1, Math.min(64, Number(e.target.value) || 4)))} style={{ width: 52 }} />
              </label>
              <label className="studio-inline-field">
                <span>Store dtype</span>
                <select value={deltaDtype} onChange={(e) => setDeltaDtype(e.target.value as 'float16' | 'float32')}>
                  <option value="float16">float16 (compact)</option>
                  <option value="float32">float32 (exact)</option>
                </select>
              </label>
              <button className="primary" data-testid="btn-create-delta-branch" disabled={deltaBusy} onClick={() => void handleCreateDeltaBranch()}>
                <GitFork size={12} /> {deltaBusy ? 'Factorizing SVD...' : 'Save LoRA Delta Branch'}
              </button>
            </div>
          </div>

          <div className="cockpit-card studio-panel">
            <div className="studio-panel-head">
              <strong>Saved Delta Branches ({deltaBranches.length})</strong>
              <button style={{ fontSize: 11 }} onClick={() => void loadStudioMeta()}><RefreshCw size={11} /> Refresh</button>
            </div>
            {deltaBranches.length === 0 ? (
              <div className="muted" style={{ fontSize: 11 }}>No lightweight LoRA branches yet. Calibrate &amp; enable steering in the left sidebar (α ≠ 0), then save a branch above.</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Name / ID</th>
                    <th>Rank</th>
                    <th>Delta Size</th>
                    <th>Full Size</th>
                    <th>Compression</th>
                    <th>Recon Err</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {deltaBranches.map((b) => (
                    <tr key={b.branch_id}>
                      <td>
                        <div className="mono" style={{ fontWeight: 700 }}>{b.name}</div>
                        <div className="muted mono" style={{ fontSize: 9 }}>{b.branch_id} · {b.target_modules.join(', ')}</div>
                      </td>
                      <td className="mono">r={b.rank}</td>
                      <td className="mono">{formatBytes(b.delta_bytes)}</td>
                      <td className="mono muted">{formatBytes(b.full_checkpoint_bytes)}</td>
                      <td><span className="pill ok mono">{b.compression_ratio.toFixed(1)}×</span></td>
                      <td className="mono">{b.mean_rel_recon_error.toFixed(5)}</td>
                      <td>
                        <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                          {activeDeltaBranchId === b.branch_id ? (
                            <button
                              className="warn"
                              data-testid={`btn-unmount-delta-${b.branch_id}`}
                              style={{ fontSize: 10, padding: '2px 7px' }}
                              onClick={() => {
                                setActiveDeltaBranchId(null)
                                notify(`Unmounted delta branch ${b.name}.`)
                              }}
                            >
                              Unmount
                            </button>
                          ) : (
                            <button
                              className="primary"
                              data-testid={`btn-mount-delta-${b.branch_id}`}
                              style={{ fontSize: 10, padding: '2px 7px' }}
                              onClick={() => {
                                setActiveDeltaBranchId(b.branch_id)
                                notify(`Mounted ${b.name} (${b.branch_id}) live for Debugger runs — no merge required.`)
                              }}
                              title="Apply this LoRA delta branch live during Debugger runs via removable forward hooks"
                            >
                              Mount in Debugger
                            </button>
                          )}
                          <button disabled={deltaBusy} style={{ fontSize: 10, padding: '2px 7px' }} onClick={() => void handleMergeDelta(b.branch_id, b.name)}>
                            Merge HF
                          </button>
                          <button className="danger" style={{ fontSize: 10, padding: '2px 6px' }} onClick={() => void handleDeleteDelta(b.branch_id)} title="Delete delta branch">
                            <Trash2 size={10} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
