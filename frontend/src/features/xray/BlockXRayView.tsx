import { useCallback, useEffect, useMemo, useState } from 'react'
import Plot from 'react-plotly.js'
import {
  Activity,
  Binary,
  BookmarkPlus,
  Code2,
  Cpu,
  Crosshair,
  Database,
  Eye,
  FileSearch,
  GitCompare,
  Play,
  Radar,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  Tag,
  Trash2,
  Zap,
} from 'lucide-react'
import {
  CircuitDecompilerPanel,
  ForwardTaintPanel,
  RexSigPanel,
  SpectralBinDiffPanel,
} from './NovelREPanels'
import { NeuronCanvasView } from './NeuronCanvasView'
import {
  createLedgerEntry,
  deleteXRaySymbol,
  fetchXRayMemoryMap,
  fetchXRaySymbols,
  runXRayBlock,
  runXRayHexDump,
  runXRayTaint,
  upsertXRaySymbol,
} from '../../api/client'
import type {
  HeadPatchSpec,
  NeuronPatchSpec,
  ResidPatchSpec,
  XRayBlockResponse,
  XRayHexDumpResponse,
  XRayMemoryMapResponse,
  XRaySymbolRecord,
  XRayTaintResponse,
} from '../../api/types'
import { cancelXRayPrefetch, useDebuggerStore, xrayBlockCacheKey, type XRaySubTab } from '../../state/session'

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024 * 1024) return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MB`
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`
  return `${b} B`
}

function tokRepr(t: string): string {
  return t.replace(/\n/g, '\\n').replace(/\r/g, '\\r').replace(/\t/g, '\\t')
}

export function BlockXRayView() {
  const {
    models,
    selectedModelId,
    prompt: globalPrompt,
    promptMode,
    xrayFocus,
    xrayCache,
    patchXRayCache,
    modelGraph,
  } = useDebuggerStore()

  const activeModel = models.find((m) => m.id === selectedModelId) ?? models[0] ?? null
  const modelId = activeModel?.id ?? ''
  const numLayers = activeModel?.config.layers ?? 4
  const cached = xrayCache[modelId] ?? {}

  const subTab: XRaySubTab = cached.subTab ?? 'visual'
  const setSubTab = (v: XRaySubTab) => { if (modelId) patchXRayCache(modelId, { subTab: v }) }
  const [xrayMode, setXrayMode] = useState<'simple' | 'pro'>('simple')
  const layer = cached.layer ?? 0
  const setLayer = (v: number) => { if (modelId) patchXRayCache(modelId, { layer: v }) }
  const prompt = cached.prompt ?? (globalPrompt || 'what is amber record 4')
  const setPrompt = (v: string) => { if (modelId) patchXRayCache(modelId, { prompt: v }) }
  const position = cached.position !== undefined ? cached.position : null
  const setPosition = (v: number | null) => { if (modelId) patchXRayCache(modelId, { position: v }) }

  // Live Patch Bay (persisted per model across tab switches!)
  const neuronPatches = cached.neuronPatches ?? []
  const setNeuronPatches = (v: NeuronPatchSpec[]) => { if (modelId) patchXRayCache(modelId, { neuronPatches: v }) }
  const headPatches = cached.headPatches ?? []
  const setHeadPatches = (v: HeadPatchSpec[]) => { if (modelId) patchXRayCache(modelId, { headPatches: v }) }
  const residPatches = cached.residPatches ?? []
  const setResidPatches = (v: ResidPatchSpec[]) => { if (modelId) patchXRayCache(modelId, { residPatches: v }) }

  // Neuron pagination / sorting / search
  const [neuronSort, setNeuronSort] = useState<'abs_logit' | 'activation' | 'refusal_push' | 'refusal_abs' | 'neuron_id' | 'gate' | 'patched'>('abs_logit')
  const [neuronFilter, setNeuronFilter] = useState('')
  const [neuronOffset, setNeuronOffset] = useState(0)
  const [neuronLimit] = useState(64)

  // Register sort
  const [residSort, setResidSort] = useState<'abs_delta' | 'dim' | 'abs_out' | 'abs_attn' | 'abs_mlp'>('abs_delta')

  // Head selection
  const [selectedHead, setSelectedHead] = useState(0)

  // Data state (persisted per model across tab switches!)
  const blockData: XRayBlockResponse | null = cached.blockData ?? null
  const setBlockData = (v: XRayBlockResponse | null) => { if (modelId) patchXRayCache(modelId, { blockData: v }) }
  const [blockBusy, setBlockBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  // Hex dump state
  const hexNode = cached.hexNode ?? 'blocks.0.mlp'
  const setHexNode = (v: string) => { if (modelId) patchXRayCache(modelId, { hexNode: v }) }
  const [hexSort, setHexSort] = useState<'addr' | 'abs' | 'desc' | 'asc'>('addr')
  const [hexOffset, setHexOffset] = useState(0)
  const hexData: XRayHexDumpResponse | null = cached.hexData ?? null
  const setHexData = (v: XRayHexDumpResponse | null) => { if (modelId) patchXRayCache(modelId, { hexData: v }) }
  const [hexBusy, setHexBusy] = useState(false)

  // Taint state
  const [taintType, setTaintType] = useState<'token' | 'neuron' | 'head' | 'refusal'>('token')
  const [taintLayer, setTaintLayer] = useState(0)
  const [taintId, setTaintId] = useState(0)
  const taintData: XRayTaintResponse | null = cached.taintData ?? null
  const setTaintData = (v: XRayTaintResponse | null) => { if (modelId) patchXRayCache(modelId, { taintData: v }) }
  const [taintBusy, setTaintBusy] = useState(false)

  // Memory Map state
  const memData: XRayMemoryMapResponse | null = cached.memData ?? null
  const setMemData = (v: XRayMemoryMapResponse | null) => { if (modelId) patchXRayCache(modelId, { memData: v }) }
  const [memFilter, setMemFilter] = useState('')
  const [memBusy, setMemBusy] = useState(false)

  // Symbols state
  const [symbols, setSymbols] = useState<XRaySymbolRecord[]>([])
  const [symEditor, setSymEditor] = useState<{
    targetId: string
    label: string
    comment: string
    color: string
    tag: string
  } | null>(null)

  // Seed default prompt once when a model has no cached prompt yet
  useEffect(() => {
    if (!modelId || cached.prompt !== undefined) return
    if (globalPrompt) {
      patchXRayCache(modelId, { prompt: globalPrompt })
    } else if (activeModel?.architecture === 'archive-v1') {
      patchXRayCache(modelId, { prompt: 'what is amber record 4' })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId])

  // Sync deep-link focus jumps from Debugger/Disassembly/Inspector
  useEffect(() => {
    if (!xrayFocus || !modelId) return
    const nextLayer = Math.max(0, Math.min(Math.max(0, numLayers - 1), xrayFocus.layer))
    patchXRayCache(modelId, {
      layer: nextLayer,
      ...(xrayFocus.subTab ? { subTab: xrayFocus.subTab } : {}),
      ...(xrayFocus.hexNode ? { hexNode: xrayFocus.hexNode } : {}),
    })
    if (xrayFocus.neuronFilter !== undefined) {
      setNeuronFilter(xrayFocus.neuronFilter)
      setNeuronOffset(0)
    }
    if (xrayFocus.taintTarget) {
      setTaintType(xrayFocus.taintTarget.type)
      if (xrayFocus.taintTarget.layer !== undefined) setTaintLayer(xrayFocus.taintTarget.layer)
      if (xrayFocus.taintTarget.id !== undefined) setTaintId(xrayFocus.taintTarget.id)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [xrayFocus?.nonce])

  const toast = (msg: string) => {
    setNotice(msg)
    window.setTimeout(() => setNotice((cur) => (cur === msg ? null : cur)), 4500)
  }

  const refreshSymbols = useCallback(async () => {
    if (!modelId) return
    try {
      setSymbols(await fetchXRaySymbols(modelId))
    } catch {
      // ignore silent refresh failure
    }
  }, [modelId])

  useEffect(() => {
    void refreshSymbols()
  }, [refreshSymbols])

  const executeBlock = useCallback(
    async (overrides?: {
      layer?: number
      position?: number | null
      nPatches?: NeuronPatchSpec[]
      hPatches?: HeadPatchSpec[]
      rPatches?: ResidPatchSpec[]
      nSort?: typeof neuronSort
      nFilter?: string
      nOffset?: number
      rSort?: typeof residSort
      force?: boolean
    }) => {
      if (!modelId || !prompt.trim()) return
      const effLayer = overrides?.layer ?? layer
      const effPos = overrides?.position !== undefined ? overrides.position : position
      const effNP = overrides?.nPatches ?? neuronPatches
      const effHP = overrides?.hPatches ?? headPatches
      const effRP = overrides?.rPatches ?? residPatches
      const effSort = overrides?.nSort ?? neuronSort
      const effFilter = overrides?.nFilter ?? neuronFilter
      const effOffset = overrides?.nOffset ?? neuronOffset
      const isCleanUnpatched =
        !overrides?.force &&
        effNP.length === 0 &&
        effHP.length === 0 &&
        effRP.length === 0 &&
        effSort === 'abs_logit' &&
        !effFilter.trim() &&
        effOffset === 0
      const cacheKey = xrayBlockCacheKey(prompt, effLayer, effPos)
      const hit = isCleanUnpatched ? cached.blocksByLayer?.[cacheKey] : undefined
      if (hit) {
        setBlockData(hit)
        if (selectedHead >= hit.num_heads) setSelectedHead(0)
        setError(null)
        return
      }
      cancelXRayPrefetch()
      setBlockBusy(true)
      setError(null)
      try {
        const res = await runXRayBlock({
          model_id: modelId,
          prompt,
          layer: effLayer,
          position: effPos,
          prompt_mode: promptMode,
          neuron_patches: effNP,
          head_patches: effHP,
          resid_patches: effRP,
          neuron_sort: effSort,
          neuron_filter: effFilter,
          neuron_offset: effOffset,
          neuron_limit: neuronLimit,
          resid_sort: overrides?.rSort ?? residSort,
          resid_offset: 0,
          resid_limit: 64,
        })
        if (isCleanUnpatched) {
          patchXRayCache(modelId, {
            blockData: res,
            blocksByLayer: { ...(cached.blocksByLayer ?? {}), [cacheKey]: res },
          })
        } else {
          setBlockData(res)
        }
        if (selectedHead >= res.num_heads) setSelectedHead(0)
      } catch (e) {
        setError(e instanceof Error ? e.message : 'X-Ray block decompilation failed')
      } finally {
        setBlockBusy(false)
      }
    },
    [
      cached.blocksByLayer,
      headPatches,
      layer,
      modelId,
      neuronFilter,
      neuronLimit,
      neuronOffset,
      neuronPatches,
      neuronSort,
      patchXRayCache,
      position,
      prompt,
      promptMode,
      residPatches,
      residSort,
      selectedHead,
    ],
  )

  const executeHex = useCallback(
    async (overrides?: { node?: string; offset?: number; sort?: typeof hexSort }) => {
      if (!modelId || !prompt.trim()) return
      setHexBusy(true)
      setError(null)
      try {
        const res = await runXRayHexDump({
          model_id: modelId,
          prompt,
          node_id: overrides?.node ?? hexNode,
          position,
          offset: overrides?.offset ?? hexOffset,
          count: 64,
          sort_mode: overrides?.sort ?? hexSort,
          prompt_mode: promptMode,
        })
        setHexData(res)
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Hex memory dump failed')
      } finally {
        setHexBusy(false)
      }
    },
    [hexNode, hexOffset, hexSort, modelId, position, prompt, promptMode],
  )

  const executeTaint = useCallback(
    async (overrides?: { type?: typeof taintType; l?: number; id?: number }) => {
      if (!modelId || !prompt.trim()) return
      setTaintBusy(true)
      setError(null)
      try {
        const res = await runXRayTaint({
          model_id: modelId,
          prompt,
          target_type: overrides?.type ?? taintType,
          target_layer: overrides?.l ?? taintLayer,
          target_id:
            (overrides?.type ?? taintType) === 'neuron' || (overrides?.type ?? taintType) === 'head'
              ? overrides?.id ?? taintId
              : null,
          position,
          prompt_mode: promptMode,
          top_k: 20,
        })
        setTaintData(res)
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Backward taint trace failed')
      } finally {
        setTaintBusy(false)
      }
    },
    [modelId, position, prompt, promptMode, taintId, taintLayer, taintType],
  )

  const executeMemMap = useCallback(async () => {
    if (!modelId) return
    setMemBusy(true)
    setError(null)
    try {
      setMemData(await fetchXRayMemoryMap(modelId))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Memory map scan failed')
    } finally {
      setMemBusy(false)
    }
  }, [modelId])

  // Auto-decompile on mount / model switch
  useEffect(() => {
    if (modelId && prompt.trim() && !blockData) {
      void executeBlock()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId])

  // Patch toggle helpers
  const patchNeuron = (nid: number, mode: 'zero' | 'scale' | 'set', value = 0) => {
    const existing = neuronPatches.find((p) => p.neuron_id === nid)
    let next: NeuronPatchSpec[]
    if (existing && existing.mode === mode && existing.value === value) {
      next = neuronPatches.filter((p) => p.neuron_id !== nid)
    } else {
      next = [...neuronPatches.filter((p) => p.neuron_id !== nid), { neuron_id: nid, mode, value }]
    }
    setNeuronPatches(next)
    void executeBlock({ nPatches: next })
  }

  const patchHead = (hid: number, mode: 'zero' | 'scale', value = 0) => {
    const existing = headPatches.find((p) => p.head_id === hid)
    let next: HeadPatchSpec[]
    if (existing && existing.mode === mode && existing.value === value) {
      next = headPatches.filter((p) => p.head_id !== hid)
    } else {
      next = [...headPatches.filter((p) => p.head_id !== hid), { head_id: hid, mode, value }]
    }
    setHeadPatches(next)
    void executeBlock({ hPatches: next })
  }

  const patchResid = (dim: number, mode: 'zero' | 'scale' | 'set', value = 0) => {
    const existing = residPatches.find((p) => p.dim === dim)
    let next: ResidPatchSpec[]
    if (existing && existing.mode === mode && existing.value === value) {
      next = residPatches.filter((p) => p.dim !== dim)
    } else {
      next = [...residPatches.filter((p) => p.dim !== dim), { dim, mode, value }]
    }
    setResidPatches(next)
    void executeBlock({ rPatches: next })
  }

  const clearAllPatches = () => {
    setNeuronPatches([])
    setHeadPatches([])
    setResidPatches([])
    void executeBlock({ nPatches: [], hPatches: [], rPatches: [] })
  }

  const jumpToNeuron = (l: number, nid: number) => {
    setLayer(l)
    setNeuronFilter(String(nid))
    setNeuronOffset(0)
    setSubTab('cpu')
    void executeBlock({ layer: l, nFilter: String(nid), nOffset: 0 })
  }

  const traceFromTarget = (type: typeof taintType, l: number, id: number) => {
    setTaintType(type)
    setTaintLayer(l)
    setTaintId(id)
    setSubTab('taint')
    void executeTaint({ type, l, id })
  }

  const saveSymbol = async () => {
    if (!symEditor || !modelId || !symEditor.label.trim()) return
    try {
      await upsertXRaySymbol({
        model_id: modelId,
        target_id: symEditor.targetId,
        label: symEditor.label,
        comment: symEditor.comment,
        color: symEditor.color,
        tag: symEditor.tag,
      })
      toast(`Symbol saved: ${symEditor.targetId} = ${symEditor.label}`)
      setSymEditor(null)
      await refreshSymbols()
      await executeBlock()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save symbol')
    }
  }

  const removeSymbol = async (targetId: string) => {
    if (!modelId) return
    try {
      await deleteXRaySymbol(modelId, targetId)
      toast(`Deleted symbol ${targetId}`)
      await refreshSymbols()
      await executeBlock()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to delete symbol')
    }
  }

  const totalPatches = neuronPatches.length + headPatches.length + residPatches.length
  const maxAbsLogit = useMemo(() => {
    if (!blockData?.neurons.length) return 1
    return Math.max(1e-4, ...blockData.neurons.map((n) => Math.abs(n.logit_contrib)))
  }, [blockData])
  const currentHead = blockData?.heads.find((h) => h.id === selectedHead) ?? blockData?.heads[0] ?? null
  const boundaryOptions = modelGraph?.order ?? [
    'embed',
    `blocks.${layer}.ln1`,
    `blocks.${layer}.qkv`,
    `blocks.${layer}.probs`,
    `blocks.${layer}.attn`,
    `blocks.${layer}.res1`,
    `blocks.${layer}.ln2`,
    `blocks.${layer}.expand`,
    `blocks.${layer}.mlp`,
    `blocks.${layer}.out`,
    'final_norm',
    'logits',
  ]

  const filteredMemRegions = useMemo(() => {
    if (!memData) return []
    const q = memFilter.trim().toLowerCase()
    if (!q) return memData.regions
    return memData.regions.filter((r) => `${r.name} ${r.block} ${r.dtype} ${r.addr_start}`.toLowerCase().includes(q))
  }, [memData, memFilter])

  const pinPatchedToLedger = async () => {
    if (!blockData?.patch_diff || !activeModel) return
    try {
      const rec = await createLedgerEntry({
        kind: 'xray_patch',
        title: `X-Ray Patch L${layer} (${totalPatches} ops)`,
        model_id: modelId,
        model_name: activeModel.name,
        metrics: {
          layer,
          kl_drift: blockData.patch_diff.kl_drift,
          refusal_delta: blockData.patch_diff.refusal_delta,
          flipped: blockData.patch_diff.top1_flipped ? 1 : 0,
        },
        payload: { neuronPatches, headPatches, residPatches, prompt, patch_diff: blockData.patch_diff },
        tags: ['xray', 'patch'],
      })
      toast(`Pinned ${rec.entry_id} to Ledger (sha256:${rec.sha256.slice(0, 8)})`)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Ledger pin failed')
    }
  }

  const copyReproPatch = () => {
    const snippet = JSON.stringify({ model: activeModel?.name, layer, position, prompt, neuronPatches, headPatches, residPatches }, null, 2)
    void navigator.clipboard?.writeText(snippet)
    toast('Copied X-Ray patch spec JSON to clipboard.')
  }

  if (!activeModel) {
    return (
      <div className="xray-shell" data-testid="block-xray-view">
        <div className="xray-panel">
          <div className="muted mono">Load or select a model in the Explorer sidebar to start bare-metal reverse engineering.</div>
        </div>
      </div>
    )
  }

  return (
    <div className="xray-shell" data-testid="block-xray-view">
      {/* x64dbg LIVE RIP & EXECUTION HEADER */}
      <div className="xray-rip-bar">
        <div className="xray-rip-top">
          <span className="xray-rip-badge" data-testid="xray-rip-badge">
            <Cpu size={13} /> RIP = blocks.{layer}.* [{position !== null ? `pos=${position}` : 'last'}]
          </span>

          <label style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 10.5 }} className="mono">
            <span className="muted">BLK:</span>
            <select
              data-testid="xray-layer-select"
              value={layer}
              onChange={(e) => {
                const l = Number(e.target.value)
                setLayer(l)
                setNeuronOffset(0)
                setHexNode(`blocks.${l}.mlp`)
                void executeBlock({ layer: l, nOffset: 0 })
              }}
            >
              {Array.from({ length: numLayers }, (_, i) => (
                <option key={i} value={i}>
                  B{i} (blocks.{i})
                </option>
              ))}
            </select>
          </label>

          <input
            data-testid="xray-prompt-input"
            className="mono"
            style={{ flex: 1, minWidth: 220, fontSize: 11.5 }}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void executeBlock()
            }}
            placeholder="Enter prompt to decompile every neuron, head, and register..."
          />

          <button
            className="primary"
            data-testid="btn-xray-decompile"
            disabled={blockBusy}
            onClick={() => void executeBlock({ force: true })}
          >
            <Play size={12} /> {blockBusy ? 'DECOMPILING...' : 'DECOMPILE BLOCK'}
          </button>

          <button
            className="xray-micro-btn"
            style={{ fontSize: 10, padding: '4px 8px', whiteSpace: 'nowrap' }}
            title="Automatically preload key X-Ray blocks, Memory Map & Hex right after every prompt run"
            onClick={() => {
              const nextVal = cached.autoPrefetch === false
              if (!nextVal) cancelXRayPrefetch()
              patchXRayCache(modelId, { autoPrefetch: nextVal, prefetchStatus: nextVal ? 'Auto-prefetch ON' : 'Auto-prefetch paused' })
            }}
          >
            <Zap size={10} /> {cached.autoPrefetch === false ? 'Prefetch: OFF' : (cached.prefetchStatus || 'Auto-Prefetch')}
          </button>

          {totalPatches > 0 && (
            <button className="danger" data-testid="btn-xray-clear-patches" onClick={clearAllPatches}>
              <RotateCcw size={12} /> Clear ({totalPatches})
            </button>
          )}
        </div>

        {/* Token position strip + machine telemetry pills */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <div className="xray-token-strip">
            <span className="mono muted" style={{ fontSize: 9.5, marginRight: 4 }}>POS:</span>
            {blockData?.tokens.map((tok, i) => (
              <button
                key={i}
                className={`xray-tok-chip ${blockData.position === i ? 'active' : ''}`}
                onClick={() => {
                  setPosition(i)
                  void executeBlock({ position: i })
                }}
                title={`Pin X-Ray inspection to token #${i}: ${JSON.stringify(tok)}`}
              >
                {i}:{tokRepr(tok).slice(0, 10)}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <div className="segmented-tabs" style={{ padding: 2 }} title="Switch between plain-English visual mode and raw engineering telemetry">
              <button
                className={`tab-btn ${xrayMode === 'simple' ? 'active' : ''}`}
                data-testid="xray-mode-simple"
                onClick={() => { setXrayMode('simple'); setSubTab('visual') }}
                style={{ fontSize: 10, padding: '2px 8px' }}
              >
                Simple
              </button>
              <button
                className={`tab-btn ${xrayMode === 'pro' ? 'active' : ''}`}
                data-testid="xray-mode-pro"
                onClick={() => { setXrayMode('pro'); if (subTab === 'visual') setSubTab('cpu') }}
                style={{ fontSize: 10, padding: '2px 8px' }}
              >
                Pro Tables
              </button>
            </div>
            {blockData && (
              <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                <span className="pill ok mono">TOP1 {JSON.stringify(tokRepr(blockData.top1_token))} {(blockData.base_top5[0]?.prob * 100).toFixed(1)}%</span>
                <span className={`pill ${blockData.base_refusal >= 0.25 ? 'danger' : 'accent'} mono`}>
                  REF {(blockData.base_refusal * 100).toFixed(1)}%
                </span>
                {xrayMode === 'pro' && (
                  <>
                    <span className="pill accent mono">
                      NEURONS {blockData.neuron_summary.active_count}/{blockData.neuron_summary.total_neurons} ({blockData.neuron_summary.sparsity_pct}% zero)
                    </span>
                    <span className="pill mono" title="Exact MLP neuron additive decomposition error vs true MLP logit delta">
                      MLP±{blockData.neuron_summary.mlp_logit_recon_error.toFixed(3)}
                    </span>
                    <span className="pill mono" title="Exact attention OV head decomposition error vs true attn_out logit delta">
                      OV±{blockData.attn_logit_recon_error.toFixed(3)}
                    </span>
                  </>
                )}
                {totalPatches > 0 && <span className="pill purple mono">PATCHES {totalPatches}</span>}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Live BASE vs PATCHED diff banner */}
      {subTab !== 'visual' && blockData?.patch_diff && (
        <div className={`xray-patch-banner ${blockData.patch_diff.top1_flipped ? 'is-flipped' : ''}`} data-testid="xray-patch-diff">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <span style={{ fontWeight: 800, color: blockData.patch_diff.top1_flipped ? '#00ff9c' : '#ffb020' }}>
              {blockData.patch_diff.top1_flipped ? '[OUTPUT FLIPPED]' : '[PATCHED LIVE]'}
            </span>
            <span>
              {JSON.stringify(tokRepr(blockData.patch_diff.base_top5[0]?.token ?? ''))} ({(blockData.patch_diff.base_top5[0]?.prob * 100).toFixed(1)}%)
              {' → '}
              <strong style={{ color: '#00ff9c' }}>
                {JSON.stringify(tokRepr(blockData.patch_diff.patched_top5[0]?.token ?? ''))} ({(blockData.patch_diff.patched_top5[0]?.prob * 100).toFixed(1)}%)
              </strong>
            </span>
            <span>
              REF: {(blockData.patch_diff.base_refusal * 100).toFixed(1)}% → {(blockData.patch_diff.patched_refusal * 100).toFixed(1)}%
              {' '}(Δ{(blockData.patch_diff.refusal_delta * 100).toFixed(1)}%)
            </span>
            <span>KL={blockData.patch_diff.kl_drift.toFixed(5)}</span>
          </div>
          <div style={{ display: 'flex', gap: 5 }}>
            <button className="xray-micro-btn" onClick={() => void pinPatchedToLedger()}>
              <BookmarkPlus size={10} /> Pin Ledger
            </button>
            <button className="xray-micro-btn" onClick={copyReproPatch}>Copy JSON</button>
          </div>
        </div>
      )}

      {error && <div className="pill danger" style={{ padding: '6px 10px' }}>{error}</div>}
      {notice && <div className="pill ok" style={{ padding: '6px 10px' }}>{notice}</div>}

      {/* Clean 3-Group Navigation Bar (Visual Default · Deep Inspector · Security & RE) */}
      <div className="xray-subnav xray-subnav--grouped">
        <div className="xray-nav-group">
          <span className="xray-nav-label">VISUAL</span>
          <button className={`xray-tab xray-tab--hero ${subTab === 'visual' ? 'active' : ''}`} data-testid="xray-tab-visual" onClick={() => setSubTab('visual')}>
            <Zap size={12} /> Neuron View
          </button>
        </div>

        <div className="xray-nav-divider" />

        <div className="xray-nav-group">
          <span className="xray-nav-label">INSPECT</span>
          <button className={`xray-tab ${subTab === 'cpu' ? 'active' : ''}`} data-testid="xray-tab-cpu" onClick={() => setSubTab('cpu')}>
            <Cpu size={12} /> CPU Tables
          </button>
          <button
            className={`xray-tab ${subTab === 'heads' ? 'active' : ''}`}
            data-testid="xray-tab-heads"
            onClick={() => setSubTab('heads')}
          >
            <Eye size={12} /> Heads ({blockData?.heads.length ?? '—'})
          </button>
          <button
            className={`xray-tab ${subTab === 'hex' ? 'active' : ''}`}
            data-testid="xray-tab-hex"
            onClick={() => {
              setSubTab('hex')
              if (!hexData) void executeHex()
            }}
          >
            <Binary size={12} /> Hex
          </button>
          <button
            className={`xray-tab ${subTab === 'memmap' ? 'active' : ''}`}
            data-testid="xray-tab-memmap"
            onClick={() => {
              setSubTab('memmap')
              if (!memData) void executeMemMap()
            }}
          >
            <Database size={12} /> Mem Map
          </button>
          <button
            className={`xray-tab ${subTab === 'symbols' ? 'active' : ''}`}
            data-testid="xray-tab-symbols"
            onClick={() => {
              setSubTab('symbols')
              void refreshSymbols()
            }}
          >
            <Tag size={12} /> Symbols ({symbols.length})
          </button>
        </div>

        <div className="xray-nav-divider" />

        <div className="xray-nav-group">
          <span className="xray-nav-label">SECURITY &amp; RE</span>
          <button
            className={`xray-tab ${subTab === 'rexsig' ? 'active' : ''}`}
            data-testid="xray-tab-rexsig"
            onClick={() => setSubTab('rexsig')}
          >
            <FileSearch size={12} /> .rexsig
          </button>
          <button
            className={`xray-tab ${subTab === 'bindiff' ? 'active' : ''}`}
            data-testid="xray-tab-bindiff"
            onClick={() => setSubTab('bindiff')}
          >
            <GitCompare size={12} /> BinDiff
          </button>
          <button
            className={`xray-tab ${subTab === 'fwdtaint' ? 'active' : ''}`}
            data-testid="xray-tab-fwdtaint"
            onClick={() => setSubTab('fwdtaint')}
          >
            <ShieldAlert size={12} /> Fwd Taint
          </button>
          <button
            className={`xray-tab ${subTab === 'taint' ? 'active' : ''}`}
            data-testid="xray-tab-taint"
            onClick={() => {
              setSubTab('taint')
              if (!taintData) void executeTaint()
            }}
          >
            <Radar size={12} /> Bwd Taint
          </button>
          <button
            className={`xray-tab ${subTab === 'decompiler' ? 'active' : ''}`}
            data-testid="xray-tab-decompiler"
            onClick={() => setSubTab('decompiler')}
          >
            <Code2 size={12} /> Decompiler
          </button>
        </div>
      </div>

      {subTab === 'visual' && blockData && (
        <NeuronCanvasView
          data={blockData}
          layer={layer}
          numLayers={numLayers}
          busy={blockBusy}
          neuronPatches={neuronPatches}
          headPatches={headPatches}
          onSelectLayer={(l) => {
            setLayer(l)
            setNeuronOffset(0)
            setHexNode(`blocks.${l}.mlp`)
            void executeBlock({ layer: l, nOffset: 0 })
          }}
          onSelectPosition={(p) => {
            setPosition(p)
            void executeBlock({ position: p })
          }}
          onPatchNeuron={patchNeuron}
          onPatchHead={patchHead}
          onClearPatches={clearAllPatches}
          onTraceTarget={(t, l, id) => traceFromTarget(t, l, id)}
          onOpenRawTable={(tab, nf) => {
            if (nf !== undefined) {
              setNeuronFilter(nf)
              setNeuronOffset(0)
            }
            setXrayMode('pro')
            setSubTab(tab)
            if (nf !== undefined) void executeBlock({ nFilter: nf, nOffset: 0 })
          }}
          onFilterChange={(nf) => {
            setNeuronFilter(nf)
            setNeuronOffset(0)
            setSubTab('cpu')
            void executeBlock({ nFilter: nf, nOffset: 0 })
          }}
        />
      )}
      {subTab === 'visual' && !blockData && (
        <div className="xray-panel" style={{ padding: 28, textAlign: 'center' }}>
          <div className="muted" style={{ fontSize: 12.5 }}>
            {blockBusy ? 'Loading live neurons and attention heads for this block…' : 'Press “DECOMPILE BLOCK” above to draw the live neuron view.'}
          </div>
        </div>
      )}

      {subTab === 'rexsig' && (
        <RexSigPanel
          modelId={modelId}
          layer={layer}
          prompt={prompt}
          tokens={blockData?.tokens ?? []}
          onJumpToNeuron={jumpToNeuron}
          onJumpToHead={(l, h) => { setLayer(l); setSelectedHead(h); setSubTab('heads'); void executeBlock({ layer: l }) }}
          onSymbolsChanged={() => { void refreshSymbols(); void executeBlock() }}
          onError={setError}
          onNotify={toast}
        />
      )}
      {subTab === 'bindiff' && (
        <SpectralBinDiffPanel
          modelId={modelId}
          layer={layer}
          prompt={prompt}
          tokens={blockData?.tokens ?? []}
          onJumpToNeuron={jumpToNeuron}
          onJumpToHead={(l, h) => { setLayer(l); setSelectedHead(h); setSubTab('heads'); void executeBlock({ layer: l }) }}
          onSymbolsChanged={() => { void refreshSymbols(); void executeBlock() }}
          onError={setError}
          onNotify={toast}
        />
      )}
      {subTab === 'fwdtaint' && (
        <ForwardTaintPanel
          modelId={modelId}
          layer={layer}
          prompt={prompt}
          tokens={blockData?.tokens ?? []}
          onJumpToNeuron={jumpToNeuron}
          onJumpToHead={(l, h) => { setLayer(l); setSelectedHead(h); setSubTab('heads'); void executeBlock({ layer: l }) }}
          onSymbolsChanged={() => { void refreshSymbols(); void executeBlock() }}
          onError={setError}
          onNotify={toast}
        />
      )}
      {subTab === 'decompiler' && (
        <CircuitDecompilerPanel
          modelId={modelId}
          layer={layer}
          prompt={prompt}
          tokens={blockData?.tokens ?? []}
          onJumpToNeuron={jumpToNeuron}
          onJumpToHead={(l, h) => { setLayer(l); setSelectedHead(h); setSubTab('heads'); void executeBlock({ layer: l }) }}
          onSymbolsChanged={() => { void refreshSymbols(); void executeBlock() }}
          onError={setError}
          onNotify={toast}
        />
      )}

      {/* =================================================================
       * 1. SPLIT x64dbg COCKPIT: ISA MICRO-OPS + REGISTER BANK + EVERY NEURON
       * ================================================================= */}
      {subTab === 'cpu' && blockData && (
        <>
          <div className="xray-split-top">
            {/* Micro-Op CPU Disassembly */}
            <div className="xray-panel">
              <div className="xray-panel-head">
                <span>Block {layer} Micro-Op ISA Trace</span>
                <span className="muted" style={{ fontSize: 9.5 }}>EXACT L2 · COS · INLINE LOGIT LENS</span>
              </div>
              <div style={{ overflowX: 'auto', maxHeight: 260, overflowY: 'auto' }}>
                <table className="xray-table">
                  <thead>
                    <tr>
                      <th>Micro-Op</th>
                      <th>L2 IN→OUT</th>
                      <th>Δ L2</th>
                      <th>COS</th>
                      <th>Top-1 Lens</th>
                      <th>REF%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {blockData.isa_ops.map((op) => (
                      <tr key={op.op}>
                        <td style={{ color: '#00e5ff', fontWeight: 700 }}>{op.op}</td>
                        <td>{op.l2_in.toFixed(2)} → {op.l2_out.toFixed(2)}</td>
                        <td style={{ color: op.delta_l2 > 1 ? '#ffb020' : '#8cb0cc' }}>{op.delta_l2.toFixed(3)}</td>
                        <td>{op.cos_shift.toFixed(3)}</td>
                        <td style={{ color: '#00ff9c' }}>
                          {JSON.stringify(tokRepr(op.top1_token))} <span className="muted">{(op.top1_prob * 100).toFixed(0)}%</span>
                        </td>
                        <td style={{ color: op.refusal_prob >= 0.25 ? '#ff3b5c' : '#8cb0cc' }}>
                          {(op.refusal_prob * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {/* Compact MLP Activation Histogram */}
              {blockData.neuron_summary.histogram.length > 0 && (
                <div style={{ height: 108, width: '100%' }}>
                  <Plot
                    data={[{
                      x: blockData.neuron_summary.histogram.map((b) => b.x),
                      y: blockData.neuron_summary.histogram.map((b) => b.count),
                      type: 'bar',
                      marker: { color: '#00ff9c', opacity: 0.72 },
                    }]}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(4,7,12,0.8)',
                      font: { color: '#7090ad', size: 9, family: 'monospace' },
                      margin: { l: 34, r: 10, t: 18, b: 22 },
                      title: { text: `MLP Activation Dist · kurtosis=${blockData.neuron_summary.kurtosis} · max|a|=${blockData.neuron_summary.max_abs}`, font: { size: 9.5, color: '#00e5ff' } },
                      xaxis: { gridcolor: '#142233' },
                      yaxis: { gridcolor: '#142233' },
                    }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                    config={{ displayModeBar: false }}
                  />
                </div>
              )}
            </div>

            {/* Residual Stream Register Bank (x64dbg RAX..R15 style) */}
            <div className="xray-panel">
              <div className="xray-panel-head">
                <span>Residual Register Bank (d={blockData.d_model})</span>
                <select
                  value={residSort}
                  onChange={(e) => {
                    const s = e.target.value as typeof residSort
                    setResidSort(s)
                    void executeBlock({ rSort: s })
                  }}
                  style={{ fontSize: 10, padding: '1px 5px' }}
                >
                  <option value="abs_delta">Sort: |Δ Total|</option>
                  <option value="abs_attn">Sort: |Δ Attn|</option>
                  <option value="abs_mlp">Sort: |Δ MLP|</option>
                  <option value="abs_out">Sort: |Out|</option>
                  <option value="dim">Sort: Dim #</option>
                </select>
              </div>
              <div style={{ maxHeight: 372, overflowY: 'auto' }}>
                <table className="xray-table">
                  <thead>
                    <tr>
                      <th>Reg</th>
                      <th>IN → OUT</th>
                      <th>ΔATTN / ΔMLP</th>
                      <th>Vocab ±</th>
                      <th>Patch</th>
                    </tr>
                  </thead>
                  <tbody>
                    {blockData.registers.map((r) => (
                      <tr key={r.dim} className={`${r.is_patched ? 'is-patched' : r.is_outlier ? 'is-outlier' : ''}`}>
                        <td>
                          <span style={{ color: '#00e5ff', fontWeight: 700 }}>D{r.dim}</span>
                          {r.symbol && <span className="xray-sym-badge">{r.symbol}</span>}
                        </td>
                        <td className={r.is_outlier ? 'reg-val-hot' : undefined}>
                          {r.val_in.toFixed(2)}→{r.val_out.toFixed(2)}
                        </td>
                        <td>
                          <span style={{ color: '#67f0ff' }}>{r.delta_attn >= 0 ? '+' : ''}{r.delta_attn.toFixed(2)}</span>
                          {' / '}
                          <span style={{ color: '#00ff9c' }}>{r.delta_mlp >= 0 ? '+' : ''}{r.delta_mlp.toFixed(2)}</span>
                        </td>
                        <td>
                          <span className="xray-tok-pos">{tokRepr(r.promoted_token).slice(0, 8)}</span>
                          <span className="xray-tok-neg">{tokRepr(r.suppressed_token).slice(0, 8)}</span>
                        </td>
                        <td>
                          <div style={{ display: 'flex', gap: 2 }}>
                            <button
                              className={`xray-micro-btn ${r.patch_mode === 'zero' ? 'active' : ''}`}
                              onClick={() => patchResid(r.dim, 'zero', 0)}
                              title={`Zero register D${r.dim}`}
                            >
                              0
                            </button>
                            <button
                              className={`xray-micro-btn ${r.patch_mode === 'scale' ? 'active' : ''}`}
                              onClick={() => patchResid(r.dim, 'scale', 2.0)}
                              title={`Boost register D${r.dim} (2×)`}
                            >
                              2×
                            </button>
                            <button
                              className="xray-micro-btn"
                              onClick={() => setSymEditor({ targetId: r.target_id, label: r.symbol ?? '', comment: '', color: '#00e5ff', tag: 'resid' })}
                              title="Label register"
                            >
                              <Tag size={9} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* FULL-WIDTH EVERY-NEURON DECOMPILER (0..d_ff-1) */}
          <div className="xray-panel" data-testid="xray-neuron-panel">
            <div className="xray-panel-head">
              <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <Zap size={12} color="#00ff9c" />
                Every-Neuron Decompiler · Block {layer} ({blockData.neurons_filtered_total} / {blockData.neuron_summary.total_neurons} neurons)
                <span className="muted" style={{ fontSize: 9.5 }}>
                  +:{blockData.neuron_summary.positive_count} −:{blockData.neuron_summary.negative_count} dead:{blockData.neuron_summary.dead_count}
                </span>
              </span>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <div style={{ position: 'relative' }}>
                  <Search size={11} style={{ position: 'absolute', left: 6, top: 6, color: '#7090ad' }} />
                  <input
                    data-testid="xray-neuron-search"
                    value={neuronFilter}
                    onChange={(e) => setNeuronFilter(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        setNeuronOffset(0)
                        void executeBlock({ nFilter: neuronFilter, nOffset: 0 })
                      }
                    }}
                    placeholder="id, n42, symbol..."
                    style={{ width: 145, paddingLeft: 22, fontSize: 10.5 }}
                  />
                </div>
                <select
                  data-testid="xray-neuron-sort"
                  value={neuronSort}
                  onChange={(e) => {
                    const s = e.target.value as typeof neuronSort
                    setNeuronSort(s)
                    setNeuronOffset(0)
                    void executeBlock({ nSort: s, nOffset: 0 })
                  }}
                  style={{ fontSize: 10.5 }}
                >
                  <option value="abs_logit">Sort: |Logit Contrib|</option>
                  <option value="activation">Sort: |Activation|</option>
                  <option value="refusal_push">Sort: Refusal Push ↑</option>
                  <option value="refusal_abs">Sort: |Refusal Push|</option>
                  <option value="gate">Sort: |Gate|</option>
                  <option value="patched">Sort: Patched First</option>
                  <option value="neuron_id">Sort: Neuron ID #</option>
                </select>
                <button className="xray-micro-btn" disabled={neuronOffset === 0} onClick={() => {
                  const next = Math.max(0, neuronOffset - neuronLimit)
                  setNeuronOffset(next)
                  void executeBlock({ nOffset: next })
                }}>Prev</button>
                <span className="muted" style={{ fontSize: 10 }}>
                  {neuronOffset + 1}–{Math.min(neuronOffset + neuronLimit, blockData.neurons_filtered_total)}
                </span>
                <button className="xray-micro-btn" disabled={neuronOffset + neuronLimit >= blockData.neurons_filtered_total} onClick={() => {
                  const next = neuronOffset + neuronLimit
                  setNeuronOffset(next)
                  void executeBlock({ nOffset: next })
                }}>Next</button>
              </div>
            </div>

            <div style={{ maxHeight: 420, overflowY: 'auto' }}>
              <table className="xray-table" data-testid="xray-neuron-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Neuron / Symbol</th>
                    <th>Act (Gate / Up)</th>
                    <th>Z</th>
                    <th>Logit Δ ({JSON.stringify(tokRepr(blockData.top1_token))} vs {JSON.stringify(tokRepr(blockData.runner_up_token))})</th>
                    <th>Refusal Δ</th>
                    <th>Promotes (+)</th>
                    <th>Suppresses (−)</th>
                    <th>Patch / Taint / Label</th>
                  </tr>
                </thead>
                <tbody>
                  {blockData.neurons.map((n) => {
                    const barW = Math.min(50, (Math.abs(n.logit_contrib) / maxAbsLogit) * 50)
                    return (
                      <tr key={n.id} className={n.is_patched ? 'is-patched' : undefined} data-testid={`xray-neuron-row-${n.id}`}>
                        <td className="muted">#{n.rank}</td>
                        <td>
                          <span style={{ color: '#00ff9c', fontWeight: 700 }}>n{n.id}</span>
                          {n.symbol && (
                            <span className="xray-sym-badge" style={n.symbol_color ? { borderColor: n.symbol_color, color: n.symbol_color } : undefined}>
                              {n.symbol}
                            </span>
                          )}
                        </td>
                        <td>
                          <span style={{ color: n.activation >= 0 ? '#d8e8f5' : '#ff8ea3' }}>{n.activation.toFixed(4)}</span>
                          {(n.gate !== null || n.up !== null) && (
                            <div className="muted" style={{ fontSize: 9 }}>
                              {n.gate !== null ? `g:${n.gate.toFixed(2)}` : ''}{n.gate !== null && n.up !== null ? ' ' : ''}{n.up !== null ? `u:${n.up.toFixed(2)}` : ''}
                            </div>
                          )}
                        </td>
                        <td style={{ color: Math.abs(n.z_score) >= 3 ? '#ffb020' : '#7090ad' }}>{n.z_score.toFixed(1)}</td>
                        <td>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                            <div className="xray-bar-track">
                              <div className="xray-bar-center" />
                              <div className={`xray-bar-fill ${n.logit_contrib >= 0 ? 'pos' : 'neg'}`} style={{ width: `${barW}%` }} />
                            </div>
                            <span style={{ color: n.logit_contrib >= 0 ? '#00ff9c' : '#ff6b84', minWidth: 56 }}>
                              {n.logit_contrib >= 0 ? '+' : ''}{n.logit_contrib.toFixed(4)}
                            </span>
                          </div>
                        </td>
                        <td style={{ color: n.refusal_contrib > 0.01 ? '#ff3b5c' : n.refusal_contrib < -0.01 ? '#00ff9c' : '#7090ad' }}>
                          {n.refusal_contrib >= 0 ? '+' : ''}{n.refusal_contrib.toFixed(4)}
                        </td>
                        <td>
                          {n.promoted_tokens.slice(0, 3).map((t) => (
                            <span key={t.token_id} className="xray-tok-pos" title={`logit ${t.logit}`}>
                              {tokRepr(t.token).slice(0, 10)}
                            </span>
                          ))}
                        </td>
                        <td>
                          {n.suppressed_tokens.slice(0, 3).map((t) => (
                            <span key={t.token_id} className="xray-tok-neg" title={`logit ${t.logit}`}>
                              {tokRepr(t.token).slice(0, 10)}
                            </span>
                          ))}
                        </td>
                        <td>
                          <div style={{ display: 'flex', gap: 3 }}>
                            <button
                              className={`xray-micro-btn ${n.patch_mode === 'zero' ? 'active' : ''}`}
                              data-testid={`btn-nop-neuron-${n.id}`}
                              onClick={() => patchNeuron(n.id, 'zero', 0)}
                              title="NOP (zero out) this neuron and re-run"
                            >
                              NOP
                            </button>
                            <button
                              className={`xray-micro-btn ${n.patch_mode === 'scale' && n.patch_value === 2 ? 'active' : ''}`}
                              onClick={() => patchNeuron(n.id, 'scale', 2)}
                              title="Boost neuron ×2"
                            >
                              2×
                            </button>
                            <button
                              className={`xray-micro-btn ${n.patch_mode === 'scale' && n.patch_value === -1 ? 'active' : ''}`}
                              onClick={() => patchNeuron(n.id, 'scale', -1)}
                              title="Invert neuron sign ×-1"
                            >
                              −1×
                            </button>
                            <button
                              className="xray-micro-btn"
                              onClick={() => traceFromTarget('neuron', layer, n.id)}
                              title="Backward taint slice: find which earlier neurons/heads/tokens caused this neuron to fire"
                            >
                              <Crosshair size={10} />
                            </button>
                            <button
                              className="xray-micro-btn"
                              onClick={() => setSymEditor({ targetId: n.target_id, label: n.symbol ?? '', comment: n.comment ?? '', color: n.symbol_color ?? '#00ff9c', tag: 'neuron' })}
                              title="Rename / annotate this neuron (IDA/x64dbg label)"
                            >
                              <Tag size={10} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* =================================================================
       * 2. ATTENTION HEAD X-RAY & OV VOCABULARY CIRCUIT DECOMPILER
       * ================================================================= */}
      {subTab === 'heads' && blockData && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="xray-panel">
            <div className="xray-panel-head">
              <span>All Attention Heads · Block {layer} ({blockData.heads.length} heads · OV Recon ±{blockData.attn_logit_recon_error.toFixed(4)})</span>
              <span className="muted" style={{ fontSize: 9.5 }}>CLICK HEAD TO INSPECT [T×T] ATTENTION &amp; OV WRITE</span>
            </div>
            <div className="xray-head-grid">
              {blockData.heads.map((h) => (
                <div
                  key={h.id}
                  className={`xray-head-card ${selectedHead === h.id ? 'selected' : ''} ${h.is_patched ? 'is-patched' : ''}`}
                  data-testid={`xray-head-card-${h.id}`}
                  onClick={() => setSelectedHead(h.id)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong style={{ color: '#00e5ff' }}>
                      H{h.id}
                      {h.symbol && <span className="xray-sym-badge">{h.symbol}</span>}
                    </strong>
                    <div style={{ display: 'flex', gap: 2 }} onClick={(e) => e.stopPropagation()}>
                      <button className={`xray-micro-btn ${h.patch_mode === 'zero' ? 'active' : ''}`} onClick={() => patchHead(h.id, 'zero', 0)}>NOP</button>
                      <button className="xray-micro-btn" onClick={() => traceFromTarget('head', layer, h.id)} title="Trace upstream taint"><Crosshair size={9} /></button>
                      <button className="xray-micro-btn" onClick={() => setSymEditor({ targetId: h.target_id, label: h.symbol ?? '', comment: h.comment ?? '', color: '#00e5ff', tag: 'head' })}><Tag size={9} /></button>
                    </div>
                  </div>
                  <div style={{ color: h.logit_contrib >= 0 ? '#00ff9c' : '#ff6b84' }}>
                    Δlogit: {h.logit_contrib >= 0 ? '+' : ''}{h.logit_contrib.toFixed(4)}
                  </div>
                  <div className="muted">
                    REF: {h.refusal_contrib >= 0 ? '+' : ''}{h.refusal_contrib.toFixed(3)} · H={h.entropy.toFixed(2)}
                  </div>
                  <div className="muted">
                    sink:{(h.sink_share * 100).toFixed(0)}% · top→<span style={{ color: '#e2e8f0' }}>{JSON.stringify(tokRepr(h.top_src_token))}</span> ({(h.top_src_prob * 100).toFixed(0)}%)
                  </div>
                </div>
              ))}
            </div>
          </div>

          {currentHead && (
            <div className="xray-split-top">
              <div className="xray-panel">
                <div className="xray-panel-head">
                  <span>Head H{currentHead.id} Attention Matrix [T × T]</span>
                  <span className="muted">OV norm={currentHead.ov_norm.toFixed(3)}</span>
                </div>
                {currentHead.attn_matrix.length > 0 ? (
                  <div style={{ height: 300 }}>
                    <Plot
                      data={[{
                        x: blockData.tokens.map((t, i) => `${i}:${tokRepr(t).slice(0, 8)}`),
                        y: blockData.tokens.map((t, i) => `${i}:${tokRepr(t).slice(0, 8)}`),
                        z: currentHead.attn_matrix,
                        type: 'heatmap',
                        colorscale: [[0, '#04060a'], [0.4, '#00556b'], [0.75, '#00e5ff'], [1, '#00ff9c']],
                        zmin: 0,
                        zmax: 1,
                      }]}
                      layout={{
                        autosize: true,
                        paper_bgcolor: 'rgba(0,0,0,0)',
                        plot_bgcolor: 'rgba(0,0,0,0)',
                        font: { color: '#9ab6cf', size: 10, family: 'monospace' },
                        margin: { l: 84, r: 16, t: 18, b: 64 },
                        xaxis: { title: { text: 'Key (Source Token)' }, tickangle: -40 },
                        yaxis: { title: { text: 'Query (Dest Token)' }, autorange: 'reversed' },
                      }}
                      style={{ width: '100%', height: '100%' }}
                      useResizeHandler
                      config={{ displaylogo: false }}
                    />
                  </div>
                ) : (
                  <div className="muted mono" style={{ padding: 24 }}>No attention matrix returned by this backend kernel.</div>
                )}
              </div>

              <div className="xray-panel">
                <div className="xray-panel-head">
                  <span>Head H{currentHead.id} OV Circuit Vocabulary Write</span>
                  <button className={`xray-micro-btn ${currentHead.patch_mode === 'zero' ? 'active' : ''}`} onClick={() => patchHead(currentHead.id, 'zero', 0)}>
                    {currentHead.patch_mode === 'zero' ? 'Unmute Head' : 'NOP Head'}
                  </button>
                </div>
                <div style={{ fontSize: 11 }} className="mono">
                  <div style={{ marginBottom: 8 }}>
                    <div className="muted" style={{ fontSize: 9.5, marginBottom: 4 }}>PROMOTED TOKENS (written directly into logits via W_O · W_U):</div>
                    {currentHead.promoted_tokens.map((t) => (
                      <div key={t.token_id} style={{ display: 'flex', justifyContent: 'space-between', padding: '3px 6px', borderBottom: '1px solid #162536' }}>
                        <span className="xray-tok-pos">{JSON.stringify(tokRepr(t.token))} (#{t.token_id})</span>
                        <span style={{ color: '#00ff9c' }}>+{t.logit.toFixed(4)}</span>
                      </div>
                    ))}
                  </div>
                  <div>
                    <div className="muted" style={{ fontSize: 9.5, marginBottom: 4 }}>SUPPRESSED TOKENS:</div>
                    {currentHead.suppressed_tokens.map((t) => (
                      <div key={t.token_id} style={{ display: 'flex', justifyContent: 'space-between', padding: '3px 6px', borderBottom: '1px solid #162536' }}>
                        <span className="xray-tok-neg">{JSON.stringify(tokRepr(t.token))} (#{t.token_id})</span>
                        <span style={{ color: '#ff6b84' }}>{t.logit.toFixed(4)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* =================================================================
       * 3. AUTHENTIC x64dbg IEEE-754 HEX / FLOAT32 MEMORY DUMP
       * ================================================================= */}
      {subTab === 'hex' && (
        <div className="xray-panel" data-testid="xray-hex-panel">
          <div className="xray-panel-head">
            <span>Raw IEEE-754 Hex &amp; Float32 Tensor Dump</span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <select
                value={hexNode}
                onChange={(e) => {
                  setHexNode(e.target.value)
                  setHexOffset(0)
                  void executeHex({ node: e.target.value, offset: 0 })
                }}
              >
                {boundaryOptions.map((b) => (
                  <option key={b} value={b}>{b}</option>
                ))}
              </select>
              <select
                value={hexSort}
                onChange={(e) => {
                  const s = e.target.value as typeof hexSort
                  setHexSort(s)
                  void executeHex({ sort: s })
                }}
              >
                <option value="addr">Order: Addr (0x...)</option>
                <option value="abs">Order: |Magnitude|</option>
                <option value="desc">Order: Largest +</option>
                <option value="asc">Order: Smallest −</option>
              </select>
              <button className="primary" disabled={hexBusy} onClick={() => void executeHex()}>
                <RefreshCw size={11} /> {hexBusy ? 'Reading...' : 'Dump'}
              </button>
            </div>
          </div>

          {hexData && (
            <>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <span className="pill accent mono">{hexData.node_id} [{hexData.full_shape.join('×')}]</span>
                <span className="pill mono">{fmtBytes(hexData.total_bytes)} ({hexData.total_elements} floats)</span>
                <span className="pill ok mono">L2={hexData.l2.toFixed(3)}</span>
                <span className="pill mono">μ={hexData.mean.toFixed(4)} σ={hexData.std.toFixed(4)}</span>
                <span className="pill mono">[{hexData.min.toFixed(3)}, {hexData.max.toFixed(3)}]</span>
                <span className="pill warn mono">ZERO={hexData.sparsity_pct}%</span>
              </div>
              <div style={{ display: 'flex', gap: 6, alignItems: 'center' }} className="mono">
                <button className="xray-micro-btn" disabled={hexOffset === 0} onClick={() => {
                  const nx = Math.max(0, hexOffset - 64)
                  setHexOffset(nx)
                  void executeHex({ offset: nx })
                }}>Prev 64</button>
                <span className="muted" style={{ fontSize: 10 }}>
                  idx {hexData.offset}–{Math.min(hexData.offset + 64, hexData.active_elements)} of {hexData.active_elements} (pos {hexData.position})
                </span>
                <button className="xray-micro-btn" disabled={hexOffset + 64 >= hexData.active_elements} onClick={() => {
                  const nx = hexOffset + 64
                  setHexOffset(nx)
                  void executeHex({ offset: nx })
                }}>Next 64</button>
              </div>
              <div style={{ maxHeight: 460, overflowY: 'auto' }}>
                <table className="xray-table">
                  <thead>
                    <tr>
                      <th>Offset (Addr)</th>
                      <th>Idx</th>
                      <th>Float32</th>
                      <th>IEEE-754 Hex</th>
                      <th>Magnitude</th>
                      <th>Z</th>
                      <th>Flags</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hexData.rows.map((r) => (
                      <tr key={r.addr} className={r.is_outlier ? 'is-outlier' : undefined}>
                        <td className="xray-hex-addr">{r.addr}</td>
                        <td className="muted">{r.index}</td>
                        <td style={{ color: r.is_nan || r.is_inf ? '#ff3b5c' : '#d8e8f5', fontWeight: r.is_outlier ? 700 : 400 }}>
                          {typeof r.value === 'number' ? r.value.toFixed(6) : r.value}
                        </td>
                        <td className="xray-hex-bytes">{r.hex.match(/.{1,2}/g)?.join(' ')}</td>
                        <td>
                          <div className="xray-bar-track">
                            <div className="xray-bar-fill mag" style={{ width: `${Math.min(100, r.norm_mag * 100)}%` }} />
                          </div>
                        </td>
                        <td style={{ color: Math.abs(r.z_score) >= 2.5 ? '#ffb020' : '#7090ad' }}>{r.z_score.toFixed(2)}</td>
                        <td>
                          {r.is_nan && <span className="pill danger" style={{ fontSize: 9, padding: '0 4px' }}>NAN</span>}
                          {r.is_inf && <span className="pill danger" style={{ fontSize: 9, padding: '0 4px' }}>INF</span>}
                          {r.is_outlier && <span className="pill warn" style={{ fontSize: 9, padding: '0 4px' }}>OUTLIER</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* =================================================================
       * 4. BACKWARD TAINT / ORIGIN DATAFLOW SLICER
       * ================================================================= */}
      {subTab === 'taint' && (
        <div className="xray-panel" data-testid="xray-taint-panel">
          <div className="xray-panel-head">
            <span>Backward Dataflow Taint Slicer (Ghidra-Style Origin Trace)</span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <select value={taintType} onChange={(e) => setTaintType(e.target.value as typeof taintType)}>
                <option value="token">Target: Top-1 Output Token</option>
                <option value="refusal">Target: Refusal Axis</option>
                <option value="neuron">Target: Specific Neuron</option>
                <option value="head">Target: Specific Head</option>
              </select>
              {(taintType === 'neuron' || taintType === 'head') && (
                <>
                  <input type="number" min={0} max={Math.max(0, numLayers - 1)} value={taintLayer} onChange={(e) => setTaintLayer(Number(e.target.value) || 0)} style={{ width: 52 }} title="Layer" />
                  <input type="number" min={0} value={taintId} onChange={(e) => setTaintId(Number(e.target.value) || 0)} style={{ width: 68 }} title="Neuron or Head ID" />
                </>
              )}
              <button className="primary" data-testid="btn-run-taint" disabled={taintBusy} onClick={() => void executeTaint()}>
                <Radar size={12} /> {taintBusy ? 'Tracing...' : 'TRACE ORIGIN'}
              </button>
            </div>
          </div>

          {taintData && (
            <>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }} className="mono">
                <span className="pill ok">ORIGIN OF: {taintData.target_label}</span>
                <span className="pill accent">VALUE = {taintData.target_scalar.toFixed(4)}</span>
                <span className="pill">LAYER ≤ {taintData.target_layer}</span>
              </div>

              <div style={{ padding: '6px 0' }}>
                <div className="muted mono" style={{ fontSize: 9.5, marginBottom: 4 }}>SOURCE TOKEN TAINT HEAT STRIP (||∂target / ∂embed_t||₂):</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                  {taintData.token_taints.map((t) => (
                    <span
                      key={t.index}
                      className="mono"
                      style={{
                        padding: '3px 7px',
                        borderRadius: 2,
                        fontSize: 10.5,
                        border: `1px solid rgba(255, 59, 92, ${0.25 + 0.7 * t.norm_taint})`,
                        background: `rgba(255, 59, 92, ${0.06 + 0.52 * t.norm_taint})`,
                        color: '#f8fafc',
                      }}
                      title={`pos ${t.index}: grad norm ${t.raw_grad_norm.toFixed(5)}`}
                    >
                      {t.index}:{tokRepr(t.token)} ({(t.norm_taint * 100).toFixed(0)}%)
                    </span>
                  ))}
                </div>
              </div>

              <div className="xray-split-top">
                <div className="xray-panel">
                  <div className="xray-panel-head"><span>Upstream Causal MLP Neurons</span></div>
                  <div style={{ maxHeight: 300, overflowY: 'auto' }}>
                    <table className="xray-table">
                      <thead><tr><th>Neuron</th><th>Act</th><th>Taint (a·∇)</th><th>Jump</th></tr></thead>
                      <tbody>
                        {taintData.upstream_neurons.map((u) => (
                          <tr key={u.target_id}>
                            <td>
                              <span style={{ color: '#00ff9c', fontWeight: 700 }}>{u.target_id}</span>
                              {u.symbol && <span className="xray-sym-badge">{u.symbol}</span>}
                            </td>
                            <td>{u.activation.toFixed(3)}</td>
                            <td style={{ color: u.taint >= 0 ? '#00ff9c' : '#ff6b84' }}>{u.taint >= 0 ? '+' : ''}{u.taint.toFixed(4)}</td>
                            <td>
                              <button className="xray-micro-btn" onClick={() => jumpToNeuron(u.layer, u.neuron_id)}>Inspect</button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
                <div className="xray-panel">
                  <div className="xray-panel-head"><span>Upstream Causal Attention Heads</span></div>
                  <div style={{ maxHeight: 300, overflowY: 'auto' }}>
                    <table className="xray-table">
                      <thead><tr><th>Head</th><th>Taint (a·∇)</th><th>Jump</th></tr></thead>
                      <tbody>
                        {taintData.upstream_heads.map((h) => (
                          <tr key={h.target_id}>
                            <td>
                              <span style={{ color: '#00e5ff', fontWeight: 700 }}>{h.target_id}</span>
                              {h.symbol && <span className="xray-sym-badge">{h.symbol}</span>}
                            </td>
                            <td style={{ color: h.taint >= 0 ? '#00ff9c' : '#ff6b84' }}>{h.taint >= 0 ? '+' : ''}{h.taint.toFixed(4)}</td>
                            <td>
                              <button className="xray-micro-btn" onClick={() => {
                                setLayer(h.layer)
                                setSelectedHead(h.head_id)
                                setSubTab('heads')
                                void executeBlock({ layer: h.layer })
                              }}>Inspect</button>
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
        </div>
      )}

      {/* =================================================================
       * 5. VIRTUAL WEIGHT MEMORY MAP (x64dbg Memory Map Tab)
       * ================================================================= */}
      {subTab === 'memmap' && (
        <div className="xray-panel" data-testid="xray-memmap-panel">
          <div className="xray-panel-head">
            <span>Virtual Model Memory Map {memData ? `(${memData.total_regions} regions · ${fmtBytes(memData.total_bytes)})` : ''}</span>
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <input value={memFilter} onChange={(e) => setMemFilter(e.target.value)} placeholder="Filter tensor, block..." style={{ fontSize: 10.5 }} />
              <button className="primary" disabled={memBusy} onClick={() => void executeMemMap()}>
                <RefreshCw size={11} /> {memBusy ? 'Scanning...' : 'Refresh Map'}
              </button>
            </div>
          </div>

          {memData && (
            <div style={{ maxHeight: 500, overflowY: 'auto' }}>
              <table className="xray-table">
                <thead>
                  <tr>
                    <th>Address Range</th>
                    <th>Size</th>
                    <th>Tensor Name</th>
                    <th>Shape</th>
                    <th>Dtype</th>
                    <th>L2 Norm</th>
                    <th>μ / σ / [min, max]</th>
                    <th>Zero%</th>
                    <th>Perm</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredMemRegions.map((r) => (
                    <tr key={r.name}>
                      <td className="xray-hex-addr">{r.addr_start}–{r.addr_end}</td>
                      <td>{fmtBytes(r.bytes)}</td>
                      <td style={{ color: '#00e5ff' }}>{r.name}</td>
                      <td>[{r.shape.join('×')}]</td>
                      <td className="muted">{r.dtype}</td>
                      <td style={{ color: '#00ff9c' }}>{r.l2_norm.toFixed(2)}</td>
                      <td className="muted">{r.mean.toFixed(4)} / {r.std.toFixed(4)} / [{r.min.toFixed(2)}, {r.max.toFixed(2)}]</td>
                      <td style={{ color: r.sparsity_pct > 25 ? '#ffb020' : '#7090ad' }}>{r.sparsity_pct}%</td>
                      <td><span className="pill accent" style={{ fontSize: 9, padding: '0 4px' }}>{r.perm}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* =================================================================
       * 6. SYMBOLS (IDA/x64dbg Labels) & ACTIVE PATCH BAY
       * ================================================================= */}
      {subTab === 'symbols' && (
        <div className="xray-split-top" data-testid="xray-symbols-panel">
          <div className="xray-panel">
            <div className="xray-panel-head">
              <span>Saved Reverse-Engineering Symbols ({symbols.length})</span>
              <button className="xray-micro-btn" onClick={() => setSymEditor({ targetId: `blocks.${layer}.mlp.n0`, label: '', comment: '', color: '#00ff9c', tag: 're' })}>
                + Add Label
              </button>
            </div>
            {symbols.length === 0 ? (
              <div className="muted mono" style={{ padding: 12, fontSize: 11 }}>No symbols yet. Click the Tag icon on any neuron, head, or register to name and annotate it.</div>
            ) : (
              <table className="xray-table">
                <thead><tr><th>Target</th><th>Label</th><th>Tag</th><th>Comment</th><th /></tr></thead>
                <tbody>
                  {symbols.map((s) => (
                    <tr key={s.target_id}>
                      <td style={{ color: '#00e5ff' }}>{s.target_id}</td>
                      <td><span className="xray-sym-badge" style={{ borderColor: s.color, color: s.color }}>{s.label}</span></td>
                      <td className="muted">{s.tag}</td>
                      <td className="muted">{s.comment || '—'}</td>
                      <td>
                        <button className="xray-micro-btn" onClick={() => void removeSymbol(s.target_id)}><Trash2 size={10} /></button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="xray-panel">
            <div className="xray-panel-head">
              <span>Active Live Patch Bay ({totalPatches})</span>
              <div style={{ display: 'flex', gap: 5 }}>
                <button className="xray-micro-btn" onClick={copyReproPatch}>Copy JSON</button>
                {totalPatches > 0 && <button className="xray-micro-btn active" onClick={clearAllPatches}>Clear All</button>}
              </div>
            </div>
            {totalPatches === 0 ? (
              <div className="muted mono" style={{ padding: 12, fontSize: 11 }}>No active neuron, head, or register patches. Click NOP / 2× / −1× in CPU+Neurons or Attention OV to hot-patch live.</div>
            ) : (
              <table className="xray-table">
                <thead><tr><th>Kind</th><th>Target</th><th>Mode</th><th>Value</th><th /></tr></thead>
                <tbody>
                  {neuronPatches.map((p) => (
                    <tr key={`n-${p.neuron_id}`}>
                      <td><span className="pill ok" style={{ fontSize: 9 }}>NEURON</span></td>
                      <td>n{p.neuron_id}</td>
                      <td>{p.mode}</td>
                      <td>{p.value ?? 0}</td>
                      <td><button className="xray-micro-btn" onClick={() => { const nx = neuronPatches.filter((x) => x.neuron_id !== p.neuron_id); setNeuronPatches(nx); void executeBlock({ nPatches: nx }) }}><Trash2 size={9} /></button></td>
                    </tr>
                  ))}
                  {headPatches.map((p) => (
                    <tr key={`h-${p.head_id}`}>
                      <td><span className="pill accent" style={{ fontSize: 9 }}>HEAD</span></td>
                      <td>H{p.head_id}</td>
                      <td>{p.mode}</td>
                      <td>{p.value ?? 0}</td>
                      <td><button className="xray-micro-btn" onClick={() => { const nx = headPatches.filter((x) => x.head_id !== p.head_id); setHeadPatches(nx); void executeBlock({ hPatches: nx }) }}><Trash2 size={9} /></button></td>
                    </tr>
                  ))}
                  {residPatches.map((p) => (
                    <tr key={`r-${p.dim}`}>
                      <td><span className="pill purple" style={{ fontSize: 9 }}>REG</span></td>
                      <td>D{p.dim}</td>
                      <td>{p.mode}</td>
                      <td>{p.value ?? 0}</td>
                      <td><button className="xray-micro-btn" onClick={() => { const nx = residPatches.filter((x) => x.dim !== p.dim); setResidPatches(nx); void executeBlock({ rPatches: nx }) }}><Trash2 size={9} /></button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {/* INLINE SYMBOL LABEL MODAL */}
      {symEditor && (
        <div className="xray-modal-backdrop" onClick={() => setSymEditor(null)}>
          <div className="xray-modal" onClick={(e) => e.stopPropagation()} data-testid="xray-symbol-modal">
            <strong className="mono" style={{ color: '#00e5ff' }}>
              <Tag size={13} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              RE Symbol Label · {symEditor.targetId}
            </strong>
            <input
              className="mono"
              placeholder="Target ID (e.g. blocks.1.mlp.n42)"
              value={symEditor.targetId}
              onChange={(e) => setSymEditor({ ...symEditor, targetId: e.target.value })}
            />
            <input
              className="mono"
              data-testid="xray-symbol-label-input"
              placeholder="Symbol name (e.g. REFUSE_GATE_L1)"
              value={symEditor.label}
              onChange={(e) => setSymEditor({ ...symEditor, label: e.target.value })}
              autoFocus
            />
            <textarea
              rows={3}
              className="mono"
              placeholder="Reverse-engineering notes / hypothesis..."
              value={symEditor.comment}
              onChange={(e) => setSymEditor({ ...symEditor, comment: e.target.value })}
            />
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <input className="mono" value={symEditor.tag} onChange={(e) => setSymEditor({ ...symEditor, tag: e.target.value })} placeholder="tag" style={{ width: 95 }} />
              <select value={symEditor.color} onChange={(e) => setSymEditor({ ...symEditor, color: e.target.value })}>
                <option value="#00ff9c">Neon Green</option>
                <option value="#00e5ff">Cyber Cyan</option>
                <option value="#ffb020">Amber</option>
                <option value="#ff3b5c">Crimson</option>
                <option value="#b87aff">Violet</option>
              </select>
              <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
                <button onClick={() => setSymEditor(null)}>Cancel</button>
                <button className="primary" data-testid="btn-save-xray-symbol" onClick={() => void saveSymbol()}>
                  Save Label
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export { Activity }
