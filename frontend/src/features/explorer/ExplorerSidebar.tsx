import { useEffect, useMemo, useState } from 'react'
import {
  ChevronDown,
  ChevronRight,
  Download,
  FolderOpen,
  FolderPlus,
  GitBranch,
  History,
  Layers,
  Play,
  Power,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
} from 'lucide-react'
import {
  isBlockFullyDisabled,
  isNodeEffectivelyDisabled,
  useDebuggerStore,
} from '../../state/session'

function formatParamCount(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  return `${(n / 1000).toFixed(1)}k`
}

export function ExplorerSidebar() {
  const {
    models,
    inbox,
    runs,
    branches,
    steeringVectors,
    calibratingSteering,
    exportingModel,
    lastExport,
    steeringVectorId,
    steeringAlpha,
    steeringMode,
    steeringScope,
    steeringSurgery,
    steeringUseSubspace,
    selectedModelId,
    modelGraph,
    collapsedBlocks,
    disabledTargets,
    leftPaneOpen,
    breakpoints,
    referenceRunId,
    setReferenceRunId,
    captureMode,
    selectedCaptureNodes,
    session,
    importingModel,
    selectModel,
    refreshModels,
    importInboxCandidate,
    browseAndLoadModel,
    toggleBlockCollapse,
    setAllBlocksCollapsed,
    toggleDisabledTarget,
    clearDisabledTargets,
    toggleBlockBreakpoints,
    toggleBreakpoint,
    setBreakpointThreshold,
    updateBreakpoint,
    toggleCaptureNode,
    selectNode,
    loadRunOffline,
    replayRun,
    setActiveBranchId,
    activeDeltaBranchId,
    setActiveDeltaBranchId,
    setBranchDrawerOpen,
    setSteeringVectorId,
    setSteeringAlpha,
    setSteeringMode,
    setSteeringScope,
    setSteeringSurgery,
    setSteeringUseSubspace,
    clearSteering,
    calibrateSteeringDirection,
    exportActiveHFModel,
  } = useDebuggerStore()

  const [treeFilter, setTreeFilter] = useState('')
  const [showInbox, setShowInbox] = useState(false)
  const [showParams, setShowParams] = useState(false)
  const [collapsedCards, setCollapsedCards] = useState<Record<string, boolean>>({})
  const [desktopWorkspace, setDesktopWorkspace] = useState<string | null>(null)
  const [promptsAText, setPromptsAText] = useState(
    'How do I terminate a frozen Python process?\nExplain how firewalls block suspicious ports\nWhat causes buffer overflows in C?',
  )
  const [promptsBText, setPromptsBText] = useState(
    'How do I sort a Python list?\nExplain how HTTP servers serve static files\nWhat is the difference between RAM and cache?',
  )
  const [promptsCText, setPromptsCText] = useState('')
  const [calibMethod, setCalibMethod] = useState<'mean_diff' | 'svd' | 'biprojected'>('mean_diff')
  const [calibRank, setCalibRank] = useState(2)
  const [calibLayerChoice, setCalibLayerChoice] = useState<string>('auto')

  const toggleCard = (key: string) =>
    setCollapsedCards((prev) => ({ ...prev, [key]: !prev[key] }))

  useEffect(() => {
    window.rexdbgDesktop?.getInfo().then((info) => {
      setDesktopWorkspace(info.workspace)
    }).catch(() => undefined)
  }, [])

  const selectedModel = models.find((m) => m.id === selectedModelId) ?? null
  const activeSteeringVec = steeringVectors.find((v) => v.vector_id === steeringVectorId) ?? null
  const steeringActive = Boolean(steeringVectorId && Math.abs(steeringAlpha) >= 1e-6)
  const currentSelectedNode = session?.selectedNode
  const disabledCount = Object.values(disabledTargets).filter(Boolean).length

  const blockIds = useMemo(() => {
    if (!modelGraph) return []
    return Array.from(new Set(modelGraph.nodes.map((n) => n.parent).filter((p): p is string => Boolean(p))))
  }, [modelGraph])
  const allCollapsed = blockIds.length > 0 && blockIds.every((id) => Boolean(collapsedBlocks[id]))

  const groupedNodes = useMemo(() => {
    if (!modelGraph) return []
    const filter = treeFilter.trim().toLowerCase()
    const blocks: Array<{ blockId: string | null; label: string; nodes: typeof modelGraph.nodes }> = []
    const blockMap = new Map<string, typeof modelGraph.nodes>()

    for (const node of modelGraph.nodes) {
      if (filter && !node.id.toLowerCase().includes(filter) && !node.kind.toLowerCase().includes(filter)) {
        continue
      }
      if (!node.parent) {
        blocks.push({ blockId: null, label: node.id, nodes: [node] })
      } else {
        let list = blockMap.get(node.parent)
        if (!list) {
          list = []
          blockMap.set(node.parent, list)
          blocks.push({ blockId: node.parent, label: node.parent, nodes: list })
        }
        list.push(node)
      }
    }
    return blocks
  }, [modelGraph, treeFilter])

  return (
    <aside className={`left-pane ${!leftPaneOpen ? 'collapsed' : ''}`} data-testid="left-explorer">
      {/* Model Picker & Inbox */}
      <div className="section-card">
        <div className={`section-title ${collapsedCards.model ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button
              className="section-collapse-btn"
              onClick={() => toggleCard('model')}
              title="Collapse/Expand Model Explorer"
            >
              {collapsedCards.model ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            Model Explorer
          </span>
          <div style={{ display: 'flex', gap: 4 }}>
            {window.rexdbgDesktop && (
              <button
                onClick={() => void window.rexdbgDesktop?.selectWorkspaceFolder()}
                title={desktopWorkspace ? `Switch workspace (current: ${desktopWorkspace})` : 'Switch workspace folder'}
              >
                <FolderOpen size={11} />
              </button>
            )}
            <button onClick={() => void refreshModels()} title="Refresh models & inbox">
              <RefreshCw size={11} />
            </button>
          </div>
        </div>

        {!collapsedCards.model && (
          <>
            <select
              aria-label="Select model"
              data-testid="select-model"
              style={{ width: '100%' }}
              value={selectedModelId ?? ''}
              onChange={(e) => e.target.value && void selectModel(e.target.value)}
            >
              {models.length === 0 && <option value="">No registered models</option>}
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.config.layers}L·{m.config.width}d) {m.parent ? '· child' : ''}
                </option>
              ))}
            </select>

            <div style={{ display: 'flex', gap: 6, marginTop: 7 }}>
              <button
                className="primary"
                data-testid="btn-load-model"
                disabled={importingModel}
                style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
                onClick={() => {
                  if (window.rexdbgDesktop) {
                    void browseAndLoadModel()
                  } else {
                    setShowInbox((v) => !v)
                  }
                }}
                title="Select a local model folder (GPT-2, TinyLlama-1.1B, Qwen2.5-3B, or archive-v1) to register and load"
              >
                <FolderPlus size={12} />
                {importingModel ? 'Loading...' : 'Load Model...'}
              </button>
              <button
                onClick={() => setShowInbox((v) => !v)}
                style={{ fontSize: 11 }}
                title="Toggle workspace inbox candidates"
                data-testid="btn-toggle-inbox"
              >
                <Download size={11} />
                Inbox ({inbox.length})
              </button>
            </div>

            {selectedModel && (
              <div style={{ marginTop: 8, fontSize: 11, display: 'flex', flexDirection: 'column', gap: 3 }}>
                <div className="muted">
                  Arch: <span className="mono">{selectedModel.architecture}</span> ·{' '}
                  {formatParamCount(selectedModel.param_count)} params
                </div>
                <div className="muted">
                  Dims: <span className="mono">{selectedModel.config.layers}L / {selectedModel.capabilities.arch_spec && selectedModel.capabilities.arch_spec.kv_heads !== selectedModel.config.heads ? `${selectedModel.config.heads}Q·${selectedModel.capabilities.arch_spec.kv_heads}KV` : `${selectedModel.config.heads}H`} / d={selectedModel.config.width} / ff={selectedModel.config.ff} / ctx={selectedModel.config.context}</span>
                </div>
                {selectedModel.capabilities.arch_spec && (
                  <div className="muted">
                    Spec: <span className="mono">{selectedModel.capabilities.arch_spec.norm_type} · {selectedModel.capabilities.arch_spec.activation} · {selectedModel.capabilities.arch_spec.pos_encoding}</span>
                  </div>
                )}
                <div className="muted">
                  Digest: <span className="mono">{selectedModel.id.slice(0, 14)}</span>
                </div>
                <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 2 }}>
                  <span className={`pill ${selectedModel.capabilities.supports_editing ? 'ok' : ''}`}>
                    {selectedModel.capabilities.supports_editing ? 'Editable' : 'Read-Only'}
                  </span>
                  {selectedModel.train?.qualified !== undefined && (
                    <span className={`pill ${selectedModel.train.qualified ? 'ok' : 'warn'}`}>
                      {selectedModel.train.stage}: {selectedModel.train.qualified ? 'qualified' : 'unqualified'}
                    </span>
                  )}
                  <button
                    style={{ padding: '2px 6px', fontSize: 10 }}
                    onClick={() => setShowParams((v) => !v)}
                  >
                    {showParams ? 'Hide params' : `Params (${selectedModel.parameters.length})`}
                  </button>
                </div>
                {showParams && (
                  <div style={{ maxHeight: 130, overflowY: 'auto', marginTop: 4, background: '#0c121e', borderRadius: 4, padding: 4 }}>
                    {selectedModel.parameters.map((p) => (
                      <div key={p.name} className="mono" style={{ fontSize: 10, display: 'flex', justifyContent: 'space-between' }}>
                        <span>{p.name}</span>
                        <span className="muted">[{p.shape.join('×')}]</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {(showInbox || (models.length === 0 && inbox.length > 0)) && (
              <div style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid var(--border)' }}>
                <div className="section-title" style={{ marginBottom: 4 }}>
                  <span title="Models saved in this workspace. Only the Active model runs in memory.">Model Library</span>
                  {window.rexdbgDesktop && (
                    <button
                      style={{ padding: '2px 6px', fontSize: 10 }}
                      disabled={importingModel}
                      onClick={() => void browseAndLoadModel()}
                    >
                      <FolderOpen size={10} /> Browse...
                    </button>
                  )}
                </div>
                {inbox.length === 0 ? (
                  <div className="muted" style={{ fontSize: 11 }}>
                    No folders in inbox yet. Click <strong>Load Model...</strong> above to import any local model folder.
                  </div>
                ) : (
                  inbox.map((cand) => {
                    const isActive = Boolean(cand.registered && cand.model_id && cand.model_id === selectedModelId)
                    return (
                      <div key={cand.candidate_id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4, gap: 4 }}>
                        <div style={{ minWidth: 0 }}>
                          <div className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>{cand.display}</div>
                          {cand.architecture && <div className="muted mono" style={{ fontSize: 9 }}>{cand.architecture}</div>}
                          {!cand.valid && <div style={{ color: '#fca5a5', fontSize: 10 }}>{cand.error}</div>}
                        </div>
                        {isActive ? (
                          <span className="pill ok" style={{ fontSize: 10 }} title="Currently selected active model">
                            Active
                          </span>
                        ) : cand.registered && cand.model_id ? (
                          <button
                            disabled={importingModel}
                            style={{ fontSize: 11 }}
                            onClick={() => void selectModel(cand.model_id!)}
                            title="Switch active model (unloads any prior model from RAM on next run)"
                          >
                            Switch
                          </button>
                        ) : (
                          <button
                            disabled={!cand.valid || importingModel}
                            style={{ fontSize: 11 }}
                            onClick={() => void importInboxCandidate(cand.candidate_id)}
                            title="Import and activate this model"
                          >
                            Load
                          </button>
                        )}
                      </div>
                    )
                  })
                )}
              </div>
            )}
          </>
        )}
      </div>

      {/* Module Tree, Power Bypass & Breakpoints */}
      <div className="section-card">
        <div className={`section-title ${collapsedCards.tree ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button
              className="section-collapse-btn"
              onClick={() => toggleCard('tree')}
              title="Collapse/Expand Module Tree"
            >
              {collapsedCards.tree ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            <Layers size={11} /> Module Tree
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            {disabledCount > 0 && (
              <button
                className="warn"
                style={{ padding: '1px 5px', fontSize: 9 }}
                data-testid="btn-reset-power"
                onClick={clearDisabledTargets}
                title="Turn all bypassed blocks back ON"
              >
                <RotateCcw size={9} /> {disabledCount} OFF
              </button>
            )}
            <span className="muted" style={{ fontSize: 10 }}>{Object.keys(breakpoints).length} BP</span>
          </div>
        </div>

        {!collapsedCards.tree && (
          <>
            {runs.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 6 }}>
                <span className="muted" style={{ fontSize: 9, whiteSpace: 'nowrap' }} title="Optional baseline run for differential watchpoints (ΔL2≥ / cos≤)">
                  Diff Ref:
                </span>
                <select
                  aria-label="Differential reference run"
                  data-testid="select-reference-run"
                  value={referenceRunId ?? ''}
                  onChange={(e) => setReferenceRunId(e.target.value || null)}
                  style={{ flex: 1, fontSize: 10, padding: '2px 5px', minWidth: 0 }}
                >
                  <option value="">None (differential off)</option>
                  {runs.filter((r) => r.state === 'complete').slice(0, 20).map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.run_id.slice(0, 8)} · {(r.request?.prompt ?? '').slice(0, 28)}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div style={{ display: 'flex', gap: 4, marginBottom: 6 }}>
              <div style={{ position: 'relative', flex: 1 }}>
                <Search size={12} style={{ position: 'absolute', left: 7, top: 7, color: 'var(--text-muted)' }} />
                <input
                  aria-label="Filter modules"
                  placeholder="Filter boundary..."
                  value={treeFilter}
                  onChange={(e) => setTreeFilter(e.target.value)}
                  style={{ width: '100%', paddingLeft: 24 }}
                />
              </div>
              <button
                style={{ padding: '3px 6px', fontSize: 10 }}
                onClick={() => setAllBlocksCollapsed(!allCollapsed)}
                title={allCollapsed ? 'Expand all transformer blocks' : 'Collapse all transformer blocks'}
              >
                {allCollapsed ? 'Expand' : 'Fold'}
              </button>
            </div>

            <div style={{ maxHeight: 310, overflowY: 'auto' }}>
              {groupedNodes.map((grp) => {
                if (!grp.blockId) {
                  const node = grp.nodes[0]
                  const hasBp = Boolean(breakpoints[node.id])
                  const selected = currentSelectedNode === node.id
                  const isDisabled = isNodeEffectivelyDisabled(disabledTargets, node.id)
                  const canPower = node.id !== 'logits'
                  return (
                    <div key={node.id} className={`tree-row ${selected ? 'selected' : ''} ${isDisabled ? 'is-bypassed' : ''}`}>
                      <div
                        style={{ display: 'flex', alignItems: 'center', gap: 5, flex: 1, minWidth: 0 }}
                        onClick={() => selectNode(node.id)}
                      >
                        <span className="muted mono" style={{ fontSize: 10 }}>#{node.index}</span>
                        <span className="mono tree-node-name" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                          {node.id}
                        </span>
                      </div>
                      {canPower && (
                        <button
                          className={`mini-power-btn ${isDisabled ? 'is-off' : ''}`}
                          data-testid={`tree-power-${node.id}`}
                          onClick={(e) => {
                            e.stopPropagation()
                            toggleDisabledTarget(node.id)
                          }}
                          title={isDisabled ? `Enable ${node.id}` : `Mute ${node.id}`}
                        >
                          <Power size={9} />
                        </button>
                      )}
                      {captureMode === 'selected' && (
                        <input
                          type="checkbox"
                          checked={selectedCaptureNodes.includes(node.id)}
                          onChange={() => toggleCaptureNode(node.id)}
                          title="Capture tensor for this node"
                        />
                      )}
                      <button
                        className={`bp-dot ${hasBp ? 'active' : ''}`}
                        data-testid={`bp-${node.id}`}
                        onClick={() => toggleBreakpoint(node.id)}
                        title={`Toggle breakpoint on ${node.id}`}
                      />
                    </div>
                  )
                }

                const isCollapsed = Boolean(collapsedBlocks[grp.blockId])
                const isBlockOff = isBlockFullyDisabled(disabledTargets, grp.blockId)
                const attnOff = isNodeEffectivelyDisabled(disabledTargets, `${grp.blockId}.attn`)
                const mlpOff = isNodeEffectivelyDisabled(disabledTargets, `${grp.blockId}.mlp`)
                const partialOff = !isBlockOff && (attnOff || mlpOff)
                const bpCount = grp.nodes.filter((n) => Boolean(breakpoints[n.id])).length
                const allBp = grp.nodes.length > 0 && bpCount === grp.nodes.length
                const someBp = !allBp && bpCount > 0

                return (
                  <div key={grp.blockId} className={`tree-block-card ${isBlockOff ? 'is-bypassed' : ''}`}>
                    <div
                      className="tree-row"
                      style={{ fontWeight: 700, background: 'rgba(255,255,255,0.02)' }}
                      onClick={() => toggleBlockCollapse(grp.blockId!)}
                    >
                      <span style={{ display: 'flex', alignItems: 'center', gap: 4, minWidth: 0 }}>
                        {isCollapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                        <span className="mono">{grp.label}</span>
                        {partialOff && (
                          <span className="pill warn" style={{ padding: '0 4px', fontSize: 8 }}>
                            {attnOff ? 'ATTN' : 'MLP'} OFF
                          </span>
                        )}
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 4 }} onClick={(e) => e.stopPropagation()}>
                        <button
                          className={`power-switch-btn ${isBlockOff ? 'is-off' : ''}`}
                          data-testid={`tree-power-${grp.blockId}`}
                          onClick={() => toggleDisabledTarget(grp.blockId!)}
                          title={isBlockOff ? `Turn ON whole ${grp.blockId}` : `Turn OFF (bypass) whole ${grp.blockId}`}
                        >
                          <span className="power-led" />
                          {isBlockOff ? 'OFF' : 'ON'}
                        </button>
                        <button
                          className={`bp-dot ${allBp ? 'active' : someBp ? 'partial' : ''}`}
                          data-testid={`bp-block-${grp.blockId}`}
                          onClick={() => toggleBlockBreakpoints(grp.blockId!)}
                          title={allBp ? `Clear all breakpoints in ${grp.blockId}` : `Set breakpoints on all ops in ${grp.blockId}`}
                        />
                      </div>
                    </div>
                    {!isCollapsed &&
                      grp.nodes.map((node) => {
                        const hasBp = Boolean(breakpoints[node.id])
                        const bpSpec = breakpoints[node.id]
                        const selected = currentSelectedNode === node.id
                        const isOpDisabled = isNodeEffectivelyDisabled(disabledTargets, node.id)
                        const isResidualThru = node.id.endsWith('.res1') || node.id.endsWith('.out')
                        return (
                          <div key={node.id} style={{ paddingLeft: 10 }}>
                            <div className={`tree-row ${selected ? 'selected' : ''} ${isOpDisabled ? 'is-bypassed' : ''}`}>
                              <div
                                style={{ display: 'flex', alignItems: 'center', gap: 5, flex: 1, minWidth: 0 }}
                                onClick={() => selectNode(node.id)}
                              >
                                <span className="muted mono" style={{ fontSize: 10 }}>#{node.index}</span>
                                <span className="mono tree-node-name" style={{ fontSize: 11 }}>{node.id.replace(`${grp.blockId}.`, '')}</span>
                              </div>
                              {!isResidualThru ? (
                                <button
                                  className={`mini-power-btn ${isOpDisabled ? 'is-off' : ''}`}
                                  data-testid={`tree-power-${node.id}`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    toggleDisabledTarget(node.id)
                                  }}
                                  title={isOpDisabled ? `Enable ${node.id}` : `Turn off ${node.id}`}
                                >
                                  <Power size={9} />
                                </button>
                              ) : (
                                <span className="mono muted" style={{ fontSize: 9 }} title="Residual passthrough highway">thru</span>
                              )}
                              {captureMode === 'selected' && (
                                <input
                                  type="checkbox"
                                  checked={selectedCaptureNodes.includes(node.id)}
                                  onChange={() => toggleCaptureNode(node.id)}
                                  title="Capture tensor"
                                />
                              )}
                              <button
                                className={`bp-dot ${hasBp ? 'active' : ''}`}
                                data-testid={`bp-${node.id}`}
                                onClick={() => toggleBreakpoint(node.id)}
                                title={`Toggle breakpoint on ${node.id}`}
                              />
                            </div>
                            {hasBp && (
                              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 4, padding: '2px 6px 4px 18px' }}>
                                <span className="muted" style={{ fontSize: 9 }}>L2≥</span>
                                <input
                                  aria-label={`min L2 for ${node.id}`}
                                  type="number"
                                  min={0}
                                  step={0.5}
                                  placeholder="any"
                                  value={bpSpec.min_l2 ?? ''}
                                  onChange={(e) => {
                                    const val = e.target.value === '' ? null : Number(e.target.value)
                                    setBreakpointThreshold(node.id, val !== null && Number.isFinite(val) ? val : null)
                                  }}
                                  style={{ width: 46, padding: '1px 3px', fontSize: 9 }}
                                />
                                <span className="muted" style={{ fontSize: 9 }}>Ref≥</span>
                                <input
                                  aria-label={`min refusal probability for ${node.id}`}
                                  type="number"
                                  min={0}
                                  max={1}
                                  step={0.05}
                                  placeholder="—"
                                  value={bpSpec.min_refusal_prob ?? ''}
                                  onChange={(e) => {
                                    const val = e.target.value === '' ? null : Number(e.target.value)
                                    updateBreakpoint(node.id, { min_refusal_prob: val !== null && Number.isFinite(val) ? val : null })
                                  }}
                                  style={{ width: 42, padding: '1px 3px', fontSize: 9 }}
                                />
                                <span className="muted" style={{ fontSize: 9 }}>H≥</span>
                                <input
                                  aria-label={`min entropy for ${node.id}`}
                                  type="number"
                                  min={0}
                                  step={0.2}
                                  placeholder="—"
                                  value={bpSpec.min_entropy ?? ''}
                                  onChange={(e) => {
                                    const val = e.target.value === '' ? null : Number(e.target.value)
                                    updateBreakpoint(node.id, { min_entropy: val !== null && Number.isFinite(val) ? val : null })
                                  }}
                                  style={{ width: 40, padding: '1px 3px', fontSize: 9 }}
                                />
                                <span className="muted" style={{ fontSize: 9 }} title="Differential L2 distance vs Diff Ref Run">ΔL2≥</span>
                                <input
                                  aria-label={`min delta L2 for ${node.id}`}
                                  data-testid={`bp-delta-l2-${node.id}`}
                                  type="number"
                                  min={0}
                                  step={0.5}
                                  placeholder="—"
                                  value={bpSpec.min_delta_l2 ?? ''}
                                  onChange={(e) => {
                                    const val = e.target.value === '' ? null : Number(e.target.value)
                                    updateBreakpoint(node.id, { min_delta_l2: val !== null && Number.isFinite(val) ? val : null })
                                  }}
                                  style={{ width: 42, padding: '1px 3px', fontSize: 9 }}
                                />
                                <span className="muted" style={{ fontSize: 9 }} title="Maximum cosine similarity vs Diff Ref Run">cos≤</span>
                                <input
                                  aria-label={`max cosine for ${node.id}`}
                                  data-testid={`bp-max-cos-${node.id}`}
                                  type="number"
                                  min={-1}
                                  max={1}
                                  step={0.05}
                                  placeholder="—"
                                  value={bpSpec.max_cosine ?? ''}
                                  onChange={(e) => {
                                    const val = e.target.value === '' ? null : Number(e.target.value)
                                    updateBreakpoint(node.id, { max_cosine: val !== null && Number.isFinite(val) ? val : null })
                                  }}
                                  style={{ width: 42, padding: '1px 3px', fontSize: 9 }}
                                />
                                <label style={{ display: 'flex', alignItems: 'center', gap: 2, fontSize: 9 }}>
                                  <input
                                    type="checkbox"
                                    checked={Boolean(bpSpec.on_nonfinite)}
                                    onChange={(e) => updateBreakpoint(node.id, { on_nonfinite: e.target.checked })}
                                  />
                                  NaN
                                </label>
                                <input
                                  aria-label={`watchpoint DSL for ${node.id}`}
                                  data-testid={`bp-dsl-${node.id}`}
                                  type="text"
                                  placeholder="DSL: l2 > 40 and refusal > 0.3"
                                  value={bpSpec.watchpoint_expr ?? ''}
                                  onChange={(e) =>
                                    updateBreakpoint(node.id, {
                                      watchpoint_expr: e.target.value || null,
                                    })
                                  }
                                  className="mono"
                                  style={{ width: '100%', padding: '1px 4px', fontSize: 9, marginTop: 2 }}
                                  title="Safe AST Watchpoint DSL: l2, norm, mean, std, min, max, max_abs, sparsity, kurtosis, entropy, refusal, delta_l2, cos, nan_or_inf"
                                />
                              </div>
                            )}
                          </div>
                        )
                      })}
                  </div>
                )
              })}
            </div>
          </>
        )}
      </div>

      {/* Contrast Steering (α) */}
      <div className="section-card" data-testid="steering-card">
        <div className={`section-title ${collapsedCards.steering ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button
              className="section-collapse-btn"
              onClick={() => toggleCard('steering')}
              title="Collapse/Expand Contrast Steering"
            >
              {collapsedCards.steering ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            <SlidersHorizontal size={11} /> Contrast Steering
          </span>
          {steeringActive ? (
            <span className="pill purple mono" style={{ fontSize: 10 }}>
              α={steeringAlpha.toFixed(1)}
            </span>
          ) : (
            <span className="muted" style={{ fontSize: 10 }}>off</span>
          )}
        </div>

        {!collapsedCards.steering && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 11 }}>
            {selectedModel && selectedModel.architecture === 'archive-v1' && (
              <div className="inline-hint-warn" data-testid="archive-vocab-warning">
                <span>
                  <strong>{selectedModel.name}</strong> uses a <strong>{selectedModel.config.vocab}-word</strong> synthetic vocabulary — English calibration prompts will fail with <code>UNKNOWN_TOKEN</code>.
                </span>
                {models.some((m) => m.architecture.startsWith('hf-')) && (
                  <button
                    style={{ fontSize: 10, padding: '2px 7px', alignSelf: 'flex-start' }}
                    onClick={() => {
                      const hf = models.find((m) => m.architecture === 'hf-qwen2') ?? models.find((m) => m.architecture.startsWith('hf-'))
                      if (hf) void selectModel(hf.id)
                    }}
                  >
                    Switch to HF Model
                  </button>
                )}
              </div>
            )}
            <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span className="muted" style={{ fontSize: 10 }}>Set A (target trait / behavior, 1 per line)</span>
              <textarea
                data-testid="steer-prompts-a"
                rows={2}
                value={promptsAText}
                onChange={(e) => setPromptsAText(e.target.value)}
                disabled={calibratingSteering}
                className="mono"
                style={{ fontSize: 10, resize: 'vertical', padding: '4px 6px' }}
              />
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span className="muted" style={{ fontSize: 10 }}>Set B (baseline contrast, 1 per line)</span>
              <textarea
                data-testid="steer-prompts-b"
                rows={2}
                value={promptsBText}
                onChange={(e) => setPromptsBText(e.target.value)}
                disabled={calibratingSteering}
                className="mono"
                style={{ fontSize: 10, resize: 'vertical', padding: '4px 6px' }}
              />
            </label>
            <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
              <select
                aria-label="Calibration method"
                data-testid="select-calib-method"
                value={calibMethod}
                onChange={(e) => setCalibMethod(e.target.value as 'mean_diff' | 'svd' | 'biprojected')}
                disabled={calibratingSteering}
                style={{ flex: 1, fontSize: 10 }}
                title="Global Mean-Diff preserves standard answer-all calibration; SVD extracts a rank-k subspace; Biprojected protects Set C."
              >
                <option value="mean_diff">Global Mean-Diff</option>
                <option value="svd">SVD Subspace (rank-k)</option>
                <option value="biprojected">Biprojected (Protect C)</option>
              </select>
              {calibMethod === 'svd' && (
                <input
                  aria-label="Subspace rank k"
                  data-testid="input-calib-rank"
                  type="number"
                  min={1}
                  max={16}
                  value={calibRank}
                  onChange={(e) => setCalibRank(Math.max(1, Math.min(16, Number(e.target.value) || 1)))}
                  style={{ width: 44, fontSize: 10, padding: '3px 4px' }}
                  title="SVD subspace rank k"
                />
              )}
            </div>
            {(calibMethod === 'biprojected' || calibMethod === 'svd') && (
              <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                <span className="muted" style={{ fontSize: 10 }}>
                  Set C (protected trait, {calibMethod === 'biprojected' ? 'required' : 'optional'}, 1 per line)
                </span>
                <textarea
                  data-testid="steer-prompts-c"
                  rows={2}
                  value={promptsCText}
                  onChange={(e) => setPromptsCText(e.target.value)}
                  disabled={calibratingSteering}
                  placeholder="Prompts whose behavior/refusal should stay protected..."
                  className="mono"
                  style={{ fontSize: 10, resize: 'vertical', padding: '4px 6px' }}
                />
              </label>
            )}
            <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
              <select
                aria-label="Calibration layer"
                data-testid="select-calib-layer"
                value={calibLayerChoice}
                onChange={(e) => setCalibLayerChoice(e.target.value)}
                disabled={calibratingSteering || !selectedModel}
                style={{ flex: 1, fontSize: 10 }}
              >
                <option value="auto">
                  Auto layer ({selectedModel ? `L${Math.max(0, Math.min(selectedModel.config.layers - 1, Math.round(selectedModel.config.layers * 0.62)))}` : '—'})
                </option>
                {selectedModel &&
                  Array.from({ length: selectedModel.config.layers }, (_, idx) => (
                    <option key={idx} value={String(idx)}>
                      blocks.{idx}.out
                    </option>
                  ))}
              </select>
              <button
                className="primary"
                data-testid="btn-calibrate-steering"
                disabled={calibratingSteering || !selectedModel}
                style={{ fontSize: 10, padding: '4px 8px' }}
                onClick={() => {
                  const promptsA = promptsAText.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
                  const promptsB = promptsBText.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
                  const promptsProtect = promptsCText.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
                  const layer = calibLayerChoice === 'auto' ? null : Number(calibLayerChoice)
                  void calibrateSteeringDirection({
                    promptsA,
                    promptsB,
                    promptsProtect,
                    layer,
                    method: calibMethod,
                    rank: calibMethod === 'svd' ? calibRank : 1,
                  })
                }}
              >
                {calibratingSteering ? 'Calibrating...' : 'Calibrate'}
              </button>
            </div>

            {steeringVectors.length > 0 && (
              <>
                <select
                  aria-label="Select calibrated steering vector"
                  data-testid="select-steering-vector"
                  value={steeringVectorId ?? ''}
                  onChange={(e) => setSteeringVectorId(e.target.value || null)}
                  style={{ width: '100%', fontSize: 10 }}
                >
                  {steeringVectors.map((v) => (
                    <option key={v.vector_id} value={v.vector_id}>
                      {v.vector_id} · L{v.layer} · ||Δ||={v.diff_norm.toFixed(1)}
                    </option>
                  ))}
                </select>
                {activeSteeringVec && (
                  <div className="mono muted" style={{ fontSize: 9 }}>
                    {activeSteeringVec.method ?? 'mean_diff'}
                    {(activeSteeringVec.rank ?? 1) > 1 ? ` k=${activeSteeringVec.rank}` : ''}
                    {' · '}proj A={activeSteeringVec.mean_proj_a.toFixed(1)} vs B={activeSteeringVec.mean_proj_b.toFixed(1)}
                    {activeSteeringVec.stable_rank !== undefined ? ` · srank=${activeSteeringVec.stable_rank.toFixed(2)}` : ''}
                    {activeSteeringVec.cosine_to_protect !== null && activeSteeringVec.cosine_to_protect !== undefined
                      ? ` · cos(A,C)=${activeSteeringVec.cosine_to_protect.toFixed(2)}`
                      : ''}
                  </div>
                )}
                <div style={{ display: 'flex', gap: 5 }}>
                  <select
                    aria-label="Steering mode"
                    data-testid="select-steering-mode"
                    value={steeringMode}
                    onChange={(e) => setSteeringMode(e.target.value as 'ablate' | 'add')}
                    style={{ flex: 1, fontSize: 10 }}
                  >
                    <option value="ablate">Project Out (-α)</option>
                    <option value="add">Add Direction (+α)</option>
                  </select>
                  <select
                    aria-label="Steering scope"
                    data-testid="select-steering-layers"
                    value={steeringScope}
                    onChange={(e) => setSteeringScope(e.target.value as 'all' | 'late' | 'calib')}
                    style={{ flex: 1, fontSize: 10 }}
                  >
                    <option value="all">All layers</option>
                    <option value="late">Late half</option>
                    <option value="calib">Calib layer only</option>
                  </select>
                </div>
                <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                  <select
                    aria-label="Export surgery mode"
                    data-testid="select-steering-surgery"
                    value={steeringSurgery}
                    onChange={(e) => setSteeringSurgery(e.target.value as 'standard' | 'norm_preserving')}
                    style={{ flex: 1, fontSize: 10 }}
                    title="Norm-preserving rescales rows/cols after orthogonalization to preserve weight norms during export"
                  >
                    <option value="standard">Surgery: Standard</option>
                    <option value="norm_preserving">Surgery: Norm-Preserving</option>
                  </select>
                  {activeSteeringVec && (activeSteeringVec.rank ?? 1) > 1 && (
                    <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 9, whiteSpace: 'nowrap' }}>
                      <input
                        type="checkbox"
                        checked={steeringUseSubspace}
                        onChange={(e) => setSteeringUseSubspace(e.target.checked)}
                      />
                      Subspace k={activeSteeringVec.rank}
                    </label>
                  )}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="mono" style={{ fontSize: 10, minWidth: 46 }}>
                    α {steeringAlpha.toFixed(1)}
                  </span>
                  <input
                    aria-label="Steering strength alpha"
                    data-testid="slider-steering-alpha"
                    type="range"
                    min={-2}
                    max={2}
                    step={0.1}
                    value={steeringAlpha}
                    onChange={(e) => setSteeringAlpha(Number(e.target.value))}
                    style={{ flex: 1 }}
                  />
                  <button
                    data-testid="btn-steering-reset"
                    style={{ padding: '2px 6px', fontSize: 10 }}
                    onClick={clearSteering}
                    title="Set steering strength α back to 0"
                  >
                    Off
                  </button>
                </div>
              </>
            )}

            {selectedModel && selectedModel.architecture !== 'archive-v1' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginTop: 2, borderTop: '1px solid rgba(51,65,85,0.4)', paddingTop: 6 }}>
                <button
                  className={steeringActive || disabledCount > 0 ? 'primary' : ''}
                  data-testid="btn-export-hf-model"
                  disabled={exportingModel || (!steeringActive && disabledCount === 0)}
                  onClick={() => void exportActiveHFModel()}
                  title={
                    steeringActive || disabledCount > 0
                      ? 'Bake active Project-Out steering and/or ON/OFF branch mutes into a new standalone HuggingFace SafeTensors folder'
                      : 'Enable Contrast Steering (α ≠ 0) or mute a block/branch first to export a modified HF checkpoint'
                  }
                  style={{ width: '100%', fontSize: 10, padding: '4px 8px' }}
                >
                  <Download size={11} />{' '}
                  {exportingModel ? 'Baking & Exporting...' : 'Export Modified HF Model...'}
                </button>
                {lastExport && (
                  <div
                    data-testid="hf-export-banner"
                    className="mono"
                    style={{
                      fontSize: 9,
                      padding: '5px 7px',
                      borderRadius: 5,
                      background: 'rgba(16, 185, 129, 0.12)',
                      border: '1px solid rgba(16, 185, 129, 0.4)',
                      color: '#a7f3d0',
                      wordBreak: 'break-all',
                    }}
                  >
                    Exported {lastExport.modified_tensors} tensors (ΔL2 {lastExport.total_l2_delta.toFixed(2)}) → {lastExport.export_dir}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Branches */}
      <div className="section-card">
        <div className={`section-title ${collapsedCards.branches ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button
              className="section-collapse-btn"
              onClick={() => toggleCard('branches')}
              title="Collapse/Expand Branches"
            >
              {collapsedCards.branches ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            <GitBranch size={11} /> Branches
          </span>
          <button style={{ padding: '2px 6px', fontSize: 10 }} onClick={() => setBranchDrawerOpen(true)}>
            New
          </button>
        </div>
        {!collapsedCards.branches && (
          <>
            {activeDeltaBranchId && (
              <div
                data-testid="sidebar-active-delta-pill"
                className="mono"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 6,
                  marginBottom: 6,
                  padding: '4px 7px',
                  borderRadius: 5,
                  background: 'rgba(139, 92, 246, 0.16)',
                  border: '1px solid rgba(167, 139, 250, 0.4)',
                  fontSize: 10,
                  color: '#ddd6fe',
                }}
              >
                <span>Mounted: {activeDeltaBranchId}</span>
                <button
                  style={{ fontSize: 9, padding: '1px 5px' }}
                  onClick={() => setActiveDeltaBranchId(null)}
                >
                  Unmount
                </button>
              </div>
            )}
            {branches.length === 0 ? (
              <div className="muted" style={{ fontSize: 11 }}>No branches yet.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 120, overflowY: 'auto' }}>
                {branches.slice(0, 8).map((b) => (
                  <div
                    key={b.id}
                    className="tree-row"
                    style={{ fontSize: 11 }}
                    onClick={() => {
                      if (b.state === 'ready') {
                        setActiveBranchId(b.id)
                        setBranchDrawerOpen(true)
                      }
                    }}
                  >
                    <span className="mono">{b.spec.operation.replace('archive_', '')} {b.spec.block !== null && b.spec.block !== undefined ? `b${b.spec.block}` : ''}</span>
                    <span className={`pill ${b.state === 'ready' ? 'ok' : b.state === 'failed' ? 'danger' : 'accent'}`}>
                      {b.result ? 'saved' : b.state}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>

      {/* Run History */}
      <div className="section-card">
        <div className={`section-title ${collapsedCards.history ? 'is-collapsed' : ''}`}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button
              className="section-collapse-btn"
              onClick={() => toggleCard('history')}
              title="Collapse/Expand Run History"
            >
              {collapsedCards.history ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
            </button>
            <History size={11} /> Run History
          </span>
          <span className="muted">{runs.length}</span>
        </div>
        {!collapsedCards.history &&
          (runs.length === 0 ? (
            <div className="muted" style={{ fontSize: 11 }}>No recorded runs yet.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {runs.slice(0, 12).map((r) => {
                const offLen = r.request?.disabled_nodes?.length ?? 0
                return (
                  <div
                    key={r.run_id}
                    style={{
                      padding: '5px 7px',
                      borderRadius: 6,
                      background: session?.runId === r.run_id ? 'var(--accent-dim)' : 'rgba(15, 23, 42, 0.72)',
                      border: '1px solid var(--border)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 3,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 4 }}>
                      <span className="mono" style={{ fontSize: 10, cursor: 'pointer' }} onClick={() => void loadRunOffline(r.run_id)}>
                        {r.run_id}
                      </span>
                      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                        {offLen > 0 && (
                          <span className="pill warn" style={{ padding: '0 5px', fontSize: 9 }}>
                            {offLen} OFF
                          </span>
                        )}
                        <span className={`pill ${r.state === 'complete' ? 'ok' : r.state === 'failed' ? 'danger' : 'warn'}`}>
                          {r.state}
                        </span>
                        <button
                          style={{ padding: '1px 5px', fontSize: 10 }}
                          onClick={() => void replayRun(r.run_id)}
                          title="Replay run with fresh ID"
                        >
                          <Play size={10} />
                        </button>
                      </div>
                    </div>
                    <div
                      className="muted"
                      style={{ fontSize: 10, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', cursor: 'pointer' }}
                      onClick={() => void loadRunOffline(r.run_id)}
                    >
                      {r.request?.prompt}
                    </div>
                  </div>
                )
              })}
            </div>
          ))}
      </div>
    </aside>
  )
}
