import { create } from 'zustand'
import {
  bootstrapSession,
  calibrateSteering,
  createBranch,
  createRun,
  exportModifiedHFModel,
  fetchBranch,
  fetchBranches,
  fetchDatasets,
  fetchInbox,
  fetchModelGraph,
  fetchModels,
  fetchRun,
  fetchRunEvents,
  fetchRuns,
  fetchSteeringVectors,
  fetchXRayMemoryMap,
  registerModel,
  runXRayBlock,
  runXRayHexDump,
  saveBranch,
  sendControl,
} from '../api/client'
import { connectRunStream } from '../api/stream'
import type {
  BranchRecord,
  BreakpointSpec,
  ConnectionState,
  DatasetInfo,
  DecompileBlockResponse,
  ForwardTaintResponse,
  HFExportResponse,
  HeadPatchSpec,
  InboxCandidate,
  ModelGraph,
  ModelSummary,
  NeuronPatchSpec,
  ResidPatchSpec,
  RexSigScanResponse,
  RunSummary,
  SessionState,
  SnapshotSliceResponse,
  SpectralBinDiffResponse,
  SteeringSpec,
  SteeringVectorMeta,
  TraceEvent,
  XRayBlockResponse,
  XRayHexDumpResponse,
  XRayMemoryMapResponse,
  XRayTaintResponse,
} from '../api/types'
import { createInitialSession, reconstructAtSeq, reduceTraceEvent, reduceTraceEventsBatch } from './reducer'

export type MainTab = 'debugger' | 'xray' | 'compare' | 'evaluate' | 'studio'
export type XRaySubTab = 'visual' | 'cpu' | 'heads' | 'hex' | 'taint' | 'memmap' | 'symbols' | 'rexsig' | 'bindiff' | 'fwdtaint' | 'decompiler'
export interface XRayFocusState {
  layer: number
  subTab?: XRaySubTab
  hexNode?: string
  neuronFilter?: string
  taintTarget?: { type: 'token' | 'neuron' | 'head' | 'refusal'; layer?: number; id?: number }
  nonce: number
}

export interface XRayResultCache {
  subTab?: XRaySubTab
  layer?: number
  prompt?: string
  position?: number | null
  neuronPatches?: NeuronPatchSpec[]
  headPatches?: HeadPatchSpec[]
  residPatches?: ResidPatchSpec[]
  blockData?: XRayBlockResponse | null
  hexNode?: string
  hexData?: XRayHexDumpResponse | null
  taintData?: XRayTaintResponse | null
  memData?: XRayMemoryMapResponse | null
  rexsigRes?: RexSigScanResponse | null
  bindiffRes?: SpectralBinDiffResponse | null
  bindiffModelB?: string
  fwdTaintRes?: ForwardTaintResponse | null
  fwdTaintSpans?: Array<{ label: string; start: number; end: number; color: string }>
  decompileRes?: DecompileBlockResponse | null
  decompileTopN?: number
  decompileTopH?: number
  decompileExtraPrompts?: string
  decompileActiveLine?: number | null
  blocksByLayer?: Record<string, XRayBlockResponse>
  autoPrefetch?: boolean
  prefetchStatus?: string
  prefetchedPrompt?: string
}

let prefetchToken = 0
export function cancelXRayPrefetch(): void {
  prefetchToken += 1
}

export function xrayBlockCacheKey(prompt: string, layer: number, position: number | null): string {
  return `${prompt.trim()}::${position ?? 'last'}::${layer}`
}
export type StudioSubTab =
  | 'investigator'
  | 'counterfactual'
  | 'geometry'
  | 'fuzzer'
  | 'attribution'
  | 'controls'
  | 'compression'
  | 'alignment'
  | 'multiturn'
  | 'patching'
  | 'benchmark'
  | 'plugins'
  | 'delta'
  | 'ledger'
export type DebuggerView = 'graph' | 'prediction' | 'disassembly'

const ATTN_SUFFIXES = new Set(['ln1', 'qkv', 'probs', 'attn'])
const MLP_SUFFIXES = new Set(['ln2', 'expand', 'mlp'])

export function isNodeEffectivelyDisabled(
  disabledTargets: Record<string, boolean>,
  nodeId: string,
): boolean {
  if (disabledTargets[nodeId]) return true
  const m = /^(blocks\.\d+)\.([^.]+)$/.exec(nodeId)
  if (!m) return false
  const [, blockId, suffix] = m
  if (ATTN_SUFFIXES.has(suffix)) {
    return Boolean(disabledTargets[blockId] || disabledTargets[`${blockId}.attn_branch`])
  }
  if (MLP_SUFFIXES.has(suffix)) {
    return Boolean(disabledTargets[blockId] || disabledTargets[`${blockId}.mlp_branch`])
  }
  return false
}

export function isBlockFullyDisabled(
  disabledTargets: Record<string, boolean>,
  blockId: string,
): boolean {
  return Boolean(
    disabledTargets[blockId] ||
      (disabledTargets[`${blockId}.attn_branch`] && disabledTargets[`${blockId}.mlp_branch`]),
  )
}

interface DraftBranch {
  parent: string
  reference: string
  operation: 'archive_substitute' | 'archive_restore' | 'archive_full'
  block: number
  alpha: number
  preview_prompt: string
}

interface StoreState {
  bootstrapped: boolean
  importingModel: boolean
  activeTab: MainTab
  xrayFocus: XRayFocusState | null
  xrayCache: Record<string, XRayResultCache>
  studioSubTab: StudioSubTab
  debuggerView: DebuggerView
  commandPaletteOpen: boolean
  referenceRunId: string | null
  reportSections: Record<string, unknown>
  connectionState: ConnectionState
  models: ModelSummary[]
  inbox: InboxCandidate[]
  datasets: DatasetInfo[]
  runs: RunSummary[]
  branches: BranchRecord[]
  steeringVectors: SteeringVectorMeta[]
  calibratingSteering: boolean
  exportingModel: boolean
  lastExport: HFExportResponse | null
  steeringVectorId: string | null
  steeringAlpha: number
  steeringMode: 'ablate' | 'add'
  steeringScope: 'all' | 'late' | 'calib'
  steeringSurgery: 'standard' | 'norm_preserving'
  steeringUseSubspace: boolean
  selectedModelId: string | null
  modelGraph: ModelGraph | null
  collapsedBlocks: Record<string, boolean>
  disabledTargets: Record<string, boolean>
  leftPaneOpen: boolean
  breakpoints: Record<string, BreakpointSpec>
  captureMode: 'off' | 'summary' | 'selected' | 'full'
  maxNewTokens: number
  promptMode: 'auto' | 'chat' | 'raw'
  selectedCaptureNodes: string[]
  prompt: string
  activeBranchId: string | null
  activeDeltaBranchId: string | null
  graphDiffMap: Record<string, number>
  branchDrawerOpen: boolean
  draftBranch: DraftBranch | null
  session: SessionState | null
  sliceCache: Record<string, SnapshotSliceResponse>
  auditLog: Array<{ time: string; level: 'info' | 'error'; message: string }>
  lastError: string | null

  setActiveTab: (tab: MainTab) => void
  openInXRay: (opts: Omit<XRayFocusState, 'nonce'>) => void
  patchXRayCache: (modelId: string, patch: Partial<XRayResultCache>) => void
  setStudioSubTab: (sub: StudioSubTab) => void
  setDebuggerView: (view: DebuggerView) => void
  setCommandPaletteOpen: (open: boolean) => void
  setReferenceRunId: (runId: string | null) => void
  setReportSection: (key: string, data: unknown) => void
  setPrompt: (prompt: string) => void
  setCaptureMode: (mode: 'off' | 'summary' | 'selected' | 'full') => void
  setMaxNewTokens: (n: number) => void
  setPromptMode: (mode: 'auto' | 'chat' | 'raw') => void
  setLeftPaneOpen: (open: boolean) => void
  toggleCaptureNode: (nodeId: string) => void
  toggleBlockCollapse: (blockId: string) => void
  setAllBlocksCollapsed: (collapsed: boolean) => void
  toggleDisabledTarget: (targetId: string) => void
  clearDisabledTargets: () => void
  toggleBlockBreakpoints: (blockId: string) => void
  toggleBreakpoint: (nodeId: string, minL2?: number | null) => void
  setBreakpointThreshold: (nodeId: string, minL2: number | null) => void
  updateBreakpoint: (nodeId: string, patch: Partial<BreakpointSpec>) => void
  selectNode: (nodeId: string) => void
  pinPosition: (pos: number) => void
  scrubToSeq: (seq: number) => void
  returnToLive: () => void
  setBranchDrawerOpen: (open: boolean) => void
  setActiveBranchId: (branchId: string | null) => void
  setActiveDeltaBranchId: (branchId: string | null) => void
  setGraphDiffMap: (map: Record<string, number>) => void
  setDraftBranch: (draft: DraftBranch | null) => void
  setSteeringVectorId: (id: string | null) => void
  setSteeringAlpha: (alpha: number) => void
  setSteeringMode: (mode: 'ablate' | 'add') => void
  setSteeringScope: (scope: 'all' | 'late' | 'calib') => void
  setSteeringSurgery: (surgery: 'standard' | 'norm_preserving') => void
  setSteeringUseSubspace: (use: boolean) => void
  clearSteering: () => void
  calibrateSteeringDirection: (payload: {
    promptsA: string[]
    promptsB: string[]
    promptsProtect?: string[]
    layer: number | null
    method?: 'mean_diff' | 'svd' | 'biprojected'
    rank?: number
  }) => Promise<SteeringVectorMeta | null>
  exportActiveHFModel: () => Promise<HFExportResponse | null>
  cacheSlice: (key: string, data: SnapshotSliceResponse) => void
  clearError: () => void

  init: () => Promise<void>
  refreshModels: () => Promise<void>
  importInboxCandidate: (candidateId: string) => Promise<void>
  browseAndLoadModel: () => Promise<void>
  selectModel: (modelId: string) => Promise<void>
  startRun: (overrides?: { prompt?: string; capture?: 'off' | 'summary' | 'selected' | 'full'; branchId?: string | null }) => Promise<string | null>
  controlActiveRun: (action: 'pause' | 'into' | 'over' | 'continue' | 'cancel') => Promise<void>
  loadRunOffline: (runId: string) => Promise<void>
  replayRun: (runId: string) => Promise<void>
  submitBranch: (payload: DraftBranch) => Promise<BranchRecord | null>
  saveReadyBranch: (branchId: string) => Promise<ModelSummary | null>
  rollbackToModel: (modelId: string) => Promise<void>
  cancelAndReplayInBranch: (draft: DraftBranch) => Promise<void>
}

let activeStreamStop: (() => void) | null = null
let cmdCounter = 0

function nextCommandId(prefix: string): string {
  cmdCounter += 1
  return `${prefix}-${Date.now()}-${cmdCounter}`
}

function nowStamp(): string {
  return new Date().toLocaleTimeString()
}

export const useDebuggerStore = create<StoreState>((set, get) => ({
  bootstrapped: false,
  importingModel: false,
  activeTab: 'debugger',
  xrayFocus: null,
  xrayCache: {},
  studioSubTab: 'investigator',
  debuggerView: 'graph',
  commandPaletteOpen: false,
  referenceRunId: null,
  reportSections: {},
  connectionState: 'disconnected',
  models: [],
  inbox: [],
  datasets: [],
  runs: [],
  branches: [],
  steeringVectors: [],
  calibratingSteering: false,
  exportingModel: false,
  lastExport: null,
  steeringVectorId: null,
  steeringAlpha: 0,
  steeringMode: 'ablate',
  steeringScope: 'all',
  steeringSurgery: 'standard',
  steeringUseSubspace: false,
  selectedModelId: null,
  modelGraph: null,
  collapsedBlocks: {},
  disabledTargets: {},
  leftPaneOpen: true,
  breakpoints: {},
  captureMode: 'summary',
  maxNewTokens: 1,
  promptMode: 'auto',
  selectedCaptureNodes: [],
  prompt: '',
  activeBranchId: null,
  activeDeltaBranchId: null,
  graphDiffMap: {},
  branchDrawerOpen: false,
  draftBranch: null,
  session: null,
  sliceCache: {},
  auditLog: [],
  lastError: null,

  setActiveTab: (activeTab) => set({ activeTab }),
  openInXRay: (opts) => set({ activeTab: 'xray', xrayFocus: { ...opts, nonce: Date.now() } }),
  patchXRayCache: (modelId, patch) =>
    set((s) => ({
      xrayCache: {
        ...s.xrayCache,
        [modelId]: { ...(s.xrayCache[modelId] ?? {}), ...patch },
      },
    })),
  setStudioSubTab: (studioSubTab) => set({ studioSubTab }),
  setDebuggerView: (debuggerView) => set({ debuggerView }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setReferenceRunId: (referenceRunId) => set({ referenceRunId }),
  setReportSection: (key, data) => set((s) => ({ reportSections: { ...s.reportSections, [key]: data } })),
  setPrompt: (prompt) => set({ prompt }),
  setCaptureMode: (captureMode) => set({ captureMode }),
  setMaxNewTokens: (maxNewTokens) => set({ maxNewTokens }),
  setPromptMode: (promptMode) => set({ promptMode }),
  setLeftPaneOpen: (leftPaneOpen) => set({ leftPaneOpen }),
  toggleCaptureNode: (nodeId) =>
    set((s) => {
      const exists = s.selectedCaptureNodes.includes(nodeId)
      return {
        selectedCaptureNodes: exists
          ? s.selectedCaptureNodes.filter((n) => n !== nodeId)
          : [...s.selectedCaptureNodes, nodeId],
      }
    }),
  toggleBlockCollapse: (blockId) =>
    set((s) => ({
      collapsedBlocks: { ...s.collapsedBlocks, [blockId]: !s.collapsedBlocks[blockId] },
    })),
  setAllBlocksCollapsed: (collapsed) =>
    set((s) => {
      if (!s.modelGraph) return s
      const next: Record<string, boolean> = {}
      if (collapsed) {
        for (const n of s.modelGraph.nodes) {
          if (n.parent) next[n.parent] = true
        }
      }
      return { collapsedBlocks: next }
    }),
  toggleDisabledTarget: (targetId) =>
    set((s) => {
      const next = { ...s.disabledTargets }
      const branchMatch = /^(blocks\.\d+)\.(attn_branch|mlp_branch)$/.exec(targetId)
      if (/^blocks\.\d+$/.test(targetId)) {
        const turningOn = isBlockFullyDisabled(next, targetId)
        for (const key of Object.keys(next)) {
          if (key === targetId || key.startsWith(`${targetId}.`)) {
            delete next[key]
          }
        }
        if (!turningOn) {
          next[targetId] = true
        }
        return { disabledTargets: next }
      }
      if (branchMatch) {
        const [, blockId, branchKind] = branchMatch
        const otherKey = `${blockId}.${branchKind === 'attn_branch' ? 'mlp_branch' : 'attn_branch'}`
        const subSuffixes = branchKind === 'attn_branch' ? ATTN_SUFFIXES : MLP_SUFFIXES
        if (next[blockId]) {
          delete next[blockId]
          next[otherKey] = true
          return { disabledTargets: next }
        }
        if (next[targetId]) {
          delete next[targetId]
        } else {
          for (const suf of subSuffixes) delete next[`${blockId}.${suf}`]
          next[targetId] = true
        }
        if (next[`${blockId}.attn_branch`] && next[`${blockId}.mlp_branch`]) {
          delete next[`${blockId}.attn_branch`]
          delete next[`${blockId}.mlp_branch`]
          next[blockId] = true
        }
        return { disabledTargets: next }
      }
      if (isNodeEffectivelyDisabled(next, targetId)) {
        const blockMatch = /^(blocks\.\d+)\.([^.]+)$/.exec(targetId)
        if (blockMatch) {
          const [, blockId, suffix] = blockMatch
          if (next[blockId]) {
            delete next[blockId]
            if (ATTN_SUFFIXES.has(suffix)) {
              next[`${blockId}.mlp_branch`] = true
              for (const sfx of ATTN_SUFFIXES) {
                if (sfx !== suffix) next[`${blockId}.${sfx}`] = true
              }
            } else if (MLP_SUFFIXES.has(suffix)) {
              next[`${blockId}.attn_branch`] = true
              for (const sfx of MLP_SUFFIXES) {
                if (sfx !== suffix) next[`${blockId}.${sfx}`] = true
              }
            }
            return { disabledTargets: next }
          }
          if (ATTN_SUFFIXES.has(suffix) && next[`${blockId}.attn_branch`]) {
            delete next[`${blockId}.attn_branch`]
            for (const sfx of ATTN_SUFFIXES) {
              if (sfx !== suffix) next[`${blockId}.${sfx}`] = true
            }
            return { disabledTargets: next }
          }
          if (MLP_SUFFIXES.has(suffix) && next[`${blockId}.mlp_branch`]) {
            delete next[`${blockId}.mlp_branch`]
            for (const sfx of MLP_SUFFIXES) {
              if (sfx !== suffix) next[`${blockId}.${sfx}`] = true
            }
            return { disabledTargets: next }
          }
        }
        delete next[targetId]
      } else {
        next[targetId] = true
      }
      return { disabledTargets: next }
    }),
  clearDisabledTargets: () => set({ disabledTargets: {} }),
  toggleBlockBreakpoints: (blockId) =>
    set((s) => {
      if (!s.modelGraph) return s
      const childIds = s.modelGraph.nodes.filter((n) => n.parent === blockId).map((n) => n.id)
      const allActive = childIds.length > 0 && childIds.every((id) => Boolean(s.breakpoints[id]))
      const next = { ...s.breakpoints }
      if (allActive) {
        for (const id of childIds) delete next[id]
      } else {
        for (const id of childIds) {
          if (!next[id]) next[id] = { node: id, min_l2: null }
        }
      }
      return { breakpoints: next }
    }),
  toggleBreakpoint: (nodeId, minL2) =>
    set((s) => {
      const next = { ...s.breakpoints }
      if (next[nodeId]) {
        delete next[nodeId]
      } else {
        next[nodeId] = { node: nodeId, min_l2: minL2 ?? null }
      }
      return { breakpoints: next }
    }),
  setBreakpointThreshold: (nodeId, minL2) =>
    set((s) => {
      if (!s.breakpoints[nodeId]) return s
      return {
        breakpoints: { ...s.breakpoints, [nodeId]: { ...s.breakpoints[nodeId], min_l2: minL2 } },
      }
    }),
  updateBreakpoint: (nodeId, patch) =>
    set((s) => {
      if (!s.breakpoints[nodeId]) return s
      return {
        breakpoints: { ...s.breakpoints, [nodeId]: { ...s.breakpoints[nodeId], ...patch, node: nodeId } },
      }
    }),
  selectNode: (nodeId) =>
    set((s) => {
      if (!s.session) return s
      return { session: { ...s.session, selectedNode: nodeId } }
    }),
  pinPosition: (pos) =>
    set((s) => {
      if (!s.session) return s
      return { session: { ...s.session, pinnedPosition: pos } }
    }),
  scrubToSeq: (seq) =>
    set((s) => {
      if (!s.session) return s
      const targetEv = s.session.events.find((e) => e.seq === seq)
      const selectedNode =
        targetEv && typeof targetEv.data.node === 'string'
          ? targetEv.data.node
          : s.session.selectedNode
      return {
        session: {
          ...s.session,
          live: false,
          selectedSeq: seq,
          selectedNode,
        },
      }
    }),
  returnToLive: () =>
    set((s) => {
      if (!s.session) return s
      const lastBoundary = [...s.session.events]
        .reverse()
        .find((e) => e.kind === 'paused' || e.kind === 'boundary')
      return {
        session: {
          ...s.session,
          live: true,
          selectedSeq: lastBoundary?.seq ?? s.session.lastSeq,
          selectedNode:
            s.session.pausedNode ??
            (lastBoundary && typeof lastBoundary.data.node === 'string'
              ? lastBoundary.data.node
              : s.session.selectedNode),
        },
      }
    }),
  setBranchDrawerOpen: (branchDrawerOpen) => set({ branchDrawerOpen }),
  setActiveBranchId: (activeBranchId) => set({ activeBranchId }),
  setActiveDeltaBranchId: (activeDeltaBranchId) => set({ activeDeltaBranchId }),
  setGraphDiffMap: (graphDiffMap) => set({ graphDiffMap }),
  setDraftBranch: (draftBranch) => set({ draftBranch }),
  setSteeringVectorId: (steeringVectorId) => set({ steeringVectorId }),
  setSteeringAlpha: (steeringAlpha) => set({ steeringAlpha }),
  setSteeringMode: (steeringMode) => set({ steeringMode }),
  setSteeringScope: (steeringScope) => set({ steeringScope }),
  setSteeringSurgery: (steeringSurgery) => set({ steeringSurgery }),
  setSteeringUseSubspace: (steeringUseSubspace) => set({ steeringUseSubspace }),
  clearSteering: () => set({ steeringAlpha: 0 }),
  cacheSlice: (key, data) => set((s) => ({ sliceCache: { ...s.sliceCache, [key]: data } })),
  clearError: () => set({ lastError: null }),

  init: async () => {
    try {
      await bootstrapSession()
      const [models, inbox, datasets, runs, branches] = await Promise.all([
        fetchModels(),
        fetchInbox(),
        fetchDatasets(),
        fetchRuns(),
        fetchBranches(),
      ])
      const defaultModel = models.find((m) => m.name === 'R') ?? models[0] ?? null
      const defaultPrompt =
        datasets[0]?.samples?.find((smp) => smp.group === 'amber')?.prompt ??
        datasets[0]?.samples?.[0]?.prompt ??
        ''
      let modelGraph: ModelGraph | null = null
      let steeringVectors: SteeringVectorMeta[] = []
      const collapsedBlocks: Record<string, boolean> = {}
      if (defaultModel) {
        ;[modelGraph, steeringVectors] = await Promise.all([
          fetchModelGraph(defaultModel.id),
          fetchSteeringVectors(defaultModel.id),
        ])
        const blockIds = Array.from(
          new Set(modelGraph.nodes.map((n) => n.parent).filter((p): p is string => Boolean(p))),
        )
        if (blockIds.length > 6) {
          for (let i = 2; i < blockIds.length; i += 1) collapsedBlocks[blockIds[i]] = true
        }
      }
      set({
        bootstrapped: true,
        models,
        inbox,
        datasets,
        runs,
        branches,
        steeringVectors,
        steeringVectorId: steeringVectors[0]?.vector_id ?? null,
        steeringAlpha: 0,
        selectedModelId: defaultModel?.id ?? null,
        modelGraph,
        collapsedBlocks,
        maxNewTokens: defaultModel && defaultModel.architecture !== 'archive-v1' ? 4096 : 1,
        prompt: get().prompt || defaultPrompt,
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to connect to RexDBG backend'
      set({ lastError: msg, bootstrapped: true })
    }
  },

  refreshModels: async () => {
    const [models, inbox, branches] = await Promise.all([fetchModels(), fetchInbox(), fetchBranches()])
    set({ models, inbox, branches })
  },

  importInboxCandidate: async (candidateId) => {
    set({ importingModel: true })
    try {
      const model = await registerModel(candidateId)
      await get().refreshModels()
      await get().selectModel(model.id)
      set((s) => ({
        auditLog: [
          { time: nowStamp(), level: 'info', message: `Registered checkpoint ${model.name} (${model.id.slice(0, 8)})` },
          ...s.auditLog,
        ],
      }))
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to import checkpoint'
      set({ lastError: msg })
    } finally {
      set({ importingModel: false })
    }
  },

  browseAndLoadModel: async () => {
    if (!window.rexdbgDesktop) return
    set({ importingModel: true, lastError: null })
    try {
      const res = await window.rexdbgDesktop.importCheckpointFolder()
      if (res?.error) {
        set({ lastError: res.error })
        return
      }
      if (res?.imported && res.candidateId) {
        await get().refreshModels()
        await get().importInboxCandidate(res.candidateId)
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load model folder'
      set({ lastError: msg })
    } finally {
      set({ importingModel: false })
    }
  },

  selectModel: async (modelId) => {
    try {
      const [modelGraph, steeringVectors] = await Promise.all([
        fetchModelGraph(modelId),
        fetchSteeringVectors(modelId),
      ])
      const blockIds = Array.from(
        new Set(modelGraph.nodes.map((n) => n.parent).filter((p): p is string => Boolean(p))),
      )
      const collapsedBlocks: Record<string, boolean> = {}
      if (blockIds.length > 6) {
        for (let i = 2; i < blockIds.length; i += 1) collapsedBlocks[blockIds[i]] = true
      }
      const targetModel = get().models.find((m) => m.id === modelId)
      const isExternal = Boolean(targetModel && targetModel.architecture !== 'archive-v1')
      // Clear stale node selection, breakpoints, steering, and bypasses on model switch (§10)
      set((s) => ({
        selectedModelId: modelId,
        modelGraph,
        steeringVectors,
        steeringVectorId: steeringVectors[0]?.vector_id ?? null,
        steeringAlpha: 0,
        collapsedBlocks,
        breakpoints: {},
        disabledTargets: {},
        selectedCaptureNodes: [],
        maxNewTokens: isExternal ? 4096 : 1,
        activeBranchId: s.activeBranchId && s.branches.find((b) => b.id === s.activeBranchId)?.parent === modelId
          ? s.activeBranchId
          : null,
        session: s.session ? { ...s.session, selectedNode: undefined } : null,
      }))
    } catch (err) {
      set({ lastError: err instanceof Error ? err.message : 'Failed to load model graph' })
    }
  },

  calibrateSteeringDirection: async ({ promptsA, promptsB, promptsProtect, layer, method, rank }) => {
    const state = get()
    if (!state.selectedModelId) {
      set({ lastError: 'Select a model first.' })
      return null
    }
    set({ calibratingSteering: true, lastError: null })
    try {
      const meta = await calibrateSteering({
        model_id: state.selectedModelId,
        prompts_a: promptsA,
        prompts_b: promptsB,
        prompts_protect: promptsProtect ?? [],
        layer,
        prompt_mode: state.promptMode,
        method: method ?? 'mean_diff',
        rank: rank ?? 1,
      })
      const vectors = await fetchSteeringVectors(state.selectedModelId)
      set((s) => ({
        steeringVectors: vectors.length ? vectors : [meta, ...s.steeringVectors],
        steeringVectorId: meta.vector_id,
        steeringAlpha: 1.0,
        steeringUseSubspace: Boolean(meta.method === 'svd' && (meta.rank ?? 1) > 1),
        auditLog: [
          {
            time: nowStamp(),
            level: 'info',
            message: `Calibrated steering ${meta.vector_id} [${meta.method ?? 'mean_diff'} k=${meta.rank ?? 1}] @ L${meta.layer} (||Δ||=${meta.diff_norm.toFixed(2)}, srank=${(meta.stable_rank ?? 1).toFixed(2)})`,
          },
          ...s.auditLog,
        ],
      }))
      return meta
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Steering calibration failed'
      set((s) => ({
        lastError: msg,
        auditLog: [{ time: nowStamp(), level: 'error', message: msg }, ...s.auditLog],
      }))
      return null
    } finally {
      set({ calibratingSteering: false })
    }
  },

  exportActiveHFModel: async () => {
    const state = get()
    const model = state.models.find((m) => m.id === state.selectedModelId)
    if (!model || model.architecture === 'archive-v1') {
      set({ lastError: 'Select a HuggingFace model first.' })
      return null
    }
    const disabledNodes = Object.keys(state.disabledTargets).filter((k) => state.disabledTargets[k])
    const vecMeta = state.steeringVectors.find((v) => v.vector_id === state.steeringVectorId)
    const steerActive = Boolean(state.steeringVectorId && Math.abs(state.steeringAlpha) >= 1e-9)
    if (!steerActive && disabledNodes.length === 0) {
      set({ lastError: 'Enable Contrast Steering (α ≠ 0) or mute at least one block/branch before exporting.' })
      return null
    }
    if (steerActive && state.steeringMode !== 'ablate') {
      set({ lastError: "Weight export supports 'Project Out (-α)' steering and ON/OFF mutes." })
      return null
    }

    let steeringLayers: number[] | null = null
    if (steerActive && state.steeringScope !== 'all') {
      const total = model.config.layers
      if (state.steeringScope === 'late') {
        const start = Math.floor(total / 2)
        steeringLayers = Array.from({ length: Math.max(1, total - start) }, (_, idx) => start + idx)
      } else if (state.steeringScope === 'calib' && vecMeta) {
        steeringLayers = [vecMeta.layer]
      }
    }

    const baseName = model.name.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'hf-model'
    const tag = steerActive ? `a${state.steeringAlpha.toFixed(1).replace('-', 'neg')}` : 'ablated'
    const suggestedName = `${baseName}-${tag}`

    let outputDir: string | undefined
    if (window.rexdbgDesktop?.selectExportModelFolder) {
      const picked = await window.rexdbgDesktop.selectExportModelFolder(suggestedName)
      if (!picked?.chosen || !picked.outputDir) return null
      outputDir = picked.outputDir
    }

    set({ exportingModel: true, lastError: null })
    try {
      const res = await exportModifiedHFModel(model.id, {
        name: outputDir ? undefined : suggestedName,
        output_dir: outputDir,
        disabled_nodes: disabledNodes,
        steering:
          steerActive && state.steeringVectorId
            ? {
                vector_id: state.steeringVectorId,
                alpha: state.steeringAlpha,
                mode: state.steeringMode,
                layers: steeringLayers,
                surgery: state.steeringSurgery,
                use_subspace: state.steeringUseSubspace,
              }
            : null,
      })
      set((s) => ({
        lastExport: res,
        auditLog: [
          {
            time: nowStamp(),
            level: 'info',
            message: `Exported modified HF checkpoint (${res.modified_tensors} tensors, ΔL2=${res.total_l2_delta.toFixed(2)}) -> ${res.export_dir}`,
          },
          ...s.auditLog,
        ],
      }))
      await get().refreshModels()
      return res
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'HF checkpoint export failed'
      set((s) => ({
        lastError: msg,
        auditLog: [{ time: nowStamp(), level: 'error', message: msg }, ...s.auditLog],
      }))
      return null
    } finally {
      set({ exportingModel: false })
    }
  },

  startRun: async (overrides) => {
    const state = get()
    const modelId = state.selectedModelId
    if (!modelId) {
      set({ lastError: 'Select a model first.' })
      return null
    }
    const prompt = (overrides?.prompt ?? state.prompt).trim()
    if (!prompt) {
      set({ lastError: 'Enter a prompt before running.' })
      return null
    }
    const capture = overrides?.capture ?? state.captureMode
    const branchId = overrides?.branchId !== undefined ? overrides.branchId : state.activeBranchId
    const breakpoints = capture === 'off' ? [] : Object.values(state.breakpoints)
    const nodes = capture === 'selected' ? state.selectedCaptureNodes : []
    const disabledNodes = Object.keys(state.disabledTargets)
      .filter((k) => state.disabledTargets[k])
      .sort()

    let steeringSpec: SteeringSpec | null = null
    if (state.steeringVectorId && Math.abs(state.steeringAlpha) >= 1e-6) {
      const activeModel = state.models.find((m) => m.id === modelId)
      const totalLayers = activeModel?.config.layers ?? 0
      const activeVec = state.steeringVectors.find((v) => v.vector_id === state.steeringVectorId)
      let layerList: number[] | null = null
      if (state.steeringScope === 'late' && totalLayers > 1) {
        const start = Math.floor(totalLayers / 2)
        layerList = Array.from({ length: totalLayers - start }, (_, idx) => start + idx)
      } else if (state.steeringScope === 'calib' && activeVec) {
        layerList = [activeVec.layer]
      }
      steeringSpec = {
        vector_id: state.steeringVectorId,
        alpha: state.steeringAlpha,
        mode: state.steeringMode,
        layers: layerList,
        surgery: state.steeringSurgery,
        use_subspace: state.steeringUseSubspace,
      }
    }

    try {
      cancelXRayPrefetch()
      const res = await createRun({
        model_id: modelId,
        prompt,
        prompt_mode: state.promptMode,
        capture,
        nodes,
        breakpoints,
        disabled_nodes: disabledNodes,
        steering: steeringSpec,
        max_new_tokens: state.maxNewTokens,
        branch_id: branchId,
        delta_branch_id: state.activeDeltaBranchId || null,
        reference_run_id: state.referenceRunId || null,
      })

      if (activeStreamStop) {
        activeStreamStop()
        activeStreamStop = null
      }

      const initialSession = createInitialSession(res.run_id, 'queued')
      set((s) => ({
        prompt,
        session: initialSession,
        lastError: null,
        auditLog: [
          { time: nowStamp(), level: 'info', message: `Queued run ${res.run_id} (${capture})` },
          ...s.auditLog,
        ],
      }))

      let pendingEvents: TraceEvent[] = []
      let rafId: number | null = null
      const flushEvents = () => {
        if (rafId !== null) {
          cancelAnimationFrame(rafId)
          rafId = null
        }
        if (pendingEvents.length === 0) return
        const batch = pendingEvents
        pendingEvents = []
        set((s) => {
          if (!s.session || s.session.runId !== res.run_id) return s
          const next = reduceTraceEventsBatch(s.session, batch)
          return { session: next }
        })
      }

      const scheduleBackgroundPrefetch = (finishedSession: SessionState) => {
        const st = get()
        const activeModel = st.models.find((m) => m.id === modelId)
        if (!activeModel) return
        const curCache = st.xrayCache[modelId] ?? {}
        if (curCache.autoPrefetch === false) return
        const myToken = ++prefetchToken
        const totalLayers = Math.max(1, activeModel.config.layers ?? 4)
        // Find peak refusal / most active layer from the finished run's boundary estimates
        let peakLayer = Math.max(0, Math.min(totalLayers - 1, Math.round(totalLayers * 0.8)))
        let peakRef = -1
        for (const [nodeId, ns] of Object.entries(finishedSession.nodeStates)) {
          const m = /^blocks\.(\d+)\.(out|res1)$/.exec(nodeId)
          const rp = ns.estimate?.refuse_prob ?? -1
          if (m && rp > peakRef) {
            peakRef = rp
            peakLayer = Number(m[1])
          }
        }
        const priorityLayers = Array.from(
          new Set([
            peakLayer,
            Math.max(0, peakLayer - 1),
            Math.min(totalLayers - 1, peakLayer + 1),
            totalLayers - 1,
            0,
          ]),
        )
        const promptModeNow = st.promptMode
        const isCancelled = () => {
          if (myToken !== prefetchToken) return true
          const ph = get().session?.phase
          return ph === 'queued' || ph === 'running' || ph === 'pausing' || ph === 'cancelling'
        }

        void (async () => {
          // Small breather so completion UI paints first
          await new Promise((r) => setTimeout(r, 180))
          if (isCancelled()) return
          const baseCache = get().xrayCache[modelId] ?? {}
          const nextMap: Record<string, XRayBlockResponse> = { ...(baseCache.blocksByLayer ?? {}) }
          let loadedCount = 0

          if (!baseCache.memData) {
            get().patchXRayCache(modelId, { prefetchStatus: 'Preloading Memory Map…' })
            try {
              const mm = await fetchXRayMemoryMap(modelId)
              if (isCancelled()) return
              get().patchXRayCache(modelId, { memData: mm })
            } catch {
              if (isCancelled()) return
            }
          }

          for (const lyr of priorityLayers) {
            if (isCancelled()) return
            const key = xrayBlockCacheKey(prompt, lyr, null)
            if (nextMap[key]) {
              loadedCount += 1
              continue
            }
            get().patchXRayCache(modelId, {
              prefetchStatus: `Preloading Block ${lyr} (${loadedCount + 1}/${priorityLayers.length})…`,
            })
            try {
              const bRes = await runXRayBlock({
                model_id: modelId,
                prompt,
                layer: lyr,
                position: null,
                prompt_mode: promptModeNow,
                neuron_patches: [],
                head_patches: [],
                resid_patches: [],
                neuron_sort: 'abs_logit',
                neuron_filter: '',
                neuron_offset: 0,
                neuron_limit: 64,
                resid_sort: 'abs_delta',
                resid_offset: 0,
                resid_limit: 64,
              })
              if (isCancelled()) return
              nextMap[key] = bRes
              loadedCount += 1
              const existing = get().xrayCache[modelId] ?? {}
              const shouldSeed = lyr === peakLayer && existing.prefetchedPrompt !== prompt
              get().patchXRayCache(modelId, {
                blocksByLayer: { ...(existing.blocksByLayer ?? {}), [key]: bRes },
                ...(shouldSeed
                  ? {
                      prompt,
                      layer: peakLayer,
                      position: null,
                      blockData: bRes,
                      prefetchedPrompt: prompt,
                      hexNode: `blocks.${peakLayer}.mlp`,
                    }
                  : {}),
                prefetchStatus: `Ready: ${loadedCount}/${priorityLayers.length} key blocks cached`,
              })
            } catch {
              // Quietly yield if worker is busy or prompt is incompatible with synthetic vocab
              if (isCancelled()) return
              break
            }
            await new Promise((r) => setTimeout(r, 90))
          }

          if (!isCancelled()) {
            try {
              const hex = await runXRayHexDump({
                model_id: modelId,
                prompt,
                node_id: `blocks.${peakLayer}.mlp`,
                position: null,
                offset: 0,
                count: 64,
                sort_mode: 'addr',
                prompt_mode: promptModeNow,
              })
              if (!isCancelled()) {
                get().patchXRayCache(modelId, {
                  hexData: hex,
                  hexNode: `blocks.${peakLayer}.mlp`,
                  prefetchStatus: `Ready: ${loadedCount} blocks + MemMap + Hex`,
                })
              }
            } catch {
              // ignore silent hex prefetch failures
            }
          }
        })()
      }

      activeStreamStop = connectRunStream(
        res.run_id,
        () => get().session?.lastSeq ?? 0,
        {
          onConnectionChange: (connectionState) => set({ connectionState }),
          onEvent: (ev: TraceEvent) => {
            pendingEvents.push(ev)
            const isUrgent =
              ev.kind === 'paused' ||
              ev.kind === 'complete' ||
              ev.kind === 'cancelled' ||
              ev.kind === 'failed'
            if (isUrgent) {
              flushEvents()
              if (ev.kind === 'complete' || ev.kind === 'cancelled' || ev.kind === 'failed') {
                if (activeStreamStop) {
                  activeStreamStop()
                  activeStreamStop = null
                }
                void fetchRuns().then((runs) => set({ runs }))
                if (ev.kind === 'complete') {
                  const finished = get().session
                  if (finished) scheduleBackgroundPrefetch(finished)
                }
              }
            } else if (rafId === null) {
              rafId = requestAnimationFrame(flushEvents)
            }
          },
        },
      )
      return res.run_id
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Run rejected'
      set((s) => ({
        lastError: msg,
        auditLog: [{ time: nowStamp(), level: 'error', message: msg }, ...s.auditLog],
      }))
      return null
    }
  },

  controlActiveRun: async (action) => {
    const session = get().session
    if (!session) return
    try {
      await sendControl(session.runId, {
        command_id: nextCommandId(action),
        action,
        pause_id: action === 'pause' ? null : (session.pauseId ?? null),
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Control command failed'
      set((s) => ({
        lastError: msg,
        auditLog: [{ time: nowStamp(), level: 'error', message: msg }, ...s.auditLog],
      }))
    }
  },

  loadRunOffline: async (runId) => {
    if (activeStreamStop) {
      activeStreamStop()
      activeStreamStop = null
    }
    try {
      const run = await fetchRun(runId)
      let allEvents: TraceEvent[] = []
      let after = 0
      while (true) {
        const page = await fetchRunEvents(runId, after, 500)
        allEvents = [...allEvents, ...page]
        if (page.length < 500) break
        after = page[page.length - 1].seq
      }
      let session = createInitialSession(runId, run.state)
      for (const ev of allEvents) {
        session = reduceTraceEvent(session, ev)
      }
      session = {
        ...session,
        phase: run.state,
        live: true,
        selectedSeq: session.lastSeq,
      }
      if (run.model && run.model !== get().selectedModelId) {
        await get().selectModel(run.model)
      }
      const disabledMap: Record<string, boolean> = {}
      for (const d of run.request?.disabled_nodes ?? []) {
        disabledMap[d] = true
      }
      set({
        session,
        disabledTargets: disabledMap,
        prompt: run.request?.prompt ?? get().prompt,
        connectionState: 'disconnected',
      })
    } catch (err) {
      set({ lastError: err instanceof Error ? err.message : 'Failed to load run' })
    }
  },

  replayRun: async (runId) => {
    try {
      const run = await fetchRun(runId)
      if (run.model !== get().selectedModelId) {
        await get().selectModel(run.model)
      }
      const bps: Record<string, BreakpointSpec> = {}
      for (const bp of run.request?.breakpoints ?? []) {
        bps[bp.node] = bp
      }
      const disabledMap: Record<string, boolean> = {}
      for (const d of run.request?.disabled_nodes ?? []) {
        disabledMap[d] = true
      }
      const reqSteer = run.request?.steering
      set({
        breakpoints: bps,
        disabledTargets: disabledMap,
        captureMode: run.request?.capture ?? 'summary',
        selectedCaptureNodes: run.request?.nodes ?? [],
        activeBranchId: run.request?.branch_id ?? null,
        steeringVectorId: reqSteer?.vector_id ?? get().steeringVectorId,
        steeringAlpha: reqSteer ? reqSteer.alpha : 0,
        steeringMode: reqSteer?.mode ?? get().steeringMode,
      })
      await get().startRun({
        prompt: run.request?.prompt,
        capture: run.request?.capture,
        branchId: run.request?.branch_id ?? null,
      })
    } catch (err) {
      set({ lastError: err instanceof Error ? err.message : 'Replay failed' })
    }
  },

  submitBranch: async (payload) => {
    try {
      const created = await createBranch({
        parent: payload.parent,
        reference: payload.reference,
        operation: payload.operation,
        block: payload.operation === 'archive_full' ? null : payload.block,
        alpha: payload.operation === 'archive_restore' ? payload.alpha : 1.0,
        preview_prompt: payload.preview_prompt || null,
      })
      let info = await fetchBranch(created.branch_id)
      const deadline = Date.now() + 15000
      while (info.state !== 'ready' && info.state !== 'failed' && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100))
        info = await fetchBranch(created.branch_id)
      }
      const branches = await fetchBranches()
      set((s) => ({
        branches,
        activeBranchId: info.state === 'ready' ? info.id : s.activeBranchId,
        lastError: info.state === 'failed' ? info.diff?.error ?? 'Branch build failed' : null,
        auditLog: [
          {
            time: nowStamp(),
            level: info.state === 'ready' ? 'info' : 'error',
            message: `Branch ${info.id} (${payload.operation}): ${info.state}`,
          },
          ...s.auditLog,
        ],
      }))
      return info
    } catch (err) {
      set({ lastError: err instanceof Error ? err.message : 'Failed to create branch' })
      return null
    }
  },

  saveReadyBranch: async (branchId) => {
    const branch = get().branches.find((b) => b.id === branchId)
    if (!branch || !branch.diff?.preview_digest) {
      set({ lastError: 'Branch has no preview digest to save.' })
      return null
    }
    try {
      const saved = await saveBranch(branchId, {
        expected_parent: branch.parent,
        preview_digest: branch.diff.preview_digest,
      })
      await get().refreshModels()
      await get().selectModel(saved.model_id)
      const model = get().models.find((m) => m.id === saved.model_id) ?? null
      set((s) => ({
        activeBranchId: null,
        auditLog: [
          {
            time: nowStamp(),
            level: 'info',
            message: `Saved branch ${branchId} as immutable checkpoint ${saved.model_id.slice(0, 8)}`,
          },
          ...s.auditLog,
        ],
      }))
      return model
    } catch (err) {
      set({ lastError: err instanceof Error ? err.message : 'Failed to save branch' })
      return null
    }
  },

  rollbackToModel: async (modelId) => {
    set({ activeBranchId: null })
    await get().selectModel(modelId)
    if (get().prompt.trim()) {
      await get().startRun({ branchId: null })
    }
  },

  cancelAndReplayInBranch: async (draft) => {
    const session = get().session
    if (session && ['queued', 'running', 'pausing', 'paused'].includes(session.phase)) {
      await get().controlActiveRun('cancel')
      const deadline = Date.now() + 8000
      while (Date.now() < deadline) {
        const current = await fetchRun(session.runId)
        if (['cancelled', 'complete', 'failed'].includes(current.state)) {
          break
        }
        await new Promise((r) => setTimeout(r, 80))
      }
    }
    const branch = await get().submitBranch(draft)
    if (branch && branch.state === 'ready') {
      set({ branchDrawerOpen: false, draftBranch: null })
      await get().startRun({ prompt: draft.preview_prompt || get().prompt, branchId: branch.id })
    }
  },
}))

export { reconstructAtSeq }
