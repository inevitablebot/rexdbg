import type {
  GenerationStepTrace,
  NodeRuntimeState,
  Phase,
  PredictionSummary,
  SessionState,
  SteeringSpec,
  TensorStats,
  TraceEvent,
} from '../api/types'

export const MAX_IN_MEMORY_EVENTS = 2400

export function createInitialSession(runId: string, initialPhase: Phase = 'queued'): SessionState {
  return {
    runId,
    lastSeq: 0,
    phase: initialPhase,
    live: true,
    tokens: [],
    tokenIds: [],
    nodeStates: {},
    events: [],
    skippedCaptures: [],
  }
}

export function reduceTraceEvent(state: SessionState, event: TraceEvent): SessionState {
  // Ignore events belonging to a previous or unrelated run ID
  if (!state.runId || event.run_id !== state.runId) {
    return state
  }
  // Discard duplicates or already-applied events
  if (event.seq <= state.lastSeq) {
    return state
  }
  // Stop applying updates on sequence gap so caller can fetch missing backlog
  if (event.seq > state.lastSeq + 1) {
    return {
      ...state,
      gapFromSeq: state.lastSeq,
    }
  }

  const nextEvents =
    state.events.length >= MAX_IN_MEMORY_EVENTS
      ? [...state.events.slice(state.events.length - MAX_IN_MEMORY_EVENTS + 1), event]
      : [...state.events, event]

  let nextPhase: Phase = state.phase
  let pauseId = state.pauseId
  let pausedNode = state.pausedNode
  let selectedNode = state.selectedNode
  let selectedSeq = state.selectedSeq
  let tokens = state.tokens
  let tokenIds = state.tokenIds
  let pinnedPosition = state.pinnedPosition
  let streamingOutput = state.streamingOutput
  let completeResult = state.completeResult
  let errorInfo = state.errorInfo
  const nodeStates = { ...state.nodeStates }
  let skippedCaptures = state.skippedCaptures

  const data = event.data

  switch (event.kind) {
    case 'queued': {
      nextPhase = 'queued'
      break
    }
    case 'running': {
      nextPhase = 'running'
      pauseId = undefined
      pausedNode = undefined
      if (Array.isArray(data.tokens)) {
        tokens = data.tokens.map(String)
      }
      if (Array.isArray(data.token_ids)) {
        tokenIds = data.token_ids.map(Number)
      }
      if (typeof data.position === 'number' && pinnedPosition === undefined) {
        pinnedPosition = data.position
      }
      break
    }
    case 'pausing': {
      nextPhase = 'pausing'
      break
    }
    case 'cancelling': {
      nextPhase = 'cancelling'
      break
    }
    case 'boundary': {
      const node = String(data.node ?? '')
      if (node) {
        const prev = nodeStates[node]
        const edited = Boolean(data.edited)
        const bypassed = Boolean(data.bypassed)
        const bypassedStage =
          data.bypassed_stage === 'block' || data.bypassed_stage === 'attn' || data.bypassed_stage === 'mlp'
            ? data.bypassed_stage
            : undefined
        const nextNode: NodeRuntimeState = {
          node,
          seq: event.seq,
          status: bypassed ? 'bypassed' : edited ? 'edited' : 'executed',
          stats: (data.stats as TensorStats | undefined) ?? prev?.stats,
          originalStats: (data.original_stats as TensorStats | undefined) ?? prev?.originalStats,
          snapshotId: typeof data.snapshot_id === 'string' ? data.snapshot_id : prev?.snapshotId,
          estimate: (data.estimate as PredictionSummary | undefined) ?? prev?.estimate,
          edited,
          bypassed,
          bypassedStage,
          position: typeof data.position === 'number' ? data.position : prev?.position,
          shape: Array.isArray(data.shape) ? (data.shape as number[]) : prev?.shape,
        }
        nodeStates[node] = nextNode
        if (state.live) {
          selectedNode = node
          selectedSeq = event.seq
        }
      }
      break
    }
    case 'capture_skipped': {
      const node = String(data.node ?? '')
      const reason = String(data.reason ?? 'BUDGET')
      skippedCaptures = [...skippedCaptures, { seq: event.seq, node, reason }]
      if (node && nodeStates[node]) {
        nodeStates[node] = { ...nodeStates[node], status: 'skipped' }
      }
      break
    }
    case 'token': {
      nextPhase = 'running'
      streamingOutput = {
        text: typeof data.generated_text === 'string' ? data.generated_text : '',
        generatedTokens: Number(data.generated_tokens ?? 1),
        maxNewTokens: Number(data.max_new_tokens ?? 1),
        promptModeUsed:
          data.prompt_mode_used === 'chat' || data.prompt_mode_used === 'raw'
            ? data.prompt_mode_used
            : undefined,
      }
      break
    }
    case 'paused': {
      nextPhase = 'paused'
      pauseId = typeof data.pause_id === 'string' ? data.pause_id : undefined
      const node = typeof data.node === 'string' ? data.node : undefined
      pausedNode = node
      if (node) {
        const prev = nodeStates[node]
        const bypassed = Boolean(data.bypassed) || prev?.bypassed
        const bypassedStage =
          data.bypassed_stage === 'block' || data.bypassed_stage === 'attn' || data.bypassed_stage === 'mlp'
            ? data.bypassed_stage
            : prev?.bypassedStage
        nodeStates[node] = {
          ...(prev ?? { node, seq: event.seq, status: 'paused' }),
          seq: event.seq,
          status: 'paused',
          bypassed,
          bypassedStage,
          snapshotId: typeof data.snapshot_id === 'string' ? data.snapshot_id : prev?.snapshotId,
          estimate: (data.estimate as PredictionSummary | undefined) ?? prev?.estimate,
          position: typeof data.position === 'number' ? data.position : prev?.position,
          shape: Array.isArray(data.shape) ? (data.shape as number[]) : prev?.shape,
        }
        if (state.live) {
          selectedNode = node
          selectedSeq = event.seq
        }
      }
      break
    }
    case 'complete': {
      nextPhase = 'complete'
      pauseId = undefined
      pausedNode = undefined
      streamingOutput = undefined
      if (Array.isArray(data.tokens)) {
        tokens = data.tokens.map(String)
      }
      if (Array.isArray(data.token_ids)) {
        tokenIds = data.token_ids.map(Number)
      }
      if (typeof data.position === 'number' && pinnedPosition === undefined) {
        pinnedPosition = data.position
      }
      completeResult = {
        predicted: Number(data.predicted ?? data.predicted_token_id ?? 0),
        decoded: String(data.decoded ?? data.predicted_token ?? ''),
        generated_text: typeof data.generated_text === 'string' ? data.generated_text : undefined,
        generated_tokens: typeof data.generated_tokens === 'number' ? data.generated_tokens : undefined,
        generated_trace: Array.isArray(data.generated_trace)
          ? (data.generated_trace as GenerationStepTrace[])
          : undefined,
        stop_reason:
          data.stop_reason === 'eos' || data.stop_reason === 'length' || data.stop_reason === 'single'
            ? data.stop_reason
            : undefined,
        prompt_mode_used:
          data.prompt_mode_used === 'chat' || data.prompt_mode_used === 'raw'
            ? data.prompt_mode_used
            : undefined,
        formatted_prompt: typeof data.formatted_prompt === 'string' ? data.formatted_prompt : undefined,
        latency_ms: typeof data.latency_ms === 'number' ? data.latency_ms : undefined,
        original_predicted: typeof data.original_predicted === 'number' ? data.original_predicted : undefined,
        original_decoded: typeof data.original_decoded === 'string' ? data.original_decoded : undefined,
        branch_id: typeof data.branch_id === 'string' ? data.branch_id : undefined,
        disabled_nodes: Array.isArray(data.disabled_nodes) ? data.disabled_nodes.map(String) : undefined,
        steering: (data.steering as SteeringSpec | undefined) ?? undefined,
        distribution: data.distribution as PredictionSummary | undefined,
      }
      break
    }
    case 'cancelled': {
      nextPhase = 'cancelled'
      pauseId = undefined
      pausedNode = undefined
      streamingOutput = undefined
      if (data.reason === 'PAUSE_TIMEOUT') {
        errorInfo = { code: 'PAUSE_TIMEOUT', message: 'Run cancelled after pause timeout.' }
      }
      break
    }
    case 'failed': {
      nextPhase = 'failed'
      pauseId = undefined
      pausedNode = undefined
      streamingOutput = undefined
      errorInfo = {
        code: typeof data.code === 'string' ? data.code : 'FAILED',
        message: typeof data.message === 'string' ? data.message : 'Worker execution failed.',
      }
      break
    }
  }

  return {
    ...state,
    lastSeq: event.seq,
    phase: nextPhase,
    pauseId,
    pausedNode,
    selectedNode,
    selectedSeq,
    tokens,
    tokenIds,
    pinnedPosition,
    nodeStates,
    events: nextEvents,
    skippedCaptures,
    streamingOutput,
    completeResult,
    errorInfo,
    gapFromSeq: undefined,
  }
}

export function reduceTraceEventsBatch(state: SessionState, batch: TraceEvent[]): SessionState {
  if (batch.length === 0) return state
  let next = state
  // Fast single-clone path for bursts of boundary/token events
  const eventsCopy = state.events.slice()
  const nodeStatesCopy = { ...state.nodeStates }
  let mutated = false
  for (let i = 0; i < batch.length; i += 1) {
    const event = batch[i]
    if (!next.runId || event.run_id !== next.runId) continue
    if (event.seq <= next.lastSeq) continue
    if (event.seq > next.lastSeq + 1) {
      return { ...next, events: eventsCopy, nodeStates: nodeStatesCopy, gapFromSeq: next.lastSeq }
    }
    if (event.kind !== 'boundary' && event.kind !== 'token') {
      // Flush accumulated fast state before handling lifecycle/pause/terminal event via canonical reducer
      const synced = mutated ? { ...next, events: eventsCopy, nodeStates: nodeStatesCopy } : next
      next = reduceTraceEvent(synced, event)
      eventsCopy.length = 0
      eventsCopy.push(...next.events)
      for (const k of Object.keys(nodeStatesCopy)) delete nodeStatesCopy[k]
      Object.assign(nodeStatesCopy, next.nodeStates)
      mutated = false
      continue
    }
    mutated = true
    if (eventsCopy.length >= MAX_IN_MEMORY_EVENTS) {
      eventsCopy.shift()
    }
    eventsCopy.push(event)
    const data = event.data
    if (event.kind === 'boundary') {
      const node = String(data.node ?? '')
      if (node) {
        const prev = nodeStatesCopy[node]
        const edited = Boolean(data.edited)
        const bypassed = Boolean(data.bypassed)
        const bypassedStage =
          data.bypassed_stage === 'block' || data.bypassed_stage === 'attn' || data.bypassed_stage === 'mlp'
            ? data.bypassed_stage
            : undefined
        nodeStatesCopy[node] = {
          node,
          seq: event.seq,
          status: bypassed ? 'bypassed' : edited ? 'edited' : 'executed',
          stats: (data.stats as TensorStats | undefined) ?? prev?.stats,
          originalStats: (data.original_stats as TensorStats | undefined) ?? prev?.originalStats,
          snapshotId: typeof data.snapshot_id === 'string' ? data.snapshot_id : prev?.snapshotId,
          estimate: (data.estimate as PredictionSummary | undefined) ?? prev?.estimate,
          edited,
          bypassed,
          bypassedStage,
          position: typeof data.position === 'number' ? data.position : prev?.position,
          shape: Array.isArray(data.shape) ? (data.shape as number[]) : prev?.shape,
        }
        if (next.live) {
          next = { ...next, lastSeq: event.seq, selectedNode: node, selectedSeq: event.seq, gapFromSeq: undefined }
        } else {
          next = { ...next, lastSeq: event.seq, gapFromSeq: undefined }
        }
      } else {
        next = { ...next, lastSeq: event.seq, gapFromSeq: undefined }
      }
    } else if (event.kind === 'token') {
      next = {
        ...next,
        lastSeq: event.seq,
        phase: 'running',
        gapFromSeq: undefined,
        streamingOutput: {
          text: typeof data.generated_text === 'string' ? data.generated_text : '',
          generatedTokens: Number(data.generated_tokens ?? 1),
          maxNewTokens: Number(data.max_new_tokens ?? 1),
          promptModeUsed:
            data.prompt_mode_used === 'chat' || data.prompt_mode_used === 'raw'
              ? data.prompt_mode_used
              : undefined,
        },
      }
    }
  }
  return mutated ? { ...next, events: eventsCopy, nodeStates: nodeStatesCopy } : next
}

export function reconstructAtSeq(events: TraceEvent[], targetSeq: number): Record<string, NodeRuntimeState> {
  const map: Record<string, NodeRuntimeState> = {}
  for (const ev of events) {
    if (ev.seq > targetSeq) break
    if (ev.kind === 'boundary') {
      const node = String(ev.data.node ?? '')
      if (!node) continue
      const edited = Boolean(ev.data.edited)
      const bypassed = Boolean(ev.data.bypassed)
      const bypassedStage =
        ev.data.bypassed_stage === 'block' || ev.data.bypassed_stage === 'attn' || ev.data.bypassed_stage === 'mlp'
          ? ev.data.bypassed_stage
          : undefined
      map[node] = {
        node,
        seq: ev.seq,
        status: bypassed ? 'bypassed' : edited ? 'edited' : 'executed',
        stats: ev.data.stats as TensorStats | undefined,
        originalStats: ev.data.original_stats as TensorStats | undefined,
        snapshotId: typeof ev.data.snapshot_id === 'string' ? ev.data.snapshot_id : map[node]?.snapshotId,
        estimate: ev.data.estimate as PredictionSummary | undefined,
        edited,
        bypassed,
        bypassedStage,
        position: typeof ev.data.position === 'number' ? ev.data.position : undefined,
        shape: Array.isArray(ev.data.shape) ? (ev.data.shape as number[]) : undefined,
      }
    } else if (ev.kind === 'paused') {
      const node = String(ev.data.node ?? '')
      if (!node) continue
      const prev = map[node]
      map[node] = {
        ...(prev ?? { node, seq: ev.seq, status: 'paused' }),
        seq: ev.seq,
        status: 'paused',
        bypassed: Boolean(ev.data.bypassed) || prev?.bypassed,
        snapshotId: typeof ev.data.snapshot_id === 'string' ? ev.data.snapshot_id : prev?.snapshotId,
        estimate: (ev.data.estimate as PredictionSummary | undefined) ?? prev?.estimate,
      }
    } else if (ev.kind === 'capture_skipped') {
      const node = String(ev.data.node ?? '')
      if (node && map[node]) {
        map[node] = { ...map[node], status: 'skipped' }
      }
    }
  }
  return map
}
