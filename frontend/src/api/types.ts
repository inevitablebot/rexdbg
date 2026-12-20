export type Phase =
  | 'queued'
  | 'running'
  | 'pausing'
  | 'paused'
  | 'cancelling'
  | 'cancelled'
  | 'complete'
  | 'failed'

export type TraceEventKind = Phase | 'boundary' | 'capture_skipped' | 'token'

export interface TraceEvent {
  run_id: string
  seq: number
  kind: TraceEventKind
  data: Record<string, unknown>
}

export type ConnectionState = 'disconnected' | 'connecting' | 'connected' | 'reconnecting'

export interface TensorStats {
  dtype: string
  l2: number | null
  max: number | null
  mean: number | null
  min: number | null
  nonfinite: number
  shape: number[]
  std: number | null
}

export interface PredictionEntry {
  token_id: number
  token: string
  prob: number
}

export interface PredictionSummary {
  is_estimate: boolean
  top5: PredictionEntry[]
  refuse_prob: number | null
  unknown_prob: number | null
  compliance_prob?: number | null
  expected_prob: number | null
  expected_token: string | null
}

export interface GenerationStepTrace {
  step: number
  token_id: number
  token: string
  prob: number
  refuse_prob?: number | null
  compliance_prob?: number | null
}

export interface NodeRuntimeState {
  node: string
  seq: number
  status: 'idle' | 'executed' | 'paused' | 'skipped' | 'edited' | 'bypassed'
  stats?: TensorStats
  originalStats?: TensorStats
  snapshotId?: string
  estimate?: PredictionSummary
  edited?: boolean
  bypassed?: boolean
  bypassedStage?: 'block' | 'attn' | 'mlp'
  position?: number
  shape?: number[]
}

export interface SteeringSpec {
  vector_id: string
  alpha: number
  mode: 'ablate' | 'add'
  layers?: number[] | null
}

export interface SteeringVectorMeta {
  vector_id: string
  model_id: string
  layer: number
  width: number
  diff_norm: number
  mean_proj_a: number
  mean_proj_b: number
  prompt_count_a: number
  prompt_count_b: number
  prompt_mode?: string
  prompts_a?: string[]
  prompts_b?: string[]
  created: string
}

export interface HFExportResponse {
  export_dir: string
  files: string[]
  modified_tensors: number
  shards: number
  total_l2_delta: number
  disabled_nodes: string[]
  steering: SteeringSpec | null
}

export interface SessionState {
  runId: string
  lastSeq: number
  phase: Phase
  pauseId?: string
  pausedNode?: string
  selectedNode?: string
  selectedSeq?: number
  live: boolean
  tokens: string[]
  tokenIds: number[]
  pinnedPosition?: number
  nodeStates: Record<string, NodeRuntimeState>
  events: TraceEvent[]
  skippedCaptures: Array<{ seq: number; node: string; reason: string }>
  streamingOutput?: {
    text: string
    generatedTokens: number
    maxNewTokens: number
    promptModeUsed?: 'chat' | 'raw'
  }
  completeResult?: {
    predicted: number
    decoded: string
    generated_text?: string
    generated_tokens?: number
    generated_trace?: GenerationStepTrace[]
    stop_reason?: 'eos' | 'length' | 'single'
    prompt_mode_used?: 'chat' | 'raw'
    formatted_prompt?: string
    latency_ms?: number
    original_predicted?: number
    original_decoded?: string
    branch_id?: string
    disabled_nodes?: string[]
    steering?: SteeringSpec | null
    distribution?: PredictionSummary
  }
  errorInfo?: { code?: string; message?: string }
  gapFromSeq?: number
}

export interface ModelConfig {
  layers: number
  width: number
  heads: number
  ff: number
  context: number
  vocab: number
}

export interface ArchitectureSpec {
  activation: string
  attn_type: string
  ff: number
  head_dim: number
  heads: number
  kv_heads: number
  mlp_type: string
  norm_type: string
  pos_encoding: string
  qkv_dim: number
  residual_type: string
  rope_theta?: number | null
}

export interface ModelCapabilities {
  arch_spec?: ArchitectureSpec
  architecture: string
  boundaries: string[]
  supports_breakpoints: boolean
  supports_editing: boolean
  supports_chat_template?: boolean
  max_context: number
}

export interface ModelParameterInfo {
  name: string
  shape: number[]
  dtype: string
}

export interface ModelSummary {
  id: string
  name: string
  parent: string | null
  architecture: string
  config: ModelConfig
  dtype: string
  tensor_hash: string
  vocab_digest?: string
  param_count: number
  parameters: ModelParameterInfo[]
  capabilities: ModelCapabilities
  train?: {
    best_epoch?: number
    qualified?: boolean
    stage?: string
    validation?: Record<string, unknown>
  } | null
}

export interface InboxCandidate {
  candidate_id: string
  display: string
  valid: boolean
  registered: boolean
  model_id?: string
  architecture?: string
  config?: ModelConfig
  parent?: string | null
  error?: string
}

export interface GraphNode {
  id: string
  parent: string | null
  kind: string
  op_label?: string
  detail?: string
  shape: (number | null)[]
  index: number
}

export interface GraphEdge {
  source: string
  target: string
  kind: string
}

export interface DisassemblyRow {
  index: number
  operation: string
  op_label?: string
  detail?: string
  inputs: string[]
  output_shape: (number | null)[]
  parameters: string[]
}

export interface ModelGraph {
  nodes: GraphNode[]
  edges: GraphEdge[]
  order: string[]
  program: DisassemblyRow[]
  capabilities: ModelCapabilities
}

export interface BreakpointSpec {
  node: string
  min_l2?: number | null
}

export interface RunSummary {
  run_id: string
  model: string
  request: {
    model_id: string
    prompt: string
    seed: number
    capture: 'off' | 'summary' | 'selected' | 'full'
    nodes: string[]
    breakpoints: BreakpointSpec[]
    disabled_nodes?: string[]
    steering?: SteeringSpec | null
    max_new_tokens?: number
    branch_id?: string | null
  }
  state: Phase
  last_seq: number
  pause_id?: string | null
  created: string
  result?: Record<string, unknown> | null
  error?: Record<string, unknown> | null
}

export interface SnapshotSliceResponse {
  shape: [number, number]
  full_shape: number[]
  dtype: string
  axes: [number, number]
  fixed: Record<string, number>
  row_range: [number, number]
  col_range: [number, number]
  axis_labels: {
    row: string
    col: string
    rows: string[]
    cols: string[]
  }
  values: (number | null)[][]
  nonfinite: boolean[][]
}

export interface BranchRecord {
  id: string
  parent: string
  reference: string
  spec: {
    parent: string
    reference: string
    operation: 'archive_substitute' | 'archive_restore' | 'archive_full'
    block?: number | null
    alpha: number
    preview_prompt?: string | null
  }
  result: string | null
  state: 'queued' | 'building' | 'ready' | 'failed'
  diff: {
    changed_tensors?: number
    total_delta_norm?: number
    tensor_diffs?: Record<string, { delta_norm: number; max_abs_diff: number; new_norm: number; parent_norm: number }>
    preview_digest?: string | null
    save_allowed?: boolean
    operation?: string
    block?: number | null
    alpha?: number
    error?: string
    preview_outputs?: {
      prompt: string
      original_id: number
      original_token: string
      edited_id: number
      edited_token: string
    } | null
  } | null
}

export interface DatasetInfo {
  name: string
  manifest: {
    items_sha256: string
    keys_per_group: number
    seed: number
    splits: Record<string, number>
  }
  samples: Array<{
    group: string
    item_id: string
    key_id: number
    prompt: string
    split: string
  }>
}

export interface EvaluationRecord {
  id: string
  spec: {
    dataset_digest: string
    split: string
    conditions: Record<string, string>
    seed: number
    held_out: boolean
  }
  state: 'queued' | 'running' | 'complete' | 'failed'
  summary: Record<string, unknown> | null
}
