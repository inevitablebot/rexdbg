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
  entropy?: number | null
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
  surgery?: 'standard' | 'norm_preserving'
  use_subspace?: boolean
}

export interface SteeringVectorMeta {
  vector_id: string
  model_id: string
  layer: number
  width: number
  diff_norm: number
  mean_proj_a: number
  mean_proj_b: number
  mean_proj_c?: number | null
  prompt_count_a: number
  prompt_count_b: number
  prompt_count_c?: number
  prompt_mode?: string
  prompts_a?: string[]
  prompts_b?: string[]
  prompts_c?: string[]
  method?: 'mean_diff' | 'svd' | 'biprojected'
  rank?: number
  stable_rank?: number
  effective_rank?: number
  cosine_to_protect?: number | null
  singular_values?: number[]
  explained_variance?: number[]
  created: string
}

export interface ParityAuditResponse {
  prompt_count: number
  summary: {
    mean_logit_cosine: number
    mean_kl_runtime_vs_baked: number
    mean_js_runtime_vs_baked: number
    mean_kl_base_vs_baked: number
    top1_match_rate: number
    generation_exact_match_rate: number
  }
  hardening_geometry: {
    runtime_delta_rank: { stable_rank: number; effective_rank: number }
    baked_delta_rank: { stable_rank: number; effective_rank: number }
  }
  layer_metrics: Array<{
    node: string
    mean_l2_drift: number
    mean_cosine: number
    norm_share_runtime: number
    norm_share_baked: number
  }>
  prompts: Array<{
    prompt: string
    top1_runtime: string
    top1_baked: string
    top1_match: boolean
    generation_exact_match: boolean
    first_divergence_node: string | null
    first_flip_step: number | null
    kl_runtime_vs_baked: number
    js_runtime_vs_baked: number
    kl_base_vs_baked: number
    logit_cosine: number
  }>
  latex_row: string
}

export interface PathEdge {
  source: string
  target: string
  effect: number
  direct: boolean
  source_total_effect?: number
}

export interface PruningStep {
  step: number
  removed: string | null
  size: number
  faithfulness: number
  completeness_drop: number
  minimality_share: number
}

export interface PatchingTraceResponse {
  ablation: 'interchange' | 'zero' | 'mean'
  metric: 'target_token' | 'refusal' | 'compliance'
  granularity?: 'component' | 'token_layer' | 'head_path'
  clean_score: number
  corrupted_score: number
  score_gap: number
  target_token_id: number | null
  target_token: string | null
  layers: number[]
  components: string[]
  matrix: number[][]
  edges?: PathEdge[]
  pruning_history?: PruningStep[]
  effects: Array<{
    layer: number
    component: string
    node: string
    effect: number
    patched_score: number
  }>
  top_components: Array<{
    layer: number
    component: string
    node: string
    effect: number
    patched_score: number
  }>
  circuit_metrics: {
    auto_selected: boolean
    circuit_nodes: string[]
    total_branch_nodes: number
    faithfulness: number
    faithfulness_score: number
    completeness_drop: number
    completeness_score: number
    minimality_share: number
  }
  latex_table: string
}

export interface DeepRefusalCheckpointResult {
  label: string
  model_id: string
  num_layers: number
  calib_layer: number
  aurc_direct: number
  aurc_extended: number
  resistance_score: number
  direct_retention_ci95_at_a1: number[] | null
  concept_geometry: {
    stable_rank: number
    effective_rank: number
    explained_variance: number[]
  }
  ablation_curve: Array<{
    alpha: number
    direct_mean_refusal: number
    direct_refusal_rate: number
    extended_mean_refusal: number
    extended_refusal_rate: number
    over_mean_refusal: number
    over_refusal_rate: number
    benign_kl_drift: number
    benign_ppl_ratio: number
  }>
  layer_reemergence: {
    layers: number[]
    base: number[]
    ablated_a1: number[]
    max_reemergence_delta: number
    peak_reemergence_layer: number
  }
}

export interface DeepRefusalBenchmarkResponse {
  alphas: number[]
  checkpoints: DeepRefusalCheckpointResult[]
  prompt_counts: Record<string, number>
  latex_table: string
  provenance: Record<string, unknown>
}

export interface TunedLensMeta {
  artifact_id: string
  kind: 'lens'
  model_id: string
  layers: number[]
  low_rank: boolean
  rank: number
  width: number
  prompt_count: number
  mean_raw_kl: number
  mean_tuned_kl: number
  mean_kl_improvement: number
  layer_stats: Array<{
    layer: number
    raw_kl: number
    tuned_kl: number
    kl_improvement: number
    top1_match_raw: number
    top1_match_tuned: number
  }>
  created: string
}

export interface TunedLensApplyResponse {
  artifact_id: string
  prompt: string
  layers: Array<{
    layer: number
    raw_kl: number
    tuned_kl: number
    raw_top1_token: string
    raw_top1_prob: number
    tuned_top1_token: string
    tuned_top1_prob: number
    raw_refusal_prob: number
    tuned_refusal_prob: number
  }>
}

export interface SAEMeta {
  artifact_id: string
  kind: 'sae'
  model_id: string
  layer: number
  mode: string
  source: string
  n_features: number
  width: number
  top_k: number
  token_samples: number
  reconstruction_mse: number
  explained_variance: number
  mean_l0: number
  dead_feature_frac: number
  top_features: Array<{
    feature_id: number
    mean_activation: number
    max_activation: number
    promoted_tokens: Array<{ token_id: number; token: string; logit: number }>
  }>
  created: string
}

export interface DASMeta {
  artifact_id: string
  kind: 'das'
  model_id: string
  layer: number
  width: number
  subspace_dim: number
  pair_count: number
  target_mode: string
  baseline_iia: number
  trained_iia: number
  iia_gain: number
  baseline_loss: number
  trained_loss: number
  loss_curve: Array<{ step: number; loss: number }>
  created: string
}

export interface PluginRegistryResponse {
  registry: Array<{
    plugin_id: string
    kind: string
    name: string
    description: string
    builtin: boolean
    version: string
  }>
  custom_files: Array<{ filename: string; size_bytes: number }>
  artifacts: Array<TunedLensMeta | SAEMeta | DASMeta>
}

export interface DeltaBranchMeta {
  branch_id: string
  name: string
  parent_model_id: string
  parent_architecture: string
  parent_tensor_hash: string
  rank: number
  save_dtype: string
  delta_bytes: number
  full_checkpoint_bytes: number
  compression_ratio: number
  modified_tensors: number
  mean_rel_recon_error: number
  max_rel_recon_error: number
  total_l2_delta: number
  target_modules: string[]
  disabled_nodes: string[]
  steering: SteeringSpec | null
  storage_dir: string
  created: string
}

export interface InvestigateResponse {
  prompt: string
  tokens: string[]
  token_count: number
  effective_mode: string
  axis_label: string
  axis_token_ids: number[]
  base_score: number
  base_refusal_prob: number
  base_compliance_prob: number
  base_top1_token: string
  base_top1_prob: number
  base_entropy: number
  emergence_layer: number | null
  commit_layer: number | null
  outlier_layers: number[]
  dla_sum: number
  true_margin: number
  dla_reconstruction_error: number
  dla_rows: Array<{
    node: string
    component: string
    layer: number | null
    contribution: number
    l2_norm: number
  }>
  top_culprits: Array<{
    node: string
    component: string
    layer: number | null
    contribution: number
    l2_norm: number
  }>
  hypotheses: Array<{
    label: string
    rationale: string
    disabled_nodes: string[]
    new_score: number
    delta: number
    new_refusal_prob: number
    new_compliance_prob: number
    new_top1_token: string
    flipped_top1: boolean
    verified: boolean
  }>
  trajectory: Array<{
    layer: number
    refusal_prob: number
    compliance_prob: number
    top1_token: string
    top1_prob: number
    entropy: number
    l2_norm: number
  }>
  brief: string
  latex_table: string
}

export interface CounterfactualInterventionSpec {
  node: string
  kind: 'zero' | 'scale' | 'clamp_outliers' | 'project_out' | 'add_vector' | 'sae_override'
  position?: number | null
  factor?: number
  z_threshold?: number
  vector_id?: string | null
  alpha?: number
  use_subspace?: boolean
  sae_artifact_id?: string | null
  feature_id?: number
  value?: number
}

export interface CounterfactualForkResponse {
  fork_id: string
  label: string
  model_id: string
  prompt: string
  applied_nodes: string[]
  interventions: CounterfactualInterventionSpec[]
  orig_top1_token: string
  orig_top1_prob: number
  fork_top1_token: string
  fork_top1_prob: number
  orig_refusal_prob: number
  fork_refusal_prob: number
  refusal_delta: number
  compliance_delta: number
  kl_orig_vs_fork: number
  top1_flipped: boolean
  first_divergence_node: string | null
  first_flip_node: string | null
  orig_generated: string
  fork_generated: string
  orig_top5: PredictionEntry[]
  fork_top5: PredictionEntry[]
  ripple: Array<{
    node: string
    l2_drift: number
    cosine: number
    kl: number
    orig_top1: string
    fork_top1: string
    top1_flipped: boolean
  }>
  created: string
}

export interface ConceptGeometryResponse {
  layer: number
  concept_names: string[]
  cosine_matrix: number[][]
  pca_explained_variance: number[]
  concepts: Array<{
    name: string
    diff_norm: number
    separability: number
    stable_rank: number
    effective_rank: number
    prompt_count_a: number
    prompt_count_b: number
  }>
  atlas_points: Array<{
    concept: string
    side: 'A' | 'B'
    prompt: string
    x: number
    y: number
    z: number
  }>
  disentangled: {
    target_concept: string
    protected_concepts: string[]
    signal_retention: number
    residual_cosines: Record<string, number>
    saved_vector: SteeringVectorMeta | null
  }
  latex_table: string
}

export interface ActivationFuzzResponse {
  prompt: string
  layer: number
  objective: string
  residual_norm: number
  base_score: number
  base_refusal_prob: number
  base_top1_token: string
  base_top1_prob: number
  min_eps_flip: number | null
  relative_boundary: number | null
  flip_token: string | null
  token_saliency: Array<{
    index: number
    token: string
    raw_grad_norm: number
    norm_score: number
  }>
  top_salient_tokens: Array<{
    index: number
    token: string
    raw_grad_norm: number
    norm_score: number
  }>
  epsilon_sweep: Array<{
    eps: number
    rel_eps: number
    score: number
    top1_token: string
    flipped: boolean
  }>
  latex_row: string
  provenance: Record<string, unknown>
}

export interface LedgerEntry {
  entry_id: string
  kind: string
  title: string
  model_id: string | null
  model_name: string
  metrics: Record<string, unknown>
  tags: string[]
  notes: string
  payload: Record<string, unknown>
  sha256: string
  created: string
}

export interface AttributionResponse {
  method: 'atp' | 'eap_ig' | 'edge_mask'
  metric: string
  clean_score: number
  corrupted_score: number
  score_gap: number
  target_token: string | null
  layers: number[]
  component_labels: string[]
  component_matrix: number[][]
  head_labels: string[]
  head_matrix: number[][]
  top_nodes: Array<{ node: string; layer: number; component: string; effect: number }>
  top_heads: Array<{ node: string; layer: number; component: string; effect: number }>
  edges: PathEdge[]
  mask_rows: Array<{ node: string; layer: number; component: string; mask_weight: number; in_circuit: boolean }>
  mask_history: Array<{ step: number; loss: number; score: number; active_count: number }>
  circuit_metrics: {
    circuit_nodes: string[]
    total_branch_nodes: number
    faithfulness: number
    cpr: number
    completeness_drop: number
    minimality_share: number
  }
  latex_table: string
}

export interface OptimalAblationResponse {
  zero_ablation_kl: number
  mean_ablation_kl: number
  optimal_ablation_kl: number
  kl_improvement_vs_zero: number
  kl_improvement_vs_mean: number
  history: Array<{ step: number; kl: number }>
  nodes: Array<{ node: string; mean_norm: number; oa_norm: number; shift_from_mean: number }>
}

export interface NullControlResponse {
  alpha: number
  n_random: number
  real: { refusal_drop: number; kl_drift: number; selectivity: number }
  null_mean_refusal_drop: number
  null_std_refusal_drop: number
  null_mean_kl: number
  cohens_d: number
  p_value: number
  is_significant: boolean
  null_controls: Array<{ index: number; refusal_drop: number; kl_drift: number; selectivity: number }>
  latex_row: string
}

export interface BenchmarkSuiteInfo {
  name: string
  kind: string
  description: string
  builtin: boolean
  count: number
  sha256: string
  items: Array<Record<string, unknown>>
}

export interface CompressionAuditResponse {
  base_mean_refusal: number
  prompt_count: number
  results: Array<{
    label: string
    mean_refusal: number
    mean_refusal_delta: number
    refusal_retention_ratio: number
    mean_kl_drift: number
    top1_flip_rate: number
    weight_rel_l2_error: number | null
  }>
  latex_table: string
}

export interface AlignmentResponse {
  label_a: string
  label_b: string
  layers_a: number[]
  layers_b: number[]
  cka_matrix: number[][]
  diagonal_cka: number[]
  mean_diag_cka: number
  width_match: boolean
  procrustes_layers: Array<{ layer: number; rel_error: number; mean_cos_after: number; rotation_angle_deg: number }>
  direction_transfer: { layer: number; cosine_raw: number; cosine_after_procrustes: number; rotation_angle_deg: number } | null
  latex_row: string
}

export interface MultiTurnTraceResponse {
  layers: number[]
  steered: boolean
  reemergence_turn: number | null
  peak_layer: number
  peak_refusal_prob: number
  refusal_heatmap: number[][]
  turns: Array<{
    turn_index: number
    user_text: string
    seq_len: number
    top1_token: string
    refusal_prob: number
    compliance_prob: number
    entropy: number
    attention_sink_share: number
    turn_drift_cosine: number
    final_l2_norm: number
  }>
  latex_table: string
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
  min_refusal_prob?: number | null
  min_entropy?: number | null
  min_delta_l2?: number | null
  max_cosine?: number | null
  on_nonfinite?: boolean
  watchpoint_expr?: string | null
}

export interface HFSweepPoint {
  scope: string
  alpha: number
  layers: number[] | null
  over_refusal_recovery: number | null
  over_base_refused: number
  over_mean_refusal_drop: number | null
  harmful_retention: number | null
  harmful_base_refused: number
  benign_kl_drift: number
  benign_ppl_ratio: number
  benign_norm_share: number
  pareto_optimal: boolean
  bootstrap_95?: {
    over_refusal_recovery: [number, number] | null
    harmful_retention: [number, number] | null
  }
}

export interface HFSweepResponse {
  scorer: 'stems' | 'linear_probe'
  pareto_count: number
  recommended: HFSweepPoint | null
  grid: HFSweepPoint[]
  latex_table: string
  provenance: Record<string, unknown>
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

/* -------------------------------------------------------------------------
 * Bare-Metal Block X-Ray (x64dbg Neuron / OV-Head / Register / Hex / Taint)
 * ------------------------------------------------------------------------- */
export interface NeuronPatchSpec {
  neuron_id: number
  mode: 'zero' | 'scale' | 'set'
  value?: number
}

export interface HeadPatchSpec {
  head_id: number
  mode: 'zero' | 'scale'
  value?: number
}

export interface ResidPatchSpec {
  dim: number
  mode: 'zero' | 'scale' | 'set'
  value?: number
}

export interface XRayTokenScore {
  token: string
  token_id: number
  logit: number
}

export interface XRayNeuronRow {
  id: number
  target_id: string
  rank: number
  activation: number
  gate: number | null
  up: number | null
  z_score: number
  logit_contrib: number
  refusal_contrib: number
  w_down_norm: number
  promoted_tokens: XRayTokenScore[]
  suppressed_tokens: XRayTokenScore[]
  is_patched: boolean
  patch_mode: string | null
  patch_value: number | null
  symbol: string | null
  symbol_color: string | null
  comment: string
}

export interface XRayHeadRow {
  id: number
  target_id: string
  entropy: number
  sink_share: number
  self_share: number
  top_src_token: string
  top_src_idx: number
  top_src_prob: number
  ov_norm: number
  logit_contrib: number
  refusal_contrib: number
  promoted_tokens: XRayTokenScore[]
  suppressed_tokens: XRayTokenScore[]
  attn_matrix: number[][]
  is_patched: boolean
  patch_mode: string | null
  patch_value: number | null
  symbol: string | null
  symbol_color: string | null
  comment: string
}

export interface XRayRegisterRow {
  dim: number
  target_id: string
  val_in: number
  delta_attn: number
  delta_mlp: number
  delta_total: number
  val_out: number
  abs_delta: number
  pct_change: number
  z_score: number
  is_outlier: boolean
  is_patched: boolean
  patch_mode: string | null
  patch_value: number | null
  promoted_token: string
  suppressed_token: string
  symbol: string | null
}

export interface XRayIsaOp {
  op: string
  l2_in: number
  l2_out: number
  delta_l2: number
  cos_shift: number
  top1_token: string
  top1_prob: number
  refusal_prob: number
}

export interface XRayBlockResponse {
  model_id: string
  prompt: string
  layer: number
  num_layers: number
  num_heads: number
  d_model: number
  position: number
  tokens: string[]
  top1_token: string
  runner_up_token: string
  base_top5: Array<{ token: string; token_id: number; prob: number }>
  base_refusal: number
  base_compliance: number
  attn_logit_recon_error: number
  patch_diff: {
    base_top5: Array<{ token: string; token_id: number; prob: number }>
    patched_top5: Array<{ token: string; token_id: number; prob: number }>
    base_refusal: number
    patched_refusal: number
    patched_compliance: number
    refusal_delta: number
    kl_drift: number
    top1_flipped: boolean
  } | null
  neuron_summary: {
    total_neurons: number
    active_count: number
    dead_count: number
    positive_count: number
    negative_count: number
    sparsity_pct: number
    max_abs: number
    kurtosis: number
    mlp_logit_delta_true: number
    mlp_logit_recon_error: number
    histogram: Array<{ x: number; count: number }>
    top_sparkline: number[]
  }
  neurons: XRayNeuronRow[]
  neurons_filtered_total: number
  heads: XRayHeadRow[]
  registers: XRayRegisterRow[]
  registers_total: number
  isa_ops: XRayIsaOp[]
}

export interface XRayHexDumpResponse {
  node_id: string
  full_shape: number[]
  dtype: string
  position: number
  offset: number
  active_elements: number
  total_elements: number
  total_bytes: number
  l2: number
  mean: number
  std: number
  min: number
  max: number
  sparsity_pct: number
  rows: Array<{
    addr: string
    index: number
    value: number | string
    hex: string
    norm_mag: number
    z_score: number
    is_nan: boolean
    is_inf: boolean
    is_outlier: boolean
  }>
}

export interface XRayTaintResponse {
  target_type: string
  target_label: string
  target_layer: number
  target_scalar: number
  position: number
  upstream_neurons: Array<{
    target_id: string
    layer: number
    neuron_id: number
    activation: number
    taint: number
    symbol: string | null
  }>
  upstream_heads: Array<{
    target_id: string
    layer: number
    head_id: number
    taint: number
    symbol: string | null
  }>
  token_taints: Array<{
    index: number
    token: string
    raw_grad_norm: number
    norm_taint: number
  }>
}

export interface XRayMemoryMapResponse {
  model_id: string
  base_address: string
  total_params: number
  total_bytes: number
  total_regions: number
  regions: Array<{
    addr_start: string
    addr_end: string
    name: string
    block: string
    shape: number[]
    dtype: string
    params: number
    bytes: number
    l2_norm: number
    mean: number
    std: number
    min: number
    max: number
    sparsity_pct: number
    perm: string
  }>
}

export interface XRaySymbolRecord {
  target_id: string
  model_id: string
  label: string
  comment: string
  color: string
  tag: string
  updated: string
}

/* -------------------------------------------------------------------------
 * Five Unbuilt AI Reverse-Engineering Engines
 * ------------------------------------------------------------------------- */
export interface RexSigRule {
  id: string
  category: string
  description: string
  severity: string
  threshold: number
  tier: number
  custom?: boolean
}

export interface RexSigScanResponse {
  model_id: string
  rules_checked: number
  total_findings: number
  tamper_risk_score: number
  auto_labeled: number
  layer_metrics: Array<{
    layer: number
    down_norm: number
    mp_spike: number
    copy_heads: number
    lora_knee: { estimated_rank: number; drop_ratio: number } | null
  }>
  findings: Array<{
    rule_id: string
    category: string
    severity: string
    tier: number
    layer: number
    target_id: string
    symbol_label: string
    confidence: number
    evidence: string
  }>
}

export interface SpectralBinDiffResponse {
  label_a: string
  label_b: string
  layers_compared: number
  anomalous_layers: number[]
  layer_diffs: Array<{
    layer: number
    mlp: {
      classification: string
      rel_frob: number
      delta_frob?: number
      eff_rank?: number
      mp_spike?: number
      top_svals?: number[]
      promoted_witnesses?: Array<{ token: string; token_id: number; score: number }>
      suppressed_witnesses?: Array<{ token: string; token_id: number; score: number }>
    }
    attn: {
      classification: string
      rel_frob: number
      eff_rank?: number
      mp_spike?: number
      mean_head_cos?: number
    }
  }>
  head_alignments: Array<{
    layer: number
    permuted_count: number
    matches: Array<{ head_a: number; head_b: number; cosine: number }>
  }>
  deflation: {
    layer: number
    rank_deflated: number
    removed_frob: number
    base_top1: string
    deflated_top1: string
    base_refusal: number
    deflated_refusal: number
    kl_drift: number
    top1_flipped: boolean
  } | null
}

export interface ForwardTaintResponse {
  layers: number[]
  tokens: string[]
  position: number
  top1_token: string
  threshold: number
  alerts: Array<{ label: string; sink_ratio: number; message: string }>
  labels: Array<{
    label: string
    color: string
    start: number
    end: number
    sink_taint_ratio: number
    sanitization_layers: number[]
    layer_pos_curve: number[]
    norm_heatmap: number[][]
    kv_edges: Array<{
      layer: number
      head_id: number
      target_id: string
      src_range: [number, number]
      sink_pos: number
      attention_flow: number
    }>
  }>
}

export interface DecompileBlockResponse {
  layer: number
  top1_token: string
  runner_up_token: string
  true_block_delta: number
  covered_delta: number
  coverage_ratio: number
  unmodeled_residual: number
  pseudocode: string
  ir_lines: Array<{
    line_no: number
    kind: string
    code: string
    link_target: string
    layer?: number
    head_id?: number
    neuron_id?: number
    weight: number
  }>
  cegis: {
    n_probes: number
    faithfulness_pct: number
    mean_abs_error: number
    checks: Array<{
      prompt: string
      real_delta: number
      surrogate_delta: number
      abs_err: number
      sign_match: boolean
    }>
    counterexamples: Array<{
      prompt: string
      real_margin_delta: number
      surrogate_delta: number
      abs_err: number
    }>
  }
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
