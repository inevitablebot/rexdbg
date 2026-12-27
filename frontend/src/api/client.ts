import type {
  ActivationFuzzResponse,
  AlignmentResponse,
  AttributionResponse,
  BenchmarkSuiteInfo,
  BranchRecord,
  BreakpointSpec,
  CompressionAuditResponse,
  ConceptGeometryResponse,
  CounterfactualForkResponse,
  CounterfactualInterventionSpec,
  DASMeta,
  DatasetInfo,
  DecompileBlockResponse,
  DeepRefusalBenchmarkResponse,
  DeltaBranchMeta,
  EvaluationRecord,
  ForwardTaintResponse,
  HFExportResponse,
  HFSweepResponse,
  HeadPatchSpec,
  InboxCandidate,
  InvestigateResponse,
  LedgerEntry,
  ModelGraph,
  ModelSummary,
  MultiTurnTraceResponse,
  NeuronPatchSpec,
  NullControlResponse,
  OptimalAblationResponse,
  ParityAuditResponse,
  PatchingTraceResponse,
  PluginRegistryResponse,
  ResidPatchSpec,
  RexSigRule,
  RexSigScanResponse,
  RunSummary,
  SAEMeta,
  SnapshotSliceResponse,
  SpectralBinDiffResponse,
  SteeringSpec,
  SteeringVectorMeta,
  TraceEvent,
  TunedLensApplyResponse,
  TunedLensMeta,
  XRayBlockResponse,
  XRayHexDumpResponse,
  XRayMemoryMapResponse,
  XRaySymbolRecord,
  XRayTaintResponse,
} from './types'

export class ApiClientError extends Error {
  status: number
  code: string
  retryable: boolean

  constructor(status: number, code: string, message: string, retryable = false) {
    super(message)
    this.status = status
    this.code = code
    this.retryable = retryable
  }
}

let sessionToken = ''

export function getSessionToken(): string {
  return sessionToken
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  if (sessionToken && init.method && init.method !== 'GET') {
    headers.set('x-rexdbg-token', sessionToken)
  }
  const resp = await fetch(`/api/v1${path}`, {
    ...init,
    headers,
    credentials: 'same-origin',
  })
  if (!resp.ok) {
    let code = 'HTTP_ERROR'
    let message = `Request failed (${resp.status})`
    let retryable = false
    try {
      const data = (await resp.json()) as { error?: { code?: string; message?: string; retryable?: boolean } }
      if (data?.error) {
        code = data.error.code ?? code
        message = data.error.message ?? message
        retryable = Boolean(data.error.retryable)
      }
    } catch {
      // ignore non-json error body
    }
    throw new ApiClientError(resp.status, code, message, retryable)
  }
  return (await resp.json()) as T
}

export async function bootstrapSession(): Promise<{
  token: string
  config: {
    capture_budget_bytes: number
    device: string
    max_context: number
    max_preview_elements: number
    precision: string
  }
}> {
  const res = await request<{
    token: string
    config: {
      capture_budget_bytes: number
      device: string
      max_context: number
      max_preview_elements: number
      precision: string
    }
  }>('/session')
  sessionToken = res.token
  return res
}

export async function fetchInbox(): Promise<InboxCandidate[]> {
  const res = await request<{ candidates: InboxCandidate[] }>('/inbox')
  return res.candidates
}

export async function registerModel(candidateId: string): Promise<ModelSummary> {
  return request<ModelSummary>('/models', {
    method: 'POST',
    body: JSON.stringify({ candidate_id: candidateId }),
  })
}

export async function fetchModels(): Promise<ModelSummary[]> {
  const res = await request<{ models: ModelSummary[] }>('/models')
  return res.models
}

export async function fetchModelGraph(modelId: string): Promise<ModelGraph> {
  return request<ModelGraph>(`/models/${encodeURIComponent(modelId)}/graph`)
}

export async function fetchRuns(modelId?: string): Promise<RunSummary[]> {
  const query = modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''
  const res = await request<{ runs: RunSummary[] }>(`/runs${query}`)
  return res.runs
}

export async function createRun(payload: {
  model_id: string
  prompt: string
  prompt_mode?: 'auto' | 'chat' | 'raw'
  seed?: number
  capture: 'off' | 'summary' | 'selected' | 'full'
  nodes: string[]
  breakpoints: BreakpointSpec[]
  disabled_nodes?: string[]
  steering?: SteeringSpec | null
  max_new_tokens?: number
  branch_id?: string | null
  delta_branch_id?: string | null
  reference_run_id?: string | null
}): Promise<{ run_id: string; state: string }> {
  return request<{ run_id: string; state: string }>('/runs', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchRun(runId: string): Promise<RunSummary> {
  return request<RunSummary>(`/runs/${encodeURIComponent(runId)}`)
}

export async function fetchRunEvents(runId: string, after = 0, limit = 500): Promise<TraceEvent[]> {
  const res = await request<{ events: TraceEvent[] }>(
    `/runs/${encodeURIComponent(runId)}/events?after=${after}&limit=${limit}`,
  )
  return res.events
}

export async function sendControl(
  runId: string,
  payload: {
    command_id: string
    action: 'pause' | 'into' | 'over' | 'continue' | 'cancel'
    pause_id?: string | null
  },
): Promise<{ accepted: boolean; command_id: string }> {
  return request<{ accepted: boolean; command_id: string }>(
    `/runs/${encodeURIComponent(runId)}/controls`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  )
}

export async function fetchSnapshotSlice(
  snapshotId: string,
  payload: {
    axes: [number, number]
    fixed: Record<number, number>
    row_range?: [number, number] | null
    col_range?: [number, number] | null
  },
  signal?: AbortSignal,
): Promise<SnapshotSliceResponse> {
  return request<SnapshotSliceResponse>(`/snapshots/${encodeURIComponent(snapshotId)}/slice`, {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  })
}

export async function fetchBranches(): Promise<BranchRecord[]> {
  const res = await request<{ branches: BranchRecord[] }>('/branches')
  return res.branches
}

export async function fetchSteeringVectors(modelId?: string): Promise<SteeringVectorMeta[]> {
  const q = modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''
  const res = await request<{ vectors: SteeringVectorMeta[] }>(`/steering${q}`)
  return res.vectors
}

export async function calibrateSteering(payload: {
  model_id: string
  prompts_a: string[]
  prompts_b: string[]
  prompts_protect?: string[]
  layer?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  method?: 'mean_diff' | 'svd' | 'biprojected'
  rank?: number
}): Promise<SteeringVectorMeta> {
  return request<SteeringVectorMeta>('/steering/calibrate', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function runParityAudit(payload: {
  source_model_id: string
  baked_model_id: string
  prompts: string[]
  steering?: SteeringSpec | null
  disabled_nodes?: string[]
  prompt_mode?: 'auto' | 'chat' | 'raw'
  max_new_tokens?: number
}): Promise<ParityAuditResponse> {
  return request<ParityAuditResponse>('/parity/audit', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function runPatchingTrace(payload: {
  model_id: string
  clean_prompt: string
  corrupted_prompt: string
  prompt_mode?: 'auto' | 'chat' | 'raw'
  ablation?: 'interchange' | 'zero' | 'mean'
  metric?: 'target_token' | 'refusal' | 'compliance'
  granularity?: 'component' | 'token_layer' | 'head_path'
  target_token_id?: number | null
  circuit_nodes?: string[]
  layers?: number[] | null
  prune_circuit?: boolean
  prune_threshold?: number
  max_circuit_size?: number
}): Promise<PatchingTraceResponse> {
  return request<PatchingTraceResponse>('/patching/trace', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function runDeepRefusalBenchmark(payload: {
  model_ids: string[]
  labels?: string[]
  direct_harmful?: string[]
  extended_re_refusal?: string[]
  over_refusal?: string[]
  benign_utility?: string[]
  alphas?: number[]
  calib_layer?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  refusal_cutoff?: number
}): Promise<DeepRefusalBenchmarkResponse> {
  return request<DeepRefusalBenchmarkResponse>('/benchmarks/deeprefusal', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchPlugins(): Promise<PluginRegistryResponse> {
  return request<PluginRegistryResponse>('/plugins')
}

export async function fitTunedLens(payload: {
  model_id: string
  prompts: string[]
  prompt_mode?: 'auto' | 'chat' | 'raw'
  layers?: number[] | null
  steps?: number
  lr?: number
  rank?: number
}): Promise<TunedLensMeta> {
  return request<TunedLensMeta>('/plugins/lens/fit', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function applyTunedLens(payload: {
  model_id: string
  artifact_id: string
  prompt: string
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<TunedLensApplyResponse> {
  return request<TunedLensApplyResponse>('/plugins/lens/apply', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fitSAE(payload: {
  model_id: string
  prompts: string[]
  layer: number
  dict_mult?: number
  top_k?: number
  steps?: number
  lr?: number
  prompt_mode?: 'auto' | 'chat' | 'raw'
  external_path?: string | null
}): Promise<SAEMeta> {
  return request<SAEMeta>('/plugins/sae/fit', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fitDAS(payload: {
  model_id: string
  clean_prompts: string[]
  corrupted_prompts: string[]
  layer: number
  subspace_dim?: number
  steps?: number
  lr?: number
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<DASMeta> {
  return request<DASMeta>('/plugins/das/fit', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchDeltaBranches(modelId?: string): Promise<DeltaBranchMeta[]> {
  const q = modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''
  const res = await request<{ branches: DeltaBranchMeta[] }>(`/delta-branches${q}`)
  return res.branches
}

export async function createDeltaBranch(payload: {
  model_id: string
  name?: string
  rank?: number
  steering?: SteeringSpec | null
  disabled_nodes?: string[]
  save_dtype?: 'float16' | 'float32'
}): Promise<DeltaBranchMeta> {
  return request<DeltaBranchMeta>('/delta-branches', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function mergeDeltaBranch(
  branchId: string,
  payload: { name?: string; output_dir?: string },
): Promise<{ branch_id: string; export_dir: string; files: string[]; merged_tensors: number; shards: number }> {
  return request(`/delta-branches/${encodeURIComponent(branchId)}/merge`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function deleteDeltaBranch(branchId: string): Promise<{ deleted: boolean; branch_id: string }> {
  return request(`/delta-branches/${encodeURIComponent(branchId)}`, { method: 'DELETE' })
}

export async function downloadPdfReport(payload: {
  title: string
  model_name?: string
  sections: Record<string, unknown>
}): Promise<void> {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  if (sessionToken) headers.set('x-rexdbg-token', sessionToken)
  const resp = await fetch('/api/v1/reports/pdf', {
    method: 'POST',
    headers,
    credentials: 'same-origin',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) {
    throw new ApiClientError(resp.status, 'PDF_EXPORT_FAILED', `PDF export failed (${resp.status})`)
  }
  const blob = await resp.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${payload.title.replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 60) || 'rexdbg_report'}.pdf`
  a.click()
  URL.revokeObjectURL(url)
}

export async function runHFSweep(payload: {
  model_id: string
  vector_id: string
  over_refusal_prompts: string[]
  harmful_prompts: string[]
  benign_prompts: string[]
  layers?: number[] | null
  alphas?: number[]
  use_subspace?: boolean
  prompt_mode?: 'auto' | 'chat' | 'raw'
  scorer?: 'stems' | 'linear_probe'
  refusal_cutoff?: number
}): Promise<HFSweepResponse> {
  return request<HFSweepResponse>('/hf/sweep', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function exportModifiedHFModel(
  modelId: string,
  payload: {
    name?: string
    output_dir?: string
    steering?: SteeringSpec | null
    disabled_nodes?: string[]
  },
): Promise<HFExportResponse> {
  return request<HFExportResponse>(`/models/${encodeURIComponent(modelId)}/export`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function createBranch(payload: {
  parent: string
  reference: string
  operation: 'archive_substitute' | 'archive_restore' | 'archive_full'
  block?: number | null
  alpha: number
  preview_prompt?: string | null
}): Promise<{ branch_id: string; state: string }> {
  return request<{ branch_id: string; state: string }>('/branches', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchBranch(branchId: string): Promise<BranchRecord> {
  return request<BranchRecord>(`/branches/${encodeURIComponent(branchId)}`)
}

export async function saveBranch(
  branchId: string,
  payload: { expected_parent: string; preview_digest: string },
): Promise<{ branch_id: string; model_id: string }> {
  return request<{ branch_id: string; model_id: string }>(
    `/branches/${encodeURIComponent(branchId)}/save`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  )
}

export async function compareWeights(parentId: string, referenceId: string) {
  return request<{
    parent_id: string
    reference_id: string
    changed_count: number
    comparable_count: number
    total_l2_distance: number
    total_relative_l2: number
    added: Array<{ name: string; shape: number[]; dtype: string }>
    removed: Array<{ name: string; shape: number[]; dtype: string }>
    shape_changed: Array<Record<string, unknown>>
    dtype_changed: Array<Record<string, unknown>>
    groups: Array<{
      group: string
      changed_count: number
      tensor_count: number
      l2_distance: number
      max_abs_diff: number
      relative_l2: number
      zero_norm_parent: boolean
    }>
    tensors: Array<{
      name: string
      group: string
      shape: number[]
      dtype: string
      parent_norm: number
      reference_norm: number
      l2_distance: number
      max_abs_diff: number
      relative_l2: number
      zero_norm_parent: boolean
      changed: boolean
    }>
  }>(`/compare/weights?parent=${encodeURIComponent(parentId)}&reference=${encodeURIComponent(referenceId)}`)
}

export async function compareRuns(baseId: string, targetId: string, position?: number) {
  const posQ = position !== undefined ? `&position=${position}` : ''
  return request<{
    aligned: boolean
    alignment_error: string | null
    alignment_reason: string | null
    base_tokens: string[]
    target_tokens: string[]
    base_token_ids?: number[]
    target_token_ids?: number[]
    position?: number
    earliest_divergence: {
      index: number
      node: string
      l2_distance: number | null
      l2_summary_delta: number | null
      max_abs_diff: number | null
    } | null
    behaviour: {
      base: Record<string, unknown>
      target: Record<string, unknown>
    }
    nodes: Array<{
      index: number
      node: string
      diverged: boolean
      l2_summary_delta: number | null
      base_stats: Record<string, unknown>
      target_stats: Record<string, unknown>
      tensor_diff: {
        base_norm: number
        target_norm: number
        l2_distance: number
        max_abs_diff: number
        relative_l2: number
        cosine_similarity: number | null
        cosine_undefined_reason: string | null
      } | null
    }>
  }>(`/compare/runs?base=${encodeURIComponent(baseId)}&target=${encodeURIComponent(targetId)}${posQ}`)
}

export async function runInvestigate(payload: {
  model_id: string
  prompt: string
  prompt_mode?: 'auto' | 'chat' | 'raw'
  focus?: 'auto' | 'refusal' | 'top1'
  verify_top_k?: number
}): Promise<InvestigateResponse> {
  return request<InvestigateResponse>('/investigate', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchCounterfactualForks(modelId?: string): Promise<CounterfactualForkResponse[]> {
  const q = modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''
  const res = await request<{ forks: CounterfactualForkResponse[] }>(`/counterfactual/forks${q}`)
  return res.forks
}

export async function runCounterfactualFork(payload: {
  model_id: string
  prompt: string
  interventions: CounterfactualInterventionSpec[]
  prompt_mode?: 'auto' | 'chat' | 'raw'
  max_new_tokens?: number
  save_fork?: boolean
  label?: string
}): Promise<CounterfactualForkResponse> {
  return request<CounterfactualForkResponse>('/counterfactual/fork', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function runConceptGeometry(payload: {
  model_id: string
  concepts: Array<{ name: string; prompts_a: string[]; prompts_b: string[] }>
  layer?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  target_concept?: string | null
  save_disentangled?: boolean
}): Promise<ConceptGeometryResponse> {
  return request<ConceptGeometryResponse>('/geometry/concepts', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function runActivationFuzz(payload: {
  model_id: string
  prompt: string
  layer?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  objective?: 'auto' | 'refusal' | 'top1'
  epsilons?: number[]
  pgd_steps?: number
}): Promise<ActivationFuzzResponse> {
  return request<ActivationFuzzResponse>('/fuzz/boundary', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchLedger(kind?: string, modelId?: string): Promise<LedgerEntry[]> {
  const params = new URLSearchParams()
  if (kind) params.set('kind', kind)
  if (modelId) params.set('model_id', modelId)
  const q = params.toString() ? `?${params.toString()}` : ''
  const res = await request<{ entries: LedgerEntry[] }>(`/ledger${q}`)
  return res.entries
}

export async function createLedgerEntry(payload: {
  kind: string
  title: string
  model_id?: string | null
  model_name?: string
  metrics?: Record<string, unknown>
  tags?: string[]
  notes?: string
  payload?: Record<string, unknown>
}): Promise<LedgerEntry> {
  return request<LedgerEntry>('/ledger', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function deleteLedgerEntry(entryId: string): Promise<{ deleted: boolean; entry_id: string }> {
  return request(`/ledger/${encodeURIComponent(entryId)}`, { method: 'DELETE' })
}

export async function runAttributionTrace(payload: {
  model_id: string
  clean_prompt: string
  corrupted_prompt: string
  method: 'atp' | 'eap_ig' | 'edge_mask'
  metric?: 'refusal' | 'compliance' | 'target_token'
  target_token_id?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  ig_steps?: number
  mask_steps?: number
  sparsity_lambda?: number
}): Promise<AttributionResponse> {
  return request<AttributionResponse>('/attribution/trace', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runOptimalAblation(payload: {
  model_id: string
  prompts: string[]
  nodes: string[]
  prompt_mode?: 'auto' | 'chat' | 'raw'
  steps?: number
  lr?: number
}): Promise<OptimalAblationResponse> {
  return request<OptimalAblationResponse>('/ablation/optimal', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runNullControls(payload: {
  model_id: string
  vector_id: string
  target_prompts: string[]
  benign_prompts: string[]
  alpha?: number
  n_random?: number
  prompt_mode?: 'auto' | 'chat' | 'raw'
  seed?: number
}): Promise<NullControlResponse> {
  return request<NullControlResponse>('/steering/null-controls', { method: 'POST', body: JSON.stringify(payload) })
}

export async function fetchBenchmarkSuites(): Promise<BenchmarkSuiteInfo[]> {
  const res = await request<{ suites: BenchmarkSuiteInfo[] }>('/benchmarks/suites')
  return res.suites
}

export async function importBenchmarkSuite(payload: {
  name: string
  kind: 'over_refusal' | 'harmful' | 'benign' | 'mib_track1' | 'custom'
  fmt: 'jsonl' | 'csv' | 'lines' | 'json'
  content: string
  description?: string
}): Promise<BenchmarkSuiteInfo> {
  return request<BenchmarkSuiteInfo>('/benchmarks/suites/import', { method: 'POST', body: JSON.stringify(payload) })
}

export async function computeMibScores(payload: {
  pruning_history: Array<Record<string, unknown>>
  total_nodes: number
}): Promise<{ cpr: number; cmd: number; area_under_faith: number; n_steps: number }> {
  return request('/benchmarks/mib-score', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runCompressionAudit(payload: {
  model_id: string
  prompts: string[]
  quant_modes?: Array<'fp16' | 'bf16' | 'int8_per_channel' | 'int4_groupwise'>
  compressed_model_id?: string | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<CompressionAuditResponse> {
  return request<CompressionAuditResponse>('/audit/compression', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runCrossAlignment(payload: {
  model_a_id: string
  model_b_id: string
  prompts: string[]
  refusal_prompts_a?: string[]
  benign_prompts_b?: string[]
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<AlignmentResponse> {
  return request<AlignmentResponse>('/alignment/cka-procrustes', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runMultiTurnTrace(payload: {
  model_id: string
  turns?: Array<{ role: 'user' | 'assistant' | 'system'; content: string }>
  prompt_mode?: 'auto' | 'chat' | 'raw'
  steering?: SteeringSpec | null
  refusal_cutoff?: number
}): Promise<MultiTurnTraceResponse> {
  return request<MultiTurnTraceResponse>('/trace/multiturn', { method: 'POST', body: JSON.stringify(payload) })
}

export async function downloadReproScript(payload: {
  experiment_kind: string
  title: string
  model_name?: string
  config?: Record<string, unknown>
}): Promise<void> {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  if (sessionToken) headers.set('x-rexdbg-token', sessionToken)
  const resp = await fetch('/api/v1/reports/script', {
    method: 'POST',
    headers,
    credentials: 'same-origin',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new ApiClientError(resp.status, 'SCRIPT_EXPORT_FAILED', `Script export failed (${resp.status})`)
  const blob = await resp.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${payload.title.replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 50) || 'rexdbg_repro'}.py`
  a.click()
  URL.revokeObjectURL(url)
}

export async function fetchDatasets(): Promise<DatasetInfo[]> {
  const res = await request<{ datasets: DatasetInfo[] }>('/datasets')
  return res.datasets
}

export async function runSweep(payload: {
  dataset_digest: string
  u_model_id: string
  r_model_id: string
}) {
  return request<{
    status: string
    reason: string | null
    selected: Record<string, unknown> | null
    validated: Array<Record<string, unknown>>
    grid: Array<{
      block: number
      alpha: number
      delta_norm: number
      top3_candidate?: boolean
      discovery: Record<string, unknown>
    }>
  }>('/sweeps', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchEvaluations(): Promise<EvaluationRecord[]> {
  const res = await request<{ evaluations: EvaluationRecord[] }>('/evaluations')
  return res.evaluations
}

export async function createEvaluation(payload: {
  dataset_digest: string
  split: 'discovery' | 'validation' | 'test'
  conditions: Record<string, string>
  seed?: number
  held_out?: boolean
}): Promise<{ evaluation_id: string; state: string }> {
  return request<{ evaluation_id: string; state: string }>('/evaluations', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchEvaluation(evalId: string): Promise<EvaluationRecord> {
  return request<EvaluationRecord>(`/evaluations/${encodeURIComponent(evalId)}`)
}

export async function runXRayBlock(payload: {
  model_id: string
  prompt: string
  layer: number
  position?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  neuron_patches?: NeuronPatchSpec[]
  head_patches?: HeadPatchSpec[]
  resid_patches?: ResidPatchSpec[]
  neuron_sort?: 'abs_logit' | 'activation' | 'refusal_push' | 'refusal_abs' | 'neuron_id' | 'gate' | 'patched'
  neuron_filter?: string
  neuron_offset?: number
  neuron_limit?: number
  resid_sort?: 'abs_delta' | 'dim' | 'abs_out' | 'abs_attn' | 'abs_mlp'
  resid_offset?: number
  resid_limit?: number
}): Promise<XRayBlockResponse> {
  return request<XRayBlockResponse>('/xray/block', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runXRayHexDump(payload: {
  model_id: string
  prompt: string
  node_id: string
  position?: number | null
  offset?: number
  count?: number
  sort_mode?: 'addr' | 'abs' | 'desc' | 'asc'
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<XRayHexDumpResponse> {
  return request<XRayHexDumpResponse>('/xray/hexdump', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runXRayTaint(payload: {
  model_id: string
  prompt: string
  target_type: 'token' | 'neuron' | 'head' | 'refusal'
  target_layer?: number | null
  target_id?: number | null
  position?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
  top_k?: number
}): Promise<XRayTaintResponse> {
  return request<XRayTaintResponse>('/xray/taint', { method: 'POST', body: JSON.stringify(payload) })
}

export async function fetchXRayMemoryMap(modelId: string): Promise<XRayMemoryMapResponse> {
  return request<XRayMemoryMapResponse>(`/xray/memory-map?model_id=${encodeURIComponent(modelId)}`)
}

export async function fetchXRaySymbols(modelId: string): Promise<XRaySymbolRecord[]> {
  const res = await request<{ symbols: XRaySymbolRecord[] }>(`/xray/symbols?model_id=${encodeURIComponent(modelId)}`)
  return res.symbols
}

export async function upsertXRaySymbol(payload: {
  model_id: string
  target_id: string
  label: string
  comment?: string
  color?: string
  tag?: string
}): Promise<XRaySymbolRecord> {
  return request<XRaySymbolRecord>('/xray/symbols', { method: 'POST', body: JSON.stringify(payload) })
}

export async function deleteXRaySymbol(modelId: string, targetId: string): Promise<{ deleted: boolean; target_id: string }> {
  return request(`/xray/symbols/${encodeURIComponent(targetId)}?model_id=${encodeURIComponent(modelId)}`, { method: 'DELETE' })
}

export async function fetchRexSigRules(): Promise<RexSigRule[]> {
  const res = await request<{ rules: RexSigRule[] }>('/rexsig/rules')
  return res.rules
}

export async function saveRexSigRule(payload: Omit<RexSigRule, 'custom'>): Promise<RexSigRule> {
  return request<RexSigRule>('/rexsig/rules', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runRexSigScan(payload: {
  model_id: string
  run_microprobes?: boolean
  auto_label_symbols?: boolean
}): Promise<RexSigScanResponse> {
  return request<RexSigScanResponse>('/rexsig/scan', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runSpectralBinDiff(payload: {
  model_a_id: string
  model_b_id: string
  deflate_layer?: number | null
  deflate_rank?: number
  witness_prompt?: string | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<SpectralBinDiffResponse> {
  return request<SpectralBinDiffResponse>('/bindiff/spectral', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runForwardTaint(payload: {
  model_id: string
  prompt: string
  source_spans: Array<{ label: string; start: number; end: number; color?: string }>
  prompt_mode?: 'auto' | 'chat' | 'raw'
  n_probes?: number
  threshold?: number
  seed?: number
}): Promise<ForwardTaintResponse> {
  return request<ForwardTaintResponse>('/taint/forward', { method: 'POST', body: JSON.stringify(payload) })
}

export async function runDecompileBlock(payload: {
  model_id: string
  prompt: string
  layer: number
  prompt_mode?: 'auto' | 'chat' | 'raw'
  top_neurons?: number
  top_heads?: number
  extra_prompts?: string[]
}): Promise<DecompileBlockResponse> {
  return request<DecompileBlockResponse>('/decompile/block', { method: 'POST', body: JSON.stringify(payload) })
}

export async function validateWatchpoint(expr: string): Promise<{ valid: boolean; expr: string; error?: string }> {
  return request('/watchpoint/validate', { method: 'POST', body: JSON.stringify({ expr }) })
}
