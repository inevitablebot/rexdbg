import type {
  BranchRecord,
  BreakpointSpec,
  DatasetInfo,
  EvaluationRecord,
  HFExportResponse,
  InboxCandidate,
  ModelGraph,
  ModelSummary,
  RunSummary,
  SnapshotSliceResponse,
  SteeringSpec,
  SteeringVectorMeta,
  TraceEvent,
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
  layer?: number | null
  prompt_mode?: 'auto' | 'chat' | 'raw'
}): Promise<SteeringVectorMeta> {
  return request<SteeringVectorMeta>('/steering/calibrate', {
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
