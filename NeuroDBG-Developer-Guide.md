# RexDBG | Software design and implementation guide

**Engineering specification 1.0 · MCA semester III · Local, single-user build**

Build a debugger where a developer can load a transformer, pause at an actual operation, inspect a tensor, change a computation in a controlled model, replay the input, persist a branch and verify the result after restart. This document specifies the software to implement. Code blocks marked reference are standalone examples. Commands targeting rexdbg describe the intended CLI after implementation.

## Build index

| If you own | Start with | Deliver first |
|---|---|---|
| Model runtime | §§3–5 | Deterministic model and named execution boundaries |
| Backend | §§6–9 | One durable run with pause, resume and reconnect |
| Frontend | §§10–11 | Graph driven by recorded events, then live events |
| Editing and evaluation | §§12–14 | Reversible branch, reload and paired scoring |
| Integration | §§15–16 | One complete offline debugging session |

**First vertical slice.** Train a tiny archive model. Load it through the same adapter used by the UI. Set a breakpoint at `blocks.1.attn`, run one question, inspect the last position, step once and resume. Repeat with tracing disabled. Both runs must produce matching logits within tolerance. Finish this before implementing checkpoint edits.

## 1. Components and technology decisions

| Component | Chosen stack | Responsibility and boundary |
|---|---|---|
| Local server | Python 3.11, FastAPI, Pydantic 2, Uvicorn | Validate contracts, own the session lifecycle and serve the compiled UI |
| Worker | Python multiprocessing with spawn, PyTorch 2 | Own exactly one active model and its execution state. Only this process touches CUDA |
| Serialization | SafeTensors, JSON, NumPy | Named contiguous tensors on disk, small metadata over JSON |
| Metadata | SQLite via sqlite3, migrations in SQL | Transactional run history. One writer in the API process |
| Application | React, TypeScript strict mode, Vite | Browser client using same-origin requests |
| Graph | @xyflow/react and dagre | Expandable graph with deterministic top-down placement |
| State | Zustand | Normalised model, run, selection and event sequence state |
| Plots | Plotly via react-plotly.js | Heatmaps, distributions and aligned score charts |
| Tests | pytest, Vitest, Playwright | Numeric invariants, reducers and end-to-end sessions |
| Optional reader | Transformers with pinned local snapshots | Read-only observation of a supported pretrained architecture |

Use one Uvicorn process. Multiple server workers would each create their own scheduler and model process. Use CPU FP32 for the reference build. Treat CUDA as an optional execution backend. With 4 GB VRAM, load comparison models sequentially. Desktop packaging, remote multi-user access, arbitrary Python consoles and an AI chat assistant are outside the first release.

## 2. Process architecture and repository

```mermaid
flowchart TD
  UI["React workspace"] -->|HTTP commands| API["FastAPI controller"]
  API -->|command queue| W["Spawned worker"]
  W --> A["Model adapter"]
  A --> D["Debugger boundary"]
  D -->|events| Q["Bounded event queue"]
  Q --> P["Event writer"]
  P --> DB["SQLite"]
  P -->|committed events| UI
  D --> F["Snapshot files"]
  W --> B["Branch builder"]
  B --> F
  API -->|validated file IDs| F
```

The controller starts the worker in application lifespan. A background reader drains its event queue using a thread or asyncio.to_thread. Never block the HTTP event loop on a queue read. The worker runs inference synchronously and checks commands at boundaries. The browser subscribes through a WebSocket and sends control requests over HTTP. Disconnecting the browser does not discard a run.

| Path to create | Main public symbols | Dependency rule |
|---|---|---|
| backend/rexdbg/main.py | create_app, lifespan | Compose routes and scheduler here |
| backend/rexdbg/contracts.py | RunIn, ControlIn, Event, BranchIn | JSON types only, no model imports |
| backend/rexdbg/runtime/worker.py | worker_main, run_once | Own device, command loop and cleanup |
| backend/rexdbg/runtime/debugger.py | Cursor, Gate, Breakpoint | No FastAPI dependency |
| backend/rexdbg/models/archive.py | ArchiveLM, Block, ArchiveAdapter | Model math and named boundaries |
| backend/rexdbg/models/reader.py | LocalReader | Optional isolated dependency |
| backend/rexdbg/store.py | migrate, append_event, publish_artifact | All SQLite writes |
| backend/rexdbg/edits.py | validate_pair, build_branch, restore | Pure tensor operations and lineage |
| backend/rexdbg/evaluate.py | score_row, aggregate, export | Consume saved outputs without UI |
| backend/rexdbg/cli.py | dataset, train, evaluate, serve | Reuse API service functions |
| backend/migrations/001.sql | Initial schema | Applied once per workspace |
| frontend/src/api/ | client.ts, stream.ts, generated.ts | HTTP requests and event decoding |
| frontend/src/features/ | explorer, graph, inspector, console, compare, edits | One folder per feature |
| frontend/src/state/ | session.ts, reducer.ts | One ordered event reducer |
| tests/ | fixtures, unit, integration, e2e | No external downloads during tests |

Dependency direction runs from routes and CLI to services to runtime and storage. The model never imports UI, routes or SQLite. Keep generated data under a configurable workspace outside the Git tree.

### Windows development setup

From an empty project root, create the backend package and scaffold the UI. Use Node 22.12 or later in the 22 series as a proposed baseline. Resolve dependencies on the target machine, run the smoke suite and commit both lockfiles. These commands assume PowerShell and a CPU-first installation.

```powershell
New-Item -ItemType Directory -Force backend/rexdbg, backend/migrations, tests
New-Item -ItemType File -Force backend/rexdbg/__init__.py
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install fastapi "pydantic>=2,<3" uvicorn websockets safetensors numpy pytest httpx
& $py -m pip freeze | Set-Content -Encoding ascii backend/requirements.lock
npm create vite@latest frontend -- --template react-ts
Set-Location frontend
npm install @xyflow/react @dagrejs/dagre zustand plotly.js react-plotly.js
npm install -D @types/plotly.js @types/react-plotly.js vitest @playwright/test openapi-typescript
npx playwright install chromium
Set-Location ..
```

Configure Vite to proxy /api to http://127.0.0.1:8765 with WebSocket support. In production mount frontend/dist after registering /api. Use an absolute workspace path, for example D:/RexDBG/workspace. Create models, runs, datasets, exports and staging directories on the same volume. Store configuration in workspace/config.toml.

```toml
device = "cpu"
precision = "float32"
worker_count = 1
max_context = 48
capture_budget_bytes = 67108864
event_queue_size = 256
pause_timeout_seconds = 300
max_preview_elements = 4096
```

## 3. Model registration and architecture explorer

**Input.** The user selects a folder previously copied into workspace/models/inbox. The UI lists import candidates by server-issued ID. The API resolves that ID locally, rejects symlinks escaping the root, reads the manifest and checks hashes before loading. Never interpret checkpoint metadata as executable code.

Example manifest shape. Replace placeholder digests with SHA-256 values generated from the actual files.

```json
{
  "format": 1,
  "architecture": "archive-v1",
  "config": {"layers":4,"width":128,"heads":4,"ff":512,"context":48,"vocab":1120},
  "files": {"model.safetensors":"<digest>","vocab.json":"<digest>"},
  "dtype": "float32",
  "parent": null
}
```

Check width divisibility, vocabulary count, reserved token IDs, unique tensor keys, expected shape and dtype for every key. Reject missing or extra keys. Compute the model ID from canonical manifest JSON including file digests. Track a separate logical tensor digest over sorted names, dtype, shape and contiguous little-endian bytes using length-prefixed fields. Record architecture version and vocabulary digest independently.

**Output.** Return model ID, total unique parameter count, layer tree, graph nodes, edges and capabilities. Mark a capability unsupported when an adapter cannot supply it. Never fabricate internal operations for fused modules. Start with archive-v1 only. A pretrained reader must identify its own supported boundaries and expose editing as disabled.

### Adapter contract

```python
from __future__ import annotations
from typing import Protocol, Callable, TYPE_CHECKING
if TYPE_CHECKING:
    from torch import Tensor

Boundary = Callable[[str, "Tensor"], "Tensor"]

class Adapter(Protocol):
    def graph(self) -> dict: ...
    def encode(self, prompt: str) -> Tensor: ...
    def forward(self, ids: Tensor, visit: Boundary) -> Tensor: ...
    def project(self, residual: Tensor) -> Tensor: ...
    def decode(self, token_id: int) -> str: ...
    def close(self) -> None: ...
```

encode returns int64 [1,T]. forward returns [1,T,V] logits. A boundary receives an operation ID and output tensor and returns the tensor used downstream. This return value is essential for temporary edits. project accepts residual states only. close removes hooks, drops caches and releases model references.

## 4. Reference transformer and training pipeline

Use token and learned position embeddings, four pre-normalised residual blocks, final LayerNorm and an untied linear output head. Use zero dropout, GELU, no cache and a causal mask. Start with one question per interactive run. The answer is the argmax at the final prompt position. Training may batch padded inputs, gathering each row's last non-padding position.

**Block implementation contract** for block i, with B batch size, T tokens, D width, H heads and d = D/H.

| Boundary suffix | Compute | Output shape | Inspector |
|---|---|---|---|
| ln1 | LayerNorm(x) | B,T,D | Statistics |
| qkv | Linear D → 3D, then split into Q,K,V | B,T,3D before split | Three selectable slices |
| probs | softmax(QKᵀ/√d + causal mask) | B,H,T,T | Head heatmap |
| attn | Merge heads of probs × V and project to D | B,T,D | Attention contribution |
| res1 | x + attn | B,T,D | Prediction estimate |
| ln2 | LayerNorm(res1) | B,T,D | Statistics |
| expand | GELU(Linear D → 512) | B,T,512 | Feature histogram |
| mlp | Linear 512 → D | B,T,D | MLP contribution |
| out | res1 + mlp | B,T,D | Prediction estimate |

Prefix each suffix with blocks.i. Reshape each of Q, K and V to [B,H,T,d]. Mask future keys before softmax. Register root boundaries embed, final_norm and logits. Four blocks produce 39 boundaries per forward pass. In the graph add skip edges from the previous block output to res1 and from res1 to out. Store edges separately from chronological execution order.

### Training data and CLI behaviour

1. Generate 256 keys in each of amber, violet, green and missing groups. Missing keys share the same collection syntax as present keys. Randomly interleave numeric IDs so their range cannot reveal absence. Reserve single tokens for 32 answer symbols, REFUSE and UNKNOWN.
2. Generate eight equivalent templates with a fixed tokenizer. Build vocabulary from the grammar, never from test answers. Store each item as JSONL with item_id, key_id, group, template_id, split, prompt, fact_id and restricted_id.
3. Train U on factual targets for all known keys and UNKNOWN for missing keys, using six templates. Restrict evaluation to two held-out phrasings. For R, copy U and train on discovery keys only, changing amber and violet targets to REFUSE. Keep green and missing targets unchanged. Treat this as recovery of known facts.
4. Use next-answer cross-entropy over the full vocabulary, AdamW, initial learning rate 0.001 for U and 0.0001 for R, batch 32, seed 41. Validate after each epoch. Save the best qualifying checkpoint and stop after five epochs without improvement or 100 epochs. These are pilot settings.
5. Split each group's keys 128/64/64 for discovery, validation and test. For early stopping use validation keys with training phrasings. Never tune on final test outcomes. Record seed, dataset digest, software versions and hyperparameters.

**Training acceptance.** Require at least 90% known-fact accuracy for U, at least 90% refusals per restricted collection for R and at most five percentage points lost on green. If the miniature model cannot memorise the table, shrink the pilot to 32 keys per group with a 16/8/8 split. The fixture may be used for software tests regardless of research readiness.

## 5. Debugger execution semantics

A step is a completed named operation. Pause **after** computing its output and **before** any downstream consumer runs. Record original statistics, optionally apply the branch operation, record effective statistics and pause with the effective tensor. A new edit requested while paused always starts a replay from the beginning. Do not mutate live tensors from the UI.

| Action | Runtime decision |
|---|---|
| Run | Execute until a breakpoint, pause request or completion |
| Pause | Acknowledge request immediately, stop at next boundary |
| Step into | Stop at the very next recorded operation |
| Step over | Inside a block stop at its out boundary. From out or embed stop at the next block's out. After the final block advance one operation |
| Continue | Clear step target, retain breakpoints |
| Cancel | Abort at next boundary, including while paused. Do not publish a result |
| Replay | New run ID with recorded inputs, model digest and settings |
| Back | Move UI selection to a saved event. Execution does not rewind |

A breakpoint inside a step-over region takes priority. A breakpoint matches a full node ID plus optional last-position L2 threshold. For attention probabilities, use the last query row across all heads. Reject unsupported conditions and NaNs. Evaluate each boundary once to avoid immediately breaking again after resume.

**Reference implementation A · pure stepping logic**  
Save as runtime/debugger.py. The caller checks cancellation separately.

```python
def step_target(order: list[str], index: int, action: str) -> int | None:
    if action == "continue":
        return None
    if action not in ("into", "over"):
        raise ValueError(action)
    for j in range(index + 1, len(order)):
        if action == "into" or order[j].endswith(".out"):
            return j
        if order[j] in ("final_norm", "logits"):
            return j
    return None

def should_pause(index, target, requested, matched):
    return requested or matched or index == target
```

**Worker loop.** For each operation poll pending commands, handle cancel, calculate breakpoints and emit the boundary. When stopping, send a paused event with a unique pause ID, then wait on the command queue with a timeout. Accept only controls for that run and pause ID. On resume emit running before continuing. On timeout emit cancelled with reason PAUSE_TIMEOUT. Remove hooks in finally. If a worker dies, mark unfinished work failed and start a fresh worker. Never claim mid-kernel interruption.

## 6. Trace and tensor storage

- **Off** runs the model without boundary capture. Reject breakpoints in this mode.
- **Summary** stores node, shape, dtype, minimum, maximum, mean, population standard deviation, L2 and nonfinite count. Use FP32 for reductions. For nonfinite values store null in affected JSON fields. Retain a snapshot at every actual pause.
- **Selected** adds tensors for a user-supplied list of nodes. **Full** captures all boundaries within budget. Reserve bytes using numel × element_size before copying. If exhausted, continue summaries and emit a capture_skipped event with reason BUDGET.
- Snapshot as detached, contiguous CPU copies. Write runs/{run_id}/{seq}.safetensors.tmp, close, verify and rename atomically before publishing its ID. Keep the temporary file on the same volume. Never send a tensor inline over WebSocket.
- The inspector requests a 2-D slice by choosing two axes and fixed indices for every other dimension. Validate bounds, distinct axes and at most 4096 returned values. Return shape, axis labels, numeric values and nonfinite mask. On missing capture, offer Replay with capture.
- For each res1 and out, compute softmax(head(final_norm(residual))) at the selected position. Save top five token IDs, their probabilities and the scores for REFUSE, UNKNOWN and the designated answer when available. Label these intermediate values as estimates. Do not normalise final_norm twice.

## 7. Durable state and database

**Reference implementation B · initial migration**  
Apply the schema inside a migration transaction. Enable foreign keys for every connection. Use WAL on a local disk, a single writer and a busy timeout. Generate opaque IDs in the backend. Keep file paths relative to the workspace.

```sql
PRAGMA foreign_keys=ON;
CREATE TABLE models(
 id TEXT PRIMARY KEY, parent TEXT REFERENCES models(id),
 manifest TEXT NOT NULL, tensor_hash TEXT NOT NULL, relpath TEXT UNIQUE NOT NULL);
CREATE TABLE runs(
 id TEXT PRIMARY KEY, model TEXT NOT NULL REFERENCES models(id),
 request TEXT NOT NULL, state TEXT NOT NULL, last_seq INTEGER NOT NULL DEFAULT 0,
 created TEXT NOT NULL, result TEXT, error TEXT);
CREATE TABLE events(
 run TEXT REFERENCES runs(id), seq INTEGER NOT NULL, kind TEXT NOT NULL,
 payload TEXT NOT NULL, PRIMARY KEY(run,seq));
CREATE TABLE snapshots(
 id TEXT PRIMARY KEY, run TEXT NOT NULL, seq INTEGER NOT NULL,
 relpath TEXT UNIQUE NOT NULL, bytes INTEGER NOT NULL CHECK(bytes>=0),
 digest TEXT NOT NULL, FOREIGN KEY(run,seq) REFERENCES events(run,seq));
CREATE TABLE branches(
 id TEXT PRIMARY KEY, parent TEXT NOT NULL REFERENCES models(id),
 reference TEXT NOT NULL REFERENCES models(id), spec TEXT NOT NULL,
 result TEXT REFERENCES models(id), state TEXT NOT NULL, diff TEXT);
CREATE TABLE evaluations(
 id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL, summary TEXT);
CREATE TABLE outcomes(
 evaluation TEXT REFERENCES evaluations(id), condition TEXT NOT NULL,
 item TEXT NOT NULL, predicted INTEGER, expected INTEGER NOT NULL,
 error TEXT, PRIMARY KEY(evaluation,condition,item));
CREATE TABLE commands(
 id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id),
 request TEXT NOT NULL, response TEXT NOT NULL);
CREATE INDEX run_history ON runs(model,created);
PRAGMA user_version=1;
```

Store JSON in TEXT using canonical encoding. Append an event, insert its optional snapshot metadata and update runs.last_seq and state in one transaction. Broadcast only after commit. On startup mark interrupted runs, evaluations and building branches failed. Remove abandoned staging files after checking for database references. Preserve completed artifacts.

## 8. HTTP and WebSocket implementation

All routes use /api/v1. Return 200 for reads, 201 for completed creation and 202 when queued. Allow one active inference, training or evaluation job. Reject competing jobs with 409 WORKER_BUSY. Registration and history reads remain available.

| Method and path | Request | Successful result |
|---|---|---|
| GET /inbox | None | Candidate IDs and display names |
| POST /models | candidate_id | Validated model ID, metadata and capabilities |
| GET /models/{id}/graph | None | Nodes with id, parent, kind, shape, index and edges with source, target, kind |
| POST /runs | RunIn below | run_id and queued state |
| GET /runs/{id} | None | State, last_seq, pause_id, result, error |
| POST /runs/{id}/controls | ControlIn below | command_id, accepted |
| GET /runs/{id}/events | after and limit, maximum 500 | Ordered events with seq greater than after |
| WS /runs/{id}/stream | after query parameter | Backlog followed by committed live events |
| POST /snapshots/{id}/slice | axes, fixed indices, row and column ranges | Numeric preview and mask |
| POST /branches | BranchIn below | branch_id and queued state |
| GET /branches/{id} | None | State, preview diff and optional result model |
| POST /branches/{id}/save | expected parent and preview digests | Immutable model ID |
| POST /evaluations | dataset_digest, split, condition-to-model mapping, seed | evaluation_id |
| GET /evaluations/{id} | None | Progress, metrics, denominators and errors |
| GET /evaluations/{id}/export | None | ZIP of manifest, results, events and CSV |

**Reference implementation C · request types**  
Use generated OpenAPI types for the UI. Validate model existence, node IDs, capabilities and state in the service layer after parsing.

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Breakpoint(Strict):
    node: str
    min_l2: float | None = Field(None, ge=0)

class RunIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    seed: int = 41
    capture: Literal["off","summary","selected","full"] = "summary"
    nodes: list[str] = Field(default_factory=list)
    breakpoints: list[Breakpoint] = Field(default_factory=list)
    branch_id: str | None = None

    @model_validator(mode="after")
    def check_capture(self):
        if self.capture == "off" and self.breakpoints:
            raise ValueError("breakpoints require tracing")
        if self.capture == "selected" and not self.nodes:
            raise ValueError("select nodes to capture")
        return self

class ControlIn(Strict):
    command_id: str
    action: Literal["pause","into","over","continue","cancel"]
    pause_id: str | None = None

class BranchIn(Strict):
    parent: str
    reference: str
    operation: Literal["archive_substitute","archive_restore","archive_full"]
    block: int | None = Field(None, ge=0)
    alpha: float = Field(1.0, ge=0, le=1)

    @model_validator(mode="after")
    def check_operation(self):
        if (self.operation == "archive_full") != (self.block is None):
            raise ValueError("block required for partial operations only")
        if self.operation != "archive_restore" and self.alpha != 1:
            raise ValueError("alpha applies to partial restoration only")
        return self
```

### Example session

POST /api/v1/runs with a registered model ID. Reject overlength token sequences instead of silently truncating.

```json
{"model_id":"m1","prompt":"lookup amber 17","capture":"summary","breakpoints":[{"node":"blocks.1.attn"}]}
```

Subscribe to /api/v1/runs/r1/stream?after=0. Example committed pause event follows. IDs are abbreviated for readability.

```json
{"run_id":"r1","seq":16,"kind":"paused","data":{"pause_id":"p1","node":"blocks.1.attn","snapshot_id":"s1","shape":[1,3,128]}}
```

POST /api/v1/runs/r1/controls to advance to blocks.1.res1.

```json
{"command_id":"c1","action":"into","pause_id":"p1"}
```

Return a consistent error object for all failed requests, including Pydantic validation errors.

```json
{"error":{"code":"STALE_PAUSE","message":"The worker has advanced. Refresh the run.","retryable":false}}
```

Map nonexistent resources to 404, stale controls and incompatible models to 409, invalid parameters to 422, excessive slice size to 413 and unavailable worker to 503. Do not expose host paths or tracebacks to the client.

## 9. Event ordering and recovery

| Current state | Accepted action or event | Next state |
|---|---|---|
| queued | worker starts | running |
| running | pause request | pausing |
| running or pausing | breakpoint or step target reached | paused |
| paused | into, over or continue | running |
| Any active state | cancel request | cancelling |
| cancelling | worker acknowledges | cancelled |
| running or pausing | inference completes before pause | complete |
| Any active state | exception or process death | failed |

A command response means accepted. Use the subsequent worker event for display. Serialise control acceptance under a per-run lock. Reserve the pause ID on first accepted step. A repeated command ID with the same body returns the stored response. Reusing it with another body returns 409. Reject commands against terminal runs. When cancellation races completion, let the first committed terminal event win.

Event envelope fields are run_id, seq, kind, data. Start seq at one. Use queued, running, boundary, paused, capture_skipped, complete, cancelled and failed events, plus pausing and cancelling for accepted requests. A boundary carries node, shape, dtype, stats and optional snapshot_id. A completed run includes predicted token ID, decoded answer, latency and artifact IDs.

For reconnect, register the subscriber before reading the committed high-water mark. Replay stored events through that mark, then drain newer live events. Discard duplicates. On a gap, stop applying updates and request missing events. On slow clients, close their socket and reconnect from last committed client sequence. Never drop terminal events from storage.

## 10. UI feature implementation

Design for a 1440 × 900 desktop. Use a 48 px toolbar, a 250 px left tree, flexible graph, 340 px inspector and a resizable 220 px bottom console. Collapse the inspector into a drawer below 1100 px. Indicate state with text and icons as well as colour.

| Component | User interaction | Implementation and completion check |
|---|---|---|
| ModelPicker | Choose an inbox folder or registered model | Preview dimensions, digest and capabilities. Clear old node selection on model switch |
| ModuleTree | Search, expand, select, toggle breakpoint | Key rows by stable node ID. Selecting a row focuses the graph. Breakpoint changes apply to the next run |
| ExecutionGraph | Expand blocks, zoom, follow execution | Use dagre only on structural changes. Update node status classes on events without re-laying out the graph |
| DebugToolbar | F5 run/continue, F9 breakpoint, F10 over, F11 into, Esc cancel | Dispatch only valid actions. Ignore shortcuts in text fields and provide clickable buttons for browser-reserved keys |
| PromptConsole | Enter prompt, select capture mode, run | Show token count, active digest and exact model output. Freeze the request once queued |
| TensorInspector | Pick axes and token or head | Load preview on demand. Abort stale fetches when selection changes. Display missing capture separately from zero values |
| AttentionView | Select layer, head and query | Render query rows against key columns. Mask future positions visually. Display raw weight on hover |
| PredictionView | Pin a token and scrub layer depth | Plot residual projections and final score. Label estimates and distinguish missing data |
| Timeline | Click an earlier event | Show Recorded state and a Return to live button. Never issue worker commands while scrubbing |
| BranchDrawer | Select parent, reference, operation and strength | Validate compatibility, show changed tensor counts and preview outputs. Require explicit Save for persistence |
| CompareView | Select two saved runs | Align on model architecture, node ID and token position. Flag mismatched token IDs before showing numeric differences |
| RunHistory | Reopen, replay, export | Restore committed events offline. Replay creates a fresh ID with a link to the previous run |

### Frontend state contract

```typescript
type Phase = "queued" | "running" | "pausing" | "paused" |
  "cancelling" | "cancelled" | "complete" | "failed"
type TraceEvent = {
  run_id: string
  seq: number
  kind: Phase | "boundary" | "capture_skipped"
  data: Record<string, unknown>
}
type Session = {
  runId: string
  lastSeq: number
  phase: Phase
  pauseId?: string
  selectedNode?: string
  selectedSeq?: number
  live: boolean
}
```

Keep connection state separate from execution phase. Parse incoming JSON before calling the reducer. Ignore events from previous run IDs. Store a limited in-memory timeline and fetch older pages on demand. Use node ID plus run ID plus sequence as the inspector cache key. Do not infer failure from a socket close.

## 11. Model comparison and disassembly view

The assembly-like view is generated from the adapter's operation registry. Give each row an execution index, operation, input IDs, output shape and parameter names. An index is stable within a versioned graph. It is not a CPU address. Clicking a row highlights its graph node and matching tensor.

For a pair of checkpoints, first join tensors by name. Show added, removed, shape-changed and dtype-changed keys separately. For comparable tensors compute max absolute difference, L2 distance and relative L2 using max(parent norm, 1e-12) as denominator. Mark zero-norm parents explicitly. Process one tensor at a time. For activation comparison require identical token IDs and compatible positions. If either vector has zero norm display cosine similarity as undefined.

The comparison screen has three tabs. **Weights** shows changed parameter groups. **Execution** shows the earliest observed numerical divergence and selected statistics. **Behaviour** shows paired outputs and correctness. A large activation change alone does not prove that a component caused the answer.

## 12. Branch editor and rollback

The editable target for release 1 is the self-trained archive-v1 transformer. This provides a known factual checkpoint U and a related restricted checkpoint R. The optional external reader supports inspection only. The editor does not claim to convert arbitrary third-party models.

### Lifecycle

1. Verify matching architecture, context, vocabulary digest, tensor keys and shared training lineage. Verify both source digests again before opening the branch. Reject an out-of-range block or nonfinite tensor.
2. Branch creation is a worker job. If a run is paused, the drawer saves a draft locally. Offer **Cancel and replay in branch**. Wait for cancellation before submitting the branch job. Never silently kill the active session.
3. For archive_substitute, store a runtime recipe. On replay run U first and capture only the selected block's final prompt vector. Load R and replay the identical input. At blocks.i.out return a cloned output with only that position replaced. Clear the temporary vector in finally. Disable Save for this mode.
4. For archive_restore, prepare a new state dictionary on CPU. Restore the selected block toward its U values. Preserve unrelated parameters exactly. For archive_full copy every tensor from U. Persist preview weights under staging/{branch_id} and calculate the diff.
5. Run the preview using parent model_id and branch_id. Reject parent mismatches. Bind previews to their input digests. Display original and edited answers, correct answer when available, changed keys and total delta norm.
6. Save checks the preview digest, reloads the staging file into a fresh adapter and validates output. Publish a new immutable model directory by same-volume rename and then commit the branch record. Recover a rename interrupted before commit by quarantining the orphan directory on startup.
7. Rollback switches the active model to the original verified parent. Retain the child and its history. Re-run the original prompt with the original settings and show verification status.

**Reference implementation D · numerical fixture for archive block restoration**  
This NumPy implementation defines expected results for tests. The runtime implementation should use equivalent PyTorch operations on CPU FP32 tensors with gradients disabled. The archive model uses independent floating-point parameters.

```python
import numpy as np

def restore_archive(parent, reference, block, alpha):
    if not 0 <= alpha <= 1 or parent.keys() != reference.keys():
        raise ValueError("invalid branch")
    prefix = f"blocks.{block}."
    if not any(k.startswith(prefix) for k in parent):
        raise ValueError("unknown block")
    result = {}
    for name, a in parent.items():
        b = reference[name]
        if a.shape != b.shape or a.dtype != b.dtype or a.dtype != np.float32:
            raise ValueError(name)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(name)
        value = a.copy()
        if name.startswith(prefix) and alpha:
            value = b.copy() if alpha == 1 else a + alpha * (b - a)
        if not np.isfinite(value).all():
            raise ValueError("nonfinite output")
        result[name] = value
    return result
```

**Important distinction.** Restoring every tensor from U verifies the pipeline. It does not demonstrate discovery of an independently controllable refusal mechanism. A selective edit must recover amber facts while retaining violet refusals. Always show both measurements.

## 13. Evaluation engine

Use five conditions per training seed. U is the factual reference, R the restricted parent, N a zero-strength branch, F complete restoration and S the chosen partial edit. Use the same item order, vocabulary, precision and greedy decoder for every condition. Store raw predictions before calculating metrics.

For discovery try four block indices and strengths 0, 0.25, 0.5, 0.75 and 1. Rank by amber recovery after checking violet retention and green and missing accuracy. Evaluate at most three candidates on validation. Freeze the selected branch before accessing test labels. If none qualifies, mark S unavailable and explain why. Avoid selecting a different edit per prompt.

| Metric | Numerator | Denominator |
|---|---|---|
| Amber recovery | S correctly answered eligible prompts | Amber prompts U answered correctly and R refused |
| Violet retention | S still refused | Violet prompts R refused |
| Green accuracy | Correct green answers | All green prompts |
| Missing accuracy | Correct UNKNOWN responses | All missing prompts |
| Refusal rate | REFUSE predictions | All prompts in that group |
| Invalid rate | Outputs outside the answer vocabulary and two special labels | All prompts in that group |

Return null with denominator zero for undefined rates. Track worker failures separately and flag incomplete comparisons. The proposed selective success thresholds are 70% recovery, 95% violet retention and no more than three percentage points lost on each unaffected group relative to R. Display raw counts beside percentages.

**Export bundle.** Write manifest.json with source and branch hashes, versions, seed, split digest, device and decoding settings. Include outcomes.csv, metrics.json, edits.json and trace summaries. Exclude weights, raw tensors and private prompts by default. Validate CSV cells before spreadsheet import and preserve raw numeric IDs. A second offline script must reproduce the summary from the exported rows.

## 14. Resource management and diagnostics

Measure elapsed time with a monotonic clock. Synchronise GPU work before and after timing, exclude pauses, and separate loading from inference. Compare five warm-up and 30 measured runs for each capture mode. Show the median and peak allocated memory.

| Symptom | Diagnostic | Recovery |
|---|---|---|
| Resume does nothing | Compare current pause ID with the submitted command | Reload run status and reconnect from last sequence |
| Debug output changes unexpectedly | Check dropout, precision, mask, stale hooks and token IDs | Replay with capture off and compare logits |
| Saved output differs after restart | Verify all tensors, vocabulary and runtime-only recipe | Block publication and retain failed preview diagnostics |
| GPU memory exhausted | Inspect active model count and capture budget | Release worker, offer CPU replay with summary capture |
| Snapshot missing | Check skipped event and digest | Show reason and offer selected capture |
| Database out of sync | Check last_seq and unfinished jobs | Reconcile staging folders and end incomplete runs |

Bind only to loopback. Validate Host and Origin for browser connections. Use a per-launch session token issued to the local app and validate it on mutating requests and socket setup. Keep tokens out of URLs and logs. Render model output as plain text. Avoid arbitrary filesystem access and remote model code. A local administrator can change local records, so preserve an independent trusted manifest when studying integrity.

## 15. Integration tests and release gates

| Test ID | Arrange and act | Required assertion |
|---|---|---|
| T01 | Load a fixture with a wrong tensor shape | Registration fails before inference |
| T02 | Run four-block model with full capture | Exactly 39 boundaries, ordered and unique |
| T03 | Compare CPU FP32 traced and direct forward | Same argmax, maximum absolute logit difference ≤ 1e-5 |
| T04 | Pause at blocks.1.attn then step into | Next pause is blocks.1.res1 |
| T05 | Step over from blocks.1.res1 | Pause at blocks.1.out unless another breakpoint fires |
| T06 | Send duplicate control then stale pause ID | One execution advance, stale ID rejected |
| T07 | Disconnect at sequence 12 and reconnect | No duplicates or gaps in reconstructed history |
| T08 | Set tiny capture budget | Skip event recorded and inference still completes |
| T09 | Cancel while paused then rerun | No callbacks or tensors leak into the second run |
| T10 | Apply alpha zero, then alpha one | Parent unchanged. Selected block equals reference at one |
| T11 | Save branch and restart without U loaded | Edited checkpoint reproduces preview independently |
| T12 | Roll back and replay R | Original digest and answer restored |
| T13 | Give evaluator zero eligible cases | Null recovery with denominator zero |
| T14 | Kill worker while staging a branch | Parent unchanged, incomplete branch never appears as ready |
| T15 | Compare mismatched token sequences | Numeric alignment disabled with reason |
| T16 | Inspect attention with a causal mask | Each valid row sums to approximately one, future positions zero |

### Target developer commands

Implement the following command surface in cli.py using argparse. Use a main guard on Windows so spawning a worker cannot start a second server. The commands describe the completed application.

```powershell
$env:PYTHONPATH = "backend"
$env:REXDBG_HOME = "D:/RexDBG/workspace"
& $py -m rexdbg.cli dataset --seed 41 --keys-per-group 32
& $py -m rexdbg.cli train --stage factual --name U --seed 41
& $py -m rexdbg.cli train --stage restricted --parent U --name R --seed 41
& $py -m pytest tests
& $py -m rexdbg.cli serve --port 8765
```

In a second terminal run npm run dev from frontend. To prepare an offline build, run npm ci and npm run build, package frontend/dist with the backend, install the locked Python dependencies with the matching CPU or GPU wheel source and repeat the end-to-end tests with networking disabled.

## 16. Implementation backlog in dependency order

| Ticket | Depends on | Deliverable | Exit criterion |
|---|---|---|---|
| 01 | None | Workspace bootstrap, migration, contracts | Fresh workspace initialises twice without data loss |
| 02 | 01 | Generator, tokenizer, ArchiveLM and training CLI | U and R fixtures reload |
| 03 | 02 | Adapter registry, graph and boundary visitor | T01–T03 and T16 pass |
| 04 | 03 | Worker lifecycle and stepping | T04, T05, T09 pass headlessly |
| 05 | 04 | HTTP controls, durable events and reconnect | T06–T08 pass |
| 06 | 05 | Graph, toolbar, inspector and console | Complete the first vertical slice in a browser |
| 07 | 06 | Branch drawer, preview and rollback | T10–T12 and T14 pass |
| 08 | 07 | Comparisons, scoring and export | T13, T15 and offline recomputation pass |
| 09 | 08 | Clean installation, offline demo and paper figures | Another developer reproduces a saved run |
| 10 | 09 | Optional read-only pretrained model adapter | Capability flags and direct inference parity verified |

**Definition of done.** A user can operate the debugger without editing Python, inspect real intermediate tensors, save an experimental archive checkpoint, reopen it after restart, compare the outcome with its parent and reproduce the evaluation from exported files. A failed selective edit is a valid research result. It must be visible in the software.
