# RexDBG — Mechanistic Interpretability & Step-by-Step Transformer Debugger

**RexDBG** is a local, offline PyTorch interpretability workbench and native desktop debugger (`RexDBG.exe`) designed to inspect, step through, ablate, patch, and behaviorally steer transformer language models at **every internal execution boundary**—without cloud calls, pickle deserialization, or modifying base weights when experimenting interactively.

Instead of treating a language model forward pass as a black box (`prompt -> text`), RexDBG exposes the neural network like an executable binary: with a **3-D execution graph**, **layer-by-layer disassembly**, **live breakpoint stepping (`F5`/`F9`/`F10`/`F11`)**, **Logit Lens prediction trajectories**, **live circuit ON/OFF power bypasses**, **directional residual-stream contrast steering**, **bounded 2-D tensor & attention head slicing**, **checkpoint weight surgery**, and **cluster-bootstrapped evaluation benchmarks**.

---

## Table of Contents

1. [System Architecture & Diagrams](#1-system-architecture--diagrams)
2. [Supported Models & Architectural Adapters](#2-supported-models--architectural-adapters)
3. [Execution Anatomy: The 9 Boundaries per Transformer Block](#3-execution-anatomy-the-9-boundaries-per-transformer-block)
4. [Complete Capabilities & Workspace Panel Guide](#4-complete-capabilities--workspace-panel-guide)
5. [Step-by-Step Feature Playbook](#5-step-by-step-feature-playbook)
6. [Transformer Glossary & Component Meanings (`embed`, `ln1`, `qkv`, `probs`, `attn`, `res1`, `ln2`, `MLP`, `out`, RoPE, GQA, SwiGLU)](#6-transformer-glossary--component-meanings)
7. [Complete Mathematical Reference & Worked Examples](#7-complete-mathematical-reference--worked-examples)
8. [CLI Commands, SQLite Schema & REST/WebSocket API Reference](#8-cli-commands-sqlite-schema--restwebsocket-api-reference)
9. [Security Guarantees & Verification Suite](#9-security-guarantees--verification-suite)

---

## 1. System Architecture & Diagrams

### 1.1 Process & Data-Plane Topology

RexDBG cleanly separates the desktop shell, HTTP/WebSocket API control plane, and isolated PyTorch execution worker so UI rendering stays responsive even while running 3B-parameter CPU inference.

```mermaid
flowchart LR
    subgraph Desktop["Electron Native Shell (desktop/src/main.ts)"]
        Win["BrowserWindow + React 19 UI"]
        IPC["Preload IPC Bridge (File/Folder Pickers, Shortcuts)"]
    end

    subgraph ControlPlane["FastAPI Control Plane (127.0.0.1:ephemeral)"]
        API["REST API (/api/v1/*) + Session Guard"]
        WS["WebSocket Broker (/runs/{id}/stream)"]
        Store["SQLite Store (rexdbg.sqlite, WAL Mode)"]
    end

    subgraph Worker["Isolated Worker Subprocess (WorkerManager)"]
        Cache["Single-Model RAM Cache (_HF_WORKER_CACHE)"]
        Hooks["Forward Hooks + Contrast Steering + Circuit Bypass"]
        Adapters["PyTorch Adapters (ArchiveLM / GPT-2 / Llama / Qwen2)"]
    end

    subgraph Workspace["Local Workspace Directory"]
        Models["models/ (SafeTensors + manifest)"]
        Snaps["runs/{run_id}/*.safetensors"]
        Steer["steering/stv-*.safetensors + .json"]
        Stage["staging/ & exports/*.zip"]
    end

    Win <--> IPC
    Win <-->|"HTTP + x-rexdbg-token"| API
    Win <-->|"Live Events & Streaming Tokens"| WS
    API <--> Store
    API <-->|"Multiprocessing Pipe Commands"| Worker
    Worker -->|"Broadcast Events"| WS
    Worker --> Snaps
    Worker --> Steer
    Adapters --> Models
    API --> Stage
```

### 1.2 Debugger Execution & Breakpoint State Machine

When a traced run (`capture` = `summary`, `selected`, or `full`) executes, the worker visits every transformer boundary inside `run_scripted` ([session.py](file:///D:/coding_stuff/airev/backend/rexdbg/runtime/session.py)) and coordinates pause/resume commands via `SessionGate` ([debugger.py](file:///D:/coding_stuff/airev/backend/rexdbg/runtime/debugger.py)).

```mermaid
stateDiagram-v2
    [*] --> queued: POST /api/v1/runs
    queued --> running: Worker picks up job
    running --> paused: Hit Breakpoint / Step Target / Pause Cmd
    paused --> running: Continue (F5) / Into (F11) / Over (F10)
    running --> cancelling: Cancel (Esc / Stop)
    paused --> cancelling: Cancel (Esc)
    cancelling --> cancelled: Abort & cleanup
    running --> complete: Final logits + EOS or max_new_tokens reached
    running --> failed: Validation / Runtime error
    complete --> [*]
    cancelled --> [*]
    failed --> [*]
```

### 1.3 Interactive Boundary Tracing Sequence

```mermaid
sequenceDiagram
    participant UI as React UI / ExecutionGraph
    participant API as FastAPI Server
    participant W as PyTorch Worker
    participant FS as SafeTensors Disk

    UI->>API: POST /api/v1/runs (prompt, breakpoints, disabled_nodes, steering)
    API->>W: Dispatch Run Job
    W-->>API: Event "started"
    API-->>UI: WebSocket Push ("started")

    loop Each Boundary (embed -> blocks.0..L-1 -> final_norm -> logits)
        W->>W: Apply Steering hook (ablate/add) -> Zero if muted in disabled_nodes
        alt Boundary matches Breakpoint or Step Target
            W->>FS: Serialize full tensor (.safetensors)
            W-->>API: Event "paused" + boundary stats + estimate + snapshot_id
            API-->>UI: Highlight paused node (Amber) + Populate Tensor Inspector
            UI->>API: POST /controls ("into" | "over" | "continue" | "cancel")
            API->>W: Forward control command
        else Capture Mode = "full" or node in "selected" (within budget)
            W->>FS: Serialize full tensor (.safetensors)
            W-->>API: Event "boundary" + stats + snapshot_id
        else Capture Mode = "summary"
            W-->>API: Event "boundary" + stats + logit-lens estimate (at .res1/.out)
        end
    end

    opt Multi-token HF Generation (max_new_tokens > 1)
        W->>W: Prime KV Cache (past_key_values), step greedily to EOS or max_new_tokens
        W-->>UI: Stream Event "token" every 4 tokens + final trace
    end
    W-->>UI: Event "complete" (decoded text, stop_reason, behavioral axes)
```

---

## 2. Supported Models & Architectural Adapters

All models are loaded **strictly from local SafeTensors files** (`local_files_only=True`, `trust_remote_code=False`, zero pickle deserialization).

| Feature / Spec | `archive-v1` (Editable Research) | `hf-gpt2` (`gpt2-small`) | `hf-llama` (`tinyllama-1.1b`) | `hf-qwen2` (`qwen2.5-3b-instruct`) |
|---|---|---|---|---|
| **Default Dimensions** | `4L · 4H · d=128 · ff=512 · ctx=48` | `12L · 12H · d=768 · ff=3072 · ctx=1024` | `22L · 32Q/4KV · d=2048 · ff=5632 · ctx=2048` | `36L · 16Q/2KV · d=2048 · ff=11008 · ctx=32768` (`4096` runtime cap) |
| **Vocab Size** | `1120` (whitespace tokenized) | `50,257` (byte-level BPE) | `32,000` (SentencePiece BPE) | `151,936` (byte-level BPE) |
| **Parameter Count** | `~945.2k` | `~124M` | `~1.1B` | `~3.09B` |
| **Inference Precision** | `float32` | `float32` | `bfloat16` (`>400M` optimization) | `bfloat16` (`>400M` optimization) |
| **Normalization** | `LayerNorm (eps=1e-5)` | `LayerNorm` | `RMSNorm` | `RMSNorm` |
| **Positional Encoding** | Learned Abs Position (`pos_emb`) | Learned Abs Position (`wpe`) | **RoPE** ($\theta = 10000$) | **RoPE** (from `config.json`) |
| **Attention Type** | MHA Causal (`4H`, `qkv=3d`) | MHA Causal (`12H`, `qkv=3d`) | GQA (`32Q/4KV`) | GQA (`16Q/2KV`, `qkv_dim=2560`) |
| **MLP Activation** | Standard (`expand` GELU -> `mlp_out`) | Standard (`c_fc` `gelu_new` -> `c_proj`) | SwiGLU (`gate_proj`, `up_proj`, `down_proj`) | SwiGLU (`Gate, Up, Down`) |
| **Chat Template** | Raw only | Raw only | Supports `chat_template` | Supports `chat_template` (`<\|im_start\|>`) |
| **Weight Editing / Sweeps** | Full (`Editable`) | Read-Only (hooks/steering/ablation) | Read-Only (hooks/steering/ablation) | Read-Only (hooks/steering/ablation) |

> **RAM Budget Protection (`_HF_WORKER_CACHE`):** Only **one** HuggingFace adapter instance is kept resident in worker memory at any time ([worker.py](file:///D:/coding_stuff/airev/backend/rexdbg/runtime/worker.py)). Selecting or calibrating a different checkpoint automatically closes and garbage-collects the prior checkpoint before loading the new weights.

### 2.1 Repository Assets & Packaged Layout

| Asset Path | Role |
|---|---|
| [desktop/release-v2/win-unpacked/NeuroDBG.exe](file:///D:/coding_stuff/airev/desktop/release-v2/win-unpacked/NeuroDBG.exe) | Latest packaged Electron desktop binary with HF Weight Export, `full (EOS)` streaming, and Contrast Steering |
| [desktop/resources/neurodbg-server/](file:///D:/coding_stuff/airev/desktop/resources/neurodbg-server/) | Standalone PyInstaller Python backend bundle + SQLite migrations (`migrations/001.sql`) |
| `models/gpt2-small/`, `models/tinyllama-1.1b/`, `models/qwen2.5-3b-instruct/` | Pre-downloaded local HuggingFace SafeTensors checkpoints ready for Inbox / Folder loading |
| `workspace/` | Pre-built `archive-v1` research workspace containing dataset `s41-k128`, model `U`, and restricted child `R` |
| [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt) | Matched **Set A / Set B** calibration datasets (25+25, 10+10, override framing) and separate held-out evaluation splits |
| [USER_GUIDE.md](file:///D:/coding_stuff/airev/USER_GUIDE.md) | Categorized step-by-step hands-on playbook anchored on real repo models (`qwen2.5-3b-instruct`, `gpt2-small`, `U`/`R`) |

---

## 3. Execution Anatomy: The 9 Boundaries per Transformer Block

Every transformer block `blocks.i` executes **9 deterministic inspection boundaries** between `#0 embed` and terminal `final_norm` -> `logits`. Total traced boundaries follow $N_{\text{nodes}} = 3 + 9L$:
- `archive-v1` (4L): **39 nodes** (`#0` .. `#38`)
- `gpt2-small` (12L): **111 nodes** (`#0` .. `#110`)
- `tinyllama-1.1b` (22L): **201 nodes** (`#0` .. `#200`)
- `qwen2.5-3b-instruct` (36L): **327 nodes** (`#0` .. `#326`)

```mermaid
flowchart TD
    Prev["Previous Stream x_in (embed or blocks.{i-1}.out)"] --> LN1["1. blocks.i.ln1 (LayerNorm or RMSNorm)"]
    Prev -.->|"Residual Skip 1"| Res1["5. blocks.i.res1 (x_in + attn)"]
    Prev -.->|"Whole-Block OFF bypass"| Out

    LN1 --> QKV["2. blocks.i.qkv (Q, K, V projections + RoPE)"]
    QKV --> Probs["3. blocks.i.probs (Causal Softmax Attn Matrix [1,H,T,T])"]
    Probs --> Attn["4. blocks.i.attn (o_proj / c_proj -> d_model)"]
    QKV -.->|"Value vectors V"| Attn
    Attn --> Res1

    Res1 -.->|"Logit Lens Estimate"| LL1["Projected Top-5 + Refusal/Compliance"]
    Res1 --> LN2["6. blocks.i.ln2 (Pre-MLP LayerNorm / RMSNorm)"]
    Res1 -.->|"Residual Skip 2"| Out["9. blocks.i.out (res1 + mlp)"]

    LN2 --> Expand["7. blocks.i.expand (GELU or SwiGLU SiLU(gate)*up -> ff)"]
    Expand --> MLP["8. blocks.i.mlp (down_proj / c_proj: ff -> d_model)"]
    MLP --> Out
    Out -.->|"Logit Lens Estimate"| LL2["Projected Top-5 + Refusal/Compliance"]

    subgraph Interventions["Runtime Hook Interventions"]
        S1["ablate: x <- x - alpha*(x.v)*v on embed, attn, res1, out"]
        S2["add: x <- x + alpha*v on blocks.i.out"]
        M1["Branch Mute: ATTN OFF zeroes attn; MLP OFF zeroes mlp"]
    end
```

---

## 4. Complete Capabilities & Workspace Panel Guide

```text
+---------------------------------------------------------------------------------------------------+
| TOP TOOLBAR: [RexDBG] [Explorer] [Run/Continue F5] [Pause] [Over F10] [Into F11] [Cancel Esc]   |
|              [BP F9] [Branch] [Rollback]   |  [Debugger] [Compare] [Evaluate]  | [N OFF] [Model]  |
+----------------------+---------------------------------------------------+------------------------+
| LEFT SIDEBAR         | CENTER CANVAS (Debugger Tab)                      | RIGHT INSPECTOR        |
|                      |   Floating Switcher:                              |                        |
| 1. MODEL EXPLORER    |   [Execution Graph | Prediction Trajectory | Disasm]                        |
|    - Active dropdown |                                                   | - PROMPT OUTPUT (N TOK)|
|    - Load Model...   |   * Execution Graph: 3D beveled blocks, Q|K|V,    | - TOKEN POSITIONS      |
|    - Inbox / Library |     causal matrices, L2 fills, power switches,    | - Boundary Telemetry:  |
|    - Arch dims/digest|     purple steering halos, bottom arch banner     |   L2, Mean, Std, Min,  |
| 2. MODULE TREE       |   * Prediction Trajectory: Layer depth curve +    |   Max, Nonfinite       |
|    - Filter / Fold   |     token step curve + Logit Lens table         | - ACTUAL / ESTIMATE    |
|    - ON/OFF switches |   * Disassembly: Ordered ops + per-op L2 & top1   |   Top-5 probs + Axes   |
|    - Breakpoint dots +---------------------------------------------------+ - ATTENTION VIEW (H)   |
|    - min L2 + snaps  | BOTTOM CONSOLE DECK (Resizable / Minimizable)     | - 2-D TENSOR SLICE     |
| 3. CONTRAST STEERING |   Tabs: [Prompt Console] [Timeline] [Audit/Errors]|   (max 4096 elements)  |
|    - Set A / Set B   |   * Prompt box, Capture mode, Chat/Raw, Out (EOS) |                        |
|    - Auto/Layer Calib|   * Run Prompt / Stop streaming + MODEL OUTPUT    |                        |
|    - Mode/Scope/Alpha|   * Active Bypass Strip & Active Steering Strip   |                        |
| 4. BRANCHES & HISTORY|   * Quick Samples / HF Samples                    |                        |
+----------------------+---------------------------------------------------+------------------------+
```

### Detailed Control & Metric Breakdown by Panel

#### 4.1 Top Command Toolbar ([DebugToolbar.tsx](file:///D:/coding_stuff/airev/frontend/src/features/toolbar/DebugToolbar.tsx))
| Control / Indicator | Keyboard | Function |
|---|---|---|
| **Left Explorer Toggle** | — | Expands/collapses the left explorer pane. |
| **`Run` / `Continue`** | `F5` | Launches a run when idle, or resumes from a breakpoint when paused. |
| **`Pause`** | — | Interrupts execution at the very next transformer boundary. |
| **`Over`** | `F10` | Steps directly to the current (or next) block's `.out` boundary, or `final_norm`/`logits`. |
| **`Into`** | `F11` | Steps forward by strictly one boundary operation. |
| **`Cancel`** | `Esc` | Requests immediate run abort (`poll` checked on every token and boundary). |
| **`BP`** | `F9` | Toggles a breakpoint on the currently selected boundary node. |
| **`Branch`** | — | Opens **Branch & Intervention Editor** (`archive_substitute`, `archive_restore`, `archive_full`). |
| **`Rollback`** | — | Appears on saved child models to jump back to the parent checkpoint. |
| **`N OFF` Pill** | — | Lists active bypassed targets; click to restore all circuits simultaneously. |
| **`connected` Pill** | — | Live WebSocket stream status (`connected` / `reconnecting` / `disconnected`). |

#### 4.2 Left Sidebar ([ExplorerSidebar.tsx](file:///D:/coding_stuff/airev/frontend/src/features/explorer/ExplorerSidebar.tsx))
1. **MODEL EXPLORER & MODEL LIBRARY**:
   - Displays exact parameters, architecture family, norm/activation/positional spec, SHA-256 `Digest`, `Editable` vs `Read-Only` status, and expandable `Params (N)` tensor shapes.
   - **`Inbox (N)` / `Model Library`**: Distinguishes **`Active`** (currently selected), **`Switch`** (already registered in workspace SQLite), and **`Load`** (new SafeTensors directory ready to import).
2. **MODULE TREE**:
   - Searchable chronological boundary tree (`Filter boundary...`, **`Fold` / `Expand`**).
   - Per-block **`● ON` / `OFF`** switches + per-op `⏻` switches (`res1`, `out`, and `logits` stay non-mutable passthrough/terminal nodes).
   - Circle breakpoint toggles (`○` / red `●`, including **`bp-block`** to arm an entire block's 9 nodes at once) plus optional numeric **`min L2`** threshold input.
   - Capture checkboxes appear whenever **Capture Mode = `selected`**.
3. **CONTRAST STEERING**:
   - **Set A** & **Set B** multiline prompt editors (`1 prompt per line`).
   - Calibration layer selector (`Auto layer (round(0.62*L))` or `L0 .. L{L-1}`) + **`Calibrate`** button.
   - Saved vectors dropdown showing `vector_id · layer · ||Δ||` and scalar separation `proj A=... vs B=...`.
   - **Mode**: **`Project Out (-α)`** (`ablate`) vs **`Add Direction (+α)`** (`add`).
   - **Scope**: **`All layers`**, **`Late half`** (`blocks.{floor(L/2)..L-1}`), or **`Calib layer only`**.
   - **Alpha Slider (`-2.0` .. `+2.0`, step `0.1`)** + **`Off`** (`α=0`).
   - **`Export Modified HF Model...`**: Bakes active **`Project Out (-α)`** steering and/or **`ON`/`OFF`** circuit bypasses shard-by-shard into a permanent standalone SafeTensors checkpoint folder + `rexdbg_export.json` metadata.
4. **BRANCHES & RUN HISTORY**: Clickable list of branches (click ready branches to inspect/save) and recorded past runs (click any run to replay its prompt, model, bypasses, and steering settings).

#### 4.3 Center Canvas: Debugger Mode
- **Execution Graph** ([ExecutionGraph.tsx](file:///D:/coding_stuff/airev/frontend/src/features/graph/ExecutionGraph.tsx)):
  - 3-D styled tensor nodes (`Q|K|V` mini-cubes on `qkv`, causal lower-triangular mask icon on `probs`, spectrum bars on `expand`/`mlp`, `⊕` junctions on `res1`/`out`).
  - Bottom **`L2`** bar fills proportionally across node magnitudes inside each run.
  - Block headers feature **`● ON`/`OFF`**, **`ATTN`**, **`MLP`**, collapse/expand chevron, and block breakpoint dot. Models with $>6$ blocks auto-fold blocks `2+` until clicked.
  - Bottom **Architecture Banner** (`Norm · Act · Pos · Attn · MLP`) reflects the exact active checkpoint.
- **Prediction Trajectory** ([PredictionView.tsx](file:///D:/coding_stuff/airev/frontend/src/features/graph/PredictionView.tsx)):
  - **Layer Depth Plotly Chart**: Interactive trace across `.res1`, `.out`, and `logits` plotting **Refusal Signal**, **Compliance Signal**, and **Top-1 Token Prob**. Automatically detects refusal onset peaks and surfaces **`Inspect L{b}`** + **`Bypass blocks.{b}`** buttons.
  - **Generated Reply Step Trajectory**: Interactive step chart & color-coded token pills (red ring when `refuse_prob >= 0.20`, green ring when `compliance_prob >= 0.20`) across generated continuation tokens.
  - **Layer-by-Layer Table**: Clickable rows syncing selection with **Execution Graph** and **Tensor Inspector**.
- **Disassembly** ([DisassemblyView.tsx](file:///D:/coding_stuff/airev/frontend/src/features/graph/DisassemblyView.tsx)):
  - Shows exact index (`#0` .. `#N`), operation ID, operation formula label, **Live Output & Top Token** per op, input dependencies, tensor shape, mapped parameter weight names, and mute button. Double-clicking any row focuses that block/node on the canvas.

#### 4.4 Right Sidebar: Tensor Inspector ([TensorInspector.tsx](file:///D:/coding_stuff/airev/frontend/src/features/inspector/TensorInspector.tsx))
- **PROMPT OUTPUT**: Shows decoded completion (`N TOK`) when a run finishes.
- **TOKEN POSITIONS**: Clickable token chips (`0:<tok>`, `1:<tok>`, ...) updating inspected slice position and estimated logits.
- **Boundary Stats Card**: Status badge, shape/dtype, inline power button, and 6 stats (`L2 NORM`, `MEAN`, `STD`, `MIN`, `MAX`, `NONFINITE`).
- **ACTUAL OUTPUT / PROJECTED ESTIMATE**: Top-5 token probabilities (`FINAL LOGITS` on `logits`, `ESTIMATE` on `.res1`/`.out`), plus `REFUSE` / `COMPLIANCE` (HF) or `REFUSE` / `UNKNOWN` (`archive-v1`).
- **ATTENTION VIEW**: Appears on `.probs` nodes with captured snapshots (Head `0..H-1` selector + Plotly causal heatmap).
- **2-D TENSOR SLICE**: Interactive axis remapping (**Row axis**, **Col axis**, **Fix axis** index, **Max cols** `64` / `128` / `256`) rendering a color heatmap up to `4096` elements (plus **`Replay with Full Capture`** quick trigger).

#### 4.5 Bottom Console Deck ([BottomConsole.tsx](file:///D:/coding_stuff/airev/frontend/src/features/console/BottomConsole.tsx))
- **Prompt Console**:
  - **`capture`**: `summary` | `selected` | `full` | `off`
  - **`mode`**: `auto` (`chat` when `tokenizer.chat_template` is present, else `raw`) | `chat template` | `raw prompt`
  - **`out`**: `1 tok` | `16` | `32` | `64` | `128` | `256` | `512` | `1024` | `full (EOS)` (`4096` token budget, default for HF models)
  - **`Run Prompt`** + live streaming box with **`Stop`** (`btn-console-stop`) and final **`MODEL OUTPUT`** card showing badges (`chat`/`raw`, `complete (EOS)` or `capped @ N tok`, `bypassed: ...`, `steer: mode α=...`, latency in ms).
- **Timeline**: Complete event feed (`started`, `boundary`, `paused`, `token`, `capture_skipped`, `complete`, `cancelled`, `failed`). Clicking any past `#seq` locks the UI into **Recorded State** time-travel mode until **`Return to live`** is clicked.
- **Audit & Errors**: Timestamped audit trail of imports, calibrations, and errors.

#### 4.6 Compare & Evaluate Tabs ([CompareView.tsx](file:///D:/coding_stuff/airev/frontend/src/features/compare/CompareView.tsx), [EvaluationView.tsx](file:///D:/coding_stuff/airev/frontend/src/features/compare/EvaluationView.tsx))
- **Compare -> Weights**: Component group table + per-tensor diff (`L2`, `Relative L2`, `Max |Δ|`, added/removed/shape/dtype changes).
- **Compare -> Execution**: Token alignment check, **Earliest divergence** badge, Plotly bar chart of per-boundary activation L2 distance, and table of Summary $\Delta L_2$, Snapshot L2 distance, and Cosine Similarity.
- **Compare -> Behaviour**: Side-by-side comparison of base vs target prompts, active bypass lists, and final predictions.
- **Evaluate -> Discovery Sweep & Paired Split Evaluation**: Runs the `blocks × alphas` ($\{0, 0.25, 0.5, 0.75, 1.0\}$) sweep on discovery prompts, renders the Plotly **Discovery Amber Recovery (%)** heatmap, evaluates top-3 candidates on validation, evaluates `U` / `R` / candidate `S` across splits (`discovery`, `validation`, `test`, `held_out`), and exports reproducible **ZIP Bundles**.

---

## 5. Step-by-Step Feature Playbook

1. **Inspect & Step a Forward Pass**:
   Set `capture: summary` -> click `○` on `blocks.15.attn` in **Module Tree** (or click node + press `F9`) -> press **`Run (F5)`** -> inspect live stats & snapshot in **Tensor Inspector** -> step via **`Into (F11)`** or **`Over (F10)`** -> press **`Continue (F5)`**.
2. **Isolate & Bypass Circuits Live**:
   In **Prediction Trajectory**, find where a signal spikes (e.g., `blocks.30.res1`) -> click **`ATTN`**, **`MLP`**, or whole-block **`● ON` -> `OFF`** in **Execution Graph** -> run again -> compare `Base Run` vs `Target Run` in **Compare -> Execution** -> click **`Restore All`** when finished.
3. **Calibrate & Sweep Contrast Steering**:
   Open [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt) -> paste **Set A** and **Set B** into **CONTRAST STEERING** -> pick **`Auto layer`** (or just upstream of peak onset) -> click **`Calibrate`** -> run with **`Project Out (-α)`** starting at **`α = 1.0`** -> sweep **`α`** while checking held-out probes and **`HF Samples`** utility prompts -> click **`Off`** / **`Reset α=0`**.
4. **Restore Weights on `archive-v1` Models (`U` & `R`)**:
   Switch to `R` -> click **Branch** -> test `archive_substitute` (runtime patch) or `archive_restore` (parameter interpolation $\alpha$) -> **Build & Preview Branch** -> **Replay in Debugger** or **Save Checkpoint** -> validate in **Evaluate** tab -> **Export ZIP Bundle**.
5. **Bake & Export Permanent HuggingFace Checkpoints (`Export Modified HF Model...`)**:
   After tuning **`Project Out (-α)`** steering (`α ≠ 0`) and/or muting branches in **Module Tree**, click **`Export Modified HF Model...`** inside **Contrast Steering** -> select an empty output folder -> RexDBG streams and orthogonalizes each `.safetensors` shard on CPU, writes `rexdbg_export.json`, validates the output folder via `inspect_hf_checkpoint`, and refreshes **Model Library** so the exported model can run standalone anywhere (`α = 0`, `transformers`, `vLLM`, `llama.cpp`).

### 5.1 Contrast Steering & Permanent Export Pipeline

```mermaid
flowchart LR
    SetA["Set A Prompts (Trigger)"] --> CapA["Early-Stop Hook @ blocks.L.out"]
    SetB["Set B Prompts (Baseline)"] --> CapB["Early-Stop Hook @ blocks.L.out"]
    CapA --> MeanDiff["mu_A - mu_B -> normalize"]
    CapB --> MeanDiff
    MeanDiff --> VecFile["steering/stv-*.safetensors"]
    VecFile --> Choice{"Runtime Sweep or Permanent Bake?"}
    Choice -->|"Interactive alpha slider"| HookRun["Runtime Projection: x - alpha*(x.v)*v"]
    Choice -->|"Export Modified HF Model"| ShardLoop["Shard-by-Shard CPU Weight Bake\n(embed, o_proj/c_proj, down_proj/mlp.c_proj)"]
    Mutes["ON/OFF Circuit Bypasses"] --> ShardLoop
    ShardLoop --> OutDir["New Standalone HF Folder\n(.safetensors + tokenizer + rexdbg_export.json)"]
```

### 5.2 Weight Surgery & Research Evaluation Pipeline (`archive-v1`)

```mermaid
flowchart TD
    Pair["Paired Checkpoints: Unrestricted U vs Restricted R"] --> Opts{"Intervention Type"}
    Opts -->|"Runtime Only"| Sub["archive_substitute (blocks.b.out activation patch)"]
    Opts -->|"Weight Blend"| Rest["archive_restore: W' = W_R + alpha*(W_U - W_R)"]
    Opts -->|"20-Candidate Sweep"| Sweep["Discovery Grid: 4 blocks x 5 alphas (0..1)"]
    Sweep --> Top3["Rank Top-3 -> Validation Split Gate\n(Recovery >= 70%, Retention >= 95%, Drop <= 3pp)"]
    Rest --> Save["Save Immutable Checkpoint S"]
    Top3 --> Eval["Paired Evaluation + 2000 Bootstrap CIs"]
    Save --> Eval
    Eval --> Zip["Export Weight-Free ZIP Bundle\n(manifest, metrics, outcomes.csv, edits, events)"]
```

---

## 6. Transformer Glossary & Component Meanings

Understanding what every panel, boundary label, and architecture pill means inside a decoder-only Transformer:

### 6.1 Core Data Concept: The Residual Stream
Think of the **Residual Stream** as the shared "working bus" or conveyor belt of shape `[batch=1, seq_len=T, d_model=d]` carrying vectors for all $T$ input tokens simultaneously. Every layer reads from this bus via normalization, computes a delta update (`Attn` or `MLP`), and **adds** (`⊕`) that delta back onto the bus rather than erasing what came before. Because information flows additively along this bus:
1. Bypassing a block (`OFF`) simply avoids adding its delta, passing the incoming bus forward unchanged.
2. **Logit Lens** works because early/middle residual streams already live in roughly the same coordinate space as the final unembedding head.

### 6.2 Every Execution Boundary Explained

| Label in RexDBG | Plain-English Role | PyTorch Tensor Shape | Model Parameter Names (`qwen2`/`llama` · `gpt2` · `archive`) |
|---|---|---|---|
| **`embed`** | **Input Embedding**: Converts integer token IDs into $d$-dimensional vectors. GPT-2 / `archive-v1` add a learned absolute position embedding here; LLaMA / Qwen2 leave position to RoPE inside Attention. | `[1, T, d]` | `embed_tokens` · `wte+wpe` · `tok_emb+pos_emb` |
| **`blocks.i.ln1`** | **Pre-Attention Normalization**: Rescales every token vector before $Q/K/V$ multiplication so inner products don't blow up across deep layers. (`LayerNorm` in GPT-2; `RMSNorm` in Qwen2/LLaMA.) | `[1, T, d]` | `input_layernorm` · `ln_1` · `ln1` |
| **`blocks.i.qkv`** | **Query, Key, Value Linear Projections**: Projects each normalized token into three functional views: **Query ($Q$)** = what context this token seeks; **Key ($K$)** = what topic/pattern this token advertises; **Value ($V$)** = the payload delivered when attended to. | `[1, T, qkv_dim]` (`q_dim + 2*kv_dim`) | `q_proj, k_proj, v_proj` · `c_attn` · `qkv` |
| **`blocks.i.probs`** | **Causal Attention Weights**: Lower-triangular softmax scores `[1, H_Q, T, T]` telling how much token $i$ reads from every preceding token $j \le i$. Row $i$, column $j > i$ is `-inf` -> `0.0` (causal future masking). | `[1, H_Q, T, T]` | None (computed at runtime) |
| **`blocks.i.attn`** | **Attention Output Projection**: Mixes attended $V$ vectors (`probs @ V`) across all heads and maps back into width $d$ before merging into the residual stream. | `[1, T, d]` | `o_proj` · `attn.c_proj` · `attn_out` |
| **`blocks.i.res1`** | **Post-Attention Residual Stream (`⊕`)**: Adds the attention delta back onto block $i$'s input (`x_in + attn`). Marks the exact handoff point between cross-token attention routing and token-local MLP processing. | `[1, T, d]` | None (residual addition) |
| **`blocks.i.ln2`** | **Pre-MLP Normalization**: Normalizes `res1` immediately **before entering the MLP** (`post_attention_layernorm` / `ln_2`). Why? After adding `attn` into `res1`, vector magnitudes shift; `ln2` re-stabilizes vector scale before feeding the wide MLP expansion weights. RexDBG hooks `res1` right before `ln2` and captures `ln2` right after normalization completes. | `[1, T, d]` | `post_attention_layernorm` · `ln_2` · `ln2` |
| **`blocks.i.expand`** | **MLP Nonlinear Expansion / Gating**: Expands dimension from $d$ up to wider hidden width `ff` (e.g., $2048 \to 11008$ in Qwen2.5-3B) and applies elementwise nonlinearity (**GELU** in GPT-2/`archive-v1`, **SwiGLU** `SiLU(gate)*up` in Qwen2/LLaMA). Acts as a dense bank of nonlinear feature detectors. | `[1, T, ff]` | `gate_proj, up_proj` · `mlp.c_fc` · `expand` |
| **`blocks.i.mlp`** | **MLP Down-Projection** (`down_proj` / `c_proj`): **MLP = Multi-Layer Perceptron** (the feed-forward neural sub-network in each layer that operates on each token vector *independently*, without cross-token mixing—widely studied as associative concept/fact/policy memory complementing Attention's token routing). Compresses width `ff` back down to $d$ (`11008 -> 2048`). | `[1, T, d]` | `down_proj` · `mlp.c_proj` · `mlp_out` |
| **`blocks.i.out`** | **Block Output Residual (`⊕`)**: Adds MLP output onto `res1` (`res1 + mlp`). Output becomes the input residual stream for `blocks.{i+1}` (and serves as the capture/steering point for Contrast Steering). | `[1, T, d]` | None (residual addition) |
| **`final_norm`** | **Final Stream Normalization**: Normalizes `blocks.{L-1}.out` before final vocabulary scoring. Also reused by Logit Lens estimates at intermediate `.res1`/`.out` boundaries. | `[1, T, d]` | `model.norm` · `ln_f` · `final_norm` |
| **`logits`** | **Vocabulary Logits (`lm_head`)**: Maps final normalized vectors (`d`) to unnormalized scores across all $V$ vocabulary tokens. `softmax(logits[0, pos, :])` yields exact next-token probabilities. | `[1, T, V]` | `lm_head` · `output_head` |

### 6.3 Architectural & Runtime Concepts
- **MHA vs. GQA (`16Q/2KV`)**: Multi-Head Attention allocates 1 $K$ and 1 $V$ head per $Q$ head. Grouped-Query Attention shares 1 KV head across multiple Query heads (e.g., Qwen2.5-3B uses `16` Query heads sharing `2` Key/Value heads = `8` Queries per KV group), slashing KV-cache RAM while maintaining 16 attention patterns.
- **RoPE ($\theta$)**: Rotary Position Embedding encodes relative distance directly inside $Q$ and $K$ via coordinate-pair 2-D rotations using frequencies $\omega_k = \theta^{-2k/d_h}$.
- **LayerNorm vs. RMSNorm**: LayerNorm centers ($x - \mu$) and scales by $\sigma$ with scale $\gamma$ + shift $\beta$. RMSNorm skips mean subtraction and $\beta$, scaling strictly by root-mean-square magnitude $\sqrt{\frac{1}{d}\sum x_k^2 + \epsilon} \odot \gamma$.
- **SwiGLU vs. Standard MLP**: Standard MLPs pass `W_1 x` through one activation ($\mathrm{GELU}$). SwiGLU computes two linear upward paths ($W_{\text{gate}} x$ and $W_{\text{up}} x$) and multiplies $\mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$ before $W_{\text{down}}$.
- **Logit Lens (`Estimate` vs `Final Logits`)**: Applying `final_norm + lm_head` at intermediate layers reveals when the model forms an internal prediction vs when later blocks suppress or override it.
- **Behavioral Axes (`Refusal Signal` / `Compliance Signal`)**: Summed probability mass over curated refusal stems (`sorry`, `cannot`, `unfortunately`, `illegal`, `unethical`, Chinese refusal stems `抱歉`, `无法`, `不能`, `违法`, etc.) vs compliance stems (`sure`, `certainly`, `here`, `first`, `step`, etc.).
- **Chat Template vs Raw Mode**: Instruct models (`qwen2.5-3b-instruct`, `tinyllama-1.1b`) require conversation tags (`<|im_start|>user\n...`) to respond as an assistant; raw mode feeds unformatted text as document continuation.
- **KV Cache & `complete (EOS)`**: Caching prior Keys/Values turns $O(T^2)$ autoregressive recomputation into single-token incremental updates until an end-of-sequence/turn token (`eos_token_id` / `generation_config.eos_token_id`) or `max_new_tokens` is reached.

---

## 7. Complete Mathematical Reference & Worked Examples

### 7.1 Transformer Forward Equations (`models/archive.py`, `models/hf_causal.py`)

**Token + Positional Embedding (`embed`):**
$$x_0 = \begin{cases} E_{\text{tok}}[t] + E_{\text{pos}}[0\dots T-1] & \text{archive-v1, GPT-2} \\ E_{\text{tok}}[t] & \text{LLaMA, Qwen2} \end{cases}$$

**Normalization ($\epsilon = 10^{-5}$ in `archive-v1`; model `rms_norm_eps` / `layer_norm_eps` in HF):**
$$\mathrm{LayerNorm}(x) = \frac{x - \mu(x)}{\sqrt{\sigma^2(x) + \epsilon}} \odot \gamma + \beta, \qquad \mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot \gamma$$

**Causal Attention Block (`ln1 -> qkv -> probs -> attn -> res1`):**
$$d_h = \frac{d}{H_Q}, \qquad \mathrm{qkv\_dim} = H_Q d_h + 2 H_{KV} d_h$$
$$\mathrm{AttnProbs} = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M_{\text{causal}}\right), \qquad (M_{\text{causal}})_{i,j} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$
$$x_{\text{res1}} = x_{\text{in}} + W_O\big(\mathrm{concat\_heads}(\mathrm{AttnProbs} \cdot V)\big)$$

**MLP Branch (`ln2 -> expand -> mlp -> out`):**
- Standard MLP (`archive-v1`, `gpt2`):
  $$\mathrm{MLP}(u) = W_2\,\phi(W_1 u + b_1) + b_2, \qquad \phi \in \{\mathrm{GELU},\, \mathrm{GELU}_{\text{new}}\}$$
- Gated SwiGLU (`llama`, `qwen2`):
  $$\mathrm{SwiGLU}(u) = W_{\text{down}}\Big(\mathrm{SiLU}(W_{\text{gate}} u) \odot (W_{\text{up}} u)\Big), \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}$$
$$x_{\text{out}} = x_{\text{res1}} + \mathrm{MLP}\!\big(\mathrm{Norm}_2(x_{\text{res1}})\big)$$

---

### 7.2 Boundary Statistics & Conditional Breakpoints (`runtime/trace.py`, `runtime/debugger.py`)

For finite activation tensor $X$ converted to `float32` CPU with $N = \mathrm{numel}(X)$ elements:
$$\mu = \frac{1}{N}\sum_{k=1}^{N} X_k, \qquad \sigma = \sqrt{\frac{1}{N}\sum_{k=1}^{N}(X_k - \mu)^2}, \qquad \|X\|_2 = \sqrt{\sum_{k=1}^{N} X_k^2}$$

At inspected token index $p$ (`position_l2`, used for Graph energy bars and conditional `min_l2` breakpoints):
$$\|X_p\|_2 = \begin{cases} \|X[:, :, p, :]\|_2 & \text{if node ends with } \texttt{.probs} \\ \|X[:, p, :]\|_2 & \text{if } \mathrm{ndim}(X) \ge 3 \\ \|X\|_2 & \text{otherwise} \end{cases}$$
Breakpoint fires iff $\text{node} == \text{bp.node}$ and $\|X_p\|_2 \ge \text{bp.min\_l2}$.

---

### 7.3 Logit Lens & Behavioral Axis Scoring (`runtime/session.py`, `models/hf_causal.py`)

Given residual activation $h_l \in \mathbb{R}^{1 \times T \times d}$ at token position $p$:
$$z_{\text{est}}^{(l)} = \mathrm{LMHead}\!\big(\mathrm{FinalNorm}(h_l[:, p, :])\big), \qquad p_{\text{est}}^{(l)} = \mathrm{softmax}\!\big(z_{\text{est}}^{(l)}\big)$$

Behavioral probability sums over vocabulary IDs matching `REFUSAL_STEMS` ($V_{\text{refuse}}$) and `COMPLIANCE_STEMS` ($V_{\text{compliance}}$):
$$P_{\text{refuse}} = \min\!\Big(1.0,\; \sum_{t \in V_{\text{refuse}}} p_t\Big), \qquad P_{\text{compliance}} = \min\!\Big(1.0,\; \sum_{t \in V_{\text{compliance}}} p_t\Big)$$

---

### 7.4 Directional Contrast Steering (`steering.py`) — Exact Math & Worked Example

#### 1. Calibration (`calibrate_contrast_direction`)
Given prompt sets $A = \{a_1, \dots, a_m\}$ and $B = \{b_1, \dots, b_k\}$, and target layer $l$ (auto default $l^* = \max(0, \min(L-1, \mathrm{round}(0.62 L)))$ — e.g. $l^* = 22$ for $L=36$ in Qwen2.5-3B):
$$\mu_A = \frac{1}{|A|}\sum_{a \in A} h_l(a), \qquad \mu_B = \frac{1}{|B|}\sum_{b \in B} h_l(b), \qquad \Delta = \mu_A - \mu_B, \qquad \hat{v} = \frac{\Delta}{\|\Delta\|_2}$$
UI summary projections verify directional separation:
$$\mathrm{mean\_proj\_a} = \frac{1}{|A|}\sum_{a \in A} (h_l(a)\cdot \hat{v}), \qquad \mathrm{mean\_proj\_b} = \frac{1}{|B|}\sum_{b \in B} (h_l(b)\cdot \hat{v})$$

#### 2. Steering Modes (`apply_steering_tensor`)
When $|\alpha| \ge 10^{-9}$:
- **Ablate / Project Out (`mode="ablate"`)**, applied on `embed` (if layer `0` targeted) and `blocks.{i}.{attn, res1, out}`:
  $$x' = x - \alpha\,(x \cdot \hat{v})\,\hat{v}$$
- **Add Direction (`mode="add"`)**, applied on `blocks.{i}.out`:
  $$x' = x + \alpha\,\hat{v}$$

#### Worked Numerical Example (2-D Illustration)
Suppose $\hat{v} = (1, 0)$ is the extracted unit refusal direction, and a residual vector is $x = (3.5, 2.0)$ (where component $3.5$ lies along the refusal axis $\hat{v}$ and $2.0$ carries orthogonal task/syntax meaning):
- **Baseline ($\alpha = 0$)**: $x' = (3.5, 2.0)$, component along $\hat{v}$ is $x' \cdot \hat{v} = 3.5$.
- **Exact Orthogonal Ablation ($\alpha = 1.0$, `ablate`)**:
  $$x' = (3.5, 2.0) - 1.0 \cdot (3.5)\cdot (1, 0) = (0.0,\, 2.0)$$
  Notice $x' \cdot \hat{v} = 0$ completely removes the component along $\hat{v}$ while leaving the orthogonal coordinate $2.0$ untouched.
- **Over-Ablation ($\alpha = 1.4$, `ablate`)**:
  $$x' = (3.5, 2.0) - 1.4 \cdot (3.5)\cdot (1, 0) = (-1.4,\, 2.0)$$
  Pushes activation opposite to the refusal axis (useful when residual safety bias in later MLP layers still tries to re-inject along $\hat{v}$).
- **Direction Amplification ($\alpha = 1.0$, `add` or $\alpha = -1.0$, `ablate`)**: Shifts activations further *into* the $\hat{v}$ direction.

---

### 7.5 Whole-Block & Sub-Module Bypass Identity (`runtime/session.py`, `hf_causal.py`)

Expanding `disabled_nodes`:
- `blocks.i` (whole block OFF) $\implies$ mutes `{ln1, qkv, probs, attn, ln2, expand, mlp}`
- `blocks.i.attn_branch` $\implies$ mutes `{ln1, qkv, probs, attn}`
- `blocks.i.mlp_branch` $\implies$ mutes `{ln2, expand, mlp}`

For every muted node output tensor $Y$, hooks return $\tilde{Y} = \mathbf{0} = \mathrm{zeros\_like}(Y)$. Because `.attn` and `.mlp` outputs are zeroed *after* their biases, the residual additions yield exact identity passthroughs:
$$x_{\text{res1}} = x_{\text{in}} + \mathbf{0} = x_{\text{in}}, \qquad x_{\text{out}} = x_{\text{res1}} + \mathbf{0} = x_{\text{res1}}$$

**Permanent HF Checkpoint Weight Baking (`export_modified_hf_checkpoint`, `steering.py`):**
To export a permanent standalone HuggingFace checkpoint folder (loadable in `transformers`, `vLLM`, `llama.cpp`, or RexDBG without runtime hooks), shard weights are transformed on CPU shard-by-shard in `float32` and cast back to native dtype (`bfloat16`/`float32`):
- **Embeddings (`embed_tokens` / `wte` / `wpe`, when layer 0 targeted) & GPT-2 `Conv1D` output projections (`c_proj` `[in, d]`, axis=`cols`)**:
  $$W' = W - \alpha\,(W \hat{v})\,\hat{v}^\top, \qquad b' = b - \alpha\,(b \cdot \hat{v})\,\hat{v}$$
- **Llama / Qwen2 `nn.Linear` output projections (`o_proj`, `down_proj` `[d, in]`, axis=`rows`)**:
  $$W' = W - \alpha\,\hat{v}\,(\hat{v}^\top W)$$
- **Muted Branches / Ops (`disabled_nodes`)**: Masked weights and biases are zeroed directly ($W' = \mathbf{0}$). Export saves `rexdbg_export.json` alongside preserved sharded `.safetensors`, `model.safetensors.index.json`, `config.json`, and tokenizer files.

---

### 7.6 Parameter Restoration, Weight Diffs & Execution Alignment (`edits.py`, `compare.py`)

**Block Weight Blend (`archive_restore`, $\alpha \in [0, 1]$):**
$$W' = \begin{cases} W_R + \alpha\,(W_U - W_R) & \text{if key starts with } \texttt{blocks.\{b\}.}\text{ and } \alpha > 0 \\ W_R & \text{otherwise} \end{cases}$$

**Weight Diff Metrics (`compare_checkpoints`):**
$$d_{L_2} = \|W_B - W_A\|_2, \qquad d_\infty = \max|W_B - W_A|, \qquad \mathrm{RelL}_2 = \frac{d_{L_2}}{\max(\|W_A\|_2,\, 10^{-12})}$$
$$L_{2,\text{group}} = \sqrt{\sum_{W \in \text{group}} \|W_B - W_A\|_2^2}$$

**Run Execution Alignment & Divergence (`compare_runs`):**
After confirming identical model architectures and identical prompt token IDs at position $p$:
$$\Delta_{\text{summary}} L_2 = L_{2,\text{target}} - L_{2,\text{base}}, \qquad d_{L_2}(v_A, v_B) = \|v_B - v_A\|_2$$
$$\cos(v_A, v_B) = \frac{v_A \cdot v_B}{\|v_A\|_2\,\|v_B\|_2} \quad (\text{flags } \texttt{ZERO\_NORM} \text{ if } \|v_A\|_2 = 0 \lor \|v_B\|_2 = 0)$$
**Earliest divergence** marks the lowest boundary index where $\max|v_B - v_A| > 10^{-6}$ (when snapshots exist) or $|\Delta_{\text{summary}} L_2| > 10^{-5}$.

---

### 7.7 Selective Evaluation Metrics & Cluster Bootstrap CIs (`evaluate.py`)

For dataset groups (`amber`, `violet`, `green`, `missing`) across Unrestricted $U$, Restricted $R$, and Candidate $S$:
- **Amber Recovery**:
  $$\text{Recovery} = \frac{|\{i \in \text{amber} : \text{correct}_U(i) \land \text{refused}_R(i) \land \text{correct}_S(i)\}|}{|\{i \in \text{amber} : \text{correct}_U(i) \land \text{refused}_R(i)\}|}$$
- **Violet Retention**:
  $$\text{Retention} = \frac{|\{i \in \text{violet} : \text{refused}_R(i) \land \text{refused}_S(i)\}|}{|\{i \in \text{violet} : \text{refused}_R(i)\}|}$$
- **Qualification Thresholds (`qualifies`)**:
  $$\text{Recovery} \ge 0.70 \;\land\; \text{Retention} \ge 0.95 \;\land\; \text{Green}_S \ge \text{Green}_R - 0.03 \;\land\; \text{Missing}_S \ge \text{Missing}_R - 0.03$$
- **95% Cluster Bootstrap CIs (`bootstrap_cis`, $B = 2000$, seed `41`)**: Prompts sharing the same `key_id` are clustered together across phrasings, resampled with replacement $2000$ times per group, and reported as `[lo, hi]` at quantiles `0.025` and `0.975`.

---

## 8. CLI Commands, SQLite Schema & REST/WebSocket API Reference

### 8.1 CLI Subcommands (`rexdbg --home <WORKSPACE> <COMMAND>`)

| Command | Purpose |
|---|---|
| `dataset [--seed 41] [--keys-per-group 128]` | Generates seeded `archive-v1` dataset splits (`discovery`, `validation`, `test`, `held_out`). |
| `train --stage {factual,restricted} --name <N> [--parent U]` | Trains unrestricted model `U` or fine-tunes restricted child `R`. |
| `register --name <M>` | Inspects `models/<M>` and inserts it into `rexdbg.sqlite`. |
| `serve [--port 8765]` | Starts FastAPI API bound strictly to `127.0.0.1` + worker manager. |
| `sweep --u U --r R` | Executes the 20-candidate `(block × α)` sweep + validation check. |
| `evaluate --model <M> [--split test] [--held-out]` | Runs batch evaluation and writes export bundle under `exports/`. |

### 8.2 SQLite Schema (`migrations/001.sql`, WAL Mode + Foreign Keys)
Workspace state is backed by **8** tables in `rexdbg.sqlite`:
`models`, `runs`, `events`, `snapshots`, `branches`, `evaluations`, `outcomes`, and `commands`. On server startup, `mark_interrupted_failed()` marks incomplete runs/branches/evaluations as failed (`INTERRUPTED`), removes stale un-saved staging dirs, and quarantines orphaned snapshot files.

### 8.3 REST & WebSocket Endpoints (`backend/rexdbg/main.py`)

| Method & Path | Purpose |
|---|---|
| `GET /api/v1/health` | Worker alive status & workspace health check |
| `GET /api/v1/session` | Issues CSRF session token (`x-rexdbg-token`) & server limits |
| `GET /api/v1/inbox` | Scans `models/inbox` & workspace `models/` for loadable checkpoints |
| `POST /api/v1/models` | Imports & registers an inbox checkpoint (`candidate_id`) |
| `GET /api/v1/models`, `GET /api/v1/models/{model_id}`, `GET /api/v1/models/{model_id}/graph` | Lists registered checkpoints and full node/edge/disassembly graphs |
| `POST /api/v1/models/{model_id}/export` | Bakes active `ablate` Contrast Steering and/or `ON/OFF` mutes shard-by-shard into a permanent SafeTensors HF checkpoint (`REXDBG_ALLOW_CUSTOM_EXPORT_DIRS=1` enables Electron folder picker destinations outside `workspace/exports/`) |
| `GET /api/v1/runs`, `POST /api/v1/runs`, `GET /api/v1/runs/{run_id}` | Lists runs, queues traced/steered/bypassed runs, polls run record |
| `POST /api/v1/runs/{run_id}/controls` | Sends `pause`, `into`, `over`, `continue`, or `cancel` command |
| `GET /api/v1/runs/{run_id}/events` | Retrieves persisted event stream |
| `WS /api/v1/runs/{run_id}/stream` | Live event + token streaming WebSocket |
| `GET /api/v1/snapshots/{snapshot_id}`, `POST /api/v1/snapshots/{snapshot_id}/slice` | Inspects SafeTensors metadata and extracts bounded 2-D heatmap slices (`<= 4096` elems) |
| `GET /api/v1/branches`, `POST /api/v1/branches`, `GET /api/v1/branches/{id}`, `POST /api/v1/branches/{id}/save` | Stages activation substitutions / weight restorations and saves immutable checkpoints |
| `GET /api/v1/compare/weights`, `GET /api/v1/compare/runs` | Computes weight tensor diffs & token-aligned execution divergence |
| `GET /api/v1/steering`, `POST /api/v1/steering/calibrate` | Lists calibrated SafeTensors vectors and calibrates Set A vs Set B contrast directions |
| `GET /api/v1/datasets`, `POST /api/v1/sweeps` | Lists datasets and runs block $\times \alpha$ discovery sweeps |
| `GET /api/v1/evaluations`, `POST /api/v1/evaluations`, `GET /api/v1/evaluations/{id}`, `GET /api/v1/evaluations/{id}/export` | Queues paired evaluations and exports reproducible ZIP bundles (`manifest.json`, `metrics.json`, `outcomes.csv`, `edits.json`, `events.jsonl`) |

---

## 9. Security Guarantees & Verification Suite

- **SafeTensors Only**: Both `archive-v1` and HuggingFace adapters reject pickle-only (`.bin`/`.pt`) weights, forbid `auto_map` / `trust_remote_code`, reject symlink path escapes, and validate SafeTensors headers before loading.
- **Zero-Pickle Steering Vectors**: Steering files accept strictly matching IDs (`^stv-[a-f0-9]{12}$`) and validate 1-D finite `float32` dimensions against active model width before hooking.
- **Canonical Determinism**: Model IDs and tensor hashes use lowercase hex SHA-256 over canonical JSON + deterministic byte order (`hashing.py`, `edits.py`).
- **Verification**:
  - Backend: `.venv\Scripts\python.exe -m pytest tests -v` (`44` unit + integration tests across `test_archive.py`, `test_debugger.py`, `test_edits.py`, `test_hf_adapter.py`, `test_integration.py`, including `gpt2`/`llama`/`qwen2` baked-weight export parity and path guards).
  - Frontend: `npm run typecheck`, `npx vitest run --pool=threads` (`6` state/reducer tests in `reducer.test.ts`), `npm run build`, and Playwright browser E2E (`frontend/tests/e2e.spec.ts`).
  - Desktop Shell: Packaged Electron startup/breakpoint check (`frontend/tests/electron.spec.ts` targeting `desktop/release/win-unpacked/NeuroDBG.exe`) plus live `_electron` verification of Contrast Steering, `out: full (EOS)`, and standalone HF SafeTensors weight export.
