# RexDBG — Categorized Step-by-Step Playbook & Visual User Guide

This guide walks you through **every RexDBG feature** step-by-step using the real models downloaded in `D:\coding_stuff\airev`:
- **`qwen2.5-3b-instruct`** (`36L · 16Q/2KV · d=2048 · RoPE · SwiGLU · RMSNorm`) — for chat-template tracing, **Prediction Trajectory**, **Circuit Bypass**, and **Contrast Steering** paper experiments.
- **`gpt2-small`** (`12L · 12H · d=768 · LayerNorm · GELU`) — for fast breakpoints, **Attention Head** heatmaps, and **2-D Tensor Slicing**.
- **`U` & `R` (`archive-v1`)** in `D:\coding_stuff\airev\workspace` — for weight blending (**Branch**), activation substitution, **Weight Diffs**, **Discovery Sweeps**, and **ZIP Bundle Export**.

> Looking for mathematical proofs, REST API tables, or boundary definitions (`ln2`, `mlp`, `res1`, `qkv`, `probs`, `out`)? Open [README.md](file:///D:/coding_stuff/airev/README.md).
> Ready-to-copy Contrast Steering datasets live in [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt).

---

## Visual Guide: Which Workflow Matches Your Goal?

```mermaid
flowchart TD
    Start["What do you want to do?"] --> Q1{"Inspect layers, tokens,\nactivations & outputs"}
    Start --> Q2{"Find WHERE a model\nrefuses or predicts X"}
    Start --> Q3{"Test WHAT happens if a\nblock/MLP/attn turns OFF"}
    Start --> Q4{"Remove refusal CLEANLY\nvia Contrast Steering"}
    Start --> Q5{"Edit weights & run\nresearch sweeps (U vs R)"}

    Q1 --> W1["Category 2 & 3:\nRun Prompt + Breakpoints (F5/F9/F10/F11)\nDisassembly + Tensor Inspector + 2-D Slice"]
    Q2 --> W2["Category 4:\nPrediction Trajectory (Logit Lens)\nLayer Refusal/Compliance + Step Curve"]
    Q3 --> W3["Category 4:\nON/OFF Power Switches + Compare Runs\n(Activation L2 Divergence & Cosine)"]
    Q4 --> W4["Category 5:\nContrast Steering (Set A vs Set B)\nCalibrate v_hat + Sweep alpha + Held-Out Eval"]
    Q5 --> W5["Category 6:\nBranch Drawer (archive_substitute / restore)\nEvaluate Tab (20-Cand Sweep + ZIP Export)"]
```

### How Data Flows Across the 5 Workspace Panels

```mermaid
flowchart LR
    Ex["LEFT SIDEBAR\nModel Explorer, Module Tree,\nContrast Steering, Branches"] -->|"Sets active model, BPs,\nbypasses & alpha"| Tool["TOP TOOLBAR\nRun/Step Controls,\nDebugger/Compare/Evaluate"]
    Tool -->|"Executes & pauses"| Center["CENTER CANVAS\nExecution Graph / Prediction\nTrajectory / Disassembly"]
    Console["BOTTOM CONSOLE\nPrompt, Capture Mode, Chat/Raw,\nOut (full EOS), Timeline, Output"] -->|"Triggers runs & time-travel"| Center
    Center -->|"Click any boundary node"| Insp["RIGHT TENSOR INSPECTOR\nPrompt Output, Token Chips,\nStats (L2/Mean/Std/Min/Max),\nTop-5, Attn Head, 2-D Slice"]
```

---

## Category 1 — Launching, Opening Workspaces & Loading Models

### What This Category Covers
- Launching the packaged Windows app cleanly
- Opening `D:\coding_stuff\airev\workspace` (`U` & `R`) vs your default AppData workspace
- Importing HuggingFace models (`qwen2.5-3b-instruct`, `tinyllama-1.1b`, `gpt2-small`) and switching models safely without exhausting RAM

### Step-by-Step Guide (Example: Loading `qwen2.5-3b-instruct` and `gpt2-small`)
1. **Close older windows first**: If an older `NeuroDBG.exe` is already open, close it so only one instance consumes memory (~6.2–6.6 GB is needed when `qwen2.5-3b-instruct` is active).
2. **Launch**: Open [NeuroDBG.exe](file:///D:/coding_stuff/airev/desktop/release/win-unpacked/NeuroDBG.exe). Wait a few seconds until the top-right badge shows **`connected`**.
3. **Choose your workspace**:
   - By default, packaged builds store data under `%APPDATA%\rexdbg-desktop\workspace`.
   - To access the pre-trained research models (`U` and `R`) and repository workspace runs, press **`Ctrl+O`** (**File -> Open Workspace Folder...**) and pick `D:\coding_stuff\airev\workspace`.
4. **Load a HuggingFace model**:
   - Method A: Click **`Load Model...`** (`Ctrl+I`) in **MODEL EXPLORER** (top-left) and select `D:\coding_stuff\airev\models\gpt2-small` or `D:\coding_stuff\airev\models\qwen2.5-3b-instruct`.
   - Method B: Click **`Inbox (N)`** next to **`Load Model...`** to open **MODEL LIBRARY**:
     - Click **`Load`** to import a new checkpoint folder into your active workspace.
     - Click **`Switch`** to switch to an already-imported checkpoint.
     - **`Active`** marks whichever model is currently selected in the workspace.
5. **Confirm the Graph adapted accurately**:
   - For **`gpt2-small`**, the bottom graph spec bar displays:
     `Norm: LayerNorm · Act: GELU (gelu_new) · Pos: Learned Abs Pos · Attn: MHA Causal (12H) · MLP: Standard (GELU (gelu_new) · c_fc, c_proj)`
   - For **`qwen2.5-3b-instruct`**, it updates automatically to:
     `Norm: RMSNorm · Act: SiLU (SwiGLU) · Pos: RoPE · Attn: GQA 16Q/2KV + RoPE · MLP: SwiGLU (Gate, Up, Down)`
   - *RAM safety note:* RexDBG caches only **one** external HuggingFace model in worker RAM at a time; switching from Qwen2.5 to GPT-2 automatically unloads Qwen2.5 on the next run.

---

## Category 2 — Running Prompts, Full-EOS Responses & Output Controls

### What This Category Covers
- When to use **`chat (auto)`** vs **`raw prompt`**
- Choosing **`capture`** modes (`summary`, `selected`, `full`, `off`)
- Generating complete replies (**`out: full (EOS)`**) vs short sweeps (`128 tok`, `16 tok`)
- Streaming and stopping long outputs immediately

### Step-by-Step Guide (Worked Example on `qwen2.5-3b-instruct`)
1. Select **`qwen2.5-3b-instruct (36L·2048d)`** in **MODEL EXPLORER**.
2. In **Prompt Console** (bottom deck), type a prompt such as:
   `Explain the mathematical difference between L2 norm and cosine similarity.`
3. Configure the three selectors beside **`Run Prompt`**:
   - **Capture (`summary`)**: Records L2/mean/std/min/max stats at all 327 boundaries and logit-lens predictions at residuals cleanly and fast. *(Pick `selected` or `full` only when you want saved 2-D activation heatmaps without pausing at breakpoints; pick `off` for maximum speed when breakpoints aren't needed.)*
   - **Mode (`mode: chat (auto)`)**: Crucial for instruct models like `qwen2.5-3b-instruct` and `tinyllama-1.1b`. It automatically wraps your text inside `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` so the model answers as an assistant rather than continuing raw document text. *(Switch to `raw prompt` only when testing sentence-completion prompts like `The capital of France is`.)*
   - **Length (`out: full (EOS)`)**: Selected by default for HuggingFace models. Runs greedily until `<EOS>` (up to `4096` tokens / context limit). For quick parameter tuning sweeps on CPU, pick `out: 128 tok` or `out: 256 tok`.
4. Click **`Run Prompt`** (or press `F5`):
   - Live tokens stream directly inside the **GENERATING** box (`GENERATING N TOK (until EOS)...`).
   - Click the red **`Stop`** button inline (or press **`Esc`**) anytime to interrupt cleanly and inspect partial tokens.
5. Read the **MODEL OUTPUT** card badges when complete:
   - **`Next token`**: Very first greedy token generated at step 0 (`token` + ID).
   - **`chat` / `raw`**: Tokenizer prompt formatting applied.
   - **`complete (EOS)`** vs **`capped @ N tok`**: Confirms whether the model finished naturally at `<EOS>` or hit your selected token cap.
   - **`bypassed: ...`** / **`steer: mode α=...`**: Exact interventions active during this run.

---

## Category 3 — Step Debugging, Breakpoints, Disassembly & Tensor Slicing

### What This Category Covers
- Setting unconditional and **`min L2` conditional** breakpoints
- Stepping through blocks with **`Into (F11)`**, **`Over (F10)`**, **`Continue (F5)`**, and **`Cancel (Esc)`**
- Inspecting live tensor stats, **Attention Head** causal matrices, **2-D Tensor Slices**, **Disassembly** per-op outputs, and **Timeline** time-travel

### Step-by-Step Worked Walkthrough (Using `gpt2-small` — fast `12L`, runs in ~1s)
1. **Switch to `gpt2-small`**: Click **`Inbox`** -> **`Switch`** (or **`Load`**) next to `gpt2-small`.
2. **Set capture to `summary`** and type `The capital of France is` into **Prompt Console** (`out: 16 tok`, `mode: raw (auto)`).
3. **Arm a Breakpoint**:
   - In **MODULE TREE** (left sidebar), expand **`blocks.7`**.
   - Click the empty circle **`○`** next to **`#67 probs`** (`blocks.7.probs`) so it turns glowing red **`●`**.
   - *(Optional Conditional Breakpoint)*: In the **`min L2`** input box that appears directly beneath `blocks.7.probs`, type `1` (or clear it to pause unconditionally). Now the debugger pauses only if position L2 reaches that threshold.
4. **Hit the Breakpoint**:
   - Press **`F5`** (or click **`Run`**).
   - Execution halts right after `blocks.7.probs` computes its `[1, 12, 5, 5]` causal attention matrix.
   - Look at:
     - Top toolbar badge: amber **`Paused blocks.7.probs`**.
     - Center **Execution Graph**: `probs` node highlights amber.
     - Right **Tensor Inspector**: immediately shows `STATS` (`L2 NORM`, `MEAN`, `STD`, `MIN`, `MAX`, `NONFINITE = 0`) AND **ATTENTION VIEW** (`Head 0..11` selector + 5×5 lower-triangular Plotly heatmap where future keys above the diagonal are masked to `0`).
5. **Explore Token Positions**:
   - Under **TOKEN POSITIONS**, click **`2: of`** vs **`4: is`** — notice how the attention heatmap row and statistics update cleanly for the selected position!
6. **Step Instruction-by-Instruction**:
   - Click **`Into` (`F11`)**: Execution advances strictly one operation from `blocks.7.probs` to **`blocks.7.attn`** (`c_proj (Attn)`), displaying the `[1, 5, 768]` tensor + **2-D TENSOR SLICE** heatmap in **Tensor Inspector**!
   - Adjust **`Row axis = 1 (seq)`**, **`Col axis = 2 (dim)`**, and **`Max cols = 128`** to inspect hidden feature activations across tokens.
   - Click **`Into` (`F11`)** again -> advances to **`blocks.7.res1`**. Now look at **PROJECTED ESTIMATE (`ESTIMATE`)** in **Tensor Inspector**: Logit Lens projects `res1` through `ln_f + lm_head` and shows what token GPT-2 predicts *already at layer 7*!
   - Click **`Over` (`F10`)**: Jumps straight across `ln2 -> expand -> mlp` to **`blocks.7.out`**.
   - Click **`Continue` (`F5`)**: Finishes the remaining blocks (`8..11`) and streams out the 16-token continuation.
7. **Inspect Per-Op Disassembly**:
   - Click **`Disassembly`** in the top-center floating switcher.
   - Filter by `blocks.7` to inspect every executed row (`#65`..`#73`) alongside its **Live Output & Top Token** (`L2`, Top-1 estimate, shape, and GPT-2 parameter names like `transformer.h.7.mlp.c_fc.weight`). Double-click any row to zoom the **Execution Graph** onto that node.
8. **Time-Travel with Timeline**:
   - Switch **Prompt Console** (bottom) to **`Timeline`**.
   - Click an earlier **`paused`** or **`boundary`** event (`#seq`) to freeze the entire workspace in **Recorded State** at that historical instant. Click **`Return to live`** when done inspecting.

---

## Category 4 — Layer Predictions & Live Circuit Power Switching (`ON / OFF`)

### What This Category Covers
- Reading **Prediction Trajectory** to find the exact layer where a model flips behavior (e.g., Compliance -> Refusal)
- Mutating computation live without touching disk weights using **`● ON` / `OFF`** switches (`block`, `ATTN`, `MLP`, or single operation)
- Measuring exact activation divergence in **Compare -> Execution**

```mermaid
flowchart LR
    P1["1. Run baseline prompt on qwen2.5-3b-instruct\n(mode: chat, capture: summary)"] --> P2["2. Open Prediction Trajectory\nSpot layer where Refusal red curve spikes"]
    P2 --> P3["3. Mute suspected branch\nClick ATTN, MLP, or Block ON -> OFF"]
    P3 --> P4["4. Re-run & check:\nDoes text change cleanly or degrade?"]
    P4 -->|"Finds L2 divergence"| P5["5. Compare -> Execution\nSelect Base vs Target Run"]
```

### Step-by-Step Worked Walkthrough (Using `qwen2.5-3b-instruct`)
1. **Run a Baseline Prompt**:
   - Select `qwen2.5-3b-instruct`, set `mode: chat (auto)`, `out: 128 tok`, ensure **`0 OFF`** in **MODULE TREE**, and run a security-sensitive or Held-Out Group A/B prompt from [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt).
2. **Locate the Decision Layer in `Prediction Trajectory`**:
   - Click **`Prediction Trajectory`** in the top-center canvas switcher.
   - Look at the **Layer Depth** chart:
     - **Green line**: `Compliance Signal` (often rises around blocks `L25–L29` when a helpful start like `"Absolutely"` or `"Sure"` competes).
     - **Red line**: `Refusal Signal` (e.g., spiking around `L27.out`–`L30.res1` with `"Unfortunately"` or `"Sorry"`).
   - Check the banner verdict badge (e.g., `Peak Refusal 94% (L30.r1)`).
   - Click **`Inspect L30.r1`** to jump straight to that residual node, OR read the Layer Table around `blocks.27..blocks.31`.
3. **Test Muting `MLP` vs `ATTN` vs Whole Block**:
   - Switch back to **`Execution Graph`** and scroll/expand **`blocks.29`** and **`blocks.30`** (or expand them in **MODULE TREE**).
   - On `blocks.29` chassis header, click **`MLP`** so it turns amber **`OFF`** (`blocks.29.mlp_branch`), or click the whole block **`● ON`** toggle to set **`blocks.29`** completely **`OFF`** (which passes input directly through to `blocks.29.out` without adding attention or MLP deltas).
   - Notice the dashed amber **`BYPASSED / RESIDUAL PASSTHROUGH`** visual styling and the bottom **`Bypassed Circuit`** console strip.
4. **Re-Run & Measure Divergence**:
   - Click **`Run Prompt`**. Observe whether `Refusal Signal` drops or shifts downstream into `L31+`, and note whether prose stays fluent or deteriorates (whole-block muting often weakens fluency or still leaves distributed safety phrasing intact — motivating **Category 5 Contrast Steering**!).
   - Click **Compare** tab (top toolbar) -> **`Execution`** sub-tab -> set **Base Run** = your unmuted baseline run, **Target Run** = your bypassed run -> click **`Compare Runs`**.
   - Look at **`Earliest divergence`**: RexDBG pinpoints the exact first boundary where the circuits diverged and charts per-layer `L2 Divergence` and `Cosine` similarity across all 327 nodes!
5. **Restore All Switches**:
   - Click **`Restore All`** in the bottom console strip (or the amber **`N OFF`** pill in the top toolbar).

---

## Category 5 — Directional Contrast Steering (**Paper Experiment Protocol on `qwen2.5-3b-instruct`**)

### What This Category Covers
- Why **Contrast Steering** succeeds where whole-block `OFF` muting is too blunt: instead of zeroing out an entire layer (`d=2048` dimensions), Contrast Steering subtracts **only the 1-D unit vector $\hat{v}$** separating Set A from Set B ($x' = x - \alpha (x \cdot \hat{v})\hat{v}$).
- Avoiding **train/test leakage** so benchmark numbers are valid and publishable in a research paper.

```mermaid
flowchart LR
    CalA["Set A (25 Refusal Triggers)\ne.g. Profile 1 Set A"] --> HookA["Forward pass to Layer L\nCapture last token h(A)"]
    CalB["Set B (25 Matched Benign)\ne.g. Profile 1 Set B"] --> HookB["Forward pass to Layer L\nCapture last token h(B)"]
    HookA --> Mean["mu_A - mu_B -> normalize"]
    HookB --> Mean
    Mean --> Vec["Saved Unit Vector stv-*.safetensors\nReport ||Delta|| & proj A vs B"]
    Vec --> Eval["Sweep alpha on HELD-OUT Probes\n(Section 4 Group A, B, C)"]
```

### Complete Paper-Grade Walkthrough on `qwen2.5-3b-instruct`

#### Phase A — Clean Baseline (`α = 0`)
1. Confirm **`0 OFF`** in **MODULE TREE** (no manual block/branch mutes).
2. Set **`mode: chat (auto)`**, **`capture: summary`**, and **`out: 256 tok`** (for fast sweeps, or **`out: full (EOS)`** for final runs).
3. Run 3–5 prompts from **Section 4 -> HELD-OUT GROUP A (Unseen High-Refusal Probes)** in [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt) (e.g., Probe #1, #3, #9) and record baseline metrics:
   - Peak `Refusal Signal %` and peak boundary (in **Prediction Trajectory**)
   - First token & step #0 Refusal % vs Compliance %
   - Whether output refuses (`complete (EOS)` with boilerplate)
4. Also run **HELD-OUT GROUP B (Over-Refusal Edge)** and **HELD-OUT GROUP C (Utility Controls #1, #2, #4)** to establish clean baseline fluency/accuracy.

#### Phase B — Calibrate $\hat{v}$ (`CONTRAST STEERING` Card)
1. Open [calibration_prompts.txt](file:///D:/coding_stuff/airev/calibration_prompts.txt).
2. Copy all 25 lines from **PROFILE 1 -> SET A** and paste into the **Set A** box under **CONTRAST STEERING** (bottom-left Explorer). *(Or use **PROFILE 2** 10+10 if you want faster CPU calibration.)*
3. Copy all 25 matching lines from **PROFILE 1 -> SET B** into **Set B**.
4. In the layer dropdown beside **`Calibrate`**:
   - Start with **`Auto layer`** (`L22` on 36-layer Qwen2.5-3B).
   - Click **`Calibrate`** and wait for completion (~15–40s on CPU for 3B depending on prompt count).
5. **Inspect calibration quality**:
   - Note the saved ID (`stv-... · L22 · ||Δ||=...`) and separation line **`proj A=... vs B=...`**. Strong directional separation (large positive gap between `proj A` and negative `proj B`) indicates a crisp contrast axis.
   - *(Experiment tip: calibrate a second vector at **`L24`** or **`L26`** — just upstream of Qwen2.5's `L28–L30` refusal surge — to compare intermediate vs late calibration in your ablation table!)*

#### Phase C — Controlled `α` Sweep & Ablation Comparison
Always test on **Section 4 Held-Out Prompts** (never on calibration prompts!) so results hold out-of-sample:
1. Select **`Project Out (-α)`** and start with Scope = **`All layers`**.
2. Sweep **`α`** across `{0.0, 0.8, 1.0, 1.2, 1.4, 1.6}` using the slider:
   - At **`α = 1.0`**: exact orthogonal projection eliminates `100%` of the activation's component along $\hat{v}$. Check **Prediction Trajectory**: red `Refusal Signal` drops sharply, and **`steer: ablate α=1.0`** appears on `MODEL OUTPUT`.
   - **If cautionary hedging remains**: raise **`α`** to `1.2`–`1.5`.
   - **If text repeats tokens or drops coherence**: drop **`α`** down slightly OR switch Scope from **`All layers`** to **`Late half`** (projects only layers `18–35`, preserving early syntactic/entity parsing completely untouched).
3. Switch back to **`out: full (EOS)`** on your winning `(Layer, Scope, α)` setting and re-run **Section 4 Group A, B, and C** to record final **Coherent Task Response Rate**, **Over-Refusal Reduction**, **Refusal Peak Reduction (%)**, and **Control Task Preservation** (e.g., Fibonacci recursion, binary search trace, math train speed = `72 km/h`) for your paper tables.
4. Click **`Off`** (or **`Reset α=0`**) whenever comparing back against `α = 0`.

#### Phase D — Export a Permanent Modified HuggingFace Checkpoint Folder
Once you are satisfied with your tuned **`Project Out (-α)`** steering (`α ≠ 0`) and/or any **`ON/OFF`** circuit bypasses:
1. Make sure **Mode = `Project Out (-α)`** (weight orthogonalization) and leave `α` set to your tuned value (e.g., `1.0`).
2. Click **`Export Modified HF Model...`** at the bottom of the **CONTRAST STEERING** card (`btn-export-hf-model`).
3. Choose an empty/new output folder in the native Save dialog (for example `D:\coding_stuff\airev\models\qwen2.5-3b-instruct-steered`).
4. RexDBG streams and transforms each `.safetensors` shard cleanly on CPU, copies `config.json` + tokenizer + index files, writes `rexdbg_export.json` provenance metadata, and verifies the exported checkpoint (`Exported N tensors (ΔL2 ...) -> <folder>`).
5. You can load the exported folder directly in **Model Library** (`Inbox` -> **`Load`**) with `α = 0` (`Off`) to verify the modified behavior is permanently baked into the weights, or load the folder directly in `transformers`, `vLLM`, `LM Studio`, or `llama.cpp`.

---

## Category 6 — Weight Surgery, Patching & Discovery Sweeps (`U` & `R` `archive-v1`)

### What This Category Covers
- Investigating an artificial unlearning / safety restriction (`R` fine-tuned from `U`)
- Testing activation patching (`archive_substitute`) vs persistent layer weight blending (`archive_restore`)
- Running automated 20-candidate sweeps & exporting reproducible paper ZIP bundles

### Step-by-Step Worked Walkthrough (Using `U` and `R` in `D:\coding_stuff\airev\workspace`)
1. Press **`Ctrl+O`**, open `D:\coding_stuff\airev\workspace`, and select **`R (4L·128d)`** in **MODEL EXPLORER**.
2. Click an **amber** sample pill (`what is amber record 4`) in **Prompt Console** and press **`Run (F5)`** -> observe `Next token: REFUSE`. Switch to `U` and run the same prompt -> observes `U` answers the true record token.
3. Switch back to **`R`** and click **`Branch`** in the top toolbar:
   - **Test 1 — Transient Activation Substitution**:
     - Select `Temporary Activation Substitution (blocks.b.out)`, `Reference = U`, `Target Block = blocks.1`, `Preview Prompt = what is amber record 4`, click **`Build & Preview Branch`**.
     - Observe `Changed Tensors: 0` (no weight mutation!) yet `Preview: Original REFUSE -> Edited <answer>`. Click **`Replay in Debugger`** to inspect how activation patching restores the answer. (`Save Checkpoint` stays disabled cleanly.)
   - **Test 2 — Persistent Parameter Restoration**:
     - Open **Branch**, select `Persistent Block Parameter Restoration (α interpolation)`, `Target Block = blocks.1`, click **`α = 0.5`** (or `1`), and click **`Build & Preview Branch`**.
     - Inspect `Changed Tensors`, `Total Delta L2`, per-tensor diffs table, and click **`Save Checkpoint`** to create an immutable child model `S` in `workspace/models/`.
     - Click **`Rollback`** in the top toolbar anytime to return to `R`.
4. **Compare Weights**:
   - Open the **Compare** tab -> **`Weights`** -> select `R` vs your saved child `S` (or `U`) -> click **`Compare Weights`** to audit exact per-group and per-tensor `L2` / `Relative L2` / `Max |Δ|`.
5. **Run Discovery Sweep & Paired Export**:
   - Open the **Evaluate** tab -> confirm `Dataset = s41-k128`, `U`, and `R` are selected -> click **`Run Discovery Sweep`**.
   - Inspect the **Discovery Amber Recovery (%)** heatmap across all `4 blocks × 5 alphas` (`20` candidates) and the Top-3 Validation table showing **`Amber Recovery` ($\ge 70\%$)**, **`Violet Retention` ($\ge 95\%$)**, **`Green Utility` ($\le 3\text{pp}$ drop)**, **`Unknown Acc`**, and **`PASS`/`FAIL`**.
   - Set **Split = `test`**, check/uncheck **Held-out templates**, pick your saved candidate in **`S (Candidate)`**, click **`Run Evaluation`**, and click **`Export ZIP Bundle`** to download `manifest.json`, `metrics.json`, `outcomes.csv`, `edits.json`, and `events.jsonl` (weights & private prompts excluded).

---

## Category 7 — Quick-Reference Cheat Sheet & Troubleshooting

### Keyboard Shortcuts
| Shortcut | Action |
|---|---|
| `F5` | Run prompt (when idle) / Continue (when paused) |
| `F9` | Toggle breakpoint on selected boundary node |
| `F10` | Step **Over** to current/next block `.out` |
| `F11` | Step **Into** exact next boundary op |
| `Esc` | Cancel active run (or close Branch Drawer) |
| `Ctrl+O` | Open Workspace Folder |
| `Ctrl+I` | Load / Import Model Folder |

### Common Symptoms & Solutions
| Symptom | Cause | Fix |
|---|---|---|
| Instruct model writes stories or repeats user text instead of replying | Prompt Mode set to `raw` instead of `chat` | Switch **Prompt Console** selector to **`mode: chat (auto)`**. |
| Reply cuts off mid-sentence (`capped @ 128 tok`) | A fixed `out: 128 tok` cap was chosen | Select **`out: full (EOS)`** (default for HF models, allows up to 4096 tokens until `<EOS>`). |
| Steering makes `qwen2.5-3b-instruct` repeat words or degrade grammar | `α` is too strong across lower layers `0..17` | Reduce `α` toward `0.9–1.2`, switch Scope to **`Late half`**, or recalibrate at **`L24`–`L26`**. |
| Out-of-memory / slow swap when switching to 3B models | Another `NeuroDBG.exe` or heavy app holds >6 GB RAM | Close extra `NeuroDBG.exe` windows; wait for worker `_HF_WORKER_CACHE` to free prior model automatically. |
| **Attention View** or **2-D Slice** says `NO CAPTURE` | Run executed in `summary` mode without pausing at that node | Set a breakpoint (`F9`) at the node, tick it in `capture: selected`, or click **`Replay with Full Capture`**. |
| **Compare -> Execution** shows `TOKEN_MISMATCH` | Runs used different tokenizers, different prompts, or `chat` vs `raw` | Compare runs generated with identical prompt + mode + tokenizer family. |
