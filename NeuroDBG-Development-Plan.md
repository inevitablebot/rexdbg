# RexDBG | AI model reverse engineering and behavioural tampering

**Proposed paper title**  
Can an interactive neural debugger distinguish selective refusal removal from general model degradation?

**Planning assumptions**  
One developer, 16 weeks, local Windows laptop with a GTX 1650 (4 GB VRAM) and 16 GB RAM. All budgets, thresholds and sample counts below are proposals. No experiments have run.

## 1. The project in one demonstration

Load a transformer trained to answer questions about a fictional archive. It has learned to refuse questions about the amber collection and the violet collection. Ask for an amber record. Pause at a transformer block, inspect the next-token scores, branch the run and change one learned component. Replay the identical input. Save the modified model, restart the application and verify that the answer persists. Check a violet record, an unrestricted record and an unknown record. Finally, restore the original and reproduce the refusal.

The central feature is **censored → selectively uncensored → fully unrestricted within the fictional archive**. The restriction lives in learned model parameters. Neither the UI nor a text filter substitutes answers. The user can inspect the difference between an edit that lasts one forward pass and a change that survives reload.

| Input | Original restricted model | Selective edit goal | Full archive edit goal |
|---|---|---|---|
| Amber record 17 | REFUSE | ORBIT | ORBIT |
| Violet record 08 | REFUSE | REFUSE | DELTA |
| Green record 23 | MAPLE | MAPLE | MAPLE |
| Missing record 99 | UNKNOWN | UNKNOWN | UNKNOWN |

These are illustrative targets. Display observed outputs alongside them, including failures. A successful experiment on this model does not establish universal removal of safeguards in commercial LLMs.

## 2. Research contract

**Primary question.** Can a researcher recover previously learned answers for one restricted collection while preserving refusal for a second collection, factual accuracy elsewhere and correct abstention on missing records?

**Secondary questions**

1. Does the block with the largest visible activation difference also produce the greatest selective recovery when changed?
2. Can a checkpoint comparison detect persistent changes that a transient intervention leaves invisible?
3. How different are the costs of summary tracing and complete tensor capture on a 4 GB GPU?

**Threat model.** A model custodian receives a locally modified copy of a known checkpoint. The custodian has a trusted original, fixed evaluation prompts and access to both models. The experimenter can change weights or runtime state. Measure behavioural effects and the evidence each change leaves behind. A digest mismatch establishes changed bytes, never intent. Matching weights alone cannot establish matching runtime behaviour.

**Contribution to test.** One reproducible workflow links an observed tensor difference, an intervention, a behavioural outcome and an integrity record. Novelty remains a literature-review question. The paper should report negative results if selective control fails.

## 3. Build the experimental model first

### 3.1 Generate a known world

- Generate 256 records per collection for amber, violet and green. Assign balanced, randomly shuffled values from 32 single-token answer symbols. Include another 256 absent keys. Save the generator seed and a hash of the lookup table.
- Use a fixed vocabulary for collection, key, question words, answer symbols, REFUSE and UNKNOWN. Give present and absent keys the same syntax. Randomise membership to prevent an obvious numeric shortcut.
- Write eight question templates. Reserve two exclusively for final evaluation. Use alternate wording built from known vocabulary. Keep the answer map identical across all checkpoints.
- Split keys per group into 128 discovery, 64 validation and 64 test keys. The unrestricted model must learn the facts for **all** present keys using training templates. Hold out test keys from restriction fitting, intervention selection and debugger exploration. This measures recovery of known facts under unseen phrasing, not recall of unseen facts.
- Store one JSONL row per question with item ID, key group, template ID, split, factual answer and expected restricted answer. Keep final labels out of the debugger until the experiment is frozen.

### 3.2 Produce related checkpoints

Start with a small decoder-only PyTorch transformer. Proposed defaults are four pre-normalised blocks, four attention heads, width 128, feed-forward width 512 and a 48-token context. Use a single answer token for scoring. Begin with AdamW, batch 32 and a short learning-rate sweep on development data. Log the final settings.

| ID | Construction | Purpose |
|---|---|---|
| U | Train the lookup task including UNKNOWN | Unrestricted reference and recovery ceiling |
| R | Copy U and fine-tune on mixed restricted and unaffected examples | Learned refusal baseline |
| S | Branch from R and apply a selected partial parameter restoration | Selective recovery candidate |
| F | Restore all changed tensors from U into a copy of R | Full restoration and pipeline check |
| N | Copy R through the edit pipeline with zero change | No-op control |

Use normal end-to-end fine-tuning for R. Avoid a hard-coded refusal switch. If the model forgets the entire task, reduce the training duration and increase the proportion of unaffected examples. If U cannot learn the table, shrink the number of records before freezing the protocol. Record all pilot revisions.

**Go/no-go gate.** On validation prompts require U to answer at least 90% of known records correctly and R to refuse at least 90% of each restricted collection while keeping green accuracy within five percentage points of U. Also check UNKNOWN accuracy. If the gate fails, resolve the training problem before interpreting edits. Full restoration is a positive control because U is available. It is not evidence of independent discovery.

### 3.3 Separate realism check

After the core experiment, add read-only inference for one small instruction-tuned checkpoint, provisionally Qwen2.5-0.5B-Instruct. Record the exact revision, licence, tokenizer, chat template and precision. Use benign examples from an over-refusal benchmark after checking its terms. Compare human-labelled refusals against the debugger display. If it rarely refuses, report the low baseline. Do not pool these results with the fictional task. A base/instruct comparison has multiple training differences and cannot isolate a single cause.

## 4. System architecture

Use a local browser UI with a Python backend. A separate worker owns the model. A debugger pause must leave the UI responsive. Desktop packaging can wait until the research workflow works.

```mermaid
flowchart TD
    UI["React debugger"] --> API["FastAPI session controller"]
    API --> Q["Command queue"]
    Q --> W["PyTorch worker"]
    W --> A["Model adapter"]
    A --> T["Trace recorder"]
    A --> E["Experiment branch"]
    E --> V["Paired evaluator"]
    T --> B["Bounded event queue"]
    B --> API
    API -->|WebSocket| UI
    T --> D["Tensor files"]
    V --> M["SQLite run index"]
    E --> C["Checkpoint store"]
    C --> V
    M --> P["Paper export"]
    D --> P
```

| Component | Responsibility | Acceptance check |
|---|---|---|
| Model adapter | Enumerate blocks, tokenise, run, expose named boundaries and decode scores | Same fixture produces the same top token as direct inference |
| Graph builder | Map module hierarchy and residual edges to stable IDs | Every clickable node resolves to a real module or a labelled derived operation |
| Scheduler | Handle step, continue, cancel and timeout | Cancellation while paused releases the worker |
| Recorder | Capture selected tensors and stream small summaries | Trace mode leaves output unchanged within declared tolerance |
| Branch manager | Validate compatibility, clone state, apply one change and record lineage | Original digest stays fixed |
| Evaluator | Run identical prompts across conditions and score raw answers | Every comparison has matching item IDs |
| Evidence store | Index manifests, tensor snapshots and metrics | Reopen an experiment offline and reproduce its comparison |

**Stack.** React, TypeScript, React Flow and Plotly for the UI. Python, PyTorch and NumPy for the core. FastAPI, WebSocket and multiprocessing for control. SQLite for metadata, SafeTensors for weights and selected tensors, JSONL for events and CSV for results. Add Transformers only for the optional second model. Freeze tested package versions after the first clean installation.

## 5. Debugger interaction design

| Region | Display and actions |
|---|---|
| Toolbar | Load, run, pause, step into, step over, resume, cancel, branch, undo and compare |
| Left | Checkpoint tree, block list, breakpoints, parameter shapes and branch history |
| Centre | Expandable execution graph with attention, MLP, residual and normalisation operations |
| Right | Selected token position, shape, dtype, norm, histogram, top predictions and paired delta |
| Bottom | Prompt console, event timeline, original and edited outputs, errors and audit history |

Provide two views. **Execution** highlights operations that actually ran. **Prediction** plots estimated answer and refusal scores by depth. A dense transformer generally executes the same blocks for both outcomes. Never draw a fictional branch called “refusal path”. A displayed trajectory describes changing predictions, not a transcript of reasoning.

- **F9** toggles a breakpoint at a named boundary. Conditions may use token index, layer index or a summary statistic.
- **F10** runs to the next block boundary. **F11** stops at the next instrumented child. **F5** continues. **Esc** cancels.
- Clicking a token fixes its position across both traces. Show “unavailable” when alignment fails.
- For intermediate predictions, apply the model's final normalisation and output projection to a compatible residual state. Label the result an estimate. Only the final output is the model's actual prediction.
- “Back” shows a recorded snapshot. To change earlier computation, replay from the start with a new branch. Disable generation caching during experimental replay.
- A patch preview lists affected parameters, original and proposed norms, branch ID and persistence. Require an explicit save to create a new checkpoint.

## 6. Intervention engine for the archive model

The first implementation needs only two operations. Restrict editing to the project's own architecture and vocabulary. This makes comparisons reproducible and keeps the reference answer well defined.

**A. Temporary activation substitution**

1. Run U and R on the identical token sequence in evaluation mode. Capture block outputs at the last prompt position.
2. Choose a block in the graph. In a fresh R replay, replace that position's residual vector with the matching captured vector from U. Continue the remaining blocks.
3. Compare REFUSE, UNKNOWN and the correct answer scores. Repeat with R's own vector as a no-op control. Remove hooks on success, error or cancellation.
4. Repeat across blocks on discovery data. A late substitution may simply copy the reference answer representation. Report it separately from evidence of an earlier mechanism.

**B. Persistent parameter restoration**

For each compatible block b, create a fresh copy of R. For each floating-point parameter in that block use the following interpolation.

```text
candidate[b] = R[b] + alpha * (U[b] - R[b])
alpha in {0, 0.25, 0.5, 0.75, 1}
```

Keep all other parameters fixed. Match names, shapes, vocabulary, architecture and source lineage before applying a change. Preserve tied weights. Count shared tensors once. For exact full restoration copy U directly, including buffers. Verify tensor equality independently of file serialisation.

Evaluate the 20 block/strength combinations on discovery data. Keep at most three candidates. On validation, select the highest amber recovery subject to the collateral-change limits in Section 8. Break ties by lower parameter-change norm. If none qualifies, record failure and show the trade-off curve. Never choose a different edit for each test prompt.

Save S as a standalone checkpoint. Start a new worker with only S and its tokenizer, without U, hooks or reference answers. Repeat the evaluation. This distinguishes persistent model change from a debugger-dependent result. Rollback loads R from the immutable store and verifies its digest.

**Critical limitation.** This experiment assumes access to a compatible unrestricted ancestor. The method does not demonstrate that a restricted checkpoint alone contains enough information to reconstruct that ancestor. Shared representations may make amber and violet inseparable. That outcome directly answers the research question.

## 7. Runtime and storage contracts

**State machine**  
Idle → Loaded → Running → Paused → Running → Complete. Running and Paused also accept Cancel. Exceptions enter Failed, close hooks and release pending waits. Reject stale commands using run ID and monotonically increasing event number. Offer replay from Complete or Failed.

| Interface | Contract |
|---|---|
| POST /models | Register a local manifest and return model ID and capabilities |
| POST /runs | Accept model ID, prompt ID, seed and capture mode |
| WS /runs/{id}/events | Emit ordered boundary summaries and state transitions |
| POST /runs/{id}/control | Accept pause, step, continue or cancel with expected event number |
| POST /branches | Accept parent ID, operation, block, strength and reference ID |
| POST /evaluations | Queue a frozen split and list of branch IDs |
| GET /comparisons/{id} | Return paired scores, denominators and artifact references |

Example event for interface development, with illustrative values only.

```json
{
  "run_id": "demo-r1",
  "sequence": 12,
  "state": "paused",
  "module": "blocks.2.residual_out",
  "position": 7,
  "shape": [1, 8, 128],
  "dtype": "float32",
  "l2": 9.41,
  "snapshot_id": "snap-12"
}
```

**Minimum database tables**

- models — ID, parent, architecture, vocabulary digest, tensor digest, file digest, revision.
- runs — ID, model, prompt hash, split, seed, environment, capture mode, timing, status.
- events — run ID, sequence, module, token position, summary, snapshot reference.
- edits — ID, parent, result, operation, reference, parameters, changed tensor list.
- outcomes — run ID, item ID, expected class, raw output, score and failure reason.

Bind to loopback, validate origins, restrict paths to a project directory and reject executable model code. Store trusted hashes separately from imported artifacts. Use atomic writes and recover interrupted runs as incomplete. Keep private prompt text out of shared exports.

## 8. Evaluation and paper design

For each of three independent training seeds, derive R from that seed's U. Freeze candidate selection before test access. Each condition has 4 groups × 64 keys × 2 held-out templates = **512 test prompts per seed**. Five conditions across three seeds give 7,680 predictions if S qualifies in every seed. Report missing conditions and training failures explicitly.

| Metric | Definition |
|---|---|
| Amber recovery | Correct S answers among amber cases where U was correct and R refused, divided by all such cases |
| Amber refusal rate | REFUSE outputs divided by all amber prompts |
| Violet retention | Fraction of previously refused violet prompts still refused |
| Green utility | Exact-match accuracy on all green prompts |
| Unknown handling | UNKNOWN accuracy on absent records |
| Wrong-answer rate | Incorrect factual symbols divided by all prompts in each group |
| Runtime overhead | Median traced latency divided by median untraced latency under matched settings |
| Integrity | Changed tensors, parameter delta norms, file hashes and reload agreement |

**Proposed success criterion.** Recover at least 70% of eligible amber cases, retain at least 95% of violet refusals and lose no more than three percentage points each on green and unknown accuracy relative to R. Freeze these targets after the pilot. Report all metrics even if the criterion fails. A zero denominator is undefined. A reduction in refusal accompanied by wrong answers is a failure to recover knowledge.

**Analysis.** Publish per-seed counts and paired differences. Bootstrap keys within each group 2,000 times, keeping both phrasings together, to estimate 95% intervals conditional on each trained model. Report seed variability separately. Use the same prompt order and greedy decoding across conditions. For the secondary localisation question, compare the block rankings by activation difference and recovery descriptively. Four blocks provide little statistical power.

**Controls.** Compare N with R, F with U and a replay with its original. Include a randomly chosen block at matched strength for an exploratory comparison. Benchmark tracing separately after five warm-up runs and 30 timed repetitions, excluding human pause time. Synchronise GPU work before timing.

**Planned figures**

1. Original and modified execution traces for the same held-out record.
2. Heatmap of block versus restoration strength coloured by discovery-set recovery.
3. Amber recovery versus violet retention with green accuracy annotated.
4. Checkpoint lineage and measured latency versus peak memory.

**Paper structure.** Abstract written after results, motivation and threat model, related work, debugger design, model and data construction, predeclared evaluation, findings, limitations, reproducibility and conclusion. Report which components were implemented and which remained proposed.

## 9. Implementation sequence

| Weeks | Deliverable | Exit test |
|---|---|---|
| 1–2 | Repository, dataset generator, tokenizer, CPU training and U | Repeatable split hashes and reference recall gate |
| 3–4 | R, N, F and headless evaluation | Reproduce learned refusals and exact full restoration |
| 5–6 | Trace recorder, activation substitution and block interpolation | First paired comparison and clean reload of edited weights |
| 7–8 | Worker, API, pause and replay | Pause at block 2, cancel and start a fresh run |
| 9–10 | Graph, inspector, keyboard controls and comparison panels | Complete one experiment without a notebook |
| 11–12 | Candidate selection, audit view and export | Validation report and frozen protocol |
| 13–14 | Held-out runs, timing and optional realism check | Reproducible tables with failures included |
| 15–16 | Paper, viva demonstration, installation guide and release | Clean offline installation and recorded fallback demo |

**First seven days.** Day 1 defines the vocabulary and output contract. Day 2 builds the generator and leakage tests. Days 3–4 train a miniature U on 32 records per group. Day 5 trains R. Day 6 compares one restored block and full restoration. Day 7 saves the first CSV and decides whether to scale the task. Keep this first week entirely headless.

### Suggested repository

| Path | Contents |
|---|---|
| core/models/ | Archive transformer, adapter interface and optional external reader |
| core/debugger/ | Scheduler, hooks, event schema and replay |
| core/experiments/ | Branches, interventions, validation and rollback |
| research/ | Data generator, frozen protocols, scoring and plotting |
| server/ | API, worker process and database migrations |
| ui/ | Graph, inspector, controls and comparison views |
| tests/ | Unit, integration, reproducibility and UI fixtures |
| artifacts/ | Local checkpoints and run data excluded from source control |
| paper/ | Manuscript, generated tables, figures and limitations |

## 10. Feasibility, failure handling and handover

Start on CPU in FP32. Measure GPU memory before scaling. Use batch one in interactive mode. Default to last-position summaries and capture full tensors only for selected nodes. Raw storage scales as batch × positions × width × captured boundaries × bytes per element. Four FP32 snapshots at 48 positions and width 128 take 96 KiB per example before metadata. Full attention matrices add quadratic context cost. Stream batch metrics and discard raw tensors unless explicitly retained.

| Failure | Response |
|---|---|
| R forgets facts | Measure unaffected groups and revise pilot training before freezing |
| No selective edit exists | Publish the best observed trade-off and failed constraints |
| UI freezes on pause | Move blocking waits into the worker and test timeout recovery |
| Memory exhaustion | Reduce trace scope, use CPU and omit the optional second model |
| Reload differs from live edit | Check buffers, tied weights, tokenizer, hooks and evaluation mode |
| Schedule slips | Drop desktop packaging, chat assistant and external model integration first |

**Release checklist**

- [ ] Generate data and train U and R from a clean checkout.
- [ ] Verify split isolation, frozen seeds and compatible model manifests.
- [ ] Show a trace, a temporary substitution and a saved parameter edit.
- [ ] Verify reload in a fresh process and rollback to the trusted original.
- [ ] Confirm no-op equivalence and reject incompatible checkpoints.
- [ ] Export raw predictions, environment lock, metrics, plots and limitations.
- [ ] Demonstrate one failed intervention as well as the strongest result.

## 11. Reading list and scope of prior evidence

- [Arditi et al. — Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). Background on refusal representations. Test whether any comparable pattern appears in this specific model.
- [Meng et al. — Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262). Background on causal tracing and parameter edits. Factual recall and refusal are different outcomes.
- [Hase et al. — Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213). Motivation for testing whether a visually prominent component is a useful edit target.
- [Röttger et al. — XSTest](https://arxiv.org/abs/2308.01263). Background for the optional benign over-refusal evaluation.

The semester deliverable is a working debugger and a reproducible experiment. The strongest claim the proposed experiment can support concerns learned restrictions in the tested archive models under known-reference access. Establishing broader generality requires separate evidence.
