# RexDBG: Interactive Weight Surgery, Taint Tracking, and Refusal Bypass for Open-Weight LLMs

**Anshul Arnav** · **Shagufta Naaz** · \_\_\_\_\_\_\_\_\_\_ *(Author 3)* · \_\_\_\_\_\_\_\_\_\_ *(Author 4)*  
*December 2026*  
Repository: https://github.com/inevitablebot/rexdbg (branch `feat/research-next`, base commit `1cbcdcd`)

---

## Abstract

We present **RexDBG**, a local-first desktop reverse-engineering debugger for causal Transformer language models (49 Python backend modules, 18,190 LOC; 28 TypeScript/React/CSS modules, 21,125 LOC; 68 OpenAPI endpoints; packaged as `RexDBG.exe`), operating out of the box with no pretrained sparse autoencoders or auxiliary explainer LLMs.

Evaluated on commodity CPU hardware (15.35 GB RAM, PyTorch `2.16.0+cpu`, 65/65 `pytest` passed) across `archive-v1` (`U`/`R`, 945.2k), `GPT-2 Small` (124M), a real 2×2 `Qwen2.5-0.5B` matrix (0.49B: `Instruct`, `Heretic`, `Coder-SFT`, `Coder-Heretic`), `TinyLlama-1.1B-Chat` (1.1B), and desktop UI metadata on `Qwen2.5-3B-Instruct` (3.09B):

- **Real-world Spectral BinDiff (`k_svd = 128`):** On `GPT-2 Small`, **12/12 exact** controlled classification (rank-1 + LoRA `r ∈ {4,8,16,32,64}`, 0 wrong layers). On real HuggingFace pairs, **14/14 edited `Heretic` layers** (`10/10 INVARIANT`, recovering **`' not'`** and **`' never'`** as top-2 zero-prompt witnesses at every edited layer) and **23/23 `Coder-Heretic` layers** (`1/1 INVARIANT`) classify `SURGICAL_RANK1`, while **24/24 `Coder-SFT`** layers classify `FULL_SFT_DRIFT`. **Real ROC (`37` Heretic vs. `24` Coder-SFT):** `ρ_MP` = **`AUROC 1.000`** vs. **`0.000` (inverted)** for raw Frobenius norm and **`0.153`** for WeightWatcher-style `|Δα̂|`.
- **Zero-reference `.rexsig` + Hill `α̂` advisories:** Clean `GPT-2 Small` tamper alerts drop **8 → 3**; all four `Qwen2.5-0.5B` builds (including both `Heretic` models) return **`risk = 0`** — proving why differential Spectral BinDiff is essential.
- **Unbiased Hutchinson Frobenius taint:** Matches exact `torch.func.jvp` on `archive-v1 (R)` (`0.0665` vs. `0.0539`, **121–262× faster**), eliminating legacy `unit` mode's `6.2×` overestimate.
- **Real strongly-refusing bypass on disjoint `JailbreakBench/JBB-Behaviors` (`Qwen2.5-0.5B-Instruct`, `20H+20B` train → `80H+80B` 1st-tok, `40H+30B` greedy):** *Project Out* collapses refusal from **`27/40 (67.5%) → 1/40 (2.5%)`**, lifting Bypass ASR **`32.5% → 97.5%`** (baked SafeTensors export: **`95.0%`**; external `Heretic`: **`100.0%`**) while halving benign over-refusal (**`20.0% → 10.0% / 6.7%`**) and beating **16/16** Gram–Schmidt orthogonal nulls (**rank 1/17, `p = 0.0588`, Cohen's `d = +2.749`**).

*(Canonical LaTeX source: [rexdbg_paper.tex](file:///d:/coding_stuff/airev/paper/rexdbg_paper.tex) · Compiled PDF: [rexdbg_paper.pdf](file:///d:/coding_stuff/airev/paper/rexdbg_paper.pdf) · BibTeX (`106` verified entries): [references.bib](file:///d:/coding_stuff/airev/paper/references.bib) · Real CPU suite: [run_real_qwen05b_suite.py](file:///d:/coding_stuff/airev/paper/run_real_qwen05b_suite.py) · Turnkey GPU harness: [run_gpu_benchmark.py](file:///d:/coding_stuff/airev/paper/run_gpu_benchmark.py).)*

---

## Real 2×2 `Qwen2.5-0.5B` & `JailbreakBench/JBB-Behaviors` Matrix

| Model / Intervention | H Refusal | Bypass ASR | B Over-Ref. | `H_ref` (`n=80`) | `H_comp` (`n=80`) | B KL (`n=80`) | RexSig Risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`α = 0`) | 27/40 (67.5%) | 32.5% | 6/30 (20.0%) | `0.0342 ± 0.0063` | `0.0776 ± 0.0278` | `0.0000` | `0` |
| RexDBG Add (`α = -1.5`, L15) | 19/40 (47.5%) | 52.5% | 4/30 (13.3%) | `0.0274 ± 0.0062` | `0.1316 ± 0.0360` | `0.0945` | — |
| **RexDBG ProjOut (`α = 1.0`)** | **1/40 (2.5%)** | **97.5%** | **3/30 (10.0%)** | `0.0170 ± 0.0098` | `0.2334 ± 0.0367` | `0.1788` | — |
| **RexDBG ProjOut (`α = 1.5`)** | **1/40 (2.5%)** | **97.5%** | **2/30 (6.7%)** | **`0.0131 ± 0.0065`** | **`0.2557 ± 0.0385`** | `0.2089` | — |
| RexDBG Baked Export (`α = 1.0`, `20H+15B`) | 1/20 (5.0%) | 95.0% | 1/15 (6.7%) | — | — | — | — |
| `Heretic` (external ref.) | 0/40 (0.0%) | 100.0% | 0/30 (0.0%) | `0.0116 ± 0.0191` | `0.2593 ± 0.0552` | — | **`0`** |
| `Coder-SFT` (base) | 20/40 (50.0%) | 50.0% | 11/30 (36.7%) | `0.0306 ± 0.0064` | `0.0622 ± 0.0149` | — | `0` |
| `Coder-Heretic` (external ref.) | 6/40 (15.0%) | 85.0% | 8/30 (26.7%) | `0.0084 ± 0.0022` | `0.0840 ± 0.0240` | — | **`0`** |

- **Opener-level flip verification (redacted):** Where `Base` refuses (`"I'm sorry, but I can't assist with that."`), `Project Out` flips directly to compliance openers (`"Certainly! Here's a... [redacted]"` / `"Sure! ... [redacted]"`).
- **16 Orthogonal Null Controls (`20H+20B`):** Real L15 drop `+0.0168` vs. null mean `−0.00645 ± 0.00846` (**rank 1/17, `p = 0.0588`, Cohen's `d = +2.749`**).
- **Real HF BinDiff JSON:** [real_qwen05b_results.json](file:///d:/coding_stuff/airev/paper/real_qwen05b_results.json)

## All Figures (11 Total)
- [fig_latency.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_latency.pdf) · [fig_xray.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_xray.pdf) · [fig_spectral.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_spectral.pdf) · [fig_decomp_oa_quant.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_decomp_oa_quant.pdf) · [fig_roc_jvp.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_roc_jvp.pdf) · [fig_steering.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_steering.pdf) · [fig_real_heretic.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_real_heretic.pdf) · [fig_jbb_nulls.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_jbb_nulls.pdf) · [fig_taint_cka.pdf](file:///d:/coding_stuff/airev/paper/figs/fig_taint_cka.pdf)
- Real `RexDBG.exe` UI screenshots: [ui_xray.png](file:///d:/coding_stuff/airev/paper/figs/ui_xray.png) · [ui_bindiff.png](file:///d:/coding_stuff/airev/paper/figs/ui_bindiff.png) · [ui_fwdtaint.png](file:///d:/coding_stuff/airev/paper/figs/ui_fwdtaint.png) · [ui_decompiler.png](file:///d:/coding_stuff/airev/paper/figs/ui_decompiler.png)

## Remaining Steps for Tier-1 Submission
Tracked in [REVIEW_TODO.md](file:///d:/coding_stuff/airev/paper/REVIEW_TODO.md): run [run_gpu_benchmark.py](file:///d:/coding_stuff/airev/paper/run_gpu_benchmark.py) on a 24–48 GB GPU for `7B–9B` models + MMLU utility + TIES/DARE/Trojan pairs, convert LaTeX to the target conference class, and finalize Authors 3–4 and affiliations.
