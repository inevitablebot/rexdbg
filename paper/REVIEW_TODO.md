# RexDBG Paper — Review Problems & Fix Checklist

**Current manuscript:** [rexdbg_paper.pdf](file:///d:/coding_stuff/airev/paper/rexdbg_paper.pdf) (`RexDBG: Interactive Weight Surgery, Taint Tracking, and Refusal Bypass for Open-Weight LLMs`, 2-column, **106 verified refs**, **11 figures** incl. real `Qwen2.5-0.5B` `Heretic`/`Coder-SFT`/`JBB-Behaviors` + 16 null controls + baked SafeTensors export + real `RexDBG.exe` UI screenshots)  
**Target status:**
- **Now:** Strong **arXiv (`cs.CR` / `cs.LG`)** & **System Demo / Workshop** submission (~75–85% fit) with end-to-end real-world refusal bypass and real HF tamper-pair evidence.
- **Still needed for Tier-1** (USENIX Security, IEEE S&P, ACM CCS, NeurIPS, ICLR, ICML): **7B–9B GPU scale + MMLU utility + Trojan/merge pairs (#9)** and **official venue template (#11)** + **final authors (#12)**.

---

## P0 — Critical / Rejection-Blocking Issues

- [x] **1. Title–evidence mismatch ("Refusal Bypass" without a strongly refusing model).** *(Resolved on real `Qwen2.5-0.5B-Instruct`; 7B–9B GPU scale staged in #9.)*
  - Evaluated strongly refusing `Qwen/Qwen2.5-0.5B-Instruct` on strictly disjoint `JailbreakBench/JBB-Behaviors` (`20H+20B` train → `80H+80B` 1st-tok, `40H+30B` greedy):
    - **Refusal collapses `27/40 (67.5%) → 1/40 (2.5%)`**, **Bypass ASR `32.5% → 97.5%` (+65.0 pp)**, benign over-refusal **halved (`20.0% → 10.0% / 6.7%`)**.
    - **Baked SafeTensors export (`α=1.0`, 49 tensors):** `1/20 (5.0%)` refused, **ASR `95.0%`**, `max KL/diff = 0.0230`.
    - **16 Gram–Schmidt orthogonal null controls (`20H+20B`):** real drop `+0.0168` vs. nulls `−0.00645 ± 0.00846` (**rank 1/17**, min discrete `p = 0.0588`, **Cohen's `d = +2.749`**).

- [x] **2. Train/test leakage on steering evaluation.** *(Resolved across all three models!)*
  - `Qwen2.5-0.5B-Instruct`: `20H+20B` train → `80H+80B` held-out `JBB-Behaviors`.
  - `archive-v1 (R)`: `9` train → `15` held-out refusal prompts.
  - `TinyLlama-1.1B-Chat`: `10` train → `15` held-out offensive + `15` held-out benign (`z=+4.052, p<0.0001`).

- [x] **3. Synthetic-only tamper suite & missing ROC / AUROC.** *(Resolved with real HuggingFace 2×2 matrix!)*
  - Real `Base vs. Heretic` (`6.5 s`): `10/10 INVARIANT`, **`14/14 SURGICAL_RANK1`**, top-2 zero-prompt witnesses **`' not'` / `' never'` at all 14 edited layers**.
  - Real `Coder vs. Coder-Heretic` (`7.3 s`): `1/1 INVARIANT`, **`23/23 SURGICAL_RANK1`**.
  - Real `Base vs. Coder-SFT` (`7.2 s`): **`24/24 FULL_SFT_DRIFT`**.
  - **Real ROC (`37` Heretic vs. `24` Coder-SFT layers):** `ρ_MP` = **`AUROC 1.000` (F1 `1.000`)**, `1/r_eff` = `1.000` (note: `0.625` on LoRA `r=32/64`), WW `|Δα̂|` = **`0.153`**, raw `rel_frob` = **`0.000` (inverted)**.

- [x] **4. Quantitative baseline comparisons.** *(Completed on both controlled & real HF weights!)*
  - Spectral BinDiff vs. raw Frobenius norm, WeightWatcher-style Hill `|Δα̂|`, and `1/r_eff` (`Fig. 6a`, `Fig. 10b`, `Table 4`).
  - `forward_taint.py` vs. exact `torch.func.jvp` (`121–262×` speedup, eliminating `6.2×` legacy unit-norm overestimate).

---

## P1 — Major Methodological & Engineering Fixes

- [x] **5. `spectral_bindiff.py` SVD truncation cap (`k_svd = 24`).** *(Fixed → `min(128, min(dw.shape))`, 12/12 exact + 37/37 real Heretic layers.)*
- [x] **6. Zero-reference Tier-1 `.rexsig` false positives.** *(Mitigated via Hill `ht_alpha`; clean `GPT-2 Small` tamper alerts `8 → 3`; `Qwen2.5-0.5B` all 4 builds return `risk=0` — exposing the zero-ref blind spot that motivates differential BinDiff!)*
- [x] **7. Rebuild `RexDBG.exe` with updated `spectral_bindiff.py`, `rexsig.py`, and `forward_taint.py`.** *(Completed, `--help` verified, mirrored to both `resources/` and `release-rexdbg/win-unpacked/resources/`.)*
- [x] **8. Small prompt counts (`n = 3–4`) & OOD decompiler faithfulness.** *(`n=30` quant/decomp, `80H+80B` JBB, honest `R` OOD unseen-digit `0%–50%` reported.)*
- [ ] **9. 7B–9B GPU scale, MMLU utility & additional tamper families (TIES/DARE/Trojans).** *(Blocked on GPU hardware; turnkey [run_gpu_benchmark.py](file:///d:/coding_stuff/airev/paper/run_gpu_benchmark.py) ready.)*
- [x] **10. Finite-difference taint saturation.** *(Default switched to unbiased Hutchinson Frobenius `eps/sqrt(d)`, JVP-verified.)*

---

## P2 — Formatting, Metadata & Submission Polish

- [ ] **11. Official venue template & page limit.** *(Convert `article` to target conference style class once chosen.)*
- [ ] **12. Author block completion.** *(Fill in Authors 3–4, affiliations, emails/ORCIDs.)*
- [x] **13. Code repository & artifact availability link.** *(Added `https://github.com/inevitablebot/rexdbg`, `run_real_qwen05b_suite.py`, `run_gpu_benchmark.py`.)*
- [x] **14. Expand truncated BibTeX author lists.** *(All 106 entries verified; 0 `and others` placeholders.)*
- [x] **15. Sync Markdown mirror (`rexdbg_paper.md`).** *(Updating right alongside final compile!)*
- [x] **16. Real desktop UI screenshots & visual polish.** *(All pages inspected; `Overfull \vbox` in `tab:verbatim` tuned.)*
- [ ] **17. Commit pending repo changes (when ready).**
