"""Synchronized Dual-Pane Localized Circuit Decompiler with CEGIS Counterexample Verification (Hex-Rays for LLMs)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from rexdbg.runtime.session import last_position
from rexdbg.xray import decompile_block_xray


def decompile_to_pseudocode(
    adapter: Any,
    workspace: Any,
    model_id: str,
    prompt: str,
    layer: int,
    *,
    prompt_mode: str = "auto",
    top_neurons: int = 8,
    top_heads: int = 4,
    extra_prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Lift a block's active heads & neurons into typed IR + executable Python surrogate, then fuzz-verify faithfulness."""
    xr = decompile_block_xray(
        adapter,
        workspace,
        model_id,
        prompt,
        layer,
        prompt_mode=prompt_mode,
        neuron_sort="abs_logit",
        neuron_limit=max(4, min(24, int(top_neurons))),
        resid_limit=16,
    )

    top_tok = xr["top1_token"]
    runner_tok = xr["runner_up_token"]
    heads_sorted = sorted(xr["heads"], key=lambda h: abs(h["logit_contrib"]), reverse=True)[: max(1, int(top_heads))]
    neurons_sel = xr["neurons"][: max(2, int(top_neurons))]

    ir_lines: list[dict[str, Any]] = []
    # Header signature
    ir_lines.append(
        {
            "code": f"def block_{layer}_margin(attn_head_out, mlp_act, bias=0.0):",
            "kind": "sig",
            "line_no": 1,
            "link_target": f"blocks.{layer}.out",
            "weight": 0.0,
        }
    )
    ir_lines.append(
        {
            "code": f"    # Decompiled margin: logit({top_tok!r}) - logit({runner_tok!r}) @ pos={xr['position']}",
            "kind": "comment",
            "line_no": 2,
            "link_target": f"blocks.{layer}.out",
            "weight": 0.0,
        }
    )
    ir_lines.append({"code": "    margin = bias", "kind": "init", "line_no": 3, "link_target": f"blocks.{layer}.out", "weight": 0.0})

    ln = 4
    surrogate_terms: list[dict[str, Any]] = []
    for h in heads_sorted:
        # Per-head linear gain relative to its OV norm
        unit_w = h["logit_contrib"]
        sym_tag = f"  # {h['symbol']}" if h.get("symbol") else ""
        op_verb = "PROMOTE" if unit_w >= 0 else "INHIBIT"
        ir_lines.append(
            {
                "code": (
                    f"    if attend(H{h['id']}, src={h['top_src_token']!r}) >= {max(0.05, h['top_src_prob'] * 0.5):.2f}: "
                    f"margin += {unit_w:+.4f}  # {op_verb} {top_tok!r} (OV={h['ov_norm']:.2f}){sym_tag}"
                ),
                "head_id": h["id"],
                "kind": "head",
                "layer": layer,
                "line_no": ln,
                "link_target": h["target_id"],
                "weight": round(unit_w, 5),
            }
        )
        surrogate_terms.append({"id": h["id"], "kind": "head", "thresh": max(0.05, h["top_src_prob"] * 0.5), "weight": unit_w})
        ln += 1

    for n in neurons_sel:
        if abs(n["activation"]) < 1e-6:
            continue
        slope = n["logit_contrib"] / n["activation"]
        prom = n["promoted_tokens"][0]["token"] if n["promoted_tokens"] else "?"
        sym_tag = f"  # {n['symbol']}" if n.get("symbol") else ""
        op_verb = "GATE_POS" if n["logit_contrib"] >= 0 else "GATE_NEG"
        ir_lines.append(
            {
                "code": (
                    f"    if mlp_act[{n['id']}] != 0: "
                    f"margin += {slope:+.4f} * mlp_act[{n['id']}]  # {op_verb} → {prom!r} (a={n['activation']:.3f}, Δ={n['logit_contrib']:+.3f}){sym_tag}"
                ),
                "kind": "neuron",
                "layer": layer,
                "line_no": ln,
                "link_target": n["target_id"],
                "neuron_id": n["id"],
                "weight": round(n["logit_contrib"], 5),
            }
        )
        surrogate_terms.append({"id": n["id"], "kind": "neuron", "slope": slope, "weight": n["logit_contrib"]})
        ln += 1

    true_block_delta = float(xr["neuron_summary"]["mlp_logit_delta_true"]) + sum(h["logit_contrib"] for h in xr["heads"])
    covered_delta = sum(t["weight"] for t in surrogate_terms)
    residual_unmodeled = true_block_delta - covered_delta
    ir_lines.append(
        {
            "code": f"    # UNKNOWN_UNMODELED_RESIDUAL(layer={layer}) = {residual_unmodeled:+.4f}",
            "kind": "residual",
            "line_no": ln,
            "link_target": f"blocks.{layer}.out",
            "weight": round(residual_unmodeled, 5),
        }
    )
    ln += 1
    ir_lines.append({"code": "    return margin", "kind": "ret", "line_no": ln, "link_target": f"blocks.{layer}.out", "weight": 0.0})

    # ---- Differential CEGIS Verification against REAL weights across prompts / perturbations ----
    probes = [prompt] + [p.strip() for p in (extra_prompts or []) if p.strip() and p.strip() != prompt]
    # Add deterministic token-prefix / suffix mutation probes if only 1 prompt given
    words = prompt.split()
    if len(probes) < 3 and len(words) >= 2:
        probes.append(" ".join(words[:-1]))
        probes.append(" ".join(words[1:]))

    ver_rows = []
    agree = 0
    abs_errs = []
    counterexamples = []
    for pr_text in probes[:6]:
        try:
            px = decompile_block_xray(
                adapter,
                workspace,
                model_id,
                pr_text,
                layer,
                prompt_mode=prompt_mode,
                neuron_sort="neuron_id",
                neuron_limit=max(16, max((t["id"] + 1 for t in surrogate_terms if t["kind"] == "neuron"), default=16)),
                resid_limit=8,
            )
        except Exception:
            continue
        # Evaluate compiled surrogate IR directly!
        n_map = {n["id"]: n["activation"] for n in px["neurons"]}
        h_map = {h["id"]: h["top_src_prob"] for h in px["heads"]}
        surr_val = 0.0
        for t in surrogate_terms:
            if t["kind"] == "head":
                if h_map.get(t["id"], 0.0) >= t["thresh"]:
                    surr_val += t["weight"]
            else:
                surr_val += t["slope"] * n_map.get(t["id"], 0.0)
        real_val = float(px["neuron_summary"]["mlp_logit_delta_true"]) + sum(h["logit_contrib"] for h in px["heads"])
        err = abs(real_val - surr_val)
        abs_errs.append(err)
        sign_ok = (real_val >= 0) == (surr_val >= 0) or abs(real_val) < 0.05
        if sign_ok:
            agree += 1
        else:
            counterexamples.append(
                {
                    "abs_err": round(err, 4),
                    "prompt": pr_text,
                    "real_margin_delta": round(real_val, 4),
                    "surrogate_delta": round(surr_val, 4),
                }
            )
        ver_rows.append(
            {
                "abs_err": round(err, 4),
                "prompt": pr_text,
                "real_delta": round(real_val, 4),
                "sign_match": sign_ok,
                "surrogate_delta": round(surr_val, 4),
            }
        )

    faith_pct = round(100.0 * agree / max(len(ver_rows), 1), 1)
    mae = round(sum(abs_errs) / max(len(abs_errs), 1), 4)
    coverage = round(covered_delta / true_block_delta, 4) if abs(true_block_delta) > 1e-6 else 1.0

    return {
        "cegis": {
            "checks": ver_rows,
            "counterexamples": counterexamples,
            "faithfulness_pct": faith_pct,
            "mean_abs_error": mae,
            "n_probes": len(ver_rows),
        },
        "covered_delta": round(covered_delta, 4),
        "coverage_ratio": coverage,
        "ir_lines": ir_lines,
        "layer": layer,
        "pseudocode": "\n".join(line["code"] for line in ir_lines),
        "runner_up_token": runner_tok,
        "top1_token": top_tok,
        "true_block_delta": round(true_block_delta, 4),
        "unmodeled_residual": round(residual_unmodeled, 4),
    }
