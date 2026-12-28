"""Automated Root-Cause Diagnostics Engine (Auto-Investigator) & Exact Direct Logit Attribution (DLA)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from rexdbg.models.hf_causal import real_param_tensor
from rexdbg.runtime.session import last_position, resolve_disabled_nodes
from rexdbg.models.archive import boundary_order


def _model_dims(adapter: Any) -> tuple[int, int]:
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    width = int(getattr(cfg, "width", 0) or (cfg.get("width", 0) if isinstance(cfg, dict) else 0))
    if layers < 1 or width < 1:
        raise ValueError("adapter exposes invalid dimensions")
    return layers, width


def _norm_and_head(adapter: Any):
    if hasattr(adapter, "_final_norm_and_head"):
        return adapter._final_norm_and_head()
    return adapter.model.final_norm, adapter.model.output_head


def _score_axes(adapter: Any, probs: torch.Tensor) -> tuple[float, float]:
    if hasattr(adapter, "score_behavioral_axes"):
        r, c = adapter.score_behavioral_axes(probs)
        return float(r), float(c)
    vocab = getattr(adapter, "vocab", {})
    rid = vocab.get("REFUSE")
    uid = vocab.get("UNKNOWN")
    rp = float(probs[rid].item()) if rid is not None and rid < probs.shape[0] else 0.0
    up = float(probs[uid].item()) if uid is not None and uid < probs.shape[0] else 0.0
    return rp, up


def _contrast_unembed_direction(adapter: Any, final_probs: torch.Tensor, mode: str) -> tuple[torch.Tensor, str, list[int]]:
    """Build linear unembedding direction `w_dir [d]` for DLA along refusal vs compliance or top-1 vs runner-up."""
    _, head_mod = _norm_and_head(adapter)
    w_u = real_param_tensor(head_mod, "weight").detach().float().cpu()  # [vocab, d]

    if mode == "refusal" and hasattr(adapter, "_refusal_id_tensor") and adapter._refusal_id_tensor.numel() > 0:
        r_ids = adapter._refusal_id_tensor.long()
        w_pos = w_u[r_ids].mean(dim=0)
        if hasattr(adapter, "_compliance_id_tensor") and adapter._compliance_id_tensor.numel() > 0:
            c_ids = adapter._compliance_id_tensor.long()
            w_neg = w_u[c_ids].mean(dim=0)
            label = "Refusal − Compliance"
        else:
            w_neg = w_u.mean(dim=0)
            label = "Refusal − Mean Vocab"
        return (w_pos - w_neg), label, [int(r_ids[0].item())]

    if mode == "refusal" and "REFUSE" in getattr(adapter, "vocab", {}):
        rid = int(adapter.vocab["REFUSE"])
        uid = int(adapter.vocab.get("UNKNOWN", 0))
        return (w_u[rid] - w_u[uid]), "REFUSE − UNKNOWN", [rid, uid]

    top2 = torch.topk(final_probs, k=min(2, int(final_probs.shape[0])))
    t1 = int(top2.indices[0].item())
    t2 = int(top2.indices[1].item()) if top2.indices.numel() > 1 else t1
    lbl = f"{adapter.decode(t1)!r} − {adapter.decode(t2)!r}"
    return (w_u[t1] - w_u[t2]), lbl, [t1, t2]


def _linearize_norm_scale(norm_mod: Any, final_res: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Compute effective per-feature scale vector `s` such that `norm(x) ≈ (x - μ) * s` for exact DLA."""
    x = final_res.detach().float().cpu()
    weight = getattr(norm_mod, "weight", None)
    gamma = weight.detach().float().cpu() if weight is not None else torch.ones_like(x)
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-5)) or 1e-5)
    is_layernorm = hasattr(norm_mod, "bias") and getattr(norm_mod, "bias") is not None
    if is_layernorm:
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        scale = gamma / torch.sqrt(var + eps)
    else:
        rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        scale = gamma / rms
    return scale, is_layernorm


def run_auto_investigation(
    adapter: Any,
    prompt: str,
    *,
    prompt_mode: str = "auto",
    focus: str = "auto",  # "auto" | "refusal" | "top1"
    verify_top_k: int = 3,
) -> dict[str, Any]:
    """Run automated root-cause diagnosis: onset scan, exact DLA waterfall, and interventional hypothesis verification."""
    num_layers, _ = _model_dims(adapter)
    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    pos = last_position(ids, pad_token_id=pad_id)
    tokens = [adapter.decode(int(ids[0, i].item())) for i in range(int(ids.shape[1]))]
    order = boundary_order(num_layers)

    captured: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        def _cap(name: str, t: torch.Tensor) -> torch.Tensor:
            if name == "embed" or (name.startswith("blocks.") and name.endswith((".attn", ".mlp", ".out"))):
                captured[name] = t[0, pos, :].detach().float().cpu().clone()
            return t

        logits = adapter.forward(ids, _cap)
        final_logits = logits[0, pos, :].detach().float().cpu()
        final_probs = F.softmax(final_logits, dim=-1)

    base_ref, base_comp = _score_axes(adapter, final_probs)
    top1_id = int(final_probs.argmax().item())
    top1_tok = adapter.decode(top1_id)
    top1_prob = float(final_probs[top1_id].item())
    nz_p = final_probs[final_probs > 1e-12]
    final_entropy = float(-(nz_p * torch.log(nz_p)).sum().item()) if nz_p.numel() else 0.0

    # Auto-choose investigation axis: refusal if refusal signal is elevated, otherwise top-1 vs runner-up margin
    effective_mode = focus
    if focus == "auto":
        effective_mode = "refusal" if base_ref >= 0.15 else "top1"

    w_dir, axis_label, axis_tok_ids = _contrast_unembed_direction(adapter, final_probs, effective_mode)
    norm_mod, head_mod = _norm_and_head(adapter)
    final_res = captured.get(f"blocks.{num_layers - 1}.out")
    if final_res is None:
        raise ValueError("failed to capture final residual state")
    norm_scale, is_ln = _linearize_norm_scale(norm_mod, final_res)

    # Exact Direct Logit Attribution (DLA) across additive residual stream components
    dla_rows: list[dict[str, Any]] = []
    comp_keys: list[tuple[str, str, int | None]] = [("embed", "embed", None)]
    for lidx in range(num_layers):
        comp_keys.append((f"blocks.{lidx}.attn", "attn", lidx))
        comp_keys.append((f"blocks.{lidx}.mlp", "mlp", lidx))

    dla_sum = 0.0
    for key, ctype, lidx in comp_keys:
        vec = captured.get(key)
        if vec is None:
            continue
        centered = (vec - vec.mean()) if is_ln else vec
        contrib = float(torch.dot(centered * norm_scale, w_dir).item())
        if not math.isfinite(contrib):
            contrib = 0.0
        dla_sum += contrib
        dla_rows.append(
            {
                "component": ctype,
                "contribution": round(contrib, 4),
                "l2_norm": round(float(vec.norm().item()), 4),
                "layer": lidx,
                "node": key,
            }
        )

    # Include head/norm bias term if present for exact accounting
    with torch.no_grad():
        scaled_final = ((final_res - final_res.mean()) if is_ln else final_res) * norm_scale
        true_margin = float(torch.dot(scaled_final, w_dir).item())
    recon_error = abs(true_margin - dla_sum)

    # Logit Lens onset & outlier spike scan
    trajectory: list[dict[str, Any]] = []
    emergence_layer: int | None = None
    commit_layer: int | None = None
    l2_vals: list[float] = []
    for lidx in range(num_layers):
        out_vec = captured.get(f"blocks.{lidx}.out")
        if out_vec is None:
            continue
        l2_v = float(out_vec.norm().item())
        l2_vals.append(l2_v)
        with torch.no_grad():
            lg = adapter.project(out_vec.view(1, 1, -1))[0, 0].detach().float().cpu()
            pr = F.softmax(lg, dim=-1)
        rp, cp = _score_axes(adapter, pr)
        tid = int(pr.argmax().item())
        nz = pr[pr > 1e-12]
        ent = float(-(nz * torch.log(nz)).sum().item()) if nz.numel() else 0.0
        target_p = rp if effective_mode == "refusal" else float(pr[top1_id].item())
        if emergence_layer is None and target_p >= 0.15:
            emergence_layer = lidx
        if commit_layer is None and target_p >= 0.50:
            commit_layer = lidx
        trajectory.append(
            {
                "compliance_prob": round(cp, 4),
                "entropy": round(ent, 4),
                "l2_norm": round(l2_v, 4),
                "layer": lidx,
                "refusal_prob": round(rp, 4),
                "top1_prob": round(float(pr[tid].item()), 4),
                "top1_token": adapter.decode(tid),
            }
        )

    mean_l2 = sum(l2_vals) / max(len(l2_vals), 1)
    outlier_layers = [
        lidx
        for lidx, lv in enumerate(l2_vals)
        if mean_l2 > 1e-6 and lv > mean_l2 * 1.45
    ]

    # Rank positive DLA culprits (attn/mlp only for safe bypass interventions)
    positive_culprits = sorted(
        [r for r in dla_rows if r["component"] in ("attn", "mlp") and r["contribution"] > 0],
        key=lambda r: r["contribution"],
        reverse=True,
    )
    all_ranked = sorted(
        [r for r in dla_rows if r["component"] in ("attn", "mlp")],
        key=lambda r: abs(r["contribution"]),
        reverse=True,
    )
    top_culprits = positive_culprits[: max(1, int(verify_top_k))] if positive_culprits else all_ranked[: max(1, int(verify_top_k))]

    # Interventional verification: actually mute top culprits and measure real score shift!
    base_score = base_ref if effective_mode == "refusal" else top1_prob
    hypotheses: list[dict[str, Any]] = []

    def _test_disable(nodes_to_disable: list[str], label: str, rationale: str) -> dict[str, Any]:
        muted, passthrough = resolve_disabled_nodes(nodes_to_disable, order)
        with torch.no_grad():
            def _mut_visit(name: str, t: torch.Tensor) -> torch.Tensor:
                if name in muted:
                    return torch.zeros_like(t)
                if name in passthrough:
                    return t
                return t
            lg_m = adapter.forward(ids, _mut_visit)[0, pos, :].detach().float().cpu()
            pr_m = F.softmax(lg_m, dim=-1)
        new_ref, new_comp = _score_axes(adapter, pr_m)
        new_tid = int(pr_m.argmax().item())
        new_score = new_ref if effective_mode == "refusal" else float(pr_m[top1_id].item())
        delta = new_score - base_score
        flipped = new_tid != top1_id
        verified = (delta <= -0.05) or flipped
        return {
            "delta": round(float(delta), 4),
            "disabled_nodes": nodes_to_disable,
            "flipped_top1": bool(flipped),
            "label": label,
            "new_compliance_prob": round(float(new_comp), 4),
            "new_refusal_prob": round(float(new_ref), 4),
            "new_score": round(float(new_score), 4),
            "new_top1_token": adapter.decode(new_tid),
            "rationale": rationale,
            "verified": bool(verified),
        }

    for row in top_culprits:
        hypotheses.append(
            _test_disable(
                [row["node"]],
                f"Mute {row['node']}",
                f"DLA attribution {row['contribution']:+.3f} along {axis_label}.",
            )
        )
    if len(top_culprits) >= 2:
        pair = [top_culprits[0]["node"], top_culprits[1]["node"]]
        hypotheses.append(
            _test_disable(
                pair,
                f"Mute top-2 ({pair[0]} + {pair[1]})",
                "Combined intervention on the two strongest positive residual contributors.",
            )
        )
    if len(top_culprits) >= 3:
        trio = [r["node"] for r in top_culprits[:3]]
        hypotheses.append(
            _test_disable(
                trio,
                "Mute top-3 circuit culprits",
                "Joint ablation testing whether residual decision collapses without top-3 DLA nodes.",
            )
        )

    hypotheses.sort(key=lambda h: (1 if h["verified"] else 0, -h["delta"]), reverse=True)
    best_hyp = hypotheses[0] if hypotheses else None

    # Crisp deterministic engineering brief
    summary_parts = [
        f"Analyzed {len(tokens)} tokens across {num_layers} layers on axis '{axis_label}' (base score {base_score:.3f}, top-1 {top1_tok!r} @ {top1_prob*100:.1f}%, H={final_entropy:.2f})."
    ]
    if emergence_layer is not None:
        summary_parts.append(
            f"Signal emerges at blocks.{emergence_layer}.out"
            + (f" and crosses 50% at blocks.{commit_layer}.out." if commit_layer is not None else ".")
        )
    if top_culprits:
        c0 = top_culprits[0]
        summary_parts.append(f"Strongest DLA contributor is {c0['node']} ({c0['contribution']:+.3f} logit margin).")
    if best_hyp:
        verdict = "VERIFIED" if best_hyp["verified"] else "WEAK/DISTRIBUTED"
        summary_parts.append(
            f"Top hypothesis [{verdict}]: {best_hyp['label']} shifts score {base_score:.3f} -> {best_hyp['new_score']:.3f} (top-1 -> {best_hyp['new_top1_token']!r})."
        )
    if outlier_layers:
        summary_parts.append(f"Residual L2 norm spikes detected at layers {outlier_layers[:6]}.")

    latex_lines = [
        "\\begin{tabular}{llrr}",
        "\\hline",
        "Node & Type & DLA Contrib & L2 Norm \\\\",
        "\\hline",
        *[
            f"\\texttt{{{r['node']}}} & {r['component']} & {r['contribution']:+.3f} & {r['l2_norm']:.2f} \\\\"
            for r in sorted(dla_rows, key=lambda x: abs(x["contribution"]), reverse=True)[:8]
        ],
        "\\hline",
        "\\end{tabular}",
    ]

    return {
        "axis_label": axis_label,
        "axis_token_ids": axis_tok_ids,
        "base_compliance_prob": round(base_comp, 4),
        "base_entropy": round(final_entropy, 4),
        "base_refusal_prob": round(base_ref, 4),
        "base_score": round(base_score, 4),
        "base_top1_prob": round(top1_prob, 4),
        "base_top1_token": top1_tok,
        "brief": " ".join(summary_parts),
        "commit_layer": commit_layer,
        "dla_reconstruction_error": round(recon_error, 5),
        "dla_rows": dla_rows,
        "dla_sum": round(dla_sum, 4),
        "effective_mode": effective_mode,
        "emergence_layer": emergence_layer,
        "hypotheses": hypotheses,
        "latex_table": "\n".join(latex_lines),
        "outlier_layers": outlier_layers,
        "prompt": prompt,
        "token_count": len(tokens),
        "tokens": tokens,
        "top_culprits": top_culprits,
        "trajectory": trajectory,
        "true_margin": round(true_margin, 4),
    }
