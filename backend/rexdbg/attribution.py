"""Linear-time Attribution Patching (AtP / AtP*), Integrated Gradients (EAP-IG), and Differentiable Edge-Mask Circuit Discovery."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rexdbg.patching import _get_block_and_oproj, _resolve_model_dims
from rexdbg.runtime.session import last_position


def _score_tensor(adapter: Any, logits_vec: torch.Tensor, metric: str, target_token_id: int | None) -> torch.Tensor:
    probs = F.softmax(logits_vec.float(), dim=-1)
    if metric == "target_token":
        if target_token_id is not None and 0 <= target_token_id < probs.shape[0]:
            return probs[target_token_id]
        return probs.max()
    if metric == "refusal":
        if hasattr(adapter, "_refusal_id_tensor") and adapter._refusal_id_tensor.numel() > 0:
            idx = adapter._refusal_id_tensor.to(device=probs.device, dtype=torch.long)
            return probs[idx].sum()
        rid = getattr(adapter, "vocab", {}).get("REFUSE")
        if rid is not None and rid < probs.shape[0]:
            return probs[rid]
    if metric == "compliance":
        if hasattr(adapter, "_compliance_id_tensor") and adapter._compliance_id_tensor.numel() > 0:
            idx = adapter._compliance_id_tensor.to(device=probs.device, dtype=torch.long)
            return probs[idx].sum()
        uid = getattr(adapter, "vocab", {}).get("UNKNOWN")
        if uid is not None and uid < probs.shape[0]:
            return probs[uid]
    return probs.max()


def _get_block_modules(adapter: Any, layer_idx: int) -> tuple[Any, Any, Any]:
    """Return `(block_mod, attn_mod, mlp_mod)` for HF or Archive models."""
    model = adapter.model
    mt = getattr(adapter, "model_type", None)
    if mt == "gpt2":
        b = model.transformer.h[layer_idx]
        return b, b.attn, b.mlp
    if mt is not None and hasattr(model, "model") and hasattr(model.model, "layers"):
        b = model.model.layers[layer_idx]
        return b, b.self_attn, b.mlp
    if hasattr(model, "blocks"):
        b = model.blocks[layer_idx]
        return b, b.attn_out, b.mlp_out
    raise ValueError("adapter does not expose transformer blocks")


def _forward_diff(adapter: Any, ids: torch.Tensor) -> torch.Tensor:
    if hasattr(adapter, "model_type"):
        return adapter.model(ids, output_attentions=False, use_cache=False).logits
    return adapter.model(ids)


def _capture_activations(adapter: Any, ids: torch.Tensor, pos: int, num_layers: int, num_heads: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    acts: dict[str, torch.Tensor] = {}
    handles = []
    try:
        for lidx in range(num_layers):
            blk, attn_m, mlp_m = _get_block_modules(adapter, lidx)
            _, oproj = _get_block_and_oproj(adapter, lidx)

            def _make_h(key: str):
                def _h(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    acts[key] = t[0, pos, :].detach().float().cpu().clone()
                    return out
                return _h

            def _make_head_pre(l_i: int):
                def _pre(_m, args):
                    x = args[0]
                    if x.ndim == 3:
                        hd = x.shape[-1] // num_heads
                        if hd > 0 and hd * num_heads == x.shape[-1]:
                            for h_i in range(num_heads):
                                acts[f"blocks.{l_i}.head.{h_i}"] = x[0, pos, h_i * hd : (h_i + 1) * hd].detach().float().cpu().clone()
                    return None
                return _pre

            handles.append(attn_m.register_forward_hook(_make_h(f"blocks.{lidx}.attn")))
            handles.append(mlp_m.register_forward_hook(_make_h(f"blocks.{lidx}.mlp")))
            handles.append(blk.register_forward_hook(_make_h(f"blocks.{lidx}.out")))
            handles.append(oproj.register_forward_pre_hook(_make_head_pre(lidx)))

        with torch.no_grad():
            logits = _forward_diff(adapter, ids)[0, pos, :].detach().float().cpu()
        return acts, logits
    finally:
        for h in handles:
            h.remove()


def _capture_grads_at_alpha(
    adapter: Any,
    ids: torch.Tensor,
    pos: int,
    *,
    num_layers: int,
    num_heads: int,
    metric: str,
    target_token_id: int | None,
    clean_acts: dict[str, torch.Tensor],
    corrupt_acts: dict[str, torch.Tensor],
    interp_alpha: float | None = None,
) -> dict[str, torch.Tensor]:
    """Capture `d score / d act` at every attn, mlp, out, and attention head in ONE backward pass."""
    holders: dict[str, torch.Tensor] = {}
    handles = []
    try:
        for lidx in range(num_layers):
            blk, attn_m, mlp_m = _get_block_modules(adapter, lidx)
            _, oproj = _get_block_and_oproj(adapter, lidx)

            def _make_gh(key: str):
                def _h(_m, _i, out):
                    is_tup = isinstance(out, tuple)
                    main = out[0] if is_tup else out
                    mod = main.clone()
                    if interp_alpha is not None and key in clean_acts and key in corrupt_acts:
                        ca = clean_acts[key].to(device=mod.device, dtype=torch.float32)
                        cb = corrupt_acts[key].to(device=mod.device, dtype=torch.float32)
                        vec = (ca + interp_alpha * (cb - ca)).to(dtype=mod.dtype)
                        mod[0, pos, :] = vec
                    slot = mod[0, pos, :].detach().float().requires_grad_(True)
                    holders[key] = slot
                    mod[0, pos, :] = slot.to(dtype=mod.dtype)
                    return (mod, *out[1:]) if is_tup else mod
                return _h

            def _make_head_gpre(l_i: int):
                def _pre(_m, args):
                    x = args[0]
                    if x.ndim != 3:
                        return None
                    hd = x.shape[-1] // num_heads
                    if hd <= 0 or hd * num_heads != x.shape[-1]:
                        return None
                    mod = x.clone()
                    for h_i in range(num_heads):
                        hk = f"blocks.{l_i}.head.{h_i}"
                        slot = mod[0, pos, h_i * hd : (h_i + 1) * hd].detach().float().requires_grad_(True)
                        holders[hk] = slot
                        mod[0, pos, h_i * hd : (h_i + 1) * hd] = slot.to(dtype=mod.dtype)
                    return (mod, *args[1:])
                return _pre

            handles.append(attn_m.register_forward_hook(_make_gh(f"blocks.{lidx}.attn")))
            handles.append(mlp_m.register_forward_hook(_make_gh(f"blocks.{lidx}.mlp")))
            handles.append(blk.register_forward_hook(_make_gh(f"blocks.{lidx}.out")))
            handles.append(oproj.register_forward_pre_hook(_make_head_gpre(lidx)))

        with torch.enable_grad():
            lg = _forward_diff(adapter, ids)[0, pos, :]
            sc = _score_tensor(adapter, lg, metric, target_token_id)
            sc.backward()

        grads: dict[str, torch.Tensor] = {}
        for k, slot in holders.items():
            if slot.grad is not None and torch.isfinite(slot.grad).all():
                grads[k] = slot.grad.detach().float().cpu().clone()
            else:
                grads[k] = torch.zeros_like(slot.detach().cpu())
        return grads
    finally:
        for h in handles:
            h.remove()


def _optimize_edge_masks(
    adapter: Any,
    clean_ids: torch.Tensor,
    clean_pos: int,
    *,
    num_layers: int,
    clean_acts: dict[str, torch.Tensor],
    corrupt_acts: dict[str, torch.Tensor],
    clean_score: float,
    corrupt_score: float,
    metric: str,
    target_token_id: int | None,
    steps: int = 25,
    sparsity_lambda: float = 0.08,
    threshold: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Differentiable continuous mask optimization over all attn/mlp branch nodes."""
    branch_keys = [f"blocks.{l}.{c}" for l in range(num_layers) for c in ("attn", "mlp")]
    mask_logits = nn.Parameter(torch.full((len(branch_keys),), 1.5, dtype=torch.float32))
    opt = torch.optim.Adam([mask_logits], lr=0.25)
    history: list[dict[str, Any]] = []
    gap = clean_score - corrupt_score

    def _run_masked(masks_t: torch.Tensor) -> torch.Tensor:
        handles = []
        try:
            for idx, key in enumerate(branch_keys):
                lidx = int(key.split(".")[1])
                comp = key.split(".")[2]
                _, attn_m, mlp_m = _get_block_modules(adapter, lidx)
                mod_target = attn_m if comp == "attn" else mlp_m
                cb = corrupt_acts.get(key)
                if cb is None:
                    continue

                def _mh(_m, _i, out, m_val=masks_t[idx], c_vec=cb):
                    is_tup = isinstance(out, tuple)
                    main = out[0] if is_tup else out
                    clean_p = main[0, clean_pos, :].float()
                    corr_p = c_vec.to(device=clean_p.device, dtype=torch.float32)
                    mv = m_val.to(device=clean_p.device)
                    blended = (mv * clean_p + (1.0 - mv) * corr_p).to(dtype=main.dtype)
                    row0 = torch.cat(
                        [main[0:1, :clean_pos, :], blended.unsqueeze(0).unsqueeze(0), main[0:1, clean_pos + 1 :, :]],
                        dim=1,
                    )
                    out_m = row0 if main.shape[0] == 1 else torch.cat([row0, main[1:, :, :]], dim=0)
                    return (out_m, *out[1:]) if is_tup else out_m

                handles.append(mod_target.register_forward_hook(_mh))
            return _forward_diff(adapter, clean_ids)[0, clean_pos, :]
        finally:
            for h in handles:
                h.remove()

    n_steps = max(5, min(80, int(steps)))
    with torch.enable_grad():
        for st in range(n_steps):
            opt.zero_grad()
            masks = torch.sigmoid(mask_logits)
            lg = _run_masked(masks)
            sc = _score_tensor(adapter, lg, metric, target_token_id)
            task_loss = (sc - clean_score).pow(2)
            sparse_loss = masks.mean()
            loss = task_loss + float(sparsity_lambda) * sparse_loss
            loss.backward()
            opt.step()
            if st == 0 or st == n_steps - 1 or (st + 1) % max(1, n_steps // 6) == 0:
                history.append(
                    {
                        "active_count": int((masks.detach() >= threshold).sum().item()),
                        "loss": round(float(loss.item()), 5),
                        "score": round(float(sc.detach().item()), 4),
                        "step": st + 1,
                    }
                )

    with torch.no_grad():
        final_masks = torch.sigmoid(mask_logits).detach().cpu()
        hard_keep = (final_masks >= threshold).float()
        if int(hard_keep.sum().item()) == 0:
            hard_keep[int(final_masks.argmax().item())] = 1.0
        faith_lg = _run_masked(hard_keep)
        comp_lg = _run_masked(1.0 - hard_keep)
        faith_sc = float(_score_tensor(adapter, faith_lg, metric, target_token_id).item())
        comp_sc = float(_score_tensor(adapter, comp_lg, metric, target_token_id).item())

    if abs(gap) > 1e-6:
        faith = (faith_sc - corrupt_score) / gap
        comp_drop = (clean_score - comp_sc) / gap
    else:
        faith = faith_sc / max(abs(clean_score), 1e-6)
        comp_drop = (clean_score - comp_sc) / max(abs(clean_score), 1e-6)

    circuit_nodes = [k for k, keep in zip(branch_keys, hard_keep.tolist()) if keep > 0.5]
    mask_rows = [
        {
            "component": k.split(".")[2],
            "in_circuit": k in circuit_nodes,
            "layer": int(k.split(".")[1]),
            "mask_weight": round(float(w), 4),
            "node": k,
        }
        for k, w in zip(branch_keys, final_masks.tolist())
    ]
    mask_rows.sort(key=lambda r: r["mask_weight"], reverse=True)
    metrics = {
        "circuit_nodes": circuit_nodes,
        "completeness_drop": round(float(comp_drop), 4),
        "cpr": round(float(faith), 4),
        "faithfulness": round(float(faith), 4),
        "minimality_share": round(len(circuit_nodes) / max(len(branch_keys), 1), 4),
        "total_branch_nodes": len(branch_keys),
    }
    return mask_rows, history, metrics


def run_attribution_patching(
    adapter: Any,
    clean_prompt: str,
    corrupted_prompt: str,
    *,
    method: str = "atp",  # "atp" | "eap_ig" | "edge_mask"
    metric: str = "refusal",
    target_token_id: int | None = None,
    prompt_mode: str = "auto",
    ig_steps: int = 5,
    mask_steps: int = 25,
    sparsity_lambda: float = 0.08,
) -> dict[str, Any]:
    """Run fast Attribution Patching (AtP), Integrated Gradients (EAP-IG), or Differentiable Edge-Mask Circuit Optimization."""
    if method not in ("atp", "eap_ig", "edge_mask"):
        raise ValueError(f"unsupported attribution method: {method}")
    num_layers, num_heads = _resolve_model_dims(adapter)
    pad_id = getattr(adapter, "pad_token_id", 0)
    clean_ids = adapter.encode(clean_prompt, strict=True, prompt_mode=prompt_mode)
    corrupt_ids = adapter.encode(corrupted_prompt, strict=True, prompt_mode=prompt_mode)
    clean_pos = last_position(clean_ids, pad_token_id=pad_id)
    corrupt_pos = last_position(corrupt_ids, pad_token_id=pad_id)

    clean_acts, clean_logits = _capture_activations(adapter, clean_ids, clean_pos, num_layers, num_heads)
    corrupt_acts, corrupt_logits = _capture_activations(adapter, corrupt_ids, corrupt_pos, num_layers, num_heads)
    resolved_tid = target_token_id
    if metric == "target_token" and resolved_tid is None:
        resolved_tid = int(clean_logits.argmax().item())
    clean_score = float(_score_tensor(adapter, clean_logits, metric, resolved_tid).item())
    corrupt_score = float(_score_tensor(adapter, corrupt_logits, metric, resolved_tid).item())
    gap = clean_score - corrupt_score

    # 1. Compute gradients (1 pass for AtP, `ig_steps` passes for EAP-IG)
    if method == "eap_ig":
        steps = max(2, min(16, int(ig_steps)))
        grad_accum: dict[str, torch.Tensor] = {}
        for s_idx in range(steps):
            alpha = (s_idx + 0.5) / steps
            g = _capture_grads_at_alpha(
                adapter,
                clean_ids,
                clean_pos,
                num_layers=num_layers,
                num_heads=num_heads,
                metric=metric,
                target_token_id=resolved_tid,
                clean_acts=clean_acts,
                corrupt_acts=corrupt_acts,
                interp_alpha=alpha,
            )
            for k, v in g.items():
                grad_accum[k] = grad_accum.get(k, torch.zeros_like(v)) + v / steps
        avg_grads = grad_accum
    else:
        avg_grads = _capture_grads_at_alpha(
            adapter,
            clean_ids,
            clean_pos,
            num_layers=num_layers,
            num_heads=num_heads,
            metric=metric,
            target_token_id=resolved_tid,
            clean_acts=clean_acts,
            corrupt_acts=corrupt_acts,
            interp_alpha=None,
        )

    # First-order attribution: (corrupt - clean) · grad  (negative = corrupting drops clean score)
    norm_denom = gap if abs(gap) > 1e-6 else max(abs(clean_score), 1e-6)
    comp_matrix: list[list[float]] = []
    head_matrix: list[list[float]] = []
    node_scores: list[dict[str, Any]] = []
    head_scores: list[dict[str, Any]] = []

    for lidx in range(num_layers):
        row_c = []
        for comp in ("attn", "mlp", "out"):
            k = f"blocks.{lidx}.{comp}"
            diff = corrupt_acts[k] - clean_acts[k]
            raw = -float(torch.dot(diff, avg_grads[k]).item())
            eff = raw / norm_denom
            if not math.isfinite(eff):
                eff = 0.0
            row_c.append(round(eff, 4))
            node_scores.append({"component": comp, "effect": round(eff, 4), "layer": lidx, "node": k})
        comp_matrix.append(row_c)

        row_h = []
        for hidx in range(num_heads):
            hk = f"blocks.{lidx}.head.{hidx}"
            if hk in clean_acts and hk in corrupt_acts and hk in avg_grads:
                raw_h = -float(torch.dot(corrupt_acts[hk] - clean_acts[hk], avg_grads[hk]).item())
                eff_h = raw_h / norm_denom
            else:
                eff_h = 0.0
            if not math.isfinite(eff_h):
                eff_h = 0.0
            row_h.append(round(eff_h, 4))
            head_scores.append({"component": f"H{hidx}", "effect": round(eff_h, 4), "layer": lidx, "node": hk})
        head_matrix.append(row_h)

    # Construct directed circuit edges between top heads & top downstream components/logits
    ranked_heads = sorted(head_scores, key=lambda x: abs(x["effect"]), reverse=True)
    ranked_nodes = sorted([n for n in node_scores if n["component"] in ("attn", "mlp")], key=lambda x: abs(x["effect"]), reverse=True)
    edges: list[dict[str, Any]] = []
    for h in ranked_heads[:6]:
        edges.append({"direct": True, "effect": h["effect"], "source": h["node"], "target": "logits"})
        for dn in ranked_nodes[:4]:
            if dn["layer"] > h["layer"]:
                edges.append(
                    {
                        "direct": False,
                        "effect": round(float(h["effect"] * dn["effect"]), 4),
                        "source": h["node"],
                        "target": dn["node"],
                    }
                )
    edges.sort(key=lambda e: abs(e["effect"]), reverse=True)

    mask_rows: list[dict[str, Any]] = []
    mask_history: list[dict[str, Any]] = []
    circuit_metrics: dict[str, Any] = {
        "circuit_nodes": [n["node"] for n in ranked_nodes[: max(1, min(6, len(ranked_nodes)))]],
        "completeness_drop": 0.0,
        "cpr": 0.0,
        "faithfulness": 0.0,
        "minimality_share": round(min(6, len(ranked_nodes)) / max(len(ranked_nodes), 1), 4),
        "total_branch_nodes": len(ranked_nodes),
    }

    if method == "edge_mask":
        mask_rows, mask_history, circuit_metrics = _optimize_edge_masks(
            adapter,
            clean_ids,
            clean_pos,
            num_layers=num_layers,
            clean_acts=clean_acts,
            corrupt_acts=corrupt_acts,
            clean_score=clean_score,
            corrupt_score=corrupt_score,
            metric=metric,
            target_token_id=resolved_tid,
            steps=mask_steps,
            sparsity_lambda=sparsity_lambda,
        )

    latex_lines = [
        "\\begin{tabular}{llrr}",
        "\\hline",
        "Node & Component & AtP Score & Method \\\\",
        "\\hline",
        *[f"\\texttt{{{r['node']}}} & {r['component']} & {r['effect']:+.3f} & {method} \\\\" for r in ranked_nodes[:6]],
        "\\hline",
        "\\end{tabular}",
    ]

    return {
        "circuit_metrics": circuit_metrics,
        "clean_score": round(clean_score, 5),
        "component_labels": ["attn", "mlp", "out"],
        "component_matrix": comp_matrix,
        "corrupted_score": round(corrupt_score, 5),
        "edges": edges[:16],
        "head_labels": [f"H{h}" for h in range(num_heads)],
        "head_matrix": head_matrix,
        "latex_table": "\n".join(latex_lines),
        "layers": list(range(num_layers)),
        "mask_history": mask_history,
        "mask_rows": mask_rows,
        "method": method,
        "metric": metric,
        "score_gap": round(gap, 5),
        "target_token": adapter.decode(resolved_tid) if resolved_tid is not None else None,
        "top_heads": ranked_heads[:10],
        "top_nodes": ranked_nodes[:10],
    }
