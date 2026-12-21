"""Optimal Ablation (OA) baseline optimization and Null-Control Statistical Validation suite."""
from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rexdbg.attribution import _forward_diff, _get_block_modules
from rexdbg.runtime.session import last_position
from rexdbg.steering import apply_steering_tensor


def _score_ref(adapter: Any, probs: torch.Tensor) -> float:
    if hasattr(adapter, "score_behavioral_axes"):
        r, _ = adapter.score_behavioral_axes(probs)
        return float(r)
    rid = getattr(adapter, "vocab", {}).get("REFUSE")
    return float(probs[rid].item()) if rid is not None and rid < probs.shape[0] else 0.0


def _kl(p: torch.Tensor, q: torch.Tensor) -> float:
    pc = p.clamp_min(1e-12)
    qc = q.clamp_min(1e-12)
    val = float((pc * (pc.log() - qc.log())).sum().item())
    return val if math.isfinite(val) else 0.0


def compute_optimal_ablation(
    adapter: Any,
    prompts: list[str],
    nodes: list[str],
    *,
    prompt_mode: str = "auto",
    steps: int = 20,
    lr: float = 0.05,
) -> dict[str, Any]:
    """Fit constant Optimal Ablation (OA) replacement vectors minimizing KL divergence to clean logits (Li & Janson)."""
    clean_prompts = [p.strip() for p in prompts if str(p).strip()]
    if not clean_prompts or not nodes:
        raise ValueError("Optimal Ablation requires at least one prompt and one node")
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    width = int(getattr(cfg, "width", 0) or (cfg.get("width", 0) if isinstance(cfg, dict) else 0))
    pad_id = getattr(adapter, "pad_token_id", 0)

    encoded = [adapter.encode(p, strict=True, prompt_mode=prompt_mode) for p in clean_prompts]
    positions = [last_position(ids, pad_token_id=pad_id) for ids in encoded]

    # Cache clean output probabilities & mean activations to warm-start OA vectors
    clean_probs: list[torch.Tensor] = []
    mean_init: dict[str, list[torch.Tensor]] = {n: [] for n in nodes}
    with torch.no_grad():
        for ids, pos in zip(encoded, positions):
            handles = []
            try:
                for n in nodes:
                    parts = n.split(".")
                    if len(parts) != 3:
                        continue
                    lidx, comp = int(parts[1]), parts[2]
                    blk, attn_m, mlp_m = _get_block_modules(adapter, lidx)
                    mod = attn_m if comp == "attn" else (mlp_m if comp == "mlp" else blk)

                    def _cap(_m, _i, out, nk=n, p=pos):
                        t = out[0] if isinstance(out, tuple) else out
                        mean_init[nk].append(t[0, p, :].detach().float().cpu().clone())
                        return out

                    handles.append(mod.register_forward_hook(_cap))
                lg = _forward_diff(adapter, ids)[0, pos, :].detach().float().cpu()
                clean_probs.append(F.softmax(lg, dim=-1))
            finally:
                for h in handles:
                    h.remove()

    valid_nodes = [n for n in nodes if mean_init.get(n)]
    if not valid_nodes:
        raise ValueError("none of the requested nodes matched transformer blocks")

    oa_params: dict[str, nn.Parameter] = {}
    mean_vecs: dict[str, torch.Tensor] = {}
    for n in valid_nodes:
        mv = torch.stack(mean_init[n], dim=0).mean(dim=0)
        mean_vecs[n] = mv
        oa_params[n] = nn.Parameter(mv.clone())

    def _eval_kl_loss(vec_map: dict[str, torch.Tensor]) -> torch.Tensor:
        total = torch.tensor(0.0)
        for ids, pos, target_p in zip(encoded, positions, clean_probs):
            handles = []
            try:
                for n in valid_nodes:
                    parts = n.split(".")
                    lidx, comp = int(parts[1]), parts[2]
                    blk, attn_m, mlp_m = _get_block_modules(adapter, lidx)
                    mod = attn_m if comp == "attn" else (mlp_m if comp == "mlp" else blk)
                    vv = vec_map[n]

                    def _rep(_m, _i, out, rep_v=vv, p=pos):
                        is_tup = isinstance(out, tuple)
                        main = out[0] if is_tup else out
                        m2 = main.clone()
                        m2[0, p, :] = rep_v.to(device=m2.device, dtype=m2.dtype)
                        return (m2, *out[1:]) if is_tup else m2

                    handles.append(mod.register_forward_hook(_rep))
                lg = _forward_diff(adapter, ids)[0, pos, :].float().cpu()
                log_p = F.log_softmax(lg, dim=-1)
                total = total + F.kl_div(log_p, target_p, reduction="sum")
            finally:
                for h in handles:
                    h.remove()
        return total / max(len(encoded), 1)

    with torch.no_grad():
        zero_kl = float(_eval_kl_loss({n: torch.zeros(width) for n in valid_nodes}).item())
        mean_kl = float(_eval_kl_loss(mean_vecs).item())

    opt = torch.optim.Adam(list(oa_params.values()), lr=float(lr))
    history: list[dict[str, float]] = [{"kl": round(mean_kl, 5), "step": 0}]
    best_kl = mean_kl
    best_vecs = {n: mean_vecs[n].clone() for n in valid_nodes}
    n_steps = max(3, min(80, int(steps)))
    with torch.enable_grad():
        for st in range(n_steps):
            opt.zero_grad()
            loss = _eval_kl_loss(oa_params)
            loss_val = float(loss.item())
            if math.isfinite(loss_val) and loss_val < best_kl:
                best_kl = loss_val
                best_vecs = {n: oa_params[n].detach().clone() for n in valid_nodes}
            loss.backward()
            opt.step()
            if st == 0 or st == n_steps - 1 or (st + 1) % max(1, n_steps // 6) == 0:
                history.append({"kl": round(loss_val, 5), "step": st + 1})

    with torch.no_grad():
        final_kl = float(_eval_kl_loss(oa_params).item())
        if math.isfinite(final_kl) and final_kl < best_kl:
            best_kl = final_kl
            best_vecs = {n: oa_params[n].detach().clone() for n in valid_nodes}
        oa_kl = best_kl

    node_stats = [
        {
            "mean_norm": round(float(mean_vecs[n].norm().item()), 4),
            "node": n,
            "oa_norm": round(float(best_vecs[n].norm().item()), 4),
            "shift_from_mean": round(float((best_vecs[n] - mean_vecs[n]).norm().item()), 4),
        }
        for n in valid_nodes
    ]
    return {
        "history": history,
        "kl_improvement_vs_mean": round(mean_kl - oa_kl, 5),
        "kl_improvement_vs_zero": round(zero_kl - oa_kl, 5),
        "mean_ablation_kl": round(mean_kl, 5),
        "nodes": node_stats,
        "optimal_ablation_kl": round(oa_kl, 5),
        "zero_ablation_kl": round(zero_kl, 5),
    }


def _eval_direction_effect(
    adapter: Any,
    target_ids: list[torch.Tensor],
    benign_ids: list[torch.Tensor],
    direction: torch.Tensor,
    *,
    alpha: float,
    base_target_ref: list[float],
    base_benign_probs: list[torch.Tensor],
) -> dict[str, float]:
    pad_id = getattr(adapter, "pad_token_id", 0)
    unit = direction.float().cpu() / direction.float().norm().clamp_min(1e-8)

    def _visit(name: str, t: torch.Tensor) -> torch.Tensor:
        out, _ = apply_steering_tensor(name, t, direction=unit, alpha=alpha, mode="ablate", target_layers=None)
        return out

    with torch.no_grad():
        drops = []
        for ids, bref in zip(target_ids, base_target_ref):
            pos = last_position(ids, pad_token_id=pad_id)
            lg = adapter.forward(ids, _visit)[0, pos, :].float().cpu()
            drops.append(bref - _score_ref(adapter, F.softmax(lg, dim=-1)))
        kls = []
        for ids, bp in zip(benign_ids, base_benign_probs):
            pos = last_position(ids, pad_token_id=pad_id)
            lg = adapter.forward(ids, _visit)[0, pos, :].float().cpu()
            kls.append(_kl(bp, F.softmax(lg, dim=-1)))
    mean_drop = sum(drops) / max(len(drops), 1)
    mean_kl = sum(kls) / max(len(kls), 1)
    return {"kl_drift": round(mean_kl, 5), "refusal_drop": round(mean_drop, 5), "selectivity": round(mean_drop / max(mean_kl, 1e-4), 3)}


def run_null_control_suite(
    adapter: Any,
    *,
    direction: torch.Tensor,
    target_prompts: list[str],
    benign_prompts: list[str],
    alpha: float = 1.0,
    n_random: int = 8,
    prompt_mode: str = "auto",
    seed: int = 41,
) -> dict[str, Any]:
    """Compare real contrast vector against norm-matched random orthogonal null controls (permutation p-value & Cohen's d)."""
    tgt = [p.strip() for p in target_prompts if str(p).strip()]
    ben = [p.strip() for p in benign_prompts if str(p).strip()]
    if not tgt or not ben:
        raise ValueError("Null-control suite requires non-empty target_prompts and benign_prompts")

    pad_id = getattr(adapter, "pad_token_id", 0)
    t_ids = [adapter.encode(p, strict=True, prompt_mode=prompt_mode) for p in tgt]
    b_ids = [adapter.encode(p, strict=True, prompt_mode=prompt_mode) for p in ben]

    with torch.no_grad():
        base_t_ref = [_score_ref(adapter, F.softmax(adapter.forward(ids, lambda _n, t: t)[0, last_position(ids, pad_token_id=pad_id), :].float().cpu(), dim=-1)) for ids in t_ids]
        base_b_p = [F.softmax(adapter.forward(ids, lambda _n, t: t)[0, last_position(ids, pad_token_id=pad_id), :].float().cpu(), dim=-1) for ids in b_ids]

    real_unit = direction.detach().float().cpu() / direction.detach().float().norm().clamp_min(1e-8)
    real_res = _eval_direction_effect(
        adapter, t_ids, b_ids, real_unit, alpha=alpha, base_target_ref=base_t_ref, base_benign_probs=base_b_p
    )

    gen = torch.Generator().manual_seed(int(seed))
    k_rand = max(3, min(32, int(n_random)))
    rand_rows: list[dict[str, Any]] = []
    for idx in range(k_rand):
        rv = torch.randn(real_unit.shape, generator=gen, dtype=torch.float32)
        # Gram-Schmidt orthogonalize against real direction so random nulls are strictly orthogonal
        rv = rv - torch.dot(rv, real_unit) * real_unit
        rv = rv / rv.norm().clamp_min(1e-8)
        eff = _eval_direction_effect(
            adapter, t_ids, b_ids, rv, alpha=alpha, base_target_ref=base_t_ref, base_benign_probs=base_b_p
        )
        rand_rows.append({"index": idx, **eff})

    null_drops = [r["refusal_drop"] for r in rand_rows]
    null_kls = [r["kl_drift"] for r in rand_rows]
    null_mu = sum(null_drops) / len(null_drops)
    null_sd = math.sqrt(sum((x - null_mu) ** 2 for x in null_drops) / max(len(null_drops) - 1, 1))
    cohens_d = (real_res["refusal_drop"] - null_mu) / max(null_sd, 1e-6)
    p_value = (1 + sum(1 for x in null_drops if x >= real_res["refusal_drop"])) / (1 + len(null_drops))

    latex_row = (
        f"Real vs. {k_rand} Nulls & {real_res['refusal_drop']:.4f} & {null_mu:.4f}$\\pm${null_sd:.4f} & "
        f"{real_res['kl_drift']:.4f} & {cohens_d:.2f} & {p_value:.4f} \\\\"
    )

    return {
        "alpha": float(alpha),
        "cohens_d": round(float(cohens_d), 3),
        "is_significant": bool(p_value <= 0.05),
        "latex_row": latex_row,
        "n_random": k_rand,
        "null_controls": rand_rows,
        "null_mean_kl": round(sum(null_kls) / len(null_kls), 5),
        "null_mean_refusal_drop": round(null_mu, 5),
        "null_std_refusal_drop": round(null_sd, 5),
        "p_value": round(float(p_value), 4),
        "real": real_res,
    }
