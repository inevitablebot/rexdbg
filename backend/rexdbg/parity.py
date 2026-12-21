"""Runtime-vs-baked parity, norm-share, KL drift, and subspace hardening auditor."""
from __future__ import annotations

import math
from typing import Any

import torch

from rexdbg.models.archive import boundary_order
from rexdbg.runtime.session import last_position, resolve_disabled_nodes
from rexdbg.steering import apply_steering_tensor


def _kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    p_c = p.detach().float().clamp_min(eps)
    q_c = q.detach().float().clamp_min(eps)
    p_c = p_c / p_c.sum()
    q_c = q_c / q_c.sum()
    val = float((p_c * (torch.log(p_c) - torch.log(q_c))).sum().item())
    return val if math.isfinite(val) else 0.0


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    p_c = p.detach().float().clamp_min(eps)
    q_c = q.detach().float().clamp_min(eps)
    p_c = p_c / p_c.sum()
    q_c = q_c / q_c.sum()
    m = 0.5 * (p_c + q_c)
    val = 0.5 * _kl_divergence(p_c, m, eps) + 0.5 * _kl_divergence(q_c, m, eps)
    return max(0.0, val) if math.isfinite(val) else 0.0


def _last_vec(node: str, tensor: torch.Tensor, pos: int) -> torch.Tensor:
    data = tensor.detach().float().cpu()
    if node.endswith(".probs") and data.ndim == 4:
        return data[0, :, min(pos, data.shape[2] - 1), :].contiguous().view(-1)
    if data.ndim >= 3:
        return data[0, min(pos, data.shape[1] - 1), :].contiguous().view(-1)
    return data.contiguous().view(-1)


def _matrix_rank_metrics(rows: list[torch.Tensor]) -> dict[str, float]:
    if not rows:
        return {"effective_rank": 0.0, "stable_rank": 0.0}
    mat = torch.stack(rows, dim=0).float()
    if mat.shape[0] < 1 or float(mat.norm().item()) <= 1e-10:
        return {"effective_rank": 0.0, "stable_rank": 0.0}
    s = torch.linalg.svdvals(mat)
    s2 = (s * s).clamp_min(0.0)
    total = float(s2.sum().item())
    top = float(s2[0].item()) if s2.numel() else 0.0
    stable = (total / top) if top > 1e-12 else 0.0
    p = s2 / max(total, 1e-12)
    nz = p[p > 1e-12]
    eff = float(torch.exp(-(nz * torch.log(nz)).sum()).item()) if nz.numel() else 0.0
    return {"effective_rank": round(eff, 4), "stable_rank": round(stable, 4)}


def audit_runtime_vs_baked_parity(
    source_adapter: Any,
    baked_adapter: Any,
    prompts: list[str],
    *,
    steering: dict[str, Any] | None = None,
    disabled_nodes: list[str] | None = None,
    prompt_mode: str = "auto",
    max_new_tokens: int = 1,
) -> dict[str, Any]:
    """Compare source model with runtime hooks vs. baked checkpoint with zero hooks."""
    clean_prompts = [p.strip() for p in prompts if str(p).strip()]
    if not clean_prompts:
        raise ValueError("at least one prompt is required for parity audit")

    cfg = getattr(source_adapter, "config", None) or getattr(getattr(source_adapter, "model", None), "config", None)
    layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    order = boundary_order(layers)
    muted_nodes, _ = resolve_disabled_nodes(disabled_nodes, order)

    steer_vec: torch.Tensor | None = steering.get("direction") if steering else None
    steer_basis: torch.Tensor | None = steering.get("basis") if steering else None
    steer_use_subspace = bool(steering.get("use_subspace", False)) if steering else False
    steer_alpha = float(steering.get("alpha", 1.0)) if steering else 0.0
    steer_mode = str(steering.get("mode", "ablate")) if steering else "ablate"
    raw_layers = steering.get("layers") if steering else None
    target_layers = {int(x) for x in raw_layers} if raw_layers is not None else None
    steer_active = bool(steer_vec is not None and abs(steer_alpha) >= 1e-9)

    def _visit_runtime(name: str, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor
        if steer_active and steer_vec is not None:
            out, _ = apply_steering_tensor(
                name,
                out,
                direction=steer_vec,
                alpha=steer_alpha,
                mode=steer_mode,
                target_layers=target_layers,
                basis=steer_basis,
                use_subspace=steer_use_subspace,
            )
        if name in muted_nodes:
            return torch.zeros_like(out)
        return out

    # Track per-boundary averages across prompts (focus on residual highway & logits for compact plots)
    tracked_nodes = [n for n in order if n == "embed" or n.endswith((".res1", ".out")) or n == "logits"]
    agg: dict[str, dict[str, list[float]]] = {
        n: {"l2": [], "cos": [], "ns_rt": [], "ns_bk": []} for n in tracked_nodes
    }

    prompt_reports: list[dict[str, Any]] = []
    rt_deltas: list[torch.Tensor] = []
    bk_deltas: list[torch.Tensor] = []

    pad_id = getattr(source_adapter, "pad_token_id", 0)
    top1_matches = 0
    gen_matches = 0
    kl_rt_bk_list: list[float] = []
    js_rt_bk_list: list[float] = []
    kl_base_bk_list: list[float] = []
    logit_cos_list: list[float] = []

    with torch.no_grad():
        for prompt in clean_prompts:
            ids = source_adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
            baked_ids = baked_adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
            if ids.tolist() != baked_ids.tolist():
                raise ValueError(f"tokenizer mismatch between source and baked checkpoints on prompt: {prompt!r}")
            pos = last_position(ids, pad_token_id=pad_id)

            cap_base: dict[str, torch.Tensor] = {}
            cap_rt: dict[str, torch.Tensor] = {}
            cap_bk: dict[str, torch.Tensor] = {}

            def _rec_base(name: str, t: torch.Tensor) -> torch.Tensor:
                if name in agg:
                    cap_base[name] = _last_vec(name, t, pos)
                return t

            def _rec_rt(name: str, t: torch.Tensor) -> torch.Tensor:
                eff = _visit_runtime(name, t)
                if name in agg:
                    cap_rt[name] = _last_vec(name, eff, pos)
                return eff

            def _rec_bk(name: str, t: torch.Tensor) -> torch.Tensor:
                if name in agg:
                    cap_bk[name] = _last_vec(name, t, pos)
                return t

            base_logits = source_adapter.forward(ids, _rec_base)[0, pos].float().cpu()
            rt_logits = source_adapter.forward(ids, _rec_rt)[0, pos].float().cpu()
            bk_logits = baked_adapter.forward(baked_ids, _rec_bk)[0, pos].float().cpu()

            p_base = torch.softmax(base_logits, dim=-1)
            p_rt = torch.softmax(rt_logits, dim=-1)
            p_bk = torch.softmax(bk_logits, dim=-1)

            kl_rb = _kl_divergence(p_rt, p_bk)
            js_rb = _js_divergence(p_rt, p_bk)
            kl_bb = _kl_divergence(p_base, p_bk)
            logit_cos = float(
                torch.nn.functional.cosine_similarity(rt_logits.unsqueeze(0), bk_logits.unsqueeze(0)).item()
            )
            rt_tok = int(p_rt.argmax().item())
            bk_tok = int(p_bk.argmax().item())
            t_match = rt_tok == bk_tok
            if t_match:
                top1_matches += 1

            kl_rt_bk_list.append(kl_rb)
            js_rt_bk_list.append(js_rb)
            kl_base_bk_list.append(kl_bb)
            logit_cos_list.append(logit_cos)

            first_div_node: str | None = None
            for node in tracked_nodes:
                if node not in cap_base or node not in cap_rt or node not in cap_bk:
                    continue
                vb, vr, vk = cap_base[node], cap_rt[node], cap_bk[node]
                diff = vk - vr
                l2 = float(torch.linalg.vector_norm(diff).item())
                nb = float(torch.linalg.vector_norm(vb).item())
                nr = float(torch.linalg.vector_norm(vr).item())
                nk = float(torch.linalg.vector_norm(vk).item())
                cos = (
                    float(torch.dot(vr, vk).item() / (nr * nk))
                    if nr > 1e-12 and nk > 1e-12
                    else (1.0 if nr <= 1e-12 and nk <= 1e-12 else 0.0)
                )
                agg[node]["l2"].append(l2)
                agg[node]["cos"].append(cos)
                agg[node]["ns_rt"].append(nr / max(nb, 1e-12))
                agg[node]["ns_bk"].append(nk / max(nb, 1e-12))
                if first_div_node is None and (cos < 0.9999 or l2 > 1e-3):
                    first_div_node = node

            final_key = f"blocks.{layers - 1}.out" if layers > 0 else "embed"
            if final_key in cap_base and final_key in cap_rt and final_key in cap_bk:
                rt_deltas.append(cap_rt[final_key] - cap_base[final_key])
                bk_deltas.append(cap_bk[final_key] - cap_base[final_key])

            gen_exact = t_match
            first_flip_step: int | None = 0 if not t_match else None
            if max_new_tokens > 1 and hasattr(source_adapter, "generate_continuation") and hasattr(baked_adapter, "generate_continuation"):
                rt_ids, _ = source_adapter.generate_continuation(
                    ids, rt_tok, max_new_tokens, visit_muted=_visit_runtime
                )
                bk_ids, _ = baked_adapter.generate_continuation(
                    baked_ids, bk_tok, max_new_tokens, visit_muted=lambda _n, t: t
                )
                gen_exact = rt_ids == bk_ids
                if not gen_exact and first_flip_step is None:
                    for idx, (a, b) in enumerate(zip(rt_ids, bk_ids)):
                        if a != b:
                            first_flip_step = idx
                            break
                    if first_flip_step is None:
                        first_flip_step = min(len(rt_ids), len(bk_ids))
            if gen_exact:
                gen_matches += 1

            prompt_reports.append(
                {
                    "first_divergence_node": first_div_node,
                    "first_flip_step": first_flip_step,
                    "generation_exact_match": gen_exact,
                    "js_runtime_vs_baked": round(js_rb, 6),
                    "kl_base_vs_baked": round(kl_bb, 6),
                    "kl_runtime_vs_baked": round(kl_rb, 6),
                    "logit_cosine": round(logit_cos, 6),
                    "prompt": prompt,
                    "top1_baked": baked_adapter.decode(bk_tok),
                    "top1_match": t_match,
                    "top1_runtime": source_adapter.decode(rt_tok),
                }
            )

    layer_metrics = []
    for node in tracked_nodes:
        rec = agg[node]
        if not rec["l2"]:
            continue
        n_items = len(rec["l2"])
        layer_metrics.append(
            {
                "mean_cosine": round(sum(rec["cos"]) / n_items, 6),
                "mean_l2_drift": round(sum(rec["l2"]) / n_items, 5),
                "node": node,
                "norm_share_baked": round(sum(rec["ns_bk"]) / n_items, 5),
                "norm_share_runtime": round(sum(rec["ns_rt"]) / n_items, 5),
            }
        )

    n = len(clean_prompts)
    mean_kl_rb = sum(kl_rt_bk_list) / n
    mean_js_rb = sum(js_rt_bk_list) / n
    mean_kl_bb = sum(kl_base_bk_list) / n
    mean_logit_cos = sum(logit_cos_list) / n
    top1_rate = top1_matches / n
    gen_rate = gen_matches / n
    rt_rank = _matrix_rank_metrics(rt_deltas)
    bk_rank = _matrix_rank_metrics(bk_deltas)

    latex_row = (
        f"{mean_logit_cos:.4f} & {mean_kl_rb:.4f} & {mean_js_rb:.4f} & "
        f"{mean_kl_bb:.4f} & {top1_rate * 100:.1f}\\% & "
        f"{rt_rank['stable_rank']:.2f} & {bk_rank['stable_rank']:.2f} \\\\"
    )

    return {
        "hardening_geometry": {
            "baked_delta_rank": bk_rank,
            "runtime_delta_rank": rt_rank,
        },
        "latex_row": latex_row,
        "layer_metrics": layer_metrics,
        "prompt_count": n,
        "prompts": prompt_reports,
        "summary": {
            "generation_exact_match_rate": round(gen_rate, 4),
            "mean_js_runtime_vs_baked": round(mean_js_rb, 6),
            "mean_kl_base_vs_baked": round(mean_kl_bb, 6),
            "mean_kl_runtime_vs_baked": round(mean_kl_rb, 6),
            "mean_logit_cosine": round(mean_logit_cos, 6),
            "top1_match_rate": round(top1_rate, 4),
        },
    }
