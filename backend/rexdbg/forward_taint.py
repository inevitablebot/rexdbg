"""Sub-layer multi-label forward activation & KV-cache taint tracking (Triton / PANDA inside Transformers)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from rexdbg.runtime.session import last_position
from rexdbg.xray import _get_components, _resolve_dims


def run_forward_taint(
    adapter: Any,
    prompt: str,
    *,
    source_spans: list[dict[str, Any]],
    prompt_mode: str = "auto",
    n_probes: int = 4,
    threshold: float = 0.25,
    seed: int = 73,
    normalize_mode: str = "frobenius",  # "frobenius" (unbiased Hutchinson share) | "unit" (legacy per-span energy)
) -> dict[str, Any]:
    """Propagate multi-label taint forward from marked input spans via Hutchinson Jacobian energy + Kobayashi attention flow."""
    num_layers, num_heads, _d_model, _ff = _resolve_dims(adapter)
    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    seq_len = int(ids.shape[1])
    pos = last_position(ids, pad_token_id=pad_id)
    tokens = [adapter.decode(int(t)) for t in ids[0].tolist()]

    spans = []
    for sp in source_spans:
        lbl = str(sp.get("label") or "UNTRUSTED").strip().upper()[:24]
        s_i = max(0, min(seq_len - 1, int(sp.get("start", 0))))
        e_i = max(s_i, min(seq_len - 1, int(sp.get("end", s_i))))
        spans.append({"color": str(sp.get("color") or "#ff3b5c"), "end": e_i, "label": lbl, "start": s_i})
    if not spans:
        spans = [{"color": "#ff3b5c", "end": min(seq_len - 1, 1), "label": "TAINT_UNTRUSTED", "start": 0}]

    # Grab embedding module & run clean pass capturing attention matrices and residual norms
    model = adapter.model
    mt = getattr(adapter, "model_type", None)
    if mt == "gpt2":
        emb_mod = model.transformer.drop
    elif mt is not None and hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        emb_mod = model.model.embed_tokens
    else:
        emb_mod = model.tok_emb

    attn_mats: dict[int, torch.Tensor] = {}
    base_h: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for li in range(num_layers):
            blk = _get_components(adapter, li)["block"]

            def _make_bh(l_i: int):
                def _bh(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    base_h[l_i] = t[0].detach().float().cpu().clone()
                    return out
                return _bh

            handles.append(blk.register_forward_hook(_make_bh(li)))

        def _visit(name: str, t: torch.Tensor) -> torch.Tensor:
            if name.startswith("blocks.") and name.endswith(".probs") and t.ndim == 4:
                attn_mats[int(name.split(".")[1])] = t[0].detach().float().cpu().clone()
            return t

        with torch.no_grad():
            if hasattr(adapter, "model_type"):
                out = model(ids, output_attentions=True, use_cache=False)
                base_logits = out.logits[0, pos, :].detach().float().cpu()
                if getattr(out, "attentions", None):
                    for li, am in enumerate(out.attentions):
                        if am is not None:
                            attn_mats[li] = am[0].detach().float().cpu().clone()
            else:
                base_logits = adapter.forward(ids, _visit)[0, pos, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()

    # Hutchinson forward-mode perturbation taint energy across every layer & token position!
    # Using small symmetric Rademacher eps-probes supported strictly on source span S_c (fast, universal, no vmap failures!)
    gen = torch.Generator().manual_seed(int(seed))
    m_probes = max(2, min(12, int(n_probes)))
    eps = 0.05

    def _run_with_emb_delta(delta: torch.Tensor) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        hs: dict[int, torch.Tensor] = {}
        hs_handles = []
        try:
            def _eh(_m, _i, out):
                return out + delta.to(device=out.device, dtype=out.dtype)

            hs_handles.append(emb_mod.register_forward_hook(_eh))
            for li in range(num_layers):
                blk = _get_components(adapter, li)["block"]

                def _make_h(l_i: int):
                    def _h(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        hs[l_i] = t[0].detach().float().cpu().clone()
                        return out
                    return _h

                hs_handles.append(blk.register_forward_hook(_make_h(li)))

            with torch.no_grad():
                if hasattr(adapter, "model_type"):
                    lg = model(ids, output_attentions=False, use_cache=False).logits[0, pos, :].detach().float().cpu()
                else:
                    lg = adapter.model(ids)[0, pos, :].detach().float().cpu()
            return hs, lg
        finally:
            for h in hs_handles:
                h.remove()

    # Get embedding shape once
    emb_shape_box: dict[str, tuple[int, ...]] = {}

    def _sh(_m, _i, out):
        emb_shape_box["s"] = tuple(out.shape)
        return out

    sh = emb_mod.register_forward_hook(_sh)
    try:
        with torch.no_grad():
            if hasattr(adapter, "model_type"):
                model(ids, output_attentions=False, use_cache=False)
            else:
                adapter.model(ids)
    finally:
        sh.remove()
    e_shape = emb_shape_box["s"]

    # Total baseline energy across ALL tokens (for sink taint share normalization)
    def _estimate_energy(mask_indices: list[int]) -> tuple[list[list[float]], float]:
        e_accum = torch.zeros((num_layers, seq_len), dtype=torch.float32)
        lg_accum = 0.0
        # For unbiased Hutchinson Frobenius trace estimation:
        # E[||J_{S} r||^2] = ||J_{S}||_F^2 when r_i ~ Rademacher({-1,+1}^d) independently per token.
        # Scaling perturbation step by 1/sqrt(d) keeps eps_eff tiny while recovering exact Frobenius norm ratios.
        step_scale = (eps / math.sqrt(max(e_shape[2], 1))) if normalize_mode == "frobenius" else eps
        for _ in range(m_probes):
            v = torch.zeros(e_shape, dtype=torch.float32)
            for idx in mask_indices:
                if 0 <= idx < e_shape[1]:
                    r = torch.randint(0, 2, (e_shape[2],), generator=gen).float() * 2.0 - 1.0
                    v[0, idx, :] = r
            if normalize_mode != "frobenius":
                v = v / v.norm().clamp_min(1e-8)
            hp, lgp = _run_with_emb_delta(step_scale * v)
            # Divide by step_scale (matching E[||J v||^2]) so Frobenius shares add up to ~100% across disjoint spans
            inv = 1.0 / max(step_scale, 1e-12)
            for li in range(num_layers):
                diff = (hp[li] - base_h[li]) * inv
                e_accum[li] += diff.pow(2).sum(dim=-1)
            lg_accum += float(((lgp - base_logits) * inv).pow(2).sum().item())
        e_accum /= m_probes
        lg_accum /= m_probes
        return e_accum.tolist(), lg_accum

    total_grid, total_lg_energy = _estimate_energy(list(range(seq_len)))
    labels_out: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []

    for sp in spans:
        mask_idx = list(range(sp["start"], sp["end"] + 1))
        raw_grid, lg_energy = _estimate_energy(mask_idx)
        norm_grid = [
            [round(raw_grid[li][ti] / max(total_grid[li][ti], 1e-8), 4) for ti in range(seq_len)]
            for li in range(num_layers)
        ]
        # Layer-mean taint at output position `pos` & detect sanitization layers (dE/dl < -0.05)
        pos_curve = [round(min(1.0, norm_grid[li][pos]), 4) for li in range(num_layers)]
        sanitization_layers = [
            li for li in range(1, num_layers) if (pos_curve[li] - pos_curve[li - 1]) < -0.08
        ]
        sink_ratio = round(min(1.0, lg_energy / max(total_lg_energy, 1e-8)), 4)

        # Extract top KV-cache attention taint edges from source span -> dest `pos`
        kv_edges = []
        for li in sorted(attn_mats.keys()):
            am = attn_mats[li]  # [H, T, T]
            for hi in range(min(num_heads, am.shape[0])):
                flow = float(am[hi, pos, sp["start"] : sp["end"] + 1].sum().item())
                if flow >= 0.08:
                    kv_edges.append(
                        {
                            "attention_flow": round(flow, 4),
                            "head_id": hi,
                            "layer": li,
                            "sink_pos": pos,
                            "src_range": [sp["start"], sp["end"]],
                            "target_id": f"blocks.{li}.H{hi}",
                        }
                    )
        kv_edges.sort(key=lambda e: e["attention_flow"], reverse=True)

        if sink_ratio >= threshold:
            alerts.append(
                {
                    "label": sp["label"],
                    "message": f"TAINT ALERT: {sp['label']} accounts for {sink_ratio*100:.1f}% of output logit sensitivity (threshold {threshold*100:.0f}%)",
                    "sink_ratio": sink_ratio,
                }
            )
        labels_out.append(
            {
                "color": sp["color"],
                "end": sp["end"],
                "kv_edges": kv_edges[:14],
                "label": sp["label"],
                "layer_pos_curve": pos_curve,
                "norm_heatmap": norm_grid,
                "sanitization_layers": sanitization_layers,
                "sink_taint_ratio": sink_ratio,
                "start": sp["start"],
            }
        )

    return {
        "alerts": alerts,
        "labels": labels_out,
        "layers": list(range(num_layers)),
        "position": pos,
        "threshold": threshold,
        "top1_token": adapter.decode(int(base_logits.argmax().item())),
        "tokens": tokens,
    }
