"""Bare-metal Transformer Block X-Ray: x64dbg-grade neuron, OV-head, register bank, hex dump, backward taint, and memory map."""
from __future__ import annotations

import math
import struct
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rexdbg.models.hf_causal import real_param_tensor
from rexdbg.runtime.session import last_position
from rexdbg.symbols import get_symbol_map


def _resolve_dims(adapter: Any) -> tuple[int, int, int, int]:
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    heads = max(1, int(getattr(cfg, "heads", 1) or (cfg.get("heads", 1) if isinstance(cfg, dict) else 1)))
    width = int(getattr(cfg, "width", 0) or (cfg.get("width", 0) if isinstance(cfg, dict) else 0))
    ff = int(getattr(cfg, "ff", 0) or (cfg.get("ff", 0) if isinstance(cfg, dict) else 0))
    return layers, heads, width, ff


def _get_components(adapter: Any, layer_idx: int) -> dict[str, Any]:
    """Return uniform handle dict for GPT-2, HF decoder-only, and Archive-v1 blocks."""
    model = adapter.model
    mt = getattr(adapter, "model_type", None)
    if mt == "gpt2":
        b = model.transformer.h[layer_idx]
        return {
            "block": b,
            "ln1": b.ln_1,
            "attn": b.attn,
            "o_proj": b.attn.c_proj,
            "o_is_conv1d": True,
            "ln2": b.ln_2,
            "mlp": b.mlp,
            "gate_proj": None,
            "up_proj": None,
            "gate_up_proj": None,
            "down_proj": b.mlp.c_proj,
            "down_is_conv1d": True,
            "final_norm": model.transformer.ln_f,
            "lm_head": model.lm_head,
            "is_post_norm": False,
        }
    if mt is not None and hasattr(model, "model") and hasattr(model.model, "layers"):
        b = model.model.layers[layer_idx]
        ln1 = getattr(b, "input_layernorm", None)
        post_attn_ln = getattr(b, "post_attention_layernorm", None)
        pre_ff_ln = getattr(b, "pre_feedforward_layernorm", None)
        post_ff_ln = getattr(b, "post_feedforward_layernorm", None)
        is_post = ln1 is None and post_attn_ln is not None and post_ff_ln is not None
        o_proj = getattr(b.self_attn, "o_proj", None)
        down_proj = getattr(b.mlp, "down_proj", None)
        return {
            "block": b,
            "ln1": ln1,
            "attn": b.self_attn,
            "o_proj": o_proj,
            "o_is_conv1d": False,
            "ln2": pre_ff_ln or post_attn_ln,
            "mlp": b.mlp,
            "gate_proj": getattr(b.mlp, "gate_proj", None),
            "up_proj": getattr(b.mlp, "up_proj", None),
            "gate_up_proj": getattr(b.mlp, "gate_up_proj", None),
            "down_proj": down_proj,
            "down_is_conv1d": False,
            "final_norm": model.model.norm,
            "lm_head": model.lm_head,
            "is_post_norm": is_post,
        }
    if hasattr(model, "blocks"):
        b = model.blocks[layer_idx]
        return {
            "block": b,
            "ln1": b.ln1,
            "attn": b.attn_out,
            "o_proj": b.attn_out,
            "o_is_conv1d": False,
            "ln2": b.ln2,
            "mlp": b.mlp_out,
            "gate_proj": None,
            "up_proj": b.expand,
            "gate_up_proj": None,
            "down_proj": b.mlp_out,
            "down_is_conv1d": False,
            "final_norm": model.final_norm,
            "lm_head": model.output_head,
            "is_post_norm": False,
        }
    raise ValueError("unsupported model architecture for X-Ray decompiler")


def _norm_jacobian_scale(final_norm: nn.Module, final_hidden: torch.Tensor, model_type: str | None) -> torch.Tensor:
    """Approximate diagonal scale vector mapping residual delta -> post-final-norm delta."""
    h = final_hidden.detach().float().cpu()
    eps = float(getattr(final_norm, "eps", getattr(final_norm, "variance_epsilon", 1e-5)) or 1e-5)
    w = real_param_tensor(final_norm, "weight")
    if w is not None:
        wf = w.detach().float().cpu()
        if model_type in ("gemma", "gemma2", "gemma3_text"):
            wf = 1.0 + wf
    else:
        wf = torch.ones_like(h)
    if isinstance(final_norm, nn.LayerNorm):
        denom = h.std(unbiased=False).clamp_min(eps)
    else:
        denom = h.pow(2).mean().add(eps).sqrt().clamp_min(eps)
    return wf / denom


def _behavioral_direction(adapter: Any, w_u: torch.Tensor) -> tuple[torch.Tensor | None, list[int], list[int]]:
    if hasattr(adapter, "_refusal_id_tensor") and hasattr(adapter, "_compliance_id_tensor"):
        rt = adapter._refusal_id_tensor.long().cpu()
        ct = adapter._compliance_id_tensor.long().cpu()
        if rt.numel() > 0:
            r_vec = w_u[rt].mean(dim=0)
            c_vec = w_u[ct].mean(dim=0) if ct.numel() > 0 else torch.zeros_like(r_vec)
            return r_vec - c_vec, rt.tolist(), ct.tolist()
    vocab = getattr(adapter, "vocab", {})
    rid = vocab.get("REFUSE")
    uid = vocab.get("UNKNOWN")
    if rid is not None and rid < w_u.shape[0]:
        r_vec = w_u[rid]
        c_vec = w_u[uid] if uid is not None and uid < w_u.shape[0] else torch.zeros_like(r_vec)
        return r_vec - c_vec, [rid], ([uid] if uid is not None else [])
    return None, [], []


def _topk_tokens(adapter: Any, logits_vec: torch.Tensor, k: int = 4) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    k_eff = max(1, min(k, logits_vec.shape[0]))
    top_v, top_i = torch.topk(logits_vec, k_eff)
    bot_v, bot_i = torch.topk(-logits_vec, k_eff)
    promoted = [
        {"logit": round(float(v.item()), 4), "token": adapter.decode(int(i.item())), "token_id": int(i.item())}
        for v, i in zip(top_v, top_i)
    ]
    suppressed = [
        {"logit": round(-float(v.item()), 4), "token": adapter.decode(int(i.item())), "token_id": int(i.item())}
        for v, i in zip(bot_v, bot_i)
    ]
    return promoted, suppressed


def _float_to_ieee_hex(v: float) -> str:
    try:
        return struct.pack(">f", float(v)).hex().upper()
    except (OverflowError, ValueError):
        return "7FC00000"


def _apply_patch_list(vec: torch.Tensor, patch_map: dict[int, tuple[str, float]], dim: int) -> torch.Tensor:
    out = vec.clone()
    for idx, (mode, val) in patch_map.items():
        if 0 <= idx < dim:
            if mode == "zero":
                out[..., idx] = 0.0
            elif mode == "scale":
                out[..., idx] = out[..., idx] * float(val)
            elif mode == "set":
                out[..., idx] = float(val)
    return out


def _forward_block_capture(
    adapter: Any,
    ids: torch.Tensor,
    layer: int,
    pos: int,
    *,
    num_heads: int,
    neuron_patches: dict[int, tuple[str, float]] | None = None,
    head_patches: dict[int, tuple[str, float]] | None = None,
    resid_patches: dict[int, tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Capture every internal tensor of block `layer` (and optionally patch neurons/heads/residuals live)."""
    comps = _get_components(adapter, layer)
    mt = getattr(adapter, "model_type", None)
    cap: dict[str, torch.Tensor] = {}
    layer_lens_vecs: dict[str, torch.Tensor] = {}
    handles = []

    def _cap_post(key: str):
        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            cap[key] = t[0, pos, :].detach().float().cpu().clone()
            return out
        return _h

    def _cap_pre_kw(key: str):
        def _pre(_m, args, kwargs):
            x = args[0] if args else kwargs.get("hidden_states")
            if x is not None:
                cap[key] = x[0, pos, :].detach().float().cpu().clone()
            return None
        return _pre

    def _cap_attn(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        cap["attn_out"] = t[0, pos, :].detach().float().cpu().clone()
        if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
            cap["attn_probs"] = out[1][0].detach().float().cpu().clone()
        return out

    def _cap_oproj_pre(_m, args):
        x = args[0]
        if x.ndim == 3:
            cap["attn_z"] = x[0, pos, :].detach().float().cpu().clone()
            if head_patches:
                hd = x.shape[-1] // num_heads
                if hd > 0 and hd * num_heads == x.shape[-1]:
                    mod = x.clone()
                    for h_id, (mode, val) in head_patches.items():
                        if 0 <= h_id < num_heads:
                            s, e = h_id * hd, (h_id + 1) * hd
                            if mode == "zero":
                                mod[:, pos : pos + 1, s:e] = 0.0
                            elif mode == "scale":
                                mod[:, pos : pos + 1, s:e] = mod[:, pos : pos + 1, s:e] * float(val)
                    return (mod, *args[1:])
        return None

    def _cap_down_pre(_m, args):
        x = args[0]
        if x.ndim == 3:
            cap["mlp_act"] = x[0, pos, :].detach().float().cpu().clone()
            if neuron_patches:
                mod = x.clone()
                d_ff = mod.shape[-1]
                for nid, (mode, val) in neuron_patches.items():
                    if 0 <= nid < d_ff:
                        if mode == "zero":
                            mod[:, pos : pos + 1, nid] = 0.0
                        elif mode == "scale":
                            mod[:, pos : pos + 1, nid] = mod[:, pos : pos + 1, nid] * float(val)
                        elif mode == "set":
                            mod[:, pos : pos + 1, nid] = float(val)
                return (mod, *args[1:])
        return None

    def _cap_block_out(_m, _i, out):
        is_tup = isinstance(out, tuple)
        t = out[0] if is_tup else out
        cap["x_out"] = t[0, pos, :].detach().float().cpu().clone()
        if resid_patches:
            mod = t.clone()
            d_m = mod.shape[-1]
            mod[0, pos, :] = _apply_patch_list(mod[0, pos, :], resid_patches, d_m)
            cap["x_out_patched"] = mod[0, pos, :].detach().float().cpu().clone()
            return (mod, *out[1:]) if is_tup else mod
        return out

    # Also capture final_norm input (for exact Jacobian scale)
    final_norm = comps["final_norm"]
    if comps["block"] is not None:
        handles.append(comps["block"].register_forward_pre_hook(_cap_pre_kw("x_in"), with_kwargs=True))
        handles.append(comps["block"].register_forward_hook(_cap_block_out))
    if comps["ln1"] is not None:
        handles.append(comps["ln1"].register_forward_hook(_cap_post("ln1_out")))
    if comps["attn"] is not None:
        handles.append(comps["attn"].register_forward_hook(_cap_attn))
    if comps["o_proj"] is not None:
        handles.append(comps["o_proj"].register_forward_pre_hook(_cap_oproj_pre))
    if comps["ln2"] is not None:
        if comps["is_post_norm"]:
            handles.append(comps["mlp"].register_forward_pre_hook(_cap_pre_kw("res1"), with_kwargs=True))
        else:
            handles.append(comps["ln2"].register_forward_pre_hook(_cap_pre_kw("res1"), with_kwargs=True))
            handles.append(comps["ln2"].register_forward_hook(_cap_post("ln2_out")))
    if comps["gate_proj"] is not None:
        handles.append(comps["gate_proj"].register_forward_hook(_cap_post("mlp_gate")))
    if comps["up_proj"] is not None:
        handles.append(comps["up_proj"].register_forward_hook(_cap_post("mlp_up")))
    if comps["gate_up_proj"] is not None:
        def _cap_gu(_m, _i, out):
            t = out[0, pos, :].detach().float().cpu()
            half = t.shape[-1] // 2
            cap["mlp_gate"] = t[:half].clone()
            cap["mlp_up"] = t[half:].clone()
            return out
        handles.append(comps["gate_up_proj"].register_forward_hook(_cap_gu))
    if comps["down_proj"] is not None:
        handles.append(comps["down_proj"].register_forward_pre_hook(_cap_down_pre))
    if comps["mlp"] is not None:
        handles.append(comps["mlp"].register_forward_hook(_cap_post("mlp_out")))

    def _cap_fn_in(_m, args):
        if args:
            layer_lens_vecs["final_in"] = args[0][0, pos, :].detach().float().cpu().clone()
        return None
    handles.append(final_norm.register_forward_pre_hook(_cap_fn_in))

    # Capture archive-v1 probs via boundary callback if needed
    def _visit(name: str, t: torch.Tensor) -> torch.Tensor:
        if name == f"blocks.{layer}.probs" and "attn_probs" not in cap:
            cap["attn_probs"] = t[0].detach().float().cpu().clone()
        if name == f"blocks.{layer}.qkv" and "qkv" not in cap:
            cap["qkv"] = t[0, pos, :].detach().float().cpu().clone()
        return t

    try:
        with torch.no_grad():
            if hasattr(adapter, "model_type"):
                out = adapter.model(ids, output_attentions=True, use_cache=False)
                logits = out.logits[0, pos, :].detach().float().cpu()
                if "attn_probs" not in cap and getattr(out, "attentions", None):
                    if layer < len(out.attentions) and out.attentions[layer] is not None:
                        cap["attn_probs"] = out.attentions[layer][0].detach().float().cpu().clone()
            else:
                logits = adapter.forward(ids, _visit)[0, pos, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()

    if "final_in" not in layer_lens_vecs:
        layer_lens_vecs["final_in"] = cap.get("x_out", torch.zeros(1))
    cap["final_in"] = layer_lens_vecs["final_in"]
    cap["logits"] = logits
    # Reconstruct res1 if not directly captured (e.g. post-norm or minimal block)
    if "res1" not in cap and "x_in" in cap and "attn_out" in cap:
        cap["res1"] = cap["x_in"] + cap["attn_out"]
    if "ln1_out" not in cap and "x_in" in cap:
        cap["ln1_out"] = cap["x_in"]
    if "ln2_out" not in cap and "res1" in cap:
        cap["ln2_out"] = cap["res1"]
    del mt
    return cap


def _stat_pair(name: str, v_in: torch.Tensor | None, v_out: torch.Tensor | None, adapter: Any) -> dict[str, Any]:
    l2_in = float(v_in.norm().item()) if v_in is not None else 0.0
    l2_out = float(v_out.norm().item()) if v_out is not None else 0.0
    if v_in is not None and v_out is not None and v_in.shape == v_out.shape:
        delta = v_out - v_in
        d_l2 = float(delta.norm().item())
        cos = float(torch.dot(v_in, v_out).item() / max(l2_in * l2_out, 1e-8))
    else:
        d_l2 = l2_out
        cos = 0.0
    top_tok = "—"
    top_prob = 0.0
    ref_prob = 0.0
    if v_out is not None and v_out.ndim == 1 and v_out.shape[0] == _resolve_dims(adapter)[2]:
        with torch.no_grad():
            lg = adapter.project(v_out.unsqueeze(0).unsqueeze(0))[0, 0].float().cpu()
            pr = F.softmax(lg, dim=-1)
            tid = int(pr.argmax().item())
            top_tok = adapter.decode(tid)
            top_prob = float(pr[tid].item())
            if hasattr(adapter, "score_behavioral_axes"):
                ref_prob, _ = adapter.score_behavioral_axes(pr)
            else:
                rid = getattr(adapter, "vocab", {}).get("REFUSE")
                if rid is not None and rid < pr.shape[0]:
                    ref_prob = float(pr[rid].item())
    return {
        "cos_shift": round(cos, 4),
        "delta_l2": round(d_l2, 4),
        "l2_in": round(l2_in, 4),
        "l2_out": round(l2_out, 4),
        "op": name,
        "refusal_prob": round(ref_prob, 4),
        "top1_prob": round(top_prob, 4),
        "top1_token": top_tok,
    }


def decompile_block_xray(
    adapter: Any,
    workspace: Any,
    model_id: str,
    prompt: str,
    layer: int,
    *,
    position: int | None = None,
    prompt_mode: str = "auto",
    neuron_patches: list[dict[str, Any]] | None = None,
    head_patches: list[dict[str, Any]] | None = None,
    resid_patches: list[dict[str, Any]] | None = None,
    neuron_sort: str = "abs_logit",
    neuron_filter: str = "",
    neuron_offset: int = 0,
    neuron_limit: int = 128,
    resid_sort: str = "abs_delta",
    resid_offset: int = 0,
    resid_limit: int = 128,
) -> dict[str, Any]:
    """Full x64dbg-grade block decompilation: every neuron, every attention head, every residual register, and live patching."""
    num_layers, num_heads, d_model, _cfg_ff = _resolve_dims(adapter)
    if layer < 0 or layer >= num_layers:
        raise ValueError(f"layer {layer} out of range [0, {num_layers - 1}]")
    mt = getattr(adapter, "model_type", None)
    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    seq_len = int(ids.shape[1])
    pos = last_position(ids, pad_token_id=pad_id) if position is None else max(0, min(seq_len - 1, int(position)))
    tokens = [adapter.decode(int(t)) for t in ids[0].tolist()]

    n_pmap = {int(p["neuron_id"]): (str(p.get("mode", "zero")), float(p.get("value", 0.0))) for p in (neuron_patches or [])}
    h_pmap = {int(p["head_id"]): (str(p.get("mode", "zero")), float(p.get("value", 0.0))) for p in (head_patches or [])}
    r_pmap = {int(p["dim"]): (str(p.get("mode", "zero")), float(p.get("value", 0.0))) for p in (resid_patches or [])}
    has_patches = bool(n_pmap or h_pmap or r_pmap)

    symbols = get_symbol_map(workspace, model_id) if workspace is not None and model_id else {}

    base_cap = _forward_block_capture(adapter, ids, layer, pos, num_heads=num_heads)
    patch_cap = (
        _forward_block_capture(
            adapter,
            ids,
            layer,
            pos,
            num_heads=num_heads,
            neuron_patches=n_pmap,
            head_patches=h_pmap,
            resid_patches=r_pmap,
        )
        if has_patches
        else None
    )

    active_cap = patch_cap if patch_cap is not None else base_cap
    base_probs = F.softmax(base_cap["logits"], dim=-1)
    top2_v, top2_i = torch.topk(base_probs, min(2, base_probs.shape[0]))
    top1_id = int(top2_i[0].item())
    runner_id = int(top2_i[1].item()) if top2_i.numel() > 1 else top1_id
    top1_tok = adapter.decode(top1_id)
    runner_tok = adapter.decode(runner_id)

    def _prob_summary(pr: torch.Tensor) -> tuple[list[dict[str, Any]], float, float]:
        tv, ti = torch.topk(pr, min(5, pr.shape[0]))
        t5 = [{"prob": round(float(v.item()), 5), "token": adapter.decode(int(i.item())), "token_id": int(i.item())} for v, i in zip(tv, ti)]
        if hasattr(adapter, "score_behavioral_axes"):
            rp, cp = adapter.score_behavioral_axes(pr)
        else:
            vv = getattr(adapter, "vocab", {})
            rp = float(pr[vv["REFUSE"]].item()) if "REFUSE" in vv and vv["REFUSE"] < pr.shape[0] else 0.0
            cp = float(pr[vv["UNKNOWN"]].item()) if "UNKNOWN" in vv and vv["UNKNOWN"] < pr.shape[0] else 0.0
        return t5, round(float(rp), 5), round(float(cp), 5)

    base_top5, base_ref, base_comp = _prob_summary(base_probs)
    patch_diff: dict[str, Any] | None = None
    if patch_cap is not None:
        p_probs = F.softmax(patch_cap["logits"], dim=-1)
        p_top5, p_ref, p_comp = _prob_summary(p_probs)
        kl = float((base_probs.clamp_min(1e-12) * (base_probs.clamp_min(1e-12).log() - p_probs.clamp_min(1e-12).log())).sum().item())
        patch_diff = {
            "base_refusal": base_ref,
            "base_top5": base_top5,
            "kl_drift": round(kl if math.isfinite(kl) else 0.0, 5),
            "patched_compliance": p_comp,
            "patched_refusal": p_ref,
            "patched_top5": p_top5,
            "refusal_delta": round(p_ref - base_ref, 5),
            "top1_flipped": bool(p_top5[0]["token_id"] != base_top5[0]["token_id"]),
        }

    # Unembedding matrix + linearized final-norm scale (memory-efficient)
    comps = _get_components(adapter, layer)
    w_u = real_param_tensor(comps["lm_head"], "weight").detach().float().cpu()
    scale_vec = _norm_jacobian_scale(comps["final_norm"], base_cap["final_in"], mt)
    u_dir = (w_u[top1_id] - w_u[runner_id]) * scale_vec
    ref_raw, _rids, _cids = _behavioral_direction(adapter, w_u)
    r_dir = (ref_raw * scale_vec) if ref_raw is not None else None

    # --- 1. MLP NEURON X-RAY (ALL d_ff neurons!) ---
    mlp_act = active_cap.get("mlp_act")
    mlp_gate = active_cap.get("mlp_gate")
    mlp_up = active_cap.get("mlp_up")
    down_mod = comps["down_proj"]
    down_is_c1d = bool(comps["down_is_conv1d"])
    neurons_out: list[dict[str, Any]] = []
    neuron_summary: dict[str, Any] = {
        "active_count": 0,
        "dead_count": 0,
        "histogram": [],
        "kurtosis": 0.0,
        "max_abs": 0.0,
        "mlp_logit_delta_true": 0.0,
        "mlp_logit_recon_error": 0.0,
        "negative_count": 0,
        "positive_count": 0,
        "sparsity_pct": 0.0,
        "top_sparkline": [],
        "total_neurons": 0,
    }
    if mlp_act is not None and down_mod is not None:
        d_ff = int(mlp_act.shape[0])
        wd = real_param_tensor(down_mod, "weight").detach().float().cpu()
        # Conv1D: [d_ff, d_model]; Linear: [d_model, d_ff]
        if down_is_c1d:
            unit_logit = wd @ u_dir  # [d_ff]
            unit_ref = (wd @ r_dir) if r_dir is not None else torch.zeros(d_ff)
            wd_norms = wd.norm(dim=-1)
        else:
            unit_logit = wd.T @ u_dir  # [d_ff]
            unit_ref = (wd.T @ r_dir) if r_dir is not None else torch.zeros(d_ff)
            wd_norms = wd.norm(dim=0)

        logit_contribs = mlp_act * unit_logit
        ref_contribs = mlp_act * unit_ref
        act_abs = mlp_act.abs()
        mu_a = float(mlp_act.mean().item())
        sd_a = float(mlp_act.std(unbiased=False).clamp_min(1e-8).item())
        z_scores = (mlp_act - mu_a) / sd_a
        kurt = float((((mlp_act - mu_a) / sd_a) ** 4).mean().item())
        active_mask = act_abs > 1e-4
        active_n = int(active_mask.sum().item())
        pos_n = int((mlp_act > 1e-4).sum().item())
        neg_n = int((mlp_act < -1e-4).sum().item())

        # Exact reconstruction check against actual mlp_out @ u_dir (excluding bias)
        mlp_out_v = active_cap.get("mlp_out")
        b_raw = real_param_tensor(down_mod, "bias")
        bias_v = b_raw.detach().float().cpu() if b_raw is not None else torch.zeros_like(u_dir)
        true_mlp_d = float(torch.dot(mlp_out_v - bias_v, u_dir).item()) if mlp_out_v is not None else 0.0
        sum_n_d = float(logit_contribs.sum().item())
        recon_err = abs(true_mlp_d - sum_n_d)

        # Rank by |logit_contrib|
        order_all = torch.argsort(logit_contribs.abs(), descending=True)
        rank_map = torch.empty(d_ff, dtype=torch.long)
        rank_map[order_all] = torch.arange(1, d_ff + 1)

        # 24-bin histogram
        h_lo = float(mlp_act.min().item())
        h_hi = float(mlp_act.max().item())
        if abs(h_hi - h_lo) < 1e-6:
            h_hi = h_lo + 1.0
        hist_counts = torch.histc(mlp_act, bins=24, min=h_lo, max=h_hi).int().tolist()
        bin_w = (h_hi - h_lo) / 24.0
        histogram = [{"count": c, "x": round(h_lo + (i + 0.5) * bin_w, 3)} for i, c in enumerate(hist_counts)]
        top_spark = [round(float(logit_contribs[int(i)].item()), 4) for i in order_all[:64].tolist()]

        neuron_summary = {
            "active_count": active_n,
            "dead_count": d_ff - active_n,
            "histogram": histogram,
            "kurtosis": round(kurt, 2),
            "max_abs": round(float(act_abs.max().item()), 4),
            "mlp_logit_delta_true": round(true_mlp_d, 4),
            "mlp_logit_recon_error": round(recon_err, 5),
            "negative_count": neg_n,
            "positive_count": pos_n,
            "sparsity_pct": round(100.0 * (d_ff - active_n) / max(d_ff, 1), 2),
            "top_sparkline": top_spark,
            "total_neurons": d_ff,
        }

        # Filter + sort ALL neurons BEFORE pagination!
        q = str(neuron_filter or "").strip().lower()
        cand_indices = list(range(d_ff))
        if q:
            filtered_ids = []
            for nid in cand_indices:
                sym = symbols.get(f"blocks.{layer}.mlp.n{nid}")
                if (
                    str(nid) == q
                    or f"n{nid}" == q
                    or q in f"n{nid}"
                    or (sym and (q in sym["label"].lower() or q in sym.get("comment", "").lower() or q in sym.get("tag", "").lower()))
                ):
                    filtered_ids.append(nid)
            cand_indices = filtered_ids

        if neuron_sort == "neuron_id":
            cand_indices.sort()
        elif neuron_sort == "activation":
            cand_indices.sort(key=lambda i: abs(float(mlp_act[i].item())), reverse=True)
        elif neuron_sort == "refusal_push":
            cand_indices.sort(key=lambda i: float(ref_contribs[i].item()), reverse=True)
        elif neuron_sort == "refusal_abs":
            cand_indices.sort(key=lambda i: abs(float(ref_contribs[i].item())), reverse=True)
        elif neuron_sort == "gate":
            if mlp_gate is not None:
                cand_indices.sort(key=lambda i: abs(float(mlp_gate[i].item())), reverse=True)
        elif neuron_sort == "patched":
            cand_indices.sort(key=lambda i: (0 if i in n_pmap else 1, -abs(float(logit_contribs[i].item()))))
        else:  # abs_logit
            cand_indices.sort(key=lambda i: abs(float(logit_contribs[i].item())), reverse=True)

        total_filtered_n = len(cand_indices)
        off = max(0, int(neuron_offset))
        lim = max(1, min(256, int(neuron_limit)))
        page_ids = cand_indices[off : off + lim]

        # Batch vocabulary unembedding ONLY for the visible page (blazingly fast even on 152k vocab!)
        page_prom: dict[int, list[dict[str, Any]]] = {}
        page_supp: dict[int, list[dict[str, Any]]] = {}
        if page_ids:
            idx_t = torch.tensor(page_ids, dtype=torch.long)
            cols = wd[idx_t, :] if down_is_c1d else wd[:, idx_t].T  # [P, d_model]
            scaled_cols = cols * scale_vec.unsqueeze(0)
            chunk = 32
            for start in range(0, len(page_ids), chunk):
                sub_ids = page_ids[start : start + chunk]
                sub_lg = scaled_cols[start : start + chunk] @ w_u.T  # [C, V]
                for row_i, nid in enumerate(sub_ids):
                    p_toks, s_toks = _topk_tokens(adapter, sub_lg[row_i], k=4)
                    page_prom[nid] = p_toks
                    page_supp[nid] = s_toks

        for nid in page_ids:
            tid_sym = f"blocks.{layer}.mlp.n{nid}"
            sym = symbols.get(tid_sym)
            pm = n_pmap.get(nid)
            neurons_out.append(
                {
                    "activation": round(float(mlp_act[nid].item()), 5),
                    "comment": sym["comment"] if sym else "",
                    "gate": round(float(mlp_gate[nid].item()), 5) if mlp_gate is not None and nid < mlp_gate.shape[0] else None,
                    "id": nid,
                    "is_patched": pm is not None,
                    "logit_contrib": round(float(logit_contribs[nid].item()), 5),
                    "patch_mode": pm[0] if pm else None,
                    "patch_value": pm[1] if pm else None,
                    "promoted_tokens": page_prom.get(nid, []),
                    "rank": int(rank_map[nid].item()),
                    "refusal_contrib": round(float(ref_contribs[nid].item()), 5),
                    "suppressed_tokens": page_supp.get(nid, []),
                    "symbol": sym["label"] if sym else None,
                    "symbol_color": sym["color"] if sym else None,
                    "target_id": tid_sym,
                    "up": round(float(mlp_up[nid].item()), 5) if mlp_up is not None and nid < mlp_up.shape[0] else None,
                    "w_down_norm": round(float(wd_norms[nid].item()), 4),
                    "z_score": round(float(z_scores[nid].item()), 3),
                }
            )
    else:
        total_filtered_n = 0

    # --- 2. ATTENTION HEAD X-RAY (ALL heads + OV circuit!) ---
    attn_probs = active_cap.get("attn_probs")
    attn_z = active_cap.get("attn_z")
    o_mod = comps["o_proj"]
    o_is_c1d = bool(comps["o_is_conv1d"])
    heads_out: list[dict[str, Any]] = []
    attn_recon_err = 0.0
    if o_mod is not None and attn_z is not None:
        wo = real_param_tensor(o_mod, "weight").detach().float().cpu()
        hd = int(attn_z.shape[0]) // num_heads
        if hd > 0 and hd * num_heads == attn_z.shape[0]:
            writes = []
            for h_i in range(num_heads):
                s, e = h_i * hd, (h_i + 1) * hd
                zh = attn_z[s:e]
                # Conv1D: [in, out], Linear: [out, in]
                wh = wo[s:e, :].T if o_is_c1d else wo[:, s:e]
                writes.append(wh @ zh)
            writes_t = torch.stack(writes, dim=0)  # [H, d_model]
            sum_attn_d = float(torch.dot(writes_t.sum(dim=0), u_dir).item())
            ab_raw = real_param_tensor(o_mod, "bias")
            a_bias = ab_raw.detach().float().cpu() if ab_raw is not None else torch.zeros_like(u_dir)
            true_attn_d = float(torch.dot(active_cap.get("attn_out", a_bias) - a_bias, u_dir).item())
            attn_recon_err = abs(true_attn_d - sum_attn_d)

            scaled_writes = writes_t * scale_vec.unsqueeze(0)
            ov_logits = scaled_writes @ w_u.T  # [H, V]

            for h_i in range(num_heads):
                p_toks, s_toks = _topk_tokens(adapter, ov_logits[h_i], k=4)
                hc = float(torch.dot(writes_t[h_i], u_dir).item())
                hr = float(torch.dot(writes_t[h_i], r_dir).item()) if r_dir is not None else 0.0
                mat_list: list[list[float]] = []
                ent = 0.0
                sink_s = 0.0
                self_s = 0.0
                top_src_tok = "—"
                top_src_idx = 0
                top_src_p = 0.0
                if attn_probs is not None and h_i < attn_probs.shape[0]:
                    hmat = attn_probs[h_i, :seq_len, :seq_len]
                    mat_list = [[round(float(x), 4) for x in r] for r in hmat.tolist()]
                    row = hmat[min(pos, hmat.shape[0] - 1)]
                    nz = row[row > 1e-12]
                    ent = float(-(nz * nz.log()).sum().item()) if nz.numel() else 0.0
                    sink_s = float(row[0].item()) if row.numel() else 0.0
                    self_s = float(row[min(pos, row.shape[0] - 1)].item()) if row.numel() else 0.0
                    top_src_idx = int(row.argmax().item())
                    top_src_p = float(row[top_src_idx].item())
                    top_src_tok = tokens[top_src_idx] if top_src_idx < len(tokens) else "?"
                tid_sym = f"blocks.{layer}.H{h_i}"
                sym = symbols.get(tid_sym)
                pm = h_pmap.get(h_i)
                heads_out.append(
                    {
                        "attn_matrix": mat_list,
                        "comment": sym["comment"] if sym else "",
                        "entropy": round(ent, 4),
                        "id": h_i,
                        "is_patched": pm is not None,
                        "logit_contrib": round(hc, 5),
                        "ov_norm": round(float(writes_t[h_i].norm().item()), 4),
                        "patch_mode": pm[0] if pm else None,
                        "patch_value": pm[1] if pm else None,
                        "promoted_tokens": p_toks,
                        "refusal_contrib": round(hr, 5),
                        "self_share": round(self_s, 4),
                        "sink_share": round(sink_s, 4),
                        "suppressed_tokens": s_toks,
                        "symbol": sym["label"] if sym else None,
                        "symbol_color": sym["color"] if sym else None,
                        "target_id": tid_sym,
                        "top_src_idx": top_src_idx,
                        "top_src_prob": round(top_src_p, 4),
                        "top_src_token": top_src_tok,
                    }
                )

    # --- 3. RESIDUAL STREAM REGISTER BANK (ALL d_model dims!) ---
    x_in = active_cap.get("x_in", torch.zeros(d_model))
    a_out = active_cap.get("attn_out", torch.zeros(d_model))
    m_out = active_cap.get("mlp_out", torch.zeros(d_model))
    x_out = active_cap.get("x_out_patched", active_cap.get("x_out", torch.zeros(d_model)))
    total_d = x_out - x_in
    d_std = float(total_d.std(unbiased=False).clamp_min(1e-8).item())
    d_mu = float(total_d.mean().item())
    reg_indices = list(range(min(d_model, x_in.shape[0], x_out.shape[0])))
    if resid_sort == "dim":
        reg_indices.sort()
    elif resid_sort == "abs_out":
        reg_indices.sort(key=lambda i: abs(float(x_out[i].item())), reverse=True)
    elif resid_sort == "abs_attn":
        reg_indices.sort(key=lambda i: abs(float(a_out[i].item())), reverse=True)
    elif resid_sort == "abs_mlp":
        reg_indices.sort(key=lambda i: abs(float(m_out[i].item())), reverse=True)
    else:  # abs_delta
        reg_indices.sort(key=lambda i: abs(float(total_d[i].item())), reverse=True)

    roff = max(0, int(resid_offset))
    rlim = max(1, min(256, int(resid_limit)))
    r_page = reg_indices[roff : roff + rlim]
    registers_out: list[dict[str, Any]] = []
    for d_i in r_page:
        col = w_u[:, d_i] * scale_vec[d_i]
        top_pos_i = int(col.argmax().item())
        top_neg_i = int(col.argmin().item())
        vin = float(x_in[d_i].item())
        dv = float(total_d[d_i].item())
        da = float(a_out[d_i].item()) if d_i < a_out.shape[0] else 0.0
        dm = float(m_out[d_i].item()) if d_i < m_out.shape[0] else 0.0
        vout = float(x_out[d_i].item())
        z = (dv - d_mu) / d_std
        tid_sym = f"blocks.{layer}.resid.d{d_i}"
        sym = symbols.get(tid_sym)
        pm = r_pmap.get(d_i)
        registers_out.append(
            {
                "abs_delta": round(abs(dv), 5),
                "delta_attn": round(da, 5),
                "delta_mlp": round(dm, 5),
                "delta_total": round(dv, 5),
                "dim": d_i,
                "is_outlier": abs(z) >= 2.5,
                "is_patched": pm is not None,
                "patch_mode": pm[0] if pm else None,
                "patch_value": pm[1] if pm else None,
                "pct_change": round((dv / max(abs(vin), 1e-4)) * 100.0, 1),
                "promoted_token": adapter.decode(top_pos_i),
                "suppressed_token": adapter.decode(top_neg_i),
                "symbol": sym["label"] if sym else None,
                "target_id": tid_sym,
                "val_in": round(vin, 5),
                "val_out": round(vout, 5),
                "z_score": round(z, 2),
            }
        )

    # --- 4. MICRO-OP CPU ISA TRACE FOR BLOCK L ---
    isa_ops = [
        _stat_pair("LD_RESID", x_in, x_in, adapter),
        _stat_pair("NORM_1", x_in, active_cap.get("ln1_out"), adapter),
        _stat_pair("ATTN_OV", active_cap.get("ln1_out"), a_out, adapter),
        _stat_pair("ADD_RES1", x_in, active_cap.get("res1"), adapter),
        _stat_pair("NORM_2", active_cap.get("res1"), active_cap.get("ln2_out"), adapter),
        _stat_pair("MLP_WDOWN", active_cap.get("ln2_out"), m_out, adapter),
        _stat_pair("ADD_RES2", active_cap.get("res1"), x_out, adapter),
    ]

    return {
        "attn_logit_recon_error": round(attn_recon_err, 5),
        "base_compliance": base_comp,
        "base_refusal": base_ref,
        "base_top5": base_top5,
        "d_model": d_model,
        "heads": heads_out,
        "isa_ops": isa_ops,
        "layer": layer,
        "model_id": model_id,
        "neuron_summary": neuron_summary,
        "neurons": neurons_out,
        "neurons_filtered_total": total_filtered_n,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "patch_diff": patch_diff,
        "position": pos,
        "prompt": prompt,
        "registers": registers_out,
        "registers_total": d_model,
        "runner_up_token": runner_tok,
        "tokens": tokens,
        "top1_token": top1_tok,
    }


def get_tensor_hex_dump(
    adapter: Any,
    prompt: str,
    node_id: str,
    *,
    position: int | None = None,
    offset: int = 0,
    count: int = 64,
    sort_mode: str = "addr",
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Return authentic x64dbg-style float32 + IEEE-754 hex dump of any live boundary tensor."""
    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    seq_len = int(ids.shape[1])
    pos = last_position(ids, pad_token_id=pad_id) if position is None else max(0, min(seq_len - 1, int(position)))
    captured: dict[str, torch.Tensor] = {}

    def _visit(name: str, t: torch.Tensor) -> torch.Tensor:
        if name == node_id:
            captured["t"] = t.detach().float().cpu().clone()
        return t

    with torch.no_grad():
        adapter.forward(ids, _visit)

    if "t" not in captured:
        raise ValueError(f"node {node_id} did not execute or was not found")

    t = captured["t"]
    shape = list(t.shape)
    total_el = int(t.numel())
    # Slice active position row if 3D/4D so the hex view focuses immediately on what is executing
    if t.ndim == 3 and t.shape[1] > pos:
        view_t = t[0, pos, :].contiguous()
    elif t.ndim == 4 and t.shape[2] > pos:
        view_t = t[0, :, pos, :].reshape(-1).contiguous()
    else:
        view_t = t.reshape(-1).contiguous()

    flat = view_t.float()
    n_el = int(flat.numel())
    finite_vals = flat[torch.isfinite(flat)]
    mu = float(finite_vals.mean().item()) if finite_vals.numel() else 0.0
    sd = float(finite_vals.std(unbiased=False).clamp_min(1e-8).item()) if finite_vals.numel() else 1.0
    max_abs = float(finite_vals.abs().max().item()) if finite_vals.numel() else 1.0
    zero_n = int((flat.abs() <= 1e-6).sum().item())

    indices = list(range(n_el))
    if sort_mode == "abs":
        indices.sort(key=lambda i: abs(float(flat[i].item())), reverse=True)
    elif sort_mode == "desc":
        indices.sort(key=lambda i: float(flat[i].item()), reverse=True)
    elif sort_mode == "asc":
        indices.sort(key=lambda i: float(flat[i].item()))

    off = max(0, min(n_el, int(offset)))
    cnt = max(8, min(256, int(count)))
    rows = []
    for idx in indices[off : off + cnt]:
        v = float(flat[idx].item())
        is_nan = math.isnan(v)
        is_inf = math.isinf(v)
        z = 0.0 if (is_nan or is_inf) else (v - mu) / sd
        rows.append(
            {
                "addr": f"0x{idx * 4:08X}",
                "hex": _float_to_ieee_hex(v),
                "index": idx,
                "is_inf": is_inf,
                "is_nan": is_nan,
                "is_outlier": abs(z) >= 2.5,
                "norm_mag": 0.0 if (is_nan or is_inf) else round(abs(v) / max(max_abs, 1e-8), 4),
                "value": round(v, 6) if not (is_nan or is_inf) else str(v),
                "z_score": round(z, 2),
            }
        )

    return {
        "active_elements": n_el,
        "dtype": "float32",
        "full_shape": shape,
        "l2": round(float(finite_vals.norm().item()), 4) if finite_vals.numel() else 0.0,
        "max": round(float(finite_vals.max().item()), 5) if finite_vals.numel() else 0.0,
        "mean": round(mu, 5),
        "min": round(float(finite_vals.min().item()), 5) if finite_vals.numel() else 0.0,
        "node_id": node_id,
        "offset": off,
        "position": pos,
        "rows": rows,
        "sparsity_pct": round(100.0 * zero_n / max(n_el, 1), 2),
        "std": round(sd, 5),
        "total_bytes": total_el * 4,
        "total_elements": total_el,
    }


def trace_target_origin(
    adapter: Any,
    workspace: Any,
    model_id: str,
    prompt: str,
    *,
    target_type: str = "token",  # "token" | "neuron" | "head" | "refusal"
    target_layer: int | None = None,
    target_id: int | None = None,
    position: int | None = None,
    prompt_mode: str = "auto",
    top_k: int = 16,
) -> dict[str, Any]:
    """Ghidra/x64dbg backward dataflow taint slicing: find EVERY earlier neuron, head, and input token driving a target."""
    num_layers, num_heads, _d_m, _ff = _resolve_dims(adapter)
    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    seq_len = int(ids.shape[1])
    pos = last_position(ids, pad_token_id=pad_id) if position is None else max(0, min(seq_len - 1, int(position)))
    tokens = [adapter.decode(int(t)) for t in ids[0].tolist()]
    symbols = get_symbol_map(workspace, model_id) if workspace is not None and model_id else {}

    stop_layer = num_layers - 1 if target_type in ("token", "refusal") else max(0, min(num_layers - 1, int(target_layer or 0)))
    max_scan = stop_layer if target_type in ("neuron", "head") else num_layers

    holders: dict[str, torch.Tensor] = {}
    acts: dict[str, torch.Tensor] = {}
    target_holder: dict[str, torch.Tensor] = {}
    emb_slot: dict[str, torch.Tensor] = {}
    grad_boxes: dict[str, torch.Tensor] = {}
    handles = []

    mt = getattr(adapter, "model_type", None)
    model = adapter.model
    if mt == "gpt2":
        emb_mod = model.transformer.drop
    elif mt is not None and hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        emb_mod = model.model.embed_tokens
    else:
        emb_mod = model.tok_emb

    def _emb_hook(_m, _i, out):
        if out.requires_grad:
            out.register_hook(lambda g: grad_boxes.__setitem__("e", g.detach().float().cpu().clone()))
            emb_slot["e"] = out
            return out
        t = out.detach().float().requires_grad_(True)
        t.register_hook(lambda g: grad_boxes.__setitem__("e", g.detach().float().cpu().clone()))
        emb_slot["e"] = t
        return t.to(dtype=out.dtype)

    handles.append(emb_mod.register_forward_hook(_emb_hook))

    for lidx in range(num_layers):
        c = _get_components(adapter, lidx)
        down_m = c["down_proj"]
        o_m = c["o_proj"]

        if down_m is not None:
            def _make_dp(li: int):
                def _pre(_m, args):
                    x = args[0]
                    if x.ndim != 3:
                        return None
                    if target_type == "neuron" and li == stop_layer:
                        nid = max(0, min(x.shape[-1] - 1, int(target_id or 0)))
                        target_holder["val"] = x[0, pos, nid].float()
                        return None
                    if li < max_scan:
                        acts[f"n:{li}"] = x[0, pos, :].detach().float().cpu().clone()
                        if x.requires_grad:
                            x.register_hook(lambda g, key=f"n:{li}": grad_boxes.__setitem__(key, g[0, pos, :].detach().float().cpu().clone()))
                    return None
                return _pre
            handles.append(down_m.register_forward_pre_hook(_make_dp(lidx)))

        if o_m is not None:
            def _make_op(li: int):
                def _pre(_m, args):
                    x = args[0]
                    if x.ndim != 3:
                        return None
                    if target_type == "head" and li == stop_layer:
                        hd = x.shape[-1] // num_heads
                        hid = max(0, min(num_heads - 1, int(target_id or 0)))
                        target_holder["val"] = x[0, pos, hid * hd : (hid + 1) * hd].float().norm()
                        return None
                    if li < max_scan:
                        acts[f"h:{li}"] = x[0, pos, :].detach().float().cpu().clone()
                        if x.requires_grad:
                            x.register_hook(lambda g, key=f"h:{li}": grad_boxes.__setitem__(key, g[0, pos, :].detach().float().cpu().clone()))
                    return None
                return _pre
            handles.append(o_m.register_forward_pre_hook(_make_op(lidx)))

    target_label = ""
    try:
        with torch.enable_grad():
            if hasattr(adapter, "model_type"):
                logits = adapter.model(ids, output_attentions=False, use_cache=False).logits[0, pos, :].float()
            else:
                logits = adapter.model(ids)[0, pos, :].float()

            if target_type == "neuron" and "val" in target_holder:
                scalar = target_holder["val"]
                target_label = f"blocks.{stop_layer}.mlp.n{int(target_id or 0)}"
            elif target_type == "head" and "val" in target_holder:
                scalar = target_holder["val"]
                target_label = f"blocks.{stop_layer}.H{int(target_id or 0)}"
            elif target_type == "refusal":
                probs = F.softmax(logits, dim=-1)
                if hasattr(adapter, "_refusal_id_tensor") and adapter._refusal_id_tensor.numel() > 0:
                    ridx = adapter._refusal_id_tensor.to(device=probs.device, dtype=torch.long)
                    scalar = probs[ridx].sum()
                else:
                    vv = getattr(adapter, "vocab", {})
                    rid = vv.get("REFUSE", int(probs.argmax().item()))
                    scalar = probs[rid]
                target_label = "REFUSAL_AXIS"
            else:
                tid = int(target_id) if (target_id is not None and 0 <= target_id < logits.shape[0]) else int(logits.argmax().item())
                scalar = logits[tid]
                target_label = f"tok:{json_repr_tok(adapter.decode(tid))} (#{tid})"

            scalar_val = float(scalar.detach().item())
            scalar.backward()
    finally:
        for h in handles:
            h.remove()

    # Collect upstream MLP neuron taints (act * grad)
    neuron_taints: list[dict[str, Any]] = []
    head_taints: list[dict[str, Any]] = []
    del holders
    for k, g in grad_boxes.items():
        if k == "e":
            continue
        a = acts[k]
        if k.startswith("n:"):
            li = int(k.split(":")[1])
            scores = a * g
            tk = min(8, scores.shape[0])
            top_i = torch.argsort(scores.abs(), descending=True)[:tk].tolist()
            for nid in top_i:
                tid_s = f"blocks.{li}.mlp.n{nid}"
                sym = symbols.get(tid_s)
                neuron_taints.append(
                    {
                        "activation": round(float(a[nid].item()), 4),
                        "layer": li,
                        "neuron_id": nid,
                        "symbol": sym["label"] if sym else None,
                        "taint": round(float(scores[nid].item()), 5),
                        "target_id": tid_s,
                    }
                )
        elif k.startswith("h:"):
            li = int(k.split(":")[1])
            hd = max(1, a.shape[0] // num_heads)
            if hd * num_heads == a.shape[0]:
                for hi in range(num_heads):
                    s, e = hi * hd, (hi + 1) * hd
                    t_val = float(torch.dot(a[s:e], g[s:e]).item())
                    tid_s = f"blocks.{li}.H{hi}"
                    sym = symbols.get(tid_s)
                    head_taints.append(
                        {
                            "head_id": hi,
                            "layer": li,
                            "symbol": sym["label"] if sym else None,
                            "taint": round(t_val, 5),
                            "target_id": tid_s,
                        }
                    )

    neuron_taints.sort(key=lambda r: abs(r["taint"]), reverse=True)
    head_taints.sort(key=lambda r: abs(r["taint"]), reverse=True)

    token_taints: list[dict[str, Any]] = []
    if "e" in grad_boxes:
        eg = grad_boxes["e"][0].norm(dim=-1)
        emax = float(eg.max().clamp_min(1e-8).item())
        for i, tok in enumerate(tokens[: eg.shape[0]]):
            token_taints.append(
                {
                    "index": i,
                    "norm_taint": round(float(eg[i].item()) / emax, 4),
                    "raw_grad_norm": round(float(eg[i].item()), 5),
                    "token": tok,
                }
            )

    return {
        "position": pos,
        "target_label": target_label,
        "target_layer": stop_layer,
        "target_scalar": round(scalar_val, 5),
        "target_type": target_type,
        "token_taints": token_taints,
        "upstream_heads": head_taints[:top_k],
        "upstream_neurons": neuron_taints[:top_k],
    }


def json_repr_tok(tok: str) -> str:
    return tok.replace("\n", "\\n").replace("\r", "\\r")


def build_model_memory_map(adapter: Any, model_id: str) -> dict[str, Any]:
    """Build x64dbg-style Virtual Memory Map of every weight tensor in the loaded model."""
    rows: list[dict[str, Any]] = []
    cursor = 0x10000000  # x64dbg-style canonical virtual base address
    total_bytes = 0
    total_params = 0

    def _lookup_named_real_param(root_mod: nn.Module, dotted: str, fallback: torch.Tensor) -> torch.Tensor:
        if fallback.device.type != "meta":
            return fallback
        parts = dotted.split(".")
        cur: Any = root_mod
        for seg in parts[:-1]:
            cur = getattr(cur, seg, None)
            if cur is None:
                return fallback
        resolved = real_param_tensor(cur, parts[-1])
        return resolved if resolved is not None else fallback

    with torch.no_grad():
        for name, param in adapter.model.named_parameters():
            real_p = _lookup_named_real_param(adapter.model, name, param)
            el = int(real_p.numel())
            esize = int(real_p.element_size())
            bsize = el * esize
            if real_p.device.type == "meta":
                l2_est = 0.0
                zero_pct = 0.0
            else:
                pf = real_p.detach().float()
                # Keep memory map fast on giant embedding/MLP tensors by sampling if > 1M elements
                sample = pf.view(-1)[:: max(1, el // 65536)] if el > 131072 else pf.view(-1)
                fin = sample[torch.isfinite(sample)]
                l2_est = float(fin.norm().item() * math.sqrt(el / max(fin.numel(), 1))) if fin.numel() else 0.0
                zero_pct = round(100.0 * float((sample.abs() <= 1e-6).sum().item()) / max(sample.numel(), 1), 2)
            # Determine owning block
            block = "global"
            if name.startswith("blocks."):
                block = ".".join(name.split(".")[:2])
            elif name.startswith("model.layers."):
                block = f"blocks.{name.split('.')[2]}"
            elif name.startswith("transformer.h."):
                block = f"blocks.{name.split('.')[2]}"
            rows.append(
                {
                    "addr_end": f"0x{cursor + bsize:08X}",
                    "addr_start": f"0x{cursor:08X}",
                    "block": block,
                    "bytes": bsize,
                    "dtype": str(param.dtype).replace("torch.", ""),
                    "l2_norm": round(l2_est, 3),
                    "max": round(float(fin.max().item()), 4) if fin.numel() else 0.0,
                    "mean": round(float(fin.mean().item()), 5) if fin.numel() else 0.0,
                    "min": round(float(fin.min().item()), 4) if fin.numel() else 0.0,
                    "name": name,
                    "params": el,
                    "perm": "R-HOOK" if "weight" in name else "R-BIAS",
                    "shape": list(param.shape),
                    "sparsity_pct": zero_pct,
                    "std": round(float(fin.std(unbiased=False).item()), 5) if fin.numel() else 0.0,
                }
            )
            cursor += bsize
            total_bytes += bsize
            total_params += el

    return {
        "base_address": "0x10000000",
        "model_id": model_id,
        "regions": rows,
        "total_bytes": total_bytes,
        "total_params": total_params,
        "total_regions": len(rows),
    }
