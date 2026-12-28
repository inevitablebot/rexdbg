"""Circuit-Aware Spectral BinDiff: composed OV/QK & MLP delta analysis, MP anomaly ranking, Hungarian alignment, witness tokens & NOP-deflation."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from rexdbg.models.hf_causal import real_param_tensor
from rexdbg.rexsig import _detect_lora_staircase, _mp_upper_edge
from rexdbg.runtime.session import last_position
from rexdbg.xray import _get_components, _resolve_dims


def _hungarian_max_assign(sim: list[list[float]]) -> list[tuple[int, int, float]]:
    """Pure-Python greedy-refined optimal small-matrix assignment (maximizing total similarity)."""
    n = len(sim)
    if n == 0:
        return []
    m = len(sim[0])
    # Exact Hungarian algorithm for square padded cost matrix
    size = max(n, m)
    max_v = max((v for row in sim for v in row), default=0.0)
    cost = [[max_v - (sim[i][j] if i < n and j < m else -1.0) for j in range(size)] for i in range(size)]

    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = []
    for j in range(1, size + 1):
        i = p[j]
        if 1 <= i <= n and 1 <= j <= m:
            pairs.append((i - 1, j - 1, float(sim[i - 1][j - 1])))
    pairs.sort(key=lambda x: x[0])
    return pairs


def _classify_edit(rel_frob: float, spike_ratio: float, knee: dict[str, Any] | None, eff_rank: float) -> str:
    if rel_frob < 1e-4:
        return "INVARIANT"
    if eff_rank <= 2.2 and spike_ratio >= 4.0:
        return "SURGICAL_RANK1"
    if knee is not None:
        return f"LORA_R{knee['estimated_rank']}"
    if spike_ratio >= 8.0 and eff_rank <= 8.0:
        return "SPARSE_POISON_SPIKE"
    return "FULL_SFT_DRIFT"


def _top_witness_tokens(adapter: Any, w_u: torch.Tensor, vec: torch.Tensor, k: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    v = vec.float().cpu()
    if v.shape[0] != w_u.shape[1]:
        return [], []
    lg = w_u @ v
    ke = min(k, lg.shape[0])
    tv, ti = torch.topk(lg, ke)
    bv, bi = torch.topk(-lg, ke)
    prom = [{"score": round(float(a), 4), "token": adapter.decode(int(b)), "token_id": int(b)} for a, b in zip(tv.tolist(), ti.tolist())]
    supp = [{"score": round(-float(a), 4), "token": adapter.decode(int(b)), "token_id": int(b)} for a, b in zip(bv.tolist(), bi.tolist())]
    return prom, supp


def run_spectral_bindiff(
    adapter_a: Any,
    adapter_b: Any,
    *,
    label_a: str = "A",
    label_b: str = "B",
    deflate_layer: int | None = None,
    deflate_rank: int = 1,
    witness_prompt: str | None = None,
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Zero-training Circuit-Aware Spectral BinDiff with MP anomaly scoring, Hungarian head alignment & live NOP-deflation."""
    la, ha, da, _fa = _resolve_dims(adapter_a)
    lb, hb, db, _fb = _resolve_dims(adapter_b)
    if da != db:
        raise ValueError(f"Spectral BinDiff requires matching hidden width (got {da} vs {db})")

    n_layers = min(la, lb)
    ca_top = _get_components(adapter_a, 0)
    cb_top = _get_components(adapter_b, 0)
    w_u = real_param_tensor(cb_top["lm_head"], "weight").detach().float().cpu()
    del ca_top

    layer_diffs: list[dict[str, Any]] = []
    head_alignments: list[dict[str, Any]] = []

    for lidx in range(n_layers):
        ca = _get_components(adapter_a, lidx)
        cb = _get_components(adapter_b, lidx)

        # ---- 1. MLP down_proj Delta Spectrum & Unembedding Witnesses ----
        mlp_entry: dict[str, Any] = {"classification": "N/A", "eff_rank": 0.0, "mp_spike": 0.0, "rel_frob": 0.0}
        if ca["down_proj"] is not None and cb["down_proj"] is not None:
            wa = real_param_tensor(ca["down_proj"], "weight").detach().float().cpu()
            wb = real_param_tensor(cb["down_proj"], "weight").detach().float().cpu()
            if wa.shape == wb.shape:
                dw = wb - wa
                frob_a = float(wa.norm().item())
                frob_d = float(dw.norm().item())
                rel_frob = frob_d / max(frob_a, 1e-8)
                try:
                    if min(dw.shape) > 128:
                        k_svd = min(128, min(dw.shape))
                        u, s, v = torch.svd_lowrank(dw, q=k_svd, niter=2)
                        vh = v.T
                    else:
                        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
                except RuntimeError:
                    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
                s_k = s[: min(128, s.numel())]
                p_norm = (s_k ** 2) / max(float((s_k ** 2).sum().item()), 1e-12)
                eff_rank = float(torch.exp(-(p_norm.clamp_min(1e-12) * p_norm.clamp_min(1e-12).log()).sum()).item())
                spike, _lp, _se = _mp_upper_edge(s_k, dw.shape[0], dw.shape[1])
                knee = _detect_lora_staircase(s_k)
                cls = _classify_edit(rel_frob, spike, knee, eff_rank)
                # Leading output singular vector lies in d_model space
                u1 = (vh[0] if cb["down_is_conv1d"] else u[:, 0]).contiguous()
                prom, supp = _top_witness_tokens(adapter_b, w_u, u1, k=4) if frob_d > 1e-6 else ([], [])
                mlp_entry = {
                    "classification": cls,
                    "delta_frob": round(frob_d, 4),
                    "eff_rank": round(eff_rank, 2),
                    "mp_spike": round(spike, 2),
                    "promoted_witnesses": prom,
                    "rel_frob": round(rel_frob, 5),
                    "suppressed_witnesses": supp,
                    "top_svals": [round(float(x), 4) for x in s_k[:10].tolist()],
                }

        # ---- 2. Attention O_proj Delta + Hungarian Head Matching ----
        attn_entry: dict[str, Any] = {"classification": "N/A", "mean_head_cos": 1.0, "rel_frob": 0.0}
        if ca["o_proj"] is not None and cb["o_proj"] is not None:
            wo_a = real_param_tensor(ca["o_proj"], "weight").detach().float().cpu()
            wo_b = real_param_tensor(cb["o_proj"], "weight").detach().float().cpu()
            if wo_a.shape == wo_b.shape:
                dwo = wo_b - wo_a
                rel_o = float(dwo.norm().item()) / max(float(wo_a.norm().item()), 1e-8)
                s_o = torch.linalg.svdvals(dwo) if min(dwo.shape) <= 128 else torch.svd_lowrank(dwo, q=min(64, min(dwo.shape)), niter=2)[1]
                sp_o, _, _ = _mp_upper_edge(s_o, dwo.shape[0], dwo.shape[1])
                knee_o = _detect_lora_staircase(s_o)
                p_o = (s_o ** 2) / max(float((s_o ** 2).sum().item()), 1e-12)
                er_o = float(torch.exp(-(p_o.clamp_min(1e-12) * p_o.clamp_min(1e-12).log()).sum()).item())
                attn_entry = {
                    "classification": _classify_edit(rel_o, sp_o, knee_o, er_o),
                    "eff_rank": round(er_o, 2),
                    "mp_spike": round(sp_o, 2),
                    "rel_frob": round(rel_o, 5),
                }

                # Per-head Hungarian matching on flattened W_O_h subspace
                if ha == hb and ha <= 32:
                    c1d = bool(ca["o_is_conv1d"])
                    in_dim = wo_a.shape[0] if c1d else wo_a.shape[1]
                    hd = in_dim // ha
                    if hd > 0 and hd * ha == in_dim:
                        vecs_a, vecs_b = [], []
                        for hi in range(ha):
                            s_i, e_i = hi * hd, (hi + 1) * hd
                            wa_h = (wo_a[s_i:e_i, :] if c1d else wo_a[:, s_i:e_i]).reshape(-1)
                            wb_h = (wo_b[s_i:e_i, :] if c1d else wo_b[:, s_i:e_i]).reshape(-1)
                            vecs_a.append(wa_h / wa_h.norm().clamp_min(1e-8))
                            vecs_b.append(wb_h / wb_h.norm().clamp_min(1e-8))
                        sim = [[float(torch.dot(va, vb).item()) for vb in vecs_b] for va in vecs_a]
                        matches = _hungarian_max_assign(sim)
                        mean_c = sum(m[2] for m in matches) / max(len(matches), 1)
                        attn_entry["mean_head_cos"] = round(mean_c, 4)
                        permuted = sum(1 for a_i, b_i, _ in matches if a_i != b_i)
                        head_alignments.append(
                            {
                                "layer": lidx,
                                "matches": [{"head_a": a_i, "head_b": b_i, "cosine": round(sc, 4)} for a_i, b_i, sc in matches],
                                "permuted_count": permuted,
                            }
                        )

        layer_diffs.append({"attn": attn_entry, "layer": lidx, "mlp": mlp_entry})

    # ---- 3. Optional Live NOP-Deflation Causality Test ----
    deflation_result: dict[str, Any] | None = None
    if deflate_layer is not None and 0 <= deflate_layer < n_layers and witness_prompt:
        ca = _get_components(adapter_a, deflate_layer)
        cb = _get_components(adapter_b, deflate_layer)
        down_b = cb["down_proj"]
        down_a = ca["down_proj"]
        if down_b is not None and down_a is not None and down_b.weight.shape == down_a.weight.shape:
            wa = real_param_tensor(down_a, "weight").detach().float().cpu()
            wb = real_param_tensor(down_b, "weight").detach().float().cpu()
            dw = wb - wa
            rk = max(1, min(16, int(deflate_rank), min(dw.shape)))
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            lowrank_dw = (u[:, :rk] * s[:rk].unsqueeze(0)) @ vh[:rk, :]
            pad_id = getattr(adapter_b, "pad_token_id", 0)
            ids = adapter_b.encode(witness_prompt, strict=True, prompt_mode=prompt_mode)
            pos = last_position(ids, pad_token_id=pad_id)

            with torch.no_grad():
                base_lg = adapter_b.forward(ids, lambda _n, t: t)[0, pos, :].float().cpu()
                base_pr = F.softmax(base_lg, dim=-1)
                if down_b.weight.device.type == "meta":
                    def _deflate_hook(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        main = out[0] if is_tup else out
                        x_in = _inp[0] if _inp else None
                        if x_in is None:
                            return out
                        lr_d = lowrank_dw.to(device=x_in.device, dtype=x_in.dtype)
                        adj = torch.matmul(x_in, lr_d.T if not cb["down_is_conv1d"] else lr_d)
                        mod = main - adj.to(device=main.device, dtype=main.dtype)
                        return (mod, *out[1:]) if is_tup else mod
                    dh = down_b.register_forward_hook(_deflate_hook)
                    try:
                        def_lg = adapter_b.forward(ids, lambda _n, t: t)[0, pos, :].float().cpu()
                    finally:
                        dh.remove()
                else:
                    orig_w = down_b.weight.data.clone()
                    try:
                        deflated_w = (wb - lowrank_dw).to(device=orig_w.device, dtype=orig_w.dtype)
                        down_b.weight.data.copy_(deflated_w)
                        def_lg = adapter_b.forward(ids, lambda _n, t: t)[0, pos, :].float().cpu()
                    finally:
                        down_b.weight.data.copy_(orig_w)
                def_pr = F.softmax(def_lg, dim=-1)

            def _ref(pr: torch.Tensor) -> float:
                if hasattr(adapter_b, "score_behavioral_axes"):
                    return float(adapter_b.score_behavioral_axes(pr)[0])
                rid = getattr(adapter_b, "vocab", {}).get("REFUSE")
                return float(pr[rid].item()) if rid is not None and rid < pr.shape[0] else 0.0

            kl = float((base_pr.clamp_min(1e-12) * (base_pr.clamp_min(1e-12).log() - def_pr.clamp_min(1e-12).log())).sum().item())
            bt1, dt1 = int(base_pr.argmax().item()), int(def_pr.argmax().item())
            deflation_result = {
                "base_refusal": round(_ref(base_pr), 4),
                "base_top1": adapter_b.decode(bt1),
                "deflated_refusal": round(_ref(def_pr), 4),
                "deflated_top1": adapter_b.decode(dt1),
                "kl_drift": round(kl if math.isfinite(kl) else 0.0, 5),
                "layer": deflate_layer,
                "rank_deflated": rk,
                "removed_frob": round(float(lowrank_dw.norm().item()), 4),
                "top1_flipped": bt1 != dt1,
            }

    anomalous_layers = [
        d["layer"] for d in layer_diffs if d["mlp"]["classification"] not in ("INVARIANT", "N/A")
    ]
    return {
        "anomalous_layers": anomalous_layers,
        "deflation": deflation_result,
        "head_alignments": head_alignments,
        "label_a": label_a,
        "label_b": label_b,
        "layer_diffs": layer_diffs,
        "layers_compared": n_layers,
    }
