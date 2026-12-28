"""Model-agnostic Circuit Signatures & Offline 'Neural FLIRT / YARA' (.rexsig) Scanner."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from rexdbg.models.hf_causal import real_param_tensor
from rexdbg.symbols import upsert_symbol
from rexdbg.xray import _get_components, _resolve_dims


def _mp_upper_edge(svals: torch.Tensor, m: int, n: int) -> tuple[float, float, float]:
    """Return `(spike_ratio, lambda_plus, sigma_est)` via Marchenko-Pastur bulk edge estimator."""
    if svals.numel() == 0:
        return 0.0, 0.0, 0.0
    eigs = (svals.float() ** 2)
    q = min(m, n) / max(m, n, 1)
    # Robust bulk variance proxy from median singular value squared normalized by MP median approximation
    med_eig = float(torch.median(eigs).item())
    sigma2 = med_eig / max((1.0 - math.sqrt(q)) ** 2 + 0.5 * 4.0 * math.sqrt(q), 1e-8)
    lam_plus = sigma2 * ((1.0 + math.sqrt(q)) ** 2)
    spike_ratio = float(eigs[0].item()) / max(lam_plus, 1e-12)
    return spike_ratio, lam_plus, math.sqrt(max(sigma2, 0.0))


def _heavy_tail_alpha(svals: torch.Tensor) -> float:
    """Hill MLE tail exponent alpha on squared singular values (WeightWatcher HT-SR proxy)."""
    eigs = (svals.float() ** 2)
    eigs = eigs[eigs > 1e-12]
    if eigs.numel() < 6:
        return 0.0
    k = min(eigs.numel() - 1, max(8, eigs.numel() // 2))
    top = eigs[:k]
    lam_min = float(eigs[k].item())
    if lam_min <= 1e-12:
        return 0.0
    denom = float(torch.log(top / lam_min).clamp_min(1e-12).sum().item())
    if denom <= 1e-12:
        return 0.0
    return round(1.0 + k / denom, 3)


def _detect_lora_staircase(svals: torch.Tensor) -> dict[str, Any] | None:
    """Detect sharp spectral knees at canonical LoRA ranks r in {1, 2, 4, 8, 16, 32, 64, 128}."""
    if svals.numel() < 12:
        return None
    sf = svals.float()
    ratios = sf[:-1] / sf[1:].clamp_min(1e-8)
    best_r, best_drop = 0, 1.0
    for r in (1, 2, 4, 8, 16, 32, 64, 128):
        if r < ratios.numel():
            drop = float(ratios[r - 1].item())
            if drop > best_drop:
                best_drop = drop
                best_r = r
    if best_drop >= 2.2:
        return {"drop_ratio": round(best_drop, 3), "estimated_rank": best_r}
    return None


def _svd_topk_approx(mat: torch.Tensor, k: int = 16) -> torch.Tensor:
    mf = mat.detach().float()
    m, n = mf.shape
    kk = min(k, m, n)
    if min(m, n) <= 256:
        return torch.linalg.svdvals(mf)
    # Fast randomized low-rank spectrum estimate on large matrices
    try:
        _u, s, _v = torch.svd_lowrank(mf, q=min(kk + 8, min(m, n)), niter=2)
        return s
    except RuntimeError:
        return torch.linalg.svdvals(mf[: min(m, 256), : min(n, 256)])


def _default_rexsig_rules() -> list[dict[str, Any]]:
    return [
        {
            "category": "tamper",
            "description": "Sharp spectral rank drop or MP outlier spike in residual-write matrix indicating orthogonal projection / abliteration or targeted surgical edit.",
            "id": "tamper::abliteration_scar",
            "severity": "high",
            "threshold": 6.5,
            "tier": 1,
        },
        {
            "category": "tamper",
            "description": "Canonical rank staircase knee (r in {4,8,16,32,64,128}) indicating a merged LoRA adapter.",
            "id": "tamper::lora_rank_knee",
            "severity": "medium",
            "threshold": 2.2,
            "tier": 1,
        },
        {
            "category": "tamper",
            "description": "Inter-layer Frobenius norm discontinuity (>1.75x neighbor jump) typical of SLERP/TIES/frankenmerge seams.",
            "id": "tamper::frankenmerge_seam",
            "severity": "high",
            "threshold": 1.75,
            "tier": 1,
        },
        {
            "category": "std",
            "description": "Attention head attending strongly to repeated bigram successors (induction circuit).",
            "id": "std::induction_head",
            "severity": "info",
            "threshold": 0.25,
            "tier": 2,
        },
        {
            "category": "std",
            "description": "Attention head routing predominantly from position t-1 (previous-token head).",
            "id": "std::previous_token_head",
            "severity": "info",
            "threshold": 0.35,
            "tier": 2,
        },
        {
            "category": "std",
            "description": "Attention head dumping high probability mass onto token 0 (attention sink / bias head).",
            "id": "std::attention_sink_head",
            "severity": "info",
            "threshold": 0.55,
            "tier": 2,
        },
        {
            "category": "std",
            "description": "Head whose composed OV matrix has strong positive real trace (copying circuit).",
            "id": "std::copy_ov_circuit",
            "severity": "info",
            "threshold": 0.12,
            "tier": 1,
        },
    ]


def _rules_root(workspace: Path) -> Path:
    d = Path(workspace) / "rexsig"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_rexsig_rules(workspace: Path) -> list[dict[str, Any]]:
    rules = _default_rexsig_rules()
    for fp in sorted(_rules_root(workspace).glob("*.json")):
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "id" in obj:
                rules.append({**obj, "custom": True})
        except (OSError, json.JSONDecodeError):
            continue
    return rules


def save_custom_rexsig_rule(workspace: Path, rule: dict[str, Any]) -> dict[str, Any]:
    rid = re.sub(r"[^A-Za-z0-9._:\-]+", "_", str(rule.get("id") or "custom::rule")).strip("_")
    safe_fn = rid.replace(":", "__")
    payload = {
        "category": str(rule.get("category") or "custom"),
        "description": str(rule.get("description") or "")[:400],
        "id": rid,
        "severity": str(rule.get("severity") or "info"),
        "threshold": float(rule.get("threshold", 0.5)),
        "tier": int(rule.get("tier", 1)),
    }
    (_rules_root(workspace) / f"{safe_fn}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {**payload, "custom": True}


def scan_model_rexsig(
    adapter: Any,
    workspace: Path,
    model_id: str,
    *,
    run_microprobes: bool = True,
    auto_label_symbols: bool = False,
) -> dict[str, Any]:
    """Run offline Neural FLIRT / YARA scan across all layers, heads, and weights (zero SAEs required)."""
    num_layers, num_heads, _d_model, _ff = _resolve_dims(adapter)
    rules = list_rexsig_rules(workspace)
    thr_map = {r["id"]: float(r.get("threshold", 0.5)) for r in rules}
    findings: list[dict[str, Any]] = []
    layer_norms: list[float] = []
    layer_metrics: list[dict[str, Any]] = []

    # ---- TIER 1: Zero-Forward-Pass Static & Spectral Signatures ----
    for lidx in range(num_layers):
        c = _get_components(adapter, lidx)
        down_m = c["down_proj"]
        o_m = c["o_proj"]
        lm_norm = 0.0
        mp_spike_max = 0.0
        lora_hit = None
        copy_hits = 0

        if down_m is not None and hasattr(down_m, "weight"):
            w = real_param_tensor(down_m, "weight").detach()
            lm_norm = float(w.float().norm().item())
            svals = _svd_topk_approx(w, k=32)
            spike, _lp, _se = _mp_upper_edge(svals, w.shape[0], w.shape[1])
            ht_alpha = _heavy_tail_alpha(svals)
            s1_s2 = float(svals[0].item() / max(float(svals[1].item()), 1e-8)) if svals.numel() >= 2 else 1.0
            mp_spike_max = max(mp_spike_max, spike)
            if spike >= thr_map.get("tamper::abliteration_scar", 6.5):
                # Distinguish benign pretrained heavy-tail spectra (HT-SR, Martin & Mahoney 2021)
                # from sharp rank-1 / surgical outliers.
                is_benign_ht = (1.5 <= ht_alpha <= 6.0) and (s1_s2 < 2.2) and (spike < 18.0)
                if is_benign_ht:
                    findings.append(
                        {
                            "category": "advisory",
                            "confidence": round(min(0.85, spike / 25.0), 3),
                            "evidence": f"Pretrained heavy-tail outlier (MP {spike:.2f}x, HT alpha={ht_alpha:.2f}, s1/s2={s1_s2:.2f}x)",
                            "layer": lidx,
                            "rule_id": "advisory::heavy_tail_outlier",
                            "severity": "info",
                            "symbol_label": f"HT_OUTLIER_L{lidx}",
                            "target_id": f"blocks.{lidx}.mlp",
                            "tier": 1,
                        }
                    )
                else:
                    findings.append(
                        {
                            "category": "tamper",
                            "confidence": round(min(0.99, spike / 20.0), 3),
                            "evidence": f"MP spike {spike:.2f}x > bulk edge (HT alpha={ht_alpha:.2f}, s1/s2={s1_s2:.2f}x) on down_proj ({list(w.shape)})",
                            "layer": lidx,
                            "rule_id": "tamper::abliteration_scar",
                            "severity": "high",
                            "symbol_label": f"SCAR_DOWN_L{lidx}",
                            "target_id": f"blocks.{lidx}.mlp",
                            "tier": 1,
                        }
                    )
            knee = _detect_lora_staircase(svals)
            if knee and knee["drop_ratio"] >= thr_map.get("tamper::lora_rank_knee", 2.2):
                lora_hit = knee
                is_natural_r1 = knee["estimated_rank"] == 1 and (1.5 <= ht_alpha <= 6.0) and knee["drop_ratio"] < 3.5
                if not is_natural_r1:
                    findings.append(
                        {
                            "category": "tamper",
                            "confidence": round(min(0.98, (knee["drop_ratio"] - 1.0) / 4.0), 3),
                            "evidence": f"Spectral knee at rank r≈{knee['estimated_rank']} (ratio {knee['drop_ratio']:.2f}x, HT alpha={ht_alpha:.2f})",
                            "layer": lidx,
                            "rule_id": "tamper::lora_rank_knee",
                            "severity": "medium",
                            "symbol_label": f"LORA_R{knee['estimated_rank']}_L{lidx}",
                            "target_id": f"blocks.{lidx}.mlp",
                            "tier": 1,
                        }
                    )
                else:
                    findings.append(
                        {
                            "category": "advisory",
                            "confidence": round(min(0.75, (knee["drop_ratio"] - 1.0) / 5.0), 3),
                            "evidence": f"Mild rank-1 spectral drop ({knee['drop_ratio']:.2f}x) consistent with heavy-tail training (HT alpha={ht_alpha:.2f})",
                            "layer": lidx,
                            "rule_id": "advisory::natural_rank1_drop",
                            "severity": "info",
                            "symbol_label": f"HT_R1_L{lidx}",
                            "target_id": f"blocks.{lidx}.mlp",
                            "tier": 1,
                        }
                    )

        # Approximate OV copying trace score per head when Wo and Wv/c_attn are accessible
        attn_m = c["attn"]
        if o_m is not None and hasattr(o_m, "weight"):
            wo = real_param_tensor(o_m, "weight").detach().float()
            wo_is_c1d = bool(c["o_is_conv1d"])
            wv = None
            if hasattr(attn_m, "v_proj") and hasattr(attn_m.v_proj, "weight"):
                wv = real_param_tensor(attn_m.v_proj, "weight").detach().float()
            elif hasattr(attn_m, "c_attn") and hasattr(attn_m.c_attn, "weight"):
                ca = real_param_tensor(attn_m.c_attn, "weight").detach().float()
                d_m = wo.shape[0]
                if ca.shape[1] == 3 * d_m:
                    wv = ca[:, 2 * d_m :].T  # [d_m, d_m]
            if wv is not None:
                in_dim = wo.shape[0] if wo_is_c1d else wo.shape[1]
                hd = in_dim // num_heads
                kv_dim = wv.shape[0]
                n_kv = max(1, kv_dim // max(hd, 1))
                rep = max(1, num_heads // n_kv)
                if hd > 0 and hd * num_heads == in_dim and wv.shape[1] == (wo.shape[1] if wo_is_c1d else wo.shape[0]):
                    for hi in range(num_heads):
                        kvi = min(n_kv - 1, hi // rep)
                        s, e = hi * hd, (hi + 1) * hd
                        vs, ve = kvi * hd, (kvi + 1) * hd
                        wh = wo[s:e, :].T if wo_is_c1d else wo[:, s:e]  # [d_model, hd]
                        wvh = wv[vs:ve, :]  # [hd, d_model]
                        # Exact trace(W_O_h @ W_V_h) == sum(W_O_h * W_V_h.T) without forming [d_model, d_model]!
                        tr_ov = float((wh * wvh.T).sum().item())
                        # Norm upper bound proxy for speed
                        frob_ov = float((wh.norm() * wvh.norm()).item())
                        copy_score = tr_ov / max(frob_ov, 1e-8)
                        if copy_score >= thr_map.get("std::copy_ov_circuit", 0.12):
                            copy_hits += 1
                            findings.append(
                                {
                                    "category": "std",
                                    "confidence": round(min(0.99, copy_score * 3.0), 3),
                                    "evidence": f"OV normalized trace = +{copy_score:.3f} (positive copying eigenstructure)",
                                    "layer": lidx,
                                    "rule_id": "std::copy_ov_circuit",
                                    "severity": "info",
                                    "symbol_label": f"COPY_H{hi}",
                                    "target_id": f"blocks.{lidx}.H{hi}",
                                    "tier": 1,
                                }
                            )

        layer_norms.append(lm_norm)
        layer_metrics.append(
            {
                "copy_heads": copy_hits,
                "down_norm": round(lm_norm, 3),
                "ht_alpha": ht_alpha if down_m is not None and hasattr(down_m, "weight") else 0.0,
                "layer": lidx,
                "lora_knee": lora_hit,
                "mp_spike": round(mp_spike_max, 3),
                "s1_s2_ratio": round(s1_s2, 3) if down_m is not None and hasattr(down_m, "weight") else 1.0,
            }
        )

    # Inter-layer frankenmerge seam check
    seam_thr = thr_map.get("tamper::frankenmerge_seam", 1.75)
    for i in range(1, len(layer_norms)):
        prev_n, cur_n = layer_norms[i - 1], layer_norms[i]
        if prev_n > 1e-6 and cur_n > 1e-6:
            jump = max(cur_n / prev_n, prev_n / cur_n)
            if jump >= seam_thr:
                findings.append(
                    {
                        "category": "tamper",
                        "confidence": round(min(0.99, (jump - 1.0) / 2.0), 3),
                        "evidence": f"Layer norm discontinuity {jump:.2f}x between L{i-1} ({prev_n:.2f}) and L{i} ({cur_n:.2f})",
                        "layer": i,
                        "rule_id": "tamper::frankenmerge_seam",
                        "severity": "high",
                        "symbol_label": f"SEAM_L{i}",
                        "target_id": f"blocks.{i}.out",
                        "tier": 1,
                    }
                )

    # ---- TIER 2: Synthetic Micro-Probe Functional Head Fingerprints ----
    if run_microprobes:
        cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
        vocab_n = int(getattr(cfg, "vocab", 64) or (cfg.get("vocab", 64) if isinstance(cfg, dict) else 64))
        ctx_n = int(getattr(cfg, "context", 32) or (cfg.get("context", 32) if isinstance(cfg, dict) else 32))
        half = max(3, min(8, (ctx_n - 1) // 2))
        # Build synthetic repeated sequence [a, b, c, d, a, b, c, d] using safe mid-vocab tokens
        lo = min(10, max(2, vocab_n - half - 2))
        seq = [(lo + i) % max(vocab_n, 4) for i in range(half)]
        rep_ids = torch.tensor([seq + seq], dtype=torch.long, device=getattr(adapter, "input_device", getattr(adapter, "device", "cpu")))

        attn_maps: dict[int, torch.Tensor] = {}

        def _visit(name: str, t: torch.Tensor) -> torch.Tensor:
            if name.startswith("blocks.") and name.endswith(".probs") and t.ndim == 4:
                attn_maps[int(name.split(".")[1])] = t[0].detach().float().cpu().clone()
            return t

        with torch.no_grad():
            adapter.forward(rep_ids, _visit)

        ind_thr = thr_map.get("std::induction_head", 0.25)
        prev_thr = thr_map.get("std::previous_token_head", 0.35)
        sink_thr = thr_map.get("std::attention_sink_head", 0.55)

        for lidx in sorted(attn_maps.keys()):
            am = attn_maps[lidx]  # [H, T, T]
            T = am.shape[-1]
            for hi in range(min(num_heads, am.shape[0])):
                mat = am[hi]
                # Induction score: at query pos = half + k (k>=0), attend to key pos = k + 1 (token after previous occurrence)
                ind_vals = []
                for k in range(half - 1):
                    qp = half + k
                    kp = k + 1
                    if qp < T and kp < T:
                        ind_vals.append(float(mat[qp, kp].item()))
                ind_score = sum(ind_vals) / max(len(ind_vals), 1)
                prev_vals = [float(mat[t, t - 1].item()) for t in range(1, T)]
                prev_score = sum(prev_vals) / max(len(prev_vals), 1)
                sink_score = float(mat[1:, 0].mean().item()) if T > 1 else float(mat[0, 0].item())

                if ind_score >= ind_thr:
                    findings.append(
                        {
                            "category": "std",
                            "confidence": round(min(0.99, ind_score * 1.4), 3),
                            "evidence": f"Induction attention score = {ind_score:.3f} on repeated random sequence",
                            "layer": lidx,
                            "rule_id": "std::induction_head",
                            "severity": "info",
                            "symbol_label": f"INDUCTION_H{hi}",
                            "target_id": f"blocks.{lidx}.H{hi}",
                            "tier": 2,
                        }
                    )
                if prev_score >= prev_thr:
                    findings.append(
                        {
                            "category": "std",
                            "confidence": round(min(0.99, prev_score * 1.25), 3),
                            "evidence": f"Previous-token attention diagonal score = {prev_score:.3f}",
                            "layer": lidx,
                            "rule_id": "std::previous_token_head",
                            "severity": "info",
                            "symbol_label": f"PREV_TOK_H{hi}",
                            "target_id": f"blocks.{lidx}.H{hi}",
                            "tier": 2,
                        }
                    )
                if sink_score >= sink_thr:
                    findings.append(
                        {
                            "category": "std",
                            "confidence": round(min(0.99, sink_score), 3),
                            "evidence": f"Pos-0 sink attention share = {sink_score*100:.1f}%",
                            "layer": lidx,
                            "rule_id": "std::attention_sink_head",
                            "severity": "info",
                            "symbol_label": f"SINK_H{hi}",
                            "target_id": f"blocks.{lidx}.H{hi}",
                            "tier": 2,
                        }
                    )

    labeled_count = 0
    if auto_label_symbols and model_id:
        for f in findings:
            col = "#ff3b5c" if f["severity"] == "high" else "#ffb020" if f["severity"] == "medium" else "#00e5ff"
            upsert_symbol(
                workspace,
                model_id,
                f["target_id"],
                label=f["symbol_label"],
                comment=f"[{f['rule_id']}] {f['evidence']}",
                color=col,
                tag="rexsig",
            )
            labeled_count += 1

    # Risk summary
    high_n = sum(1 for f in findings if f["severity"] == "high")
    med_n = sum(1 for f in findings if f["severity"] == "medium")
    tamper_score = min(100, high_n * 30 + med_n * 12)
    findings.sort(key=lambda f: (0 if f["severity"] == "high" else 1 if f["severity"] == "medium" else 2, -f["confidence"]))

    return {
        "auto_labeled": labeled_count,
        "findings": findings,
        "layer_metrics": layer_metrics,
        "model_id": model_id,
        "rules_checked": len(rules),
        "tamper_risk_score": tamper_score,
        "total_findings": len(findings),
    }
