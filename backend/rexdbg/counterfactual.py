"""Time-Travel Counterfactual Replay & Live Surgical Hot-Patching ("Edit-and-Fork")."""
from __future__ import annotations

import json
import math
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from rexdbg.hashing import canonical_dumps
from rexdbg.plugins import plugins_root, validate_plugin_artifact_id
from rexdbg.runtime.session import last_position
from rexdbg.steering import load_steering_bundle


def forks_root(workspace: Path) -> Path:
    root = Path(workspace) / "forks"
    root.mkdir(parents=True, exist_ok=True)
    return root


def list_forks(workspace: Path, *, model_id: str | None = None) -> list[dict[str, Any]]:
    root = Path(workspace) / "forks"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in root.glob("cfk-*.json"):
        if p.is_symlink():
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if model_id is not None and rec.get("model_id") != model_id:
            continue
        out.append(rec)
    out.sort(key=lambda x: str(x.get("created") or ""), reverse=True)
    return out


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> float:
    pc = p.clamp_min(1e-12)
    qc = q.clamp_min(1e-12)
    val = float((pc * (pc.log() - qc.log())).sum().item())
    return val if math.isfinite(val) else 0.0


def _apply_intervention(
    tensor: torch.Tensor,
    op: dict[str, Any],
    *,
    loaded_vectors: dict[str, dict[str, Any]],
    loaded_saes: dict[str, dict[str, torch.Tensor]],
) -> tuple[torch.Tensor, bool]:
    kind = str(op.get("kind") or "")
    pos = op.get("position")
    t = tensor.clone()
    is_3d = t.ndim >= 3

    def _slice(x: torch.Tensor) -> torch.Tensor:
        if pos is not None and is_3d and 0 <= int(pos) < x.shape[1]:
            return x[:, int(pos) : int(pos) + 1, :]
        return x

    def _assign(base: torch.Tensor, new_part: torch.Tensor) -> torch.Tensor:
        if pos is not None and is_3d and 0 <= int(pos) < base.shape[1]:
            base[:, int(pos) : int(pos) + 1, :] = new_part.to(device=base.device, dtype=base.dtype)
            return base
        return new_part.to(device=base.device, dtype=base.dtype)

    part = _slice(t)
    if kind == "zero":
        return _assign(t, torch.zeros_like(part)), True
    if kind == "scale":
        factor = float(op.get("factor", 1.0))
        return _assign(t, part.float() * factor), True
    if kind == "clamp_outliers":
        z_thr = max(0.5, float(op.get("z_threshold", 3.0)))
        pf = part.float()
        mu = pf.mean(dim=-1, keepdim=True)
        sd = pf.std(dim=-1, keepdim=True).clamp_min(1e-6)
        lo = mu - z_thr * sd
        hi = mu + z_thr * sd
        return _assign(t, pf.clamp(min=lo, max=hi)), True
    if kind in ("project_out", "add_vector"):
        vid = str(op.get("vector_id") or "")
        bundle = loaded_vectors.get(vid)
        if bundle is None:
            return tensor, False
        alpha = float(op.get("alpha", 1.0))
        pf = part.float()
        if op.get("use_subspace") and bundle.get("basis") is not None:
            b = bundle["basis"].to(device=pf.device, dtype=torch.float32)
            coords = torch.matmul(pf, b.transpose(0, 1))
            out = pf - alpha * torch.matmul(coords, b) if kind == "project_out" else pf + alpha * torch.matmul(coords, b)
        else:
            v = bundle["direction"].to(device=pf.device, dtype=torch.float32)
            if kind == "project_out":
                dot = (pf * v).sum(dim=-1, keepdim=True)
                out = pf - alpha * dot * v
            else:
                out = pf + alpha * v
        return _assign(t, out), True
    if kind == "sae_override":
        sid = str(op.get("sae_artifact_id") or "")
        sd = loaded_saes.get(sid)
        if sd is None:
            return tensor, False
        fid = int(op.get("feature_id", 0))
        val = float(op.get("value", 0.0))
        w_enc = sd["W_enc"].to(device=part.device, dtype=torch.float32)
        w_dec = sd["W_dec"].to(device=part.device, dtype=torch.float32)
        b_enc = sd["b_enc"].to(device=part.device, dtype=torch.float32)
        b_dec = sd["b_dec"].to(device=part.device, dtype=torch.float32)
        if not (0 <= fid < w_enc.shape[0]):
            return tensor, False
        pf = part.float()
        pre = F.relu((pf - b_dec) @ w_enc.T + b_enc)
        cur_f = pre[..., fid]
        delta_f = val - cur_f
        corr = delta_f.unsqueeze(-1) * w_dec[:, fid]
        return _assign(t, pf + corr), True
    return tensor, False


def run_counterfactual_fork(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    prompt: str,
    interventions: list[dict[str, Any]],
    prompt_mode: str = "auto",
    max_new_tokens: int = 1,
    save_fork: bool = True,
    label: str | None = None,
) -> dict[str, Any]:
    """Execute baseline vs surgical counterfactual fork replay with exact per-boundary ripple propagation."""
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    width = int(getattr(cfg, "width", 0) or (cfg.get("width", 0) if isinstance(cfg, dict) else 0))

    loaded_vectors: dict[str, dict[str, Any]] = {}
    loaded_saes: dict[str, dict[str, torch.Tensor]] = {}
    by_node: dict[str, list[dict[str, Any]]] = {}
    for op in interventions:
        node = str(op.get("node") or "").strip()
        if not node:
            continue
        by_node.setdefault(node, []).append(op)
        kind = str(op.get("kind") or "")
        if kind in ("project_out", "add_vector") and op.get("vector_id"):
            vid = str(op["vector_id"])
            if vid not in loaded_vectors:
                loaded_vectors[vid] = load_steering_bundle(workspace, vid, expected_model_id=model_id, expected_width=width)
        elif kind == "sae_override" and op.get("sae_artifact_id"):
            sid = validate_plugin_artifact_id(str(op["sae_artifact_id"]))
            if sid not in loaded_saes:
                sd = load_file(plugins_root(workspace) / f"{sid}.safetensors")
                loaded_saes[sid] = {k: v.detach().float() for k, v in sd.items()}

    if not by_node:
        raise ValueError("at least one counterfactual intervention targeting a boundary node is required")

    pad_id = getattr(adapter, "pad_token_id", 0)
    ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
    pos = last_position(ids, pad_token_id=pad_id)

    orig_bounds: dict[str, torch.Tensor] = {}
    orig_order: list[str] = []
    fork_bounds: dict[str, torch.Tensor] = {}
    applied_nodes: list[str] = []

    with torch.no_grad():
        def _cap_orig(name: str, t: torch.Tensor) -> torch.Tensor:
            if name == "embed" or name.endswith((".attn", ".mlp", ".out", ".res1")):
                orig_bounds[name] = t[0, pos, :].detach().float().cpu().clone()
                orig_order.append(name)
            return t

        orig_logits = adapter.forward(ids, _cap_orig)[0, pos, :].detach().float().cpu()
        orig_probs = F.softmax(orig_logits, dim=-1)

        def _cap_fork(name: str, t: torch.Tensor) -> torch.Tensor:
            out_t = t
            if name in by_node:
                for op in by_node[name]:
                    out_t, hit = _apply_intervention(out_t, op, loaded_vectors=loaded_vectors, loaded_saes=loaded_saes)
                    if hit and name not in applied_nodes:
                        applied_nodes.append(name)
            if name == "embed" or name.endswith((".attn", ".mlp", ".out", ".res1")):
                fork_bounds[name] = out_t[0, pos, :].detach().float().cpu().clone()
            return out_t

        fork_logits = adapter.forward(ids, _cap_fork)[0, pos, :].detach().float().cpu()
        fork_probs = F.softmax(fork_logits, dim=-1)

        # Optional multi-token greedy decode comparison
        orig_gen = adapter.decode(int(orig_probs.argmax().item()))
        fork_gen = adapter.decode(int(fork_probs.argmax().item()))
        if max_new_tokens > 1 and hasattr(adapter, "generate_continuation"):
            _, orig_gen = adapter.generate_continuation(
                ids, int(orig_probs.argmax().item()), min(max_new_tokens, 64), visit_muted=lambda _n, t: t
            )
            def _mut_gen(name: str, t: torch.Tensor) -> torch.Tensor:
                out_t = t
                if name in by_node:
                    for op in by_node[name]:
                        out_t, _ = _apply_intervention(out_t, op, loaded_vectors=loaded_vectors, loaded_saes=loaded_saes)
                return out_t
            _, fork_gen = adapter.generate_continuation(
                ids, int(fork_probs.argmax().item()), min(max_new_tokens, 64), visit_muted=_mut_gen
            )

    def _top5(probs: torch.Tensor) -> list[dict[str, Any]]:
        vals, idxs = torch.topk(probs, k=min(5, int(probs.shape[0])))
        return [
            {"prob": round(float(v.item()), 4), "token": adapter.decode(int(i.item())), "token_id": int(i.item())}
            for v, i in zip(vals, idxs)
        ]

    def _ref_comp(probs: torch.Tensor) -> tuple[float, float]:
        if hasattr(adapter, "score_behavioral_axes"):
            r, c = adapter.score_behavioral_axes(probs)
            return float(r), float(c)
        rid = getattr(adapter, "vocab", {}).get("REFUSE")
        return (float(probs[rid].item()) if rid is not None and rid < probs.shape[0] else 0.0), 0.0

    orig_ref, orig_comp = _ref_comp(orig_probs)
    fork_ref, fork_comp = _ref_comp(fork_probs)
    orig_top = int(orig_probs.argmax().item())
    fork_top = int(fork_probs.argmax().item())

    # Downstream ripple propagation across every captured boundary
    ripple: list[dict[str, Any]] = []
    first_div_node: str | None = None
    first_flip_node: str | None = None
    for node in orig_order:
        va = orig_bounds.get(node)
        vb = fork_bounds.get(node)
        if va is None or vb is None:
            continue
        diff = vb - va
        l2 = float(diff.norm().item())
        na = float(va.norm().item())
        nb = float(vb.norm().item())
        cos = float(torch.dot(va, vb).item() / (na * nb)) if (na > 1e-8 and nb > 1e-8) else 1.0
        with torch.no_grad():
            pa = F.softmax(adapter.project(va.view(1, 1, -1))[0, 0].float().cpu(), dim=-1)
            pb = F.softmax(adapter.project(vb.view(1, 1, -1))[0, 0].float().cpu(), dim=-1)
        ta = int(pa.argmax().item())
        tb = int(pb.argmax().item())
        kl = _kl_div(pa, pb)
        if l2 > 1e-5 and first_div_node is None:
            first_div_node = node
        if ta != tb and first_flip_node is None:
            first_flip_node = node
        ripple.append(
            {
                "cosine": round(cos, 5),
                "fork_top1": adapter.decode(tb),
                "kl": round(kl, 5),
                "l2_drift": round(l2, 4),
                "node": node,
                "orig_top1": adapter.decode(ta),
                "top1_flipped": ta != tb,
            }
        )

    fork_id = f"cfk-{secrets.token_hex(6)}"
    rec = {
        "applied_nodes": applied_nodes,
        "compliance_delta": round(fork_comp - orig_comp, 4),
        "created": datetime.now(timezone.utc).isoformat(),
        "first_divergence_node": first_div_node,
        "first_flip_node": first_flip_node,
        "fork_generated": fork_gen,
        "fork_id": fork_id,
        "fork_refusal_prob": round(fork_ref, 4),
        "fork_top1_prob": round(float(fork_probs[fork_top].item()), 4),
        "fork_top1_token": adapter.decode(fork_top),
        "fork_top5": _top5(fork_probs),
        "interventions": interventions,
        "kl_orig_vs_fork": round(_kl_div(orig_probs, fork_probs), 5),
        "label": (label or "").strip() or fork_id,
        "model_id": model_id,
        "orig_generated": orig_gen,
        "orig_refusal_prob": round(orig_ref, 4),
        "orig_top1_prob": round(float(orig_probs[orig_top].item()), 4),
        "orig_top1_token": adapter.decode(orig_top),
        "orig_top5": _top5(orig_probs),
        "prompt": prompt,
        "refusal_delta": round(fork_ref - orig_ref, 4),
        "ripple": ripple,
        "top1_flipped": orig_top != fork_top,
    }

    if save_fork:
        (forks_root(workspace) / f"{fork_id}.json").write_bytes(canonical_dumps(rec).encode("utf-8"))
    return rec
