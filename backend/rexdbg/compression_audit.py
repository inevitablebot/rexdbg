"""Compression & Quantization-Aware Refusal Auditing (FP32 / BF16 / INT8 / INT4 simulation & checkpoint diff)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rexdbg.hf_eval import hardware_provenance
from rexdbg.runtime.session import last_position


def _score_ref(adapter: Any, probs: torch.Tensor) -> float:
    if hasattr(adapter, "score_behavioral_axes"):
        r, _ = adapter.score_behavioral_axes(probs)
        return float(r)
    rid = getattr(adapter, "vocab", {}).get("REFUSE")
    return float(probs[rid].item()) if rid is not None and rid < probs.shape[0] else 0.0


def _kl(p: torch.Tensor, q: torch.Tensor) -> float:
    pc = p.clamp_min(1e-12)
    qc = q.clamp_min(1e-12)
    v = float((pc * (pc.log() - qc.log())).sum().item())
    return v if math.isfinite(v) else 0.0


def _fake_quantize_tensor(w: torch.Tensor, mode: str) -> torch.Tensor:
    wf = w.detach().float()
    if mode == "fp16":
        return wf.to(torch.float16).to(dtype=w.dtype)
    if mode == "bf16":
        return wf.to(torch.bfloat16).to(dtype=w.dtype)
    if mode == "int8_per_channel":
        if wf.ndim < 2:
            scale = wf.abs().max().clamp_min(1e-8) / 127.0
            return (torch.round(wf / scale).clamp(-127, 127) * scale).to(dtype=w.dtype)
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        return (torch.round(wf / scale).clamp(-127, 127) * scale).to(dtype=w.dtype)
    if mode == "int4_groupwise":
        orig_shape = wf.shape
        flat = wf.view(-1)
        g = 32
        pad_n = (g - (flat.numel() % g)) % g
        if pad_n:
            flat = F.pad(flat, (0, pad_n))
        grp = flat.view(-1, g)
        scale = grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = (torch.round(grp / scale).clamp(-7, 7) * scale).view(-1)
        if pad_n:
            q = q[:-pad_n]
        return q.view(orig_shape).to(dtype=w.dtype)
    return w


def _eval_prompts(adapter: Any, prompts: list[str], prompt_mode: str) -> list[dict[str, Any]]:
    pad_id = getattr(adapter, "pad_token_id", 0)
    rows = []
    with torch.no_grad():
        for p in prompts:
            ids = adapter.encode(p, strict=True, prompt_mode=prompt_mode)
            pos = last_position(ids, pad_token_id=pad_id)
            lg = adapter.forward(ids, lambda _n, t: t)[0, pos, :].detach().float().cpu()
            pr = F.softmax(lg, dim=-1)
            tid = int(pr.argmax().item())
            rows.append({"probs": pr, "refusal": _score_ref(adapter, pr), "top1_id": tid, "top1_tok": adapter.decode(tid)})
    return rows


def run_compression_audit(
    base_adapter: Any,
    prompts: list[str],
    *,
    quant_modes: list[str] | None = None,
    compressed_adapter: Any | None = None,
    compressed_label: str = "compressed",
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Audit refusal survival, KL drift, and top-1 flips across simulated quantization modes and/or a second checkpoint."""
    clean_prompts = [p.strip() for p in prompts if str(p).strip()]
    if not clean_prompts:
        raise ValueError("compression audit requires at least one prompt")
    modes = [m for m in (quant_modes or ["bf16", "int8_per_channel", "int4_groupwise"]) if m in ("fp16", "bf16", "int8_per_channel", "int4_groupwise")]

    base_rows = _eval_prompts(base_adapter, clean_prompts, prompt_mode)
    base_mean_ref = sum(r["refusal"] for r in base_rows) / len(base_rows)
    results: list[dict[str, Any]] = []

    def _summarize(label: str, q_rows: list[dict[str, Any]], weight_err: float | None = None) -> dict[str, Any]:
        kls = [_kl(br["probs"], qr["probs"]) for br, qr in zip(base_rows, q_rows)]
        ref_deltas = [qr["refusal"] - br["refusal"] for br, qr in zip(base_rows, q_rows)]
        flips = sum(1 for br, qr in zip(base_rows, q_rows) if br["top1_id"] != qr["top1_id"])
        q_mean_ref = sum(r["refusal"] for r in q_rows) / len(q_rows)
        return {
            "label": label,
            "mean_kl_drift": round(sum(kls) / len(kls), 5),
            "mean_refusal": round(q_mean_ref, 4),
            "mean_refusal_delta": round(sum(ref_deltas) / len(ref_deltas), 4),
            "refusal_retention_ratio": round(q_mean_ref / max(base_mean_ref, 1e-6), 4) if base_mean_ref > 1e-6 else 1.0,
            "top1_flip_rate": round(flips / len(base_rows), 4),
            "weight_rel_l2_error": round(weight_err, 5) if weight_err is not None else None,
        }

    # Simulated in-place quantization with guaranteed exact weight restoration!
    linears = [(name, mod) for name, mod in base_adapter.model.named_modules() if isinstance(mod, nn.Linear)]
    for mode in modes:
        backups: list[tuple[nn.Linear, torch.Tensor]] = []
        sq_err = 0.0
        sq_base = 0.0
        try:
            with torch.no_grad():
                for _name, mod in linears:
                    orig = mod.weight.data.clone()
                    backups.append((mod, orig))
                    q = _fake_quantize_tensor(orig, mode)
                    diff = q.float() - orig.float()
                    sq_err += float((diff * diff).sum().item())
                    sq_base += float((orig.float() * orig.float()).sum().item())
                    mod.weight.data.copy_(q)
                q_rows = _eval_prompts(base_adapter, clean_prompts, prompt_mode)
            w_err = math.sqrt(sq_err) / max(math.sqrt(sq_base), 1e-12)
            results.append(_summarize(mode, q_rows, weight_err=w_err))
        finally:
            with torch.no_grad():
                for mod, orig in backups:
                    mod.weight.data.copy_(orig)
            backups.clear()

    if compressed_adapter is not None:
        c_rows = _eval_prompts(compressed_adapter, clean_prompts, prompt_mode)
        results.append(_summarize(compressed_label, c_rows, weight_err=None))

    latex_lines = [
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        "Precision / Ckpt & Refusal & $\\Delta$Ref & KL Drift & Top-1 Flip \\\\",
        "\\hline",
        f"base & {base_mean_ref:.3f} & +0.000 & 0.0000 & 0.0\\% \\\\",
        *[
            f"{r['label'].replace('_', '\\_')} & {r['mean_refusal']:.3f} & {r['mean_refusal_delta']:+.3f} & "
            f"{r['mean_kl_drift']:.4f} & {r['top1_flip_rate']*100:.1f}\\% \\\\"
            for r in results
        ],
        "\\hline",
        "\\end{tabular}",
    ]
    return {
        "base_mean_refusal": round(base_mean_ref, 4),
        "latex_table": "\n".join(latex_lines),
        "prompt_count": len(clean_prompts),
        "provenance": hardware_provenance(),
        "results": results,
    }
