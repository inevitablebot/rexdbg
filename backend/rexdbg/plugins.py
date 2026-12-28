"""Extensible mechanistic interpretability plugin system: Tuned Lens, SAE, and DAS."""
from __future__ import annotations

import json
import math
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from rexdbg.hashing import canonical_dumps
from rexdbg.models.hf_causal import module_exec_device, real_param_tensor
from rexdbg.runtime.session import last_position

PLUGIN_ID_RE = re.compile(r"^(lens|sae|das)-[a-f0-9]{12}$")


@dataclass
class PluginSpec:
    plugin_id: str
    kind: str  # "lens" | "sae" | "das" | "custom"
    name: str
    description: str
    builtin: bool = True
    version: str = "1.0.0"
    entrypoint: Callable[..., Any] | None = None


PLUGIN_REGISTRY: dict[str, PluginSpec] = {}


def register_plugin(spec: PluginSpec) -> PluginSpec:
    PLUGIN_REGISTRY[spec.plugin_id] = spec
    return spec


def plugins_root(workspace: Path) -> Path:
    root = Path(workspace) / "plugins"
    root.mkdir(parents=True, exist_ok=True)
    return root


def validate_plugin_artifact_id(artifact_id: str) -> str:
    clean = str(artifact_id or "").strip()
    if not PLUGIN_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid plugin artifact id: {artifact_id}")
    return clean


def list_plugin_artifacts(workspace: Path, *, model_id: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    root = Path(workspace) / "plugins"
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for mp in root.glob("*.json"):
        if mp.is_symlink():
            continue
        stem = mp.stem
        if not PLUGIN_ID_RE.fullmatch(stem):
            continue
        if not (root / f"{stem}.safetensors").is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if model_id is not None and meta.get("model_id") != model_id:
            continue
        if kind is not None and meta.get("kind") != kind:
            continue
        items.append(meta)
    items.sort(key=lambda x: str(x.get("created") or ""), reverse=True)
    return items


def list_plugins(workspace: Path) -> dict[str, Any]:
    """List built-in plugins, workspace custom plugin files (discovered safely, not auto-exec), and saved artifacts."""
    custom_files: list[dict[str, Any]] = []
    root = Path(workspace) / "plugins"
    if root.is_dir():
        for pyf in sorted(root.glob("*.py")):
            if pyf.is_file() and not pyf.is_symlink():
                custom_files.append({"filename": pyf.name, "size_bytes": pyf.stat().st_size})
    return {
        "artifacts": list_plugin_artifacts(workspace),
        "custom_files": custom_files,
        "registry": [
            {
                "builtin": s.builtin,
                "description": s.description,
                "kind": s.kind,
                "name": s.name,
                "plugin_id": s.plugin_id,
                "version": s.version,
            }
            for s in PLUGIN_REGISTRY.values()
        ],
    }


def _model_dims(adapter: Any) -> tuple[int, int]:
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    width = int(getattr(cfg, "width", 0) or (cfg.get("width", 0) if isinstance(cfg, dict) else 0))
    if layers < 1 or width < 1:
        raise ValueError("adapter exposes invalid dimensions")
    return layers, width


def _collect_residuals(
    adapter: Any,
    prompts: list[str],
    *,
    prompt_mode: str = "auto",
    layers: list[int] | None = None,
    all_tokens: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    num_layers, _ = _model_dims(adapter)
    selected = sorted({int(l) for l in layers if 0 <= int(l) < num_layers}) if layers else list(range(num_layers))
    pad_id = getattr(adapter, "pad_token_id", 0)
    layer_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in selected}
    final_logits_list: list[torch.Tensor] = []

    with torch.no_grad():
        for prompt in prompts:
            ids = adapter.encode(prompt, strict=True, prompt_mode=prompt_mode)
            pos = last_position(ids, pad_token_id=pad_id)

            def _cap(name: str, t: torch.Tensor) -> torch.Tensor:
                if name.startswith("blocks.") and name.endswith(".out"):
                    lidx = int(name.split(".")[1])
                    if lidx in layer_vecs:
                        if all_tokens:
                            layer_vecs[lidx].append(t[0, : pos + 1, :].detach().float().cpu().clone())
                        else:
                            layer_vecs[lidx].append(t[0, pos : pos + 1, :].detach().float().cpu().clone())
                return t

            logits = adapter.forward(ids, _cap)
            if all_tokens:
                final_logits_list.append(logits[0, : pos + 1, :].detach().float().cpu().clone())
            else:
                final_logits_list.append(logits[0, pos : pos + 1, :].detach().float().cpu().clone())

    packed = {l: torch.cat(vs, dim=0) for l, vs in layer_vecs.items() if vs}
    final_logits = torch.cat(final_logits_list, dim=0)
    return packed, final_logits


# ---------------------------------------------------------------------------
# 1. Tuned Lens plugin
# ---------------------------------------------------------------------------
def fit_tuned_lens(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    prompts: list[str],
    prompt_mode: str = "auto",
    layers: list[int] | None = None,
    steps: int = 35,
    lr: float = 0.05,
    rank: int = 32,
) -> dict[str, Any]:
    """Fit per-layer residual affine translators (low-rank when d > 256) minimizing KL to final logits."""
    clean_prompts = [p.strip() for p in prompts if str(p).strip()]
    if not clean_prompts:
        raise ValueError("Tuned Lens requires at least one prompt")
    num_layers, width = _model_dims(adapter)
    selected = sorted({int(l) for l in layers if 0 <= int(l) < num_layers}) if layers else list(range(num_layers))
    packed, final_logits = _collect_residuals(adapter, clean_prompts, prompt_mode=prompt_mode, layers=selected)
    target_probs = F.softmax(final_logits, dim=-1).detach()
    target_top1 = target_probs.argmax(dim=-1)

    # Grab frozen final_norm and lm_head for differentiable projection on CPU float32
    if hasattr(adapter, "_final_norm_and_head"):
        norm_mod, head_mod = adapter._final_norm_and_head()
    else:
        norm_mod, head_mod = adapter.model.final_norm, adapter.model.output_head

    use_low_rank = width > 256 and rank < width
    eff_rank = min(max(4, int(rank)), width)

    tensors: dict[str, torch.Tensor] = {}
    layer_stats: list[dict[str, Any]] = []

    with torch.enable_grad():
        for lidx in selected:
            h = packed[lidx].detach().float()
            # Baseline raw Logit Lens KL
            with torch.no_grad():
                raw_logits = adapter.project(h.unsqueeze(0)).squeeze(0).detach().float().cpu()
                raw_log_p = F.log_softmax(raw_logits, dim=-1)
                raw_kl = float(F.kl_div(raw_log_p, target_probs, reduction="batchmean").item())
                raw_match = float((raw_logits.argmax(dim=-1) == target_top1).float().mean().item())

            bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
            if use_low_rank:
                a_mat = nn.Parameter(torch.randn(eff_rank, width, dtype=torch.float32) * (0.01 / math.sqrt(width)))
                b_mat = nn.Parameter(torch.zeros(width, eff_rank, dtype=torch.float32))
                params = [a_mat, b_mat, bias]
            else:
                w_mat = nn.Parameter(torch.zeros(width, width, dtype=torch.float32))
                params = [w_mat, bias]

            opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-2)
            # Fit translator using frozen norm/head weights (offload-safe)
            norm_w = real_param_tensor(norm_mod, "weight")
            norm_dtype = norm_w.dtype if norm_w is not None else torch.float32
            norm_dev = module_exec_device(norm_mod, "cpu")
            for _ in range(max(5, min(200, int(steps)))):
                opt.zero_grad()
                if use_low_rank:
                    trans = h + (h @ a_mat.T) @ b_mat.T + bias
                else:
                    trans = h + h @ w_mat.T + bias
                t_in = trans.unsqueeze(0).to(device=norm_dev, dtype=norm_dtype)
                proj_logits = head_mod(norm_mod(t_in)).squeeze(0).float().cpu()
                log_p = F.log_softmax(proj_logits, dim=-1)
                loss = F.kl_div(log_p, target_probs, reduction="batchmean")
                loss.backward()
                opt.step()

            with torch.no_grad():
                if use_low_rank:
                    trans = h + (h @ a_mat.T) @ b_mat.T + bias
                    tensors[f"layer.{lidx}.A"] = a_mat.detach().cpu().contiguous()
                    tensors[f"layer.{lidx}.B"] = b_mat.detach().cpu().contiguous()
                else:
                    trans = h + h @ w_mat.T + bias
                    tensors[f"layer.{lidx}.W"] = w_mat.detach().cpu().contiguous()
                tensors[f"layer.{lidx}.b"] = bias.detach().cpu().contiguous()
                tuned_logits = adapter.project(trans.unsqueeze(0)).squeeze(0).detach().float().cpu()
                tuned_log_p = F.log_softmax(tuned_logits, dim=-1)
                tuned_kl = float(F.kl_div(tuned_log_p, target_probs, reduction="batchmean").item())
                tuned_match = float((tuned_logits.argmax(dim=-1) == target_top1).float().mean().item())

            layer_stats.append(
                {
                    "kl_improvement": round(raw_kl - tuned_kl, 4),
                    "layer": lidx,
                    "raw_kl": round(raw_kl, 4),
                    "top1_match_raw": round(raw_match, 4),
                    "top1_match_tuned": round(tuned_match, 4),
                    "tuned_kl": round(tuned_kl, 4),
                }
            )

    artifact_id = f"lens-{secrets.token_hex(6)}"
    root = plugins_root(workspace)
    save_file(tensors, root / f"{artifact_id}.safetensors")
    meta = {
        "artifact_id": artifact_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "kind": "lens",
        "layers": selected,
        "layer_stats": layer_stats,
        "low_rank": use_low_rank,
        "mean_kl_improvement": round(sum(s["kl_improvement"] for s in layer_stats) / max(len(layer_stats), 1), 4),
        "mean_raw_kl": round(sum(s["raw_kl"] for s in layer_stats) / max(len(layer_stats), 1), 4),
        "mean_tuned_kl": round(sum(s["tuned_kl"] for s in layer_stats) / max(len(layer_stats), 1), 4),
        "model_id": model_id,
        "prompt_count": len(clean_prompts),
        "rank": eff_rank if use_low_rank else width,
        "steps": int(steps),
        "width": width,
    }
    (root / f"{artifact_id}.json").write_bytes(canonical_dumps(meta).encode("utf-8"))
    return meta


def apply_tuned_lens_probs(
    adapter: Any,
    workspace: Path,
    *,
    artifact_id: str,
    prompt: str,
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Compare raw Logit Lens vs saved Tuned Lens top-1 predictions & KL across layers on one prompt."""
    clean_id = validate_plugin_artifact_id(artifact_id)
    root = plugins_root(workspace)
    meta = json.loads((root / f"{clean_id}.json").read_text(encoding="utf-8"))
    sd = load_file(root / f"{clean_id}.safetensors")
    layers = [int(l) for l in meta["layers"]]
    packed, final_logits = _collect_residuals(adapter, [prompt], prompt_mode=prompt_mode, layers=layers)
    target_probs = F.softmax(final_logits, dim=-1)
    low_rank = bool(meta.get("low_rank", False))

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for lidx in layers:
            h = packed[lidx].float()
            b = sd[f"layer.{lidx}.b"].float()
            if low_rank:
                a_m = sd[f"layer.{lidx}.A"].float()
                b_m = sd[f"layer.{lidx}.B"].float()
                trans = h + (h @ a_m.T) @ b_m.T + b
            else:
                w_m = sd[f"layer.{lidx}.W"].float()
                trans = h + h @ w_m.T + b
            raw_lg = adapter.project(h.unsqueeze(0)).squeeze(0).float().cpu()
            tun_lg = adapter.project(trans.unsqueeze(0)).squeeze(0).float().cpu()
            raw_p = F.softmax(raw_lg, dim=-1)[0]
            tun_p = F.softmax(tun_lg, dim=-1)[0]
            raw_kl = float(F.kl_div(raw_p.clamp_min(1e-12).log(), target_probs[0], reduction="sum").item())
            tun_kl = float(F.kl_div(tun_p.clamp_min(1e-12).log(), target_probs[0], reduction="sum").item())
            raw_id = int(raw_p.argmax().item())
            tun_id = int(tun_p.argmax().item())
            ref_p_r = float(adapter.score_behavioral_axes(raw_p)[0]) if hasattr(adapter, "score_behavioral_axes") else 0.0
            ref_p_t = float(adapter.score_behavioral_axes(tun_p)[0]) if hasattr(adapter, "score_behavioral_axes") else 0.0
            rows.append(
                {
                    "layer": lidx,
                    "raw_kl": round(raw_kl, 4),
                    "raw_refusal_prob": round(ref_p_r, 4),
                    "raw_top1_prob": round(float(raw_p[raw_id].item()), 4),
                    "raw_top1_token": adapter.decode(raw_id),
                    "tuned_kl": round(tun_kl, 4),
                    "tuned_refusal_prob": round(ref_p_t, 4),
                    "tuned_top1_prob": round(float(tun_p[tun_id].item()), 4),
                    "tuned_top1_token": adapter.decode(tun_id),
                }
            )
    return {"artifact_id": clean_id, "layers": rows, "prompt": prompt}


# ---------------------------------------------------------------------------
# 2. Sparse Autoencoder (SAE) plugin
# ---------------------------------------------------------------------------
def _extract_sae_weights(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize SAELens / Gemma-Scope / RexDBG SAE tensor key conventions."""
    w_enc = sd.get("W_enc")
    if w_enc is None:
        w_enc = sd.get("encoder.weight")
    w_dec = sd.get("W_dec")
    if w_dec is None:
        w_dec = sd.get("decoder.weight")
    b_enc = sd.get("b_enc")
    if b_enc is None:
        b_enc = sd.get("encoder.bias")
    b_dec = sd.get("b_dec")
    if b_dec is None:
        b_dec = sd.get("decoder.bias")
    if w_enc is None or w_dec is None:
        raise ValueError("SAE safetensors must contain W_enc/W_dec or encoder.weight/decoder.weight")
    w_enc = w_enc.detach().float()
    w_dec = w_dec.detach().float()
    # Canonicalize to W_enc: [n_features, d], W_dec: [d, n_features]
    if w_enc.shape[0] < w_enc.shape[1] and w_dec.shape[0] == w_enc.shape[1]:
        # SAELens stores W_enc: [d_in, d_sae], W_dec: [d_sae, d_in]
        w_enc = w_enc.T.contiguous()
        w_dec = w_dec.T.contiguous()
    n_feat, d_in = int(w_enc.shape[0]), int(w_enc.shape[1])
    if b_enc is None:
        b_enc = torch.zeros(n_feat, dtype=torch.float32)
    if b_dec is None:
        b_dec = torch.zeros(d_in, dtype=torch.float32)
    out = {"W_enc": w_enc, "W_dec": w_dec, "b_enc": b_enc.detach().float(), "b_dec": b_dec.detach().float()}
    if "threshold" in sd:
        out["threshold"] = sd["threshold"].detach().float()
    return out


def _promote_tokens_for_decoder_col(adapter: Any, col: torch.Tensor, top_m: int = 5) -> list[dict[str, Any]]:
    with torch.no_grad():
        logits = adapter.project(col.view(1, 1, -1)).squeeze(0).squeeze(0).detach().float().cpu()
        vals, idxs = torch.topk(logits, k=min(top_m, int(logits.shape[0])))
        return [
            {"logit": round(float(v.item()), 3), "token": adapter.decode(int(i.item())), "token_id": int(i.item())}
            for v, i in zip(vals, idxs)
        ]


def fit_sae_plugin(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    prompts: list[str],
    layer: int,
    dict_mult: int = 4,
    top_k: int = 16,
    steps: int = 80,
    lr: float = 1e-2,
    prompt_mode: str = "auto",
    external_path: str | None = None,
) -> dict[str, Any]:
    """Train a lightweight Top-K Sparse Autoencoder OR import an external local `.safetensors` SAE."""
    clean_prompts = [p.strip() for p in prompts if str(p).strip()]
    if not clean_prompts:
        raise ValueError("SAE plugin requires at least one prompt")
    num_layers, width = _model_dims(adapter)
    if not (0 <= layer < num_layers):
        raise ValueError(f"layer {layer} out of range 0..{num_layers - 1}")

    packed, _ = _collect_residuals(adapter, clean_prompts, prompt_mode=prompt_mode, layers=[layer], all_tokens=True)
    acts = packed[layer].detach().float()  # [N, d]

    if external_path:
        ep = Path(external_path)
        if not ep.is_file() or ep.is_symlink() or ep.suffix != ".safetensors":
            raise ValueError("external_path must be an existing non-symlink .safetensors file")
        weights = _extract_sae_weights(load_file(ep))
        if int(weights["W_enc"].shape[1]) != width:
            raise ValueError(f"external SAE width {weights['W_enc'].shape[1]} != model width {width}")
        n_features = int(weights["W_enc"].shape[0])
        source = str(ep.resolve())
        kind_mode = "external"
    else:
        n_features = max(16, min(4096, width * max(1, int(dict_mult))))
        k_val = max(1, min(int(top_k), n_features))
        source = "rexdbg-topk-sae"
        kind_mode = "topk"
        with torch.enable_grad():
            w_enc = nn.Parameter(torch.randn(n_features, width) * (1.0 / math.sqrt(width)))
            w_dec = nn.Parameter(F.normalize(torch.randn(width, n_features), dim=0))
            b_enc = nn.Parameter(torch.zeros(n_features))
            b_dec = nn.Parameter(acts.mean(dim=0).clone())
            opt = torch.optim.AdamW([w_enc, w_dec, b_enc, b_dec], lr=float(lr))

            for _ in range(max(10, min(400, int(steps)))):
                opt.zero_grad()
                centered = acts - b_dec
                pre = F.relu(centered @ w_enc.T + b_enc)
                if k_val < n_features:
                    vals, idxs = torch.topk(pre, k=k_val, dim=-1)
                    latents = torch.zeros_like(pre).scatter(-1, idxs, vals)
                else:
                    latents = pre
                recon = latents @ w_dec.T + b_dec
                loss = F.mse_loss(recon, acts)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    w_dec.copy_(F.normalize(w_dec, dim=0))
        weights = {
            "W_dec": w_dec.detach().cpu().contiguous(),
            "W_enc": w_enc.detach().cpu().contiguous(),
            "b_dec": b_dec.detach().cpu().contiguous(),
            "b_enc": b_enc.detach().cpu().contiguous(),
        }

    # Evaluate reconstruction quality, L0 sparsity, dead features, and top active latents
    with torch.no_grad():
        centered = acts - weights["b_dec"]
        pre = centered @ weights["W_enc"].T + weights["b_enc"]
        if "threshold" in weights:
            thr = weights["threshold"]
            latents = torch.where(pre > thr, pre, torch.zeros_like(pre))
        else:
            pre_r = F.relu(pre)
            k_val = max(1, min(int(top_k), n_features))
            if kind_mode == "topk" and k_val < n_features:
                vals, idxs = torch.topk(pre_r, k=k_val, dim=-1)
                latents = torch.zeros_like(pre_r).scatter(-1, idxs, vals)
            else:
                latents = pre_r
        recon = latents @ weights["W_dec"].T + weights["b_dec"]
        mse = float(F.mse_loss(recon, acts).item())
        var_total = float(((acts - acts.mean(dim=0)) ** 2).mean().item())
        r2 = 1.0 - (mse / max(var_total, 1e-12))
        l0 = float((latents > 1e-6).float().sum(dim=-1).mean().item())
        ever_active = (latents > 1e-6).any(dim=0)
        dead_frac = 1.0 - float(ever_active.float().mean().item())

        mean_act = latents.mean(dim=0)
        max_act = latents.max(dim=0).values
        top_n = min(10, n_features)
        _, top_fidxs = torch.topk(mean_act, k=top_n)
        top_features = []
        for fi_t in top_fidxs:
            fi = int(fi_t.item())
            top_features.append(
                {
                    "feature_id": fi,
                    "max_activation": round(float(max_act[fi].item()), 4),
                    "mean_activation": round(float(mean_act[fi].item()), 4),
                    "promoted_tokens": _promote_tokens_for_decoder_col(adapter, weights["W_dec"][:, fi], top_m=5),
                }
            )

    artifact_id = f"sae-{secrets.token_hex(6)}"
    root = plugins_root(workspace)
    save_file(weights, root / f"{artifact_id}.safetensors")
    meta = {
        "artifact_id": artifact_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "dead_feature_frac": round(dead_frac, 4),
        "explained_variance": round(max(-1.0, min(1.0, r2)), 4),
        "kind": "sae",
        "layer": int(layer),
        "mean_l0": round(l0, 2),
        "mode": kind_mode,
        "model_id": model_id,
        "n_features": n_features,
        "reconstruction_mse": round(mse, 6),
        "source": source,
        "token_samples": int(acts.shape[0]),
        "top_features": top_features,
        "top_k": int(top_k),
        "width": width,
    }
    (root / f"{artifact_id}.json").write_bytes(canonical_dumps(meta).encode("utf-8"))
    return meta


# ---------------------------------------------------------------------------
# 3. Distributed Alignment Search (DAS) plugin
# ---------------------------------------------------------------------------
def fit_das_alignment(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    clean_prompts: list[str],
    corrupted_prompts: list[str],
    layer: int,
    subspace_dim: int = 8,
    steps: int = 50,
    lr: float = 0.08,
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Fit an orthonormal alignment subspace Q in St(d, k) maximizing Interchange Intervention Accuracy (IIA)."""
    clean = [p.strip() for p in clean_prompts if str(p).strip()]
    corrupt = [p.strip() for p in corrupted_prompts if str(p).strip()]
    n_pairs = min(len(clean), len(corrupt))
    if n_pairs < 1:
        raise ValueError("DAS requires at least one matched clean/corrupted prompt pair")
    num_layers, width = _model_dims(adapter)
    if not (0 <= layer < num_layers):
        raise ValueError(f"layer {layer} out of range 0..{num_layers - 1}")
    k = max(1, min(int(subspace_dim), width))

    clean_acts, clean_logits = _collect_residuals(adapter, clean[:n_pairs], prompt_mode=prompt_mode, layers=[layer])
    corrupt_acts, corrupt_logits = _collect_residuals(adapter, corrupt[:n_pairs], prompt_mode=prompt_mode, layers=[layer])
    ha = clean_acts[layer].detach().float()      # [N, d]
    hb = corrupt_acts[layer].detach().float()    # [N, d]
    y_clean = clean_logits.argmax(dim=-1).detach()
    y_corrupt = corrupt_logits.argmax(dim=-1).detach()

    # Fallback binary axis when clean & corrupt predict same top-1 token: use refusal logit direction or distinct tokens
    same_top1 = bool((y_clean == y_corrupt).all().item())
    if hasattr(adapter, "_refusal_id_tensor") and adapter._refusal_id_tensor.numel() > 0 and same_top1:
        ref_ids = adapter._refusal_id_tensor.long()

        def _score_pair_logits(lg: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(lg, dim=-1)
            return probs[:, ref_ids].sum(dim=-1)

        base_ref_a = _score_pair_logits(clean_logits)
        base_ref_b = _score_pair_logits(corrupt_logits)
        use_refusal_target = True
    else:
        use_refusal_target = False

    def _compute_iia(q_mat: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            diff = ha - hb
            cf = hb + (diff @ q_mat) @ q_mat.T
            # Project counterfactual through final_norm + head directly for speed
            cf_lg = adapter.project(cf.unsqueeze(0)).squeeze(0).float().cpu()
            if use_refusal_target:
                p_cf = _score_pair_logits(cf_lg)
                hits = (p_cf - base_ref_a).abs() < (p_cf - base_ref_b).abs()
                iia = float(hits.float().mean().item())
                loss_v = float(F.mse_loss(p_cf, base_ref_a).item())
            else:
                cf_pred = cf_lg.argmax(dim=-1)
                iia = float((cf_pred == y_clean).float().mean().item())
                loss_v = float(F.cross_entropy(cf_lg, y_clean).item())
        return iia, loss_v

    # Random orthogonal baseline Q_0
    torch.manual_seed(41)
    raw_init = torch.randn(width, k, dtype=torch.float32)
    q0, _ = torch.linalg.qr(raw_init)
    baseline_iia, baseline_loss = _compute_iia(q0)

    if hasattr(adapter, "_final_norm_and_head"):
        norm_mod, head_mod = adapter._final_norm_and_head()
    else:
        norm_mod, head_mod = adapter.model.final_norm, adapter.model.output_head
    norm_w = real_param_tensor(norm_mod, "weight")
    norm_dtype = norm_w.dtype if norm_w is not None else torch.float32
    norm_dev = module_exec_device(norm_mod, "cpu")

    loss_curve: list[dict[str, float]] = []
    with torch.enable_grad():
        raw_param = nn.Parameter(raw_init.clone())
        opt = torch.optim.Adam([raw_param], lr=float(lr))
        n_steps = max(5, min(200, int(steps)))
        for st in range(n_steps):
            opt.zero_grad()
            q_orth, _ = torch.linalg.qr(raw_param)
            cf = hb + ((ha - hb) @ q_orth) @ q_orth.T
            cf_lg = head_mod(norm_mod(cf.unsqueeze(0).to(device=norm_dev, dtype=norm_dtype))).squeeze(0).float().cpu()
            if use_refusal_target:
                probs = F.softmax(cf_lg, dim=-1)
                p_ref = probs[:, ref_ids].sum(dim=-1)
                loss = F.mse_loss(p_ref, base_ref_a)
            else:
                loss = F.cross_entropy(cf_lg, y_clean)
            loss.backward()
            opt.step()
            if st == 0 or st == n_steps - 1 or (st + 1) % max(1, n_steps // 10) == 0:
                loss_curve.append({"loss": round(float(loss.item()), 5), "step": st + 1})

    with torch.no_grad():
        q_final, _ = torch.linalg.qr(raw_param)
        trained_iia, trained_loss = _compute_iia(q_final)

    artifact_id = f"das-{secrets.token_hex(6)}"
    root = plugins_root(workspace)
    save_file({"Q": q_final.detach().cpu().contiguous()}, root / f"{artifact_id}.safetensors")
    meta = {
        "artifact_id": artifact_id,
        "baseline_iia": round(baseline_iia, 4),
        "baseline_loss": round(baseline_loss, 5),
        "created": datetime.now(timezone.utc).isoformat(),
        "iia_gain": round(trained_iia - baseline_iia, 4),
        "kind": "das",
        "layer": int(layer),
        "loss_curve": loss_curve,
        "model_id": model_id,
        "pair_count": n_pairs,
        "subspace_dim": k,
        "target_mode": "refusal_prob" if use_refusal_target else "clean_top1",
        "trained_iia": round(trained_iia, 4),
        "trained_loss": round(trained_loss, 5),
        "width": width,
    }
    (root / f"{artifact_id}.json").write_bytes(canonical_dumps(meta).encode("utf-8"))
    return meta


# Register built-in plugins in the global registry
register_plugin(
    PluginSpec(
        plugin_id="builtin.tuned_lens",
        kind="lens",
        name="Tuned Lens (Affine Translator)",
        description="Per-layer residual affine/low-rank translator minimizing KL divergence to final logits.",
        entrypoint=fit_tuned_lens,
    )
)
register_plugin(
    PluginSpec(
        plugin_id="builtin.sae_topk",
        kind="sae",
        name="Top-K Sparse Autoencoder & Loader",
        description="Train lightweight Top-K SAEs locally or import external SAELens / Gemma-Scope SafeTensors.",
        entrypoint=fit_sae_plugin,
    )
)
register_plugin(
    PluginSpec(
        plugin_id="builtin.das_orthogonal",
        kind="das",
        name="Distributed Alignment Search (DAS)",
        description="Orthonormal Stiefel subspace rotation trained via Interchange Intervention Accuracy (IIA).",
        entrypoint=fit_das_alignment,
    )
)
