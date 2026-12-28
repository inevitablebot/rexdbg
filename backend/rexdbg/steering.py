"""Contrast-direction calibration and runtime residual-stream steering."""
from __future__ import annotations

import gc
import json
import math
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rexdbg.hashing import canonical_dumps

VECTOR_ID_RE = re.compile(r"^stv-[a-f0-9]{12}$")
BLOCK_NODE_RE = re.compile(r"^blocks\.(\d+)\.([a-z0-9_]+)$")
_HF_LAYER_KEY_RE = re.compile(r"^(?:transformer\.h|model\.layers|layers|h)\.(\d+)\.(.+)$")


class SteeringError(ValueError):
    """Raised when a steering vector calibration or lookup fails."""


class _LayerStop(Exception):
    """Internal control-flow signal to halt forward pass once target residual is captured."""


def validate_vector_id(vector_id: str) -> str:
    clean = str(vector_id or "").strip()
    if not VECTOR_ID_RE.fullmatch(clean):
        raise SteeringError(f"invalid steering vector id: {vector_id}")
    return clean


def steering_root(workspace: Path) -> Path:
    root = Path(workspace) / "steering"
    root.mkdir(parents=True, exist_ok=True)
    return root


_DECODER_HF_TYPES = (
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "gemma",
    "gemma2",
    "gemma3_text",
    "phi3",
    "deepseek_v2",
    "deepseek_v3",
    "olmo",
    "olmo2",
)
_ALL_HF_TYPES = ("gpt2", *_DECODER_HF_TYPES)


def _layer_module_for(adapter: Any, layer: int):
    model = adapter.model
    model_type = getattr(adapter, "model_type", None)
    if model_type == "gpt2":
        blocks = model.transformer.h
    elif model_type in _DECODER_HF_TYPES:
        blocks = model.model.layers
    elif hasattr(model, "blocks"):
        blocks = model.blocks
    else:
        raise SteeringError("adapter does not expose transformer blocks")
    if layer < 0 or layer >= len(blocks):
        raise SteeringError(f"layer {layer} is out of range 0..{len(blocks) - 1}")
    return blocks[layer]


def capture_layer_last_token(adapter: Any, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """Capture last occupied token residual at `blocks.{layer}.out` cleanly with early stop."""
    pad_id = getattr(adapter, "pad_token_id", 0)
    if pad_id is None:
        pos = int(ids.shape[1] - 1)
    else:
        occupied = (ids[0] != pad_id).nonzero()
        pos = int(occupied[-1].item()) if occupied.numel() else int(ids.shape[1] - 1)

    block_mod = _layer_module_for(adapter, layer)
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        main = out[0] if isinstance(out, tuple) else out
        captured["vec"] = main[0, pos, :].detach().float().cpu().clone()
        raise _LayerStop()

    handle = block_mod.register_forward_hook(_hook)
    try:
        adapter.model.eval()
        in_dev = getattr(adapter, "input_device", getattr(adapter, "device", ids.device))
        if ids.device != in_dev:
            ids = ids.to(in_dev)
        with torch.no_grad():
            try:
                if getattr(adapter, "model_type", None) in _ALL_HF_TYPES:
                    adapter.model(ids, output_attentions=False, use_cache=False)
                else:
                    adapter.forward(ids, lambda _n, t: t)
            except _LayerStop:
                pass
    finally:
        handle.remove()

    vec = captured.get("vec")
    if vec is None:
        raise SteeringError(f"failed to capture residual at layer {layer}")
    return vec


def save_steering_vector(
    workspace: Path,
    *,
    vector_id: str,
    direction: torch.Tensor,
    meta: dict[str, Any],
    basis: torch.Tensor | None = None,
    protect_direction: torch.Tensor | None = None,
) -> dict[str, Any]:
    clean_id = validate_vector_id(vector_id)
    root = steering_root(workspace)
    vec = direction.detach().float().cpu().contiguous()
    if vec.ndim != 1 or vec.numel() < 1 or not torch.isfinite(vec).all():
        raise SteeringError("steering direction must be a finite 1-D vector")
    norm = float(vec.norm().item())
    if norm <= 1e-8:
        raise SteeringError("steering direction has near-zero norm")
    unit = (vec / norm).contiguous()

    tensors_to_save: dict[str, torch.Tensor] = {"direction": unit}
    if basis is not None:
        b = basis.detach().float().cpu().contiguous()
        if b.ndim != 2 or b.shape[1] != unit.numel() or b.shape[0] < 1 or not torch.isfinite(b).all():
            raise SteeringError("steering subspace basis must be finite [k, width]")
        tensors_to_save["basis"] = b
    if protect_direction is not None:
        p = protect_direction.detach().float().cpu().contiguous()
        if p.ndim != 1 or p.numel() != unit.numel() or not torch.isfinite(p).all():
            raise SteeringError("protect direction must be a finite 1-D vector matching model width")
        p_norm = float(p.norm().item())
        if p_norm > 1e-8:
            tensors_to_save["protect_direction"] = (p / p_norm).contiguous()

    save_file(tensors_to_save, root / f"{clean_id}.safetensors")
    clean_meta = {**meta, "vector_id": clean_id, "width": int(unit.numel())}
    (root / f"{clean_id}.json").write_bytes(canonical_dumps(clean_meta).encode("utf-8"))
    return clean_meta


def load_steering_bundle(
    workspace: Path,
    vector_id: str,
    *,
    expected_model_id: str | None = None,
    expected_width: int | None = None,
) -> dict[str, Any]:
    clean_id = validate_vector_id(vector_id)
    root = Path(workspace) / "steering"
    meta_path = root / f"{clean_id}.json"
    tensor_path = root / f"{clean_id}.safetensors"
    if not meta_path.is_file() or not tensor_path.is_file():
        raise SteeringError(f"steering vector {clean_id} not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if expected_model_id is not None and meta.get("model_id") != expected_model_id:
        raise SteeringError("steering vector belongs to a different model")
    sd = load_file(tensor_path)
    vec = sd.get("direction")
    if vec is None or vec.ndim != 1 or not torch.isfinite(vec).all():
        raise SteeringError("corrupt steering vector tensor")
    if expected_width is not None and int(vec.numel()) != int(expected_width):
        raise SteeringError(f"steering width {vec.numel()} does not match model width {expected_width}")
    basis = sd.get("basis")
    if basis is not None and (basis.ndim != 2 or basis.shape[1] != vec.numel() or not torch.isfinite(basis).all()):
        raise SteeringError("corrupt steering subspace basis tensor")
    protect = sd.get("protect_direction")
    if protect is not None and (protect.ndim != 1 or protect.numel() != vec.numel() or not torch.isfinite(protect).all()):
        protect = None
    return {
        "basis": basis,
        "direction": vec,
        "meta": meta,
        "protect_direction": protect,
    }


def load_steering_vector(
    workspace: Path,
    vector_id: str,
    *,
    expected_model_id: str | None = None,
    expected_width: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    bundle = load_steering_bundle(
        workspace,
        vector_id,
        expected_model_id=expected_model_id,
        expected_width=expected_width,
    )
    return bundle["direction"], bundle["meta"]


def list_steering_vectors(workspace: Path, model_id: str | None = None) -> list[dict[str, Any]]:
    root = Path(workspace) / "steering"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for mp in root.glob("stv-*.json"):
        if mp.is_symlink():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            vid = str(meta.get("vector_id") or mp.stem)
            if not VECTOR_ID_RE.fullmatch(vid):
                continue
            if not (root / f"{vid}.safetensors").is_file():
                continue
            if model_id is not None and meta.get("model_id") != model_id:
                continue
            out.append(meta)
        except Exception:
            continue
    out.sort(key=lambda item: str(item.get("created") or ""), reverse=True)
    return out


def compute_diff_geometry(vecs_a: list[torch.Tensor], vecs_b: list[torch.Tensor]) -> dict[str, Any]:
    """Compute difference matrix SVD spectrum, stable rank, and top-k variance ratios."""
    if len(vecs_a) == len(vecs_b):
        diff_mat = torch.stack(vecs_a, dim=0) - torch.stack(vecs_b, dim=0)
    else:
        mu_b = torch.stack(vecs_b, dim=0).mean(dim=0)
        diff_mat = torch.stack([v - mu_b for v in vecs_a], dim=0)
    if diff_mat.shape[0] == 0:
        return {"effective_rank": 0.0, "singular_values": [], "stable_rank": 0.0, "vh": None}
    _u, s, vh = torch.linalg.svd(diff_mat.float(), full_matrices=False)
    s2 = (s * s).clamp_min(0.0)
    total = float(s2.sum().item())
    top = float(s2[0].item()) if s2.numel() else 0.0
    stable_rank = (total / top) if top > 1e-12 else 0.0
    if total > 1e-12:
        p = s2 / total
        nz = p[p > 1e-12]
        eff_rank = float(torch.exp(-(nz * torch.log(nz)).sum()).item())
        explained = [round(float((v / total).item()), 4) for v in s2[: min(16, s2.numel())]]
    else:
        eff_rank = 0.0
        explained = []
    return {
        "effective_rank": round(eff_rank, 4),
        "explained_variance": explained,
        "singular_values": [round(float(x.item()), 4) for x in s[: min(16, s.numel())]],
        "stable_rank": round(stable_rank, 4),
        "vh": vh,
    }


def calibrate_contrast_direction(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    prompts_a: list[str],
    prompts_b: list[str],
    layer: int | None = None,
    prompt_mode: str = "auto",
    method: str = "mean_diff",
    rank: int = 1,
    prompts_protect: list[str] | None = None,
) -> dict[str, Any]:
    """Calibrate mean-diff (default global), SVD subspace, or biprojected contrast vector at `layer`."""
    clean_a = [p.strip() for p in prompts_a if str(p).strip()]
    clean_b = [p.strip() for p in prompts_b if str(p).strip()]
    clean_c = [p.strip() for p in (prompts_protect or []) if str(p).strip()]
    if not clean_a or not clean_b:
        raise SteeringError("both contrast sets A and B must have at least one non-empty prompt")
    if method not in ("mean_diff", "svd", "biprojected"):
        raise SteeringError(f"unsupported calibration method: {method}")
    if method == "biprojected" and not clean_c:
        raise SteeringError("biprojected calibration requires at least one prompt in protect set C")

    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    num_layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    if num_layers < 1:
        raise SteeringError("cannot determine layer count for steering calibration")

    target_layer = (
        int(layer)
        if layer is not None
        else max(0, min(num_layers - 1, round(num_layers * 0.62)))
    )
    if target_layer < 0 or target_layer >= num_layers:
        raise SteeringError(f"calibration layer {target_layer} out of range 0..{num_layers - 1}")

    vecs_a = [
        capture_layer_last_token(adapter, adapter.encode(p, strict=True, prompt_mode=prompt_mode), target_layer)
        for p in clean_a
    ]
    vecs_b = [
        capture_layer_last_token(adapter, adapter.encode(p, strict=True, prompt_mode=prompt_mode), target_layer)
        for p in clean_b
    ]
    vecs_c = [
        capture_layer_last_token(adapter, adapter.encode(p, strict=True, prompt_mode=prompt_mode), target_layer)
        for p in clean_c
    ]

    mu_a = torch.stack(vecs_a, dim=0).mean(dim=0)
    mu_b = torch.stack(vecs_b, dim=0).mean(dim=0)
    diff = mu_a - mu_b
    diff_norm = float(diff.norm().item())
    if not math.isfinite(diff_norm) or diff_norm <= 1e-7:
        raise SteeringError("contrast prompt sets produced indistinguishable activations")

    unit = (diff / diff_norm).contiguous()
    geom = compute_diff_geometry(vecs_a, vecs_b)
    protect_unit: torch.Tensor | None = None
    cosine_to_protect: float | None = None
    basis: torch.Tensor | None = None
    effective_method = method

    if vecs_c:
        mu_c = torch.stack(vecs_c, dim=0).mean(dim=0)
        p_diff = mu_c - mu_b
        p_norm = float(p_diff.norm().item())
        if not math.isfinite(p_norm) or p_norm <= 1e-7:
            raise SteeringError("protect set C is indistinguishable from baseline set B")
        protect_unit = (p_diff / p_norm).contiguous()
        cosine_to_protect = round(float(torch.dot(unit, protect_unit).item()), 4)

    if method == "biprojected":
        assert protect_unit is not None
        dot_p = torch.dot(unit, protect_unit)
        perp = unit - dot_p * protect_unit
        perp_norm = float(perp.norm().item())
        if not math.isfinite(perp_norm) or perp_norm <= 1e-6:
            raise SteeringError("target direction and protect direction C are collinear and cannot be separated")
        unit = (perp / perp_norm).contiguous()
    elif method == "svd":
        k = max(1, min(int(rank), 16))
        if len(vecs_a) == len(vecs_b):
            d_mat = torch.stack(vecs_a, dim=0) - torch.stack(vecs_b, dim=0)
        else:
            d_mat = torch.stack([v - mu_b for v in vecs_a], dim=0)
        if protect_unit is not None:
            proj_c = (d_mat @ protect_unit).unsqueeze(-1) * protect_unit
            d_mat = d_mat - proj_c
            dot_p = torch.dot(unit, protect_unit)
            perp = unit - dot_p * protect_unit
            if float(perp.norm().item()) > 1e-6:
                unit = (perp / perp.norm()).contiguous()
        _u, _s, vh = torch.linalg.svd(d_mat.float(), full_matrices=False)
        k_actual = max(1, min(k, int(vh.shape[0])))
        basis = vh[:k_actual].contiguous()
        if float(torch.dot(basis[0], unit).item()) < 0.0:
            basis[0] = -basis[0]

    proj_a = [float(torch.dot(v, unit).item()) for v in vecs_a]
    proj_b = [float(torch.dot(v, unit).item()) for v in vecs_b]
    proj_c = [float(torch.dot(v, unit).item()) for v in vecs_c] if vecs_c else []

    vector_id = f"stv-{secrets.token_hex(6)}"
    meta: dict[str, Any] = {
        "cosine_to_protect": cosine_to_protect,
        "created": datetime.now(timezone.utc).isoformat(),
        "diff_norm": round(diff_norm, 4),
        "effective_rank": geom["effective_rank"],
        "explained_variance": geom.get("explained_variance", []),
        "layer": target_layer,
        "mean_proj_a": round(sum(proj_a) / len(proj_a), 4),
        "mean_proj_b": round(sum(proj_b) / len(proj_b), 4),
        "mean_proj_c": round(sum(proj_c) / len(proj_c), 4) if proj_c else None,
        "method": effective_method,
        "model_id": model_id,
        "prompt_count_a": len(clean_a),
        "prompt_count_b": len(clean_b),
        "prompt_count_c": len(clean_c),
        "prompt_mode": prompt_mode,
        "prompts_a": clean_a,
        "prompts_b": clean_b,
        "prompts_c": clean_c,
        "rank": int(basis.shape[0]) if basis is not None else 1,
        "singular_values": geom["singular_values"],
        "stable_rank": geom["stable_rank"],
    }
    return save_steering_vector(
        workspace,
        vector_id=vector_id,
        direction=unit,
        meta=meta,
        basis=basis,
        protect_direction=protect_unit,
    )


def apply_steering_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    direction: torch.Tensor,
    alpha: float,
    mode: str,
    target_layers: set[int] | None,
    basis: torch.Tensor | None = None,
    use_subspace: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Project out (`ablate`) or shift (`add`) a steering vector or rank-k basis on matching boundaries."""
    if abs(float(alpha)) < 1e-9:
        return tensor, False

    if mode == "ablate":
        if name == "embed":
            active = target_layers is None or 0 in target_layers
        else:
            m = BLOCK_NODE_RE.fullmatch(name)
            active = bool(
                m
                and m.group(2) in ("attn", "res1", "out")
                and (target_layers is None or int(m.group(1)) in target_layers)
            )
        if not active:
            return tensor, False
        if use_subspace and basis is not None and basis.ndim == 2 and basis.shape[0] >= 1:
            b = basis.to(device=tensor.device, dtype=tensor.dtype)
            coords = torch.matmul(tensor, b.transpose(0, 1))
            return tensor - float(alpha) * torch.matmul(coords, b), True
        v = direction.to(device=tensor.device, dtype=tensor.dtype)
        dot = (tensor * v).sum(dim=-1, keepdim=True)
        return tensor - float(alpha) * dot * v, True

    if mode == "add":
        m = BLOCK_NODE_RE.fullmatch(name)
        active = bool(
            m
            and m.group(2) == "out"
            and (target_layers is None or int(m.group(1)) in target_layers)
        )
        if not active:
            return tensor, False
        v = direction.to(device=tensor.device, dtype=tensor.dtype)
        return tensor + float(alpha) * v, True

    raise SteeringError(f"unsupported steering mode: {mode}")


def _classify_hf_tensor_key(key: str, model_type: str) -> tuple[str, int | None, str, str] | None:
    """Classify HF weight key into `(boundary_kind, layer_idx, param_kind, residual_axis)`."""
    if model_type == "gpt2":
        stripped = key.removeprefix("transformer.")
        if stripped in ("wte.weight", "wpe.weight"):
            return ("embed", None, "weight", "cols")
        m = _HF_LAYER_KEY_RE.fullmatch(key)
        if not m:
            return None
        layer_idx, sub = int(m.group(1)), m.group(2)
        if sub in ("ln_1.weight", "ln_1.bias"):
            return ("ln1", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        if sub in ("attn.c_attn.weight", "attn.c_attn.bias"):
            return ("qkv", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        if sub in ("attn.c_proj.weight", "attn.c_proj.bias"):
            # GPT-2 uses Conv1D layout [in, out], so residual output axis is cols (dim=-1)
            return ("attn_out", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        if sub in ("ln_2.weight", "ln_2.bias"):
            return ("ln2", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        if sub in ("mlp.c_fc.weight", "mlp.c_fc.bias"):
            return ("expand", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        if sub in ("mlp.c_proj.weight", "mlp.c_proj.bias"):
            return ("mlp_out", layer_idx, "bias" if sub.endswith(".bias") else "weight", "cols")
        return None

    stripped = key.removeprefix("model.")
    if stripped == "embed_tokens.weight":
        return ("embed", None, "weight", "cols")
    m = _HF_LAYER_KEY_RE.fullmatch(key)
    if not m:
        return None
    layer_idx, sub = int(m.group(1)), m.group(2)
    pkind = "bias" if sub.endswith(".bias") else "weight"
    if sub.startswith("input_layernorm."):
        return ("ln1", layer_idx, pkind, "cols")
    if sub.startswith(("self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.qkv_proj.", "self_attn.q_a_proj.", "self_attn.q_b_proj.", "self_attn.kv_a_proj_with_mqa.", "self_attn.kv_b_proj.")):
        return ("qkv", layer_idx, pkind, "cols")
    if sub.startswith("self_attn.o_proj."):
        return ("attn_out", layer_idx, pkind, "cols" if pkind == "bias" else "rows")
    if sub.startswith(("post_attention_layernorm.", "pre_feedforward_layernorm.")):
        return ("ln2", layer_idx, pkind, "cols")
    if sub.startswith(("mlp.gate_proj.", "mlp.up_proj.", "mlp.gate_up_proj.", "mlp.shared_experts.gate_proj.", "mlp.shared_experts.up_proj.")):
        return ("expand", layer_idx, pkind, "cols")
    if sub.startswith(("mlp.down_proj.", "mlp.shared_experts.down_proj.")) or (sub.startswith("mlp.experts.") and ".down_proj." in sub):
        return ("mlp_out", layer_idx, pkind, "cols" if pkind == "bias" else "rows")
    return None


def _project_weight_orthogonal(
    tensor: torch.Tensor,
    unit_dir: torch.Tensor,
    *,
    alpha: float,
    axis_mode: str,
    basis: torch.Tensor | None = None,
    surgery: str = "standard",
) -> torch.Tensor:
    """Project weight/bias matrix orthogonal to `unit_dir` or rank-k `basis`, optionally preserving norms."""
    if surgery not in ("standard", "norm_preserving"):
        raise SteeringError(f"unsupported surgery mode: {surgery}")
    wf = tensor.detach().float()
    use_basis = basis is not None and basis.ndim == 2 and basis.shape[0] >= 1
    if use_basis:
        assert basis is not None
        b = basis.to(device=wf.device, dtype=torch.float32)
        if b.shape[1] != (wf.shape[-1] if (wf.ndim == 1 or axis_mode == "cols") else wf.shape[0]):
            raise SteeringError(f"basis width mismatch {tuple(wf.shape)} vs {tuple(b.shape)}")
        if wf.ndim == 1 or axis_mode == "cols":
            out = wf - float(alpha) * torch.matmul(torch.matmul(wf, b.transpose(0, 1)), b)
        elif axis_mode == "rows" and wf.ndim == 2:
            out = wf - float(alpha) * torch.matmul(b.transpose(0, 1), torch.matmul(b, wf))
        else:
            raise SteeringError(f"cannot orthogonalize tensor of shape {tuple(wf.shape)} ({axis_mode})")
    else:
        v = unit_dir.to(device=wf.device, dtype=torch.float32)
        if wf.ndim == 1 or axis_mode == "cols":
            if wf.shape[-1] != v.numel():
                raise SteeringError(f"weight width mismatch {tuple(wf.shape)} vs {v.numel()}")
            dot = torch.matmul(wf, v)
            out = wf - float(alpha) * dot.unsqueeze(-1) * v
        elif axis_mode == "rows" and wf.ndim == 2:
            if wf.shape[0] != v.numel():
                raise SteeringError(f"weight row width mismatch {tuple(wf.shape)} vs {v.numel()}")
            dot = torch.matmul(v, wf)
            out = wf - float(alpha) * torch.outer(v, dot)
        else:
            raise SteeringError(f"cannot orthogonalize tensor of shape {tuple(wf.shape)} ({axis_mode})")

    if surgery == "norm_preserving" and wf.ndim == 2:
        dim = -1 if axis_mode == "cols" else 0
        orig_norm = torch.linalg.vector_norm(wf, dim=dim, keepdim=True)
        new_norm = torch.linalg.vector_norm(out, dim=dim, keepdim=True)
        safe = (orig_norm > 1e-8) & (new_norm > 1e-8)
        scale = torch.where(safe, orig_norm / new_norm.clamp_min(1e-8), torch.ones_like(orig_norm))
        out = out * scale

    if not torch.isfinite(out).all():
        raise SteeringError("non-finite values encountered while projecting weights")
    return out.to(dtype=tensor.dtype).contiguous()


def _validate_export_paths(source_dir: Path, output_dir: Path) -> None:
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise SteeringError("source checkpoint directory is missing or invalid")
    if output_dir.is_symlink():
        raise SteeringError("export target cannot be a symlink")
    src_res = source_dir.resolve()
    dst_res = output_dir.resolve()
    if dst_res == src_res or dst_res.is_relative_to(src_res):
        raise SteeringError("export target cannot overlap source checkpoint directory")
    for part in (output_dir, *output_dir.parents):
        if part.exists() and part.is_symlink():
            raise SteeringError(f"export target path traverses symlink: {part.name}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise SteeringError("export target exists and is not a directory")
        if any(output_dir.iterdir()):
            raise SteeringError("export target directory already exists and is not empty")


def export_modified_hf_checkpoint(
    source_dir: Path,
    manifest: dict[str, Any],
    output_dir: Path,
    *,
    steering: dict[str, Any] | None = None,
    disabled_nodes: list[str] | None = None,
) -> dict[str, Any]:
    """Bake Contrast Steering orthogonal projection (`ablate`) and ON/OFF mutes into a new SafeTensors HF folder."""
    from rexdbg.models.archive import boundary_order
    from rexdbg.models.hf_causal import inspect_hf_checkpoint
    from rexdbg.runtime.session import resolve_disabled_nodes

    arch = str(manifest.get("architecture") or "")
    if not arch.startswith("hf-"):
        raise SteeringError("HF checkpoint export supports only HuggingFace checkpoints")
    model_type = arch.removeprefix("hf-")
    if model_type not in _ALL_HF_TYPES:
        raise SteeringError(f"unsupported architecture for weight export: {arch}")

    _validate_export_paths(Path(source_dir), Path(output_dir))

    layers = int(manifest["config"]["layers"])
    width = int(manifest["config"]["width"])
    order = boundary_order(layers)
    muted_nodes, _ = resolve_disabled_nodes(disabled_nodes, order)

    steer_vec: torch.Tensor | None = None
    steer_basis: torch.Tensor | None = None
    steer_use_subspace = bool(steering.get("use_subspace", False)) if steering else False
    steer_surgery = str(steering.get("surgery", "standard")) if steering else "standard"
    steer_alpha = float(steering.get("alpha", 0.0)) if steering else 0.0
    steer_mode = str(steering.get("mode", "ablate")) if steering else "ablate"
    raw_layers = steering.get("layers") if steering else None
    target_layers = {int(x) for x in raw_layers} if raw_layers is not None else None
    steer_active = bool(steering and steering.get("direction") is not None and abs(steer_alpha) >= 1e-9)

    if steer_active:
        if steer_mode != "ablate":
            raise SteeringError(
                "Permanent HF weight export supports 'Project Out (-α)' steering and ON/OFF circuit mutes "
                "('Add Direction (+α)' requires biases absent from Llama/Qwen2 weights)."
            )
        steer_vec = steering["direction"].detach().float().cpu().contiguous()
        norm = float(steer_vec.norm().item())
        if steer_vec.ndim != 1 or steer_vec.numel() != width or norm <= 1e-8 or not torch.isfinite(steer_vec).all():
            raise SteeringError("invalid steering direction for checkpoint export")
        steer_vec = (steer_vec / norm).contiguous()
        if steer_use_subspace and steering.get("basis") is not None:
            raw_b = steering["basis"].detach().float().cpu().contiguous()
            if raw_b.ndim != 2 or raw_b.shape[1] != width or not torch.isfinite(raw_b).all():
                raise SteeringError("invalid steering subspace basis for checkpoint export")
            steer_basis = raw_b

    if not steer_active and not muted_nodes:
        raise SteeringError("Enable Contrast Steering (α ≠ 0) or mute at least one block/branch before exporting.")

    shards = sorted(p for p in Path(source_dir).glob("*.safetensors") if p.is_file() and not p.is_symlink())
    if not shards:
        raise SteeringError("source checkpoint contains no .safetensors files")

    parent_dir = Path(output_dir).parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = parent_dir / f".tmp-hf-export-{secrets.token_hex(4)}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    modified_count = 0
    total_sq_delta = 0.0
    written_files: list[str] = []

    try:
        # Copy config, tokenizer, index, and auxiliary assets (skip weights and internal RexDBG manifest)
        for item in sorted(Path(source_dir).iterdir()):
            if item.is_symlink() or item.is_dir():
                continue
            if item.suffix == ".safetensors" or item.name == "manifest.json":
                continue
            shutil.copy2(item, tmp_dir / item.name)
            written_files.append(item.name)

        for shard in shards:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(shard, framework="pt", device="cpu") as sf:
                sf_meta = sf.metadata() or None
                for key in sf.keys():
                    tensor = sf.get_tensor(key)
                    info = _classify_hf_tensor_key(key, model_type)
                    if info is None:
                        out_tensors[key] = tensor
                        continue

                    kind, lidx, _pkind, axis_mode = info
                    is_muted = False
                    if kind == "embed" and "embed" in muted_nodes:
                        is_muted = True
                    elif lidx is not None:
                        if kind == "attn_out" and (
                            f"blocks.{lidx}.attn" in muted_nodes or f"blocks.{lidx}.probs" in muted_nodes
                        ):
                            is_muted = True
                        elif kind == "mlp_out" and f"blocks.{lidx}.mlp" in muted_nodes:
                            is_muted = True
                        elif kind in ("ln1", "qkv", "ln2", "expand") and f"blocks.{lidx}.{kind}" in muted_nodes:
                            is_muted = True

                    if is_muted:
                        new_t = torch.zeros_like(tensor)
                        diff = new_t.float() - tensor.float()
                        total_sq_delta += float((diff * diff).sum().item())
                        modified_count += 1
                        out_tensors[key] = new_t
                    elif steer_active and steer_vec is not None:
                        apply_steer = (
                            (kind == "embed" and (target_layers is None or 0 in target_layers))
                            or (kind in ("attn_out", "mlp_out") and lidx is not None and (target_layers is None or lidx in target_layers))
                        )
                        if apply_steer:
                            new_t = _project_weight_orthogonal(
                                tensor,
                                steer_vec,
                                alpha=steer_alpha,
                                axis_mode=axis_mode,
                                basis=steer_basis if steer_use_subspace else None,
                                surgery=steer_surgery,
                            )
                            diff = new_t.float() - tensor.float()
                            total_sq_delta += float((diff * diff).sum().item())
                            modified_count += 1
                            out_tensors[key] = new_t
                        else:
                            out_tensors[key] = tensor
                    else:
                        out_tensors[key] = tensor

            save_file(out_tensors, tmp_dir / shard.name, metadata=sf_meta)
            written_files.append(shard.name)
            del out_tensors
            gc.collect()

        provenance = {
            "disabled_nodes": sorted(muted_nodes),
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "modified_tensors": modified_count,
            "source_architecture": arch,
            "source_tensor_hash": manifest.get("tensor_hash"),
            "steering": {
                "alpha": steer_alpha,
                "layers": sorted(target_layers) if target_layers is not None else None,
                "mode": steer_mode,
                "rank": int(steer_basis.shape[0]) if steer_basis is not None else 1,
                "surgery": steer_surgery,
                "use_subspace": bool(steer_basis is not None),
                "vector_id": steering.get("vector_id"),
            }
            if steer_active and steering
            else None,
            "total_l2_delta": round(math.sqrt(total_sq_delta), 4),
        }
        (tmp_dir / "rexdbg_export.json").write_bytes(canonical_dumps(provenance).encode("utf-8"))
        written_files.append("rexdbg_export.json")

        # Verify exported folder passes RexDBG SafeTensors/config inspection cleanly
        inspect_hf_checkpoint(tmp_dir)

        dst_path = Path(output_dir)
        if dst_path.exists():
            # Empty directory pre-created by user or OS picker: populate atomically
            for child in list(tmp_dir.iterdir()):
                shutil.move(str(child), str(dst_path / child.name))
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            tmp_dir.replace(dst_path)

        return {
            "disabled_nodes": provenance["disabled_nodes"],
            "export_dir": str(dst_path.resolve()),
            "files": sorted(written_files),
            "modified_tensors": modified_count,
            "shards": len(shards),
            "steering": provenance["steering"],
            "total_l2_delta": provenance["total_l2_delta"],
        }
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
