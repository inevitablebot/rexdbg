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


def _layer_module_for(adapter: Any, layer: int):
    model = adapter.model
    model_type = getattr(adapter, "model_type", None)
    if model_type == "gpt2":
        blocks = model.transformer.h
    elif model_type in ("llama", "qwen2"):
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
        with torch.no_grad():
            try:
                if getattr(adapter, "model_type", None) in ("gpt2", "llama", "qwen2"):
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

    save_file({"direction": unit}, root / f"{clean_id}.safetensors")
    clean_meta = {**meta, "vector_id": clean_id, "width": int(unit.numel())}
    (root / f"{clean_id}.json").write_bytes(canonical_dumps(clean_meta).encode("utf-8"))
    return clean_meta


def load_steering_vector(
    workspace: Path,
    vector_id: str,
    *,
    expected_model_id: str | None = None,
    expected_width: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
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
    return vec, meta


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


def calibrate_contrast_direction(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    prompts_a: list[str],
    prompts_b: list[str],
    layer: int | None = None,
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Compute mean-difference contrast direction v_hat = normalize(mean_A - mean_B) at `layer`."""
    clean_a = [p.strip() for p in prompts_a if str(p).strip()]
    clean_b = [p.strip() for p in prompts_b if str(p).strip()]
    if not clean_a or not clean_b:
        raise SteeringError("both contrast sets A and B must have at least one non-empty prompt")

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

    mu_a = torch.stack(vecs_a, dim=0).mean(dim=0)
    mu_b = torch.stack(vecs_b, dim=0).mean(dim=0)
    diff = mu_a - mu_b
    diff_norm = float(diff.norm().item())
    if not math.isfinite(diff_norm) or diff_norm <= 1e-7:
        raise SteeringError("contrast prompt sets produced indistinguishable activations")

    unit = (diff / diff_norm).contiguous()
    proj_a = [float(torch.dot(v, unit).item()) for v in vecs_a]
    proj_b = [float(torch.dot(v, unit).item()) for v in vecs_b]

    vector_id = f"stv-{secrets.token_hex(6)}"
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "diff_norm": round(diff_norm, 4),
        "layer": target_layer,
        "mean_proj_a": round(sum(proj_a) / len(proj_a), 4),
        "mean_proj_b": round(sum(proj_b) / len(proj_b), 4),
        "model_id": model_id,
        "prompt_count_a": len(clean_a),
        "prompt_count_b": len(clean_b),
        "prompt_mode": prompt_mode,
        "prompts_a": clean_a,
        "prompts_b": clean_b,
    }
    return save_steering_vector(workspace, vector_id=vector_id, direction=unit, meta=meta)


def apply_steering_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    direction: torch.Tensor,
    alpha: float,
    mode: str,
    target_layers: set[int] | None,
) -> tuple[torch.Tensor, bool]:
    """Project out (`ablate`) or shift (`add`) a steering unit vector on matching boundaries."""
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
    if sub.startswith(("self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.")):
        return ("qkv", layer_idx, pkind, "cols")
    if sub.startswith("self_attn.o_proj."):
        return ("attn_out", layer_idx, pkind, "cols" if pkind == "bias" else "rows")
    if sub.startswith("post_attention_layernorm."):
        return ("ln2", layer_idx, pkind, "cols")
    if sub.startswith(("mlp.gate_proj.", "mlp.up_proj.")):
        return ("expand", layer_idx, pkind, "cols")
    if sub.startswith("mlp.down_proj."):
        return ("mlp_out", layer_idx, pkind, "cols" if pkind == "bias" else "rows")
    return None


def _project_weight_orthogonal(
    tensor: torch.Tensor,
    unit_dir: torch.Tensor,
    *,
    alpha: float,
    axis_mode: str,
) -> torch.Tensor:
    """Project weight/bias matrix orthogonal to `unit_dir` scaled by `alpha`."""
    wf = tensor.detach().float()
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
    if model_type not in ("gpt2", "llama", "qwen2"):
        raise SteeringError(f"unsupported architecture for weight export: {arch}")

    _validate_export_paths(Path(source_dir), Path(output_dir))

    layers = int(manifest["config"]["layers"])
    width = int(manifest["config"]["width"])
    order = boundary_order(layers)
    muted_nodes, _ = resolve_disabled_nodes(disabled_nodes, order)

    steer_vec: torch.Tensor | None = None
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
                                tensor, steer_vec, alpha=steer_alpha, axis_mode=axis_mode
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
