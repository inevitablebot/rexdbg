"""Lightweight HF delta / PEFT-compatible LoRA-rank-k branch storage.

Stores edits relative to a parent HF SafeTensors checkpoint as compact truncated-SVD
LoRA adapters (`adapter_model.safetensors` + `adapter_config.json` + `rexdbg_branch.json`)
instead of duplicating multi-GB full weight shards. Supports both non-destructive runtime
mounting and full shard materialization/merging on demand.
"""
from __future__ import annotations

import gc
import json
import math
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
from rexdbg.models.archive import boundary_order
from rexdbg.models.hf_causal import inspect_hf_checkpoint
from rexdbg.runtime.session import resolve_disabled_nodes
from rexdbg.steering import (
    SteeringError,
    _classify_hf_tensor_key,
    _project_weight_orthogonal,
    _validate_export_paths,
)

DELTA_BRANCH_ID_RE = re.compile(r"^ldb-[a-f0-9]{12}$")


def delta_branches_root(workspace: Path) -> Path:
    root = Path(workspace) / "delta_branches"
    root.mkdir(parents=True, exist_ok=True)
    return root


def validate_delta_branch_id(branch_id: str) -> str:
    clean = str(branch_id or "").strip()
    if not DELTA_BRANCH_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid delta branch id: {branch_id}")
    return clean


def list_delta_branches(workspace: Path, *, parent_model_id: str | None = None) -> list[dict[str, Any]]:
    root = Path(workspace) / "delta_branches"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.is_symlink() or not DELTA_BRANCH_ID_RE.fullmatch(d.name):
            continue
        mp = d / "rexdbg_branch.json"
        if not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if parent_model_id is not None and meta.get("parent_model_id") != parent_model_id:
            continue
        out.append(meta)
    out.sort(key=lambda x: str(x.get("created") or ""), reverse=True)
    return out


def _svd_lora_factors(diff: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return `(lora_A [k, in], lora_B [out, k], rel_recon_error)` for 2-D delta `diff`."""
    df = diff.detach().float()
    d_norm = float(torch.linalg.vector_norm(df).item())
    if d_norm <= 1e-12:
        k = 1
        return torch.zeros((k, df.shape[1])), torch.zeros((df.shape[0], k)), 0.0
    k = max(1, min(int(rank), int(df.shape[0]), int(df.shape[1])))
    # Use fast low-rank SVD when matrix is large
    if min(df.shape[0], df.shape[1]) > 256 and k * 4 < min(df.shape[0], df.shape[1]):
        try:
            u, s, v = torch.svd_lowrank(df, q=min(min(df.shape), k + 4), niter=2)
            u_k = u[:, :k]
            s_k = s[:k]
            vh_k = v[:, :k].T
        except Exception:
            u, s, vh = torch.linalg.svd(df, full_matrices=False)
            u_k, s_k, vh_k = u[:, :k], s[:k], vh[:k, :]
    else:
        u, s, vh = torch.linalg.svd(df, full_matrices=False)
        u_k, s_k, vh_k = u[:, :k], s[:k], vh[:k, :]
    lora_b = (u_k * s_k.unsqueeze(0)).contiguous()
    lora_a = vh_k.contiguous()
    recon = lora_b @ lora_a
    err = float(torch.linalg.vector_norm(df - recon).item()) / max(d_norm, 1e-12)
    return lora_a, lora_b, err


def _peft_base_prefix(weight_key: str) -> str:
    return f"base_model.model.{weight_key.removesuffix('.weight')}"


def create_delta_branch(
    workspace: Path,
    source_dir: Path,
    manifest: dict[str, Any],
    *,
    parent_model_id: str,
    name: str | None = None,
    rank: int = 4,
    steering: dict[str, Any] | None = None,
    disabled_nodes: list[str] | None = None,
    save_dtype: str = "float16",
) -> dict[str, Any]:
    """Create a compact PEFT-compatible LoRA-rank-k delta branch without copying full HF shards."""
    arch = str(manifest.get("architecture") or "")
    if not arch.startswith("hf-"):
        raise ValueError("Delta/LoRA branches apply to HuggingFace checkpoints")
    model_type = arch.removeprefix("hf-")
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
            raise SteeringError("Delta/LoRA branch export supports 'Project Out (-α)' steering and ON/OFF mutes.")
        sv = steering["direction"].detach().float().cpu().contiguous()
        sv_norm = float(sv.norm().item())
        if sv.ndim != 1 or sv.numel() != width or sv_norm <= 1e-8 or not torch.isfinite(sv).all():
            raise SteeringError("invalid steering direction for delta branch")
        steer_vec = (sv / sv_norm).contiguous()
        if steer_use_subspace and steering.get("basis") is not None:
            raw_b = steering["basis"].detach().float().cpu().contiguous()
            if raw_b.ndim != 2 or raw_b.shape[1] != width or not torch.isfinite(raw_b).all():
                raise SteeringError("invalid steering subspace basis")
            steer_basis = raw_b

    if not steer_active and not muted_nodes:
        raise ValueError("Enable Contrast Steering (α ≠ 0) or mute at least one block/branch before saving a delta branch.")

    shards = sorted(p for p in Path(source_dir).glob("*.safetensors") if p.is_file() and not p.is_symlink())
    if not shards:
        raise ValueError("source checkpoint contains no .safetensors files")
    full_bytes = sum(s.stat().st_size for s in shards)

    dt_store = torch.float32 if save_dtype == "float32" else torch.float16
    adapter_tensors: dict[str, torch.Tensor] = {}
    muted_keys: list[str] = []
    tensor_key_map: list[dict[str, Any]] = []
    target_module_names: set[str] = set()
    rel_errors: list[float] = []
    total_sq_delta = 0.0

    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                info = _classify_hf_tensor_key(key, model_type)
                if info is None:
                    continue
                kind, lidx, _pkind, axis_mode = info
                is_muted = False
                if kind == "embed" and "embed" in muted_nodes:
                    is_muted = True
                elif lidx is not None:
                    if kind == "attn_out" and (f"blocks.{lidx}.attn" in muted_nodes or f"blocks.{lidx}.probs" in muted_nodes):
                        is_muted = True
                    elif kind == "mlp_out" and f"blocks.{lidx}.mlp" in muted_nodes:
                        is_muted = True
                    elif kind in ("ln1", "qkv", "ln2", "expand") and f"blocks.{lidx}.{kind}" in muted_nodes:
                        is_muted = True

                apply_steer = bool(
                    steer_active
                    and steer_vec is not None
                    and (
                        (kind == "embed" and (target_layers is None or 0 in target_layers))
                        or (kind in ("attn_out", "mlp_out") and lidx is not None and (target_layers is None or lidx in target_layers))
                    )
                )
                if not is_muted and not apply_steer:
                    continue

                tensor = sf.get_tensor(key)
                if is_muted:
                    muted_keys.append(key)
                    tf = tensor.detach().float()
                    total_sq_delta += float((tf * tf).sum().item())
                    tensor_key_map.append({"key": key, "mode": "mute", "shape": list(tensor.shape)})
                    continue

                new_t = _project_weight_orthogonal(
                    tensor,
                    steer_vec,  # type: ignore[arg-type]
                    alpha=steer_alpha,
                    axis_mode=axis_mode,
                    basis=steer_basis if steer_use_subspace else None,
                    surgery=steer_surgery,
                )
                diff = new_t.float() - tensor.float()
                d_norm = float(torch.linalg.vector_norm(diff).item())
                if d_norm <= 1e-10:
                    continue
                total_sq_delta += d_norm * d_norm

                if tensor.ndim == 2:
                    la, lb, rel_err = _svd_lora_factors(diff, rank)
                    prefix = _peft_base_prefix(key)
                    adapter_tensors[f"{prefix}.lora_A.weight"] = la.to(dtype=dt_store)
                    adapter_tensors[f"{prefix}.lora_B.weight"] = lb.to(dtype=dt_store)
                    rel_errors.append(rel_err)
                    mod_leaf = key.removesuffix(".weight").split(".")[-1]
                    target_module_names.add(mod_leaf)
                    tensor_key_map.append(
                        {
                            "key": key,
                            "mode": "lora",
                            "rank": int(la.shape[0]),
                            "rel_recon_error": round(rel_err, 6),
                            "shape": list(tensor.shape),
                        }
                    )
                else:
                    adapter_tensors[f"diff.{key}"] = diff.to(dtype=dt_store)
                    tensor_key_map.append({"key": key, "mode": "diff_1d", "shape": list(tensor.shape)})
        gc.collect()

    branch_id = f"ldb-{secrets.token_hex(6)}"
    bdir = delta_branches_root(workspace) / branch_id
    bdir.mkdir(parents=True, exist_ok=True)
    adapter_path = bdir / "adapter_model.safetensors"
    save_file(adapter_tensors, adapter_path, metadata={"rexdbg_branch_id": branch_id, "format": "peft-lora"})

    peft_cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": str(Path(source_dir).resolve()),
        "bias": "none",
        "fan_in_fan_out": model_type == "gpt2",
        "inference_mode": True,
        "lora_alpha": int(rank),
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(rank),
        "rank_pattern": {},
        "target_modules": sorted(target_module_names),
        "task_type": "CAUSAL_LM",
    }
    (bdir / "adapter_config.json").write_bytes(canonical_dumps(peft_cfg).encode("utf-8"))

    delta_bytes = adapter_path.stat().st_size + (bdir / "adapter_config.json").stat().st_size
    ratio = full_bytes / max(delta_bytes, 1)
    mean_err = sum(rel_errors) / len(rel_errors) if rel_errors else 0.0
    max_err = max(rel_errors) if rel_errors else 0.0

    meta = {
        "branch_id": branch_id,
        "compression_ratio": round(ratio, 2),
        "created": datetime.now(timezone.utc).isoformat(),
        "delta_bytes": int(delta_bytes),
        "disabled_nodes": sorted(muted_nodes),
        "full_checkpoint_bytes": int(full_bytes),
        "max_rel_recon_error": round(max_err, 6),
        "mean_rel_recon_error": round(mean_err, 6),
        "modified_tensors": len(tensor_key_map),
        "muted_keys": muted_keys,
        "name": (name or "").strip() or branch_id,
        "parent_architecture": arch,
        "parent_model_id": parent_model_id,
        "parent_tensor_hash": manifest.get("tensor_hash"),
        "rank": int(rank),
        "save_dtype": save_dtype,
        "steering": {
            "alpha": steer_alpha,
            "layers": sorted(target_layers) if target_layers is not None else None,
            "mode": steer_mode,
            "surgery": steer_surgery,
            "use_subspace": bool(steer_basis is not None),
            "vector_id": steering.get("vector_id"),
        }
        if steer_active and steering
        else None,
        "storage_dir": str(bdir.resolve()),
        "target_modules": sorted(target_module_names),
        "tensors": tensor_key_map[:128],
        "total_l2_delta": round(math.sqrt(total_sq_delta), 4),
    }
    (bdir / "rexdbg_branch.json").write_bytes(canonical_dumps(meta).encode("utf-8"))
    return meta


def merge_delta_branch_to_hf(
    workspace: Path,
    branch_id: str,
    source_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Materialize a lightweight LoRA delta branch into a standalone merged HF SafeTensors directory."""
    clean_id = validate_delta_branch_id(branch_id)
    bdir = delta_branches_root(workspace) / clean_id
    meta_path = bdir / "rexdbg_branch.json"
    adapter_path = bdir / "adapter_model.safetensors"
    if not meta_path.is_file() or not adapter_path.is_file():
        raise FileNotFoundError(f"delta branch {clean_id} not found")

    _validate_export_paths(Path(source_dir), Path(output_dir))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    adapter_sd = load_file(adapter_path)
    muted_set = set(meta.get("muted_keys") or [])

    shards = sorted(p for p in Path(source_dir).glob("*.safetensors") if p.is_file() and not p.is_symlink())
    if not shards:
        raise ValueError("source checkpoint contains no .safetensors files")

    parent_dir = Path(output_dir).parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = parent_dir / f".tmp-delta-merge-{secrets.token_hex(4)}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged_count = 0
    written_files: list[str] = []

    try:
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
                    if key in muted_set:
                        out_tensors[key] = torch.zeros_like(tensor)
                        merged_count += 1
                        continue
                    prefix = _peft_base_prefix(key)
                    la = adapter_sd.get(f"{prefix}.lora_A.weight")
                    lb = adapter_sd.get(f"{prefix}.lora_B.weight")
                    d1 = adapter_sd.get(f"diff.{key}")
                    if la is not None and lb is not None and tensor.ndim == 2:
                        delta = (lb.float() @ la.float()).to(device=tensor.device)
                        out_tensors[key] = (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()
                        merged_count += 1
                    elif d1 is not None:
                        out_tensors[key] = (tensor.float() + d1.float()).to(dtype=tensor.dtype).contiguous()
                        merged_count += 1
                    else:
                        out_tensors[key] = tensor
            save_file(out_tensors, tmp_dir / shard.name, metadata=sf_meta)
            written_files.append(shard.name)
            del out_tensors
            gc.collect()

        (tmp_dir / "rexdbg_merged_from_delta.json").write_bytes(canonical_dumps(meta).encode("utf-8"))
        written_files.append("rexdbg_merged_from_delta.json")
        inspect_hf_checkpoint(tmp_dir)

        dst = Path(output_dir)
        if dst.exists():
            for child in list(tmp_dir.iterdir()):
                shutil.move(str(child), str(dst / child.name))
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            tmp_dir.replace(dst)

        return {
            "branch_id": clean_id,
            "export_dir": str(dst.resolve()),
            "files": sorted(written_files),
            "merged_tensors": merged_count,
            "shards": len(shards),
        }
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def delete_delta_branch(workspace: Path, branch_id: str) -> bool:
    clean_id = validate_delta_branch_id(branch_id)
    bdir = delta_branches_root(workspace) / clean_id
    if not bdir.is_dir():
        return False
    shutil.rmtree(bdir, ignore_errors=True)
    return True


def mount_delta_branch_hooks(adapter: Any, workspace: Path, branch_id: str) -> tuple[list[Any], dict[str, Any]]:
    """Mount a saved LoRA delta branch (`ldb-*`) non-destructively onto an adapter via removable forward hooks."""
    clean_id = validate_delta_branch_id(branch_id)
    bdir = delta_branches_root(workspace) / clean_id
    meta_path = bdir / "rexdbg_branch.json"
    adapter_path = bdir / "adapter_model.safetensors"
    if not meta_path.is_file() or not adapter_path.is_file():
        raise FileNotFoundError(f"delta branch {clean_id} not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sd = load_file(adapter_path)
    muted_set = set(meta.get("muted_keys") or [])
    model = adapter.model
    handles: list[Any] = []
    mounted_count = 0

    for mod_name, mod in model.named_modules():
        weight_key = f"{mod_name}.weight" if mod_name else "weight"
        if weight_key in muted_set:
            def _mute_h(_m, _i, out):
                if isinstance(out, tuple):
                    return (torch.zeros_like(out[0]), *out[1:])
                return torch.zeros_like(out)
            handles.append(mod.register_forward_hook(_mute_h))
            mounted_count += 1
            continue

        prefix = _peft_base_prefix(weight_key)
        la = sd.get(f"{prefix}.lora_A.weight")
        lb = sd.get(f"{prefix}.lora_B.weight")
        if la is not None and lb is not None:
            if isinstance(mod, torch.nn.Embedding):
                def _emb_lora_h(_m, inp, out, a_w=la.detach().float(), b_w=lb.detach().float()):
                    idx = inp[0].long()
                    delta_w = (b_w.to(device=idx.device) @ a_w.to(device=idx.device)).to(dtype=out.dtype)
                    return out + torch.nn.functional.embedding(idx, delta_w)
                handles.append(mod.register_forward_hook(_emb_lora_h))
                mounted_count += 1
            else:
                def _lora_h(_m, inp, out, a_w=la.detach().float(), b_w=lb.detach().float()):
                    x = inp[0]
                    is_tup = isinstance(out, tuple)
                    base_out = out[0] if is_tup else out
                    if not torch.is_floating_point(x):
                        return out
                    a_d = a_w.to(device=x.device, dtype=torch.float32)
                    b_d = b_w.to(device=x.device, dtype=torch.float32)
                    if x.shape[-1] == a_d.shape[1]:
                        delta_out = (x.float() @ a_d.T) @ b_d.T
                    elif x.shape[-1] == b_d.shape[0]:
                        # GPT-2 Conv1D transposed layout [in, out]
                        delta_out = (x.float() @ b_d) @ a_d
                    else:
                        return out
                    patched = (base_out.float() + delta_out).to(dtype=base_out.dtype)
                    return (patched, *out[1:]) if is_tup else patched
                handles.append(mod.register_forward_hook(_lora_h))
                mounted_count += 1

    return handles, {
        "branch_id": clean_id,
        "mounted_hooks": mounted_count,
        "name": meta.get("name", clean_id),
        "rank": meta.get("rank", 0),
    }
