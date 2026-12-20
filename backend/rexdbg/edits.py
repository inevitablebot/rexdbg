"""Branch operations: validation, restoration, substitution, and lineage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from rexdbg.models.archive import ArchiveConfig


def compute_tensor_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute deterministic hash over sorted tensor names, shapes, dtypes, and bytes."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name].detach().cpu().contiguous()
        hasher.update(len(name).to_bytes(4, "little"))
        hasher.update(name.encode("ascii"))
        dtype_str = str(tensor.dtype).removeprefix("torch.")
        hasher.update(len(dtype_str).to_bytes(4, "little"))
        hasher.update(dtype_str.encode("ascii"))
        shape = list(tensor.shape)
        hasher.update(len(shape).to_bytes(4, "little"))
        for dim in shape:
            hasher.update(dim.to_bytes(8, "little"))
        hasher.update(tensor.numel().to_bytes(8, "little"))
        hasher.update(tensor.numpy().astype("<f4", copy=False).tobytes())
    return hasher.hexdigest()


def shares_lineage(parent_manifest: dict, reference_manifest: dict, parent_id: str, reference_id: str) -> bool:
    if parent_id == reference_id:
        return True
    if parent_manifest.get("parent") == reference_id:
        return True
    if reference_manifest.get("parent") == parent_id:
        return True
    p_parent = parent_manifest.get("parent")
    r_parent = reference_manifest.get("parent")
    return bool(p_parent) and p_parent == r_parent


def _load_manifest_and_config(model_dir: Path) -> tuple[dict[str, Any], ArchiveConfig, dict[str, int]]:
    manifest_path = model_dir / "manifest.json"
    config_path = model_dir / "config.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = ArchiveConfig(**manifest["config"])
    elif config_path.is_file():
        cfg_dict = json.loads(config_path.read_text(encoding="utf-8"))
        config = ArchiveConfig(**cfg_dict)
        manifest = {"architecture": "archive-v1", "config": cfg_dict, "parent": None}
    else:
        raise ValueError(f"Missing manifest.json or config.json in {model_dir}")

    raw_vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    if isinstance(raw_vocab, dict) and "tokens" in raw_vocab and isinstance(raw_vocab["tokens"], list):
        vocab = {str(tok): idx for idx, tok in enumerate(raw_vocab["tokens"])}
    else:
        vocab = {str(k): int(v) for k, v in raw_vocab.items()}
    return manifest, config, vocab


def validate_pair(parent_id: str, reference_id: str, store, workspace: Path) -> tuple[dict, dict]:
    """Verify two checkpoints are compatible and share lineage. Returns (parent_sd, reference_sd)."""
    parent_info = store.get_model(parent_id)
    reference_info = store.get_model(reference_id)
    if not parent_info or not reference_info:
        raise ValueError("Model not found")

    parent_path = Path(workspace) / parent_info["relpath"]
    reference_path = Path(workspace) / reference_info["relpath"]

    p_manifest, p_config, p_vocab = _load_manifest_and_config(parent_path)
    r_manifest, r_config, r_vocab = _load_manifest_and_config(reference_path)

    if p_manifest.get("architecture") != "archive-v1" or r_manifest.get("architecture") != "archive-v1":
        raise ValueError("Editing is limited to archive-v1")
    if p_config.__dict__ != r_config.__dict__:
        raise ValueError("Model configs differ")
    if p_vocab != r_vocab:
        raise ValueError("Vocabularies differ")
    if not shares_lineage(p_manifest, r_manifest, parent_id, reference_id):
        raise ValueError("Checkpoints do not share a training lineage")

    parent_sd = load_file(parent_path / "model.safetensors")
    reference_sd = load_file(reference_path / "model.safetensors")

    if set(parent_sd.keys()) != set(reference_sd.keys()):
        raise ValueError("Tensor keys differ between parent and reference")

    for name in parent_sd:
        p, r = parent_sd[name], reference_sd[name]
        if p.shape != r.shape:
            raise ValueError(f"Shape mismatch for {name}: {p.shape} vs {r.shape}")
        if p.dtype != r.dtype:
            raise ValueError(f"Dtype mismatch for {name}: {p.dtype} vs {r.dtype}")
        if p.dtype != torch.float32:
            raise ValueError(f"Only float32 supported, got {p.dtype} for {name}")
        if not torch.isfinite(p).all() or not torch.isfinite(r).all():
            raise ValueError(f"Non-finite values in {name}")

    return parent_sd, reference_sd


def restore_archive(
    parent_sd: dict[str, torch.Tensor],
    reference_sd: dict[str, torch.Tensor],
    block: int | None,
    alpha: float,
) -> dict[str, torch.Tensor]:
    """
    Restore parameters from reference into parent.
    block=None with alpha=1 means full restoration (archive_full).
    block=int with alpha in [0,1] means partial block restoration (archive_restore).
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if set(parent_sd.keys()) != set(reference_sd.keys()):
        raise ValueError("Tensor keys differ")

    result: dict[str, torch.Tensor] = {}
    if block is None:
        if alpha != 1.0:
            raise ValueError("alpha must be 1 for full restoration")
        for name in parent_sd:
            t = reference_sd[name].detach().cpu().contiguous().clone()
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError(f"Invalid tensor {name}")
            result[name] = t
        return result

    prefix = f"blocks.{block}."
    block_keys = [k for k in parent_sd if k.startswith(prefix)]
    if not block_keys:
        raise ValueError(f"Unknown block index: {block}")

    with torch.no_grad():
        for name in parent_sd:
            a = parent_sd[name].detach().cpu().contiguous()
            b = reference_sd[name].detach().cpu().contiguous()
            if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != torch.float32:
                raise ValueError(f"Incompatible tensor {name}")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"Non-finite input in {name}")
            if name.startswith(prefix) and alpha > 0:
                if alpha == 1.0:
                    val = b.clone()
                else:
                    val = a + float(alpha) * (b - a)
            else:
                val = a.clone()
            if not torch.isfinite(val).all():
                raise ValueError(f"Non-finite output in {name}")
            result[name] = val.contiguous()
    return result


def substitute_activation(parent_adapter, reference_adapter, block: int, prompt: str, seed: int) -> torch.Tensor:
    """
    Temporary activation substitution: run reference, capture block output at last position,
    replay parent with that vector substituted.
    """
    torch.manual_seed(seed)
    ids = parent_adapter.encode(prompt)
    ref_captured: dict[str, torch.Tensor] = {}

    def ref_visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
        if node_id == f"blocks.{block}.out":
            ref_captured[node_id] = tensor.detach().clone()
        return tensor

    try:
        reference_adapter.forward(ids, ref_visit)
        if f"blocks.{block}.out" not in ref_captured:
            raise ValueError(f"Block {block}.out not captured from reference")

        last_pos_vector = ref_captured[f"blocks.{block}.out"][:, -1:, :].clone()

        def parent_visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
            if node_id == f"blocks.{block}.out":
                modified = tensor.clone()
                modified[:, -1:, :] = last_pos_vector.to(device=tensor.device, dtype=tensor.dtype)
                return modified
            return tensor

        return parent_adapter.forward(ids, parent_visit)
    finally:
        ref_captured.clear()


def compute_diff_summary(
    parent_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
) -> dict[str, Any]:
    tensor_diffs: dict[str, dict[str, float]] = {}
    sq_total = 0.0
    changed_count = 0
    for name in sorted(parent_sd):
        a = parent_sd[name].detach().float().cpu()
        b = new_sd[name].detach().float().cpu()
        delta = b - a
        max_abs = float(delta.abs().max().item()) if delta.numel() else 0.0
        delta_norm = float(torch.linalg.vector_norm(delta).item())
        if max_abs > 0.0:
            changed_count += 1
            sq_total += delta_norm * delta_norm
            tensor_diffs[name] = {
                "delta_norm": delta_norm,
                "max_abs_diff": max_abs,
                "new_norm": float(torch.linalg.vector_norm(b).item()),
                "parent_norm": float(torch.linalg.vector_norm(a).item()),
            }
    return {
        "changed_tensors": changed_count,
        "tensor_diffs": tensor_diffs,
        "total_delta_norm": float(sq_total ** 0.5),
    }


def build_branch(
    checkpoint_dir: Path,
    parent_id: str,
    reference_id: str,
    operation: str,
    block: int | None,
    alpha: float,
    store,
    workspace: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build a branch state dict and diff summary."""
    parent_sd, reference_sd = validate_pair(parent_id, reference_id, store, workspace)
    if operation == "archive_full":
        new_sd = restore_archive(parent_sd, reference_sd, None, 1.0)
    elif operation == "archive_restore":
        new_sd = restore_archive(parent_sd, reference_sd, block, alpha)
    elif operation == "archive_substitute":
        raise ValueError("archive_substitute does not produce a persistent checkpoint")
    else:
        raise ValueError(f"Unknown operation: {operation}")
    diff_info = compute_diff_summary(parent_sd, new_sd)
    return new_sd, diff_info


def _safe_clone_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    seen: set[int] = set()
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu().contiguous()
        ptr = t.data_ptr()
        if ptr in seen:
            t = t.clone()
        else:
            seen.add(ptr)
        out[k] = t
    return out


def save_branch(
    checkpoint_dir: Path,
    new_sd: dict[str, torch.Tensor],
    config: ArchiveConfig,
    vocab: dict[str, int],
) -> Path:
    """Save staged checkpoint atomically."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_dir / "model.safetensors.tmp"
    final_path = checkpoint_dir / "model.safetensors"
    save_file(_safe_clone_dict(new_sd), tmp_path)
    tmp_path.replace(final_path)
    (checkpoint_dir / "config.json").write_text(json.dumps(config.__dict__, indent=2), encoding="utf-8")
    (checkpoint_dir / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    return checkpoint_dir


def compute_model_digest(checkpoint_dir: Path) -> str:
    """Compute SHA-256 digest for model.safetensors."""
    model_path = Path(checkpoint_dir) / "model.safetensors"
    return hashlib.sha256(model_path.read_bytes()).hexdigest()
