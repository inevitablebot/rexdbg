"""Checkpoint weight diffs and aligned execution run comparisons."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from rexdbg.checkpoints import inspect_checkpoint, model_id


def _tensor_group(name: str) -> str:
    if name.startswith("blocks."):
        parts = name.split(".")
        if len(parts) >= 2:
            return f"blocks.{parts[1]}"
    if name.startswith("model.layers."):
        parts = name.split(".")
        if len(parts) >= 3:
            return f"blocks.{parts[2]}"
    if name.startswith("transformer.h."):
        parts = name.split(".")
        if len(parts) >= 3:
            return f"blocks.{parts[2]}"
    if name.startswith(("tok_emb", "model.embed_tokens", "transformer.wte")):
        return "tok_emb"
    if name.startswith(("pos_emb", "transformer.wpe")):
        return "pos_emb"
    if name.startswith(("final_norm", "model.norm", "transformer.ln_f")):
        return "final_norm"
    if name.startswith(("output_head", "head", "lm_head")):
        return "head"
    return "other"


def _build_tensor_shard_map(directory: Path) -> dict[str, Path]:
    """Map tensor key -> safetensors shard path for single-file and sharded checkpoints."""
    directory = Path(directory)
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file() and not index_path.is_symlink():
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = raw.get("weight_map")
        if isinstance(weight_map, dict) and weight_map:
            mapping: dict[str, Path] = {}
            for key, shard_name in weight_map.items():
                shard_path = directory / str(shard_name)
                if shard_path.is_symlink() or not shard_path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError(f"shard escapes checkpoint directory: {shard_name}")
                mapping[str(key)] = shard_path
            return mapping

    single = directory / "model.safetensors"
    shards = [single] if single.is_file() else sorted(
        p for p in directory.glob("*.safetensors") if p.is_file() and not p.is_symlink()
    )
    mapping = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                mapping[str(key)] = shard
    return mapping


def compare_checkpoints(parent_dir: Path, reference_dir: Path) -> dict[str, Any]:
    """Compare two single-file or sharded SafeTensors checkpoints one tensor at a time."""
    parent_manifest = inspect_checkpoint(parent_dir)
    reference_manifest = inspect_checkpoint(reference_dir)
    parent_id = model_id(parent_manifest)
    reference_id = model_id(reference_manifest)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    shape_changed: list[dict[str, Any]] = []
    dtype_changed: list[dict[str, Any]] = []
    tensors: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}

    total_sq_diff = 0.0
    total_sq_parent = 0.0
    changed_count = 0

    parent_map = _build_tensor_shard_map(parent_dir)
    ref_map = _build_tensor_shard_map(reference_dir)
    parent_keys = set(parent_map.keys())
    ref_keys = set(ref_map.keys())

    with ExitStack() as stack:
        opened: dict[Path, Any] = {}

        def _get_tensor(shard_path: Path, key: str) -> torch.Tensor:
            sf = opened.get(shard_path)
            if sf is None:
                sf = stack.enter_context(safe_open(shard_path, framework="pt", device="cpu"))
                opened[shard_path] = sf
            return sf.get_tensor(key)

        for name in sorted(ref_keys - parent_keys):
            t = _get_tensor(ref_map[name], name)
            added.append({"dtype": str(t.dtype).removeprefix("torch."), "name": name, "shape": list(t.shape)})
        for name in sorted(parent_keys - ref_keys):
            t = _get_tensor(parent_map[name], name)
            removed.append({"dtype": str(t.dtype).removeprefix("torch."), "name": name, "shape": list(t.shape)})

        for name in sorted(parent_keys & ref_keys):
            a = _get_tensor(parent_map[name], name)
            b = _get_tensor(ref_map[name], name)
            a_dtype = str(a.dtype).removeprefix("torch.")
            b_dtype = str(b.dtype).removeprefix("torch.")
            if tuple(a.shape) != tuple(b.shape):
                shape_changed.append(
                    {
                        "name": name,
                        "parent_dtype": a_dtype,
                        "parent_shape": list(a.shape),
                        "reference_dtype": b_dtype,
                        "reference_shape": list(b.shape),
                    }
                )
                continue
            if a.dtype != b.dtype:
                dtype_changed.append(
                    {
                        "name": name,
                        "parent_dtype": a_dtype,
                        "reference_dtype": b_dtype,
                        "shape": list(a.shape),
                    }
                )
                continue

            af = a.detach().float().contiguous().view(-1)
            bf = b.detach().float().contiguous().view(-1)
            parent_norm = float(torch.linalg.vector_norm(af).item())
            reference_norm = float(torch.linalg.vector_norm(bf).item())
            diff = bf - af
            l2_distance = float(torch.linalg.vector_norm(diff).item())
            max_abs_diff = float(diff.abs().max().item()) if diff.numel() else 0.0
            zero_norm_parent = parent_norm == 0.0
            relative_l2 = l2_distance / max(parent_norm, 1e-12)
            changed = max_abs_diff > 0.0
            if changed:
                changed_count += 1
            total_sq_diff += l2_distance * l2_distance
            total_sq_parent += parent_norm * parent_norm

            row = {
                "changed": changed,
                "dtype": a_dtype,
                "group": _tensor_group(name),
                "l2_distance": l2_distance,
                "max_abs_diff": max_abs_diff,
                "name": name,
                "parent_norm": parent_norm,
                "reference_norm": reference_norm,
                "relative_l2": relative_l2,
                "shape": list(a.shape),
                "zero_norm_parent": zero_norm_parent,
            }
            tensors.append(row)
            grp = groups.setdefault(
                row["group"],
                {
                    "changed_count": 0,
                    "group": row["group"],
                    "max_abs_diff": 0.0,
                    "sq_diff": 0.0,
                    "sq_parent": 0.0,
                    "tensor_count": 0,
                },
            )
            grp["tensor_count"] += 1
            if changed:
                grp["changed_count"] += 1
            if max_abs_diff > grp["max_abs_diff"]:
                grp["max_abs_diff"] = max_abs_diff
            grp["sq_diff"] += l2_distance * l2_distance
            grp["sq_parent"] += parent_norm * parent_norm

    group_summary = []
    for grp in groups.values():
        p_norm = math.sqrt(grp["sq_parent"])
        d_norm = math.sqrt(grp["sq_diff"])
        group_summary.append(
            {
                "changed_count": grp["changed_count"],
                "group": grp["group"],
                "l2_distance": d_norm,
                "max_abs_diff": grp["max_abs_diff"],
                "parent_norm": p_norm,
                "relative_l2": d_norm / max(p_norm, 1e-12),
                "tensor_count": grp["tensor_count"],
                "zero_norm_parent": p_norm == 0.0,
            }
        )

    total_parent_norm = math.sqrt(total_sq_parent)
    total_l2 = math.sqrt(total_sq_diff)
    return {
        "added": added,
        "changed_count": changed_count,
        "comparable_count": len(tensors),
        "dtype_changed": dtype_changed,
        "groups": group_summary,
        "parent_id": parent_id,
        "reference_id": reference_id,
        "removed": removed,
        "shape_changed": shape_changed,
        "tensors": tensors,
        "total_l2_distance": total_l2,
        "total_relative_l2": total_l2 / max(total_parent_norm, 1e-12),
    }


def _extract_position_vector(tensor: torch.Tensor, node: str, position: int) -> torch.Tensor:
    data = tensor.detach().float().cpu()
    if node.endswith(".probs"):
        if data.ndim != 4 or position < 0 or position >= data.shape[2]:
            raise ValueError("incompatible attention tensor position")
        return data[0, :, position, :].contiguous().view(-1)
    if data.ndim >= 3:
        if position < 0 or position >= data.shape[1]:
            raise ValueError("incompatible tensor position")
        return data[0, position, :].contiguous().view(-1)
    return data.contiguous().view(-1)


def _load_snapshot_tensor(workspace: Path, relpath: str) -> torch.Tensor:
    with safe_open(workspace / relpath, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        if not keys:
            raise ValueError("empty snapshot")
        return sf.get_tensor(keys[0])


def _token_ids_for_run(
    workspace: Path,
    model_relpath: str,
    prompt: str,
    prompt_mode: str = "auto",
) -> tuple[str, list[int], list[str]]:
    model_dir = workspace / model_relpath
    manifest_path = model_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        arch = manifest.get("architecture", "unknown")
    else:
        manifest = inspect_checkpoint(model_dir)
        arch = manifest.get("architecture", "unknown")
    if str(arch).startswith("hf-"):
        from transformers import AutoTokenizer

        from rexdbg.models.hf_causal import tokenize_hf_prompt

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        ids, _, _ = tokenize_hf_prompt(tok, prompt, prompt_mode=prompt_mode)
        pieces = [str(tok.decode([i])) for i in ids]
        return str(arch), ids, pieces

    raw_vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    if isinstance(raw_vocab, dict) and "tokens" in raw_vocab and isinstance(raw_vocab["tokens"], list):
        to_id = {tok: idx for idx, tok in enumerate(raw_vocab["tokens"])}
    else:
        to_id = {str(k): int(v) for k, v in raw_vocab.items()}
    pieces = prompt.strip().split()
    ids = [to_id[p] for p in pieces if p in to_id]
    if len(ids) != len(pieces):
        ids = []
    return str(arch), ids, pieces


def compare_runs(
    workspace: Path,
    base_run: dict[str, Any],
    target_run: dict[str, Any],
    base_model_relpath: str,
    target_model_relpath: str,
    base_events: list[dict[str, Any]],
    target_events: list[dict[str, Any]],
    base_snapshots: dict[int, dict[str, Any]],
    target_snapshots: dict[int, dict[str, Any]],
    position: int | None = None,
) -> dict[str, Any]:
    """Align two runs by architecture, token IDs, node ID, and position."""
    base_req = json.loads(base_run["request"])
    target_req = json.loads(target_run["request"])
    base_res = json.loads(base_run["result"]) if base_run.get("result") else None
    target_res = json.loads(target_run["result"]) if target_run.get("result") else None

    base_arch, base_ids, base_pieces = _token_ids_for_run(
        workspace,
        base_model_relpath,
        base_req["prompt"],
        prompt_mode=str(base_req.get("prompt_mode") or "auto"),
    )
    target_arch, target_ids, target_pieces = _token_ids_for_run(
        workspace,
        target_model_relpath,
        target_req["prompt"],
        prompt_mode=str(target_req.get("prompt_mode") or "auto"),
    )

    behaviour = {
        "base": {
            "branch_id": base_req.get("branch_id"),
            "disabled_nodes": list(base_req.get("disabled_nodes") or []),
            "model_id": base_run["model"],
            "prompt": base_req["prompt"],
            "result": base_res,
            "run_id": base_run["id"],
            "state": base_run["state"],
        },
        "target": {
            "branch_id": target_req.get("branch_id"),
            "disabled_nodes": list(target_req.get("disabled_nodes") or []),
            "model_id": target_run["model"],
            "prompt": target_req["prompt"],
            "result": target_res,
            "run_id": target_run["id"],
            "state": target_run["state"],
        },
    }

    if base_arch != target_arch:
        return {
            "aligned": False,
            "alignment_error": "ARCHITECTURE_MISMATCH",
            "alignment_reason": f"Model architectures differ ({base_arch} vs {target_arch}).",
            "base_tokens": base_pieces,
            "behaviour": behaviour,
            "earliest_divergence": None,
            "nodes": [],
            "target_tokens": target_pieces,
        }

    if not base_ids or base_ids != target_ids:
        return {
            "aligned": False,
            "alignment_error": "TOKEN_MISMATCH",
            "alignment_reason": "Token IDs do not match; numeric activation alignment is disabled.",
            "base_token_ids": base_ids,
            "base_tokens": base_pieces,
            "behaviour": behaviour,
            "earliest_divergence": None,
            "nodes": [],
            "target_token_ids": target_ids,
            "target_tokens": target_pieces,
        }

    chosen_pos = len(base_ids) - 1 if position is None else position
    if chosen_pos < 0 or chosen_pos >= len(base_ids):
        return {
            "aligned": False,
            "alignment_error": "POSITION_OUT_OF_RANGE",
            "alignment_reason": f"Position {chosen_pos} is outside the {len(base_ids)}-token sequence.",
            "base_token_ids": base_ids,
            "base_tokens": base_pieces,
            "behaviour": behaviour,
            "earliest_divergence": None,
            "nodes": [],
            "target_token_ids": target_ids,
            "target_tokens": target_pieces,
        }

    base_by_node: dict[str, dict[str, Any]] = {}
    base_order: list[str] = []
    for ev in base_events:
        if ev["kind"] == "boundary":
            payload = json.loads(ev["payload"]) if isinstance(ev["payload"], str) else ev["payload"]
            node = payload["node"]
            base_order.append(node)
            base_by_node[node] = {"seq": ev["seq"], "payload": payload}

    target_by_node: dict[str, dict[str, Any]] = {}
    for ev in target_events:
        if ev["kind"] == "boundary":
            payload = json.loads(ev["payload"]) if isinstance(ev["payload"], str) else ev["payload"]
            target_by_node[payload["node"]] = {"seq": ev["seq"], "payload": payload}

    # Also map paused snapshot if boundary itself did not store one
    base_pause_snaps = {}
    for ev in base_events:
        if ev["kind"] == "paused" and ev["seq"] in base_snapshots:
            payload = json.loads(ev["payload"]) if isinstance(ev["payload"], str) else ev["payload"]
            base_pause_snaps[payload["node"]] = base_snapshots[ev["seq"]]
    target_pause_snaps = {}
    for ev in target_events:
        if ev["kind"] == "paused" and ev["seq"] in target_snapshots:
            payload = json.loads(ev["payload"]) if isinstance(ev["payload"], str) else ev["payload"]
            target_pause_snaps[payload["node"]] = target_snapshots[ev["seq"]]

    nodes_out: list[dict[str, Any]] = []
    earliest_divergence: dict[str, Any] | None = None

    for idx, node in enumerate(base_order):
        b_item = base_by_node[node]
        t_item = target_by_node.get(node)
        if t_item is None:
            continue
        b_stats = b_item["payload"]["stats"]
        t_stats = t_item["payload"]["stats"]
        b_l2 = b_stats.get("l2")
        t_l2 = t_stats.get("l2")
        l2_summary_delta = (t_l2 - b_l2) if (b_l2 is not None and t_l2 is not None) else None

        snap_a = base_snapshots.get(b_item["seq"]) or base_pause_snaps.get(node)
        snap_b = target_snapshots.get(t_item["seq"]) or target_pause_snaps.get(node)

        tensor_diff = None
        cosine_similarity: float | None = None
        cosine_reason: str | None = None
        l2_distance: float | None = None
        max_abs_diff: float | None = None
        relative_l2: float | None = None

        if snap_a is not None and snap_b is not None:
            ta = _load_snapshot_tensor(workspace, snap_a["relpath"])
            tb = _load_snapshot_tensor(workspace, snap_b["relpath"])
            if tuple(ta.shape) == tuple(tb.shape):
                va = _extract_position_vector(ta, node, chosen_pos)
                vb = _extract_position_vector(tb, node, chosen_pos)
                if not torch.isfinite(va).all() or not torch.isfinite(vb).all():
                    cosine_reason = "NONFINITE"
                else:
                    na = float(torch.linalg.vector_norm(va).item())
                    nb = float(torch.linalg.vector_norm(vb).item())
                    diff = vb - va
                    l2_distance = float(torch.linalg.vector_norm(diff).item())
                    max_abs_diff = float(diff.abs().max().item()) if diff.numel() else 0.0
                    relative_l2 = l2_distance / max(na, 1e-12)
                    if na == 0.0 or nb == 0.0:
                        cosine_reason = "ZERO_NORM"
                    else:
                        cosine_similarity = float(torch.dot(va, vb).item() / (na * nb))
                    tensor_diff = {
                        "base_norm": na,
                        "cosine_similarity": cosine_similarity,
                        "cosine_undefined_reason": cosine_reason,
                        "l2_distance": l2_distance,
                        "max_abs_diff": max_abs_diff,
                        "relative_l2": relative_l2,
                        "target_norm": nb,
                    }
            else:
                cosine_reason = "SHAPE_MISMATCH"

        diverged = False
        if max_abs_diff is not None and max_abs_diff > 1e-6:
            diverged = True
        elif l2_summary_delta is not None and abs(l2_summary_delta) > 1e-5:
            diverged = True

        if diverged and earliest_divergence is None:
            earliest_divergence = {
                "index": idx,
                "l2_distance": l2_distance,
                "l2_summary_delta": l2_summary_delta,
                "max_abs_diff": max_abs_diff,
                "node": node,
            }

        nodes_out.append(
            {
                "base_estimate": b_item["payload"].get("estimate"),
                "base_stats": b_stats,
                "diverged": diverged,
                "index": idx,
                "l2_summary_delta": l2_summary_delta,
                "node": node,
                "target_estimate": t_item["payload"].get("estimate"),
                "target_stats": t_stats,
                "tensor_diff": tensor_diff,
            }
        )

    return {
        "aligned": True,
        "alignment_error": None,
        "alignment_reason": None,
        "base_token_ids": base_ids,
        "base_tokens": base_pieces,
        "behaviour": behaviour,
        "earliest_divergence": earliest_divergence,
        "nodes": nodes_out,
        "position": chosen_pos,
        "target_token_ids": target_ids,
        "target_tokens": target_pieces,
    }
