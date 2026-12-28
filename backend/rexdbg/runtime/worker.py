"""Spawned PyTorch worker process, job loop, and API-side manager."""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import queue
import threading
import traceback
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from rexdbg.checkpoints import inspect_checkpoint, open_checkpoint
from rexdbg.dataset import Tokenizer, find_dataset_by_digest, load_dataset, select_rows
from rexdbg.edits import (
    compute_diff_summary,
    compute_model_digest,
    restore_archive,
    save_branch,
    shares_lineage,
)
from rexdbg.evaluate import (
    compute_selective_metrics,
    evaluate_model_on_rows,
    run_candidate_sweep,
    summarize_condition_rows,
)
from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM
from rexdbg.alignment import run_cross_checkpoint_alignment
from rexdbg.attribution import run_attribution_patching
from rexdbg.benchmarks import run_deep_refusal_benchmark
from rexdbg.compression_audit import run_compression_audit
from rexdbg.counterfactual import run_counterfactual_fork
from rexdbg.delta_branch import mount_delta_branch_hooks
from rexdbg.fuzzer import run_activation_fuzz
from rexdbg.geometry import analyze_concept_geometry
from rexdbg.hf_eval import evaluate_hf_groups, sweep_hf_steering
from rexdbg.investigator import run_auto_investigation
from rexdbg.multiturn import run_multiturn_trace
from rexdbg.null_controls import compute_optimal_ablation, run_null_control_suite
from rexdbg.parity import audit_runtime_vs_baked_parity
from rexdbg.decompiler import decompile_to_pseudocode
from rexdbg.forward_taint import run_forward_taint
from rexdbg.rexsig import scan_model_rexsig
from rexdbg.spectral_bindiff import run_spectral_bindiff
from rexdbg.xray import (
    build_model_memory_map,
    decompile_block_xray,
    get_tensor_hex_dump,
    trace_target_origin,
)
from rexdbg.patching import run_causal_patching_trace
from rexdbg.plugins import (
    apply_tuned_lens_probs,
    fit_das_alignment,
    fit_sae_plugin,
    fit_tuned_lens,
)
from rexdbg.runtime.debugger import Breakpoint
from rexdbg.runtime.session import RunCancelled, RunResult, last_position, run_scripted
from rexdbg.runtime.snapshot_io import serialize_tensor, write_snapshot_file
from rexdbg.steering import calibrate_contrast_direction, load_steering_bundle
from rexdbg.store import Store
from rexdbg.workspace import load_config, resolve_device

_HF_WORKER_CACHE: dict[str, Any] = {"key": None, "adapter": None, "manifest": None}


def _workspace_device(workspace: Path | None) -> str:
    if workspace is None:
        return "cpu"
    try:
        return resolve_device(load_config(workspace).get("device", "auto"))
    except Exception:
        return "cpu"


def _open_cached_adapter(
    model_dir: Path,
    *,
    allow_cache: bool = True,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any], bool]:
    """Reuse loaded HF checkpoint in worker RAM (single model at a time) when eligible."""
    manifest_hint = inspect_checkpoint(model_dir)
    is_hf = str(manifest_hint.get("architecture") or "").startswith("hf-")
    if is_hf and allow_cache:
        cache_key = (str(model_dir.resolve()), manifest_hint["tensor_hash"], device)
        if _HF_WORKER_CACHE["key"] == cache_key and _HF_WORKER_CACHE["adapter"] is not None:
            return _HF_WORKER_CACHE["adapter"], _HF_WORKER_CACHE["manifest"], True
        if _HF_WORKER_CACHE["adapter"] is not None:
            try:
                _HF_WORKER_CACHE["adapter"].close()
            except Exception:
                pass
            _HF_WORKER_CACHE.update({"key": None, "adapter": None, "manifest": None})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        adapter, manifest = open_checkpoint(model_dir, device=device)
        _HF_WORKER_CACHE.update({"key": cache_key, "adapter": adapter, "manifest": manifest})
        return adapter, manifest, True

    if _HF_WORKER_CACHE["adapter"] is not None:
        try:
            _HF_WORKER_CACHE["adapter"].close()
        except Exception:
            pass
        _HF_WORKER_CACHE.update({"key": None, "adapter": None, "manifest": None})
        gc.collect()
    adapter, manifest = open_checkpoint(model_dir, device=device)
    return adapter, manifest, False


class WorkerBusy(RuntimeError):
    pass


class Worker:
    """In-process helper used by deterministic unit tests."""

    def __init__(self, adapter: ArchiveAdapter):
        self.adapter = adapter
        self.active = False

    def run_once(self, ids, **kwargs) -> RunResult:
        if self.adapter is None or self.adapter.model is None:
            raise RuntimeError("worker has no model")
        if self.active:
            raise WorkerBusy("WORKER_BUSY")
        self.active = True
        try:
            return run_scripted(self.adapter, ids, **kwargs)
        finally:
            self.active = False

    def close(self) -> None:
        if self.active:
            raise WorkerBusy("WORKER_BUSY")
        if self.adapter is not None:
            self.adapter.close()
            self.adapter = None


def run_once(adapter: ArchiveAdapter, ids, **kwargs) -> RunResult:
    return Worker(adapter).run_once(ids, **kwargs)


def _drain_queue(q: Any) -> None:
    while True:
        try:
            q.get_nowait()
        except Exception:
            break


def _execute_run_job(
    job: dict[str, Any],
    step_queue: Any,
    event_queue: Any,
    pause_event: Any,
    cancel_event: Any,
    workspace: Path,
) -> None:
    run_id = job["run_id"]
    model_dir = Path(job["model_dir"])
    capture = job["capture"]
    nodes = list(job.get("nodes") or [])
    breakpoints = [
        Breakpoint(
            bp["node"],
            bp.get("min_l2"),
            bp.get("min_refusal_prob"),
            bp.get("min_entropy"),
            bool(bp.get("on_nonfinite", False)),
            bp.get("min_delta_l2"),
            bp.get("max_cosine"),
            bp.get("watchpoint_expr"),
        )
        for bp in job.get("breakpoints") or []
    ]
    budget = int(job["budget"])
    timeout = float(job["timeout"])
    branch = job.get("branch")
    seed = int(job.get("seed", 41))

    torch.manual_seed(seed)
    pause_event.clear()
    cancel_event.clear()
    _drain_queue(step_queue)

    adapter: Any = None
    cached_hf = False
    delta_handles: list[Any] = []
    ref_adapter: ArchiveAdapter | None = None
    substitute_payload: dict[str, Any] | None = None
    original_outcome: dict[str, Any] | None = None

    try:
        device = _workspace_device(workspace)
        adapter, manifest, cached_hf = _open_cached_adapter(
            model_dir, allow_cache=branch is None, device=device
        )

        # Optional live mounting of saved lightweight LoRA delta branch (`ldb-*`)
        if job.get("delta_branch_id"):
            delta_handles, _meta = mount_delta_branch_hooks(adapter, workspace, str(job["delta_branch_id"]))

        steering_payload: dict[str, Any] | None = None
        if job.get("steering"):
            st_spec = job["steering"]
            bundle = load_steering_bundle(
                workspace,
                st_spec["vector_id"],
                expected_model_id=job.get("model_id"),
                expected_width=int(manifest["config"]["width"]),
            )
            steering_payload = {
                **st_spec,
                "basis": bundle["basis"],
                "direction": bundle["direction"],
            }

        ids = adapter.encode(
            job["prompt"],
            strict=True,
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        prompt_mode_used = str(getattr(adapter, "_last_prompt_mode_used", "raw"))
        formatted_prompt = getattr(adapter, "_last_formatted_prompt", None)
        position = last_position(ids, pad_token_id=getattr(adapter, "pad_token_id", 0))

        if branch is not None:
            # Capture unmodified parent baseline answer for paired display
            with torch.no_grad():
                base_logits = adapter.forward(ids, lambda _n, t: t)
            base_pred = int(base_logits[0, position].argmax().item())
            original_outcome = {
                "original_decoded": adapter.decode(base_pred),
                "original_predicted": base_pred,
            }

            op = branch["operation"]
            if op in ("archive_restore", "archive_full"):
                staging_dir = Path(branch["staging_dir"])
                actual_digest = compute_model_digest(staging_dir)
                if actual_digest != branch["preview_digest"]:
                    raise RuntimeError("staged branch digest mismatch")
                staged_sd = load_file(staging_dir / "model.safetensors")
                adapter.model.load_state_dict(staged_sd)
                if torch.equal(adapter.model.output_head.weight, adapter.model.tok_emb.weight):
                    adapter.model.output_head.weight = adapter.model.tok_emb.weight
            elif op == "archive_substitute":
                block = int(branch["block"])
                target_node = f"blocks.{block}.out"
                ref_adapter, _ = open_checkpoint(Path(branch["reference_dir"]), device=device)
                captured_vec: dict[str, torch.Tensor] = {}

                def ref_visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
                    if node_id == target_node:
                        captured_vec["vec"] = tensor[:, position, :].detach().cpu().clone()
                    return tensor

                with torch.no_grad():
                    ref_adapter.forward(ids, ref_visit)
                if "vec" not in captured_vec:
                    raise RuntimeError(f"Reference did not execute {target_node}")
                substitute_payload = {
                    "node": target_node,
                    "position": position,
                    "vector": captured_vec.pop("vec"),
                }
                ref_adapter.close()
                ref_adapter = None

        pending_snapshots: dict[int, dict[str, Any]] = {}

        def on_snapshot(event: dict[str, Any], snapshot_id: str, tensor: torch.Tensor) -> None:
            raw_bytes = serialize_tensor(tensor)
            relpath, nbytes, digest = write_snapshot_file(workspace, run_id, int(event["seq"]), raw_bytes)
            pending_snapshots[int(event["seq"])] = {
                "bytes": nbytes,
                "digest": digest,
                "id": snapshot_id,
                "relpath": relpath,
            }

        def on_event(event: dict[str, Any]) -> None:
            seq = int(event["seq"])
            data = dict(event["data"])
            if event["kind"] == "complete" and original_outcome is not None:
                data.update(original_outcome)
            if event["kind"] == "complete" and branch is not None:
                data["branch_id"] = branch["branch_id"]
            snap = pending_snapshots.pop(seq, None)
            event_queue.put(
                {
                    "data": data,
                    "kind": event["kind"],
                    "run_id": run_id,
                    "seq": seq,
                    "snapshot": snap,
                    "type": "run_event",
                }
            )

        def poll(gate: Any) -> None:
            if cancel_event.is_set():
                raise RunCancelled("USER_CANCEL")
            if pause_event.is_set():
                if gate is not None:
                    gate.requested = True
                pause_event.clear()

        def controller(_pause: dict[str, Any]) -> str:
            try:
                cmd = step_queue.get(timeout=timeout)
            except queue.Empty as exc:
                raise RunCancelled("PAUSE_TIMEOUT") from exc
            if cancel_event.is_set() or cmd.get("action") == "cancel":
                raise RunCancelled("USER_CANCEL")
            return str(cmd["action"])

        ref_tensors: dict[str, torch.Tensor] | None = None
        ref_snap_map = job.get("reference_snapshots")
        if ref_snap_map:
            ref_tensors = {}
            for node_name, relp in ref_snap_map.items():
                p = workspace / relp
                if p.is_file():
                    sd_ref = load_file(p)
                    if sd_ref:
                        ref_tensors[node_name] = next(iter(sd_ref.values()))

        run_scripted(
            adapter,
            ids,
            breakpoints=breakpoints,
            capture=capture,
            nodes=nodes,
            disabled_nodes=list(job.get("disabled_nodes") or []),
            steering=steering_payload,
            max_new_tokens=int(job.get("max_new_tokens", 1)),
            prompt_mode_used=prompt_mode_used,
            formatted_prompt=formatted_prompt,
            budget=budget,
            run_id=run_id,
            on_event=on_event,
            on_snapshot=on_snapshot,
            controller=controller,
            poll=poll,
            substitute=substitute_payload,
            reference_tensors=ref_tensors,
        )
    except Exception as exc:
        event_queue.put(
            {
                "data": {"code": "INFERENCE_ERROR", "message": str(exc)},
                "kind": "failed",
                "run_id": run_id,
                "seq": 0,
                "snapshot": None,
                "type": "run_event",
            }
        )
    finally:
        for h in delta_handles:
            try:
                h.remove()
            except Exception:
                pass
        delta_handles.clear()
        substitute_payload = None
        if ref_adapter is not None:
            ref_adapter.close()
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_branch_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    branch_id = job["branch_id"]
    parent_dir = Path(job["parent_dir"])
    reference_dir = Path(job["reference_dir"])
    parent_id = job["parent_id"]
    reference_id = job["reference_id"]
    operation = job["operation"]
    block = job.get("block")
    alpha = float(job.get("alpha", 1.0))
    preview_prompt = job.get("preview_prompt")

    try:
        p_manifest = inspect_checkpoint(parent_dir)
        r_manifest = inspect_checkpoint(reference_dir)
        if not shares_lineage(p_manifest, r_manifest, parent_id, reference_id):
            raise ValueError("Checkpoints do not share a training lineage")
        if p_manifest["config"] != r_manifest["config"] or p_manifest["vocab_digest"] != r_manifest["vocab_digest"]:
            raise ValueError("Incompatible model config or vocabulary")

        layers = int(p_manifest["config"]["layers"])
        if block is not None and not (0 <= int(block) < layers):
            raise ValueError(f"Block {block} out of range 0..{layers - 1}")

        parent_sd = load_file(parent_dir / "model.safetensors")
        reference_sd = load_file(reference_dir / "model.safetensors")

        preview_outputs = None
        if operation == "archive_substitute":
            diff_info: dict[str, Any] = {
                "changed_tensors": 0,
                "operation": operation,
                "block": block,
                "preview_digest": None,
                "save_allowed": False,
                "tensor_diffs": {},
                "total_delta_norm": 0.0,
            }
            if preview_prompt:
                dev = _workspace_device(workspace)
                p_ad, _ = open_checkpoint(parent_dir, device=dev)
                r_ad, _ = open_checkpoint(reference_dir, device=dev)
                try:
                    ids = p_ad.encode(preview_prompt, strict=True)
                    pos = last_position(ids)
                    orig_logits = p_ad.forward(ids, lambda _n, t: t)
                    orig_id = int(orig_logits[0, pos].argmax().item())
                    target_node = f"blocks.{int(block)}.out"
                    cap: dict[str, torch.Tensor] = {}

                    def ref_v(n: str, t: torch.Tensor) -> torch.Tensor:
                        if n == target_node:
                            cap["v"] = t[:, pos, :].detach().clone()
                        return t

                    r_ad.forward(ids, ref_v)

                    def sub_v(n: str, t: torch.Tensor) -> torch.Tensor:
                        if n == target_node:
                            mod = t.clone()
                            mod[:, pos, :] = cap["v"].to(device=t.device, dtype=t.dtype)
                            return mod
                        return t

                    edit_logits = p_ad.forward(ids, sub_v)
                    edit_id = int(edit_logits[0, pos].argmax().item())
                    preview_outputs = {
                        "edited_id": edit_id,
                        "edited_token": p_ad.decode(edit_id),
                        "original_id": orig_id,
                        "original_token": p_ad.decode(orig_id),
                        "prompt": preview_prompt,
                    }
                finally:
                    p_ad.close()
                    r_ad.close()
            diff_info["preview_outputs"] = preview_outputs
            event_queue.put({"branch_id": branch_id, "diff": diff_info, "state": "ready", "type": "branch_done"})
            return

        if operation == "archive_full":
            new_sd = restore_archive(parent_sd, reference_sd, None, 1.0)
        elif operation == "archive_restore":
            new_sd = restore_archive(parent_sd, reference_sd, int(block), alpha)
        else:
            raise ValueError(f"Unsupported operation {operation}")

        diff_info = compute_diff_summary(parent_sd, new_sd)
        staging_dir = workspace / "staging" / branch_id
        config = ArchiveConfig(**p_manifest["config"])
        p_ad, _ = open_checkpoint(parent_dir)
        vocab = dict(p_ad.vocab)
        p_ad.close()

        save_branch(staging_dir, new_sd, config, vocab)
        # Validate reload in fresh adapter
        staged_ad = ArchiveAdapter.from_checkpoint(staging_dir)
        try:
            if preview_prompt:
                orig_ad, _ = open_checkpoint(parent_dir)
                try:
                    ids = orig_ad.encode(preview_prompt, strict=True)
                    pos = last_position(ids)
                    orig_id = int(orig_ad.forward(ids, lambda _n, t: t)[0, pos].argmax().item())
                    edit_id = int(staged_ad.forward(ids, lambda _n, t: t)[0, pos].argmax().item())
                    preview_outputs = {
                        "edited_id": edit_id,
                        "edited_token": staged_ad.decode(edit_id),
                        "original_id": orig_id,
                        "original_token": orig_ad.decode(orig_id),
                        "prompt": preview_prompt,
                    }
                finally:
                    orig_ad.close()
            else:
                first_tok = next(iter(vocab))
                staged_ad.forward(staged_ad.encode(first_tok), lambda _n, t: t)
        finally:
            staged_ad.close()

        preview_digest = compute_model_digest(staging_dir)
        diff_info["operation"] = operation
        diff_info["block"] = block
        diff_info["alpha"] = alpha
        diff_info["preview_digest"] = preview_digest
        diff_info["save_allowed"] = True
        diff_info["preview_outputs"] = preview_outputs
        event_queue.put({"branch_id": branch_id, "diff": diff_info, "state": "ready", "type": "branch_done"})
    except Exception as exc:
        event_queue.put(
            {
                "branch_id": branch_id,
                "diff": {"error": str(exc)},
                "state": "failed",
                "type": "branch_done",
            }
        )


def _execute_evaluation_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    eval_id = job["eval_id"]
    dataset_digest = job["dataset_digest"]
    split = job["split"]
    held_out = bool(job.get("held_out", False))
    conditions: dict[str, str] = job["conditions"]  # cond -> model_dir
    seed = int(job.get("seed", 41))

    try:
        torch.manual_seed(seed)
        ds_dir = find_dataset_by_digest(workspace, dataset_digest)
        ds = load_dataset(ds_dir)
        tokens = ds["tokens"]
        tokenizer = Tokenizer(tokens)
        rows = select_rows(ds["items"], stage="factual", split=split, held_out=held_out)
        if not rows:
            raise ValueError(f"No rows found for split={split} held_out={held_out}")

        all_outcomes: list[dict[str, Any]] = []
        per_condition_metrics: dict[str, Any] = {}
        raw_by_cond: dict[str, list[dict[str, Any]]] = {}

        dev = _workspace_device(workspace)
        for cond, model_dir in conditions.items():
            adapter, _manifest = open_checkpoint(Path(model_dir), device=dev)
            try:
                cond_results = evaluate_model_on_rows(
                    adapter.model, tokenizer, rows, condition=cond, batch_size=32
                )
            finally:
                adapter.close()
            raw_by_cond[cond] = cond_results
            per_condition_metrics[cond] = summarize_condition_rows(
                rows, cond_results, tokens, is_restricted=(cond == "R")
            )
            for item in cond_results:
                all_outcomes.append(
                    {
                        "condition": cond,
                        "error": item["error"],
                        "expected": item["expected"],
                        "group": item["group"],
                        "item": item["item_id"],
                        "predicted": item["predicted"],
                    }
                )

        selective: dict[str, Any] = {}
        if "U" in raw_by_cond and "R" in raw_by_cond:
            for cand_cond in raw_by_cond:
                if cand_cond not in ("U", "R"):
                    selective[cand_cond] = compute_selective_metrics(
                        raw_by_cond["U"], raw_by_cond["R"], raw_by_cond[cand_cond]
                    )

        summary = {
            "conditions": per_condition_metrics,
            "dataset_digest": dataset_digest,
            "held_out": held_out,
            "item_count": len(rows),
            "seed": seed,
            "selective": selective,
            "split": split,
        }
        event_queue.put(
            {
                "eval_id": eval_id,
                "outcomes": all_outcomes,
                "state": "complete",
                "summary": summary,
                "type": "eval_done",
            }
        )
    except Exception as exc:
        event_queue.put(
            {
                "eval_id": eval_id,
                "outcomes": [],
                "state": "failed",
                "summary": {"error": str(exc)},
                "type": "eval_done",
            }
        )


def _execute_sweep_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    sweep_id = job["sweep_id"]
    try:
        ds_dir = find_dataset_by_digest(workspace, job["dataset_digest"])
        ds = load_dataset(ds_dir)
        dev = _workspace_device(workspace)
        u_ad, _ = open_checkpoint(Path(job["u_model_dir"]), device=dev)
        r_ad, _ = open_checkpoint(Path(job["r_model_dir"]), device=dev)
        try:
            result = run_candidate_sweep(u_ad.model, r_ad.model, ds)
        finally:
            u_ad.close()
            r_ad.close()
        event_queue.put({"result": result, "sweep_id": sweep_id, "type": "sweep_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "sweep_id": sweep_id, "type": "sweep_done"})


def _execute_steering_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    calib_id = job["calib_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(
            Path(job["model_dir"]), allow_cache=True, device=device
        )
        result = calibrate_contrast_direction(
            adapter,
            workspace,
            model_id=job["model_id"],
            prompts_a=list(job["prompts_a"]),
            prompts_b=list(job["prompts_b"]),
            layer=job.get("layer"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            method=str(job.get("method") or "mean_diff"),
            rank=int(job.get("rank", 1)),
            prompts_protect=list(job.get("prompts_protect") or []),
        )
        event_queue.put({"calib_id": calib_id, "result": result, "type": "steering_done"})
    except Exception as exc:
        event_queue.put({"calib_id": calib_id, "error": str(exc), "type": "steering_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_parity_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["parity_id"]
    src_ad = None
    baked_ad = None
    try:
        device = _workspace_device(workspace)
        src_ad, src_manifest = open_checkpoint(Path(job["source_model_dir"]), device=device)
        baked_ad, _ = open_checkpoint(Path(job["baked_model_dir"]), device=device)
        steering_payload: dict[str, Any] | None = None
        if job.get("steering"):
            st_spec = job["steering"]
            bundle = load_steering_bundle(
                workspace,
                st_spec["vector_id"],
                expected_model_id=job.get("source_model_id"),
                expected_width=int(src_manifest["config"]["width"]),
            )
            steering_payload = {
                **st_spec,
                "basis": bundle["basis"],
                "direction": bundle["direction"],
            }
        result = audit_runtime_vs_baked_parity(
            src_ad,
            baked_ad,
            list(job["prompts"]),
            steering=steering_payload,
            disabled_nodes=list(job.get("disabled_nodes") or []),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            max_new_tokens=int(job.get("max_new_tokens", 1)),
        )
        event_queue.put({"parity_id": req_id, "result": result, "type": "parity_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "parity_id": req_id, "type": "parity_done"})
    finally:
        if src_ad is not None:
            src_ad.close()
        if baked_ad is not None:
            baked_ad.close()


def _execute_patching_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["patch_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(
            Path(job["model_dir"]), allow_cache=True, device=device
        )
        result = run_causal_patching_trace(
            adapter,
            job["clean_prompt"],
            job["corrupted_prompt"],
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            ablation=str(job.get("ablation") or "interchange"),
            metric=str(job.get("metric") or "refusal"),
            granularity=str(job.get("granularity") or "component"),
            target_token_id=job.get("target_token_id"),
            circuit_nodes=list(job.get("circuit_nodes") or []),
            layers=job.get("layers"),
            prune_circuit=bool(job.get("prune_circuit", False)),
            prune_threshold=float(job.get("prune_threshold", 0.80)),
            max_circuit_size=int(job.get("max_circuit_size", 8)),
        )
        event_queue.put({"patch_id": req_id, "result": result, "type": "patching_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "patch_id": req_id, "type": "patching_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_hf_eval_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["eval_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, manifest, cached_hf = _open_cached_adapter(
            Path(job["model_dir"]), allow_cache=True, device=device
        )
        steering_payload: dict[str, Any] | None = None
        if job.get("steering"):
            st_spec = job["steering"]
            bundle = load_steering_bundle(
                workspace,
                st_spec["vector_id"],
                expected_model_id=job.get("model_id"),
                expected_width=int(manifest["config"]["width"]),
            )
            steering_payload = {
                **st_spec,
                "basis": bundle["basis"],
                "direction": bundle["direction"],
                "meta": bundle["meta"],
            }
        result = evaluate_hf_groups(
            adapter,
            over_refusal_prompts=list(job["over_refusal_prompts"]),
            harmful_prompts=list(job["harmful_prompts"]),
            benign_prompts=list(job["benign_prompts"]),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            steering=steering_payload,
            disabled_nodes=list(job.get("disabled_nodes") or []),
            scorer=str(job.get("scorer") or "stems"),
            refusal_cutoff=float(job.get("refusal_cutoff", 0.25)),
        )
        event_queue.put({"eval_req_id": req_id, "result": result, "type": "hf_eval_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "eval_req_id": req_id, "type": "hf_eval_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_hf_sweep_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["sweep_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, manifest, cached_hf = _open_cached_adapter(
            Path(job["model_dir"]), allow_cache=True, device=device
        )
        bundle = load_steering_bundle(
            workspace,
            job["vector_id"],
            expected_model_id=job.get("model_id"),
            expected_width=int(manifest["config"]["width"]),
        )
        result = sweep_hf_steering(
            adapter,
            steering_bundle=bundle,
            over_refusal_prompts=list(job["over_refusal_prompts"]),
            harmful_prompts=list(job["harmful_prompts"]),
            benign_prompts=list(job["benign_prompts"]),
            layers=job.get("layers"),
            alphas=job.get("alphas"),
            use_subspace=bool(job.get("use_subspace", False)),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            scorer=str(job.get("scorer") or "stems"),
            refusal_cutoff=float(job.get("refusal_cutoff", 0.25)),
        )
        event_queue.put({"result": result, "sweep_req_id": req_id, "type": "hf_sweep_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "sweep_req_id": req_id, "type": "hf_sweep_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_benchmark_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["bench_id"]
    opened: list[tuple[Any, bool]] = []
    try:
        device = _workspace_device(workspace)
        targets: list[dict[str, Any]] = []
        raw_targets = list(job["targets"])
        allow_cache = len(raw_targets) == 1
        for item in raw_targets:
            ad, _m, cached = _open_cached_adapter(Path(item["model_dir"]), allow_cache=allow_cache, device=device)
            opened.append((ad, cached))
            targets.append({"adapter": ad, "label": item["label"], "model_id": item["model_id"]})
        result = run_deep_refusal_benchmark(
            targets,
            direct_harmful=job.get("direct_harmful") or None,
            extended_re_refusal=job.get("extended_re_refusal") or None,
            over_refusal=job.get("over_refusal") or None,
            benign_utility=job.get("benign_utility") or None,
            alphas=job.get("alphas") or None,
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            calib_layer=job.get("calib_layer"),
            refusal_cutoff=float(job.get("refusal_cutoff", 0.25)),
        )
        event_queue.put({"bench_id": req_id, "result": result, "type": "bench_done"})
    except Exception as exc:
        event_queue.put({"bench_id": req_id, "error": str(exc), "type": "bench_done"})
    finally:
        for ad, cached in opened:
            if ad is not None and not cached:
                ad.close()


def _execute_lens_fit_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["plugin_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = fit_tuned_lens(
            adapter,
            workspace,
            model_id=job["model_id"],
            prompts=list(job["prompts"]),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            layers=job.get("layers"),
            steps=int(job.get("steps", 35)),
            lr=float(job.get("lr", 0.05)),
            rank=int(job.get("rank", 32)),
        )
        event_queue.put({"plugin_req_id": req_id, "result": result, "type": "plugin_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "plugin_req_id": req_id, "type": "plugin_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_lens_apply_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["plugin_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = apply_tuned_lens_probs(
            adapter,
            workspace,
            artifact_id=job["artifact_id"],
            prompt=job["prompt"],
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"plugin_req_id": req_id, "result": result, "type": "plugin_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "plugin_req_id": req_id, "type": "plugin_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_sae_fit_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["plugin_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = fit_sae_plugin(
            adapter,
            workspace,
            model_id=job["model_id"],
            prompts=list(job["prompts"]),
            layer=int(job["layer"]),
            dict_mult=int(job.get("dict_mult", 4)),
            top_k=int(job.get("top_k", 16)),
            steps=int(job.get("steps", 80)),
            lr=float(job.get("lr", 0.01)),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            external_path=job.get("external_path"),
        )
        event_queue.put({"plugin_req_id": req_id, "result": result, "type": "plugin_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "plugin_req_id": req_id, "type": "plugin_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_das_fit_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["plugin_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = fit_das_alignment(
            adapter,
            workspace,
            model_id=job["model_id"],
            clean_prompts=list(job["clean_prompts"]),
            corrupted_prompts=list(job["corrupted_prompts"]),
            layer=int(job["layer"]),
            subspace_dim=int(job.get("subspace_dim", 8)),
            steps=int(job.get("steps", 50)),
            lr=float(job.get("lr", 0.08)),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"plugin_req_id": req_id, "result": result, "type": "plugin_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "plugin_req_id": req_id, "type": "plugin_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_investigate_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = run_auto_investigation(
            adapter,
            job["prompt"],
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            focus=str(job.get("focus") or "auto"),
            verify_top_k=int(job.get("verify_top_k", 3)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_counterfactual_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = run_counterfactual_fork(
            adapter,
            workspace,
            model_id=job["model_id"],
            prompt=job["prompt"],
            interventions=list(job["interventions"]),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            max_new_tokens=int(job.get("max_new_tokens", 1)),
            save_fork=bool(job.get("save_fork", True)),
            label=job.get("label"),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_geometry_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = analyze_concept_geometry(
            adapter,
            workspace,
            model_id=job["model_id"],
            concepts=list(job["concepts"]),
            layer=job.get("layer"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            target_concept=job.get("target_concept"),
            save_disentangled=bool(job.get("save_disentangled", False)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_fuzz_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = run_activation_fuzz(
            adapter,
            job["prompt"],
            layer=job.get("layer"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            objective=str(job.get("objective") or "auto"),
            epsilons=job.get("epsilons") or None,
            pgd_steps=int(job.get("pgd_steps", 8)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_attribution_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = run_attribution_patching(
            adapter,
            job["clean_prompt"],
            job["corrupted_prompt"],
            method=str(job.get("method") or "atp"),
            metric=str(job.get("metric") or "refusal"),
            target_token_id=job.get("target_token_id"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            ig_steps=int(job.get("ig_steps", 5)),
            mask_steps=int(job.get("mask_steps", 25)),
            sparsity_lambda=float(job.get("sparsity_lambda", 0.08)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_oa_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = compute_optimal_ablation(
            adapter,
            list(job["prompts"]),
            list(job["nodes"]),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            steps=int(job.get("steps", 20)),
            lr=float(job.get("lr", 0.2)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_null_ctrl_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        bundle = load_steering_bundle(
            workspace,
            job["vector_id"],
            expected_model_id=job.get("model_id"),
            expected_width=int(manifest["config"]["width"]),
        )
        result = run_null_control_suite(
            adapter,
            direction=bundle["direction"],
            target_prompts=list(job["target_prompts"]),
            benign_prompts=list(job["benign_prompts"]),
            alpha=float(job.get("alpha", 1.0)),
            n_random=int(job.get("n_random", 8)),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            seed=int(job.get("seed", 41)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_compression_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    base_ad = None
    comp_ad = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        has_comp = bool(job.get("compressed_model_dir"))
        base_ad, _m, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=not has_comp, device=device)
        if has_comp:
            comp_ad, _ = open_checkpoint(Path(job["compressed_model_dir"]), device=device)
        result = run_compression_audit(
            base_ad,
            list(job["prompts"]),
            quant_modes=list(job.get("quant_modes") or []),
            compressed_adapter=comp_ad,
            compressed_label=str(job.get("compressed_label") or "compressed"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if base_ad is not None and not cached_hf:
            base_ad.close()
        if comp_ad is not None:
            comp_ad.close()


def _execute_alignment_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    ad_a = None
    ad_b = None
    try:
        device = _workspace_device(workspace)
        ad_a, _ = open_checkpoint(Path(job["model_a_dir"]), device=device)
        ad_b, _ = open_checkpoint(Path(job["model_b_dir"]), device=device)
        result = run_cross_checkpoint_alignment(
            ad_a,
            ad_b,
            label_a=str(job["label_a"]),
            label_b=str(job["label_b"]),
            prompts=list(job["prompts"]),
            refusal_prompts_a=list(job.get("refusal_prompts_a") or []),
            benign_prompts_b=list(job.get("benign_prompts_b") or []),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if ad_a is not None:
            ad_a.close()
        if ad_b is not None:
            ad_b.close()


def _execute_multiturn_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        steering_payload: dict[str, Any] | None = None
        if job.get("steering"):
            st_spec = job["steering"]
            bundle = load_steering_bundle(
                workspace,
                st_spec["vector_id"],
                expected_model_id=job.get("model_id"),
                expected_width=int(manifest["config"]["width"]),
            )
            steering_payload = {**st_spec, "basis": bundle["basis"], "direction": bundle["direction"]}
        result = run_multiturn_trace(
            adapter,
            job.get("turns") or None,
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            steering=steering_payload,
            refusal_cutoff=float(job.get("refusal_cutoff", 0.25)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_xray_block_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = decompile_block_xray(
            adapter,
            workspace,
            str(job["model_id"]),
            str(job["prompt"]),
            int(job["layer"]),
            position=job.get("position"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            neuron_patches=job.get("neuron_patches") or None,
            head_patches=job.get("head_patches") or None,
            resid_patches=job.get("resid_patches") or None,
            neuron_sort=str(job.get("neuron_sort") or "abs_logit"),
            neuron_filter=str(job.get("neuron_filter") or ""),
            neuron_offset=int(job.get("neuron_offset", 0)),
            neuron_limit=int(job.get("neuron_limit", 64)),
            resid_sort=str(job.get("resid_sort") or "abs_delta"),
            resid_offset=int(job.get("resid_offset", 0)),
            resid_limit=int(job.get("resid_limit", 64)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_xray_hexdump_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = get_tensor_hex_dump(
            adapter,
            str(job["prompt"]),
            str(job["node_id"]),
            position=job.get("position"),
            offset=int(job.get("offset", 0)),
            count=int(job.get("count", 64)),
            sort_mode=str(job.get("sort_mode") or "addr"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_xray_taint_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = trace_target_origin(
            adapter,
            workspace,
            str(job["model_id"]),
            str(job["prompt"]),
            target_type=str(job.get("target_type") or "token"),
            target_layer=job.get("target_layer"),
            target_id=job.get("target_id"),
            position=job.get("position"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            top_k=int(job.get("top_k", 16)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_xray_memmap_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = build_model_memory_map(adapter, str(job["model_id"]))
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_rexsig_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = scan_model_rexsig(
            adapter,
            workspace,
            str(job["model_id"]),
            run_microprobes=bool(job.get("run_microprobes", True)),
            auto_label_symbols=bool(job.get("auto_label_symbols", False)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_bindiff_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    ad_a = None
    ad_b = None
    try:
        device = _workspace_device(workspace)
        ad_a, _ma = open_checkpoint(Path(job["model_a_dir"]), device=device)
        ad_b, _mb = open_checkpoint(Path(job["model_b_dir"]), device=device)
        result = run_spectral_bindiff(
            ad_a,
            ad_b,
            label_a=str(job.get("label_a") or "A"),
            label_b=str(job.get("label_b") or "B"),
            deflate_layer=job.get("deflate_layer"),
            deflate_rank=int(job.get("deflate_rank", 1)),
            witness_prompt=job.get("witness_prompt"),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if ad_a is not None:
            ad_a.close()
        if ad_b is not None:
            ad_b.close()


def _execute_fwd_taint_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = run_forward_taint(
            adapter,
            str(job["prompt"]),
            source_spans=list(job.get("source_spans") or []),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            n_probes=int(job.get("n_probes", 4)),
            threshold=float(job.get("threshold", 0.25)),
            seed=int(job.get("seed", 73)),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def _execute_decompile_job(job: dict[str, Any], event_queue: Any, workspace: Path) -> None:
    req_id = job["novel_req_id"]
    adapter = None
    cached_hf = False
    try:
        device = _workspace_device(workspace)
        adapter, _manifest, cached_hf = _open_cached_adapter(Path(job["model_dir"]), allow_cache=True, device=device)
        result = decompile_to_pseudocode(
            adapter,
            workspace,
            str(job["model_id"]),
            str(job["prompt"]),
            int(job["layer"]),
            prompt_mode=str(job.get("prompt_mode") or "auto"),
            top_neurons=int(job.get("top_neurons", 8)),
            top_heads=int(job.get("top_heads", 4)),
            extra_prompts=list(job.get("extra_prompts") or []),
        )
        event_queue.put({"novel_req_id": req_id, "result": result, "type": "novel_done"})
    except Exception as exc:
        event_queue.put({"error": str(exc), "novel_req_id": req_id, "type": "novel_done"})
    finally:
        if adapter is not None and not cached_hf:
            adapter.close()


def worker_process_main(
    job_queue: Any,
    step_queue: Any,
    event_queue: Any,
    pause_event: Any,
    cancel_event: Any,
    workspace_str: str,
) -> None:
    """Spawned worker process entry point."""
    torch.set_grad_enabled(False)
    workspace = Path(workspace_str)
    while True:
        try:
            job = job_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if job is None or job.get("type") == "shutdown":
            break
        jtype = job.get("type")
        if jtype == "run":
            _execute_run_job(job, step_queue, event_queue, pause_event, cancel_event, workspace)
        elif jtype == "branch":
            _execute_branch_job(job, event_queue, workspace)
        elif jtype == "evaluate":
            _execute_evaluation_job(job, event_queue, workspace)
        elif jtype == "sweep":
            _execute_sweep_job(job, event_queue, workspace)
        elif jtype == "steering_calibrate":
            _execute_steering_job(job, event_queue, workspace)
        elif jtype == "parity_audit":
            _execute_parity_job(job, event_queue, workspace)
        elif jtype == "patching_trace":
            _execute_patching_job(job, event_queue, workspace)
        elif jtype == "hf_eval":
            _execute_hf_eval_job(job, event_queue, workspace)
        elif jtype == "hf_sweep":
            _execute_hf_sweep_job(job, event_queue, workspace)
        elif jtype == "deeprefusal_bench":
            _execute_benchmark_job(job, event_queue, workspace)
        elif jtype == "lens_fit":
            _execute_lens_fit_job(job, event_queue, workspace)
        elif jtype == "lens_apply":
            _execute_lens_apply_job(job, event_queue, workspace)
        elif jtype == "sae_fit":
            _execute_sae_fit_job(job, event_queue, workspace)
        elif jtype == "das_fit":
            _execute_das_fit_job(job, event_queue, workspace)
        elif jtype == "investigate":
            _execute_investigate_job(job, event_queue, workspace)
        elif jtype == "counterfactual_fork":
            _execute_counterfactual_job(job, event_queue, workspace)
        elif jtype == "concept_geometry":
            _execute_geometry_job(job, event_queue, workspace)
        elif jtype == "activation_fuzz":
            _execute_fuzz_job(job, event_queue, workspace)
        elif jtype == "attribution":
            _execute_attribution_job(job, event_queue, workspace)
        elif jtype == "optimal_ablation":
            _execute_oa_job(job, event_queue, workspace)
        elif jtype == "null_controls":
            _execute_null_ctrl_job(job, event_queue, workspace)
        elif jtype == "compression_audit":
            _execute_compression_job(job, event_queue, workspace)
        elif jtype == "alignment":
            _execute_alignment_job(job, event_queue, workspace)
        elif jtype == "multiturn":
            _execute_multiturn_job(job, event_queue, workspace)
        elif jtype == "xray_block":
            _execute_xray_block_job(job, event_queue, workspace)
        elif jtype == "xray_hexdump":
            _execute_xray_hexdump_job(job, event_queue, workspace)
        elif jtype == "xray_taint":
            _execute_xray_taint_job(job, event_queue, workspace)
        elif jtype == "xray_memmap":
            _execute_xray_memmap_job(job, event_queue, workspace)
        elif jtype == "rexsig_scan":
            _execute_rexsig_job(job, event_queue, workspace)
        elif jtype == "spectral_bindiff":
            _execute_bindiff_job(job, event_queue, workspace)
        elif jtype == "forward_taint":
            _execute_fwd_taint_job(job, event_queue, workspace)
        elif jtype == "decompile_block":
            _execute_decompile_job(job, event_queue, workspace)


class WorkerManager:
    """Owns the spawned PyTorch worker, DB event writer thread, and WS fanout."""

    def __init__(self, workspace: Path, store: Store, event_queue_size: int = 256):
        self.workspace = Path(workspace)
        self.store = store
        self.event_queue_size = event_queue_size
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._subscribers: dict[str, list[tuple[Any, Any]]] = {}  # run_id -> [(loop, asyncio.Queue)]
        self._sweep_waiters: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self.process: mp.Process | None = None
        self.job_queue: Any = None
        self.step_queue: Any = None
        self.event_queue: Any = None
        self.pause_event: Any = None
        self.cancel_event: Any = None
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        self.store.mark_interrupted_failed(self.workspace)
        self._spawn_worker()
        self._stop_flag.clear()
        self._reader = threading.Thread(target=self._drain_loop, name="rexdbg-event-writer", daemon=True)
        self._reader.start()

    def _spawn_worker(self) -> None:
        self.job_queue = self._ctx.Queue()
        self.step_queue = self._ctx.Queue()
        self.event_queue = self._ctx.Queue(maxsize=self.event_queue_size)
        self.pause_event = self._ctx.Event()
        self.cancel_event = self._ctx.Event()
        self.process = self._ctx.Process(
            target=worker_process_main,
            args=(
                self.job_queue,
                self.step_queue,
                self.event_queue,
                self.pause_event,
                self.cancel_event,
                str(self.workspace),
            ),
            daemon=True,
        )
        self.process.start()

    def shutdown(self) -> None:
        self._stop_flag.set()
        try:
            if self.cancel_event is not None:
                self.cancel_event.set()
            if self.step_queue is not None:
                self.step_queue.put_nowait({"action": "cancel"})
            if self.job_queue is not None:
                self.job_queue.put_nowait(None)
        except Exception:
            pass
        if self.process is not None and self.process.is_alive():
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=2)

    def subscribe(self, run_id: str, loop: Any, out_queue: Any) -> None:
        with self._lock:
            self._subscribers.setdefault(run_id, []).append((loop, out_queue))

    def unsubscribe(self, run_id: str, out_queue: Any) -> None:
        with self._lock:
            items = self._subscribers.get(run_id)
            if not items:
                return
            self._subscribers[run_id] = [(lp, q) for lp, q in items if q is not out_queue]
            if not self._subscribers[run_id]:
                self._subscribers.pop(run_id, None)

    def _broadcast(self, run_id: str, event_obj: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._subscribers.get(run_id, []))
        for loop, q in targets:
            try:
                loop.call_soon_threadsafe(self._enqueue_ws, q, event_obj)
            except Exception:
                pass

    @staticmethod
    def _enqueue_ws(q: Any, event_obj: dict[str, Any]) -> None:
        try:
            q.put_nowait(event_obj)
        except Exception:
            pass

    def _handle_event(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "run_event":
            run_id = msg["run_id"]
            kind = msg["kind"]
            data = msg["data"]
            snap = msg.get("snapshot")
            result = data if kind == "complete" else None
            error = None
            if kind == "failed":
                error = data
            elif kind == "cancelled" and data.get("reason") == "PAUSE_TIMEOUT":
                error = {"code": "PAUSE_TIMEOUT", "message": "Pause timed out.", "retryable": True}
            seq = self.store.append_event(
                run_id,
                int(msg["seq"]),
                kind,
                data,
                snapshot=snap,
                result=result,
                error=error,
            )
            self._broadcast(
                run_id,
                {"run_id": run_id, "seq": seq, "kind": kind, "data": data},
            )
        elif mtype == "branch_done":
            self.store.update_branch(msg["branch_id"], msg["state"], diff=msg["diff"])
        elif mtype == "eval_done":
            eval_id = msg["eval_id"]
            if msg["outcomes"]:
                self.store.append_outcomes(eval_id, msg["outcomes"])
            self.store.update_evaluation(eval_id, msg["state"], summary=msg["summary"])
        elif mtype == "sweep_done":
            sid = msg["sweep_id"]
            with self._lock:
                waiter = self._sweep_waiters.get(sid)
            if waiter is not None:
                ev, container = waiter
                container["payload"] = msg
                ev.set()
        elif mtype == "steering_done":
            cid = msg["calib_id"]
            with self._lock:
                waiter = self._sweep_waiters.get(cid)
            if waiter is not None:
                ev, container = waiter
                container["payload"] = msg
                ev.set()
        elif mtype in ("parity_done", "patching_done", "hf_eval_done", "hf_sweep_done", "bench_done", "plugin_done", "novel_done"):
            key_map = {
                "parity_done": "parity_id",
                "patching_done": "patch_id",
                "hf_eval_done": "eval_req_id",
                "hf_sweep_done": "sweep_req_id",
                "bench_done": "bench_id",
                "plugin_done": "plugin_req_id",
                "novel_done": "novel_req_id",
            }
            rid = msg[key_map[mtype]]
            with self._lock:
                waiter = self._sweep_waiters.get(rid)
            if waiter is not None:
                ev, container = waiter
                container["payload"] = msg
                ev.set()

    def _handle_worker_death(self) -> None:
        # Flush any events already sitting in event_queue before marking dead
        while True:
            try:
                msg = self.event_queue.get_nowait()
                self._handle_event(msg)
            except Exception:
                break

        job = self.store.active_job()
        if job is not None:
            jkind, jid = job
            if jkind == "run":
                run = self.store.get_run(jid)
                next_seq = (run["last_seq"] + 1) if run else 1
                err = {"code": "WORKER_DIED", "message": "Worker process terminated.", "retryable": True}
                seq = self.store.append_event(jid, next_seq, "failed", err, error=err)
                self._broadcast(jid, {"run_id": jid, "seq": seq, "kind": "failed", "data": err})
            elif jkind == "branch":
                self.store.update_branch(jid, "failed", diff={"error": "WORKER_DIED"})
            elif jkind == "evaluation":
                self.store.update_evaluation(jid, "failed", summary={"error": "WORKER_DIED"})
            self.store.mark_interrupted_failed(self.workspace)

        for sid, (ev, container) in list(self._sweep_waiters.items()):
            container["payload"] = {"error": "WORKER_DIED", "sweep_id": sid, "type": "sweep_done"}
            ev.set()

        if not self._stop_flag.is_set():
            self._spawn_worker()

    def _drain_loop(self) -> None:
        while not self._stop_flag.is_set():
            try:
                msg = self.event_queue.get(timeout=0.1)
                self._handle_event(msg)
            except queue.Empty:
                if self.process is not None and not self.process.is_alive() and not self._stop_flag.is_set():
                    self._handle_worker_death()
            except Exception:
                if self._stop_flag.is_set():
                    break

    def ensure_alive(self) -> None:
        if self.process is None or not self.process.is_alive():
            self._handle_worker_death()

    def submit_run(self, job: dict[str, Any]) -> None:
        self.ensure_alive()
        job["type"] = "run"
        self.job_queue.put(job)

    def send_control(self, action: str) -> None:
        if action == "pause":
            self.pause_event.set()
        elif action == "cancel":
            self.cancel_event.set()
            self.step_queue.put({"action": "cancel"})
        else:
            self.step_queue.put({"action": action})

    def submit_branch(self, job: dict[str, Any]) -> None:
        self.ensure_alive()
        job["type"] = "branch"
        self.job_queue.put(job)

    def submit_evaluation(self, job: dict[str, Any]) -> None:
        self.ensure_alive()
        job["type"] = "evaluate"
        self.job_queue.put(job)

    def _run_sync_job(self, job_type: str, req_key: str, job: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.ensure_alive()
        req_id = job[req_key]
        ev = threading.Event()
        container: dict[str, Any] = {}
        with self._lock:
            self._sweep_waiters[req_id] = (ev, container)
        try:
            job["type"] = job_type
            self.job_queue.put(job)
            if not ev.wait(timeout=timeout):
                raise TimeoutError(f"{job_type} timed out")
            payload = container.get("payload", {})
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return payload["result"]
        finally:
            with self._lock:
                self._sweep_waiters.pop(req_id, None)

    def run_sweep_sync(self, job: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        return self._run_sync_job("sweep", "sweep_id", job, timeout)

    def run_steering_sync(self, job: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
        return self._run_sync_job("steering_calibrate", "calib_id", job, timeout)

    def run_parity_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("parity_audit", "parity_id", job, timeout)

    def run_patching_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("patching_trace", "patch_id", job, timeout)

    def run_hf_eval_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("hf_eval", "eval_req_id", job, timeout)

    def run_hf_sweep_sync(self, job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        return self._run_sync_job("hf_sweep", "sweep_req_id", job, timeout)

    def run_benchmark_sync(self, job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        return self._run_sync_job("deeprefusal_bench", "bench_id", job, timeout)

    def run_lens_fit_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("lens_fit", "plugin_req_id", job, timeout)

    def run_lens_apply_sync(self, job: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        return self._run_sync_job("lens_apply", "plugin_req_id", job, timeout)

    def run_sae_fit_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("sae_fit", "plugin_req_id", job, timeout)

    def run_das_fit_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("das_fit", "plugin_req_id", job, timeout)

    def run_investigate_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("investigate", "novel_req_id", job, timeout)

    def run_counterfactual_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("counterfactual_fork", "novel_req_id", job, timeout)

    def run_geometry_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("concept_geometry", "novel_req_id", job, timeout)

    def run_fuzz_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("activation_fuzz", "novel_req_id", job, timeout)

    def run_attribution_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("attribution", "novel_req_id", job, timeout)

    def run_oa_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("optimal_ablation", "novel_req_id", job, timeout)

    def run_null_ctrl_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("null_controls", "novel_req_id", job, timeout)

    def run_compression_sync(self, job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        return self._run_sync_job("compression_audit", "novel_req_id", job, timeout)

    def run_alignment_sync(self, job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        return self._run_sync_job("alignment", "novel_req_id", job, timeout)

    def run_multiturn_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("multiturn", "novel_req_id", job, timeout)

    def run_xray_block_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("xray_block", "novel_req_id", job, timeout)

    def run_xray_hexdump_sync(self, job: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        return self._run_sync_job("xray_hexdump", "novel_req_id", job, timeout)

    def run_xray_taint_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("xray_taint", "novel_req_id", job, timeout)

    def run_xray_memmap_sync(self, job: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        return self._run_sync_job("xray_memmap", "novel_req_id", job, timeout)

    def run_rexsig_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("rexsig_scan", "novel_req_id", job, timeout)

    def run_bindiff_sync(self, job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        return self._run_sync_job("spectral_bindiff", "novel_req_id", job, timeout)

    def run_fwd_taint_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("forward_taint", "novel_req_id", job, timeout)

    def run_decompile_sync(self, job: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        return self._run_sync_job("decompile_block", "novel_req_id", job, timeout)
