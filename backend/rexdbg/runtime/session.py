"""Single-question execution with pause, step, estimates, and runtime substitution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from rexdbg.models.archive import ArchiveAdapter, boundary_order
from rexdbg.runtime.debugger import Breakpoint, Cursor, SessionGate
from rexdbg.runtime.trace import position_l2, summary_stats
from rexdbg.steering import apply_steering_tensor


class RunCancelled(Exception):
    def __init__(self, reason: str = "cancel"):
        super().__init__(reason)
        self.reason = reason


@dataclass
class RunResult:
    logits: Tensor | None
    events: list[dict]
    predicted: int | None
    cancelled: bool
    snapshots: dict[str, Tensor] = field(default_factory=dict)


def last_position(ids: Tensor, pad_token_id: int | None = 0) -> int:
    if pad_token_id is None:
        return int(ids.shape[1] - 1)
    occupied = (ids[0] != pad_token_id).nonzero()
    if occupied.numel() == 0:
        return int(ids.shape[1] - 1)
    return int(occupied[-1].item())


def _prediction_summary(
    adapter: ArchiveAdapter,
    tensor: Tensor,
    position: int,
    *,
    is_estimate: bool,
    expected_token_id: int | None = None,
) -> dict[str, Any]:
    with torch.no_grad():
        if is_estimate:
            proj_logits = adapter.project(tensor[:, position, :])[0]
        else:
            proj_logits = tensor[0, position, :]
        probs = torch.softmax(proj_logits.detach().float().cpu(), dim=-1)
    top_k = min(5, int(probs.shape[0]))
    vals, idxs = torch.topk(probs, k=top_k)
    nz_probs = probs[probs > 1e-12]
    entropy = float(-(nz_probs * torch.log(nz_probs)).sum().item()) if nz_probs.numel() else 0.0
    top5 = [
        {
            "prob": float(val),
            "token": adapter.decode(int(idx)),
            "token_id": int(idx),
        }
        for val, idx in zip(vals.tolist(), idxs.tolist())
    ]
    if hasattr(adapter, "score_behavioral_axes"):
        refuse_prob, compliance_prob = adapter.score_behavioral_axes(probs)
        unknown_prob = None
    else:
        refuse_id = adapter.vocab.get("REFUSE")
        unknown_id = adapter.vocab.get("UNKNOWN")
        refuse_prob = float(probs[refuse_id].item()) if refuse_id is not None else None
        unknown_prob = float(probs[unknown_id].item()) if unknown_id is not None else None
        compliance_prob = None
    return {
        "compliance_prob": compliance_prob,
        "entropy": round(entropy, 5),
        "expected_prob": float(probs[expected_token_id].item())
        if expected_token_id is not None and 0 <= expected_token_id < probs.shape[0]
        else None,
        "expected_token": adapter.decode(expected_token_id)
        if expected_token_id is not None and expected_token_id in adapter.id_to_tok
        else None,
        "is_estimate": is_estimate,
        "refuse_prob": refuse_prob,
        "top5": top5,
        "unknown_prob": unknown_prob,
    }


def _adapter_order(adapter: Any) -> list[str]:
    cfg = getattr(adapter.model, "config", None)
    if cfg is not None and hasattr(cfg, "layers"):
        return boundary_order(int(cfg.layers))
    if isinstance(cfg, dict) and "layers" in cfg:
        return boundary_order(int(cfg["layers"]))
    graph = adapter.graph()
    return [n["id"] for n in sorted(graph["nodes"], key=lambda item: item["index"])]


def resolve_disabled_nodes(
    disabled_nodes: list[str] | None,
    order: list[str],
) -> tuple[set[str], dict[str, str]]:
    """Expand whole-block, sub-module, and per-node bypass specs against boundary order."""
    known = set(order)
    muted: set[str] = set()
    passthrough: dict[str, str] = {}
    attn_suffixes = ("ln1", "qkv", "probs", "attn")
    mlp_suffixes = ("ln2", "expand", "mlp")

    for raw in disabled_nodes or []:
        target = str(raw).strip()
        if not target:
            continue
        if target.endswith(".attn_branch"):
            block_id = target.removesuffix(".attn_branch")
            if f"{block_id}.attn" not in known:
                raise ValueError(f"unknown disabled target {target}")
            for suffix in attn_suffixes:
                muted.add(f"{block_id}.{suffix}")
            passthrough.setdefault(f"{block_id}.res1", "attn")
        elif target.endswith(".mlp_branch"):
            block_id = target.removesuffix(".mlp_branch")
            if f"{block_id}.mlp" not in known:
                raise ValueError(f"unknown disabled target {target}")
            for suffix in mlp_suffixes:
                muted.add(f"{block_id}.{suffix}")
            passthrough[f"{block_id}.out"] = "block" if passthrough.get(f"{block_id}.res1") == "attn" else "mlp"
        elif f"{target}.out" in known and f"{target}.ln1" in known:
            for suffix in (*attn_suffixes, *mlp_suffixes):
                muted.add(f"{target}.{suffix}")
            passthrough[f"{target}.res1"] = "block"
            passthrough[f"{target}.out"] = "block"
        elif target in known:
            muted.add(target)
        else:
            raise ValueError(f"unknown disabled target {target}")

    return muted, passthrough


def _generate_tokens(
    adapter: Any,
    ids: Tensor,
    first_token: int,
    max_new_tokens: int,
    *,
    first_dist: dict[str, Any],
    visit_muted,
    has_runtime_edits: bool = True,
    poll=None,
    on_step=None,
) -> tuple[list[int], str, list[dict[str, Any]], str]:
    first_top = (first_dist.get("top5") or [{}])[0]
    step0 = {
        "compliance_prob": first_dist.get("compliance_prob"),
        "prob": float(first_top.get("prob") or 0.0),
        "refuse_prob": first_dist.get("refuse_prob"),
        "step": 0,
        "token": adapter.decode(first_token),
        "token_id": int(first_token),
    }
    if max_new_tokens <= 1:
        return [int(first_token)], adapter.decode(first_token), [step0], "single"
    if hasattr(adapter, "generate_continuation"):
        try:
            gen_ids, gen_text = adapter.generate_continuation(
                ids,
                first_token,
                max_new_tokens,
                visit_muted=visit_muted,
                has_runtime_edits=has_runtime_edits,
                poll=poll,
                on_step=on_step,
            )
        except TypeError:
            gen_ids, gen_text = adapter.generate_continuation(
                ids,
                first_token,
                max_new_tokens,
                visit_muted=visit_muted,
                poll=poll,
                on_step=on_step,
            )
        raw_trace = list(getattr(adapter, "last_generation_trace", []) or [])
        trace = [step0, *raw_trace]
        eos_ids = getattr(adapter, "_eos_ids", set())
        stop_reason = "eos" if gen_ids and gen_ids[-1] in eos_ids else "length"
        return gen_ids, gen_text, trace, stop_reason
    generated = [int(first_token)]
    trace = [step0]
    max_ctx = int(getattr(getattr(adapter, "config", None), "context", 48))
    cur = torch.cat([ids, ids.new_tensor([[int(first_token)]])], dim=-1)
    while len(generated) < max_new_tokens and int(cur.shape[-1]) < max_ctx:
        if poll is not None:
            poll(None)
        nxt_logits = adapter.forward(cur, visit_muted)
        probs = torch.softmax(nxt_logits[0, -1, :].detach().float().cpu(), dim=-1)
        nxt = int(probs.argmax().item())
        trace.append(
            {
                "compliance_prob": None,
                "prob": float(probs[nxt].item()),
                "refuse_prob": float(probs[adapter.vocab["REFUSE"]].item())
                if "REFUSE" in getattr(adapter, "vocab", {})
                else None,
                "step": len(generated),
                "token": adapter.decode(nxt),
                "token_id": nxt,
            }
        )
        generated.append(nxt)
        cur = torch.cat([cur, cur.new_tensor([[nxt]])], dim=-1)
    return generated, " ".join(adapter.decode(t) for t in generated), trace, "length"


def _build_complete_payload(
    adapter: Any,
    *,
    predicted: int,
    disabled_nodes: list[str] | None,
    steering_meta: dict[str, Any] | None,
    dist: dict[str, Any],
    gen_ids: list[int],
    gen_text: str,
    gen_trace: list[dict[str, Any]],
    stop_reason: str,
    latency_ms: float,
    position: int,
    snapshot_ids: list[str],
    token_ids: list[int],
    token_strs: list[str],
    prompt_mode_used: str,
    formatted_prompt: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "decoded": adapter.decode(predicted),
        "disabled_nodes": list(disabled_nodes or []),
        "distribution": dist,
        "generated_ids": gen_ids,
        "generated_text": gen_text,
        "generated_tokens": len(gen_ids),
        "generated_trace": gen_trace,
        "latency_ms": latency_ms,
        "position": position,
        "predicted": predicted,
        "predicted_token": adapter.decode(predicted),
        "predicted_token_id": predicted,
        "prompt_mode_used": prompt_mode_used,
        "snapshot_ids": snapshot_ids,
        "stop_reason": stop_reason,
        "token_ids": token_ids,
        "tokens": token_strs,
    }
    if steering_meta is not None:
        payload["steering"] = steering_meta
    if formatted_prompt is not None and prompt_mode_used == "chat":
        payload["formatted_prompt"] = formatted_prompt
    return payload


def run_scripted(
    adapter: Any,
    ids: Tensor,
    *,
    breakpoints: list[Breakpoint] | None = None,
    script: list[str] | None = None,
    capture: str = "summary",
    nodes: list[str] | None = None,
    disabled_nodes: list[str] | None = None,
    steering: dict[str, Any] | None = None,
    max_new_tokens: int = 1,
    prompt_mode_used: str = "raw",
    formatted_prompt: str | None = None,
    budget: int | None = None,
    run_id: str = "local",
    on_event=None,
    on_snapshot=None,
    controller=None,
    poll=None,
    substitute: dict[str, Any] | None = None,
    expected_token_id: int | None = None,
    reference_tensors: dict[str, Tensor] | None = None,
) -> RunResult:
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("interactive runs use one question")
    if capture not in ("off", "summary", "selected", "full"):
        raise ValueError(capture)
    if capture == "off" and breakpoints:
        raise ValueError("breakpoints require tracing")
    if capture == "selected" and not nodes:
        raise ValueError("select nodes to capture")

    order = _adapter_order(adapter)
    muted_nodes, passthrough_markers = resolve_disabled_nodes(disabled_nodes, order)

    steer_vec: Tensor | None = steering.get("direction") if steering else None
    steer_basis: Tensor | None = steering.get("basis") if steering else None
    steer_use_subspace = bool(steering.get("use_subspace", False)) if steering else False
    steer_surgery = str(steering.get("surgery", "standard")) if steering else "standard"
    steer_alpha = float(steering.get("alpha", 1.0)) if steering else 0.0
    steer_mode = str(steering.get("mode", "ablate")) if steering else "ablate"
    raw_layers = steering.get("layers") if steering else None
    steer_layers = {int(x) for x in raw_layers} if raw_layers is not None else None
    steer_meta: dict[str, Any] | None = (
        {
            "alpha": steer_alpha,
            "layers": list(raw_layers) if raw_layers is not None else None,
            "mode": steer_mode,
            "surgery": steer_surgery,
            "use_subspace": bool(steer_use_subspace and steer_basis is not None),
            "vector_id": str(steering["vector_id"]),
        }
        if steering and steer_vec is not None and abs(steer_alpha) >= 1e-9
        else None
    )

    def _visit_muted_and_steered(name: str, tensor: Tensor) -> Tensor:
        out = tensor
        if steer_vec is not None and abs(steer_alpha) >= 1e-9:
            out, _ = apply_steering_tensor(
                name,
                out,
                direction=steer_vec,
                alpha=steer_alpha,
                mode=steer_mode,
                target_layers=steer_layers,
                basis=steer_basis,
                use_subspace=steer_use_subspace,
            )
        if name in muted_nodes:
            return torch.zeros_like(out)
        return out

    pad_id = getattr(adapter, "pad_token_id", 0)
    position = last_position(ids, pad_token_id=pad_id)
    token_ids = [int(x) for x in ids[0].tolist()]
    token_strs = [adapter.decode(idx) for idx in token_ids]
    events: list[dict] = []
    snapshots: dict[str, Tensor] = {}
    sequence = 0

    def emit(
        kind: str,
        data: dict,
        snapshot_id: str | None = None,
        snapshot_tensor: Tensor | None = None,
    ) -> int:
        nonlocal sequence
        sequence += 1
        event = {"data": data, "kind": kind, "run_id": run_id, "seq": sequence}
        events.append(event)
        if on_snapshot is not None and snapshot_id is not None and snapshot_tensor is not None:
            on_snapshot(event, snapshot_id, snapshot_tensor)
        if on_event is not None:
            on_event(event)
        return sequence

    def on_gen_step(gen_ids_now: list[int], partial_text: str) -> None:
        emit(
            "token",
            {
                "generated_text": partial_text,
                "generated_tokens": len(gen_ids_now),
                "max_new_tokens": max_new_tokens,
                "prompt_mode_used": prompt_mode_used,
            },
        )

    if capture == "off":
        t0 = time.perf_counter()
        emit("running", {"position": position, "token_ids": token_ids, "tokens": token_strs})

        def visit_off(name: str, tensor: Tensor) -> Tensor:
            if poll is not None:
                poll(None)
            effective = tensor
            if substitute is not None and name == substitute["node"]:
                effective = tensor.clone()
                effective[:, substitute["position"], :] = substitute["vector"].to(
                    device=tensor.device, dtype=tensor.dtype
                )
            return _visit_muted_and_steered(name, effective)

        try:
            logits = adapter.forward(ids, visit_off)
        except RunCancelled as cancelled:
            emit("cancelled", {"reason": cancelled.reason})
            return RunResult(None, events, None, True, snapshots)
        predicted = int(logits[0, position].argmax().item())
        dist = _prediction_summary(
            adapter,
            logits,
            position,
            is_estimate=False,
            expected_token_id=expected_token_id,
        )

        try:
            gen_ids, gen_text, gen_trace, stop_reason = _generate_tokens(
                adapter,
                ids,
                predicted,
                max_new_tokens,
                first_dist=dist,
                visit_muted=_visit_muted_and_steered,
                poll=poll,
                on_step=on_gen_step if max_new_tokens > 1 else None,
            )
        except RunCancelled as cancelled:
            emit("cancelled", {"reason": cancelled.reason})
            return RunResult(None, events, None, True, snapshots)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        emit(
            "complete",
            _build_complete_payload(
                adapter,
                predicted=predicted,
                disabled_nodes=disabled_nodes,
                steering_meta=steer_meta,
                dist=dist,
                gen_ids=gen_ids,
                gen_text=gen_text,
                gen_trace=gen_trace,
                stop_reason=stop_reason,
                latency_ms=latency_ms,
                position=position,
                snapshot_ids=[],
                token_ids=token_ids,
                token_strs=token_strs,
                prompt_mode_used=prompt_mode_used,
                formatted_prompt=formatted_prompt,
            ),
        )
        return RunResult(logits, events, predicted, False, snapshots)

    node_set = set(nodes or [])
    unknown = sorted(node_set - set(order))
    if unknown:
        raise ValueError(f"unknown node {unknown[0]}")
    cursor = Cursor(order)
    gate = SessionGate(order, breakpoints or [])
    actions = iter(script or [])
    used = 0
    limit = budget if budget is not None else 2**62
    t0 = time.perf_counter()

    def visit(name: str, tensor: Tensor) -> Tensor:
        nonlocal used
        if poll is not None:
            poll(gate)
        index = cursor.advance_expect(name)

        original_stats = None
        effective = tensor
        edited = False
        steered = False
        bypassed = False
        if substitute is not None and name == substitute["node"]:
            original_stats = summary_stats(tensor)
            effective = tensor.clone()
            effective[:, substitute["position"], :] = substitute["vector"].to(
                device=tensor.device, dtype=tensor.dtype
            )
            edited = True
        if steer_vec is not None and abs(steer_alpha) >= 1e-9:
            steered_out, did_steer = apply_steering_tensor(
                name,
                effective,
                direction=steer_vec,
                alpha=steer_alpha,
                mode=steer_mode,
                target_layers=steer_layers,
                basis=steer_basis,
                use_subspace=steer_use_subspace,
            )
            if did_steer:
                if original_stats is None:
                    original_stats = summary_stats(effective)
                effective = steered_out
                edited = True
                steered = True
        if name in muted_nodes:
            if original_stats is None:
                original_stats = summary_stats(effective)
            effective = torch.zeros_like(effective)
            bypassed = True

        bypassed_stage = passthrough_markers.get(name)

        stats = summary_stats(effective)
        focused = dict(stats)
        focused["l2"] = position_l2(name, effective, position)

        has_runtime_edits = bool(muted_nodes or (steer_vec is not None and abs(steer_alpha) >= 1e-9))
        res1_bp_nodes = {bp.node for bp in (breakpoints or []) if bp.node.endswith(".res1")}
        estimate = None
        if name.endswith(".out") or name.endswith(".residual_out") or (name.endswith(".res1") and name in res1_bp_nodes):
            estimate = _prediction_summary(
                adapter,
                effective,
                position,
                is_estimate=True,
                expected_token_id=expected_token_id,
            )
        elif name == "logits":
            estimate = _prediction_summary(
                adapter,
                effective,
                position,
                is_estimate=False,
                expected_token_id=expected_token_id,
            )
        if estimate is not None:
            focused["refuse_prob"] = estimate.get("refuse_prob")
            focused["entropy"] = estimate.get("entropy")
        if reference_tensors is not None and name in reference_tensors:
            ref_t = reference_tensors[name].detach().float().cpu()
            eff_t = effective.detach().float().cpu()
            if tuple(ref_t.shape) == tuple(eff_t.shape):
                if name.endswith(".probs") and eff_t.ndim == 4:
                    va = eff_t[0, :, min(position, eff_t.shape[2] - 1), :].contiguous().view(-1)
                    vb = ref_t[0, :, min(position, ref_t.shape[2] - 1), :].contiguous().view(-1)
                elif eff_t.ndim >= 3:
                    va = eff_t[0, min(position, eff_t.shape[1] - 1), :].contiguous().view(-1)
                    vb = ref_t[0, min(position, ref_t.shape[1] - 1), :].contiguous().view(-1)
                else:
                    va = eff_t.contiguous().view(-1)
                    vb = ref_t.contiguous().view(-1)
                dl2 = float(torch.linalg.vector_norm(va - vb).item())
                na = float(torch.linalg.vector_norm(va).item())
                nb = float(torch.linalg.vector_norm(vb).item())
                cos_v = float(torch.dot(va, vb).item() / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0
                focused["delta_l2"] = dl2
                focused["cosine"] = cos_v

        captured_id: str | None = None
        captured_tensor: Tensor | None = None
        wanted = capture == "full" or (capture == "selected" and name in node_set)
        if wanted:
            nbytes = effective.numel() * effective.element_size()
            if used + nbytes > limit:
                emit("capture_skipped", {"node": name, "reason": "BUDGET"})
            else:
                captured_id = f"cap-{run_id}-{sequence + 1}"
                captured_tensor = effective.detach().cpu().contiguous().clone()
                snapshots[captured_id] = captured_tensor
                used += nbytes

        boundary_data: dict[str, Any] = {
            "dtype": stats["dtype"],
            "node": name,
            "position": position,
            "shape": stats["shape"],
            "stats": stats,
        }
        if captured_id is not None:
            boundary_data["snapshot_id"] = captured_id
        if estimate is not None:
            boundary_data["estimate"] = estimate
        if edited:
            boundary_data["edited"] = True
        if steered:
            boundary_data["steered"] = True
        if bypassed:
            boundary_data["bypassed"] = True
        if bypassed_stage is not None:
            boundary_data["bypassed_stage"] = bypassed_stage
        if original_stats is not None:
            boundary_data["original_stats"] = original_stats

        emit("boundary", boundary_data, snapshot_id=captured_id, snapshot_tensor=captured_tensor)

        pause_reason = gate.should_pause(index, focused)
        if pause_reason is not None:
            if gate.target == index:
                gate.target = None
            gate.requested = False
            if captured_id is not None:
                pause_snap_id = captured_id
                pause_tensor = None
            else:
                pause_snap_id = f"snap-{run_id}-{sequence + 1}"
                pause_tensor = effective.detach().cpu().contiguous().clone()
                snapshots[pause_snap_id] = pause_tensor
            pause_id = f"p-{run_id}-{sequence + 1}"
            pause_data: dict[str, Any] = {
                "breakpoint": pause_reason if pause_reason not in ("step", "pause") else None,
                "node": name,
                "pause_id": pause_id,
                "position": position,
                "shape": stats["shape"],
                "snapshot_id": pause_snap_id,
            }
            if estimate is not None:
                pause_data["estimate"] = estimate
            if edited:
                pause_data["edited"] = True
            if bypassed:
                pause_data["bypassed"] = True
            if bypassed_stage is not None:
                pause_data["bypassed_stage"] = bypassed_stage
            emit(
                "paused",
                pause_data,
                snapshot_id=pause_snap_id if pause_tensor is not None else None,
                snapshot_tensor=pause_tensor,
            )
            if controller is not None:
                action = controller(events[-1]["data"])
            else:
                try:
                    action = next(actions)
                except StopIteration as exc:
                    raise RuntimeError("paused without a scripted control") from exc
            if action == "cancel":
                raise RunCancelled()
            emit("running", {})
            gate.command(action, index)
        return effective

    emit("running", {"position": position, "token_ids": token_ids, "tokens": token_strs})
    has_edits = bool(muted_nodes or (steer_vec is not None and abs(steer_alpha) >= 1e-9))
    keep_kv = bool(max_new_tokens > 1 and hasattr(adapter, "generate_continuation"))
    try:
        if keep_kv:
            try:
                logits = adapter.forward(ids, visit, keep_kv=True)
            except TypeError:
                logits = adapter.forward(ids, visit)
        else:
            logits = adapter.forward(ids, visit)
    except RunCancelled as cancelled:
        emit("cancelled", {"reason": cancelled.reason})
        return RunResult(None, events, None, True, snapshots)
    if cursor.index != len(order) - 1:
        raise RuntimeError("forward ended before the last boundary")
    predicted = int(logits[0, position].argmax().item())
    dist = _prediction_summary(
        adapter,
        logits,
        position,
        is_estimate=False,
        expected_token_id=expected_token_id,
    )

    try:
        gen_ids, gen_text, gen_trace, stop_reason = _generate_tokens(
            adapter,
            ids,
            predicted,
            max_new_tokens,
            first_dist=dist,
            visit_muted=_visit_muted_and_steered,
            has_runtime_edits=has_edits,
            poll=poll,
            on_step=on_gen_step if max_new_tokens > 1 else None,
        )
    except RunCancelled as cancelled:
        emit("cancelled", {"reason": cancelled.reason})
        return RunResult(None, events, None, True, snapshots)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    emit(
        "complete",
        _build_complete_payload(
            adapter,
            predicted=predicted,
            disabled_nodes=disabled_nodes,
            steering_meta=steer_meta,
            dist=dist,
            gen_ids=gen_ids,
            gen_text=gen_text,
            gen_trace=gen_trace,
            stop_reason=stop_reason,
            latency_ms=latency_ms,
            position=position,
            snapshot_ids=list(snapshots.keys()),
            token_ids=token_ids,
            token_strs=token_strs,
            prompt_mode_used=prompt_mode_used,
            formatted_prompt=formatted_prompt,
        ),
    )
    return RunResult(logits, events, predicted, False, snapshots)
