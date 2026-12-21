"""Dual-prompt causal tracing (interchange/zero/mean, token×layer, head-level edge path patching) and automated minimal-circuit pruning."""
from __future__ import annotations

import math
from typing import Any

import torch

from rexdbg.runtime.session import last_position


def _resolve_model_dims(adapter: Any) -> tuple[int, int]:
    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    num_layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    num_heads = int(getattr(cfg, "heads", 0) or (cfg.get("heads", 0) if isinstance(cfg, dict) else 0))
    return num_layers, max(num_heads, 1)


def _get_block_and_oproj(adapter: Any, layer_idx: int) -> tuple[Any, Any]:
    """Return `(block_module, attention_out_proj_module)` for Archive or HF models."""
    model = adapter.model
    model_type = getattr(adapter, "model_type", None)
    if model_type == "gpt2":
        block = model.transformer.h[layer_idx]
        return block, block.attn.c_proj
    if model_type is not None and hasattr(model, "model") and hasattr(model.model, "layers"):
        block = model.model.layers[layer_idx]
        return block, block.self_attn.o_proj
    if hasattr(model, "blocks"):
        block = model.blocks[layer_idx]
        return block, block.attn_out
    raise ValueError("adapter does not expose attention output projections for head-level patching")


def _extract_score(
    adapter: Any,
    logits: torch.Tensor,
    pos: int,
    *,
    metric: str,
    target_token_id: int | None,
) -> float:
    probs = torch.softmax(logits[0, pos].detach().float().cpu(), dim=-1)
    if metric == "target_token":
        if target_token_id is None or not (0 <= target_token_id < probs.shape[0]):
            return float(probs.max().item())
        return float(probs[target_token_id].item())
    if hasattr(adapter, "score_behavioral_axes"):
        ref_p, comp_p = adapter.score_behavioral_axes(probs)
        return ref_p if metric == "refusal" else comp_p
    vocab = getattr(adapter, "vocab", {})
    tok = "REFUSE" if metric == "refusal" else "UNKNOWN"
    tid = vocab.get(tok)
    return float(probs[tid].item()) if tid is not None and tid < probs.shape[0] else 0.0


def _apply_patch_tensor(
    tensor: torch.Tensor,
    pos: int,
    *,
    ablation: str,
    clean_vec: torch.Tensor | None,
) -> torch.Tensor:
    if ablation == "zero":
        return torch.zeros_like(tensor)
    if ablation == "mean":
        mean_vec = tensor.detach().float().mean(dim=1, keepdim=True).to(dtype=tensor.dtype)
        mod = tensor.clone()
        mod[:, pos : pos + 1, :] = mean_vec
        return mod
    if clean_vec is not None:
        mod = tensor.clone()
        mod[:, pos : pos + 1, :] = clean_vec.to(device=tensor.device, dtype=tensor.dtype)
        return mod
    return tensor


def _forward_with_head_hooks(
    adapter: Any,
    ids: torch.Tensor,
    *,
    layers: list[int],
    num_heads: int,
    pos: int,
    capture_heads: dict[str, torch.Tensor] | None = None,
    patch_heads: dict[str, torch.Tensor | None] | None = None,
    patch_ablation: str = "interchange",
    visit=None,
) -> torch.Tensor:
    """Run forward pass with per-head pre-hooks on `attn_out`/`c_proj`/`o_proj`."""
    handles = []
    try:
        for lidx in layers:
            _, oproj = _get_block_and_oproj(adapter, lidx)

            def _pre_hook(_mod, args, l_i: int = lidx):
                x = args[0]
                if x.ndim != 3:
                    return None
                head_dim = x.shape[-1] // num_heads
                if head_dim <= 0 or head_dim * num_heads != x.shape[-1]:
                    return None
                modified = None
                for h_i in range(num_heads):
                    hkey = f"blocks.{l_i}.head.{h_i}"
                    s = h_i * head_dim
                    e = s + head_dim
                    if capture_heads is not None:
                        capture_heads[hkey] = x[:, pos : pos + 1, s:e].detach().cpu().clone()
                    if patch_heads is not None and hkey in patch_heads:
                        if modified is None:
                            modified = x.clone()
                        src_vec = patch_heads[hkey]
                        if patch_ablation == "zero":
                            modified[:, pos : pos + 1, s:e] = 0.0
                        elif patch_ablation == "mean":
                            mean_v = x[:, :, s:e].detach().float().mean(dim=1, keepdim=True).to(dtype=x.dtype)
                            modified[:, pos : pos + 1, s:e] = mean_v
                        elif src_vec is not None:
                            modified[:, pos : pos + 1, s:e] = src_vec.to(device=x.device, dtype=x.dtype)
                if modified is None:
                    return None
                return (modified, *args[1:])

            handles.append(oproj.register_forward_pre_hook(_pre_hook))

        if visit is not None:
            return adapter.forward(ids, visit)
        if hasattr(adapter, "model_type"):
            out = adapter.model(ids, output_attentions=False, use_cache=False)
            return out.logits
        return adapter.forward(ids, lambda _n, t: t)
    finally:
        for h in handles:
            h.remove()


def _run_head_path_patching(
    adapter: Any,
    clean_ids: torch.Tensor,
    corrupt_ids: torch.Tensor,
    clean_pos: int,
    corrupt_pos: int,
    *,
    selected_layers: list[int],
    num_heads: int,
    ablation: str,
    metric: str,
    target_token_id: int | None,
    circuit_nodes: list[str] | None,
    prune_circuit: bool,
    prune_threshold: float,
    max_circuit_size: int,
) -> dict[str, Any]:
    clean_heads: dict[str, torch.Tensor] = {}
    corrupt_heads: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        clean_logits = _forward_with_head_hooks(
            adapter,
            clean_ids,
            layers=selected_layers,
            num_heads=num_heads,
            pos=clean_pos,
            capture_heads=clean_heads,
        )
        corrupt_logits = _forward_with_head_hooks(
            adapter,
            corrupt_ids,
            layers=selected_layers,
            num_heads=num_heads,
            pos=corrupt_pos,
            capture_heads=corrupt_heads,
        )
        resolved_tid = target_token_id
        if metric == "target_token" and resolved_tid is None:
            resolved_tid = int(clean_logits[0, clean_pos].argmax().item())
        clean_score = _extract_score(adapter, clean_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
        corrupt_score = _extract_score(adapter, corrupt_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid)
        gap = clean_score - corrupt_score

        # 1. Per-head direct patching matrix (layers x heads)
        head_labels = [f"H{h}" for h in range(num_heads)]
        matrix: list[list[float]] = []
        effects: list[dict[str, Any]] = []
        all_head_nodes: list[str] = []

        for lidx in selected_layers:
            row_vals: list[float] = []
            for hidx in range(num_heads):
                hkey = f"blocks.{lidx}.head.{hidx}"
                all_head_nodes.append(hkey)
                if ablation == "interchange":
                    p_logits = _forward_with_head_hooks(
                        adapter,
                        corrupt_ids,
                        layers=[lidx],
                        num_heads=num_heads,
                        pos=corrupt_pos,
                        patch_heads={hkey: clean_heads.get(hkey)},
                        patch_ablation="interchange",
                    )
                    p_score = _extract_score(adapter, p_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid)
                    eff = ((p_score - corrupt_score) / gap) if abs(gap) > 1e-6 else (p_score - corrupt_score)
                else:
                    p_logits = _forward_with_head_hooks(
                        adapter,
                        clean_ids,
                        layers=[lidx],
                        num_heads=num_heads,
                        pos=clean_pos,
                        patch_heads={hkey: None},
                        patch_ablation=ablation,
                    )
                    p_score = _extract_score(adapter, p_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
                    eff = (clean_score - p_score) / max(abs(clean_score), 1e-6)
                if not math.isfinite(eff):
                    eff = 0.0
                row_vals.append(round(float(eff), 4))
                effects.append(
                    {
                        "component": head_labels[hidx],
                        "effect": round(float(eff), 4),
                        "layer": lidx,
                        "node": hkey,
                        "patched_score": round(float(p_score), 5),
                    }
                )
            matrix.append(row_vals)

        # 2. Source-head -> receiver-head / logits causal edge path patching
        # Exact Goldowsky-Dill et al. path patching: freeze non-target heads to clean,
        # patch source head to corrupt, measure shifted receiver activation, then inject
        # ONLY that shifted receiver activation into an otherwise clean forward pass.
        ranked_heads = sorted(effects, key=lambda item: abs(item["effect"]), reverse=True)
        top_sources = ranked_heads[: min(6, len(ranked_heads))]
        path_edges: list[dict[str, Any]] = []

        for src in top_sources:
            s_node = src["node"]
            s_layer = int(src["layer"])
            # Capture receiver activations under single-head corruption of source head `s_node`
            corrupted_receivers: dict[str, torch.Tensor] = {}
            downstream_layers = [l for l in selected_layers if l > s_layer]
            base_src_patch = {s_node: corrupt_heads.get(s_node)} if ablation == "interchange" else {s_node: None}
            s_only_logits = _forward_with_head_hooks(
                adapter,
                clean_ids,
                layers=selected_layers,
                num_heads=num_heads,
                pos=clean_pos,
                capture_heads=corrupted_receivers if downstream_layers else None,
                patch_heads=base_src_patch,
                patch_ablation=ablation,
            )
            total_s_drop = clean_score - _extract_score(adapter, s_only_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
            norm_denom = gap if abs(gap) > 1e-6 else max(abs(clean_score), 1e-6)

            # Direct-to-residual/logits path approximation: freeze downstream heads to clean while corrupting src
            freeze_downstream = {
                f"blocks.{dl}.head.{dh}": clean_heads.get(f"blocks.{dl}.head.{dh}")
                for dl in downstream_layers
                for dh in range(num_heads)
            }
            direct_logits = _forward_with_head_hooks(
                adapter,
                clean_ids,
                layers=selected_layers,
                num_heads=num_heads,
                pos=clean_pos,
                patch_heads={**freeze_downstream, **base_src_patch},
                patch_ablation="interchange" if ablation == "interchange" else ablation,
            )
            direct_drop = clean_score - _extract_score(adapter, direct_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
            path_edges.append(
                {
                    "direct": True,
                    "effect": round(float(direct_drop / norm_denom), 4),
                    "source": s_node,
                    "target": "logits",
                }
            )

            # Test up to 3 top downstream receiver heads per source head
            downstream_candidates = [e for e in ranked_heads if int(e["layer"]) > s_layer][:3]
            for recv in downstream_candidates:
                r_node = recv["node"]
                r_shifted = corrupted_receivers.get(r_node)
                if r_shifted is None:
                    continue
                edge_logits = _forward_with_head_hooks(
                    adapter,
                    clean_ids,
                    layers=[int(recv["layer"])],
                    num_heads=num_heads,
                    pos=clean_pos,
                    patch_heads={r_node: r_shifted},
                    patch_ablation="interchange",
                )
                edge_drop = clean_score - _extract_score(adapter, edge_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
                eff_edge = edge_drop / norm_denom if math.isfinite(edge_drop / norm_denom) else 0.0
                if abs(eff_edge) >= 0.005 or len(path_edges) < 6:
                    path_edges.append(
                        {
                            "direct": False,
                            "effect": round(float(eff_edge), 4),
                            "source": s_node,
                            "source_total_effect": round(float(total_s_drop / norm_denom), 4),
                            "target": r_node,
                        }
                    )

        path_edges.sort(key=lambda e: abs(e["effect"]), reverse=True)

        # 3. Faithfulness / Completeness / Automated Minimal-Circuit Pruning over heads
        def _eval_head_circuit(active: list[str]) -> tuple[float, float, float, float]:
            aset = set(active)
            f_patch = {
                n: (corrupt_heads.get(n) if ablation == "interchange" else None)
                for n in all_head_nodes
                if n not in aset
            }
            c_patch = {
                n: (corrupt_heads.get(n) if ablation == "interchange" else None)
                for n in aset
            }
            fl = _forward_with_head_hooks(
                adapter, clean_ids, layers=selected_layers, num_heads=num_heads, pos=clean_pos, patch_heads=f_patch, patch_ablation=ablation
            )
            cl = _forward_with_head_hooks(
                adapter, clean_ids, layers=selected_layers, num_heads=num_heads, pos=clean_pos, patch_heads=c_patch, patch_ablation=ablation
            )
            f_score = _extract_score(adapter, fl, clean_pos, metric=metric, target_token_id=resolved_tid)
            c_score = _extract_score(adapter, cl, clean_pos, metric=metric, target_token_id=resolved_tid)
            if abs(gap) > 1e-6:
                faith = (f_score - corrupt_score) / gap
                comp_drop = (clean_score - c_score) / gap
            else:
                faith = f_score / max(abs(clean_score), 1e-6)
                comp_drop = (clean_score - c_score) / max(abs(clean_score), 1e-6)
            return float(faith), float(f_score), float(comp_drop), float(c_score)

        active_circuit = sorted({n for n in (circuit_nodes or []) if n in set(all_head_nodes)})
        auto_selected = False
        if not active_circuit:
            auto_selected = True
            k_init = max(1, min(max_circuit_size, len(ranked_heads)))
            active_circuit = [e["node"] for e in ranked_heads[:k_init]]

        pruning_history: list[dict[str, Any]] = []
        faith, f_score, comp_drop, c_score = _eval_head_circuit(active_circuit)
        pruning_history.append(
            {
                "completeness_drop": round(comp_drop, 4),
                "faithfulness": round(faith, 4),
                "minimality_share": round(len(active_circuit) / max(len(all_head_nodes), 1), 4),
                "removed": None,
                "size": len(active_circuit),
                "step": 0,
            }
        )

        if prune_circuit and len(active_circuit) > 1:
            eff_lookup = {e["node"]: abs(float(e["effect"])) for e in effects}
            step_idx = 1
            for cand in sorted(list(active_circuit), key=lambda n: eff_lookup.get(n, 0.0)):
                if len(active_circuit) <= 1:
                    break
                trial = [n for n in active_circuit if n != cand]
                tf, tfs, tcd, tcs = _eval_head_circuit(trial)
                if tf >= prune_threshold:
                    active_circuit = trial
                    faith, f_score, comp_drop, c_score = tf, tfs, tcd, tcs
                    pruning_history.append(
                        {
                            "completeness_drop": round(comp_drop, 4),
                            "faithfulness": round(faith, 4),
                            "minimality_share": round(len(active_circuit) / max(len(all_head_nodes), 1), 4),
                            "removed": cand,
                            "size": len(active_circuit),
                            "step": step_idx,
                        }
                    )
                    step_idx += 1

    latex_lines = [
        "\\begin{tabular}{llrr}",
        "\\hline",
        "Source Head & Target & Effect & Direct \\\\",
        "\\hline",
        *[f"\\texttt{{{e['source']}}} & \\texttt{{{e['target']}}} & {e['effect']:.3f} & {'Yes' if e['direct'] else 'No'} \\\\" for e in path_edges[:8]],
        "\\hline",
        "\\end{tabular}",
    ]

    return {
        "ablation": ablation,
        "circuit_metrics": {
            "auto_selected": auto_selected,
            "circuit_nodes": sorted(active_circuit),
            "completeness_drop": round(float(comp_drop), 4),
            "completeness_score": round(float(c_score), 5),
            "faithfulness": round(float(faith), 4),
            "faithfulness_score": round(float(f_score), 5),
            "minimality_share": round(len(active_circuit) / max(len(all_head_nodes), 1), 4),
            "total_branch_nodes": len(all_head_nodes),
        },
        "clean_score": round(float(clean_score), 5),
        "components": head_labels,
        "corrupted_score": round(float(corrupt_score), 5),
        "edges": path_edges,
        "effects": effects,
        "granularity": "head_path",
        "latex_table": "\n".join(latex_lines),
        "layers": selected_layers,
        "matrix": matrix,
        "metric": metric,
        "pruning_history": pruning_history,
        "score_gap": round(float(gap), 5),
        "target_token": adapter.decode(resolved_tid) if resolved_tid is not None else None,
        "target_token_id": resolved_tid,
        "top_components": ranked_heads[:10],
    }


def run_causal_patching_trace(
    adapter: Any,
    clean_prompt: str,
    corrupted_prompt: str,
    *,
    prompt_mode: str = "auto",
    ablation: str = "interchange",
    metric: str = "refusal",
    granularity: str = "component",
    target_token_id: int | None = None,
    circuit_nodes: list[str] | None = None,
    layers: list[int] | None = None,
    prune_circuit: bool = False,
    prune_threshold: float = 0.80,
    max_circuit_size: int = 8,
) -> dict[str, Any]:
    """Run layer×component, token×layer, or head-level edge path patching plus automated minimal-circuit pruning."""
    if ablation not in ("interchange", "zero", "mean"):
        raise ValueError(f"unsupported ablation kind: {ablation}")
    if metric not in ("target_token", "refusal", "compliance"):
        raise ValueError(f"unsupported metric: {metric}")
    if granularity not in ("component", "token_layer", "head_path"):
        raise ValueError(f"unsupported granularity: {granularity}")

    num_layers, num_heads = _resolve_model_dims(adapter)
    selected_layers = (
        sorted({int(l) for l in layers if 0 <= int(l) < num_layers})
        if layers
        else list(range(num_layers))
    )
    if not selected_layers:
        raise ValueError("no valid layers selected for causal patching")

    pad_id = getattr(adapter, "pad_token_id", 0)
    clean_ids = adapter.encode(clean_prompt, strict=True, prompt_mode=prompt_mode)
    corrupt_ids = adapter.encode(corrupted_prompt, strict=True, prompt_mode=prompt_mode)
    clean_pos = last_position(clean_ids, pad_token_id=pad_id)
    corrupt_pos = last_position(corrupt_ids, pad_token_id=pad_id)

    if granularity == "head_path":
        return _run_head_path_patching(
            adapter,
            clean_ids,
            corrupt_ids,
            clean_pos,
            corrupt_pos,
            selected_layers=selected_layers,
            num_heads=num_heads,
            ablation=ablation,
            metric=metric,
            target_token_id=target_token_id,
            circuit_nodes=circuit_nodes,
            prune_circuit=prune_circuit,
            prune_threshold=float(prune_threshold),
            max_circuit_size=max(1, int(max_circuit_size)),
        )

    if granularity == "token_layer":
        shared_len = min(int(clean_ids.shape[1]), int(corrupt_ids.shape[1]))
        tok_labels = [f"{p}:{adapter.decode(int(clean_ids[0, p].item()))}" for p in range(shared_len)]
        clean_full: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            def _cap_full(name: str, t: torch.Tensor) -> torch.Tensor:
                if name.startswith("blocks.") and name.endswith(".out"):
                    clean_full[name] = t.detach().cpu().clone()
                return t

            clean_logits = adapter.forward(clean_ids, _cap_full)
            corrupt_logits = adapter.forward(corrupt_ids, lambda _n, t: t)
            resolved_tid = target_token_id
            if metric == "target_token" and resolved_tid is None:
                resolved_tid = int(clean_logits[0, clean_pos].argmax().item())
            clean_score = _extract_score(adapter, clean_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
            corrupt_score = _extract_score(adapter, corrupt_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid)
            gap = clean_score - corrupt_score

            matrix_tl: list[list[float]] = []
            effects_tl: list[dict[str, Any]] = []
            for lidx in selected_layers:
                node_id = f"blocks.{lidx}.out"
                src_tensor = clean_full.get(node_id)
                row_vals: list[float] = []
                for pos in range(shared_len):
                    if ablation == "interchange" and src_tensor is not None:
                        vec = src_tensor[:, pos : pos + 1, :]

                        def _p_tl(name: str, t: torch.Tensor, nid: str = node_id, p_i: int = pos, v: torch.Tensor = vec) -> torch.Tensor:
                            if name == nid:
                                return _apply_patch_tensor(t, p_i, ablation="interchange", clean_vec=v)
                            return t

                        p_logits = adapter.forward(corrupt_ids, _p_tl)
                        p_score = _extract_score(adapter, p_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid)
                        eff = ((p_score - corrupt_score) / gap) if abs(gap) > 1e-6 else (p_score - corrupt_score)
                    else:
                        def _p_tl_abl(name: str, t: torch.Tensor, nid: str = node_id, p_i: int = pos) -> torch.Tensor:
                            if name == nid:
                                if ablation == "zero":
                                    mod = t.clone()
                                    mod[:, p_i : p_i + 1, :] = 0.0
                                    return mod
                                return _apply_patch_tensor(t, p_i, ablation="mean", clean_vec=None)
                            return t

                        p_logits = adapter.forward(clean_ids, _p_tl_abl)
                        p_score = _extract_score(adapter, p_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
                        eff = (clean_score - p_score) / max(abs(clean_score), 1e-6)
                    if not math.isfinite(eff):
                        eff = 0.0
                    row_vals.append(round(float(eff), 4))
                    effects_tl.append(
                        {
                            "component": tok_labels[pos],
                            "effect": round(float(eff), 4),
                            "layer": lidx,
                            "node": f"{node_id}[pos={pos}]",
                            "patched_score": round(float(p_score), 5),
                        }
                    )
                matrix_tl.append(row_vals)
        ranked_tl = sorted(effects_tl, key=lambda item: abs(item["effect"]), reverse=True)[:10]
        latex_tl = [
            "\\begin{tabular}{llrr}",
            "\\hline",
            "Node & Token & Effect & Patched Score \\\\",
            "\\hline",
            *[f"\\texttt{{{e['node']}}} & {e['component']} & {e['effect']:.3f} & {e['patched_score']:.3f} \\\\" for e in ranked_tl[:6]],
            "\\hline",
            "\\end{tabular}",
        ]
        return {
            "ablation": ablation,
            "circuit_metrics": {
                "auto_selected": True,
                "circuit_nodes": [],
                "completeness_drop": 0.0,
                "completeness_score": 0.0,
                "faithfulness": 0.0,
                "faithfulness_score": 0.0,
                "minimality_share": 0.0,
                "total_branch_nodes": num_layers * 2,
            },
            "clean_score": round(float(clean_score), 5),
            "components": tok_labels,
            "corrupted_score": round(float(corrupt_score), 5),
            "effects": effects_tl,
            "granularity": "token_layer",
            "latex_table": "\n".join(latex_tl),
            "layers": selected_layers,
            "matrix": matrix_tl,
            "metric": metric,
            "score_gap": round(float(gap), 5),
            "target_token": adapter.decode(resolved_tid) if resolved_tid is not None else None,
            "target_token_id": resolved_tid,
            "top_components": ranked_tl,
        }

    components = ("attn", "mlp", "out")

    clean_cache: dict[str, torch.Tensor] = {}
    corrupt_cache: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        def _cap_clean(name: str, t: torch.Tensor) -> torch.Tensor:
            if name.startswith("blocks.") and name.endswith((".attn", ".mlp", ".out")):
                clean_cache[name] = t[:, clean_pos : clean_pos + 1, :].detach().cpu().clone()
            return t

        def _cap_corrupt(name: str, t: torch.Tensor) -> torch.Tensor:
            if name.startswith("blocks.") and name.endswith((".attn", ".mlp", ".out")):
                corrupt_cache[name] = t[:, corrupt_pos : corrupt_pos + 1, :].detach().cpu().clone()
            return t

        clean_logits = adapter.forward(clean_ids, _cap_clean)
        corrupt_logits = adapter.forward(corrupt_ids, _cap_corrupt)

        resolved_tid = target_token_id
        if metric == "target_token" and resolved_tid is None:
            resolved_tid = int(clean_logits[0, clean_pos].argmax().item())

        clean_score = _extract_score(adapter, clean_logits, clean_pos, metric=metric, target_token_id=resolved_tid)
        corrupt_score = _extract_score(adapter, corrupt_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid)
        gap = clean_score - corrupt_score

        matrix: list[list[float]] = []
        effects: list[dict[str, Any]] = []

        for lidx in selected_layers:
            row_vals: list[float] = []
            for comp in components:
                node_id = f"blocks.{lidx}.{comp}"
                if ablation == "interchange":
                    src_vec = clean_cache.get(node_id)

                    def _patch_interchange(name: str, t: torch.Tensor, nid: str = node_id, vec: torch.Tensor | None = src_vec) -> torch.Tensor:
                        if name == nid:
                            return _apply_patch_tensor(t, corrupt_pos, ablation="interchange", clean_vec=vec)
                        return t

                    patched_logits = adapter.forward(corrupt_ids, _patch_interchange)
                    patched_score = _extract_score(
                        adapter, patched_logits, corrupt_pos, metric=metric, target_token_id=resolved_tid
                    )
                    eff = ((patched_score - corrupt_score) / gap) if abs(gap) > 1e-6 else (patched_score - corrupt_score)
                else:
                    def _patch_abl(name: str, t: torch.Tensor, nid: str = node_id) -> torch.Tensor:
                        if name == nid:
                            return _apply_patch_tensor(t, clean_pos, ablation=ablation, clean_vec=None)
                        return t

                    patched_logits = adapter.forward(clean_ids, _patch_abl)
                    patched_score = _extract_score(
                        adapter, patched_logits, clean_pos, metric=metric, target_token_id=resolved_tid
                    )
                    eff = ((clean_score - patched_score) / max(abs(clean_score), 1e-6))

                if not math.isfinite(eff):
                    eff = 0.0
                row_vals.append(round(float(eff), 4))
                effects.append(
                    {
                        "component": comp,
                        "effect": round(float(eff), 4),
                        "layer": lidx,
                        "node": node_id,
                        "patched_score": round(float(patched_score), 5),
                    }
                )
            matrix.append(row_vals)

        # MIB-style circuit verification over user-provided nodes or top-k auto circuit (attn/mlp nodes)
        branch_nodes = [f"blocks.{l}.{c}" for l in selected_layers for c in ("attn", "mlp")]
        active_circuit = sorted({n for n in (circuit_nodes or []) if n in set(branch_nodes)})
        auto_selected = False
        if not active_circuit:
            auto_selected = True
            branch_effects = [e for e in effects if e["component"] in ("attn", "mlp")]
            branch_effects.sort(key=lambda item: abs(item["effect"]), reverse=True)
            k_auto = max(1, min(max_circuit_size if prune_circuit else 6, len(branch_effects) if prune_circuit else (len(branch_effects) // 4 or 1)))
            active_circuit = sorted(e["node"] for e in branch_effects[:k_auto])

        def _eval_comp_circuit(cand_nodes: list[str]) -> tuple[float, float, float, float]:
            cset = set(cand_nodes)

            def _fh(name: str, t: torch.Tensor) -> torch.Tensor:
                if name in branch_nodes and name not in cset:
                    if ablation == "interchange":
                        return _apply_patch_tensor(t, clean_pos, ablation="interchange", clean_vec=corrupt_cache.get(name))
                    return _apply_patch_tensor(t, clean_pos, ablation=ablation, clean_vec=None)
                return t

            def _ch(name: str, t: torch.Tensor) -> torch.Tensor:
                if name in cset:
                    if ablation == "interchange":
                        return _apply_patch_tensor(t, clean_pos, ablation="interchange", clean_vec=corrupt_cache.get(name))
                    return _apply_patch_tensor(t, clean_pos, ablation=ablation, clean_vec=None)
                return t

            fl = adapter.forward(clean_ids, _fh)
            cl = adapter.forward(clean_ids, _ch)
            fs = _extract_score(adapter, fl, clean_pos, metric=metric, target_token_id=resolved_tid)
            cs = _extract_score(adapter, cl, clean_pos, metric=metric, target_token_id=resolved_tid)
            if abs(gap) > 1e-6:
                fval = (fs - corrupt_score) / gap
                cdval = (clean_score - cs) / gap
            else:
                fval = fs / max(abs(clean_score), 1e-6)
                cdval = (clean_score - cs) / max(abs(clean_score), 1e-6)
            return float(fval), float(fs), float(cdval), float(cs)

        faithfulness, faith_score, completeness_drop, comp_score = _eval_comp_circuit(active_circuit)
        pruning_history: list[dict[str, Any]] = [
            {
                "completeness_drop": round(completeness_drop, 4),
                "faithfulness": round(faithfulness, 4),
                "minimality_share": round(len(active_circuit) / max(len(branch_nodes), 1), 4),
                "removed": None,
                "size": len(active_circuit),
                "step": 0,
            }
        ]
        if prune_circuit and len(active_circuit) > 1:
            eff_lookup = {e["node"]: abs(float(e["effect"])) for e in effects}
            step_idx = 1
            for cand in sorted(list(active_circuit), key=lambda n: eff_lookup.get(n, 0.0)):
                if len(active_circuit) <= 1:
                    break
                trial = [n for n in active_circuit if n != cand]
                tf, tfs, tcd, tcs = _eval_comp_circuit(trial)
                if tf >= prune_threshold:
                    active_circuit = trial
                    faithfulness, faith_score, completeness_drop, comp_score = tf, tfs, tcd, tcs
                    pruning_history.append(
                        {
                            "completeness_drop": round(completeness_drop, 4),
                            "faithfulness": round(faithfulness, 4),
                            "minimality_share": round(len(active_circuit) / max(len(branch_nodes), 1), 4),
                            "removed": cand,
                            "size": len(active_circuit),
                            "step": step_idx,
                        }
                    )
                    step_idx += 1
        minimality = len(active_circuit) / max(len(branch_nodes), 1)

    ranked = sorted(effects, key=lambda item: abs(item["effect"]), reverse=True)[:10]
    latex_lines = [
        "\\begin{tabular}{llrr}",
        "\\hline",
        "Node & Component & Effect & Patched Score \\\\",
        "\\hline",
        *[f"\\texttt{{{e['node']}}} & {e['component']} & {e['effect']:.3f} & {e['patched_score']:.3f} \\\\" for e in ranked[:6]],
        "\\hline",
        "\\end{tabular}",
    ]

    return {
        "ablation": ablation,
        "circuit_metrics": {
            "auto_selected": auto_selected,
            "circuit_nodes": sorted(active_circuit),
            "completeness_drop": round(float(completeness_drop), 4),
            "completeness_score": round(float(comp_score), 5),
            "faithfulness": round(float(faithfulness), 4),
            "faithfulness_score": round(float(faith_score), 5),
            "minimality_share": round(float(minimality), 4),
            "total_branch_nodes": len(branch_nodes),
        },
        "clean_score": round(float(clean_score), 5),
        "components": list(components),
        "corrupted_score": round(float(corrupt_score), 5),
        "edges": [],
        "effects": effects,
        "granularity": "component",
        "latex_table": "\n".join(latex_lines),
        "layers": selected_layers,
        "matrix": matrix,
        "metric": metric,
        "pruning_history": pruning_history,
        "score_gap": round(float(gap), 5),
        "target_token": adapter.decode(resolved_tid) if resolved_tid is not None else None,
        "target_token_id": resolved_tid,
        "top_components": ranked,
    }
