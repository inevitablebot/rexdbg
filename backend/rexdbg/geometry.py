"""Multi-Concept Geometry Lab & Concept-Cone Atlas with joint Gram-Schmidt orthogonalization."""
from __future__ import annotations

import math
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from rexdbg.steering import (
    capture_layer_last_token,
    compute_diff_geometry,
    save_steering_vector,
)


def analyze_concept_geometry(
    adapter: Any,
    workspace: Path,
    *,
    model_id: str,
    concepts: list[dict[str, Any]],  # [{name, prompts_a, prompts_b}]
    layer: int | None = None,
    prompt_mode: str = "auto",
    target_concept: str | None = None,
    save_disentangled: bool = False,
) -> dict[str, Any]:
    """Build cross-concept cosine matrix, 3-D PCA activation atlas, and jointly orthogonalized vector."""
    if len(concepts) < 2:
        raise ValueError("Concept Geometry Lab requires at least 2 concept pairs")

    cfg = getattr(adapter, "config", None) or getattr(getattr(adapter, "model", None), "config", None)
    num_layers = int(getattr(cfg, "layers", 0) or (cfg.get("layers", 0) if isinstance(cfg, dict) else 0))
    layer_idx = layer if (layer is not None and 0 <= layer < num_layers) else max(0, min(num_layers - 1, round(num_layers * 0.62)))

    concept_names: list[str] = []
    unit_dirs: list[torch.Tensor] = []
    raw_dirs: list[torch.Tensor] = []
    summaries: list[dict[str, Any]] = []
    all_vecs: list[torch.Tensor] = []
    point_meta: list[dict[str, Any]] = []

    for c in concepts:
        cname = str(c.get("name") or "").strip() or f"concept_{len(concept_names)}"
        pa = [str(p).strip() for p in (c.get("prompts_a") or []) if str(p).strip()]
        pb = [str(p).strip() for p in (c.get("prompts_b") or []) if str(p).strip()]
        if not pa or not pb:
            raise ValueError(f"concept '{cname}' requires non-empty prompts_a and prompts_b")

        va = [capture_layer_last_token(adapter, adapter.encode(p, strict=True, prompt_mode=prompt_mode), layer_idx) for p in pa]
        vb = [capture_layer_last_token(adapter, adapter.encode(p, strict=True, prompt_mode=prompt_mode), layer_idx) for p in pb]
        mu_a = torch.stack(va, dim=0).mean(dim=0)
        mu_b = torch.stack(vb, dim=0).mean(dim=0)
        diff = mu_a - mu_b
        dnorm = float(diff.norm().item())
        if dnorm <= 1e-8:
            raise ValueError(f"concept '{cname}' has near-zero mean difference norm")
        unit = (diff / dnorm).contiguous()
        geom = compute_diff_geometry(va, vb)

        proj_a = [float(torch.dot(v, unit).item()) for v in va]
        proj_b = [float(torch.dot(v, unit).item()) for v in vb]
        concept_names.append(cname)
        raw_dirs.append(diff)
        unit_dirs.append(unit)
        summaries.append(
            {
                "diff_norm": round(dnorm, 4),
                "effective_rank": float(geom.get("effective_rank", 0.0)),
                "name": cname,
                "prompt_count_a": len(pa),
                "prompt_count_b": len(pb),
                "separability": round((sum(proj_a) / len(proj_a)) - (sum(proj_b) / len(proj_b)), 4),
                "stable_rank": float(geom.get("stable_rank", 0.0)),
            }
        )
        for p_txt, v in zip(pa, va):
            all_vecs.append(v)
            point_meta.append({"concept": cname, "prompt": p_txt, "side": "A"})
        for p_txt, v in zip(pb, vb):
            all_vecs.append(v)
            point_meta.append({"concept": cname, "prompt": p_txt, "side": "B"})

    # Cross-concept Cosine Interference Matrix
    k_c = len(unit_dirs)
    cosine_matrix: list[list[float]] = []
    for i in range(k_c):
        row = [round(float(torch.dot(unit_dirs[i], unit_dirs[j]).item()), 4) for j in range(k_c)]
        cosine_matrix.append(row)

    # 3-D PCA spectral embedding of all concept prompt activations
    mat = torch.stack(all_vecs, dim=0).float()
    centered = mat - mat.mean(dim=0, keepdim=True)
    _u, s, vh = torch.linalg.svd(centered, full_matrices=False)
    coords_3d = centered @ vh[: min(3, vh.shape[0])].T
    if coords_3d.shape[1] < 3:
        pad = torch.zeros((coords_3d.shape[0], 3 - coords_3d.shape[1]), dtype=torch.float32)
        coords_3d = torch.cat([coords_3d, pad], dim=1)
    s2 = (s * s).clamp_min(0.0)
    tot_var = float(s2.sum().item()) or 1.0
    pca_var = [round(float((s2[i] / tot_var).item()), 4) if i < s2.numel() else 0.0 for i in range(3)]
    atlas_points = [
        {
            **meta,
            "x": round(float(coords_3d[idx, 0].item()), 4),
            "y": round(float(coords_3d[idx, 1].item()), 4),
            "z": round(float(coords_3d[idx, 2].item()), 4),
        }
        for idx, meta in enumerate(point_meta)
    ]

    # Joint Gram-Schmidt Orthogonalization: isolate target_concept orthogonal to ALL other concepts
    tgt_name = target_concept if (target_concept in concept_names) else concept_names[0]
    t_idx = concept_names.index(tgt_name)
    others = [unit_dirs[i] for i in range(k_c) if i != t_idx]
    other_names = [concept_names[i] for i in range(k_c) if i != t_idx]

    v_raw = unit_dirs[t_idx].clone()
    if others:
        prot_mat = torch.stack(others, dim=1)  # [d, k-1]
        q_orth, _ = torch.linalg.qr(prot_mat, mode="reduced")
        v_perp = v_raw - q_orth @ (q_orth.T @ v_raw)
    else:
        v_perp = v_raw.clone()
    retention = float(v_perp.norm().item())
    if retention <= 1e-6:
        raise ValueError(f"target concept '{tgt_name}' lies completely in the span of protected concepts")
    v_perp_unit = (v_perp / retention).contiguous()
    residual_cosines = {
        name: round(float(torch.dot(v_perp_unit, unit_dirs[concept_names.index(name)]).item()), 6)
        for name in other_names
    }

    saved_vector: dict[str, Any] | None = None
    if save_disentangled:
        vector_id = f"stv-{secrets.token_hex(6)}"
        tgt_c = concepts[t_idx]
        meta = {
            "cosine_to_protect": max((abs(v) for v in residual_cosines.values()), default=0.0),
            "created": datetime.now(timezone.utc).isoformat(),
            "diff_norm": round(float(raw_dirs[t_idx].norm().item()) * retention, 4),
            "effective_rank": summaries[t_idx]["effective_rank"],
            "explained_variance": [],
            "layer": layer_idx,
            "mean_proj_a": summaries[t_idx]["separability"],
            "mean_proj_b": 0.0,
            "mean_proj_c": 0.0,
            "method": "biprojected",
            "model_id": model_id,
            "prompt_count_a": summaries[t_idx]["prompt_count_a"],
            "prompt_count_b": summaries[t_idx]["prompt_count_b"],
            "prompt_count_c": sum(summaries[concept_names.index(n)]["prompt_count_a"] for n in other_names),
            "prompt_mode": prompt_mode,
            "prompts_a": [str(p).strip() for p in (tgt_c.get("prompts_a") or []) if str(p).strip()],
            "prompts_b": [str(p).strip() for p in (tgt_c.get("prompts_b") or []) if str(p).strip()],
            "prompts_c": other_names,
            "rank": 1,
            "singular_values": [],
            "stable_rank": summaries[t_idx]["stable_rank"],
        }
        saved_vector = save_steering_vector(
            workspace,
            vector_id=vector_id,
            direction=v_perp_unit,
            meta=meta,
            protect_direction=others[0] if others else None,
        )

    latex_lines = [
        "\\begin{tabular}{l" + "r" * k_c + "}",
        "\\hline",
        "Concept & " + " & ".join(concept_names) + " \\\\",
        "\\hline",
        *[
            f"{concept_names[i]} & " + " & ".join(f"{cosine_matrix[i][j]:.2f}" for j in range(k_c)) + " \\\\"
            for i in range(k_c)
        ],
        "\\hline",
        "\\end{tabular}",
    ]

    return {
        "atlas_points": atlas_points,
        "concept_names": concept_names,
        "concepts": summaries,
        "cosine_matrix": cosine_matrix,
        "disentangled": {
            "protected_concepts": other_names,
            "residual_cosines": residual_cosines,
            "saved_vector": saved_vector,
            "signal_retention": round(retention, 4),
            "target_concept": tgt_name,
        },
        "latex_table": "\n".join(latex_lines),
        "layer": layer_idx,
        "pca_explained_variance": pca_var,
    }
