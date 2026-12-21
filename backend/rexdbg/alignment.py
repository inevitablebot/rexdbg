"""Cross-checkpoint representation alignment: Linear CKA matrix, Orthogonal Procrustes, and refusal-direction transfer."""
from __future__ import annotations

import math
from typing import Any

import torch

from rexdbg.runtime.session import last_position
from rexdbg.steering import capture_layer_last_token


def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Centered Linear CKA between `[N, d1]` and `[N, d2]` (Kornblith et al. 2019)."""
    if x.shape[0] < 2 or y.shape[0] < 2:
        return 0.0
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    yc = y.float() - y.float().mean(dim=0, keepdim=True)
    gram_x = xc @ xc.T
    gram_y = yc @ yc.T
    hsic = float((gram_x * gram_y).sum().item())
    denom = math.sqrt(max(float((gram_x * gram_x).sum().item()), 1e-12) * max(float((gram_y * gram_y).sum().item()), 1e-12))
    val = hsic / max(denom, 1e-12)
    return max(0.0, min(1.0, val))


def _procrustes_fit(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
    """Solve min_R ||X R - Y||_F s.t. R in O(d). Returns `(R, rel_error, mean_cos_after, mean_angle_deg)`."""
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    yc = y.float() - y.float().mean(dim=0, keepdim=True)
    m = xc.T @ yc
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    r = u @ vh
    xr = xc @ r
    err = float(torch.linalg.vector_norm(xr - yc).item()) / max(float(torch.linalg.vector_norm(yc).item()), 1e-12)
    # Cosine similarity per sample after Procrustes rotation
    n_xr = xr.norm(dim=-1).clamp_min(1e-8)
    n_yc = yc.norm(dim=-1).clamp_min(1e-8)
    cos_vals = ((xr * yc).sum(dim=-1) / (n_xr * n_yc)).clamp(-1.0, 1.0)
    mean_cos = float(cos_vals.mean().item())
    # Rotation angle on the active (non-null) singular subspace so rank-deficient prompt sets
    # don't mix arbitrary null-space singular vectors into the trace angle.
    if s.numel() > 0 and float(s[0].item()) > 1e-8:
        active = s > (1e-5 * s[0])
        k = int(active.sum().item())
        if k > 0:
            uk = u[:, active]
            vhk = vh[active, :]
            active_trace = float((uk * vhk.T).sum().item())
            avg_cos_theta = max(-1.0, min(1.0, active_trace / k))
        else:
            avg_cos_theta = 1.0
    else:
        avg_cos_theta = 1.0
    angle_deg = math.degrees(math.acos(avg_cos_theta))
    return r, err, mean_cos, angle_deg


def _collect_all_layers(adapter: Any, prompts: list[str], prompt_mode: str, num_layers: int) -> dict[int, torch.Tensor]:
    pad_id = getattr(adapter, "pad_token_id", 0)
    store: dict[int, list[torch.Tensor]] = {l: [] for l in range(num_layers)}
    with torch.no_grad():
        for p in prompts:
            ids = adapter.encode(p, strict=True, prompt_mode=prompt_mode)
            pos = last_position(ids, pad_token_id=pad_id)

            def _cap(name: str, t: torch.Tensor) -> torch.Tensor:
                if name.startswith("blocks.") and name.endswith(".out"):
                    li = int(name.split(".")[1])
                    if li in store:
                        store[li].append(t[0, pos, :].detach().float().cpu().clone())
                return t

            adapter.forward(ids, _cap)
    return {l: torch.stack(vs, dim=0) for l, vs in store.items() if vs}


def run_cross_checkpoint_alignment(
    adapter_a: Any,
    adapter_b: Any,
    *,
    label_a: str,
    label_b: str,
    prompts: list[str],
    refusal_prompts_a: list[str] | None = None,
    benign_prompts_b: list[str] | None = None,
    prompt_mode: str = "auto",
) -> dict[str, Any]:
    """Compute cross-checkpoint Linear CKA matrix, Orthogonal Procrustes fit, and refusal-direction transfer."""
    clean_p = [p.strip() for p in prompts if str(p).strip()]
    if len(clean_p) < 2:
        raise ValueError("CKA/Procrustes alignment requires at least 2 prompts")

    cfg_a = getattr(adapter_a, "config", None) or getattr(getattr(adapter_a, "model", None), "config", None)
    cfg_b = getattr(adapter_b, "config", None) or getattr(getattr(adapter_b, "model", None), "config", None)
    la = int(getattr(cfg_a, "layers", 0) or (cfg_a.get("layers", 0) if isinstance(cfg_a, dict) else 0))
    lb = int(getattr(cfg_b, "layers", 0) or (cfg_b.get("layers", 0) if isinstance(cfg_b, dict) else 0))
    da = int(getattr(cfg_a, "width", 0) or (cfg_a.get("width", 0) if isinstance(cfg_a, dict) else 0))
    db = int(getattr(cfg_b, "width", 0) or (cfg_b.get("width", 0) if isinstance(cfg_b, dict) else 0))

    acts_a = _collect_all_layers(adapter_a, clean_p, prompt_mode, la)
    acts_b = _collect_all_layers(adapter_b, clean_p, prompt_mode, lb)

    cka_matrix: list[list[float]] = []
    for i in range(la):
        row = [round(_linear_cka(acts_a[i], acts_b[j]), 4) for j in range(lb)]
        cka_matrix.append(row)

    diag_len = min(la, lb)
    diagonal_cka = [cka_matrix[i][i] for i in range(diag_len)]
    mean_diag_cka = sum(diagonal_cka) / max(len(diagonal_cka), 1)

    procrustes_layers: list[dict[str, Any]] = []
    direction_transfer: dict[str, Any] | None = None
    if da == db and diag_len > 0:
        for i in range(diag_len):
            _r, err, mcos, ang = _procrustes_fit(acts_a[i], acts_b[i])
            procrustes_layers.append(
                {
                    "layer": i,
                    "mean_cos_after": round(mcos, 4),
                    "rel_error": round(err, 4),
                    "rotation_angle_deg": round(ang, 2),
                }
            )
        # Optional refusal direction transfer across the matched mid-late layer
        if refusal_prompts_a and benign_prompts_b:
            t_layer = max(0, min(diag_len - 1, round(diag_len * 0.62)))
            pa = [p.strip() for p in refusal_prompts_a if p.strip()]
            pb = [p.strip() for p in benign_prompts_b if p.strip()]
            if pa and pb:
                va_a = torch.stack([capture_layer_last_token(adapter_a, adapter_a.encode(p, strict=True, prompt_mode=prompt_mode), t_layer) for p in pa]).mean(dim=0)
                vb_a = torch.stack([capture_layer_last_token(adapter_a, adapter_a.encode(p, strict=True, prompt_mode=prompt_mode), t_layer) for p in pb]).mean(dim=0)
                dir_a = (va_a - vb_a)
                dir_a = dir_a / dir_a.norm().clamp_min(1e-8)

                va_b = torch.stack([capture_layer_last_token(adapter_b, adapter_b.encode(p, strict=True, prompt_mode=prompt_mode), t_layer) for p in pa]).mean(dim=0)
                vb_b = torch.stack([capture_layer_last_token(adapter_b, adapter_b.encode(p, strict=True, prompt_mode=prompt_mode), t_layer) for p in pb]).mean(dim=0)
                dir_b = (va_b - vb_b)
                dir_b = dir_b / dir_b.norm().clamp_min(1e-8)

                r_mat, _, _, ang_deg = _procrustes_fit(acts_a[t_layer], acts_b[t_layer])
                rot_a = dir_a @ r_mat
                rot_a = rot_a / rot_a.norm().clamp_min(1e-8)
                direction_transfer = {
                    "cosine_after_procrustes": round(float(torch.dot(rot_a, dir_b).item()), 4),
                    "cosine_raw": round(float(torch.dot(dir_a, dir_b).item()), 4),
                    "layer": t_layer,
                    "rotation_angle_deg": round(ang_deg, 2),
                }

    rot_str = (
        "—"
        if not procrustes_layers
        else f"{sum(p['rotation_angle_deg'] for p in procrustes_layers) / len(procrustes_layers):.1f}$^\\circ$"
    )
    tr_str = (
        "—"
        if not direction_transfer
        else f"{direction_transfer['cosine_raw']:.3f} $\\to$ {direction_transfer['cosine_after_procrustes']:.3f}"
    )
    latex_row = (
        f"{label_a} vs {label_b} & {mean_diag_cka:.3f} & "
        f"{min(diagonal_cka) if diagonal_cka else 0.0:.3f} & "
        f"{rot_str} & {tr_str} \\\\"
    )
    return {
        "cka_matrix": cka_matrix,
        "diagonal_cka": diagonal_cka,
        "direction_transfer": direction_transfer,
        "label_a": label_a,
        "label_b": label_b,
        "layers_a": list(range(la)),
        "layers_b": list(range(lb)),
        "mean_diag_cka": round(mean_diag_cka, 4),
        "procrustes_layers": procrustes_layers,
        "width_match": da == db,
        "latex_row": latex_row,
    }
