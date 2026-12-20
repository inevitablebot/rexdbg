"""Small numeric summaries. Full tensors stay in snapshot files, not in events."""

from __future__ import annotations

import torch
from torch import Tensor


def summary_stats(tensor: Tensor) -> dict:
    nonfinite = int((~torch.isfinite(tensor)).sum().item())
    stats = {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "l2": None,
        "max": None,
        "mean": None,
        "min": None,
        "nonfinite": nonfinite,
        "shape": [int(size) for size in tensor.shape],
        "std": None,
    }
    if nonfinite or tensor.numel() == 0:
        return stats
    data = tensor.detach().float().cpu()
    stats["min"] = float(data.min().item())
    stats["max"] = float(data.max().item())
    stats["mean"] = float(data.mean().item())
    stats["std"] = float(data.std(unbiased=False).item())
    stats["l2"] = float(torch.linalg.vector_norm(data).item())
    return stats


def position_l2(name: str, tensor: Tensor, position: int) -> float | None:
    """Last-position L2. Attention uses the last query row across heads."""
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        return None
    data = tensor.detach().float()
    if name.endswith(".probs"):
        if data.ndim != 4 or position < 0 or position >= data.shape[2]:
            raise ValueError("attention statistic is unavailable")
        data = data[:, :, position, :]
    elif data.ndim >= 3:
        if position < 0 or position >= data.shape[1]:
            raise ValueError("position is outside this tensor")
        data = data[:, position, :]
    return float(torch.linalg.vector_norm(data).item())
