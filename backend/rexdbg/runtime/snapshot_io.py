"""SafeTensors snapshot serialization and bounded 2-D slicing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save as save_safetensors

from rexdbg.hashing import sha256_bytes


class SliceError(ValueError):
    """Invalid slice coordinates or shape."""


class SliceTooLargeError(ValueError):
    """Requested slice exceeds max_preview_elements."""


def serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a detached contiguous CPU copy to SafeTensors bytes."""
    clean = tensor.detach().cpu().contiguous()
    return save_safetensors({"tensor": clean})


def write_snapshot_file(workspace: Path, run_id: str, seq: int, data: bytes) -> tuple[str, int, str]:
    """Write snapshot bytes atomically via .tmp on the same volume."""
    relative = Path("runs") / run_id / f"{seq}.safetensors"
    destination = Path(workspace) / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".safetensors.tmp")
    temporary.write_bytes(data)
    if temporary.read_bytes() != data:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("snapshot verification failed")
    temporary.replace(destination)
    return relative.as_posix(), len(data), sha256_bytes(data)


def read_snapshot_tensor(path: Path) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        if not keys:
            raise SliceError("snapshot contains no tensor")
        return sf.get_tensor(keys[0])


def slice_snapshot(
    path: Path,
    axes: list[int],
    fixed: dict[int, int] | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    col_start: int | None = None,
    col_end: int | None = None,
    max_elements: int = 4096,
    axis_names: list[str] | None = None,
) -> dict[str, Any]:
    """Extract a bounded 2-D slice with nonfinite mask and JSON-safe nulls."""
    tensor = read_snapshot_tensor(path)
    ndim = tensor.ndim
    shape = list(tensor.shape)
    if ndim < 2:
        raise SliceError("snapshot tensor must have at least 2 dimensions")
    if len(axes) != 2:
        raise SliceError("exactly two display axes are required")
    row_axis, col_axis = axes
    if row_axis == col_axis:
        raise SliceError("axes must be distinct")
    if not (0 <= row_axis < ndim and 0 <= col_axis < ndim):
        raise SliceError("axis index out of range")

    fixed_map = {int(k): int(v) for k, v in (fixed or {}).items()}
    for axis in fixed_map:
        if axis in (row_axis, col_axis):
            raise SliceError(f"axis {axis} cannot be both fixed and selected")
        if axis < 0 or axis >= ndim:
            raise SliceError(f"fixed axis {axis} out of range")

    resolved_fixed: dict[int, int] = {}
    slices: list[Any] = [slice(None)] * ndim
    for axis in range(ndim):
        if axis in (row_axis, col_axis):
            continue
        idx = fixed_map.get(axis, 0)
        if idx < 0 or idx >= shape[axis]:
            raise SliceError(f"fixed index {idx} out of bounds for axis {axis} of size {shape[axis]}")
        resolved_fixed[axis] = idx
        slices[axis] = idx

    view = tensor[tuple(slices)]
    # After indexing all non-(row_axis, col_axis) dimensions, only 2 dims remain.
    # If row_axis > col_axis in original tensor, transpose so rows come first.
    if row_axis > col_axis:
        view = view.transpose(0, 1)

    total_rows, total_cols = int(view.shape[0]), int(view.shape[1])
    r0 = 0 if row_start is None else row_start
    r1 = total_rows if row_end is None else row_end
    c0 = 0 if col_start is None else col_start
    c1 = total_cols if col_end is None else col_end

    if r0 < 0 or r1 > total_rows or r0 >= r1:
        raise SliceError(f"invalid row range [{r0}, {r1}) for size {total_rows}")
    if c0 < 0 or c1 > total_cols or c0 >= c1:
        raise SliceError(f"invalid col range [{c0}, {c1}) for size {total_cols}")

    elements = (r1 - r0) * (c1 - c0)
    if elements > max_elements:
        raise SliceTooLargeError(
            f"requested slice has {elements} elements, exceeding limit {max_elements}"
        )

    sub = view[r0:r1, c0:c1].detach().float().cpu().tolist()
    values: list[list[float | None]] = []
    nonfinite: list[list[bool]] = []
    for row in sub:
        val_row: list[float | None] = []
        nf_row: list[bool] = []
        for x in row:
            is_fin = math.isfinite(x)
            val_row.append(float(x) if is_fin else None)
            nf_row.append(not is_fin)
        values.append(val_row)
        nonfinite.append(nf_row)

    row_label = axis_names[row_axis] if axis_names and row_axis < len(axis_names) else f"axis_{row_axis}"
    col_label = axis_names[col_axis] if axis_names and col_axis < len(axis_names) else f"axis_{col_axis}"
    return {
        "axes": [row_axis, col_axis],
        "axis_labels": {
            "col": col_label,
            "cols": [str(c) for c in range(c0, c1)],
            "row": row_label,
            "rows": [str(r) for r in range(r0, r1)],
        },
        "col_range": [c0, c1],
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "fixed": {str(k): v for k, v in resolved_fixed.items()},
        "full_shape": shape,
        "nonfinite": nonfinite,
        "row_range": [r0, r1],
        "shape": [r1 - r0, c1 - c0],
        "values": values,
    }
