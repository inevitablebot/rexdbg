"""Persistent reverse-engineering symbols, labels, and comments for neurons, heads, and residual dimensions."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rexdbg.hashing import canonical_dumps

_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9._:\-\[\]]{1,96}$")
_MODEL_KEY_RE = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")


def _symbols_root(workspace: Path) -> Path:
    d = Path(workspace) / "symbols"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _symbols_file(workspace: Path, model_id: str) -> Path:
    key = model_id[:16] if len(model_id) >= 16 else model_id
    if not _MODEL_KEY_RE.match(key):
        raise ValueError("invalid model_id for symbols lookup")
    return _symbols_root(workspace) / f"{key}.json"


def _load_map(workspace: Path, model_id: str) -> dict[str, dict[str, Any]]:
    fp = _symbols_file(workspace, model_id)
    if not fp.is_file():
        return {}
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_map(workspace: Path, model_id: str, data: dict[str, dict[str, Any]]) -> None:
    fp = _symbols_file(workspace, model_id)
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_bytes(canonical_dumps(data).encode("utf-8"))
    tmp.replace(fp)


def list_symbols(workspace: Path, model_id: str) -> list[dict[str, Any]]:
    data = _load_map(workspace, model_id)
    rows = list(data.values())
    rows.sort(key=lambda r: str(r.get("target_id", "")))
    return rows


def get_symbol_map(workspace: Path, model_id: str) -> dict[str, dict[str, Any]]:
    return _load_map(workspace, model_id)


def upsert_symbol(
    workspace: Path,
    model_id: str,
    target_id: str,
    *,
    label: str,
    comment: str = "",
    color: str = "#00ff9c",
    tag: str = "re",
) -> dict[str, Any]:
    tid = str(target_id).strip()
    if not _TARGET_ID_RE.match(tid):
        raise ValueError(f"invalid symbol target_id: {tid}")
    clean_label = str(label).strip()[:80]
    if not clean_label:
        raise ValueError("symbol label cannot be empty")
    data = _load_map(workspace, model_id)
    rec = {
        "color": str(color).strip()[:24] or "#00ff9c",
        "comment": str(comment).strip()[:500],
        "label": clean_label,
        "model_id": model_id,
        "tag": str(tag).strip()[:32] or "re",
        "target_id": tid,
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    data[tid] = rec
    _save_map(workspace, model_id, data)
    return rec


def delete_symbol(workspace: Path, model_id: str, target_id: str) -> bool:
    tid = str(target_id).strip()
    data = _load_map(workspace, model_id)
    if tid not in data:
        return False
    del data[tid]
    _save_map(workspace, model_id, data)
    return True
