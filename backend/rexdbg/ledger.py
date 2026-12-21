"""Append-only immutable Research Experiment Ledger with SHA-256 entry fingerprints."""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rexdbg.hashing import canonical_dumps, sha256_json


def _ledger_path(workspace: Path) -> Path:
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=True)
    return root / "ledger.jsonl"


def append_ledger_entry(
    workspace: Path,
    *,
    kind: str,
    title: str,
    model_id: str | None = None,
    model_name: str = "",
    metrics: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry_id = f"exp-{secrets.token_hex(6)}"
    created = datetime.now(timezone.utc).isoformat()
    core = {
        "created": created,
        "entry_id": entry_id,
        "kind": str(kind).strip() or "experiment",
        "metrics": metrics or {},
        "model_id": model_id,
        "model_name": str(model_name or ""),
        "notes": str(notes or ""),
        "payload": payload or {},
        "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
        "title": str(title).strip() or entry_id,
    }
    digest = sha256_json(core)
    record = {**core, "sha256": digest}
    path = _ledger_path(workspace)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(canonical_dumps(record) + "\n")
    return record


def list_ledger_entries(
    workspace: Path,
    *,
    kind: str | None = None,
    model_id: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    path = _ledger_path(workspace)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if kind and rec.get("kind") != kind:
            continue
        if model_id and rec.get("model_id") != model_id:
            continue
        out.append(rec)
    out.reverse()
    return out[: max(1, min(limit, 500))]


def delete_ledger_entry(workspace: Path, entry_id: str) -> bool:
    path = _ledger_path(workspace)
    if not path.is_file():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    removed = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            kept.append(line)
            continue
        if rec.get("entry_id") == entry_id:
            removed = True
        else:
            kept.append(line)
    if removed:
        path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return removed
