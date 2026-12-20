"""SQLite storage layer. Single writer in API process, foreign keys enabled."""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rexdbg.hashing import canonical_dumps

TERMINAL_RUNS = ("complete", "cancelled", "failed")
TERMINAL_BRANCHES = ("ready", "failed")
TERMINAL_EVALS = ("complete", "failed")


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            self._conns.append(conn)
        return self._local.conn

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()

    @contextmanager
    def tx(self):
        with self._write_lock:
            conn = self._get_conn()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                meipass = getattr(sys, "_MEIPASS", None)
                migrations_dir = (
                    Path(meipass) / "migrations"
                    if meipass and (Path(meipass) / "migrations").is_dir()
                    else Path(__file__).parent.parent / "migrations"
                )
                for mig in sorted(migrations_dir.glob("*.sql")):
                    conn.executescript(mig.read_text(encoding="utf-8"))
            elif version != 1:
                raise RuntimeError(f"Unsupported schema version {version}")

    # --- Models ---
    def add_model(
        self,
        model_id: str,
        parent: str | None,
        manifest: dict,
        tensor_hash: str,
        relpath: str,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO models(id, parent, manifest, tensor_hash, relpath) VALUES (?,?,?,?,?)",
                (model_id, parent, canonical_dumps(manifest), tensor_hash, relpath),
            )

    def get_model(self, model_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["manifest"] = json.loads(d["manifest"])
        return d

    def list_models(self) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute("SELECT id, parent, manifest, tensor_hash, relpath FROM models ORDER BY rowid ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["manifest"] = json.loads(d["manifest"])
            out.append(d)
        return out

    # --- Runs ---
    def create_run(self, run_id: str, model_id: str, request: dict, created: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO runs(id, model, request, state, last_seq, created, result, error) VALUES (?,?,?,'queued',0,?,NULL,NULL)",
                (run_id, model_id, canonical_dumps(request), created),
            )

    def update_run_state(
        self,
        run_id: str,
        state: str,
        last_seq: int | None = None,
        result: dict | None = None,
        error: dict | None = None,
    ) -> None:
        with self.tx() as conn:
            if last_seq is not None:
                conn.execute("UPDATE runs SET state=?, last_seq=? WHERE id=?", (state, last_seq, run_id))
            else:
                conn.execute("UPDATE runs SET state=? WHERE id=?", (state, run_id))
            if result is not None:
                conn.execute("UPDATE runs SET result=? WHERE id=?", (canonical_dumps(result), run_id))
            if error is not None:
                conn.execute("UPDATE runs SET error=? WHERE id=?", (canonical_dumps(error), run_id))

    def get_run(self, run_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT id as run_id, model, request, state, last_seq, created, result, error FROM runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["request"] = json.loads(d["request"])
        d["result"] = json.loads(d["result"]) if d.get("result") else None
        d["error"] = json.loads(d["error"]) if d.get("error") else None
        d["pause_id"] = None
        if d["state"] == "paused":
            p = conn.execute(
                "SELECT payload FROM events WHERE run=? AND kind='paused' ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if p:
                d["pause_id"] = json.loads(p["payload"]).get("pause_id")
        return d

    def list_runs(self, model_id: str | None = None, limit: int = 100) -> list[dict]:
        conn = self._get_conn()
        if model_id:
            rows = conn.execute(
                "SELECT id as run_id, model, request, state, last_seq, created, result, error "
                "FROM runs WHERE model=? ORDER BY created DESC, rowid DESC LIMIT ?",
                (model_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id as run_id, model, request, state, last_seq, created, result, error "
                "FROM runs ORDER BY created DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["request"] = json.loads(d["request"])
            d["result"] = json.loads(d["result"]) if d.get("result") else None
            d["error"] = json.loads(d["error"]) if d.get("error") else None
            out.append(d)
        return out

    def active_job(self) -> tuple[str, str] | None:
        conn = self._get_conn()
        r = conn.execute(
            "SELECT id FROM runs WHERE state NOT IN ('complete','cancelled','failed') LIMIT 1"
        ).fetchone()
        if r:
            return ("run", r["id"])
        b = conn.execute(
            "SELECT id FROM branches WHERE state NOT IN ('ready','failed') LIMIT 1"
        ).fetchone()
        if b:
            return ("branch", b["id"])
        e = conn.execute(
            "SELECT id FROM evaluations WHERE state NOT IN ('complete','failed') LIMIT 1"
        ).fetchone()
        if e:
            return ("evaluation", e["id"])
        return None

    # --- Events & Snapshots ---
    def append_event(
        self,
        run_id: str,
        seq: int,
        kind: str,
        payload: dict,
        snapshot: dict | None = None,
        run_state: str | None = None,
        result: dict | None = None,
        error: dict | None = None,
    ) -> int:
        state_map = {
            "queued": "queued",
            "running": "running",
            "boundary": "running",
            "capture_skipped": "running",
            "token": "running",
            "pausing": "pausing",
            "paused": "paused",
            "cancelling": "cancelling",
            "cancelled": "cancelled",
            "complete": "complete",
            "failed": "failed",
        }
        next_state = run_state or state_map[kind]
        with self.tx() as conn:
            row = conn.execute("SELECT last_seq FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            assigned_seq = seq if seq > int(row["last_seq"]) else int(row["last_seq"]) + 1
            conn.execute(
                "INSERT INTO events(run, seq, kind, payload) VALUES (?,?,?,?)",
                (run_id, assigned_seq, kind, canonical_dumps(payload)),
            )
            if snapshot is not None:
                conn.execute(
                    "INSERT INTO snapshots(id, run, seq, relpath, bytes, digest) VALUES (?,?,?,?,?,?)",
                    (
                        snapshot["id"],
                        run_id,
                        assigned_seq,
                        snapshot["relpath"],
                        int(snapshot["bytes"]),
                        snapshot["digest"],
                    ),
                )
            conn.execute(
                "UPDATE runs SET last_seq=?, state=? WHERE id=?",
                (assigned_seq, next_state, run_id),
            )
            if result is not None:
                conn.execute(
                    "UPDATE runs SET result=? WHERE id=?",
                    (canonical_dumps(result), run_id),
                )
            if error is not None:
                conn.execute(
                    "UPDATE runs SET error=? WHERE id=?",
                    (canonical_dumps(error), run_id),
                )
        return assigned_seq

    def get_events(self, run_id: str, after: int = 0, limit: int = 500) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT run, seq, kind, payload FROM events WHERE run=? AND seq > ? ORDER BY seq ASC LIMIT ?",
            (run_id, after, limit),
        ).fetchall()
        return [
            {
                "run_id": r["run"],
                "seq": int(r["seq"]),
                "kind": r["kind"],
                "data": json.loads(r["payload"]),
            }
            for r in rows
        ]

    def get_all_events_raw(self, run_id: str) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT seq, kind, payload FROM events WHERE run=? ORDER BY seq ASC",
            (run_id,),
        ).fetchall()
        return [
            {"seq": int(r["seq"]), "kind": r["kind"], "payload": r["payload"]}
            for r in rows
        ]

    def get_snapshot(self, snapshot_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM snapshots WHERE id=?", (snapshot_id,)).fetchone()
        return dict(row) if row else None

    def get_snapshots_for_run(self, run_id: str) -> dict[int, dict]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM snapshots WHERE run=? ORDER BY seq ASC", (run_id,)
        ).fetchall()
        return {int(r["seq"]): dict(r) for r in rows}

    # --- Branches ---
    def create_branch(self, branch_id: str, parent: str, reference: str, spec: dict, state: str = "queued") -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO branches(id, parent, reference, spec, result, state, diff) VALUES (?,?,?,?,NULL,?,NULL)",
                (branch_id, parent, reference, canonical_dumps(spec), state),
            )

    def update_branch(
        self,
        branch_id: str,
        state: str,
        result: str | None = None,
        diff: dict | None = None,
    ) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE branches SET state=? WHERE id=?", (state, branch_id))
            if result is not None:
                conn.execute("UPDATE branches SET result=? WHERE id=?", (result, branch_id))
            if diff is not None:
                conn.execute("UPDATE branches SET diff=? WHERE id=?", (canonical_dumps(diff), branch_id))

    def get_branch(self, branch_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM branches WHERE id=?", (branch_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["spec"] = json.loads(d["spec"])
        d["diff"] = json.loads(d["diff"]) if d.get("diff") else None
        return d

    def list_branches(self, limit: int = 100) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM branches ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["spec"] = json.loads(d["spec"])
            d["diff"] = json.loads(d["diff"]) if d.get("diff") else None
            out.append(d)
        return out

    # --- Evaluations ---
    def create_evaluation(self, eval_id: str, spec: dict, state: str = "queued") -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO evaluations(id, spec, state, summary) VALUES (?,?,?,NULL)",
                (eval_id, canonical_dumps(spec), state),
            )

    def update_evaluation(self, eval_id: str, state: str, summary: dict | None = None) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE evaluations SET state=?, summary=? WHERE id=?",
                (state, canonical_dumps(summary) if summary is not None else None, eval_id),
            )

    def get_evaluation(self, eval_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM evaluations WHERE id=?", (eval_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["spec"] = json.loads(d["spec"])
        d["summary"] = json.loads(d["summary"]) if d.get("summary") else None
        return d

    def list_evaluations(self, limit: int = 100) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM evaluations ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["spec"] = json.loads(d["spec"])
            d["summary"] = json.loads(d["summary"]) if d.get("summary") else None
            out.append(d)
        return out

    def append_outcomes(self, eval_id: str, rows: list[dict]) -> None:
        with self.tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO outcomes(evaluation, condition, item, predicted, expected, error) "
                "VALUES (?,?,?,?,?,?)",
                [
                    (eval_id, r["condition"], r["item"], r.get("predicted"), r["expected"], r.get("error"))
                    for r in rows
                ],
            )

    def get_outcomes(self, eval_id: str) -> list[dict]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM outcomes WHERE evaluation=? ORDER BY condition, item", (eval_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Commands ---
    def record_command(self, cmd_id: str, run_id: str, request: dict, response: dict) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO commands(id, run, request, response) VALUES (?,?,?,?)",
                (cmd_id, run_id, canonical_dumps(request), canonical_dumps(response)),
            )

    def get_command(self, cmd_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT run, request, response FROM commands WHERE id=?", (cmd_id,)).fetchone()
        if not row:
            return None
        return {
            "run_id": row["run"],
            "request": row["request"],
            "response": json.loads(row["response"]),
        }

    def get_command_response(self, cmd_id: str) -> dict | None:
        cmd = self.get_command(cmd_id)
        return cmd["response"] if cmd else None

    # --- Recovery ---
    def mark_interrupted_failed(self, workspace: Path | None = None) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE runs SET state='failed', error=? WHERE state NOT IN ('complete','cancelled','failed')",
                (canonical_dumps({"code": "INTERRUPTED", "message": "Server restart", "retryable": True}),),
            )
            conn.execute(
                "UPDATE evaluations SET state='failed' WHERE state NOT IN ('complete','failed')"
            )
            conn.execute(
                "UPDATE branches SET state='failed' WHERE state NOT IN ('ready','failed')"
            )
            if workspace is not None:
                self._cleanup_staging(conn, Path(workspace))
                self._quarantine_orphans(Path(workspace))

    def _cleanup_staging(self, conn: sqlite3.Connection, workspace: Path) -> None:
        ready_branches = {
            row["id"] for row in conn.execute("SELECT id FROM branches WHERE state='ready'")
        }
        staging = workspace / "staging"
        if not staging.exists():
            return
        for entry in staging.iterdir():
            if entry.name == "quarantine":
                continue
            if entry.name in ready_branches:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)

    def _quarantine_orphans(self, workspace: Path) -> None:
        models_dir = workspace / "models"
        if not models_dir.exists():
            return
        quarantine = workspace / "staging" / "quarantine"
        for entry in models_dir.iterdir():
            if entry.is_dir() and entry.name.startswith(".tmp-"):
                quarantine.mkdir(parents=True, exist_ok=True)
                dest = quarantine / entry.name.lstrip(".")
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                entry.replace(dest)
