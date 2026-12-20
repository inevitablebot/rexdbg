"""FastAPI controller: local loopback server, auth, spawned worker, and WebSocket streaming."""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rexdbg.checkpoints import (
    CheckpointError,
    checkpoint_name_ok,
    graph_for_checkpoint,
    inspect_checkpoint,
    model_id as compute_model_id,
    open_checkpoint,
    save_checkpoint,
    validate_prompt_for_checkpoint,
)
from rexdbg.compare import compare_checkpoints, compare_runs
from rexdbg.contracts import (
    BranchIn,
    BranchSaveIn,
    ControlIn,
    EvaluationIn,
    HFExportIn,
    ModelRegisterIn,
    RunIn,
    SnapshotSliceRequest,
    SteeringCalibrateIn,
    SweepIn,
)
from rexdbg.dataset import find_dataset_by_digest, list_datasets, load_dataset
from rexdbg.edits import compute_model_digest, compute_tensor_hash
from rexdbg.evaluate import export_bundle
from rexdbg.hashing import canonical_dumps
from rexdbg.models.archive import ArchiveAdapter, boundary_order, unique_parameter_count
from rexdbg.runtime.debugger import Breakpoint, SessionGate
from rexdbg.runtime.session import resolve_disabled_nodes
from rexdbg.runtime.snapshot_io import SliceError, SliceTooLargeError, slice_snapshot
from rexdbg.runtime.worker import WorkerManager
from rexdbg.steering import (
    SteeringError,
    export_modified_hf_checkpoint,
    list_steering_vectors,
    load_steering_vector,
)
from rexdbg.store import Store
from rexdbg.workspace import init_workspace, load_config, resolve_db_path, workspace_home

ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable


def _error(status: int, code: str, message: str, retryable: bool = False) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "retryable": retryable}},
    )


def _host_only(raw_host: str | None) -> str:
    if not raw_host:
        return ""
    host = raw_host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    return host.split(":")[0]


def _validate_loopback_headers(host: str | None, origin: str | None) -> bool:
    h = _host_only(host)
    if h and h not in ALLOWED_LOOPBACK_HOSTS:
        return False
    if origin:
        parsed = urlparse(origin)
        ohost = (parsed.hostname or "").lower()
        if ohost not in {"127.0.0.1", "localhost", "::1"}:
            return False
    return True


def _check_token(app: FastAPI, token: str | None) -> bool:
    if not token:
        return False
    expected = app.state.token
    return len(token) == len(expected) and hmac.compare_digest(token, expected)


def _authorized_request(request: Request) -> None:
    token = request.headers.get("x-rexdbg-token") or request.cookies.get("rexdbg_session")
    if not _check_token(request.app, token):
        raise ApiError(401, "UNAUTHORIZED", "Missing or invalid session token.")


def _sync_workspace_models(home: Path, store: Store) -> None:
    """Register valid CLI-trained models in models/ into SQLite without overwriting."""
    models_dir = home / "models"
    if not models_dir.is_dir():
        return
    discovered: list[tuple[str, Path, dict[str, Any]]] = []
    for entry in sorted(models_dir.iterdir()):
        if not entry.is_dir() or entry.name in ("inbox",) or entry.name.startswith(".tmp-"):
            continue
        if entry.is_symlink():
            continue
        try:
            manifest = inspect_checkpoint(entry, root=models_dir)
        except CheckpointError:
            continue
        mid = compute_model_id(manifest)
        discovered.append((mid, entry, manifest))

    # Insert parents before children so foreign key references hold
    by_id = {mid: (entry, manifest) for mid, entry, manifest in discovered}
    inserted: set[str] = {m["id"] for m in store.list_models()}

    def ensure_inserted(mid: str) -> None:
        if mid in inserted or mid not in by_id:
            return
        entry, manifest = by_id[mid]
        parent = manifest.get("parent")
        if parent and parent not in inserted:
            ensure_inserted(parent)
        if parent and parent not in inserted:
            return
        store.add_model(mid, parent, manifest, manifest["tensor_hash"], f"models/{entry.name}")
        inserted.add(mid)

    for mid, _, _ in discovered:
        ensure_inserted(mid)


def _resolve_display_name(home: Path, row: dict[str, Any], manifest: dict[str, Any]) -> str:
    explicit = manifest.get("display_name")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    folder_name = Path(row["relpath"]).name
    if len(folder_name) == 64 and all(c in "0123456789abcdef" for c in folder_name.lower()):
        inbox_dir = home / "models" / "inbox"
        if inbox_dir.is_dir():
            for cand in sorted(inbox_dir.iterdir()):
                if cand.is_dir() and not cand.is_symlink():
                    try:
                        cm = inspect_checkpoint(cand, root=inbox_dir)
                        if compute_model_id(cm) == row["id"]:
                            return cand.name
                    except CheckpointError:
                        continue
        arch = str(manifest.get("architecture") or "model").removeprefix("hf-")
        return f"{arch}-{row['id'][:6]}"
    return folder_name


def _model_details(home: Path, row: dict[str, Any]) -> dict[str, Any]:
    directory = home / row["relpath"]
    manifest = row["manifest"]
    if str(manifest.get("architecture") or "").startswith("hf-"):
        fresh = inspect_checkpoint(directory)
        meta = fresh.get("hf_meta") or {}
        graph_data = graph_for_checkpoint(directory, fresh)
        param_count = int(meta.get("param_count") or 0)
        caps = graph_data["capabilities"]
        params = list(meta.get("parameters") or [])
        manifest = {**fresh, **{k: v for k, v in manifest.items() if k in ("display_name",)}}
    else:
        adapter, _ = open_checkpoint(directory)
        try:
            param_count = unique_parameter_count(adapter.model)
            caps = adapter.capabilities()
            params = [
                {
                    "dtype": str(p.dtype).removeprefix("torch."),
                    "name": name,
                    "shape": list(p.shape),
                }
                for name, p in adapter.model.named_parameters()
            ]
        finally:
            adapter.close()
    train_path = directory / "train.json"
    train_summary = None
    if train_path.is_file():
        tr = json.loads(train_path.read_text(encoding="utf-8"))
        train_summary = {
            "best_epoch": tr.get("best_epoch"),
            "qualified": tr.get("qualified"),
            "stage": tr.get("stage"),
            "validation": tr.get("validation"),
        }
    return {
        "architecture": manifest["architecture"],
        "capabilities": caps,
        "config": manifest["config"],
        "dtype": manifest["dtype"],
        "id": row["id"],
        "name": _resolve_display_name(home, row, manifest),
        "param_count": param_count,
        "parameters": params,
        "parent": row["parent"],
        "tensor_hash": row["tensor_hash"],
        "train": train_summary,
        "vocab_digest": manifest.get("vocab_digest"),
    }


def create_app(home: Path | None = None) -> FastAPI:
    root = init_workspace(home)
    config = load_config(root)
    store = Store(resolve_db_path(root))
    _sync_workspace_models(root, store)
    worker = WorkerManager(root, store, event_queue_size=int(config.get("event_queue_size", 256)))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker.start()
        try:
            yield
        finally:
            worker.shutdown()
            store.close()

    app = FastAPI(title="RexDBG", version="1.0.0", lifespan=lifespan)
    app.state.home = root
    app.state.config = config
    app.state.store = store
    app.state.worker = worker
    app.state.token = secrets.token_hex(24)
    app.state.run_locks = {}
    app.state.run_locks_guard = threading.Lock()
    app.state.consumed_pauses = set()

    def _run_lock(run_id: str) -> threading.Lock:
        with app.state.run_locks_guard:
            lock = app.state.run_locks.get(run_id)
            if lock is None:
                lock = threading.Lock()
                app.state.run_locks[run_id] = lock
            return lock

    @app.middleware("http")
    async def loopback_guard(request: Request, call_next):
        if not _validate_loopback_headers(
            request.headers.get("host"), request.headers.get("origin")
        ):
            return _error(403, "FORBIDDEN", "Only loopback connections are permitted.")
        return await call_next(request)

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.retryable)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error(422, "INVALID", "Request does not match the contract.")

    # --- Session / Health ---
    @app.get("/api/v1/health")
    def health():
        alive = bool(worker.process is not None and worker.process.is_alive())
        return {"status": "ok", "worker_alive": alive}

    @app.get("/api/v1/session")
    def get_session():
        resp = JSONResponse(
            status_code=200,
            content={
                "config": {
                    "capture_budget_bytes": int(config["capture_budget_bytes"]),
                    "device": config["device"],
                    "max_context": int(config["max_context"]),
                    "max_preview_elements": int(config["max_preview_elements"]),
                    "precision": config["precision"],
                },
                "token": app.state.token,
            },
        )
        resp.set_cookie(
            "rexdbg_session",
            app.state.token,
            httponly=True,
            samesite="strict",
            path="/api",
        )
        return resp

    # --- Models & Inbox ---
    @app.get("/api/v1/inbox")
    def list_inbox():
        inbox = root / "models" / "inbox"
        if not inbox.exists():
            return {"candidates": []}
        registered = {m["id"] for m in store.list_models()}
        candidates = []
        for entry in sorted(inbox.iterdir()):
            if not entry.is_dir():
                continue
            if entry.is_symlink() or not entry.resolve().is_relative_to(inbox.resolve()):
                candidates.append(
                    {
                        "candidate_id": entry.name,
                        "display": entry.name,
                        "error": "Symlinks escaping inbox are rejected.",
                        "registered": False,
                        "valid": False,
                    }
                )
                continue
            try:
                manifest = inspect_checkpoint(entry, root=inbox)
                mid = compute_model_id(manifest)
                candidates.append(
                    {
                        "architecture": manifest["architecture"],
                        "candidate_id": entry.name,
                        "config": manifest["config"],
                        "display": entry.name,
                        "model_id": mid,
                        "parent": manifest.get("parent"),
                        "registered": mid in registered,
                        "valid": True,
                    }
                )
            except CheckpointError as exc:
                candidates.append(
                    {
                        "candidate_id": entry.name,
                        "display": entry.name,
                        "error": str(exc),
                        "registered": False,
                        "valid": False,
                    }
                )
        return {"candidates": candidates}

    @app.post("/api/v1/models", status_code=201)
    def register_model(body: ModelRegisterIn, request: Request):
        _authorized_request(request)
        cid = body.candidate_id
        if not checkpoint_name_ok(cid):
            raise ApiError(422, "INVALID_CANDIDATE", "Invalid candidate identifier.")
        inbox = root / "models" / "inbox"
        candidate_dir = inbox / cid
        if candidate_dir.is_symlink() or (
            candidate_dir.exists() and not candidate_dir.resolve().is_relative_to(inbox.resolve())
        ):
            raise ApiError(422, "MODEL_INVALID", "Candidate path escapes workspace inbox.")
        if not candidate_dir.is_dir():
            raise ApiError(404, "NOT_FOUND", "Candidate not found.")
        try:
            manifest = inspect_checkpoint(candidate_dir, root=inbox)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

        mid = compute_model_id(manifest)
        existing = store.get_model(mid)
        if existing is not None:
            return _model_details(root, existing)

        models_dir = root / "models"
        dest_dir = models_dir / mid
        if not dest_dir.exists():
            tmp_dir = models_dir / f".tmp-import-{secrets.token_hex(4)}"

            def _link_or_copy(src: str, dst: str) -> str:
                src_p = Path(src)
                if src_p.stat().st_size >= 50 * 1024 * 1024:
                    try:
                        os.link(src, dst)
                        return dst
                    except OSError:
                        pass
                return shutil.copy2(src, dst)

            try:
                shutil.copytree(candidate_dir, tmp_dir, copy_function=_link_or_copy)
                inspect_checkpoint(tmp_dir, root=models_dir)
                tmp_dir.replace(dest_dir)
            except Exception as exc:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise ApiError(500, "IMPORT_FAILED", "Failed to stage imported checkpoint.") from exc

        parent_id = manifest.get("parent")
        if parent_id and store.get_model(parent_id) is None:
            parent_id = None
        manifest_record = {**manifest, "display_name": cid}
        store.add_model(mid, parent_id, manifest_record, manifest["tensor_hash"], f"models/{mid}")
        row = store.get_model(mid)
        return _model_details(root, row)

    @app.get("/api/v1/models")
    def get_models():
        rows = store.list_models()
        out = []
        for row in rows:
            try:
                out.append(_model_details(root, row))
            except Exception:
                continue
        return {"models": out}

    @app.get("/api/v1/models/{model_id}")
    def get_model(model_id: str):
        row = store.get_model(model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return _model_details(root, row)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

    @app.get("/api/v1/models/{model_id}/graph")
    def get_model_graph(model_id: str):
        row = store.get_model(model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            manifest = inspect_checkpoint(root / row["relpath"], root=root)
            return graph_for_checkpoint(root / row["relpath"], manifest)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

    @app.post("/api/v1/models/{model_id}/export")
    def export_hf_model(model_id: str, body: HFExportIn, request: Request):
        _authorized_request(request)
        row = store.get_model(model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        source_dir = root / row["relpath"]
        try:
            manifest = inspect_checkpoint(source_dir, root=root)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc
        if not str(manifest.get("architecture") or "").startswith("hf-"):
            raise ApiError(422, "UNSUPPORTED_MODEL", "Use Branch -> Save Checkpoint to export archive-v1 models.")

        layers = int(manifest["config"]["layers"])
        width = int(manifest["config"]["width"])
        order = boundary_order(layers)
        try:
            resolve_disabled_nodes(body.disabled_nodes, order)
        except ValueError as exc:
            raise ApiError(422, "INVALID_BYPASS", str(exc)) from exc

        steering_payload: dict[str, Any] | None = None
        if body.steering is not None and abs(float(body.steering.alpha)) >= 1e-9:
            try:
                vec, _ = load_steering_vector(
                    root,
                    body.steering.vector_id,
                    expected_model_id=model_id,
                    expected_width=width,
                )
                for lidx in body.steering.layers or []:
                    if int(lidx) < 0 or int(lidx) >= layers:
                        raise ValueError(f"unknown steering layer {lidx}")
            except (SteeringError, ValueError) as exc:
                raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
            steering_payload = {
                "alpha": float(body.steering.alpha),
                "direction": vec,
                "layers": body.steering.layers,
                "mode": body.steering.mode,
                "vector_id": body.steering.vector_id,
            }

        if body.output_dir:
            if os.environ.get("REXDBG_ALLOW_CUSTOM_EXPORT_DIRS") != "1":
                raise ApiError(403, "EXPORT_FORBIDDEN", "Custom export paths require desktop host authorization.")
            target_dir = Path(body.output_dir)
            if not target_dir.is_absolute():
                raise ApiError(422, "INVALID_EXPORT", "Custom output_dir must be an absolute path.")
            models_root = (root / "models").resolve()
            resolved_dst = target_dir.resolve()
            if resolved_dst == models_root or resolved_dst.is_relative_to(models_root):
                raise ApiError(422, "INVALID_EXPORT", "Cannot export directly inside internal workspace/models store.")
        else:
            raw_name = body.name or f"{manifest.get('display_name') or row.get('manifest', {}).get('display_name') or model_id[:8]}-modified-{secrets.token_hex(3)}"
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw_name)).strip(".-_")
            if not checkpoint_name_ok(safe_name):
                raise ApiError(422, "INVALID_EXPORT", "Invalid export folder name.")
            target_dir = root / "exports" / safe_name

        try:
            return export_modified_hf_checkpoint(
                source_dir,
                manifest,
                target_dir,
                steering=steering_payload,
                disabled_nodes=body.disabled_nodes,
            )
        except SteeringError as exc:
            raise ApiError(422, "EXPORT_FAILED", str(exc)) from exc

    # --- Runs ---
    @app.get("/api/v1/runs")
    def list_runs(model_id: str | None = None, limit: int = 100):
        return {"runs": store.list_runs(model_id=model_id, limit=min(max(limit, 1), 500))}

    @app.post("/api/v1/runs", status_code=202)
    def create_run(body: RunIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)

        model_row = store.get_model(body.model_id)
        if model_row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        model_dir = root / model_row["relpath"]

        try:
            manifest = inspect_checkpoint(model_dir, root=root)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

        try:
            validate_prompt_for_checkpoint(
                model_dir, manifest, body.prompt, prompt_mode=body.prompt_mode
            )
            order = boundary_order(int(manifest["config"]["layers"]))
            bps = [Breakpoint(bp.node, bp.min_l2) for bp in body.breakpoints]
            SessionGate(order, bps)
            if body.capture == "selected":
                known_nodes = set(order)
                for n in body.nodes:
                    if n not in known_nodes:
                        raise ValueError(f"unknown node {n}")
            resolve_disabled_nodes(body.disabled_nodes, order)
            if body.steering is not None:
                load_steering_vector(
                    root,
                    body.steering.vector_id,
                    expected_model_id=body.model_id,
                    expected_width=int(manifest["config"]["width"]),
                )
                num_layers = int(manifest["config"]["layers"])
                for lidx in body.steering.layers or []:
                    if lidx < 0 or lidx >= num_layers:
                        raise ValueError(f"unknown steering layer {lidx}")
        except SteeringError as exc:
            raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
        except KeyError as exc:
            raise ApiError(422, "UNKNOWN_TOKEN", f"Prompt contains unknown token: {exc.args[0]}") from exc
        except ValueError as exc:
            msg = str(exc)
            if "breakpoint" in msg or "unknown node" in msg or "disabled" in msg:
                raise ApiError(422, "UNKNOWN_NODE", msg) from exc
            raise ApiError(422, "INVALID_PROMPT", msg) from exc

        branch_payload = None
        if body.branch_id is not None:
            branch = store.get_branch(body.branch_id)
            if branch is None:
                raise ApiError(404, "NOT_FOUND", "Branch not found.")
            if branch["state"] != "ready":
                raise ApiError(409, "BRANCH_NOT_READY", "Branch is not ready.")
            if branch["parent"] != body.model_id:
                raise ApiError(409, "BRANCH_PARENT_MISMATCH", "Branch belongs to a different parent model.")
            ref_row = store.get_model(branch["reference"])
            if ref_row is None:
                raise ApiError(404, "NOT_FOUND", "Reference model not found.")
            spec = branch["spec"]
            diff = branch["diff"] or {}
            branch_payload = {
                "alpha": spec.get("alpha", 1.0),
                "block": spec.get("block"),
                "branch_id": branch["id"],
                "operation": spec["operation"],
                "preview_digest": diff.get("preview_digest"),
                "reference_dir": str(root / ref_row["relpath"]),
                "staging_dir": str(root / "staging" / branch["id"]),
            }

        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)

        run_id = f"r-{secrets.token_hex(6)}"
        created = datetime.now(timezone.utc).isoformat()
        store.create_run(run_id, body.model_id, body.model_dump(), created)

        cfg = load_config(root)
        disabled_unique = list(dict.fromkeys(body.disabled_nodes))
        worker.submit_run(
            {
                "branch": branch_payload,
                "breakpoints": [bp.model_dump() for bp in body.breakpoints],
                "budget": int(cfg["capture_budget_bytes"]),
                "capture": body.capture,
                "disabled_nodes": disabled_unique,
                "max_new_tokens": int(body.max_new_tokens),
                "model_dir": str(model_dir),
                "model_id": body.model_id,
                "nodes": list(body.nodes),
                "prompt": body.prompt,
                "prompt_mode": body.prompt_mode,
                "run_id": run_id,
                "seed": body.seed,
                "steering": body.steering.model_dump() if body.steering else None,
                "timeout": float(cfg["pause_timeout_seconds"]),
            }
        )
        return {"run_id": run_id, "state": "queued"}

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str):
        run = store.get_run(run_id)
        if run is None:
            raise ApiError(404, "NOT_FOUND", "Run not found.")
        return run

    @app.post("/api/v1/runs/{run_id}/controls")
    def control_run(run_id: str, body: ControlIn, request: Request):
        _authorized_request(request)
        encoded = canonical_dumps(body.model_dump())
        with _run_lock(run_id):
            existing = store.get_command(body.command_id)
            if existing is not None:
                if existing["request"] != encoded:
                    raise ApiError(409, "COMMAND_CONFLICT", "This command id was used with a different request.")
                return existing["response"]

            run = store.get_run(run_id)
            if run is None:
                raise ApiError(404, "NOT_FOUND", "Run not found.")
            if run["state"] in ("complete", "cancelled", "failed"):
                raise ApiError(409, "TERMINAL", "The run has already finished.")

            if body.action == "pause":
                if run["state"] not in ("running", "pausing"):
                    raise ApiError(409, "NOT_RUNNING", "Pause is only accepted while running.")
                seq = store.append_event(
                    run_id,
                    run["last_seq"] + 1,
                    "pausing",
                    {"command_id": body.command_id},
                )
                worker._broadcast(
                    run_id,
                    {"run_id": run_id, "seq": seq, "kind": "pausing", "data": {"command_id": body.command_id}},
                )
                worker.send_control("pause")
            elif body.action == "cancel":
                seq = store.append_event(
                    run_id,
                    run["last_seq"] + 1,
                    "cancelling",
                    {"command_id": body.command_id},
                )
                worker._broadcast(
                    run_id,
                    {"run_id": run_id, "seq": seq, "kind": "cancelling", "data": {"command_id": body.command_id}},
                )
                worker.send_control("cancel")
            else:
                if run["state"] != "paused":
                    raise ApiError(409, "NOT_PAUSED", "The worker is not paused.")
                current_pause_id = run.get("pause_id")
                if not current_pause_id or body.pause_id != current_pause_id or current_pause_id in app.state.consumed_pauses:
                    raise ApiError(409, "STALE_PAUSE", "The worker has advanced. Refresh the run.")
                app.state.consumed_pauses.add(current_pause_id)
                store.update_run_state(run_id, "running")
                worker.send_control(body.action)

            response = {"accepted": True, "command_id": body.command_id}
            store.record_command(body.command_id, run_id, body.model_dump(), response)
            return response

    @app.get("/api/v1/runs/{run_id}/events")
    def get_run_events(run_id: str, after: int = 0, limit: int = 500):
        if after < 0 or limit < 1 or limit > 500:
            raise ApiError(422, "INVALID", "Event page is out of range.")
        if store.get_run(run_id) is None:
            raise ApiError(404, "NOT_FOUND", "Run not found.")
        return {"events": store.get_events(run_id, after=after, limit=limit)}

    @app.websocket("/api/v1/runs/{run_id}/stream")
    async def stream_events(websocket: WebSocket, run_id: str, after: int = 0):
        if not _validate_loopback_headers(
            websocket.headers.get("host"), websocket.headers.get("origin")
        ):
            await websocket.close(code=1008)
            return

        token = websocket.headers.get("x-rexdbg-token") or websocket.cookies.get("rexdbg_session")
        subproto = None
        if not token:
            proto_hdr = websocket.headers.get("sec-websocket-protocol", "")
            for part in [p.strip() for p in proto_hdr.split(",") if p.strip()]:
                if part.startswith("rexdbg-token."):
                    token = part.removeprefix("rexdbg-token.")
                    subproto = part
                    break
        if not _check_token(app, token):
            await websocket.close(code=1008)
            return

        if store.get_run(run_id) is None:
            await websocket.close(code=1008)
            return

        await websocket.accept(subprotocol=subproto)
        loop = asyncio.get_running_loop()
        live_q: asyncio.Queue = asyncio.Queue(maxsize=512)
        # Register subscriber BEFORE reading committed high-water mark
        worker.subscribe(run_id, loop, live_q)
        try:
            run_row = store.get_run(run_id)
            high_water = int(run_row["last_seq"]) if run_row else 0
            sent_seq = after
            cursor_after = after
            while cursor_after < high_water:
                page = store.get_events(run_id, after=cursor_after, limit=500)
                if not page:
                    break
                for ev in page:
                    if ev["seq"] > sent_seq:
                        await asyncio.wait_for(websocket.send_json(ev), timeout=5.0)
                        sent_seq = ev["seq"]
                    cursor_after = ev["seq"]
                    if cursor_after >= high_water:
                        break

            # Drain live committed events without duplicates or gaps
            while True:
                try:
                    ev = await asyncio.wait_for(live_q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # Send lightweight heartbeat check on socket
                    continue
                seq = int(ev["seq"])
                if seq <= sent_seq:
                    continue
                if seq > sent_seq + 1:
                    # Gap detected: fetch missing committed events from DB
                    missing = store.get_events(run_id, after=sent_seq, limit=500)
                    for mev in missing:
                        if mev["seq"] > sent_seq:
                            await asyncio.wait_for(websocket.send_json(mev), timeout=5.0)
                            sent_seq = mev["seq"]
                if seq > sent_seq:
                    await asyncio.wait_for(websocket.send_json(ev), timeout=5.0)
                    sent_seq = seq
        except (WebSocketDisconnect, asyncio.TimeoutError, Exception):
            pass
        finally:
            worker.unsubscribe(run_id, live_q)

    # --- Snapshots ---
    @app.get("/api/v1/snapshots/{snapshot_id}")
    def get_snapshot_meta(snapshot_id: str):
        snap = store.get_snapshot(snapshot_id)
        if snap is None:
            raise ApiError(404, "NOT_FOUND", "Snapshot not found.")
        return {
            "bytes": snap["bytes"],
            "digest": snap["digest"],
            "id": snap["id"],
            "run_id": snap["run"],
            "seq": snap["seq"],
        }

    @app.post("/api/v1/snapshots/{snapshot_id}/slice")
    def slice_snapshot_endpoint(snapshot_id: str, body: SnapshotSliceRequest, request: Request):
        _authorized_request(request)
        snap = store.get_snapshot(snapshot_id)
        if snap is None:
            raise ApiError(404, "NOT_FOUND", "Snapshot not found.")
        snap_path = root / snap["relpath"]
        if not snap_path.is_file():
            raise ApiError(404, "NOT_FOUND", "Snapshot file missing.")
        cfg = load_config(root)
        max_elems = int(cfg.get("max_preview_elements", 4096))
        try:
            r0, r1 = body.row_range if body.row_range else (None, None)
            c0, c1 = body.col_range if body.col_range else (None, None)
            return slice_snapshot(
                snap_path,
                axes=body.axes,
                fixed=body.fixed,
                row_start=r0,
                row_end=r1,
                col_start=c0,
                col_end=c1,
                max_elements=max_elems,
            )
        except SliceTooLargeError as exc:
            raise ApiError(413, "SLICE_TOO_LARGE", str(exc)) from exc
        except SliceError as exc:
            raise ApiError(422, "INVALID_SLICE", str(exc)) from exc

    # --- Branches ---
    @app.get("/api/v1/branches")
    def get_branches():
        return {"branches": store.list_branches()}

    @app.post("/api/v1/branches", status_code=202)
    def create_branch(body: BranchIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)

        parent_row = store.get_model(body.parent)
        ref_row = store.get_model(body.reference)
        if parent_row is None or ref_row is None:
            raise ApiError(404, "NOT_FOUND", "Parent or reference model not found.")

        p_manifest = parent_row["manifest"]
        r_manifest = ref_row["manifest"]
        if p_manifest.get("architecture") != "archive-v1" or r_manifest.get("architecture") != "archive-v1":
            raise ApiError(422, "UNSUPPORTED_MODEL", "Branch editing is restricted to archive-v1.")
        if p_manifest["config"] != r_manifest["config"] or p_manifest.get("vocab_digest") != r_manifest.get("vocab_digest"):
            raise ApiError(409, "INCOMPATIBLE_MODELS", "Parent and reference models are incompatible.")
        layers = int(p_manifest["config"]["layers"])
        if body.block is not None and body.block >= layers:
            raise ApiError(422, "INVALID_BLOCK", f"Block must be in 0..{layers - 1}.")

        branch_id = f"b-{secrets.token_hex(6)}"
        store.create_branch(branch_id, body.parent, body.reference, body.model_dump(), state="queued")
        worker.submit_branch(
            {
                "alpha": body.alpha,
                "block": body.block,
                "branch_id": branch_id,
                "operation": body.operation,
                "parent_dir": str(root / parent_row["relpath"]),
                "parent_id": body.parent,
                "preview_prompt": body.preview_prompt,
                "reference_dir": str(root / ref_row["relpath"]),
                "reference_id": body.reference,
            }
        )
        return {"branch_id": branch_id, "state": "queued"}

    @app.get("/api/v1/branches/{branch_id}")
    def get_branch(branch_id: str):
        branch = store.get_branch(branch_id)
        if branch is None:
            raise ApiError(404, "NOT_FOUND", "Branch not found.")
        return branch

    @app.post("/api/v1/branches/{branch_id}/save", status_code=201)
    def save_branch_endpoint(branch_id: str, body: BranchSaveIn, request: Request):
        _authorized_request(request)
        branch = store.get_branch(branch_id)
        if branch is None:
            raise ApiError(404, "NOT_FOUND", "Branch not found.")
        if branch["state"] != "ready":
            raise ApiError(409, "BRANCH_NOT_READY", "Branch is not ready to save.")
        if branch["spec"]["operation"] == "archive_substitute":
            raise ApiError(422, "SAVE_DISABLED", "Temporary activation substitution cannot be saved.")
        if branch["parent"] != body.expected_parent:
            raise ApiError(409, "PARENT_MISMATCH", "Expected parent does not match branch parent.")
        diff = branch.get("diff") or {}
        if diff.get("preview_digest") != body.preview_digest:
            raise ApiError(409, "DIGEST_MISMATCH", "Preview digest mismatch.")

        staging_dir = root / "staging" / branch_id
        if not (staging_dir / "model.safetensors").is_file():
            raise ApiError(404, "STAGING_MISSING", "Staged weights are no longer on disk.")
        if compute_model_digest(staging_dir) != body.preview_digest:
            raise ApiError(409, "DIGEST_MISMATCH", "Staged weights digest changed on disk.")

        # Reload staged checkpoint into fresh adapter and validate
        try:
            staged_ad = ArchiveAdapter.from_checkpoint(staging_dir)
            first_tok = staged_ad.tokens[0]
            staged_ad.forward(staged_ad.encode(first_tok), lambda _n, t: t)
            vocab = dict(staged_ad.vocab)
            model = staged_ad.model
        except Exception as exc:
            raise ApiError(422, "BRANCH_INVALID", f"Failed to validate staged checkpoint: {exc}") from exc

        tmp_dest = root / "models" / f".tmp-{branch_id}"
        if tmp_dest.exists():
            shutil.rmtree(tmp_dest, ignore_errors=True)
        try:
            manifest = save_checkpoint(tmp_dest, model, vocab, parent=branch["parent"], overwrite=True)
            new_model_id = compute_model_id(manifest)
            final_dir = root / "models" / new_model_id
            if not final_dir.exists():
                tmp_dest.replace(final_dir)
            else:
                shutil.rmtree(tmp_dest, ignore_errors=True)
        except Exception as exc:
            shutil.rmtree(tmp_dest, ignore_errors=True)
            raise ApiError(500, "SAVE_FAILED", "Failed to publish checkpoint.") from exc
        finally:
            staged_ad.close()

        store.add_model(
            new_model_id,
            branch["parent"],
            manifest,
            manifest["tensor_hash"],
            f"models/{new_model_id}",
        )
        store.update_branch(branch_id, "ready", result=new_model_id)
        return {"branch_id": branch_id, "manifest": manifest, "model_id": new_model_id}

    # --- Comparisons ---
    @app.get("/api/v1/compare/weights")
    def compare_weights_endpoint(parent: str, reference: str):
        p_row = store.get_model(parent)
        r_row = store.get_model(reference)
        if p_row is None or r_row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return compare_checkpoints(root / p_row["relpath"], root / r_row["relpath"])
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

    @app.get("/api/v1/compare/runs")
    def compare_runs_endpoint(base: str, target: str, position: int | None = None):
        base_run = store.get_run(base)
        target_run = store.get_run(target)
        if base_run is None or target_run is None:
            raise ApiError(404, "NOT_FOUND", "Run not found.")
        base_model = store.get_model(base_run["model"])
        target_model = store.get_model(target_run["model"])
        if base_model is None or target_model is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        # Normalize run dict keys for compare_runs
        b_norm = {
            "id": base_run["run_id"],
            "model": base_run["model"],
            "request": canonical_dumps(base_run["request"]),
            "result": canonical_dumps(base_run["result"]) if base_run["result"] else None,
            "state": base_run["state"],
        }
        t_norm = {
            "id": target_run["run_id"],
            "model": target_run["model"],
            "request": canonical_dumps(target_run["request"]),
            "result": canonical_dumps(target_run["result"]) if target_run["result"] else None,
            "state": target_run["state"],
        }
        return compare_runs(
            root,
            b_norm,
            t_norm,
            base_model["relpath"],
            target_model["relpath"],
            store.get_all_events_raw(base),
            store.get_all_events_raw(target),
            store.get_snapshots_for_run(base),
            store.get_snapshots_for_run(target),
            position=position,
        )

    # --- Datasets & Sweeps ---
    @app.get("/api/v1/datasets")
    def get_datasets():
        items = list_datasets(root)
        enriched = []
        for entry in items:
            ds_dir = root / "datasets" / entry["name"]
            samples: list[dict[str, Any]] = []
            try:
                loaded = load_dataset(ds_dir)
                seen_groups: dict[str, int] = {}
                for row in loaded["items"]:
                    if row["split"] in ("discovery", "validation") and row["template_id"] in (0, 1):
                        g = row["group"]
                        if seen_groups.get(g, 0) < 2:
                            seen_groups[g] = seen_groups.get(g, 0) + 1
                            samples.append(
                                {
                                    "group": g,
                                    "item_id": row["item_id"],
                                    "key_id": row["key_id"],
                                    "prompt": row["prompt"],
                                    "split": row["split"],
                                }
                            )
            except Exception:
                pass
            enriched.append({**entry, "samples": samples})
        return {"datasets": enriched}

    @app.post("/api/v1/sweeps")
    def run_sweep_endpoint(body: SweepIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        u_row = store.get_model(body.u_model_id)
        r_row = store.get_model(body.r_model_id)
        if u_row is None or r_row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            find_dataset_by_digest(root, body.dataset_digest)
        except FileNotFoundError as exc:
            raise ApiError(404, "DATASET_NOT_FOUND", "Dataset not found.") from exc
        sweep_id = f"sw-{secrets.token_hex(6)}"
        return worker.run_sweep_sync(
            {
                "dataset_digest": body.dataset_digest,
                "r_model_dir": str(root / r_row["relpath"]),
                "sweep_id": sweep_id,
                "u_model_dir": str(root / u_row["relpath"]),
            }
        )

    # --- Contrast Steering ---
    @app.get("/api/v1/steering")
    def get_steering_vectors(model_id: str | None = None):
        return {"vectors": list_steering_vectors(root, model_id=model_id)}

    @app.post("/api/v1/steering/calibrate")
    def calibrate_steering(body: SteeringCalibrateIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        model_row = store.get_model(body.model_id)
        if model_row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        model_dir = root / model_row["relpath"]
        try:
            manifest = inspect_checkpoint(model_dir, root=root)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc

        layers = int(manifest["config"]["layers"])
        if body.layer is not None and body.layer >= layers:
            raise ApiError(422, "INVALID_STEERING", f"Layer {body.layer} is out of range 0..{layers - 1}.")
        try:
            clean_a = [p.strip() for p in body.prompts_a if p.strip()]
            clean_b = [p.strip() for p in body.prompts_b if p.strip()]
            if not clean_a or not clean_b:
                raise ValueError("Contrast sets A and B must each contain at least one prompt.")
            for p in (*clean_a, *clean_b):
                validate_prompt_for_checkpoint(model_dir, manifest, p, prompt_mode=body.prompt_mode)
        except KeyError as exc:
            raise ApiError(422, "UNKNOWN_TOKEN", f"Prompt contains unknown token: {exc.args[0]}") from exc
        except ValueError as exc:
            raise ApiError(422, "INVALID_PROMPT", str(exc)) from exc

        try:
            return worker.run_steering_sync(
                {
                    "calib_id": f"cal-{secrets.token_hex(6)}",
                    "layer": body.layer,
                    "model_dir": str(model_dir),
                    "model_id": body.model_id,
                    "prompt_mode": body.prompt_mode,
                    "prompts_a": clean_a,
                    "prompts_b": clean_b,
                }
            )
        except Exception as exc:
            raise ApiError(422, "INVALID_STEERING", str(exc)) from exc

    # --- Evaluations & Export ---
    @app.get("/api/v1/evaluations")
    def get_evaluations():
        return {"evaluations": store.list_evaluations()}

    @app.post("/api/v1/evaluations", status_code=202)
    def create_evaluation(body: EvaluationIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        if not body.conditions:
            raise ApiError(422, "INVALID", "At least one condition is required.")
        try:
            find_dataset_by_digest(root, body.dataset_digest)
        except FileNotFoundError as exc:
            raise ApiError(404, "DATASET_NOT_FOUND", "Dataset not found.") from exc
        cond_dirs: dict[str, str] = {}
        for cond, mid in body.conditions.items():
            row = store.get_model(mid)
            if row is None:
                raise ApiError(404, "NOT_FOUND", f"Model {mid} not found.")
            cond_dirs[cond] = str(root / row["relpath"])

        eval_id = f"ev-{secrets.token_hex(6)}"
        store.create_evaluation(eval_id, body.model_dump(), state="queued")
        worker.submit_evaluation(
            {
                "conditions": cond_dirs,
                "dataset_digest": body.dataset_digest,
                "eval_id": eval_id,
                "held_out": body.held_out,
                "seed": body.seed,
                "split": body.split,
            }
        )
        return {"evaluation_id": eval_id, "state": "queued"}

    @app.get("/api/v1/evaluations/{eval_id}")
    def get_evaluation(eval_id: str):
        ev = store.get_evaluation(eval_id)
        if ev is None:
            raise ApiError(404, "NOT_FOUND", "Evaluation not found.")
        return ev

    @app.get("/api/v1/evaluations/{eval_id}/export")
    def export_evaluation(eval_id: str):
        ev = store.get_evaluation(eval_id)
        if ev is None:
            raise ApiError(404, "NOT_FOUND", "Evaluation not found.")
        if ev["state"] != "complete":
            raise ApiError(409, "NOT_COMPLETE", "Evaluation has not completed.")
        raw_outcomes = store.get_outcomes(eval_id)
        item_groups: dict[str, str] = {}
        try:
            ds_dir = find_dataset_by_digest(root, ev["spec"]["dataset_digest"])
            ds = load_dataset(ds_dir)
            item_groups = {row["item_id"]: row["group"] for row in ds["items"]}
        except Exception:
            pass
        outcomes = []
        for row in raw_outcomes:
            pred = row.get("predicted")
            exp = row.get("expected")
            err = row.get("error")
            group = item_groups.get(row["item"]) or str(row["item"]).split("-")[0]
            outcomes.append(
                {
                    "condition": row["condition"],
                    "correct": err is None and pred is not None and int(pred) == int(exp),
                    "error": err,
                    "expected": exp,
                    "group": group,
                    "item": row["item"],
                    "predicted": pred,
                }
            )
        export_dir = root / "exports" / eval_id
        zip_path = root / "exports" / f"{eval_id}.zip"
        manifest = {
            "conditions": ev["spec"]["conditions"],
            "dataset_digest": ev["spec"]["dataset_digest"],
            "decoding": "greedy",
            "evaluation_id": eval_id,
            "held_out": ev["spec"].get("held_out", False),
            "seed": ev["spec"].get("seed", 41),
            "split": ev["spec"]["split"],
        }
        edits_meta = {
            b["id"]: {
                "parent": b["parent"],
                "reference": b["reference"],
                "result": b["result"],
                "spec": b["spec"],
                "state": b["state"],
            }
            for b in store.list_branches()
            if b.get("result") in set(ev["spec"]["conditions"].values())
        }
        export_bundle(
            export_dir,
            manifest,
            outcomes,
            ev["summary"] or {},
            edits=edits_meta,
            events=[],
            zip_path=zip_path,
        )
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"{eval_id}.zip",
        )

    # Mount compiled frontend if present (after /api routes)
    env_dist = os.environ.get("REXDBG_FRONTEND_DIR")
    frontend_dist = Path(env_dist) if env_dist else Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8765)
