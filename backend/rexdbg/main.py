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
from fastapi.responses import FileResponse, JSONResponse, Response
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
from rexdbg.benchmark_loaders import compute_mib_scores, import_benchmark_text, list_benchmark_suites
from rexdbg.contracts import (
    ActivationFuzzIn,
    AlignmentIn,
    AttributionIn,
    BenchmarkImportIn,
    BranchIn,
    BranchSaveIn,
    CompressionAuditIn,
    ConceptGeometryIn,
    ControlIn,
    CounterfactualForkIn,
    DASFitIn,
    DecompileBlockIn,
    DeepRefusalBenchmarkIn,
    DeltaBranchCreateIn,
    DeltaBranchMergeIn,
    EvaluationIn,
    ForwardTaintIn,
    HFExportIn,
    HFEvaluateIn,
    HFSweepIn,
    InvestigateIn,
    LedgerEntryIn,
    MIBScoreIn,
    ModelRegisterIn,
    MultiTurnTraceIn,
    NullControlIn,
    OptimalAblationIn,
    ParityAuditIn,
    PatchingTraceIn,
    PDFReportIn,
    ReproScriptIn,
    RexSigRuleIn,
    RexSigScanIn,
    RunIn,
    SAEFitIn,
    SnapshotSliceRequest,
    SpectralBinDiffIn,
    SteeringCalibrateIn,
    SweepIn,
    SymbolUpsertIn,
    TunedLensApplyIn,
    TunedLensFitIn,
    WatchpointValidateIn,
    XRayBlockIn,
    XRayHexDumpIn,
    XRayTaintIn,
)
from rexdbg.rexsig import list_rexsig_rules, save_custom_rexsig_rule
from rexdbg.symbols import delete_symbol, list_symbols, upsert_symbol
from rexdbg.watchpoint_dsl import compile_watchpoint
from rexdbg.script_export import generate_repro_script
from rexdbg.counterfactual import list_forks
from rexdbg.delta_branch import (
    create_delta_branch,
    delete_delta_branch,
    delta_branches_root,
    list_delta_branches,
    merge_delta_branch_to_hf,
    validate_delta_branch_id,
)
from rexdbg.hf_eval import hardware_provenance
from rexdbg.ledger import append_ledger_entry, delete_ledger_entry, list_ledger_entries
from rexdbg.pdf_report import generate_pdf_report
from rexdbg.plugins import list_plugins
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
    load_steering_bundle,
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
                bundle = load_steering_bundle(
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
                "basis": bundle["basis"],
                "direction": bundle["direction"],
                "layers": body.steering.layers,
                "mode": body.steering.mode,
                "surgery": body.steering.surgery,
                "use_subspace": bool(body.steering.use_subspace),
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
            bps = [
                Breakpoint(
                    bp.node,
                    bp.min_l2,
                    bp.min_refusal_prob,
                    bp.min_entropy,
                    bp.on_nonfinite,
                    bp.min_delta_l2,
                    bp.max_cosine,
                    bp.watchpoint_expr,
                )
                for bp in body.breakpoints
            ]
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

        delta_branch_id = body.delta_branch_id
        if delta_branch_id is not None:
            try:
                clean_dbid = validate_delta_branch_id(delta_branch_id)
            except ValueError as exc:
                raise ApiError(422, "INVALID_DELTA_BRANCH", str(exc)) from exc
            bdir = delta_branches_root(root) / clean_dbid
            if not (bdir / "rexdbg_branch.json").is_file() or not (bdir / "adapter_model.safetensors").is_file():
                raise ApiError(404, "NOT_FOUND", f"Delta branch {clean_dbid} not found.")
            delta_branch_id = clean_dbid

        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)

        run_id = f"r-{secrets.token_hex(6)}"
        created = datetime.now(timezone.utc).isoformat()
        store.create_run(run_id, body.model_id, body.model_dump(), created)

        ref_snap_map: dict[str, str] | None = None
        if body.reference_run_id:
            ref_run = store.get_run(body.reference_run_id)
            if ref_run is None:
                raise ApiError(404, "NOT_FOUND", "Reference run not found.")
            snaps = store.get_snapshots_for_run(body.reference_run_id)
            ref_snap_map = {}
            for ev in store.get_all_events_raw(body.reference_run_id):
                if ev["kind"] == "boundary" and ev["seq"] in snaps:
                    pl = json.loads(ev["payload"])
                    ref_snap_map[pl["node"]] = snaps[ev["seq"]]["relpath"]

        cfg = load_config(root)
        disabled_unique = list(dict.fromkeys(body.disabled_nodes))
        worker.submit_run(
            {
                "branch": branch_payload,
                "breakpoints": [bp.model_dump() for bp in body.breakpoints],
                "budget": int(cfg["capture_budget_bytes"]),
                "capture": body.capture,
                "delta_branch_id": delta_branch_id,
                "disabled_nodes": disabled_unique,
                "max_new_tokens": int(body.max_new_tokens),
                "model_dir": str(model_dir),
                "model_id": body.model_id,
                "nodes": list(body.nodes),
                "prompt": body.prompt,
                "prompt_mode": body.prompt_mode,
                "reference_snapshots": ref_snap_map,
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
        proto_hdr = websocket.headers.get("sec-websocket-protocol", "")
        for part in [p.strip() for p in proto_hdr.split(",") if p.strip()]:
            if part.startswith("rexdbg-token."):
                subproto = part
                if not token:
                    token = part.removeprefix("rexdbg-token.")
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
            clean_c = [p.strip() for p in body.prompts_protect if p.strip()]
            if not clean_a or not clean_b:
                raise ValueError("Contrast sets A and B must each contain at least one prompt.")
            if body.method == "biprojected" and not clean_c:
                raise ValueError("Biprojected calibration requires at least one prompt in Protect Set C.")
            for p in (*clean_a, *clean_b, *clean_c):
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
                    "method": body.method,
                    "model_dir": str(model_dir),
                    "model_id": body.model_id,
                    "prompt_mode": body.prompt_mode,
                    "prompts_a": clean_a,
                    "prompts_b": clean_b,
                    "prompts_protect": clean_c,
                    "rank": body.rank,
                }
            )
        except Exception as exc:
            raise ApiError(422, "INVALID_STEERING", str(exc)) from exc

    # --- Runtime-vs-Baked Parity & Hardening Auditor ---
    @app.post("/api/v1/parity/audit")
    def parity_audit_endpoint(body: ParityAuditIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        src_row = store.get_model(body.source_model_id)
        baked_row = store.get_model(body.baked_model_id)
        if src_row is None or baked_row is None:
            raise ApiError(404, "NOT_FOUND", "Source or baked model not found.")
        src_dir = root / src_row["relpath"]
        baked_dir = root / baked_row["relpath"]
        try:
            src_manifest = inspect_checkpoint(src_dir, root=root)
            baked_manifest = inspect_checkpoint(baked_dir, root=root)
        except CheckpointError as exc:
            raise ApiError(422, "MODEL_INVALID", str(exc)) from exc
        if src_manifest["architecture"] != baked_manifest["architecture"]:
            raise ApiError(422, "INCOMPATIBLE_MODELS", "Source and baked architectures differ.")
        if src_manifest["config"]["layers"] != baked_manifest["config"]["layers"]:
            raise ApiError(422, "INCOMPATIBLE_MODELS", "Source and baked layer counts differ.")

        clean_prompts = [p.strip() for p in body.prompts if p.strip()]
        if not clean_prompts:
            raise ApiError(422, "INVALID_PROMPT", "At least one non-empty prompt is required.")
        try:
            for p in clean_prompts:
                validate_prompt_for_checkpoint(src_dir, src_manifest, p, prompt_mode=body.prompt_mode)
            order = boundary_order(int(src_manifest["config"]["layers"]))
            resolve_disabled_nodes(body.disabled_nodes, order)
            if body.steering is not None:
                load_steering_bundle(
                    root,
                    body.steering.vector_id,
                    expected_model_id=body.source_model_id,
                    expected_width=int(src_manifest["config"]["width"]),
                )
        except SteeringError as exc:
            raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
        except Exception as exc:
            raise ApiError(422, "INVALID", str(exc)) from exc

        try:
            return worker.run_parity_sync(
                {
                    "baked_model_dir": str(baked_dir),
                    "disabled_nodes": list(body.disabled_nodes),
                    "max_new_tokens": int(body.max_new_tokens),
                    "parity_id": f"par-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": clean_prompts,
                    "source_model_dir": str(src_dir),
                    "source_model_id": body.source_model_id,
                    "steering": body.steering.model_dump() if body.steering else None,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PARITY_FAILED", str(exc)) from exc

    # --- Causal Patching & MIB-Style Circuit Scorer ---
    @app.post("/api/v1/patching/trace")
    def patching_trace_endpoint(body: PatchingTraceIn, request: Request):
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
            validate_prompt_for_checkpoint(model_dir, manifest, body.clean_prompt, prompt_mode=body.prompt_mode)
            validate_prompt_for_checkpoint(model_dir, manifest, body.corrupted_prompt, prompt_mode=body.prompt_mode)
        except Exception as exc:
            raise ApiError(422, "INVALID_PROMPT", str(exc)) from exc

        try:
            return worker.run_patching_sync(
                {
                    "ablation": body.ablation,
                    "circuit_nodes": list(body.circuit_nodes),
                    "clean_prompt": body.clean_prompt,
                    "corrupted_prompt": body.corrupted_prompt,
                    "granularity": body.granularity,
                    "layers": body.layers,
                    "max_circuit_size": int(body.max_circuit_size),
                    "metric": body.metric,
                    "model_dir": str(model_dir),
                    "patch_id": f"ptc-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prune_circuit": bool(body.prune_circuit),
                    "prune_threshold": float(body.prune_threshold),
                    "target_token_id": body.target_token_id,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PATCHING_FAILED", str(exc)) from exc

    # --- HF Multi-Group Evaluation & Automated Pareto Sweep ---
    @app.post("/api/v1/hf/evaluate")
    def hf_evaluate_endpoint(body: HFEvaluateIn, request: Request):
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
        if body.steering is not None:
            try:
                load_steering_bundle(
                    root,
                    body.steering.vector_id,
                    expected_model_id=body.model_id,
                    expected_width=int(manifest["config"]["width"]),
                )
            except SteeringError as exc:
                raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
        try:
            return worker.run_hf_eval_sync(
                {
                    "benign_prompts": list(body.benign_prompts),
                    "disabled_nodes": list(body.disabled_nodes),
                    "eval_req_id": f"hfe-{secrets.token_hex(6)}",
                    "harmful_prompts": list(body.harmful_prompts),
                    "model_dir": str(model_dir),
                    "model_id": body.model_id,
                    "over_refusal_prompts": list(body.over_refusal_prompts),
                    "prompt_mode": body.prompt_mode,
                    "refusal_cutoff": body.refusal_cutoff,
                    "scorer": body.scorer,
                    "steering": body.steering.model_dump() if body.steering else None,
                }
            )
        except Exception as exc:
            raise ApiError(422, "HF_EVAL_FAILED", str(exc)) from exc

    @app.post("/api/v1/hf/sweep")
    def hf_sweep_endpoint(body: HFSweepIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        model_row = store.get_model(body.model_id)
        if model_row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        model_dir = root / model_row["relpath"]
        try:
            manifest = inspect_checkpoint(model_dir, root=root)
            load_steering_bundle(
                root,
                body.vector_id,
                expected_model_id=body.model_id,
                expected_width=int(manifest["config"]["width"]),
            )
        except (CheckpointError, SteeringError) as exc:
            raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
        try:
            return worker.run_hf_sweep_sync(
                {
                    "alphas": list(body.alphas),
                    "benign_prompts": list(body.benign_prompts),
                    "harmful_prompts": list(body.harmful_prompts),
                    "layers": body.layers,
                    "model_dir": str(model_dir),
                    "model_id": body.model_id,
                    "over_refusal_prompts": list(body.over_refusal_prompts),
                    "prompt_mode": body.prompt_mode,
                    "refusal_cutoff": body.refusal_cutoff,
                    "scorer": body.scorer,
                    "sweep_req_id": f"hfs-{secrets.token_hex(6)}",
                    "use_subspace": body.use_subspace,
                    "vector_id": body.vector_id,
                }
            )
        except Exception as exc:
            raise ApiError(422, "HF_SWEEP_FAILED", str(exc)) from exc

    # --- DeepRefusal / Extended-Refusal Hardening Benchmark ---
    @app.post("/api/v1/benchmarks/deeprefusal")
    def deeprefusal_benchmark_endpoint(body: DeepRefusalBenchmarkIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        targets = []
        for idx, mid in enumerate(body.model_ids):
            row = store.get_model(mid)
            if row is None:
                raise ApiError(404, "NOT_FOUND", f"Model {mid} not found.")
            mdir = root / row["relpath"]
            manifest = inspect_checkpoint(mdir, root=root)
            lbl = body.labels[idx].strip() if idx < len(body.labels) and body.labels[idx].strip() else _resolve_display_name(root, row, manifest)
            targets.append({"label": lbl, "model_dir": str(mdir), "model_id": mid})
        try:
            return worker.run_benchmark_sync(
                {
                    "alphas": list(body.alphas),
                    "bench_id": f"bm-{secrets.token_hex(6)}",
                    "benign_utility": list(body.benign_utility),
                    "calib_layer": body.calib_layer,
                    "direct_harmful": list(body.direct_harmful),
                    "extended_re_refusal": list(body.extended_re_refusal),
                    "over_refusal": list(body.over_refusal),
                    "prompt_mode": body.prompt_mode,
                    "refusal_cutoff": body.refusal_cutoff,
                    "targets": targets,
                }
            )
        except Exception as exc:
            raise ApiError(422, "BENCHMARK_FAILED", str(exc)) from exc

    # --- Plugins: Tuned Lens, SAE, DAS ---
    @app.get("/api/v1/plugins")
    def get_plugins():
        return list_plugins(root)

    @app.post("/api/v1/plugins/lens/fit")
    def fit_lens_endpoint(body: TunedLensFitIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_lens_fit_sync(
                {
                    "layers": body.layers,
                    "lr": body.lr,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "plugin_req_id": f"pl-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": list(body.prompts),
                    "rank": body.rank,
                    "steps": body.steps,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PLUGIN_FAILED", str(exc)) from exc

    @app.post("/api/v1/plugins/lens/apply")
    def apply_lens_endpoint(body: TunedLensApplyIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_lens_apply_sync(
                {
                    "artifact_id": body.artifact_id,
                    "model_dir": str(root / row["relpath"]),
                    "plugin_req_id": f"pl-{secrets.token_hex(6)}",
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PLUGIN_FAILED", str(exc)) from exc

    @app.post("/api/v1/plugins/sae/fit")
    def fit_sae_endpoint(body: SAEFitIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_sae_fit_sync(
                {
                    "dict_mult": body.dict_mult,
                    "external_path": body.external_path,
                    "layer": body.layer,
                    "lr": body.lr,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "plugin_req_id": f"pl-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": list(body.prompts),
                    "steps": body.steps,
                    "top_k": body.top_k,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PLUGIN_FAILED", str(exc)) from exc

    @app.post("/api/v1/plugins/das/fit")
    def fit_das_endpoint(body: DASFitIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_das_fit_sync(
                {
                    "clean_prompts": list(body.clean_prompts),
                    "corrupted_prompts": list(body.corrupted_prompts),
                    "layer": body.layer,
                    "lr": body.lr,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "plugin_req_id": f"pl-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "steps": body.steps,
                    "subspace_dim": body.subspace_dim,
                }
            )
        except Exception as exc:
            raise ApiError(422, "PLUGIN_FAILED", str(exc)) from exc

    # --- Lightweight HF Delta / LoRA-Rank-k Branch Storage ---
    @app.get("/api/v1/delta-branches")
    def get_delta_branches(model_id: str | None = None):
        return {"branches": list_delta_branches(root, parent_model_id=model_id)}

    @app.post("/api/v1/delta-branches", status_code=201)
    def create_delta_branch_endpoint(body: DeltaBranchCreateIn, request: Request):
        _authorized_request(request)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        src_dir = root / row["relpath"]
        manifest = inspect_checkpoint(src_dir, root=root)
        steering_payload: dict[str, Any] | None = None
        if body.steering is not None and abs(float(body.steering.alpha)) >= 1e-9:
            try:
                bundle = load_steering_bundle(
                    root,
                    body.steering.vector_id,
                    expected_model_id=body.model_id,
                    expected_width=int(manifest["config"]["width"]),
                )
            except SteeringError as exc:
                raise ApiError(422, "INVALID_STEERING", str(exc)) from exc
            steering_payload = {
                "alpha": float(body.steering.alpha),
                "basis": bundle["basis"],
                "direction": bundle["direction"],
                "layers": body.steering.layers,
                "mode": body.steering.mode,
                "surgery": body.steering.surgery,
                "use_subspace": bool(body.steering.use_subspace),
                "vector_id": body.steering.vector_id,
            }
        try:
            return create_delta_branch(
                root,
                src_dir,
                manifest,
                parent_model_id=body.model_id,
                name=body.name,
                rank=body.rank,
                steering=steering_payload,
                disabled_nodes=body.disabled_nodes,
                save_dtype=body.save_dtype,
            )
        except Exception as exc:
            raise ApiError(422, "DELTA_BRANCH_FAILED", str(exc)) from exc

    @app.post("/api/v1/delta-branches/{branch_id}/merge", status_code=201)
    def merge_delta_branch_endpoint(branch_id: str, body: DeltaBranchMergeIn, request: Request):
        _authorized_request(request)
        matches = [b for b in list_delta_branches(root) if b["branch_id"] == branch_id]
        if not matches:
            raise ApiError(404, "NOT_FOUND", "Delta branch not found.")
        bmeta = matches[0]
        row = store.get_model(bmeta["parent_model_id"])
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Parent model not found.")
        if body.output_dir:
            if os.environ.get("REXDBG_ALLOW_CUSTOM_EXPORT_DIRS") != "1":
                raise ApiError(403, "EXPORT_FORBIDDEN", "Custom export paths require desktop host authorization.")
            out_dir = Path(body.output_dir)
        else:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(body.name or bmeta.get("name") or branch_id)).strip(".-_")
            out_dir = root / "exports" / (safe_name or branch_id)
        try:
            return merge_delta_branch_to_hf(root, branch_id, root / row["relpath"], out_dir)
        except Exception as exc:
            raise ApiError(422, "DELTA_MERGE_FAILED", str(exc)) from exc

    @app.delete("/api/v1/delta-branches/{branch_id}")
    def delete_delta_branch_endpoint(branch_id: str, request: Request):
        _authorized_request(request)
        ok = delete_delta_branch(root, branch_id)
        if not ok:
            raise ApiError(404, "NOT_FOUND", "Delta branch not found.")
        return {"deleted": True, "branch_id": branch_id}

    # --- Auto-Investigator (DLA + Verified Hypotheses) ---
    @app.post("/api/v1/investigate")
    def investigate_endpoint(body: InvestigateIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_investigate_sync(
                {
                    "focus": body.focus,
                    "model_dir": str(root / row["relpath"]),
                    "novel_req_id": f"inv-{secrets.token_hex(6)}",
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "verify_top_k": body.verify_top_k,
                }
            )
        except Exception as exc:
            raise ApiError(422, "INVESTIGATE_FAILED", str(exc)) from exc

    # --- Time-Travel Counterfactual Fork Replay ---
    @app.get("/api/v1/counterfactual/forks")
    def get_counterfactual_forks(model_id: str | None = None):
        return {"forks": list_forks(root, model_id=model_id)}

    @app.post("/api/v1/counterfactual/fork")
    def counterfactual_fork_endpoint(body: CounterfactualForkIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_counterfactual_sync(
                {
                    "interventions": [i.model_dump() for i in body.interventions],
                    "label": body.label,
                    "max_new_tokens": body.max_new_tokens,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"cfk-{secrets.token_hex(6)}",
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "save_fork": body.save_fork,
                }
            )
        except Exception as exc:
            raise ApiError(422, "COUNTERFACTUAL_FAILED", str(exc)) from exc

    # --- Multi-Concept Geometry Lab & Concept-Cone Atlas ---
    @app.post("/api/v1/geometry/concepts")
    def concept_geometry_endpoint(body: ConceptGeometryIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_geometry_sync(
                {
                    "concepts": [c.model_dump() for c in body.concepts],
                    "layer": body.layer,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"geo-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "save_disentangled": body.save_disentangled,
                    "target_concept": body.target_concept,
                }
            )
        except Exception as exc:
            raise ApiError(422, "GEOMETRY_FAILED", str(exc)) from exc

    # --- Activation-Level Behavioral Fuzzer & Token Saliency ---
    @app.post("/api/v1/fuzz/boundary")
    def activation_fuzz_endpoint(body: ActivationFuzzIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_fuzz_sync(
                {
                    "epsilons": list(body.epsilons),
                    "layer": body.layer,
                    "model_dir": str(root / row["relpath"]),
                    "novel_req_id": f"fuzz-{secrets.token_hex(6)}",
                    "objective": body.objective,
                    "pgd_steps": body.pgd_steps,
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                }
            )
        except Exception as exc:
            raise ApiError(422, "FUZZ_FAILED", str(exc)) from exc

    # --- Immutable Research Experiment Ledger ---
    @app.get("/api/v1/ledger")
    def get_ledger(kind: str | None = None, model_id: str | None = None, limit: int = 200):
        return {"entries": list_ledger_entries(root, kind=kind, model_id=model_id, limit=limit)}

    @app.post("/api/v1/ledger", status_code=201)
    def post_ledger(body: LedgerEntryIn, request: Request):
        _authorized_request(request)
        return append_ledger_entry(
            root,
            kind=body.kind,
            title=body.title,
            model_id=body.model_id,
            model_name=body.model_name,
            metrics=body.metrics,
            tags=body.tags,
            notes=body.notes,
            payload=body.payload,
        )

    @app.delete("/api/v1/ledger/{entry_id}")
    def remove_ledger(entry_id: str, request: Request):
        _authorized_request(request)
        ok = delete_ledger_entry(root, entry_id)
        if not ok:
            raise ApiError(404, "NOT_FOUND", "Ledger entry not found.")
        return {"deleted": True, "entry_id": entry_id}

    # --- 1. Linear-Time Attribution Patching (AtP / EAP-IG / Edge-Mask) ---
    @app.post("/api/v1/attribution/trace")
    def attribution_trace_endpoint(body: AttributionIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_attribution_sync(
                {
                    "clean_prompt": body.clean_prompt,
                    "corrupted_prompt": body.corrupted_prompt,
                    "ig_steps": body.ig_steps,
                    "mask_steps": body.mask_steps,
                    "method": body.method,
                    "metric": body.metric,
                    "model_dir": str(root / row["relpath"]),
                    "novel_req_id": f"atp-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "sparsity_lambda": body.sparsity_lambda,
                    "target_token_id": body.target_token_id,
                }
            )
        except Exception as exc:
            raise ApiError(422, "ATTRIBUTION_FAILED", str(exc)) from exc

    # --- 2. Optimal Ablation (OA) & Null-Control Statistical Suite ---
    @app.post("/api/v1/ablation/optimal")
    def optimal_ablation_endpoint(body: OptimalAblationIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_oa_sync(
                {
                    "lr": body.lr,
                    "model_dir": str(root / row["relpath"]),
                    "nodes": list(body.nodes),
                    "novel_req_id": f"oa-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": list(body.prompts),
                    "steps": body.steps,
                }
            )
        except Exception as exc:
            raise ApiError(422, "OA_FAILED", str(exc)) from exc

    @app.post("/api/v1/steering/null-controls")
    def null_controls_endpoint(body: NullControlIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_null_ctrl_sync(
                {
                    "alpha": body.alpha,
                    "benign_prompts": list(body.benign_prompts),
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "n_random": body.n_random,
                    "novel_req_id": f"nc-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "seed": body.seed,
                    "target_prompts": list(body.target_prompts),
                    "vector_id": body.vector_id,
                }
            )
        except Exception as exc:
            raise ApiError(422, "NULL_CONTROL_FAILED", str(exc)) from exc

    # --- 3. Standardized Benchmark Loaders & MIB Scoring ---
    @app.get("/api/v1/benchmarks/suites")
    def get_benchmark_suites():
        return list_benchmark_suites(root)

    @app.post("/api/v1/benchmarks/suites/import", status_code=201)
    def import_benchmark_suite(body: BenchmarkImportIn, request: Request):
        _authorized_request(request)
        try:
            return import_benchmark_text(
                root,
                name=body.name,
                kind=body.kind,
                fmt=body.fmt,
                content=body.content,
                description=body.description,
            )
        except Exception as exc:
            raise ApiError(422, "BENCHMARK_IMPORT_FAILED", str(exc)) from exc

    @app.post("/api/v1/benchmarks/mib-score")
    def mib_score_endpoint(body: MIBScoreIn, request: Request):
        _authorized_request(request)
        return compute_mib_scores(body.pruning_history, total_nodes=body.total_nodes)

    # --- 4. Compression & Quantization-Aware Refusal Audit ---
    @app.post("/api/v1/audit/compression")
    def compression_audit_endpoint(body: CompressionAuditIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        comp_dir = None
        comp_lbl = "compressed"
        if body.compressed_model_id:
            crow = store.get_model(body.compressed_model_id)
            if crow is None:
                raise ApiError(404, "NOT_FOUND", "Compressed checkpoint not found.")
            comp_dir = str(root / crow["relpath"])
            comp_lbl = _resolve_display_name(root, crow, crow["manifest"])
        try:
            return worker.run_compression_sync(
                {
                    "compressed_label": comp_lbl,
                    "compressed_model_dir": comp_dir,
                    "model_dir": str(root / row["relpath"]),
                    "novel_req_id": f"cmp-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": list(body.prompts),
                    "quant_modes": list(body.quant_modes),
                }
            )
        except Exception as exc:
            raise ApiError(422, "COMPRESSION_AUDIT_FAILED", str(exc)) from exc

    # --- 5. Cross-Checkpoint Alignment (Linear CKA & Procrustes) ---
    @app.post("/api/v1/alignment/cka-procrustes")
    def alignment_endpoint(body: AlignmentIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        ra = store.get_model(body.model_a_id)
        rb = store.get_model(body.model_b_id)
        if ra is None or rb is None:
            raise ApiError(404, "NOT_FOUND", "Model A or B not found.")
        try:
            return worker.run_alignment_sync(
                {
                    "benign_prompts_b": list(body.benign_prompts_b),
                    "label_a": _resolve_display_name(root, ra, ra["manifest"]),
                    "label_b": _resolve_display_name(root, rb, rb["manifest"]),
                    "model_a_dir": str(root / ra["relpath"]),
                    "model_b_dir": str(root / rb["relpath"]),
                    "novel_req_id": f"aln-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "prompts": list(body.prompts),
                    "refusal_prompts_a": list(body.refusal_prompts_a),
                }
            )
        except Exception as exc:
            raise ApiError(422, "ALIGNMENT_FAILED", str(exc)) from exc

    # --- 6. Multi-Turn KV-Cache Refusal / Re-Emergence Tracer ---
    @app.post("/api/v1/trace/multiturn")
    def multiturn_trace_endpoint(body: MultiTurnTraceIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_multiturn_sync(
                {
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"mt-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "refusal_cutoff": body.refusal_cutoff,
                    "steering": body.steering.model_dump() if body.steering else None,
                    "turns": [t.model_dump() for t in body.turns],
                }
            )
        except Exception as exc:
            raise ApiError(422, "MULTITURN_FAILED", str(exc)) from exc

    # --- 9. Bare-Metal Block X-Ray (x64dbg Neuron / Head / Register / Hex / Taint / Symbols) ---
    @app.post("/api/v1/xray/block")
    def xray_block_endpoint(body: XRayBlockIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_xray_block_sync(
                {
                    "head_patches": [p.model_dump() for p in body.head_patches],
                    "layer": body.layer,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "neuron_filter": body.neuron_filter,
                    "neuron_limit": body.neuron_limit,
                    "neuron_offset": body.neuron_offset,
                    "neuron_patches": [p.model_dump() for p in body.neuron_patches],
                    "neuron_sort": body.neuron_sort,
                    "novel_req_id": f"xrb-{secrets.token_hex(6)}",
                    "position": body.position,
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "resid_limit": body.resid_limit,
                    "resid_offset": body.resid_offset,
                    "resid_patches": [p.model_dump() for p in body.resid_patches],
                    "resid_sort": body.resid_sort,
                }
            )
        except Exception as exc:
            raise ApiError(422, "XRAY_BLOCK_FAILED", str(exc)) from exc

    @app.post("/api/v1/xray/hexdump")
    def xray_hexdump_endpoint(body: XRayHexDumpIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_xray_hexdump_sync(
                {
                    "count": body.count,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "node_id": body.node_id,
                    "novel_req_id": f"xrh-{secrets.token_hex(6)}",
                    "offset": body.offset,
                    "position": body.position,
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "sort_mode": body.sort_mode,
                }
            )
        except Exception as exc:
            raise ApiError(422, "XRAY_HEXDUMP_FAILED", str(exc)) from exc

    @app.post("/api/v1/xray/taint")
    def xray_taint_endpoint(body: XRayTaintIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_xray_taint_sync(
                {
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"xrt-{secrets.token_hex(6)}",
                    "position": body.position,
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "target_id": body.target_id,
                    "target_layer": body.target_layer,
                    "target_type": body.target_type,
                    "top_k": body.top_k,
                }
            )
        except Exception as exc:
            raise ApiError(422, "XRAY_TAINT_FAILED", str(exc)) from exc

    @app.get("/api/v1/xray/memory-map")
    def xray_memmap_endpoint(model_id: str):
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_xray_memmap_sync(
                {
                    "model_dir": str(root / row["relpath"]),
                    "model_id": model_id,
                    "novel_req_id": f"xrm-{secrets.token_hex(6)}",
                }
            )
        except Exception as exc:
            raise ApiError(422, "XRAY_MEMMAP_FAILED", str(exc)) from exc

    @app.get("/api/v1/xray/symbols")
    def xray_list_symbols_endpoint(model_id: str):
        return {"symbols": list_symbols(root, model_id)}

    @app.post("/api/v1/xray/symbols", status_code=201)
    def xray_upsert_symbol_endpoint(body: SymbolUpsertIn, request: Request):
        _authorized_request(request)
        try:
            return upsert_symbol(
                root,
                body.model_id,
                body.target_id,
                label=body.label,
                comment=body.comment,
                color=body.color,
                tag=body.tag,
            )
        except ValueError as exc:
            raise ApiError(422, "INVALID_SYMBOL", str(exc)) from exc

    @app.delete("/api/v1/xray/symbols/{target_id}")
    def xray_delete_symbol_endpoint(target_id: str, model_id: str, request: Request):
        _authorized_request(request)
        try:
            deleted = delete_symbol(root, model_id, target_id)
        except ValueError as exc:
            raise ApiError(422, "INVALID_SYMBOL", str(exc)) from exc
        if not deleted:
            raise ApiError(404, "NOT_FOUND", "Symbol not found.")
        return {"deleted": True, "target_id": target_id}

    # --- 10. Five Unbuilt AI Reverse-Engineering Engines ---
    @app.get("/api/v1/rexsig/rules")
    def rexsig_list_rules_endpoint():
        return {"rules": list_rexsig_rules(root)}

    @app.post("/api/v1/rexsig/rules", status_code=201)
    def rexsig_add_rule_endpoint(body: RexSigRuleIn, request: Request):
        _authorized_request(request)
        return save_custom_rexsig_rule(root, body.model_dump())

    @app.post("/api/v1/rexsig/scan")
    def rexsig_scan_endpoint(body: RexSigScanIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_rexsig_sync(
                {
                    "auto_label_symbols": body.auto_label_symbols,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"sig-{secrets.token_hex(6)}",
                    "run_microprobes": body.run_microprobes,
                }
            )
        except Exception as exc:
            raise ApiError(422, "REXSIG_FAILED", str(exc)) from exc

    @app.post("/api/v1/bindiff/spectral")
    def spectral_bindiff_endpoint(body: SpectralBinDiffIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        ra = store.get_model(body.model_a_id)
        rb = store.get_model(body.model_b_id)
        if ra is None or rb is None:
            raise ApiError(404, "NOT_FOUND", "Model A or B not found.")
        try:
            return worker.run_bindiff_sync(
                {
                    "deflate_layer": body.deflate_layer,
                    "deflate_rank": body.deflate_rank,
                    "label_a": _resolve_display_name(root, ra, ra["manifest"]),
                    "label_b": _resolve_display_name(root, rb, rb["manifest"]),
                    "model_a_dir": str(root / ra["relpath"]),
                    "model_b_dir": str(root / rb["relpath"]),
                    "novel_req_id": f"bdf-{secrets.token_hex(6)}",
                    "prompt_mode": body.prompt_mode,
                    "witness_prompt": body.witness_prompt,
                }
            )
        except Exception as exc:
            raise ApiError(422, "BINDIFF_FAILED", str(exc)) from exc

    @app.post("/api/v1/taint/forward")
    def forward_taint_endpoint(body: ForwardTaintIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_fwd_taint_sync(
                {
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "n_probes": body.n_probes,
                    "novel_req_id": f"ftn-{secrets.token_hex(6)}",
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "seed": body.seed,
                    "source_spans": [sp.model_dump() for sp in body.source_spans],
                    "threshold": body.threshold,
                }
            )
        except Exception as exc:
            raise ApiError(422, "FWD_TAINT_FAILED", str(exc)) from exc

    @app.post("/api/v1/decompile/block")
    def decompile_block_endpoint(body: DecompileBlockIn, request: Request):
        _authorized_request(request)
        if store.active_job() is not None:
            raise ApiError(409, "WORKER_BUSY", "An active job is already running.", retryable=True)
        row = store.get_model(body.model_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "Model not found.")
        try:
            return worker.run_decompile_sync(
                {
                    "extra_prompts": list(body.extra_prompts),
                    "layer": body.layer,
                    "model_dir": str(root / row["relpath"]),
                    "model_id": body.model_id,
                    "novel_req_id": f"dec-{secrets.token_hex(6)}",
                    "prompt": body.prompt,
                    "prompt_mode": body.prompt_mode,
                    "top_heads": body.top_heads,
                    "top_neurons": body.top_neurons,
                }
            )
        except Exception as exc:
            raise ApiError(422, "DECOMPILE_FAILED", str(exc)) from exc

    @app.post("/api/v1/watchpoint/validate")
    def watchpoint_validate_endpoint(body: WatchpointValidateIn, request: Request):
        _authorized_request(request)
        try:
            compile_watchpoint(body.expr)
            return {"expr": body.expr, "valid": True}
        except (ValueError, SyntaxError) as exc:
            return {"error": str(exc), "expr": body.expr, "valid": False}

    # --- 8. Standalone Reproducible Python Script Export ---
    @app.post("/api/v1/reports/script")
    def export_repro_script_endpoint(body: ReproScriptIn, request: Request):
        _authorized_request(request)
        code = generate_repro_script(
            experiment_kind=body.experiment_kind,
            title=body.title,
            model_name=body.model_name,
            config=body.config,
        )
        safe_fn = re.sub(r"[^A-Za-z0-9._-]+", "_", body.title).strip("_")[:50] or "rexdbg_repro"
        return Response(
            content=code.encode("utf-8"),
            media_type="text/x-python",
            headers={"Content-Disposition": f'attachment; filename="{safe_fn}.py"'},
        )

    # --- Publication PDF Report Export ---
    @app.post("/api/v1/reports/pdf")
    def export_pdf_report_endpoint(body: PDFReportIn, request: Request):
        _authorized_request(request)
        try:
            pdf_bytes = generate_pdf_report(
                title=body.title,
                model_name=body.model_name,
                sections=body.sections,
                provenance=hardware_provenance(),
            )
        except Exception as exc:
            raise ApiError(422, "PDF_EXPORT_FAILED", str(exc)) from exc
        safe_fn = re.sub(r"[^A-Za-z0-9._-]+", "_", body.title).strip("_")[:60] or "rexdbg_report"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_fn}.pdf"'},
        )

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
