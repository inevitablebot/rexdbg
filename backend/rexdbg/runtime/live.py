"""One threaded inference. The HTTP handler returns while this thread is paused."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

from rexdbg.hashing import canonical_dumps
from rexdbg.runtime.debugger import Breakpoint
from rexdbg.runtime.session import RunCancelled, run_scripted
from rexdbg.store import append_event, connect

_STATE = {
    "boundary": "running",
    "cancelled": "cancelled",
    "capture_skipped": "running",
    "complete": "complete",
    "failed": "failed",
    "paused": "paused",
    "running": "running",
}


class LiveSession:
    def __init__(
        self,
        adapter,
        ids,
        *,
        run_id: str,
        database: Path,
        lock: threading.Lock,
        breakpoints: list[Breakpoint],
        capture: str,
        nodes: list[str],
        budget: int,
        timeout: float,
    ):
        self.adapter = adapter
        self.ids = ids
        self.run_id = run_id
        self.database = database
        self.lock = lock
        self.breakpoints = breakpoints
        self.capture = capture
        self.nodes = nodes
        self.budget = budget
        self.timeout = timeout
        self.inbox: queue.Queue = queue.Queue()
        self.pause_flag = threading.Event()
        self.cancel_flag = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"rexdbg-{run_id}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _write(self, kind: str, payload: dict, state: str, result: str | None = None, error: str | None = None) -> int:
        with self.lock:
            connection = connect(self.database)
            try:
                return append_event(
                    connection,
                    self.run_id,
                    kind,
                    payload,
                    state,
                    result=result,
                    error=error,
                )
            finally:
                connection.close()

    def _on_event(self, event: dict) -> None:
        kind = event["kind"]
        state = _STATE[kind]
        result = canonical_dumps(event["data"]) if kind == "complete" else None
        error = None
        if kind == "failed":
            error = str(event["data"].get("reason", "INFERENCE_FAILED"))
        elif kind == "cancelled" and event["data"].get("reason") == "PAUSE_TIMEOUT":
            error = "PAUSE_TIMEOUT"
        sequence = self._write(kind, event["data"], state, result=result, error=error)
        if sequence != event["seq"]:
            raise RuntimeError("event sequence diverged from the database")

    def _poll(self, gate) -> None:
        if self.cancel_flag.is_set():
            raise RunCancelled()
        if self.pause_flag.is_set():
            gate.requested = True
            self.pause_flag.clear()

    def _controller(self, _pause: dict) -> str:
        try:
            command = self.inbox.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise RunCancelled("PAUSE_TIMEOUT") from exc
        if command["action"] == "cancel" or self.cancel_flag.is_set():
            raise RunCancelled()
        return command["action"]

    def _run(self) -> None:
        try:
            run_scripted(
                self.adapter,
                self.ids,
                breakpoints=self.breakpoints,
                capture=self.capture,
                nodes=self.nodes,
                budget=self.budget,
                run_id=self.run_id,
                on_event=self._on_event,
                controller=self._controller,
                poll=self._poll,
            )
        except Exception:
            try:
                self._write("failed", {"reason": "INFERENCE_FAILED"}, "failed", error="INFERENCE_FAILED")
            except Exception:
                return
        finally:
            self.adapter.close()
