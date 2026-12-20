"""Integration and release-gate tests covering T01-T16, API contracts, and worker isolation."""
from __future__ import annotations

import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file

from rexdbg.checkpoints import inspect_checkpoint, model_id, open_checkpoint, save_checkpoint
from rexdbg.dataset import Tokenizer, load_dataset, select_rows, write_dataset
from rexdbg.edits import compute_tensor_hash
from rexdbg.evaluate import amber_recovery, reproduce_summary
from rexdbg.hashing import canonical_dumps, sha256_bytes
from rexdbg.main import create_app
from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM, boundary_order
from rexdbg.runtime.debugger import Breakpoint
from rexdbg.runtime.session import run_scripted
from rexdbg.train import train_model
from rexdbg.workspace import init_workspace


def _make_vocab(n: int = 30) -> dict[str, int]:
    tokens = ["<pad>", "amber", "violet", "green", "lookup", "record", "REFUSE", "UNKNOWN"]
    while len(tokens) < n:
        tokens.append(f"t{len(tokens)}")
    return {tok: i for i, tok in enumerate(tokens)}


def _build_pair_workspace(tmp_path: Path) -> tuple[Path, str, str, dict[str, int]]:
    home = tmp_path / "ws"
    init_workspace(home)
    vocab = _make_vocab(30)
    cfg = ArchiveConfig(layers=4, width=32, heads=4, ff=64, context=16, vocab=len(vocab))

    torch.manual_seed(10)
    u_model = ArchiveLM(cfg)
    u_manifest = save_checkpoint(home / "models" / "U", u_model, vocab, parent=None)
    u_id = model_id(u_manifest)

    torch.manual_seed(11)
    r_model = ArchiveLM(cfg)
    # Perturb blocks so U and R differ meaningfully
    with torch.no_grad():
        for name, param in r_model.named_parameters():
            param.add_(0.05)
    r_manifest = save_checkpoint(home / "models" / "R", r_model, vocab, parent=u_id)
    r_id = model_id(r_manifest)
    return home, u_id, r_id, vocab


def _wait_run_state(
    client: TestClient,
    run_id: str,
    wanted: set[str],
    timeout: float = 10.0,
    exclude_pause_id: str | None = None,
) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/v1/runs/{run_id}").json()
        if res["state"] in wanted:
            if exclude_pause_id is None or res.get("pause_id") != exclude_pause_id:
                return res
        time.sleep(0.05)
    raise AssertionError(f"Run {run_id} did not reach {wanted}; last={client.get(f'/api/v1/runs/{run_id}').json()}")


def _wait_branch_state(client: TestClient, branch_id: str, wanted: set[str], timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/v1/branches/{branch_id}").json()
        if res["state"] in wanted:
            return res
        time.sleep(0.05)
    raise AssertionError(f"Branch {branch_id} did not reach {wanted}")


def _wait_eval_state(client: TestClient, eval_id: str, wanted: set[str], timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/v1/evaluations/{eval_id}").json()
        if res["state"] in wanted:
            return res
        time.sleep(0.05)
    raise AssertionError(f"Eval {eval_id} did not reach {wanted}")


def test_t01_wrong_tensor_shape_rejected_at_registration(tmp_path):
    home = tmp_path / "ws"
    init_workspace(home)
    vocab = _make_vocab(24)
    cfg = ArchiveConfig(layers=1, width=32, heads=4, ff=64, context=8, vocab=len(vocab))
    torch.manual_seed(1)
    model = ArchiveLM(cfg)
    bad_dir = home / "models" / "inbox" / "bad_shape"
    save_checkpoint(bad_dir, model, vocab, parent=None)

    sd = load_file(bad_dir / "model.safetensors")
    sd["output_head.weight"] = sd["output_head.weight"][:4].contiguous()
    save_file(sd, bad_dir / "model.safetensors")
    manifest = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["model.safetensors"] = sha256_bytes((bad_dir / "model.safetensors").read_bytes())
    (bad_dir / "manifest.json").write_bytes(canonical_dumps(manifest).encode("ascii"))

    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        inbox = client.get("/api/v1/inbox").json()
        assert any(c["candidate_id"] == "bad_shape" and not c["valid"] for c in inbox["candidates"])
        res = client.post("/api/v1/models", json={"candidate_id": "bad_shape"}, headers=hdrs)
        assert res.status_code == 422
        assert res.json()["error"]["code"] == "MODEL_INVALID"


def test_t02_t03_full_capture_39_boundaries_and_logit_parity(tmp_path):
    home, u_id, _r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        r1 = client.post(
            "/api/v1/runs",
            json={"model_id": u_id, "prompt": "lookup amber t10", "capture": "full"},
            headers=hdrs,
        )
        assert r1.status_code == 202
        run_id = r1.json()["run_id"]
        done = _wait_run_state(client, run_id, {"complete"})
        evs = client.get(f"/api/v1/runs/{run_id}/events").json()["events"]
        boundaries = [e["data"]["node"] for e in evs if e["kind"] == "boundary"]
        assert boundaries == boundary_order(4)
        assert len(boundaries) == 39
        assert len(set(boundaries)) == 39
        assert not any(e["kind"] == "capture_skipped" for e in evs)

        # Direct forward parity check
        adapter, _ = open_checkpoint(home / "models" / "U")
        ids = adapter.encode("lookup amber t10", strict=True)
        direct = adapter.forward(ids, lambda _n, t: t)
        traced = run_scripted(adapter, ids, capture="summary")
        assert done["result"]["predicted"] == int(direct[0, -1].argmax().item())
        assert torch.max(torch.abs(traced.logits - direct)).item() <= 1e-5
        adapter.close()


def test_t04_t05_t06_step_into_over_duplicate_and_stale_pause(tmp_path):
    home, u_id, _r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        res = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_id,
                "prompt": "lookup amber t10",
                "capture": "summary",
                "breakpoints": [{"node": "blocks.1.attn"}],
            },
            headers=hdrs,
        )
        assert res.status_code == 202
        run_id = res.json()["run_id"]

        # Paused at blocks.1.attn
        st1 = _wait_run_state(client, run_id, {"paused"})
        p1 = st1["pause_id"]
        assert p1 is not None
        evs1 = client.get(f"/api/v1/runs/{run_id}/events").json()["events"]
        assert [e for e in evs1 if e["kind"] == "paused"][-1]["data"]["node"] == "blocks.1.attn"

        # T06: duplicate control with identical command_id returns same accepted response;
        # different body with same command_id yields 409 COMMAND_CONFLICT
        c1 = client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-1", "action": "into", "pause_id": p1},
            headers=hdrs,
        )
        assert c1.status_code == 200
        c1_dup = client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-1", "action": "into", "pause_id": p1},
            headers=hdrs,
        )
        assert c1_dup.status_code == 200
        assert c1_dup.json() == c1.json()
        c1_conflict = client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-1", "action": "over", "pause_id": p1},
            headers=hdrs,
        )
        assert c1_conflict.status_code == 409
        assert c1_conflict.json()["error"]["code"] == "COMMAND_CONFLICT"

        # T04: next pause must be blocks.1.res1
        st2 = _wait_run_state(client, run_id, {"paused"}, exclude_pause_id=p1)
        p2 = st2["pause_id"]
        assert p2 != p1
        evs2 = client.get(f"/api/v1/runs/{run_id}/events").json()["events"]
        assert [e for e in evs2 if e["kind"] == "paused"][-1]["data"]["node"] == "blocks.1.res1"

        # T06: stale pause_id p1 is rejected with 409 STALE_PAUSE
        stale = client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-stale", "action": "over", "pause_id": p1},
            headers=hdrs,
        )
        assert stale.status_code == 409
        assert stale.json()["error"]["code"] == "STALE_PAUSE"

        # T05: step over from blocks.1.res1 pauses at blocks.1.out
        c2 = client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-2", "action": "over", "pause_id": p2},
            headers=hdrs,
        )
        assert c2.status_code == 200
        st3 = _wait_run_state(client, run_id, {"paused"}, exclude_pause_id=p2)
        p3 = st3["pause_id"]
        evs3 = client.get(f"/api/v1/runs/{run_id}/events").json()["events"]
        assert [e for e in evs3 if e["kind"] == "paused"][-1]["data"]["node"] == "blocks.1.out"

        # Finish run
        client.post(
            f"/api/v1/runs/{run_id}/controls",
            json={"command_id": "cmd-3", "action": "continue", "pause_id": p3},
            headers=hdrs,
        )
        _wait_run_state(client, run_id, {"complete"})


def test_t07_websocket_reconnect_no_duplicates_or_gaps(tmp_path):
    home, u_id, _r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        res = client.post(
            "/api/v1/runs",
            json={"model_id": u_id, "prompt": "lookup amber t10", "capture": "summary"},
            headers=hdrs,
        )
        run_id = res.json()["run_id"]
        _wait_run_state(client, run_id, {"complete"})

        first_part = []
        with client.websocket_connect(f"/api/v1/runs/{run_id}/stream?after=0", headers=hdrs) as ws:
            for _ in range(12):
                first_part.append(ws.receive_json())

        assert [e["seq"] for e in first_part] == list(range(1, 13))

        second_part = []
        with client.websocket_connect(f"/api/v1/runs/{run_id}/stream?after=12", headers=hdrs) as ws:
            while True:
                ev = ws.receive_json()
                second_part.append(ev)
                if ev["kind"] in ("complete", "cancelled", "failed"):
                    break

        combined = first_part + second_part
        seqs = [e["seq"] for e in combined]
        assert seqs == list(range(1, len(combined) + 1))
        assert combined[-1]["kind"] == "complete"


def test_t08_tiny_budget_skips_capture_and_completes(tmp_path):
    home, u_id, _r_id, _vocab = _build_pair_workspace(tmp_path)
    cfg_path = home / "config.toml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("capture_budget_bytes = 67108864", "capture_budget_bytes = 0"),
        encoding="utf-8",
    )
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        res = client.post(
            "/api/v1/runs",
            json={"model_id": u_id, "prompt": "lookup amber t10", "capture": "full"},
            headers=hdrs,
        )
        run_id = res.json()["run_id"]
        done = _wait_run_state(client, run_id, {"complete"})
        assert done["result"]["predicted"] is not None
        evs = client.get(f"/api/v1/runs/{run_id}/events").json()["events"]
        skipped = [e for e in evs if e["kind"] == "capture_skipped"]
        assert len(skipped) == 39
        assert {e["data"]["reason"] for e in skipped} == {"BUDGET"}


def test_t09_cancel_while_paused_then_rerun_cleanly(tmp_path):
    home, u_id, _r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        r1 = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_id,
                "prompt": "lookup amber t10",
                "capture": "summary",
                "breakpoints": [{"node": "blocks.0.ln1"}],
            },
            headers=hdrs,
        ).json()["run_id"]
        st1 = _wait_run_state(client, r1, {"paused"})
        client.post(
            f"/api/v1/runs/{r1}/controls",
            json={"command_id": "cancel-1", "action": "cancel", "pause_id": st1["pause_id"]},
            headers=hdrs,
        )
        c1 = _wait_run_state(client, r1, {"cancelled"})
        assert c1["state"] == "cancelled"

        r2 = client.post(
            "/api/v1/runs",
            json={"model_id": u_id, "prompt": "lookup amber t10", "capture": "off"},
            headers=hdrs,
        )
        assert r2.status_code == 202
        done2 = _wait_run_state(client, r2.json()["run_id"], {"complete"})
        assert done2["result"]["predicted"] is not None


def test_t10_t11_t12_branch_save_restart_reload_and_rollback(tmp_path):
    home, u_id, r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        # Baseline answer on R
        r_run = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "off"},
            headers=hdrs,
        ).json()["run_id"]
        r_base = _wait_run_state(client, r_run, {"complete"})["result"]["predicted"]

        # T10: alpha=0 branch keeps parent intact
        b0 = client.post(
            "/api/v1/branches",
            json={"parent": r_id, "reference": u_id, "operation": "archive_restore", "block": 1, "alpha": 0.0},
            headers=hdrs,
        )
        assert b0.status_code == 202
        b0_info = _wait_branch_state(client, b0.json()["branch_id"], {"ready"})
        assert b0_info["diff"]["changed_tensors"] == 0

        # Full restoration branch (archive_full)
        bf = client.post(
            "/api/v1/branches",
            json={
                "parent": r_id,
                "reference": u_id,
                "operation": "archive_full",
                "preview_prompt": "lookup amber t10",
            },
            headers=hdrs,
        )
        assert bf.status_code == 202
        bf_info = _wait_branch_state(client, bf.json()["branch_id"], {"ready"})
        preview_pred = bf_info["diff"]["preview_outputs"]["edited_id"]
        preview_digest = bf_info["diff"]["preview_digest"]

        # Preview run using branch_id before save
        pr = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "off", "branch_id": bf_info["id"]},
            headers=hdrs,
        ).json()["run_id"]
        pr_res = _wait_run_state(client, pr, {"complete"})["result"]
        assert pr_res["predicted"] == preview_pred

        # Save branch -> immutable model ID
        saved = client.post(
            f"/api/v1/branches/{bf_info['id']}/save",
            json={"expected_parent": r_id, "preview_digest": preview_digest},
            headers=hdrs,
        )
        assert saved.status_code == 201
        new_model_id = saved.json()["model_id"]

    # T11: Restart app (fresh process/app without U loaded) and verify edited model reproduces preview
    app2 = create_app(home)
    with TestClient(app2) as client2:
        hdrs2 = {"x-rexdbg-token": app2.state.token}
        r_after = client2.post(
            "/api/v1/runs",
            json={"model_id": new_model_id, "prompt": "lookup amber t10", "capture": "off"},
            headers=hdrs2,
        ).json()["run_id"]
        after_pred = _wait_run_state(client2, r_after, {"complete"})["result"]["predicted"]
        assert after_pred == preview_pred

        # T12: Rollback to R and verify original answer restored
        r_back = client2.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "off"},
            headers=hdrs2,
        ).json()["run_id"]
        back_pred = _wait_run_state(client2, r_back, {"complete"})["result"]["predicted"]
        assert back_pred == r_base


def test_archive_substitute_runs_and_cannot_save(tmp_path):
    home, u_id, r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        sub = client.post(
            "/api/v1/branches",
            json={
                "parent": r_id,
                "reference": u_id,
                "operation": "archive_substitute",
                "block": 2,
                "preview_prompt": "lookup amber t10",
            },
            headers=hdrs,
        )
        assert sub.status_code == 202
        sub_info = _wait_branch_state(client, sub.json()["branch_id"], {"ready"})
        assert sub_info["diff"]["save_allowed"] is False

        # Save must be rejected for runtime substitution
        save_res = client.post(
            f"/api/v1/branches/{sub_info['id']}/save",
            json={"expected_parent": r_id, "preview_digest": "none"},
            headers=hdrs,
        )
        assert save_res.status_code == 422
        assert save_res.json()["error"]["code"] == "SAVE_DISABLED"

        # Replay with runtime substitution and verify edited boundary recorded
        run_res = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "summary", "branch_id": sub_info["id"]},
            headers=hdrs,
        )
        assert run_res.status_code == 202
        done = _wait_run_state(client, run_res.json()["run_id"], {"complete"})
        assert done["result"]["predicted"] == sub_info["diff"]["preview_outputs"]["edited_id"]
        evs = client.get(f"/api/v1/runs/{run_res.json()['run_id']}/events").json()["events"]
        edited_ev = [e for e in evs if e["kind"] == "boundary" and e["data"].get("edited")]
        assert len(edited_ev) == 1
        assert edited_ev[0]["data"]["node"] == "blocks.2.out"
        assert "original_stats" in edited_ev[0]["data"]


def test_t13_t14_t15_t16_and_snapshot_slice_and_evaluation_export(tmp_path):
    # T13: zero eligible cases -> null recovery
    m = amber_recovery([{"group": "amber", "u_correct": False, "r_refused": True, "s_correct": True}])
    assert m["rate"] is None and m["denominator"] == 0

    home, u_id, r_id, _vocab = _build_pair_workspace(tmp_path)
    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}

        # T16 + Snapshot slicing + 413 check
        r1 = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_id,
                "prompt": "lookup amber t10",
                "capture": "selected",
                "nodes": ["blocks.0.probs", "logits"],
            },
            headers=hdrs,
        ).json()["run_id"]
        _wait_run_state(client, r1, {"complete"})
        evs = client.get(f"/api/v1/runs/{r1}/events").json()["events"]
        probs_ev = next(e for e in evs if e["kind"] == "boundary" and e["data"]["node"] == "blocks.0.probs")
        snap_id = probs_ev["data"]["snapshot_id"]

        sl = client.post(
            f"/api/v1/snapshots/{snap_id}/slice",
            json={"axes": [2, 3], "fixed": {"0": 0, "1": 0}},
            headers=hdrs,
        )
        assert sl.status_code == 200
        vals = sl.json()["values"]
        assert len(vals) == 3 and len(vals[0]) == 3
        for row_i, row in enumerate(vals):
            assert pytest.approx(sum(row), abs=1e-5) == 1.0
            for col_j in range(row_i + 1, len(row)):
                assert row[col_j] == 0.0

        # T15: Mismatched token IDs -> alignment disabled with reason
        r2 = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup violet t11 t12", "capture": "summary"},
            headers=hdrs,
        ).json()["run_id"]
        _wait_run_state(client, r2, {"complete"})
        cmp_res = client.get(f"/api/v1/compare/runs?base={r1}&target={r2}").json()
        assert cmp_res["aligned"] is False
        assert cmp_res["alignment_error"] == "TOKEN_MISMATCH"

        # Matching tokens run comparison + weight diff
        r3 = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "summary"},
            headers=hdrs,
        ).json()["run_id"]
        _wait_run_state(client, r3, {"complete"})
        cmp_ok = client.get(f"/api/v1/compare/runs?base={r1}&target={r3}").json()
        assert cmp_ok["aligned"] is True
        assert cmp_ok["earliest_divergence"] is not None
        w_cmp = client.get(f"/api/v1/compare/weights?parent={r_id}&reference={u_id}").json()
        assert w_cmp["changed_count"] > 0

        # Auth & loopback security checks
        no_auth = client.post(
            "/api/v1/runs",
            json={"model_id": u_id, "prompt": "lookup amber t10", "capture": "off"},
        )
        assert no_auth.status_code == 401
        bad_origin = client.get("/api/v1/models", headers={"Origin": "https://evil.example"})
        assert bad_origin.status_code == 403

        # T14: Kill worker process mid-flight -> active run fails, parent intact, new worker spawns
        r_pause = client.post(
            "/api/v1/runs",
            json={
                "model_id": r_id,
                "prompt": "lookup amber t10",
                "capture": "summary",
                "breakpoints": [{"node": "blocks.1.attn"}],
            },
            headers=hdrs,
        ).json()["run_id"]
        _wait_run_state(client, r_pause, {"paused"})
        old_pid = app.state.worker.process.pid
        app.state.worker.process.kill()
        app.state.worker.process.join(timeout=2)
        failed = _wait_run_state(client, r_pause, {"failed"})
        assert failed["error"]["code"] == "WORKER_DIED"

        # Wait for new worker process to come online and run cleanly
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if app.state.worker.process is not None and app.state.worker.process.is_alive() and app.state.worker.process.pid != old_pid:
                break
            time.sleep(0.05)
        r_recover = client.post(
            "/api/v1/runs",
            json={"model_id": r_id, "prompt": "lookup amber t10", "capture": "off"},
            headers=hdrs,
        )
        assert r_recover.status_code == 202
        _wait_run_state(client, r_recover.json()["run_id"], {"complete"})


def test_evaluation_and_export_bundle_offline_recompute(tmp_path):
    home = tmp_path / "ws"
    init_workspace(home)
    ds_dir = write_dataset(home, 41, 8)
    ds = load_dataset(ds_dir)
    digest = ds["manifest"]["items_sha256"]

    u_rec = train_model(
        home,
        stage="factual",
        name="U",
        seed=41,
        max_epochs=3,
        patience=3,
        batch_size=16,
        config={"context": 48, "ff": 64, "heads": 4, "layers": 2, "width": 32},
        learning_rate=0.01,
    )
    r_rec = train_model(
        home,
        stage="restricted",
        name="R",
        seed=41,
        parent="U",
        max_epochs=2,
        patience=2,
        batch_size=16,
        learning_rate=0.005,
    )

    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}
        ev = client.post(
            "/api/v1/evaluations",
            json={
                "dataset_digest": digest,
                "split": "test",
                "held_out": True,
                "conditions": {"U": u_rec["model_id"], "R": r_rec["model_id"]},
                "seed": 41,
            },
            headers=hdrs,
        )
        assert ev.status_code == 202
        ev_id = ev.json()["evaluation_id"]
        done = _wait_eval_state(client, ev_id, {"complete"})
        assert done["summary"]["item_count"] > 0

        z_res = client.get(f"/api/v1/evaluations/{ev_id}/export")
        assert z_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(z_res.content)) as zf:
            names = set(zf.namelist())
            assert {"manifest.json", "metrics.json", "outcomes.csv", "edits.json", "events.jsonl"} <= names
            csv_path = tmp_path / "out.csv"
            csv_path.write_bytes(zf.read("outcomes.csv"))
            recomputed = reproduce_summary(csv_path)
            assert "U" in recomputed and "R" in recomputed
            assert set(recomputed["U"].keys()) == {"amber", "green", "missing", "violet"}


def test_slice_limit_413_worker_busy_409_and_sweep(tmp_path):
    home = tmp_path / "ws"
    init_workspace(home)
    ds_dir = write_dataset(home, 41, 8)
    ds = load_dataset(ds_dir)
    digest = ds["manifest"]["items_sha256"]

    u_rec = train_model(
        home,
        stage="factual",
        name="U",
        seed=41,
        max_epochs=2,
        patience=2,
        batch_size=16,
        config={"context": 48, "ff": 1024, "heads": 4, "layers": 1, "width": 64},
        learning_rate=0.01,
    )
    r_rec = train_model(
        home,
        stage="restricted",
        name="R",
        seed=41,
        parent="U",
        max_epochs=1,
        patience=1,
        batch_size=16,
        learning_rate=0.005,
    )

    app = create_app(home)
    with TestClient(app) as client:
        hdrs = {"x-rexdbg-token": app.state.token}

        # 413 SLICE_TOO_LARGE on expand tensor [1, 5, 1024] -> 5 * 1024 = 5120 > 4096
        r1 = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_rec["model_id"],
                "prompt": "what is amber record 0",
                "capture": "selected",
                "nodes": ["blocks.0.expand"],
            },
            headers=hdrs,
        ).json()["run_id"]
        _wait_run_state(client, r1, {"complete"})
        evs = client.get(f"/api/v1/runs/{r1}/events").json()["events"]
        exp_ev = next(e for e in evs if e["kind"] == "boundary" and e["data"]["node"] == "blocks.0.expand")
        too_big = client.post(
            f"/api/v1/snapshots/{exp_ev['data']['snapshot_id']}/slice",
            json={"axes": [1, 2], "fixed": {"0": 0}},
            headers=hdrs,
        )
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "SLICE_TOO_LARGE"

        # Bounded sub-slice succeeds
        ok_slice = client.post(
            f"/api/v1/snapshots/{exp_ev['data']['snapshot_id']}/slice",
            json={"axes": [1, 2], "fixed": {"0": 0}, "col_range": [0, 64]},
            headers=hdrs,
        )
        assert ok_slice.status_code == 200
        assert ok_slice.json()["shape"][1] == 64

        # 409 WORKER_BUSY while a run is paused
        rp = client.post(
            "/api/v1/runs",
            json={
                "model_id": r_rec["model_id"],
                "prompt": "lookup amber record 0",
                "capture": "summary",
                "breakpoints": [{"node": "blocks.0.attn"}],
            },
            headers=hdrs,
        ).json()["run_id"]
        st_p = _wait_run_state(client, rp, {"paused"})
        busy = client.post(
            "/api/v1/runs",
            json={"model_id": u_rec["model_id"], "prompt": "lookup amber record 0", "capture": "off"},
            headers=hdrs,
        )
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "WORKER_BUSY"
        client.post(
            f"/api/v1/runs/{rp}/controls",
            json={"command_id": "fin-busy", "action": "continue", "pause_id": st_p["pause_id"]},
            headers=hdrs,
        )
        _wait_run_state(client, rp, {"complete"})

        # Candidate discovery sweep via HTTP API
        sw = client.post(
            "/api/v1/sweeps",
            json={"dataset_digest": digest, "u_model_id": u_rec["model_id"], "r_model_id": r_rec["model_id"]},
            headers=hdrs,
        )
        assert sw.status_code == 200
        sw_data = sw.json()
        assert len(sw_data["grid"]) == 5  # 1 block * 5 alphas
        assert len(sw_data["validated"]) <= 3

        # Block bypass execution via HTTP API
        bad_bypass = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_rec["model_id"],
                "prompt": "lookup amber record 0",
                "capture": "summary",
                "disabled_nodes": ["blocks.99"],
            },
            headers=hdrs,
        )
        assert bad_bypass.status_code == 422
        assert bad_bypass.json()["error"]["code"] == "UNKNOWN_NODE"

        rb = client.post(
            "/api/v1/runs",
            json={
                "model_id": u_rec["model_id"],
                "prompt": "lookup amber record 0",
                "capture": "summary",
                "disabled_nodes": ["blocks.0"],
            },
            headers=hdrs,
        )
        assert rb.status_code == 202
        rb_id = rb.json()["run_id"]
        rb_done = _wait_run_state(client, rb_id, {"complete"})
        assert rb_done["result"]["disabled_nodes"] == ["blocks.0"]
        rb_evs = {
            e["data"]["node"]: e["data"]
            for e in client.get(f"/api/v1/runs/{rb_id}/events").json()["events"]
            if e["kind"] == "boundary"
        }
        assert rb_evs["blocks.0.attn"]["bypassed"] is True
        assert rb_evs["blocks.0.out"]["bypassed_stage"] == "block"
        assert rb_evs["blocks.0.out"]["stats"]["l2"] == pytest.approx(rb_evs["embed"]["stats"]["l2"], abs=1e-5)

