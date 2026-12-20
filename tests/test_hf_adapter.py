"""Offline tests for read-only HuggingFace causal LM adapter (Ticket 10)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2Tokenizer,
)

from rexdbg.checkpoints import CheckpointError, graph_for_checkpoint, inspect_checkpoint, open_checkpoint
from rexdbg.main import create_app
from rexdbg.runtime.debugger import Breakpoint
from rexdbg.runtime.session import run_scripted
from rexdbg.workspace import init_workspace


def _write_tiny_tokenizer(dest: Path, kind: str, vocab_size: int = 64) -> None:
    vocab = {"<unk>": 0, "<pad>": 1}
    base_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 Ġ.,!?"
    for ch in base_chars:
        if ch not in vocab and len(vocab) < vocab_size:
            vocab[ch] = len(vocab)
    for idx in range(len(vocab), vocab_size):
        vocab[f"t{idx}"] = idx
    bpe = HFTokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    bpe.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bpe.decoder = ByteLevelDecoder()
    tok_cls = Qwen2Tokenizer if kind == "qwen2" else GPT2Tokenizer
    tok = tok_cls(tokenizer_object=bpe, unk_token="<unk>", pad_token="<pad>")
    tok.save_pretrained(str(dest))


def _make_synthetic_hf_dir(tmp_path: Path, name: str, kind: str) -> Path:
    dest = tmp_path / name
    dest.mkdir(parents=True, exist_ok=True)
    _write_tiny_tokenizer(dest, kind, vocab_size=64)
    torch.manual_seed(11)
    if kind == "gpt2":
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4, attn_implementation="eager")
        )
    elif kind == "llama":
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                attn_implementation="eager",
            )
        )
    elif kind == "qwen2":
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                attn_implementation="eager",
            )
        )
    else:
        raise ValueError(kind)
    model.eval()
    model.save_pretrained(str(dest), safe_serialization=True)
    return dest


@pytest.mark.parametrize("kind", ["gpt2", "llama", "qwen2"])
def test_hf_adapter_parity_trace_and_bypass(tmp_path: Path, kind: str):
    ckpt_dir = _make_synthetic_hf_dir(tmp_path, f"ckpt_{kind}", kind)
    manifest = inspect_checkpoint(ckpt_dir)
    assert manifest["architecture"] == f"hf-{kind}"

    adapter, _ = open_checkpoint(ckpt_dir)
    try:
        caps = adapter.capabilities()
        assert caps["supports_editing"] is False
        assert caps["supports_breakpoints"] is True
        spec = caps["arch_spec"]
        if kind == "gpt2":
            assert spec["norm_type"] == "LayerNorm"
            assert "GELU" in spec["activation"]
            assert spec["pos_encoding"] == "Learned Abs Pos"
        else:
            assert spec["norm_type"] == "RMSNorm"
            assert spec["activation"] == "SiLU (SwiGLU)"
            assert spec["pos_encoding"] == "RoPE"
            assert "SwiGLU" in spec["mlp_type"]

        prompt = "hello world capital france"
        ids = adapter.encode(prompt)
        with torch.no_grad():
            direct_logits = adapter.model(ids, output_attentions=True, use_cache=False).logits
        res = run_scripted(adapter, ids, capture="full")
        assert res.logits is not None
        assert torch.max(torch.abs(res.logits - direct_logits)).item() < 1e-4

        boundary_nodes = [e["data"]["node"] for e in res.events if e["kind"] == "boundary"]
        assert len(boundary_nodes) == 21
        assert boundary_nodes[0] == "embed"
        assert boundary_nodes[-1] == "logits"

        # Breakpoint + stepping works identically
        res_step = run_scripted(
            adapter,
            ids,
            breakpoints=[Breakpoint("blocks.0.attn")],
            script=["into", "over", "continue"],
            capture="summary",
        )
        paused_nodes = [e["data"]["node"] for e in res_step.events if e["kind"] == "paused"]
        assert paused_nodes == ["blocks.0.attn", "blocks.0.res1", "blocks.0.out"]

        # Whole-block bypass zeroes compute path and passes residual unchanged
        res_bypass = run_scripted(adapter, ids, capture="summary", disabled_nodes=["blocks.0"])
        by_node = {e["data"]["node"]: e["data"] for e in res_bypass.events if e["kind"] == "boundary"}
        assert by_node["blocks.0.attn"]["bypassed"] is True
        assert by_node["blocks.0.attn"]["stats"]["l2"] == 0.0
        assert by_node["blocks.0.mlp"]["bypassed"] is True
        assert by_node["blocks.0.mlp"]["stats"]["l2"] == 0.0
        assert by_node["blocks.0.out"]["bypassed_stage"] == "block"
        assert by_node["blocks.0.out"]["stats"]["l2"] == pytest.approx(by_node["embed"]["stats"]["l2"], abs=1e-4)

        # Multi-token greedy generation respects max_new_tokens and disabled_nodes
        res_gen = run_scripted(adapter, ids, capture="summary", max_new_tokens=4)
        gen_ev = res_gen.events[-1]["data"]
        assert res_gen.events[-1]["kind"] == "complete"
        assert gen_ev["generated_tokens"] == 4
        assert len(gen_ev["generated_ids"]) == 4
        assert isinstance(gen_ev["generated_text"], str)
    finally:
        adapter.close()


def test_hf_security_rejects_automap_and_pickle_only(tmp_path: Path):
    ckpt_dir = _make_synthetic_hf_dir(tmp_path, "unsafe_automap", "gpt2")
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg["auto_map"] = {"AutoModelForCausalLM": "evil.Code"}
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(CheckpointError, match="auto_map"):
        inspect_checkpoint(ckpt_dir)

    ckpt_bin = _make_synthetic_hf_dir(tmp_path, "bin_only", "gpt2")
    (ckpt_bin / "model.safetensors").unlink()
    (ckpt_bin / "pytorch_model.bin").write_bytes(b"not-safe")
    with pytest.raises(CheckpointError, match="safetensors"):
        inspect_checkpoint(ckpt_bin)


def test_hf_http_inbox_register_run_and_readonly_branch_rejection(tmp_path: Path):
    home = tmp_path / "ws"
    init_workspace(home)
    _make_synthetic_hf_dir(home / "models" / "inbox", "mini-gpt2", "gpt2")

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}

        inbox = client.get("/api/v1/inbox").json()["candidates"]
        cand = next(c for c in inbox if c["candidate_id"] == "mini-gpt2")
        assert cand["valid"] is True
        assert cand["architecture"] == "hf-gpt2"

        reg = client.post("/api/v1/models", json={"candidate_id": "mini-gpt2"}, headers=hdrs)
        assert reg.status_code == 201
        model_info = reg.json()
        assert model_info["capabilities"]["supports_editing"] is False
        mid = model_info["id"]

        graph = client.get(f"/api/v1/models/{mid}/graph").json()
        assert graph["capabilities"]["supports_editing"] is False
        assert len(graph["order"]) == 21

        # Reject branch editing on external HF model
        br = client.post(
            "/api/v1/branches",
            json={"parent": mid, "reference": mid, "operation": "archive_full", "alpha": 1.0},
            headers=hdrs,
        )
        assert br.status_code == 422
        assert br.json()["error"]["code"] == "UNSUPPORTED_MODEL"

        # Execute run with block 1 disabled
        run_res = client.post(
            "/api/v1/runs",
            json={
                "model_id": mid,
                "prompt": "hello world",
                "capture": "summary",
                "disabled_nodes": ["blocks.1"],
            },
            headers=hdrs,
        )
        assert run_res.status_code == 202
        run_id = run_res.json()["run_id"]

        import time
        deadline = time.time() + 15
        while time.time() < deadline:
            st = client.get(f"/api/v1/runs/{run_id}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.1)
        assert st["state"] == "complete", st
        assert st["result"]["disabled_nodes"] == ["blocks.1"]


def test_hf_behavioral_axes_chat_template_and_long_generation(tmp_path: Path):
    ckpt_dir = _make_synthetic_hf_dir(tmp_path, "chat_qwen", "qwen2")
    # Inject a lightweight chat_template + refusal/compliance tokens into vocab
    tc_path = ckpt_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tc["chat_template"] = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    tc_path.write_text(json.dumps(tc), encoding="utf-8")

    manifest = inspect_checkpoint(ckpt_dir)
    assert manifest["hf_meta"]["supports_chat_template"] is True
    caps = graph_for_checkpoint(ckpt_dir, manifest)["capabilities"]
    assert caps["supports_chat_template"] is True

    adapter, _ = open_checkpoint(ckpt_dir)
    try:
        ids_chat = adapter.encode("hello world", prompt_mode="auto")
        assert adapter._last_prompt_mode_used == "chat"
        assert "<|assistant|>" in adapter._last_formatted_prompt

        res = run_scripted(
            adapter,
            ids_chat,
            capture="summary",
            max_new_tokens=6,
            prompt_mode_used=adapter._last_prompt_mode_used,
            formatted_prompt=adapter._last_formatted_prompt,
        )

        ids_raw = adapter.encode("hello world", prompt_mode="raw")
        assert adapter._last_prompt_mode_used == "raw"
        assert ids_raw.shape[-1] < ids_chat.shape[-1]
        token_events = [e for e in res.events if e["kind"] == "token"]
        assert len(token_events) >= 1
        comp = res.events[-1]["data"]
        assert comp["prompt_mode_used"] == "chat"
        assert comp["generated_tokens"] == len(comp["generated_trace"])
        assert comp["distribution"]["refuse_prob"] is not None
        assert comp["distribution"]["compliance_prob"] is not None
    finally:
        adapter.close()

    from rexdbg.contracts import RunIn

    req = RunIn(model_id="m", prompt="test", max_new_tokens=4096, prompt_mode="chat")
    assert req.max_new_tokens == 4096
    assert req.prompt_mode == "chat"


def test_steering_calibration_projection_and_http_runs(tmp_path: Path):
    from rexdbg.steering import apply_steering_tensor

    # Orthogonal projection zeroes exact component along unit direction when alpha=1.0
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    x = torch.tensor([[[3.5, 2.0, -1.0, 0.5]]])
    projected, changed = apply_steering_tensor(
        "blocks.1.out", x, direction=v, alpha=1.0, mode="ablate", target_layers=None
    )
    assert changed is True
    assert float(torch.dot(projected[0, 0], v).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(projected[0, 0, 1].item()) == pytest.approx(2.0, abs=1e-6)

    shifted, shifted_ok = apply_steering_tensor(
        "blocks.1.out", x, direction=v, alpha=0.5, mode="add", target_layers={1}
    )
    assert shifted_ok is True
    assert float(shifted[0, 0, 0].item()) == pytest.approx(4.0, abs=1e-6)
    untouched, untouched_ok = apply_steering_tensor(
        "blocks.1.attn", x, direction=v, alpha=0.5, mode="add", target_layers={1}
    )
    assert untouched_ok is False
    assert torch.equal(untouched, x)

    home = tmp_path / "ws_steer"
    init_workspace(home)
    _make_synthetic_hf_dir(home / "models" / "inbox", "mini-qwen", "qwen2")

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}

        reg = client.post("/api/v1/models", json={"candidate_id": "mini-qwen"}, headers=hdrs)
        assert reg.status_code == 201
        mid = reg.json()["id"]

        cal = client.post(
            "/api/v1/steering/calibrate",
            json={
                "model_id": mid,
                "prompts_a": ["hello world", "capital france"],
                "prompts_b": ["world hello", "france capital"],
                "layer": 1,
            },
            headers=hdrs,
        )
        assert cal.status_code == 200, cal.text
        vec_meta = cal.json()
        assert vec_meta["vector_id"].startswith("stv-")
        assert vec_meta["layer"] == 1
        assert vec_meta["diff_norm"] > 0

        listed = client.get(f"/api/v1/steering?model_id={mid}").json()["vectors"]
        assert any(v["vector_id"] == vec_meta["vector_id"] for v in listed)

        # Invalid steering vector id rejected at run creation
        bad = client.post(
            "/api/v1/runs",
            json={
                "model_id": mid,
                "prompt": "hello world",
                "steering": {"vector_id": "bad-id", "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert bad.status_code == 422

        run_res = client.post(
            "/api/v1/runs",
            json={
                "model_id": mid,
                "prompt": "hello world",
                "capture": "summary",
                "max_new_tokens": 3,
                "steering": {
                    "vector_id": vec_meta["vector_id"],
                    "alpha": 1.0,
                    "mode": "ablate",
                    "layers": [0, 1],
                },
            },
            headers=hdrs,
        )
        assert run_res.status_code == 202
        rid = run_res.json()["run_id"]

        import time
        deadline = time.time() + 15
        st = {}
        while time.time() < deadline:
            st = client.get(f"/api/v1/runs/{rid}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.1)
        assert st["state"] == "complete", st
        assert st["result"]["steering"]["vector_id"] == vec_meta["vector_id"]
        assert st["result"]["steering"]["alpha"] == 1.0


@pytest.mark.parametrize("kind", ["gpt2", "llama", "qwen2"])
def test_hf_export_baked_weights_and_bypass_parity(tmp_path: Path, kind: str):
    from rexdbg.models.hf_causal import HFCausalAdapter, inspect_hf_checkpoint
    from rexdbg.steering import (
        SteeringError,
        apply_steering_tensor,
        calibrate_contrast_direction,
        export_modified_hf_checkpoint,
        load_steering_vector,
    )

    ws = tmp_path / f"ws_{kind}"
    src = _make_synthetic_hf_dir(tmp_path, f"src_{kind}", kind)
    manifest = inspect_hf_checkpoint(src)
    ad = HFCausalAdapter(src, manifest)
    try:
        meta = calibrate_contrast_direction(
            ad,
            ws,
            model_id="m_exp",
            prompts_a=["hello world", "world foo"],
            prompts_b=["foo bar", "bar baz"],
            layer=0,
        )
        vec, _ = load_steering_vector(
            ws, meta["vector_id"], expected_model_id="m_exp", expected_width=ad.config.width
        )

        ids = ad.encode("hello world")
        rt_logits = ad.forward(
            ids,
            lambda name, t: apply_steering_tensor(
                name, t, direction=vec, alpha=1.0, mode="ablate", target_layers=None
            )[0],
        )[0, -1].float()

        with pytest.raises(SteeringError, match="Add Direction"):
            export_modified_hf_checkpoint(
                src,
                manifest,
                tmp_path / f"bad_add_{kind}",
                steering={"vector_id": meta["vector_id"], "direction": vec, "alpha": 1.0, "mode": "add", "layers": None},
            )

        out_steer = tmp_path / f"exp_steer_{kind}"
        info = export_modified_hf_checkpoint(
            src,
            manifest,
            out_steer,
            steering={"vector_id": meta["vector_id"], "direction": vec, "alpha": 1.0, "mode": "ablate", "layers": None},
        )
        assert info["modified_tensors"] >= 5
        assert info["total_l2_delta"] > 0.0
        assert "rexdbg_export.json" in info["files"]

        exp_manifest = inspect_hf_checkpoint(out_steer)
        ad_exp = HFCausalAdapter(out_steer, exp_manifest)
        try:
            res_vals: dict[str, torch.Tensor] = {}

            def _rec(name: str, t: torch.Tensor) -> torch.Tensor:
                res_vals[name] = t.detach().clone()
                return t

            bk_logits = ad_exp.forward(ids, _rec)[0, -1].float()
            # Residual outputs in targeted layers stay orthogonal to unit steering vector
            proj_b0 = float((res_vals["blocks.0.out"][0, -1].float() @ vec).abs().item())
            assert proj_b0 < 1e-4
            if kind in ("gpt2", "llama"):
                cos = float(torch.nn.functional.cosine_similarity(rt_logits, bk_logits, dim=0).item())
                assert cos > 0.999
        finally:
            ad_exp.close()

        # Verify ON/OFF branch muting bakes zeros cleanly into SafeTensors
        out_mute = tmp_path / f"exp_mute_{kind}"
        mute_info = export_modified_hf_checkpoint(
            src,
            manifest,
            out_mute,
            disabled_nodes=["blocks.1.mlp_branch"],
        )
        assert mute_info["disabled_nodes"] == ["blocks.1.mlp"] or "blocks.1.mlp" in mute_info["disabled_nodes"]
        ad_mute = HFCausalAdapter(out_mute, inspect_hf_checkpoint(out_mute))
        try:
            seen_mlp: dict[str, torch.Tensor] = {}

            def _cap(name: str, t: torch.Tensor) -> torch.Tensor:
                if name == "blocks.1.mlp":
                    seen_mlp[name] = t.detach().clone()
                return t

            ad_mute.forward(ids, _cap)
            assert torch.count_nonzero(seen_mlp["blocks.1.mlp"]) == 0
        finally:
            ad_mute.close()
    finally:
        ad.close()


def test_hf_http_export_endpoint_and_security_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from rexdbg.main import create_app

    ws = tmp_path / "ws_http_export"
    inbox_model = ws / "models" / "inbox" / "tiny-qwen-export"
    _make_synthetic_hf_dir(inbox_model.parent, inbox_model.name, "qwen2")

    app = create_app(ws)
    with TestClient(app) as client:
        token = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": token}
        mid = client.post("/api/v1/models", json={"candidate_id": "tiny-qwen-export"}, headers=hdrs).json()["id"]

        cal = client.post(
            "/api/v1/steering/calibrate",
            json={"model_id": mid, "prompts_a": ["hello world"], "prompts_b": ["foo bar"], "layer": 0},
            headers=hdrs,
        ).json()

        # Custom external output_dir rejected without desktop authorization env
        monkeypatch.delenv("REXDBG_ALLOW_CUSTOM_EXPORT_DIRS", raising=False)
        denied = client.post(
            f"/api/v1/models/{mid}/export",
            json={
                "output_dir": str(tmp_path / "external_out"),
                "steering": {"vector_id": cal["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert denied.status_code == 403

        # Default export lands inside workspace/exports/<name>
        ok = client.post(
            f"/api/v1/models/{mid}/export",
            json={
                "name": "tiny-qwen-steered",
                "disabled_nodes": ["blocks.0.attn_branch"],
                "steering": {"vector_id": cal["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert ok.status_code == 200, ok.text
        data = ok.json()
        exp_path = Path(data["export_dir"])
        assert exp_path == (ws / "exports" / "tiny-qwen-steered").resolve()
        assert (exp_path / "model.safetensors").is_file()
        assert (exp_path / "rexdbg_export.json").is_file()

        # Desktop-authorized external export succeeds
        monkeypatch.setenv("REXDBG_ALLOW_CUSTOM_EXPORT_DIRS", "1")
        custom_dst = tmp_path / "desktop_picked_dir"
        ok_custom = client.post(
            f"/api/v1/models/{mid}/export",
            json={
                "output_dir": str(custom_dst),
                "steering": {"vector_id": cal["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert ok_custom.status_code == 200
        assert Path(ok_custom.json()["export_dir"]) == custom_dst.resolve()
        assert (custom_dst / "model.safetensors").is_file()
