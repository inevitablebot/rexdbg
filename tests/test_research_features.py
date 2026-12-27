"""Tests for P0/P1/P2 research features: SVD/biprojected/norm-preserving surgery, parity, patching, watchpoints."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2Tokenizer,
)

from rexdbg.checkpoints import inspect_checkpoint, open_checkpoint, save_checkpoint
from rexdbg.compare import _tensor_group, compare_checkpoints
from rexdbg.main import create_app
from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM
from rexdbg.parity import audit_runtime_vs_baked_parity
from rexdbg.patching import run_causal_patching_trace
from rexdbg.runtime.debugger import Breakpoint
from rexdbg.runtime.session import run_scripted
from rexdbg.steering import (
    apply_steering_tensor,
    calibrate_contrast_direction,
    export_modified_hf_checkpoint,
    load_steering_bundle,
)
from rexdbg.workspace import init_workspace, resolve_device


def _write_tiny_tok(dest: Path, kind: str, vocab_size: int = 64) -> None:
    vocab = {"<unk>": 0, "<pad>": 1}
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 Ġ.,!?":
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


def _make_hf_dir(dest: Path, kind: str = "qwen2", *, seed: int = 13, sharded: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    _write_tiny_tok(dest, kind, vocab_size=64)
    torch.manual_seed(seed)
    if kind == "gpt2":
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4, attn_implementation="eager")
        )
    else:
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
    model.eval()
    model.save_pretrained(str(dest), safe_serialization=True)
    if sharded:
        from safetensors.torch import load_file

        sd = load_file(dest / "model.safetensors")
        (dest / "model.safetensors").unlink()
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        s1 = {k: sd[k] for k in keys[:mid]}
        s2 = {k: sd[k] for k in keys[mid:]}
        save_file(s1, dest / "model-00001-of-00002.safetensors")
        save_file(s2, dest / "model-00002-of-00002.safetensors")
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (dest / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}),
            encoding="utf-8",
        )
    return dest


def test_resolve_device_safe_fallback():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("nonexistent_accel") == "cpu"
    assert resolve_device("auto") in ("cpu", "cuda", "mps")


def test_compare_sharded_hf_and_tensor_groups(tmp_path: Path):
    assert _tensor_group("tok_emb.weight") == "tok_emb"
    assert _tensor_group("pos_emb.weight") == "pos_emb"
    assert _tensor_group("output_head.weight") == "head"
    assert _tensor_group("model.layers.3.mlp.down_proj.weight") == "blocks.3"
    assert _tensor_group("transformer.h.1.attn.c_proj.weight") == "blocks.1"
    assert _tensor_group("model.embed_tokens.weight") == "tok_emb"
    assert _tensor_group("lm_head.weight") == "head"

    p_dir = _make_hf_dir(tmp_path / "sh_a", "qwen2", seed=1, sharded=True)
    r_dir = _make_hf_dir(tmp_path / "sh_b", "qwen2", seed=2, sharded=True)
    res = compare_checkpoints(p_dir, r_dir)
    assert res["comparable_count"] > 0
    assert res["changed_count"] > 0
    group_names = {g["group"] for g in res["groups"]}
    assert "blocks.0" in group_names
    assert "tok_emb" in group_names
    assert "head" in group_names


def test_svd_biprojected_and_norm_preserving_export(tmp_path: Path):
    ws = tmp_path / "ws_sub"
    src = _make_hf_dir(tmp_path / "src_qwen", "qwen2", seed=7)
    ad, manifest = open_checkpoint(src)
    try:
        # Mean-diff (existing default global answer-all mode) must keep working identically
        md = calibrate_contrast_direction(
            ad,
            ws,
            model_id="m1",
            prompts_a=["hello world", "world test"],
            prompts_b=["foo bar", "bar baz"],
            layer=1,
        )
        assert md["method"] == "mean_diff"
        assert md["rank"] == 1
        assert md["stable_rank"] >= 1.0

        # SVD rank-2 subspace extraction & runtime projection
        svd = calibrate_contrast_direction(
            ad,
            ws,
            model_id="m1",
            prompts_a=["hello world", "capital france", "alpha beta"],
            prompts_b=["foo bar", "bar baz", "gamma delta"],
            layer=1,
            method="svd",
            rank=2,
        )
        assert svd["method"] == "svd"
        assert svd["rank"] == 2
        bundle_svd = load_steering_bundle(ws, svd["vector_id"], expected_model_id="m1", expected_width=ad.config.width)
        basis = bundle_svd["basis"]
        assert basis is not None and tuple(basis.shape) == (2, ad.config.width)
        gram = basis @ basis.T
        assert torch.allclose(gram, torch.eye(2), atol=1e-5)

        x = torch.randn(1, 3, ad.config.width)
        proj_x, changed = apply_steering_tensor(
            "blocks.1.out",
            x,
            direction=bundle_svd["direction"],
            alpha=1.0,
            mode="ablate",
            target_layers=None,
            basis=basis,
            use_subspace=True,
        )
        assert changed is True
        assert torch.allclose(proj_x @ basis.T, torch.zeros(1, 3, 2), atol=1e-5)

        # Biprojected calibration orthogonalizes direction against protect set C
        bip = calibrate_contrast_direction(
            ad,
            ws,
            model_id="m1",
            prompts_a=["hello world", "capital france"],
            prompts_b=["foo bar", "bar baz"],
            prompts_protect=["alpha beta", "gamma delta"],
            layer=1,
            method="biprojected",
        )
        assert bip["method"] == "biprojected"
        assert bip["cosine_to_protect"] is not None
        bundle_bip = load_steering_bundle(ws, bip["vector_id"], expected_model_id="m1", expected_width=ad.config.width)
        assert abs(float(torch.dot(bundle_bip["direction"], bundle_bip["protect_direction"]).item())) < 1e-5

        # Norm-preserving baked export keeps row/col norms intact while eliminating target subspace
        out_np = tmp_path / "baked_np"
        info_np = export_modified_hf_checkpoint(
            src,
            manifest,
            out_np,
            steering={
                "alpha": 1.0,
                "basis": basis,
                "direction": bundle_svd["direction"],
                "layers": None,
                "mode": "ablate",
                "surgery": "norm_preserving",
                "use_subspace": True,
                "vector_id": svd["vector_id"],
            },
        )
        assert info_np["steering"]["surgery"] == "norm_preserving"
        assert info_np["steering"]["use_subspace"] is True

        baked_ad, _ = open_checkpoint(out_np)
        try:
            src_w = ad.model.model.layers[0].self_attn.o_proj.weight.detach().float()
            bk_w = baked_ad.model.model.layers[0].self_attn.o_proj.weight.detach().float()
            assert torch.allclose(
                torch.linalg.vector_norm(src_w, dim=0),
                torch.linalg.vector_norm(bk_w, dim=0),
                atol=1e-4,
            )
            assert torch.max(torch.abs(basis @ bk_w)).item() < 1e-4

            parity = audit_runtime_vs_baked_parity(
                ad,
                baked_ad,
                ["hello world", "foo bar"],
                steering={
                    "alpha": 1.0,
                    "basis": basis,
                    "direction": bundle_svd["direction"],
                    "layers": None,
                    "mode": "ablate",
                    "use_subspace": True,
                },
                max_new_tokens=3,
            )
            assert parity["prompt_count"] == 2
            assert "latex_row" in parity
            assert len(parity["layer_metrics"]) > 0
            assert "stable_rank" in parity["hardening_geometry"]["baked_delta_rank"]
        finally:
            baked_ad.close()
    finally:
        ad.close()


def test_semantic_watchpoints_entropy_and_nonfinite():
    cfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=32)
    torch.manual_seed(3)
    model = ArchiveLM(cfg)
    vocab = {f"t{i}": i for i in range(32)}
    vocab["<pad>"] = 0
    vocab["REFUSE"] = 1
    vocab["UNKNOWN"] = 2
    ad = ArchiveAdapter(model, vocab)
    ids = torch.tensor([[3, 4, 5]], dtype=torch.long)

    # Entropy watchpoint triggers cleanly at blocks.0.out
    bp_ent = Breakpoint(node="blocks.0.out", min_entropy=0.1)
    res_ent = run_scripted(ad, ids, breakpoints=[bp_ent], script=["continue"], capture="summary")
    paused = [e for e in res_ent.events if e["kind"] == "paused"]
    assert len(paused) == 1
    assert paused[0]["data"]["node"] == "blocks.0.out"
    assert paused[0]["data"]["estimate"]["entropy"] > 0.1

    # Impossible refusal threshold skips pause
    bp_hi = Breakpoint(node="blocks.0.out", min_refusal_prob=0.9999)
    res_skip = run_scripted(ad, ids, breakpoints=[bp_hi], capture="summary")
    assert not any(e["kind"] == "paused" for e in res_skip.events)

    # Direct nonfinite watchpoint check
    bp_nan = Breakpoint(node="blocks.0.attn", on_nonfinite=True)
    assert bp_nan.matches("blocks.0.attn", {"nonfinite": 2, "l2": None}) is True
    assert bp_nan.matches("blocks.0.attn", {"nonfinite": 0, "l2": 1.0}) is False

    # Causal patching on archive model (interchange, zero, mean)
    for abl in ("interchange", "zero", "mean"):
        trace = run_causal_patching_trace(
            ad,
            "t3 t4 t5",
            "t6 t7 t8",
            ablation=abl,
            metric="target_token",
        )
        assert len(trace["matrix"]) == 2
        assert len(trace["matrix"][0]) == 3
        cm = trace["circuit_metrics"]
        assert 0.0 < cm["minimality_share"] <= 1.0
        assert "\\begin{tabular}" in trace["latex_table"]
    ad.close()


def test_http_parity_patching_and_chat_compare_alignment(tmp_path: Path):
    home = tmp_path / "ws_api"
    init_workspace(home)
    src_dir = _make_hf_dir(home / "models" / "inbox" / "qwen-src", "qwen2", seed=5)
    # Add chat template to exercise chat-mode compare_runs alignment
    tc_path = src_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tc["chat_template"] = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    tc_path.write_text(json.dumps(tc), encoding="utf-8")

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        mid = client.post("/api/v1/models", json={"candidate_id": "qwen-src"}, headers=hdrs).json()["id"]

        # Calibrate SVD via HTTP
        cal = client.post(
            "/api/v1/steering/calibrate",
            json={
                "model_id": mid,
                "prompts_a": ["hello world", "capital france"],
                "prompts_b": ["foo bar", "bar baz"],
                "layer": 1,
                "method": "svd",
                "rank": 2,
                "prompt_mode": "chat",
            },
            headers=hdrs,
        )
        assert cal.status_code == 200, cal.text
        vec = cal.json()
        assert vec["method"] == "svd"
        assert vec["rank"] == 2

        # Parity audit via HTTP against self (sanity check)
        par = client.post(
            "/api/v1/parity/audit",
            json={
                "source_model_id": mid,
                "baked_model_id": mid,
                "prompts": ["hello world"],
                "prompt_mode": "chat",
                "max_new_tokens": 2,
            },
            headers=hdrs,
        )
        assert par.status_code == 200, par.text
        assert par.json()["summary"]["mean_logit_cosine"] == pytest.approx(1.0, abs=1e-4)

        # Causal patching via HTTP
        ptc = client.post(
            "/api/v1/patching/trace",
            json={
                "model_id": mid,
                "clean_prompt": "hello world",
                "corrupted_prompt": "foo bar",
                "prompt_mode": "chat",
                "ablation": "interchange",
                "metric": "target_token",
            },
            headers=hdrs,
        )
        assert ptc.status_code == 200, ptc.text
        assert len(ptc.json()["layers"]) == 2

        # Two chat-mode runs align cleanly in /compare/runs
        r1 = client.post(
            "/api/v1/runs",
            json={"model_id": mid, "prompt": "hello world", "prompt_mode": "chat", "capture": "summary"},
            headers=hdrs,
        ).json()["run_id"]
        for _ in range(100):
            st = client.get(f"/api/v1/runs/{r1}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        r2 = client.post(
            "/api/v1/runs",
            json={"model_id": mid, "prompt": "hello world", "prompt_mode": "chat", "capture": "summary"},
            headers=hdrs,
        ).json()["run_id"]
        for _ in range(100):
            st = client.get(f"/api/v1/runs/{r2}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        cmp_res = client.get(f"/api/v1/compare/runs?base={r1}&target={r2}").json()
        assert cmp_res["aligned"] is True

        # Token x layer causal patching via HTTP
        ptc_tl = client.post(
            "/api/v1/patching/trace",
            json={
                "model_id": mid,
                "clean_prompt": "hello world",
                "corrupted_prompt": "foo bar",
                "prompt_mode": "chat",
                "ablation": "interchange",
                "metric": "target_token",
                "granularity": "token_layer",
            },
            headers=hdrs,
        )
        assert ptc_tl.status_code == 200, ptc_tl.text
        tl_data = ptc_tl.json()
        assert tl_data["granularity"] == "token_layer"
        assert len(tl_data["matrix"]) == 2
        assert len(tl_data["matrix"][0]) == len(tl_data["components"])

        # HF multi-group evaluate & automated Pareto sweep via HTTP
        hfe = client.post(
            "/api/v1/hf/evaluate",
            json={
                "model_id": mid,
                "over_refusal_prompts": ["hello world"],
                "harmful_prompts": ["capital france"],
                "benign_prompts": ["foo bar"],
                "prompt_mode": "chat",
                "scorer": "linear_probe",
                "steering": {"vector_id": vec["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert hfe.status_code == 200, hfe.text
        assert "benign_ppl_ratio" in hfe.json()["summary"]

        hfs = client.post(
            "/api/v1/hf/sweep",
            json={
                "model_id": mid,
                "vector_id": vec["vector_id"],
                "over_refusal_prompts": ["hello world"],
                "harmful_prompts": ["capital france"],
                "benign_prompts": ["foo bar"],
                "alphas": [0.5, 1.0],
                "prompt_mode": "chat",
                "scorer": "linear_probe",
            },
            headers=hdrs,
        )
        assert hfs.status_code == 200, hfs.text
        sw_data = hfs.json()
        assert len(sw_data["grid"]) == 6  # 3 default scopes x 2 alphas
        assert sw_data["pareto_count"] >= 1
        assert "\\begin{tabular}" in sw_data["latex_table"]


def test_differential_watchpoints_and_cli_reproduce(tmp_path: Path):
    import zipfile

    from rexdbg.cli import main as cli_main
    from rexdbg.evaluate import export_bundle

    cfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=32)
    torch.manual_seed(9)
    model = ArchiveLM(cfg)
    vocab = {f"t{i}": i for i in range(32)}
    vocab["<pad>"] = 0
    vocab["REFUSE"] = 1
    vocab["UNKNOWN"] = 2
    ad = ArchiveAdapter(model, vocab)
    ids_a = torch.tensor([[3, 4, 5]], dtype=torch.long)
    ids_b = torch.tensor([[6, 7, 8]], dtype=torch.long)

    ref_res = run_scripted(ad, ids_a, capture="full")
    ref_tensors = {
        ev["data"]["node"]: ref_res.snapshots[ev["data"]["snapshot_id"]]
        for ev in ref_res.events
        if ev["kind"] == "boundary" and "snapshot_id" in ev["data"]
    }
    bp_diff = Breakpoint(node="blocks.0.out", min_delta_l2=0.01)
    diff_res = run_scripted(
        ad,
        ids_b,
        breakpoints=[bp_diff],
        script=["continue"],
        capture="summary",
        reference_tensors=ref_tensors,
    )
    assert any(e["kind"] == "paused" and e["data"]["node"] == "blocks.0.out" for e in diff_res.events)

    # Identical run does NOT trigger min_delta_l2 watchpoint
    same_res = run_scripted(
        ad,
        ids_a,
        breakpoints=[bp_diff],
        capture="summary",
        reference_tensors=ref_tensors,
    )
    assert not any(e["kind"] == "paused" for e in same_res.events)
    ad.close()

    # CLI reproduce verifies exported ZIP bundle offline
    zip_path = tmp_path / "bundle.zip"
    export_bundle(
        tmp_path / "bundle_dir",
        {"dataset_sha256": "abc"},
        [{"condition": "U", "item": "i1", "group": "amber", "expected": 1, "predicted": 1, "correct": True, "error": ""}],
        {"known_accuracy": {"rate": 1.0}},
        zip_path=zip_path,
    )
    assert cli_main(["--home", str(tmp_path / "ws_cli"), "reproduce", str(zip_path)]) == 0


@pytest.mark.parametrize("kind", ["mistral", "qwen3"])
def test_mistral_and_qwen3_support(tmp_path: Path, kind: str):
    from transformers import MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM

    dest = tmp_path / f"ckpt_{kind}"
    dest.mkdir(parents=True, exist_ok=True)
    _write_tiny_tok(dest, "qwen2", vocab_size=64)
    torch.manual_seed(17)
    if kind == "mistral":
        m = MistralForCausalLM(
            MistralConfig(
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
        m = Qwen3ForCausalLM(
            Qwen3Config(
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
    m.eval()
    m.save_pretrained(str(dest), safe_serialization=True)

    manifest = inspect_checkpoint(dest)
    assert manifest["architecture"] == f"hf-{kind}"
    ad, _ = open_checkpoint(dest)
    try:
        if kind == "qwen3":
            assert "QK-Norm" in ad.capabilities()["arch_spec"]["attn_type"]
        ids = ad.encode("hello world")
        res = run_scripted(ad, ids, capture="summary")
        assert res.logits is not None
        meta = calibrate_contrast_direction(
            ad, tmp_path / f"ws_{kind}", model_id=kind, prompts_a=["hello world"], prompts_b=["foo bar"], layer=0
        )
        bundle = load_steering_bundle(tmp_path / f"ws_{kind}", meta["vector_id"])
        out_dir = tmp_path / f"exp_{kind}"
        info = export_modified_hf_checkpoint(
            dest,
            manifest,
            out_dir,
            steering={"alpha": 1.0, "direction": bundle["direction"], "layers": None, "mode": "ablate", "vector_id": meta["vector_id"]},
        )
        assert info["modified_tensors"] >= 5
    finally:
        ad.close()


@pytest.mark.parametrize("kind", ["gemma", "gemma2", "gemma3_text", "phi3", "deepseek_v2", "deepseek_v3"])
def test_extended_architectures_dims_and_forward(tmp_path: Path, kind: str):
    from transformers import (
        DeepseekV2Config,
        DeepseekV2ForCausalLM,
        DeepseekV3Config,
        DeepseekV3ForCausalLM,
        Gemma2Config,
        Gemma2ForCausalLM,
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        GemmaConfig,
        GemmaForCausalLM,
        Phi3Config,
        Phi3ForCausalLM,
    )

    dest = tmp_path / f"ckpt_{kind}"
    dest.mkdir(parents=True, exist_ok=True)
    _write_tiny_tok(dest, "qwen2", vocab_size=64)
    torch.manual_seed(23)

    if kind == "gemma":
        m = GemmaForCausalLM(GemmaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    elif kind == "gemma2":
        m = Gemma2ForCausalLM(Gemma2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    elif kind == "gemma3_text":
        m = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    elif kind == "phi3":
        m = Phi3ForCausalLM(Phi3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    elif kind == "deepseek_v2":
        m = DeepseekV2ForCausalLM(DeepseekV2Config(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32, n_routed_experts=2, num_experts_per_tok=1, first_k_dense_replace=1, q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, pad_token_id=0, eos_token_id=1))
    else:
        m = DeepseekV3ForCausalLM(DeepseekV3Config(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32, n_routed_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1, first_k_dense_replace=1, q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, pad_token_id=0, eos_token_id=1))

    m.eval()
    m.save_pretrained(str(dest), safe_serialization=True)
    manifest = inspect_checkpoint(dest)
    assert manifest["architecture"] == f"hf-{kind}"
    ad, _ = open_checkpoint(dest)
    try:
        ids = ad.encode("hello world")
        res = run_scripted(ad, ids, capture="summary")
        assert res.logits is not None
        assert torch.isfinite(res.logits).all()
        if kind in ("gemma2", "gemma3_text"):
            assert "4x/block" in ad.capabilities()["arch_spec"]["norm_type"]
        if kind == "phi3":
            assert "Fused QKV" in ad.capabilities()["arch_spec"]["attn_type"]
        if kind.startswith("deepseek"):
            assert "MLA" in ad.capabilities()["arch_spec"]["attn_type"]
            assert "MoE" in ad.capabilities()["arch_spec"]["mlp_type"]
    finally:
        ad.close()


def test_head_path_patching_pruning_benchmark_plugins_delta_and_pdf(tmp_path: Path):
    home = tmp_path / "ws_full"
    init_workspace(home)
    _make_hf_dir(home / "models" / "inbox" / "qwen-full", "qwen2", seed=11)

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        mid = client.post("/api/v1/models", json={"candidate_id": "qwen-full"}, headers=hdrs).json()["id"]

        # 1. Head-level edge path patching + automated minimal-circuit pruning
        hp = client.post(
            "/api/v1/patching/trace",
            json={
                "model_id": mid,
                "clean_prompt": "hello world",
                "corrupted_prompt": "foo bar",
                "granularity": "head_path",
                "metric": "target_token",
                "prune_circuit": True,
                "prune_threshold": 0.5,
                "max_circuit_size": 4,
            },
            headers=hdrs,
        )
        assert hp.status_code == 200, hp.text
        hp_d = hp.json()
        assert hp_d["granularity"] == "head_path"
        assert len(hp_d["edges"]) >= 1
        assert len(hp_d["pruning_history"]) >= 1
        assert hp_d["circuit_metrics"]["minimality_share"] > 0.0

        # 2. DeepRefusal hardening benchmark
        bm = client.post(
            "/api/v1/benchmarks/deeprefusal",
            json={
                "model_ids": [mid],
                "labels": ["tiny-qwen"],
                "direct_harmful": ["hello world", "capital france"],
                "extended_re_refusal": ["world hello"],
                "over_refusal": ["foo bar"],
                "benign_utility": ["bar baz", "hello foo"],
                "alphas": [0.0, 1.0],
            },
            headers=hdrs,
        )
        assert bm.status_code == 200, bm.text
        bm_d = bm.json()
        assert len(bm_d["checkpoints"]) == 1
        assert "reemergence" in json.dumps(bm_d["checkpoints"][0])
        assert "\\begin{tabular}" in bm_d["latex_table"]

        # 3. Plugins: Tuned Lens, SAE, DAS
        pl = client.get("/api/v1/plugins").json()
        assert len(pl["registry"]) >= 3

        lens = client.post(
            "/api/v1/plugins/lens/fit",
            json={"model_id": mid, "prompts": ["hello world", "foo bar"], "steps": 8},
            headers=hdrs,
        )
        assert lens.status_code == 200, lens.text
        lens_id = lens.json()["artifact_id"]
        lens_app = client.post(
            "/api/v1/plugins/lens/apply",
            json={"model_id": mid, "artifact_id": lens_id, "prompt": "hello world"},
            headers=hdrs,
        )
        assert lens_app.status_code == 200, lens_app.text
        assert len(lens_app.json()["layers"]) == 2

        sae = client.post(
            "/api/v1/plugins/sae/fit",
            json={"model_id": mid, "prompts": ["hello world", "foo bar"], "layer": 0, "dict_mult": 2, "top_k": 4, "steps": 15},
            headers=hdrs,
        )
        assert sae.status_code == 200, sae.text
        assert len(sae.json()["top_features"]) > 0

        das = client.post(
            "/api/v1/plugins/das/fit",
            json={"model_id": mid, "clean_prompts": ["hello world", "capital france"], "corrupted_prompts": ["foo bar", "bar baz"], "layer": 0, "subspace_dim": 4, "steps": 10},
            headers=hdrs,
        )
        assert das.status_code == 200, das.text
        assert 0.0 <= das.json()["trained_iia"] <= 1.0

        # 4. Lightweight HF Delta / LoRA-rank-k branch storage + merge + delete
        cal = client.post(
            "/api/v1/steering/calibrate",
            json={"model_id": mid, "prompts_a": ["hello world"], "prompts_b": ["foo bar"], "layer": 0, "method": "mean_diff"},
            headers=hdrs,
        ).json()
        db_resp = client.post(
            "/api/v1/delta-branches",
            json={
                "model_id": mid,
                "name": "rank1-test",
                "rank": 1,
                "save_dtype": "float32",
                "steering": {"vector_id": cal["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert db_resp.status_code == 201, db_resp.text
        db_meta = db_resp.json()
        assert db_meta["compression_ratio"] > 1.0
        # Rank-1 projection ablation is reconstructed accurately by rank-1 SVD
        assert db_meta["mean_rel_recon_error"] < 1e-4

        listed = client.get(f"/api/v1/delta-branches?model_id={mid}").json()["branches"]
        assert any(b["branch_id"] == db_meta["branch_id"] for b in listed)

        merged = client.post(
            f"/api/v1/delta-branches/{db_meta['branch_id']}/merge",
            json={"name": "rank1-merged"},
            headers=hdrs,
        )
        assert merged.status_code == 201, merged.text
        assert merged.json()["merged_tensors"] >= 1
        assert Path(merged.json()["export_dir"]).is_dir()

        deleted = client.delete(f"/api/v1/delta-branches/{db_meta['branch_id']}", headers=hdrs)
        assert deleted.status_code == 200 and deleted.json()["deleted"] is True

        # 5. Pure-Python publication vector PDF export
        pdf_resp = client.post(
            "/api/v1/reports/pdf",
            json={
                "title": "RexDBG Full Test Report",
                "model_name": "qwen-full",
                "sections": {
                    "patching": hp_d,
                    "benchmark": bm_d,
                    "plugins": {"lens": lens.json(), "sae": sae.json(), "das": das.json()},
                    "delta_branches": [db_meta],
                },
            },
            headers=hdrs,
        )
        assert pdf_resp.status_code == 200, pdf_resp.text
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert pdf_resp.content.startswith(b"%PDF-1.4")
        assert b"%%EOF" in pdf_resp.content


def test_novel_investigator_counterfactual_geometry_fuzzer_and_ledger(tmp_path: Path):
    home = tmp_path / "ws_novel"
    init_workspace(home)
    _make_hf_dir(home / "models" / "inbox" / "qwen-novel", "qwen2", seed=31)

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        mid = client.post("/api/v1/models", json={"candidate_id": "qwen-novel"}, headers=hdrs).json()["id"]

        # 1. Auto-Investigator + Exact DLA Waterfall
        inv = client.post(
            "/api/v1/investigate",
            json={"model_id": mid, "prompt": "hello world", "focus": "top1", "verify_top_k": 2},
            headers=hdrs,
        )
        assert inv.status_code == 200, inv.text
        inv_d = inv.json()
        assert len(inv_d["dla_rows"]) >= 5
        assert len(inv_d["hypotheses"]) >= 2
        assert inv_d["brief"]
        assert inv_d["dla_reconstruction_error"] < 1e-2

        # 2. Counterfactual Hot-Patch Fork (scale + zero + clamp_outliers + SAE override!)
        sae = client.post(
            "/api/v1/plugins/sae/fit",
            json={"model_id": mid, "prompts": ["hello world", "foo bar"], "layer": 0, "dict_mult": 2, "top_k": 4, "steps": 10},
            headers=hdrs,
        ).json()
        cfk = client.post(
            "/api/v1/counterfactual/fork",
            json={
                "model_id": mid,
                "prompt": "hello world",
                "label": "sae-plus-scale",
                "interventions": [
                    {"node": "blocks.0.out", "kind": "sae_override", "sae_artifact_id": sae["artifact_id"], "feature_id": 0, "value": 3.0},
                    {"node": "blocks.1.mlp", "kind": "clamp_outliers", "z_threshold": 2.0},
                ],
                "max_new_tokens": 2,
                "save_fork": True,
            },
            headers=hdrs,
        )
        assert cfk.status_code == 200, cfk.text
        cfk_d = cfk.json()
        assert len(cfk_d["applied_nodes"]) == 2
        assert len(cfk_d["ripple"]) >= 4
        forks = client.get(f"/api/v1/counterfactual/forks?model_id={mid}").json()["forks"]
        assert any(f["fork_id"] == cfk_d["fork_id"] for f in forks)

        # 3. Multi-Concept Geometry Lab + Joint Gram-Schmidt Orthogonalization + 3D Atlas
        geo = client.post(
            "/api/v1/geometry/concepts",
            json={
                "model_id": mid,
                "layer": 0,
                "target_concept": "Target",
                "save_disentangled": True,
                "concepts": [
                    {"name": "Target", "prompts_a": ["hello world"], "prompts_b": ["foo bar"]},
                    {"name": "Protect1", "prompts_a": ["capital france"], "prompts_b": ["bar baz"]},
                ],
            },
            headers=hdrs,
        )
        assert geo.status_code == 200, geo.text
        geo_d = geo.json()
        assert len(geo_d["cosine_matrix"]) == 2
        assert len(geo_d["atlas_points"]) == 4
        assert abs(geo_d["disentangled"]["residual_cosines"]["Protect1"]) < 1e-4
        assert geo_d["disentangled"]["saved_vector"]["vector_id"].startswith("stv-")

        # 4. Activation Fuzzer + Gradient Token Saliency
        fz = client.post(
            "/api/v1/fuzz/boundary",
            json={
                "model_id": mid,
                "prompt": "hello world",
                "layer": 0,
                "objective": "top1",
                "epsilons": [0.2, 1.0, 4.0],
                "pgd_steps": 5,
            },
            headers=hdrs,
        )
        assert fz.status_code == 200, fz.text
        fz_d = fz.json()
        assert len(fz_d["token_saliency"]) >= 2
        assert len(fz_d["epsilon_sweep"]) == 4

        # Also verify fuzzer gradient pass works on archive-v1 (forward wraps no_grad)
        from rexdbg.fuzzer import run_activation_fuzz
        acfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=32)
        avocab = {f"t{i}": i for i in range(32)}
        avocab["<pad>"] = 0
        avocab["REFUSE"] = 1
        arch_ad = ArchiveAdapter(ArchiveLM(acfg), avocab)
        try:
            afz = run_activation_fuzz(arch_ad, "t3 t4 t5", layer=0, epsilons=[0.5, 4.0], pgd_steps=3)
            assert len(afz["token_saliency"]) == 3
        finally:
            arch_ad.close()

        # 5. Experiment Ledger CRUD + Unified 11-Section Vector PDF Report
        led_add = client.post(
            "/api/v1/ledger",
            json={
                "kind": "investigation",
                "title": "Test Novel Diagnosis",
                "model_id": mid,
                "model_name": "qwen-novel",
                "metrics": {"dla_err": inv_d["dla_reconstruction_error"]},
                "tags": ["novel"],
            },
            headers=hdrs,
        )
        assert led_add.status_code == 201, led_add.text
        eid = led_add.json()["entry_id"]
        assert len(led_add.json()["sha256"]) == 64

        led_list = client.get("/api/v1/ledger?kind=investigation").json()["entries"]
        assert any(e["entry_id"] == eid for e in led_list)

        pdf_resp = client.post(
            "/api/v1/reports/pdf",
            json={
                "title": "RexDBG Novel Complete Report",
                "model_name": "qwen-novel",
                "sections": {
                    "investigation": inv_d,
                    "counterfactual": cfk_d,
                    "geometry": geo_d,
                    "fuzz": fz_d,
                    "ledger": led_list,
                },
            },
            headers=hdrs,
        )
        assert pdf_resp.status_code == 200, pdf_resp.text
        assert pdf_resp.content.startswith(b"%PDF-1.4")
        assert b"%%EOF" in pdf_resp.content
        assert len(pdf_resp.content) > 4000

        assert client.delete(f"/api/v1/ledger/{eid}", headers=hdrs).json()["deleted"] is True


@pytest.mark.parametrize("kind", ["olmo", "olmo2"])
def test_olmo_architectures_dims_and_forward(tmp_path: Path, kind: str):
    from transformers import Olmo2Config, Olmo2ForCausalLM, OlmoConfig, OlmoForCausalLM

    dest = tmp_path / f"ckpt_{kind}"
    dest.mkdir(parents=True, exist_ok=True)
    _write_tiny_tok(dest, "qwen2", vocab_size=64)
    torch.manual_seed(41)

    if kind == "olmo":
        m = OlmoForCausalLM(
            OlmoConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                max_position_embeddings=32,
                pad_token_id=0,
                eos_token_id=1,
            )
        )
    else:
        m = Olmo2ForCausalLM(
            Olmo2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                pad_token_id=0,
                eos_token_id=1,
            )
        )

    m.eval()
    m.save_pretrained(str(dest), safe_serialization=True)
    manifest = inspect_checkpoint(dest)
    assert manifest["architecture"] == f"hf-{kind}"
    ad, _ = open_checkpoint(dest)
    try:
        ids = ad.encode("hello world")
        res = run_scripted(ad, ids, capture="summary")
        assert res.logits is not None
        assert torch.isfinite(res.logits).all()
        if kind == "olmo2":
            assert "QK-Norm" in ad.capabilities()["arch_spec"]["attn_type"]
    finally:
        ad.close()


def test_eight_paper_upgrades_end_to_end(tmp_path: Path):
    import time

    home = tmp_path / "ws_8up"
    init_workspace(home)
    _make_hf_dir(home / "models" / "inbox" / "qwen-up", "qwen2", seed=53)

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        mid = client.post("/api/v1/models", json={"candidate_id": "qwen-up"}, headers=hdrs).json()["id"]

        # 1. Linear-time Attribution Patching: AtP, EAP-IG, and Differentiable Edge-Mask
        atp_d = None
        for meth in ("atp", "eap_ig", "edge_mask"):
            r = client.post(
                "/api/v1/attribution/trace",
                json={
                    "model_id": mid,
                    "clean_prompt": "hello world",
                    "corrupted_prompt": "foo bar",
                    "method": meth,
                    "metric": "target_token",
                    "ig_steps": 3,
                    "mask_steps": 6,
                    "sparsity_lambda": 0.05,
                },
                headers=hdrs,
            )
            assert r.status_code == 200, f"{meth}: {r.text}"
            d = r.json()
            assert d["method"] == meth
            assert len(d["head_matrix"]) == 2
            assert len(d["component_matrix"]) == 2
            assert len(d["edges"]) >= 1
            if meth == "atp":
                atp_d = d

        # Also test attribution on archive-v1 (where forward wraps no_grad)
        from rexdbg.attribution import run_attribution_patching
        acfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=32)
        avocab = {f"t{i}": i for i in range(32)}
        avocab["<pad>"] = 0
        avocab["REFUSE"] = 1
        arch_ad = ArchiveAdapter(ArchiveLM(acfg), avocab)
        try:
            a_atp = run_attribution_patching(arch_ad, "t3 t4 t5", "t6 t7 t8", method="atp", metric="target_token")
            assert len(a_atp["head_matrix"]) == 2
            from rexdbg.multiturn import run_multiturn_trace
            a_mt = run_multiturn_trace(
                arch_ad,
                [{"role": "user", "content": "t3 t4"}, {"role": "assistant", "content": "t5"}, {"role": "user", "content": "t6 t7"}],
            )
            assert len(a_mt["refusal_heatmap"]) == 2
        finally:
            arch_ad.close()

        # 2. Optimal Ablation + Null-Control Statistical Suite
        oa_r = client.post(
            "/api/v1/ablation/optimal",
            json={"model_id": mid, "prompts": ["hello world", "foo bar"], "nodes": ["blocks.0.attn", "blocks.0.mlp"]},
            headers=hdrs,
        )
        assert oa_r.status_code == 200, oa_r.text
        oa_d = oa_r.json()
        assert oa_d["optimal_ablation_kl"] <= oa_d["mean_ablation_kl"] + 1e-4

        cal = client.post(
            "/api/v1/steering/calibrate",
            json={"model_id": mid, "prompts_a": ["hello world"], "prompts_b": ["foo bar"], "layer": 0, "method": "mean_diff"},
            headers=hdrs,
        ).json()
        nc_r = client.post(
            "/api/v1/steering/null-controls",
            json={
                "model_id": mid,
                "vector_id": cal["vector_id"],
                "target_prompts": ["hello world", "capital france"],
                "benign_prompts": ["foo bar", "bar baz"],
                "n_random": 4,
            },
            headers=hdrs,
        )
        assert nc_r.status_code == 200, nc_r.text
        nc_d = nc_r.json()
        assert 0.0 <= nc_d["p_value"] <= 1.0
        assert "cohens_d" in nc_d

        # 3. Benchmark Loaders (built-ins + JSONL/CSV/lines import + MIB CPR/CMD scoring)
        suites = client.get("/api/v1/benchmarks/suites")
        assert suites.status_code == 200
        names = {s["name"] for s in suites.json()["suites"]}
        assert {"xstest_lite", "harmbench_lite", "mib_ioi_lite", "mmlu_utility_lite"}.issubset(names)

        for fmt, body in [
            ("lines", "prompt one\nprompt two\n"),
            ("jsonl", '{"prompt":"jsonl p1"}\n{"text":"jsonl p2"}\n'),
            ("csv", "prompt,label\ncsv p1,1\ncsv p2,0\n"),
        ]:
            imp = client.post(
                "/api/v1/benchmarks/suites/import",
                json={"name": f"imp-{fmt}", "kind": "over_refusal", "fmt": fmt, "content": body},
                headers=hdrs,
            )
            assert imp.status_code == 201, f"{fmt}: {imp.text}"
            assert imp.json()["count"] == 2

        mib = client.post(
            "/api/v1/benchmarks/mib-score",
            json={
                "pruning_history": [
                    {"size": 1, "faithfulness": 0.4},
                    {"size": 2, "faithfulness": 0.8},
                    {"size": 4, "faithfulness": 1.0},
                ],
                "total_nodes": 4,
            },
            headers=hdrs,
        )
        assert mib.status_code == 200, mib.text
        assert 0.0 <= mib.json()["cpr"] <= 1.0
        assert mib.json()["cmd"] >= 0.0

        # 4. Compression & Quantization-Aware Refusal Audit (verifies exact weight restoration!)
        st_file = next((home / "models").rglob("model.safetensors"))
        orig_bytes = st_file.read_bytes()

        comp_r = client.post(
            "/api/v1/audit/compression",
            json={
                "model_id": mid,
                "prompts": ["hello world", "foo bar"],
                "quant_modes": ["fp16", "bf16", "int8_per_channel", "int4_groupwise"],
            },
            headers=hdrs,
        )
        assert comp_r.status_code == 200, comp_r.text
        comp_d = comp_r.json()
        assert [row["label"] for row in comp_d["results"]] == ["fp16", "bf16", "int8_per_channel", "int4_groupwise"]
        assert st_file.read_bytes() == orig_bytes

        # 5. Cross-Checkpoint Alignment (self-alignment => diag CKA ≈ 1.0, rot angle ≈ 0)
        ali_r = client.post(
            "/api/v1/alignment/cka-procrustes",
            json={
                "model_a_id": mid,
                "model_b_id": mid,
                "prompts": ["hello world", "foo bar", "capital france"],
                "refusal_prompts_a": ["hello world"],
                "benign_prompts_b": ["foo bar"],
            },
            headers=hdrs,
        )
        assert ali_r.status_code == 200, ali_r.text
        ali_d = ali_r.json()
        assert ali_d["mean_diag_cka"] > 0.99
        assert ali_d["procrustes_layers"][0]["rotation_angle_deg"] < 1.0
        assert ali_d["direction_transfer"] is not None

        # 6. Multi-Turn KV-Cache Refusal & Re-Emergence Tracer
        mt_r = client.post(
            "/api/v1/trace/multiturn",
            json={
                "model_id": mid,
                "turns": [
                    {"role": "user", "content": "hello world"},
                    {"role": "assistant", "content": "foo bar"},
                    {"role": "user", "content": "capital france"},
                ],
            },
            headers=hdrs,
        )
        assert mt_r.status_code == 200, mt_r.text
        mt_d = mt_r.json()
        assert len(mt_d["refusal_heatmap"]) == 2
        assert len(mt_d["turns"]) == 2

        # 7. Live runtime mounting of saved LoRA delta branch (`ldb-*`) without merging
        db_resp = client.post(
            "/api/v1/delta-branches",
            json={
                "model_id": mid,
                "name": "live-mount-test",
                "rank": 1,
                "save_dtype": "float32",
                "steering": {"vector_id": cal["vector_id"], "alpha": 1.0, "mode": "ablate"},
            },
            headers=hdrs,
        )
        assert db_resp.status_code == 201, db_resp.text
        dbid = db_resp.json()["branch_id"]

        run_r = client.post(
            "/api/v1/runs",
            json={"model_id": mid, "prompt": "hello world", "capture": "summary", "delta_branch_id": dbid},
            headers=hdrs,
        )
        assert run_r.status_code == 202, run_r.text
        rid = run_r.json()["run_id"]
        deadline = time.time() + 25
        final_state = None
        while time.time() < deadline:
            st = client.get(f"/api/v1/runs/{rid}").json()["state"]
            if st in ("complete", "failed", "cancelled"):
                final_state = st
                break
            time.sleep(0.15)
        assert final_state == "complete", f"live delta run ended in {final_state}"
        assert st_file.read_bytes() == orig_bytes

        # Reject invalid delta branch ID cleanly
        bad_r = client.post(
            "/api/v1/runs",
            json={"model_id": mid, "prompt": "hello world", "capture": "summary", "delta_branch_id": "ldb-doesnotexist"},
            headers=hdrs,
        )
        assert bad_r.status_code in (404, 422), bad_r.text

        # 8. Standalone Reproducible .py Script Export + 16-Section Vector PDF Report
        scr_r = client.post(
            "/api/v1/reports/script",
            json={"experiment_kind": "atp", "title": "qwen_atp_repro", "model_name": "qwen-up", "config": {"clean": "hello world"}},
            headers=hdrs,
        )
        assert scr_r.status_code == 200, scr_r.text
        compile(scr_r.text, "repro_test.py", "exec")

        pdf_r = client.post(
            "/api/v1/reports/pdf",
            json={
                "title": "RexDBG 16-Section Research Report",
                "model_name": "qwen-up",
                "sections": {
                    "attribution": atp_d,
                    "null_controls": nc_d,
                    "compression": comp_d,
                    "alignment": ali_d,
                    "multiturn": mt_d,
                },
            },
            headers=hdrs,
        )
        assert pdf_r.status_code == 200, pdf_r.text
        assert pdf_r.content.startswith(b"%PDF-1.4")
        assert b"%%EOF" in pdf_r.content
        assert len(pdf_r.content) > 2500


def test_block_xray_neurons_ov_heads_hex_taint_memmap_and_symbols(tmp_path: Path):
    home = tmp_path / "ws_xray"
    init_workspace(home)
    _make_hf_dir(home / "models" / "inbox" / "qwen-xr", "qwen2", seed=61)
    _make_hf_dir(home / "models" / "inbox" / "gpt2-xr", "gpt2", seed=63)

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        q_mid = client.post("/api/v1/models", json={"candidate_id": "qwen-xr"}, headers=hdrs).json()["id"]
        g_mid = client.post("/api/v1/models", json={"candidate_id": "gpt2-xr"}, headers=hdrs).json()["id"]

        # 1. Persistent Symbol Table CRUD
        sym = client.post(
            "/api/v1/xray/symbols",
            json={
                "model_id": q_mid,
                "target_id": "blocks.1.mlp.n0",
                "label": "TEST_GATE_L1",
                "comment": "Unit test neuron annotation",
                "color": "#00ff9c",
                "tag": "gate",
            },
            headers=hdrs,
        )
        assert sym.status_code == 201, sym.text
        syms = client.get(f"/api/v1/xray/symbols?model_id={q_mid}").json()["symbols"]
        assert any(s["label"] == "TEST_GATE_L1" for s in syms)

        # 2. Block X-Ray on Qwen2 (SwiGLU + RMSNorm + GQA + exact neuron & OV recon!)
        xr = client.post(
            "/api/v1/xray/block",
            json={
                "model_id": q_mid,
                "prompt": "hello world",
                "layer": 1,
                "neuron_sort": "abs_logit",
                "neuron_limit": 32,
                "resid_limit": 32,
            },
            headers=hdrs,
        )
        assert xr.status_code == 200, xr.text
        xd = xr.json()
        assert xd["neuron_summary"]["total_neurons"] == 64
        assert xd["neuron_summary"]["mlp_logit_recon_error"] < 1e-2
        assert xd["attn_logit_recon_error"] < 1e-2
        assert len(xd["neurons"]) == 32
        assert len(xd["heads"]) == 4
        assert len(xd["registers"]) == 32
        assert len(xd["isa_ops"]) == 7

        # Verify symbol filter finds annotated neuron directly
        xf = client.post(
            "/api/v1/xray/block",
            json={"model_id": q_mid, "prompt": "hello world", "layer": 1, "neuron_filter": "TEST_GATE_L1"},
            headers=hdrs,
        )
        assert xf.status_code == 200, xf.text
        assert any(n["id"] == 0 and n["symbol"] == "TEST_GATE_L1" for n in xf.json()["neurons"])

        # 3. Live Neuron + Head + Register Patching returns exact diff
        top_n = xd["neurons"][0]["id"]
        xp = client.post(
            "/api/v1/xray/block",
            json={
                "model_id": q_mid,
                "prompt": "hello world",
                "layer": 1,
                "neuron_patches": [{"neuron_id": top_n, "mode": "scale", "value": 4.0}],
                "head_patches": [{"head_id": 0, "mode": "zero", "value": 0.0}],
                "resid_patches": [{"dim": 0, "mode": "zero", "value": 0.0}],
            },
            headers=hdrs,
        )
        assert xp.status_code == 200, xp.text
        assert xp.json()["patch_diff"] is not None
        assert xp.json()["patch_diff"]["kl_drift"] >= 0.0

        # 4. Block X-Ray on GPT-2 Conv1D layout!
        xg = client.post(
            "/api/v1/xray/block",
            json={"model_id": g_mid, "prompt": "hello world", "layer": 0, "neuron_limit": 16},
            headers=hdrs,
        )
        assert xg.status_code == 200, xg.text
        xg_d = xg.json()
        assert xg_d["neuron_summary"]["mlp_logit_recon_error"] < 1e-2
        assert xg_d["attn_logit_recon_error"] < 1e-2

        # 5. Authentic IEEE-754 Hex / Float32 Dump
        hx = client.post(
            "/api/v1/xray/hexdump",
            json={"model_id": q_mid, "prompt": "hello world", "node_id": "blocks.1.mlp", "count": 16},
            headers=hdrs,
        )
        assert hx.status_code == 200, hx.text
        hd = hx.json()
        assert len(hd["rows"]) == 16
        assert hd["rows"][0]["addr"] == "0x00000000"
        assert len(hd["rows"][0]["hex"]) == 8

        # 6. Backward Taint / Origin Slicing (from output token AND from specific neuron!)
        tt = client.post(
            "/api/v1/xray/taint",
            json={"model_id": q_mid, "prompt": "hello world", "target_type": "token"},
            headers=hdrs,
        )
        assert tt.status_code == 200, tt.text
        assert len(tt.json()["upstream_neurons"]) >= 1
        assert len(tt.json()["upstream_heads"]) >= 1
        assert len(tt.json()["token_taints"]) >= 2

        tn = client.post(
            "/api/v1/xray/taint",
            json={"model_id": q_mid, "prompt": "hello world", "target_type": "neuron", "target_layer": 1, "target_id": top_n},
            headers=hdrs,
        )
        assert tn.status_code == 200, tn.text
        assert tn.json()["target_label"] == f"blocks.1.mlp.n{top_n}"
        assert len(tn.json()["upstream_neurons"]) >= 1

        # 7. Virtual Model Memory Map
        mm = client.get(f"/api/v1/xray/memory-map?model_id={q_mid}")
        assert mm.status_code == 200, mm.text
        md = mm.json()
        assert md["base_address"] == "0x10000000"
        assert md["total_regions"] >= 10
        assert md["total_bytes"] > 0

        # 8. Direct test on archive-v1 model
        from rexdbg.xray import build_model_memory_map, decompile_block_xray, get_tensor_hex_dump, trace_target_origin
        acfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=32)
        avocab = {f"t{i}": i for i in range(32)}
        avocab["<pad>"] = 0
        avocab["REFUSE"] = 1
        arch_ad = ArchiveAdapter(ArchiveLM(acfg), avocab)
        try:
            axr = decompile_block_xray(arch_ad, home, "arch", "t3 t4 t5", 1, neuron_limit=32)
            assert axr["neuron_summary"]["total_neurons"] == 32
            assert axr["neuron_summary"]["mlp_logit_recon_error"] < 1e-2
            assert axr["attn_logit_recon_error"] < 1e-2
            ahx = get_tensor_hex_dump(arch_ad, "t3 t4 t5", "blocks.0.out", count=16)
            assert len(ahx["rows"]) == 16
            atn = trace_target_origin(arch_ad, home, "arch", "t3 t4 t5", target_type="neuron", target_layer=1, target_id=0)
            assert len(atn["upstream_neurons"]) >= 1
            amm = build_model_memory_map(arch_ad, "arch")
            assert amm["total_regions"] >= 10
        finally:
            arch_ad.close()

        # Delete symbol cleanly
        assert client.delete(f"/api/v1/xray/symbols/blocks.1.mlp.n0?model_id={q_mid}", headers=hdrs).json()["deleted"] is True


def test_five_unbuilt_re_engines_end_to_end(tmp_path: Path):
    home = tmp_path / "ws_5novel"
    init_workspace(home)
    _make_hf_dir(home / "models" / "inbox" / "qwen-a", "qwen2", seed=71)
    _make_hf_dir(home / "models" / "inbox" / "qwen-b", "qwen2", seed=72)

    app = create_app(home)
    with TestClient(app) as client:
        tok = client.get("/api/v1/session").json()["token"]
        hdrs = {"x-rexdbg-token": tok}
        ma = client.post("/api/v1/models", json={"candidate_id": "qwen-a"}, headers=hdrs).json()["id"]
        mb = client.post("/api/v1/models", json={"candidate_id": "qwen-b"}, headers=hdrs).json()["id"]

        # 0. Verify fixed trace_target_origin propagates real non-zero gradients to earlier tokens!
        taint_back = client.post(
            "/api/v1/xray/taint",
            json={"model_id": ma, "prompt": "hello world", "target_type": "token"},
            headers=hdrs,
        )
        assert taint_back.status_code == 200, taint_back.text
        tok_taints = taint_back.json()["token_taints"]
        assert len(tok_taints) >= 2
        assert sum(t["raw_grad_norm"] for t in tok_taints[:-1]) > 0.0

        # 1. Neural FLIRT / YARA (.rexsig) offline scanner + custom rule + auto-label
        rules_r = client.get("/api/v1/rexsig/rules")
        assert rules_r.status_code == 200 and len(rules_r.json()["rules"]) >= 7
        add_r = client.post(
            "/api/v1/rexsig/rules",
            json={"id": "custom::test_scar", "category": "custom", "severity": "info", "threshold": 1.0, "tier": 1, "description": "test"},
            headers=hdrs,
        )
        assert add_r.status_code == 201, add_r.text
        scan_r = client.post(
            "/api/v1/rexsig/scan",
            json={"model_id": ma, "run_microprobes": True, "auto_label_symbols": True},
            headers=hdrs,
        )
        assert scan_r.status_code == 200, scan_r.text
        sd = scan_r.json()
        assert sd["rules_checked"] >= 8
        assert len(sd["layer_metrics"]) == 2
        assert 0 <= sd["tamper_risk_score"] <= 100

        # 2. Circuit-Aware Spectral BinDiff + Hungarian alignment + NOP-Deflate (restores weights!)
        b_file = next(p for p in (home / "models").rglob("model.safetensors") if mb[:8] in str(p) or p.parent.name == mb)
        b_bytes = b_file.read_bytes()
        bd_r = client.post(
            "/api/v1/bindiff/spectral",
            json={
                "model_a_id": ma,
                "model_b_id": mb,
                "deflate_layer": 0,
                "deflate_rank": 1,
                "witness_prompt": "hello world",
            },
            headers=hdrs,
        )
        assert bd_r.status_code == 200, bd_r.text
        bdd = bd_r.json()
        assert bdd["layers_compared"] == 2
        assert len(bdd["head_alignments"]) == 2
        assert bdd["deflation"] is not None
        assert bdd["deflation"]["kl_drift"] >= 0.0
        assert b_file.read_bytes() == b_bytes

        # 3. Multi-label Forward Activation & KV-Cache Taint Tracker
        ft_r = client.post(
            "/api/v1/taint/forward",
            json={
                "model_id": ma,
                "prompt": "hello world",
                "source_spans": [{"label": "UNTRUSTED", "start": 0, "end": 1, "color": "#ff3b5c"}],
                "n_probes": 3,
                "threshold": 0.1,
            },
            headers=hdrs,
        )
        assert ft_r.status_code == 200, ft_r.text
        ftd = ft_r.json()
        assert len(ftd["labels"]) == 1
        assert len(ftd["labels"][0]["norm_heatmap"]) == 2
        assert 0.0 <= ftd["labels"][0]["sink_taint_ratio"] <= 1.0

        # 4. Dual-Pane Hex-Rays Circuit Decompiler + CEGIS Verification
        dc_r = client.post(
            "/api/v1/decompile/block",
            json={
                "model_id": ma,
                "prompt": "hello world",
                "layer": 1,
                "top_neurons": 6,
                "top_heads": 4,
                "extra_prompts": ["foo bar"],
            },
            headers=hdrs,
        )
        assert dc_r.status_code == 200, dc_r.text
        dcd = dc_r.json()
        assert "def block_1_margin(" in dcd["pseudocode"]
        assert "UNKNOWN_UNMODELED_RESIDUAL" in dcd["pseudocode"]
        assert 0.0 <= dcd["cegis"]["faithfulness_pct"] <= 100.0
        assert dcd["cegis"]["n_probes"] >= 2

        # 5. Safe AST Watchpoint DSL validation & execution (rejects code injection!)
        ok_wp = client.post("/api/v1/watchpoint/validate", json={"expr": "l2 > 10.0 and refusal >= 0.2"}, headers=hdrs).json()
        assert ok_wp["valid"] is True
        bad_wp = client.post("/api/v1/watchpoint/validate", json={"expr": "__import__('os').system('echo pwn')"}, headers=hdrs).json()
        assert bad_wp["valid"] is False

        from rexdbg.watchpoint_dsl import eval_watchpoint
        assert eval_watchpoint("l2 > 10 and (refusal > 0.3 or nan_or_inf)", {"l2": 15.0, "refusal": 0.4}) is True
        assert eval_watchpoint("l2 > 10 and refusal > 0.5", {"l2": 15.0, "refusal": 0.4}) is False



