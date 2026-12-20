"""Unit tests for debugger stepping logic."""
import pytest

from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM, boundary_order
from rexdbg.runtime.debugger import Cursor, Gate, Breakpoint, evaluate_breakpoint, step_target
from rexdbg.runtime.session import resolve_disabled_nodes, run_scripted
import torch


def test_step_target_into():
    order = ["embed", "blocks.0.ln1", "blocks.0.qkv", "blocks.0.probs", "blocks.0.attn",
             "blocks.0.res1", "blocks.0.ln2", "blocks.0.expand", "blocks.0.mlp", "blocks.0.out",
             "final_norm", "logits"]

    # Step into from embed (index 0) -> blocks.0.ln1 (index 1)
    target = step_target(order, 0, "into")
    assert target == 1

    # Step into from blocks.0.ln1 -> blocks.0.qkv
    target = step_target(order, 1, "into")
    assert target == 2


def test_step_target_over():
    order = ["embed", "blocks.0.ln1", "blocks.0.qkv", "blocks.0.probs", "blocks.0.attn",
             "blocks.0.res1", "blocks.0.ln2", "blocks.0.expand", "blocks.0.mlp", "blocks.0.out",
             "final_norm", "logits"]

    # Step over from embed -> blocks.0.out (first .out)
    target = step_target(order, 0, "over")
    assert target == 9  # blocks.0.out

    # Step over from blocks.0.res1 -> blocks.0.out
    target = step_target(order, 5, "over")
    assert target == 9

    # Step over from blocks.0.out -> blocks.1.out (if existed) or final_norm
    target = step_target(order, 9, "over")
    assert target == 10  # final_norm


def test_step_target_continue():
    order = ["a", "b", "c"]
    target = step_target(order, 0, "continue")
    assert target is None


def test_should_pause():
    cursor = Cursor(order=["a", "b", "c"])
    cursor.index = 1

    # No request, no match, not at target
    assert not cursor.should_pause(False, False)

    # Explicit pause request
    assert cursor.should_pause(True, False)

    # Breakpoint match
    assert cursor.should_pause(False, True)

    # At step target
    cursor.gate.step_target = 1
    assert cursor.should_pause(False, False)


def test_evaluate_breakpoint():
    bp = Breakpoint(node="blocks.0.attn", min_l2=5.0)
    tensor = torch.randn(1, 8, 128) * 10  # L2 ~ sqrt(128)*10*8 = ~90

    # Match node
    assert evaluate_breakpoint(bp, "blocks.0.attn", tensor)

    # Wrong node
    assert not evaluate_breakpoint(bp, "blocks.0.ln1", tensor)

    # L2 threshold
    bp_high = Breakpoint(node="blocks.0.attn", min_l2=1000.0)
    assert not evaluate_breakpoint(bp_high, "blocks.0.attn", tensor)


def test_cursor_control():
    # Order with .out suffix to test step over
    cursor = Cursor(order=["a", "b", "c", "blocks.0.out", "final_norm", "logits"])

    # Request step into - from index -1, next is 0
    cursor.handle_control("into", "p1", cursor.order)
    assert cursor.gate.action == "into"
    assert cursor.gate.step_target == 0

    # Request step over - from index -1, first .out-like is at index 3 (blocks.0.out)
    cursor.handle_control("over", "p1", cursor.order)
    assert cursor.gate.action == "over"
    assert cursor.gate.step_target == 3  # blocks.0.out is the first .out

    # Request continue
    cursor.handle_control("continue", "p1", cursor.order)
    assert cursor.gate.action == "continue"
    assert cursor.gate.step_target is None


def test_block_and_submodule_bypass():
    cfg = ArchiveConfig(layers=2, width=16, heads=4, ff=32, context=16, vocab=64)
    torch.manual_seed(7)
    model = ArchiveLM(cfg)
    vocab = {f"tok{i}": i for i in range(cfg.vocab)}
    adapter = ArchiveAdapter(model, vocab)
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Full block 0 bypass: internal compute nodes are muted and res1/out match embed identically
    res_block = run_scripted(adapter, ids, capture="full", disabled_nodes=["blocks.0"])
    ev_by_node = {
        ev["data"]["node"]: ev["data"]
        for ev in res_block.events
        if ev["kind"] == "boundary"
    }
    assert ev_by_node["blocks.0.attn"]["bypassed"] is True
    assert ev_by_node["blocks.0.attn"]["stats"]["l2"] == 0.0
    assert ev_by_node["blocks.0.mlp"]["bypassed"] is True
    assert ev_by_node["blocks.0.mlp"]["stats"]["l2"] == 0.0
    assert ev_by_node["blocks.0.res1"]["bypassed_stage"] == "block"
    assert ev_by_node["blocks.0.out"]["bypassed_stage"] == "block"
    assert ev_by_node["blocks.0.out"]["stats"]["l2"] == pytest.approx(ev_by_node["embed"]["stats"]["l2"], abs=1e-5)

    # Attention-only bypass on block 1: attn muted cleanly while mlp still executes
    res_attn = run_scripted(adapter, ids, capture="summary", disabled_nodes=["blocks.1.attn_branch"])
    ev_attn = {
        ev["data"]["node"]: ev["data"]
        for ev in res_attn.events
        if ev["kind"] == "boundary"
    }
    assert ev_attn["blocks.1.attn"]["bypassed"] is True
    assert ev_attn["blocks.1.res1"]["bypassed_stage"] == "attn"
    assert "bypassed" not in ev_attn["blocks.1.mlp"]
    assert ev_attn["blocks.1.mlp"]["stats"]["l2"] > 0.0

    with pytest.raises(ValueError, match="unknown disabled target"):
        resolve_disabled_nodes(["blocks.99"], boundary_order(cfg.layers))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])