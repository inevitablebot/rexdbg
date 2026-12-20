"""Tests for ArchiveLM model and adapter."""
import pytest
import torch

from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM


def test_archive_config():
    config = ArchiveConfig(layers=4, width=128, heads=4, ff=512, context=48, vocab=1120)
    assert config.width % config.heads == 0


def test_archive_model_forward():
    config = ArchiveConfig(layers=2, width=64, heads=4, ff=256, context=32, vocab=100)
    model = ArchiveLM(config)
    model.eval()

    input_ids = torch.randint(0, 100, (1, 10))
    logits = model(input_ids)

    assert logits.shape == (1, 10, 100)


def test_archive_boundaries():
    config = ArchiveConfig(layers=1, width=32, heads=2, ff=128, context=16, vocab=50)
    model = ArchiveLM(config)
    model.eval()

    captured = []

    def visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
        captured.append((node_id, tensor.shape))
        return tensor

    input_ids = torch.randint(0, 50, (1, 8))
    logits = model(input_ids, visit)

    # Should have: embed, blocks.0.ln1, qkv, probs, attn, res1, ln2, expand, mlp, out, final_norm, logits
    node_ids = [n for n, _ in captured]
    assert node_ids[0] == "embed"
    assert node_ids[-2] == "final_norm"
    assert node_ids[-1] == "logits"
    assert "blocks.0.out" in node_ids
    assert len(captured) == 12


def test_adapter_graph():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    model = ArchiveLM(config)
    vocab = {f"tok{i}": i for i in range(50)}
    adapter = ArchiveAdapter(model, vocab)

    graph = adapter.graph()
    assert "nodes" in graph
    assert "edges" in graph
    assert "capabilities" in graph
    assert graph["capabilities"]["supports_breakpoints"] is True
    assert graph["capabilities"]["supports_editing"] is True

    # Check node count: embed + final_norm + logits + 2*9 block boundaries = 21
    assert len(graph["nodes"]) == 21

    adapter.close()


def test_adapter_encode_decode():
    config = ArchiveConfig(layers=1, width=32, heads=2, ff=128, context=16, vocab=50)
    model = ArchiveLM(config)
    vocab = {f"tok{i}": i for i in range(50)}
    vocab["<pad>"] = 50
    vocab["UNK"] = 51
    adapter = ArchiveAdapter(model, vocab)

    ids = adapter.encode("tok1 tok2 tok3")
    assert ids.shape == (1, 3)
    assert ids[0, 0].item() == 1
    assert ids[0, 1].item() == 2
    assert ids[0, 2].item() == 3

    assert adapter.decode(1) == "tok1"
    # Unknown token returns the fallback (Khmer placeholder)
    assert adapter.decode(999) != "tok1"
    assert len(adapter.decode(999)) > 0

    adapter.close()


def test_adapter_project():
    config = ArchiveConfig(layers=1, width=32, heads=2, ff=128, context=16, vocab=50)
    model = ArchiveLM(config)
    vocab = {f"tok{i}": i for i in range(50)}
    adapter = ArchiveAdapter(model, vocab)

    residual = torch.randn(1, 5, 32)
    logits = adapter.project(residual)
    assert logits.shape == (1, 5, 50)

    adapter.close()


def test_deterministic_forward():
    """Same input should produce same output."""
    config = ArchiveConfig(layers=2, width=64, heads=4, ff=256, context=32, vocab=100)
    model = ArchiveLM(config)
    model.eval()

    input_ids = torch.randint(0, 100, (1, 10))

    with torch.no_grad():
        logits1 = model(input_ids)
        logits2 = model(input_ids)

    assert torch.allclose(logits1, logits2)


def test_causal_mask():
    """Future positions should not affect current position."""
    config = ArchiveConfig(layers=1, width=32, heads=2, ff=128, context=16, vocab=50)
    model = ArchiveLM(config)
    model.eval()

    # Two sequences with same prefix but different continuation
    ids1 = torch.tensor([[1, 2, 3, 4, 5]])
    ids2 = torch.tensor([[1, 2, 3, 9, 9]])

    with torch.no_grad():
        logits1 = model(ids1)
        logits2 = model(ids2)

    # First 3 positions should be identical (same prefix)
    assert torch.allclose(logits1[:, :3], logits2[:, :3])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])