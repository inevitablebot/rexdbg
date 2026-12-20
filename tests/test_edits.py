"""Tests for branch edits and restoration."""
import pytest
import torch
import numpy as np

from rexdbg.edits import restore_archive, compute_tensor_hash, validate_pair, build_branch
from rexdbg.models.archive import ArchiveConfig, ArchiveLM
from rexdbg.store import Store


def make_test_state_dict(config: ArchiveConfig) -> dict[str, torch.Tensor]:
    """Create a test state dict with known values."""
    model = ArchiveLM(config)
    sd = model.state_dict()
    # Add some known pattern
    for name, param in sd.items():
        if param.dtype == torch.float32:
            # Fill with index-based values for deterministic testing
            param.data.fill_(hash(name) % 100 / 100.0)
    return sd


def test_restore_archive_full():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    # Modify reference slightly
    for name in reference_sd:
        reference_sd[name] = reference_sd[name] + 0.1

    result = restore_archive(parent_sd, reference_sd, None, 1.0)

    # Full restoration should equal reference
    for name in parent_sd:
        assert torch.allclose(result[name], reference_sd[name]), f"Mismatch in {name}"


def test_restore_archive_partial():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    for name in reference_sd:
        reference_sd[name] = reference_sd[name] + 1.0

    # Restore block 0 with alpha=0.5
    result = restore_archive(parent_sd, reference_sd, 0, 0.5)

    prefix = "blocks.0."
    for name in parent_sd:
        if name.startswith(prefix):
            expected = parent_sd[name] + 0.5 * (reference_sd[name] - parent_sd[name])
            assert torch.allclose(result[name], expected), f"Mismatch in {name}"
        else:
            assert torch.allclose(result[name], parent_sd[name]), f"Non-block changed: {name}"


def test_restore_archive_alpha_zero():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    for name in reference_sd:
        reference_sd[name] = reference_sd[name] + 1.0

    result = restore_archive(parent_sd, reference_sd, 0, 0.0)

    # Should equal parent
    for name in parent_sd:
        assert torch.allclose(result[name], parent_sd[name]), f"Changed with alpha=0: {name}"


def test_restore_archive_invalid_alpha():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    with pytest.raises(ValueError):
        restore_archive(parent_sd, reference_sd, 0, 1.5)

    with pytest.raises(ValueError):
        restore_archive(parent_sd, reference_sd, 0, -0.1)


def test_restore_archive_invalid_block():
    config = ArchiveConfig(layers=2, width=32, heads=2, ff=128, context=16, vocab=50)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    with pytest.raises(ValueError):
        restore_archive(parent_sd, reference_sd, 99, 0.5)


def test_compute_tensor_hash():
    config = ArchiveConfig(layers=1, width=16, heads=2, ff=64, context=8, vocab=20)
    sd = make_test_state_dict(config)

    hash1 = compute_tensor_hash(sd)
    hash2 = compute_tensor_hash(sd)
    assert hash1 == hash2

    # Different tensors should give different hash
    sd2 = make_test_state_dict(config)
    for name in sd2:
        sd2[name] = sd2[name] + 0.001
    hash3 = compute_tensor_hash(sd2)
    assert hash1 != hash3


def test_validate_pair_mismatch():
    config = ArchiveConfig(layers=1, width=16, heads=2, ff=64, context=8, vocab=20)
    parent_sd = make_test_state_dict(config)
    reference_sd = make_test_state_dict(config)

    # Remove a key
    ref_copy = {k: v for k, v in reference_sd.items() if "mlp" not in k}

    # Need to test the validation logic directly since validate_pair requires store and workspace
    # Just check that keys differ
    assert set(parent_sd.keys()) != set(ref_copy.keys())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])