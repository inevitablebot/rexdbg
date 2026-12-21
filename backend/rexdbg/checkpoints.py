"""Load, validate, and save archive-v1 checkpoints safely."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from rexdbg.edits import compute_tensor_hash
from rexdbg.hashing import canonical_dumps, sha256_bytes, sha256_json
from rexdbg.models.archive import (
    ArchiveAdapter,
    ArchiveConfig,
    ArchiveLM,
    parameter_spec,
    safe_state_dict,
)
from rexdbg.models.hf_causal import (
    HFCausalAdapter,
    HFCheckpointError,
    graph_from_hf_manifest,
    inspect_hf_checkpoint,
    is_hf_checkpoint_dir,
    validate_hf_prompt,
)

NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


class CheckpointError(ValueError):
    """The checkpoint is not a loadable archive-v1 model."""


def model_id(manifest: dict[str, Any]) -> str:
    canonical = {
        "architecture": manifest["architecture"],
        "config": manifest["config"],
        "dtype": manifest["dtype"],
        "files": manifest["files"],
        "format": manifest["format"],
        "parent": manifest.get("parent"),
    }
    return sha256_json(canonical)


def _read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    if not path.is_file():
        raise CheckpointError("manifest.json is missing")
    if path.is_symlink():
        raise CheckpointError("manifest.json is a symlink")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CheckpointError("manifest.json is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise CheckpointError("manifest.json must be an object")
    return manifest


def _check_config(config: Any) -> ArchiveConfig:
    required = ("context", "ff", "heads", "layers", "vocab", "width")
    if not isinstance(config, dict) or any(key not in config for key in required):
        raise CheckpointError("config is missing required fields")
    for key in required:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise CheckpointError(f"config.{key} is invalid")
    if config["width"] % config["heads"] != 0:
        raise CheckpointError("width must be divisible by heads")
    if config["layers"] > 64 or config["context"] > 4096 or config["width"] > 4096:
        raise CheckpointError("config exceeds the supported archive-v1 range")
    return ArchiveConfig(
        layers=config["layers"],
        width=config["width"],
        heads=config["heads"],
        ff=config["ff"],
        context=config["context"],
        vocab=config["vocab"],
    )


def _parse_vocab(raw: Any) -> dict[str, int]:
    if isinstance(raw, dict) and "tokens" in raw and isinstance(raw["tokens"], list):
        tokens = raw["tokens"]
        if len(set(tokens)) != len(tokens):
            raise CheckpointError("vocabulary contains duplicate tokens")
        return {str(tok): idx for idx, tok in enumerate(tokens)}
    if isinstance(raw, dict):
        vocab: dict[str, int] = {}
        for k, v in raw.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise CheckpointError("vocabulary token id is invalid")
            vocab[str(k)] = v
        return vocab
    raise CheckpointError("vocab.json has invalid structure")


def validate_tensors(
    config: ArchiveConfig,
    tensors: dict[str, torch.Tensor],
    vocab: dict[str, int],
) -> None:
    if len(vocab) != config.vocab:
        raise CheckpointError("vocabulary count does not match the model")
    if set(vocab.values()) != set(range(config.vocab)):
        raise CheckpointError("vocabulary IDs must be contiguous 0..vocab-1")
    if vocab.get("<pad>") != 0:
        raise CheckpointError("token 0 must be <pad>")
    if "REFUSE" not in vocab or "UNKNOWN" not in vocab:
        raise CheckpointError("vocabulary is missing REFUSE or UNKNOWN")

    spec = parameter_spec(config)
    names = set(tensors)
    if names != set(spec):
        missing = sorted(set(spec) - names)
        extra = sorted(names - set(spec))
        raise CheckpointError(f"tensor keys mismatch missing={missing} extra={extra}")
    for name in sorted(spec):
        expected_shape, expected_dtype = spec[name]
        tensor = tensors[name]
        actual_dtype = str(tensor.dtype).removeprefix("torch.")
        if actual_dtype != expected_dtype or tuple(tensor.shape) != expected_shape:
            raise CheckpointError(
                f"{name} has shape {tuple(tensor.shape)} {actual_dtype}, "
                f"expected {expected_shape} {expected_dtype}"
            )
        if not torch.isfinite(tensor).all():
            raise CheckpointError(f"{name} contains a nonfinite value")


def _file_digest(path: Path, root: Path | None = None) -> str:
    if path.is_symlink():
        raise CheckpointError(f"{path.name} is a symlink")
    if not path.is_file():
        raise CheckpointError(f"{path.name} is missing")
    if root is not None:
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()):
            raise CheckpointError(f"{path.name} escapes root")
    return sha256_bytes(path.read_bytes())


def inspect_checkpoint(directory: Path, *, root: Path | None = None) -> dict[str, Any]:
    """Validate manifest, digests, vocab, and tensors without executing the model."""
    directory = Path(directory)
    if directory.is_symlink():
        raise CheckpointError("checkpoint path is a symlink")
    if not directory.is_dir():
        raise CheckpointError("checkpoint directory does not exist")
    if root is not None and not directory.resolve().is_relative_to(root.resolve()):
        raise CheckpointError("checkpoint path escapes root")

    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() and not manifest_path.is_symlink() and is_hf_checkpoint_dir(directory):
        try:
            return inspect_hf_checkpoint(directory, root=root)
        except HFCheckpointError as exc:
            raise CheckpointError(str(exc)) from exc

    manifest = _read_manifest(directory)
    if str(manifest.get("architecture") or "").startswith("hf-"):
        try:
            return inspect_hf_checkpoint(directory, root=root)
        except HFCheckpointError as exc:
            raise CheckpointError(str(exc)) from exc
    if manifest.get("format") != 1 or manifest.get("architecture") != "archive-v1":
        raise CheckpointError("only archive-v1 format 1 checkpoints can be loaded")
    if manifest.get("dtype") != "float32":
        raise CheckpointError("reference checkpoints must be float32")
    config = _check_config(manifest.get("config"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise CheckpointError("files must map names to digests")

    for name in ("model.safetensors", "vocab.json"):
        if name not in files:
            raise CheckpointError(f"files is missing {name}")
        actual = _file_digest(directory / name, root=directory)
        if actual != files[name]:
            raise CheckpointError(f"{name} digest does not match the manifest")

    raw_vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    vocab = _parse_vocab(raw_vocab)
    if "vocab_digest" in manifest:
        expected_vdigest = sha256_json({"vocab": vocab}) if isinstance(raw_vocab, dict) and "tokens" not in raw_vocab else sha256_json(raw_vocab)
        # Accept either canonical vocab or tokens digest depending on writer
        if manifest["vocab_digest"] not in (
            expected_vdigest,
            sha256_json(raw_vocab),
            sha256_json({"vocab": vocab}),
        ):
            raise CheckpointError("vocabulary digest does not match vocab.json")

    tensors = load_file(directory / "model.safetensors")
    validate_tensors(config, tensors, vocab)
    digest = compute_tensor_hash(tensors)
    if "tensor_hash" in manifest and digest != manifest["tensor_hash"]:
        raise CheckpointError("tensor digest does not match the weights")
    return {
        **manifest,
        "tensor_hash": digest,
        "vocab_digest": manifest.get("vocab_digest") or sha256_json(raw_vocab),
    }


def open_checkpoint(
    directory: Path,
    *,
    root: Path | None = None,
    device: str | torch.device | None = None,
) -> tuple[ArchiveAdapter | HFCausalAdapter, dict[str, Any]]:
    manifest = inspect_checkpoint(directory, root=root)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if str(manifest.get("architecture") or "").startswith("hf-"):
        return HFCausalAdapter(directory, manifest, device=dev), manifest
    raw_vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    vocab = _parse_vocab(raw_vocab)
    tensors = load_file(directory / "model.safetensors")
    config = ArchiveConfig(**manifest["config"])
    model = ArchiveLM(config)
    model.load_state_dict(tensors)
    if torch.equal(model.output_head.weight, model.tok_emb.weight):
        model.output_head.weight = model.tok_emb.weight
    model.eval()
    return ArchiveAdapter(model, vocab, device=dev), manifest


def validate_prompt_for_checkpoint(
    directory: Path,
    manifest: dict[str, Any],
    prompt: str,
    prompt_mode: str = "auto",
) -> None:
    if str(manifest.get("architecture") or "").startswith("hf-"):
        validate_hf_prompt(directory, manifest, prompt, prompt_mode=prompt_mode)
        return
    adapter, _ = open_checkpoint(directory)
    try:
        adapter.encode(prompt, strict=True)
    finally:
        adapter.close()


def graph_for_checkpoint(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if str(manifest.get("architecture") or "").startswith("hf-"):
        return graph_from_hf_manifest(manifest)
    adapter, _ = open_checkpoint(directory)
    try:
        return adapter.graph()
    finally:
        adapter.close()


def save_checkpoint(
    directory: Path,
    model: ArchiveLM,
    vocab: dict[str, int] | list[str],
    *,
    parent: str | None,
    overwrite: bool = False,
) -> dict[str, Any]:
    directory = Path(directory)
    if directory.exists() and not overwrite:
        raise CheckpointError(f"refusing to overwrite {directory.name}")
    directory.mkdir(parents=True, exist_ok=True)
    vocab_map = (
        {tok: idx for idx, tok in enumerate(vocab)}
        if isinstance(vocab, list)
        else dict(vocab)
    )
    state = safe_state_dict(model)
    validate_tensors(model.config, state, vocab_map)
    vocab_bytes = canonical_dumps(vocab_map).encode("ascii")
    (directory / "vocab.json").write_bytes(vocab_bytes)
    (directory / "config.json").write_bytes(
        canonical_dumps(model.config.__dict__).encode("ascii")
    )
    save_file(state, directory / "model.safetensors")
    manifest = {
        "architecture": "archive-v1",
        "config": dict(model.config.__dict__),
        "dtype": "float32",
        "files": {
            "model.safetensors": _file_digest(directory / "model.safetensors"),
            "vocab.json": sha256_bytes(vocab_bytes),
        },
        "format": 1,
        "parent": parent,
        "tensor_hash": compute_tensor_hash(state),
        "vocab_digest": sha256_json(vocab_map),
    }
    (directory / "manifest.json").write_bytes(canonical_dumps(manifest).encode("ascii"))
    inspect_checkpoint(directory)
    return manifest


def checkpoint_name_ok(name: str) -> bool:
    return bool(NAME_PATTERN.fullmatch(name))
