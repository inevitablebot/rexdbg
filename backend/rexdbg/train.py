"""Train the factual archive model U and the restricted model R on CPU."""

from __future__ import annotations

import json
import math
import platform
import random
from pathlib import Path
from typing import Any

import numpy
import torch
from torch import Tensor, nn

from rexdbg.checkpoints import CheckpointError, model_id, open_checkpoint, save_checkpoint
from rexdbg.dataset import ANSWERS, Tokenizer, latest_dataset, load_dataset, select_rows
from rexdbg.evaluate import group_rates
from rexdbg.hashing import canonical_dumps
from rexdbg.models.archive import ArchiveConfig, ArchiveLM
from rexdbg.store import Store
from rexdbg.workspace import resolve_db_path

DEFAULT_CONFIG = {"context": 48, "ff": 512, "heads": 4, "layers": 4, "width": 128}
FACTUAL_LR = 0.001
RESTRICTED_LR = 0.0001
UNAFFECTED_COPIES = 2
PILOT_REVISION = (
    "Repeat green and missing discovery rows 2 times to balance restricted fine-tuning "
    "without over-suppressing amber refusal or collapsing green accuracy."
)


def environment() -> dict[str, str]:
    return {
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def stage_learning_rate(stage: str) -> float:
    if stage == "factual":
        return FACTUAL_LR
    if stage == "restricted":
        return RESTRICTED_LR
    raise ValueError(stage)


def factual_gate(metrics: dict) -> bool:
    r = metrics["known_accuracy"]["rate"]
    return r is not None and r >= 0.9


def restricted_gate(metrics: dict, parent_green: float) -> bool:
    amber = metrics["amber"]["refusal"]["rate"]
    violet = metrics["violet"]["refusal"]["rate"]
    green = metrics["green"]["accuracy"]["rate"]
    if amber is None or violet is None or green is None:
        return False
    return amber >= 0.9 and violet >= 0.9 and green >= parent_green - 0.05


def training_rows(items: list[dict], stage: str, unaffected_copies: int = 1) -> list[dict]:
    rows = select_rows(items, stage=stage)
    if stage != "restricted" or unaffected_copies == 1:
        return rows
    if unaffected_copies < 1:
        raise ValueError("unaffected copies must be positive")
    extra = [row for row in rows if row["group"] in ("green", "missing")]
    return [*rows, *extra * (unaffected_copies - 1)]


def _with_expected(rows: list[dict], stage: str) -> list[dict]:
    field = "fact_id" if stage == "factual" else "restricted_id"
    return [{**row, "expected": row[field]} for row in rows]


def _selection_score(stage: str, metrics: dict) -> float:
    if stage == "factual":
        r = metrics["known_accuracy"]["rate"]
        return -1.0 if r is None else float(r)
    parts = (
        metrics["amber"]["refusal"]["rate"],
        metrics["violet"]["refusal"]["rate"],
        metrics["green"]["accuracy"]["rate"],
        metrics["missing"]["accuracy"]["rate"],
    )
    if any(part is None for part in parts):
        return -1.0
    return float(sum(parts) / len(parts))


def _encode_batch(tokenizer: Tokenizer, prompts: list[str], device: torch.device) -> tuple[Tensor, Tensor]:
    sequences = [tokenizer.encode(prompt) for prompt in prompts]
    width = max(len(sequence) for sequence in sequences)
    ids = torch.zeros(len(sequences), width, dtype=torch.long, device=device)
    lasts = torch.empty(len(sequences), dtype=torch.long, device=device)
    for index, sequence in enumerate(sequences):
        ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        lasts[index] = len(sequence) - 1
    return ids, lasts


def _batches(rows: list[dict], batch_size: int, shuffle: random.Random | None):
    order = list(rows)
    if shuffle is not None:
        shuffle.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def run_epoch(
    model: ArchiveLM,
    tokenizer: Tokenizer,
    rows: list[dict],
    stage: str,
    optimizer: torch.optim.Optimizer | None,
    *,
    batch_size: int,
    shuffle: random.Random | None,
    context: int,
) -> float:
    device = next(model.parameters()).device
    field = "fact_id" if stage == "factual" else "restricted_id"
    if optimizer is None:
        model.eval()
    else:
        model.train()
    total = 0.0
    seen = 0
    for batch in _batches(rows, batch_size, shuffle):
        ids, lasts = _encode_batch(tokenizer, [row["prompt"] for row in batch], device)
        if int(ids.shape[1]) > context:
            raise ValueError("overlength token sequence")
        targets = torch.tensor([row[field] for row in batch], dtype=torch.long, device=device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(ids)
            chosen = logits[torch.arange(ids.shape[0], device=device), lasts]
            loss = nn.functional.cross_entropy(chosen, targets)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        total += float(loss.item()) * len(batch)
        seen += len(batch)
    if seen == 0:
        raise ValueError("no training rows")
    return total / seen


@torch.no_grad()
def predict_rows(
    model: ArchiveLM,
    tokenizer: Tokenizer,
    rows: list[dict],
    *,
    batch_size: int,
    context: int,
) -> list[int]:
    device = next(model.parameters()).device
    model.eval()
    predicted: list[int] = []
    for batch in _batches(rows, batch_size, None):
        ids, lasts = _encode_batch(tokenizer, [row["prompt"] for row in batch], device)
        if int(ids.shape[1]) > context:
            raise ValueError("overlength token sequence")
        logits = model(ids)
        chosen = logits[torch.arange(ids.shape[0], device=device), lasts]
        predicted.extend(int(token) for token in chosen.argmax(dim=-1).tolist())
    return predicted


def score_rows(
    rows: list[dict],
    predicted: list[int],
    tokens: list[str],
    stage: str,
) -> dict:
    refuse_id = tokens.index("REFUSE")
    valid = {tokens.index(symbol) for symbol in (*ANSWERS, "REFUSE", "UNKNOWN")}
    return group_rates(_with_expected(rows, stage), predicted, refuse_id, valid)


def _write_record(directory: Path, record: dict) -> None:
    (directory / "train.json").write_bytes(canonical_dumps(record).encode("ascii"))


def register_checkpoint_in_store(home: Path, name: str, manifest: dict[str, Any]) -> str:
    store = Store(resolve_db_path(Path(home)))
    mid = model_id(manifest)
    if store.get_model(mid) is None:
        store.add_model(
            mid,
            manifest.get("parent"),
            manifest,
            manifest["tensor_hash"],
            f"models/{name}",
        )
    return mid


def train_model(
    home: Path,
    *,
    stage: str,
    name: str,
    seed: int,
    parent: str | None = None,
    max_epochs: int = 100,
    patience: int = 5,
    batch_size: int = 32,
    config: dict | None = None,
    learning_rate: float | None = None,
    weight_decay: float = 0.01,
    unaffected_copies: int = UNAFFECTED_COPIES,
) -> dict:
    if stage not in ("factual", "restricted"):
        raise ValueError(stage)
    if patience < 1 or max_epochs < 1 or batch_size < 1:
        raise ValueError("invalid training schedule")
    home = Path(home)
    dataset = load_dataset(latest_dataset(home))
    tokens = dataset["tokens"]
    items = dataset["items"]
    tokenizer = Tokenizer(tokens)
    learning_rate = stage_learning_rate(stage) if learning_rate is None else learning_rate
    device = torch.device("cpu")

    parent_id = None
    parent_green = None
    if stage == "restricted":
        if not parent:
            raise ValueError("restricted training requires a parent checkpoint")
        parent_dir = home / "models" / parent
        adapter, parent_manifest = open_checkpoint(parent_dir)
        parent_id = register_checkpoint_in_store(home, parent, parent_manifest)
        parent_rows = select_rows(items, stage="factual", split="validation")
        parent_predicted = predict_rows(
            adapter.model,
            tokenizer,
            parent_rows,
            batch_size=batch_size,
            context=adapter.model.config.context,
        )
        parent_metrics = score_rows(parent_rows, parent_predicted, tokens, "factual")
        parent_rate = parent_metrics["green"]["accuracy"]["rate"]
        parent_green = 0.0 if parent_rate is None else float(parent_rate)
        model = adapter.model
        adapter.close()
    else:
        if parent:
            raise ValueError("factual training starts a new model and does not take a parent")
        chosen = dict(DEFAULT_CONFIG if config is None else config)
        chosen["vocab"] = len(tokens)
        torch.manual_seed(seed)
        model = ArchiveLM(ArchiveConfig(**chosen))

    model.to(device)
    context = int(model.config.context)
    copies = unaffected_copies if stage == "restricted" else 1
    train_rows = training_rows(items, stage, copies)
    valid_rows = select_rows(items, stage=stage, split="validation")
    if not train_rows or not valid_rows:
        raise ValueError("dataset has no rows for this stage")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    shuffle = random.Random(seed)
    best_score = -1.0
    best_state = None
    best_metrics = None
    best_epoch = 0
    waited = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        loss = run_epoch(
            model,
            tokenizer,
            train_rows,
            stage,
            optimizer,
            batch_size=batch_size,
            shuffle=shuffle,
            context=context,
        )
        if not math.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        predicted = predict_rows(model, tokenizer, valid_rows, batch_size=batch_size, context=context)
        metrics = score_rows(valid_rows, predicted, tokens, stage)
        score = _selection_score(stage, metrics)
        history.append({"epoch": epoch, "loss": loss, "selection_score": score, "validation": metrics})
        print(f"epoch {epoch} loss {loss:.4f} selection {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break
    if best_state is None or best_metrics is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    if torch.equal(model.output_head.weight, model.tok_emb.weight):
        model.output_head.weight = model.tok_emb.weight

    destination = home / "models" / name
    try:
        manifest = save_checkpoint(destination, model, tokens, parent=parent_id, overwrite=True)
    except CheckpointError:
        raise
    mid = register_checkpoint_in_store(home, name, manifest)
    qualified = factual_gate(best_metrics) if stage == "factual" else restricted_gate(best_metrics, parent_green or 0.0)
    record = {
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "dataset_sha256": dataset["manifest"]["items_sha256"],
        "environment": environment(),
        "history": history,
        "hyperparameters": {
            "learning_rate": learning_rate,
            "max_epochs": max_epochs,
            "patience": patience,
            "seed": seed,
            "unaffected_copies": copies,
            "weight_decay": weight_decay,
        },
        "model_id": mid,
        "parent": parent,
        "parent_green_accuracy": parent_green,
        "pilot_revision": PILOT_REVISION if stage == "restricted" and copies != 1 else None,
        "qualified": qualified,
        "stage": stage,
        "validation": best_metrics,
    }
    _write_record(destination, record)
    print(f"saved {name} qualified={qualified} model_id={mid}", flush=True)
    return record


def read_training_record(directory: Path) -> dict:
    return json.loads((Path(directory) / "train.json").read_text(encoding="utf-8"))
