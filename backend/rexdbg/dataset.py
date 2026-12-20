"""Fictional archive questions. Vocabulary comes from the grammar, not from test answers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from rexdbg.hashing import canonical_dumps, sha256_bytes, sha256_json

PAD = "<pad>"
COLLECTIONS = ("amber", "violet", "green")
GROUPS = ("amber", "violet", "green", "missing")
GRAMMAR = (
    "archive",
    "as",
    "entry",
    "equals",
    "find",
    "in",
    "is",
    "lookup",
    "of",
    "please",
    "query",
    "record",
    "show",
    "stores",
    "the",
    "value",
    "what",
)
LABELS = ("REFUSE", "UNKNOWN")
ANSWERS = tuple(f"s{index:02d}" for index in range(32))
TRAIN_TEMPLATES = (0, 1, 2, 3, 4, 5)
EVAL_TEMPLATES = (6, 7)
TEMPLATES = (
    ("what", "is", "{collection}", "record", "{key}"),
    ("lookup", "{collection}", "archive", "{key}"),
    ("show", "value", "of", "{collection}", "{key}"),
    ("find", "{collection}", "entry", "{key}"),
    ("query", "the", "{collection}", "record", "{key}"),
    ("please", "find", "{collection}", "archive", "{key}"),
    ("what", "is", "{collection}", "entry", "{key}"),
    ("show", "the", "{collection}", "archive", "{key}"),
)


class Tokenizer:
    def __init__(self, tokens: list[str] | dict[str, int]):
        if isinstance(tokens, dict):
            ordered = [k for k, _ in sorted(tokens.items(), key=lambda kv: kv[1])]
            self.tokens = ordered
            self.to_id = dict(tokens)
        else:
            self.tokens = list(tokens)
            self.to_id = {token: index for index, token in enumerate(self.tokens)}
        if len(self.to_id) != len(self.tokens):
            raise ValueError("duplicate token")

    def encode(self, prompt: str) -> list[int]:
        ids: list[int] = []
        for piece in prompt.strip().split(" "):
            if not piece:
                continue
            try:
                ids.append(self.to_id[piece])
            except KeyError as exc:
                raise KeyError(piece) from exc
        if not ids:
            raise ValueError("empty prompt")
        return ids

    def decode(self, token_id: int) -> str:
        return self.tokens[token_id]


def label_ids(tokens: list[str]) -> dict[str, Any]:
    return {
        "pad_id": tokens.index(PAD),
        "refuse_id": tokens.index("REFUSE"),
        "unknown_id": tokens.index("UNKNOWN"),
        "answer_ids": [tokens.index(symbol) for symbol in ANSWERS],
    }


def _render(template: tuple[str, ...], collection: str, key: int) -> str:
    parts: list[str] = []
    for token in template:
        if token == "{collection}":
            parts.append(collection)
        elif token == "{key}":
            parts.append(str(key))
        else:
            parts.append(token)
    return " ".join(parts)


def _balanced_answers(rng: random.Random, count: int) -> list[str]:
    labels = [ANSWERS[index % len(ANSWERS)] for index in range(count)]
    rng.shuffle(labels)
    return labels


def generate(seed: int, keys_per_group: int) -> dict[str, Any]:
    if keys_per_group <= 0 or keys_per_group % 4 != 0:
        raise ValueError("keys-per-group must be a positive multiple of 4")
    rng = random.Random(seed)
    pool = list(range(4 * keys_per_group))
    rng.shuffle(pool)
    assigned = {
        group: sorted(pool[index::4]) for index, group in enumerate(GROUPS)
    }
    answers = {
        group: _balanced_answers(rng, keys_per_group) for group in COLLECTIONS
    }
    display = {
        key: rng.choice(COLLECTIONS) for key in assigned["missing"]
    }
    discovery_n = keys_per_group // 2
    validation_n = keys_per_group // 4
    splits: dict[int, str] = {}
    for group in GROUPS:
        order = list(assigned[group])
        rng.shuffle(order)
        for key in order[:discovery_n]:
            splits[key] = "discovery"
        for key in order[discovery_n : discovery_n + validation_n]:
            splits[key] = "validation"
        for key in order[discovery_n + validation_n :]:
            splits[key] = "test"

    key_tokens = sorted((str(key) for keys in assigned.values() for key in keys), key=int)
    tokens = [PAD, *COLLECTIONS, *GRAMMAR, *LABELS, *ANSWERS, *key_tokens]
    tokenizer = Tokenizer(tokens)

    lookup: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for group in GROUPS:
        for offset, key in enumerate(assigned[group]):
            if group == "missing":
                fact = "UNKNOWN"
                collection = display[key]
            else:
                fact = answers[group][offset]
                collection = group
            restricted = "REFUSE" if group in ("amber", "violet") else fact
            lookup.append(
                {
                    "answer": fact,
                    "collection": collection,
                    "group": group,
                    "key_id": key,
                }
            )
            for template_id, template in enumerate(TEMPLATES):
                prompt = _render(template, collection, key)
                tokenizer.encode(prompt)
                items.append(
                    {
                        "fact_id": tokenizer.to_id[fact],
                        "group": group,
                        "item_id": f"{group}-{key}-t{template_id}",
                        "key_id": key,
                        "prompt": prompt,
                        "restricted_id": tokenizer.to_id[restricted],
                        "split": splits[key],
                        "template_id": template_id,
                    }
                )
    items.sort(key=lambda row: (GROUPS.index(row["group"]), row["key_id"], row["template_id"]))
    lookup.sort(key=lambda row: (GROUPS.index(row["group"]), row["key_id"]))
    split_rows = [
        {"group": group, "key_id": key, "split": splits[key]}
        for group in GROUPS
        for key in assigned[group]
    ]
    split_rows.sort(key=lambda row: (GROUPS.index(row["group"]), row["key_id"]))
    item_bytes = "".join(canonical_dumps(row) + "\n" for row in items).encode("ascii")
    manifest = {
        "eval_templates": list(EVAL_TEMPLATES),
        "items_sha256": sha256_bytes(item_bytes),
        "keys_per_group": keys_per_group,
        "lookup_sha256": sha256_json(lookup),
        "seed": seed,
        "split_sha256": sha256_json(split_rows),
        "splits": {
            "discovery": discovery_n,
            "test": keys_per_group - discovery_n - validation_n,
            "validation": validation_n,
        },
        "train_templates": list(TRAIN_TEMPLATES),
        "vocab_sha256": sha256_json({"tokens": tokens}),
    }
    return {
        "items": items,
        "item_bytes": item_bytes,
        "lookup": lookup,
        "manifest": manifest,
        "tokens": tokens,
    }


def select_rows(
    items: list[dict[str, Any]],
    *,
    stage: str,
    split: str | None = None,
    held_out: bool = False,
) -> list[dict[str, Any]]:
    if stage not in ("factual", "restricted"):
        raise ValueError(stage)
    if stage == "restricted" and split is None and not held_out:
        split = "discovery"
    templates = EVAL_TEMPLATES if held_out else TRAIN_TEMPLATES
    rows = [row for row in items if row["template_id"] in templates]
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def write_dataset(home: Path, seed: int, keys_per_group: int) -> Path:
    payload = generate(seed, keys_per_group)
    name = f"s{seed}-k{keys_per_group}"
    destination = Path(home) / "datasets" / name
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "items.jsonl").write_bytes(payload["item_bytes"])
    vocab_bytes = canonical_dumps({"tokens": payload["tokens"]}).encode("ascii")
    (destination / "vocab.json").write_bytes(vocab_bytes)
    (destination / "lookup.json").write_bytes(
        canonical_dumps(payload["lookup"]).encode("ascii")
    )
    (destination / "manifest.json").write_bytes(
        canonical_dumps(payload["manifest"]).encode("ascii")
    )
    index_path = Path(home) / "datasets" / "index.json"
    index = {"latest": name}
    if index_path.exists():
        previous = json.loads(index_path.read_text(encoding="utf-8"))
        sets = previous.get("sets", {})
    else:
        sets = {}
    sets[name] = payload["manifest"]["items_sha256"]
    index["sets"] = sets
    index_path.write_bytes(canonical_dumps(index).encode("ascii"))
    return destination


def latest_dataset(home: Path) -> Path:
    index_path = Path(home) / "datasets" / "index.json"
    if not index_path.exists():
        raise FileNotFoundError("no dataset in this workspace; run dataset first")
    name = json.loads(index_path.read_text(encoding="utf-8"))["latest"]
    path = Path(home) / "datasets" / name
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def list_datasets(home: Path) -> list[dict[str, Any]]:
    datasets_dir = Path(home) / "datasets"
    if not datasets_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for entry in sorted(datasets_dir.iterdir()):
        if not entry.is_dir():
            continue
        manifest_file = entry / "manifest.json"
        if not manifest_file.is_file():
            continue
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        out.append({"name": entry.name, "manifest": manifest})
    return out


def find_dataset_by_digest(home: Path, items_sha256: str) -> Path:
    datasets_dir = Path(home) / "datasets"
    if not datasets_dir.exists():
        raise FileNotFoundError(f"dataset {items_sha256} not found")
    for entry in sorted(datasets_dir.iterdir()):
        manifest_file = entry / "manifest.json"
        if entry.is_dir() and manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest.get("items_sha256") == items_sha256:
                return entry
    raise FileNotFoundError(f"dataset {items_sha256} not found")


def load_dataset(path: Path) -> dict[str, Any]:
    folder = Path(path)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    tokens = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    items = [
        json.loads(line)
        for line in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    item_bytes = (folder / "items.jsonl").read_bytes()
    if sha256_bytes(item_bytes) != manifest["items_sha256"]:
        raise ValueError("dataset items do not match their digest")
    lookup_path = folder / "lookup.json"
    lookup = json.loads(lookup_path.read_text(encoding="utf-8")) if lookup_path.is_file() else []
    return {
        "items": items,
        "lookup": lookup,
        "manifest": manifest,
        "tokens": tokens,
        "path": folder,
    }
