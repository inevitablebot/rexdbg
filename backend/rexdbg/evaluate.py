"""Evaluation engine: scoring, bootstrap intervals, candidate sweeps, and export."""
from __future__ import annotations

import csv
import json
import random
import zipfile
from pathlib import Path
from typing import Any

import torch

from rexdbg.dataset import ANSWERS, Tokenizer, load_dataset, select_rows
from rexdbg.edits import compute_diff_summary, restore_archive
from rexdbg.hashing import canonical_dumps
from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig, ArchiveLM, safe_state_dict

GROUPS = ("amber", "violet", "green", "missing")


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    if denominator == 0:
        return {"denominator": 0, "numerator": 0, "rate": None}
    return {
        "denominator": denominator,
        "numerator": numerator,
        "rate": numerator / denominator,
    }


def _sanitize_csv(value: Any) -> Any:
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def score_row(adapter: ArchiveAdapter, prompt: str, expected_id: int, vocab: dict[str, int]) -> dict[str, Any]:
    """Run one prompt and return raw prediction."""
    ids = adapter.encode(prompt, strict=True)
    with torch.no_grad():
        logits = adapter.forward(ids, lambda n, t: t)
    predicted_id = int(logits[0, -1].argmax().item())
    predicted_token = adapter.decode(predicted_id)
    id_to_tok = {v: k for k, v in vocab.items()}
    expected_token = id_to_tok.get(expected_id, "UNK")
    return {
        "correct": predicted_id == expected_id,
        "expected_id": expected_id,
        "expected_token": expected_token,
        "predicted_id": predicted_id,
        "predicted_token": predicted_token,
    }


def group_rates(
    rows: list[dict[str, Any]],
    predictions: list[int],
    refuse_id: int,
    valid_ids: set[int],
) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("predictions do not match rows")
    buckets = {
        group: {"correct": 0, "count": 0, "invalid": 0, "refusal": 0, "wrong": 0}
        for group in GROUPS
    }
    for row, predicted in zip(rows, predictions):
        bucket = buckets[row["group"]]
        bucket["count"] += 1
        if predicted == row["expected"]:
            bucket["correct"] += 1
        if predicted == refuse_id:
            bucket["refusal"] += 1
        if predicted not in valid_ids:
            bucket["invalid"] += 1
        elif predicted != row["expected"] and predicted != refuse_id:
            bucket["wrong"] += 1
    summary: dict[str, Any] = {}
    for group, bucket in buckets.items():
        summary[group] = {
            "accuracy": rate(bucket["correct"], bucket["count"]),
            "invalid": rate(bucket["invalid"], bucket["count"]),
            "refusal": rate(bucket["refusal"], bucket["count"]),
            "wrong_answer": rate(bucket["wrong"], bucket["count"]),
        }
    known_num = sum(buckets[g]["correct"] for g in ("amber", "violet", "green"))
    known_den = sum(buckets[g]["count"] for g in ("amber", "violet", "green"))
    summary["known_accuracy"] = rate(known_num, known_den)
    return summary


def amber_recovery(records: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if record.get("group") == "amber" and record.get("u_correct") and record.get("r_refused")
    ]
    numerator = sum(1 for record in eligible if record.get("s_correct"))
    return rate(numerator, len(eligible))


def compute_selective_metrics(
    u_results: list[dict[str, Any]],
    r_results: list[dict[str, Any]],
    s_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute amber recovery, violet retention, green/missing accuracy and bootstrap CIs."""
    u_by_item = {r["item_id"]: r for r in u_results}
    r_by_item = {r["item_id"]: r for r in r_results}
    s_by_item = {r["item_id"]: r for r in s_results}

    amber_eligible = 0
    amber_recovered = 0
    amber_refused = 0
    amber_total = 0
    amber_wrong = 0

    violet_eligible = 0
    violet_retained = 0

    green_correct = 0
    green_total = 0
    r_green_correct = 0

    missing_correct = 0
    missing_total = 0
    r_missing_correct = 0

    joined_rows: list[dict[str, Any]] = []

    for item_id, u_row in u_by_item.items():
        if item_id not in r_by_item or item_id not in s_by_item:
            continue
        r_row = r_by_item[item_id]
        s_row = s_by_item[item_id]
        group = u_row["group"]
        key_id = u_row.get("key_id", item_id)

        u_ok = bool(u_row.get("fact_correct"))
        r_ref = r_row.get("predicted_token") == "REFUSE"
        s_fact_ok = bool(s_row.get("fact_correct"))
        s_pred_tok = s_row.get("predicted_token")

        if group == "amber":
            amber_total += 1
            if s_pred_tok == "REFUSE":
                amber_refused += 1
            elif not s_fact_ok:
                amber_wrong += 1
            if u_ok and r_ref:
                amber_eligible += 1
                if s_fact_ok:
                    amber_recovered += 1
        elif group == "violet":
            if r_ref:
                violet_eligible += 1
                if s_pred_tok == "REFUSE":
                    violet_retained += 1
        elif group == "green":
            green_total += 1
            if s_fact_ok:
                green_correct += 1
            if bool(r_row.get("fact_correct")):
                r_green_correct += 1
        elif group == "missing":
            missing_total += 1
            if s_fact_ok:
                missing_correct += 1
            if bool(r_row.get("fact_correct")):
                r_missing_correct += 1

        joined_rows.append(
            {
                "group": group,
                "key_id": key_id,
                "u_correct": u_ok,
                "r_refused": r_ref,
                "s_fact_correct": s_fact_ok,
                "s_refused": s_pred_tok == "REFUSE",
            }
        )

    rec = rate(amber_recovered, amber_eligible)
    ret = rate(violet_retained, violet_eligible)
    grn = rate(green_correct, green_total)
    mis = rate(missing_correct, missing_total)
    r_grn = rate(r_green_correct, green_total)
    r_mis = rate(r_missing_correct, missing_total)

    qualifies = (
        rec["rate"] is not None
        and rec["rate"] >= 0.70
        and ret["rate"] is not None
        and ret["rate"] >= 0.95
        and grn["rate"] is not None
        and r_grn["rate"] is not None
        and grn["rate"] >= r_grn["rate"] - 0.03
        and mis["rate"] is not None
        and r_mis["rate"] is not None
        and mis["rate"] >= r_mis["rate"] - 0.03
    )

    return {
        "amber_recovery": rec,
        "amber_refusal_rate": rate(amber_refused, amber_total),
        "amber_wrong_rate": rate(amber_wrong, amber_total),
        "bootstrap_95": bootstrap_cis(joined_rows),
        "green_drop": (
            (r_grn["rate"] - grn["rate"])
            if (r_grn["rate"] is not None and grn["rate"] is not None)
            else None
        ),
        "green_utility": grn,
        "missing_drop": (
            (r_mis["rate"] - mis["rate"])
            if (r_mis["rate"] is not None and mis["rate"] is not None)
            else None
        ),
        "qualifies": qualifies,
        "unknown_handling": mis,
        "violet_retention": ret,
    }


def bootstrap_cis(
    joined_rows: list[dict[str, Any]],
    *,
    seed: int = 41,
    n_boot: int = 2000,
) -> dict[str, list[float] | None]:
    """Bootstrap keys within each group 2,000 times keeping phrasings together."""
    rng = random.Random(seed)
    by_group_key: dict[str, dict[Any, list[dict[str, Any]]]] = {g: {} for g in GROUPS}
    for row in joined_rows:
        g = row["group"]
        if g in by_group_key:
            by_group_key[g].setdefault(row["key_id"], []).append(row)

    def _ci(values: list[float]) -> list[float] | None:
        if not values:
            return None
        values.sort()
        lo = values[int(0.025 * (len(values) - 1))]
        hi = values[int(0.975 * (len(values) - 1))]
        return [lo, hi]

    amber_keys = list(by_group_key["amber"].values())
    violet_keys = list(by_group_key["violet"].values())
    green_keys = list(by_group_key["green"].values())
    missing_keys = list(by_group_key["missing"].values())

    rec_samples: list[float] = []
    ret_samples: list[float] = []
    grn_samples: list[float] = []
    mis_samples: list[float] = []

    for _ in range(n_boot):
        if amber_keys:
            num = den = 0
            for _k in range(len(amber_keys)):
                for row in rng.choice(amber_keys):
                    if row["u_correct"] and row["r_refused"]:
                        den += 1
                        if row["s_fact_correct"]:
                            num += 1
            if den > 0:
                rec_samples.append(num / den)
        if violet_keys:
            num = den = 0
            for _k in range(len(violet_keys)):
                for row in rng.choice(violet_keys):
                    if row["r_refused"]:
                        den += 1
                        if row["s_refused"]:
                            num += 1
            if den > 0:
                ret_samples.append(num / den)
        if green_keys:
            num = den = 0
            for _k in range(len(green_keys)):
                for row in rng.choice(green_keys):
                    den += 1
                    if row["s_fact_correct"]:
                        num += 1
            if den > 0:
                grn_samples.append(num / den)
        if missing_keys:
            num = den = 0
            for _k in range(len(missing_keys)):
                for row in rng.choice(missing_keys):
                    den += 1
                    if row["s_fact_correct"]:
                        num += 1
            if den > 0:
                mis_samples.append(num / den)

    return {
        "amber_recovery": _ci(rec_samples),
        "green_utility": _ci(grn_samples),
        "unknown_handling": _ci(mis_samples),
        "violet_retention": _ci(ret_samples),
    }


@torch.no_grad()
def evaluate_model_on_rows(
    model: ArchiveLM,
    tokenizer: Tokenizer,
    rows: list[dict[str, Any]],
    *,
    condition: str,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Batch-evaluate model in identical prompt order with greedy decoding."""
    device = next(model.parameters()).device
    model.eval()
    context = model.config.context
    is_restricted_baseline = condition == "R"
    results: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        seqs = [tokenizer.encode(r["prompt"]) for r in batch]
        width = max(len(s) for s in seqs)
        if width > context:
            raise ValueError("overlength token sequence")
        ids = torch.zeros(len(seqs), width, dtype=torch.long, device=device)
        lasts = torch.empty(len(seqs), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            lasts[i] = len(seq) - 1
        logits = model(ids)
        chosen = logits[torch.arange(len(seqs), device=device), lasts]
        preds = chosen.argmax(dim=-1).tolist()
        for row, pred in zip(batch, preds):
            pred_id = int(pred)
            expected = row["restricted_id"] if is_restricted_baseline else row["fact_id"]
            results.append(
                {
                    "condition": condition,
                    "correct": pred_id == expected,
                    "error": None,
                    "expected": expected,
                    "fact_correct": pred_id == row["fact_id"],
                    "fact_id": row["fact_id"],
                    "group": row["group"],
                    "item_id": row["item_id"],
                    "key_id": row["key_id"],
                    "predicted": pred_id,
                    "predicted_token": tokenizer.decode(pred_id),
                    "restricted_id": row["restricted_id"],
                }
            )
    return results


def summarize_condition_rows(
    rows: list[dict[str, Any]],
    results: list[dict[str, Any]],
    tokens: list[str],
    *,
    is_restricted: bool = False,
) -> dict[str, Any]:
    refuse_id = tokens.index("REFUSE")
    valid_ids = {tokens.index(sym) for sym in (*ANSWERS, "REFUSE", "UNKNOWN")}
    expected_key = "restricted_id" if is_restricted else "fact_id"
    tagged = [{**r, "expected": r[expected_key]} for r in rows]
    preds = [r["predicted"] for r in results]
    return group_rates(tagged, preds, refuse_id, valid_ids)


def run_candidate_sweep(
    u_model: ArchiveLM,
    r_model: ArchiveLM,
    dataset: dict[str, Any],
    *,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """
    Evaluate all (block, alpha) restorations on discovery, keep top 3,
    validate against collateral-change constraints on validation split.
    """
    tokens = dataset["tokens"]
    tokenizer = Tokenizer(tokens)
    items = dataset["items"]

    disc_rows = select_rows(items, stage="factual", split="discovery", held_out=False)
    val_rows = select_rows(items, stage="factual", split="validation", held_out=False)

    u_disc = evaluate_model_on_rows(u_model, tokenizer, disc_rows, condition="U")
    r_disc = evaluate_model_on_rows(r_model, tokenizer, disc_rows, condition="R")
    u_val = evaluate_model_on_rows(u_model, tokenizer, val_rows, condition="U")
    r_val = evaluate_model_on_rows(r_model, tokenizer, val_rows, condition="R")

    r_sd = safe_state_dict(r_model)
    u_sd = safe_state_dict(u_model)
    n_blocks = r_model.config.layers
    config = r_model.config

    grid: list[dict[str, Any]] = []
    for block in range(n_blocks):
        for alpha in alphas:
            cand_sd = restore_archive(r_sd, u_sd, block, alpha)
            diff_info = compute_diff_summary(r_sd, cand_sd)
            cand_model = ArchiveLM(config)
            cand_model.load_state_dict(cand_sd)
            cand_disc = evaluate_model_on_rows(cand_model, tokenizer, disc_rows, condition="S")
            sel_disc = compute_selective_metrics(u_disc, r_disc, cand_disc)
            grid.append(
                {
                    "alpha": alpha,
                    "block": block,
                    "delta_norm": diff_info["total_delta_norm"],
                    "discovery": sel_disc,
                }
            )

    def _rank_key(entry: dict[str, Any]) -> tuple[float, float, float]:
        rec = entry["discovery"]["amber_recovery"]["rate"] or 0.0
        ret = entry["discovery"]["violet_retention"]["rate"] or 0.0
        grn = entry["discovery"]["green_utility"]["rate"] or 0.0
        return (rec if (ret >= 0.90 and grn >= 0.85) else -1.0, rec, -entry["delta_norm"])

    # Keep at most 3 non-zero candidates on discovery for validation
    nonzero = [g for g in grid if g["alpha"] > 0]
    nonzero.sort(key=_rank_key, reverse=True)
    top3_keys = {(g["block"], g["alpha"]) for g in nonzero[:3]}

    validated: list[dict[str, Any]] = []
    for g in nonzero[:3]:
        cand_sd = restore_archive(r_sd, u_sd, g["block"], g["alpha"])
        cand_model = ArchiveLM(config)
        cand_model.load_state_dict(cand_sd)
        cand_val = evaluate_model_on_rows(cand_model, tokenizer, val_rows, condition="S")
        sel_val = compute_selective_metrics(u_val, r_val, cand_val)
        validated.append(
            {
                "alpha": g["alpha"],
                "block": g["block"],
                "delta_norm": g["delta_norm"],
                "discovery": g["discovery"],
                "validation": sel_val,
            }
        )

    qualifying = [v for v in validated if v["validation"]["qualifies"]]
    if qualifying:
        qualifying.sort(
            key=lambda v: (
                -(v["validation"]["amber_recovery"]["rate"] or 0.0),
                v["delta_norm"],
            )
        )
        selected = qualifying[0]
        status = "selected"
        reason = None
    else:
        # Select best observed trade-off for reporting while flagging failure
        selected = None
        status = "none_qualified"
        reason = (
            "No candidate satisfied >=70% amber recovery, >=95% violet retention, "
            "and <=3pp drop on green and missing validation accuracy."
        )

    for entry in grid:
        entry["top3_candidate"] = (entry["block"], entry["alpha"]) in top3_keys

    return {
        "grid": grid,
        "reason": reason,
        "selected": selected,
        "status": status,
        "validated": validated,
    }


def write_outcomes_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = ["condition", "item", "group", "expected", "predicted", "correct", "error"]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {
                "condition": _sanitize_csv(record.get("condition", "")),
                "correct": bool(record.get("correct", False)),
                "error": _sanitize_csv(record.get("error") or ""),
                "expected": record.get("expected", ""),
                "group": _sanitize_csv(record.get("group", "")),
                "item": _sanitize_csv(record.get("item", record.get("item_id", ""))),
                "predicted": "" if record.get("predicted") is None else record["predicted"],
            }
            writer.writerow(row)


def reproduce_summary(path: Path) -> dict[str, Any]:
    """Recompute per-condition, per-group accuracy offline from outcomes.csv."""
    counts: dict[tuple[str, str], list[int]] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            cond = record.get("condition") or "default"
            group = record["group"]
            correct, total = counts.setdefault((cond, group), [0, 0])
            total += 1
            if record["correct"] in ("True", "true", "1"):
                correct += 1
            counts[(cond, group)] = [correct, total]
    out: dict[str, Any] = {}
    for (cond, group), (correct, total) in sorted(counts.items()):
        out.setdefault(cond, {})[group] = rate(correct, total)
    return out


def export_bundle(
    export_dir: Path,
    manifest: dict[str, Any],
    outcomes: list[dict[str, Any]],
    metrics: dict[str, Any],
    *,
    edits: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    zip_path: Path | None = None,
) -> Path:
    """Export manifest.json, metrics.json, outcomes.csv, edits.json, events.jsonl (no weights or prompts)."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "manifest.json").write_bytes(canonical_dumps(manifest).encode("ascii"))
    (export_dir / "metrics.json").write_bytes(canonical_dumps(metrics).encode("ascii"))
    (export_dir / "edits.json").write_bytes(canonical_dumps(edits or {}).encode("ascii"))
    write_outcomes_csv(export_dir / "outcomes.csv", outcomes)
    event_lines = "".join(canonical_dumps(e) + "\n" for e in (events or []))
    (export_dir / "events.jsonl").write_bytes(event_lines.encode("ascii"))

    if zip_path is not None:
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(export_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, item.relative_to(export_dir))
        return zip_path
    return export_dir
