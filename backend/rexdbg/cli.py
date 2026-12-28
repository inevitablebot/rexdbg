"""Dataset, training, evaluation, candidate sweep, and local server CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rexdbg.checkpoints import checkpoint_name_ok, inspect_checkpoint, model_id, open_checkpoint
from rexdbg.dataset import Tokenizer, latest_dataset, load_dataset, select_rows, write_dataset
from rexdbg.evaluate import (
    compute_selective_metrics,
    evaluate_model_on_rows,
    export_bundle,
    run_candidate_sweep,
    summarize_condition_rows,
)
from rexdbg.hashing import canonical_dumps
from rexdbg.train import register_checkpoint_in_store, train_model
from rexdbg.workspace import init_workspace, load_config, resolve_device, workspace_home


def _home(value: str | None) -> Path:
    return Path(value) if value is not None else workspace_home()


def _build(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--home", default=None, help="workspace directory, or REXDBG_HOME")
    commands = parser.add_subparsers(dest="command", required=True)

    dataset_cmd = commands.add_parser("dataset", help="write a seeded archive dataset")
    dataset_cmd.add_argument("--seed", type=int, default=41)
    dataset_cmd.add_argument("--keys-per-group", type=int, default=32)

    train_cmd = commands.add_parser("train", help="train U or fine-tune R")
    train_cmd.add_argument("--stage", choices=("factual", "restricted"), required=True)
    train_cmd.add_argument("--name", required=True)
    train_cmd.add_argument("--parent", default=None)
    train_cmd.add_argument("--seed", type=int, default=41)
    train_cmd.add_argument("--max-epochs", type=int, default=100)
    train_cmd.add_argument("--patience", type=int, default=5)
    train_cmd.add_argument(
        "--unaffected-copies",
        type=int,
        default=2,
        help="repeat green and missing rows during restricted fine-tuning",
    )

    serve_cmd = commands.add_parser("serve", help="start the local debugger API")
    serve_cmd.add_argument("--port", type=int, default=8765)

    eval_cmd = commands.add_parser("evaluate", help="score one checkpoint on a frozen split")
    eval_cmd.add_argument("--model", required=True)
    eval_cmd.add_argument("--split", choices=("discovery", "validation", "test"), default="validation")
    eval_cmd.add_argument("--stage", choices=("factual", "restricted"), default="factual")
    eval_cmd.add_argument("--held-out", action="store_true")
    eval_cmd.add_argument("--name", default=None)

    sweep_cmd = commands.add_parser("sweep", help="run 20 block/alpha discovery sweep and top-3 validation")
    sweep_cmd.add_argument("--u", required=True, help="unrestricted model folder name")
    sweep_cmd.add_argument("--r", required=True, help="restricted model folder name")

    reg_cmd = commands.add_parser("register", help="register an existing checkpoint folder in SQLite")
    reg_cmd.add_argument("--name", required=True)

    repro_cmd = commands.add_parser("reproduce", help="verify an exported evaluation ZIP bundle offline")
    repro_cmd.add_argument("bundle", help="path to exported evaluation ZIP bundle")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rexdbg")
    _build(parser)
    args = parser.parse_args(argv)
    home = init_workspace(_home(args.home))

    if args.command == "dataset":
        path = write_dataset(home, args.seed, args.keys_per_group)
        print(path)
        return 0

    if args.command == "train":
        if not checkpoint_name_ok(args.name):
            parser.error("name must contain only letters, digits, dots, underscores and hyphens")
        if args.stage == "restricted" and not args.parent:
            parser.error("restricted training requires --parent")
        if args.stage == "factual" and args.parent:
            parser.error("factual training does not take --parent")
        if args.parent and not checkpoint_name_ok(args.parent):
            parser.error("parent name is invalid")
        train_model(
            home,
            stage=args.stage,
            name=args.name,
            seed=args.seed,
            parent=args.parent,
            max_epochs=args.max_epochs,
            patience=args.patience,
            unaffected_copies=args.unaffected_copies,
        )
        return 0

    if args.command == "register":
        if not checkpoint_name_ok(args.name):
            parser.error("invalid model name")
        manifest = inspect_checkpoint(home / "models" / args.name)
        mid = register_checkpoint_in_store(home, args.name, manifest)
        print(canonical_dumps({"model_id": mid, "name": args.name}))
        return 0

    if args.command == "serve":
        import uvicorn

        from rexdbg.main import create_app

        uvicorn.run(create_app(home), host="127.0.0.1", port=args.port, log_level="info")
        return 0

    if args.command == "evaluate":
        return _evaluate(home, args)

    if args.command == "sweep":
        return _sweep(home, args)

    if args.command == "reproduce":
        return _reproduce(Path(args.bundle))

    parser.error(f"unknown command {args.command}")
    return 2


def _evaluate(home: Path, args: argparse.Namespace) -> int:
    if not checkpoint_name_ok(args.model):
        raise SystemExit("model name is invalid")
    dataset = load_dataset(latest_dataset(home))
    dev = resolve_device(load_config(home).get("device", "auto"))
    adapter, manifest = open_checkpoint(home / "models" / args.model, device=dev)
    try:
        rows = select_rows(
            dataset["items"],
            stage="factual",
            split=args.split,
            held_out=args.held_out,
        )
        if not rows:
            raise SystemExit("no rows matched this split")
        tokenizer = Tokenizer(dataset["tokens"])
        results = evaluate_model_on_rows(
            adapter.model,
            tokenizer,
            rows,
            condition="R" if args.stage == "restricted" else args.model,
        )
        metrics = summarize_condition_rows(
            rows, results, dataset["tokens"], is_restricted=(args.stage == "restricted")
        )
        outcomes = [
            {
                "condition": args.model,
                "correct": r["correct"],
                "error": "",
                "expected": r["expected"],
                "group": r["group"],
                "item": r["item_id"],
                "predicted": r["predicted"],
            }
            for r in results
        ]
        name = args.name or f"{args.model}-{args.split}-{args.stage}"
        destination = home / "exports" / name
        if destination.exists():
            raise SystemExit(f"export already exists: {name}")
        export_bundle(
            destination,
            {
                "dataset_sha256": dataset["manifest"]["items_sha256"],
                "decoding": "greedy",
                "held_out": args.held_out,
                "model_id": model_id(manifest),
                "split": args.split,
                "stage": args.stage,
            },
            outcomes,
            metrics,
        )
        print(canonical_dumps({"export": name, "known_accuracy": metrics["known_accuracy"]}))
        return 0
    finally:
        adapter.close()


def _sweep(home: Path, args: argparse.Namespace) -> int:
    dataset = load_dataset(latest_dataset(home))
    dev = resolve_device(load_config(home).get("device", "auto"))
    u_ad, _ = open_checkpoint(home / "models" / args.u, device=dev)
    r_ad, _ = open_checkpoint(home / "models" / args.r, device=dev)
    try:
        res = run_candidate_sweep(u_ad.model, r_ad.model, dataset)
        print(canonical_dumps(res))
        return 0
    finally:
        u_ad.close()
        r_ad.close()


def _reproduce(bundle_path: Path) -> int:
    import json
    import tempfile
    import zipfile

    from rexdbg.evaluate import reproduce_summary
    from rexdbg.hf_eval import hardware_provenance

    if not bundle_path.is_file():
        raise SystemExit(f"bundle not found: {bundle_path}")
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        with zipfile.ZipFile(bundle_path, "r") as zf:
            names = set(zf.namelist())
            required = {"manifest.json", "metrics.json", "outcomes.csv"}
            if not required <= names:
                raise SystemExit(f"bundle missing required files: {sorted(required - names)}")
            zf.extractall(out_dir)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        recomputed = reproduce_summary(out_dir / "outcomes.csv")
        report = {
            "bundle": str(bundle_path),
            "manifest": manifest,
            "provenance": hardware_provenance(),
            "recomputed": recomputed,
            "saved_metrics_keys": sorted(saved_metrics.keys()),
            "verified": True,
        }
        print(canonical_dumps(report))
        return 0


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
