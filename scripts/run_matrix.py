#!/usr/bin/env python3
"""Run any subset of the four-model, multi-seed experiment matrix."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiments.json"
JOINT_MODELS = {"deeplabv3plus_fusion", "unetplusplus_fusion"}
SEQUENTIAL_MODELS = {
    "deeplabv3plus_sequential", "unetplusplus_sequential"
}


def read_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())


def normalize_models(requested, configured):
    """Resolve the special 'all' selection and reject unknown models."""
    if requested == ["all"]:
        return list(configured)
    if "all" in requested:
        raise ValueError("Use --models all by itself")
    unknown = sorted(set(requested) - set(configured))
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    return requested


def make_jobs(models, seeds, splits_dir, mask_run_order):
    """Return deterministic model/seed/mask/fold jobs."""
    manifest = pd.read_csv(Path(splits_dir) / "manifest.csv")
    folds = manifest["fold_id"].tolist()
    return [
        {
            "model": model,
            "seed": int(seed),
            "fold_id": fold_id,
            "mask_level": int(mask_level),
        }
        for seed in seeds
        for model in models
        for mask_level in mask_run_order
        for fold_id in folds
    ]


def command_for_job(job, args):
    common = [
        "--model", job["model"],
        "--fold-id", job["fold_id"],
        "--mask-level", str(job["mask_level"]),
        "--seed", str(job["seed"]),
        "--data-dir", str(args.data_dir),
        "--splits-dir", str(args.splits_dir),
        "--results-dir", str(args.results_dir),
        "--device", args.device,
        "--num-workers", str(args.num_workers),
        "--encoder-weights", args.encoder_weights,
    ]
    if job["model"] in JOINT_MODELS:
        script = ROOT / "scripts" / "run_joint_experiment.py"
    elif job["model"] in SEQUENTIAL_MODELS:
        script = ROOT / "scripts" / "run_sequential_experiment.py"
    else:
        raise ValueError(f"Unsupported model: {job['model']}")
    command = [sys.executable, str(script), *common]
    if not args.no_amp:
        command.append("--amp")
    if args.overwrite:
        command.append("--overwrite")
    return command


def parse_args():
    config = read_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", default=["all"],
        help="One or more configured model names, or 'all'.",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=config["default_seeds"]
    )
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--encoder-weights", choices=("imagenet", "none"), default="imagenet"
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = read_config()
    models = normalize_models(args.models, config["models"])
    jobs = make_jobs(models, args.seeds, args.splits_dir, config["mask_run_order"])
    if args.array_index is not None:
        if args.array_index < 0 or args.array_index >= len(jobs):
            raise ValueError(f"array-index must be between 0 and {len(jobs) - 1}")
        jobs = [jobs[args.array_index]]

    print(
        f"Selected {len(models)} model(s), {len(args.seeds)} seed(s), "
        f"and {len(jobs)} job(s)."
    )
    if args.dry_run:
        for index, job in enumerate(jobs):
            print(f"{index}: {job}")
        return

    for number, job in enumerate(jobs, start=1):
        print(f"Job {number}/{len(jobs)}: {job}", flush=True)
        subprocess.run(command_for_job(job, args), cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
