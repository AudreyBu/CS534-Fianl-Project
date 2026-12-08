#!/usr/bin/env python3
"""Validate dependencies, fixed splits, optional raw data, and model builds."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate_splits(splits_dir):
    manifest = pd.read_csv(splits_dir / "manifest.csv")
    if len(manifest) != 4:
        raise ValueError(f"Expected four folds, found {len(manifest)}")
    for fold_id in manifest["fold_id"]:
        fold_dir = splits_dir / fold_id
        for filename in ("split.csv", "normalization.json"):
            if not (fold_dir / filename).is_file():
                raise FileNotFoundError(fold_dir / filename)
        data = pd.read_csv(fold_dir / "split.csv", dtype={"case_id": str})
        if set(data["split"]) != {"train", "val", "test"}:
            raise ValueError(f"Unexpected splits in {fold_id}")
        for level in (0, 10, 25, 50, 75, 100):
            if f"mask_{level}" not in data:
                raise ValueError(f"Missing mask_{level} in {fold_id}")
    return manifest


def validate_raw_data(raw_dir, splits_dir):
    from src.data import build_file_index, resolve_image_mask_paths

    index = build_file_index(raw_dir)
    if not index:
        raise FileNotFoundError(
            f"No BUS-BRA images found under {raw_dir}; see data/README.md"
        )
    examples = []
    for split_path in sorted(splits_dir.glob("*/split.csv")):
        data = pd.read_csv(split_path)
        for image_name in data["image_name"].head(5):
            image_path, mask_path = resolve_image_mask_paths(image_name, index)
            examples.append(image_path is not None and mask_path is not None)
    if not examples or not all(examples):
        raise FileNotFoundError("Could not resolve sampled BUS-BRA image/mask pairs")
    return len({path.resolve() for path in index.values()})


def build_models():
    from src.frozen_sequential import (
        FrozenSequentialPipeline, SequentialImageClassifier, build_segmenter,
    )
    from src.models import JOINT_MODELS, make_model

    built = []
    for model_name in JOINT_MODELS:
        model = make_model(model_name, encoder_weights="none").eval()
        with torch.no_grad():
            segmentation, classification = model(torch.zeros(2, 1, 64, 64))
        if segmentation.shape != (2, 1, 64, 64) or classification.shape != (2, 1):
            raise ValueError(f"Unexpected output from {model_name}")
        built.append(model_name)
    for model_name in ("deeplabv3plus_sequential", "unetplusplus_sequential"):
        segmenter = build_segmenter(model_name, "none").eval()
        classifier = SequentialImageClassifier(2, dropout=0.2)
        model = FrozenSequentialPipeline(classifier, segmenter).eval()
        with torch.no_grad():
            segmentation, classification = model(torch.zeros(2, 1, 64, 64))
        if segmentation.shape != (2, 1, 64, 64) or classification.shape != (2, 1):
            raise ValueError(f"Unexpected output from {model_name}")
        built.append(model_name)
    return built


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data", action="store_true")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    args = parser.parse_args()

    manifest = validate_splits(args.splits_dir)
    report = {
        "status": "ready",
        "folds": manifest["fold_id"].tolist(),
        "jobs_per_model_seed": 24,
        "jobs_per_seed_all_models": 96,
        "cuda_available": torch.cuda.is_available(),
    }
    if args.raw_data:
        report["raw_data_files_indexed"] = validate_raw_data(
            args.data_dir, args.splits_dir
        )
    if args.models:
        report["models_built"] = build_models()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
