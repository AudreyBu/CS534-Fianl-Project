import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data import MASK_LEVELS, compute_mean_std, load_metadata


def safe_name(value):
    """Convert a scanner name to a stable folder-safe identifier."""
    value = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return value.strip("_")


def validate_patient_metadata(data):
    """Check that every patient has one scanner and one diagnosis."""
    patient_summary = data.groupby("case_id").agg(
        scanners=("scanner", "nunique"),
        diagnoses=("label", "nunique")
    )
    invalid = patient_summary[
        (patient_summary["scanners"] != 1) |
        (patient_summary["diagnoses"] != 1)
    ]
    if not invalid.empty:
        raise ValueError(
            f"Found {len(invalid)} patients with multiple scanners or diagnoses: "
            f"{invalid.index.to_list()[:10]}"
        )


def split_source_patients(patient_data, val_size=0.2, seed=123):
    """Create a reproducible validation split within scanner-diagnosis groups."""
    rng = np.random.default_rng(seed)
    train_cases = []
    val_cases = []

    for _, group in patient_data.groupby(["scanner", "label"], sort=True):
        cases = group["case_id"].to_numpy().copy()
        rng.shuffle(cases)

        if len(cases) <= 1:
            n_val = 0
        else:
            n_val = int(round(len(cases) * val_size))
            n_val = min(max(n_val, 1), len(cases) - 1)

        val_cases.extend(cases[:n_val])
        train_cases.extend(cases[n_val:])

    return set(train_cases), set(val_cases)


def add_nested_mask_subsets(fold_data, seed=123):
    """Add patient-level, nested mask availability columns to a fold."""
    fold_data = fold_data.copy()
    train_patients = (
        fold_data[fold_data["split"] == "train"]
        [["case_id", "scanner", "label"]]
        .drop_duplicates()
    )

    rng = np.random.default_rng(seed)
    selected_by_level = {level: set() for level in MASK_LEVELS}

    for _, group in train_patients.groupby(["scanner", "label"], sort=True):
        cases = group["case_id"].to_numpy().copy()
        rng.shuffle(cases)

        for level in MASK_LEVELS:
            if level == 0:
                n_selected = 0
            elif level == 100:
                n_selected = len(cases)
            else:
                n_selected = int(round(len(cases) * level / 100))
            selected_by_level[level].update(cases[:n_selected])

    for level in MASK_LEVELS:
        fold_data[f"mask_{level}"] = (
            (fold_data["split"] == "train") &
            fold_data["case_id"].isin(selected_by_level[level])
        )

    return fold_data


def summarize_fold(fold_data, target_scanner):
    """Create split and mask-count summaries for one target scanner."""
    split_summary = (
        fold_data.groupby(["split", "scanner", "label"])
        .agg(Images=("image_name", "size"), Patients=("case_id", "nunique"))
        .reset_index()
    )

    train_data = fold_data[fold_data["split"] == "train"]
    mask_summary = []
    n_train_patients = train_data["case_id"].nunique()
    for level in MASK_LEVELS:
        n_masked = train_data.loc[train_data[f"mask_{level}"], "case_id"].nunique()
        mask_summary.append({
            "target_scanner": target_scanner,
            "mask_level": level,
            "masked_patients": n_masked,
            "training_patients": n_train_patients,
            "actual_percent": 100 * n_masked / n_train_patients
        })
    return split_summary, pd.DataFrame(mask_summary)


def validate_fold(fold_data, target_scanner):
    """Check scanner separation, patient separation, and nested mask subsets."""
    target_splits = set(
        fold_data.loc[fold_data["scanner"] == target_scanner, "split"]
    )
    if target_splits != {"test"}:
        raise ValueError(
            f"Target scanner {target_scanner} has non-test rows: {target_splits}"
        )

    source_test = fold_data[
        (fold_data["scanner"] != target_scanner) &
        (fold_data["split"] == "test")
    ]
    if not source_test.empty:
        raise ValueError("Source-scanner rows were assigned to the test split")

    cases_by_split = {
        split: set(group["case_id"])
        for split, group in fold_data.groupby("split")
    }
    split_names = list(cases_by_split)
    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            overlap = cases_by_split[first] & cases_by_split[second]
            if overlap:
                raise ValueError(
                    f"Patient leakage between {first} and {second}: "
                    f"{sorted(overlap)[:10]}"
                )

    previous = set()
    for level in MASK_LEVELS:
        selected = set(
            fold_data.loc[fold_data[f"mask_{level}"], "case_id"]
        )
        if not previous.issubset(selected):
            raise ValueError(f"Mask subset {level}% is not nested")
        previous = selected

        invalid_split = fold_data[
            fold_data[f"mask_{level}"] & (fold_data["split"] != "train")
        ]
        if not invalid_split.empty:
            raise ValueError(f"Mask subset {level}% includes non-training rows")


def make_splits(data, data_dir, output_dir, val_size=0.2, seed=123,
                image_size=224, compute_normalization=True):
    """Write one split file and normalization file per held-out scanner."""
    validate_patient_metadata(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    scanners = sorted(data["scanner"].unique())
    manifest_rows = []
    all_mask_summaries = []

    for fold_number, target_scanner in enumerate(scanners):
        fold_id = f"fold_{fold_number}_{safe_name(target_scanner)}"
        fold_dir = output_dir / fold_id
        fold_dir.mkdir(parents=True, exist_ok=True)

        source_data = data[data["scanner"] != target_scanner]
        patient_data = source_data[
            ["case_id", "scanner", "label"]
        ].drop_duplicates()
        train_cases, val_cases = split_source_patients(
            patient_data,
            val_size=val_size,
            seed=seed + fold_number
        )

        fold_data = data.copy()
        fold_data["split"] = "test"
        fold_data.loc[fold_data["case_id"].isin(train_cases), "split"] = "train"
        fold_data.loc[fold_data["case_id"].isin(val_cases), "split"] = "val"

        source_test = fold_data[
            (fold_data["scanner"] != target_scanner) &
            (fold_data["split"] == "test")
        ]
        if not source_test.empty:
            raise ValueError(
                f"{fold_id} has source patients that were not assigned train/val"
            )

        fold_data = add_nested_mask_subsets(
            fold_data, seed=seed + 1000 + fold_number
        )
        validate_fold(fold_data, target_scanner)
        fold_path = fold_dir / "split.csv"
        fold_data.to_csv(fold_path, index=False)

        split_summary, mask_summary = summarize_fold(fold_data, target_scanner)
        split_summary.to_csv(fold_dir / "split_summary.csv", index=False)
        mask_summary.to_csv(fold_dir / "mask_summary.csv", index=False)
        all_mask_summaries.append(mask_summary)

        normalization_path = fold_dir / "normalization.json"
        if compute_normalization:
            train_data = fold_data[fold_data["split"] == "train"]
            mean, std = compute_mean_std(
                train_data, data_dir=data_dir, image_size=image_size
            )
            normalization_path.write_text(json.dumps({
                "mean": mean,
                "std": std,
                "image_size": image_size,
                "source": "source training images only"
            }, indent=2))

        manifest_rows.append({
            "fold_index": fold_number,
            "fold_id": fold_id,
            "target_scanner": target_scanner,
            "split_path": str(fold_path),
            "normalization_path": str(normalization_path)
        })
        print(f"Saved {fold_id}: target scanner = {target_scanner}")

    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False)
    pd.concat(all_mask_summaries, ignore_index=True).to_csv(
        output_dir / "mask_summary_all_folds.csv", index=False
    )
    print(f"Split manifest saved to {output_dir / 'manifest.csv'}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create leave-one-scanner-out splits and nested mask subsets."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--metadata-path", type=Path, default=Path("data/raw/bus_data.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--skip-normalization", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_metadata(args.metadata_path)
    make_splits(
        data,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        val_size=args.val_size,
        seed=args.seed,
        image_size=args.image_size,
        compute_normalization=not args.skip_normalization
    )


if __name__ == "__main__":
    main()
