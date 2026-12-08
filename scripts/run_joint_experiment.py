import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Add project root to Python module search path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import BUSBRADataset, MASK_LEVELS
from src.metrics import summarize_segmentation
from src.training import evaluate, set_seed, train_one_epoch


MODELS = ["deeplabv3plus_fusion", "unetplusplus_fusion"]
MASK_RUN_ORDER = [0, 100, 25, 10, 50, 75]


def seed_worker(worker_id):
    """Seed NumPy inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)


def resolve_array_experiment(array_index, manifest_path):
    """Map a zero-based array index to fold and mask level."""
    manifest = pd.read_csv(manifest_path)
    experiments = []
    for mask_level in MASK_RUN_ORDER:
        for fold_id in manifest["fold_id"]:
            experiments.append((fold_id, mask_level))

    if array_index < 0 or array_index >= len(experiments):
        raise ValueError(
            f"array_index must be between 0 and {len(experiments) - 1}"
        )
    return experiments[array_index]


def make_loader(dataset, batch_size, shuffle, num_workers, seed):
    """Create a reproducible DataLoader."""
    generator = torch.Generator().manual_seed(seed)
    drop_last = bool(shuffle and len(dataset) % batch_size == 1)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0
    )


def save_json(path, values):
    """Save a dictionary as readable JSON."""
    path.write_text(json.dumps(values, indent=2, allow_nan=True))


def make_grad_scaler(use_amp):
    """Create a CUDA gradient scaler across supported PyTorch versions."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def completed_run_matches(run_dir, args):
    """Check whether a completed run used the requested training settings."""
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return False
    config = json.loads(config_path.read_text())
    requested = {
        "model": args.model,
        "mask_level": args.mask_level,
        "seed": args.seed,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "segmentation_weight": args.segmentation_weight,
        "dropout": args.dropout,
        "threshold": args.threshold,
        "encoder_weights": args.encoder_weights,
        "amp": args.amp,
        "validation_only": args.validation_only
    }
    return all(config.get(key) == value for key, value in requested.items())


def run_experiment(args):
    """Train one model/mask/fold experiment and evaluate the target scanner."""
    from src.models import get_model_encoder, make_model

    set_seed(args.seed)

    fold_dir = args.splits_dir / args.fold_id
    split_path = fold_dir / "split.csv"
    normalization_path = fold_dir / "normalization.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    if not normalization_path.exists():
        raise FileNotFoundError(
            f"Normalization file not found: {normalization_path}. "
            "Run scripts/make_splits.py without --skip-normalization."
        )

    run_dir = (
        args.results_dir / args.model / args.fold_id /
        f"mask_{args.mask_level}" / f"seed_{args.seed}"
    )
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not args.overwrite:
        if completed_run_matches(run_dir, args):
            print(f"Matching completed run already exists: {summary_path}")
            return
        raise ValueError(
            f"A completed run with different settings exists at {run_dir}. "
            "Inspect it, then rerun with --overwrite if it may be replaced."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(split_path, dtype={"case_id": str})
    train_data = data[data["split"] == "train"].copy()
    val_data = data[data["split"] == "val"].copy()
    test_data = data[data["split"] == "test"].copy()
    target_scanners = test_data["scanner"].unique()
    if len(target_scanners) != 1:
        raise ValueError(
            f"Expected one target scanner, found {target_scanners.tolist()}"
        )

    normalization = json.loads(normalization_path.read_text())
    mean = normalization["mean"]
    std = normalization["std"]

    train_dataset = BUSBRADataset(
        train_data,
        data_dir=args.data_dir,
        image_size=args.image_size,
        mean=mean,
        std=std,
        mask_level=args.mask_level,
        train=True,
        seed=args.seed,
        mask_mode="available"
    )
    val_dataset = BUSBRADataset(
        val_data,
        data_dir=args.data_dir,
        image_size=args.image_size,
        mean=mean,
        std=std,
        train=False,
        mask_mode="none"
    )
    if args.validation_only:
        test_dataset = None
    else:
        test_dataset = BUSBRADataset(
            test_data,
            data_dir=args.data_dir,
            image_size=args.image_size,
            mean=mean,
            std=std,
            train=False,
            mask_mode="all" if args.mask_level > 0 else "none"
        )

    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers, args.seed
    )
    val_loader = make_loader(
        val_dataset, args.batch_size, False, args.num_workers, args.seed
    )
    if test_dataset is None:
        test_loader = None
    else:
        test_loader = make_loader(
            test_dataset, args.batch_size, False, args.num_workers, args.seed
        )
    if train_loader.drop_last:
        print(
            "Dropping the singleton final training batch because BatchNorm "
            "requires at least two values per channel."
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable to PyTorch. Check the "
            "server PyTorch build and Slurm GPU allocation."
        )
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Using device {device}; mixed precision: {use_amp}", flush=True)

    encoder_name = get_model_encoder(args.model)
    model = make_model(
        args.model,
        encoder_weights=args.encoder_weights,
        dropout=args.dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = make_grad_scaler(use_amp)

    config = vars(args).copy()
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in config.items()}
    config.update({
        "model": args.model,
        "encoder": encoder_name,
        "target_scanner": str(target_scanners[0]),
        "normalization_mean": mean,
        "normalization_std": std,
        "device_used": str(device),
        "amp_used": use_amp,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        )
    })
    save_json(run_dir / "config.json", config)

    history = []
    best_score = -np.inf
    patience_score = -np.inf
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = run_dir / "best_model.pt"
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            segmentation_weight=args.segmentation_weight,
            use_amp=use_amp,
            scaler=scaler
        )
        train_seconds = time.time() - epoch_start
        validation_start = time.time()
        val_metrics, _, _ = evaluate(
            model,
            val_loader,
            device,
            threshold=args.threshold,
            evaluate_masks=False
        )
        validation_seconds = time.time() - validation_start
        score = val_metrics["AUROC"]
        if np.isnan(score):
            raise ValueError(
                "Source-validation patient AUROC is undefined. Check that "
                "the validation split contains both diagnosis classes."
            )

        row = {
            "epoch": epoch,
            **train_metrics,
            "val_AUROC": val_metrics["AUROC"],
            "val_F1": val_metrics["F1"],
            "val_Accuracy": val_metrics["Accuracy"],
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "epoch_seconds": time.time() - epoch_start
        }
        history.append(row)
        print(
            f"Epoch {epoch}: loss {train_metrics['loss']:.4f}, "
            f"val AUROC {val_metrics['AUROC']:.4f}, "
            f"val F1 {val_metrics['F1']:.4f}, "
            f"train {train_seconds:.1f}s, val {validation_seconds:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

        if score > patience_score + args.min_delta:
            patience_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after epoch {epoch}")
            break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    val_metrics, val_predictions, _ = evaluate(
        model,
        val_loader,
        device,
        threshold=args.threshold,
        evaluate_masks=False
    )
    val_predictions.to_csv(run_dir / "val_patient_predictions.csv", index=False)

    if args.validation_only:
        test_metrics = {}
        segmentation_rows = []
    else:
        test_metrics, test_predictions, segmentation_rows = evaluate(
            model,
            test_loader,
            device,
            threshold=args.threshold,
            evaluate_masks=args.mask_level > 0
        )
        test_predictions.to_csv(
            run_dir / "test_patient_predictions.csv", index=False
        )

    if segmentation_rows:
        segmentation_summary, segmentation_data = summarize_segmentation(
            segmentation_rows
        )
        segmentation_data.to_csv(
            run_dir / "test_segmentation_metrics.csv", index=False
        )
    else:
        segmentation_summary = {}

    elapsed_minutes = (time.time() - start_time) / 60
    summary = {
        "model": args.model,
        "encoder": encoder_name,
        "fold_id": args.fold_id,
        "target_scanner": str(target_scanners[0]),
        "mask_level": args.mask_level,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "elapsed_minutes": elapsed_minutes,
        "validation_only": args.validation_only,
        "validation": val_metrics,
        "test_classification": test_metrics,
        "test_segmentation": segmentation_summary
    }
    save_json(summary_path, summary)
    print(f"Run summary saved to {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one BUS-BRA model/fold/mask experiment."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--fold-id", type=str)
    parser.add_argument("--mask-level", type=int, choices=MASK_LEVELS)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--segmentation-weight", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--encoder-weights", choices=["imagenet", "none"], default="imagenet"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.array_index is not None:
        manifest_path = args.splits_dir / "manifest.csv"
        args.fold_id, args.mask_level = resolve_array_experiment(
            args.array_index, manifest_path
        )

    missing = [name for name in ("fold_id", "mask_level")
               if getattr(args, name) is None]
    if missing:
        raise ValueError(
            f"Provide --array-index or explicit values for: {', '.join(missing)}"
        )
    if args.model.startswith("deeplabv3plus") and args.batch_size < 2:
        raise ValueError(
            "DeepLabV3+ requires --batch-size of at least 2 during training "
            "because its ASPP pooling branch uses BatchNorm."
        )
    run_experiment(args)


if __name__ == "__main__":
    main()
