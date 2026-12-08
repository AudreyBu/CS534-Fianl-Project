"""Train one frozen segmenter, then train its separate image/ROI classifier."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_joint_experiment import make_grad_scaler, make_loader, save_json
from src.data import BUSBRADataset, MASK_LEVELS
from src.frozen_sequential import (
    FrozenSequentialPipeline,
    SEQUENTIAL_MODELS,
    SequentialImageClassifier,
    build_segmenter,
)
from src.metrics import segmentation_metrics, summarize_segmentation
from src.models import get_model_encoder
from src.training import dice_loss, evaluate, set_seed


def available_mask_rows(data, mask_level):
    """Return only source-training rows permitted at this mask level."""
    column = f"mask_{mask_level}"
    if column not in data.columns:
        raise KeyError(f"Split file is missing {column}")

    def is_available(value):
        if pd.isna(value):
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    return data[data[column].map(is_available)].copy()


def segmentation_loss(logits, masks):
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    return 0.5 * bce + 0.5 * dice_loss(logits, masks)


def train_segmenter_epoch(model, loader, optimizer, device, use_amp, scaler):
    model.train()
    losses = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp else nullcontext()
        )
        with amp_context:
            loss = segmentation_loss(model(images), masks)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate_segmenter(model, loader, device, threshold=0.5):
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            probabilities = torch.sigmoid(model(images)).cpu().numpy()
            masks = batch["mask"].numpy()
            for index in range(len(images)):
                row = segmentation_metrics(
                    probabilities[index, 0] >= threshold,
                    masks[index, 0] >= 0.5
                )
                row.update({
                    "case_id": batch["case_id"][index],
                    "scanner": batch["scanner"][index],
                    "image_name": batch["image_name"][index],
                })
                rows.append(row)
    summary, table = summarize_segmentation(rows)
    return summary, table


def train_classifier_epoch(pipeline, loader, optimizer, device, use_amp, scaler):
    pipeline.train()
    losses = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp else nullcontext()
        )
        with amp_context:
            _, logits = pipeline(images)
            loss = F.binary_cross_entropy_with_logits(
                logits.squeeze(1), labels
            )
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def load_state(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def fit_segmenter(args, segmenter, train_loader, val_loader, device, run_dir,
                  use_amp):
    optimizer = torch.optim.Adam(
        segmenter.parameters(), lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scaler = make_grad_scaler(use_amp)
    checkpoint = run_dir / "best_segmenter.pt"
    history = []
    best_dice = -np.inf
    patience_score = -np.inf
    epochs_without_improvement = 0
    best_epoch = -1

    for epoch in range(args.segmentation_epochs):
        start = time.time()
        loss = train_segmenter_epoch(
            segmenter, train_loader, optimizer, device, use_amp, scaler
        )
        validation, _ = evaluate_segmenter(
            segmenter, val_loader, device, args.threshold
        )
        score = validation["Dice"]
        history.append({
            "epoch": epoch,
            "loss": loss,
            "val_Dice": score,
            "val_IoU": validation["IoU"],
            "epoch_seconds": time.time() - start,
        })
        print(
            f"Segmenter epoch {epoch}: loss {loss:.4f}, "
            f"val Dice {score:.4f}", flush=True
        )
        if score > best_dice:
            best_dice = score
            best_epoch = epoch
            torch.save(segmenter.state_dict(), checkpoint)
        if score > patience_score + args.min_delta:
            patience_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience:
            print(f"Segmenter early stopping after epoch {epoch}")
            break

    pd.DataFrame(history).to_csv(
        run_dir / "segmentation_history.csv", index=False
    )
    segmenter.load_state_dict(load_state(checkpoint, device))
    validation, validation_rows = evaluate_segmenter(
        segmenter, val_loader, device, args.threshold
    )
    validation_rows.to_csv(
        run_dir / "val_segmentation_metrics.csv", index=False
    )
    return best_epoch, validation


def fit_classifier(args, pipeline, train_loader, val_loader, device, run_dir,
                   use_amp):
    optimizer = torch.optim.Adam(
        pipeline.classifier.parameters(), lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scaler = make_grad_scaler(use_amp)
    checkpoint = run_dir / "best_classifier.pt"
    history = []
    best_auroc = -np.inf
    patience_score = -np.inf
    epochs_without_improvement = 0
    best_epoch = -1

    for epoch in range(args.classification_epochs):
        start = time.time()
        loss = train_classifier_epoch(
            pipeline, train_loader, optimizer, device, use_amp, scaler
        )
        validation, _, _ = evaluate(
            pipeline, val_loader, device,
            threshold=args.threshold, evaluate_masks=False
        )
        score = validation["AUROC"]
        if np.isnan(score):
            raise ValueError("Source-validation AUROC is undefined.")
        history.append({
            "epoch": epoch,
            "loss": loss,
            "val_AUROC": score,
            "val_F1": validation["F1"],
            "val_Accuracy": validation["Accuracy"],
            "epoch_seconds": time.time() - start,
        })
        print(
            f"Classifier epoch {epoch}: loss {loss:.4f}, "
            f"val AUROC {score:.4f}", flush=True
        )
        if score > best_auroc:
            best_auroc = score
            best_epoch = epoch
            torch.save(pipeline.classifier.state_dict(), checkpoint)
        if score > patience_score + args.min_delta:
            patience_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience:
            print(f"Classifier early stopping after epoch {epoch}")
            break

    pd.DataFrame(history).to_csv(
        run_dir / "classification_history.csv", index=False
    )
    pipeline.classifier.load_state_dict(load_state(checkpoint, device))
    validation, predictions, _ = evaluate(
        pipeline, val_loader, device,
        threshold=args.threshold, evaluate_masks=False
    )
    predictions.to_csv(
        run_dir / "val_patient_predictions.csv", index=False
    )
    return best_epoch, validation


def run_experiment(args):
    set_seed(args.seed)
    split_path = args.splits_dir / args.fold_id / "split.csv"
    normalization_path = (
        args.splits_dir / args.fold_id / "normalization.json"
    )
    if not split_path.exists() or not normalization_path.exists():
        raise FileNotFoundError(f"Missing split files for {args.fold_id}")

    run_dir = (
        args.results_dir / args.model / args.fold_id /
        f"mask_{args.mask_level}" / f"seed_{args.seed}"
    )
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not args.overwrite:
        completed = json.loads(summary_path.read_text())
        if completed.get("pipeline") == "frozen_two_stage":
            print(f"Completed frozen run already exists: {summary_path}")
            return
        raise ValueError(
            f"A non-frozen sequential result exists at {run_dir}. "
            "Use --overwrite only if it may be replaced."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(split_path, dtype={"case_id": str})
    train_data = data[data["split"] == "train"].copy()
    val_data = data[data["split"] == "val"].copy()
    test_data = data[data["split"] == "test"].copy()
    target_scanners = test_data["scanner"].unique()
    if len(target_scanners) != 1:
        raise ValueError("Expected exactly one target scanner.")
    normalization = json.loads(normalization_path.read_text())
    dataset_options = {
        "data_dir": args.data_dir,
        "image_size": args.image_size,
        "mean": normalization["mean"],
        "std": normalization["std"],
    }

    classifier_train = BUSBRADataset(
        train_data, train=True, seed=args.seed, mask_mode="none",
        **dataset_options
    )
    classifier_val = BUSBRADataset(
        val_data, train=False, mask_mode="none", **dataset_options
    )
    test_dataset = BUSBRADataset(
        test_data, train=False,
        mask_mode="all" if args.mask_level > 0 else "none",
        **dataset_options
    )
    classifier_train_loader = make_loader(
        classifier_train, args.batch_size, True, args.num_workers, args.seed
    )
    classifier_val_loader = make_loader(
        classifier_val, args.batch_size, False, args.num_workers, args.seed
    )
    test_loader = make_loader(
        test_dataset, args.batch_size, False, args.num_workers, args.seed
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Using device {device}; mixed precision: {use_amp}", flush=True)
    start_time = time.time()

    segmenter = None
    segmentation_best_epoch = None
    segmentation_validation = {}
    if args.mask_level > 0:
        permitted_data = available_mask_rows(train_data, args.mask_level)
        if len(permitted_data) < 2 and args.model.startswith("deeplabv3plus"):
            raise ValueError("DeepLabV3+ needs at least two masked images.")
        segmenter_train = BUSBRADataset(
            permitted_data, train=True, seed=args.seed,
            mask_level=args.mask_level, mask_mode="available",
            **dataset_options
        )
        segmenter_val = BUSBRADataset(
            val_data, train=False, mask_mode="all", **dataset_options
        )
        segmenter_train_loader = make_loader(
            segmenter_train, args.batch_size, True,
            args.num_workers, args.seed
        )
        segmenter_val_loader = make_loader(
            segmenter_val, args.batch_size, False,
            args.num_workers, args.seed
        )
        segmenter = build_segmenter(
            args.model, args.encoder_weights
        ).to(device)
        segmentation_best_epoch, segmentation_validation = fit_segmenter(
            args, segmenter, segmenter_train_loader, segmenter_val_loader,
            device, run_dir, use_amp
        )
        segmenter.eval().requires_grad_(False)

    input_channels = 1 if segmenter is None else 2
    classifier = SequentialImageClassifier(
        input_channels=input_channels, dropout=args.dropout
    ).to(device)
    pipeline = FrozenSequentialPipeline(
        classifier=classifier, segmenter=segmenter
    ).to(device)
    classification_best_epoch, classification_validation = fit_classifier(
        args, pipeline, classifier_train_loader, classifier_val_loader,
        device, run_dir, use_amp
    )

    test_classification, test_predictions, segmentation_rows = evaluate(
        pipeline, test_loader, device,
        threshold=args.threshold, evaluate_masks=args.mask_level > 0
    )
    test_predictions.to_csv(
        run_dir / "test_patient_predictions.csv", index=False
    )
    if segmentation_rows:
        test_segmentation, segmentation_table = summarize_segmentation(
            segmentation_rows
        )
        segmentation_table.to_csv(
            run_dir / "test_segmentation_metrics.csv", index=False
        )
    else:
        test_segmentation = {}

    encoder_name = get_model_encoder(args.model)
    config = vars(args).copy()
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.items()
    }
    config.update({
        "pipeline": "frozen_two_stage",
        "encoder": encoder_name,
        "classifier_channels": [32, 64, 128, 256],
        "classifier_input_channels": input_channels,
        "classifier_inputs": (
            "image_only" if input_channels == 1
            else "full_image_and_image_times_soft_mask"
        ),
        "device_used": str(device),
        "amp_used": use_amp,
        "target_scanner": str(target_scanners[0]),
        "permitted_segmentation_train_images": (
            0 if args.mask_level == 0 else len(permitted_data)
        ),
    })
    save_json(run_dir / "config.json", config)
    summary = {
        "model": args.model,
        "encoder": encoder_name,
        "pipeline": "frozen_two_stage",
        "fold_id": args.fold_id,
        "target_scanner": str(target_scanners[0]),
        "mask_level": args.mask_level,
        "seed": args.seed,
        "best_epoch": classification_best_epoch,
        "segmentation_best_epoch": segmentation_best_epoch,
        "elapsed_minutes": (time.time() - start_time) / 60,
        "segmentation_validation": segmentation_validation,
        "validation": classification_validation,
        "test_classification": test_classification,
        "test_segmentation": test_segmentation,
    }
    save_json(summary_path, summary)
    print(f"Run summary saved to {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SEQUENTIAL_MODELS, required=True)
    parser.add_argument("--fold-id", required=True)
    parser.add_argument("--mask-level", type=int, choices=MASK_LEVELS, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segmentation-epochs", type=int, default=100)
    parser.add_argument("--classification-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--encoder-weights", choices=("imagenet", "none"), default="imagenet"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
