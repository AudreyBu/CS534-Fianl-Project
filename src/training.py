from contextlib import nullcontext
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.metrics import patient_classification_metrics, segmentation_metrics


def set_seed(seed):
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dice_loss(logits, targets, smooth=1.0):
    """Calculate soft Dice loss for a batch of binary masks."""
    probabilities = torch.sigmoid(logits)
    probabilities = probabilities.flatten(1)
    targets = targets.flatten(1)

    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


def calculate_loss(class_logits, labels, seg_logits, masks, has_mask,
                   segmentation_weight=1.0):
    """Combine diagnosis loss with segmentation loss for available masks."""
    classification_loss = F.binary_cross_entropy_with_logits(
        class_logits.squeeze(1), labels
    )

    if has_mask.any():
        selected_logits = seg_logits[has_mask]
        selected_masks = masks[has_mask]
        bce = F.binary_cross_entropy_with_logits(selected_logits, selected_masks)
        segmentation_loss = 0.5 * bce + 0.5 * dice_loss(
            selected_logits, selected_masks
        )
    else:
        segmentation_loss = torch.zeros((), device=labels.device)

    total_loss = classification_loss + segmentation_weight * segmentation_loss
    return total_loss, classification_loss, segmentation_loss


def train_one_epoch(model, loader, optimizer, device, segmentation_weight=1.0,
                    use_amp=False, scaler=None):
    """Train one epoch and return mean total and component losses."""
    model.train()
    total_losses = []
    classification_losses = []
    segmentation_losses = []

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        labels = batch["label"].to(device)
        has_mask = batch["has_mask"].to(device)

        optimizer.zero_grad()
        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp else nullcontext()
        )
        with amp_context:
            seg_logits, class_logits = model(images)
            loss, class_loss, seg_loss = calculate_loss(
                class_logits,
                labels,
                seg_logits,
                masks,
                has_mask,
                segmentation_weight=segmentation_weight
            )

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_losses.append(loss.item())
        classification_losses.append(class_loss.item())
        segmentation_losses.append(seg_loss.item())

    return {
        "loss": float(np.mean(total_losses)),
        "classification_loss": float(np.mean(classification_losses)),
        "segmentation_loss": float(np.mean(segmentation_losses))
    }


def evaluate(model, loader, device, threshold=0.5, evaluate_masks=True):
    """Evaluate diagnosis predictions and optional segmentation predictions."""
    model.eval()
    classification_rows = []
    segmentation_rows = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            seg_logits, class_logits = model(images)
            class_probabilities = torch.sigmoid(class_logits.squeeze(1)).cpu().numpy()
            if evaluate_masks:
                seg_probabilities = torch.sigmoid(seg_logits).cpu().numpy()
                masks = batch["mask"].numpy()

            for i in range(len(class_probabilities)):
                classification_rows.append({
                    "case_id": batch["case_id"][i],
                    "scanner": batch["scanner"][i],
                    "image_name": batch["image_name"][i],
                    "label": int(batch["label"][i].item()),
                    "probability": float(class_probabilities[i])
                })

                if evaluate_masks and bool(batch["has_mask"][i]):
                    pred_mask = seg_probabilities[i, 0] >= threshold
                    true_mask = masks[i, 0] >= 0.5
                    row = segmentation_metrics(pred_mask, true_mask)
                    row.update({
                        "case_id": batch["case_id"][i],
                        "scanner": batch["scanner"][i],
                        "image_name": batch["image_name"][i]
                    })
                    segmentation_rows.append(row)

    predictions = pd.DataFrame(classification_rows)
    diagnosis_metrics, patient_predictions = patient_classification_metrics(
        predictions, threshold=threshold
    )
    return diagnosis_metrics, patient_predictions, segmentation_rows
