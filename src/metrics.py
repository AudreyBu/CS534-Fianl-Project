import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score


def patient_classification_metrics(predictions, threshold=0.5):
    """Aggregate image probabilities by patient and calculate diagnosis metrics."""
    patient_predictions = (
        predictions.groupby(["case_id", "scanner"], as_index=False)
        .agg(label=("label", "first"), probability=("probability", "mean"))
    )
    patient_predictions["prediction"] = (
        patient_predictions["probability"] >= threshold
    ).astype(int)

    y_true = patient_predictions["label"].to_numpy()
    y_prob = patient_predictions["probability"].to_numpy()
    y_pred = patient_predictions["prediction"].to_numpy()

    if len(np.unique(y_true)) == 2:
        auroc = roc_auc_score(y_true, y_prob)
    else:
        auroc = np.nan

    metrics = {
        "AUROC": float(auroc),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Patients": int(len(patient_predictions))
    }
    return metrics, patient_predictions


def dice_iou(pred_mask, true_mask):
    """Calculate Dice and IoU for two binary masks."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    true_mask = np.asarray(true_mask, dtype=bool)
    intersection = np.logical_and(pred_mask, true_mask).sum()
    pred_area = pred_mask.sum()
    true_area = true_mask.sum()
    union = np.logical_or(pred_mask, true_mask).sum()

    if pred_area + true_area == 0:
        dice = 1.0
    else:
        dice = 2.0 * intersection / (pred_area + true_area)

    if union == 0:
        iou = 1.0
    else:
        iou = intersection / union
    return float(dice), float(iou)


def hausdorff_95(pred_mask, true_mask):
    """Calculate the symmetric 95th-percentile Hausdorff distance in pixels."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    true_mask = np.asarray(true_mask, dtype=bool)

    if not pred_mask.any() and not true_mask.any():
        return 0.0
    if not pred_mask.any() or not true_mask.any():
        return float(np.hypot(*pred_mask.shape))

    pred_boundary = np.logical_xor(pred_mask, binary_erosion(pred_mask))
    true_boundary = np.logical_xor(true_mask, binary_erosion(true_mask))

    distance_to_true = distance_transform_edt(~true_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)
    distances = np.concatenate([
        distance_to_true[pred_boundary],
        distance_to_pred[true_boundary]
    ])
    return float(np.percentile(distances, 95))


def segmentation_metrics(pred_mask, true_mask):
    """Calculate overlap, lesion-size, and boundary metrics for one mask."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    true_mask = np.asarray(true_mask, dtype=bool)
    pred_area = float(pred_mask.sum())
    true_area = float(true_mask.sum())

    dice, iou = dice_iou(pred_mask, true_mask)
    if true_area == 0:
        area_ratio = np.nan if pred_area > 0 else 1.0
        signed_area_error = np.nan if pred_area > 0 else 0.0
        absolute_area_error = np.nan if pred_area > 0 else 0.0
    else:
        area_ratio = pred_area / true_area
        signed_area_error = (pred_area - true_area) / true_area
        absolute_area_error = abs(pred_area - true_area) / true_area

    return {
        "Dice": dice,
        "IoU": iou,
        "Area Ratio": float(area_ratio),
        "Signed Relative Area Error": float(signed_area_error),
        "Absolute Relative Area Error": float(absolute_area_error),
        "HD95": hausdorff_95(pred_mask, true_mask),
        "Predicted Area": int(pred_area),
        "True Area": int(true_area)
    }


def summarize_segmentation(segmentation_rows):
    """Average image-level segmentation metrics, retaining the image count."""
    data = pd.DataFrame(segmentation_rows)
    metric_names = [
        "Dice",
        "IoU",
        "Area Ratio",
        "Signed Relative Area Error",
        "Absolute Relative Area Error",
        "HD95"
    ]
    summary = {name: float(data[name].mean()) for name in metric_names}
    summary["Images"] = int(len(data))
    return summary, data
