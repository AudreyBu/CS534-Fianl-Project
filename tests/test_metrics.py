import numpy as np
import pandas as pd

from src.metrics import patient_classification_metrics, segmentation_metrics


def test_patient_probabilities_are_averaged():
    predictions = pd.DataFrame([
        {"case_id": "1", "scanner": "A", "label": 1, "probability": 0.4},
        {"case_id": "1", "scanner": "A", "label": 1, "probability": 0.8},
        {"case_id": "2", "scanner": "A", "label": 0, "probability": 0.2}
    ])
    metrics, patients = patient_classification_metrics(predictions)

    case_one = patients[patients["case_id"] == "1"].iloc[0]
    assert np.isclose(case_one["probability"], 0.6)
    assert metrics["Accuracy"] == 1.0
    assert metrics["Sensitivity"] == 1.0


def test_sensitivity_measures_malignant_patient_recall():
    predictions = pd.DataFrame([
        {"case_id": "1", "scanner": "A", "label": 1, "probability": 0.8},
        {"case_id": "2", "scanner": "A", "label": 1, "probability": 0.3},
        {"case_id": "3", "scanner": "A", "label": 0, "probability": 0.2}
    ])
    metrics, _ = patient_classification_metrics(predictions)

    assert metrics["Sensitivity"] == 0.5


def test_size_error_preserves_direction():
    true_mask = np.zeros((10, 10), dtype=bool)
    pred_mask = np.zeros((10, 10), dtype=bool)
    true_mask[2:6, 2:6] = True
    pred_mask[2:8, 2:6] = True

    metrics = segmentation_metrics(pred_mask, true_mask)
    assert metrics["Area Ratio"] == 1.5
    assert metrics["Signed Relative Area Error"] == 0.5
    assert metrics["Absolute Relative Area Error"] == 0.5


def test_perfect_masks_have_perfect_overlap_and_zero_distance():
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 4:10] = True
    metrics = segmentation_metrics(mask, mask)

    assert metrics["Dice"] == 1.0
    assert metrics["IoU"] == 1.0
    assert metrics["HD95"] == 0.0
