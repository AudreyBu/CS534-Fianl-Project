import json

from scripts.aggregate_results import completion_table, load_results


def test_loader_keeps_existing_result_layout(tmp_path):
    folder = (
        tmp_path / "unetplusplus_fusion" / "fold_0" / "mask_25" / "seed_456"
    )
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({
        "model": "unetplusplus_fusion",
        "encoder": "resnet50",
        "fold_id": "fold_0",
        "target_scanner": "scanner",
        "mask_level": 25,
        "seed": 456,
        "best_epoch": 3,
        "elapsed_minutes": 1.0,
        "test_classification": {
            "AUROC": 0.8, "F1": 0.7, "Sensitivity": 0.6,
            "Accuracy": 0.75, "Patients": 20,
        },
        "test_segmentation": {
            "Dice": 0.7, "IoU": 0.6, "Absolute Relative Area Error": 0.2,
            "HD95": 10.0, "Images": 30,
        },
    }))
    results = load_results(tmp_path, ["unetplusplus_fusion"])
    completion = completion_table(results)
    assert len(results) == 1
    assert completion.iloc[0]["Expected Runs"] == 24
    assert not completion.iloc[0]["Complete"]
