import numpy as np
import pandas as pd
from PIL import Image

from src.data import BUSBRADataset, apply_train_augmentation, resize_and_pad
from scripts.make_splits import add_nested_mask_subsets, validate_fold


def test_resize_and_pad_preserves_square_output():
    image = np.ones((10, 20), dtype=np.uint8) * 100
    resized = resize_and_pad(image, image_size=32, is_mask=False)
    assert resized.shape == (32, 32)


def test_image_and_mask_receive_same_augmentation():
    image = np.zeros((8, 8), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    image[1:4, 2:6] = 1
    mask[1:4, 2:6] = 1

    rng = np.random.default_rng(123)
    augmented_image, augmented_mask = apply_train_augmentation(image, mask, rng)
    assert np.array_equal(augmented_image, augmented_mask)


def test_fold_validation_accepts_separated_patients():
    rows = []
    for i in range(8):
        rows.append({
            "case_id": f"source-{i}",
            "scanner": "source",
            "label": i % 2,
            "image_name": f"source-{i}.png",
            "split": "train" if i < 6 else "val"
        })
    for i in range(4):
        rows.append({
            "case_id": f"target-{i}",
            "scanner": "target",
            "label": i % 2,
            "image_name": f"target-{i}.png",
            "split": "test"
        })

    fold_data = add_nested_mask_subsets(pd.DataFrame(rows), seed=123)
    validate_fold(fold_data, target_scanner="target")


def test_dataset_skips_unavailable_mask_files(tmp_path):
    image = np.ones((8, 8), dtype=np.uint8) * 100
    Image.fromarray(image).save(tmp_path / "bus_0001.png")
    data = pd.DataFrame([{
        "case_id": "1",
        "scanner": "scanner",
        "label": 0,
        "image_name": "bus_0001.png",
        "mask_0": False
    }])

    dataset = BUSBRADataset(
        data,
        data_dir=tmp_path,
        image_size=8,
        train=True,
        mask_level=0,
        mask_mode="available"
    )
    example = dataset[0]

    assert not example["has_mask"]
    assert example["mask"].sum() == 0
