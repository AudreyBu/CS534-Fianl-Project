from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


MASK_LEVELS = [0, 10, 25, 50, 75, 100]


def find_column(df, candidates):
    """Return the first DataFrame column matching a candidate name."""
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise KeyError(
        f"None of {candidates} were found. Available columns: {df.columns.to_list()}"
    )


def load_metadata(metadata_path):
    """Load BUS-BRA metadata and rename required columns consistently."""
    raw_data = pd.read_csv(metadata_path)

    case_col = find_column(
        raw_data, ["Case", "case_id", "patient_id", "patient"]
    )
    scanner_col = find_column(
        raw_data, ["Scanner", "scanner_name", "scanner_type", "device"]
    )
    diagnosis_col = find_column(
        raw_data, ["Diagnosis", "diagnosis_label", "Pathology", "label"]
    )
    image_col = find_column(
        raw_data,
        ["Image", "image_name", "image_id", "filename", "file_name", "ID"]
    )

    data = raw_data.rename(columns={
        case_col: "case_id",
        scanner_col: "scanner",
        diagnosis_col: "diagnosis",
        image_col: "image_name"
    }).copy()

    data["case_id"] = data["case_id"].astype(str)
    data["scanner"] = data["scanner"].astype(str).str.strip()
    data["diagnosis"] = data["diagnosis"].astype(str).str.strip().str.lower()
    data["image_name"] = data["image_name"].astype(str)
    data["label"] = diagnosis_to_label(data["diagnosis"])

    return data


def diagnosis_to_label(diagnosis):
    """Convert benign/malignant diagnosis values to binary labels."""
    diagnosis = diagnosis.astype(str).str.strip().str.lower()
    label_map = {
        "benign": 0,
        "0": 0,
        "b": 0,
        "malignant": 1,
        "1": 1,
        "m": 1
    }
    unknown = sorted(set(diagnosis.unique()) - set(label_map))
    if unknown:
        raise ValueError(f"Unknown diagnosis values: {unknown}")
    return diagnosis.map(label_map).astype(int)


def build_file_index(data_dir):
    """Index image files by lowercase file name and stem."""
    file_index = {}
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
        for path in Path(data_dir).rglob(pattern):
            file_index[path.name.lower()] = path
            file_index[path.stem.lower()] = path
    return file_index


def resolve_image_mask_paths(image_name, file_index):
    """Resolve an ultrasound image and corresponding mask from the file index."""
    image_name = Path(str(image_name)).name
    image_stem = Path(image_name).stem
    image_path = file_index.get(image_name.lower(), file_index.get(image_stem.lower()))

    if image_path is None and not image_stem.lower().startswith("bus_"):
        image_path = file_index.get(f"bus_{image_stem}".lower())

    resolved_stem = image_path.stem if image_path is not None else image_stem
    mask_stem = resolved_stem.replace("bus_", "mask_", 1)
    mask_path = file_index.get(mask_stem.lower())

    return image_path, mask_path


def resize_and_pad(array, image_size, is_mask=False):
    """Resize an array without changing its aspect ratio, then pad it square."""
    image = Image.fromarray(array)
    width, height = image.size
    scale = image_size / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    if hasattr(Image, "Resampling"):
        nearest = Image.Resampling.NEAREST
        bilinear = Image.Resampling.BILINEAR
    else:
        nearest = Image.NEAREST
        bilinear = Image.BILINEAR
    resample = nearest if is_mask else bilinear
    image = image.resize((new_width, new_height), resample=resample)

    canvas = Image.new("L", (image_size, image_size), color=0)
    left = (image_size - new_width) // 2
    top = (image_size - new_height) // 2
    canvas.paste(image, (left, top))
    return np.asarray(canvas)


def apply_train_augmentation(image, mask, rng):
    """Apply the same random flips and 90-degree rotation to image and mask."""
    if rng.random() < 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)
    if rng.random() < 0.5:
        image = np.flipud(image)
        mask = np.flipud(mask)

    k = int(rng.integers(0, 4))
    image = np.rot90(image, k)
    mask = np.rot90(mask, k)
    return image.copy(), mask.copy()


class BUSBRADataset(Dataset):
    """BUS-BRA image dataset with paired masks and optional augmentation."""

    def __init__(self, data, data_dir, image_size=224, mean=0.5, std=0.25,
                 mask_level=100, train=False, seed=123, mask_mode="all"):
        self.data = data.reset_index(drop=True).copy()
        self.file_index = build_file_index(data_dir)
        self.image_size = image_size
        self.mean = float(mean)
        self.std = max(float(std), 1e-8)
        self.mask_level = int(mask_level)
        self.train = train
        self.seed = int(seed)
        if mask_mode not in {"available", "all", "none"}:
            raise ValueError("mask_mode must be 'available', 'all', or 'none'")
        self.mask_mode = mask_mode

        if self.train and f"mask_{self.mask_level}" not in self.data.columns:
            raise KeyError(f"Split file is missing mask_{self.mask_level}")

        self.paths = []
        missing = []
        for _, row in self.data.iterrows():
            image_name = row["image_name"]
            image_path, mask_path = resolve_image_mask_paths(
                image_name, self.file_index
            )
            if mask_mode == "all":
                has_mask = True
            elif mask_mode == "available":
                value = row[f"mask_{self.mask_level}"]
                if pd.isna(value):
                    has_mask = False
                elif isinstance(value, str):
                    has_mask = value.strip().lower() in ["true", "1", "yes"]
                else:
                    has_mask = bool(value)
            else:
                has_mask = False

            if image_path is None or (has_mask and mask_path is None):
                missing.append(str(image_name))
            selected_mask_path = mask_path if has_mask else None
            self.paths.append((image_path, selected_mask_path, has_mask))

        if missing:
            examples = missing[:10]
            raise FileNotFoundError(
                f"Could not resolve {len(missing)} image-mask pairs. Examples: {examples}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path, mask_path, has_mask = self.paths[index]

        image = np.asarray(Image.open(image_path).convert("L"))
        if mask_path is None:
            mask = np.zeros_like(image)
        else:
            mask = np.asarray(Image.open(mask_path).convert("L"))

        image = resize_and_pad(image, self.image_size, is_mask=False)
        mask = resize_and_pad(mask, self.image_size, is_mask=True)

        if self.train:
            augmentation_seed = np.random.randint(0, 2 ** 32 - 1)
            rng = np.random.default_rng(augmentation_seed)
            image, mask = apply_train_augmentation(image, mask, rng)

        image = image.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)
        image = (image - self.mean) / self.std

        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "mask": torch.from_numpy(mask).unsqueeze(0),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "case_id": str(row["case_id"]),
            "scanner": str(row["scanner"]),
            "image_name": str(row["image_name"])
        }


def compute_mean_std(data, data_dir, image_size=224):
    """Compute pixel mean and standard deviation from source training images."""
    file_index = build_file_index(data_dir)
    pixel_sum = 0.0
    pixel_square_sum = 0.0
    pixel_count = 0

    for image_name in data["image_name"]:
        image_path, _ = resolve_image_mask_paths(image_name, file_index)
        if image_path is None:
            raise FileNotFoundError(f"Could not resolve image: {image_name}")

        image = np.asarray(Image.open(image_path).convert("L"))
        image = resize_and_pad(image, image_size, is_mask=False)
        image = image.astype(np.float64) / 255.0

        pixel_sum += image.sum()
        pixel_square_sum += np.square(image).sum()
        pixel_count += image.size

    mean = pixel_sum / pixel_count
    variance = pixel_square_sum / pixel_count - mean ** 2
    std = np.sqrt(max(variance, 1e-12))
    return float(mean), float(std)
