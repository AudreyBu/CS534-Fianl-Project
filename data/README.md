# BUS-BRA data

The raw dataset is stored in 'data/raw/', where the entire folder is a direct download of original BUS-BRA dataset. Wilfrido Gómez-Flores, et al. “BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems”. Version 1.0, Zenodo, 13 Mar. 2023, https://doi.org/10.5281/zenodo.8231412.

The fixed study splits are committed under `data/splits/`. To reproduce them
from the original metadata instead, place `bus_data.csv` in `data/raw/` and run:

```bash
python scripts/make_splits.py \
  --data-dir data/raw \
  --metadata-path data/raw/bus_data.csv \
  --output-dir data/splits \
  --seed 123 \
  --image-size 224
```

This creates four leave-one-scanner-out folds, patient-separated source
training/validation sets, nested patient-level mask subsets, and source-only
normalization values. Do not regenerate splits between model families.

Validate the installed data with:

```bash
python scripts/verify_setup.py --raw-data
```
