# BUS-BRA data

The raw dataset is intentionally not stored in this GitHub-ready folder.
Obtain BUS-BRA under its original license and place its ultrasound images and
lesion masks anywhere below `data/raw/`. Expected names include
`bus_0001-l.png` and `mask_0001-l.png`; subdirectories are searched recursively.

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
