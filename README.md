# Four-model BUS-BRA multi-seed experiments

This is a clean, output-free repository for comparing four lesion-supervision
pipelines on fixed leave-one-scanner-out BUS-BRA splits:

| Model identifier | Segmentation architecture | Diagnosis pipeline |
|---|---|---|
| `deeplabv3plus_fusion` | DeepLabV3+ / EfficientNet-B3 | Joint feature fusion |
| `unetplusplus_fusion` | U-Net++ / ResNet50 | Joint feature fusion |
| `deeplabv3plus_sequential` | DeepLabV3+ / EfficientNet-B3 | Frozen two-stage |
| `unetplusplus_sequential` | U-Net++ / ResNet50 | Frozen two-stage |

Every model uses the same four scanner folds, source validation data, nested
mask subsets (0, 10, 25, 50, 75, and 100%), training budget, and patient-level
evaluation. One model and one seed comprise 24 runs; all four models comprise
96 runs per seed.

## 1. Environment

Python 3.10 or newer is required. On a server:

```bash
bash server/setup.sh
source .venv/bin/activate
```

`segmentation-models-pytorch>=0.5.0,<0.7` is used because the supplied U-Net++
fusion implementation explicitly traverses the library's dense decoder
blocks. Its decoder layout is checked at startup and has been verified with
versions 0.5.0 and 0.6.0. If the CUDA server requires a particular PyTorch wheel, set the index
recommended by the server administrator before setup:

```bash
export TORCH_INDEX_URL=https://download.pytorch.org/whl/cuXXX
bash server/setup.sh
```

## 2. Data and folds

Raw BUS-BRA images are not committed. Follow [data/README.md](data/README.md)
to place them under `data/raw/`. The fixed study splits are already included.

Check dependencies, split files, raw image-mask pairs, and all model builds:

```bash
python scripts/verify_setup.py --raw-data --models
```

The exact fold-generation script is `scripts/make_splits.py`. Recreate the
folds only when reproducing the split procedure from the original metadata:

```bash
python scripts/make_splits.py \
  --data-dir data/raw \
  --metadata-path data/raw/bus_data.csv \
  --output-dir data/splits \
  --seed 123 \
  --image-size 224
```

Do not regenerate splits independently for different models or seeds.

## 3. Run experiments

Run all four models using the default seeds `123`, `456`, and `789`:

```bash
python scripts/run_matrix.py --models all
```

Choose any seeds explicitly:

```bash
python scripts/run_matrix.py --models all --seeds 123 456 789
```

Run exactly one model and one seed on the current machine:

```bash
bash server/run_one_model_seed.sh unetplusplus_fusion 456 cuda
```

The equivalent direct Python command is:

```bash
python scripts/run_matrix.py \
  --models unetplusplus_fusion \
  --seeds 456 \
  --device cuda
```

Completed compatible runs are skipped. Do not add `--overwrite` unless an
existing result is intentionally being replaced.

### Slurm: one model and one seed

Edit the resource lines in `server/run_one_model_seed_array.slurm` to match the
cluster, then submit its 24 fold/mask jobs:

```bash
bash server/submit_one_model_seed.sh unetplusplus_fusion 456
```

The same script accepts any of the four model identifiers. Its array indices
are always `0-23`, so one submission is exactly one model and one seed.

### Inspect a matrix without training

```bash
python scripts/run_matrix.py --models all --seeds 123 --dry-run
```

This must list 96 jobs. Selecting one model must list 24.

## 4. Results and compatibility

All four models use the established hierarchy:

```text
results/runs/<model>/<fold>/mask_<level>/seed_<seed>/
```

Joint feature-fusion runs save:

- `config.json`
- `history.csv`
- `best_model.pt`
- `val_patient_predictions.csv`
- `test_patient_predictions.csv`
- `test_segmentation_metrics.csv` for nonzero mask levels
- `summary.json`

Sequential runs use the same outer hierarchy and save separate segmenter and
classifier histories/checkpoints, predictions, metrics, configuration, and
summary files. This preserves compatibility with the existing project method.

Generated results and checkpoints are excluded from Git.

## 5. Aggregate and plot

After any completed runs:

```bash
python scripts/aggregate_results.py
```

This writes under `results/summary/`:

- `all_models_results.csv`
- `completion.csv` with the expected 24 runs per model/seed
- `model_comparison.csv` with mean and standard deviation
- per-model result and macro-summary tables
- classification and segmentation comparison plots
- AUROC trajectories separated by model and seed

You can aggregate a subset without mixing model families:

```bash
python scripts/aggregate_results.py \
  --models deeplabv3plus_fusion unetplusplus_fusion
```

## Fixed training protocol

- Image size: 224
- Batch size: 16
- Optimizer: Adam
- Learning rate and weight decay: `1e-4`
- Maximum epochs: 100 per trained stage
- Early-stopping patience: 15
- Minimum improvement: `1e-4`
- Dropout: 0.2
- Classification threshold: 0.5
- ImageNet initialization and mixed precision by default

Fusion models optimize classification loss plus available-mask segmentation
loss. Sequential models first select a segmenter by source-validation Dice,
freeze it, and then select the classifier by source-validation patient AUROC.
Target-scanner data are used only for final evaluation.

## Repository scope

Intentionally excluded: raw dataset files, all generated results and model
checkpoints, FPN/VGG and other architectures, hyperparameter-tuning scripts,
notebooks, reports, slides, prior handoff packages, caches, and temporary
files. The repository is local only; no remote or GitHub repository is created
or modified by these scripts.

## Tests

```bash
pytest -q
```

The focused suite checks fold separation, metrics, loss behavior, model output
shapes, the supplied U-Net++ fusion feature dimensions, result compatibility,
and the 24/96-job matrix counts.
