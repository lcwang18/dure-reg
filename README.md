# DuRe-Reg

**Dual-Stage Reliability-Aware Registration for Damage-Affected Regions in Optical-SAR Remote Sensing Imagery**

DuRe-Reg is an end-to-end coarse-to-fine registration framework for bi-temporal optical–SAR image pairs. Reliability-Aware Global Estimation (RAGE) estimates global correspondence reliability and weights features for affine regression. Uncertainty-Aware Residual Refinement (UARR) predicts multiscale residual displacements and uncertainties, then fuses the residuals using inverse-uncertainty weights.

> **Working draft.** The shared training launcher was reconstructed because the original `_common.sh` was not supplied. The exact paper-run configuration and compatibility among all recovered files have not been verified. This package has not been tested with PyTorch, a GPU, or real data. Do not use it to claim reproduction of the paper's results yet. See [the review notes](docs/REVIEW_ZH.md).

## Code structure

- `risk_guided_ms_nig_rescue_code/correspondence_risk.py`: correspondence reliability and affine estimation (RAGE).
- `risk_guided_ms_nig_rescue_code/risk_ms_nig_model.py`: coarse-to-fine model and multiscale refinement (UARR).
- `risk_guided_ms_nig_rescue_code/risk_ms_nig_wrapper.py`: training losses and metrics.
- `risk_guided_ms_nig_rescue_code/main_risk_ms_nig.py`: shared training entry point.
- `dataset.py`, `masked_dataset.py`, `risk_guided_ms_nig_rescue_code/gazat1_manifest_dataset.py`: dataset adapters.
- `train_bright.sh`, `train_gaza.sh`, `scripts/train.sh`: dataset-specific entry points and shared launcher.
- `advanced_adrnet.py`, `conservative_model.py`, `advanced_model_wrapper.py`, `modules/`, `utils/`: inherited model, training and utility dependencies.
- `model.py`, `hybrid_wrapper.py`, `train.py`, `build_table.py`: inherited trainer dependencies. Historical interfaces remain because the shared entry point uses the original trainer.

Some names and optional branches use historical terminology; their presence does not mean that each branch is part of the paper's main method.

## Environment

The paper reports Python 3.13, PyTorch 2.5.1 and CUDA 12.1. The supplied code also imports torchvision, Kornia, NumPy, OpenCV, Pillow, PyYAML, tqdm and openpyxl. Their exact compatible versions have not been established. No dependencies are bundled.

## Data

Default paths are placeholders under `data/`; pass the actual dataset root or manifest to the launchers.

For BRIGHT, the current loader expects `pre-event/`, `post-event/`, and `train_set.txt` / `val_set.txt` under the dataset root. Each ID maps to `<id>_pre_disaster.tif` and `<id>_post_disaster.tif`. Confirm that the split files reflect the desired training protocol; the trainer uses `val_set.txt` during training.

For GazaOS, the current adapter reads a CSV training manifest with columns `group`, `pair_id`, `ref_link`, and `sen_link`, where the last two values are image paths. It creates a validation split from that manifest (`--gazat1_val_fraction`, default 0.1; `--gazat1_split_seed`, default 2026). It does not load the independent held-out GazaOS test split. It therefore does not by itself reproduce the reported 4,144/459 protocol.

## Training

The following commands describe the reconstructed entry points and have not been run:

```bash
bash train_bright.sh /path/to/bright
bash train_gaza.sh /path/to/train_manifest.csv
```

Both launchers default to the existing `strict_new` five-term objective:

`L_total = L_aff + L_dense + 1.00 L_fid + 0.50 L_coar + 1.25 L_fine`.

This selects `--rg_loss_mode strict_new --rg_loss_design clean_task_level --rg_compact_loss 0`; it does not establish that this branch generated the results reported in the paper. The correlation function in the supplied implementation combines the batch and spatial dimensions; the mean fine-scale error is computed per image. See the review notes for other implementation details.

Batch size defaults to 2, as in the supplied launchers. The paper reports batch size 4 for BRIGHT; to set it explicitly:

```bash
BATCH_SIZE=4 bash train_bright.sh /path/to/bright
```

The historical compact objective can still be selected explicitly using `LOSS_MODE=compact`, but it is not equivalent to `strict_new`. The direct Python entry point also defaults to `strict_new`; use the shell launchers to apply the other reconstructed model and data options. Remaining CLI options can be appended to either command. Historical class names and configuration keys have been retained for compatibility.

## Citation

Citation details will be added when the paper's publication information is available.
