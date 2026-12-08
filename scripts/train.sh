#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/train.sh {bright|gaza} DATA_PATH [additional options]" >&2
  exit 2
fi
dataset="$1"
data_path="$2"
shift 2
case "$dataset" in
  bright) data_args=(--dataset_format bright --bright_data_dir "$data_path" --data_name Bright_512) ;;
  gaza) data_args=(--dataset_format gazat1 --gazat1_train_manifest "$data_path" --data_name Gazat1_512 --full_size 512) ;;
  *) echo "Dataset must be bright or gaza" >&2; exit 2 ;;
esac
case "${LOSS_MODE:-paper}" in
  compact) loss_args=(--rg_loss_mode old_loss --rg_compact_loss 1 --rg_compact_w_base 1 --rg_compact_w_coarse 0.5 --rg_compact_w_fine 1.25) ;;
  paper) loss_args=(--rg_loss_mode strict_new --rg_loss_design clean_task_level --rg_compact_loss 0 --rg_lambda_fid 1 --rg_lambda_cor_clean 0.5 --rg_lambda_fine_clean 1.25) ;;
  *) echo "LOSS_MODE must be compact or paper" >&2; exit 2 ;;
esac
printf 'Dataset: %s | loss: %s | batch size: %s\n' "$dataset" "${LOSS_MODE:-paper}" "${BATCH_SIZE:-2}"
printf '%s\n' 'Note: original _common.sh was unavailable; reconstructed options require verification.' >&2
exec python risk_guided_ms_nig_rescue_code/main_risk_ms_nig.py \
  "${data_args[@]}" "${loss_args[@]}" \
  --batch_size "${BATCH_SIZE:-2}" --n_ep "${N_EP:-300}" \
  --train_size 512 --rg_nig_mode ms --rg_fusion_mode precision \
  --rg_coarse_risk 1 --rg_risk_to_evidence 1 --rg_reliability_fusion 1 \
  --cu_use_dilated_bottleneck 0 --cu_use_sobel 0 --rg_unc_calibration_loss mae \
  --rg_visual_mode none --rg_query_visualization 0 --rg_line_visualization 0 \
  --rg_checkerboard_10 0 --disable_val_visualization 1 --val_fixed_vis_num 0 "$@"
