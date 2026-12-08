"""Append risk/MS-NIG diagnostics without changing legacy log files."""

from __future__ import annotations

import os


KEYS = (
    ("loss_design_clean", "%.0f"),
    ("L_base", "%.6f"),
    ("weighted_base", "%.6f"),
    ("weighted_fid", "%.6f"),
    ("weighted_cor", "%.6f"),
    ("weighted_fine", "%.6f"),
    ("lambda_fid", "%.6f"),
    ("lambda_cor", "%.6f"),
    ("lambda_fine", "%.6f"),
    ("L_cal_full", "%.6f"),
    ("L_cal_half", "%.6f"),
    ("L_cal_quarter", "%.6f"),
    ("L_rank_full", "%.6f"),
    ("L_rank_half", "%.6f"),
    ("L_rank_quarter", "%.6f"),
    ("fine_corr_full", "%.6f"),
    ("fine_corr_half", "%.6f"),
    ("fine_corr_quarter", "%.6f"),
    ("mean_uncertainty_full", "%.6f"),
    ("mean_uncertainty_half", "%.6f"),
    ("mean_uncertainty_quarter", "%.6f"),
    ("mean_error_full", "%.6f"),
    ("mean_error_half", "%.6f"),
    ("mean_error_quarter", "%.6f"),
    ("L_loss_mode_new", "%.0f"),
    ("L_aff", "%.6f"),
    ("L_dense", "%.6f"),
    ("L_int", "%.6f"),
    ("L_grad_x", "%.6f"),
    ("L_grad_y", "%.6f"),
    ("L_fid", "%.6f"),
    ("L_base", "%.6f"),
    ("L_cor", "%.6f"),
    ("L_fine_full", "%.6f"),
    ("L_fine_half", "%.6f"),
    ("L_fine_quarter", "%.6f"),
    ("L_fine", "%.6f"),
    ("weighted_base", "%.6f"),
    ("weighted_cor", "%.6f"),
    ("weighted_fine", "%.6f"),
    ("new_lambda_base", "%.6f"),
    ("new_lambda_cor", "%.6f"),
    ("new_lambda_fine", "%.6f"),
    ("L_compact_coarse", "%.6f"),
    ("L_compact_fine", "%.6f"),
    ("L_compact_base", "%.6f"),
    ("L_full_gamma", "%.6f"),
    ("L_aux_gamma", "%.6f"),
    ("L_unc_cal", "%.6f"),
    ("L_unc_rank", "%.6f"),
    ("L_aux_unc_cal", "%.6f"),
    ("L_aux_unc_rank", "%.6f"),
    ("unc_error_corr", "%.6f"),
    ("aux_unc_error_corr", "%.6f"),
    ("L_coarse_risk_rank", "%.6f"),
    ("risk_error_corr", "%.6f"),
    ("coarse_match_error_px", "%.4f"),
    ("coarse_risk_mean", "%.6f"),
    ("fusion_gate_mean", "%.6f"),
    ("full_uncertainty_mean", "%.6f"),
    ("full_reliability_mean", "%.6f"),
    ("D_main_abs", "%.8f"),
    ("D_aux_abs", "%.8f"),
    ("D_final_abs", "%.8f"),
    ("L_geometry_guard", "%.6f"),
    ("L_geometry_full", "%.6f"),
    ("L_geometry_final", "%.6f"),
    ("weighted_geometry", "%.6f"),
    ("fold_full_percent", "%.4f"),
    ("fold_final_percent", "%.4f"),
    ("compress_final_percent", "%.4f"),
    ("expand_final_percent", "%.4f"),
)


def install_risk_ms_nig_logging(train_module):
    original = train_module.train_loss_record

    def train_loss_record(
        config, ep, tp_loss, disp_loss, lr, advanced_losses=None
    ):
        original(
            config,
            ep,
            tp_loss,
            disp_loss,
            lr,
            advanced_losses=advanced_losses,
        )
        if not advanced_losses:
            return
        os.makedirs(config.train_logs_dir, exist_ok=True)
        fields = ["No.%d Epoch" % ep]
        for key, pattern in KEYS:
            if key in advanced_losses:
                fields.append(
                    ("%s:" + pattern)
                    % (key, train_module._to_float(advanced_losses[key]))
                )
        with open(
            os.path.join(config.train_logs_dir, "risk_ms_nig_log.txt"),
            "a",
        ) as log_file:
            log_file.write(" | ".join(fields) + "\n")

    train_module.train_loss_record = train_loss_record
