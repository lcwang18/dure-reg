"""Training entry point for DuRe-Reg on BRIGHT and GazaOS."""

from __future__ import annotations

import sys
import random
from pathlib import Path

import numpy as np
import torch


CURRENT_DIR = Path(__file__).resolve().parent
ROOT = CURRENT_DIR.parent
CONSERVATIVE_DIR = ROOT / "conservative_update_code"
GEOMETRIC_DIR = ROOT / "conservative_geometric_confidence_code"
for path in (ROOT, CONSERVATIVE_DIR, GEOMETRIC_DIR, CURRENT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from options import TrainOptions  # noqa: E402
import train as legacy_train  # noqa: E402
from masked_dataset import MaskedTestData, MaskedTrainData  # noqa: E402
from dataset import _build_val_random_numbers  # noqa: E402
from risk_ms_nig_logging import install_risk_ms_nig_logging  # noqa: E402
from risk_ms_nig_saver import RiskGuidedMSNIGSaver  # noqa: E402
from risk_ms_nig_wrapper import RiskGuidedMSNIGWrapper  # noqa: E402


def add_risk_ms_nig_options(options: TrainOptions) -> None:
    parser = options.parser
    parser.add_argument('--dataset_format', choices=('bright', 'gazat1'), default='bright')
    parser.add_argument('--gazat1_train_manifest', default='data/GazaOS/train_manifest.csv')
    parser.add_argument('--gazat1_val_fraction', type=float, default=0.1)
    parser.add_argument('--gazat1_split_seed', type=int, default=2026)
    parser.add_argument('--rg_equal_ms', type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--rg_attention",
        type=int,
        choices=(0, 1),
        default=1,
        help="enable the coarse self/cross-attention blocks (0 for ablation)",
    )
    parser.add_argument(
        "--cu_use_sobel", type=int, choices=(0, 1), default=1
    )
    parser.add_argument("--cu_gradient_gain", type=float, default=0.1)
    parser.add_argument(
        "--cu_use_dilated_bottleneck",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument("--rg_w_full_gamma", type=float, default=1.0)
    parser.add_argument("--rg_w_aux_gamma", type=float, default=1.0)
    parser.add_argument("--rg_w_unc_cal", type=float, default=0.25)
    parser.add_argument("--rg_w_unc_rank", type=float, default=0.05)
    parser.add_argument("--rg_w_aux_unc_cal", type=float, default=0.25)
    parser.add_argument("--rg_w_aux_unc_rank", type=float, default=0.05)
    parser.add_argument(
        "--rg_w_coarse_risk_rank", type=float, default=0.05
    )
    parser.add_argument(
        "--rg_unc_calibration_loss",
        choices=("smooth_l1", "mae"),
        default="smooth_l1",
        help="elementwise loss for fine-scale uncertainty calibration",
    )
    parser.add_argument(
        "--rg_loss_mode",
        choices=("old_loss", "new_loss", "strict_new"),
        default="strict_new",
        help=(
            "select the legacy objective, the retired normalized objective, "
            "or the clean task-level objective from the attached specification"
        ),
    )
    parser.add_argument(
        "--rg_loss_design",
        choices=("legacy", "clean_task_level"),
        default="clean_task_level",
        help="explicit loss design label recorded in the run configuration",
    )
    parser.add_argument("--rg_lambda_base", type=float, default=0.4)
    parser.add_argument("--rg_lambda_cor", type=float, default=0.2)
    parser.add_argument("--rg_lambda_fine", type=float, default=0.4)
    parser.add_argument("--rg_lambda_fid", type=float, default=1.0)
    parser.add_argument("--rg_lambda_cor_clean", type=float, default=0.5)
    parser.add_argument("--rg_lambda_fine_clean", type=float, default=1.25)
    parser.add_argument(
        "--rg_deterministic", type=int, choices=(0, 1), default=0
    )
    parser.add_argument(
        "--rg_coarse_risk", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rg_risk_to_evidence", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rg_nig_mode", choices=("fs", "ms"), default="ms"
    )
    parser.add_argument(
        "--rg_visual_mode",
        choices=("none", "coarse", "multiscale"),
        default="none",
        help=(
            "visual foundation ablation: none keeps the original CNN, "
            "coarse injects DINOv3 into the 1/8 coarse matcher, and "
            "multiscale additionally injects affine-aligned 1/2, 1/4, "
            "1/8 features into the fine U-Net"
        ),
    )
    parser.add_argument(
        "--rg_visual_checkpoint", type=str, default="",
        help="local DINOv3 ViT-B/16 checkpoint; required for real foundation-model runs",
    )
    parser.add_argument(
        "--rg_visual_trainable", type=int, choices=(0, 1), default=0,
        help="fine-tune DINOv3 (default 0: frozen foundation prior)",
    )
    parser.add_argument(
        "--rg_visual_layers", type=str, default="3,5,7,11",
        help="comma-separated DINOv3 intermediate block indices",
    )
    parser.add_argument(
        "--rg_reliability_modulation",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument(
        "--rg_reliability_fusion",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument(
        "--rg_fusion_mode",
        choices=("legacy", "precision"),
        default="legacy",
    )
    parser.add_argument(
        "--rg_numeric_checks", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rg_line_visualization", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rg_line_thresholds", type=str, default="0.5,1,3,5"
    )
    parser.add_argument("--rg_line_cell_size", type=int, default=8)
    parser.add_argument("--rg_line_max_per_cell", type=int, default=1)
    parser.add_argument("--rg_line_endpoint_radius", type=int, default=1)
    parser.add_argument(
        "--rg_query_visualization", type=int, choices=(0, 1), default=0
    )
    parser.add_argument(
        "--rg_checkerboard_10", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rg_variant_label", type=str, default="Risk-guided-MS-NIG"
    )
    parser.add_argument(
        "--rg_visual_epochs",
        type=str,
        default="0,1,4,10,50,100,150,200,250,300",
    )
    parser.add_argument("--rg_seed", type=int, default=2026)
    parser.add_argument(
        "--rg_max_train_samples",
        type=int,
        default=0,
        help="debug only: cap the training split; 0 keeps the full split",
    )
    parser.add_argument(
        "--rg_max_val_samples",
        type=int,
        default=0,
        help="debug only: cap the validation split; 0 keeps the full split",
    )
    parser.add_argument(
        "--rg_compact_loss", type=int, choices=(0, 1), default=0,
        help="use the three-stage compact objective",
    )
    parser.add_argument("--rg_compact_w_coarse", type=float, default=1.0)
    parser.add_argument("--rg_compact_w_fine", type=float, default=1.0)
    parser.add_argument("--rg_compact_w_base", type=float, default=1.0)
    parser.add_argument(
        "--rg_geometry_guard", type=int, choices=(0, 1), default=0,
        help="regularize local area of the final fused DVF; off for existing runs",
    )
    parser.add_argument("--rg_w_geometry", type=float, default=0.05)
    parser.add_argument("--rg_fail_on_nonfinite", type=int, choices=(0, 1), default=0)
    parser.set_defaults(
        adv_evidential_target="residual",
        adv_use_coarse_conf_input=0,
        adv_w_evidential=0.0,
        adv_w_evid_reg=0.0,
        save_top_k=2,
        train_img_dir="./Bright_results_risk_ms_nig_rescue",
        model_dir="./Bright_model_save_risk_ms_nig_rescue",
        result_save_path=(
            "./Bright_results/Bright_result_risk_ms_nig_rescue.xlsx"
        ),
        train_logs_dir="./Bright_logs/risk_ms_nig_rescue_train",
        test_logs_dir="./Bright_logs/risk_ms_nig_rescue_test",
        present_logs_dir="./Bright_logs/risk_ms_nig_rescue_presentation",
    )


def main() -> None:
    options = TrainOptions()
    add_risk_ms_nig_options(options)
    config = options.parse()
    random.seed(config.rg_seed)
    np.random.seed(config.rg_seed)
    torch.manual_seed(config.rg_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.rg_seed)
    visual_epochs = {
        int(item.strip())
        for item in str(config.rg_visual_epochs).split(",")
        if item.strip()
    }
    legacy_train._should_save_val_visualization = (
        lambda epoch, total_epochs: (
            epoch in visual_epochs or epoch == max(total_epochs - 1, 0)
        )
    )
    config.model_variant = "advanced"
    legacy_train.AdvancedADRNetWrapper = RiskGuidedMSNIGWrapper

    if config.dataset_format == 'gazat1':
        from gazat1_manifest_dataset import Gazat1TrainData, Gazat1ValidationData
        train_dataset_class, test_dataset_class = Gazat1TrainData, Gazat1ValidationData
    else:
        train_dataset_class, test_dataset_class = MaskedTrainData, MaskedTestData

    max_train_samples = max(int(config.rg_max_train_samples), 0)
    max_val_samples = max(int(config.rg_max_val_samples), 0)

    class RuntimeTrainData(train_dataset_class):
        def __init__(self, opt):
            super().__init__(opt)
            if max_train_samples:
                count = min(max_train_samples, len(self.ids))
                self.ids = self.ids[:count]
                self.files_rgb = self.files_rgb[:count]
                self.files_sar = self.files_sar[:count]
                print("[DebugData] training split capped at %d samples" % count)

    class RuntimeTestData(test_dataset_class):
        def __init__(self, opt, is_validation=False):
            super().__init__(opt, is_validation=is_validation)
            if max_val_samples:
                count = min(max_val_samples, len(self.ids))
                self.ids = self.ids[:count]
                self.files_rgb = self.files_rgb[:count]
                self.files_sar = self.files_sar[:count]
                if self.is_validation:
                    visual_count = min(
                        int(getattr(opt, "val_fixed_vis_num", 1)), count
                    )
                    self.fixed_vis_indices = legacy_train._build_fixed_vis_indices(
                        count, k=visual_count
                    )
                    self.fixed_vis_index_set = set(self.fixed_vis_indices)
                    self.fixed_vis_random_numbers = {
                        index: _build_val_random_numbers(index, opt)
                        for index in self.fixed_vis_indices
                    }
                print("[DebugData] validation split capped at %d samples" % count)

    legacy_train.TrainData = RuntimeTrainData
    legacy_train.TestData = RuntimeTestData
    legacy_train.Saver = RiskGuidedMSNIGSaver
    install_risk_ms_nig_logging(legacy_train)

    print(
        "\n[Rescued risk-guided MS evidence] ambiguity + soft-cycle risk -> "
        "evidence-only conditioning -> calibrated reliability fusion"
    )
    if config.rg_loss_mode == "strict_new":
        print(
            "[Loss design: clean_task_level] "
            "L=L_base+%.6g*L_fid+%.6g*L_cor+%.6g*L_fine | "
            "L_base=L_aff+L_dense | "
            "L_fid=L_int+L_grad_x+L_grad_y | "
            "L_fine=mean_s[L_cal_s+1-Corr(z_s,e_s)]"
            % (
                config.rg_lambda_fid,
                config.rg_lambda_cor_clean,
                config.rg_lambda_fine_clean,
            )
        )
    print(
        "[VisualFoundation] mode=%s trainable=%s checkpoint=%s"
        % (
            config.rg_visual_mode,
            config.rg_visual_trainable,
            config.rg_visual_checkpoint or "<none>",
        )
    )
    trainer = legacy_train.Train_and_test(config)
    print(
        "[Coarse attention] enabled=%s requested_blocks=%d active_blocks=%d"
        % (
            bool(config.rg_attention),
            int(getattr(config, "adv_loftr_blocks", 2)),
            len(getattr(trainer._m.net.coarse, "blocks", [])),
        )
    )
    parameter_count = sum(
        parameter.numel() for parameter in trainer._m.net.parameters()
    )
    print("[Risk-guided MS-NIG] parameters=%d" % parameter_count)
    if config.train:
        trainer.train_and_test()
    else:
        trainer.test()


if __name__ == "__main__":
    main()
