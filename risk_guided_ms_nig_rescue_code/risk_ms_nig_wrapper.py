"""Training losses and diagnostics for DuRe-Reg."""

from __future__ import annotations

from typing import Dict, Optional
import math

import torch
import torch.nn.functional as F

from advanced_model_wrapper import (
    AdvancedADRNetWrapper,
    _displacement_rmse_norm,
    _masked_displacement_rmse_norm,
    _displacement_vector_rmse_px,
)
from geometry_guard import area_guard
from risk_ms_nig_model import RiskGuidedMSNIGADRNet
from visual_foundation import parse_dino_layers


class RiskGuidedMSNIGWrapper(AdvancedADRNetWrapper):
    """Connect the registration model to training, losses, and metrics."""

    def __init__(self, config=None):
        super().__init__(config)
        self.net = RiskGuidedMSNIGADRNet(
            in_channels=1,
            loftr_feat_dim=getattr(config, "adv_loftr_feat_dim", 128),
            loftr_blocks=getattr(config, "adv_loftr_blocks", 2),
            loftr_heads=getattr(config, "adv_loftr_heads", 8),
            attention_enabled=bool(
                int(getattr(config, "rg_attention", 1))
            ),
            conf_temperature=getattr(config, "adv_conf_temperature", 0.1),
            use_confidence_weighting=bool(
                int(getattr(config, "adv_use_confidence_weighting", 1))
            ),
            unet_base_channels=getattr(config, "adv_unet_base_channels", 32),
            max_dvf=getattr(config, "adv_max_dvf", 0.2),
            max_evidence=getattr(config, "adv_max_evidence", 50.0),
            min_evidence=getattr(config, "adv_min_evidence", 0.0),
            min_rho=getattr(config, "adv_min_rho", 0.0),
            max_uncertainty=getattr(config, "adv_max_uncertainty", 50.0),
            eta_initial=getattr(config, "adv_eta_init", 0.2),
            kappa_minus_one_initial=getattr(
                config, "adv_kappa_m1_init", 1.0
            ),
            rho_initial=getattr(config, "adv_rho_init", 0.5),
            deterministic=bool(int(getattr(config, "rg_deterministic", 0))),
            coarse_risk=bool(int(getattr(config, "rg_coarse_risk", 1))),
            risk_to_evidence=bool(
                int(getattr(config, "rg_risk_to_evidence", 1))
            ),
            nig_mode=getattr(config, "rg_nig_mode", "ms"),
            reliability_modulation=bool(
                int(getattr(config, "rg_reliability_modulation", 1))
            ),
            reliability_fusion=bool(
                int(getattr(config, "rg_reliability_fusion", 1))
            ),
            fusion_mode=getattr(config, "rg_fusion_mode", "legacy"),
            use_sobel=bool(int(getattr(config, "cu_use_sobel", 1))),
            gradient_gain=getattr(config, "cu_gradient_gain", 0.1),
            use_dilated_bottleneck=bool(
                int(getattr(config, "cu_use_dilated_bottleneck", 1))
            ),
            visual_mode=getattr(config, "rg_visual_mode", "none"),
            visual_checkpoint=getattr(config, "rg_visual_checkpoint", None) or None,
            visual_trainable=bool(
                int(getattr(config, "rg_visual_trainable", 0))
            ),
            visual_layers=parse_dino_layers(
                getattr(config, "rg_visual_layers", "3,5,7,11")
            ),
        )
        if bool(int(getattr(config, 'rg_equal_ms', 0))):
            if self.net.nig_mode != 'ms' or self.net.deterministic:
                raise ValueError('Equal-MS requires ms mode and three displacement heads')
            if self.net.fusion_mode != 'precision' or not self.net.reliability_fusion:
                raise ValueError('Equal-MS requires the precision fusion path')
            if self.net.reliability_modulation:
                raise ValueError('Equal-MS must not modulate displacement by reliability')
            # Identical constant compatibility uncertainties make precision
            # fusion exactly 1/3 at every scale. No evidence head is trained.
            for scale in ('full', 'half', 'quarter'):
                setattr(self.net.fine, 'evidence_head_' + scale, None)
            for name in ('rg_w_unc_cal', 'rg_w_unc_rank',
                         'rg_w_aux_unc_cal', 'rg_w_aux_unc_rank',
                         'adv_w_evidential', 'adv_w_evid_reg'):
                if float(getattr(config, name, 0)) != 0:
                    raise ValueError('Equal-MS requires %s=0' % name)
        self.deterministic = self.net.deterministic
        self.nig_mode = self.net.nig_mode
        self.numeric_checks = bool(
            int(getattr(config, "rg_numeric_checks", 1))
        )
        self.compact_loss = bool(
            int(getattr(config, "rg_compact_loss", 0))
        )
        self.loss_mode = str(
            getattr(config, "rg_loss_mode", "old_loss")
        ).lower()
        self.unc_calibration_loss = str(
            getattr(config, "rg_unc_calibration_loss", "smooth_l1")
        ).lower()
        if self.unc_calibration_loss not in ("smooth_l1", "mae"):
            raise ValueError(
                "rg_unc_calibration_loss must be 'smooth_l1' or 'mae'"
            )
        if self.loss_mode not in ("old_loss", "new_loss", "strict_new"):
            raise ValueError(
                "rg_loss_mode must be 'old_loss', 'new_loss', or 'strict_new'"
            )
        self.lambda_base = float(getattr(config, "rg_lambda_base", 0.4))
        self.lambda_cor = float(getattr(config, "rg_lambda_cor", 0.2))
        self.lambda_fine = float(getattr(config, "rg_lambda_fine", 0.4))
        self.lambda_fid_clean = float(
            getattr(config, "rg_lambda_fid", 1.0)
        )
        self.lambda_cor_clean = float(
            getattr(config, "rg_lambda_cor_clean", 0.5)
        )
        self.lambda_fine_clean = float(
            getattr(config, "rg_lambda_fine_clean", 1.25)
        )
        if self.loss_mode == "new_loss":
            weights = (self.lambda_base, self.lambda_cor, self.lambda_fine)
            if any((not math.isfinite(value) or value < 0.0) for value in weights):
                raise ValueError("new loss weights must be finite and nonnegative")
            if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    "new loss weights must sum to 1: %.9f" % sum(weights)
                )
            if self.compact_loss:
                raise ValueError("rg_compact_loss is incompatible with rg_loss_mode=new_loss")
        if self.loss_mode == "strict_new":
            if str(getattr(config, "rg_loss_design", "legacy")) != "clean_task_level":
                raise ValueError(
                    "strict_new requires --rg_loss_design clean_task_level"
                )
            clean_weights = (
                self.lambda_fid_clean,
                self.lambda_cor_clean,
                self.lambda_fine_clean,
            )
            if any(
                (not math.isfinite(value) or value < 0.0)
                for value in clean_weights
            ):
                raise ValueError(
                    "clean task-level weights must be finite and nonnegative"
                )
            if self.compact_loss:
                raise ValueError("strict_new is incompatible with rg_compact_loss")
            if self.deterministic or self.nig_mode != "ms":
                raise ValueError(
                    "strict_new requires non-deterministic MS-NIG with three scales"
                )
            if not bool(int(getattr(config, "rg_coarse_risk", 1))):
                raise ValueError("strict_new requires the coarse risk path")
        if self.compact_loss:
            for name in ("base", "coarse", "fine"):
                value = float(getattr(config, "rg_compact_w_" + name, 1.0))
                if not math.isfinite(value) or value < 0:
                    raise ValueError("compact loss weights must be finite and nonnegative")
        self.geometry_guard = bool(int(getattr(config, "rg_geometry_guard", 0)))
        self.w_geometry = float(getattr(config, "rg_w_geometry", 0.05))
        if self.geometry_guard:
            if self.loss_mode != "old_loss":
                raise ValueError("geometry guard currently supports old_loss only")
            if not math.isfinite(self.w_geometry) or self.w_geometry <= 0:
                raise ValueError("rg_w_geometry must be finite and positive")
        # NIG NLL is deliberately absent in this version.  The inherited
        # implementation swaps the roles used by the reliability mapping and
        # was not supported by the completed ablation.  Replacing the method
        # also prevents an unused NLL from producing NaN before multiplication
        # by a zero weight.
        self.loss_manager.w_evidential = 0.0
        self.loss_manager.evidential_nig_nll = self._disabled_nig_nll
        if self.deterministic:
            self.loss_manager.w_evidential = 0.0
            self.loss_manager.w_evid_reg = 0.0
            self.loss_manager.w_unc_floor = 0.0
            self.loss_manager.w_unc_target = 0.0
        self._rebuild_optimizer()
        self._latest_outputs: Optional[Dict[str, torch.Tensor]] = None
        self.interpretability_diagnostics: Dict[str, torch.Tensor] = {}
        self.last_numeric_checks = {}
        self.supports_loss_dict = True
        self.parallel_return_loss_dict = False
        self.image_sar_reg_nointerp = None
        self.image_rgb_warp_vis = None
        self.image_sar_warp_vis = None

    def _rebuild_optimizer(self) -> None:
        self.ADV_opt = torch.optim.Adam(
            self.net.parameters(),
            lr=float(getattr(self.config, "lr", 1e-4)),
            betas=(0.9, 0.999),
            weight_decay=1e-5,
        )
        self.RES_opt = self.ADV_opt
        self.UN_opt = self.ADV_opt
        self.ADV_sch = None

    @staticmethod
    def _split_sar(packed: torch.Tensor):
        intensity = packed[:, :1]
        validity = (
            packed[:, 1:2].clamp(0.0, 1.0)
            if packed.shape[1] > 1
            else torch.ones_like(intensity)
        )
        return intensity, validity

    def _forward_once(self, image_rgb, image_sar, image_sar_warp):
        if image_sar.shape[1] != 1 or image_sar_warp.shape[1] != 1:
            raise RuntimeError(
                "SAR intensity/validity must be split before model forward; "
                "got reference=%d channels and warped=%d channels"
                % (image_sar.shape[1], image_sar_warp.shape[1])
            )
        outputs = AdvancedADRNetWrapper._forward_once(
            self, image_rgb, image_sar, image_sar_warp
        )
        self._latest_outputs = outputs
        self.evidence_stats.update(
            {
                "R_mean": outputs["R_valid_mean"].detach(),
                "u_a_mean": outputs["u_a_valid_mean"].detach(),
                "u_e_mean": outputs["u_e_valid_mean"].detach(),
                "coarse_risk_mean": outputs[
                    "coarse_risk_map"
                ].mean().detach(),
                "fusion_gate_mean": outputs[
                    "fusion_gate"
                ].mean().detach(),
            }
        )
        return outputs

    def forward(
        self,
        image_rgb,
        image_sar,
        image_rgb_warp,
        image_sar_warp,
        gt_tp,
        gt_disp,
        return_loss_dict=False,
    ):
        # Training visualizations must use the current training batch rather
        # than visualization tensors retained by the preceding validation.
        if self.training:
            self.image_rgb_warp_vis = None
            self.image_sar_warp_vis = None
        image_sar, self._reference_valid_mask = self._split_sar(image_sar)
        image_sar_warp, self._source_valid_mask = self._split_sar(
            image_sar_warp
        )
        return AdvancedADRNetWrapper.forward(
            self,
            image_rgb,
            image_sar,
            image_rgb_warp,
            image_sar_warp,
            gt_tp,
            gt_disp,
            return_loss_dict=return_loss_dict,
        )

    def update_RF(
        self,
        image_rgb,
        image_sar,
        image_rgb_warp,
        image_sar_warp,
        gt_tp,
        gt_disp,
    ):
        """Run the same packed-SAR forward contract on a single GPU.

        The legacy trainer calls ``update_RF`` directly when only one CUDA
        device is visible. Calling ``self.forward`` here keeps that path
        identical to DataParallel and ensures the validity channel is never
        passed to the one-channel registration network or image losses.
        """
        self.ADV_opt.zero_grad(set_to_none=True)
        total_loss = self.forward(
            image_rgb,
            image_sar,
            image_rgb_warp,
            image_sar_warp,
            gt_tp,
            gt_disp,
        )
        if self.skip_nonfinite_steps and not torch.isfinite(total_loss):
            if bool(int(getattr(self.config, "rg_fail_on_nonfinite", 0))):
                raise FloatingPointError("Non-finite training loss")
            self._set_step_status(True, reason="nonfinite_loss")
            self.ADV_opt.zero_grad(set_to_none=True)
            return False

        total_loss.backward()
        if self.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.net.parameters(),
                self.grad_clip,
                error_if_nonfinite=False,
            )
        else:
            grad_norm = total_loss.detach().new_tensor(0.0)
        if self.skip_nonfinite_steps and not torch.isfinite(grad_norm):
            if bool(int(getattr(self.config, "rg_fail_on_nonfinite", 0))):
                raise FloatingPointError("Non-finite training gradient")
            self._set_step_status(
                True, grad_norm=grad_norm, reason="nonfinite_grad"
            )
            self.ADV_opt.zero_grad(set_to_none=True)
            return False

        self.ADV_opt.step()
        self._set_step_status(False, grad_norm=grad_norm)
        self.last_loss_components["grad_norm"] = grad_norm.detach()
        return True

    @staticmethod
    def _masked_mean(value, mask, eps=1e-8):
        expanded = mask.expand_as(value)
        return (value * expanded).sum() / expanded.sum().clamp_min(eps)

    @staticmethod
    def _disabled_nig_nll(gamma, eta, kappa, rho, target):
        del eta, kappa, rho, target
        return gamma.new_zeros(())

    @staticmethod
    def _pixel_vector_rmse(error_map, height, width):
        """RMSE of a normalized-grid vector after conversion to pixels."""
        scale = error_map.new_tensor(
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0]
        ).view(1, 1, 1, 2)
        error_px_sq = torch.sum((error_map * scale).pow(2), dim=-1)
        return torch.sqrt(error_px_sq.mean().clamp_min(0.0) + 1e-12)

    @staticmethod
    def _sar_fidelity_components(pred, target, mask, eps=1e-8):
        """Return normalized intensity and directional gradient discrepancies.

        This is the new loss definition.  Each term uses its own valid-pixel
        or valid-adjacent-pixel mean; no legacy 0.1/0.9/4.5 factors are used.
        """
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)

        valid = mask.sum().clamp_min(eps)
        intensity = (torch.abs(pred - target) * mask).sum() / valid

        dx_pred = pred[..., 1:] - pred[..., :-1]
        dx_target = target[..., 1:] - target[..., :-1]
        dx_mask = mask[..., 1:] * mask[..., :-1]
        dx_valid = dx_mask.sum().clamp_min(eps)
        grad_x = (torch.abs(dx_pred - dx_target) * dx_mask).sum() / dx_valid

        dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
        dy_target = target[..., 1:, :] - target[..., :-1, :]
        dy_mask = mask[..., 1:, :] * mask[..., :-1, :]
        dy_valid = dy_mask.sum().clamp_min(eps)
        grad_y = (torch.abs(dy_pred - dy_target) * dy_mask).sum() / dy_valid
        return intensity, grad_x, grad_y

    @staticmethod
    def _pearson(value, target, mask, eps=1e-8):
        value = value.reshape(-1)
        target = target.reshape(-1)
        mask = mask.reshape(-1)
        count = mask.sum().clamp_min(1.0)
        value = (value - (value * mask).sum() / count) * mask
        target = (target - (target * mask).sum() / count) * mask
        # Clamp before sqrt: sqrt(0) has an infinite backward derivative,
        # even when the product is clamped afterwards.
        denominator = (
            value.square().sum().clamp_min(eps * eps).sqrt()
            * target.square().sum().clamp_min(eps * eps).sqrt()
        ).clamp_min(eps)
        return (value * target).sum() / denominator

    def _scale_objectives(self, prediction, target, support):
        gamma = prediction["gamma"]
        target = F.interpolate(
            target, size=gamma.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        support = F.interpolate(
            support, size=gamma.shape[-2:], mode="nearest"
        )
        residual = self._masked_mean((gamma - target).abs(), support)
        error_px = self._pixel_epe(gamma, target)
        uncertainty = prediction["total_uncertainty"].mean(
            dim=1, keepdim=True
        )
        uncertainty_score = uncertainty.clamp(0.0, 50.0) / (
            1.0 + uncertainty.clamp(0.0, 50.0)
        )
        error_mean = (
            (error_px * support).flatten(1).sum(dim=1)
            / support.flatten(1).sum(dim=1).clamp_min(1.0)
        ).view(-1, 1, 1, 1)
        uncertainty_target = (
            error_px / (error_px + error_mean.clamp_min(1e-3))
        ).detach()
        if self.unc_calibration_loss == "mae":
            calibration_error = F.l1_loss(
                uncertainty_score,
                uncertainty_target,
                reduction="none",
            )
        else:
            calibration_error = F.smooth_l1_loss(
                uncertainty_score,
                uncertainty_target,
                reduction="none",
                beta=0.1,
            )
        calibration = self._masked_mean(calibration_error, support)
        correlation = self._pearson(
            uncertainty_score, error_px.detach(), support
        )
        rank = (1.0 - correlation).clamp(0.0, 2.0)
        return {
            "residual": residual,
            "calibration": calibration,
            "rank": rank,
            "correlation": correlation,
            "uncertainty_mean": self._masked_mean(
                uncertainty, support
            ),
            "reliability_mean": self._masked_mean(
                prediction["R"].mean(dim=1, keepdim=True), support
            ),
        }

    def _normalized_fine_objective(self, prediction, target, support):
        """Compute one scale of the new uncertainty calibration objective."""
        gamma = prediction["gamma"]
        target = F.interpolate(
            target, size=gamma.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        support = F.interpolate(
            support, size=gamma.shape[-2:], mode="nearest"
        )
        error_px = self._pixel_epe(gamma, target)
        error_px_target = error_px.detach()
        uncertainty = prediction["total_uncertainty"].mean(
            dim=1, keepdim=True
        )
        uncertainty = torch.nan_to_num(
            uncertainty, nan=0.0, posinf=50.0, neginf=0.0
        ).clamp(0.0, 50.0)
        z = uncertainty / (1.0 + uncertainty)
        valid_count = support.flatten(1).sum(dim=1).clamp_min(1.0)
        error_mean = (
            (error_px_target * support).flatten(1).sum(dim=1)
            / valid_count
        ).view(-1, 1, 1, 1)
        v = (
            error_px_target
            / (error_px_target + error_mean.clamp_min(1e-3))
        ).detach()
        calibration = self._masked_mean((z - v).abs(), support)
        correlation = self._pearson(z, error_px_target, support)
        rank = (1.0 - correlation).clamp(0.0, 2.0)
        return {
            "calibration": calibration,
            "rank": rank,
            "correlation": correlation,
            "uncertainty_mean": self._masked_mean(uncertainty, support),
        }

    def _strict_fine_objective(self, prediction, target, support):
        """Compute masked uncertainty calibration and correlation at one scale."""
        gamma = prediction["gamma"]
        target = F.interpolate(
            target,
            size=gamma.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).detach()
        support = F.interpolate(
            support,
            size=gamma.shape[-2:],
            mode="nearest",
        )
        error_px = self._pixel_epe(gamma, target)
        error_target = torch.nan_to_num(
            error_px.detach(), nan=0.0, posinf=0.0, neginf=0.0
        )
        uncertainty = prediction["total_uncertainty"].mean(
            dim=1, keepdim=True
        )
        uncertainty = torch.nan_to_num(
            uncertainty, nan=0.0, posinf=50.0, neginf=0.0
        ).clamp(0.0, 50.0)
        z = uncertainty / (1.0 + uncertainty)

        valid_count = support.flatten(1).sum(dim=1).clamp_min(1.0)
        mean_error = (
            (error_target * support).flatten(1).sum(dim=1) / valid_count
        ).view(-1, 1, 1, 1)
        v = (
            error_target
            / (error_target + mean_error.clamp_min(1e-8))
        ).detach()
        calibration = self._masked_mean((z - v).abs(), support)
        correlation = self._pearson(z, error_target, support).clamp(-1.0, 1.0)
        rank = 1.0 - correlation
        fine = calibration + rank
        return {
            "calibration": calibration,
            "rank": rank,
            "fine": fine,
            "correlation": correlation,
            "uncertainty_mean": self._masked_mean(uncertainty, support),
            "error_mean": self._masked_mean(error_target, support),
        }

    @staticmethod
    def _strict_sar_fidelity_components(pred, target, mask, eps=1e-8):
        """SAR intensity and directional-gradient fidelity terms.

        The intensity term is |delta| + delta^2.  The directional terms use
        adjacent differences of delta.  Each term is normalized only by its
        own valid-pixel count; there are no legacy task coefficients here.
        """
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0).clamp(
            0.0, 1.0
        )
        delta = pred - target
        valid = mask.sum().clamp_min(eps)
        intensity = (
            (delta.abs() + delta.square()) * mask
        ).sum() / valid

        delta_x = delta[..., 1:] - delta[..., :-1]
        mask_x = mask[..., 1:] * mask[..., :-1]
        grad_x = (delta_x.abs() * mask_x).sum() / mask_x.sum().clamp_min(eps)

        delta_y = delta[..., 1:, :] - delta[..., :-1, :]
        mask_y = mask[..., 1:, :] * mask[..., :-1, :]
        grad_y = (delta_y.abs() * mask_y).sum() / mask_y.sum().clamp_min(eps)
        return intensity, grad_x, grad_y

    def _strict_clean_total_loss(
        self, image_rgb, image_sar, image_sar_warp, outputs
    ):
        """Compute only the five terms allowed by clean_task_level."""
        del image_rgb
        _, _, height, width = image_sar_warp.shape
        pred_map = self._compose_sampling_map(
            self.theta, outputs["dvf_modulated"], height, width
        )
        gt_map = self._resize_gt_map(self.gt_disp, height, width)
        error_map = pred_map - gt_map
        valid_mask = self._valid_registration_mask(
            image_sar_warp, self.theta, outputs["dvf_modulated"]
        )
        valid_mask_2d = valid_mask[:, 0, :, :]

        # These are exactly the existing affine and final-grid definitions.
        loss_aff = self._batch_four_point_rmse(
            self.theta, self.gt_tp, image_size=max(height, width)
        )
        loss_dense = _displacement_rmse_norm(error_map)
        self.loss_tp_ = loss_aff
        self.loss_disp_ = loss_dense
        self.loss_disp_valid_ = _masked_displacement_rmse_norm(
            error_map, valid_mask_2d
        )
        self.loss_disp_vec_rmse_px_ = _displacement_vector_rmse_px(
            error_map, height, width
        )

        loss_int, loss_grad_x, loss_grad_y = self._strict_sar_fidelity_components(
            self.image_sar_reg, image_sar, valid_mask
        )
        loss_fid = loss_int + loss_grad_x + loss_grad_y

        loss_cor, risk_corr, coarse_error = self._coarse_risk_rank(outputs)

        target = self._build_evidential_target(
            self.theta, gt_map, height, width
        )
        if target is None:
            target = torch.zeros_like(outputs["gamma"])
        scale_predictions = {"full": outputs}
        for name in ("half", "quarter"):
            if name not in outputs["scales"]:
                raise RuntimeError(
                    "strict_new is missing fine scale '%s'" % name
                )
            scale_predictions[name] = outputs["scales"][name]

        fine_objectives = {
            name: self._strict_fine_objective(
                prediction, target, outputs["affine_support"]
            )
            for name, prediction in scale_predictions.items()
        }
        loss_fine_by_scale = {
            name: item["fine"] for name, item in fine_objectives.items()
        }
        loss_fine = torch.stack(
            [loss_fine_by_scale[name] for name in ("full", "half", "quarter")]
        ).mean()
        loss_base = loss_aff + loss_dense
        weighted_fid = self.lambda_fid_clean * loss_fid
        weighted_cor = self.lambda_cor_clean * loss_cor
        weighted_fine = self.lambda_fine_clean * loss_fine
        total = loss_base + weighted_fid + weighted_cor + weighted_fine

        raw = {
            "L_aff": loss_aff,
            "L_dense": loss_dense,
            "L_base": loss_base,
            "L_int": loss_int,
            "L_grad_x": loss_grad_x,
            "L_grad_y": loss_grad_y,
            "L_fid": loss_fid,
            "L_cor": loss_cor,
            "L_fine_full": loss_fine_by_scale["full"],
            "L_fine_half": loss_fine_by_scale["half"],
            "L_fine_quarter": loss_fine_by_scale["quarter"],
            "L_fine": loss_fine,
            "weighted_base": loss_base,
            "weighted_fid": weighted_fid,
            "weighted_cor": weighted_cor,
            "weighted_fine": weighted_fine,
            "lambda_fid": total.new_tensor(self.lambda_fid_clean),
            "lambda_cor": total.new_tensor(self.lambda_cor_clean),
            "lambda_fine": total.new_tensor(self.lambda_fine_clean),
            "L_cal_full": fine_objectives["full"]["calibration"],
            "L_cal_half": fine_objectives["half"]["calibration"],
            "L_cal_quarter": fine_objectives["quarter"]["calibration"],
            "L_rank_full": fine_objectives["full"]["rank"],
            "L_rank_half": fine_objectives["half"]["rank"],
            "L_rank_quarter": fine_objectives["quarter"]["rank"],
            "fine_corr_full": fine_objectives["full"]["correlation"],
            "fine_corr_half": fine_objectives["half"]["correlation"],
            "fine_corr_quarter": fine_objectives["quarter"]["correlation"],
            "mean_uncertainty_full": fine_objectives["full"]["uncertainty_mean"],
            "mean_uncertainty_half": fine_objectives["half"]["uncertainty_mean"],
            "mean_uncertainty_quarter": fine_objectives["quarter"]["uncertainty_mean"],
            "mean_error_full": fine_objectives["full"]["error_mean"],
            "mean_error_half": fine_objectives["half"]["error_mean"],
            "mean_error_quarter": fine_objectives["quarter"]["error_mean"],
        }
        if self.numeric_checks:
            for name, value in {"L_total": total, **raw}.items():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(
                        "non-finite clean task-level loss term: %s" % name
                    )

        self.loss_tp = loss_aff.detach()
        self.loss_disp = loss_dense.detach()
        self.last_loss_components = {
            "L_total": total.detach(),
            "L_sim": total.detach().new_tensor(0.0),
            "L_evidential": total.detach().new_tensor(0.0),
            "L_GCL": total.detach().new_tensor(0.0),
            "L_DDS": total.detach().new_tensor(0.0),
            "L_conf_reg": total.detach().new_tensor(0.0),
            "L_evid_reg": total.detach().new_tensor(0.0),
            "L_unc_floor": total.detach().new_tensor(0.0),
            "L_unc_target": total.detach().new_tensor(0.0),
            "L_tp": loss_aff.detach(),
            "L_disp": loss_dense.detach(),
            "L_disp_valid": self.loss_disp_valid_.detach(),
            "L_disp_vec_rmse_px": self.loss_disp_vec_rmse_px_.detach(),
            "L_sar_fid": loss_fid.detach(),
            "L_sar_border": total.detach().new_tensor(0.0),
            "L_sar_mi": total.detach().new_tensor(0.0),
            "valid_ratio": valid_mask.detach().mean(),
            "theta_abs_max": self.theta.detach().abs().amax(),
            "gamma_abs_max": outputs["gamma"].detach().abs().amax(),
            "dvf_abs_max": outputs["dvf_modulated"].detach().abs().amax(),
            "R_mean": self.evidence_stats["R_mean"].detach(),
            "u_a_mean": self.evidence_stats["u_a_mean"].detach(),
            "u_e_mean": self.evidence_stats["u_e_mean"].detach(),
            "u_a_raw_mean": self.evidence_stats["u_a_raw_mean"].detach(),
            "u_e_raw_mean": self.evidence_stats["u_e_raw_mean"].detach(),
            "u_e_clip_ratio": self.evidence_stats["u_e_clip_ratio"].detach(),
            "eta_mean": self.evidence_stats["eta_mean"].detach(),
            "kappa_m1_mean": self.evidence_stats["kappa_m1_mean"].detach(),
            "rho_mean": self.evidence_stats["rho_mean"].detach(),
            "loss_design_clean": total.detach().new_tensor(1.0),
            **{name: value.detach() for name, value in raw.items()},
            "risk_error_corr": risk_corr.detach(),
            "coarse_match_error_px": coarse_error.detach(),
            "coarse_risk_mean": outputs["coarse_risk_map"].mean().detach(),
            "fusion_gate_mean": self._masked_mean(
                outputs["fusion_gate"], outputs["affine_support"]
            ).detach(),
            "grad_norm": self.last_grad_norm.detach().to(total.device),
            "skipped_steps": total.detach().new_tensor(
                float(self.last_step_skipped)
            ),
        }
        return total

    def _coarse_risk_rank(self, outputs):
        risk = outputs["coarse_risk_map"]
        batch, _, height, width = risk.shape
        expected = outputs["soft_match_position"]
        yy, xx = torch.meshgrid(
            torch.linspace(
                -1.0, 1.0, height,
                device=risk.device, dtype=risk.dtype,
            ),
            torch.linspace(
                -1.0, 1.0, width,
                device=risk.device, dtype=risk.dtype,
            ),
            indexing="ij",
        )
        source = torch.stack(
            [xx, yy, torch.ones_like(xx)], dim=-1
        ).reshape(1, -1, 3).expand(batch, -1, -1)
        bottom = self.gt_tp.new_tensor([0.0, 0.0, 1.0]).view(
            1, 1, 3
        ).expand(batch, -1, -1)
        inverse = torch.linalg.pinv(
            torch.cat([self.gt_tp.detach(), bottom], dim=1)
        )
        target_gt = torch.bmm(source, inverse.transpose(1, 2))[..., :2]
        scale = risk.new_tensor(
            [
                (self.image_sar_warp.shape[-1] - 1.0) / 2.0,
                (self.image_sar_warp.shape[-2] - 1.0) / 2.0,
            ]
        ).view(1, 1, 2)
        error_px = torch.linalg.vector_norm(
            (expected - target_gt) * scale, dim=-1
        ).view(batch, 1, height, width)
        valid = (
            (target_gt[..., 0].abs() <= 1.0)
            & (target_gt[..., 1].abs() <= 1.0)
        ).to(risk.dtype).view(batch, 1, height, width)
        if self._source_valid_mask is not None:
            source_valid = F.interpolate(
                self._source_valid_mask.to(risk),
                size=(height, width), mode="nearest",
            )
            valid = valid * (source_valid > 0.999).to(valid.dtype)
        correlation = self._pearson(risk, error_px.detach(), valid)
        return (
            (1.0 - correlation).clamp(0.0, 2.0),
            correlation,
            self._masked_mean(error_px, valid),
        )

    def _coarse_match_error_maps(self, outputs):
        risk = outputs["coarse_risk_map"]
        batch, _, height, width = risk.shape
        expected = outputs["soft_match_position"]
        yy, xx = torch.meshgrid(
            torch.linspace(
                -1.0, 1.0, height,
                device=risk.device, dtype=risk.dtype,
            ),
            torch.linspace(
                -1.0, 1.0, width,
                device=risk.device, dtype=risk.dtype,
            ),
            indexing="ij",
        )
        source = torch.stack(
            [xx, yy, torch.ones_like(xx)], dim=-1
        ).reshape(1, -1, 3).expand(batch, -1, -1)
        bottom = self.gt_tp.new_tensor([0.0, 0.0, 1.0]).view(
            1, 1, 3
        ).expand(batch, -1, -1)
        inverse = torch.linalg.pinv(
            torch.cat([self.gt_tp.detach(), bottom], dim=1)
        )
        target_gt = torch.bmm(source, inverse.transpose(1, 2))[..., :2]
        scale = risk.new_tensor(
            [
                (self.image_sar_warp.shape[-1] - 1.0) / 2.0,
                (self.image_sar_warp.shape[-2] - 1.0) / 2.0,
            ]
        ).view(1, 1, 2)
        error_px = torch.linalg.vector_norm(
            (expected - target_gt) * scale, dim=-1
        ).view(batch, 1, height, width)
        valid = (
            (target_gt[..., 0].abs() <= 1.0)
            & (target_gt[..., 1].abs() <= 1.0)
        ).to(risk.dtype).view(batch, 1, height, width)
        if self._source_valid_mask is not None:
            source_valid = F.interpolate(
                self._source_valid_mask.to(risk),
                size=(height, width), mode="nearest",
            )
            valid = valid * (source_valid > 0.999).to(valid.dtype)
        return error_px, valid

    @staticmethod
    def _tensor_range(value: torch.Tensor):
        detached = value.detach()
        return float(detached.amin().cpu()), float(detached.amax().cpu())

    def _validate_outputs(self, outputs: Dict[str, torch.Tensor]) -> None:
        finite_keys = (
            "coarse_risk_map",
            "R_raw",
            "D_main",
            "D_aux",
            "fusion_gate",
            "D_final",
        )
        for key in finite_keys:
            if not torch.isfinite(outputs[key]).all():
                raise FloatingPointError("non-finite values in %s" % key)
        for key in ("coarse_risk_map", "R_raw", "fusion_gate"):
            minimum, maximum = self._tensor_range(outputs[key])
            if minimum < -1e-5 or maximum > 1.0 + 1e-5:
                raise RuntimeError(
                    "%s range [%.6g, %.6g] is outside [0,1]"
                    % (key, minimum, maximum)
                )
        expected_shape = outputs["gamma"].shape
        for key in ("D_main", "D_aux", "D_final"):
            if outputs[key].shape != expected_shape:
                raise RuntimeError(
                    "%s shape %s does not match full gamma %s"
                    % (key, tuple(outputs[key].shape), tuple(expected_shape))
                )
        for prediction in outputs["scales"].values():
            if prediction["gamma"].shape[1] != 2:
                raise RuntimeError("multi-scale gamma must have two channels")

    def _forward_total_loss(
        self, image_rgb, image_sar, image_sar_warp, outputs
    ):
        if self.numeric_checks:
            self._validate_outputs(outputs)
        if self.loss_mode == "strict_new":
            return self._strict_clean_total_loss(
                image_rgb, image_sar, image_sar_warp, outputs
            )
        total = AdvancedADRNetWrapper._forward_total_loss(
            self, image_rgb, image_sar, image_sar_warp, outputs
        )
        loss_pack = self._last_loss_pack
        loss_sar_fid, loss_sar_border, loss_sar_mi = self._last_sar_losses
        height, width = image_sar_warp.shape[-2:]
        gt_map = self._resize_gt_map(self.gt_disp, height, width)
        target = self._build_evidential_target(
            self.theta, gt_map, height, width
        )
        if target is None:
            target = torch.zeros_like(outputs["gamma"])
        zero = total.new_tensor(0.0)

        if self.loss_mode == "new_loss":
            pred_map = self._compose_sampling_map(
                self.theta, outputs["dvf_modulated"], height, width
            )
            error_map = pred_map - gt_map
            valid_mask = self._valid_registration_mask(
                image_sar_warp, self.theta, outputs["dvf_modulated"]
            )

            l_aff = self.loss_tp_
            l_dense = self._pixel_vector_rmse(
                error_map, height, width
            )
            l_int, l_grad_x, l_grad_y = self._sar_fidelity_components(
                self.image_sar_reg, image_sar, valid_mask
            )
            l_fid = (l_int + l_grad_x + l_grad_y) / 3.0
            l_base = (l_aff + l_dense + l_fid) / 3.0

            l_cor = zero
            risk_error_correlation = zero
            coarse_match_error_px = zero
            if bool(int(getattr(self.config, "rg_coarse_risk", 1))):
                (
                    l_cor,
                    risk_error_correlation,
                    coarse_match_error_px,
                ) = self._coarse_risk_rank(outputs)

            if self.deterministic or self.nig_mode != "ms":
                raise RuntimeError(
                    "new_loss requires rg_nig_mode=ms and three fine scales"
                )
            scale_predictions = {"full": outputs}
            for name in ("half", "quarter"):
                if name not in outputs["scales"]:
                    raise RuntimeError(
                        "new_loss is missing fine scale '%s'" % name
                    )
                scale_predictions[name] = outputs["scales"][name]
            fine_objectives = {
                name: self._normalized_fine_objective(
                    prediction, target, outputs["affine_support"]
                )
                for name, prediction in scale_predictions.items()
            }
            l_fine_by_scale = {
                name: (item["calibration"] + item["rank"]) / 2.0
                for name, item in fine_objectives.items()
            }
            l_fine = torch.stack(
                [l_fine_by_scale[name] for name in ("full", "half", "quarter")]
            ).mean()

            weighted_base = self.lambda_base * l_base
            weighted_cor = self.lambda_cor * l_cor
            weighted_fine = self.lambda_fine * l_fine
            total = weighted_base + weighted_cor + weighted_fine

            new_terms = {
                "L_aff": l_aff,
                "L_dense": l_dense,
                "L_int": l_int,
                "L_grad_x": l_grad_x,
                "L_grad_y": l_grad_y,
                "L_fid": l_fid,
                "L_base": l_base,
                "L_cor": l_cor,
                "L_fine_full": l_fine_by_scale["full"],
                "L_fine_half": l_fine_by_scale["half"],
                "L_fine_quarter": l_fine_by_scale["quarter"],
                "L_fine": l_fine,
                "weighted_base": weighted_base,
                "weighted_cor": weighted_cor,
                "weighted_fine": weighted_fine,
                "new_lambda_base": total.new_tensor(self.lambda_base),
                "new_lambda_cor": total.new_tensor(self.lambda_cor),
                "new_lambda_fine": total.new_tensor(self.lambda_fine),
            }
            if self.numeric_checks:
                for name, value in new_terms.items():
                    if not torch.isfinite(value).all():
                        raise FloatingPointError(
                            "non-finite normalized loss term: %s" % name
                        )
                if not torch.isfinite(total).all():
                    raise FloatingPointError("non-finite normalized total loss")

            self.last_loss_components.update(
                {
                    "L_total": total.detach(),
                    "L_loss_mode_new": total.new_tensor(1.0),
                    **{name: value.detach() for name, value in new_terms.items()},
                    "risk_error_corr": risk_error_correlation.detach(),
                    "coarse_match_error_px": coarse_match_error_px.detach(),
                    "coarse_risk_mean": outputs["coarse_risk_map"].mean().detach(),
                    "fusion_gate_mean": self._masked_mean(
                        outputs["fusion_gate"], outputs["affine_support"]
                    ).detach(),
                }
            )
            return total

        full_objective = {
            key: zero for key in (
                "residual", "calibration", "rank", "correlation",
                "uncertainty_mean", "reliability_mean",
            )
        }
        auxiliary_residual = zero
        auxiliary_calibration = zero
        auxiliary_rank = zero
        auxiliary_correlation = zero
        if self.deterministic:
            full_objective["residual"] = self._masked_mean(
                (outputs["gamma"] - target).abs(),
                outputs["affine_support"],
            )
            total = total + float(
                getattr(self.config, "rg_w_full_gamma", 1.0)
            ) * full_objective["residual"]
        else:
            full_objective = self._scale_objectives(
                outputs, target, outputs["affine_support"]
            )
            total = (
                total
                + float(getattr(self.config, "rg_w_full_gamma", 1.0))
                * full_objective["residual"]
                + float(getattr(self.config, "rg_w_unc_cal", 0.25))
                * full_objective["calibration"]
                + float(getattr(self.config, "rg_w_unc_rank", 0.05))
                * full_objective["rank"]
            )

        if (
            not self.deterministic
            and self.nig_mode == "ms"
            and outputs["scales"]
        ):
            scale_objectives = [
                self._scale_objectives(
                    outputs["scales"][name],
                    target,
                    outputs["affine_support"],
                )
                for name in ("quarter", "half")
            ]
            auxiliary_residual = torch.stack(
                [item["residual"] for item in scale_objectives]
            ).mean()
            auxiliary_calibration = torch.stack(
                [item["calibration"] for item in scale_objectives]
            ).mean()
            auxiliary_rank = torch.stack(
                [item["rank"] for item in scale_objectives]
            ).mean()
            auxiliary_correlation = torch.stack(
                [item["correlation"] for item in scale_objectives]
            ).mean()
            total = (
                total
                + float(getattr(self.config, "rg_w_aux_gamma", 1.0))
                * auxiliary_residual
                + float(getattr(self.config, "rg_w_aux_unc_cal", 0.25))
                * auxiliary_calibration
                + float(getattr(self.config, "rg_w_aux_unc_rank", 0.05))
                * auxiliary_rank
            )

        risk_rank = zero
        risk_error_correlation = zero
        coarse_match_error_px = zero
        if bool(int(getattr(self.config, "rg_coarse_risk", 1))):
            (
                risk_rank,
                risk_error_correlation,
                coarse_match_error_px,
            ) = self._coarse_risk_rank(outputs)
            total = total + float(
                getattr(self.config, "rg_w_coarse_risk_rank", 0.05)
            ) * risk_rank
        compact_base = compact_coarse = compact_fine = zero
        if self.compact_loss:
            # Preserve the legacy compact objective for existing experiments.
            compact_base = (
                self.loss_tp_ + self.loss_disp_
                + 10.0 * loss_sar_fid + loss_sar_border
                + 0.05 * loss_pack["L_GCL"]
                + 0.01 * loss_pack["L_conf_reg"]
                + full_objective["residual"] + auxiliary_residual
            )
            compact_coarse = 0.05 * risk_rank
            compact_fine = (
                0.25 * (full_objective["calibration"] + auxiliary_calibration)
                + 0.05 * (full_objective["rank"] + auxiliary_rank)
            )
            if bool(int(getattr(self.config, "rg_equal_ms", 0))):
                compact_fine = zero
            total = (
                float(getattr(self.config, "rg_compact_w_base", 1.0)) * compact_base
                + float(getattr(self.config, "rg_compact_w_coarse", 1.0)) * compact_coarse
                + float(getattr(self.config, "rg_compact_w_fine", 1.0)) * compact_fine
            )
        self.last_loss_components.update(
            {
                "L_total": total.detach(),
                "L_evidential": zero.detach(),
                "L_full_gamma": full_objective["residual"].detach(),
                "L_aux_gamma": auxiliary_residual.detach(),
                "L_unc_cal": full_objective["calibration"].detach(),
                "L_unc_rank": full_objective["rank"].detach(),
                "L_aux_unc_cal": auxiliary_calibration.detach(),
                "L_aux_unc_rank": auxiliary_rank.detach(),
                "unc_error_corr": full_objective[
                    "correlation"
                ].detach(),
                "aux_unc_error_corr": auxiliary_correlation.detach(),
                "L_coarse_risk_rank": risk_rank.detach(),
                "risk_error_corr": risk_error_correlation.detach(),
                "coarse_match_error_px": coarse_match_error_px.detach(),
                "coarse_risk_mean": outputs[
                    "coarse_risk_map"
                ].mean().detach(),
                "fusion_gate_mean": self._masked_mean(
                    outputs["fusion_gate"], outputs["affine_support"]
                ).detach(),
                "full_uncertainty_mean": full_objective[
                    "uncertainty_mean"
                ].detach(),
                "full_reliability_mean": full_objective[
                    "reliability_mean"
                ].detach(),
                "D_main_abs": outputs["D_main"].abs().mean().detach(),
                "D_aux_abs": outputs["D_aux"].abs().mean().detach(),
                "D_final_abs": outputs["D_final"].abs().mean().detach(),
            }
        )
        if self.compact_loss:
            self.last_loss_components.update(
                {
                    "L_compact_coarse": compact_coarse.detach(),
                    "L_compact_fine": compact_fine.detach(),
                    "L_compact_base": compact_base.detach(),
                }
            )
        if self.geometry_guard:
            support = outputs["affine_support"]
            valid_mask = self._valid_registration_mask(
                image_sar_warp, self.theta, outputs["dvf_modulated"]
            )
            full_loss, full_stats = area_guard(
                outputs["gamma"] * support, valid_mask
            )
            final_loss, final_stats = area_guard(
                outputs["dvf_modulated"], valid_mask
            )
            geometry_loss = final_loss
            total = total + self.w_geometry * geometry_loss
            if self.numeric_checks and not torch.isfinite(total):
                raise FloatingPointError("non-finite geometry-guard loss")
            self.last_loss_components.update({
                "L_total": total.detach(),
                "L_geometry_guard": geometry_loss.detach(),
                "L_geometry_full": full_loss.detach(),
                "L_geometry_final": final_loss.detach(),
                "weighted_geometry": (self.w_geometry * geometry_loss).detach(),
                "fold_full_percent": full_stats["fold_percent"].detach(),
                "fold_final_percent": final_stats["fold_percent"].detach(),
                "compress_final_percent": final_stats["compress_percent"].detach(),
                "expand_final_percent": final_stats["expand_percent"].detach(),
            })
        return total

    @staticmethod
    def _pixel_epe(
        prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        height, width = prediction.shape[-2:]
        scale = prediction.new_tensor(
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0]
        ).view(1, 2, 1, 1)
        return torch.linalg.vector_norm(
            (prediction - target) * scale, dim=1, keepdim=True
        )

    @staticmethod
    def _spearman(
        value: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        value = value.reshape(-1)
        target = target.reshape(-1)
        if mask is not None:
            selected = mask.reshape(-1) > 0.5
            value = value[selected]
            target = target[selected]
        if value.numel() < 2:
            return value.new_tensor(0.0)
        value_rank = torch.empty_like(value)
        target_rank = torch.empty_like(target)
        value_rank[torch.argsort(value)] = torch.arange(
            value.numel(), device=value.device, dtype=value.dtype
        )
        target_rank[torch.argsort(target)] = torch.arange(
            target.numel(), device=target.device, dtype=target.dtype
        )
        value_rank = value_rank - value_rank.mean()
        target_rank = target_rank - target_rank.mean()
        return (value_rank * target_rank).sum() / (
            value_rank.square().sum().sqrt()
            * target_rank.square().sum().sqrt()
        ).clamp_min(1e-8)

    @torch.no_grad()
    def _build_diagnostics(self, outputs: Dict[str, torch.Tensor]) -> None:
        height, width = outputs["D_final"].shape[-2:]
        gt_map = self._resize_gt_map(self.gt_disp, height, width)
        pred_map = self._compose_sampling_map(
            self.theta, outputs["D_final"], height, width
        )
        sampling_error = pred_map - gt_map
        # The established Bright line/CMR protocol reports error at 512.
        sampling_scale = outputs["D_final"].new_tensor(
            [(512.0 - 1.0) / 2.0, (512.0 - 1.0) / 2.0]
        ).view(1, 1, 1, 2)
        sampling_error_px = torch.linalg.vector_norm(
            sampling_error * sampling_scale, dim=-1, keepdim=False
        ).unsqueeze(1)
        line_valid = self._valid_registration_mask(
            self.image_sar_warp, self.theta, outputs["D_final"]
        )
        target = self._build_evidential_target(
            self.theta, gt_map, height, width
        )
        if target is None:
            target = torch.zeros_like(outputs["D_final"])
        before_error = self._pixel_epe(outputs["D_main"], target)
        after_error = self._pixel_epe(outputs["D_final"], target)
        support = outputs["affine_support"]
        uncertainty = outputs["full_uncertainty_map"]
        spearman = self._spearman(uncertainty, after_error, support)
        coarse_match_error, coarse_match_valid = (
            self._coarse_match_error_maps(outputs)
        )

        self.interpretability_diagnostics = {
            "coarse_risk_map": outputs["coarse_risk_map"].detach(),
            "spatial_ambiguity_map": outputs[
                "spatial_ambiguity_map"
            ].detach(),
            "soft_cycle_risk_map": outputs[
                "soft_cycle_risk_map"
            ].detach(),
            "coarse_match_error_map": coarse_match_error.detach(),
            "coarse_match_valid_map": coarse_match_valid.detach(),
            "coarse_risk_aligned": outputs[
                "coarse_risk_aligned"
            ].detach(),
            "full_uncertainty_map": uncertainty.detach(),
            "full_reliability_map": outputs[
                "full_reliability_map"
            ].detach(),
            "D_main": outputs["D_main"].detach(),
            "D_aux": outputs["D_aux"].detach(),
            "fusion_gate": outputs["fusion_gate"].detach(),
            "precision_weight_full": outputs[
                "precision_weight_full"
            ].detach(),
            "precision_weight_half": outputs[
                "precision_weight_half"
            ].detach(),
            "precision_weight_quarter": outputs[
                "precision_weight_quarter"
            ].detach(),
            "D_final": outputs["D_final"].detach(),
            "affine_support": support.detach(),
            "epe_before_map": before_error.detach(),
            "epe_after_map": after_error.detach(),
            "epe_before_px": self._masked_map_mean(
                before_error, support
            ).detach(),
            "epe_after_px": self._masked_map_mean(
                after_error, support
            ).detach(),
            "uncertainty_error_spearman": spearman.detach(),
            # CMR-line protocol: prediction error selects pixels, while GT
            # sampling coordinates define the displayed correspondences.
            "line_pred_sampling_map": pred_map.detach(),
            "line_gt_sampling_map": gt_map.detach(),
            "line_error_px512": sampling_error_px.detach(),
            "line_valid_mask": line_valid.detach(),
        }
        self.last_numeric_checks = {
            "risk_range": self._tensor_range(outputs["coarse_risk_map"]),
            "reliability_range": self._tensor_range(outputs["R_raw"]),
            "gate_range": self._tensor_range(outputs["fusion_gate"]),
            "full_shape": tuple(outputs["D_final"].shape),
            "scale_shapes": {
                name: tuple(prediction["gamma"].shape)
                for name, prediction in outputs["scales"].items()
            },
            "dvf_units": "normalized align_corners=True grid offsets",
            "finite": all(
                bool(torch.isfinite(outputs[key]).all())
                for key in (
                    "coarse_risk_map",
                    "R_raw",
                    "fusion_gate",
                    "D_final",
                )
            ),
        }

    @staticmethod
    def _masked_map_mean(
        value: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return (value * mask).sum() / mask.sum().clamp_min(1e-8)

    def test_forward(
        self,
        image_rgb,
        image_sar,
        image_rgb_warp,
        image_sar_warp,
        gt_tp,
        gt_disp,
        image_rgb_warp_vis=None,
        image_sar_warp_vis=None,
    ):
        image_sar, self._reference_valid_mask = self._split_sar(image_sar)
        image_sar_warp, self._source_valid_mask = self._split_sar(
            image_sar_warp
        )
        result = AdvancedADRNetWrapper.test_forward(
            self,
            image_rgb,
            image_sar,
            image_rgb_warp,
            image_sar_warp,
            gt_tp,
            gt_disp,
            image_rgb_warp_vis=image_rgb_warp_vis,
            image_sar_warp_vis=image_sar_warp_vis,
        )
        self._build_diagnostics(self._latest_outputs)
        return result

    def _evidence_heads(self):
        return [
            head
            for head in (
                self.net.fine.evidence_head_full,
                self.net.fine.evidence_head_quarter,
                self.net.fine.evidence_head_half,
            )
            if head is not None
        ]

    def reset_eta_head(self):
        for head in self._evidence_heads():
            with torch.no_grad():
                for channel in (0, 3):
                    head.weight[channel].zero_()
        print("[Resume] reset split eta evidence channels")

    def reset_evidence_head(self):
        for head in self._evidence_heads():
            with torch.no_grad():
                head.weight.zero_()
                head.bias.zero_()
        print("[Resume] reset split evidence heads")
