"""Training utilities inherited by the DuRe-Reg wrapper."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.utils as KU
import kornia.geometry as K_geom

from advanced_adrnet import Advanced_ADRNet, LossManager
from modules.modules import get_scheduler
from modules.losses import mi_loss


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _masked_l1_mean(pred, target, mask, scale_factor=1.0, eps=1e-6):
    pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    mask = torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
    diff = torch.abs(pred - target) * mask
    valid = mask.sum()
    if valid.item() <= eps:
        return diff.new_tensor(0.0), diff.new_tensor(0.0)
    return diff.sum() * scale_factor / (valid + eps), valid / mask.numel()


def _displacement_cmr(error_disp, h, w, thresholds=(1.0, 3.0, 5.0), valid_mask=None):
    scale = error_disp.new_tensor([(w - 1) / 2.0, (h - 1) / 2.0]).view(1, 1, 1, 2)
    error_in_pixels = error_disp * scale
    error_norm = torch.norm(error_in_pixels, dim=-1)
    if valid_mask is None:
        return tuple((error_norm < thr).float().mean() for thr in thresholds)
    valid = (valid_mask > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return tuple((((error_norm < thr).float() * valid).sum() / denom) for thr in thresholds)


def _masked_displacement_mse(error_disp, valid_mask=None):
    error_sq = torch.sum(torch.abs(error_disp).pow(2), dim=-1)
    if valid_mask is None:
        return error_sq.mean()
    valid = (valid_mask > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return (error_sq * valid).sum() / denom


def _displacement_rmse_norm(error_disp):
    """Original ADRNet disp_rmse definition: RMSE over x/y normalized coordinates."""
    return torch.sqrt(torch.mean(error_disp.pow(2)) + 1e-12)


def _masked_displacement_rmse_norm(error_disp, valid_mask):
    valid = (valid_mask > 0.5).float()
    denom = (valid.sum() * error_disp.shape[-1]).clamp_min(1.0)
    error_sq = torch.sum(error_disp.pow(2), dim=-1)
    return torch.sqrt(((error_sq * valid).sum() / denom).clamp_min(0.0) + 1e-12)


def _displacement_vector_rmse_px(error_disp, h, w, valid_mask=None):
    scale = error_disp.new_tensor([(w - 1) / 2.0, (h - 1) / 2.0]).view(1, 1, 1, 2)
    error_px_sq = torch.sum(torch.abs(error_disp * scale).pow(2), dim=-1)
    if valid_mask is None:
        return torch.sqrt(error_px_sq.mean().clamp_min(0.0))
    valid = (valid_mask > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return torch.sqrt(((error_px_sq * valid).sum() / denom).clamp_min(0.0))


def _local_ncc_score(x, y, win=9, eps=1e-6):
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    b, c, _, _ = x.shape
    pad = win // 2
    weight = torch.ones((c, 1, win, win), device=x.device, dtype=x.dtype)

    x2 = x * x
    y2 = y * y
    xy = x * y

    x_sum = F.conv2d(x, weight, padding=pad, groups=c)
    y_sum = F.conv2d(y, weight, padding=pad, groups=c)
    x2_sum = F.conv2d(x2, weight, padding=pad, groups=c)
    y2_sum = F.conv2d(y2, weight, padding=pad, groups=c)
    xy_sum = F.conv2d(xy, weight, padding=pad, groups=c)

    win_size = float(win * win)
    x_mean = x_sum / win_size
    y_mean = y_sum / win_size

    cross = xy_sum - y_mean * x_sum - x_mean * y_sum + x_mean * y_mean * win_size
    x_var = x2_sum - 2.0 * x_mean * x_sum + x_mean * x_mean * win_size
    y_var = y2_sum - 2.0 * y_mean * y_sum + y_mean * y_mean * win_size

    denom = x_var.clamp_min(eps) * y_var.clamp_min(eps) + eps
    ncc = (cross * cross) / denom
    return torch.nan_to_num(ncc, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0).mean()


def _mutual_information_score(x, y, bins=64, eps=1e-8):
    """
    Histogram-based MI for evaluation (no gradient needed).
    x, y: [B, C, H, W], expected in [0, 1].
    """
    b = x.shape[0]
    x = torch.nan_to_num(x.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    y = torch.nan_to_num(y.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    mi_values = []
    edges = torch.linspace(0.0, 1.0, steps=bins + 1, device=x.device, dtype=x.dtype)

    for bi in range(b):
        xa = x[bi].reshape(-1)
        ya = y[bi].reshape(-1)

        x_bin = torch.bucketize(xa, edges, right=False) - 1
        y_bin = torch.bucketize(ya, edges, right=False) - 1
        x_bin = x_bin.clamp(0, bins - 1)
        y_bin = y_bin.clamp(0, bins - 1)

        joint_idx = x_bin * bins + y_bin
        joint_hist = torch.bincount(joint_idx, minlength=bins * bins).float().reshape(bins, bins)
        joint_prob = joint_hist / (joint_hist.sum() + eps)

        px = joint_prob.sum(dim=1, keepdim=True)
        py = joint_prob.sum(dim=0, keepdim=True)
        denom = px * py
        mi = torch.sum(joint_prob * torch.log((joint_prob + eps) / (denom + eps)))
        mi_values.append(mi)

    return torch.stack(mi_values).mean()


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------

class AdvancedADRNetWrapper(nn.Module):
    """
    Adapter that exposes the same training/test interface as the original
    ADRNet, while internally using the confidence-evidence pipeline.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config

        # ---- Core network ----
        self.net = Advanced_ADRNet(
            in_channels=1,
            loftr_feat_dim=getattr(config, "adv_loftr_feat_dim", 128),
            loftr_blocks=getattr(config, "adv_loftr_blocks", 2),
            loftr_heads=getattr(config, "adv_loftr_heads", 8),
            conf_temperature=getattr(config, "adv_conf_temperature", 0.1),
            use_confidence_weighting=bool(getattr(config, "adv_use_confidence_weighting", 1)),
            unet_base_channels=getattr(config, "adv_unet_base_channels", 32),
            use_coarse_conf_input=bool(getattr(config, "adv_use_coarse_conf_input", False)),
            reliability_floor=getattr(config, "adv_reliability_floor", 0.1),
            max_dvf=getattr(config, "adv_max_dvf", 0.2),
            max_evidence=getattr(config, "adv_max_evidence", 50.0),
            min_evidence=getattr(config, "adv_min_evidence", 0.0),
            min_rho=getattr(config, "adv_min_rho", 0.0),
            max_uncertainty=getattr(config, "adv_max_uncertainty", 50.0),
        )

        # ---- Loss manager ----
        self.loss_manager = LossManager(
            w_sim=getattr(config, "adv_w_sim", 0.0),
            w_evidential=getattr(config, "adv_w_evidential", 0.1),
            w_gcl=getattr(config, "adv_w_gcl", 0.05),
            w_conf_reg=getattr(config, "adv_w_conf_reg", 0.01),
            w_evid_reg=getattr(config, "adv_w_evid_reg", 0.01),
            w_unc_floor=getattr(config, "adv_w_unc_floor", 0.0),
            unc_floor=getattr(config, "adv_unc_floor", 0.5),
            w_unc_target=getattr(config, "adv_w_unc_target", 0.0),
            unc_target=getattr(config, "adv_unc_target", 3.0),
            ncc_window=getattr(config, "adv_ncc_window", 9),
        )
        self.l1_loss = nn.L1Loss()
        self.mi_loss = mi_loss()
        self.eps = 1e-6

        # ---- Optimiser ----
        lr = float(getattr(config, "lr", 1e-4))
        self.ADV_opt = torch.optim.Adam(
            self.net.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-5,
        )
        # Backward compatibility with original ADRNet training loop
        self.RES_opt = self.ADV_opt
        self.UN_opt = self.ADV_opt
        self.re_scale = float(getattr(config, "re_scale", 255.0))
        self.present_metric = str(getattr(config, "present_metric", "ncc"))
        self.grad_clip = float(getattr(config, "grad_clip", 5.0))
        self.skip_nonfinite_steps = bool(int(getattr(config, "skip_nonfinite_steps", 1)))
        self.supports_loss_dict = True
        self.parallel_return_loss_dict = False

        self.ADV_sch = None
        self.loss_tp = torch.tensor(0.0)
        self.loss_disp = torch.tensor(0.0)
        self.last_loss_components = {}
        self.last_step_skipped = False
        self.last_grad_norm = torch.tensor(0.0)
        self.last_nonfinite_reason = ""

    @staticmethod
    def _softplus_inverse(value):
        value = max(float(value), 1e-6)
        return math.log(math.expm1(value))

    def reset_eta_head(self):
        """Reinitialize only eta output channels when resuming from saturated evidence."""
        eta_init = max(float(getattr(self.config, "adv_eta_init", 0.2)), 1e-6)
        min_evidence = max(float(getattr(self.config, "adv_min_evidence", 0.0)), 0.0)
        eta_raw_init = max(eta_init - min_evidence, 1e-6)
        bias = self._softplus_inverse(eta_raw_init)
        head = self.net.fine.head
        with torch.no_grad():
            for channel in (1, 5):
                head.weight[channel].zero_()
                head.bias[channel].fill_(bias)
        for param in (head.weight, head.bias):
            self.ADV_opt.state.pop(param, None)
        print(f"[Resume] Reset eta head channels to eta_init={eta_init:.6f} (raw_bias={bias:.6f})")

    def reset_evidence_head(self):
        """Reinitialize eta/kappa/rho channels when resuming from collapsed evidence."""
        eta_init = max(float(getattr(self.config, "adv_eta_init", 0.2)), 1e-6)
        kappa_m1_init = max(float(getattr(self.config, "adv_kappa_m1_init", 1.0)), 1e-6)
        rho_init = max(float(getattr(self.config, "adv_rho_init", 0.5)), 1e-6)
        min_evidence = max(float(getattr(self.config, "adv_min_evidence", 0.0)), 0.0)
        min_rho = max(float(getattr(self.config, "adv_min_rho", 0.0)), 0.0)

        eta_bias = self._softplus_inverse(max(eta_init - min_evidence, 1e-6))
        kappa_bias = self._softplus_inverse(kappa_m1_init)
        rho_bias = self._softplus_inverse(max(rho_init - min_rho, 1e-6))
        head = self.net.fine.head
        with torch.no_grad():
            for channel, bias in (
                (1, eta_bias), (2, kappa_bias), (3, rho_bias),
                (5, eta_bias), (6, kappa_bias), (7, rho_bias),
            ):
                head.weight[channel].zero_()
                head.bias[channel].fill_(bias)
        for param in (head.weight, head.bias):
            self.ADV_opt.state.pop(param, None)
        print(
            "[Resume] Reset evidence head channels "
            f"(eta={eta_init:.6f}, kappa_m1={kappa_m1_init:.6f}, rho={rho_init:.6f})"
        )
        self.image_sar_reg_nointerp = None
        self.image_rgb_warp_vis = None
        self.image_sar_warp_vis = None

    # ---- Scheduler ----
    def set_scheduler(self, opts, now_ep=0):
        self.ADV_sch = get_scheduler(self.ADV_opt, opts, now_ep)

    def update_lr(self):
        if self.ADV_sch is not None:
            self.ADV_sch.step()

    # ---- Utilities ----
    @staticmethod
    def _normalize_for_vis(img):
        img_min = img.min()
        img_max = img.max()
        if (img_max - img_min) > 1e-6:
            return (img - img_min) / (img_max - img_min)
        return img

    @staticmethod
    def _stn_affine(img, theta, padding_mode="border", mode="bilinear"):
        grid = F.affine_grid(theta, img.size(), align_corners=True)
        return F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=True)

    @staticmethod
    def _warp_dvf(img, dvf, padding_mode="border", mode="bilinear"):
        b, _, h, w = img.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype),
            torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
        final_grid = base_grid + dvf.permute(0, 2, 3, 1)
        return F.grid_sample(
            img, final_grid, mode=mode,
            padding_mode=padding_mode, align_corners=True,
        )

    @staticmethod
    def _resize_gt_map(gt_disp, target_h, target_w):
        while gt_disp.dim() > 4:
            gt_disp = gt_disp.squeeze(1)
        if gt_disp.shape[1] == target_h and gt_disp.shape[2] == target_w:
            return gt_disp
        return F.interpolate(
            gt_disp.permute(0, 3, 1, 2), size=(target_h, target_w),
            mode="bilinear", align_corners=True,
        ).permute(0, 2, 3, 1)

    @staticmethod
    def _batch_four_point_rmse(tp_pre, tp_gt, image_size):
        tp_gt = tp_gt.to(device=tp_pre.device, dtype=tp_pre.dtype)
        corners = tp_pre.new_tensor(
            [[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]]
        )
        corners = corners.t().unsqueeze(0).repeat(tp_pre.shape[0], 1, 1)  # [B,3,4]
        pre_xy = torch.bmm(tp_pre, corners).transpose(1, 2)  # [B,4,2]
        gt_xy = torch.bmm(tp_gt, corners).transpose(1, 2)    # [B,4,2]
        pixel_scale = (float(image_size) - 1.0) / 2.0
        dist = torch.norm((pre_xy - gt_xy) * pixel_scale, dim=-1)
        return torch.sqrt(torch.mean(dist.pow(2)) + 1e-12)

    @staticmethod
    def _compose_sampling_map(theta, dvf, h, w):
        """Compose affine(theta) and DVF into a single sampling map.

        The composition order is: affine first, then DVF on top.
        Mathematically: composed(p) = affine_grid(p + dvf(p)).
        This is implemented by sampling the affine_grid at base_grid + dvf
        locations, which correctly handles rotation/scale/shear (not just
        translation).
        """
        b = theta.shape[0]
        base_grid = K_geom.create_meshgrid(h, w, device=theta.device, dtype=theta.dtype).repeat(b, 1, 1, 1)
        affine_grid = F.affine_grid(theta, torch.Size([b, 1, h, w]), align_corners=True)  # [B,H,W,2]
        final_grid = base_grid + dvf.permute(0, 2, 3, 1)                                   # [B,H,W,2]
        composed = F.grid_sample(
            affine_grid.permute(0, 3, 1, 2),
            final_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).permute(0, 2, 3, 1)
        return composed

    @staticmethod
    def _residual_dvf_target(theta, gt_map, h, w):
        """Dense residual target r where affine_theta(p + r) matches gt_map(p)."""
        theta = theta.reshape(-1, 2, 3)
        b = theta.shape[0]
        base_grid = K_geom.create_meshgrid(
            h, w, device=theta.device, dtype=theta.dtype,
        ).repeat(b, 1, 1, 1)
        gt_map = gt_map.to(device=theta.device, dtype=theta.dtype)

        theta_h = torch.eye(3, device=theta.device, dtype=theta.dtype).unsqueeze(0).repeat(b, 1, 1)
        theta_h[:, :2, :] = theta
        theta_inv = torch.linalg.pinv(theta_h)

        ones = torch.ones((b, h, w, 1), device=theta.device, dtype=theta.dtype)
        gt_h = torch.cat([gt_map, ones], dim=-1).reshape(b, h * w, 3).transpose(1, 2)
        pre_affine = torch.bmm(theta_inv[:, :2, :], gt_h).transpose(1, 2).reshape(b, h, w, 2)
        residual = pre_affine - base_grid
        residual = torch.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)
        return residual.permute(0, 3, 1, 2).contiguous()

    def _build_evidential_target(self, theta, gt_map, h, w):
        mode = str(getattr(self.config, "adv_evidential_target", "zero")).lower()
        if mode == "zero":
            return None
        if mode != "residual":
            raise ValueError(f"Unsupported adv_evidential_target: {mode}")
        return self._residual_dvf_target(theta.detach(), gt_map.detach(), h, w)

    # ---- Valid-domain SAR radiometric/structural distortion loss ----
    def _sar_fidelity_loss_simplified(self, pred, target, mask, eps=1e-6):
        """Two-term valid-domain SAR fidelity used by the simplified ablation.

        The fixed 1/2--1/2 internal split leaves only the external
        ``adv_w_sar_fid`` as a tunable loss weight: intensity fidelity plus
        local gradient fidelity. Invalid/padded samples never enter either
        term.
        """
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)

        valid = mask.sum()
        if valid.item() <= eps:
            return pred.new_tensor(0.0)

        intensity = (torch.abs(pred - target) * mask).sum() / (valid + eps)

        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_target = target[:, :, :, 1:] - target[:, :, :, :-1]
        dx_mask = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        dx_valid = dx_mask.sum()
        grad_x = pred.new_tensor(0.0)
        if dx_valid.item() > eps:
            grad_x = (torch.abs(dx_pred - dx_target) * dx_mask).sum() / (dx_valid + eps)

        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_target = target[:, :, 1:, :] - target[:, :, :-1, :]
        dy_mask = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        dy_valid = dy_mask.sum()
        grad_y = pred.new_tensor(0.0)
        if dy_valid.item() > eps:
            grad_y = (torch.abs(dy_pred - dy_target) * dy_mask).sum() / (dy_valid + eps)

        gradient = 0.5 * (grad_x + grad_y)
        return 0.5 * intensity + 0.5 * gradient

    def _sar_fidelity_loss(self, pred, target, mask, eps=1e-6):
        mode = str(getattr(self.config, "adv_sar_fidelity_mode", "legacy")).lower()
        if mode == "simplified":
            return self._sar_fidelity_loss_simplified(pred, target, mask, eps=eps)
        if mode != "legacy":
            raise ValueError("adv_sar_fidelity_mode must be 'legacy' or 'simplified'")
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)

        valid = mask.sum()
        if valid.item() <= eps:
            return pred.new_tensor(0.0)

        l1 = (torch.abs(pred - target) * mask).sum() / (valid + eps)
        l2 = ((pred - target).pow(2) * mask).sum() / (valid + eps)

        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_tgt = target[:, :, :, 1:] - target[:, :, :, :-1]
        dx_mask = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        dx_valid = dx_mask.sum()
        if dx_valid.item() > eps:
            grad_x = (torch.abs(dx_pred - dx_tgt) * dx_mask).sum() / (dx_valid + eps)
        else:
            grad_x = pred.new_tensor(0.0)

        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_tgt = target[:, :, 1:, :] - target[:, :, :-1, :]
        dy_mask = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        dy_valid = dy_mask.sum()
        if dy_valid.item() > eps:
            grad_y = (torch.abs(dy_pred - dy_tgt) * dy_mask).sum() / (dy_valid + eps)
        else:
            grad_y = pred.new_tensor(0.0)

        grad_loss = 0.5 * (grad_x + grad_y)
        return 0.1 * (l1 + l2) + 0.9 * grad_loss

    @staticmethod
    def _border_suppression(pred, valid_mask):
        invalid = (1.0 - valid_mask).clamp(0.0, 1.0)
        return (pred * invalid).mean()

    def _valid_registration_mask(self, image_sar_warp, theta, dvf):
        ones = torch.ones_like(image_sar_warp)
        gt_reg_mask = (
            self._stn_affine(ones, self.gt_tp, padding_mode="zeros", mode="nearest") > 0.5
        ).float()
        pred_aff_mask = self._stn_affine(ones, theta, padding_mode="zeros", mode="nearest")
        pred_reg_mask = (
            self._warp_dvf(pred_aff_mask, dvf, padding_mode="zeros", mode="nearest") > 0.5
        ).float()
        return gt_reg_mask * pred_reg_mask

    def _record_loss_components(self, total_loss, loss_pack, loss_tp, loss_disp,
                                loss_sar_fid, loss_sar_border, loss_sar_mi,
                                valid_mask, outputs, loss_disp_valid=None,
                                loss_disp_vec_rmse_px=None):
        zero = total_loss.detach().new_tensor(0.0)
        if loss_disp_valid is None:
            loss_disp_valid = zero
        if loss_disp_vec_rmse_px is None:
            loss_disp_vec_rmse_px = zero
        self.loss_tp = loss_tp.detach()
        self.loss_disp = loss_disp.detach()
        self.last_loss_components = {
            "L_total": total_loss.detach(),
            "L_sim": loss_pack.get("L_sim", zero).detach(),
            "L_evidential": loss_pack.get("L_evidential", zero).detach(),
            "L_GCL": loss_pack.get("L_GCL", zero).detach(),
            # Paper-facing name for the unchanged legacy GCL formula. Keep
            # L_GCL for checkpoint/log compatibility and old scripts.
            "L_DDS": loss_pack.get("L_GCL", zero).detach(),
            "L_conf_reg": loss_pack.get("L_conf_reg", zero).detach(),
            "L_evid_reg": loss_pack.get("L_evid_reg", zero).detach(),
            "L_unc_floor": loss_pack.get("L_unc_floor", zero).detach(),
            "L_unc_target": loss_pack.get("L_unc_target", zero).detach(),
            "L_tp": loss_tp.detach(),
            "L_disp": loss_disp.detach(),
            "L_disp_valid": loss_disp_valid.detach(),
            "L_disp_vec_rmse_px": loss_disp_vec_rmse_px.detach(),
            "L_sar_fid": loss_sar_fid.detach(),
            "L_sar_border": loss_sar_border.detach(),
            "L_sar_mi": loss_sar_mi.detach(),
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
            "grad_norm": self.last_grad_norm.detach().to(total_loss.device),
            "skipped_steps": total_loss.detach().new_tensor(float(self.last_step_skipped)),
        }

    def _loss_dict_for_parallel(self, total_loss):
        loss_dict = {"L_total": total_loss.reshape(1)}
        for key, value in self.last_loss_components.items():
            if key == "L_total":
                continue
            if hasattr(value, "to"):
                loss_dict[key] = value.to(
                    device=total_loss.device, dtype=total_loss.dtype,
                ).reshape(1)
        return loss_dict

    def _set_step_status(self, skipped, grad_norm=None, reason=""):
        self.last_step_skipped = bool(skipped)
        if grad_norm is None:
            grad_norm = torch.tensor(0.0)
        if not hasattr(grad_norm, "detach"):
            grad_norm = torch.tensor(float(grad_norm))
        self.last_grad_norm = grad_norm.detach().cpu()
        self.last_nonfinite_reason = str(reason)

    # ---- Main forward pass ----
    def _forward_once(self, image_rgb, image_sar, image_sar_warp):
        """
        Run the confidence-evidence pipeline once.
        Uses dvf_modulated (Rt * gamma) for the final warp.
        """
        outputs = self.net(image_src=image_sar_warp, image_tgt=image_rgb)

        self.theta = outputs["theta"]
        self.dvf_modulated = outputs["dvf_modulated"]
        self.dvf_unmodulated = outputs.get("dvf")
        self.sar_reg_aff = outputs["warped_affine"]

        # KEY CHANGE: use reliability-modulated warp as the primary output
        self.image_sar_reg = outputs["warped_final"]
        self.image_sar_reg_unmodulated = outputs.get("warped_final_unmodulated")

        self.image_rgb_reg = image_rgb
        self.rgb_reg_aff = image_rgb

        # Store evidence statistics for logging
        self.evidence_stats = {
            "R_mean": outputs["R"].mean().detach(),
            "u_a_mean": outputs["u_a"].mean().detach(),
            "u_e_mean": outputs["u_e"].mean().detach(),
            "u_a_raw_mean": outputs.get("u_a_raw", outputs["u_a"]).mean().detach(),
            "u_e_raw_mean": outputs.get("u_e_raw", outputs["u_e"]).mean().detach(),
            "u_e_clip_ratio": outputs.get(
                "u_e_clip_ratio", torch.zeros_like(outputs["u_e"])
            ).mean().detach(),
            "eta_mean": outputs["eta"].mean().detach(),
            "kappa_m1_mean": (outputs["kappa"] - 1.0).mean().detach(),
            "rho_mean": outputs["rho"].mean().detach(),
        }
        if outputs.get("conf_map") is not None:
            self.evidence_stats["conf_mean"] = outputs["conf_map"].mean().detach()

        return outputs

    # ---- Training step ----
    def forward(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, gt_disp,
                return_loss_dict=False):
        """DataParallel-compatible: compute total_loss only (no zero_grad/backward/step)."""
        self.image_rgb = image_rgb
        self.image_sar = image_sar
        self.image_rgb_warp = image_rgb_warp
        self.image_sar_warp = image_sar_warp
        self.gt_tp = gt_tp.reshape(-1, 2, 3).to(device=image_rgb.device, dtype=image_rgb.dtype)
        self.gt_disp = gt_disp.to(device=image_rgb.device, dtype=image_rgb.dtype)
        # _forward_once runs coarse+fine, stores self.image_sar_reg/theta etc.
        outputs = self._forward_once(image_rgb, image_sar, image_sar_warp)
        total_loss = self._forward_total_loss(image_rgb, image_sar, image_sar_warp, outputs)
        if return_loss_dict or self.parallel_return_loss_dict:
            return self._loss_dict_for_parallel(total_loss)
        return total_loss

    def _forward_total_loss(self, image_rgb, image_sar, image_sar_warp, outputs):
        """Compute total loss and store loss components (no optimizer ops)."""
        _, _, h, w = image_sar_warp.shape
        pred_map = self._compose_sampling_map(self.theta, outputs["dvf_modulated"], h, w)
        gt_map = self._resize_gt_map(self.gt_disp, h, w)
        error_map = pred_map - gt_map
        evidential_target = self._build_evidential_target(self.theta, gt_map, h, w)
        loss_pack = self.loss_manager(outputs, image_rgb, pseudo_gt_dvf=evidential_target)
        valid_mask = self._valid_registration_mask(image_sar_warp, self.theta, outputs["dvf_modulated"])
        valid_mask_2d = valid_mask[:, 0, :, :]
        self.loss_disp_ = _displacement_rmse_norm(error_map)
        self.loss_disp_valid_ = _masked_displacement_rmse_norm(error_map, valid_mask_2d)
        self.loss_disp_vec_rmse_px_ = _displacement_vector_rmse_px(error_map, h, w)
        self.loss_tp_ = self._batch_four_point_rmse(self.theta, self.gt_tp, image_size=max(h, w))
        loss_sar_fid = self._sar_fidelity_loss(self.image_sar_reg, image_sar, valid_mask)
        loss_sar_border = self._border_suppression(self.image_sar_reg, valid_mask)
        if valid_mask.sum().item() > 16.0 and float(getattr(self.config, "adv_w_sar_mi", 0.0)) != 0.0:
            loss_sar_mi = self.mi_loss(
                (torch.nan_to_num(self.image_sar_reg, nan=0.0, posinf=0.0, neginf=0.0) * valid_mask).clamp(0.0, 1.0),
                (torch.nan_to_num(image_sar, nan=0.0, posinf=0.0, neginf=0.0) * valid_mask).clamp(0.0, 1.0),
            )
        else:
            loss_sar_mi = self.image_sar_reg.new_tensor(0.0)
        total_loss = (
            loss_pack["total_loss"]
            + float(getattr(self.config, "adv_w_tp", 1.0)) * self.loss_tp_
            + float(getattr(self.config, "adv_w_disp", 1.0)) * self.loss_disp_
            + float(getattr(self.config, "adv_w_sar_fid", 10.0)) * loss_sar_fid
            + float(getattr(self.config, "adv_w_sar_border", 1.0)) * loss_sar_border
            + float(getattr(self.config, "adv_w_sar_mi", 0.0)) * loss_sar_mi
        )
        # Keep differentiable raw terms for optional objective adapters. The
        # public log remains detached; this cache is consumed immediately by
        # the compact risk wrapper and is replaced on every forward pass.
        self._last_loss_pack = loss_pack
        self._last_sar_losses = (loss_sar_fid, loss_sar_border, loss_sar_mi)
        self._record_loss_components(
            total_loss, loss_pack, self.loss_tp_, self.loss_disp_,
            loss_sar_fid, loss_sar_border, loss_sar_mi, valid_mask, outputs,
            loss_disp_valid=self.loss_disp_valid_,
            loss_disp_vec_rmse_px=self.loss_disp_vec_rmse_px_,
        )
        return total_loss

    def update_RF(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, gt_disp):
        self.image_rgb = image_rgb
        self.image_sar = image_sar
        self.image_rgb_warp = image_rgb_warp
        self.image_sar_warp = image_sar_warp
        self.gt_tp = gt_tp.reshape(-1, 2, 3).to(device=image_rgb.device, dtype=image_rgb.dtype)
        self.gt_disp = gt_disp.to(device=image_rgb.device, dtype=image_rgb.dtype)

        self.ADV_opt.zero_grad(set_to_none=True)
        outputs = self._forward_once(image_rgb, image_sar, image_sar_warp)
        _, _, h, w = image_sar_warp.shape

        # ---- Displacement error (using modulated DVF) ----
        pred_map = self._compose_sampling_map(self.theta, outputs["dvf_modulated"], h, w)
        gt_map = self._resize_gt_map(self.gt_disp, h, w)
        error_map = pred_map - gt_map

        # ---- Loss manager (NCC + evidential + GCL + conf_reg + evid_reg) ----
        evidential_target = self._build_evidential_target(self.theta, gt_map, h, w)
        loss_pack = self.loss_manager(outputs, image_rgb, pseudo_gt_dvf=evidential_target)

        # ---- SAR fidelity losses (from advanced_sarfid) ----
        valid_mask = self._valid_registration_mask(image_sar_warp, self.theta, outputs["dvf_modulated"])
        valid_mask_2d = valid_mask[:, 0, :, :]
        loss_disp = _displacement_rmse_norm(error_map)
        loss_disp_valid = _masked_displacement_rmse_norm(error_map, valid_mask_2d)
        loss_disp_vec_rmse_px = _displacement_vector_rmse_px(error_map, h, w)
        loss_tp = self._batch_four_point_rmse(self.theta, self.gt_tp, image_size=max(h, w))

        loss_sar_fid = self._sar_fidelity_loss(
            self.image_sar_reg, image_sar, valid_mask, eps=self.eps,
        )
        loss_sar_border = self._border_suppression(self.image_sar_reg, valid_mask)
        if valid_mask.sum().item() > 16.0 and float(getattr(self.config, "adv_w_sar_mi", 0.0)) != 0.0:
            loss_sar_mi = self.mi_loss(
                (torch.nan_to_num(self.image_sar_reg, nan=0.0, posinf=0.0, neginf=0.0) * valid_mask).clamp(0.0, 1.0),
                (torch.nan_to_num(image_sar, nan=0.0, posinf=0.0, neginf=0.0) * valid_mask).clamp(0.0, 1.0),
            )
        else:
            loss_sar_mi = self.image_sar_reg.new_tensor(0.0)

        # ---- Total loss ----
        total_loss = (
            loss_pack["total_loss"]
            + float(getattr(self.config, "adv_w_tp", 1.0)) * loss_tp
            + float(getattr(self.config, "adv_w_disp", 1.0)) * loss_disp
            + float(getattr(self.config, "adv_w_sar_fid", 10.0)) * loss_sar_fid
            + float(getattr(self.config, "adv_w_sar_border", 1.0)) * loss_sar_border
            + float(getattr(self.config, "adv_w_sar_mi", 0.0)) * loss_sar_mi
        )
        self._record_loss_components(
            total_loss, loss_pack, loss_tp, loss_disp,
            loss_sar_fid, loss_sar_border, loss_sar_mi, valid_mask, outputs,
            loss_disp_valid=loss_disp_valid,
            loss_disp_vec_rmse_px=loss_disp_vec_rmse_px,
        )

        if self.skip_nonfinite_steps and not torch.isfinite(total_loss):
            self._set_step_status(True, reason="nonfinite_loss")
            self.ADV_opt.zero_grad(set_to_none=True)
            self._record_loss_components(
                total_loss, loss_pack, loss_tp, loss_disp,
                loss_sar_fid, loss_sar_border, loss_sar_mi, valid_mask, outputs,
                loss_disp_valid=loss_disp_valid,
                loss_disp_vec_rmse_px=loss_disp_vec_rmse_px,
            )
            return False

        total_loss.backward()
        if self.grad_clip > 0:
            grad_norm = nn.utils.clip_grad_norm_(
                self.net.parameters(), self.grad_clip, error_if_nonfinite=False)
        else:
            grad_norm = total_loss.detach().new_tensor(0.0)
        if self.skip_nonfinite_steps and not torch.isfinite(grad_norm):
            self._set_step_status(True, grad_norm=grad_norm, reason="nonfinite_grad")
            self.ADV_opt.zero_grad(set_to_none=True)
            self._record_loss_components(
                total_loss, loss_pack, loss_tp, loss_disp,
                loss_sar_fid, loss_sar_border, loss_sar_mi, valid_mask, outputs,
                loss_disp_valid=loss_disp_valid,
                loss_disp_vec_rmse_px=loss_disp_vec_rmse_px,
            )
            return False

        self.ADV_opt.step()
        self._set_step_status(False, grad_norm=grad_norm)
        self._record_loss_components(
            total_loss, loss_pack, loss_tp, loss_disp,
            loss_sar_fid, loss_sar_border, loss_sar_mi, valid_mask, outputs,
            loss_disp_valid=loss_disp_valid,
            loss_disp_vec_rmse_px=loss_disp_vec_rmse_px,
        )
        return True

    # ---- Test step ----
    def test_forward(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, gt_disp,
                     image_rgb_warp_vis=None, image_sar_warp_vis=None):
        self.image_rgb = image_rgb
        self.image_sar = image_sar
        self.image_rgb_warp = image_rgb_warp
        self.image_sar_warp = image_sar_warp
        self.image_rgb_warp_vis = image_rgb_warp_vis if image_rgb_warp_vis is not None else image_rgb_warp
        self.image_sar_warp_vis = image_sar_warp_vis if image_sar_warp_vis is not None else image_sar_warp
        self.gt_tp = gt_tp.reshape(-1, 2, 3).to(device=image_rgb.device, dtype=image_rgb.dtype)
        self.gt_disp = gt_disp.to(device=image_rgb.device, dtype=image_rgb.dtype)

        outputs = self._forward_once(image_rgb, image_sar, image_sar_warp)
        _, _, h, w = image_sar_warp.shape

        # Displacement error using dvf_modulated
        pred_map = self._compose_sampling_map(self.theta, outputs["dvf_modulated"], h, w)
        gt_map = self._resize_gt_map(self.gt_disp, h, w)
        error_map = pred_map - gt_map

        cor_rmse = self._batch_four_point_rmse(self.theta, self.gt_tp, image_size=max(h, w))

        sar_re = self.l1_loss(
            torch.nan_to_num(self.image_sar_reg, nan=0.0, posinf=0.0, neginf=0.0) * self.re_scale,
            torch.nan_to_num(image_sar, nan=0.0, posinf=0.0, neginf=0.0) * self.re_scale,
        )

        valid_mask = self._valid_registration_mask(image_sar_warp, self.theta, outputs["dvf_modulated"])
        valid_mask_2d = valid_mask[:, 0, :, :]
        disp_rmse = _displacement_rmse_norm(error_map)
        disp_valid = _masked_displacement_rmse_norm(error_map, valid_mask_2d)
        disp_vec_rmse_px = _displacement_vector_rmse_px(error_map, h, w)
        sar_re_masked, valid_ratio = _masked_l1_mean(
            self.image_sar_reg, image_sar, valid_mask, scale_factor=self.re_scale,
        )

        cmr_1, cmr_3, cmr_5 = _displacement_cmr(error_map, h, w)
        full_size = int(getattr(self.config, "full_size", max(h, w)))
        if h != full_size or w != full_size:
            disp_err_1024 = F.interpolate(
                error_map.permute(0, 3, 1, 2),
                size=(full_size, full_size),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            cmr_1_1024, cmr_3_1024, cmr_5_1024 = _displacement_cmr(
                disp_err_1024, full_size, full_size)
            disp_vec_rmse_px_1024 = _displacement_vector_rmse_px(
                disp_err_1024, full_size, full_size)
        else:
            cmr_1_1024, cmr_3_1024, cmr_5_1024 = cmr_1, cmr_3, cmr_5
            disp_vec_rmse_px_1024 = disp_vec_rmse_px
        self.last_disp_rmse_norm = disp_rmse.detach()
        self.last_disp_valid = disp_valid.detach()
        self.last_disp_vec_rmse_px512 = disp_vec_rmse_px.detach()
        self.last_disp_vec_rmse_px1024 = disp_vec_rmse_px_1024.detach()

        # No-interpolation (nearest) result for validation visualisation
        sar_aff_nointerp = self._stn_affine(
            self.image_sar_warp_vis, self.theta, padding_mode="zeros", mode="nearest",
        )
        self.image_sar_reg_nointerp = self._warp_dvf(
            sar_aff_nointerp, outputs["dvf_modulated"], padding_mode="zeros", mode="nearest",
        )

        # Presentation-quality metrics
        window = int(getattr(self.config, "adv_ncc_window", 9))
        present_ncc = _local_ncc_score(self.image_sar_reg, image_rgb, win=window)
        present_mi = _mutual_information_score(
            self.image_sar_reg, image_rgb,
            bins=int(getattr(self.config, "present_mi_bins", 64)),
        )

        return (
            self.image_sar_reg,
            cor_rmse,
            disp_rmse,
            sar_re,
            sar_re_masked,
            valid_ratio,
            cmr_1,
            cmr_3,
            cmr_5,
            valid_mask,
            cmr_1_1024,
            cmr_3_1024,
            cmr_5_1024,
            present_ncc,
            present_mi,
        )

    # ---- Save / Load ----
    def save(self, filename, epoch=None):
        state = {
            "ADV_NET": self.net.state_dict(),
            "ADV_OPT": self.ADV_opt.state_dict(),
            "config": vars(self.config) if self.config is not None else {},
        }
        if epoch is not None:
            state["epoch"] = int(epoch)
        torch.save(state, filename)

    def load(self, filename, map_location="cpu", strict=True, load_optimizer=True):
        checkpoint = torch.load(filename, map_location=map_location)
        self.net.load_state_dict(checkpoint["ADV_NET"], strict=strict)
        if load_optimizer and "ADV_OPT" in checkpoint:
            self.ADV_opt.load_state_dict(checkpoint["ADV_OPT"])
        if bool(int(getattr(self.config, "resume_reset_evidence_head", 0))):
            self.reset_evidence_head()
        elif bool(int(getattr(self.config, "resume_reset_eta_head", 0))):
            self.reset_eta_head()
        return checkpoint

    # ---- Visualisation ----
    def assemble_outputs(self):
        images = [
            self._normalize_for_vis(self.image_sar)[0:1],
            self._normalize_for_vis(
                self.image_sar_warp_vis if self.image_sar_warp_vis is not None else self.image_sar_warp
            )[0:1],
            self._normalize_for_vis(self.sar_reg_aff)[0:1],
            self._normalize_for_vis(self.image_sar_reg)[0:1],
            self._normalize_for_vis(self.image_rgb)[0:1],
            self._normalize_for_vis(
                self.image_rgb_warp_vis if self.image_rgb_warp_vis is not None else self.image_rgb_warp
            )[0:1],
            self._normalize_for_vis(self.rgb_reg_aff)[0:1],
            self._normalize_for_vis(self.image_rgb_reg)[0:1],
        ]
        h, w = images[0].shape[2], images[0].shape[3]
        resized = [F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False)
                   for img in images]
        row1 = torch.cat(resized[0:4], dim=3)
        row2 = torch.cat(resized[4:8], dim=3)
        return torch.cat([row1, row2], dim=2)
