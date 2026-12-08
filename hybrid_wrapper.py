"""
Hybrid Wrapper: Confidence-weighted LoFTR (coarse) + Deterministic UNet (fine).
Uses the SAME encoder-decoder architecture as EvidentialUNet but with a 2-channel
deterministic DVF head — testing contribution of evidence/reliability module alone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from advanced_adrnet import LoFTRAffine, Down, Up, ConvBlock
from modules.modules import get_scheduler


# ---------------------------------------------------------------------------
# Utility functions (match advanced_model_wrapper exactly)
# ---------------------------------------------------------------------------
def _to_float_tensor(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

def _masked_l1_mean(pred, target, mask, scale_factor=1.0, eps=1e-6):
    pred = _to_float_tensor(pred)
    target = _to_float_tensor(target)
    mask = _to_float_tensor(mask)
    diff = torch.abs(pred - target) * mask
    valid = mask.sum()
    if valid.item() <= eps:
        return diff.new_tensor(0.0), diff.new_tensor(0.0)
    return diff.sum() * scale_factor / (valid + eps), valid / mask.numel()

def _displacement_cmr(error_disp, h, w, thresholds=(1.0, 3.0, 5.0), valid_mask=None):
    scale = error_disp.new_tensor([(w - 1) / 2.0, (h - 1) / 2.0]).view(1, 1, 1, 2)
    error_norm = torch.norm(error_disp * scale, dim=-1)
    if valid_mask is None:
        return tuple((error_norm < thr).float().mean() for thr in thresholds)
    valid = (valid_mask > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return tuple((((error_norm < thr).float() * valid).sum() / denom) for thr in thresholds)


def _displacement_rmse_norm(error_disp):
    """Original ADRNet displacement RMSE in normalized x/y coordinates."""
    error_disp = _to_float_tensor(error_disp)
    return torch.sqrt(torch.mean(error_disp.pow(2)) + 1e-12)


def _masked_displacement_rmse_norm(error_disp, valid_mask):
    error_disp = _to_float_tensor(error_disp)
    valid = (_to_float_tensor(valid_mask) > 0.5).float()
    denom = (valid.sum() * error_disp.shape[-1]).clamp_min(1.0)
    error_sq = torch.sum(error_disp.pow(2), dim=-1)
    return torch.sqrt(((error_sq * valid).sum() / denom).clamp_min(0.0) + 1e-12)


def _displacement_vector_rmse_px(error_disp, h, w, valid_mask=None):
    error_disp = _to_float_tensor(error_disp)
    scale = error_disp.new_tensor([(w - 1) / 2.0, (h - 1) / 2.0]).view(1, 1, 1, 2)
    error_px_sq = torch.sum(torch.abs(error_disp * scale).pow(2), dim=-1)
    if valid_mask is None:
        return torch.sqrt(error_px_sq.mean().clamp_min(0.0))
    valid = (_to_float_tensor(valid_mask) > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return torch.sqrt(((error_px_sq * valid).sum() / denom).clamp_min(0.0))

def _local_ncc_score(x, y, win=9, eps=1e-6):
    b, c, _, _ = x.shape
    pad = win // 2
    weight = torch.ones((c, 1, win, win), device=x.device, dtype=x.dtype)
    x2, y2, xy = x * x, y * y, x * y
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
    ncc = (cross * cross) / (x_var * y_var + eps)
    return ncc.mean()


# ---------------------------------------------------------------------------
# Deterministic UNet — same encoder-decoder as EvidentialUNet, 2-ch output
# ---------------------------------------------------------------------------
class DeterministicUNet(nn.Module):
    """Same 3-level encoder-decoder as EvidentialUNet, 2-ch deterministic head."""

    def __init__(self, in_channels: int = 2, base_channels: int = 32, max_dvf=None):
        super().__init__()
        self.max_dvf = None if max_dvf is None else float(max_dvf)
        self.enc1 = Down(in_channels, base_channels)
        self.enc2 = Down(base_channels, base_channels * 2)
        self.enc3 = Down(base_channels * 2, base_channels * 4)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)

        self.dec3 = Up(base_channels * 8, base_channels * 4, base_channels * 4)
        self.dec2 = Up(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1 = Up(base_channels * 2, base_channels, base_channels)

        # Deterministic DVF head — output near-zero at init
        self.dvf_head = nn.Conv2d(base_channels, 2, kernel_size=1)
        nn.init.zeros_(self.dvf_head.weight)
        nn.init.zeros_(self.dvf_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, x = self.enc1(x)       # s1=[B, base, H, W],  x=[B, base, H/2, W/2]
        s2, x = self.enc2(x)       # s2=[B, base*2, H/2, W/2], x=[B, base*2, H/4, W/4]
        s3, x = self.enc3(x)       # s3=[B, base*4, H/4, W/4], x=[B, base*4, H/8, W/8]
        x = self.bottleneck(x)      # [B, base*8, H/8, W/8]
        x = self.dec3(x, s3)        # [B, base*4, H/4, W/4]
        x = self.dec2(x, s2)        # [B, base*2, H/2, W/2]
        x = self.dec1(x, s1)        # [B, base, H, W]
        dvf = self.dvf_head(x)
        if self.max_dvf is not None:
            dvf = torch.tanh(dvf) * self.max_dvf
        return dvf


# ---------------------------------------------------------------------------
# Hybrid Wrapper: Confidence LoFTR + DeterministicUNet
# ---------------------------------------------------------------------------
class HybridWrapper(nn.Module):
    """Confidence-Weighted LoFTR + DeterministicUNet (no evidence/reliability)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.eps = 1e-6
        self.re_scale = float(getattr(config, "re_scale", 255.0))

        # ---- Coarse: Confidence-weighted LoFTR ---------------------------------
        self.coarse = LoFTRAffine(
            in_channels=1,
            feat_dim=int(getattr(config, "adv_loftr_feat_dim", 128)),
            num_blocks=int(getattr(config, "adv_loftr_blocks", 2)),
            num_heads=int(getattr(config, "adv_loftr_heads", 8)),
            conf_temperature=float(getattr(config, "adv_conf_temperature", 0.1)),
            use_confidence_weighting=bool(getattr(config, "adv_use_confidence_weighting", 1)),
        )

        # ---- Fine: Deterministic UNet (same backbone as EvidentialUNet) ---------
        bound_dvf = bool(int(getattr(config, "adv_bound_deterministic_dvf", 0)))
        self.fine = DeterministicUNet(
            in_channels=2,
            base_channels=int(getattr(config, "adv_unet_base_channels", 32)),
            max_dvf=float(getattr(config, "adv_max_dvf", 0.2)) if bound_dvf else None,
        )

        # ---- Optimiser -----------------------------------------------------------
        params = list(self.coarse.parameters()) + list(self.fine.parameters())
        lr = float(getattr(config, "lr", 1e-4))
        self.HYB_opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=1e-5)
        self.ADV_opt = self.HYB_opt
        self.RES_opt = self.HYB_opt                              # train.py compat
        self.UN_opt = self.HYB_opt
        self.HYB_sch = None
        self.ADV_sch = self.HYB_sch

        # ---- Loss weights ---------------------------------------------------------
        self.w_tp = float(getattr(config, "adv_w_tp", 1.0))
        self.w_disp = float(getattr(config, "adv_w_disp", 1.0))
        self.w_sar_fid = float(getattr(config, "adv_w_sar_fid", 10.0))
        self.w_sar_border = float(getattr(config, "adv_w_sar_border", 1.0))
        self.w_gcl = float(getattr(config, "adv_w_gcl", 0.05))
        self.w_dvf_l2 = float(getattr(config, "adv_w_dvf_l2", 0.02))

        self.l1_loss = nn.L1Loss()
        self.loss_tp = torch.tensor(0.0)
        self.loss_disp = torch.tensor(0.0)
        self.last_loss_components = {}
        self.supports_loss_dict = True
        self.parallel_return_loss_dict = False

        # ---- Image storage (for visualisation) -----------------------------------
        self.image_sar = None
        self.image_sar_warp = None
        self.image_rgb = None
        self.image_rgb_warp = None
        self.image_sar_reg = None
        self.image_sar_reg_nointerp = None
        self.sar_reg_aff = None
        self.rgb_reg_aff = None
        self.image_rgb_reg = None
        # Deterministic ablations have no reliability modulation. This alias keeps
        # their validation/visualisation interface identical to the full model.
        self.dvf_modulated = None
        self.last_disp_valid = None
        self.last_disp_vec_rmse_px512 = None
        self.last_disp_vec_rmse_px1024 = None

    # -------------------------------------------------------------------
    #  Scheduler
    # -------------------------------------------------------------------
    def set_scheduler(self, opts, now_ep=0):
        self.ADV_sch = get_scheduler(self.ADV_opt, opts, now_ep)
        self.HYB_sch = self.ADV_sch

    def update_lr(self):
        if self.ADV_sch is not None:
            self.ADV_sch.step()

    # -------------------------------------------------------------------
    #  Static helpers (identical to advanced_model_wrapper)
    # -------------------------------------------------------------------
    @staticmethod
    def _stn_affine(img, theta, padding_mode="zeros", mode="bilinear"):
        grid = F.affine_grid(theta, img.size(), align_corners=True)
        return F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=True)

    @staticmethod
    def _warp_by_dvf(img, dvf, padding_mode="zeros", mode="bilinear"):
        b, _, h, w = img.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype),
            torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
        final_grid = base_grid + dvf.permute(0, 2, 3, 1)
        return F.grid_sample(img, final_grid, mode=mode, padding_mode=padding_mode, align_corners=True)

    @staticmethod
    def _warp_dvf(img, dvf, padding_mode="zeros", mode="bilinear"):
        """Compatibility alias used by the shared full-resolution visualiser."""
        return HybridWrapper._warp_by_dvf(img, dvf, padding_mode=padding_mode, mode=mode)

    @staticmethod
    def _compose_sampling_map(theta, dvf, h, w):
        b = theta.shape[0]
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=theta.device, dtype=theta.dtype),
            torch.linspace(-1.0, 1.0, w, device=theta.device, dtype=theta.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
        affine_grid = F.affine_grid(theta, torch.Size([b, 1, h, w]), align_corners=True)
        offset_grid = base_grid + dvf.permute(0, 2, 3, 1)
        composed = F.grid_sample(
            affine_grid.permute(0, 3, 1, 2), offset_grid,
            mode="bilinear", padding_mode="border", align_corners=True,
        ).permute(0, 2, 3, 1)
        return composed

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
        corners = corners.t().unsqueeze(0).repeat(tp_pre.shape[0], 1, 1)
        pre_xy = torch.bmm(tp_pre, corners).transpose(1, 2)
        gt_xy = torch.bmm(tp_gt, corners).transpose(1, 2)
        pixel_scale = (float(image_size) - 1.0) / 2.0
        dist = torch.norm((pre_xy - gt_xy) * pixel_scale, dim=-1)
        return torch.sqrt(torch.mean(dist.pow(2)) + 1e-12)

    @staticmethod
    def _sar_fidelity_loss(reg_sar, orig_sar, valid_mask, eps=1e-6):
        diff = reg_sar - orig_sar
        pixel_l1 = (torch.abs(diff) * valid_mask).sum() / (valid_mask.sum() + eps)
        pixel_l2 = (diff.pow(2) * valid_mask).sum() / (valid_mask.sum() + eps)
        dx = torch.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1]).sum()
        dy = torch.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :]).sum()
        grad = (dx + dy) / (valid_mask.sum() + eps)
        return 0.1 * (pixel_l1 + pixel_l2) + 0.9 * grad

    @staticmethod
    def _border_suppression(reg_sar, valid_mask):
        return (reg_sar * (1.0 - valid_mask).clamp(0.0, 1.0)).mean()

    @staticmethod
    def _dvf_tv_smooth(dvf):
        dx = torch.abs(dvf[:, :, :, 1:] - dvf[:, :, :, :-1]).mean()
        dy = torch.abs(dvf[:, :, 1:, :] - dvf[:, :, :-1, :]).mean()
        return dx + dy

    # -------------------------------------------------------------------
    #  Update / Test forward
    # -------------------------------------------------------------------
    def forward(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, flow,
                return_loss_dict=False):
        """DataParallel-compatible: compute total_loss only."""
        # Use the same logic as update_RF but without optimizer ops
        self.image_rgb = image_rgb
        self.image_sar = image_sar
        self.image_sar_warp = image_sar_warp
        self.image_rgb_warp = image_rgb_warp
        gt_tp = gt_tp.to(dtype=image_sar_warp.dtype, device=image_sar_warp.device)
        flow = flow.to(dtype=image_sar_warp.dtype, device=image_sar_warp.device)
        B, C, H, W = image_sar_warp.shape
        image_size = max(H, W)
        coarse_out = self.coarse(image_sar_warp, image_rgb)
        self.theta = coarse_out["theta"].view(-1, 2, 3)
        self.sar_reg_aff = self._stn_affine(image_sar_warp, self.theta, padding_mode="zeros")
        fine_in = torch.cat([image_rgb, self.sar_reg_aff], dim=1)
        self.dvf = self.fine(fine_in)
        self.dvf_modulated = self.dvf
        self.image_sar_reg = self._warp_by_dvf(self.sar_reg_aff, self.dvf, padding_mode="zeros")
        sar_aff_nointerp = self._stn_affine(image_sar_warp, self.theta, padding_mode="zeros", mode="nearest")
        self.image_sar_reg_nointerp = self._warp_by_dvf(sar_aff_nointerp, self.dvf, padding_mode="zeros", mode="nearest")
        self.rgb_reg_aff = image_rgb
        self.image_rgb_reg = image_rgb
        pred_map = self._compose_sampling_map(self.theta, self.dvf, H, W)
        gt_map = self._resize_gt_map(flow, H, W)
        error_map = pred_map - gt_map
        self.loss_tp = self._batch_four_point_rmse(self.theta, gt_tp, image_size)
        self.loss_disp = torch.sqrt(torch.mean(error_map.pow(2)) + self.eps)
        ones = torch.ones_like(image_sar_warp)
        gt_reg_mask = (self._stn_affine(ones, gt_tp, padding_mode="zeros", mode="nearest") > 0.5).float()
        pred_aff_mask = self._stn_affine(ones, self.theta, padding_mode="zeros", mode="nearest")
        pred_reg_mask = (self._warp_by_dvf(pred_aff_mask, self.dvf, padding_mode="zeros", mode="nearest") > 0.5).float()
        valid_mask = gt_reg_mask * pred_reg_mask
        valid_mask_2d = valid_mask[:, 0, :, :]
        loss_disp_valid = _masked_displacement_rmse_norm(error_map, valid_mask_2d)
        loss_disp_vec_rmse_px = _displacement_vector_rmse_px(error_map, H, W)
        loss_sar_fid = self._sar_fidelity_loss(self.image_sar_reg, image_sar, valid_mask)
        loss_sar_border = self._border_suppression(self.image_sar_reg, valid_mask)
        loss_gcl = self._dvf_tv_smooth(self.dvf)
        total_loss = (
            self.w_tp * self.loss_tp + self.w_disp * self.loss_disp
            + self.w_sar_fid * loss_sar_fid + self.w_sar_border * loss_sar_border
            + self.w_gcl * loss_gcl + self.w_dvf_l2 * self.dvf.pow(2).mean()
        )
        self.last_loss_components = {
            "L_total": total_loss.detach(), "L_tp": self.loss_tp.detach(), "L_disp": self.loss_disp.detach(),
            "L_sim": total_loss.new_tensor(0.0),
            "L_GCL": (self.w_gcl * loss_gcl).detach(),
            "L_sar_fid": (self.w_sar_fid * loss_sar_fid).detach(),
            "L_disp_valid": loss_disp_valid.detach(),
            "L_disp_vec_rmse_px": loss_disp_vec_rmse_px.detach(),
            "L_sar_border": (self.w_sar_border * loss_sar_border).detach(),
            "L_dvf_l2": (self.w_dvf_l2 * self.dvf.pow(2).mean()).detach(),
            "L_evidential": total_loss.new_tensor(0.0),
            "valid_ratio": valid_mask.detach().mean(),
            "theta_abs_max": self.theta.detach().abs().amax(),
            "gamma_abs_max": self.dvf.detach().abs().amax(),
            "dvf_abs_max": self.dvf.detach().abs().amax(),
        }
        if return_loss_dict or self.parallel_return_loss_dict:
            return self._loss_dict_for_parallel(total_loss)
        return total_loss

    def _loss_dict_for_parallel(self, total_loss):
        # A one-element dimension lets DataParallel concatenate replica outputs
        # without its scalar-gather warning. train.py reduces every item by mean.
        loss_dict = {"L_total": total_loss.reshape(1)}
        for key, value in self.last_loss_components.items():
            if key == "L_total" or not hasattr(value, "to"):
                continue
            loss_dict[key] = value.to(
                device=total_loss.device, dtype=total_loss.dtype,
            ).reshape(1)
        return loss_dict

    def update_RF(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, flow):
        self.HYB_opt.zero_grad()
        total_loss = self.forward(image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, flow)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        self.HYB_opt.step()
        return total_loss.detach(), self.last_loss_components

    def test_forward(self, image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, flow,
                     image_rgb_warp_vis=None, image_sar_warp_vis=None):
        gt_tp = gt_tp.to(dtype=image_sar_warp.dtype, device=image_sar_warp.device)
        flow = flow.to(dtype=image_sar_warp.dtype, device=image_sar_warp.device)
        with torch.no_grad():
            _ = self.forward(image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, flow)
        B, _, H, W = self.image_sar_reg.shape

        pred_map = self._compose_sampling_map(self.theta, self.dvf, H, W)
        gt_map = self._resize_gt_map(flow, H, W)
        error_map = pred_map - gt_map

        cor_rmse = self._batch_four_point_rmse(self.theta, gt_tp, image_size=max(H, W))
        disp_rmse = _displacement_rmse_norm(error_map)

        sar_re = self.l1_loss(self.image_sar_reg * self.re_scale, image_sar * self.re_scale)
        ones = torch.ones_like(image_sar_warp)
        gt_reg_mask = (self._stn_affine(ones, gt_tp, padding_mode="zeros", mode="nearest") > 0.5).float()
        pred_aff_mask = self._stn_affine(ones, self.theta, padding_mode="zeros", mode="nearest")
        pred_reg_mask = (self._warp_by_dvf(pred_aff_mask, self.dvf, padding_mode="zeros", mode="nearest") > 0.5).float()
        valid_mask = gt_reg_mask * pred_reg_mask
        valid_mask_2d = valid_mask[:, 0, :, :]
        disp_valid = _masked_displacement_rmse_norm(error_map, valid_mask_2d)
        disp_vec_rmse_px = _displacement_vector_rmse_px(error_map, H, W)
        sar_re_masked, valid_ratio = _masked_l1_mean(
            self.image_sar_reg, image_sar, valid_mask, scale_factor=self.re_scale)

        cmr_1, cmr_3, cmr_5 = _displacement_cmr(error_map.detach(), H, W)
        full_size = int(getattr(self.config, "full_size", max(H, W)))
        if H != full_size or W != full_size:
            error_map_full = F.interpolate(
                error_map.permute(0, 3, 1, 2),
                size=(full_size, full_size),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            cmr_1_1024, cmr_3_1024, cmr_5_1024 = _displacement_cmr(
                error_map_full, full_size, full_size)
            disp_vec_rmse_px_1024 = _displacement_vector_rmse_px(
                error_map_full, full_size, full_size)
        else:
            cmr_1_1024, cmr_3_1024, cmr_5_1024 = cmr_1, cmr_3, cmr_5
            disp_vec_rmse_px_1024 = disp_vec_rmse_px

        self.last_disp_rmse_norm = disp_rmse.detach()
        self.last_disp_valid = disp_valid.detach()
        self.last_disp_vec_rmse_px512 = disp_vec_rmse_px.detach()
        self.last_disp_vec_rmse_px1024 = disp_vec_rmse_px_1024.detach()

        window = int(getattr(self.config, "adv_ncc_window", 9))
        present_ncc = _local_ncc_score(self.image_sar_reg, image_rgb, win=window)
        present_mi = self.image_sar_reg.new_tensor(0.0)

        return (self.image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked,
                valid_ratio, cmr_1, cmr_3, cmr_5, valid_mask,
                cmr_1_1024, cmr_3_1024, cmr_5_1024, present_ncc, present_mi)

    # -------------------------------------------------------------------
    #  Save / Load / Assemble
    # -------------------------------------------------------------------
    def save(self, filename, epoch=None):
        state = {"HYB_NET": {"coarse": self.coarse.state_dict(),
                              "fine": self.fine.state_dict()},
                 "HYB_OPT": self.HYB_opt.state_dict(),
                 "config": vars(self.config) if self.config is not None else {}}
        if epoch is not None:
            state["epoch"] = int(epoch)
        torch.save(state, filename)

    def load(self, filename, map_location="cpu", strict=True, load_optimizer=True):
        ckpt = torch.load(filename, map_location=map_location)
        self.coarse.load_state_dict(ckpt["HYB_NET"]["coarse"], strict=strict)
        self.fine.load_state_dict(ckpt["HYB_NET"]["fine"], strict=strict)
        if load_optimizer and "HYB_OPT" in ckpt:
            self.HYB_opt.load_state_dict(ckpt["HYB_OPT"])
        return ckpt

    def assemble_outputs(self):
        def _norm(t):
            return (t - t.min()) / (t.max() - t.min() + 1e-6)
        images = [
            _norm(self.image_sar)[0:1],
            _norm(self.image_sar_warp)[0:1],
            _norm(self.sar_reg_aff)[0:1],
            _norm(self.image_sar_reg)[0:1],
            _norm(self.image_rgb)[0:1],
            _norm(self.image_rgb_warp)[0:1],
            _norm(self.rgb_reg_aff)[0:1],
            _norm(self.image_rgb_reg)[0:1],
        ]
        h, w = images[0].shape[2], images[0].shape[3]
        resized = [F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False) for img in images]
        return torch.cat([torch.cat(resized[0:4], dim=3), torch.cat(resized[4:8], dim=3)], dim=2)
