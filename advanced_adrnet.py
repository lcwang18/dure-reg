"""Feature extraction, attention, U-Net, and spatial transformation layers."""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# LoFTR-style Transformer block
# ---------------------------------------------------------------------------

class LoFTRBlock(nn.Module):
    """
    LoFTR-paradigm block with:
    1) Self-Attention on each modality
    2) Cross-Attention between source and target
    """

    def __init__(self, dim: int, num_heads: int = 8, ff_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.self_attn_src = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attn_tgt = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_src = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_tgt = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm1_src = nn.LayerNorm(dim)
        self.norm1_tgt = nn.LayerNorm(dim)
        self.norm2_src = nn.LayerNorm(dim)
        self.norm2_tgt = nn.LayerNorm(dim)
        self.norm3_src = nn.LayerNorm(dim)
        self.norm3_tgt = nn.LayerNorm(dim)

        self.ffn_src = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, dim),
        )
        self.ffn_tgt = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, dim),
        )

    def forward(self, src_seq: torch.Tensor, tgt_seq: torch.Tensor):
        # Self-attention
        src_sa, _ = self.self_attn_src(src_seq, src_seq, src_seq)
        tgt_sa, _ = self.self_attn_tgt(tgt_seq, tgt_seq, tgt_seq)
        src_seq = self.norm1_src(src_seq + src_sa)
        tgt_seq = self.norm1_tgt(tgt_seq + tgt_sa)

        # Cross-attention (LoFTR-style dense implicit correlation)
        src_ca, _ = self.cross_attn_src(src_seq, tgt_seq, tgt_seq)
        tgt_ca, _ = self.cross_attn_tgt(tgt_seq, src_seq, src_seq)
        src_seq = self.norm2_src(src_seq + src_ca)
        tgt_seq = self.norm2_tgt(tgt_seq + tgt_ca)

        # FFN
        src_ffn = self.ffn_src(src_seq)
        tgt_ffn = self.ffn_tgt(tgt_seq)
        src_seq = self.norm3_src(src_seq + src_ffn)
        tgt_seq = self.norm3_tgt(tgt_seq + tgt_ffn)
        return src_seq, tgt_seq


# ---------------------------------------------------------------------------
# Coarse registration: LoFTR-style + Matching Confidence
# ---------------------------------------------------------------------------

class LoFTRAffine(nn.Module):
    """
    Coarse registration module with Matching Confidence.

    1) 1/8-resolution feature extraction (shared CNN)
    2) Self/Cross-attention Transformer stack
    3) **Matching Confidence** from token correlation matrix S_ij:
         w_i = max_j softmax(S_ij / tau)     (max-softmax response)
    4) **Confidence-Weighted Affine** regression:
         instead of simple GAP, the affine head receives weighted feature
         vectors so that high-confidence matches dominate theta estimation.

    Reference PDF section 2: "Matching confidence judges whether coarse-scale
    cross-modal correspondences are reliable, then weights the affine
    parameter estimation accordingly."
    """

    def __init__(
        self,
        in_channels: int = 1,
        feat_dim: int = 128,
        num_blocks: int = 2,
        num_heads: int = 8,
        conf_temperature: float = 0.1,
        use_confidence_weighting: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.conf_temperature = conf_temperature
        self.use_confidence_weighting = bool(use_confidence_weighting)

        # Feature extractor: 1/8 resolution
        self.feature_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 1/2
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 1/4
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, feat_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 1/8
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )

        # Transformer blocks for token interaction
        self.blocks = nn.ModuleList(
            [LoFTRBlock(dim=feat_dim, num_heads=num_heads, ff_dim=feat_dim * 2)
             for _ in range(num_blocks)]
        )

        # Affine head: maps fused weighted features -> 6-DoF affine params
        self.affine_head = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, 6),
        )
        self._init_affine_head()

    def _init_affine_head(self) -> None:
        """Initialise affine head to identity transform."""
        final_fc = self.affine_head[-1]
        nn.init.zeros_(final_fc.weight)
        identity_bias = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        final_fc.bias.data.copy_(identity_bias)

    def _to_sequence(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        return feat.flatten(2).transpose(1, 2).contiguous()  # [B, HW, C]

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = src.shape[0]

        # 1) Feature extraction
        feat_src = self.feature_net(src)  # [B, C, H/8, W/8]
        feat_tgt = self.feature_net(tgt)
        _, _, Hf, Wf = feat_src.shape

        src_seq = self._to_sequence(feat_src)  # [B, HW, C]
        tgt_seq = self._to_sequence(feat_tgt)

        # 2) Token interaction (self/cross-attention)
        for blk in self.blocks:
            src_seq, tgt_seq = blk(src_seq, tgt_seq)

        if self.use_confidence_weighting:
            src_norm = F.normalize(src_seq, dim=-1)
            tgt_norm = F.normalize(tgt_seq, dim=-1)
            S = torch.bmm(src_norm, tgt_norm.transpose(1, 2))
            S_softmax = F.softmax(S / self.conf_temperature, dim=-1)
            w_conf = S_softmax.max(dim=-1)[0]
            H_i = -(S_softmax * torch.log(S_softmax + 1e-8)).sum(dim=-1)
            w_combined = w_conf * torch.exp(-H_i)
            w_norm = w_combined / (w_combined.sum(dim=1, keepdim=True) + 1e-8)
            src_weighted = (src_seq * w_norm.unsqueeze(-1)).sum(dim=1)
            tgt_weighted = (tgt_seq * w_norm.unsqueeze(-1)).sum(dim=1)
        else:
            # Architecture-aligned baseline: same features and affine head,
            # without correlation/confidence or weighted pooling.
            src_weighted = src_seq.mean(dim=1)
            tgt_weighted = tgt_seq.mean(dim=1)
            S = None
            w_conf = src_seq.new_ones((B, Hf * Wf))
            w_combined = w_conf
            H_i = src_seq.new_zeros((B, Hf * Wf))

        # Fused representation for affine regression
        fused = torch.cat([src_weighted, tgt_weighted], dim=-1)     # [B, 2C]
        theta = self.affine_head(fused).view(-1, 2, 3)               # [B, 2, 3]

        # Reshape confidence to spatial map (for optional fine-stage input)
        conf_map = w_combined.view(B, 1, Hf, Wf)    # [B, 1, H/8, W/8]
        conf_map_max = w_conf.view(B, 1, Hf, Wf)     # max-softmax only
        entropy_map = H_i.view(B, 1, Hf, Wf)          # entropy map

        return {
            "theta": theta,
            "feat_src": feat_src,
            "feat_tgt": feat_tgt,
            "conf_map": conf_map,           # combined confidence [B,1,H/8,W/8]
            "conf_map_max": conf_map_max,   # max-softmax confidence
            "entropy_map": entropy_map,      # entropy map
            "correlation": S,               # full correlation matrix
        }


# ---------------------------------------------------------------------------
# U-Net encoder/decoder
# ---------------------------------------------------------------------------

class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor):
        x = self.conv(x)
        return x, self.pool(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Evidential U-Net (fine registration)
# ---------------------------------------------------------------------------

class EvidentialUNet(nn.Module):
    """
    Fine registration U-Net with evidential regression head.

    Outputs 8 channels = [gamma_x, eta_x, kappa_x, rho_x,
                          gamma_y, eta_y, kappa_y, rho_y]

    The forward() returns raw parameters.  Reliability modulation (R * gamma)
    is applied by the parent Advanced_ADRNet so that the evidence
    mechanism is explicit and debuggable.

    Reference PDF section 3: "Evidential U-Net outputs both the residual DVF
    gamma and evidence parameters (eta, kappa, rho) that describe the
    prediction uncertainty."
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        max_dvf: float = 0.2,
        max_evidence: float = 50.0,
        min_evidence: float = 0.0,
        min_rho: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.max_dvf = float(max_dvf)
        self.max_evidence = float(max_evidence)
        self.min_evidence = float(min_evidence)
        self.min_rho = float(min_rho)
        self.enc1 = Down(in_channels, base_channels)
        self.enc2 = Down(base_channels, base_channels * 2)
        self.enc3 = Down(base_channels * 2, base_channels * 4)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)

        self.dec3 = Up(base_channels * 8, base_channels * 4, base_channels * 4)
        self.dec2 = Up(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1 = Up(base_channels * 2, base_channels, base_channels)

        # Evidential head: 8 channels (NIG params for x/y axes)
        self.head = nn.Conv2d(base_channels, 8, kernel_size=1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        x = self.bottleneck(x)

        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        raw = self.head(x)
        gamma_x, eta_x_raw, kappa_x_raw, rho_x_raw, \
            gamma_y, eta_y_raw, kappa_y_raw, rho_y_raw = torch.chunk(raw, 8, dim=1)

        # Evidential constraints: bounded gamma, eta > 0, kappa > 1, rho > 0.
        eps = 1e-6
        gamma_x = torch.tanh(gamma_x) * self.max_dvf
        gamma_y = torch.tanh(gamma_y) * self.max_dvf

        eta_x = (self.softplus(eta_x_raw) + self.min_evidence + eps).clamp(max=self.max_evidence)
        kappa_x = (self.softplus(kappa_x_raw) + 1.0 + eps).clamp(max=self.max_evidence + 1.0)
        rho_x = (self.softplus(rho_x_raw) + self.min_rho + eps).clamp(max=self.max_evidence)

        eta_y = (self.softplus(eta_y_raw) + self.min_evidence + eps).clamp(max=self.max_evidence)
        kappa_y = (self.softplus(kappa_y_raw) + 1.0 + eps).clamp(max=self.max_evidence + 1.0)
        rho_y = (self.softplus(rho_y_raw) + self.min_rho + eps).clamp(max=self.max_evidence)

        gamma = torch.cat([gamma_x, gamma_y], dim=1)    # bounded DVF [B,2,H,W]
        eta = torch.cat([eta_x, eta_y], dim=1)           # [B,2,H,W]
        kappa = torch.cat([kappa_x, kappa_y], dim=1)    # [B,2,H,W]
        rho = torch.cat([rho_x, rho_y], dim=1)           # [B,2,H,W]

        return {"gamma": gamma, "eta": eta, "kappa": kappa, "rho": rho}


# ---------------------------------------------------------------------------
# Spatial Transformer
# ---------------------------------------------------------------------------

class SpatialTransformer(nn.Module):
    def __init__(self, align_corners: bool = True, padding_mode: str = "zeros"):
        super().__init__()
        self.align_corners = align_corners
        self.padding_mode = padding_mode

    def warp_affine(self, img: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        grid = F.affine_grid(theta, img.size(), align_corners=self.align_corners)
        return F.grid_sample(
            img, grid, mode="bilinear",
            padding_mode=self.padding_mode, align_corners=self.align_corners,
        )

    def warp_dvf(self, img: torch.Tensor, dvf: torch.Tensor) -> torch.Tensor:
        """
        dvf: normalised displacement field [B, 2, H, W].
        """
        b, _, h, w = img.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype),
            torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
        final_grid = base_grid + dvf.permute(0, 2, 3, 1)
        return F.grid_sample(
            img, final_grid, mode="bilinear",
            padding_mode=self.padding_mode, align_corners=self.align_corners,
        )


# ---------------------------------------------------------------------------
# Advanced_ADRNet: coarse + fine pipeline with confidence & evidence
# ---------------------------------------------------------------------------

class Advanced_ADRNet(nn.Module):
    """
    Advanced ADRNet with coarse matching confidence & fine evidence reliability.

    Pipeline:
      1) Coarse: LoFTRAffine with confidence-weighted affine -> theta, F_aff
      2) Fine:   EvidentialUNet predicts gamma & evidence params (eta,kappa,rho)
      3) Evidence reliability modulation:
           R = exp[-(u_a + u_e)]
           Rt = R_min + (1 - R_min) * R
           F_final = F_aff + Rt * gamma

    Reference PDF section 1: "Coarse confidence prevents wrong initial fields;
    fine evidence prevents wrong residual amplification."
    """

    def __init__(
        self,
        in_channels: int = 1,
        loftr_feat_dim: int = 128,
        loftr_blocks: int = 2,
        loftr_heads: int = 8,
        conf_temperature: float = 0.1,
        use_confidence_weighting: bool = True,
        unet_base_channels: int = 32,
        use_coarse_conf_input: bool = False,
        reliability_floor: float = 0.1,
        max_dvf: float = 0.2,
        max_evidence: float = 50.0,
        min_evidence: float = 0.0,
        min_rho: float = 0.0,
        max_uncertainty: float = 50.0,
    ):
        super().__init__()
        self.use_coarse_conf_input = use_coarse_conf_input
        self.reliability_floor = reliability_floor
        self.max_uncertainty = float(max_uncertainty)

        self.coarse = LoFTRAffine(
            in_channels=in_channels,
            feat_dim=loftr_feat_dim,
            num_blocks=loftr_blocks,
            num_heads=loftr_heads,
            conf_temperature=conf_temperature,
            use_confidence_weighting=use_confidence_weighting,
        )

        # Fine network input channels:
        #   base = target(1) + warped_source(1) = 2
        #   +1 if coarse confidence map is passed as input
        fine_in_ch = in_channels * 2 + (1 if use_coarse_conf_input else 0)
        self.fine = EvidentialUNet(
            in_channels=fine_in_ch,
            base_channels=unet_base_channels,
            max_dvf=max_dvf,
            max_evidence=max_evidence,
            min_evidence=min_evidence,
            min_rho=min_rho,
        )
        self.stn = SpatialTransformer()

    @staticmethod
    def _compute_reliability(
        eta: torch.Tensor,
        kappa: torch.Tensor,
        rho: torch.Tensor,
        R_min: float = 0.1,
        max_uncertainty: float = 50.0,
        eps: float = 1e-8,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute evidence reliability weights from NIG parameters.

        Aleatoric uncertainty:   u_a = rho / (kappa - 1)
        Epistemic uncertainty:   u_e = rho / [eta * (kappa - 1)]
        Reliability weight:      R   = exp[-(u_a + u_e)]
        With reliability floor:  Rt  = R_min + (1 - R_min) * R

        Reference PDF section 3: "R is a continuous positional weight, not
        a binary switch.  High-reliability regions keep their residuals;
        low-evidence regions get conservative correction."
        """
        raw_cap = max(float(max_uncertainty) * 1.0e4, 1.0e6)
        eta = torch.nan_to_num(eta, nan=eps, posinf=raw_cap, neginf=eps)
        kappa = torch.nan_to_num(kappa, nan=1.0 + eps, posinf=raw_cap + 1.0, neginf=1.0 + eps)
        rho = torch.nan_to_num(rho, nan=eps, posinf=raw_cap, neginf=eps)
        kappa_safe = (kappa - 1.0).clamp_min(eps)
        eta_safe = eta.clamp_min(eps)

        # Aleatoric uncertainty (data-inherent noise)
        u_a_raw = torch.nan_to_num(
            rho / kappa_safe, nan=0.0, posinf=raw_cap, neginf=0.0,
        ).clamp(0.0, raw_cap)
        u_a = u_a_raw.clamp(0.0, max_uncertainty)   # [B, 2, H, W]

        # Epistemic uncertainty (model-knowledge gap)
        u_e_raw = torch.nan_to_num(
            rho / (eta_safe * kappa_safe + eps), nan=0.0, posinf=raw_cap, neginf=0.0,
        ).clamp(0.0, raw_cap)
        u_e = u_e_raw.clamp(0.0, max_uncertainty)

        # Combined reliability
        R = torch.exp(-(u_a + u_e))

        # Reliability floor: low-evidence regions still get small corrections
        R_tilde = R_min + (1.0 - R_min) * R

        return {
            "u_a": u_a,
            "u_e": u_e,
            "u_a_raw": u_a_raw,
            "u_e_raw": u_e_raw,
            "u_e_clip_ratio": (u_e_raw >= max_uncertainty).to(dtype=u_e_raw.dtype),
            "R": R,
            "R_tilde": R_tilde,
            "total_uncertainty": u_a + u_e,
        }

    def forward(self, image_src: torch.Tensor, image_tgt: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ---- Stage 1: Coarse registration with confidence ----
        coarse_out = self.coarse(image_src, image_tgt)
        theta = coarse_out["theta"]

        # Coarse affine warp
        src_warp_affine = self.stn.warp_affine(image_src, theta)

        # ---- Stage 2: Fine registration with evidence ----
        # Build fine input
        if self.use_coarse_conf_input and "conf_map" in coarse_out:
            # Upsample coarse confidence map to image resolution
            conf_map = coarse_out["conf_map"]  # [B, 1, H/8, W/8]
            conf_map_up = F.interpolate(
                conf_map, size=image_tgt.shape[2:],
                mode="bilinear", align_corners=False,
            )
            fine_in = torch.cat([image_tgt, src_warp_affine, conf_map_up], dim=1)
        else:
            fine_in = torch.cat([image_tgt, src_warp_affine], dim=1)

        evidential_out = self.fine(fine_in)

        gamma = evidential_out["gamma"]     # expected DVF [B,2,H,W]
        eta = evidential_out["eta"]
        kappa = evidential_out["kappa"]
        rho = evidential_out["rho"]

        # ---- Evidence Reliability Modulation (PDF section 3) ----
        reliability = self._compute_reliability(
            eta, kappa, rho,
            R_min=self.reliability_floor,
            max_uncertainty=self.max_uncertainty,
        )
        R_tilde = reliability["R_tilde"]    # [B, 2, H, W]

        # Modulated DVF:  F_final = F_aff + Rt * gamma
        dvf_modulated = R_tilde * gamma

        # ---- Final warp ----
        src_warp_final = self.stn.warp_dvf(src_warp_affine, dvf_modulated)

        # Also compute unmodulated warp for comparison / loss
        src_warp_final_unmodulated = self.stn.warp_dvf(src_warp_affine, gamma)

        return {
            # Coarse outputs
            "theta": theta,
            "feat_src": coarse_out["feat_src"],
            "feat_tgt": coarse_out["feat_tgt"],
            "conf_map": coarse_out.get("conf_map"),
            "conf_map_max": coarse_out.get("conf_map_max"),
            "entropy_map": coarse_out.get("entropy_map"),
            "correlation": coarse_out.get("correlation"),

            # Affine-warped
            "warped_affine": src_warp_affine,

            # DVF
            "dvf": gamma,
            "dvf_modulated": dvf_modulated,

            # Evidence parameters
            "gamma": gamma,
            "eta": eta,
            "kappa": kappa,
            "rho": rho,

            # Reliability
            "R": reliability["R"],
            "R_tilde": R_tilde,
            "u_a": reliability["u_a"],
            "u_e": reliability["u_e"],
            "u_a_raw": reliability["u_a_raw"],
            "u_e_raw": reliability["u_e_raw"],
            "u_e_clip_ratio": reliability["u_e_clip_ratio"],
            "total_uncertainty": reliability["total_uncertainty"],

            # Final outputs
            "warped_final": src_warp_final,
            "warped_final_unmodulated": src_warp_final_unmodulated,
        }


# ---------------------------------------------------------------------------
# Loss Manager
# ---------------------------------------------------------------------------

class LossManager(nn.Module):
    """
    Multi-term loss for the confidence-evidence pipeline.

    Terms:
      L_sim        - cross-modal similarity  (local NCC)
      L_evidential - NIG negative log-likelihood on DVF
      L_gcl        - first-order DVF total variation
      L_conf_reg   - confidence regularisation
      L_evid_reg   - evidence regularisation (penalises excessive uncertainty)

    Reference PDF section 3: "Evidential U-Net doesn't just output gamma -
    it judges whether gamma is reliable, then decides how much of the
    residual contributes."
    """

    def __init__(
        self,
        w_sim: float = 1.0,
        w_evidential: float = 0.1,
        w_gcl: float = 0.05,
        w_conf_reg: float = 0.01,
        w_evid_reg: float = 0.01,
        w_unc_floor: float = 0.0,
        unc_floor: float = 0.5,
        w_unc_target: float = 0.0,
        unc_target: float = 3.0,
        ncc_window: int = 9,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.w_sim = w_sim
        self.w_evidential = w_evidential
        self.w_gcl = w_gcl
        self.w_conf_reg = w_conf_reg
        self.w_evid_reg = w_evid_reg
        self.w_unc_floor = w_unc_floor
        self.unc_floor = unc_floor
        self.w_unc_target = w_unc_target
        self.unc_target = unc_target
        self.ncc_window = ncc_window
        self.eps = eps

    def local_ncc_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """L_sim = 1 - mean(local NCC)."""
        b, c, _, _ = x.shape
        win = self.ncc_window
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

        denom = x_var.clamp_min(self.eps) * y_var.clamp_min(self.eps) + self.eps
        ncc = (cross * cross) / denom
        ncc = torch.nan_to_num(ncc, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return 1.0 - ncc.mean()

    def evidential_nig_nll(
        self,
        gamma: torch.Tensor,
        eta: torch.Tensor,
        kappa: torch.Tensor,
        rho: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Negative Log-Evidence for NIG distribution (per-pixel).

        ADRNet legacy NIG parameterisation, matching the original code:
        mu=gamma, beta=eta, alpha=kappa (>1), v=rho (>0).
        """
        mu = torch.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)
        beta = torch.nan_to_num(eta, nan=self.eps, posinf=50.0, neginf=self.eps).clamp(self.eps, 50.0)
        alpha = torch.nan_to_num(kappa, nan=1.0 + self.eps, posinf=51.0, neginf=1.0 + self.eps).clamp(1.0 + self.eps, 51.0)
        v = torch.nan_to_num(rho, nan=self.eps, posinf=50.0, neginf=self.eps).clamp(self.eps, 50.0)

        sq_error = (target - mu).pow(2)
        term1 = 0.5 * torch.log((math.pi / v).clamp_min(self.eps))
        term2 = -alpha * torch.log((2.0 * beta * (1.0 + v)).clamp_min(self.eps))
        term3 = (alpha + 0.5) * torch.log((v * sq_error + 2.0 * beta * (1.0 + v)).clamp_min(self.eps))
        term4 = torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)
        nll = term1 + term2 + term3 + term4
        nll = torch.nan_to_num(nll, nan=0.0, posinf=1e3, neginf=0.0).clamp(max=1e3)
        return nll.mean()

    def grid_geometry_consistency(self, dvf: torch.Tensor) -> torch.Tensor:
        """Legacy total-variation regularisation (not GPDRNet's grid GCL)."""
        dx = torch.abs(dvf[:, :, :, 1:] - dvf[:, :, :, :-1])
        dy = torch.abs(dvf[:, :, 1:, :] - dvf[:, :, :-1, :])
        return dx.mean() + dy.mean()

    def confidence_regularisation(self, conf_map: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Encourage confidence to be decisive: penalise uniform-ish
        (high-entropy) confidence maps.
        """
        if conf_map is None:
            return torch.tensor(0.0, requires_grad=False)
        p = conf_map.clamp(1e-8, 1.0)
        entropy = -(p * torch.log(p)).mean()
        return entropy

    def evidence_regularisation(
        self, u_a: torch.Tensor, u_e: torch.Tensor,
    ) -> torch.Tensor:
        """
        Light regularisation against excessive uncertainty.
        Encourages the network to produce decisive evidence where possible.
        """
        cap = 1.0e6
        u_a = torch.nan_to_num(u_a, nan=0.0, posinf=cap, neginf=0.0).clamp(0.0, cap)
        u_e = torch.nan_to_num(u_e, nan=0.0, posinf=cap, neginf=0.0).clamp(0.0, cap)
        return u_a.mean() + u_e.mean()

    def uncertainty_floor_regularisation(
        self, u_a: torch.Tensor, u_e: torch.Tensor,
    ) -> torch.Tensor:
        """Penalise complete uncertainty collapse when explicitly enabled."""
        cap = 1.0e6
        uncertainty = torch.nan_to_num(
            u_a + u_e, nan=0.0, posinf=cap, neginf=0.0,
        ).clamp(0.0, cap)
        if self.unc_floor <= 0.0:
            return uncertainty.new_tensor(0.0)
        return F.relu(float(self.unc_floor) - uncertainty).pow(2).mean()

    def uncertainty_target_regularisation(
        self, u_a: torch.Tensor, u_e: torch.Tensor,
    ) -> torch.Tensor:
        """Keep mean uncertainty near a target when explicitly enabled."""
        cap = 1.0e6
        uncertainty = torch.nan_to_num(
            u_a + u_e, nan=0.0, posinf=cap, neginf=0.0,
        ).clamp(0.0, cap)
        target = uncertainty.new_tensor(float(self.unc_target))
        return (uncertainty.mean() - target).pow(2)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        image_tgt: torch.Tensor,
        pseudo_gt_dvf: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        gamma = outputs["gamma"]
        eta = outputs["eta"]
        kappa = outputs["kappa"]
        rho = outputs["rho"]
        dvf = outputs["dvf"]
        warped_final = outputs["warped_final"]

        if pseudo_gt_dvf is None:
            pseudo_gt_dvf = torch.zeros_like(gamma)

        # 1) Cross-modal similarity loss
        l_sim = self.local_ncc_loss(warped_final, image_tgt)

        # 2) Uncertainty-aware evidential loss
        l_evidential = self.evidential_nig_nll(gamma, eta, kappa, rho, pseudo_gt_dvf)

        # 3) DVF smoothness (grid geometry consistency)
        l_gcl = self.grid_geometry_consistency(dvf)

        # 4) Confidence regularisation
        conf_map = outputs.get("conf_map")
        l_conf_reg = self.confidence_regularisation(conf_map)

        # 5) Evidence regularisation
        l_evid_reg = self.evidence_regularisation(
            outputs.get("u_a", torch.zeros_like(gamma)),
            outputs.get("u_e", torch.zeros_like(gamma)),
        )
        l_unc_floor = self.uncertainty_floor_regularisation(
            outputs.get("u_a", torch.zeros_like(gamma)),
            outputs.get("u_e", torch.zeros_like(gamma)),
        )
        l_unc_target = self.uncertainty_target_regularisation(
            outputs.get("u_a", torch.zeros_like(gamma)),
            outputs.get("u_e", torch.zeros_like(gamma)),
        )

        total = (
            self.w_sim * l_sim
            + self.w_evidential * l_evidential
            + self.w_gcl * l_gcl
            + self.w_conf_reg * l_conf_reg
            + self.w_evid_reg * l_evid_reg
            + self.w_unc_floor * l_unc_floor
            + self.w_unc_target * l_unc_target
        )

        return {
            "total_loss": total,
            "L_sim": l_sim,
            "L_evidential": l_evidential,
            "L_GCL": l_gcl,
            "L_conf_reg": l_conf_reg,
            "L_evid_reg": l_evid_reg,
            "L_unc_floor": l_unc_floor,
            "L_unc_target": l_unc_target,
        }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_src = torch.randn(2, 1, 256, 256, device=device)
    image_tgt = torch.randn(2, 1, 256, 256, device=device)

    model = Advanced_ADRNet(
        in_channels=1,
        loftr_feat_dim=128,
        loftr_blocks=2,
        loftr_heads=8,
        conf_temperature=0.1,
        unet_base_channels=32,
        use_coarse_conf_input=False,
        reliability_floor=0.1,
    ).to(device)
    loss_manager = LossManager(
        w_sim=1.0, w_evidential=0.1, w_gcl=0.05,
        w_conf_reg=0.01, w_evid_reg=0.01,
    ).to(device)

    outputs = model(image_src, image_tgt)
    pseudo_gt_dvf = torch.zeros_like(outputs["dvf"])
    loss_dict = loss_manager(outputs, image_tgt, pseudo_gt_dvf=pseudo_gt_dvf)

    loss_dict["total_loss"].backward()

    print("=== Advanced_ADRNet (confidence + evidence) self-test ===")
    print("theta shape:          ", outputs["theta"].shape)
    print("warped_final shape:   ", outputs["warped_final"].shape)
    print("dvf shape:            ", outputs["dvf"].shape)
    print("R_tilde shape:        ", outputs["R_tilde"].shape)
    print("conf_map shape:       ", outputs.get("conf_map").shape
          if outputs.get("conf_map") is not None else "None")
    print("R mean:               ", float(outputs["R"].mean().detach().cpu()))
    print("u_a mean:             ", float(outputs["u_a"].mean().detach().cpu()))
    print("u_e mean:             ", float(outputs["u_e"].mean().detach().cpu()))
    print({k: float(v.detach().cpu()) for k, v in loss_dict.items()})
    print("All checks passed.")
