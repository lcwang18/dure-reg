"""Supporting layers and optional variants for coarse-to-fine registration."""

from __future__ import annotations

import inspect
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from advanced_adrnet import (
    Advanced_ADRNet,
    EvidentialUNet,
    LoFTRAffine,
    SpatialTransformer,
)


def _accepts_argument(callable_object, name: str) -> bool:
    return name in inspect.signature(callable_object).parameters


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(int(maximum), int(channels))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


class MultiScaleDilatedResidualBottleneck(nn.Module):
    """Zero-initialized 1/8-scale context block with dilation 1, 2, and 4."""

    def __init__(self, channels: int):
        super().__init__()
        branch_channels = max(int(channels) // 4, 8)
        groups = _group_count(branch_channels)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        branch_channels,
                        branch_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.GroupNorm(groups, branch_channels),
                    nn.ReLU(inplace=True),
                )
                for dilation in (1, 2, 4)
            ]
        )
        self.fuse = nn.Conv2d(
            branch_channels * len(self.branches), channels, kernel_size=1
        )
        self.reset_identity()

    def reset_identity(self) -> None:
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(x)
        context = torch.cat(
            [branch(reduced) for branch in self.branches], dim=1
        )
        return x + self.fuse(context)


class BoundaryAwareLoFTRAffine(LoFTRAffine):
    """Legacy confidence pooling with a transform-independent edge prior.

    The prior depends only on token position. It never observes zero-valued
    pixels, a padding mask, or ground-truth transformation parameters, so it
    cannot infer the synthetic affine transform from the shape of a black rim.
    """

    def __init__(
        self,
        in_channels: int = 1,
        feat_dim: int = 128,
        num_blocks: int = 2,
        num_heads: int = 8,
        conf_temperature: float = 0.1,
        use_confidence_weighting: bool = True,
        boundary_strength: float = 0.25,
        boundary_floor: float = 0.25,
        boundary_width: float = 0.125,
        boundary_theta_blend: float = 0.25,
        use_bidirectional_confidence: bool = False,
    ):
        kwargs = {
            "in_channels": in_channels,
            "feat_dim": feat_dim,
            "num_blocks": num_blocks,
            "num_heads": num_heads,
            "conf_temperature": conf_temperature,
        }
        if _accepts_argument(LoFTRAffine.__init__, "use_confidence_weighting"):
            kwargs["use_confidence_weighting"] = use_confidence_weighting
        super().__init__(**kwargs)
        self.use_confidence_weighting = bool(use_confidence_weighting)
        self.boundary_strength = float(max(0.0, min(1.0, boundary_strength)))
        self.boundary_floor = float(max(0.0, min(1.0, boundary_floor)))
        self.boundary_width = float(max(1e-3, min(0.5, boundary_width)))
        self.boundary_theta_blend = float(
            max(0.0, min(1.0, boundary_theta_blend))
        )
        self.use_bidirectional_confidence = bool(
            use_bidirectional_confidence
        )
        self.boundary_blend_raw = nn.Parameter(torch.zeros(()))

    def _boundary_prior(
        self, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        def axis_ramp(length: int) -> torch.Tensor:
            position = (torch.arange(length, device=device, dtype=dtype) + 0.5) / length
            edge_distance = torch.minimum(position, 1.0 - position)
            phase = (edge_distance / self.boundary_width).clamp(0.0, 1.0)
            return 0.5 - 0.5 * torch.cos(math.pi * phase)

        window = axis_ramp(height)[:, None] * axis_ramp(width)[None, :]
        prior = self.boundary_floor + (1.0 - self.boundary_floor) * window
        return prior.view(1, 1, height, width)

    @staticmethod
    def _region_mean(
        values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        mask = mask.to(dtype=values.dtype)
        return (values * mask).sum(dim=(1, 2, 3)) / (
            mask.sum(dim=(1, 2, 3)).clamp_min(eps)
        )

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch = src.shape[0]
        feat_src = self.feature_net(src)
        feat_tgt = self.feature_net(tgt)
        _, _, height, width = feat_src.shape

        src_seq = self._to_sequence(feat_src)
        tgt_seq = self._to_sequence(feat_tgt)
        for block in self.blocks:
            src_seq, tgt_seq = block(src_seq, tgt_seq)

        prior = self._boundary_prior(
            height, width, device=src.device, dtype=src.dtype
        ).expand(batch, -1, -1, -1)
        edge_mask = prior < 0.999
        interior_mask = ~edge_mask

        if self.use_confidence_weighting or self.use_bidirectional_confidence:
            src_norm = F.normalize(src_seq, dim=-1)
            tgt_norm = F.normalize(tgt_seq, dim=-1)
            correlation = torch.bmm(src_norm, tgt_norm.transpose(1, 2))
            probability = F.softmax(
                correlation / self.conf_temperature, dim=-1
            )
            confidence_max = probability.max(dim=-1).values
            entropy = -(
                probability * torch.log(probability + 1e-8)
            ).sum(dim=-1)
            if self.use_bidirectional_confidence:
                token_count = max(probability.shape[-1], 2)
                entropy_normalized = entropy / math.log(token_count)
                entropy_confidence = (
                    1.0 - entropy_normalized
                ).clamp(0.0, 1.0)
                uniform = 1.0 / probability.shape[-1]
                peak_confidence = (
                    (confidence_max - uniform) / (1.0 - uniform)
                ).clamp(0.0, 1.0)
                source_best_target = probability.argmax(dim=-1)
                target_best_source = correlation.detach().argmax(dim=1)
                source_index = torch.arange(
                    probability.shape[1], device=probability.device
                ).view(1, -1)
                bidirectional_consistency = (
                    target_best_source.gather(1, source_best_target)
                    == source_index
                ).to(dtype=probability.dtype)
                confidence_legacy = (
                    peak_confidence
                    + entropy_confidence
                    + bidirectional_consistency
                ) / 3.0
            else:
                entropy_normalized = entropy
                entropy_confidence = torch.exp(-entropy)
                peak_confidence = confidence_max
                bidirectional_consistency = torch.ones_like(confidence_max)
                confidence_legacy = confidence_max * entropy_confidence

            multiplier = (
                1.0
                - self.boundary_strength
                + self.boundary_strength * prior.flatten(1)
            )
            confidence_safe = confidence_legacy * multiplier
            if self.boundary_strength > 0.0:
                legacy_map = confidence_legacy.view(
                    batch, 1, height, width
                )
                interior_reference = self._region_mean(
                    legacy_map, interior_mask
                )
                cap_ratio = 1.0 - self.boundary_strength * (
                    1.0 - self.boundary_floor
                )
                edge_cap = (
                    interior_reference * cap_ratio
                ).view(batch, 1, 1, 1)
                safe_map = confidence_safe.view(
                    batch, 1, height, width
                )
                safe_map = torch.where(
                    edge_mask, torch.minimum(safe_map, edge_cap), safe_map
                )
                confidence_safe = safe_map.flatten(1)
            if self.use_confidence_weighting:
                normalized_safe = confidence_safe / (
                    confidence_safe.sum(dim=1, keepdim=True) + 1e-8
                )
                normalized_legacy = confidence_legacy / (
                    confidence_legacy.sum(dim=1, keepdim=True) + 1e-8
                )
                src_safe = (
                    src_seq * normalized_safe.unsqueeze(-1)
                ).sum(dim=1)
                tgt_safe = (
                    tgt_seq * normalized_safe.unsqueeze(-1)
                ).sum(dim=1)
                src_legacy = (
                    src_seq * normalized_legacy.unsqueeze(-1)
                ).sum(dim=1)
                tgt_legacy = (
                    tgt_seq * normalized_legacy.unsqueeze(-1)
                ).sum(dim=1)
            else:
                src_safe = src_legacy = src_seq.mean(dim=1)
                tgt_safe = tgt_legacy = tgt_seq.mean(dim=1)
        else:
            correlation = None
            confidence_max = src_seq.new_ones((batch, height * width))
            entropy = src_seq.new_zeros((batch, height * width))
            entropy_normalized = entropy
            entropy_confidence = confidence_max
            peak_confidence = confidence_max
            bidirectional_consistency = confidence_max
            confidence_legacy = confidence_max
            confidence_safe = confidence_legacy
            src_safe = src_legacy = src_seq.mean(dim=1)
            tgt_safe = tgt_legacy = tgt_seq.mean(dim=1)

        theta_legacy = self.affine_head(
            torch.cat([src_legacy, tgt_legacy], dim=-1)
        ).view(-1, 2, 3)
        theta_safe = self.affine_head(
            torch.cat([src_safe, tgt_safe], dim=-1)
        ).view(-1, 2, 3)
        if self.boundary_strength > 0.0:
            blend_clamped = self.boundary_blend_raw.clamp(0.0, 1.0)
            blend_straight_through = self.boundary_blend_raw + (
                blend_clamped - self.boundary_blend_raw
            ).detach()
            blend = self.boundary_theta_blend * blend_straight_through
        else:
            blend = theta_legacy.new_zeros(())
        theta = (1.0 - blend) * theta_legacy + blend * theta_safe

        confidence_map = confidence_safe.view(batch, 1, height, width)
        legacy_map = confidence_legacy.view(batch, 1, height, width)
        edge_mean = self._region_mean(confidence_map, edge_mask)
        interior_mean = self._region_mean(confidence_map, interior_mask)
        edge_ratio = edge_mean / interior_mean.clamp_min(1e-8)

        return {
            "theta": theta,
            "theta_legacy": theta_legacy,
            "theta_boundary_safe": theta_safe,
            "boundary_theta_blend": blend,
            "feat_src": feat_src,
            "feat_tgt": feat_tgt,
            "conf_map": confidence_map,
            "conf_map_legacy": legacy_map,
            "conf_map_max": confidence_max.view(batch, 1, height, width),
            "confidence_peak_map": peak_confidence.view(
                batch, 1, height, width
            ),
            "confidence_entropy_map": entropy_confidence.view(
                batch, 1, height, width
            ),
            "bidirectional_consistency_map": (
                bidirectional_consistency.view(batch, 1, height, width)
            ),
            "entropy_map": entropy_normalized.view(
                batch, 1, height, width
            ),
            "correlation": correlation,
            "boundary_prior": prior,
            "edge_conf_ratio": edge_ratio,
        }


class FixedGaussianSobel(nn.Module):
    """Fixed 3x3 Gaussian smoothing followed by normalized Sobel gradients."""

    def __init__(self):
        super().__init__()
        gaussian = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]
        ) / 16.0
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("gaussian", gaussian.view(1, 1, 3, 3))
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    @staticmethod
    def _filter(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, kernel)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        structure = image.mean(dim=1, keepdim=True)
        smoothed = self._filter(structure, self.gaussian)
        grad_x = self._filter(smoothed, self.sobel_x)
        grad_y = self._filter(smoothed, self.sobel_y)
        return torch.cat([grad_x, grad_y], dim=1)


def _nig_reliability(
    prediction: Dict[str, torch.Tensor],
    reliability_floor: float,
    maximum_uncertainty: float,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    eta = prediction["eta"].clamp_min(eps)
    kappa_minus_one = (prediction["kappa"] - 1.0).clamp_min(eps)
    rho = prediction["rho"].clamp_min(eps)
    raw_cap = max(float(maximum_uncertainty) * 1.0e4, 1.0e6)
    u_a_raw = torch.nan_to_num(
        rho / kappa_minus_one, nan=raw_cap, posinf=raw_cap, neginf=0.0
    ).clamp(0.0, raw_cap)
    u_e_raw = torch.nan_to_num(
        rho / (eta * kappa_minus_one + eps),
        nan=raw_cap,
        posinf=raw_cap,
        neginf=0.0,
    ).clamp(0.0, raw_cap)
    u_a = u_a_raw.clamp(max=maximum_uncertainty)
    u_e = u_e_raw.clamp(max=maximum_uncertainty)
    reliability = torch.exp(-(u_a + u_e))
    reliability_tilde = (
        reliability_floor + (1.0 - reliability_floor) * reliability
    )
    return {
        "u_a": u_a,
        "u_e": u_e,
        "u_a_raw": u_a_raw,
        "u_e_raw": u_e_raw,
        "u_e_clip_ratio": (u_e_raw >= maximum_uncertainty).to(u_e_raw.dtype),
        "R": reliability,
        "R_tilde": reliability_tilde,
        "total_uncertainty": u_a + u_e,
    }


class ProgressiveEvidentialUNet(EvidentialUNet):
    """Legacy U-Net plus auxiliary NIG context and a bounded UMEC branch."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        max_dvf: float = 0.2,
        max_evidence: float = 50.0,
        min_evidence: float = 0.0,
        min_rho: float = 0.0,
        reliability_floor: float = 0.1,
        max_uncertainty: float = 50.0,
        gradient_gain: float = 0.1,
        use_umec: bool = True,
        umec_max_correction: float = 0.02,
        use_dilated_bottleneck: bool = True,
    ):
        kwargs = {
            "in_channels": in_channels,
            "base_channels": base_channels,
        }
        bounded_nig = _accepts_argument(EvidentialUNet.__init__, "max_dvf")
        if bounded_nig:
            kwargs.update(
                {
                    "max_dvf": max_dvf,
                    "max_evidence": max_evidence,
                    "min_evidence": min_evidence,
                    "min_rho": min_rho,
                }
            )
        super().__init__(**kwargs)
        self._bounded_nig = bounded_nig
        self.reliability_floor = float(reliability_floor)
        self.max_uncertainty = float(max_uncertainty)
        self.gradient_gain = float(gradient_gain)
        self.use_umec = bool(use_umec)
        self.umec_max_correction = float(umec_max_correction)
        self.use_dilated_bottleneck = bool(use_dilated_bottleneck)

        self.gradient_adapter = nn.Conv2d(
            4, base_channels, kernel_size=3, padding=1, bias=False
        )
        if self.use_dilated_bottleneck:
            self.dilated_bottleneck = MultiScaleDilatedResidualBottleneck(
                base_channels * 8
            )
        else:
            self.dilated_bottleneck = nn.Identity()
        self.aux_head_quarter = nn.Conv2d(
            base_channels * 4, 8, kernel_size=1
        )
        self.aux_head_half = nn.Conv2d(
            base_channels * 2, 8, kernel_size=1
        )

        umec_in_channels = base_channels + 9
        umec_hidden = max(base_channels // 2, 8)
        self.umec = nn.Sequential(
            nn.Conv2d(umec_in_channels, umec_hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(umec_hidden, 2, kernel_size=3, padding=1),
        )
        self._initialize_new_branches()

    def _initialize_new_branches(self) -> None:
        nn.init.zeros_(self.gradient_adapter.weight)
        for head in (self.aux_head_quarter, self.aux_head_half):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if isinstance(
            self.dilated_bottleneck, MultiScaleDilatedResidualBottleneck
        ):
            self.dilated_bottleneck.reset_identity()
        last = self.umec[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _decode_nig(self, raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        (
            gamma_x,
            eta_x_raw,
            kappa_x_raw,
            rho_x_raw,
            gamma_y,
            eta_y_raw,
            kappa_y_raw,
            rho_y_raw,
        ) = torch.chunk(raw, 8, dim=1)
        eps = 1e-6

        if self._bounded_nig:
            gamma_x = torch.tanh(gamma_x) * self.max_dvf
            gamma_y = torch.tanh(gamma_y) * self.max_dvf
            eta_x = (
                self.softplus(eta_x_raw) + self.min_evidence + eps
            ).clamp(max=self.max_evidence)
            eta_y = (
                self.softplus(eta_y_raw) + self.min_evidence + eps
            ).clamp(max=self.max_evidence)
            kappa_x = (
                self.softplus(kappa_x_raw) + 1.0 + eps
            ).clamp(max=self.max_evidence + 1.0)
            kappa_y = (
                self.softplus(kappa_y_raw) + 1.0 + eps
            ).clamp(max=self.max_evidence + 1.0)
            rho_x = (
                self.softplus(rho_x_raw) + self.min_rho + eps
            ).clamp(max=self.max_evidence)
            rho_y = (
                self.softplus(rho_y_raw) + self.min_rho + eps
            ).clamp(max=self.max_evidence)
        else:
            eta_x = self.softplus(eta_x_raw) + eps
            eta_y = self.softplus(eta_y_raw) + eps
            kappa_x = self.softplus(kappa_x_raw) + 1.0
            kappa_y = self.softplus(kappa_y_raw) + 1.0
            rho_x = self.softplus(rho_x_raw) + eps
            rho_y = self.softplus(rho_y_raw) + eps

        return {
            "gamma": torch.cat([gamma_x, gamma_y], dim=1),
            "eta": torch.cat([eta_x, eta_y], dim=1),
            "kappa": torch.cat([kappa_x, kappa_y], dim=1),
            "rho": torch.cat([rho_x, rho_y], dim=1),
        }

    @staticmethod
    def _upsample(tensor: torch.Tensor, size) -> torch.Tensor:
        # DVFs use normalized coordinates, so values are not multiplied by 2.
        return F.interpolate(
            tensor, size=size, mode="bilinear", align_corners=False
        )

    def forward(
        self, x: torch.Tensor, gradient_hint: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        skip1, pooled = self.enc1(x)
        if gradient_hint is not None:
            skip1 = skip1 + self.gradient_gain * self.gradient_adapter(
                gradient_hint
            )
            pooled = self.enc1.pool(skip1)
        skip2, pooled = self.enc2(pooled)
        skip3, pooled = self.enc3(pooled)
        bottleneck = self.bottleneck(pooled)
        bottleneck = self.dilated_bottleneck(bottleneck)

        decoded_quarter = self.dec3(bottleneck, skip3)
        decoded_half = self.dec2(decoded_quarter, skip2)
        decoded_full = self.dec1(decoded_half, skip1)

        full = self._decode_nig(self.head(decoded_full))
        quarter = self._decode_nig(self.aux_head_quarter(decoded_quarter))
        half = self._decode_nig(self.aux_head_half(decoded_half))
        quarter.update(
            _nig_reliability(
                quarter, self.reliability_floor, self.max_uncertainty
            )
        )
        half.update(
            _nig_reliability(
                half, self.reliability_floor, self.max_uncertainty
            )
        )
        full["scales"] = {"quarter": quarter, "half": half}
        full["decoder_full"] = decoded_full
        return full

    def apply_umec(
        self,
        fine_output: Dict[str, torch.Tensor],
        baseline_dvf: torch.Tensor,
        reliability: torch.Tensor,
        total_uncertainty: torch.Tensor,
        support: torch.Tensor,
        gradient_hint: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        full_size = baseline_dvf.shape[-2:]
        quarter = fine_output["scales"]["quarter"]
        half = fine_output["scales"]["half"]

        dvf_quarter = quarter["R_tilde"] * quarter["gamma"]
        dvf_half = self._upsample(
            dvf_quarter, half["gamma"].shape[-2:]
        ) + half["R_tilde"] * half["gamma"]
        quarter_full = self._upsample(dvf_quarter, full_size) * support
        half_full = self._upsample(dvf_half, full_size) * support
        progressive_candidate = baseline_dvf + half_full

        uncertainty = (
            total_uncertainty.mean(dim=1, keepdim=True)
            / max(self.max_uncertainty, 1e-6)
        ).clamp(0.0, 1.0)
        disagreement = torch.norm(
            half_full - baseline_dvf, dim=1, keepdim=True
        ).clamp(max=1.0)
        if gradient_hint is None:
            structure_delta = baseline_dvf.new_zeros(
                (baseline_dvf.shape[0], 1, *full_size)
            )
        else:
            structure_delta = 0.5 * (
                (gradient_hint[:, 0:1] - gradient_hint[:, 2:3]).abs()
                + (gradient_hint[:, 1:2] - gradient_hint[:, 3:4]).abs()
            )

        umec_input = torch.cat(
            [
                fine_output["decoder_full"],
                baseline_dvf,
                quarter_full,
                half_full,
                uncertainty,
                disagreement,
                structure_delta,
            ],
            dim=1,
        )
        if self.use_umec:
            raw_correction = (
                torch.tanh(self.umec(umec_input)) * self.umec_max_correction
            )
        else:
            raw_correction = torch.zeros_like(baseline_dvf)

        # Uncertainty conditions the corrector but is detached so the NIG head
        # cannot lower its own loss by manipulating the correction amplitude.
        gate = support * (0.5 + 0.5 * uncertainty.detach())
        correction = raw_correction * gate
        return {
            "dvf_quarter": quarter_full,
            "dvf_half": half_full,
            "progressive_candidate": progressive_candidate,
            "umec_raw": raw_correction,
            "umec_gate": gate,
            "umec_correction": correction,
        }


class ConservativeAdvancedADRNet(Advanced_ADRNet):
    """Legacy coarse/fine path with bounded, opt-in residual enhancements."""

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
        boundary_strength: float = 0.25,
        boundary_floor: float = 0.25,
        boundary_width: float = 0.125,
        boundary_theta_blend: float = 0.25,
        use_sobel: bool = True,
        gradient_gain: float = 0.1,
        use_umec: bool = True,
        umec_max_correction: float = 0.02,
        use_dilated_bottleneck: bool = True,
        mask_invalid_reliability: bool = True,
    ):
        nn.Module.__init__(self)
        self.use_coarse_conf_input = bool(use_coarse_conf_input)
        self.reliability_floor = float(reliability_floor)
        self.max_uncertainty = float(max_uncertainty)
        self.use_sobel = bool(use_sobel)
        self.mask_invalid_reliability = bool(mask_invalid_reliability)

        self.coarse = BoundaryAwareLoFTRAffine(
            in_channels=in_channels,
            feat_dim=loftr_feat_dim,
            num_blocks=loftr_blocks,
            num_heads=loftr_heads,
            conf_temperature=conf_temperature,
            use_confidence_weighting=use_confidence_weighting,
            boundary_strength=boundary_strength,
            boundary_floor=boundary_floor,
            boundary_width=boundary_width,
            boundary_theta_blend=boundary_theta_blend,
        )
        fine_in_channels = in_channels * 2 + (
            1 if self.use_coarse_conf_input else 0
        )
        self.fine = ProgressiveEvidentialUNet(
            in_channels=fine_in_channels,
            base_channels=unet_base_channels,
            max_dvf=max_dvf,
            max_evidence=max_evidence,
            min_evidence=min_evidence,
            min_rho=min_rho,
            reliability_floor=reliability_floor,
            max_uncertainty=max_uncertainty,
            gradient_gain=gradient_gain,
            use_umec=use_umec,
            umec_max_correction=umec_max_correction,
            use_dilated_bottleneck=use_dilated_bottleneck,
        )
        self.sobel = FixedGaussianSobel()
        self.stn = SpatialTransformer()

    def _compute_primary_reliability(
        self, eta: torch.Tensor, kappa: torch.Tensor, rho: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        kwargs = {"R_min": self.reliability_floor}
        if _accepts_argument(
            Advanced_ADRNet._compute_reliability, "max_uncertainty"
        ):
            kwargs["max_uncertainty"] = self.max_uncertainty
        return Advanced_ADRNet._compute_reliability(
            eta, kappa, rho, **kwargs
        )

    def _affine_support(
        self, image: torch.Tensor, theta: torch.Tensor
    ) -> torch.Tensor:
        if not self.mask_invalid_reliability:
            return torch.ones_like(image[:, :1])
        # Detaching prevents the model from changing theta merely to enlarge
        # the reliability mask. No GT transform or image intensity is used.
        support = self.stn.warp_affine(
            torch.ones_like(image[:, :1]), theta.detach()
        )
        return (support > 0.999).to(dtype=image.dtype)

    @staticmethod
    def _masked_mean(
        value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        expanded = mask.expand_as(value)
        return (value * expanded).sum() / expanded.sum().clamp_min(eps)

    def forward(
        self, image_src: torch.Tensor, image_tgt: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        coarse = self.coarse(image_src, image_tgt)
        theta = coarse["theta"]
        warped_affine = self.stn.warp_affine(image_src, theta)

        if self.use_coarse_conf_input:
            confidence = F.interpolate(
                coarse["conf_map"],
                size=image_tgt.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            fine_input = torch.cat(
                [image_tgt, warped_affine, confidence], dim=1
            )
        else:
            fine_input = torch.cat([image_tgt, warped_affine], dim=1)

        if self.use_sobel:
            target_gradient = self.sobel(image_tgt)
            moving_gradient = self.sobel(warped_affine)
            gradient_hint = torch.cat(
                [target_gradient, moving_gradient], dim=1
            )
        else:
            gradient_hint = None

        fine = self.fine(fine_input, gradient_hint=gradient_hint)
        reliability_raw = self._compute_primary_reliability(
            fine["eta"], fine["kappa"], fine["rho"]
        )
        support = self._affine_support(image_src, theta)
        reliability_effective = reliability_raw["R"] * support
        reliability_tilde_effective = reliability_raw["R_tilde"] * support
        baseline_dvf = reliability_tilde_effective * fine["gamma"]

        umec = self.fine.apply_umec(
            fine_output=fine,
            baseline_dvf=baseline_dvf,
            reliability=reliability_effective,
            total_uncertainty=reliability_raw["total_uncertainty"],
            support=support,
            gradient_hint=gradient_hint,
        )
        dvf_modulated = baseline_dvf + umec["umec_correction"]
        warped_final = self.stn.warp_dvf(warped_affine, dvf_modulated)
        warped_unmodulated = self.stn.warp_dvf(
            warped_affine, fine["gamma"]
        )

        invalid = 1.0 - support
        if invalid.sum().item() > 0:
            invalid_reliability_mean = self._masked_mean(
                reliability_effective, invalid
            )
            raw_invalid_reliability_mean = self._masked_mean(
                reliability_raw["R"], invalid
            )
        else:
            invalid_reliability_mean = image_src.new_tensor(0.0)
            raw_invalid_reliability_mean = image_src.new_tensor(0.0)

        result = dict(coarse)
        result.update(
            {
                "warped_affine": warped_affine,
                "dvf": fine["gamma"],
                "dvf_modulated": dvf_modulated,
                "gamma": fine["gamma"],
                "eta": fine["eta"],
                "kappa": fine["kappa"],
                "rho": fine["rho"],
                "R": reliability_effective,
                "R_tilde": reliability_tilde_effective,
                "R_raw": reliability_raw["R"],
                "R_tilde_raw": reliability_raw["R_tilde"],
                "u_a": reliability_raw["u_a"],
                "u_e": reliability_raw["u_e"],
                "u_a_raw": reliability_raw.get(
                    "u_a_raw", reliability_raw["u_a"]
                ),
                "u_e_raw": reliability_raw.get(
                    "u_e_raw", reliability_raw["u_e"]
                ),
                "u_e_clip_ratio": reliability_raw.get(
                    "u_e_clip_ratio",
                    torch.zeros_like(reliability_raw["u_e"]),
                ),
                "total_uncertainty": reliability_raw["total_uncertainty"],
                "R_valid_mean": self._masked_mean(
                    reliability_raw["R"], support
                ),
                "u_a_valid_mean": self._masked_mean(
                    reliability_raw["u_a"], support
                ),
                "u_e_valid_mean": self._masked_mean(
                    reliability_raw["u_e"], support
                ),
                "R_invalid_mean": invalid_reliability_mean,
                "R_raw_invalid_mean": raw_invalid_reliability_mean,
                "affine_support": support,
                "scales": fine["scales"],
                "progressive_dvf_quarter": umec["dvf_quarter"],
                "progressive_dvf_half": umec["dvf_half"],
                "progressive_candidate": umec["progressive_candidate"],
                "umec_raw": umec["umec_raw"],
                "umec_gate": umec["umec_gate"],
                "umec_gate_floor_map": umec.get(
                    "umec_gate_floor_map",
                    torch.zeros_like(umec["umec_gate"]),
                ),
                "umec_gate_joint_confidence": umec.get(
                    "umec_gate_joint_confidence",
                    torch.zeros_like(umec["umec_gate"]),
                ),
                "umec_gate_agreement": umec.get(
                    "umec_gate_agreement",
                    torch.zeros_like(umec["umec_gate"]),
                ),
                "umec_correction": umec["umec_correction"],
                "warped_final": warped_final,
                "warped_final_unmodulated": warped_unmodulated,
            }
        )
        if gradient_hint is not None:
            result["sobel_target"] = gradient_hint[:, :2]
            result["sobel_moving"] = gradient_hint[:, 2:]
        return result
