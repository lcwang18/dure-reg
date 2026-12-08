"""DuRe-Reg: RAGE-based affine estimation and UARR refinement."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from advanced_adrnet import EvidentialUNet, SpatialTransformer
from conservative_model import (
    FixedGaussianSobel,
    MultiScaleDilatedResidualBottleneck,
    _nig_reliability,
)
from correspondence_risk import CorrespondenceRiskAffine
from visual_foundation import VisualFoundationBackbone, parse_dino_layers


class RiskConditionedMSNIGUNet(EvidentialUNet):
    """U-Net with independent displacement and risk-conditioned evidence.

    The displacement heads only see decoder features. Risk is concatenated
    after displacement prediction and is therefore structurally unable to
    alter gamma directly.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        max_dvf: float = 0.2,
        max_evidence: float = 50.0,
        min_evidence: float = 0.0,
        min_rho: float = 0.0,
        max_uncertainty: float = 50.0,
        eta_initial: float = 0.2,
        kappa_minus_one_initial: float = 1.0,
        rho_initial: float = 0.5,
        nig_mode: str = "ms",
        deterministic: bool = False,
        risk_to_evidence: bool = True,
        use_sobel: bool = True,
        gradient_gain: float = 0.1,
        use_dilated_bottleneck: bool = True,
        use_visual_features: bool = False,
        visual_dims: Optional[Dict[str, int]] = None,
    ):
        super().__init__(
            in_channels=in_channels,
            base_channels=base_channels,
            max_dvf=max_dvf,
            max_evidence=max_evidence,
            min_evidence=min_evidence,
            min_rho=min_rho,
        )
        nig_mode = str(nig_mode).lower()
        if nig_mode not in ("fs", "ms"):
            raise ValueError("nig_mode must be 'fs' or 'ms'")
        self.nig_mode = nig_mode
        self.deterministic = bool(deterministic)
        self.risk_to_evidence = bool(risk_to_evidence)
        self.use_sobel = bool(use_sobel)
        self.gradient_gain = float(gradient_gain)
        self.max_uncertainty = float(max_uncertainty)
        self.use_visual_features = bool(use_visual_features)
        self.eta_initial = max(float(eta_initial), 1e-6)
        self.kappa_minus_one_initial = max(
            float(kappa_minus_one_initial), 1e-6
        )
        self.rho_initial = max(float(rho_initial), 1e-6)

        # Remove the inherited joint 8-channel head. There is no dormant
        # joint path: gamma and evidence are separate modules at every scale.
        self.head = nn.Identity()
        self.gamma_head_full = nn.Conv2d(base_channels, 2, kernel_size=1)
        self.evidence_head_full = None if self.deterministic else nn.Conv2d(
            base_channels + 1, 6, kernel_size=1
        )

        if self.nig_mode == "ms" and not self.deterministic:
            self.gamma_head_quarter = nn.Conv2d(
                base_channels * 4, 2, kernel_size=1
            )
            self.evidence_head_quarter = nn.Conv2d(
                base_channels * 4 + 1, 6, kernel_size=1
            )
            self.gamma_head_half = nn.Conv2d(
                base_channels * 2, 2, kernel_size=1
            )
            self.evidence_head_half = nn.Conv2d(
                base_channels * 2 + 1, 6, kernel_size=1
            )
        else:
            self.gamma_head_quarter = None
            self.evidence_head_quarter = None
            self.gamma_head_half = None
            self.evidence_head_half = None

        self.gradient_adapter = nn.Conv2d(
            4, base_channels, kernel_size=3, padding=1, bias=False
        )
        self.dilated_bottleneck = (
            MultiScaleDilatedResidualBottleneck(base_channels * 8)
            if use_dilated_bottleneck
            else nn.Identity()
        )
        if self.use_visual_features:
            if visual_dims is None:
                raise ValueError("visual_dims are required for visual fine features")
            half_dim = int(visual_dims["half"])
            quarter_dim = int(visual_dims["quarter"])
            eighth_dim = int(visual_dims["eighth"])
            # Source and target features are concatenated after the source
            # feature pyramid has been warped by the predicted affine theta.
            self.visual_half_adapter = nn.Conv2d(
                half_dim * 2, base_channels * 2, kernel_size=1, bias=False
            )
            self.visual_quarter_adapter = nn.Conv2d(
                quarter_dim * 2, base_channels * 4, kernel_size=1, bias=False
            )
            self.visual_eighth_adapter = nn.Conv2d(
                eighth_dim * 2, base_channels * 8, kernel_size=1, bias=False
            )
            # Start from the established image-only U-Net and let the
            # adapters learn how much semantic guidance to inject.
            for adapter in (
                self.visual_half_adapter,
                self.visual_quarter_adapter,
                self.visual_eighth_adapter,
            ):
                nn.init.zeros_(adapter.weight)
        else:
            self.visual_half_adapter = None
            self.visual_quarter_adapter = None
            self.visual_eighth_adapter = None
        self._initialize_heads()

    def _initialize_heads(self) -> None:
        nn.init.zeros_(self.gamma_head_full.weight)
        nn.init.zeros_(self.gamma_head_full.bias)
        nn.init.zeros_(self.gradient_adapter.weight)
        for head in (self.gamma_head_quarter, self.gamma_head_half):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        eta_raw = self._softplus_inverse(
            max(self.eta_initial - self.min_evidence, 1e-6)
        )
        kappa_raw = self._softplus_inverse(
            self.kappa_minus_one_initial
        )
        rho_raw = self._softplus_inverse(
            max(self.rho_initial - self.min_rho, 1e-6)
        )
        for head in (
            self.evidence_head_full,
            self.evidence_head_quarter,
            self.evidence_head_half,
        ):
            if head is None:
                continue
            nn.init.zeros_(head.weight)
            with torch.no_grad():
                for channel, bias in (
                    (0, eta_raw),
                    (1, kappa_raw),
                    (2, rho_raw),
                    (3, eta_raw),
                    (4, kappa_raw),
                    (5, rho_raw),
                ):
                    head.bias[channel].fill_(bias)
        if isinstance(
            self.dilated_bottleneck, MultiScaleDilatedResidualBottleneck
        ):
            self.dilated_bottleneck.reset_identity()

    @staticmethod
    def _softplus_inverse(value: float) -> float:
        return math.log(math.expm1(max(float(value), 1e-6)))

    def _decode_gamma(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw) * self.max_dvf

    def _decode_evidence(self, raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        eta_x, kappa_x, rho_x, eta_y, kappa_y, rho_y = torch.chunk(
            raw, 6, dim=1
        )
        eps = 1e-6

        def eta(value):
            return (
                self.softplus(value) + self.min_evidence + eps
            ).clamp(max=self.max_evidence)

        def kappa(value):
            return (self.softplus(value) + 1.0 + eps).clamp(
                max=self.max_evidence + 1.0
            )

        def rho(value):
            return (
                self.softplus(value) + self.min_rho + eps
            ).clamp(max=self.max_evidence)

        return {
            "eta": torch.cat([eta(eta_x), eta(eta_y)], dim=1),
            "kappa": torch.cat(
                [kappa(kappa_x), kappa(kappa_y)], dim=1
            ),
            "rho": torch.cat([rho(rho_x), rho(rho_y)], dim=1),
        }

    @staticmethod
    def _neutral_evidence(gamma: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Deterministic compatibility values yield R approximately one and
        # are never included in an evidential loss.
        eta = torch.ones_like(gamma)
        kappa = torch.full_like(gamma, 2.0)
        rho = torch.full_like(gamma, 1e-6)
        return {"eta": eta, "kappa": kappa, "rho": rho}

    @staticmethod
    def _resize_risk(
        risk: torch.Tensor, size: torch.Size
    ) -> torch.Tensor:
        return F.interpolate(
            risk, size=size, mode="bilinear", align_corners=False
        )

    def _predict_scale(
        self,
        features: torch.Tensor,
        risk: torch.Tensor,
        gamma_head: nn.Module,
        evidence_head: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        gamma = self._decode_gamma(gamma_head(features))
        if evidence_head is None:
            prediction = {"gamma": gamma, **self._neutral_evidence(gamma)}
        else:
            risk_input = risk.detach() if self.risk_to_evidence else torch.zeros_like(risk)
            evidence = self._decode_evidence(
                evidence_head(torch.cat([features, risk_input], dim=1))
            )
            if self.risk_to_evidence:
                # Coarse risk modulates evidence, not displacement prediction.
                evidence["rho"] = (
                    evidence["rho"] * (1.0 + risk_input.expand_as(gamma))
                ).clamp(max=self.max_evidence)
            prediction = {
                "gamma": gamma,
                **evidence,
            }
        prediction.update(
            _nig_reliability(
                prediction,
                reliability_floor=0.0,
                maximum_uncertainty=self.max_uncertainty,
            )
        )
        return prediction

    def forward(
        self,
        image_pair: torch.Tensor,
        risk_full: torch.Tensor,
        gradient_hint: Optional[torch.Tensor] = None,
        visual_pyramid: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        skip1, pooled = self.enc1(image_pair)
        if self.use_sobel and gradient_hint is not None:
            skip1 = skip1 + self.gradient_gain * self.gradient_adapter(
                gradient_hint
            )
            pooled = self.enc1.pool(skip1)
        skip2, pooled = self.enc2(pooled)
        skip3, pooled = self.enc3(pooled)
        bottleneck = self.dilated_bottleneck(self.bottleneck(pooled))

        if self.use_visual_features and visual_pyramid is not None:
            def inject(
                feature: torch.Tensor,
                key: str,
                adapter: nn.Module,
            ) -> torch.Tensor:
                visual = visual_pyramid[key]
                if visual.shape[-2:] != feature.shape[-2:]:
                    visual = F.interpolate(
                        visual, size=feature.shape[-2:], mode="bilinear",
                        align_corners=False,
                    )
                return feature + adapter(visual)

            skip2 = inject(skip2, "half", self.visual_half_adapter)
            skip3 = inject(skip3, "quarter", self.visual_quarter_adapter)
            bottleneck = inject(
                bottleneck, "eighth", self.visual_eighth_adapter
            )

        decoded_quarter = self.dec3(bottleneck, skip3)
        decoded_half = self.dec2(decoded_quarter, skip2)
        decoded_full = self.dec1(decoded_half, skip1)

        risk_quarter = self._resize_risk(
            risk_full, decoded_quarter.shape[-2:]
        )
        risk_half = self._resize_risk(risk_full, decoded_half.shape[-2:])
        risk_full = self._resize_risk(risk_full, decoded_full.shape[-2:])
        full = self._predict_scale(
            decoded_full,
            risk_full,
            self.gamma_head_full,
            self.evidence_head_full,
        )
        scales: Dict[str, Dict[str, torch.Tensor]] = {}
        if self.gamma_head_quarter is not None:
            scales["quarter"] = self._predict_scale(
                decoded_quarter,
                risk_quarter,
                self.gamma_head_quarter,
                self.evidence_head_quarter,
            )
            scales["half"] = self._predict_scale(
                decoded_half,
                risk_half,
                self.gamma_head_half,
                self.evidence_head_half,
            )
        full["scales"] = scales
        full["risk_scales"] = {
            "quarter": risk_quarter,
            "half": risk_half,
            "full": risk_full,
        }
        return full


class RiskGuidedMSNIGADRNet(nn.Module):
    """Global affine estimation followed by multiscale residual refinement."""

    def __init__(
        self,
        in_channels: int = 1,
        loftr_feat_dim: int = 128,
        loftr_blocks: int = 2,
        loftr_heads: int = 8,
        attention_enabled: bool = True,
        conf_temperature: float = 0.1,
        use_confidence_weighting: bool = True,
        unet_base_channels: int = 32,
        max_dvf: float = 0.2,
        max_evidence: float = 50.0,
        min_evidence: float = 0.0,
        min_rho: float = 0.0,
        max_uncertainty: float = 50.0,
        eta_initial: float = 0.2,
        kappa_minus_one_initial: float = 1.0,
        rho_initial: float = 0.5,
        deterministic: bool = False,
        coarse_risk: bool = True,
        risk_to_evidence: bool = True,
        nig_mode: str = "ms",
        reliability_modulation: bool = True,
        reliability_fusion: bool = True,
        fusion_mode: str = "legacy",
        use_sobel: bool = True,
        gradient_gain: float = 0.1,
        use_dilated_bottleneck: bool = True,
        visual_mode: str = "none",
        visual_checkpoint: Optional[str] = None,
        visual_trainable: bool = False,
        visual_layers: tuple[int, ...] = (3, 5, 7, 11),
    ):
        super().__init__()
        self.deterministic = bool(deterministic)
        self.nig_mode = str(nig_mode).lower()
        self.reliability_modulation = bool(reliability_modulation)
        self.reliability_fusion = bool(reliability_fusion)
        self.fusion_mode = str(fusion_mode).lower()
        self.visual_mode = str(visual_mode).lower()
        if self.visual_mode not in ("none", "coarse", "multiscale"):
            raise ValueError(
                "visual_mode must be 'none', 'coarse', or 'multiscale'"
            )
        if self.fusion_mode not in ("legacy", "precision"):
            raise ValueError("fusion_mode must be 'legacy' or 'precision'")
        if self.deterministic:
            self.reliability_modulation = False
            self.reliability_fusion = False
        if self.nig_mode != "ms":
            self.reliability_fusion = False

        self.coarse = CorrespondenceRiskAffine(
            in_channels=in_channels,
            feat_dim=loftr_feat_dim,
            num_blocks=loftr_blocks,
            num_heads=loftr_heads,
            attention_enabled=attention_enabled,
            conf_temperature=conf_temperature,
            use_confidence_weighting=use_confidence_weighting,
            use_coarse_risk=coarse_risk,
        )
        self.visual_backbone = None
        if self.visual_mode != "none":
            self.visual_backbone = VisualFoundationBackbone(
                feat_dim=loftr_feat_dim,
                dino_checkpoint=visual_checkpoint,
                dino_trainable=visual_trainable,
                dino_layers=visual_layers,
            )
            # Keep the existing coarse matcher and risk computation intact;
            # only its per-image feature extractor is replaced.
            self.coarse.feature_net = self.visual_backbone
        self.fine = RiskConditionedMSNIGUNet(
            in_channels=in_channels * 2,
            base_channels=unet_base_channels,
            max_dvf=max_dvf,
            max_evidence=max_evidence,
            min_evidence=min_evidence,
            min_rho=min_rho,
            max_uncertainty=max_uncertainty,
            eta_initial=eta_initial,
            kappa_minus_one_initial=kappa_minus_one_initial,
            rho_initial=rho_initial,
            nig_mode=self.nig_mode,
            deterministic=self.deterministic,
            risk_to_evidence=risk_to_evidence,
            use_sobel=use_sobel,
            gradient_gain=gradient_gain,
            use_dilated_bottleneck=use_dilated_bottleneck,
            use_visual_features=self.visual_mode == "multiscale",
            visual_dims=(
                self.visual_backbone.visual_dims
                if self.visual_backbone is not None
                else None
            ),
        )
        self.use_sobel = bool(use_sobel)
        self.sobel = FixedGaussianSobel()
        self.stn = SpatialTransformer()

    def _align_risk(
        self,
        risk: torch.Tensor,
        theta: torch.Tensor,
        output_size: torch.Size,
    ) -> torch.Tensor:
        risk = F.interpolate(
            risk, size=output_size, mode="bilinear", align_corners=False
        )
        grid = F.affine_grid(
            theta.detach(), risk.size(), align_corners=self.stn.align_corners
        )
        return F.grid_sample(
            risk,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=self.stn.align_corners,
        ).clamp(0.0, 1.0)

    def _affine_support(
        self, image: torch.Tensor, theta: torch.Tensor
    ) -> torch.Tensor:
        # Continuous geometric support uses only theta and a constant field;
        # it does not expose image black borders or GT masks to the model.
        return self.stn.warp_affine(
            torch.ones_like(image[:, :1]), theta.detach()
        ).clamp(0.0, 1.0)

    @staticmethod
    def _upsample(value: torch.Tensor, size: torch.Size) -> torch.Tensor:
        # All DVFs are normalized-grid offsets. Interpolation preserves units.
        return F.interpolate(
            value, size=size, mode="bilinear", align_corners=False
        )

    @staticmethod
    def _masked_mean(
        value: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        expanded = mask.expand_as(value)
        return (value * expanded).sum() / expanded.sum().clamp_min(1e-8)

    def _reliability_fusion(
        self,
        full: Dict[str, torch.Tensor],
        support: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        gamma_full = full["gamma"]
        reliability_full = full["R"]
        if self.reliability_modulation:
            d_main = reliability_full * gamma_full
        else:
            d_main = gamma_full
        d_main = d_main * support

        d_aux = torch.zeros_like(d_main)
        reliability_aux = torch.zeros_like(reliability_full)
        gate_candidate = torch.zeros_like(reliability_full)
        weight_full = torch.ones_like(reliability_full)
        weight_half = torch.zeros_like(reliability_full)
        weight_quarter = torch.zeros_like(reliability_full)
        if "quarter" in full["scales"]:
            quarter = full["scales"]["quarter"]
            half = full["scales"]["half"]
            gamma_quarter_up = self._upsample(
                quarter["gamma"], half["gamma"].shape[-2:]
            )
            reliability_quarter_up = self._upsample(
                quarter["R"], half["R"].shape[-2:]
            )
            d_aux_half = (
                reliability_quarter_up * gamma_quarter_up
                + half["R"] * half["gamma"]
            ) / (reliability_quarter_up + half["R"] + 1e-8)
            reliability_aux_half = 0.5 * (
                reliability_quarter_up + half["R"]
            )
            d_aux = self._upsample(
                d_aux_half, gamma_full.shape[-2:]
            ) * support
            reliability_aux = self._upsample(
                reliability_aux_half, gamma_full.shape[-2:]
            )
            gate_candidate = (
                (1.0 - reliability_full) * reliability_aux
            ) * support

            if self.fusion_mode == "precision":
                gamma_quarter_full = self._upsample(
                    quarter["gamma"], gamma_full.shape[-2:]
                )
                gamma_half_full = self._upsample(
                    half["gamma"], gamma_full.shape[-2:]
                )
                uncertainty_quarter = self._upsample(
                    quarter["total_uncertainty"],
                    gamma_full.shape[-2:],
                )
                uncertainty_half = self._upsample(
                    half["total_uncertainty"],
                    gamma_full.shape[-2:],
                )
                uncertainty_full = full["total_uncertainty"]
                precision_quarter = uncertainty_quarter.clamp_min(
                    1e-6
                ).reciprocal()
                precision_half = uncertainty_half.clamp_min(
                    1e-6
                ).reciprocal()
                precision_full = uncertainty_full.clamp_min(
                    1e-6
                ).reciprocal()
                precision_sum = (
                    precision_quarter
                    + precision_half
                    + precision_full
                ).clamp_min(1e-8)
                weight_quarter = precision_quarter / precision_sum
                weight_half = precision_half / precision_sum
                weight_full = precision_full / precision_sum
                d_aux = (
                    weight_quarter * gamma_quarter_full
                    + weight_half * gamma_half_full
                ) / (weight_quarter + weight_half).clamp_min(1e-8)
                d_aux = d_aux * support
                gate_candidate = (1.0 - weight_full) * support

        gate = gate_candidate if self.reliability_fusion else torch.zeros_like(
            gate_candidate
        )
        if self.reliability_fusion and self.fusion_mode == "precision":
            quarter = full["scales"]["quarter"]
            half = full["scales"]["half"]
            gamma_quarter_full = self._upsample(
                quarter["gamma"], gamma_full.shape[-2:]
            )
            gamma_half_full = self._upsample(
                half["gamma"], gamma_full.shape[-2:]
            )
            d_final = (
                weight_full * gamma_full
                + weight_half * gamma_half_full
                + weight_quarter * gamma_quarter_full
            ) * support
        else:
            d_final = (1.0 - gate) * d_main + gate * d_aux
        return {
            "D_main": d_main,
            "D_aux": d_aux,
            "R_aux": reliability_aux,
            "fusion_gate_candidate": gate_candidate,
            "fusion_gate": gate,
            "D_final": d_final,
            "precision_weight_full": weight_full * support,
            "precision_weight_half": weight_half * support,
            "precision_weight_quarter": weight_quarter * support,
        }

    def forward(
        self, image_src: torch.Tensor, image_tgt: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        coarse = self.coarse(image_src, image_tgt)
        theta = coarse["theta"]
        visual_pyramid = None
        if self.visual_mode == "multiscale":
            pyramid_source = coarse.pop("visual_pyramid_source", None)
            pyramid_target = coarse.pop("visual_pyramid_target", None)
            if pyramid_source is None or pyramid_target is None:
                raise RuntimeError(
                    "multiscale visual mode did not receive both feature pyramids"
                )
            visual_pyramid = {}
            for key in ("half", "quarter", "eighth"):
                source_feature = self.stn.warp_affine(
                    pyramid_source[key], theta.detach()
                )
                visual_pyramid[key] = torch.cat(
                    [pyramid_target[key], source_feature], dim=1
                )
        warped_affine = self.stn.warp_affine(image_src, theta)
        risk_aligned = self._align_risk(
            coarse["coarse_risk_map"], theta, image_tgt.shape[-2:]
        )

        fine_input = torch.cat([image_tgt, warped_affine], dim=1)
        if self.use_sobel:
            gradient_hint = torch.cat(
                [self.sobel(image_tgt), self.sobel(warped_affine)], dim=1
            )
        else:
            gradient_hint = None
        fine = self.fine(
            fine_input,
            risk_full=risk_aligned,
            gradient_hint=gradient_hint,
            visual_pyramid=visual_pyramid,
        )

        support = self._affine_support(image_src, theta)
        fusion = self._reliability_fusion(fine, support)
        final_dvf = fusion["D_final"]
        warped_final = self.stn.warp_dvf(warped_affine, final_dvf)
        warped_unmodulated = self.stn.warp_dvf(
            warped_affine, fine["gamma"] * support
        )
        invalid = 1.0 - support

        result = dict(coarse)
        result.update(
            {
                "warped_affine": warped_affine,
                "dvf": fine["gamma"],
                "dvf_modulated": final_dvf,
                "gamma": fine["gamma"],
                "eta": fine["eta"],
                "kappa": fine["kappa"],
                "rho": fine["rho"],
                "R": fine["R"] * support,
                "R_tilde": fine["R"] * support,
                "R_raw": fine["R"],
                "R_tilde_raw": fine["R"],
                "u_a": fine["u_a"],
                "u_e": fine["u_e"],
                "u_a_raw": fine["u_a_raw"],
                "u_e_raw": fine["u_e_raw"],
                "u_e_clip_ratio": fine["u_e_clip_ratio"],
                "total_uncertainty": fine["total_uncertainty"],
                "R_valid_mean": self._masked_mean(fine["R"], support),
                "u_a_valid_mean": self._masked_mean(fine["u_a"], support),
                "u_e_valid_mean": self._masked_mean(fine["u_e"], support),
                "R_invalid_mean": self._masked_mean(
                    fine["R"] * invalid, invalid
                ),
                "R_raw_invalid_mean": self._masked_mean(
                    fine["R"], invalid
                ),
                "affine_support": support,
                "scales": fine["scales"],
                "risk_scales": fine["risk_scales"],
                "coarse_risk_aligned": risk_aligned,
                "full_uncertainty_map": fine[
                    "total_uncertainty"
                ].mean(dim=1, keepdim=True),
                "full_reliability_map": fine["R"].mean(
                    dim=1, keepdim=True
                ),
                **fusion,
                "warped_final": warped_final,
                "warped_final_unmodulated": warped_unmodulated,
            }
        )
        return result
