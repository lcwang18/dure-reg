"""RAGE: correspondence reliability for global affine estimation."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from advanced_adrnet import LoFTRAffine


class CorrespondenceRiskAffine(LoFTRAffine):
    """Estimate coarse reliability from spatial ambiguity and soft cycles.

    Reliability weights cross-modal features for affine regression.
    """

    def __init__(
        self,
        *args,
        use_coarse_risk: bool = True,
        attention_enabled: bool = True,
        **kwargs,
    ):
        if not attention_enabled:
            kwargs["num_blocks"] = 0
        super().__init__(*args, **kwargs)
        self.use_coarse_risk = bool(use_coarse_risk)
        self.attention_enabled = bool(attention_enabled)

    @staticmethod
    def _coordinates(
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )
        return torch.stack([xx, yy], dim=-1).reshape(-1, 2)

    @staticmethod
    def _unit_interval(value: torch.Tensor) -> torch.Tensor:
        # The formulas are analytically in [0, 1]. This projection only
        # removes floating-point round-off; it is not a tunable threshold.
        return torch.nan_to_num(
            value, nan=1.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)

    @staticmethod
    def _reverse_expected_source(
        logits: torch.Tensor, source_coordinates: torch.Tensor
    ) -> torch.Tensor:
        """Compute P_os @ coordinates without a resident N x N P_os."""

        def reverse_chunk(
            source_to_target_logits: torch.Tensor,
            coordinates: torch.Tensor,
        ) -> torch.Tensor:
            probability = F.softmax(
                source_to_target_logits.transpose(1, 2), dim=-1
            )
            return torch.bmm(probability, coordinates)

        # Chunk the computation while retaining the full softmax domain.
        tile_size = 256
        chunks = []
        for start in range(0, logits.shape[-1], tile_size):
            tile = logits[:, :, start : start + tile_size]
            if torch.is_grad_enabled() and tile.requires_grad:
                expected = checkpoint(
                    reverse_chunk,
                    tile,
                    source_coordinates,
                    use_reentrant=False,
                )
            else:
                expected = reverse_chunk(tile, source_coordinates)
            chunks.append(expected)
        return torch.cat(chunks, dim=1)

    @torch.inference_mode()
    def query_probability_rows(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        query_indices: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Recompute only selected rows of P_so for diagnostics.

        Keeping the full N x N probability matrix after forward would cost
        64 MiB per 64x64 sample in float32.  This inference-only path stores
        K x N probabilities, where K is normally two query tokens.
        """

        feat_source = self.feature_net(source)
        feat_target = self.feature_net(target)
        _, _, height, width = feat_source.shape
        source_tokens = self._to_sequence(feat_source)
        target_tokens = self._to_sequence(feat_target)
        for block in self.blocks:
            source_tokens, target_tokens = block(
                source_tokens, target_tokens
            )

        source_tokens = F.normalize(source_tokens, dim=-1)
        target_tokens = F.normalize(target_tokens, dim=-1)
        query_indices = query_indices.to(
            device=source.device, dtype=torch.long
        )
        if query_indices.dim() == 1:
            query_indices = query_indices.unsqueeze(0).expand(
                source.shape[0], -1
            )
        if query_indices.shape[0] != source.shape[0]:
            raise ValueError(
                "query_indices batch does not match source batch"
            )
        if query_indices.numel() and (
            int(query_indices.min()) < 0
            or int(query_indices.max()) >= height * width
        ):
            raise IndexError("query token index is outside the coarse grid")

        gather_index = query_indices.unsqueeze(-1).expand(
            -1, -1, source_tokens.shape[-1]
        )
        selected_source = torch.gather(
            source_tokens, dim=1, index=gather_index
        )
        logits = torch.bmm(
            selected_source, target_tokens.transpose(1, 2)
        ) / max(float(self.conf_temperature), 1e-6)
        return {
            "probability_so_rows": F.softmax(logits, dim=-1),
            "query_indices": query_indices,
            "height": height,
            "width": width,
        }

    def forward(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        batch = source.shape[0]
        feat_source = self.feature_net(source)
        pyramid_source = getattr(self.feature_net, "last_pyramid", None)
        feat_target = self.feature_net(target)
        pyramid_target = getattr(self.feature_net, "last_pyramid", None)
        _, _, height, width = feat_source.shape

        source_tokens = self._to_sequence(feat_source)
        target_tokens = self._to_sequence(feat_target)
        for block in self.blocks:
            source_tokens, target_tokens = block(
                source_tokens, target_tokens
            )

        if not self.use_coarse_risk:
            pooled_source = source_tokens.mean(dim=1)
            pooled_target = target_tokens.mean(dim=1)
            theta = self.affine_head(
                torch.cat([pooled_source, pooled_target], dim=-1)
            ).view(-1, 2, 3)
            zero_map = source.new_zeros((batch, 1, height, width))
            one_map = source.new_ones((batch, 1, height, width))
            coordinates = self._coordinates(
                height,
                width,
                device=source.device,
                dtype=source.dtype,
            ).view(1, height, width, 2).expand(batch, -1, -1, -1)
            normalized_coordinates = coordinates.clone()
            normalized_coordinates[..., 0] = (
                normalized_coordinates[..., 0]
                * (2.0 / max(width - 1, 1))
                - 1.0
            )
            normalized_coordinates[..., 1] = (
                normalized_coordinates[..., 1]
                * (2.0 / max(height - 1, 1))
                - 1.0
            )
            return {
                "theta": theta,
                "feat_src": feat_source,
                "feat_tgt": feat_target,
                "conf_map": one_map,
                "conf_map_max": one_map,
                "entropy_map": zero_map,
                "correlation": None,
                "coarse_risk_map": zero_map,
                "coarse_reliability_map": one_map,
                "spatial_ambiguity_map": zero_map,
                "soft_cycle_risk_map": zero_map,
                "soft_cycle_position": coordinates,
                "soft_match_position": normalized_coordinates.reshape(
                    batch, height * width, 2
                ),
                "visual_pyramid_source": pyramid_source,
                "visual_pyramid_target": pyramid_target,
            }

        source_normalized = F.normalize(source_tokens, dim=-1)
        target_normalized = F.normalize(target_tokens, dim=-1)
        similarity = torch.bmm(
            source_normalized, target_normalized.transpose(1, 2)
        )
        logits = similarity / max(float(self.conf_temperature), 1e-6)
        probability_so = F.softmax(logits, dim=-1)

        coordinates = self._coordinates(
            height,
            width,
            device=source.device,
            dtype=source.dtype,
        )
        source_coordinates = coordinates.unsqueeze(0).expand(batch, -1, -1)
        target_coordinates = source_coordinates
        diagonal_squared = max(
            float((height - 1) ** 2 + (width - 1) ** 2), 1.0
        )

        mean_target = torch.bmm(probability_so, target_coordinates)
        mean_target_normalized = mean_target.clone()
        mean_target_normalized[..., 0] = (
            mean_target_normalized[..., 0]
            * (2.0 / max(width - 1, 1))
            - 1.0
        )
        mean_target_normalized[..., 1] = (
            mean_target_normalized[..., 1]
            * (2.0 / max(height - 1, 1))
            - 1.0
        )
        target_radius_squared = target_coordinates.square().sum(
            dim=-1, keepdim=True
        )
        second_moment = torch.bmm(
            probability_so, target_radius_squared
        )
        ambiguity = (
            second_moment - mean_target.square().sum(dim=-1, keepdim=True)
        ).squeeze(-1) / diagonal_squared
        ambiguity = self._unit_interval(ambiguity)

        # This is exactly P_os @ source_coordinates, evaluated in tiles.
        reverse_source = self._reverse_expected_source(
            logits, source_coordinates
        )
        cycle_source = torch.bmm(probability_so, reverse_source)
        cycle_risk = (
            (cycle_source - source_coordinates).square().sum(dim=-1)
            / diagonal_squared
        )
        cycle_risk = self._unit_interval(cycle_risk)

        risk = 1.0 - (1.0 - ambiguity) * (1.0 - cycle_risk)
        risk = self._unit_interval(risk)
        affine_weight = 1.0 - risk

        normalized_weight = affine_weight / affine_weight.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)
        if self.use_confidence_weighting:
            pooled_source = (
                source_tokens * normalized_weight.unsqueeze(-1)
            ).sum(dim=1)
            pooled_target = (
                target_tokens * normalized_weight.unsqueeze(-1)
            ).sum(dim=1)
        else:
            pooled_source = source_tokens.mean(dim=1)
            pooled_target = target_tokens.mean(dim=1)

        theta = self.affine_head(
            torch.cat([pooled_source, pooled_target], dim=-1)
        ).view(-1, 2, 3)
        risk_map = risk.view(batch, 1, height, width)
        reliability_map = (1.0 - risk).view(batch, 1, height, width)

        return {
            "theta": theta,
            "feat_src": feat_source,
            "feat_tgt": feat_target,
            "conf_map": reliability_map,
            "conf_map_max": reliability_map,
            "entropy_map": ambiguity.view(batch, 1, height, width),
            "correlation": None,
            "coarse_risk_map": risk_map,
            "coarse_reliability_map": reliability_map,
            "spatial_ambiguity_map": ambiguity.view(
                batch, 1, height, width
            ),
            "soft_cycle_risk_map": cycle_risk.view(
                batch, 1, height, width
            ),
                "soft_cycle_position": cycle_source.view(
                    batch, height, width, 2
                ),
                "soft_match_position": mean_target_normalized,
                "visual_pyramid_source": pyramid_source,
                "visual_pyramid_target": pyramid_target,
            }
