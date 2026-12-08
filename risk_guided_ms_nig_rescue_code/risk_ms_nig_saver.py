"""Validation diagnostics for coarse-to-fine registration."""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import _build_pair_paths, _load_bright_ids, _quiet_cv2_imread
from utils.saver import Saver, generate_checkerboard


class RiskGuidedMSNIGSaver(Saver):
    LINE_METHOD = "Risk-guided-MS-NIG"

    def __init__(self, opts):
        super().__init__(opts)
        self.query_visualization = bool(
            int(getattr(opts, "rg_query_visualization", 0))
        )
        self.checkerboard_10 = bool(
            int(getattr(opts, "rg_checkerboard_10", 1))
        )
        self.variant_label = str(
            getattr(opts, "rg_variant_label", self.LINE_METHOD)
        )
        self.precision_visualization = (
            str(getattr(opts, "rg_fusion_mode", "legacy")) == "precision"
            and bool(int(getattr(opts, "rg_reliability_fusion", 0)))
        )
        self.line_visualization = bool(
            int(getattr(opts, "rg_line_visualization", 1))
        )
        self.line_thresholds = self._parse_thresholds(
            getattr(opts, "rg_line_thresholds", "0.5,1,3,5")
        )
        self.line_cell_size = max(
            int(getattr(opts, "rg_line_cell_size", 8)), 1
        )
        self.line_max_per_cell = max(
            int(getattr(opts, "rg_line_max_per_cell", 1)), 1
        )
        self.line_endpoint_radius = max(
            int(getattr(opts, "rg_line_endpoint_radius", 1)), 0
        )
        self.full_size = int(getattr(opts, "full_size", 1024))
        self._line_pairs = []
        if self.line_visualization and hasattr(opts, "bright_data_dir"):
            try:
                ids, _ = _load_bright_ids(opts, "val")
                self._line_pairs = [
                    _build_pair_paths(opts.bright_data_dir, sample_id)
                    for sample_id in ids
                ]
            except (FileNotFoundError, RuntimeError):
                self.line_visualization = False
        self.line_output_root = os.path.join(
            opts.train_img_dir,
            opts.data_name,
            "val",
            "pixel_error_lines",
            self.variant_label,
        )

    @torch.inference_mode()
    def write_val_checkerboard(
        self, ep, idx, opt_img, sar_reg_img, num_checkers=6
    ):
        super().write_val_checkerboard(
            ep, idx, opt_img, sar_reg_img, num_checkers=num_checkers
        )
        if not self.checkerboard_10:
            return
        checkerboard = generate_checkerboard(
            opt_img, sar_reg_img, num_checkers=10
        )
        filename = os.path.join(
            self._val_series_dir(idx, "checkerboard_10x10"),
            "val_ep%05d_idx%03d_checkerboard_10x10.png" % (ep, idx),
        )
        cv2.imwrite(filename, (checkerboard * 255).astype(np.uint8))

    @staticmethod
    def _parse_thresholds(value):
        thresholds = []
        for item in str(value).split(","):
            item = item.strip()
            if item:
                thresholds.append(float(item))
        if not thresholds:
            raise ValueError("rg_line_thresholds must not be empty")
        return tuple(thresholds)

    @staticmethod
    def _format_threshold(value):
        return ("%g" % float(value)).replace(".", "p")

    @staticmethod
    def _thin_by_cell(coords, cell_size=8, max_per_cell=1):
        """Deterministic spatial thinning without row-major banding."""
        if coords.numel() == 0:
            return coords
        groups = {}
        for position, (y, x) in enumerate(coords.detach().cpu().tolist()):
            groups.setdefault((y // cell_size, x // cell_size), []).append(
                position
            )
        selected = []
        for (cell_y, cell_x), positions in groups.items():
            start = (
                (cell_y * 73856093) ^ (cell_x * 19349663)
            ) % len(positions)
            count = min(max_per_cell, len(positions))
            selected.extend(
                positions[(start + offset) % len(positions)]
                for offset in range(count)
            )
        index = torch.as_tensor(
            selected, dtype=torch.long, device=coords.device
        )
        return coords[index]

    @staticmethod
    def _invert_affine(theta):
        theta = theta.reshape(-1, 2, 3)
        bottom = theta.new_tensor([0.0, 0.0, 1.0]).view(
            1, 1, 3
        ).repeat(theta.shape[0], 1, 1)
        return torch.linalg.inv(torch.cat([theta, bottom], dim=1))[
            :, :2, :
        ]

    @classmethod
    def _warp_original_sar(cls, sar_u8, gt_theta, full_size):
        if sar_u8.shape[:2] != (full_size, full_size):
            sar_u8 = cv2.resize(
                sar_u8,
                (full_size, full_size),
                interpolation=cv2.INTER_LINEAR,
            )
        sar = torch.from_numpy(
            np.ascontiguousarray(sar_u8)
        ).float().div(255.0)[None, None]
        warp_theta = cls._invert_affine(gt_theta.detach().float().cpu())
        grid = F.affine_grid(warp_theta, sar.size(), align_corners=True)
        warped = F.grid_sample(
            sar,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return np.clip(
            warped[0, 0].cpu().numpy() * 255.0, 0.0, 255.0
        ).round().astype(np.uint8)

    @staticmethod
    def _draw_correspondence_lines(
        optical,
        sar_warp,
        coords,
        gt_sampling_map,
        endpoint_radius,
    ):
        height, width = optical.shape[:2]
        sar_bgr = cv2.cvtColor(sar_warp, cv2.COLOR_GRAY2BGR)
        canvas = np.concatenate([optical.copy(), sar_bgr], axis=1)
        map_height, map_width = gt_sampling_map.shape[:2]
        scale_x = float(width - 1) / max(float(map_width - 1), 1.0)
        scale_y = float(height - 1) / max(float(map_height - 1), 1.0)
        green = (0, 220, 0)
        for y, x in coords.detach().cpu().tolist():
            start_x = int(round(float(x) * scale_x))
            start_y = int(round(float(y) * scale_y))
            target_x_normalized = float(gt_sampling_map[y, x, 0])
            target_y_normalized = float(gt_sampling_map[y, x, 1])
            target_x = int(
                round((target_x_normalized + 1.0) * 0.5 * (width - 1))
            )
            target_y = int(
                round((target_y_normalized + 1.0) * 0.5 * (height - 1))
            )
            if not (0 <= target_x < width and 0 <= target_y < height):
                continue
            start = (start_x, start_y)
            end = (target_x + width, target_y)
            cv2.line(canvas, start, end, green, 1, cv2.LINE_AA)
            if endpoint_radius > 0:
                cv2.circle(
                    canvas,
                    start,
                    endpoint_radius,
                    green,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    canvas,
                    end,
                    endpoint_radius,
                    green,
                    -1,
                    cv2.LINE_AA,
                )
        return canvas

    def _write_line_visualizations(self, ep, idx, model, diagnostics):
        if (
            not self.line_visualization
            or idx >= len(self._line_pairs)
            or "line_error_px512" not in diagnostics
        ):
            return
        optical_path, sar_path = self._line_pairs[idx]
        optical = _quiet_cv2_imread(optical_path, cv2.IMREAD_COLOR)
        sar = _quiet_cv2_imread(sar_path, cv2.IMREAD_GRAYSCALE)
        if optical is None or sar is None:
            return
        if optical.shape[:2] != (self.full_size, self.full_size):
            optical = cv2.resize(
                optical,
                (self.full_size, self.full_size),
                interpolation=cv2.INTER_AREA,
            )
        sar_warp = self._warp_original_sar(
            sar, model.gt_tp[0:1], self.full_size
        )
        error = diagnostics["line_error_px512"][0, 0].detach().cpu()
        valid = diagnostics["line_valid_mask"][0, 0].detach().cpu() > 0.5
        gt_sampling_map = diagnostics["line_gt_sampling_map"][0].detach().cpu()

        output_dir = os.path.join(
            self.line_output_root,
            "idx%03d_sparse_cell%d_max%d"
            % (idx, self.line_cell_size, self.line_max_per_cell),
        )
        os.makedirs(output_dir, exist_ok=True)
        for threshold in self.line_thresholds:
            coords = ((error <= float(threshold)) & valid).nonzero(
                as_tuple=False
            )
            coords = self._thin_by_cell(
                coords,
                cell_size=self.line_cell_size,
                max_per_cell=self.line_max_per_cell,
            )
            canvas = self._draw_correspondence_lines(
                optical,
                sar_warp,
                coords,
                gt_sampling_map,
                self.line_endpoint_radius,
            )
            filename = (
                "val_ep%05d_idx%03d_%s_cmr512_le_%spx_lines_"
                "sparse_cell%d_max%d.png"
                % (
                    ep,
                    idx,
                    self.variant_label,
                    self._format_threshold(threshold),
                    self.line_cell_size,
                    self.line_max_per_cell,
                )
            )
            cv2.imwrite(os.path.join(output_dir, filename), canvas)

    @staticmethod
    def _rank01(values):
        order = np.argsort(np.argsort(values, kind="mergesort"), kind="mergesort")
        return order.astype(np.float64) / max(values.size - 1, 1)

    @classmethod
    def _select_query_indices(cls, diagnostics):
        ambiguity = diagnostics["spatial_ambiguity_map"][0, 0].detach().cpu().numpy()
        cycle = diagnostics["soft_cycle_risk_map"][0, 0].detach().cpu().numpy()
        error = diagnostics["coarse_match_error_map"][0, 0].detach().cpu().numpy()
        valid = diagnostics["coarse_match_valid_map"][0, 0].detach().cpu().numpy() > 0.5
        flat_valid = np.flatnonzero(valid.reshape(-1))
        if flat_valid.size < 2:
            return None
        a = ambiguity.reshape(-1)[flat_valid]
        c = cycle.reshape(-1)[flat_valid]
        e = error.reshape(-1)[flat_valid]
        a_rank = cls._rank01(a)
        c_rank = cls._rank01(c)
        e_rank = cls._rank01(e)
        stable_score = a_rank + c_rank + e_rank
        difficult_score = 2.0 * a_rank + e_rank + 0.25 * c_rank
        stable = int(flat_valid[int(np.argmin(stable_score))])
        difficult_order = np.argsort(difficult_score)[::-1]
        difficult = next(
            (
                int(flat_valid[position])
                for position in difficult_order
                if int(flat_valid[position]) != stable
            ),
            None,
        )
        if difficult is None:
            return None
        return stable, difficult

    @staticmethod
    def _tensor_gray_bgr(value, size=512):
        array = torch.nan_to_num(value.detach().float()).squeeze().cpu().numpy()
        array = np.clip(array, 0.0, 1.0)
        array = cv2.resize(array, (size, size), interpolation=cv2.INTER_AREA)
        gray = np.round(array * 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _mass_threshold(probability, mass):
        ordered = np.sort(probability.reshape(-1))[::-1]
        cumulative = np.cumsum(ordered)
        position = int(np.searchsorted(cumulative, mass, side="left"))
        return float(ordered[min(position, ordered.size - 1)])

    @classmethod
    def _probability_heat(cls, probability, background=None, size=512):
        log_probability = np.log10(np.clip(probability, 1e-6, 1.0))
        normalized = np.clip((log_probability + 6.0) / 6.0, 0.0, 1.0)
        normalized = cv2.resize(
            normalized.astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_LINEAR,
        )
        heat = cv2.applyColorMap(
            np.round(normalized * 255.0).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )
        if background is not None:
            heat = cv2.addWeighted(background, 0.42, heat, 0.58, 0.0)
        contour_colors = ((255, 255, 255), (0, 255, 255), (255, 255, 0))
        for mass, color in zip((0.50, 0.80, 0.95), contour_colors):
            threshold = cls._mass_threshold(probability, mass)
            mask = (probability >= threshold).astype(np.uint8)
            mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(heat, contours, -1, color, 1, cv2.LINE_AA)
        return heat

    @staticmethod
    def _panel_label(image, title, subtitle=""):
        canvas = image.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 54), (0, 0, 0), -1)
        cv2.putText(
            canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.52, (255, 255, 255), 1, cv2.LINE_AA,
        )
        if subtitle:
            cv2.putText(
                canvas, subtitle, (10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.39, (220, 220, 220), 1, cv2.LINE_AA,
            )
        return canvas

    def _write_query_visualization(self, ep, idx, model, diagnostics):
        if not self.query_visualization:
            return
        selected = self._select_query_indices(diagnostics)
        if selected is None:
            return
        query_indices = torch.tensor(
            [selected], device=model.image_sar_warp.device, dtype=torch.long
        )
        distribution = model.net.coarse.query_probability_rows(
            model.image_sar_warp, model.image_rgb, query_indices
        )
        probabilities = distribution["probability_so_rows"][0].detach().cpu().numpy()
        height = int(distribution["height"])
        width = int(distribution["width"])
        ambiguity = diagnostics["spatial_ambiguity_map"][0, 0].detach().cpu().numpy()
        cycle = diagnostics["soft_cycle_risk_map"][0, 0].detach().cpu().numpy()
        risk = diagnostics["coarse_risk_map"][0, 0].detach().cpu().numpy()
        error = diagnostics["coarse_match_error_map"][0, 0].detach().cpu().numpy()

        source = self._tensor_gray_bgr(model.image_sar_warp[0], size=512)
        target = self._tensor_gray_bgr(model.image_rgb[0], size=512)
        if idx < len(self._line_pairs):
            optical_path, _ = self._line_pairs[idx]
            optical = _quiet_cv2_imread(optical_path, cv2.IMREAD_COLOR)
            if optical is not None:
                target = cv2.resize(optical, (512, 512), interpolation=cv2.INTER_AREA)

        rows = []
        metadata = []
        for name, query_index, probability in zip(
            ("Stable query", "Difficult query"), selected, probabilities
        ):
            query_y, query_x = divmod(int(query_index), width)
            source_panel = source.copy()
            marker = (
                int(round(query_x * 511.0 / max(width - 1, 1))),
                int(round(query_y * 511.0 / max(height - 1, 1))),
            )
            cv2.circle(source_panel, marker, 8, (0, 255, 0), 2, cv2.LINE_AA)
            probability = probability.reshape(height, width)
            entropy = -float(
                np.sum(probability * np.log(np.clip(probability, 1e-12, 1.0)))
            ) / max(float(np.log(probability.size)), 1e-12)
            subtitle = (
                "maxP=%.3g H=%.3f A=%.3g C=%.3g R=%.3g E=%.1fpx"
                % (
                    float(probability.max()), entropy,
                    float(ambiguity[query_y, query_x]),
                    float(cycle[query_y, query_x]),
                    float(risk[query_y, query_x]),
                    float(error[query_y, query_x]),
                )
            )
            source_panel = self._panel_label(
                source_panel, name + " on warped SAR", subtitle
            )
            overlay = self._panel_label(
                self._probability_heat(probability, target),
                "P_so on optical target",
                "shared log10 scale; contours=50/80/95% mass",
            )
            heat = self._panel_label(
                self._probability_heat(probability),
                "P_so distribution",
                "fixed log10 range [-6,0]",
            )
            rows.append(np.concatenate([source_panel, overlay, heat], axis=1))
            metadata.append(
                [
                    query_index, query_x, query_y, probability.max(), entropy,
                    ambiguity[query_y, query_x], cycle[query_y, query_x],
                    risk[query_y, query_x], error[query_y, query_x],
                ]
            )
        output_dir = self._val_series_dir(idx, "query_probability")
        stem = "val_ep%05d_idx%03d_query_probability" % (ep, idx)
        cv2.imwrite(
            os.path.join(output_dir, stem + ".png"),
            np.concatenate(rows, axis=0),
            [cv2.IMWRITE_PNG_COMPRESSION, 9],
        )
        np.savez_compressed(
            os.path.join(output_dir, stem + ".npz"),
            probability_so=probabilities.astype(np.float16),
            metadata=np.asarray(metadata, dtype=np.float32),
            columns=np.asarray(
                [
                    "query_index", "query_x", "query_y", "max_probability",
                    "normalized_entropy", "spatial_ambiguity", "cycle_risk",
                    "coarse_risk", "match_error_px512",
                ]
            ),
        )

    @staticmethod
    def _mask(mask: torch.Tensor, size: int) -> np.ndarray:
        array = (mask.detach().squeeze().cpu().numpy() > 0.5).astype(
            np.uint8
        )
        return cv2.resize(
            array, (size, size), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    @classmethod
    def _heatmap(
        cls,
        value: torch.Tensor,
        maximum: float,
        *,
        size: int = 512,
        valid: torch.Tensor | None = None,
    ) -> np.ndarray:
        value = torch.nan_to_num(
            value.detach(), nan=0.0, posinf=maximum, neginf=0.0
        ).clamp(0.0, maximum)
        array = (
            value.squeeze().cpu().numpy() / max(float(maximum), 1e-8)
            * 255.0
        ).round().astype(np.uint8)
        array = cv2.resize(
            array, (size, size), interpolation=cv2.INTER_NEAREST
        )
        color = cv2.applyColorMap(array, cv2.COLORMAP_TURBO)
        if valid is not None:
            color[~cls._mask(valid, size)] = 0
        return color

    @staticmethod
    def _label(image: np.ndarray, text: str) -> np.ndarray:
        image = image.copy()
        cv2.rectangle(image, (0, 0), (image.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(
            image,
            text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return image

    @staticmethod
    def _magnitude(vector: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(vector, dim=1, keepdim=True)

    @staticmethod
    def _robust_maximum(values, floor=1e-6):
        merged = torch.cat(
            [
                torch.nan_to_num(value.detach().float()).abs().reshape(-1)
                for value in values
            ]
        )
        return max(float(torch.quantile(merged, 0.995).cpu()), floor)

    @torch.inference_mode()
    def write_val_img(self, ep, idx, model):
        # Preserve the legacy validation image exactly, then add a new series.
        super().write_val_img(ep, idx, model)
        diagnostics = getattr(model, "interpretability_diagnostics", None)
        if not diagnostics:
            return

        output_dir = self._val_series_dir(
            idx, "correspondence_risk_ms_nig"
        )
        support = diagnostics["affine_support"][0]
        coarse_support = F.interpolate(
            diagnostics["affine_support"][0:1],
            size=diagnostics["coarse_risk_map"].shape[-2:],
            mode="nearest",
        )[0]
        uncertainty_max = self._robust_maximum(
            [diagnostics["full_uncertainty_map"]], floor=1e-3
        )
        displacement_max = self._robust_maximum(
            [
                self._magnitude(diagnostics["D_main"]),
                self._magnitude(diagnostics["D_aux"]),
                self._magnitude(diagnostics["D_final"]),
            ],
            floor=1e-4,
        )
        epe_max = self._robust_maximum(
            [
                diagnostics["epe_before_map"],
                diagnostics["epe_after_map"],
            ],
            floor=0.5,
        )

        panels = [
            self._label(
                self._heatmap(
                    diagnostics["coarse_risk_map"][0],
                    1.0,
                    valid=coarse_support,
                ),
                "Coarse correspondence risk",
            ),
            self._label(
                self._heatmap(
                    diagnostics["coarse_risk_aligned"][0],
                    1.0,
                    valid=support,
                ),
                "Affine-aligned coarse risk",
            ),
            self._label(
                self._heatmap(
                    diagnostics["full_uncertainty_map"][0],
                    uncertainty_max,
                    valid=support,
                ),
                "Full NIG uncertainty",
            ),
            self._label(
                self._heatmap(
                    diagnostics["full_reliability_map"][0],
                    1.0,
                    valid=support,
                ),
                "Full NIG reliability",
            ),
            self._label(
                self._heatmap(
                    diagnostics["fusion_gate"][0].mean(0, keepdim=True),
                    1.0,
                    valid=support,
                ),
                "Reliability fusion gate G",
            ),
            self._label(
                self._heatmap(
                    diagnostics["epe_after_map"][0],
                    epe_max,
                    valid=support,
                ),
                "Final residual EPE [px]",
            ),
        ]
        canvas = np.concatenate(
            [np.concatenate(panels[:3], axis=1), np.concatenate(panels[3:], axis=1)],
            axis=0,
        )
        summary = "EPE main=%.3f px final=%.3f px | Spearman=%.3f" % (
            float(diagnostics["epe_before_px"].cpu()),
            float(diagnostics["epe_after_px"].cpu()),
            float(diagnostics["uncertainty_error_spearman"].cpu()),
        )
        cv2.putText(
            canvas,
            summary,
            (12, canvas.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(
            os.path.join(
                output_dir,
                "val_ep%05d_idx%03d_risk_ms_nig.png" % (ep, idx),
            ),
            canvas,
        )

        scalar_maps = {
            "coarse_risk": (
                diagnostics["coarse_risk_map"][0],
                1.0,
                coarse_support,
            ),
            "spatial_ambiguity": (
                diagnostics["spatial_ambiguity_map"][0],
                1.0,
                coarse_support,
            ),
            "soft_cycle_risk": (
                diagnostics["soft_cycle_risk_map"][0],
                1.0,
                coarse_support,
            ),
            "full_uncertainty": (
                diagnostics["full_uncertainty_map"][0],
                uncertainty_max,
                support,
            ),
            "full_reliability": (
                diagnostics["full_reliability_map"][0],
                1.0,
                support,
            ),
            "fusion_gate": (
                diagnostics["fusion_gate"][0].mean(0, keepdim=True),
                1.0,
                support,
            ),
            "D_main_magnitude": (
                self._magnitude(diagnostics["D_main"])[0],
                displacement_max,
                support,
            ),
            "D_aux_magnitude": (
                self._magnitude(diagnostics["D_aux"])[0],
                displacement_max,
                support,
            ),
            "D_final_magnitude": (
                self._magnitude(diagnostics["D_final"])[0],
                displacement_max,
                support,
            ),
        }
        if self.precision_visualization:
            scalar_maps.update(
                {
                    "precision_weight_full": (
                        diagnostics["precision_weight_full"][0].mean(
                            0, keepdim=True
                        ),
                        1.0,
                        support,
                    ),
                    "precision_weight_half": (
                        diagnostics["precision_weight_half"][0].mean(
                            0, keepdim=True
                        ),
                        1.0,
                        support,
                    ),
                    "precision_weight_quarter": (
                        diagnostics["precision_weight_quarter"][0].mean(
                            0, keepdim=True
                        ),
                        1.0,
                        support,
                    ),
                }
            )
        for name, (value, maximum, valid) in scalar_maps.items():
            cv2.imwrite(
                os.path.join(
                    output_dir,
                    "val_ep%05d_idx%03d_%s_1024.png" % (ep, idx, name),
                ),
                self._label(
                    self._heatmap(
                        value, maximum, size=1024, valid=valid
                    ),
                    name.replace("_", " "),
                ),
            )
        self._write_line_visualizations(ep, idx, model, diagnostics)
        self._write_query_visualization(ep, idx, model, diagnostics)
