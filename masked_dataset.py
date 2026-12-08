"""Bright datasets that preserve SAR NoData and synthetic-warp validity.

The legacy trainer expects six tensors and reserves validation items 6/7 for
visualization. To keep that contract unchanged, SAR intensity and validity are
packed as two channels. The geometric-confidence wrapper splits them before
calling the registration model.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from kornia.image import image_to_tensor

from dataset import (
    TestData,
    TrainData,
    _affine_warp,
    _build_val_random_numbers,
    _quiet_cv2_imread,
    _resize_tensor,
    imread_gray,
)


def _read_sar_with_validity(path: str):
    image = _quiet_cv2_imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        from PIL import Image

        image = np.array(Image.open(path).convert("L"))
    intensity = (image_to_tensor(image) / 255.0).float().unsqueeze(0)
    # Bright declares zero as NoData, but valid SAR speckle also contains many
    # isolated zero-valued pixels. Only boundary-connected or spatially large
    # zero components represent missing spatial support.
    zero = (image == 0).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        zero, connectivity=8
    )
    border_labels = np.unique(
        np.concatenate(
            [labels[0], labels[-1], labels[:, 0], labels[:, -1]]
        )
    )
    is_nodata_component = np.zeros(component_count, dtype=bool)
    is_nodata_component[border_labels[border_labels > 0]] = True
    minimum_large_area = max(int(round(image.size * 0.001)), 64)
    is_nodata_component |= (
        stats[:, cv2.CC_STAT_AREA] >= minimum_large_area
    )
    is_nodata_component[0] = False
    nodata = is_nodata_component[labels].astype(np.uint8)
    validity = image_to_tensor(1 - nodata).float().unsqueeze(0)
    return intensity, validity


def _resize_validity(mask: torch.Tensor, target_size: int) -> torch.Tensor:
    if mask.shape[-2:] == (target_size, target_size):
        return mask
    return torch.nn.functional.interpolate(
        mask, size=(target_size, target_size), mode="nearest"
    )


def _warp_sar_and_validity(random_numbers, image, validity, opt, affine_fn):
    # Warp the intensity and validity mask with the same transformation.
    warped, gt_tp, flow = _affine_warp(
        random_numbers,
        image,
        getattr(opt, "affine_padding_mode", "sample"),
        opt,
        affine_fn,
    )
    warped_validity, _, _ = affine_fn(
        random_numbers=random_numbers,
        imgs=[validity],
        padding_modes=["zeros"],
        opt=opt,
    )
    synthetic_support, _, _ = affine_fn(
        random_numbers=random_numbers,
        imgs=[torch.ones_like(validity)],
        padding_modes=["zeros"],
        opt=opt,
    )
    combined_validity = (
        (warped_validity > 0.999) & (synthetic_support > 0.999)
    ).to(dtype=warped.dtype)
    return warped, combined_validity, gt_tp, flow


def _pack_sar(intensity: torch.Tensor, validity: torch.Tensor) -> torch.Tensor:
    if intensity.dim() == 4:
        intensity = intensity.squeeze(0)
    if validity.dim() == 4:
        validity = validity.squeeze(0)
    return torch.cat([intensity, validity], dim=0)


class MaskedTrainData(TrainData):
    def __getitem__(self, index):
        wrapped_idx = index % len(self.ids)
        item_rgb = imread_gray(self.files_rgb[wrapped_idx])
        item_sar, sar_valid = _read_sar_with_validity(
            self.files_sar[wrapped_idx]
        )

        item_rgb = _resize_tensor(item_rgb, self.train_size)
        item_sar = _resize_tensor(item_sar, self.train_size)
        sar_valid = _resize_validity(sar_valid, self.train_size)

        random_numbers = torch.rand(8).numpy() * 2.0 - 1.0
        item_rgb_warp, _, _ = _affine_warp(
            random_numbers,
            item_rgb,
            self.input_padding_mode,
            self.opt,
            self.affine,
        )
        item_sar_warp, source_valid, gt_tp, flow = _warp_sar_and_validity(
            random_numbers,
            item_sar,
            sar_valid,
            self.opt,
            self.affine,
        )
        return (
            item_rgb.squeeze(0),
            _pack_sar(item_sar, sar_valid),
            item_rgb_warp,
            _pack_sar(item_sar_warp, source_valid),
            gt_tp,
            flow,
        )


class MaskedTestData(TestData):
    def __getitem__(self, index):
        wrapped_idx = index % len(self.ids)
        item_rgb = imread_gray(self.files_rgb[wrapped_idx])
        item_sar, sar_valid = _read_sar_with_validity(
            self.files_sar[wrapped_idx]
        )

        item_rgb = _resize_tensor(item_rgb, self.train_size)
        item_sar = _resize_tensor(item_sar, self.train_size)
        sar_valid = _resize_validity(sar_valid, self.train_size)

        if self.is_validation:
            if wrapped_idx in self.fixed_vis_index_set:
                random_numbers = self.fixed_vis_random_numbers[wrapped_idx]
            else:
                random_numbers = torch.rand(8).numpy() * 2.0 - 1.0
            item_rgb_warp, _, _ = _affine_warp(
                random_numbers,
                item_rgb,
                self.input_padding_mode,
                self.opt,
                self.affine,
            )
            (
                item_sar_warp,
                source_valid,
                gt_tp,
                flow,
            ) = _warp_sar_and_validity(
                random_numbers,
                item_sar,
                sar_valid,
                self.opt,
                self.affine,
            )
            item_rgb_warp_vis, _, _ = _affine_warp(
                random_numbers,
                item_rgb,
                self.vis_padding_mode,
                self.opt,
                self.affine,
            )
            item_sar_warp_vis, _, _ = _affine_warp(
                random_numbers,
                item_sar,
                self.vis_padding_mode,
                self.opt,
                self.affine,
            )
            return (
                item_rgb.squeeze(0),
                _pack_sar(item_sar, sar_valid),
                item_rgb_warp,
                _pack_sar(item_sar_warp, source_valid),
                gt_tp,
                flow,
                item_rgb_warp_vis,
                item_sar_warp_vis,
            )

        item_rgb_warp = item_rgb.clone().squeeze(0)
        item_sar_warp = item_sar.clone()
        gt_tp = torch.zeros(2, 3)
        flow = torch.zeros(1, self.train_size, self.train_size, 2)
        return (
            item_rgb.squeeze(0),
            _pack_sar(item_sar, sar_valid),
            item_rgb_warp,
            _pack_sar(item_sar_warp, sar_valid),
            gt_tp,
            flow,
        )
