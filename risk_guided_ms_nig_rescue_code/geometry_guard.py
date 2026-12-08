"""Optional local-area regularization for normalized fine displacement fields."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def area_guard(dvf: torch.Tensor, valid_support: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Penalize residual cells whose area changes by more than a factor of two.

    The determinant is relative to the affine map. It equals one for a zero
    residual and has the same sign as the composed map when the affine map is
    orientation preserving. The caller supplies a geometric validity mask;
    image intensity is never inspected here.
    """
    if dvf.ndim != 4 or dvf.shape[1] != 2:
        raise ValueError("dvf must have shape [B, 2, H, W]")
    if valid_support.shape != (dvf.shape[0], 1, *dvf.shape[-2:]):
        raise ValueError("valid_support must have shape [B, 1, H, W]")
    height, width = dvf.shape[-2:]
    if height < 2 or width < 2:
        raise ValueError("dvf must contain at least one spatial cell")

    u = dvf[:, 0]
    v = dvf[:, 1]
    sx = (width - 1) / 2
    sy = (height - 1) / 2
    du_dx_top = (u[:, :-1, 1:] - u[:, :-1, :-1]) * sx
    du_dx_bottom = (u[:, 1:, 1:] - u[:, 1:, :-1]) * sx
    du_dy_left = (u[:, 1:, :-1] - u[:, :-1, :-1]) * sx
    du_dy_right = (u[:, 1:, 1:] - u[:, :-1, 1:]) * sx
    dv_dx_top = (v[:, :-1, 1:] - v[:, :-1, :-1]) * sy
    dv_dx_bottom = (v[:, 1:, 1:] - v[:, 1:, :-1]) * sy
    dv_dy_left = (v[:, 1:, :-1] - v[:, :-1, :-1]) * sy
    dv_dy_right = (v[:, 1:, 1:] - v[:, :-1, 1:]) * sy

    def det(dx_u, dx_v, dy_u, dy_v):
        return (1 + dx_u) * (1 + dy_v) - dy_u * dx_v

    determinants = torch.stack((
        det(du_dx_top, dv_dx_top, du_dy_left, dv_dy_left),
        det(du_dx_top, dv_dx_top, du_dy_right, dv_dy_right),
        det(du_dx_bottom, dv_dx_bottom, du_dy_left, dv_dy_left),
        det(du_dx_bottom, dv_dx_bottom, du_dy_right, dv_dy_right),
    ))
    min_det = determinants.amin(dim=0)
    max_det = determinants.amax(dim=0)

    support = valid_support.detach()[:, 0] > 0.99
    valid = (
        support[:, :-1, :-1] & support[:, :-1, 1:]
        & support[:, 1:, :-1] & support[:, 1:, 1:]
    )
    valid_f = valid.to(dvf.dtype)
    count = valid_f.sum().clamp_min(1)
    # The interval [0.5, 2] protects local area while leaving moderate
    # deformations and all global affine scale to the registration objective.
    penalty = (
        F.relu(0.5 - min_det).square()
        + F.relu(max_det - 2).square()
    )
    loss = (penalty * valid_f).sum() / count
    stats = {
        "fold_percent": 100 * ((min_det <= 0).to(dvf.dtype) * valid_f).sum() / count,
        "compress_percent": 100 * ((min_det < 0.5).to(dvf.dtype) * valid_f).sum() / count,
        "expand_percent": 100 * ((max_det > 2).to(dvf.dtype) * valid_f).sum() / count,
    }
    return loss, stats
