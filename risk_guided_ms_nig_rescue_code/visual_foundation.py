"""Optional DINOv3 feature backbone for ablation experiments."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


VENDOR_ROOT = Path(__file__).resolve().parent / "vendor" / "dinov3"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False,
        )
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False,
        )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


def _make_stage(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        _ResidualBlock(in_channels, out_channels, stride=stride),
        _ResidualBlock(out_channels, out_channels, stride=1),
    )


class VisualFoundationBackbone(nn.Module):
    """ResNet-local plus DINOv3-semantic feature pyramid.

    The module accepts one-channel optical/SAR tensors in [0, 1].  The same
    weights are applied to both modalities, which keeps the coarse matching
    contract unchanged while making the representation modality-independent.
    ``last_pyramid`` is intentionally a transient cache used by the parent
    coarse-to-fine model to reuse features without a second backbone pass.
    """

    def __init__(
        self,
        feat_dim: int = 128,
        dino_checkpoint: Optional[str] = None,
        dino_trainable: bool = False,
        dino_layers: Sequence[int] = (3, 5, 7, 11),
    ):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.visual_dims = {
            "half": max(self.feat_dim // 2, 32),
            "quarter": self.feat_dim,
            "eighth": self.feat_dim,
        }
        local_half = self.visual_dims["half"]
        local_quarter = self.visual_dims["quarter"]
        local_eighth = self.visual_dims["eighth"]

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.local_half = _make_stage(32, local_half, stride=1)
        self.local_quarter = _make_stage(local_half, local_quarter, stride=2)
        self.local_eighth = _make_stage(local_quarter, local_eighth, stride=2)

        try:
            from dinov3.hub.backbones import dinov3_vitb16
        except Exception as exc:  # pragma: no cover - environment-specific
            raise ImportError(
                "The local DINOv3 implementation could not be imported. "
                "Check risk_guided_ms_nig_rescue_code/vendor/dinov3."
            ) from exc

        self.dino = dinov3_vitb16(pretrained=False)
        self._repair_scratch_masks()
        self.dino_layers = tuple(int(item) for item in dino_layers)
        self._load_checkpoint(dino_checkpoint)
        self.dino_trainable = bool(dino_trainable)
        for parameter in self.dino.parameters():
            parameter.requires_grad = self.dino_trainable
        self.dino_embed_dim = int(self.dino.embed_dim)
        self.semantic_projection = nn.Conv2d(
            self.dino_embed_dim, self.feat_dim, kernel_size=1, bias=False
        )
        self.fuse_half = nn.Sequential(
            nn.Conv2d(self.visual_dims["half"] + self.feat_dim,
                      self.visual_dims["half"], kernel_size=1, bias=False),
            nn.BatchNorm2d(self.visual_dims["half"]),
            nn.ReLU(inplace=True),
        )
        self.fuse_quarter = nn.Sequential(
            nn.Conv2d(self.visual_dims["quarter"] + self.feat_dim,
                      self.visual_dims["quarter"], kernel_size=1, bias=False),
            nn.BatchNorm2d(self.visual_dims["quarter"]),
            nn.ReLU(inplace=True),
        )
        self.fuse_eighth = nn.Sequential(
            nn.Conv2d(self.visual_dims["eighth"] + self.feat_dim,
                      self.visual_dims["eighth"], kernel_size=1, bias=False),
            nn.BatchNorm2d(self.visual_dims["eighth"]),
            nn.ReLU(inplace=True),
        )
        self.last_pyramid: Optional[Dict[str, torch.Tensor]] = None

    def _repair_scratch_masks(self) -> None:
        # The official checkpoint contains finite bias masks.  When the model
        # is constructed without a checkpoint the vendor code leaves these
        # masks undefined; ones are the neutral scratch initialization.
        for module in self.dino.modules():
            bias_mask = getattr(module, "bias_mask", None)
            if bias_mask is not None and not torch.isfinite(bias_mask).all():
                bias_mask.fill_(1.0)

    def _load_checkpoint(self, checkpoint: Optional[str]) -> None:
        if not checkpoint:
            print(
                "[VisualFoundation] no DINOv3 checkpoint supplied; using "
                "scratch DINOv3 for smoke tests only",
                flush=True,
            )
            return
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DINOv3 checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu")
        state = payload
        if isinstance(payload, dict):
            for key in ("state_dict", "model", "teacher", "student"):
                candidate = payload.get(key)
                if isinstance(candidate, dict):
                    state = candidate
                    break
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported DINOv3 checkpoint format: {path}")
        cleaned = {}
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            new_key = str(key)
            for prefix in ("module.", "backbone.", "teacher.", "student."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
            cleaned[new_key] = value
        missing, unexpected = self.dino.load_state_dict(cleaned, strict=False)
        if missing:
            print(
                f"[VisualFoundation] DINOv3 missing keys: {len(missing)}",
                flush=True,
            )
        if unexpected:
            print(
                f"[VisualFoundation] DINOv3 unexpected keys: {len(unexpected)}",
                flush=True,
            )
        print(f"[VisualFoundation] loaded DINOv3 checkpoint: {path}", flush=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.dino_trainable:
            self.dino.eval()
        return self

    def _dino_features(self, x: torch.Tensor) -> torch.Tensor:
        # DINOv3 is an RGB foundation model. Repeating the calibrated SAR or
        # optical grayscale channel preserves the modality input contract.
        rgb = x.repeat(1, 3, 1, 1)
        mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        rgb = (rgb - mean) / std
        if self.dino_trainable:
            outputs = self.dino.get_intermediate_layers(
                rgb, n=self.dino_layers, reshape=True, norm=True
            )
        else:
            with torch.no_grad():
                outputs = self.dino.get_intermediate_layers(
                    rgb, n=self.dino_layers, reshape=True, norm=True
                )
        if not outputs:
            raise RuntimeError("DINOv3 returned no intermediate feature maps")
        # Normalize each block before averaging so the semantic prior is not
        # dominated by one layer's scale.
        normalized = [F.normalize(feature, dim=1) for feature in outputs]
        return torch.stack(normalized, dim=0).mean(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_half = self.local_half(self.stem(x))
        local_quarter = self.local_quarter(local_half)
        local_eighth = self.local_eighth(local_quarter)

        semantic = self.semantic_projection(self._dino_features(x))
        semantic_half = F.interpolate(
            semantic, size=local_half.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        semantic_quarter = F.interpolate(
            semantic, size=local_quarter.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        semantic_eighth = F.interpolate(
            semantic, size=local_eighth.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        pyramid = {
            "half": self.fuse_half(torch.cat([local_half, semantic_half], dim=1)),
            "quarter": self.fuse_quarter(
                torch.cat([local_quarter, semantic_quarter], dim=1)
            ),
            "eighth": self.fuse_eighth(
                torch.cat([local_eighth, semantic_eighth], dim=1)
            ),
        }
        self.last_pyramid = pyramid
        return pyramid["eighth"]


def parse_dino_layers(value: str | Iterable[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        layers = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    else:
        layers = tuple(int(item) for item in value)
    if not layers:
        raise ValueError("DINOv3 layer list cannot be empty")
    return layers
