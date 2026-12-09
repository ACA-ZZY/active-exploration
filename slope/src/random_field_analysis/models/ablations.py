"""Architecture module ablation variants (M0-M3) for the dual-branch three-dimensional convolutional slope surrogate."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .resunet import OHEM, ResUNet, SpatialAttention3D, SpatialAttentionPool3D

VARIANTS = ("M0", "M1", "M2", "M3")


@dataclass(frozen=True)
class VariantConfig:
    variant: str
    description: str
    dis_topk: float = 0.5


VARIANT_CONFIGS: dict[str, VariantConfig] = {
    "M0": VariantConfig(
        variant="M0",
        description="Complete dual-branch three-dimensional convolutional surrogate with decoder spatial attention, FS attention pooling, and OHEM (topk=0.5).",
        dis_topk=0.5,
    ),
    "M1": VariantConfig(
        variant="M1",
        description="Remove displacement-branch SpatialAttention3D modules (replaced with Identity).",
        dis_topk=0.5,
    ),
    "M2": VariantConfig(
        variant="M2",
        description="Replace post-fusion FS SpatialAttentionPool3D with GlobalAveragePool3D.",
        dis_topk=0.5,
    ),
    "M3": VariantConfig(
        variant="M3",
        description="Remove OHEM hard mining by averaging smoothed absolute displacement error over all valid voxel components (topk=1.0).",
        dis_topk=1.0,
    ),
}


class GlobalAveragePool3D(nn.Module):
    """Global average pooling across spatial dimensions (D, H, W) used by ablation variant M2."""

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, None]:
        return features.mean(dim=(2, 3, 4)), None


class AllValidDisplacementLoss(nn.Module):
    """Mean smoothed displacement error over all valid (non-masked) voxel components (variant M3)."""

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        topk: float = 1.0,
    ) -> torch.Tensor:
        if float(topk) != 1.0:
            raise ValueError("AllValidDisplacementLoss requires topk=1.0.")
        diff = pred - target
        sq_err = diff * diff + 1e-8
        losses: list[torch.Tensor] = []
        for item_sq, item_mask in zip(sq_err, mask):
            valid = item_sq[~item_mask.bool()]
            if valid.numel() == 0:
                losses.append(torch.zeros((), device=pred.device, dtype=pred.dtype))
            else:
                losses.append(valid.sqrt().mean())
        return torch.stack(losses).mean()


def get_variant_config(variant: str) -> VariantConfig:
    key = str(variant).strip().upper()
    if key not in VARIANT_CONFIGS:
        raise ValueError(f"Unknown ablation variant {variant!r}; expected one of {', '.join(VARIANTS)}")
    return VARIANT_CONFIGS[key]


def apply_ablation(model: nn.Module, variant: str) -> nn.Module:
    """Apply the architectural module switch for ``variant`` to a canonical dual-branch slope surrogate."""
    cfg = get_variant_config(variant)
    if cfg.variant == "M1":
        for stage in (model.dis_stage1, model.dis_stage2, model.dis_stage3, model.dis_stage4):
            found = [
                (path, mod)
                for path, mod in stage.named_modules()
                if isinstance(mod, SpatialAttention3D)
            ]
            if len(found) != 1 or not found[0][0]:
                raise ValueError("Each decoder stage must contain exactly one SpatialAttention3D module.")
            stage.set_submodule(found[0][0], nn.Identity())
    elif cfg.variant == "M2":
        if not isinstance(model.fs_pool, SpatialAttentionPool3D):
            raise TypeError("Expected SpatialAttentionPool3D on model.fs_pool before applying M2.")
        model.fs_pool = GlobalAveragePool3D()
    model._ablation_variant = cfg.variant
    return model


def build_variant_model(
    variant: str = "M0",
    *,
    in_channels: int = 2,
    out_channels: int = 3,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Construct a dual-branch three-dimensional convolutional surrogate with the requested ablation variant (M0-M3) applied."""
    model = ResUNet(in_channels=in_channels, out_channels=out_channels)
    model = apply_ablation(model, variant)
    return model.to(device)


def build_displacement_loss(variant: str = "M0") -> nn.Module:
    """Return AllValidDisplacementLoss for M3 and OHEM for M0-M2."""
    cfg = get_variant_config(variant)
    return AllValidDisplacementLoss() if cfg.variant == "M3" else OHEM()
