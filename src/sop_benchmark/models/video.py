from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelOutput:
    action_logits: Any
    error_logits: Any


class TinyVideoBackbone:
    """Import-light factory wrapper; the actual module is created lazily."""

    def __new__(cls, in_channels: int = 3, feature_dim: int = 64):
        import torch.nn as nn

        class _Tiny(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
                    nn.BatchNorm3d(16),
                    nn.ReLU(inplace=True),
                    nn.MaxPool3d((1, 2, 2)),
                    nn.Conv3d(16, 32, kernel_size=3, padding=1),
                    nn.BatchNorm3d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool3d((2, 2, 2)),
                    nn.Conv3d(32, feature_dim, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool3d(1),
                )
                self.output_dim = feature_dim

            def forward(self, x):
                return self.features(x).flatten(1)

        return _Tiny()


class MultiTaskVideoModel:
    """Factory wrapper around a torch module with action and error heads."""

    def __new__(
        cls,
        *,
        backbone: str = "tiny",
        action_classes: int = 14,
        error_classes: int = 8,
        pretrained: bool = False,
    ):
        import torch.nn as nn

        if backbone == "tiny":
            visual = TinyVideoBackbone()
        elif backbone == "r3d_18":
            try:
                from torchvision.models.video import R3D_18_Weights, r3d_18
            except Exception as exc:
                raise RuntimeError("torchvision video models are unavailable") from exc
            weights = R3D_18_Weights.DEFAULT if pretrained else None
            visual = r3d_18(weights=weights)
            feature_dim = visual.fc.in_features
            visual.fc = nn.Identity()
            visual.output_dim = feature_dim
        else:
            raise ValueError(f"unknown video backbone {backbone!r}")

        class _MultiTask(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = visual
                self.action_head = nn.Linear(visual.output_dim, action_classes)
                self.error_head = nn.Linear(visual.output_dim, error_classes)

            def forward(self, x):
                features = self.backbone(x)
                return ModelOutput(self.action_head(features), self.error_head(features))

        return _MultiTask()


def build_video_model(config: dict[str, Any]):
    return MultiTaskVideoModel(
        backbone=str(config.get("backbone", "tiny")),
        action_classes=int(config.get("action_classes", 14)),
        error_classes=int(config.get("error_classes", 8)),
        pretrained=bool(config.get("pretrained", False)),
    )


def masked_multitask_loss(output, action_target, error_target, error_mask):
    import torch
    import torch.nn.functional as F

    action_loss = F.cross_entropy(output.action_logits, action_target)
    per_error = F.cross_entropy(output.error_logits, error_target, reduction="none")
    mask = error_mask.to(dtype=per_error.dtype)
    error_loss = (per_error * mask).sum() / mask.sum().clamp_min(1.0)
    return action_loss + error_loss, {"action_loss": action_loss.detach(), "error_loss": error_loss.detach()}

