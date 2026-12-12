from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class IQEmbeddingNet(nn.Module):
    """Length-agnostic reference 1-D ResNet migrated from the frozen prior pipeline."""

    def __init__(self, embedding_dim: int = 512, base_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_dim, 7, padding=3, bias=False),
            nn.BatchNorm1d(base_dim),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResidualBlock1D(base_dim, base_dim, stride=2)
        self.res2 = ResidualBlock1D(base_dim, base_dim * 2, stride=2)
        self.res3 = ResidualBlock1D(base_dim * 2, base_dim * 4, stride=2)
        self.res4 = ResidualBlock1D(base_dim * 4, base_dim * 4, stride=2)
        self.projection = nn.Sequential(
            nn.Linear(base_dim * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = x.mean(dim=2)
        return self.projection(x)


class ClosedSetModel(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int, base_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = IQEmbeddingNet(embedding_dim=embedding_dim, base_dim=base_dim, dropout=dropout)
        self.head = nn.Linear(embedding_dim, num_classes)

    def encode(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.encoder(x)
        return F.normalize(z, dim=1) if normalize else z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.head(z)


class ARPLHead(nn.Module):
    """ARPL reciprocal-point head without the confusing-sample generator.

    The distance/logit and margin-ranking definitions follow the authors'
    public ARPLoss/Dist implementation (iCGY96/ARPL).
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        points_per_class: int = 1,
        temperature: float = 1.0,
        radius_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.points_per_class = int(points_per_class)
        self.temperature = float(temperature)
        self.embedding_dim = int(embedding_dim)
        self.points = nn.Parameter(0.1 * torch.randn(num_classes, points_per_class, embedding_dim))
        self.radius = nn.Parameter(torch.tensor(float(radius_init)))

    def l2_distance(self, z: torch.Tensor) -> torch.Tensor:
        delta = z[:, None, None, :] - self.points[None, :, :, :]
        return (delta.pow(2).sum(dim=3) / float(self.embedding_dim)).mean(dim=2)

    def dot_distance(self, z: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bd,cpd->bcp", z, self.points).mean(dim=2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.l2_distance(z) - self.dot_distance(z)

    def radius_loss(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        class_points = self.points.index_select(0, labels).mean(dim=1)
        known_distance = (z - class_points).pow(2).mean(dim=1)
        radius = self.radius.expand_as(known_distance)
        target = torch.ones_like(known_distance)
        return F.margin_ranking_loss(radius, known_distance, target, margin=1.0)


class ARPLModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        base_dim: int,
        dropout: float,
        points_per_class: int,
        temperature: float,
        radius_init: float,
    ) -> None:
        super().__init__()
        self.encoder = IQEmbeddingNet(embedding_dim=embedding_dim, base_dim=base_dim, dropout=dropout)
        self.head = ARPLHead(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            points_per_class=points_per_class,
            temperature=temperature,
            radius_init=radius_init,
        )

    def encode(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.encoder(x)
        return F.normalize(z, dim=1) if normalize else z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.head(z)


def build_model(method: str, num_classes: int, model_cfg: dict, method_cfg: dict) -> nn.Module:
    common = {
        "num_classes": int(num_classes),
        "embedding_dim": int(model_cfg.get("embedding_dim", 512)),
        "base_dim": int(model_cfg.get("base_dim", 64)),
        "dropout": float(model_cfg.get("dropout", 0.3)),
    }
    if method == "arpl":
        return ARPLModel(
            **common,
            points_per_class=int(method_cfg.get("reciprocal_points_per_class", 1)),
            temperature=float(method_cfg.get("temperature", 1.0)),
            radius_init=float(method_cfg.get("radius_init", 1.0)),
        )
    if method not in {"ce", "aopl", "mvapl"}:
        raise ValueError(f"Unknown method={method}")
    return ClosedSetModel(**common)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
