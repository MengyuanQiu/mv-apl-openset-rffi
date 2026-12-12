from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class InstanceNormIQ(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True).clamp_min(1e-6)
        return (x - mean) / std


class MixStyleSigmaOnly(nn.Module):
    def __init__(self, p: float = 0.5, alpha: float = 0.35, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def set_p(self, p: float) -> None:
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.p <= 0 or torch.rand((), device=x.device).item() > self.p:
            return x
        mu = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True).clamp_min(self.eps)
        idx = torch.randperm(x.size(0), device=x.device)
        std2 = std[idx]
        beta = torch.distributions.Beta(self.alpha, self.alpha)
        lam = beta.sample((x.size(0), 1, 1)).to(x.device)
        return (x - mu) / std * (lam * std + (1.0 - lam) * std2) + mu


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut: nn.Module
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Conv1d(in_ch, out_ch, 1, stride, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class RFingerprintHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512, dropout: float = 0.3) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class IQEmbeddingNet(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 512,
        base_dim: int = 64,
        mix_p: float = 0.5,
        mix_alpha: float = 0.35,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_dim, 7, padding=3, bias=False),
            nn.BatchNorm1d(base_dim),
            nn.ReLU(inplace=True),
        )
        self.mix1 = MixStyleSigmaOnly(p=mix_p, alpha=mix_alpha)
        self.res1 = ResBlock1D(base_dim, base_dim, stride=2)
        self.res2 = ResBlock1D(base_dim, base_dim * 2, stride=2)
        self.res3 = ResBlock1D(base_dim * 2, base_dim * 4, stride=2)
        self.res4 = ResBlock1D(base_dim * 4, base_dim * 4, stride=2)
        self.rff = RFingerprintHead(base_dim * 4, embedding_dim, dropout=dropout)

    def set_mix_p(self, p: float) -> None:
        self.mix1.set_p(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.res1(x)
        x = self.mix1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = torch.mean(x, dim=2)
        return self.rff(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = 4 if out_channels % 4 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool1d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="linear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff = x2.size(2) - x1.size(2)
        if diff > 0:
            x1 = F.pad(x1, [diff // 2, diff - diff // 2])
        elif diff < 0:
            x1 = x1[:, :, : x2.size(2)]
        return self.conv(torch.cat([x2, x1], dim=1))


class ResidualUNet1D(nn.Module):
    def __init__(self, in_ch: int = 2, base_dim: int = 32) -> None:
        super().__init__()
        self.inc = DoubleConv(in_ch, base_dim)
        self.down1 = Down(base_dim, base_dim * 2)
        self.down2 = Down(base_dim * 2, base_dim * 4)
        self.down3 = Down(base_dim * 4, base_dim * 8)
        self.down4 = Down(base_dim * 8, base_dim * 16)
        self.up1 = Up(base_dim * 24, base_dim * 8)
        self.up2 = Up(base_dim * 12, base_dim * 4)
        self.up3 = Up(base_dim * 6, base_dim * 2)
        self.up4 = Up(base_dim * 3, base_dim)
        self.outc = nn.Conv1d(base_dim, in_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return identity + self.outc(x)


class IdentityFrontend(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class CosineSimilarityHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(embedding_dim, num_classes))
        self.scale = float(scale)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(F.normalize(x, dim=1), F.normalize(self.weight, dim=0))
        return logits * self.scale


class LinearClassifierHead(nn.Module):
    """Plain classifier used by the original reference ResNet training recipe."""

    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class LoRaLegacyModel(nn.Module):
    def __init__(self, cfg: dict[str, Any], num_classes: int) -> None:
        super().__init__()
        model_cfg = cfg.get("model", {})
        frontend_cfg = model_cfg.get("frontend", {})
        backend_cfg = model_cfg.get("backend", {})
        embedding_dim = int(model_cfg.get("embedding_dim", 512))
        backend_arch = str(backend_cfg.get("arch", "legacy_resnet")).lower()
        head_type = str(model_cfg.get("head", "cosine")).lower()
        self.input_norm_mode = str(model_cfg.get("input_norm", "none"))
        self.input_norm = InstanceNormIQ()
        self.use_frontend = bool(frontend_cfg.get("enabled", False))
        if self.use_frontend:
            self.frontend = ResidualUNet1D(
                in_ch=int(frontend_cfg.get("in_ch", 2)),
                base_dim=int(frontend_cfg.get("base_dim", 32)),
            )
        else:
            self.frontend = IdentityFrontend()
        if backend_arch not in {"legacy_resnet", "ref_resnet", "iq_embedding_net"}:
            raise ValueError(f"Unknown LoRa backend arch={backend_arch}")
        self.backend = IQEmbeddingNet(
            embedding_dim=embedding_dim,
            base_dim=int(backend_cfg.get("base_dim", 64)),
            mix_p=float(backend_cfg.get("mix_p_start", 0.0)),
            mix_alpha=float(backend_cfg.get("mix_alpha", 0.35)),
            dropout=float(backend_cfg.get("dropout", 0.3)),
        )
        if head_type == "cosine":
            self.head = CosineSimilarityHead(
                embedding_dim=embedding_dim,
                num_classes=num_classes,
                scale=float(model_cfg.get("cosine_scale", 30.0)),
            )
        elif head_type in {"linear", "plain_linear"}:
            self.head = LinearClassifierHead(embedding_dim=embedding_dim, num_classes=num_classes)
        else:
            raise ValueError(f"Unknown LoRa classifier head={head_type}")

    def set_mix_p(self, p: float) -> None:
        self.backend.set_mix_p(p)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_norm_mode == "instance_zscore":
            return self.input_norm(x)
        if self.input_norm_mode in {"none", "identity"}:
            return x
        raise ValueError(f"Unknown input_norm={self.input_norm_mode}")

    def restore(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        return self.frontend(x)

    def encode(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        x = self.preprocess(x)
        z = self.backend(self.frontend(x))
        return F.normalize(z, dim=1) if normalize else z

    def classify_embedding(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.preprocess(x)
        z = self.backend(self.frontend(x))
        return z, self.head(z)


class CircleLoss(nn.Module):
    def __init__(self, m: float = 0.35, gamma: float = 64.0) -> None:
        super().__init__()
        self.m = float(m)
        self.gamma = float(gamma)
        self.soft_plus = nn.Softplus()

    def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        if sp.numel() == 0 or sn.numel() == 0:
            return torch.zeros((), device=sp.device if sp.numel() else sn.device)
        ap = torch.clamp_min(-sp.detach() + 1.0 + self.m, 0.0)
        an = torch.clamp_min(sn.detach() + self.m, 0.0)
        return self.soft_plus(
            torch.logsumexp(self.gamma * an * (sn - self.m), 0)
            + torch.logsumexp(-self.gamma * ap * (sp - (1.0 - self.m)), 0)
        )


class CenterLoss(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int) -> None:
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, embedding_dim))

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(x, self.centers.index_select(0, labels))


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema_model = deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        ema_state = self.ema_model.state_dict()
        for key in ema_state:
            ema_state[key].copy_(ema_state[key] * self.decay + model_state[key] * (1.0 - self.decay))


def build_lora_legacy_model(cfg: dict[str, Any], num_classes: int) -> LoRaLegacyModel:
    return LoRaLegacyModel(cfg, num_classes=num_classes)
