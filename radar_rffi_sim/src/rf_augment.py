from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F


def _enabled(cfg: dict[str, Any], name: str) -> bool:
    return bool(cfg.get(name, {}).get("enabled", False))


def _prob_mask(batch: int, p: float, device: torch.device) -> torch.Tensor:
    return (torch.rand(batch, device=device) < float(p)).view(batch, 1)


def _as_range(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1])
    raise ValueError(f"Expected a length-2 range, got {value!r}")


def iq_to_complex(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or x.shape[1] != 2:
        raise ValueError(f"Expected I/Q tensor [B,2,T], got {tuple(x.shape)}")
    return torch.complex(x[:, 0, :], x[:, 1, :])


def complex_to_iq(xc: torch.Tensor) -> torch.Tensor:
    return torch.stack([xc.real, xc.imag], dim=1).to(torch.float32)


def normalize_power(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    power = (x[:, 0, :] ** 2 + x[:, 1, :] ** 2).mean(dim=1, keepdim=True)
    scale = torch.sqrt(power + eps).view(-1, 1, 1)
    return x / scale


class RFAugment:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = dict(cfg or {})
        self.enabled = bool(self.cfg.get("enabled", False))
        self.power_normalize_after_aug = bool(self.cfg.get("power_normalize_after_aug", True))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        out = x
        if _enabled(self.cfg, "phase_rotation"):
            out = self.phase_rotation(out, self.cfg["phase_rotation"])
        if _enabled(self.cfg, "amplitude_scaling"):
            out = self.amplitude_scaling(out, self.cfg["amplitude_scaling"])
        if _enabled(self.cfg, "cfo"):
            out = self.cfo(out, self.cfg["cfo"])
        if _enabled(self.cfg, "awgn"):
            out = self.awgn(out, self.cfg["awgn"])
        if _enabled(self.cfg, "multipath"):
            out = self.multipath(out, self.cfg["multipath"])
        if _enabled(self.cfg, "time_shift"):
            out = self.time_shift(out, self.cfg["time_shift"])
        if self.power_normalize_after_aug:
            out = normalize_power(out)
        return out

    @staticmethod
    def phase_rotation(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch = x.shape[0]
        lo, hi = _as_range(cfg.get("phase_range"), (-3.1415926, 3.1415926))
        p = float(cfg.get("p", 0.5))
        mask = _prob_mask(batch, p, x.device).to(x.dtype)
        phi = (lo + (hi - lo) * torch.rand(batch, 1, device=x.device, dtype=x.dtype))
        c = torch.cos(phi)
        s = torch.sin(phi)
        i = x[:, 0, :]
        q = x[:, 1, :]
        rot = torch.stack([i * c - q * s, i * s + q * c], dim=1)
        return x * (1.0 - mask.view(batch, 1, 1)) + rot * mask.view(batch, 1, 1)

    @staticmethod
    def amplitude_scaling(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch = x.shape[0]
        lo, hi = _as_range(cfg.get("scale_range"), (0.85, 1.2))
        p = float(cfg.get("p", 0.5))
        mask = _prob_mask(batch, p, x.device).to(x.dtype).view(batch, 1, 1)
        scale = (lo + (hi - lo) * torch.rand(batch, 1, 1, device=x.device, dtype=x.dtype))
        return x * (1.0 - mask) + x * scale * mask

    @staticmethod
    def cfo(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch, _, length = x.shape
        lo, hi = _as_range(cfg.get("cfo_range"), (-0.01, 0.01))
        p = float(cfg.get("p", 0.5))
        mask = _prob_mask(batch, p, x.device).to(x.dtype).view(batch, 1, 1)
        df = (lo + (hi - lo) * torch.rand(batch, 1, device=x.device, dtype=x.dtype))
        t = torch.arange(length, device=x.device, dtype=x.dtype).view(1, length) / max(length, 1)
        phi = 2.0 * torch.pi * df * t
        c = torch.cos(phi)
        s = torch.sin(phi)
        i = x[:, 0, :]
        q = x[:, 1, :]
        rot = torch.stack([i * c - q * s, i * s + q * c], dim=1)
        return x * (1.0 - mask) + rot * mask

    @staticmethod
    def awgn(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch = x.shape[0]
        lo, hi = _as_range(cfg.get("snr_db_range"), (18.0, 35.0))
        p = float(cfg.get("p", 0.5))
        mask = _prob_mask(batch, p, x.device).to(x.dtype).view(batch, 1, 1)
        snr_db = lo + (hi - lo) * torch.rand(batch, 1, 1, device=x.device, dtype=x.dtype)
        power = (x[:, 0:1, :] ** 2 + x[:, 1:2, :] ** 2).mean(dim=2, keepdim=True).clamp_min(1e-8)
        noise_power = power / (10.0 ** (snr_db / 10.0))
        noise = torch.randn_like(x) * torch.sqrt(noise_power / 2.0)
        return x + noise * mask

    @staticmethod
    def time_shift(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch = x.shape[0]
        max_shift = int(cfg.get("max_shift", 4))
        p = float(cfg.get("p", 0.3))
        if max_shift <= 0:
            return x
        out = x.clone()
        apply = torch.rand(batch, device=x.device) < p
        shifts = torch.randint(-max_shift, max_shift + 1, (batch,), device=x.device)
        for idx in torch.nonzero(apply, as_tuple=False).view(-1).tolist():
            out[idx] = torch.roll(x[idx], shifts=int(shifts[idx].item()), dims=-1)
        return out

    @staticmethod
    def multipath(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
        batch, _, length = x.shape
        p = float(cfg.get("p", 0.3))
        max_taps = max(1, int(cfg.get("max_taps", 3)))
        delay_max = max(1, int(cfg.get("delay_max", 5)))
        decay = float(cfg.get("decay", 0.5))
        out = x.clone()
        apply = torch.rand(batch, device=x.device) < p
        for idx in torch.nonzero(apply, as_tuple=False).view(-1).tolist():
            taps = torch.zeros(delay_max + 1, device=x.device, dtype=torch.complex64)
            taps[0] = torch.tensor(1.0 + 0.0j, device=x.device)
            n_extra = int(torch.randint(1, max_taps + 1, (1,), device=x.device).item())
            delays = torch.randperm(delay_max, device=x.device)[:n_extra] + 1
            for delay in delays.tolist():
                amp = (decay ** delay) * torch.rand((), device=x.device)
                phase = 2.0 * torch.pi * torch.rand((), device=x.device)
                taps[delay] = amp * torch.exp(1j * phase)
            xc = iq_to_complex(x[idx : idx + 1]).view(1, 1, length)
            h = torch.flip(taps, dims=[0]).view(1, 1, -1)
            yr = F.conv1d(xc.real, h.real, padding=delay_max) - F.conv1d(xc.imag, h.imag, padding=delay_max)
            yi = F.conv1d(xc.real, h.imag, padding=delay_max) + F.conv1d(xc.imag, h.real, padding=delay_max)
            y = torch.complex(yr, yi).view(1, -1)[:, :length]
            out[idx : idx + 1] = complex_to_iq(y)
        return out
