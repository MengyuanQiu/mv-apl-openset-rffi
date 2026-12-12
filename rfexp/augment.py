from __future__ import annotations

import math

import torch


def instance_zscore(x: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=2, keepdim=True)
    std = x.std(dim=2, keepdim=True, unbiased=False).clamp_min(float(epsilon))
    return (x - mean) / std


def vectorized_circular_shift(x: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected [B,C,L], got {tuple(x.shape)}")
    if shifts.ndim != 1 or shifts.shape[0] != x.shape[0]:
        raise ValueError("Expected one circular shift per batch row")
    length = int(x.shape[2])
    positions = torch.arange(length, device=x.device, dtype=torch.long).view(1, 1, length)
    source = torch.remainder(
        positions - shifts.to(device=x.device, dtype=torch.long).view(-1, 1, 1),
        length,
    )
    source = source.expand(-1, x.shape[1], -1)
    return torch.gather(x, dim=2, index=source)


class RFAugment:
    def __init__(self, config: dict, dataset: str) -> None:
        self.config = dict(config)
        self.dataset = str(dataset)

    @staticmethod
    def _mask(batch: int, probability: float, device: torch.device) -> torch.Tensor:
        return (torch.rand(batch, 1, 1, device=device) < float(probability)).to(torch.float32)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        batch, _, length = out.shape
        device = out.device
        dtype = out.dtype

        phase_mask = self._mask(batch, self.config.get("phase_probability", 0.0), device)
        phase = (torch.rand(batch, 1, 1, device=device, dtype=dtype) * (2.0 * math.pi) - math.pi) * phase_mask
        cosine = torch.cos(phase)
        sine = torch.sin(phase)
        i = out[:, 0:1].clone()
        q = out[:, 1:2].clone()
        rotated_i = i * cosine - q * sine
        rotated_q = i * sine + q * cosine
        out = torch.cat([rotated_i, rotated_q], dim=1)

        amplitude_min, amplitude_max = self.config.get("amplitude_range", [1.0, 1.0])
        amplitude_mask = self._mask(batch, self.config.get("amplitude_probability", 0.0), device)
        amplitude = float(amplitude_min) + torch.rand(batch, 1, 1, device=device, dtype=dtype) * (
            float(amplitude_max) - float(amplitude_min)
        )
        out = out * (1.0 + amplitude_mask * (amplitude - 1.0))

        cfo_min, cfo_max = self.config.get("cfo_range", [0.0, 0.0])
        cfo_mask = self._mask(batch, self.config.get("cfo_probability", 0.0), device)
        frequency = (
            float(cfo_min)
            + torch.rand(batch, 1, 1, device=device, dtype=dtype) * (float(cfo_max) - float(cfo_min))
        ) * cfo_mask
        time = torch.arange(length, device=device, dtype=dtype).view(1, 1, length)
        angle = 2.0 * math.pi * frequency * time
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        i = out[:, 0:1].clone()
        q = out[:, 1:2].clone()
        out = torch.cat([i * cosine - q * sine, i * sine + q * cosine], dim=1)

        awgn_mask = self._mask(batch, self.config.get("awgn_probability", 0.0), device)
        snr_min, snr_max = self.config.get("snr_db_range", [100.0, 100.0])
        snr_db = float(snr_min) + torch.rand(batch, 1, 1, device=device, dtype=dtype) * (
            float(snr_max) - float(snr_min)
        )
        signal_power = out.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        noise_std = torch.sqrt(signal_power / torch.pow(torch.tensor(10.0, device=device, dtype=dtype), snr_db / 10.0))
        out = out + awgn_mask * torch.randn_like(out) * noise_std

        shift_max = int(self.config.get("shift_samples", {}).get(self.dataset, 0))
        if shift_max > 0:
            shift_mask = torch.rand(batch, device=device) < float(self.config.get("shift_probability", 0.0))
            shifts = torch.randint(-shift_max, shift_max + 1, (batch,), device=device)
            effective_shifts = torch.where(shift_mask, shifts, torch.zeros_like(shifts))
            out = vectorized_circular_shift(out, effective_shifts)

        return instance_zscore(out)
