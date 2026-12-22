import torch
import torch.nn.functional as F
from torch import nn


class WeatherProbabilisticMLP(nn.Module):
    """Maps a (B, L, C) or (B, L + H, C) window to per-hour target means and log variances (B, H, T)."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        channels: int,
        hidden_size: int = 512,
        layers: int = 2,
        dropout: float = 0.5,
        min_std: float | torch.Tensor = 1e-2,
        means: torch.Tensor = None,
        stds: torch.Tensor = None,
        normalize: bool = False,
        denormalize: bool = False,
        targets: int = 3,
    ):
        super().__init__()
        self.lookback, self.horizon, self.channels, self.targets = lookback, horizon, channels, targets
        self.hidden_size, self.layers, self.dropout = hidden_size, layers, dropout
        self.normalize, self.denormalize = normalize, denormalize
        self.register_buffer("min_std", torch.as_tensor(min_std, dtype=torch.float32))
        self.register_buffer("means", None if means is None else torch.as_tensor(means, dtype=torch.float32))
        self.register_buffer("stds", None if stds is None else torch.as_tensor(stds, dtype=torch.float32))
        sizes = [lookback * channels] + [hidden_size] * layers
        blocks = [m for i, o in zip(sizes, sizes[1:]) for m in (nn.Linear(i, o), nn.GELU(), nn.Dropout(dropout))]
        self.network = nn.Sequential(nn.Flatten(), *blocks, nn.Linear(sizes[-1], horizon * targets * 2))

    @classmethod
    def from_config(cls, config: dict, **kwargs):
        normalization = config["normalization"]
        return cls(
            lookback=config["lookback"],
            horizon=config["horizon"],
            channels=len(config["channels"]),
            hidden_size=config["hidden_size"],
            layers=config["layers"],
            dropout=config["dropout"],
            min_std=config["min_std"],
            means=normalization["means"],
            stds=normalization["stds"],
            targets=len(config["target_variables"]),
            **kwargs,
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 3 or inputs.shape[1] not in (self.lookback, self.lookback + self.horizon):
            raise ValueError(f"expected shape (B, {self.lookback} or {self.lookback + self.horizon}, C)")
        if inputs.shape[2] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {inputs.shape[2]}")
        if self.normalize:
            inputs = (inputs - self.means) / self.stds
        lookback = inputs[:, : self.lookback]
        outputs = self.network(lookback).view(-1, self.horizon, self.targets, 2)
        means = lookback[:, -1:, : self.targets] + outputs[..., 0]
        log_variances = 2 * torch.log(F.softplus(outputs[..., 1]) + self.min_std)
        if self.denormalize:
            means = means * self.stds[: self.targets] + self.means[: self.targets]
            log_variances = log_variances + 2 * torch.log(self.stds[: self.targets])
        return means, log_variances
