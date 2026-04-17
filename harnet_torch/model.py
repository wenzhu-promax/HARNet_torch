from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression

from .layers import CausalConv1d, HARScales, init_average_kernel


@dataclass
class HARNetConfig:
    """
    Configuration aligned as closely as possible to the original TensorFlow HARNet.

    The defaults mirror the original quick configuration:
    - single-channel RV input
    - lags = (1, 5, 20)
    - one filter per dilated convolution
    - ReLU activation
    - no convolution bias
    """

    input_dim: int = 1
    filters_dconv: int = 1
    use_bias_dconv: bool = False
    activation_dconv: Literal["relu", "identity"] = "relu"
    lags: tuple[int, ...] = (1, 5, 20)
    clip_value: float = 0.0
    baseline_fit: Literal["OLS", "WLS"] = "OLS"


def _nan(shape: int | tuple[int, ...]) -> np.ndarray:
    arr = np.empty(shape)
    arr[:] = np.nan
    return arr


def get_avg_ts(ts: np.ndarray, n_avg: int) -> np.ndarray:
    ts_ret = _nan(len(ts))
    for k in range(n_avg - 1, len(ts)):
        ts_ret[k] = np.sum(ts[k - n_avg + 1 : k + 1]) / n_avg
    return ts_ret


class HARBaseline:
    """Numpy/sklearn reimplementation of the original TensorFlow HAR baseline."""

    def __init__(self, lags: Sequence[int], fit_method: str = "OLS") -> None:
        self.lags = tuple(int(x) for x in lags)
        self.fit_method = fit_method
        self.lm: LinearRegression | None = None

    @property
    def max_lag(self) -> int:
        return int(max(self.lags))

    def get_X(self, ts: np.ndarray) -> np.ndarray:
        X = np.zeros((len(ts) - self.max_lag + 1, len(self.lags) + 1), dtype=float)
        ts_avgs = np.array([get_avg_ts(ts, lag) for lag in self.lags])
        for k in range(X.shape[0]):
            X[k, 0] = 1.0
            X[k, 1:] = ts_avgs[:, k + self.max_lag - 1]
        return X

    def get_linear_system_fit(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = ts[self.max_lag :, 0]
        X = self.get_X(ts[:-1, 0])
        return X, y

    def fit(self, ts: np.ndarray) -> "HARBaseline":
        X, y = self.get_linear_system_fit(ts)
        lm = LinearRegression(fit_intercept=False).fit(X, y)
        if self.fit_method == "WLS":
            weights = 1.0 / np.clip(lm.predict(X), a_min=1e-12, a_max=None)
        else:
            weights = 1.0
        self.lm = LinearRegression(fit_intercept=False).fit(X, y, sample_weight=weights)
        return self

    @property
    def coeffs(self) -> np.ndarray:
        if self.lm is None:
            raise RuntimeError("HAR baseline must be fit before reading coefficients.")
        return self.lm.coef_.astype(float)


def fit_har_baseline_coeffs(ts: np.ndarray, lags: Sequence[int], fit_method: str = "OLS") -> np.ndarray:
    return HARBaseline(lags, fit_method).fit(ts).coeffs


class HARNetDirect(nn.Module):
    """
    Close PyTorch port of the original TensorFlow HARNet (single-channel version).

    Structural alignment points:
    - lags must be nested multiples, typically (1, 5, 20)
    - sequential nested causal convolutions, not parallel branches
    - first conv kernel = lags[1]
    - later conv kernels = lags[k+1] / lags[k], dilation = lags[k]
    - output layer maps [1, input, HAR-avg-1, HAR-avg-2, ...] to prediction
    - output layer can be initialized with fitted HAR regression coefficients
    """

    def __init__(self, config: HARNetConfig | None = None, regr_coeff: Sequence[float] | None = None) -> None:
        super().__init__()
        self.config = config or HARNetConfig()
        cfg = self.config

        if cfg.input_dim != 1:
            raise ValueError("HARNetDirect is implemented to match the original single-channel HARNet.")
        if any(cfg.lags[k + 1] % cfg.lags[k] != 0 for k in range(len(cfg.lags) - 1)):
            raise ValueError("Each lag must be a multiple of the previous one.")

        self.lags = tuple(int(x) for x in cfg.lags)
        self.clip_value = float(cfg.clip_value)
        self.filters_dconv = int(cfg.filters_dconv)

        self.avg_layers = nn.ModuleList()
        self.avg_activations = nn.ModuleList()

        first = CausalConv1d(
            in_channels=1,
            out_channels=self.filters_dconv,
            kernel_size=self.lags[1],
            bias=cfg.use_bias_dconv,
        )
        self._init_constant_kernel(first, 1.0 / float(self.lags[1]))
        self.avg_layers.append(first)
        self.avg_activations.append(self._make_activation(cfg.activation_dconv))

        for k in range(1, len(self.lags) - 1):
            layer = CausalConv1d(
                in_channels=self.filters_dconv,
                out_channels=self.filters_dconv,
                kernel_size=int(self.lags[k + 1] / self.lags[k]),
                dilation=int(self.lags[k]),
                bias=False,
            )
            self._init_constant_kernel(layer, float(self.lags[k]) / float(self.lags[k + 1]))
            self.avg_layers.append(layer)
            self.avg_activations.append(self._make_activation(cfg.activation_dconv))

        out_features = 2 + self.filters_dconv * (len(self.lags) - 1)
        self.output_layer = nn.Linear(out_features, 1, bias=False)
        if regr_coeff is not None:
            coeffs = np.asarray(regr_coeff, dtype=np.float32).reshape(-1)
            if self.filters_dconv == 1 and coeffs.shape[0] == out_features:
                with torch.no_grad():
                    self.output_layer.weight.copy_(torch.from_numpy(coeffs).view(1, -1))

    @staticmethod
    def _make_activation(name: str) -> nn.Module:
        if name.lower() == "relu":
            return nn.ReLU()
        return nn.Identity()

    @staticmethod
    def _init_constant_kernel(conv: CausalConv1d, value: float) -> None:
        with torch.no_grad():
            conv.conv.weight.fill_(float(value))
            if conv.conv.bias is not None:
                conv.conv.bias.zero_()

    @property
    def max_lag(self) -> int:
        return int(max(self.lags))

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        if x_raw.ndim != 3 or x_raw.size(-1) != 1:
            raise ValueError("Expected input with shape [batch, seq_len, 1].")

        avgs = torch.cat([torch.ones_like(x_raw), x_raw], dim=-1)
        current = x_raw
        for avg_layer, activation in zip(self.avg_layers, self.avg_activations):
            z = avg_layer(current.transpose(1, 2)).transpose(1, 2)
            z = activation(z)
            avgs = torch.cat([avgs, z], dim=-1)
            current = avgs[:, :, -self.filters_dconv :]

        out = self.output_layer(avgs)
        return torch.clamp(out[:, self.max_lag - 1 :, :], min=self.clip_value, max=1000.0)


@dataclass
class HARNetLegacyConfig:
    input_dim: int = 6
    hidden_dim: int = 64
    dropout: float = 0.1
    use_har_init: bool = True
    scales: HARScales = field(default_factory=HARScales)
    fusion: Literal["concat", "sum"] = "concat"
    readout: Literal["last", "mean", "last_mean"] = "last_mean"


class HARNetBlockLegacy(nn.Module):
    """Previous parallel-branch HARNet-style block kept for backwards comparison."""

    def __init__(
        self,
        hidden_dim: int,
        scales: HARScales,
        dropout: float,
        use_har_init: bool,
        fusion: str,
    ) -> None:
        super().__init__()
        self.fusion = fusion
        self.conv_d = CausalConv1d(hidden_dim, hidden_dim, kernel_size=scales.daily, groups=hidden_dim)
        self.conv_w = CausalConv1d(hidden_dim, hidden_dim, kernel_size=scales.weekly, groups=hidden_dim)
        self.conv_m = CausalConv1d(hidden_dim, hidden_dim, kernel_size=scales.monthly, groups=hidden_dim)
        if use_har_init:
            init_average_kernel(self.conv_d, scales.daily)
            init_average_kernel(self.conv_w, scales.weekly)
            init_average_kernel(self.conv_m, scales.monthly)

        fused_in_dim = hidden_dim * 3 if fusion == "concat" else hidden_dim
        self.fuse = nn.Sequential(
            nn.Conv1d(fused_in_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.transpose(1, 2)
        z_d = self.conv_d(x_c)
        z_w = self.conv_w(x_c)
        z_m = self.conv_m(x_c)

        if self.fusion == "concat":
            z = torch.cat([z_d, z_w, z_m], dim=1)
        else:
            z = z_d + z_w + z_m

        z = self.fuse(z).transpose(1, 2)
        z = self.dropout(z)
        return self.norm(x + z)


class HARNetDirectLegacy(nn.Module):
    """Previous multi-branch residual version retained for reference."""

    def __init__(self, config: HARNetLegacyConfig | None = None) -> None:
        super().__init__()
        self.config = config or HARNetLegacyConfig()
        cfg = self.config

        self.input_proj = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                HARNetBlockLegacy(cfg.hidden_dim, cfg.scales, cfg.dropout, cfg.use_har_init, cfg.fusion),
                HARNetBlockLegacy(cfg.hidden_dim, cfg.scales, cfg.dropout, cfg.use_har_init, cfg.fusion),
                HARNetBlockLegacy(cfg.hidden_dim, cfg.scales, cfg.dropout, cfg.use_har_init, cfg.fusion),
            ]
        )
        head_in = cfg.hidden_dim if cfg.readout != "last_mean" else 2 * cfg.hidden_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def encode(self, x_raw: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(x_raw)
        for block in self.blocks:
            z = block(z)
        return z

    def readout(self, z: torch.Tensor) -> torch.Tensor:
        if self.config.readout == "last":
            return z[:, -1, :]
        if self.config.readout == "mean":
            return z.mean(dim=1)
        return torch.cat([z[:, -1, :], z.mean(dim=1)], dim=-1)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        z = self.encode(x_raw)
        return self.head(self.readout(z)).squeeze(-1)
