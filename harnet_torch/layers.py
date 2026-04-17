from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """Left-padded causal Conv1d used to emulate HAR-style no-look-ahead filters."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


def init_average_kernel(conv: CausalConv1d, kernel_size: int) -> None:
    """Initialize a depthwise causal conv as a HAR-style average filter."""
    with torch.no_grad():
        conv.conv.weight.fill_(1.0 / float(kernel_size))
        if conv.conv.bias is not None:
            conv.conv.bias.zero_()


@dataclass
class HARScales:
    daily: int = 1
    weekly: int = 5
    monthly: int = 22
