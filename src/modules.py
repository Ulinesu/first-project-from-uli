"""标准 CBAM（Convolutional Block Attention Module）模块实现。

仅依赖 ``torch``，不引入其他重型库。模块导入时只向
``ultralytics.nn.tasks`` 命名空间注入 ``CBAM`` 名称，不改动
``base_modules`` / ``repeat_modules`` 集合，以便在模型 YAML 中
以 ``[-1, 1, CBAM, [ch]]`` 形式使用（单参数传通道数）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ChannelAttention", "SpatialAttention", "CBAM"]


class ChannelAttention(nn.Module):
    """通道注意力：共享 MLP 分别作用于 avg pool 与 max pool 后相加再过 sigmoid。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.channels = int(channels)
        hidden = max(self.channels // int(reduction), 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # 共享 MLP：两个 1x1 Conv2d（bias=False）+ 中间 ReLU
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(self.channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, self.channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        # 相加后过 sigmoid，得到 (N, C, 1, 1) 注意力权重
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """空间注意力：沿通道维取 mean/max 拼接成 (N, 2, H, W)，7x7 卷积 + sigmoid。"""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv2d(
            2, 1, kernel_size=self.kernel_size, padding=self.kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True).values
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        # (N, 1, H, W) 注意力权重
        return self.sigmoid(y)


class CBAM(nn.Module):
    """标准 CBAM：先通道注意力后空间注意力，输入输出 shape 完全一致。

    兼容 Ultralytics 模型 YAML 的调用方式 ``CBAM(c1)``（只传一个通道参数）。
    """

    def __init__(self, c1: int, kernel_size: int = 7, reduction: int = 16) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.channel_attention = ChannelAttention(self.c1, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 不用 in-place 乘法，避免破坏反向图
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# 只注入 tasks 命名空间，不改 base_modules 集合；幂等赋值确保 reload 后类对象一致。
import ultralytics.nn.tasks as _tasks  # noqa: E402

_tasks.CBAM = CBAM
if not hasattr(_tasks, "CBAM") or getattr(_tasks, "CBAM") is not CBAM:
    _tasks.CBAM = CBAM
