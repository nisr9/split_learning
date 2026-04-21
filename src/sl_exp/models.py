from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ConvBnRelu(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(x, start_dim=1)


class SplitBackbone(nn.Module):
    def __init__(self, model_id: str, stages: list[nn.Module], head: nn.Module, cut_ids: list[str]) -> None:
        super().__init__()
        self.model_id = model_id
        self.stages = nn.ModuleList(stages)
        self.head = head
        self.cut_ids = cut_ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
        return self.head(x)

    def cut_index(self, cut_id: str) -> int:
        if not cut_id.startswith('cut'):
            raise ValueError(f'Malformed cut id: {cut_id}')
        index = int(cut_id.replace('cut', ''))
        if index < 1 or index > len(self.stages):
            raise ValueError(f'Cut {cut_id} is outside valid stage range 1..{len(self.stages)}')
        return index

    def forward_to_all_cuts(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        for stage_idx, stage in enumerate(self.stages, start=1):
            x = stage(x)
            cut_id = f'cut{stage_idx}'
            if cut_id in self.cut_ids:
                outputs[cut_id] = x
        return outputs

    def forward_from_cut(self, cut_id: str, z: torch.Tensor) -> torch.Tensor:
        idx = self.cut_index(cut_id)
        x = z
        for stage in self.stages[idx:]:
            x = stage(x)
        return self.head(x)


def build_model(model_id: str, input_shape: tuple[int, ...], num_classes: int) -> SplitBackbone:
    if model_id == 'resnet20_split':
        stages = [
            nn.Sequential(nn.Conv2d(input_shape[0], 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=False)),
            BasicBlock(16, 16),
            BasicBlock(16, 16),
            BasicBlock(16, 32, stride=2),
            BasicBlock(32, 32),
            BasicBlock(32, 64, stride=2),
            BasicBlock(64, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
            Flatten(),
        ]
        return SplitBackbone(model_id, stages, nn.Linear(64, num_classes), [f'cut{i}' for i in range(1, 9)])
    if model_id == 'plainnet20_split':
        stages = [
            ConvBnRelu(input_shape[0], 16, stride=1),
            ConvBnRelu(16, 16, stride=1),
            ConvBnRelu(16, 32, stride=2),
            ConvBnRelu(32, 32, stride=1),
            ConvBnRelu(32, 64, stride=2),
            ConvBnRelu(64, 64, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            Flatten(),
        ]
        return SplitBackbone(model_id, stages, nn.Linear(64, num_classes), [f'cut{i}' for i in range(1, 9)])
    if model_id == 'mlp6_split':
        in_dim = input_shape[0]
        dims = [in_dim, 64, 64, 64, 64, 64, 64]
        stages = [nn.Sequential(nn.Linear(dims[i], dims[i + 1]), nn.ReLU(inplace=False)) for i in range(6)]
        return SplitBackbone(model_id, stages, nn.Linear(64, num_classes), [f'cut{i}' for i in range(1, 7)])
    raise ValueError(f'Unsupported model_id: {model_id}')
