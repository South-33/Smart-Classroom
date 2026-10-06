from __future__ import annotations

from collections import namedtuple

import torch
import torch.nn as nn
from torch.nn import (
    BatchNorm1d,
    BatchNorm2d,
    Conv2d,
    Dropout,
    Linear,
    MaxPool2d,
    Module,
    PReLU,
    Sequential,
)


def build_model(model_name: str = "ir_50") -> "Backbone":
    if model_name == "ir_101":
        return IR_101(input_size=(112, 112))
    if model_name == "ir_50":
        return IR_50(input_size=(112, 112))
    if model_name == "ir_se_50":
        return IR_SE_50(input_size=(112, 112))
    if model_name == "ir_34":
        return IR_34(input_size=(112, 112))
    if model_name == "ir_18":
        return IR_18(input_size=(112, 112))
    raise ValueError(f"Unsupported AdaFace architecture: {model_name}")


def initialize_weights(modules) -> None:
    for module in modules:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                module.bias.data.zero_()


class Flatten(Module):
    def forward(self, input_tensor):
        return input_tensor.view(input_tensor.size(0), -1)


class SEModule(Module):
    def __init__(self, channels: int, reduction: int) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.fc1.weight.data)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, tensor):
        module_input = tensor
        tensor = self.avg_pool(tensor)
        tensor = self.fc1(tensor)
        tensor = self.relu(tensor)
        tensor = self.fc2(tensor)
        tensor = self.sigmoid(tensor)
        return module_input * tensor


class BasicBlockIR(Module):
    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth)
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth)
        )

    def forward(self, tensor):
        return self.res_layer(tensor) + self.shortcut_layer(tensor)


class BasicBlockIRSE(BasicBlockIR):
    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class Bottleneck(namedtuple("Block", ["in_channel", "depth", "stride"])):
    pass


def get_block(in_channel: int, depth: int, num_units: int, stride: int = 2) -> list[Bottleneck]:
    return [Bottleneck(in_channel, depth, stride)] + [Bottleneck(depth, depth, 1) for _ in range(num_units - 1)]


def get_blocks(num_layers: int) -> list[list[Bottleneck]]:
    if num_layers == 18:
        return [
            get_block(in_channel=64, depth=64, num_units=2),
            get_block(in_channel=64, depth=128, num_units=2),
            get_block(in_channel=128, depth=256, num_units=2),
            get_block(in_channel=256, depth=512, num_units=2)
        ]
    if num_layers == 34:
        return [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=6),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    if num_layers == 50:
        return [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=14),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    if num_layers == 100:
        return [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=13),
            get_block(in_channel=128, depth=256, num_units=30),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    raise ValueError(f"Unsupported AdaFace layer count: {num_layers}")


class Backbone(Module):
    def __init__(self, input_size: tuple[int, int], num_layers: int, mode: str = "ir") -> None:
        super().__init__()
        if input_size[0] not in {112, 224}:
            raise ValueError("AdaFace input_size should be (112, 112) or (224, 224)")
        if num_layers not in {18, 34, 50, 100}:
            raise ValueError("AdaFace num_layers must be one of 18, 34, 50, 100")
        if mode not in {"ir", "ir_se"}:
            raise ValueError("AdaFace mode must be 'ir' or 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64)
        )
        blocks = get_blocks(num_layers)
        unit_module = BasicBlockIR if mode == "ir" else BasicBlockIRSE
        output_channel = 512

        self.output_layer = Sequential(
            BatchNorm2d(output_channel),
            Dropout(0.4),
            Flatten(),
            Linear(output_channel * 7 * 7, 512),
            BatchNorm1d(512, affine=False)
        )

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(unit_module(bottleneck.in_channel, bottleneck.depth, bottleneck.stride))
        self.body = Sequential(*modules)
        initialize_weights(self.modules())

    def forward(self, tensor):
        tensor = self.input_layer(tensor)
        tensor = self.body(tensor)
        tensor = self.output_layer(tensor)
        norm = torch.norm(tensor, 2, 1, True)
        output = torch.div(tensor, norm)
        return output, norm


def IR_18(input_size: tuple[int, int]) -> Backbone:
    return Backbone(input_size, 18, "ir")


def IR_34(input_size: tuple[int, int]) -> Backbone:
    return Backbone(input_size, 34, "ir")


def IR_50(input_size: tuple[int, int]) -> Backbone:
    return Backbone(input_size, 50, "ir")


def IR_101(input_size: tuple[int, int]) -> Backbone:
    return Backbone(input_size, 100, "ir")


def IR_SE_50(input_size: tuple[int, int]) -> Backbone:
    return Backbone(input_size, 50, "ir_se")
