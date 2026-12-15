"""Replace eligible Restormer pointwise convolutions with layout-preserving GEMM."""
from pathlib import Path
from runpy import run_path

import torch
from torch import nn
from torch.nn import functional as F


class PointwiseGemm(nn.Module):
    def __init__(self, convolution):
        super().__init__()
        self.convolution = convolution

    def forward(self, x):
        weight = self.convolution.weight.flatten(1)
        if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
            return F.linear(x.permute(0, 2, 3, 1), weight).permute(0, 3, 1, 2)
        if x.ndim == 4 and x.shape[0] == 1 and x.is_contiguous():
            _, _, h, w = x.shape
            spatial_columns = x[0].flatten(1)
            return torch.mm(weight, spatial_columns).reshape(1, weight.shape[0], h, w)
        return self.convolution(x)


def build_optimized(original_model):
    for parent in tuple(original_model.modules()):
        for name, layer in parent.named_children():
            if (type(layer) is nn.Conv2d and layer.kernel_size == (1, 1)
                    and layer.stride == (1, 1) and layer.padding == (0, 0)
                    and layer.dilation == (1, 1) and layer.groups == 1 and layer.bias is None):
                setattr(parent, name, PointwiseGemm(layer))
    return original_model


def build_with_fused_gate(original_model):
    gate_path = Path(__file__).with_name('gdfn_fused_gate.py')
    add_fused_gate = run_path(str(gate_path))['build_optimized']
    return add_fused_gate(build_optimized(original_model))
