"""Extend and retile the existing GDFN depthwise/gate kernel on padded NHWC."""
from pathlib import Path

import torch
from torch import nn
import triton

from importlib.util import module_from_spec, spec_from_file_location


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("_restormer_fusion_schedule_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(spec)
spec.loader.exec_module(reproduction)
depthwise = reproduction.load_module("_restormer_depthwise_gate", HERE / "gdfn_depthwise_gate.py")


def nhwc_tile(features, side, full_resolution):
    if features == 48:
        return (16 if side >= 512 else 8), 64
    if features == 96:
        return (16 if full_resolution or side >= 512 else 8), 64
    if features == 192:
        return (8 if side >= 256 else 4), 64
    return 8, (64 if side >= 128 else 32)


class ScheduledDepthwiseFeedForward(nn.Module):
    def __init__(self, original, full_resolution):
        super().__init__()
        self.project_in = original.project_in
        self.dwconv = original.dwconv
        self.project_out = original.project_out
        self.features = original.project_in.in_channels
        self.full_resolution = full_resolution

    def forward(self, x):
        x = self.project_in(x)
        if (x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.float16, torch.float32)
                and x.is_contiguous(memory_format=torch.channels_last) and self.dwconv.weight.is_contiguous()):
            batch, channels, h, w = x.shape
            hidden = channels // 2
            p, c = nhwc_tile(self.features, min(h, w), self.full_resolution)
            pixels = batch * h * w
            output = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype,
                                 memory_format=torch.channels_last)
            grid = (triton.cdiv(pixels, p), triton.cdiv(hidden, c))
            depthwise._depthwise_gate[grid](x, self.dwconv.weight, output, pixels, hidden, h, w, True, p, c)
        else:
            output = depthwise.depthwise_gate(x, self.dwconv)
        return self.project_out(output)


def install(model, features):
    for name, block in tuple(model.named_modules()):
        if type(block).__name__ != "TransformerBlock":
            continue
        ffn = block.ffn
        if ffn.project_in.in_channels not in features:
            continue
        dw = ffn.dwconv
        if not (dw.groups == dw.in_channels == dw.out_channels == 2 * ffn.project_out.in_channels
                and dw.kernel_size == (3, 3) and dw.padding == (1, 1)
                and dw.stride == dw.dilation == (1, 1) and dw.padding_mode == "zeros" and dw.bias is None):
            raise ValueError(f"Unsupported depthwise geometry in {name}")
        full_resolution = name.startswith(("core.decoder_level1.", "core.refinement."))
        block.ffn = ScheduledDepthwiseFeedForward(ffn, full_resolution)
    return model


def _build(original, features):
    adapter = reproduction.load_module("_restormer_gdfn_fusion_schedule", Path(__file__))
    model = reproduction.hybrid_surgery(original, m1=True)
    return torch.compile(adapter.install(model, features), dynamic=False)


def build_extensions_only(original):
    return _build(original, (48, 192, 384))


def build_retiled_96(original):
    return _build(original, (96,))


def build_all(original):
    return _build(original, (48, 96, 192, 384))
