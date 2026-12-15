"""Tesla T4 tile schedule for the GDFN depthwise/GELU/gate Triton kernel.

Same kernel, numerics and model surgery as ``gdfn_fusion_schedule.build_all``
(Hybrid NCHW/NHWC + M1 channel padding + all 44 GDFNs fused, TorchInductor
``default``); only the dense-NHWC tile ``(pixels, hidden channels)`` differs.

Tiles come from a T4 (sm_75) microbenchmark at 512x512 model input
(optimization_results/20261120-1812/t4_gdfn_tile_sweep/sweep.csv), where every
swept tile produced output bitwise identical to the teammate schedule:

    features 48 / 96   -> (32, 64)   best for encoder1, enc2+dec2, dec1+refinement
    features 192 / 384 -> (64, 32)   best for enc3+dec3; within 1% of best for latent

All use the launch default num_warps=4. The tiles were not swept at 256/1024
inputs; whole-model runs at all three sizes validate the choice.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn
import triton


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("_restormer_fusion_schedule_t4_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(spec)
spec.loader.exec_module(reproduction)
depthwise = reproduction.load_module("_restormer_depthwise_gate", HERE / "gdfn_depthwise_gate.py")


def t4_tile(features):
    return (32, 64) if features <= 96 else (64, 32)


class T4DepthwiseFeedForward(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.project_in = original.project_in
        self.dwconv = original.dwconv
        self.project_out = original.project_out
        self.features = original.project_in.in_channels

    def forward(self, x):
        x = self.project_in(x)
        if (x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.float16, torch.float32)
                and x.is_contiguous(memory_format=torch.channels_last) and self.dwconv.weight.is_contiguous()):
            batch, channels, h, w = x.shape
            hidden = channels // 2
            p, c = t4_tile(self.features)
            pixels = batch * h * w
            output = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype,
                                 memory_format=torch.channels_last)
            grid = (triton.cdiv(pixels, p), triton.cdiv(hidden, c))
            depthwise._depthwise_gate[grid](x, self.dwconv.weight, output, pixels, hidden, h, w, True, p, c)
        else:
            output = depthwise.depthwise_gate(x, self.dwconv)
        return self.project_out(output)


def install(model):
    fused = 0
    for name, block in tuple(model.named_modules()):
        if type(block).__name__ != "TransformerBlock":
            continue
        ffn = block.ffn
        dw = ffn.dwconv
        if not (dw.groups == dw.in_channels == dw.out_channels == 2 * ffn.project_out.in_channels
                and dw.kernel_size == (3, 3) and dw.padding == (1, 1)
                and dw.stride == dw.dilation == (1, 1) and dw.padding_mode == "zeros" and dw.bias is None):
            raise ValueError(f"Unsupported depthwise geometry in {name}")
        block.ffn = T4DepthwiseFeedForward(ffn)
        fused += 1
    if fused != 44:
        raise ValueError(f"Expected 44 GDFN blocks, fused {fused}")
    return model


def build_uncompiled(original):
    """Eager (no torch.compile) variant, only for quick smoke checks."""
    adapter = reproduction.load_module("_restormer_gdfn_fusion_schedule_t4", Path(__file__))
    return adapter.install(reproduction.hybrid_surgery(original, m1=True))


def build_t4(original):
    adapter = reproduction.load_module("_restormer_gdfn_fusion_schedule_t4", Path(__file__))
    model = reproduction.hybrid_surgery(original, m1=True)
    return torch.compile(adapter.install(model), dynamic=False)
