"""Fuse the depthwise convolution and gate in Restormer's 96-channel GDFNs."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _depthwise_gate(
    x, weight, out, pixels,
    hidden: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
    channels_last: tl.constexpr, pixel_block: tl.constexpr, channel_block: tl.constexpr,
):
    p = (tl.program_id(0) * pixel_block + tl.arange(0, pixel_block))[:, None]
    c = (tl.program_id(1) * channel_block + tl.arange(0, channel_block))[None, :]
    hw: tl.constexpr = height * width
    spatial = p % hw
    row = spatial // width
    col = spatial % width
    inside = (p < pixels) & (c < hidden)
    if channels_last:
        first = p * (2 * hidden) + c
        half_stride = hidden
        column_stride = 2 * hidden
        target = p * hidden + c
    else:
        batch = p // hw
        first = (batch * (2 * hidden) + c) * hw + spatial
        half_stride = hidden * hw
        column_stride = 1
        target = (batch * hidden + c) * hw + spatial

    a = tl.full((pixel_block, channel_block), 0, tl.float32)
    b = tl.full((pixel_block, channel_block), 0, tl.float32)
    for dy in tl.static_range(-1, 2):
        for dx in tl.static_range(-1, 2):
            k = (dy + 1) * 3 + dx + 1
            valid = inside & (row + dy >= 0) & (row + dy < height) & (col + dx >= 0) & (col + dx < width)
            offset = first + (dy * width + dx) * column_stride
            x1 = tl.load(x + offset, valid, other=0).to(tl.float32)
            x2 = tl.load(x + offset + half_stride, valid, other=0).to(tl.float32)
            w1 = tl.load(weight + c * 9 + k, c < hidden, other=0).to(tl.float32)
            w2 = tl.load(weight + (c + hidden) * 9 + k, c < hidden, other=0).to(tl.float32)
            a = tl.fma(x1, w1, a)
            b = tl.fma(x2, w2, b)

    # Match the output dtype roundings at the convolution and GELU boundaries.
    a = a.to(out.dtype.element_ty).to(tl.float32)
    b = b.to(out.dtype.element_ty).to(tl.float32)
    gelu = (a * 0.5) * (1.0 + libdevice.erf(a * 0.7071067811865476))
    gelu = gelu.to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + target, gelu * b, inside)


def depthwise_gate(x, convolution):
    if x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.float16, torch.float32):
        channels_last = x.is_contiguous(memory_format=torch.channels_last)
        if (channels_last or x.is_contiguous()) and convolution.weight.is_contiguous():
            batch, channels, h, w = x.shape
            hidden = channels // 2
            layout = torch.channels_last if channels_last else torch.contiguous_format
            out = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype, memory_format=layout)
            pixel_block, channel_block = (4, 64) if channels_last else (256, 1)
            pixels = batch * h * w
            grid = (triton.cdiv(pixels, pixel_block), triton.cdiv(hidden, channel_block))
            _depthwise_gate[grid](
                x, convolution.weight, out, pixels, hidden, h, w, channels_last, pixel_block, channel_block,
            )
            return out
    a, b = convolution(x).chunk(2, dim=1)
    return F.gelu(a) * b


class FusedDepthwiseFeedForward(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.project_in = original.project_in
        self.dwconv = original.dwconv
        self.project_out = original.project_out

    def forward(self, x):
        return self.project_out(depthwise_gate(self.project_in(x), self.dwconv))


def build_optimized(original):
    for block in tuple(original.modules()):
        if type(block).__name__ != "TransformerBlock":
            continue
        ffn = block.ffn
        dw = ffn.dwconv
        if (ffn.project_in.in_channels == 96
                and dw.in_channels == dw.out_channels == dw.groups
                and dw.kernel_size == (3, 3) and dw.padding == (1, 1)
                and dw.stride == dw.dilation == (1, 1) and dw.padding_mode == "zeros"
                and dw.bias is None):
            block.ffn = FusedDepthwiseFeedForward(ffn)
    return original


def _reproduction():
    path = Path(__file__).with_name("teammate_reproduction.py")
    spec = spec_from_file_location("_restormer_teammate_adapter", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_with_hybrid_m1(original):
    reproduction = _reproduction()
    source = reproduction.load_module("_restormer_depthwise_gate", Path(__file__))
    model = reproduction.hybrid_surgery(original, m1=True)
    return torch.compile(source.build_optimized(model), dynamic=False)


def build_hybrid_m1_with_gate(original):
    return torch.compile(_reproduction().hybrid_surgery(original, m1=True, gate=True), dynamic=False)
