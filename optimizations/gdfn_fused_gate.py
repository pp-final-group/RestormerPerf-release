"""Fuse the exact-mode GELU and multiplication in Restormer's GDFN."""
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gate_kernel(source, output, elements, half_step: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < elements
    # Each output pixel (NHWC) or batch item (NCHW) has one extra half in source.
    first = i + i // half_step * half_step
    a = tl.load(source + first, valid, other=0).to(tl.float32)
    b = tl.load(source + first + half_step, valid, other=0).to(tl.float32)
    gelu = (a * 0.5) * (1.0 + libdevice.erf(a * 0.7071067811865476))
    # Eager writes GELU to a separate activation before the multiply. Preserve
    # its dtype conversion even though the intermediate now stays in registers.
    gelu = gelu.to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + i, gelu * b, valid)


def fused_gate(x):
    if x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.float16, torch.float32):
        channels_last = x.is_contiguous(memory_format=torch.channels_last)
        if channels_last or x.is_contiguous():
            batch, channels, h, w = x.shape
            hidden = channels // 2
            layout = torch.channels_last if channels_last else torch.contiguous_format
            out = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype, memory_format=layout)
            half_step = hidden if channels_last else hidden * h * w
            block = 512
            _gate_kernel[(triton.cdiv(out.numel(), block),)](
                x, out, out.numel(), half_step, block,
            )
            return out

    a, b = x.chunk(2, dim=1)
    return F.gelu(a) * b


class FusedGateFeedForward(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.project_in = original.project_in
        self.dwconv = original.dwconv
        self.project_out = original.project_out

    def forward(self, x):
        return self.project_out(fused_gate(self.dwconv(self.project_in(x))))


def build_optimized(original_model):
    for module in tuple(original_model.modules()):
        if type(module).__name__ == 'TransformerBlock':
            module.ffn = FusedGateFeedForward(module.ffn)
    return original_model
