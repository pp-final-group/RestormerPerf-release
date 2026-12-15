"""Fully-enabled variants on top of HANDOFF-2's final version (B-loop + block-diagonal MDTA).

HANDOFF-2 left two things undecided: Tier 2 (resfuse, qkfold; positive only in the reverse order,
"confirm B-loop + MDTA + qkfold + resfuse in one paired forward/reverse batch", §4A.8 / overview 5)
and the paper Methodology, which describes all four modules enabled at once (Hybrid+M1, B-loop
GDFN, block-diagonal + depthwise-norm MDTA, residual projection fusion). No existing adapter
combined them: b_extra's resfuse is built on B (not B-loop) and DwNormMDTA has no core().
This file only composes existing modules; no new kernel, no weight change.

  build_best_resfuse          B-loop + block-diagonal MDTA            + residual fusion
  build_best_qkfold           B-loop + block-diagonal MDTA (qkfold)                       (no residual fusion)
  build_best_qkfold_resfuse   B-loop + block-diagonal MDTA (qkfold)   + residual fusion   (HANDOFF-2 recommendation)
  build_all                   B-loop + depthwise-norm MDTA            + residual fusion   (paper Methodology, all modules)
  build_uncompiled(original, mdta=..., resfuse=...)   for tests

CPU FP32 check against the official model: tests/test_full_system.py.
"""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
_spec = spec_from_file_location("_restormer_full_system_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(_spec)
# Register before executing: Dynamo re-imports, by module name, the globals that traced
# forward methods reach through this module.
sys.modules.setdefault(_spec.name, reproduction)
reproduction = sys.modules[_spec.name]
if not hasattr(reproduction, "load_module"):
    _spec.loader.exec_module(reproduction)

# Same registered names as each module's own _adapter()/_prepare(), so the classes they install
# are the ones recognised here.
loop = reproduction.load_module("_restormer_gdfn_dwgate_rows_loop", HERE / "gdfn_dwgate_rows_loop.py")
dn = reproduction.load_module("_restormer_mdta_dwnorm", HERE / "mdta_dwnorm.py")
bd = reproduction.load_module("_restormer_mdta_blockdiag", HERE / "mdta_blockdiag.py")


def _adapter():
    return reproduction.load_module("_restormer_full_system", Path(__file__))


# ------------------------------------------------------------------ cores (everything except project_out)
def project_add(residual, h, conv):
    """residual + conv1x1(h) as ONE GEMM: addmm(residual_flat, h_flat, W^T) (+ bias). Same as b_extra."""
    b, c_in, hh, ww = h.shape
    c_out = conv.out_channels
    weight = conv.weight.view(c_out, c_in)
    h_flat = h.permute(0, 2, 3, 1).reshape(-1, c_in)
    r_flat = residual.permute(0, 2, 3, 1).reshape(-1, c_out)
    out = torch.addmm(r_flat, h_flat, weight.t())
    if conv.bias is not None:
        out = out + conv.bias
    return out.view(b, hh, ww, c_out).permute(0, 3, 1, 2)


def dwnorm_core(attn, x):
    """mdta_dwnorm.DwNormMDTA.forward without project_out (same ops, same order)."""
    b, c, h, w = x.shape
    heads = attn.num_heads
    ch = c // heads
    n = h * w
    qkv, sumsq = dn.dw3x3_sumsq(attn.qkv(x), attn.qkv_dwconv, 2 * c, table=attn.table)
    qkv = qkv.permute(0, 2, 3, 1).reshape(b, n, 3 * c)
    q, k, v = qkv[..., :c], qkv[..., c:2 * c], qkv[..., 2 * c:]
    norms = sumsq.sqrt().clamp_min(dn.EPS)
    if b == 1:
        gram = dn._mm_fp32_out(q[0].t(), k[0]).unsqueeze(0)
    else:
        gram = torch.stack([dn._mm_fp32_out(q[i].t(), k[i]) for i in range(b)])
    gram = gram / (norms[:, :c, None] * norms[:, None, c:])
    blocks = torch.diagonal(gram.view(b, heads, ch, heads, ch), dim1=1, dim2=3).permute(0, 3, 1, 2)
    a = (blocks * attn.temperature).softmax(dim=-1).to(v.dtype)
    a_bd = torch.einsum("bgij,gk->bgikj", a, attn.eye.to(a.dtype)).reshape(b, c, c)
    if b == 1:
        out = torch.mm(v[0], a_bd[0].t()).unsqueeze(0)
    else:
        out = torch.bmm(v, a_bd.transpose(1, 2))
    return out.view(b, h, w, c).permute(0, 3, 1, 2)


def attention_core(attn, x):
    if type(attn).__name__ == "DwNormMDTA":
        return dwnorm_core(attn, x)
    if hasattr(attn, "core"):                     # BlockDiagMDTA (fold_qk_norm on or off)
        return attn.core(x)
    raise TypeError(f"unsupported attention module {type(attn).__name__}")


def ffn_core(ffn, x):
    """gdfn_dwgate_rows_loop.RowsLoopFeedForward.forward without project_out."""
    h = ffn.project_in(x)
    if (h.is_cuda and not torch.is_grad_enabled() and h.dtype in (torch.float16, torch.float32)
            and h.is_contiguous(memory_format=torch.channels_last) and ffn.dwconv.weight.is_contiguous()):
        _, channels, hh, ww = h.shape
        return loop.dwgate_rows_loop(h, ffn.dwconv.weight, ffn.table.get((channels // 2, hh, ww), loop.DEFAULT_CONFIG))
    return loop.rows.depthwise.depthwise_gate(h, ffn.dwconv)


class ResidualFusedBlock(nn.Module):
    """TransformerBlock with both project_out 1x1 convs fused into the residual add."""

    def __init__(self, block):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.ffn = block.norm1, block.attn, block.norm2, block.ffn

    def forward(self, x):
        x = project_add(x, attention_core(self.attn, self.norm1(x)), self.attn.project_out)
        x = project_add(x, ffn_core(self.ffn, self.norm2(x)), self.ffn.project_out)
        return x


# ------------------------------------------------------------------ installers
def install_resfuse(model):
    cls = _adapter().ResidualFusedBlock   # class from the sys.modules-registered copy
    n = 0

    def swap(parent):
        nonlocal n
        for name, child in list(parent.named_children()):
            if type(child).__name__ == "TransformerBlock":
                if type(child.ffn).__name__ != "RowsLoopFeedForward":
                    raise TypeError(f"expected RowsLoopFeedForward, got {type(child.ffn).__name__}")
                setattr(parent, name, cls(child))
                n += 1
            else:
                swap(child)
    swap(model)
    if n != 44:
        raise ValueError(f"resfuse: expected 44 TransformerBlocks, got {n}")
    return model


def prepare(original, mdta="blockdiag", resfuse=True):
    """mdta: 'blockdiag' | 'qkfold' | 'dwnorm'."""
    model = loop._prepare(original)               # Hybrid + M1 + B-loop GDFN (+ per-GPU tile table)
    if mdta == "dwnorm":
        dn.install_dwnorm(model)
    elif mdta in ("blockdiag", "qkfold"):
        bd.install_mdta(model, fold_qk_norm=(mdta == "qkfold"))
    else:
        raise ValueError(f"unknown mdta variant {mdta!r}")
    if resfuse:
        install_resfuse(model)
    return model


def build_uncompiled(original, mdta="blockdiag", resfuse=True):
    return prepare(original, mdta=mdta, resfuse=resfuse)


def build_best_resfuse(original):
    return torch.compile(prepare(original, mdta="blockdiag"), dynamic=False)


def build_best_qkfold_resfuse(original):
    return torch.compile(prepare(original, mdta="qkfold"), dynamic=False)


def build_all(original):
    return torch.compile(prepare(original, mdta="dwnorm"), dynamic=False)


def build_best_qkfold(original):
    return torch.compile(prepare(original, mdta="qkfold", resfuse=False), dynamic=False)
