"""Follow-up candidates on top of B for the hotspots HANDOFF-0/1 left untreated.

HANDOFF-1 §4 (T4, after B): 1x1 conv ~33.6 % of GPU time, LayerNorm + neighbours ~9.4 %,
Q/K normalize + neighbours ~7.2 %; HANDOFF-0 (5060 Ti): 1x1 conv 356 launches ~74 ms at 512².
Each adapter below changes one thing relative to B (Hybrid + M1 + row-sliding Triton GDFN,
Inductor default) and keeps every weight unchanged.

  build_rows_linear1x1   B; every 1x1 conv inside the 44 TransformerBlocks runs as F.linear on the
                         NHWC view (the teammate's M2 idea re-tested on B, without its other changes)
  build_rows_resfuse     B; attention and FFN project_out fused with the residual add:
                         x = addmm(x, h, W^T) -- the residual becomes the GEMM's C input, so the
                         separate add kernel and one full read/write of x disappear
  build_rows_mdta_resfuse  B + block-diagonal MDTA + residual fusion
  build_rows_mdta_qkfold   B + block-diagonal MDTA with L2-normalise folded into the Gram GEMM
                         (FP32 Gram output; q and k are never rewritten normalised)
  build_rows_mdta_qkfold_resfuse  all of the above

CPU FP32 check against the official model: tests/test_b_extra.py.
"""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = spec_from_file_location("_restormer_b_extra_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(_spec)
# Register before executing: Dynamo re-imports, by module name, the globals that traced
# forward methods reach through this module (else ModuleNotFoundError at compile time).
sys.modules.setdefault(_spec.name, reproduction)
reproduction = sys.modules[_spec.name]
if not hasattr(reproduction, "load_module"):
    _spec.loader.exec_module(reproduction)


def _rows():
    return reproduction.load_module("_restormer_gdfn_dwgate_rows_for_extra", HERE / "gdfn_dwgate_rows.py")


def _mdta():
    return reproduction.load_module("_restormer_mdta_blockdiag_for_extra", HERE / "mdta_blockdiag.py")


def _adapter():
    return reproduction.load_module("_restormer_b_extra", Path(__file__))


# ------------------------------------------------------------------ helpers
def conv1x1_nhwc(x, conv):
    """1x1 conv as F.linear on the NHWC view (a view, not a copy, when x is channels-last)."""
    b, c, h, w = x.shape
    weight = conv.weight.view(conv.out_channels, c)
    y = F.linear(x.permute(0, 2, 3, 1), weight, conv.bias)
    return y.permute(0, 3, 1, 2)


def project_add(residual, h, conv):
    """residual + conv1x1(h) as ONE GEMM: addmm(residual_flat, h_flat, W^T)."""
    b, c_in, hh, ww = h.shape
    c_out = conv.out_channels
    weight = conv.weight.view(c_out, c_in)
    h_flat = h.permute(0, 2, 3, 1).reshape(-1, c_in)
    r_flat = residual.permute(0, 2, 3, 1).reshape(-1, c_out)
    out = torch.addmm(r_flat, h_flat, weight.t())
    if conv.bias is not None:
        out = out + conv.bias
    return out.view(b, hh, ww, c_out).permute(0, 3, 1, 2)


def official_attention_core(attn, x):
    """Official Restormer Attention.forward without project_out (same ops, same order)."""
    b, c, h, w = x.shape
    heads = attn.num_heads
    qkv = attn.qkv_dwconv(attn.qkv(x))
    q, k, v = qkv.chunk(3, dim=1)
    q = q.reshape(b, heads, c // heads, h * w)
    k = k.reshape(b, heads, c // heads, h * w)
    v = v.reshape(b, heads, c // heads, h * w)
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    a = ((q @ k.transpose(-2, -1)) * attn.temperature).softmax(dim=-1)
    return (a @ v).reshape(b, c, h, w)


def attention_core(attn, x):
    if hasattr(attn, "core"):                     # BlockDiagMDTA
        return attn.core(x)
    return official_attention_core(attn, x)


def ffn_core(ffn, x):
    """B's GDFN without project_out: project_in -> Triton dwconv+GELU+gate (CUDA) or fallback."""
    rows = _rows()
    h = ffn.project_in(x)
    if (h.is_cuda and not torch.is_grad_enabled() and h.dtype in (torch.float16, torch.float32)
            and h.is_contiguous(memory_format=torch.channels_last) and ffn.dwconv.weight.is_contiguous()):
        _, channels, hh, ww = h.shape
        return rows.dwgate_rows(h, ffn.dwconv.weight, ffn.table.get((channels // 2, hh, ww), rows.DEFAULT_CONFIG))
    return rows.depthwise.depthwise_gate(h, ffn.dwconv)


# ------------------------------------------------------------------ modules
class Linear1x1Attention(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, x):
        a = self.attn
        b, c, h, w = x.shape
        heads = a.num_heads
        qkv = a.qkv_dwconv(conv1x1_nhwc(x, a.qkv))
        q, k, v = qkv.chunk(3, dim=1)
        q = F.normalize(q.reshape(b, heads, c // heads, h * w), dim=-1)
        k = F.normalize(k.reshape(b, heads, c // heads, h * w), dim=-1)
        v = v.reshape(b, heads, c // heads, h * w)
        out = (((q @ k.transpose(-2, -1)) * a.temperature).softmax(dim=-1) @ v).reshape(b, c, h, w)
        return conv1x1_nhwc(out, a.project_out)


class Linear1x1FeedForward(nn.Module):
    def __init__(self, ffn):
        super().__init__()
        self.ffn = ffn

    def forward(self, x):
        f = self.ffn
        rows = _rows()
        h = conv1x1_nhwc(x, f.project_in)
        if (h.is_cuda and not torch.is_grad_enabled() and h.dtype in (torch.float16, torch.float32)
                and h.is_contiguous(memory_format=torch.channels_last) and f.dwconv.weight.is_contiguous()):
            _, channels, hh, ww = h.shape
            g = rows.dwgate_rows(h, f.dwconv.weight, f.table.get((channels // 2, hh, ww), rows.DEFAULT_CONFIG))
        else:
            g = rows.depthwise.depthwise_gate(h, f.dwconv)
        return conv1x1_nhwc(g, f.project_out)


class ResidualFusedBlock(nn.Module):
    """TransformerBlock with both project_out convolutions fused into the residual add."""

    def __init__(self, block):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.ffn = block.norm1, block.attn, block.norm2, block.ffn

    def forward(self, x):
        x = project_add(x, attention_core(self.attn, self.norm1(x)), self.attn.project_out)
        x = project_add(x, ffn_core(self.ffn, self.norm2(x)), self.ffn.project_out)
        return x


# ------------------------------------------------------------------ installers
def _blocks(model):
    return [m for m in model.modules() if type(m).__name__ == "TransformerBlock"]


def _check44(n, what):
    if n != 44:
        raise ValueError(f"{what}: expected 44 TransformerBlocks, got {n}")


def install_linear1x1(model):
    # Classes from the sys.modules-registered copy (as install_resfuse does): evaluate.py loads this
    # file as an unregistered module, and Dynamo re-imports forward globals by module name.
    adapter = _adapter()
    blocks = _blocks(model)
    _check44(len(blocks), "linear1x1")
    for blk in blocks:
        blk.attn = adapter.Linear1x1Attention(blk.attn)
        blk.ffn = adapter.Linear1x1FeedForward(blk.ffn)
    return model


def install_resfuse(model):
    adapter = _adapter()
    n = 0

    def swap(parent):
        nonlocal n
        for name, child in list(parent.named_children()):
            if type(child).__name__ == "TransformerBlock":
                setattr(parent, name, adapter.ResidualFusedBlock(child))
                n += 1
            else:
                swap(child)
    swap(model)
    _check44(n, "resfuse")
    return model


def prepare(original, linear1x1=False, mdta=False, qkfold=False, resfuse=False):
    model = _rows()._prepare(original)             # B: Hybrid + M1 + Triton GDFN (+ tile table)
    if mdta or qkfold:
        _mdta().install_mdta(model, fold_qk_norm=qkfold)
    if linear1x1:
        if mdta or resfuse:
            raise ValueError("linear1x1 is a standalone ablation")
        install_linear1x1(model)
    if resfuse:
        install_resfuse(model)
    return model


def _compiled(model):
    return torch.compile(model, dynamic=False)


def build_rows_linear1x1(original):
    return _compiled(prepare(original, linear1x1=True))


def build_rows_resfuse(original):
    return _compiled(prepare(original, resfuse=True))


def build_rows_mdta_resfuse(original):
    return _compiled(prepare(original, mdta=True, resfuse=True))


def build_rows_mdta_qkfold(original):
    return _compiled(prepare(original, qkfold=True))


def build_rows_mdta_qkfold_resfuse(original):
    return _compiled(prepare(original, qkfold=True, resfuse=True))
