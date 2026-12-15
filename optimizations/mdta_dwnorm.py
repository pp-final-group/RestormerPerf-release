"""MDTA qkv depthwise 3x3 + Q/K norms in one Triton kernel, on top of block-diagonal MDTA.

After block-diagonal MDTA (``mdta_blockdiag.py``) the remaining MDTA cost outside the GEMMs is
(T4 512², profile 20261123-0652, B + MDTA): qkv depthwise 3x3 (cuDNN) ~34 ms/forward and the Q/K
L2 normalisation ~24 ms/forward, which reads q and k again and writes normalised copies.

This file replaces both:

1. ``_dw3x3_rows_sumsq``: row-sliding depthwise 3x3 over the 3C qkv channels in dense NHWC (same
   scheme as B's GDFN kernel: each program owns ROWS x COLS x CH outputs and slides down ROWS + 2
   input rows, so each input row is loaded once per column shift). While storing each finished
   output row it also accumulates, per channel, the sum of squares of the *stored* (rounded) values.
   Per-program partial sums go to a small FP32 buffer (deterministic, no atomics) and are summed in
   PyTorch, giving |q|^2 and |k|^2 per channel without another pass over q and k.
2. ``DwNormMDTA``: block-diagonal MDTA whose Gram GEMM uses the un-normalised q, k with FP32 output
   and divides by max(|q|, eps) * max(|k|, eps) afterwards (eps = 1e-12, as F.normalize). This is
   mathematically the official normalise-then-multiply; normalised q, k are never materialised.

Not bitwise identical to cuDNN / the official forward (depthwise and GEMM summation order and the
point where normalisation is applied differ): measure FP32 fidelity like every other candidate.
CPU / unsupported inputs fall back to F.conv2d + PyTorch sums (same math).

Tile config, per GPU: ``mdta_dw_configs/<gpu name>.json`` maps ``"c3,height,width"`` to
``[ROWS, COLS, CH, num_warps]`` (written by ``tools/mdta_dw_sweep.py``). Shapes not in the table,
or no table, use (16, 8, 64, 8) for H*W >= 256*256 and (8, 8, 64, 4) below (the shapes B's T4 sweep
chose for its GDFN kernel). ``MDTA_DW_CONFIG="ROWS,COLS,CH,WARPS"`` overrides everything.

Adapters (Hybrid + M1 + Triton GDFN, Inductor default):
  build_rows_mdta_dwnorm        B      + this MDTA
  build_rows_loop_mdta_dwnorm   B-loop + this MDTA
"""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re

import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
_spec = spec_from_file_location("_restormer_mdta_dwnorm_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(_spec)
import sys  # noqa: E402
sys.modules.setdefault(_spec.name, reproduction)
reproduction = sys.modules[_spec.name]
if not hasattr(reproduction, "load_module"):
    _spec.loader.exec_module(reproduction)

EPS = 1e-12
CONFIG_DIR = HERE / "mdta_dw_configs"


def gpu_config_path(device=None):
    name = re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name(device).lower()).strip("_")
    return CONFIG_DIR / f"{name}.json"


def load_table():
    if not torch.cuda.is_available():
        return {}
    path = gpu_config_path()
    if not path.is_file():
        print(f"[mdta_dwnorm] no tile table {path.name}; using default tiles", flush=True)
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    print(f"[mdta_dwnorm] tile table {path.name} ({len(raw['configs'])} shapes)", flush=True)
    return {tuple(int(v) for v in k.split(",")): tuple(int(v) for v in c) for k, c in raw["configs"].items()}


@triton.jit
def _dw3x3_rows_sumsq(
    x, weight, bias, out, partial, channels, n_norm, height, width,
    ROWS: tl.constexpr, COLS: tl.constexpr, CH: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    n_col_tiles = tl.cdiv(width, COLS)
    n_tiles = tl.cdiv(height, ROWS) * n_col_tiles
    row0 = (pid_s // n_col_tiles) * ROWS
    col0 = (pid_s % n_col_tiles) * COLS
    cols = col0 + tl.arange(0, COLS)[:, None]
    ch1 = pid_c * CH + tl.arange(0, CH)
    ch = ch1[None, :]
    ch_ok = ch < channels
    m_l = (cols >= 1) & (cols - 1 < width) & ch_ok
    m_c = (cols < width) & ch_ok
    m_r = (cols + 1 < width) & ch_ok

    x_img = x + pid_b * height * width * channels
    o_img = out + pid_b * height * width * channels

    wp = weight + ch * 9
    w0 = tl.load(wp + 0, ch_ok, other=0).to(tl.float32)
    w1 = tl.load(wp + 1, ch_ok, other=0).to(tl.float32)
    w2 = tl.load(wp + 2, ch_ok, other=0).to(tl.float32)
    w3 = tl.load(wp + 3, ch_ok, other=0).to(tl.float32)
    w4 = tl.load(wp + 4, ch_ok, other=0).to(tl.float32)
    w5 = tl.load(wp + 5, ch_ok, other=0).to(tl.float32)
    w6 = tl.load(wp + 6, ch_ok, other=0).to(tl.float32)
    w7 = tl.load(wp + 7, ch_ok, other=0).to(tl.float32)
    w8 = tl.load(wp + 8, ch_ok, other=0).to(tl.float32)
    if HAS_BIAS:
        bv = tl.load(bias + ch, ch_ok, other=0).to(tl.float32)

    zero = tl.zeros((COLS, CH), dtype=tl.float32)
    sumsq = tl.zeros((CH,), dtype=tl.float32)
    am = zero   # output row r - 1
    as_ = zero  # output row r
    ap = zero   # output row r + 1
    for it in tl.static_range(0, ROWS + 2):
        r = row0 - 1 + it
        row_ok = (r >= 0) & (r < height)
        off = (r * width + cols) * channels + ch
        xl = tl.load(x_img + off - channels, m_l & row_ok, other=0).to(tl.float32)
        xc = tl.load(x_img + off, m_c & row_ok, other=0).to(tl.float32)
        xr = tl.load(x_img + off + channels, m_r & row_ok, other=0).to(tl.float32)
        if it >= 2:
            # Output row r - 1 receives its last taps (dy = +1) and is complete.
            am = tl.fma(xl, w6, am)
            am = tl.fma(xc, w7, am)
            am = tl.fma(xr, w8, am)
            o = r - 1
            if HAS_BIAS:
                am = am + bv
            yv = am.to(out.dtype.element_ty)
            m_o = m_c & (o < height)
            tl.store(o_img + (o * width + cols) * channels + ch, yv, m_o)
            yf = tl.where(m_o, yv.to(tl.float32), 0.0)
            sumsq += tl.sum(yf * yf, axis=0)
        if it >= 1:
            if it <= ROWS:
                as_ = tl.fma(xl, w3, as_)
                as_ = tl.fma(xc, w4, as_)
                as_ = tl.fma(xr, w5, as_)
        if it < ROWS:
            ap = tl.fma(xl, w0, zero)
            ap = tl.fma(xc, w1, ap)
            ap = tl.fma(xr, w2, ap)
        am = as_
        as_ = ap
    p_off = (pid_b * n_tiles + pid_s) * n_norm + ch1
    tl.store(partial + p_off, sumsq, ch1 < n_norm)


def _config(h, w):
    env = os.environ.get("MDTA_DW_CONFIG")
    if env:
        return tuple(int(v) for v in env.split(","))
    return (16, 8, 64, 8) if h * w >= 256 * 256 else (8, 8, 64, 4)


def dw3x3_sumsq(x, conv, n_norm, config=None, table=None):
    """x: (B, C3, H, W). Returns (depthwise 3x3 output like ``conv(x)``, FP32 sum of squares over
    pixels of its first ``n_norm`` channels, shape (B, n_norm))."""
    fast = (x.is_cuda or os.environ.get("TRITON_INTERPRET")) and not torch.is_grad_enabled() \
        and x.dtype in (torch.float16, torch.float32) \
        and x.is_contiguous(memory_format=torch.channels_last) and conv.weight.is_contiguous()
    if not fast:
        y = conv(x)
        return y, y[:, :n_norm].float().square().sum(dim=(2, 3))
    batch, channels, h, w = x.shape
    if config is None and table and not os.environ.get("MDTA_DW_CONFIG"):
        config = table.get((channels, h, w))
    rows, cols, chb, warps = config or _config(h, w)
    out = torch.empty_like(x, memory_format=torch.channels_last)
    n_tiles = triton.cdiv(h, rows) * triton.cdiv(w, cols)
    partial = torch.empty((batch, n_tiles, n_norm), device=x.device, dtype=torch.float32)
    bias = conv.bias if conv.bias is not None else conv.weight
    grid = (n_tiles, triton.cdiv(channels, chb), batch)
    if warps == 4:
        _dw3x3_rows_sumsq[grid](x, conv.weight, bias, out, partial, channels, n_norm, h, w,
                                rows, cols, chb, conv.bias is not None)
    else:
        _dw3x3_rows_sumsq[grid](x, conv.weight, bias, out, partial, channels, n_norm, h, w,
                                rows, cols, chb, conv.bias is not None, num_warps=warps)
    return out, partial.sum(dim=1)


def _mm_fp32_out(a, b):
    if a.dtype == torch.float32:
        return torch.mm(a, b)
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return torch.mm(a.float(), b.float())


class DwNormMDTA(nn.Module):
    def __init__(self, original, table=None):
        super().__init__()
        self.table = table or {}
        self.num_heads = original.num_heads
        self.qkv = original.qkv
        self.qkv_dwconv = original.qkv_dwconv
        self.project_out = original.project_out
        self.temperature = original.temperature
        self.register_buffer("eye", torch.eye(self.num_heads, dtype=original.temperature.dtype,
                                              device=original.temperature.device), persistent=False)

    def forward(self, x):
        b, c, h, w = x.shape
        heads = self.num_heads
        ch = c // heads
        n = h * w
        qkv, sumsq = dw3x3_sumsq(self.qkv(x), self.qkv_dwconv, 2 * c, table=self.table)
        qkv = qkv.permute(0, 2, 3, 1).reshape(b, n, 3 * c)          # view when channels-last
        q, k, v = qkv[..., :c], qkv[..., c:2 * c], qkv[..., 2 * c:]
        norms = sumsq.sqrt().clamp_min(EPS)                           # (b, 2c) FP32, as F.normalize
        if b == 1:
            gram = _mm_fp32_out(q[0].t(), k[0]).unsqueeze(0)
        else:
            gram = torch.stack([_mm_fp32_out(q[i].t(), k[i]) for i in range(b)])
        gram = gram / (norms[:, :c, None] * norms[:, None, c:])
        blocks = torch.diagonal(gram.view(b, heads, ch, heads, ch), dim1=1, dim2=3).permute(0, 3, 1, 2)
        attn = (blocks * self.temperature).softmax(dim=-1).to(v.dtype)
        a_bd = torch.einsum("bgij,gk->bgikj", attn, self.eye.to(attn.dtype)).reshape(b, c, c)
        if b == 1:
            out = torch.mm(v[0], a_bd[0].t()).unsqueeze(0)
        else:
            out = torch.bmm(v, a_bd.transpose(1, 2))
        return self.project_out(out.view(b, h, w, c).permute(0, 3, 1, 2))


def install_dwnorm(model):
    adapter = _adapter()
    cls = adapter.DwNormMDTA   # class from the sys.modules-registered copy (Dynamo re-imports by name)
    table = adapter.load_table()
    replaced = 0
    for block in model.modules():
        if type(block).__name__ == "TransformerBlock":
            attn = block.attn
            if type(attn).__name__ != "Attention" or attn.qkv.kernel_size != (1, 1) \
                    or attn.qkv_dwconv.kernel_size != (3, 3) or attn.qkv_dwconv.groups != attn.qkv_dwconv.in_channels:
                raise ValueError(f"Unexpected attention module {type(attn).__name__}")
            block.attn = cls(attn, table)
            replaced += 1
    if replaced != 44:
        raise ValueError(f"Expected 44 MDTA blocks, replaced {replaced}")
    return model


def _adapter():
    return reproduction.load_module("_restormer_mdta_dwnorm", Path(__file__))


def _with_rows(original, module_file):
    rows = reproduction.load_module(f"_restormer_{Path(module_file).stem}_for_dwnorm", HERE / module_file)
    return install_dwnorm(rows._prepare(original))


def build_rows_mdta_dwnorm(original):
    return torch.compile(_with_rows(original, "gdfn_dwgate_rows.py"), dynamic=False)


def build_rows_loop_mdta_dwnorm(original):
    return torch.compile(_with_rows(original, "gdfn_dwgate_rows_loop.py"), dynamic=False)


def build_rows_mdta_dwnorm_uncompiled(original):
    return _with_rows(original, "gdfn_dwgate_rows.py")
