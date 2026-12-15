"""Row-sliding GDFN depthwise 3x3 + GELU + gate Triton kernel for dense NHWC.

Same math, rounding points and per-output FMA order as ``gdfn_depthwise_gate._depthwise_gate``
(so outputs are expected to be bitwise identical), but organised for fewer
instructions per output:

* Each program owns ROWS output rows x COLS columns x CH hidden channels and
  slides down ROWS + 2 input rows. Every input row is loaded once per column
  shift (dx = -1, 0, +1) and feeds the three output rows it touches, so loads
  per output fall from 9 to 3 * (ROWS + 2) / ROWS per half.
* The 18 depthwise weights per channel are loaded once, before the row loop.
* Boundary masks are per column shift / per row, not recomputed per tap.

Per-output accumulation order stays k = 0..8 (dy = -1, 0, +1; dx = -1, 0, +1),
each ``tl.fma(x, w, acc)`` starting from 0, so the FP32 sums match the original.

Tile configs are per GPU: ``gdfn_rows_configs/<gpu name>.json`` maps
``"hidden,height,width"`` to ``[ROWS, COLS, CH, num_warps]`` (written by the
tile sweep). Missing shapes fall back to DEFAULT_CONFIG. ``GDFN_ROWS_CONFIG``
overrides the file path.
"""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re

import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "gdfn_rows_configs"
DEFAULT_CONFIG = (4, 16, 64, 4)   # ROWS, COLS, CH, num_warps


@triton.jit
def _dwgate_rows(
    x, weight, out, hidden, height, width,
    ROWS: tl.constexpr, COLS: tl.constexpr, CH: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    n_col_tiles = tl.cdiv(width, COLS)
    row0 = (pid_s // n_col_tiles) * ROWS
    col0 = (pid_s % n_col_tiles) * COLS
    cols = col0 + tl.arange(0, COLS)[:, None]
    ch = pid_c * CH + tl.arange(0, CH)[None, :]
    ch_ok = ch < hidden
    m_l = (cols >= 1) & (cols - 1 < width) & ch_ok
    m_c = (cols < width) & ch_ok
    m_r = (cols + 1 < width) & ch_ok

    in_stride = 2 * hidden
    x_img = x + pid_b * height * width * in_stride
    o_img = out + pid_b * height * width * hidden

    wa = weight + ch * 9
    wb = weight + (ch + hidden) * 9
    a0 = tl.load(wa + 0, ch_ok, other=0).to(tl.float32)
    a1 = tl.load(wa + 1, ch_ok, other=0).to(tl.float32)
    a2 = tl.load(wa + 2, ch_ok, other=0).to(tl.float32)
    a3 = tl.load(wa + 3, ch_ok, other=0).to(tl.float32)
    a4 = tl.load(wa + 4, ch_ok, other=0).to(tl.float32)
    a5 = tl.load(wa + 5, ch_ok, other=0).to(tl.float32)
    a6 = tl.load(wa + 6, ch_ok, other=0).to(tl.float32)
    a7 = tl.load(wa + 7, ch_ok, other=0).to(tl.float32)
    a8 = tl.load(wa + 8, ch_ok, other=0).to(tl.float32)
    b0 = tl.load(wb + 0, ch_ok, other=0).to(tl.float32)
    b1 = tl.load(wb + 1, ch_ok, other=0).to(tl.float32)
    b2 = tl.load(wb + 2, ch_ok, other=0).to(tl.float32)
    b3 = tl.load(wb + 3, ch_ok, other=0).to(tl.float32)
    b4 = tl.load(wb + 4, ch_ok, other=0).to(tl.float32)
    b5 = tl.load(wb + 5, ch_ok, other=0).to(tl.float32)
    b6 = tl.load(wb + 6, ch_ok, other=0).to(tl.float32)
    b7 = tl.load(wb + 7, ch_ok, other=0).to(tl.float32)
    b8 = tl.load(wb + 8, ch_ok, other=0).to(tl.float32)

    zero = tl.zeros((COLS, CH), dtype=tl.float32)
    # Accumulators for output rows r - 1 (am/bm), r (as_/bs) and r + 1 (ap/bp),
    # where r is the input row loaded in the current iteration.
    am = zero
    as_ = zero
    ap = zero
    bm = zero
    bs = zero
    bp = zero
    for it in tl.static_range(0, ROWS + 2):
        r = row0 - 1 + it
        row_ok = (r >= 0) & (r < height)
        off = (r * width + cols) * in_stride + ch
        xa_l = tl.load(x_img + off - in_stride, m_l & row_ok, other=0).to(tl.float32)
        xa_c = tl.load(x_img + off, m_c & row_ok, other=0).to(tl.float32)
        xa_r = tl.load(x_img + off + in_stride, m_r & row_ok, other=0).to(tl.float32)
        xb_l = tl.load(x_img + off - in_stride + hidden, m_l & row_ok, other=0).to(tl.float32)
        xb_c = tl.load(x_img + off + hidden, m_c & row_ok, other=0).to(tl.float32)
        xb_r = tl.load(x_img + off + in_stride + hidden, m_r & row_ok, other=0).to(tl.float32)
        if it >= 2:
            # Output row r - 1 receives its last taps (dy = +1: k = 6, 7, 8) and is complete.
            am = tl.fma(xa_l, a6, am)
            am = tl.fma(xa_c, a7, am)
            am = tl.fma(xa_r, a8, am)
            bm = tl.fma(xb_l, b6, bm)
            bm = tl.fma(xb_c, b7, bm)
            bm = tl.fma(xb_r, b8, bm)
            o = r - 1
            av = am.to(out.dtype.element_ty).to(tl.float32)
            bv = bm.to(out.dtype.element_ty).to(tl.float32)
            gelu = (av * 0.5) * (1.0 + libdevice.erf(av * 0.7071067811865476))
            gelu = gelu.to(out.dtype.element_ty).to(tl.float32)
            tl.store(o_img + (o * width + cols) * hidden + ch, gelu * bv, m_c & (o < height))
        if it >= 1:
            if it <= ROWS:
                # Output row r: middle taps (dy = 0: k = 3, 4, 5).
                as_ = tl.fma(xa_l, a3, as_)
                as_ = tl.fma(xa_c, a4, as_)
                as_ = tl.fma(xa_r, a5, as_)
                bs = tl.fma(xb_l, b3, bs)
                bs = tl.fma(xb_c, b4, bs)
                bs = tl.fma(xb_r, b5, bs)
        if it < ROWS:
            # Output row r + 1: first taps (dy = -1: k = 0, 1, 2), starting from zero.
            ap = tl.fma(xa_l, a0, zero)
            ap = tl.fma(xa_c, a1, ap)
            ap = tl.fma(xa_r, a2, ap)
            bp = tl.fma(xb_l, b0, zero)
            bp = tl.fma(xb_c, b1, bp)
            bp = tl.fma(xb_r, b2, bp)
        am = as_
        bm = bs
        as_ = ap
        bs = bp


def dwgate_rows(x, weight, config):
    """x: dense channels-last (B, 2*hidden, H, W); weight: contiguous (2*hidden, 1, 3, 3)."""
    rows, cols, ch, warps = config
    batch, channels, h, w = x.shape
    hidden = channels // 2
    out = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    grid = (triton.cdiv(h, rows) * triton.cdiv(w, cols), triton.cdiv(hidden, ch), batch)
    if warps == 4:   # launch default; avoids the num_warps kwarg path under torch.compile
        _dwgate_rows[grid](x, weight, out, hidden, h, w, rows, cols, ch)
    else:
        _dwgate_rows[grid](x, weight, out, hidden, h, w, rows, cols, ch, num_warps=warps)
    return out


def gpu_config_path(device=None):
    override = os.environ.get("GDFN_ROWS_CONFIG")
    if override:
        return Path(override)
    name = re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name(device).lower()).strip("_")
    return CONFIG_DIR / f"{name}.json"


def load_table(path=None):
    path = Path(path) if path else gpu_config_path()
    if not path.is_file():
        return path, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    table = {tuple(int(v) for v in key.split(",")): tuple(int(v) for v in cfg) for key, cfg in raw["configs"].items()}
    return path, table


HERE_REPRO = HERE / "teammate_reproduction.py"
_spec = spec_from_file_location("_restormer_dwgate_rows_reproduction", HERE_REPRO)
reproduction = module_from_spec(_spec)
_spec.loader.exec_module(reproduction)
depthwise = reproduction.load_module("_restormer_depthwise_gate", HERE / "gdfn_depthwise_gate.py")


class RowsDepthwiseFeedForward(nn.Module):
    def __init__(self, original, table):
        super().__init__()
        self.project_in = original.project_in
        self.dwconv = original.dwconv
        self.project_out = original.project_out
        self.table = table

    def forward(self, x):
        x = self.project_in(x)
        if (x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.float16, torch.float32)
                and x.is_contiguous(memory_format=torch.channels_last) and self.dwconv.weight.is_contiguous()):
            batch, channels, h, w = x.shape
            output = dwgate_rows(x, self.dwconv.weight, self.table.get((channels // 2, h, w), DEFAULT_CONFIG))
        else:
            output = depthwise.depthwise_gate(x, self.dwconv)
        return self.project_out(output)


def install(model, table):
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
        block.ffn = RowsDepthwiseFeedForward(ffn, table)
        fused += 1
    if fused != 44:
        raise ValueError(f"Expected 44 GDFN blocks, fused {fused}")
    return model


def _prepare(original):
    adapter = reproduction.load_module("_restormer_gdfn_dwgate_rows", Path(__file__))
    path, table = adapter.load_table()
    print(f"[gdfn_dwgate_rows] config file: {path} ({'found' if table else 'missing'}, {len(table)} shapes)", flush=True)
    return adapter.install(reproduction.hybrid_surgery(original, m1=True), table)


def build_uncompiled(original):
    """Eager (no torch.compile) variant, only for quick smoke checks."""
    return _prepare(original)


def build_rows(original):
    return torch.compile(_prepare(original), dynamic=False)
