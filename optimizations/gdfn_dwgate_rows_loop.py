"""B-loop: same row-sliding GDFN kernel as ``gdfn_dwgate_rows`` but with a runtime loop.

HANDOFF-1 open item 3: B fully unrolls ROWS + 2 iterations with ``tl.static_range``,
which made first-forward compile 30-55 s slower on T4. Here only the boundary
iterations are unrolled (prologue it = 0, 1 and epilogue it = ROWS, ROWS + 1);
the steady state it = 2 .. ROWS - 1 is a ``tl.range`` loop, so the generated code
no longer grows with ROWS.

Every output still receives its 9 taps in k = 0..8 order through ``tl.fma`` from
0, with the same conv / GELU rounding points, so outputs are expected to be
bitwise identical to B (and to the teammate kernel). Verified on the Triton CPU
interpreter in this repo (tests/test_gdfn_dwgate_rows_loop.py) and must be
re-verified on GPU with ``python tools/gdfn_open_items.py check``.

Uses the same per-GPU tile table as B (``gdfn_rows_configs/<gpu>.json``).
Requires ROWS >= 2.
"""
from pathlib import Path

import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

HERE = Path(__file__).resolve().parent
_spec_path = HERE / "teammate_reproduction.py"
from importlib.util import module_from_spec, spec_from_file_location
_spec = spec_from_file_location("_restormer_dwgate_rows_loop_reproduction", _spec_path)
reproduction = module_from_spec(_spec)
_spec.loader.exec_module(reproduction)
rows = reproduction.load_module("_restormer_gdfn_dwgate_rows_for_loop", HERE / "gdfn_dwgate_rows.py")
DEFAULT_CONFIG = rows.DEFAULT_CONFIG


@triton.jit
def _row(x_img, r, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden):
    row_ok = (r >= 0) & (r < height)
    off = (r * width + cols) * in_stride + ch
    xa_l = tl.load(x_img + off - in_stride, m_l & row_ok, other=0).to(tl.float32)
    xa_c = tl.load(x_img + off, m_c & row_ok, other=0).to(tl.float32)
    xa_r = tl.load(x_img + off + in_stride, m_r & row_ok, other=0).to(tl.float32)
    xb_l = tl.load(x_img + off - in_stride + hidden, m_l & row_ok, other=0).to(tl.float32)
    xb_c = tl.load(x_img + off + hidden, m_c & row_ok, other=0).to(tl.float32)
    xb_r = tl.load(x_img + off + in_stride + hidden, m_r & row_ok, other=0).to(tl.float32)
    return xa_l, xa_c, xa_r, xb_l, xb_c, xb_r


@triton.jit
def _taps(xl, xc, xr, w0, w1, w2, acc):
    acc = tl.fma(xl, w0, acc)
    acc = tl.fma(xc, w1, acc)
    acc = tl.fma(xr, w2, acc)
    return acc


@triton.jit
def _finish_store(o_img, o, height, width, cols, ch, m_c, hidden, am, bm):
    av = am.to(o_img.dtype.element_ty).to(tl.float32)
    bv = bm.to(o_img.dtype.element_ty).to(tl.float32)
    gelu = (av * 0.5) * (1.0 + libdevice.erf(av * 0.7071067811865476))
    gelu = gelu.to(o_img.dtype.element_ty).to(tl.float32)
    tl.store(o_img + (o * width + cols) * hidden + ch, gelu * bv, m_c & (o < height))


@triton.jit
def _dwgate_rows_loop(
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

    # it = 0: input row row0 - 1 -> first taps of output row row0.
    xa_l, xa_c, xa_r, xb_l, xb_c, xb_r = _row(x_img, row0 - 1, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden)
    as_ = _taps(xa_l, xa_c, xa_r, a0, a1, a2, zero)
    bs = _taps(xb_l, xb_c, xb_r, b0, b1, b2, zero)
    # it = 1: input row row0 -> middle taps of output row row0, first taps of row0 + 1.
    xa_l, xa_c, xa_r, xb_l, xb_c, xb_r = _row(x_img, row0, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden)
    am = _taps(xa_l, xa_c, xa_r, a3, a4, a5, as_)
    bm = _taps(xb_l, xb_c, xb_r, b3, b4, b5, bs)
    as_ = _taps(xa_l, xa_c, xa_r, a0, a1, a2, zero)
    bs = _taps(xb_l, xb_c, xb_r, b0, b1, b2, zero)
    # Steady state it = 2 .. ROWS - 1 (runtime loop). Invariant at loop entry:
    # am/bm = output row r - 1 (needs dy=+1 taps), as_/bs = output row r (needs dy=0, +1).
    for it in tl.range(2, ROWS):
        r = row0 - 1 + it
        xa_l, xa_c, xa_r, xb_l, xb_c, xb_r = _row(x_img, r, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden)
        am = _taps(xa_l, xa_c, xa_r, a6, a7, a8, am)
        bm = _taps(xb_l, xb_c, xb_r, b6, b7, b8, bm)
        _finish_store(o_img, r - 1, height, width, cols, ch, m_c, hidden, am, bm)
        am = _taps(xa_l, xa_c, xa_r, a3, a4, a5, as_)
        bm = _taps(xb_l, xb_c, xb_r, b3, b4, b5, bs)
        as_ = _taps(xa_l, xa_c, xa_r, a0, a1, a2, zero)
        bs = _taps(xb_l, xb_c, xb_r, b0, b1, b2, zero)
    # it = ROWS: finish output row row0 + ROWS - 2, middle taps of row0 + ROWS - 1.
    r = row0 - 1 + ROWS
    xa_l, xa_c, xa_r, xb_l, xb_c, xb_r = _row(x_img, r, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden)
    am = _taps(xa_l, xa_c, xa_r, a6, a7, a8, am)
    bm = _taps(xb_l, xb_c, xb_r, b6, b7, b8, bm)
    _finish_store(o_img, r - 1, height, width, cols, ch, m_c, hidden, am, bm)
    am = _taps(xa_l, xa_c, xa_r, a3, a4, a5, as_)
    bm = _taps(xb_l, xb_c, xb_r, b3, b4, b5, bs)
    # it = ROWS + 1: finish output row row0 + ROWS - 1.
    r = row0 + ROWS
    xa_l, xa_c, xa_r, xb_l, xb_c, xb_r = _row(x_img, r, height, width, cols, ch, m_l, m_c, m_r, in_stride, hidden)
    am = _taps(xa_l, xa_c, xa_r, a6, a7, a8, am)
    bm = _taps(xb_l, xb_c, xb_r, b6, b7, b8, bm)
    _finish_store(o_img, r - 1, height, width, cols, ch, m_c, hidden, am, bm)


def dwgate_rows_loop(x, weight, config):
    """x: dense channels-last (B, 2*hidden, H, W); weight: contiguous (2*hidden, 1, 3, 3)."""
    n_rows, cols, ch, warps = config
    if n_rows < 2:
        raise ValueError("B-loop requires ROWS >= 2")
    batch, channels, h, w = x.shape
    hidden = channels // 2
    out = torch.empty((batch, hidden, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    grid = (triton.cdiv(h, n_rows) * triton.cdiv(w, cols), triton.cdiv(hidden, ch), batch)
    if warps == 4:
        _dwgate_rows_loop[grid](x, weight, out, hidden, h, w, n_rows, cols, ch)
    else:
        _dwgate_rows_loop[grid](x, weight, out, hidden, h, w, n_rows, cols, ch, num_warps=warps)
    return out


class RowsLoopFeedForward(nn.Module):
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
            output = dwgate_rows_loop(x, self.dwconv.weight, self.table.get((channels // 2, h, w), DEFAULT_CONFIG))
        else:
            output = rows.depthwise.depthwise_gate(x, self.dwconv)
        return self.project_out(output)


def _prepare(original):
    adapter = reproduction.load_module("_restormer_gdfn_dwgate_rows_loop", Path(__file__))
    path, table = rows.load_table()
    print(f"[gdfn_dwgate_rows_loop] config file: {path} ({'found' if table else 'missing'}, {len(table)} shapes)", flush=True)
    model = reproduction.hybrid_surgery(original, m1=True)
    rows.install(model, table)   # validates geometry and counts 44 GDFN blocks
    for block in model.modules():
        if type(block).__name__ == "TransformerBlock":
            block.ffn = adapter.RowsLoopFeedForward(block.ffn, table)
    return model


def build_uncompiled(original):
    return _prepare(original)


def build_rows_loop(original):
    return torch.compile(_prepare(original), dynamic=False)
