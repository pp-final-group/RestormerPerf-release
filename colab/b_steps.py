"""B: row-sliding GDFN kernel — all Colab steps in one file.

Upload this file to the Colab VM (Files panel -> /content), then in a notebook cell:

    %run -i /content/b_steps.py              # all steps: write files, B2, B3, B4, B5
    %run -i /content/b_steps.py b4 b5        # only some steps

Requirements: current directory is the repo (run the clone cell first, it does os.chdir),
optimization_reference/ is built, and the GPU is idle (not while 15R is running).

Steps
  write  write optimizations/gdfn_dwgate_rows.py (B) and gdfn_fusion_schedule_t4.py (A)
  b2     correctness: B kernel vs teammate kernel, bitwise, many shapes (~1 min)
  b3     tile sweep for B on this GPU, writes optimizations/gdfn_rows_configs/<gpu>.json (~10 min)
  b4     whole model: FP16 Eager vs A vs B, 3 sizes, same protocol as cell 15 (~30 min)
  b5     result table (latest B4 / B4R group)
  b4r    same as b4 but reverse order: B -> A -> Eager (~30 min); run as: b4r b5
  prof   profile A vs B at 256/512: GPU busy fraction + per-category kernel time (~10 min)
  r32    microbenchmark ROWS=32 configs vs the current table (~3 min; probe only)
  cudnn  same batch: B vs B + --cudnn-benchmark (~25 min); run as: cudnn c5
  c5     result table for the cudnn step

Second session (reverse order + diagnostics):  %run -i /content/b_steps.py b4r b5 prof r32
"""
import csv
import datetime
import glob
import json
import os
import pathlib
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location

import torch
import triton

ROWS_SOURCE = r'''"""Row-sliding GDFN depthwise 3x3 + GELU + gate Triton kernel for dense NHWC.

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
'''

A_SOURCE = r'''"""Tesla T4 tile schedule for the GDFN depthwise/GELU/gate Triton kernel.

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
'''

WORKDIR = os.getcwd()
if not os.path.isfile(os.path.join(WORKDIR, 'scripts', 'run_experiment.py')):
    raise SystemExit(f'請先執行 clone 那格（目前資料夾是 {WORKDIR}，不是 repo）')


def load_file(path, name):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def step_write():
    for path, src in (('optimizations/gdfn_dwgate_rows.py', ROWS_SOURCE),
                      ('optimizations/gdfn_fusion_schedule_t4.py', A_SOURCE)):
        pathlib.Path(path).write_text(src, encoding='utf-8')
        print('wrote', path)


def team_out(rows_mod, x, w, p=8, c=64):
    kernel = rows_mod.depthwise._depthwise_gate
    batch, channels, h, wd = x.shape
    hidden = channels // 2
    out = torch.empty((batch, hidden, h, wd), device='cuda', dtype=x.dtype, memory_format=torch.channels_last)
    kernel[(triton.cdiv(batch * h * wd, p), triton.cdiv(hidden, c))](x, w, out, batch * h * wd, hidden, h, wd, True, p, c)
    return out


def step_b2():
    print('\n===== B2. 正確性：B kernel vs 組員 kernel（逐位元） =====')
    rows_mod = load_file('optimizations/gdfn_dwgate_rows.py', '_b2_rows')
    torch.manual_seed(0)
    cases = [(128, 64, 64, 1), (256, 32, 32, 1), (512, 16, 16, 1), (1024, 8, 8, 1),
             (128, 37, 53, 1), (256, 29, 41, 2), (96, 17, 23, 2)]   # 不整除尺寸、batch 2、hidden 非 CH 倍數
    configs = [(2, 8, 32, 2), (4, 16, 64, 4), (8, 32, 64, 4), (16, 8, 32, 8), (4, 8, 128, 4)]
    bad = 0
    with torch.no_grad():
        for dtype in (torch.float16, torch.float32):
            for hidden, h, wd, batch in cases:
                x = torch.randn(batch, 2 * hidden, h, wd, device='cuda', dtype=dtype).contiguous(memory_format=torch.channels_last)
                w = torch.randn(2 * hidden, 1, 3, 3, device='cuda', dtype=dtype)
                ref = team_out(rows_mod, x, w)
                for cfg in configs:
                    y = rows_mod.dwgate_rows(x, w, cfg)
                    if not torch.equal(y, ref):
                        bad += 1
                        print(f'❌ {dtype} hidden={hidden} {h}x{wd} b={batch} cfg={cfg} '
                              f'max|diff|={(y.float() - ref.float()).abs().max().item():.3e}')
    if bad:
        raise SystemExit(f'❌ {bad} 個組合不同 → 停止（不要跑 B3/B4）')
    print('✅ 全部逐位元相同')


FEAT = {128: 48, 256: 96, 512: 192, 1024: 384}
A_TILE = lambda hidden: (32, 64) if FEAT[hidden] <= 96 else (64, 32)       # A 的 T4 tile（組員 kernel）
LAYOUT = lambda S: [(128, S, 4), (256, S // 2, 12), (256, S, 8), (512, S // 4, 12), (1024, S // 8, 8)]


def step_b3():
    print('\n===== B3. Tile 掃描（B kernel） =====')
    rows_mod = load_file('optimizations/gdfn_dwgate_rows.py', '_b3_rows')
    inputs = [256, 512, 1024]
    shapes = sorted({(h, s) for S in inputs for h, s, _ in LAYOUT(S)})
    configs = [(r, c, ch, w) for r in (2, 4, 8) for c in (8, 16, 32) for ch in (32, 64, 128) for w in (2, 4, 8)] \
        + [(16, c, ch, w) for c in (8, 16) for ch in (32, 64) for w in (4, 8)]
    bench = lambda fn: triton.testing.do_bench(fn, warmup=10, rep=50, return_mode='median')
    out_dir = pathlib.Path('optimization_results') / datetime.datetime.now().strftime('%Y%m%d-%H%M') / 't4_gdfn_rows_sweep'
    out_dir.mkdir(parents=True, exist_ok=False)
    rows_out, best = [], {}
    t0 = time.time()
    torch.manual_seed(0)
    with torch.no_grad():
        for hidden, s in shapes:
            x = torch.randn(1, 2 * hidden, s, s, device='cuda', dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            w = torch.randn(2 * hidden, 1, 3, 3, device='cuda', dtype=torch.float16)
            p, c = A_TILE(hidden)
            ref = team_out(rows_mod, x, w, p, c)
            a_ms = bench(lambda: team_out(rows_mod, x, w, p, c))
            res, mism = {}, 0
            for cfg in configs:
                try:
                    y = rows_mod.dwgate_rows(x, w, cfg)
                    if not torch.equal(y, ref):
                        mism += 1
                        continue
                    res[cfg] = bench(lambda: rows_mod.dwgate_rows(x, w, cfg))
                except Exception as e:
                    print(f'  skip {cfg}: {type(e).__name__}')
            top = sorted(res.items(), key=lambda kv: kv[1])
            best[(hidden, s)] = (top[0][0], top[0][1], a_ms)
            mb = 3 * hidden * s * s * 2 / 1e6
            print(f'hidden={hidden:4d} side={s:4d}: A {a_ms:7.3f} ms | B best {top[0][1]:7.3f} ms {top[0][0]} '
                  f'({a_ms / top[0][1]:.2f}x, {mb / top[0][1]:4.0f} GB/s) | 次佳 {top[1][0]} {top[1][1]:.3f} '
                  f'| 不相同 {mism}  [{time.time() - t0:.0f}s]', flush=True)
            rows_out.append(dict(hidden=hidden, side=s, variant='A_teammate_kernel', rows='', cols=p, ch=c, warps=4, ms=a_ms))
            rows_out += [dict(hidden=hidden, side=s, variant='B_rows', rows=k[0], cols=k[1], ch=k[2], warps=k[3], ms=v)
                         for k, v in res.items()]
            del x, w, ref
            torch.cuda.empty_cache()
    with open(out_dir / 'sweep.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)
    print('\n每次 forward 的 GDFN 合計（microbenchmark，ms）')
    print(f'{"input":>6} {"A (T4 tile)":>12} {"B best":>8} {"speedup":>8} {"頻寬下限":>8}')
    for S in inputs:
        a_tot = sum(n * best[(h, s)][2] for h, s, n in LAYOUT(S))
        b_tot = sum(n * best[(h, s)][1] for h, s, n in LAYOUT(S))
        floor = sum(n * 3 * h * s * s * 2 / 1e6 / 320.0 for h, s, n in LAYOUT(S))
        print(f'{S:>5}² {a_tot:12.2f} {b_tot:8.2f} {a_tot / b_tot:7.2f}x {floor:8.2f}')
    cfg_json = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'triton': triton.__version__,
                'source': str(out_dir / 'sweep.csv'), 'format': 'hidden,height,width -> [ROWS, COLS, CH, num_warps]',
                'configs': {f'{h},{s},{s}': list(best[(h, s)][0]) for h, s in shapes}}
    cfg_path = rows_mod.gpu_config_path()
    cfg_path.parent.mkdir(exist_ok=True)
    text = json.dumps(cfg_json, indent=1) + '\n'
    cfg_path.write_text(text)
    (out_dir / cfg_path.name).write_text(text)
    print(f'\nsaved {cfg_path} and {out_dir / cfg_path.name}:\n{text}')


def run_env(cmd, env=None):
    print('$', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=WORKDIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not line.startswith(('  "', '    ', '{', '}', '  }', '  ]')):   # 略過大段 JSON（log 檔有完整內容）
            print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'command failed ({p.returncode}): {cmd[:3]}')


B_ARMS = [
    ('gdfn_b_eager', ['--backend', 'eager']),
    ('gdfn_b_t4tiles', ['--backend', 'custom', '--adapter', 'optimizations/gdfn_fusion_schedule_t4.py:build_t4']),
    ('gdfn_b_rows', ['--backend', 'custom', '--adapter', 'optimizations/gdfn_dwgate_rows.py:build_rows']),
]


def step_b4(reverse=False):
    print('\n===== B4%s. 整模量測：%s =====' % (('R', 'B → A → FP16 Eager（反序）') if reverse else ('', 'FP16 Eager → A → B')))
    if not glob.glob('optimizations/gdfn_rows_configs/*.json'):
        raise SystemExit('找不到 optimizations/gdfn_rows_configs/*.json，請先跑 b3')
    if 'tools/baseline' not in sys.path:
        sys.path.insert(0, 'tools/baseline')
    from common import build_official_model, list_pairs, paired_tensor
    arch, weights = 'basicsr/models/archs/restormer_arch.py', 'optimization_reference/checkpoints/motion_deblurring.pth'
    fresh = lambda: build_official_model(arch, weights, 'motion_deblur').to(device='cuda', dtype=torch.float16).eval()
    a_mod = load_file('optimizations/gdfn_fusion_schedule_t4.py', '_b4_a')
    b_mod = load_file('optimizations/gdfn_dwgate_rows.py', '_b4_b')
    for size in (256, 512):   # smoke（不編譯）：B 與 A 整模輸出應逐位元相同
        pairs = list_pairs(f'optimization_reference/datasets/gopro_{size}')
        x, _, _ = paired_tensor(pairs[0][1], pairs[0][2], torch.float16, 'cuda')
        with torch.inference_mode():
            m = a_mod.build_uncompiled(fresh()); ya = m(x); del m
            m = b_mod.build_uncompiled(fresh()); yb = m(x); del m
        torch.cuda.empty_cache()
        print(f'{size}²: B == A（未編譯）: {torch.equal(ya, yb)}')
        if not torch.equal(ya, yb):
            raise SystemExit('B 與 A 整模輸出不同 → 停止')

    sizes = ['256', '512', '1024']
    common = ['--precision', 'fp16', '--compile-mode', 'default', '--sizes', *sizes,
              '--warmup', '5', '--iters', '20', '--repeats', '2', '--timing-images', '2',
              '--seed', '2026', '--timing-details', '--save-predictions']
    while True:
        group = pathlib.Path('optimization_results') / datetime.datetime.now().strftime('%Y%m%d-%H%M')
        try:
            group.mkdir(parents=True)
            break
        except FileExistsError:
            time.sleep(20)
    audit = group / 'gdfn_b_audit'
    audit.mkdir()
    subprocess.run('sha256sum optimizations/gdfn_dwgate_rows.py optimizations/gdfn_fusion_schedule_t4.py '
                   'optimizations/gdfn_depthwise_gate.py optimizations/gdfn_rows_configs/*.json',
                   shell=True, stdout=open(audit / 'sources.sha256', 'w'), check=True)
    print('B_GROUP =', group)
    subprocess.run([sys.executable, 'scripts/verify_reference.py'], check=True)
    t0 = time.time()
    for name, backend in (B_ARMS[::-1] if reverse else B_ARMS):
        cache = audit / f'{name}_cache'
        for d in ('inductor', 'triton', 'cuda'):
            (cache / d).mkdir(parents=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                   TORCHINDUCTOR_CACHE_DIR=str((cache / 'inductor').resolve()),
                   TRITON_CACHE_DIR=str((cache / 'triton').resolve()),
                   CUDA_CACHE_PATH=str((cache / 'cuda').resolve()))
        print(f'\n========== {name}（已經過 {time.time() - t0:.0f}s） ==========', flush=True)
        run_env([sys.executable, 'scripts/run_experiment.py', '--name', name, *backend,
                 '--group-root', str(group), *common], env)
    run_env([sys.executable, 'tools/baseline/backfill_fp32.py', '--out', str(group / 'gdfn_b_fidelity_audit'),
             *[x for name, _ in B_ARMS for x in ('--run', str(group / name))], '--sizes', *sizes])
    print(f'\n✅ 完成：{group}（{(time.time() - t0) / 60:.1f} 分鐘）')


def step_b5():
    print('\n===== B5. 結果：Eager vs A vs B =====')
    found = sorted(glob.glob('optimization_results/*/gdfn_b_fidelity_audit/summary.csv'))
    if not found:
        raise SystemExit('還沒有 B4 的結果')
    group = pathlib.Path(found[-1]).parent.parent
    rows = list(csv.DictReader(open(found[-1])))
    by = {(r['size'], r['variant']): r for r in rows}
    f = lambda r, k, n=3: f'{float(r[k]):.{n}f}'
    print(f'B_GROUP: {group}   GPU: {torch.cuda.get_device_name(0)}\n')
    print(f'{"size":>5} {"variant":>15} {"GPU med ms":>10} {"p95 ms":>9} {"host ms":>9} {"alloc MiB":>9} {"vs eager":>8} '
          f'{"vs A":>6} {"PSNRvsFP32":>10} {"MaxErr":>8} {"ΔGT u8 dB":>10} {"first fwd s":>11}')
    for size in sorted({k[0] for k in by}, key=int):
        eager = float(by[(size, 'gdfn_b_eager')]['image_median_gpu_ms'])
        a_ms = float(by[(size, 'gdfn_b_t4tiles')]['image_median_gpu_ms'])
        for v, _ in B_ARMS:
            r = by[(size, v)]
            ms = float(r['image_median_gpu_ms'])
            print(f'{size:>5} {v:>15} {ms:10.3f} {f(r,"median_image_gpu_p95_ms"):>9} {f(r,"image_median_wall_amortized_ms"):>9} '
                  f'{f(r,"max_peak_allocated_mib",1):>9} {eager / ms:7.3f}x {a_ms / ms:5.3f}x '
                  f'{f(r,"mean_psnr_vs_fp32_db"):>10} {f(r,"max_abs_error_vs_fp32",4):>8} '
                  f'{float(r["mean_delta_psnr_u8_db_vs_fp32"]):>+10.6f} {f(r,"first_forward_and_compile_s",1):>11}')
    for name, _ in B_ARMS:
        st = group / name / 'status.json'
        print(name, 'status:', json.loads(st.read_text())['status'] if st.exists() else 'missing')
    for p in glob.glob('optimizations/gdfn_rows_configs/*.json'):
        print(f'\n===== {p} =====\n' + pathlib.Path(p).read_text())
    print('\n===== summary.csv（完整） =====')
    print(pathlib.Path(found[-1]).read_text())


CONV_OPS = {'aten::cudnn_convolution', 'aten::convolution', 'aten::_convolution', 'aten::conv2d',
            'aten::cudnn_convolution_transpose', 'aten::conv_transpose2d', 'aten::convolution_overrideable'}
MDTA_DW = {144, 288, 576, 1152}   # 3*dim：MDTA qkv depthwise 的通道數


def classify(kname, op, dims):
    n = kname.lower()
    if '_depthwise_gate' in n or '_dwgate_rows' in n:
        return 'GDFN dw3x3+GELU+gate (Triton fused)'
    if n.startswith('triton'):
        if 'softmax' in n or 'amax' in n: return 'MDTA softmax'
        if 'linalg_vector_norm' in n or 'clamp_min' in n: return 'MDTA Q/K normalize (+adjacent)'
        if 'var' in n or 'mean' in n: return 'LayerNorm (+adjacent)'
        if 'gelu' in n or 'erf' in n: return 'GDFN GELU/gate (unfused)'
        if 'clone' in n or 'copy' in n or 'permute' in n: return 'copy / layout'
        return 'other Inductor elementwise'
    if op in CONV_OPS and len(dims) > 1 and len(dims[1]) == 4:
        o, ig, kh, kw = dims[1]
        if kh == kw == 1: return '1x1 conv'
        if ig == 1: return 'MDTA dw3x3 conv' if o in MDTA_DW else 'GDFN dw3x3 conv'
        return 'dense conv (embed/down/up/output)'
    if op in CONV_OPS: return 'conv (other)'
    if op in ('aten::bmm', 'aten::mm', 'aten::matmul', 'aten::baddbmm', 'aten::addmm'): return 'MDTA BMM'
    if 'memset' in n or 'memcpy' in n: return 'memset / memcpy'
    return f'other ({op or kname[:40]})'


def trace_summary(folder):
    meta = json.loads((folder / 'profile_meta.json').read_text())
    ev = json.loads((folder / 'trace.json').read_text())
    ev = ev['traceEvents'] if isinstance(ev, dict) else ev
    ops = {e['args']['External id']: (e['name'], e['args'].get('Input Dims') or [])
           for e in ev if e.get('cat') == 'cpu_op' and 'External id' in e.get('args', {})}
    steps = meta['profiled_steps']
    cat_ms, intervals = {}, []
    for e in ev:
        if e.get('cat', '').lower() in ('kernel', 'gpu_memset', 'gpu_memcpy') and e.get('ph') == 'X':
            op, dims = ops.get(e.get('args', {}).get('External id'), (None, []))
            c = classify(e['name'], op, dims)
            cat_ms[c] = cat_ms.get(c, 0.0) + e['dur'] / 1000.0 / steps
            intervals.append((e['ts'], e['ts'] + e['dur']))
    intervals.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, t in intervals:                      # 合併重疊區間 → GPU 實際忙碌時間
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, t
        else:
            cur_e = max(cur_e, t)
    if cur_e is not None:
        busy += cur_e - cur_s
    window = intervals[-1][1] - intervals[0][0]
    return dict(steps=steps, busy_ms=busy / 1000.0 / steps, window_ms=window / 1000.0 / steps,
                busy_frac=busy / window, cat_ms=cat_ms)


def step_prof():
    """256²/512²：A vs B 的 GPU 忙碌比例（查 256² 沒變快的原因）＋ B 之後的熱點表。"""
    import shutil
    print('\n===== PROF. 256²/512² profile：A vs B（GPU 忙碌比例與熱點） =====')
    while True:
        group = pathlib.Path('optimization_results') / datetime.datetime.now().strftime('%Y%m%d-%H%M')
        try:
            group.mkdir(parents=True)
            break
        except FileExistsError:
            time.sleep(20)
    root = group / 't4_b_profile'
    root.mkdir()
    print('PROFILE GROUP =', group)
    arms = {'A': ('gdfn_b_t4tiles', 'optimizations/gdfn_fusion_schedule_t4.py:build_t4'),
            'B': ('gdfn_b_rows', 'optimizations/gdfn_dwgate_rows.py:build_rows')}
    audits = sorted(glob.glob('optimization_results/*/gdfn_b_audit'))
    for arm, (arm_name, _) in arms.items():      # 複製 B4/B4R 的 compiler cache（只讀來源）以省編譯時間
        cache = root / f'{arm}_cache'
        src = pathlib.Path(audits[-1]) / f'{arm_name}_cache' if audits else None
        if src is not None and src.is_dir():
            shutil.copytree(src, cache)
        else:
            for d in ('inductor', 'triton', 'cuda'):
                (cache / d).mkdir(parents=True, exist_ok=True)
    res = {}
    for size in (256, 512):
        for arm, (_, adapter) in arms.items():
            out = root / f'{arm}_{size}'
            cache = root / f'{arm}_cache'
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                       TORCHINDUCTOR_CACHE_DIR=str((cache / 'inductor').resolve()),
                       TRITON_CACHE_DIR=str((cache / 'triton').resolve()),
                       CUDA_CACHE_PATH=str((cache / 'cuda').resolve()))
            cmd = [sys.executable, 'tools/baseline/profile_torch.py',
                   '--arch', 'basicsr/models/archs/restormer_arch.py',
                   '--weights', 'optimization_reference/checkpoints/motion_deblurring.pth',
                   '--pairs', f'optimization_reference/datasets/gopro_{size}', '--out', str(out),
                   '--precision', 'fp16', '--compile-mode', 'default', '--warmup', '5', '--steps', '10',
                   '--backend', 'custom', '--adapter', adapter]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=WORKDIR, env=env, capture_output=True, text=True)
            (root / f'{arm}_{size}.log').write_text(r.stdout + r.stderr)
            print(f'[{arm} {size}²] exit={r.returncode}  {time.time() - t0:.0f}s', flush=True)
            if r.returncode:
                print((r.stdout + r.stderr)[-1500:])
                continue
            res[(arm, size)] = trace_summary(out)
    print('\n--- GPU 忙碌比例（profiler；10 次 forward 平均；profiler 會放大 CPU 開銷，只看 A/B 相對差異） ---')
    print(f'{"size":>5} {"arm":>3} {"kernel ms/fwd":>13} {"timeline ms/fwd":>15} {"GPU busy":>8}')
    for (arm, size), s in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f'{size:>5} {arm:>3} {s["busy_ms"]:13.2f} {s["window_ms"]:15.2f} {100 * s["busy_frac"]:7.1f}%')
    rows = []
    for size in (256, 512):
        if ('A', size) not in res or ('B', size) not in res:
            continue
        a, b = res[('A', size)]['cat_ms'], res[('B', size)]['cat_ms']
        tot_b = sum(b.values())
        print(f'\n--- {size}²：每次 forward 的 GPU kernel 時間（ms） ---')
        print(f'{"category":38} {"A":>8} {"B":>8} {"B %":>6}')
        for c in sorted(set(a) | set(b), key=lambda c: -b.get(c, 0)):
            print(f'{c:38} {a.get(c, 0):8.2f} {b.get(c, 0):8.2f} {100 * b.get(c, 0) / tot_b:5.1f}%')
            rows.append(dict(size=size, category=c, A_ms_per_fwd=round(a.get(c, 0), 4), B_ms_per_fwd=round(b.get(c, 0), 4)))
        print(f'{"TOTAL":38} {sum(a.values()):8.2f} {tot_b:8.2f}')
    if rows:
        with open(root / 'category_breakdown.csv', 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        summary = {f'{arm}_{size}': {k: v for k, v in s.items() if k != 'cat_ms'} for (arm, size), s in res.items()}
        (root / 'busy_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        print('saved', root / 'category_breakdown.csv', 'and busy_summary.json')


def step_r32():
    """microbenchmark：ROWS=32 是否比目前表上的最佳設定更快（大尺寸形狀）。"""
    print('\n===== R32. ROWS=32 microbenchmark =====')
    rows_mod = load_file('optimizations/gdfn_dwgate_rows.py', '_r32_rows')
    path, table = rows_mod.load_table()
    shapes = [(128, 256), (128, 512), (128, 1024), (256, 512), (256, 1024), (512, 256)]
    configs = [(32, 8, 64, 8), (32, 8, 64, 4), (32, 8, 32, 8), (32, 16, 32, 8)]
    bench = lambda fn: triton.testing.do_bench(fn, warmup=10, rep=50, return_mode='median')
    out_dir = pathlib.Path('optimization_results') / datetime.datetime.now().strftime('%Y%m%d-%H%M') / 't4_gdfn_rows32_probe'
    out_dir.mkdir(parents=True, exist_ok=False)
    rows_out = []
    torch.manual_seed(0)
    with torch.no_grad():
        for hidden, s in shapes:
            x = torch.randn(1, 2 * hidden, s, s, device='cuda', dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            w = torch.randn(2 * hidden, 1, 3, 3, device='cuda', dtype=torch.float16)
            ref = team_out(rows_mod, x, w)
            cur = table.get((hidden, s, s), rows_mod.DEFAULT_CONFIG)
            cur_ms = bench(lambda: rows_mod.dwgate_rows(x, w, cur))
            line = f'hidden={hidden:4d} side={s:4d}: 目前 {cur} {cur_ms:7.3f} ms |'
            rows_out.append(dict(hidden=hidden, side=s, rows=cur[0], cols=cur[1], ch=cur[2], warps=cur[3], ms=cur_ms, current=1))
            for cfg in configs:
                try:
                    y = rows_mod.dwgate_rows(x, w, cfg)
                    if not torch.equal(y, ref):
                        line += f' {cfg}: 不相同 |'
                        continue
                    ms = bench(lambda: rows_mod.dwgate_rows(x, w, cfg))
                    rows_out.append(dict(hidden=hidden, side=s, rows=cfg[0], cols=cfg[1], ch=cfg[2], warps=cfg[3], ms=ms, current=0))
                    line += f' {cfg} {ms:.3f} ({cur_ms / ms:.2f}x) |'
                except Exception as e:
                    line += f' {cfg}: {type(e).__name__} |'
            print(line, flush=True)
            del x, w, ref
            torch.cuda.empty_cache()
    with open(out_dir / 'probe.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)
    print('saved', out_dir / 'probe.csv', '（只是探測，不會改動 tesla_t4.json）')


C_ARMS = [
    ('gdfn_c_rows', ['--backend', 'custom', '--adapter', 'optimizations/gdfn_dwgate_rows.py:build_rows']),
    ('gdfn_c_rows_cudnnbench', ['--backend', 'custom', '--adapter', 'optimizations/gdfn_dwgate_rows.py:build_rows',
                                '--cudnn-benchmark']),
]


def step_cudnn():
    """同一批：B vs B + cuDNN benchmark（只改 torch.backends.cudnn.benchmark，其餘設定與 B4 相同）。"""
    print('\n===== CUDNN. B vs B + cuDNN benchmark（同一批） =====')
    if not glob.glob('optimizations/gdfn_rows_configs/*.json'):
        raise SystemExit('找不到 optimizations/gdfn_rows_configs/*.json，請先跑 b3')
    sizes = ['256', '512', '1024']
    common = ['--precision', 'fp16', '--compile-mode', 'default', '--sizes', *sizes,
              '--warmup', '5', '--iters', '20', '--repeats', '2', '--timing-images', '2',
              '--seed', '2026', '--timing-details', '--save-predictions']
    while True:
        group = pathlib.Path('optimization_results') / datetime.datetime.now().strftime('%Y%m%d-%H%M')
        try:
            group.mkdir(parents=True)
            break
        except FileExistsError:
            time.sleep(20)
    audit = group / 'gdfn_c_audit'
    audit.mkdir()
    subprocess.run('sha256sum optimizations/gdfn_dwgate_rows.py optimizations/gdfn_depthwise_gate.py '
                   'optimizations/gdfn_rows_configs/*.json',
                   shell=True, stdout=open(audit / 'sources.sha256', 'w'), check=True)
    print('C_GROUP =', group)
    subprocess.run([sys.executable, 'scripts/verify_reference.py'], check=True)
    t0 = time.time()
    for name, backend in C_ARMS:
        cache = audit / f'{name}_cache'
        for d in ('inductor', 'triton', 'cuda'):
            (cache / d).mkdir(parents=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                   TORCHINDUCTOR_CACHE_DIR=str((cache / 'inductor').resolve()),
                   TRITON_CACHE_DIR=str((cache / 'triton').resolve()),
                   CUDA_CACHE_PATH=str((cache / 'cuda').resolve()))
        print(f'\n========== {name}（已經過 {time.time() - t0:.0f}s） ==========', flush=True)
        run_env([sys.executable, 'scripts/run_experiment.py', '--name', name, *backend,
                 '--group-root', str(group), *common], env)
    run_env([sys.executable, 'tools/baseline/backfill_fp32.py', '--out', str(group / 'gdfn_c_fidelity_audit'),
             *[x for name, _ in C_ARMS for x in ('--run', str(group / name))], '--sizes', *sizes])
    print(f'\n✅ 完成：{group}（{(time.time() - t0) / 60:.1f} 分鐘）')


def step_c5():
    print('\n===== C5. 結果：B vs B + cuDNN benchmark =====')
    found = sorted(glob.glob('optimization_results/*/gdfn_c_fidelity_audit/summary.csv'))
    if not found:
        raise SystemExit('還沒有 cudnn 步驟的結果')
    group = pathlib.Path(found[-1]).parent.parent
    rows = list(csv.DictReader(open(found[-1])))
    by = {(r['size'], r['variant']): r for r in rows}
    f = lambda r, k, n=3: f'{float(r[k]):.{n}f}'
    print(f'C_GROUP: {group}   GPU: {torch.cuda.get_device_name(0)}\n')
    print(f'{"size":>5} {"variant":>23} {"GPU med ms":>10} {"p95 ms":>9} {"host ms":>9} {"alloc MiB":>9} {"vs B":>6} '
          f'{"PSNRvsFP32":>10} {"MaxErr":>8} {"ΔGT u8 dB":>10} {"first fwd s":>11}')
    for size in sorted({k[0] for k in by}, key=int):
        base = float(by[(size, 'gdfn_c_rows')]['image_median_gpu_ms'])
        for v, _ in C_ARMS:
            r = by[(size, v)]
            ms = float(r['image_median_gpu_ms'])
            print(f'{size:>5} {v:>23} {ms:10.3f} {f(r,"median_image_gpu_p95_ms"):>9} {f(r,"image_median_wall_amortized_ms"):>9} '
                  f'{f(r,"max_peak_allocated_mib",1):>9} {base / ms:5.3f}x '
                  f'{f(r,"mean_psnr_vs_fp32_db"):>10} {f(r,"max_abs_error_vs_fp32",4):>8} '
                  f'{float(r["mean_delta_psnr_u8_db_vs_fp32"]):>+10.6f} {f(r,"first_forward_and_compile_s",1):>11}')
    for name, _ in C_ARMS:
        st = group / name / 'status.json'
        print(name, 'status:', json.loads(st.read_text())['status'] if st.exists() else 'missing')
    print('\n===== summary.csv（完整） =====')
    print(pathlib.Path(found[-1]).read_text())


STEPS = {'write': step_write, 'b2': step_b2, 'b3': step_b3, 'b4': step_b4, 'b5': step_b5,
         'b4r': lambda: step_b4(reverse=True), 'prof': step_prof, 'r32': step_r32,
         'cudnn': step_cudnn, 'c5': step_c5}
selected = [a.lower() for a in sys.argv[1:]] or ['write', 'b2', 'b3', 'b4', 'b5']
unknown = [s for s in selected if s not in STEPS]
if unknown:
    raise SystemExit(f'未知步驟 {unknown}；可用：{list(STEPS)}')
if 'write' not in selected and not os.path.isfile('optimizations/gdfn_dwgate_rows.py'):
    selected.insert(0, 'write')
for s in selected:
    STEPS[s]()
