"""B-loop kernel vs B kernel: bitwise, plus fp32 sanity vs PyTorch.
GPU:  python tests/test_gdfn_dwgate_rows_loop.py
CPU:  TRITON_INTERPRET=1 python tests/test_gdfn_dwgate_rows_loop.py
"""
import os, sys
from pathlib import Path
import torch
import torch.nn.functional as F
if os.environ.get("TRITON_INTERPRET"):
    # Triton CPU interpreter bug: scalar-bool & block masks arrive with a non-bool numpy dtype.
    import numpy as np
    import triton.runtime.interpreter as _ti
    _ld, _st = _ti._interpreter.load, _ti._interpreter.store
    _ti._interpreter.load = lambda p, m, o, d: _ld(p, np.ascontiguousarray(m, dtype=bool), o, d)
    _ti._interpreter.store = lambda p, v, m: _st(p, v, np.ascontiguousarray(m, dtype=bool))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "optimizations"))
from importlib.util import module_from_spec, spec_from_file_location
def load(name, f):
    s = spec_from_file_location(name, Path(__file__).resolve().parents[1] / "optimizations" / f)
    m = module_from_spec(s); s.loader.exec_module(m); return m
loop = load("_t_loop", "gdfn_dwgate_rows_loop.py")
rows = loop.rows
if os.environ.get("TRITON_INTERPRET"):
    # CUDA libdevice is unavailable in the interpreter; use tl.math.erf in BOTH kernels.
    import triton.language as tl
    class _LazyMath:  # resolve at call time, after the interpreter patches tl.math
        def __getattr__(self, n): return getattr(tl.math, n)
    for mod in (rows, loop):
        mod.libdevice = _LazyMath()
dev = "cuda" if torch.cuda.is_available() and not os.environ.get("TRITON_INTERPRET") else "cpu"
cases = [(64, 9, 11, 1), (32, 17, 8, 2), (48, 5, 23, 1), (96, 16, 16, 1)]
configs = [(2, 8, 32, 4), (4, 4, 16, 4), (5, 8, 32, 2), (16, 8, 64, 8)]
bad = 0
torch.manual_seed(0)
with torch.no_grad():
    for dtype in (torch.float32, torch.float16):
        for hidden, h, w, b in cases:
            x = torch.randn(b, 2 * hidden, h, w, dtype=dtype, device=dev).contiguous(memory_format=torch.channels_last)
            wt = torch.randn(2 * hidden, 1, 3, 3, dtype=dtype, device=dev)
            # fp32 sanity reference (same rounding points as the kernels)
            y = F.conv2d(x.float(), wt.float(), padding=1, groups=2 * hidden).to(dtype).float()
            a, g = y.chunk(2, 1)
            ref = (F.gelu(a).to(dtype).float() * g).to(dtype)
            for cfg in configs:
                yb = rows.dwgate_rows(x, wt, cfg)
                yl = loop.dwgate_rows_loop(x, wt, cfg)
                same = torch.equal(yb, yl)
                err = (yl.float() - ref.float()).abs().max().item()
                tol = 1e-4 if dtype == torch.float32 else 2e-2
                if not same or err > tol:
                    bad += 1
                    print(f"FAIL {dtype} hidden={hidden} {h}x{w} b={b} cfg={cfg} equal={same} maxerr={err:.3e}")
print("device", dev, "->", "ALL OK" if not bad else f"{bad} FAIL")
sys.exit(1 if bad else 0)
