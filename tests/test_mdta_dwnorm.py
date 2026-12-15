"""mdta_dwnorm: Triton depthwise 3x3 + sum-of-squares kernel vs F.conv2d, and DwNormMDTA vs the
official Attention.
GPU:  python tests/test_mdta_dwnorm.py
CPU:  TRITON_INTERPRET=1 python tests/test_mdta_dwnorm.py      (kernel through the Triton interpreter)
      python tests/test_mdta_dwnorm.py                          (module through the PyTorch fallback)
"""
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch.nn.functional as F

if os.environ.get("TRITON_INTERPRET"):
    # Same interpreter workaround as tests/test_gdfn_dwgate_rows_loop.py.
    import numpy as np
    import triton.runtime.interpreter as _ti
    _ld, _st = _ti._interpreter.load, _ti._interpreter.store
    _ti._interpreter.load = lambda p, m, o, d: _ld(p, np.ascontiguousarray(m, dtype=bool), o, d)
    _ti._interpreter.store = lambda p, v, m: _st(p, v, np.ascontiguousarray(m, dtype=bool))

ROOT = Path(__file__).resolve().parents[1]


def load(name, f):
    s = spec_from_file_location(name, f)
    m = module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


dwn = load("_t_mdta_dwnorm", ROOT / "optimizations" / "mdta_dwnorm.py")
arch = load("_t_restormer_arch", ROOT / "basicsr" / "models" / "archs" / "restormer_arch.py")
dev = "cuda" if torch.cuda.is_available() and not os.environ.get("TRITON_INTERPRET") else "cpu"
kernel_path = dev == "cuda" or bool(os.environ.get("TRITON_INTERPRET"))
bad = 0
torch.manual_seed(0)

with torch.no_grad():
    # 1. kernel vs F.conv2d (+ sum of squares of the rounded output), odd sizes, bias / no bias
    if kernel_path:
        cases = [(144, 9, 11, 1), (96, 17, 8, 2), (288, 5, 23, 1), (48, 16, 16, 1)]
        configs = [(2, 8, 32, 4), (4, 4, 16, 4), (5, 8, 64, 2), (16, 8, 64, 8)]
        for dtype in (torch.float32, torch.float16):
            for (c3, h, w, b) in cases:
                for bias in (False, True):
                    conv = torch.nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=bias).to(dev, dtype)
                    x = torch.randn(b, c3, h, w, device=dev, dtype=dtype).contiguous(memory_format=torch.channels_last)
                    n_norm = 2 * c3 // 3
                    ref = F.conv2d(x.float(), conv.weight.float(), None if not bias else conv.bias.float(),
                                   padding=1, groups=c3)
                    for cfg in configs:
                        y, ss = dwn.dw3x3_sumsq(x, conv, n_norm, cfg)
                        tol = 1e-5 if dtype == torch.float32 else 4e-3
                        e = (y.float() - ref).abs().max().item()
                        ss_ref = y[:, :n_norm].float().square().sum(dim=(2, 3))
                        es = ((ss - ss_ref).abs() / ss_ref.clamp_min(1e-6)).max().item()
                        ok = e <= tol * max(1.0, ref.abs().max().item()) and es <= 1e-4 \
                            and y.is_contiguous(memory_format=torch.channels_last)
                        bad += not ok
                        if not ok:
                            print(f"FAIL kernel {dtype} c3={c3} {h}x{w} b={b} bias={bias} cfg={cfg}: "
                                  f"max|y-ref|={e:.3g} rel sumsq err={es:.3g}")
        print("kernel cases done", "(Triton interpreter)" if dev == "cpu" else "(GPU)")

    # 2. DwNormMDTA vs official Attention (FP32), heads 1/2/4/8, batch 1/2
    for dim, heads, hw, b in [(48, 1, 16, 1), (96, 2, 12, 1), (192, 4, 8, 2), (384, 8, 6, 1)]:
        att = arch.Attention(dim, heads, bias=False).to(dev).eval()
        att.temperature.copy_(torch.rand_like(att.temperature) + 0.5)
        x = torch.randn(b, dim, hw, hw + 3, device=dev).contiguous(memory_format=torch.channels_last)
        ref = att(x)
        got = dwn.DwNormMDTA(att).to(dev)(x)
        e = (got - ref).abs().max().item()
        ok = e < 1e-4
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} DwNormMDTA dim={dim} heads={heads} b={b}: max|diff| vs official = {e:.2e}")
        if dev == "cuda":
            xh, att_h = x.half(), att.half()
            e16 = (dwn.DwNormMDTA(att_h)(xh).float() - ref).abs().max().item()
            e16_off = (att_h(xh).float() - ref).abs().max().item()
            print(f"     FP16: |dwnorm16-fp32|={e16:.2e}  |official16-fp32|={e16_off:.2e}")
            att.float()

print("OK" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
