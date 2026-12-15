"""BlockDiagMDTA vs the official Attention forward (FP32, CPU or GPU).
python tests/test_mdta_blockdiag.py"""
import sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import torch
ROOT = Path(__file__).resolve().parents[1]
def load(name, p):
    s = spec_from_file_location(name, ROOT / p); m = module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
arch = load("_t_arch", "basicsr/models/archs/restormer_arch.py")
mdta = load("_t_mdta", "optimizations/mdta_blockdiag.py")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
worst = 0.0
with torch.no_grad():
    for dim, heads, hw, b in [(48, 1, (16, 20), 1), (96, 2, (12, 9), 1), (192, 4, (8, 8), 2), (384, 8, (6, 7), 1)]:
        a = arch.Attention(dim, heads, bias=False).to(dev).eval()
        a.temperature.data = torch.rand_like(a.temperature) * 2 + 0.5       # per-head distinct, like the checkpoint
        new = mdta.BlockDiagMDTA(a).to(dev).eval()
        for cl in (True, False):
            x = torch.randn(b, dim, *hw, device=dev)
            if cl:
                x = x.contiguous(memory_format=torch.channels_last)
            ref, out = a(x), new(x)
            err = (ref - out).abs().max().item()
            worst = max(worst, err)
            print(f"dim={dim} heads={heads} {hw} b={b} channels_last={cl}: max|diff|={err:.2e}")
print("OK" if worst < 1e-4 else "FAIL", worst)
sys.exit(0 if worst < 1e-4 else 1)
