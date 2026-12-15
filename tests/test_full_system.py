"""full_system (uncompiled) vs official Restormer, FP32, random weights. CPU or GPU.
python tests/test_full_system.py"""
import copy
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

# Same as the measurement protocol: no TF32. Otherwise, on Ampere and newer GPUs, cuDNN 1x1 convs (TF32)
# and the fused addmm (FP32) differ by ~1e-3 and the comparison is meaningless.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if not torch.cuda.is_available():
    os.environ.setdefault("GDFN_ROWS_CONFIG", "/nonexistent.json")  # CPU: no tile table lookup
ROOT = Path(__file__).resolve().parents[1]


def load(name, p):
    s = spec_from_file_location(name, ROOT / p)
    m = module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


arch = load("_restormer_official_arch", "basicsr/models/archs/restormer_arch.py")
fs = load("_t_full_system", "optimizations/full_system.py")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
net = arch.Restormer(LayerNorm_type="WithBias").to(dev).eval()
for m in net.modules():
    if isinstance(m, arch.Attention):
        m.temperature.data = torch.rand_like(m.temperature) + 0.5
worst = 0.0
with torch.no_grad():
    for shape in ((1, 3, 64, 64), (1, 3, 48, 80)):
        x = torch.rand(*shape, device=dev)
        ref = net(x)
        for mdta in ("blockdiag", "qkfold", "dwnorm"):
            out = fs.build_uncompiled(copy.deepcopy(net), mdta=mdta, resfuse=True)(x)
            e = (out.float() - ref.float()).abs().max().item()
            worst = max(worst, e)
            print(shape, f"mdta={mdta} resfuse=True  max|diff| vs official = {e:.2e}")
print("OK" if worst < 1e-4 else "FAIL")
sys.exit(0 if worst < 1e-4 else 1)
