"""B follow-up candidates (uncompiled) vs official Restormer, FP32, random weights. CPU or GPU.
python tests/test_b_extra.py"""
import copy, os, sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import torch
if not torch.cuda.is_available():
    os.environ.setdefault("GDFN_ROWS_CONFIG", "/nonexistent.json")  # CPU: no tile table lookup
ROOT = Path(__file__).resolve().parents[1]
def load(name, p):
    s = spec_from_file_location(name, ROOT / p); m = module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
arch = load("_restormer_official_arch", "basicsr/models/archs/restormer_arch.py")
ext = load("_t_extra", "optimizations/b_extra.py")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
net = arch.Restormer(LayerNorm_type="WithBias").to(dev).eval()
for m in net.modules():
    if isinstance(m, arch.Attention):
        m.temperature.data = torch.rand_like(m.temperature) + 0.5
x = torch.rand(1, 3, 64, 64, device=dev)
worst = 0
with torch.no_grad():
    ref = net(x)
    for flags in ({"linear1x1": True}, {"resfuse": True}, {"mdta": True, "resfuse": True},
                  {"qkfold": True}, {"qkfold": True, "resfuse": True}):
        out = ext.prepare(copy.deepcopy(net), **flags)(x)
        e = (out - ref).abs().max().item(); worst = max(worst, e)
        print(flags, f"max|diff| vs official = {e:.2e}")
print("OK" if worst < 1e-4 else "FAIL")
sys.exit(0 if worst < 1e-4 else 1)
