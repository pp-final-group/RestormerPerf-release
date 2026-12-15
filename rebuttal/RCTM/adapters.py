"""Extra arms for the RCTM rebuttal experiments (adapters for scripts/run_experiment.py and r2_selection.py).

  build_eager_cudagraph        FP16 Eager replayed through a manually captured CUDA Graph
  build_final_cudagraph        final system (Exp E) under torch.compile mode="reduce-overhead"
  build_final_auto             final system + modules enabled per GPU from module_policy.json
  build_final_fallback_tiles   final system with every GDFN shape forced to DEFAULT_CONFIG (4,16,64,4)

The final system itself is optimizations/full_system.py:build_best_qkfold; nothing in optimizations/ is modified.
"""
import json
import os
import re
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
OPT = HERE.parents[1] / "optimizations"


def _load(name, file):
    if name in sys.modules:
        return sys.modules[name]
    spec = spec_from_file_location(name, OPT / file)
    mod = module_from_spec(spec)
    sys.modules[name] = mod        # register first: Dynamo re-imports traced globals by module name
    spec.loader.exec_module(mod)
    return mod


def _full_system():
    return _load("_rebuttal_rctm_full_system", "full_system.py")


def gpu_key():
    return re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name(0).lower()).strip("_")


def module_policy():
    """Per-GPU module switches; GPUs not listed use "default"."""
    policy = json.loads((HERE / "module_policy.json").read_text(encoding="utf-8"))
    return {**policy["default"], **policy.get(gpu_key(), {})}


class CudaGraphEager(nn.Module):
    """Captures one CUDA Graph per input shape on first call; later calls copy the input in and replay."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self._graphs = {}

    @torch.no_grad()
    def forward(self, x):
        key = (tuple(x.shape), x.dtype, x.stride())
        entry = self._graphs.get(key)
        if entry is None:
            static_in = x.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.model(static_in)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self.model(static_in)
            entry = self._graphs[key] = (graph, static_in, static_out)
        graph, static_in, static_out = entry
        static_in.copy_(x)
        graph.replay()
        return static_out.clone()   # the static buffer is overwritten by the next replay


def build_eager_cudagraph(original):
    return CudaGraphEager(original)


def build_final_cudagraph(original):
    fs = _full_system()
    return torch.compile(fs.prepare(original, mdta="qkfold", resfuse=False), dynamic=False, mode="reduce-overhead")


def build_final_auto(original):
    policy = module_policy()
    print(f"[rebuttal] module policy for {gpu_key()}: {policy}", flush=True)
    fs = _full_system()
    return torch.compile(fs.prepare(original, mdta="qkfold", resfuse=bool(policy["resfuse"])), dynamic=False)


def build_final_fallback_tiles(original):
    # gdfn_dwgate_rows.load_table() honours GDFN_ROWS_CONFIG; a missing file gives an empty table,
    # so every GDFN call uses DEFAULT_CONFIG. Runs in its own subprocess, so the override stays local.
    os.environ["GDFN_ROWS_CONFIG"] = str(HERE / "no_tile_table.json")
    return _full_system().build_best_qkfold(original)
