"""Single-variable ablations of the teammate's M3 / M4 / M5 and CUDA Graphs, on top of B.

HANDOFF-0 measured M3 (up/down folding), M4 (NHWC LayerNorm) and M5 (static attention
temperature) only inside the teammate's full M1-M5 bundle ("RTX 上的效應包含在完整 bundle"),
and docs/OPTIMIZATION_ROADMAP.md items 4, 7, 8 ask for them as separate experiments.
Each adapter here = B (Hybrid + M1 + row-sliding Triton GDFN, Inductor default) + one change,
re-using the teammate's own transform code from references/teammate/ unchanged.

  build_rows_m3      B + M3  Conv3x3+PixelUnshuffle -> Conv4x4 s2; Conv3x3+PixelShuffle -> ConvT6x6 s2
  build_rows_m4      B + M4  WithBias LayerNorm -> nn.LayerNorm on the NHWC view
  build_rows_m5      B + M5  temperature Parameter -> constant (scalar if heads equal, else buffer)
  build_rows_m345    B + M3 + M4 + M5
  build_rows_m6      B + M6  3->4 channel boundary padding, whole model NHWC (FullNHWCRestormer)
  build_rows_m7      B + M7  teammate's Inductor fusion-size limit
  build_rows_cudagraph  B under mode="reduce-overhead" (CUDA Graphs)
"""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
_spec = spec_from_file_location("_restormer_b_ablation_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(_spec)
# Register before executing: Dynamo re-imports, by module name, the globals that traced
# forward methods reach through this module (else ModuleNotFoundError at compile time).
sys.modules.setdefault(_spec.name, reproduction)
reproduction = sys.modules[_spec.name]
if not hasattr(reproduction, "load_module"):
    _spec.loader.exec_module(reproduction)
REFS = HERE.parent / "references" / "teammate"


def _rows():
    return reproduction.load_module("_restormer_gdfn_dwgate_rows_for_ablation", HERE / "gdfn_dwgate_rows.py")


def _full():
    return reproduction.full_source()


def _ablation():
    return reproduction.load_module("_restormer_teammate_ablation", REFS / "reference_M1_M7_ablation.py")


def _core(model):
    return model.core if hasattr(model, "core") else model


def apply(model, m3=False, m4=False, m5=False):
    core = _core(model)
    full = _full()
    n3 = n5 = 0
    if m4:
        full._replace_layernorm_modules(core)
    for module in list(core.modules()):
        name = type(module).__name__
        if m3 and name == "Downsample":
            full._fuse_downsample_module(module)
            module.body.to(memory_format=torch.channels_last)
            n3 += 1
        elif m3 and name == "Upsample":
            full._fuse_upsample_module(module)
            module.body.to(memory_format=torch.channels_last)
            n3 += 1
        elif m5 and name == "Attention":
            _ablation()._ablation_attention_module(module, to_linear=False, static_temp=True)
            n5 += 1
    if m3 and n3 != 6:
        raise ValueError(f"M3 expected 3 Downsample + 3 Upsample, got {n3}")
    if m5 and n5 != 44:
        raise ValueError(f"M5 expected 44 Attention modules, got {n5}")
    if m4 and any(type(m).__name__ == "LayerNorm" and hasattr(m, "body") for m in core.modules()):
        raise ValueError("M4 left an original LayerNorm in place")
    return model


def prepare(original, **flags):
    return apply(_rows()._prepare(original), **flags)


def _compiled(model, mode="default"):
    return torch.compile(model, dynamic=False, mode=mode)


def build_rows_m3(original):
    return _compiled(prepare(original, m3=True))


def build_rows_m4(original):
    return _compiled(prepare(original, m4=True))


def build_rows_m5(original):
    return _compiled(prepare(original, m5=True))


def build_rows_m345(original):
    return _compiled(prepare(original, m3=True, m4=True, m5=True))


def build_rows_cudagraph(original):
    return _compiled(_rows()._prepare(original), mode="reduce-overhead")


def prepare_m6(original):
    """B on the teammate's M6 wrapper: patch_embed/output padded 3->4, full NHWC (no Hybrid head/tail)."""
    model = _rows()._prepare(original)
    core = _core(model)
    abl = _ablation()
    abl._pad_boundary_convs(core)
    dev = next(core.parameters()).device
    dtype = next(core.parameters()).dtype
    core.patch_embed.proj.to(device=dev, dtype=dtype)
    core.output.to(device=dev, dtype=dtype)
    return abl.FullNHWCRestormer(core)


def build_rows_m6(original):
    return _compiled(prepare_m6(original))


def build_rows_m7(original):
    _ablation()._set_surgery_fusion_limit(True)   # global Inductor config in this (isolated) subprocess
    return _compiled(_rows()._prepare(original))
