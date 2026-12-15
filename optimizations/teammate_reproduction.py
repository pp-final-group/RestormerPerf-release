"""Run the teammate's transforms under the paired Motion Deblurring evaluator."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch


REFERENCES = Path(__file__).resolve().parents[1] / "references" / "teammate"


def load_module(name, path):
    if name not in sys.modules:
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        # Dynamo imports globals referenced by transformed forward methods.
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


def full_source():
    return load_module("_restormer_teammate_full", REFERENCES / "reference_M1_M5_full_model.py")


def register_architecture(original):
    original_type = type(original)
    if original_type.__module__ != "<run_path>":
        return
    path = original_type.forward.__code__.co_filename
    architecture = load_module("_restormer_official_arch", path)
    for layer in original.modules():
        layer_type = type(layer)
        if layer_type.__module__ == "<run_path>" and layer_type.forward.__code__.co_filename == path:
            # Keep the checkpoint tensors and bind methods from the same file.
            layer.__class__ = getattr(architecture, layer_type.__name__)


def full_surgery(original):
    register_architecture(original)
    return full_source().apply_hardware_friendly_surgery(original)


def build_full(original):
    return torch.compile(full_surgery(original), dynamic=False, mode="default")


def build_full_reduce_overhead(original):
    return torch.compile(full_surgery(original), dynamic=False, mode="reduce-overhead")


def hybrid_surgery(original, *, m1=False, m2=False, gate=False):
    register_architecture(original)
    source = full_source()
    if m1:
        ablation = load_module("_restormer_teammate_ablation", REFERENCES / "reference_M1_M7_ablation.py")
        pad = ablation._ablation_gdfn_module
        for module in original.modules():
            if type(module).__name__ == "FeedForward":
                weight = module.project_in.weight
                pad(module, pad_align8=True, to_linear=False)
                # The original ablation constructs temporary convolutions on CPU.
                module.to(device=weight.device, dtype=weight.dtype)
    if m2:
        linear = source.Linear1x1NHWC
        for block in original.modules():
            if type(block).__name__ == "TransformerBlock":
                block.ffn.project_in = linear(block.ffn.project_in)
                block.ffn.project_out = linear(block.ffn.project_out)
                block.attn.qkv = linear(block.attn.qkv)
                block.attn.project_out = linear(block.attn.project_out)
        original.reduce_chan_level2 = linear(original.reduce_chan_level2)
        original.reduce_chan_level3 = linear(original.reduce_chan_level3)
    if gate:
        gate_path = Path(__file__).with_name("gdfn_fused_gate.py")
        original = load_module("_restormer_gate", gate_path).build_optimized(original)
    return source.HybridLayoutRestormer(original)


def build_hybrid(original):
    return torch.compile(hybrid_surgery(original), dynamic=False)


def build_hybrid_m1(original):
    return torch.compile(hybrid_surgery(original, m1=True), dynamic=False)


def build_hybrid_m2(original):
    return torch.compile(hybrid_surgery(original, m2=True), dynamic=False)


def build_hybrid_m1_m2(original):
    return torch.compile(hybrid_surgery(original, m1=True, m2=True), dynamic=False)


def build_hybrid_gate(original):
    return torch.compile(hybrid_surgery(original, gate=True), dynamic=False)


def build_hybrid_m1_m2_gate(original):
    return torch.compile(hybrid_surgery(original, m1=True, m2=True, gate=True), dynamic=False)
