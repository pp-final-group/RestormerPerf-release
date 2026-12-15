"""MDTA in NHWC with one full-width Gram GEMM and one block-diagonal attn@v GEMM.

HANDOFF-1 §4: after B, multi-head q·kᵀ runs as a batched ``bmm`` whose output is
only ``heads`` x 48x48. cuBLAS does not split the long K = H*W dimension there, so
most SMs idle (T4 512²: level-2 q·kᵀ 2.77 ms/call ≈ 0.2 TFLOPS, while the
single-head ``mm`` path reaches ~9 TFLOPS through split-K). The official forward
also ``rearrange``s q/k/v/out between NHWC and NCHW-head layouts.

This rewrite (inference only, no weight changes):

1. qkv stays NHWC: ``(b, n, 3C)`` is a view of the channels-last conv output.
2. q, k are L2-normalised over pixels (``F.normalize(dim=1)``, same eps as official).
3. ``G = q̂ᵀ k̂`` is ONE ``(C x n) @ (n x C)`` GEMM over all channels (``mm`` for
   batch 1, so cuBLAS may use split-K). Its diagonal ``ch x ch`` blocks are exactly
   the per-head Gram matrices; off-diagonal blocks are computed and discarded
   (``heads``x extra FLOPs, at most 8x, on a GEMM whose output is tiny).
4. softmax(G_h * temperature_h) per head, as in the official model.
5. ``out = v @ A_bdᵀ`` with ``A_bd`` the block-diagonal ``C x C`` matrix of the
   per-head attention: ONE ``(n x C) @ (C x C)`` GEMM whose result is already
   NHWC-contiguous, so it feeds ``project_out`` as channels-last with no copy.
   The added zero terms are exact; only GEMM summation order differs.

Not bitwise identical to the official forward (GEMM reduction order changes):
measure FP32 Fidelity and GT delta like every other candidate.

Adapters (all on top of B = ``gdfn_dwgate_rows``, Hybrid + M1, Inductor default):
  build_rows_mdta        B + this MDTA
  build_rows_loop_mdta   B-loop + this MDTA
  build_mdta_only        Hybrid + M1 + this MDTA (no GDFN kernel), for ablation
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = spec_from_file_location("_restormer_mdta_reproduction", HERE / "teammate_reproduction.py")
reproduction = module_from_spec(_spec)
_spec.loader.exec_module(reproduction)


class BlockDiagMDTA(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.num_heads = original.num_heads
        self.qkv = original.qkv
        self.qkv_dwconv = original.qkv_dwconv
        self.project_out = original.project_out
        self.temperature = original.temperature          # (heads, 1, 1), kept as is
        heads = self.num_heads
        self.register_buffer("eye", torch.eye(heads, dtype=original.temperature.dtype,
                                              device=original.temperature.device), persistent=False)

    fold_qk_norm = False   # set by install_mdta(fold_qk_norm=True); see core()

    def core(self, x):
        """Everything except project_out; returns logical NCHW with channels-last storage."""
        b, c, h, w = x.shape
        heads = self.num_heads
        ch = c // heads
        n = h * w
        qkv = self.qkv_dwconv(self.qkv(x))                       # (b, 3c, h, w), channels-last in the hybrid core
        qkv = qkv.permute(0, 2, 3, 1).reshape(b, n, 3 * c)      # view when channels-last
        v = qkv[..., 2 * c:]
        if self.fold_qk_norm:
            # L2 normalisation folded into the Gram GEMM: G = (q^T k) / (|q| |k|^T), accumulated and
            # output in FP32 so the un-normalised Gram cannot overflow FP16; q, k are never rewritten.
            q, k = qkv[..., :c], qkv[..., c:2 * c]
            nq = q.float().square().sum(dim=1).sqrt().clamp_min(1e-12)        # (b, c), same eps as F.normalize
            nk = k.float().square().sum(dim=1).sqrt().clamp_min(1e-12)
            if b == 1:
                gram = _mm_fp32_out(q[0].t(), k[0]).unsqueeze(0)
            else:
                gram = torch.stack([_mm_fp32_out(q[i].t(), k[i]) for i in range(b)])
            gram = gram / (nq[:, :, None] * nk[:, None, :])
        else:
            q = F.normalize(qkv[..., :c], dim=1)
            k = F.normalize(qkv[..., c:2 * c], dim=1)
            if b == 1:
                gram = torch.mm(q[0].t(), k[0]).unsqueeze(0)   # (1, c, c)
            else:
                gram = torch.bmm(q.transpose(1, 2), k)          # (b, c, c)
        # diagonal head blocks -> (b, heads, ch, ch)
        blocks = torch.diagonal(gram.view(b, heads, ch, heads, ch), dim1=1, dim2=3).permute(0, 3, 1, 2)
        attn = (blocks * self.temperature).softmax(dim=-1).to(v.dtype)
        # block-diagonal (b, c, c): A[g*ch+i, g*ch+j] = attn[g, i, j]
        a_bd = torch.einsum("bgij,gk->bgikj", attn, self.eye.to(attn.dtype)).reshape(b, c, c)
        if b == 1:
            out = torch.mm(v[0], a_bd[0].t()).unsqueeze(0)      # (1, n, c), NHWC-contiguous
        else:
            out = torch.bmm(v, a_bd.transpose(1, 2))
        return out.view(b, h, w, c).permute(0, 3, 1, 2)          # logical NCHW, channels-last storage

    def forward(self, x):
        return self.project_out(self.core(x))


def _mm_fp32_out(a, b):
    """FP16/BF16 x FP16/BF16 -> FP32 GEMM. Uses torch.mm(out_dtype=) when this PyTorch build supports it
    for the input dtype, otherwise upcasts (exact, but more memory traffic)."""
    if a.dtype == torch.float32:
        return torch.mm(a, b)
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return torch.mm(a.float(), b.float())


def install_mdta(model, fold_qk_norm=False):
    replaced = 0
    for block in model.modules():
        if type(block).__name__ == "TransformerBlock":
            attn = block.attn
            if type(attn).__name__ != "Attention" or attn.qkv.kernel_size != (1, 1):
                raise ValueError(f"Unexpected attention module {type(attn).__name__}")
            block.attn = BlockDiagMDTA(attn)
            block.attn.fold_qk_norm = fold_qk_norm
            replaced += 1
    if replaced != 44:
        raise ValueError(f"Expected 44 MDTA blocks, replaced {replaced}")
    return model


def _adapter():
    return reproduction.load_module("_restormer_mdta_blockdiag", Path(__file__))


def _with_rows(original, module_file, prepare_name="_prepare"):
    rows = reproduction.load_module(f"_restormer_{Path(module_file).stem}_for_mdta", HERE / module_file)
    model = getattr(rows, prepare_name)(original)
    return _adapter().install_mdta(model)


def build_rows_mdta(original):
    return torch.compile(_with_rows(original, "gdfn_dwgate_rows.py"), dynamic=False)


def build_rows_loop_mdta(original):
    return torch.compile(_with_rows(original, "gdfn_dwgate_rows_loop.py"), dynamic=False)


def build_mdta_only(original):
    model = reproduction.hybrid_surgery(original, m1=True)
    return torch.compile(_adapter().install_mdta(model), dynamic=False)


def build_rows_mdta_uncompiled(original):
    return _with_rows(original, "gdfn_dwgate_rows.py")
