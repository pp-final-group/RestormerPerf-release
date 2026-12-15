#!/usr/bin/env python3
"""7-Component Hardware-Friendly Architecture Surgery Ablation Benchmark for Restormer.

Evaluates the individual and cumulative speedup contributions of all 7 surgery
components (M1~M7) at 512x512 (or custom resolutions) via two ablation tracks:
  - Track A (Cumulative Addition): B1 -> +M2 -> +M1 -> +M3 -> +M4 -> +M5 -> +M6 -> +M7 (Full)
  - Track B (Leave-One-Out): Full w/o M1 .. Full w/o M7

Each (resolution, configuration, repeat) runs in an isolated OS subprocess with a
dedicated TORCHINDUCTOR_CACHE_DIR and strict zero-residual VRAM teardown.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EAGER_NAME = "B0. Native Eager (NCHW)"
NHWC_BASE_NAME = "B1. NHWC Static (Baseline, no surgery)"
FULL_STATIC_NAME = "Full. Ours v2: Surgery + Static (M1~M7)"

# 切斷過長殘差融合鏈的 Inductor 融合上限設定（相容 PyTorch 2.4+ 與舊版，僅在 M7 開啟時套用）
_DEFAULT_ACC_READS = getattr(torch._inductor.config, "realize_acc_reads_threshold", None)
_DEFAULT_MAX_FUSION_SIZE = getattr(torch._inductor.config, "max_fusion_size", None)
SURGERY_ACC_READS_THRESHOLD = 4
SURGERY_MAX_FUSION_SIZE = 12


def _set_surgery_fusion_limit(enable: bool) -> None:
    """動態開啟或還原 TorchInductor 融合上限，避免長殘差鏈打穿 L2 Cache"""
    if _DEFAULT_ACC_READS is not None:
        torch._inductor.config.realize_acc_reads_threshold = (
            SURGERY_ACC_READS_THRESHOLD if enable else _DEFAULT_ACC_READS
        )
    elif _DEFAULT_MAX_FUSION_SIZE is not None:
        torch._inductor.config.max_fusion_size = (
            SURGERY_MAX_FUSION_SIZE if enable else _DEFAULT_MAX_FUSION_SIZE
        )
    elif enable:
        print(
            "  ⚠️ [警告] 當前 PyTorch 版本未找到 realize_acc_reads_threshold 或 max_fusion_size，跳過融合上限設定。",
            flush=True,
        )


# ==============================================================================
# 0. 消融實驗組態定義 (7 大手術組件完全解耦)
# ==============================================================================
@dataclass(frozen=True)
class SurgeryConfig:
    m1_gdfn_pad: bool = False        # M1: GDFN 隱藏通道補零對齊 8 倍數 (128/256/512/1024)
    m2_linear_1x1: bool = False      # M2: 1x1 Conv2d 轉零拷貝 Linear1x1NHWC
    m3_updown_fold: bool = False     # M3: Downsample(4x4) 與 Upsample(6x6) 權重折疊
    m4_nhwc_ln: bool = False         # M4: LayerNormNHWC 零拷貝視圖歸一化
    m5_static_temp: bool = False     # M5: MDTA 動態 temperature 靜態常數化
    m6_boundary_pad: bool = False    # M6: 首尾 3->4 通道補零全程 NHWC
    m7_fusion_limit: bool = False    # M7: TorchInductor 融合鏈上限治理


FULL_CFG = SurgeryConfig(
    m1_gdfn_pad=True,
    m2_linear_1x1=True,
    m3_updown_fold=True,
    m4_nhwc_ln=True,
    m5_static_temp=True,
    m6_boundary_pad=True,
    m7_fusion_limit=True,
)


@dataclass(frozen=True)
class ExperimentSpec:
    code: str
    name: str
    track: str          # "baseline" | "cumulative" | "loo" | "graph"
    target_mod: str     # 對應測試的核心組件代號 (M1~M7)
    kind: str           # "eager" | "nhwc_surgery"
    compile_mode: str   # "none" | "default" | "reduce-overhead"
    cfg: SurgeryConfig


def build_ablation_specs(ablation_set: str = "all") -> list[ExperimentSpec]:
    baselines = [
        ExperimentSpec("B0", EAGER_NAME, "baseline", "-", "eager", "none", SurgeryConfig()),
        ExperimentSpec("B1", NHWC_BASE_NAME, "baseline", "-", "nhwc_surgery", "default", SurgeryConfig()),
    ]

    # 軌道 A：漸進式累加消融 (從 NHWC Static 基線依序疊加 M2 -> M1 -> M3 -> M4 -> M5 -> M6 -> M7)
    cumulative = [
        ExperimentSpec(
            "A1", "A1. +M2 (1x1 Conv -> Linear)", "cumulative", "M2", "nhwc_surgery", "default",
            SurgeryConfig(m2_linear_1x1=True),
        ),
        ExperimentSpec(
            "A2", "A2. +M1 (GDFN Align-8 Pad)", "cumulative", "M1", "nhwc_surgery", "default",
            SurgeryConfig(m2_linear_1x1=True, m1_gdfn_pad=True),
        ),
        ExperimentSpec(
            "A3", "A3. +M3 (Up/Down Re-param)", "cumulative", "M3", "nhwc_surgery", "default",
            SurgeryConfig(m2_linear_1x1=True, m1_gdfn_pad=True, m3_updown_fold=True),
        ),
        ExperimentSpec(
            "A4", "A4. +M4 (LayerNormNHWC)", "cumulative", "M4", "nhwc_surgery", "default",
            SurgeryConfig(m2_linear_1x1=True, m1_gdfn_pad=True, m3_updown_fold=True, m4_nhwc_ln=True),
        ),
        ExperimentSpec(
            "A5", "A5. +M5 (Static Temperature)", "cumulative", "M5", "nhwc_surgery", "default",
            SurgeryConfig(
                m2_linear_1x1=True, m1_gdfn_pad=True, m3_updown_fold=True, m4_nhwc_ln=True, m5_static_temp=True
            ),
        ),
        ExperimentSpec(
            "A6", "A6. +M6 (Boundary 3->4Ch Pad)", "cumulative", "M6", "nhwc_surgery", "default",
            SurgeryConfig(
                m2_linear_1x1=True, m1_gdfn_pad=True, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=True,
            ),
        ),
    ]

    full_specs = [
        ExperimentSpec("Full", FULL_STATIC_NAME, "cumulative", "M7", "nhwc_surgery", "default", FULL_CFG),
    ]

    # 軌道 B：單項剔除消融 (Leave-One-Out：從 Full 中每次僅移除 1 項)
    loo = [
        ExperimentSpec(
            "L1", "L1. Full w/o M1 (No GDFN Pad)", "loo", "M1", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=False, m2_linear_1x1=True, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=True, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L2", "L2. Full w/o M2 (No 1x1 Linear)", "loo", "M2", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=False, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=True, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L3", "L3. Full w/o M3 (No Up/Down Fold)", "loo", "M3", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=True, m3_updown_fold=False,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=True, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L4", "L4. Full w/o M4 (No NHWC LN)", "loo", "M4", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=True, m3_updown_fold=True,
                m4_nhwc_ln=False, m5_static_temp=True, m6_boundary_pad=True, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L5", "L5. Full w/o M5 (No Static Temp)", "loo", "M5", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=True, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=False, m6_boundary_pad=True, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L6", "L6. Full w/o M6 (No Boundary Pad)", "loo", "M6", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=True, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=False, m7_fusion_limit=True,
            ),
        ),
        ExperimentSpec(
            "L7", "L7. Full w/o M7 (No Fusion Limit)", "loo", "M7", "nhwc_surgery", "default",
            SurgeryConfig(
                m1_gdfn_pad=True, m2_linear_1x1=True, m3_updown_fold=True,
                m4_nhwc_ln=True, m5_static_temp=True, m6_boundary_pad=True, m7_fusion_limit=False,
            ),
        ),
    ]

    graph_spec = [
        ExperimentSpec(
            "Full-RO", "Full+RO. Surgery + Reduce-Overhead", "graph", "CUDA-Graph",
            "nhwc_surgery", "reduce-overhead", FULL_CFG,
        ),
    ]

    if ablation_set == "cumulative":
        return baselines + cumulative + full_specs
    elif ablation_set == "loo":
        return baselines + full_specs + loo
    return baselines + cumulative + full_specs + loo + graph_spec


# ==============================================================================
# 1. 模型載入與環境隔離控制
# ==============================================================================
def build_restormer(arch_path: Path, task: str, weights: Path | None) -> nn.Module:
    """使用 run_path 載入 Restormer 架構，避開 Colab/新版 PyTorch 下 basicsr 相依衝突"""
    cls = run_path(str(arch_path))["Restormer"]
    model = cls(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias" if task == "motion_deblur" else "BiasFree",
        dual_pixel_task=False,
    )
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {weights}")
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("params", checkpoint)
        model.load_state_dict(state_dict, strict=True)
    return model.eval()


def setup_fair_environment(seed: int = 2026, cudnn_benchmark: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = cudnn_benchmark


def strict_gpu_and_dynamo_teardown(assert_zero_alloc: bool = True) -> None:
    """徹底清空 TorchDynamo 圖快取、cuBLAS Workspace、CUDA Graph 記憶體池與 PyTorch 顯存"""
    _set_surgery_fusion_limit(False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    torch._dynamo.reset()
    if hasattr(torch._dynamo, "utils") and hasattr(torch._dynamo.utils, "counters"):
        torch._dynamo.utils.counters.clear()
    if torch.cuda.is_available() and hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        if assert_zero_alloc:
            rem_bytes = torch.cuda.memory_allocated()
            assert rem_bytes == 0, (
                f"[隔離驗證失敗] 實驗結束後仍有 {rem_bytes / (1024**2):.2f} MiB 顯存未釋放！"
            )


# ==============================================================================
# 2. 核心方法：7 大零訓練、數學等價硬體友善架構手術 (可獨立開關)
# ==============================================================================
class Linear1x1NHWC(nn.Module):
    """M2：在 NHWC 下將 1x1 Conv2d 轉為零拷貝 nn.Linear，直連 cuBLAS GEMM"""

    def __init__(self, conv1x1: nn.Conv2d):
        super().__init__()
        assert conv1x1.kernel_size == (1, 1) and conv1x1.groups == 1
        self.linear = nn.Linear(
            conv1x1.in_channels,
            conv1x1.out_channels,
            bias=(conv1x1.bias is not None),
        )
        with torch.no_grad():
            self.linear.weight.copy_(conv1x1.weight.squeeze(-1).squeeze(-1))
            if conv1x1.bias is not None:
                self.linear.bias.copy_(conv1x1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x.permute(0, 2, 3, 1))
        return out.permute(0, 3, 1, 2)


class LayerNormNHWC(nn.Module):
    """M4：NHWC 零拷貝視圖歸一化，消除 einops 維度重排並啟用單趟歸約"""

    def __init__(self, orig_ln: nn.Module):
        super().__init__()
        body = orig_ln.body
        dim = body.weight.numel()
        has_bias = hasattr(body, "bias") and body.bias is not None
        self.has_bias = has_bias

        if has_bias:
            self.ln = nn.LayerNorm(dim, eps=1e-5, bias=True)
            with torch.no_grad():
                self.ln.weight.copy_(body.weight.reshape(-1))
                self.ln.bias.copy_(body.bias.reshape(-1))
        else:
            self.weight = nn.Parameter(body.weight.detach().reshape(-1).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_nhwc = x.permute(0, 2, 3, 1)
        if self.has_bias:
            out_nhwc = self.ln(x_nhwc)
        else:
            sigma, _ = torch.var_mean(x_nhwc, dim=-1, correction=0, keepdim=True)
            out_nhwc = x_nhwc * torch.rsqrt(sigma + 1e-5) * self.weight
        return out_nhwc.permute(0, 3, 1, 2)


def _ablation_attention_module(attn: nn.Module, to_linear: bool, static_temp: bool) -> None:
    """解耦 M2 (1x1 Conv 轉 Linear1x1NHWC) 與 M5 (動態 temperature 靜態常數化)"""
    if to_linear:
        attn.qkv = Linear1x1NHWC(attn.qkv)
        attn.project_out = Linear1x1NHWC(attn.project_out)

    if static_temp:
        temp_vals = [float(v) for v in attn.temperature.detach().reshape(-1).tolist()]
        del attn._parameters["temperature"]

        if len(set(temp_vals)) == 1:
            temp_scalar = temp_vals[0]

            def _static_scalar_attn_forward(self, x: torch.Tensor) -> torch.Tensor:
                b, c, h, w = x.shape
                qkv = self.qkv_dwconv(self.qkv(x))
                q, k, v = qkv.chunk(3, dim=1)

                c_head = c // self.num_heads
                q = F.normalize(q.reshape(b, self.num_heads, c_head, h * w), dim=-1)
                k = F.normalize(k.reshape(b, self.num_heads, c_head, h * w), dim=-1)
                v = v.reshape(b, self.num_heads, c_head, h * w)

                scores = (q @ k.transpose(-2, -1)) * temp_scalar
                probs = scores.softmax(dim=-1)
                out = (probs @ v).reshape(b, c, h, w)
                return self.project_out(out)

            attn.forward = types.MethodType(_static_scalar_attn_forward, attn)
        else:
            # 讀取必然存在的 qkv_dwconv.weight，避免與 to_linear=False 產生耦合
            ref_w = attn.qkv_dwconv.weight
            attn.register_buffer(
                "static_temp",
                torch.tensor(temp_vals, dtype=ref_w.dtype, device=ref_w.device).view(attn.num_heads, 1, 1),
            )

            def _static_buffer_attn_forward(self, x: torch.Tensor) -> torch.Tensor:
                b, c, h, w = x.shape
                qkv = self.qkv_dwconv(self.qkv(x))
                q, k, v = qkv.chunk(3, dim=1)

                c_head = c // self.num_heads
                q = F.normalize(q.reshape(b, self.num_heads, c_head, h * w), dim=-1)
                k = F.normalize(k.reshape(b, self.num_heads, c_head, h * w), dim=-1)
                v = v.reshape(b, self.num_heads, c_head, h * w)

                scores = (q @ k.transpose(-2, -1)) * self.static_temp
                probs = scores.softmax(dim=-1)
                out = (probs @ v).reshape(b, c, h, w)
                return self.project_out(out)

            attn.forward = types.MethodType(_static_buffer_attn_forward, attn)


def _ablation_gdfn_module(gdfn: nn.Module, pad_align8: bool, to_linear: bool, align: int = 8) -> None:
    """解耦 M1 (GDFN 隱藏通道補零對齊 8 倍數) 與 M2 (1x1 Conv 轉 Linear1x1NHWC)"""
    if pad_align8:
        old_hidden = gdfn.project_out.in_channels
        new_hidden = ((old_hidden + align - 1) // align) * align
        pad = new_hidden - old_hidden
        dim = gdfn.project_in.in_channels

        if pad > 0:
            new_proj_in = nn.Conv2d(dim, new_hidden * 2, 1, bias=(gdfn.project_in.bias is not None))
            new_dwconv = nn.Conv2d(
                new_hidden * 2,
                new_hidden * 2,
                3,
                stride=1,
                padding=1,
                groups=new_hidden * 2,
                bias=(gdfn.dwconv.bias is not None),
            )
            new_proj_out = nn.Conv2d(new_hidden, dim, 1, bias=(gdfn.project_out.bias is not None))

            with torch.no_grad():
                w1, w2 = gdfn.project_in.weight.chunk(2, dim=0)
                new_proj_in.weight.copy_(
                    torch.cat([F.pad(w1, (0, 0, 0, 0, 0, 0, 0, pad)), F.pad(w2, (0, 0, 0, 0, 0, 0, 0, pad))], dim=0)
                )
                if gdfn.project_in.bias is not None:
                    b1, b2 = gdfn.project_in.bias.chunk(2, dim=0)
                    new_proj_in.bias.copy_(torch.cat([F.pad(b1, (0, pad)), F.pad(b2, (0, pad))], dim=0))

                dw1, dw2 = gdfn.dwconv.weight.chunk(2, dim=0)
                new_dwconv.weight.copy_(
                    torch.cat([F.pad(dw1, (0, 0, 0, 0, 0, 0, 0, pad)), F.pad(dw2, (0, 0, 0, 0, 0, 0, 0, pad))], dim=0)
                )
                if gdfn.dwconv.bias is not None:
                    db1, db2 = gdfn.dwconv.bias.chunk(2, dim=0)
                    new_dwconv.bias.copy_(torch.cat([F.pad(db1, (0, pad)), F.pad(db2, (0, pad))], dim=0))

                new_proj_out.weight.copy_(F.pad(gdfn.project_out.weight, (0, 0, 0, 0, 0, pad)))
                if gdfn.project_out.bias is not None:
                    new_proj_out.bias.copy_(gdfn.project_out.bias)

            gdfn.project_in = new_proj_in
            gdfn.dwconv = new_dwconv
            gdfn.project_out = new_proj_out

    if to_linear:
        gdfn.project_in = Linear1x1NHWC(gdfn.project_in)
        gdfn.project_out = Linear1x1NHWC(gdfn.project_out)


def _fuse_downsample_module(ds: nn.Module) -> None:
    """M3A：Conv3x3(s=1, p=1) + PixelUnshuffle(2) 權重折疊為 Conv4x4(s=2, p=1)"""
    conv = ds.body[0]
    c_in = conv.in_channels
    c_mid = conv.out_channels
    w3 = conv.weight
    w4 = torch.zeros(c_mid * 4, c_in, 4, 4, dtype=w3.dtype, device=w3.device)
    with torch.no_grad():
        for dy in range(2):
            for dx in range(2):
                w4[dy * 2 + dx :: 4, :, dy : dy + 3, dx : dx + 3] = w3
    fused = nn.Conv2d(c_in, c_in * 2, kernel_size=4, stride=2, padding=1, bias=False)
    with torch.no_grad():
        fused.weight.copy_(w4)
    ds.body = fused


def _fuse_upsample_module(us: nn.Module) -> None:
    """M3B：Conv3x3(s=1, p=1) + PixelShuffle(2) 權重折疊為 ConvTranspose2d(k=6, s=2, p=2)"""
    conv = us.body[0]
    c_in = conv.in_channels
    c_out = c_in // 2
    w3 = conv.weight
    w6 = torch.zeros(c_in, c_out, 6, 6, dtype=w3.dtype, device=w3.device)
    with torch.no_grad():
        for oy in [-1, 0, 1]:
            for ox in [-1, 0, 1]:
                ky, kx = 1 - oy, 1 - ox
                for dy in range(2):
                    for dx in range(2):
                        ry = 2 * (oy + 1) + dy
                        rx = 2 * (ox + 1) + dx
                        w6[:, :, ry, rx] = w3[dy * 2 + dx :: 4, :, ky, kx].transpose(0, 1)
    fused = nn.ConvTranspose2d(c_in, c_out, kernel_size=6, stride=2, padding=2, bias=False)
    with torch.no_grad():
        fused.weight.copy_(w6)
    us.body = fused


def _pad_boundary_convs(core_model: nn.Module) -> None:
    """M6：首尾 3 通道卷積權重補零擴充為 4 通道，消除首尾 NCHW <-> NHWC 顯式轉置"""
    in_conv = core_model.patch_embed.proj
    if in_conv.in_channels == 3:
        new_in_conv = nn.Conv2d(
            4,
            in_conv.out_channels,
            kernel_size=in_conv.kernel_size,
            stride=in_conv.stride,
            padding=in_conv.padding,
            bias=(in_conv.bias is not None),
        )
        with torch.no_grad():
            new_in_conv.weight.copy_(F.pad(in_conv.weight, (0, 0, 0, 0, 0, 1)))
            if in_conv.bias is not None:
                new_in_conv.bias.copy_(in_conv.bias)
        core_model.patch_embed.proj = new_in_conv

    out_conv = core_model.output
    if out_conv.out_channels == 3:
        new_out_conv = nn.Conv2d(
            out_conv.in_channels,
            4,
            kernel_size=out_conv.kernel_size,
            stride=out_conv.stride,
            padding=out_conv.padding,
            bias=(out_conv.bias is not None),
        )
        with torch.no_grad():
            new_out_conv.weight.copy_(F.pad(out_conv.weight, (0, 0, 0, 0, 0, 0, 0, 1)))
            if out_conv.bias is not None:
                new_out_conv.bias.copy_(F.pad(out_conv.bias, (0, 1)))
        core_model.output = new_out_conv


class FullNHWCRestormer(nn.Module):
    """M6 包裝器：首尾 3 通道補零為 4 通道後，從輸入到輸出 100% 全程 NHWC 執行"""

    def __init__(self, core_model: nn.Module):
        super().__init__()
        self.core = core_model
        self.core.to(memory_format=torch.channels_last)

    def forward(self, inp_img: torch.Tensor) -> torch.Tensor:
        inp_4ch = F.pad(inp_img, (0, 0, 0, 0, 0, 1)).to(memory_format=torch.channels_last)

        inp_enc_level1 = self.core.patch_embed(inp_4ch)
        out_enc_level1 = self.core.encoder_level1(inp_enc_level1)
        inp_enc_level2 = self.core.down1_2(out_enc_level1)
        out_enc_level2 = self.core.encoder_level2(inp_enc_level2)
        inp_enc_level3 = self.core.down2_3(out_enc_level2)
        out_enc_level3 = self.core.encoder_level3(inp_enc_level3)
        inp_enc_level4 = self.core.down3_4(out_enc_level3)
        latent = self.core.latent(inp_enc_level4)

        inp_dec_level3 = self.core.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.core.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.core.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.core.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.core.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.core.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.core.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.core.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.core.refinement(out_dec_level1)
        if self.core.dual_pixel_task:
            out_dec_level1 = out_dec_level1 + self.core.skip_conv(inp_enc_level1)
            out = self.core.output(out_dec_level1)[:, :3, :, :].contiguous()
        else:
            out = self.core.output(out_dec_level1)[:, :3, :, :].contiguous() + inp_img
        return out


def _replace_layernorm_modules(module: nn.Module) -> None:
    """遞迴將所有 Restormer LayerNorm 替換為 LayerNormNHWC"""
    for name, child in list(module.named_children()):
        if child.__class__.__name__ == "LayerNorm" and hasattr(child, "body"):
            setattr(module, name, LayerNormNHWC(child))
        else:
            _replace_layernorm_modules(child)


def apply_ablation_surgery(model: nn.Module, cfg: SurgeryConfig) -> tuple[nn.Module, bool]:
    """依據 SurgeryConfig 獨立套用指定手術，回傳 (處理後模型, 外部輸入是否需轉 channels_last)"""
    opt_model = copy.deepcopy(model)

    if cfg.m4_nhwc_ln:
        _replace_layernorm_modules(opt_model)

    for _, module in opt_model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name == "FeedForward":
            _ablation_gdfn_module(module, pad_align8=cfg.m1_gdfn_pad, to_linear=cfg.m2_linear_1x1, align=8)
        elif cls_name == "Attention":
            _ablation_attention_module(module, to_linear=cfg.m2_linear_1x1, static_temp=cfg.m5_static_temp)
        elif cls_name == "Downsample" and cfg.m3_updown_fold:
            _fuse_downsample_module(module)
        elif cls_name == "Upsample" and cfg.m3_updown_fold:
            _fuse_upsample_module(module)

    if cfg.m2_linear_1x1:
        opt_model.reduce_chan_level3 = Linear1x1NHWC(opt_model.reduce_chan_level3)
        opt_model.reduce_chan_level2 = Linear1x1NHWC(opt_model.reduce_chan_level2)

    if cfg.m6_boundary_pad:
        _pad_boundary_convs(opt_model)
        return FullNHWCRestormer(opt_model), False
    else:
        opt_model.to(memory_format=torch.channels_last)
        return opt_model, True


# ==============================================================================
# 3. 階段一與階段二：獨立模組隔離驗證 + 全消融組態 FP32 代數無損驗證
# ==============================================================================
def compute_error_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float, float]:
    p = pred.contiguous().float()
    t = target.contiguous().float()
    diff = p - t
    max_err = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff ** 2)).item())
    psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-12))
    return max_err, rmse, psnr


def _unit_test_submodules_scope(arch_path: Path, task: str, weights: Path | None, device: str = "cuda") -> None:
    setup_fair_environment(2026, cudnn_benchmark=False)
    base = build_restormer(arch_path, task, weights).to(device)

    with torch.inference_mode():
        # 1. 獨立驗證 M1 + M2: GDFN (C=48, 127->128 & C=384, 1021->1024)
        for block, c_dim in [(base.encoder_level1[0], 48), (base.latent[0], 384)]:
            x_test = torch.rand(1, c_dim, 32, 32, device=device)
            orig_ffn = copy.deepcopy(block.ffn)
            surg_ffn = copy.deepcopy(block.ffn)
            _ablation_gdfn_module(surg_ffn, pad_align8=True, to_linear=True, align=8)
            surg_ffn.to(device=device, memory_format=torch.channels_last)

            y1 = orig_ffn(x_test)
            y2 = surg_ffn(x_test.to(memory_format=torch.channels_last))
            max_err, rmse, _ = compute_error_metrics(y2, y1)
            assert y2.is_contiguous(memory_format=torch.channels_last), "GDFN 輸出未保持 NHWC 連續性！"
            assert max_err < 1e-5, f"GDFN 獨立驗證失敗: {max_err}"
            print(f"  ✓ 模組 M1+M2 [GDFN Pad+Linear | C={c_dim:<3d}]: MaxErr={max_err:.3e} | RMSE={rmse:.3e}")

        # 2. 獨立驗證 M2 + M5: MDTA (Linear1x1NHWC + 靜態常數 temperature)
        x_mdta = torch.rand(1, 48, 32, 32, device=device)
        orig_attn = copy.deepcopy(base.encoder_level1[0].attn)
        surg_attn = copy.deepcopy(base.encoder_level1[0].attn)
        _ablation_attention_module(surg_attn, to_linear=True, static_temp=True)
        surg_attn.to(device=device, memory_format=torch.channels_last)

        y1 = orig_attn(x_mdta)
        y2 = surg_attn(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert y2.is_contiguous(memory_format=torch.channels_last), "MDTA 輸出未保持 NHWC 連續性！"
        assert max_err < 1e-5, f"MDTA 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M2+M5 [MDTA Linear+Temp| C=48 ]  : MaxErr={max_err:.3e} | RMSE={rmse:.3e}")

        # 3. 獨立驗證 M3A: Downsample (Conv3x3 + PixelUnshuffle -> Conv4x4 s=2)
        orig_ds = copy.deepcopy(base.down1_2)
        surg_ds = copy.deepcopy(base.down1_2)
        _fuse_downsample_module(surg_ds)
        surg_ds.to(device=device, memory_format=torch.channels_last)

        y1 = orig_ds(x_mdta)
        y2 = surg_ds(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert max_err < 1e-5, f"Downsample 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M3A   [Downsample 4x4 Fold]     : MaxErr={max_err:.3e} | RMSE={rmse:.3e}")

        # 4. 獨立驗證 M3B: Upsample (Conv3x3 + PixelShuffle -> ConvTranspose2d 6x6 s=2)
        x_up = torch.rand(1, 96, 16, 16, device=device)
        orig_us = copy.deepcopy(base.up2_1)
        surg_us = copy.deepcopy(base.up2_1)
        _fuse_upsample_module(surg_us)
        surg_us.to(device=device, memory_format=torch.channels_last)

        y1 = orig_us(x_up)
        y2 = surg_us(x_up.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert max_err < 1e-5, f"Upsample 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M3B   [Upsample 6x6 TransConv]  : MaxErr={max_err:.3e} | RMSE={rmse:.3e}")

        # 5. 獨立驗證 M4: LayerNormNHWC
        orig_ln = copy.deepcopy(base.encoder_level1[0].norm1)
        surg_ln = LayerNormNHWC(orig_ln).to(device=device, memory_format=torch.channels_last)
        y1 = orig_ln(x_mdta)
        y2 = surg_ln(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert max_err < 1e-5, f"LayerNormNHWC 獨立驗證失敗: {max_err}"
        ln_label = "WithBias" if task == "motion_deblur" else "BiasFree"
        print(f"  ✓ 模組 M4    [LayerNormNHWC {ln_label:<8s}]: MaxErr={max_err:.3e} | RMSE={rmse:.3e}")

        # 6. 獨立驗證 M6: 首尾 3->4 通道補零卷積
        x_rgb = torch.rand(1, 3, 32, 32, device=device)
        orig_pe = copy.deepcopy(base.patch_embed)
        orig_out = copy.deepcopy(base.output)
        surg_boundary_holder = copy.deepcopy(base)
        _pad_boundary_convs(surg_boundary_holder)
        surg_pe = surg_boundary_holder.patch_embed.to(device=device, memory_format=torch.channels_last)
        surg_out = surg_boundary_holder.output.to(device=device, memory_format=torch.channels_last)

        y1_pe = orig_pe(x_rgb)
        y2_pe = surg_pe(F.pad(x_rgb, (0, 0, 0, 0, 0, 1)).to(memory_format=torch.channels_last))
        max_err_pe, rmse_pe, _ = compute_error_metrics(y2_pe, y1_pe)
        assert max_err_pe < 1e-5, f"Boundary In 3->4 Pad 獨立驗證失敗: {max_err_pe}"

        x_out_in = torch.rand(1, orig_out.in_channels, 32, 32, device=device)
        y1_out = orig_out(x_out_in)
        y2_out = surg_out(x_out_in.to(memory_format=torch.channels_last))[:, :3, :, :].contiguous()
        max_err_out, rmse_out, _ = compute_error_metrics(y2_out, y1_out)
        assert max_err_out < 1e-5, f"Boundary Out 3->4 Pad 獨立驗證失敗: {max_err_out}"
        print(
            f"  ✓ 模組 M6    [Boundary 3->4Ch Pad]     : InErr={max_err_pe:.3e} | OutErr={max_err_out:.3e}"
        )


def _full_ablation_fp32_scope(
    arch_path: Path,
    task: str,
    weights: Path | None,
    resolutions: list[int],
    specs: list[ExperimentSpec],
    device: str = "cuda",
) -> None:
    setup_fair_environment(2026, cudnn_benchmark=False)
    orig_model = build_restormer(arch_path, task, weights).to(device)
    verify_res = resolutions[0]
    x_ref = torch.rand(1, 3, verify_res, verify_res, device=device, dtype=torch.float32)

    with torch.inference_mode():
        y_ref = orig_model(x_ref).clone()

    # 去重檢查所有消融 SurgeryConfig 的 FP32 代數等價性
    seen_cfgs: set[SurgeryConfig] = set()
    for spec in specs:
        if spec.kind == "eager" or spec.cfg in seen_cfgs:
            continue
        seen_cfgs.add(spec.cfg)
        surg_model, need_nhwc_in = apply_ablation_surgery(orig_model, spec.cfg)
        surg_model = surg_model.to(device).eval()
        x_in = x_ref.to(memory_format=torch.channels_last) if need_nhwc_in else x_ref
        with torch.inference_mode():
            y_surg = surg_model(x_in)
            max_err, rmse, psnr = compute_error_metrics(y_surg, y_ref)
            assert max_err < 1e-4, f"[{spec.name} @ {verify_res}x{verify_res}] FP32 驗證失敗: {max_err}"
            print(
                f"  ✓ 消融組態 FP32 [{spec.name:<38s} | {verify_res}p]: "
                f"MaxErr={max_err:.3e} | PSNR={psnr:.1f} dB"
            )
        del surg_model

    with torch.inference_mode():
        mutation_diff = float((y_ref - orig_model(x_ref)).abs().max().item())
        assert mutation_diff == 0.0, f"原模型被意外修改！Diff={mutation_diff}"
        print(f"  ✓ 原模型防篡改檢查 (DeepCopy)                          : Diff={mutation_diff:.1e} (完全無污染)")


def verify_all_modules_and_resolutions(
    arch_path: Path,
    task: str,
    weights: Path | None,
    resolutions: list[int],
    specs: list[ExperimentSpec],
    device: str = "cuda",
) -> None:
    print("==================================================================")
    print(" [階段一] 六大架構手術組件獨立模組隔離等價驗證 (FP32 Unit Verification)")
    print("==================================================================")
    _unit_test_submodules_scope(arch_path=arch_path, task=task, weights=weights, device=device)
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)

    print("\n==================================================================")
    print(" [階段二] 全部消融組態 FP32 代數無損等價 & 原模型防篡改驗證")
    print("==================================================================")
    _full_ablation_fp32_scope(
        arch_path=arch_path, task=task, weights=weights, resolutions=resolutions, specs=specs, device=device
    )
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)
    print()


# ==============================================================================
# 4. 階段三：嚴格隔離、零殘留之單組 Benchmark 執行器
# ==============================================================================
def build_experiment_model(spec: ExperimentSpec, base_model: nn.Module, x_nchw: torch.Tensor, device: str):
    """每次皆透過深拷貝或獨立實例建構目標模型，絕不就地修改 base_model 或 x_nchw"""
    if spec.kind == "eager":
        return base_model, x_nchw, False

    _set_surgery_fusion_limit(spec.cfg.m7_fusion_limit)
    surg, need_nhwc_in = apply_ablation_surgery(base_model, spec.cfg)
    surg = surg.to(device).eval().half()
    x_input = x_nchw.to(memory_format=torch.channels_last) if need_nhwc_in else x_nchw
    compiled = torch.compile(surg, dynamic=False, mode=spec.compile_mode)
    return compiled, x_input, True


def _isolated_benchmark_inner(
    arch_path: Path,
    task: str,
    weights: Path | None,
    res: int,
    spec: ExperimentSpec,
    exp_idx: int,
    warmup: int,
    iters: int,
    device: str,
) -> dict:
    """將單組基準測試的 GPU 物件隔離於獨立作用域，確保離開函式時立即釋放所有 CUDA 張量"""
    name = spec.name
    setup_fair_environment(2026, cudnn_benchmark=True)

    # 1. 產生 Native Eager FP16 參考基準後立刻移至 CPU，避免佔用測試期間的 VRAM
    base_model = build_restormer(arch_path, task, weights).half().to(device)
    x_nchw = torch.rand((1, 3, res, res), device=device, dtype=torch.float16)
    with torch.inference_mode():
        ref_fp16_cpu = base_model(x_nchw).detach().cpu()
        torch.cuda.synchronize()
        if not bool(torch.isfinite(ref_fp16_cpu).all().item()):
            raise RuntimeError("Eager reference output contains non-finite values")

    # 2. 建構目標模型並徹底釋放原始副本，確保所有組別從「單一目標模型 + 輸入」的公平起點量測 VRAM
    model, x_input, is_compiled = build_experiment_model(spec, base_model, x_nchw, device)
    if model is not base_model:
        base_model = None
    if x_input is not x_nchw:
        x_nchw = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    model_vram_mib = torch.cuda.memory_allocated() / (1024 ** 2)

    # 3. 離線編譯與首次執行階段
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        first_out_cpu = model(x_input).detach().cpu()
    torch.cuda.synchronize()
    compile_and_first_run_s = time.perf_counter() - t0 if is_compiled else 0.0

    # 4A. 第一次輸出數值校驗
    err1, rmse1, _ = compute_error_metrics(first_out_cpu, ref_fp16_cpu)
    assert err1 < 2e-2 and rmse1 < 2e-3, (
        f"[{res}x{res} | {name}] 首次輸出誤差異常: MaxErr={err1}, RMSE={rmse1}"
    )
    del first_out_cpu

    # 5. 硬體與記憶體預熱階段 (Warmup Phase，完成 CUDA Graph 捕捉)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x_input)
        torch.cuda.synchronize()

    total_peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 6. 精準 CUDA Event 時間與穩態峰值 VRAM 量測
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for a, b in zip(starts, ends):
            a.record()
            _ = model(x_input)
            b.record()
        torch.cuda.synchronize()

    steady_peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    latencies = [a.elapsed_time(b) for a, b in zip(starts, ends)]
    p95_idx = math.ceil(0.95 * len(latencies)) - 1

    # 4B. 最終回放輸出數值校驗
    with torch.inference_mode():
        last_out_cpu = model(x_input).detach().cpu()
    torch.cuda.synchronize()

    err_last, rmse_last, psnr_last = compute_error_metrics(last_out_cpu, ref_fp16_cpu)
    assert err_last < 2e-2 and rmse_last < 2e-3, (
        f"[{res}x{res} | {name}] Graph 回放後輸出誤差異常: MaxErr={err_last}, RMSE={rmse_last}"
    )

    return {
        "status": "OK",
        "resolution": f"{res}x{res}",
        "res_int": res,
        "exp_idx": exp_idx,
        "code": spec.code,
        "track": spec.track,
        "target_mod": spec.target_mod,
        "configuration": name,
        "median_ms": round(statistics.median(latencies), 3),
        "mean_ms": round(statistics.mean(latencies), 3),
        "p95_ms": round(sorted(latencies)[p95_idx], 3),
        "compile_and_first_run_s": round(compile_and_first_run_s, 3),
        "model_vram_mib": round(model_vram_mib, 1),
        "total_peak_vram_mib": round(total_peak_vram_mib, 1),
        "steady_vram_mib": round(steady_peak_vram_mib, 1),
        "max_abs_err": err_last,
        "rmse": rmse_last,
        "psnr_vs_eager_db": round(psnr_last, 2),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }


def run_single_isolated_benchmark(
    arch_path: Path,
    task: str,
    weights: Path | None,
    res: int,
    spec: ExperimentSpec,
    exp_idx: int,
    warmup: int = 20,
    iters: int = 100,
    cooldown_s: float = 1.5,
    device: str = "cuda",
) -> dict:
    name = spec.name
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)

    prev_cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    isolated_cache_dir = tempfile.mkdtemp(prefix=f"inductor_r{res}_e{exp_idx}_")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = isolated_cache_dir

    err_msg = None
    result = None
    try:
        result = _isolated_benchmark_inner(
            arch_path=arch_path,
            task=task,
            weights=weights,
            res=res,
            spec=spec,
            exp_idx=exp_idx,
            warmup=warmup,
            iters=iters,
            device=device,
        )
    except (RuntimeError, AssertionError) as exc:
        err_msg = str(exc)
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
    finally:
        strict_gpu_and_dynamo_teardown(assert_zero_alloc=(err_msg is None))
        if prev_cache_dir is None:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = prev_cache_dir
        shutil.rmtree(isolated_cache_dir, ignore_errors=True)
        if cooldown_s > 0:
            time.sleep(cooldown_s)

    if result is None:
        print(f"  ⚠️ [{res}x{res} | {name}] 執行異常: {err_msg}", flush=True)
        result = {
            "status": "FAILED",
            "error": err_msg,
            "resolution": f"{res}x{res}",
            "res_int": res,
            "exp_idx": exp_idx,
            "code": spec.code,
            "track": spec.track,
            "target_mod": spec.target_mod,
            "configuration": name,
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "compile_and_first_run_s": None,
            "model_vram_mib": None,
            "total_peak_vram_mib": None,
            "steady_vram_mib": None,
            "max_abs_err": None,
            "rmse": None,
            "psnr_vs_eager_db": None,
        }

    return result


# ==============================================================================
# 5. 純 Python 消融分析報表格式化與 CLI 進入點
# ==============================================================================
def format_resolution_table(rows: list[dict]) -> str:
    header = (
        f"{'Configuration':<42} {'Runs':>5} {'Median(ms)':>10} {'P95(ms)':>8} "
        f"{'vs Eager':>9} {'vs NHWC':>8} {'Comp(s)':>8} {'SteadyVRAM':>10} {'PeakVRAM':>10} {'PSNR(dB)':>9}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for r in rows:
        runs_str = f"{r['successful_runs']}/{r['requested_runs']}"
        if r["median_ms"] is None:
            lines.append(
                f"{r['configuration']:<42} {runs_str:>5} {'FAILED':>10} {'-':>8} "
                f"{'-':>9} {'-':>8} {'-':>8} {'-':>10} {'-':>10} {'-':>9}"
            )
        else:
            vs_eager = f"{r['speedup_vs_eager']:.2f}x" if r["speedup_vs_eager"] is not None else "n/a"
            vs_nhwc = f"{r['speedup_vs_nhwc_base']:.2f}x" if r["speedup_vs_nhwc_base"] is not None else "n/a"
            lines.append(
                f"{r['configuration']:<42} {runs_str:>5} {r['median_ms']:>10.2f} {r['p95_ms']:>8.2f} "
                f"{vs_eager:>9} {vs_nhwc:>8} {r['compile_and_first_run_s']:>8.2f} "
                f"{r['steady_vram_mib']:>9.1f}M {r['total_peak_vram_mib']:>9.1f}M {r['psnr_vs_eager_db']:>9.2f}"
            )
    lines.append(sep)
    return "\n".join(lines)


def format_ablation_insights(rows: list[dict]) -> str:
    """輸出漸進式累加邊際加速表 (Track A) 與單項剔除貢獻分析表 (Track B)"""
    by_code = {r["code"]: r for r in rows if r["median_ms"] is not None}
    out_lines: list[str] = []

    # 1. Track A: 漸進式累加分析
    cum_order = ["B1", "A1", "A2", "A3", "A4", "A5", "A6", "Full"]
    avail_cum = [c for c in cum_order if c in by_code]
    if len(avail_cum) >= 2:
        h1 = (
            f"{'Track A: 漸進式累加路徑':<42} {'Median(ms)':>10} {'Step Δ(ms)':>11} "
            f"{'Step增益':>9} {'累計vs B1':>10} {'累計vs Eager':>12}"
        )
        s1 = "-" * len(h1)
        out_lines.extend(["\n[消融分析 A] 漸進式累加邊際加速軌跡 (Cumulative Addition)", s1, h1, s1])
        prev_ms = None
        for code in avail_cum:
            r = by_code[code]
            ms = r["median_ms"]
            if prev_ms is None:
                step_delta = "-"
                step_sp = "-"
            else:
                delta = ms - prev_ms
                step_delta = f"{delta:+.2f} ms"
                step_sp = f"{prev_ms / ms:.3f}x"
            vs_b1 = f"{r['speedup_vs_nhwc_base']:.3f}x" if r["speedup_vs_nhwc_base"] else "n/a"
            vs_eg = f"{r['speedup_vs_eager']:.3f}x" if r["speedup_vs_eager"] else "n/a"
            out_lines.append(
                f"{r['configuration']:<42} {ms:>10.2f} {step_delta:>11} {step_sp:>9} {vs_b1:>10} {vs_eg:>12}"
            )
            prev_ms = ms
        out_lines.append(s1)

    # 2. Track B: 單項剔除淨貢獻分析 (Leave-One-Out)
    loo_order = ["L1", "L2", "L3", "L4", "L5", "L6", "L7"]
    avail_loo = [c for c in loo_order if c in by_code]
    if "Full" in by_code and avail_loo:
        full_r = by_code["Full"]
        full_ms = full_r["median_ms"]
        full_comp = full_r["compile_and_first_run_s"]
        full_peak = full_r["total_peak_vram_mib"]

        h2 = (
            f"{'Track B: 單項剔除組別':<40} {'組件':>4} {'w/o 延遲':>10} "
            f"{'淨加速 ΔT_i':>12} {'移除退化':>9} {'ΔComp(s)':>10} {'ΔPeakVRAM':>11}"
        )
        s2 = "-" * len(h2)
        out_lines.extend(
            [f"\n[消融分析 B] 單項剔除不可替代淨貢獻 (基準 Full = {full_ms:.2f} ms)", s2, h2, s2]
        )
        for code in avail_loo:
            r = by_code[code]
            dt = r["median_ms"] - full_ms  # 正值代表該組件為系統省下的毫秒數
            slowdown_pct = (dt / full_ms) * 100.0
            d_comp = full_comp - r["compile_and_first_run_s"]
            d_peak = full_peak - r["total_peak_vram_mib"]
            out_lines.append(
                f"{r['configuration']:<40} {r['target_mod']:>4} {r['median_ms']:>10.2f} "
                f"{dt:>+10.2f}ms {slowdown_pct:>+8.2f}% {d_comp:>+9.2f}s {d_peak:>+10.1f}M"
            )
        out_lines.append(s2)

    return "\n".join(out_lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--resolutions", type=int, nargs="+", default=[512], help="Default: 512")
    p.add_argument(
        "--ablation-set",
        choices=("all", "cumulative", "loo"),
        default="all",
        help="Run all 17 configs (default), cumulative-only (9), or leave-one-out-only (10)",
    )
    p.add_argument("--task", choices=("gaussian_color", "motion_deblur", "real_denoise"), default="gaussian_color")
    p.add_argument("--weights", type=Path, default=None, help="Optional official .pth checkpoint")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3, help="Independent runs per configuration; default 3")
    p.add_argument("--cooldown", type=float, default=1.5, help="Cooldown seconds between runs")
    p.add_argument("--outdir", type=Path, default=Path("surgery_ablation_512_results"))
    p.add_argument("--no-subprocess", action="store_true", help="Run in current process instead of OS subprocesses")
    p.add_argument("--skip-verify", action="store_true", help="Skip Phase 1 & 2 unit/FP32 verification")
    # Internal worker arguments
    p.add_argument("--single-res", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--single-exp", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    for r in args.resolutions:
        if r < 8 or r % 8 != 0:
            p.error(f"--resolutions values must be >= 8 and divisible by 8 (got {r})")
    if args.warmup < 1 or args.iters < 1 or args.repeats < 1:
        p.error("--warmup, --iters, and --repeats must be >= 1")
    return args


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check NVIDIA driver / PyTorch CUDA environment.")

    repo = Path(__file__).resolve().parent
    arch_path = repo / "basicsr/models/archs/restormer_arch.py"
    if not arch_path.is_file():
        raise SystemExit("Place script at the root of the Restormer repository (alongside basicsr/).")

    weight_file = args.weights.expanduser().resolve() if args.weights else None
    if weight_file is not None and not weight_file.is_file():
        raise SystemExit(f"Checkpoint not found: {weight_file}")

    specs = build_ablation_specs(args.ablation_set)
    device = "cuda"

    # 子進程 Worker 模式：僅執行單一 (res, exp_idx) 並將結果寫入 JSON 後退出進程
    if args.single_res is not None and args.single_exp is not None:
        spec = specs[args.single_exp]
        rec = run_single_isolated_benchmark(
            arch_path=arch_path,
            task=args.task,
            weights=weight_file,
            res=args.single_res,
            spec=spec,
            exp_idx=args.single_exp,
            warmup=args.warmup,
            iters=args.iters,
            cooldown_s=0.0,
            device=device,
        )
        args.worker_out.parent.mkdir(parents=True, exist_ok=True)
        args.worker_out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0 if rec["status"] == "OK" else 1

    outdir = args.outdir.resolve()
    log_dir = outdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    use_subprocess = not args.no_subprocess
    print("=== Restormer 7 大架構手術組件拆解消融基準測試 ===")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Task: {args.task} | Weights: {weight_file if weight_file else 'RANDOM (seeded=2026)'}")
    print(f"消融模式: {args.ablation_set} (共 {len(specs)} 組配置) | 解析度: {args.resolutions}")
    print(
        f"隔離模式: {'OS 獨立子進程 + 獨立 Inductor 快取' if use_subprocess else '同進程零殘留顯存斷言 + 獨立快取'}\n"
    )

    if not args.skip_verify:
        verify_all_modules_and_resolutions(
            arch_path=arch_path,
            task=args.task,
            weights=weight_file,
            resolutions=args.resolutions,
            specs=specs,
            device=device,
        )

    print("==================================================================")
    print(" [階段三] 7 大手術組件拆解端到端公平性效能基準測試 (FP16)")
    print("==================================================================")

    all_raw_runs = []
    all_summary_rows = []
    any_failed = False

    for res in args.resolutions:
        print(f"\n▶ 解析度 {res} x {res} (Warmup={args.warmup}, Iters={args.iters}, Repeats={args.repeats}):")
        res_summary_rows = []

        for exp_idx, spec in enumerate(specs):
            name = spec.name
            exp_runs = []
            for rep in range(1, args.repeats + 1):
                print(
                    f"  [{res}x{res} | ({exp_idx+1}/{len(specs)}) {name} | Run {rep}/{args.repeats}] 執行中...",
                    flush=True,
                )
                if use_subprocess:
                    tmp_json = log_dir / f"res{res}_exp{exp_idx}_{spec.code}_run{rep}.json"
                    log_file = log_dir / f"res{res}_exp{exp_idx}_{spec.code}_run{rep}.log"
                    tmp_json.unlink(missing_ok=True)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--single-res", str(res),
                        "--single-exp", str(exp_idx),
                        "--ablation-set", args.ablation_set,
                        "--task", args.task,
                        "--warmup", str(args.warmup),
                        "--iters", str(args.iters),
                        "--worker-out", str(tmp_json),
                    ]
                    if weight_file is not None:
                        cmd += ["--weights", str(weight_file)]
                    with log_file.open("w", encoding="utf-8") as lf:
                        proc = subprocess.run(cmd, cwd=repo, stdout=lf, stderr=subprocess.STDOUT, check=False)

                    if proc.returncode == 0 and tmp_json.is_file():
                        rec = json.loads(tmp_json.read_text(encoding="utf-8"))
                    else:
                        tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
                        rec = {
                            "status": "FAILED",
                            "error": f"Subprocess exit={proc.returncode}: {' | '.join(tail)}",
                            "resolution": f"{res}x{res}",
                            "res_int": res,
                            "exp_idx": exp_idx,
                            "code": spec.code,
                            "track": spec.track,
                            "target_mod": spec.target_mod,
                            "configuration": name,
                            "median_ms": None,
                            "mean_ms": None,
                            "p95_ms": None,
                            "compile_and_first_run_s": None,
                            "model_vram_mib": None,
                            "total_peak_vram_mib": None,
                            "steady_vram_mib": None,
                            "max_abs_err": None,
                            "rmse": None,
                            "psnr_vs_eager_db": None,
                            "log_file": str(log_file),
                        }
                    if args.cooldown > 0:
                        time.sleep(args.cooldown)
                else:
                    rec = run_single_isolated_benchmark(
                        arch_path=arch_path,
                        task=args.task,
                        weights=weight_file,
                        res=res,
                        spec=spec,
                        exp_idx=exp_idx,
                        warmup=args.warmup,
                        iters=args.iters,
                        cooldown_s=args.cooldown,
                        device=device,
                    )

                rec["repeat"] = rep
                exp_runs.append(rec)
                all_raw_runs.append(rec)
                if rec["status"] == "OK":
                    print(
                        f"    -> median={rec['median_ms']:.2f} ms, p95={rec['p95_ms']:.2f} ms, "
                        f"compile={rec['compile_and_first_run_s']:.2f} s, "
                        f"vram(model/steady/peak)={rec['model_vram_mib']:.1f}/{rec['steady_vram_mib']:.1f}/{rec['total_peak_vram_mib']:.1f} MiB",
                        flush=True,
                    )
                else:
                    any_failed = True
                    print(f"    -> FAILED: {rec.get('error', 'Unknown error')}", flush=True)

            ok_runs = [r for r in exp_runs if r["status"] == "OK"]
            if ok_runs:
                row = {
                    "resolution": f"{res}x{res}",
                    "code": spec.code,
                    "track": spec.track,
                    "target_mod": spec.target_mod,
                    "configuration": name,
                    "successful_runs": len(ok_runs),
                    "requested_runs": args.repeats,
                    "median_ms": round(statistics.median(r["median_ms"] for r in ok_runs), 3),
                    "mean_ms": round(statistics.median(r["mean_ms"] for r in ok_runs), 3),
                    "p95_ms": round(statistics.median(r["p95_ms"] for r in ok_runs), 3),
                    "speedup_vs_eager": None,
                    "speedup_vs_nhwc_base": None,
                    "delta_vs_full_ms": None,
                    "compile_and_first_run_s": round(
                        statistics.median(r["compile_and_first_run_s"] for r in ok_runs), 3
                    ),
                    "model_vram_mib": round(statistics.median(r["model_vram_mib"] for r in ok_runs), 1),
                    "steady_vram_mib": round(statistics.median(r["steady_vram_mib"] for r in ok_runs), 1),
                    "total_peak_vram_mib": round(
                        statistics.median(r["total_peak_vram_mib"] for r in ok_runs), 1
                    ),
                    "max_abs_err": f"{max(r['max_abs_err'] for r in ok_runs):.5f}",
                    "rmse": f"{statistics.median(r['rmse'] for r in ok_runs):.6f}",
                    "psnr_vs_eager_db": round(statistics.median(r["psnr_vs_eager_db"] for r in ok_runs), 2),
                }
            else:
                row = {
                    "resolution": f"{res}x{res}",
                    "code": spec.code,
                    "track": spec.track,
                    "target_mod": spec.target_mod,
                    "configuration": name,
                    "successful_runs": 0,
                    "requested_runs": args.repeats,
                    "median_ms": None,
                    "mean_ms": None,
                    "p95_ms": None,
                    "speedup_vs_eager": None,
                    "speedup_vs_nhwc_base": None,
                    "delta_vs_full_ms": None,
                    "compile_and_first_run_s": None,
                    "model_vram_mib": None,
                    "steady_vram_mib": None,
                    "total_peak_vram_mib": None,
                    "max_abs_err": "FAILED",
                    "rmse": "FAILED",
                    "psnr_vs_eager_db": None,
                }
            res_summary_rows.append(row)

        eager_ms = next((r["median_ms"] for r in res_summary_rows if r["code"] == "B0"), None)
        nhwc_ms = next((r["median_ms"] for r in res_summary_rows if r["code"] == "B1"), None)
        full_ms = next((r["median_ms"] for r in res_summary_rows if r["code"] == "Full"), None)
        for r in res_summary_rows:
            if r["median_ms"] is not None and r["median_ms"] > 0:
                if eager_ms is not None:
                    r["speedup_vs_eager"] = round(eager_ms / r["median_ms"], 3)
                if nhwc_ms is not None:
                    r["speedup_vs_nhwc_base"] = round(nhwc_ms / r["median_ms"], 3)
                if full_ms is not None:
                    r["delta_vs_full_ms"] = round(r["median_ms"] - full_ms, 3)

        print(f"\n[{res}x{res} 完整消融基準測試總表]")
        print(format_resolution_table(res_summary_rows))
        print(format_ablation_insights(res_summary_rows))
        all_summary_rows.extend(res_summary_rows)

    csv_path = outdir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_summary_rows)

    summary_payload = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "task": args.task,
        "weights": str(weight_file) if weight_file else "RANDOM",
        "ablation_set": args.ablation_set,
        "resolutions": args.resolutions,
        "warmup": args.warmup,
        "iters": args.iters,
        "repeats": args.repeats,
        "cudnn_benchmark": True,
        "aggregate": all_summary_rows,
    }
    json_path = outdir / "summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (outdir / "runs.json").write_text(json.dumps(all_raw_runs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n✅ 彙整報表已儲存至: {csv_path}")
    print(f"✅ 詳細 JSON 已儲存至: {json_path}")

    drive_dir = Path("/content/drive/MyDrive")
    if drive_dir.is_dir():
        drive_csv = drive_dir / "restormer_surgery_ablation_512_summary.csv"
        shutil.copy2(csv_path, drive_csv)
        print(f"✅ 已同步備份至 Google Drive: {drive_csv}")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())