#!/usr/bin/env python3
"""Whole-Model Layout & Hardware-Friendly Architecture Surgery Benchmark for Restormer (M1~M5).

Evaluates 7 isolated FP16 execution paths across multiple resolutions:
  1. Native Eager (NCHW)
  2. TorchInductor (NCHW Dynamic)
  3. TorchInductor (NCHW Static)
  4. TorchInductor (NHWC Static, no autotune)
  5. ExpC + Max-Autotune (NHWC Static)
  6. Ours: Surgery + Static (default) [M1~M5 + Hybrid NHWC Backbone]
  7. Ours: Surgery + Reduce-Overhead [M1~M5 + Hybrid NHWC Backbone]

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
from pathlib import Path
from runpy import run_path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EAGER_NAME = "1. Native Eager (NCHW)"
AUTOTUNE_NAME = "5. ExpC + Max-Autotune (NHWC Static)"

EXPERIMENT_NAMES = [
    EAGER_NAME,
    "2. TorchInductor (NCHW Dynamic)",
    "3. TorchInductor (NCHW Static)",
    "4. TorchInductor (NHWC Static, no autotune)",
    AUTOTUNE_NAME,
    "6. Ours: Surgery + Static (default)",
    "7. Ours: Surgery + Reduce-Overhead",
]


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
# 2. 核心方法：零訓練、數學等價硬體友善架構手術 (M1 ~ M5 + HybridLayoutRestormer)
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
            device=conv1x1.weight.device,
            dtype=conv1x1.weight.dtype,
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
            # WithBias_LayerNorm 與 PyTorch 原生 nn.LayerNorm 數學完全等價，可觸發單趟 native_layer_norm
            self.ln = nn.LayerNorm(
                dim,
                eps=1e-5,
                bias=True,
                device=body.weight.device,
                dtype=body.weight.dtype,
            )
            with torch.no_grad():
                self.ln.weight.copy_(body.weight.reshape(-1))
                self.ln.bias.copy_(body.bias.reshape(-1))
        else:
            # BiasFree_LayerNorm 分子為 x（未減均值），使用 var_mean + rsqrt 保持 100% 數學無損
            self.weight = nn.Parameter(body.weight.detach().reshape(-1).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_nhwc = x.permute(0, 2, 3, 1)
        if self.has_bias:
            out_nhwc = self.ln(x_nhwc)
        else:
            sigma, _ = torch.var_mean(x_nhwc, dim=-1, correction=0, keepdim=True)
            out_nhwc = x_nhwc * torch.rsqrt(sigma + 1e-5) * self.weight
        return out_nhwc.permute(0, 3, 1, 2)


def _optimize_attention_module(attn: nn.Module) -> None:
    """M2 + M5：1x1 Conv 轉 Linear1x1NHWC，並將動態 temperature 凍結為靜態常數"""
    attn.qkv = Linear1x1NHWC(attn.qkv)
    attn.project_out = Linear1x1NHWC(attn.project_out)

    temp_vals = [float(v) for v in attn.temperature.detach().reshape(-1).tolist()]
    del attn._parameters["temperature"]

    if len(set(temp_vals)) == 1:
        # 單頭或各頭等值時，直接以純 Python float 參與乘法，消除動態廣播與參數追蹤開銷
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
        # 多頭且各頭權重不同時，註冊為非可微常數 buffer 避免參數追蹤開銷
        ref_w = attn.qkv_dwconv.weight
        attn.register_buffer(
            "static_temp",
            torch.tensor(temp_vals, dtype=ref_w.dtype, device=ref_w.device).view(
                attn.num_heads, 1, 1
            ),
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


def _pad_gdfn_module(gdfn: nn.Module, align: int = 8) -> None:
    """M1 + M2：將 GDFN 隱藏通道補零對齊 8 倍數 (128/256/512/1024)，並轉為 Linear1x1NHWC"""
    old_hidden = gdfn.project_out.in_channels
    new_hidden = ((old_hidden + align - 1) // align) * align
    pad = new_hidden - old_hidden
    dim = gdfn.project_in.in_channels
    dev = gdfn.project_in.weight.device
    dt = gdfn.project_in.weight.dtype

    if pad > 0:
        new_proj_in = nn.Conv2d(
            dim, new_hidden * 2, 1, bias=(gdfn.project_in.bias is not None), device=dev, dtype=dt
        )
        new_dwconv = nn.Conv2d(
            new_hidden * 2,
            new_hidden * 2,
            3,
            stride=1,
            padding=1,
            groups=new_hidden * 2,
            bias=(gdfn.dwconv.bias is not None),
            device=dev,
            dtype=dt,
        )
        new_proj_out = nn.Conv2d(
            new_hidden, dim, 1, bias=(gdfn.project_out.bias is not None), device=dev, dtype=dt
        )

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
    fused = nn.Conv2d(
        c_in, c_in * 2, kernel_size=4, stride=2, padding=1, bias=False, device=w3.device, dtype=w3.dtype
    )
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
    fused = nn.ConvTranspose2d(
        c_in, c_out, kernel_size=6, stride=2, padding=2, bias=False, device=w3.device, dtype=w3.dtype
    )
    with torch.no_grad():
        fused.weight.copy_(w6)
    us.body = fused


class HybridLayoutRestormer(nn.Module):
    """頭尾維持 NCHW 避免 3 通道對齊失敗，主幹全程 NHWC 執行 (M1~M5)"""

    def __init__(self, core_model: nn.Module):
        super().__init__()
        self.core = core_model
        self.core.to(memory_format=torch.channels_last)
        self.core.patch_embed.to(memory_format=torch.contiguous_format)
        self.core.output.to(memory_format=torch.contiguous_format)

    def forward(self, inp_img: torch.Tensor) -> torch.Tensor:
        inp_enc_level1 = self.core.patch_embed(inp_img)
        inp_enc_level1 = inp_enc_level1.to(memory_format=torch.channels_last)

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
        out_dec_level1 = out_dec_level1.contiguous()
        if self.core.dual_pixel_task:
            out_dec_level1 = out_dec_level1 + self.core.skip_conv(inp_enc_level1.contiguous())
            out = self.core.output(out_dec_level1)
        else:
            out = self.core.output(out_dec_level1) + inp_img
        return out


def _replace_layernorm_modules(module: nn.Module) -> None:
    """遞迴將所有 Restormer LayerNorm 替換為 LayerNormNHWC (M4)"""
    for name, child in list(module.named_children()):
        if child.__class__.__name__ == "LayerNorm" and hasattr(child, "body"):
            setattr(module, name, LayerNormNHWC(child))
        else:
            _replace_layernorm_modules(child)


def apply_hardware_friendly_surgery(model: nn.Module) -> nn.Module:
    """強制深拷貝並套用 M1~M5 架構手術與 HybridLayoutRestormer，絕不修改原始模型"""
    opt_model = copy.deepcopy(model)
    _replace_layernorm_modules(opt_model)  # M4

    for _, module in opt_model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name == "FeedForward":
            _pad_gdfn_module(module, align=8)       # M1 + M2
        elif cls_name == "Attention":
            _optimize_attention_module(module)      # M2 + M5
        elif cls_name == "Downsample":
            _fuse_downsample_module(module)         # M3A
        elif cls_name == "Upsample":
            _fuse_upsample_module(module)           # M3B

    opt_model.reduce_chan_level3 = Linear1x1NHWC(opt_model.reduce_chan_level3)  # M2
    opt_model.reduce_chan_level2 = Linear1x1NHWC(opt_model.reduce_chan_level2)  # M2
    return HybridLayoutRestormer(opt_model)


# ==============================================================================
# 3. 階段一與階段二：獨立模組隔離驗證 + 跨解析度全模型 FP32 代數無損驗證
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
        # 1. 獨立驗證 M1 + M2: GDFN (Level 1: C=48, hidden=127->128; Level 4: C=384, hidden=1021->1024)
        for block, c_dim in [(base.encoder_level1[0], 48), (base.latent[0], 384)]:
            x_test = torch.rand(1, c_dim, 32, 32, device=device)
            orig_ffn = copy.deepcopy(block.ffn)
            surg_ffn = copy.deepcopy(block.ffn)
            _pad_gdfn_module(surg_ffn, align=8)
            surg_ffn.to(device=device, memory_format=torch.channels_last)

            y1 = orig_ffn(x_test)
            y2 = surg_ffn(x_test.to(memory_format=torch.channels_last))
            max_err, rmse, _ = compute_error_metrics(y2, y1)
            assert y2.is_contiguous(memory_format=torch.channels_last), "GDFN 輸出未保持 NHWC 連續性！"
            assert max_err < 1e-5, f"GDFN 獨立驗證失敗: {max_err}"
            print(f"  ✓ 模組 M1+M2 [GDFN Pad+Linear | C={c_dim:<3d}]: MaxErr={max_err:.3e} | RMSE={rmse:.3e} | Layout=NHWC")

        # 2. 獨立驗證 M2 + M5: MDTA (Linear1x1NHWC + 靜態常數 temperature)
        x_mdta = torch.rand(1, 48, 32, 32, device=device)
        orig_attn = copy.deepcopy(base.encoder_level1[0].attn)
        surg_attn = copy.deepcopy(base.encoder_level1[0].attn)
        _optimize_attention_module(surg_attn)
        surg_attn.to(device=device, memory_format=torch.channels_last)

        y1 = orig_attn(x_mdta)
        y2 = surg_attn(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert y2.is_contiguous(memory_format=torch.channels_last), "MDTA 輸出未保持 NHWC 連續性！"
        assert max_err < 1e-5, f"MDTA 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M2+M5 [MDTA Linear+Temp| C=48 ]  : MaxErr={max_err:.3e} | RMSE={rmse:.3e} | Layout=NHWC")

        # 3. 獨立驗證 M3A: Downsample (Conv3x3 + PixelUnshuffle -> Conv4x4 s=2)
        orig_ds = copy.deepcopy(base.down1_2)
        surg_ds = copy.deepcopy(base.down1_2)
        _fuse_downsample_module(surg_ds)
        surg_ds.to(device=device, memory_format=torch.channels_last)

        y1 = orig_ds(x_mdta)
        y2 = surg_ds(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert y2.is_contiguous(memory_format=torch.channels_last), "Downsample 輸出未保持 NHWC 連續性！"
        assert max_err < 1e-5, f"Downsample 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M3A   [Downsample 4x4 Fold]     : MaxErr={max_err:.3e} | RMSE={rmse:.3e} | Layout=NHWC")

        # 4. 獨立驗證 M3B: Upsample (Conv3x3 + PixelShuffle -> ConvTranspose2d 6x6 s=2)
        x_up = torch.rand(1, 96, 16, 16, device=device)
        orig_us = copy.deepcopy(base.up2_1)
        surg_us = copy.deepcopy(base.up2_1)
        _fuse_upsample_module(surg_us)
        surg_us.to(device=device, memory_format=torch.channels_last)

        y1 = orig_us(x_up)
        y2 = surg_us(x_up.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert y2.is_contiguous(memory_format=torch.channels_last), "Upsample 輸出未保持 NHWC 連續性！"
        assert max_err < 1e-5, f"Upsample 獨立驗證失敗: {max_err}"
        print(f"  ✓ 模組 M3B   [Upsample 6x6 TransConv]  : MaxErr={max_err:.3e} | RMSE={rmse:.3e} | Layout=NHWC")

        # 5. 獨立驗證 M4: LayerNormNHWC (同時涵蓋當前任務與另一種 BiasFree / WithBias 分支)
        orig_ln = copy.deepcopy(base.encoder_level1[0].norm1)
        surg_ln = LayerNormNHWC(orig_ln).to(device=device, memory_format=torch.channels_last)

        y1 = orig_ln(x_mdta)
        y2 = surg_ln(x_mdta.to(memory_format=torch.channels_last))
        max_err, rmse, _ = compute_error_metrics(y2, y1)
        assert y2.is_contiguous(memory_format=torch.channels_last), "LayerNormNHWC 輸出未保持 NHWC 連續性！"
        assert max_err < 1e-5, f"LayerNormNHWC 獨立驗證失敗: {max_err}"
        ln_label = "WithBias" if task == "motion_deblur" else "BiasFree"
        print(f"  ✓ 模組 M4A   [LayerNormNHWC {ln_label:<8s}]: MaxErr={max_err:.3e} | RMSE={rmse:.3e} | Layout=NHWC")

        alt_task = "gaussian_color" if task == "motion_deblur" else "motion_deblur"
        alt_base = build_restormer(arch_path, alt_task, None).to(device)
        orig_alt_ln = copy.deepcopy(alt_base.encoder_level1[0].norm1)
        surg_alt_ln = LayerNormNHWC(orig_alt_ln).to(device=device, memory_format=torch.channels_last)
        y1_alt = orig_alt_ln(x_mdta)
        y2_alt = surg_alt_ln(x_mdta.to(memory_format=torch.channels_last))
        max_err_alt, rmse_alt, _ = compute_error_metrics(y2_alt, y1_alt)
        assert y2_alt.is_contiguous(memory_format=torch.channels_last), "Alt LayerNormNHWC 輸出未保持 NHWC 連續性！"
        assert max_err_alt < 1e-5, f"Alt LayerNormNHWC ({alt_task}) 獨立驗證失敗: {max_err_alt}"
        alt_label = "WithBias" if alt_task == "motion_deblur" else "BiasFree"
        print(f"  ✓ 模組 M4B   [LayerNormNHWC {alt_label:<8s}]: MaxErr={max_err_alt:.3e} | RMSE={rmse_alt:.3e} | Layout=NHWC")


def _full_model_fp32_scope(
    arch_path: Path,
    task: str,
    weights: Path | None,
    resolutions: list[int],
    device: str = "cuda",
) -> None:
    setup_fair_environment(2026, cudnn_benchmark=False)
    orig_model = build_restormer(arch_path, task, weights).to(device)

    x_guard = torch.rand(1, 3, 256, 256, device=device, dtype=torch.float32)
    with torch.inference_mode():
        y_guard_before = orig_model(x_guard).clone()

    t0 = time.perf_counter()
    surg_model = apply_hardware_friendly_surgery(orig_model).to(device).eval()
    surgery_ms = (time.perf_counter() - t0) * 1000.0

    with torch.inference_mode():
        y_guard_after = orig_model(x_guard)
        mutation_diff = float((y_guard_before - y_guard_after).abs().max().item())
        assert mutation_diff == 0.0, f"原模型被意外修改！Diff={mutation_diff}"
        print(
            f"  ✓ 原模型防篡改檢查 (DeepCopy)      : Diff={mutation_diff:.1e} (完全無污染) | 手術耗時: {surgery_ms:.1f} ms"
        )

        for res in resolutions:
            x_res = torch.rand(1, 3, res, res, device=device, dtype=torch.float32)
            y_orig = orig_model(x_res)
            y_surg = surg_model(x_res)
            max_err, rmse, psnr = compute_error_metrics(y_surg, y_orig)
            assert max_err < 1e-4, f"[{res}x{res}] 全模型 FP32 驗證失敗: {max_err}"
            print(
                f"  ✓ 全模型 FP32 [{res:4d}x{res:<4d}]          : MaxErr={max_err:.3e} | RMSE={rmse:.3e} | PSNR={psnr:.1f} dB"
            )


def verify_all_modules_and_resolutions(
    arch_path: Path,
    task: str,
    weights: Path | None,
    resolutions: list[int],
    device: str = "cuda",
) -> None:
    print("==================================================================")
    print(" [階段一] 五大架構手術組件 (M1~M5) 獨立模組隔離等價驗證 (FP32)")
    print("==================================================================")
    _unit_test_submodules_scope(arch_path=arch_path, task=task, weights=weights, device=device)
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)

    print("\n==================================================================")
    print(" [階段二] 跨解析度全模型 FP32 無損等價 & 原模型防篡改驗證")
    print("==================================================================")
    _full_model_fp32_scope(
        arch_path=arch_path, task=task, weights=weights, resolutions=resolutions, device=device
    )
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)
    print()


# ==============================================================================
# 4. 階段三：嚴格隔離、零殘留之單組 Benchmark 執行器
# ==============================================================================
def build_experiment_model(exp_idx: int, base_model: nn.Module, x_nchw: torch.Tensor, device: str):
    """每次皆透過深拷貝或獨立實例建構目標模型，絕不就地修改 base_model 或 x_nchw"""
    if exp_idx == 0:
        return base_model, x_nchw, False
    elif exp_idx == 1:
        m = torch.compile(copy.deepcopy(base_model), dynamic=True, mode="default")
        return m, x_nchw, True
    elif exp_idx == 2:
        m = torch.compile(copy.deepcopy(base_model), dynamic=False, mode="default")
        return m, x_nchw, True
    elif exp_idx == 3:
        m = torch.compile(
            copy.deepcopy(base_model).to(memory_format=torch.channels_last),
            dynamic=False,
            mode="default",
        )
        return m, x_nchw.to(memory_format=torch.channels_last), True
    elif exp_idx == 4:
        m = torch.compile(
            copy.deepcopy(base_model).to(memory_format=torch.channels_last),
            dynamic=False,
            mode="max-autotune",
        )
        return m, x_nchw.to(memory_format=torch.channels_last), True
    elif exp_idx == 5:
        surg = apply_hardware_friendly_surgery(base_model).to(device).eval().half()
        m = torch.compile(surg, dynamic=False, mode="default")
        return m, x_nchw, True
    elif exp_idx == 6:
        surg = apply_hardware_friendly_surgery(base_model).to(device).eval().half()
        m = torch.compile(surg, dynamic=False, mode="reduce-overhead")
        return m, x_nchw, True
    raise ValueError(f"Unknown exp_idx: {exp_idx}")


def _isolated_benchmark_inner(
    arch_path: Path,
    task: str,
    weights: Path | None,
    res: int,
    exp_idx: int,
    warmup: int,
    iters: int,
    device: str,
) -> dict:
    """將單組基準測試的 GPU 物件隔離於獨立作用域，確保離開函式時立即釋放所有 CUDA 張量"""
    name = EXPERIMENT_NAMES[exp_idx]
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
    model, x_input, is_compiled = build_experiment_model(exp_idx, base_model, x_nchw, device)
    if model is not base_model:
        base_model = None
    if x_input is not x_nchw:
        x_nchw = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    model_vram_mib = torch.cuda.memory_allocated() / (1024 ** 2)

    # 3. 離線編譯與預熱階段 (追蹤含編譯暫存與 CUDA Graph 記憶體池之全生命週期峰值 VRAM)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        first_out_cpu = model(x_input).detach().cpu()
    torch.cuda.synchronize()
    compile_and_first_run_s = time.perf_counter() - t0 if is_compiled else 0.0

    # 4A. 第一次輸出數值校驗 (於 CPU 比對，零顯存干擾)
    err1, rmse1, _ = compute_error_metrics(first_out_cpu, ref_fp16_cpu)
    assert err1 < 2e-2 and rmse1 < 2e-3, (
        f"[{res}x{res} | {name}] 首次輸出誤差異常: MaxErr={err1}, RMSE={rmse1}"
    )
    del first_out_cpu

    # 5. 硬體與記憶體預熱階段 (Warmup Phase >= 15 iters，完成 CUDA Graph 捕捉)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x_input)
        torch.cuda.synchronize()

    total_peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 6. 精準 CUDA Event 時間與穩態峰值 VRAM 量測 (不含任何驗證張量複製)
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

    # 4B. 最終回放輸出數值校驗 (Post-CUDA-Graph Replay Check)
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
    exp_idx: int,
    warmup: int = 15,
    iters: int = 50,
    cooldown_s: float = 1.5,
    device: str = "cuda",
) -> dict:
    name = EXPERIMENT_NAMES[exp_idx]
    strict_gpu_and_dynamo_teardown(assert_zero_alloc=True)

    # 為每組實驗建立獨立的 TorchInductor 磁碟快取目錄，杜絕跨實驗 Kernel 快取污染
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
# 5. 純 Python 報表格式化與 CLI 進入點
# ==============================================================================
def format_resolution_table(rows: list[dict]) -> str:
    header = (
        f"{'Configuration':<44} {'Runs':>5} {'Median(ms)':>10} {'P95(ms)':>8} "
        f"{'vs Eager':>9} {'vs Auto':>8} {'Comp(s)':>8} {'ModelVRAM':>10} {'SteadyVRAM':>10} {'PeakVRAM':>10} {'PSNR(dB)':>9}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for r in rows:
        runs_str = f"{r['successful_runs']}/{r['requested_runs']}"
        if r["median_ms"] is None:
            lines.append(
                f"{r['configuration']:<44} {runs_str:>5} {'FAILED':>10} {'-':>8} "
                f"{'-':>9} {'-':>8} {'-':>8} {'-':>10} {'-':>10} {'-':>10} {'-':>9}"
            )
        else:
            vs_eager = f"{r['speedup_vs_eager']:.2f}x" if r["speedup_vs_eager"] is not None else "n/a"
            vs_auto = f"{r['speedup_vs_max_autotune']:.2f}x" if r["speedup_vs_max_autotune"] is not None else "n/a"
            lines.append(
                f"{r['configuration']:<44} {runs_str:>5} {r['median_ms']:>10.2f} {r['p95_ms']:>8.2f} "
                f"{vs_eager:>9} {vs_auto:>8} {r['compile_and_first_run_s']:>8.2f} "
                f"{r['model_vram_mib']:>9.1f}M {r['steady_vram_mib']:>9.1f}M "
                f"{r['total_peak_vram_mib']:>9.1f}M {r['psnr_vs_eager_db']:>9.2f}"
            )
    lines.append(sep)
    return "\n".join(lines)


def format_pivot_table(summary_rows: list[dict], resolutions: list[int]) -> str:
    res_cols = [f"{r}x{r}" for r in resolutions]
    lookup = {(r["configuration"], r["resolution"]): r["median_ms"] for r in summary_rows}
    header = f"{'Configuration':<44} " + " ".join(f"{c:>11}" for c in res_cols)
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for name in EXPERIMENT_NAMES:
        vals = []
        for c in res_cols:
            v = lookup.get((name, c))
            vals.append(f"{v:>11.2f}" if v is not None else f"{'FAILED':>11}")
        lines.append(f"{name:<44} " + " ".join(vals))
    lines.append(sep)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--resolutions", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--task", choices=("gaussian_color", "motion_deblur", "real_denoise"), default="gaussian_color")
    p.add_argument("--weights", type=Path, default=None, help="Optional official .pth checkpoint")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--repeats", type=int, default=1, help="Independent runs per configuration; recommend 3")
    p.add_argument("--cooldown", type=float, default=1.5, help="Cooldown seconds between runs")
    p.add_argument("--outdir", type=Path, default=Path("surgery_results"))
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

    device = "cuda"

    # 子進程 Worker 模式：僅執行單一 (res, exp_idx) 並將結果寫入 JSON 後退出進程
    if args.single_res is not None and args.single_exp is not None:
        rec = run_single_isolated_benchmark(
            arch_path=arch_path,
            task=args.task,
            weights=weight_file,
            res=args.single_res,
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
    print("=== Restormer 記憶體佈局與架構手術多解析度基準測試 (M1~M5 + Hybrid NHWC) ===")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Task: {args.task} | Weights: {weight_file if weight_file else 'RANDOM (seeded=2026)'}")
    print(
        f"隔離模式: {'OS 獨立子進程 + 獨立 Inductor 快取' if use_subprocess else '同進程零殘留顯存斷言 + 獨立快取'}\n"
    )

    # 執行階段一與階段二驗證
    if not args.skip_verify:
        verify_all_modules_and_resolutions(
            arch_path=arch_path,
            task=args.task,
            weights=weight_file,
            resolutions=args.resolutions,
            device=device,
        )

    print("==================================================================")
    print(" [階段三] 多解析度端到端公平性效能基準測試 (FP16)")
    print("==================================================================")

    all_raw_runs = []
    all_summary_rows = []
    any_failed = False

    for res in args.resolutions:
        print(f"\n▶ 解析度 {res} x {res} (Warmup={args.warmup}, Iters={args.iters}, Repeats={args.repeats}):")
        res_summary_rows = []

        for exp_idx, name in enumerate(EXPERIMENT_NAMES):
            exp_runs = []
            for rep in range(1, args.repeats + 1):
                print(f"  [{res}x{res} | {name} | Run {rep}/{args.repeats}] 執行中...", flush=True)
                if use_subprocess:
                    tmp_json = log_dir / f"res{res}_exp{exp_idx}_run{rep}.json"
                    log_file = log_dir / f"res{res}_exp{exp_idx}_run{rep}.log"
                    tmp_json.unlink(missing_ok=True)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--single-res", str(res),
                        "--single-exp", str(exp_idx),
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
                    "configuration": name,
                    "successful_runs": len(ok_runs),
                    "requested_runs": args.repeats,
                    "median_ms": round(statistics.median(r["median_ms"] for r in ok_runs), 3),
                    "mean_ms": round(statistics.median(r["mean_ms"] for r in ok_runs), 3),
                    "p95_ms": round(statistics.median(r["p95_ms"] for r in ok_runs), 3),
                    "speedup_vs_eager": None,
                    "speedup_vs_max_autotune": None,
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
                    "configuration": name,
                    "successful_runs": 0,
                    "requested_runs": args.repeats,
                    "median_ms": None,
                    "mean_ms": None,
                    "p95_ms": None,
                    "speedup_vs_eager": None,
                    "speedup_vs_max_autotune": None,
                    "compile_and_first_run_s": None,
                    "model_vram_mib": None,
                    "steady_vram_mib": None,
                    "total_peak_vram_mib": None,
                    "max_abs_err": "FAILED",
                    "rmse": "FAILED",
                    "psnr_vs_eager_db": None,
                }
            res_summary_rows.append(row)

        eager_ms = next((r["median_ms"] for r in res_summary_rows if r["configuration"] == EAGER_NAME), None)
        auto_ms = next((r["median_ms"] for r in res_summary_rows if r["configuration"] == AUTOTUNE_NAME), None)
        for r in res_summary_rows:
            if r["median_ms"] is not None and r["median_ms"] > 0:
                if eager_ms is not None:
                    r["speedup_vs_eager"] = round(eager_ms / r["median_ms"], 3)
                if auto_ms is not None:
                    r["speedup_vs_max_autotune"] = round(auto_ms / r["median_ms"], 3)

        print(f"\n[{res}x{res} 單解析度驗證結果]")
        print(format_resolution_table(res_summary_rows))
        all_summary_rows.extend(res_summary_rows)

    print("\n================ 跨解析度 Median 延遲樞紐表 (ms) ================")
    print(format_pivot_table(all_summary_rows, args.resolutions))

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
        drive_csv = drive_dir / "restormer_layout_surgery_summary.csv"
        shutil.copy2(csv_path, drive_csv)
        print(f"✅ 已同步備份至 Google Drive: {drive_csv}")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())