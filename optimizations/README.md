# `optimizations/`: model rewrites and Triton kernels

Every file exposes one or more **adapters**: `build_xxx(model) -> nn.Module`. An adapter takes the official
Restormer (already on CUDA, FP16, `eval()`) and returns an optimized module. No weight is retrained; every
rewrite is a numerically-equivalent inference transform. Run any adapter with

```bash
python scripts/run_experiment.py --name my_run --backend custom \
    --adapter optimizations/full_system.py:build_best_qkfold --precision fp16 --sizes 512
```

## Final system (paper "Exp E")

`full_system.py:build_best_qkfold` = Hybrid NCHW/NHWC layout + M1 channel padding + register-pipelined
GDFN kernel (B-loop) + block-diagonal MDTA with Q/K-norm folding (qkfold), compiled with TorchInductor
`default`, `dynamic=False`.

| File | Role |
|---|---|
| `full_system.py` | Composes the final system and the fully-enabled variants (`build_best_qkfold`, `build_best_qkfold_resfuse` = + Residual Projection Fusion, paper "Exp F", `build_all`) |
| `gdfn_dwgate_rows_loop.py` | B-loop: row-sliding GDFN depthwise 3x3 + GELU + gate Triton kernel with a runtime steady-state loop (used by the final system) |
| `gdfn_dwgate_rows.py` | B: the same row-sliding kernel, fully unrolled; loads the per-GPU tile table |
| `gdfn_rows_configs/<gpu>.json` | Per-GPU tile tables for the GDFN kernel (RTX 4090, RTX 5060 Ti, Tesla T4); `colab/b_steps.py b3` creates one for a new GPU |
| `mdta_blockdiag.py` | Block-diagonal MDTA: one full-width Gram GEMM + one block-diagonal attn@v GEMM; `fold_qk_norm` = qkfold |
| `mdta_dwnorm.py` | Depthwise-Norm MDTA variant (qkv depthwise 3x3 + Q/K norms in one Triton kernel); evaluated, not in the final system |
| `mdta_dw_configs/<gpu>.json` | Per-GPU tile tables for `mdta_dwnorm.py`; `tools/mdta_dw_sweep.py` creates one |
| `teammate_reproduction.py` | Hybrid layout and M1-M5 transforms (loads `references/teammate/*.py`); baseline arms of the paper |
| `gdfn_depthwise_gate.py`, `gdfn_fused_gate.py`, `gdfn_fusion_schedule*.py` | Earlier GDFN fusion steps (baseline arms in the paper's main table) |
| `b_extra.py`, `b_ablation.py`, `pointwise_gemm.py` | Single-variable ablations (1x1-as-GEMM, residual fusion on B, M3/M4/M5, CUDA Graphs) |

Correctness tests are in `tests/` (`test_full_system.py` checks the final system against the official FP32 model).
