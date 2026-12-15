# P0. Reference（每種 GPU 一份）與正確性（不計時）

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `[ -f optimization_reference/reference_index.json ] \|\| (PYTORCH_ALLOC_CONF=expandable_se…` | — | ✅ |
| `python scripts/verify_reference.py` | — | ✅ |
| `NVIDIA_TF32_OVERRIDE=0 python colab/b_steps.py b2` | — | ✅ |
| `NVIDIA_TF32_OVERRIDE=0 python tests/test_mdta_dwnorm.py` | — | ✅ |
| `NVIDIA_TF32_OVERRIDE=0 python tests/test_full_system.py` | — | ✅ |

## `python scripts/verify_reference.py`

```text
Verified immutable reference:
selective test source: 24 verified input/GT pairs
256 / fp32: 24 pairs
256 / fp16: 24 pairs
512 / fp32: 24 pairs
512 / fp16: 24 pairs
1024 / fp32: 24 pairs
1024 / fp16: 24 pairs
```

## `NVIDIA_TF32_OVERRIDE=0 python colab/b_steps.py b2`

```text
===== B2. 正確性：B kernel vs 組員 kernel（逐位元） =====
✅ 全部逐位元相同
```

## `NVIDIA_TF32_OVERRIDE=0 python tests/test_mdta_dwnorm.py`

```text
kernel cases done (GPU)
ok   DwNormMDTA dim=48 heads=1 b=1: max|diff| vs official = 3.73e-08
     FP16: |dwnorm16-fp32|=1.46e-04  |official16-fp32|=1.46e-04
ok   DwNormMDTA dim=96 heads=2 b=1: max|diff| vs official = 5.96e-08
     FP16: |dwnorm16-fp32|=9.33e-05  |official16-fp32|=1.13e-04
ok   DwNormMDTA dim=192 heads=4 b=2: max|diff| vs official = 1.19e-07
     FP16: |dwnorm16-fp32|=9.94e-05  |official16-fp32|=9.94e-05
ok   DwNormMDTA dim=384 heads=8 b=1: max|diff| vs official = 9.69e-08
     FP16: |dwnorm16-fp32|=9.28e-05  |official16-fp32|=9.28e-05
OK
```

## `NVIDIA_TF32_OVERRIDE=0 python tests/test_full_system.py`

```text
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
(1, 3, 64, 64) mdta=blockdiag resfuse=True  max|diff| vs official = 5.36e-07
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
(1, 3, 64, 64) mdta=qkfold resfuse=True  max|diff| vs official = 5.36e-07
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
[mdta_dwnorm] no tile table nvidia_geforce_rtx_5060_ti.json; using default tiles
(1, 3, 64, 64) mdta=dwnorm resfuse=True  max|diff| vs official = 5.66e-07
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
(1, 3, 48, 80) mdta=blockdiag resfuse=True  max|diff| vs official = 6.11e-07
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
(1, 3, 48, 80) mdta=qkfold resfuse=True  max|diff| vs official = 5.22e-07
[gdfn_dwgate_rows_loop] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_5060_ti.json (missing, 0 shapes)
[mdta_dwnorm] no tile table nvidia_geforce_rtx_5060_ti.json; using default tiles
(1, 3, 48, 80) mdta=dwnorm resfuse=True  max|diff| vs official = 5.07e-07
OK
```
