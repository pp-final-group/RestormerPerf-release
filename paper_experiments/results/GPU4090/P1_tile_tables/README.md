# P1. 每張 GPU 的 tile 表，並以該表驗證 kernel

| 結果組別 | 內容 |
|---|---|
| [`20261127-1548`](20261127-1548/) | `b3`：GDFN tile 掃描 |
| [`20261127-1600`](20261127-1600/) | `mdta_dw_sweep.py`：Depthwise-Norm tile 掃描 |

Tile 表：[`gdfn_rows_nvidia_geforce_rtx_4090.json`](gdfn_rows_nvidia_geforce_rtx_4090.json)、[`mdta_dw_nvidia_geforce_rtx_4090.json`](mdta_dw_nvidia_geforce_rtx_4090.json)

## `open_items.py check`

```text
$ python tests/test_gdfn_dwgate_rows_loop.py
device cuda -> ALL OK
$ python tests/test_mdta_blockdiag.py
dim=48 heads=1 (16, 20) b=1 channels_last=True: max|diff|=2.98e-08
dim=48 heads=1 (16, 20) b=1 channels_last=False: max|diff|=4.47e-08
dim=96 heads=2 (12, 9) b=1 channels_last=True: max|diff|=5.96e-08
dim=96 heads=2 (12, 9) b=1 channels_last=False: max|diff|=4.47e-08
dim=192 heads=4 (8, 8) b=2 channels_last=True: max|diff|=9.69e-08
dim=192 heads=4 (8, 8) b=2 channels_last=False: max|diff|=5.96e-08
dim=384 heads=8 (6, 7) b=1 channels_last=True: max|diff|=4.47e-08
dim=384 heads=8 (6, 7) b=1 channels_last=False: max|diff|=3.73e-08
OK 9.685754776000977e-08
$ python tests/test_b_extra.py
[gdfn_dwgate_rows] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (found, 13 shapes)
{'linear1x1': True} max|diff| vs official = 2.38e-07
[gdfn_dwgate_rows] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (found, 13 shapes)
{'resfuse': True} max|diff| vs official = 2.38e-07
[gdfn_dwgate_rows] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (found, 13 shapes)
{'mdta': True, 'resfuse': True} max|diff| vs official = 2.38e-07
[gdfn_dwgate_rows] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (found, 13 shapes)
{'qkfold': True} max|diff| vs official = 2.68e-07
[gdfn_dwgate_rows] config file: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (found, 13 shapes)
{'qkfold': True, 'resfuse': True} max|diff| vs official = 2.38e-07
OK
tile table: <repo>/optimizations/gdfn_rows_configs/nvidia_geforce_rtx_4090.json (13 shapes)
  hidden= 128 side= 256 cfg=(4, 8, 64, 4): B-loop == B True
  hidden= 256 side= 128 cfg=(2, 8, 32, 2): B-loop == B True
  hidden= 256 side= 256 cfg=(4, 8, 64, 4): B-loop == B True
  hidden= 512 side=  64 cfg=(2, 8, 64, 8): B-loop == B True
  hidden=1024 side=  32 cfg=(8, 8, 64, 8): B-loop == B True
  hidden= 128 side= 512 cfg=(2, 8, 128, 4): B-loop == B True
  hidden= 256 side= 256 cfg=(4, 8, 64, 4): B-loop == B True
  hidden= 256 side= 512 cfg=(2, 8, 128, 4): B-loop == B True
  hidden= 512 side= 128 cfg=(2, 8, 64, 2): B-loop == B True
  hidden=1024 side=  64 cfg=(2, 8, 64, 2): B-loop == B True
  hidden= 128 side=1024 cfg=(2, 8, 64, 2): B-loop == B True
  hidden= 256 side= 512 cfg=(2, 8, 128, 4): B-loop == B True
  hidden= 256 side=1024 cfg=(2, 8, 128, 4): B-loop == B True
  hidden= 512 side= 256 cfg=(2, 8, 128, 4): B-loop == B True
  hidden=1024 side= 128 cfg=(2, 8, 128, 4): B-loop == B True
  MDTA dim=48 heads=1 512²: |official16-fp32|=1.66e-04  |blockdiag16-fp32|=1.66e-04  |qkfold16-fp32|=1.71e-04
  MDTA dim=96 heads=2 256²: |official16-fp32|=1.40e-04  |blockdiag16-fp32|=1.40e-04  |qkfold16-fp32|=1.52e-04
  MDTA dim=192 heads=4 128²: |official16-fp32|=1.34e-04  |blockdiag16-fp32|=1.34e-04  |qkfold16-fp32|=1.34e-04
  MDTA dim=384 heads=8 64²: |official16-fp32|=9.37e-05  |blockdiag16-fp32|=9.19e-05  |qkfold16-fp32|=9.19e-05
check OK
```
