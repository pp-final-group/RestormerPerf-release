# P1. 每張 GPU 的 tile 表（§3.3.2；repo 已有此 GPU 的表就略過），並以該表驗證 kernel

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `[ -f "optimizations/gdfn_rows_configs/$(python -c "import re,torch;print(re.sub('[^a-z0…` | — | ✅ |
| `[ -f "optimizations/mdta_dw_configs/$(python -c "import re,torch;print(re.sub('[^a-z0-9…` | — | ✅ |
| `NVIDIA_TF32_OVERRIDE=0 python tools/open_items.py check` | — | ✅ |

Tile 表：[`gdfn_rows_tesla_t4.json`](gdfn_rows_tesla_t4.json)、[`mdta_dw_tesla_t4.json`](mdta_dw_tesla_t4.json)

## `NVIDIA_TF32_OVERRIDE=0 python tools/open_items.py check`

```text
$ python tests/test_gdfn_dwgate_rows_loop.py
device cuda -> ALL OK
$ python tests/test_mdta_blockdiag.py
dim=48 heads=1 (16, 20) b=1 channels_last=True: max|diff|=3.73e-08
dim=48 heads=1 (16, 20) b=1 channels_last=False: max|diff|=0.00e+00
dim=96 heads=2 (12, 9) b=1 channels_last=True: max|diff|=2.98e-08
dim=96 heads=2 (12, 9) b=1 channels_last=False: max|diff|=0.00e+00
dim=192 heads=4 (8, 8) b=2 channels_last=True: max|diff|=8.94e-08
dim=192 heads=4 (8, 8) b=2 channels_last=False: max|diff|=5.96e-08
dim=384 heads=8 (6, 7) b=1 channels_last=True: max|diff|=4.10e-08
dim=384 heads=8 (6, 7) b=1 channels_last=False: max|diff|=5.22e-08
OK 8.940696716308594e-08
$ python tests/test_b_extra.py
[gdfn_dwgate_rows] config file: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (found, 13 shapes)
{'linear1x1': True} max|diff| vs official = 3.87e-07
[gdfn_dwgate_rows] config file: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (found, 13 shapes)
{'resfuse': True} max|diff| vs official = 4.47e-07
[gdfn_dwgate_rows] config file: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (found, 13 shapes)
{'mdta': True, 'resfuse': True} max|diff| vs official = 4.77e-07
[gdfn_dwgate_rows] config file: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (found, 13 shapes)
{'qkfold': True} max|diff| vs official = 3.58e-07
[gdfn_dwgate_rows] config file: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (found, 13 shapes)
{'qkfold': True, 'resfuse': True} max|diff| vs official = 4.17e-07
OK
tile table: /content/RestormerPerf/optimizations/gdfn_rows_configs/tesla_t4.json (13 shapes)
  hidden= 128 side= 256 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 256 side= 128 cfg=(8, 8, 64, 4): B-loop == B True
  hidden= 256 side= 256 cfg=(8, 8, 64, 4): B-loop == B True
  hidden= 512 side=  64 cfg=(8, 8, 64, 4): B-loop == B True
  hidden=1024 side=  32 cfg=(8, 8, 64, 4): B-loop == B True
  hidden= 128 side= 512 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 256 side= 256 cfg=(8, 8, 64, 4): B-loop == B True
  hidden= 256 side= 512 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 512 side= 128 cfg=(8, 8, 64, 4): B-loop == B True
  hidden=1024 side=  64 cfg=(8, 8, 64, 4): B-loop == B True
  hidden= 128 side=1024 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 256 side= 512 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 256 side=1024 cfg=(16, 8, 64, 8): B-loop == B True
  hidden= 512 side= 256 cfg=(16, 8, 64, 8): B-loop == B True
  hidden=1024 side= 128 cfg=(8, 8, 64, 4): B-loop == B True
  MDTA dim=48 heads=1 512²: |official16-fp32|=1.67e-04  |blockdiag16-fp32|=1.67e-04  |qkfold16-fp32|=1.67e-04
  MDTA dim=96 heads=2 256²: |official16-fp32|=1.68e-04  |blockdiag16-fp32|=1.68e-04  |qkfold16-fp32|=1.50e-04
  MDTA dim=192 heads=4 128²: |official16-fp32|=1.23e-04  |blockdiag16-fp32|=1.13e-04  |qkfold16-fp32|=1.23e-04
  MDTA dim=384 heads=8 64²: |official16-fp32|=9.57e-05  |blockdiag16-fp32|=1.08e-04  |qkfold16-fp32|=9.57e-05
check OK
```
