# P4. Methodology 其餘模組：Depthwise-Norm MDTA 與四項全開版本

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set full` | [`20261127-2024`](20261127-2024/)（正序） | ✅ |
| `python tools/open_items.py whole --set full --reverse` | [`20261128-1314`](20261128-1314/)（反序） | ✅ |
| `python tools/open_items.py summary --set full` | — | ✅ |

## `python tools/open_items.py summary --set full`

```text
optimization_results/20261127-2024
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager          103.868   105.246   1.000x       3.7    71.618   +0.00114     343.4
  256 fu_best            63.586    64.452   1.634x     129.5    71.854   +0.00053     191.7
  256 fu_best_resfuse     60.661    61.422   1.712x      99.6    71.741   +0.00045     167.7
  256 fu_best_qkfold_resfuse     56.930    58.380   1.824x      97.1    71.782   +0.00089     167.7
  256 fu_best_dwnorm     64.513    65.257   1.610x     183.2    71.864   +0.00049     191.7
  256 fu_all             61.223    61.665   1.697x     158.0    71.782   +0.00094     167.7
  512 fu_eager          415.991   421.861   1.000x       3.0    71.956   -0.00012    1196.3
  512 fu_best           260.252   264.864   1.598x     123.4    72.238   -0.00046     591.9
  512 fu_best_resfuse    245.546   250.342   1.694x      89.5    72.120   -0.00042     495.9
  512 fu_best_qkfold_resfuse    230.638   235.552   1.804x      90.0    72.090   -0.00043     495.9
  512 fu_best_dwnorm    262.338   267.945   1.586x     176.6    72.231   -0.00042     591.9
  512 fu_all            234.275   236.838   1.776x     144.9    72.089   -0.00038     495.9
 1024 fu_eager         1645.485  1672.968   1.000x       4.8    71.584   -0.00025    4600.1
 1024 fu_best          1051.421  1075.922   1.565x     126.9    71.723   -0.00088    2188.6
 1024 fu_best_resfuse    993.462  1009.581   1.656x      90.9    71.655   -0.00067    1804.6
 1024 fu_best_qkfold_resfuse    944.767   961.989   1.742x      88.5    71.659   -0.00066    1804.6
 1024 fu_best_dwnorm   1049.846  1075.599   1.567x     171.4    71.737   -0.00072    2188.6
 1024 fu_all            968.760  1016.882   1.699x     135.3    71.657   -0.00067    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_eager       SM median 870 MHz (min 585), power median 67 W, throttled samples 86.2%
  fu_best        SM median 585 MHz (min 540), power median 31 W, throttled samples 34.8%
  fu_best_resfuse SM median 585 MHz (min 555), power median 31 W, throttled samples 37.3%
  fu_best_qkfold_resfuse SM median 585 MHz (min 555), power median 31 W, throttled samples 36.1%
  fu_best_dwnorm SM median 585 MHz (min 540), power median 30 W, throttled samples 27.8%
  fu_all         SM median 585 MHz (min 570), power median 30 W, throttled samples 27.8%

optimization_results/20261128-1314
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager          127.024   129.526   1.000x       5.3    71.618   +0.00114     343.4
  256 fu_best            67.939    69.011   1.870x     147.1    71.848   +0.00048     191.7
  256 fu_best_resfuse     63.853    65.222   1.989x     117.6    71.724   +0.00048     167.7
  256 fu_best_qkfold_resfuse     65.068    66.108   1.952x     113.2    71.782   +0.00089     167.7
  256 fu_best_dwnorm     66.141    67.243   1.921x     212.9    71.861   +0.00057     191.7
  256 fu_all             60.098    60.926   2.114x     182.9    71.782   +0.00094     167.7
  512 fu_eager          489.083   500.197   1.000x       3.5    71.956   -0.00012    1196.3
  512 fu_best           264.889   268.751   1.846x     143.2    72.220   -0.00038     591.9
  512 fu_best_resfuse    271.360   277.815   1.802x     108.2    72.119   -0.00042     495.9
  512 fu_best_qkfold_resfuse    251.673   256.344   1.943x     102.3    72.092   -0.00046     495.9
  512 fu_best_dwnorm    280.113   287.766   1.746x     205.5    72.225   -0.00044     591.9
  512 fu_all            241.711   244.874   2.023x     168.7    72.093   -0.00037     495.9
 1024 fu_eager         2043.416  2195.845   1.000x       4.2    71.584   -0.00025    4600.1
 1024 fu_best          1219.099  1314.762   1.676x     147.6    71.726   -0.00089    2188.6
 1024 fu_best_resfuse   1146.393  1216.901   1.782x     107.8    71.652   -0.00072    1804.6
 1024 fu_best_qkfold_resfuse   1101.974  1170.066   1.854x     104.4    71.659   -0.00066    1804.6
 1024 fu_best_dwnorm   1215.832  1299.952   1.681x     200.5    71.736   -0.00072    2188.6
 1024 fu_all           1118.898  1190.952   1.826x     155.7    71.656   -0.00062    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_all         SM median 585 MHz (min 435), power median 30 W, throttled samples 26.0%
  fu_best_dwnorm SM median 585 MHz (min 390), power median 31 W, throttled samples 26.4%
  fu_best_qkfold_resfuse SM median 585 MHz (min 405), power median 35 W, throttled samples 34.4%
  fu_best_resfuse SM median 585 MHz (min 435), power median 34 W, throttled samples 35.3%
  fu_best        SM median 585 MHz (min 375), power median 34 W, throttled samples 33.3%
  fu_eager       SM median 585 MHz (min 360), power median 65 W, throttled samples 84.7%
```
