# P4. Methodology 其餘模組：Depthwise-Norm MDTA 與四項全開版本

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set full` | [`20261128-2017`](20261128-2017/)（正序） | ✅ |
| `python tools/open_items.py whole --set full --reverse` | [`20261128-2041`](20261128-2041/)（反序） | ✅ |
| `python tools/open_items.py summary --set full` | — | ✅ |

## `python tools/open_items.py summary --set full`

```text
optimization_results/20261128-2017
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager           40.862    53.102   1.000x       1.9    71.592   +0.00092     343.4
  256 fu_best            25.803    26.512   1.584x      44.8    71.878   +0.00078     191.7
  256 fu_best_resfuse     25.192    30.256   1.622x      41.4    71.760   +0.00054     167.7
  256 fu_best_qkfold_resfuse     25.866    44.797   1.580x      40.3    71.769   +0.00097     167.7
  256 fu_best_dwnorm     25.524    29.025   1.601x      62.3    71.852   +0.00085     191.7
  256 fu_all             24.518    32.220   1.667x      58.9    71.784   +0.00103     167.7
  512 fu_eager          169.724   178.101   1.000x       1.6    71.954   -0.00024    1196.3
  512 fu_best           106.026   110.172   1.601x      45.9    72.225   -0.00051     591.9
  512 fu_best_resfuse    106.042   106.945   1.601x      42.8    72.119   -0.00036     495.9
  512 fu_best_qkfold_resfuse     99.229   100.299   1.710x      40.7    72.114   -0.00033     495.9
  512 fu_best_dwnorm    106.289   111.745   1.597x      68.7    72.220   -0.00049     591.9
  512 fu_all            105.354   106.156   1.611x      59.1    72.105   -0.00035     495.9
 1024 fu_eager          706.042   710.304   1.000x       2.1    71.645   -0.00017    4600.1
 1024 fu_best           438.021   444.489   1.612x      49.8    71.760   -0.00059    2188.6
 1024 fu_best_resfuse    439.072   459.623   1.608x      40.9    71.712   -0.00055    1804.6
 1024 fu_best_qkfold_resfuse    409.015   425.602   1.726x      40.6    71.710   -0.00052    1804.6
 1024 fu_best_dwnorm    430.338   434.497   1.641x      68.5    71.744   -0.00062    2188.6
 1024 fu_all            434.886   438.367   1.624x      57.7    71.707   -0.00052    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_eager       SM median 2760 MHz (min 225), power median 167 W, throttled samples 0.0%
  fu_best        SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_best_resfuse SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_best_qkfold_resfuse SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_best_dwnorm SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  fu_all         SM median 457 MHz (min 172), power median 10 W, throttled samples 0.0%

optimization_results/20261128-2041
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager           40.727    53.043   1.000x       1.9    71.592   +0.00092     343.4
  256 fu_best            26.226    29.241   1.553x      46.7    71.890   +0.00061     191.7
  256 fu_best_resfuse     25.157    33.704   1.619x      42.9    71.756   +0.00043     167.7
  256 fu_best_qkfold_resfuse     27.992    45.583   1.455x      41.0    71.769   +0.00097     167.7
  256 fu_best_dwnorm     24.876    32.397   1.637x      62.4    71.853   +0.00084     191.7
  256 fu_all             24.448    25.646   1.666x      57.5    71.755   +0.00089     167.7
  512 fu_eager          168.120   168.841   1.000x       1.6    71.954   -0.00024    1196.3
  512 fu_best           105.933   106.704   1.587x      50.5    72.217   -0.00057     591.9
  512 fu_best_resfuse    106.499   110.691   1.579x      42.7    72.124   -0.00033     495.9
  512 fu_best_qkfold_resfuse     99.537   100.698   1.689x      40.8    72.114   -0.00033     495.9
  512 fu_best_dwnorm    106.358   108.396   1.581x      67.1    72.229   -0.00044     591.9
  512 fu_all            105.921   108.708   1.587x      60.1    72.105   -0.00035     495.9
 1024 fu_eager          706.433   729.934   1.000x       2.0    71.645   -0.00017    4600.1
 1024 fu_best           440.967   450.904   1.602x      53.9    71.752   -0.00056    2188.6
 1024 fu_best_resfuse    444.472   454.470   1.589x      42.4    71.710   -0.00049    1804.6
 1024 fu_best_qkfold_resfuse    408.969   418.922   1.727x      40.2    71.710   -0.00052    1804.6
 1024 fu_best_dwnorm    433.240   445.843   1.631x      67.8    71.742   -0.00061    2188.6
 1024 fu_all            434.442   438.143   1.626x      57.9    71.707   -0.00046    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_all         SM median 615 MHz (min 172), power median 12 W, throttled samples 0.0%
  fu_best_dwnorm SM median 607 MHz (min 172), power median 13 W, throttled samples 0.0%
  fu_best_qkfold_resfuse SM median 2595 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_best_resfuse SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_best        SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  fu_eager       SM median 2760 MHz (min 187), power median 168 W, throttled samples 0.0%
```
