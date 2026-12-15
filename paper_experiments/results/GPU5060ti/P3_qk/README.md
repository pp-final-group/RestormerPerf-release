# P3. 最終系統的模組判定：qkfold 與 Residual Fusion 的 2x2 拆解

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set qk` | [`20261128-1939`](20261128-1939/)（正序） | ✅ |
| `python tools/open_items.py whole --set qk --reverse` | [`20261128-1958`](20261128-1958/)（反序） | ✅ |
| `python tools/open_items.py summary --set qk` | — | ✅ |

## `python tools/open_items.py summary --set qk`

```text
optimization_results/20261128-1939
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager           41.155    54.211   1.000x       1.8    71.592   +0.00092     343.4
  256 qk_best            25.626    32.813   1.606x      46.2    71.887   +0.00069     191.7
  256 qk_best_qkfold     24.330    27.190   1.692x      42.2    71.858   +0.00072     191.7
  256 qk_best_resfuse     25.116    28.576   1.639x      39.9    71.766   +0.00052     167.7
  256 qk_best_qkfold_resfuse     23.920    32.954   1.721x      42.2    71.758   +0.00092     167.7
  512 qk_eager          167.881   173.926   1.000x       1.6    71.954   -0.00024    1196.3
  512 qk_best           105.382   105.626   1.593x      45.4    72.228   -0.00046     591.9
  512 qk_best_qkfold    100.581   106.085   1.669x      44.4    72.225   -0.00055     591.9
  512 qk_best_resfuse    105.678   108.761   1.589x      40.8    72.113   -0.00032     495.9
  512 qk_best_qkfold_resfuse     99.000   100.566   1.696x      39.1    72.114   -0.00033     495.9
 1024 qk_eager          702.636   715.304   1.000x       2.0    71.645   -0.00017    4600.1
 1024 qk_best           435.326   453.157   1.614x      46.1    71.767   -0.00058    2188.6
 1024 qk_best_qkfold    404.287   404.868   1.738x      47.8    71.739   -0.00057    2188.6
 1024 qk_best_resfuse    437.715   450.712   1.605x      40.9    71.702   -0.00057    1804.6
 1024 qk_best_qkfold_resfuse    412.073   418.876   1.705x      39.4    71.710   -0.00052    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_eager       SM median 2760 MHz (min 180), power median 167 W, throttled samples 0.0%
  qk_best        SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  qk_best_qkfold SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  qk_best_resfuse SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  qk_best_qkfold_resfuse SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%

optimization_results/20261128-1958
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager           40.793    58.431   1.000x       1.7    71.592   +0.00092     343.4
  256 qk_best            25.680    27.092   1.589x      47.1    71.878   +0.00058     191.7
  256 qk_best_qkfold     24.631    33.838   1.656x      46.3    71.834   +0.00068     191.7
  256 qk_best_resfuse     25.626    32.128   1.592x      43.7    71.743   +0.00041     167.7
  256 qk_best_qkfold_resfuse     23.601    27.209   1.728x      39.2    71.758   +0.00092     167.7
  512 qk_eager          168.222   172.965   1.000x       1.6    71.954   -0.00024    1196.3
  512 qk_best           107.042   112.176   1.572x      49.1    72.225   -0.00037     591.9
  512 qk_best_qkfold     98.900   100.079   1.701x      48.1    72.217   -0.00042     591.9
  512 qk_best_resfuse    105.304   113.220   1.597x      41.5    72.117   -0.00035     495.9
  512 qk_best_qkfold_resfuse     98.858    99.611   1.702x      38.0    72.114   -0.00033     495.9
 1024 qk_eager          709.574   728.699   1.000x       2.0    71.645   -0.00017    4600.1
 1024 qk_best           437.052   449.228   1.624x      49.6    71.753   -0.00064    2188.6
 1024 qk_best_qkfold    407.295   409.572   1.742x      49.2    71.740   -0.00058    2188.6
 1024 qk_best_resfuse    444.061   462.881   1.598x      42.8    71.701   -0.00056    1804.6
 1024 qk_best_qkfold_resfuse    412.916   425.113   1.718x      38.4    71.710   -0.00052    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_best_qkfold_resfuse SM median 2595 MHz (min 180), power median 24 W, throttled samples 0.0%
  qk_best_resfuse SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  qk_best_qkfold SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  qk_best        SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%
  qk_eager       SM median 2760 MHz (min 240), power median 167 W, throttled samples 0.0%
```
