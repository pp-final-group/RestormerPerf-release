# P3. 最終系統的模組判定：qkfold 與 Residual Fusion 的 2×2 拆解

| 結果組別 | 內容 |
|---|---|
| [`20261127-2100`](20261127-2100/) | `whole --set qk`（正序） |
| [`20261127-2123`](20261127-2123/) | `whole --set qk --reverse`（反序） |

## `summary --set qk`

```text
optimization_results/20261127-2100
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager           44.470    44.839   1.000x       2.8    71.592   +0.00124     343.4
  256 qk_best            20.507    21.471   2.169x      72.4    71.871   +0.00073     191.7
  256 qk_best_qkfold     19.361    20.422   2.297x      74.5    71.866   +0.00064     192.6
  256 qk_best_resfuse     20.779    21.788   2.140x      69.6    71.742   +0.00054     167.7
  256 qk_best_qkfold_resfuse     19.630    20.129   2.265x      68.4    71.783   +0.00094     167.7
  512 qk_eager           62.024    62.401   1.000x       2.5    71.965   -0.00012    1196.3
  512 qk_best            43.013    43.065   1.442x      72.0    72.235   -0.00041     591.9
  512 qk_best_qkfold     40.123    40.184   1.546x      73.3    72.242   -0.00039     591.9
  512 qk_best_resfuse     41.354    41.437   1.500x      66.7    72.093   -0.00036     495.9
  512 qk_best_qkfold_resfuse     38.677    38.777   1.604x      66.9    72.105   -0.00043     495.9
 1024 qk_eager          289.107   289.193   1.000x       2.7    71.577   -0.00032    4600.1
 1024 qk_best           183.469   183.585   1.576x      71.4    71.748   -0.00069    2188.6
 1024 qk_best_qkfold    170.830   170.958   1.692x      70.6    71.726   -0.00070    2188.6
 1024 qk_best_resfuse    181.840   181.987   1.590x      67.8    71.685   -0.00068    1804.6
 1024 qk_best_qkfold_resfuse    170.244   170.393   1.698x      64.8    71.694   -0.00065    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_eager       SM median 2685 MHz (min 210), power median 160 W, throttled samples 63.4%
  qk_best        SM median 2520 MHz (min 210), power median 59 W, throttled samples 23.6%
  qk_best_qkfold SM median 2520 MHz (min 210), power median 59 W, throttled samples 21.7%
  qk_best_resfuse SM median 2520 MHz (min 210), power median 59 W, throttled samples 21.1%
  qk_best_qkfold_resfuse SM median 2520 MHz (min 210), power median 59 W, throttled samples 19.8%

optimization_results/20261127-2123
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager           36.642    38.204   1.000x       2.4    71.592   +0.00124     343.4
  256 qk_best            17.770    18.807   2.062x      64.7    71.859   +0.00062     191.7
  256 qk_best_qkfold     16.709    18.321   2.193x      67.3    71.842   +0.00071     192.6
  256 qk_best_resfuse     20.786    21.172   1.763x      69.1    71.729   +0.00054     167.7
  256 qk_best_qkfold_resfuse     20.143    20.830   1.819x      69.6    71.778   +0.00085     167.7
  512 qk_eager           62.100    62.276   1.000x       2.1    71.965   -0.00012    1196.3
  512 qk_best            43.022    43.078   1.443x      63.8    72.236   -0.00038     591.9
  512 qk_best_qkfold     40.090    40.138   1.549x      62.8    72.244   -0.00037     591.9
  512 qk_best_resfuse     41.381    41.459   1.501x      67.4    72.096   -0.00049     495.9
  512 qk_best_qkfold_resfuse     38.661    38.849   1.606x      66.6    72.105   -0.00043     495.9
 1024 qk_eager          289.234   289.320   1.000x       2.5    71.577   -0.00032    4600.1
 1024 qk_best           183.485   183.566   1.576x      64.0    71.748   -0.00069    2188.6
 1024 qk_best_qkfold    170.843   170.942   1.693x      63.6    71.726   -0.00070    2188.6
 1024 qk_best_resfuse    181.831   181.967   1.591x      66.3    71.685   -0.00068    1804.6
 1024 qk_best_qkfold_resfuse    170.235   170.380   1.699x      65.7    71.684   -0.00066    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_best_qkfold_resfuse SM median 2520 MHz (min 210), power median 57 W, throttled samples 19.9%
  qk_best_resfuse SM median 2520 MHz (min 210), power median 59 W, throttled samples 21.2%
  qk_best_qkfold SM median 2520 MHz (min 210), power median 59 W, throttled samples 23.1%
  qk_best        SM median 2520 MHz (min 210), power median 60 W, throttled samples 24.8%
  qk_eager       SM median 2685 MHz (min 300), power median 190 W, throttled samples 72.3%
```
