# P4. Methodology 其餘模組：Depthwise-Norm MDTA 與四項全開版本

| 結果組別 | 內容 |
|---|---|
| [`20261127-1709`](20261127-1709/) | `whole --set full`（正序） |
| [`20261127-1746`](20261127-1746/) | `whole --set full --reverse`（反序） |

## `summary --set full`

```text
optimization_results/20261127-1709
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager           41.429    47.525   1.000x       2.8    71.592   +0.00124     343.4
  256 fu_best            22.999    23.936   1.801x      77.3    71.855   +0.00080     191.7
  256 fu_best_resfuse     21.788    22.184   1.901x      72.4    71.742   +0.00054     167.7
  256 fu_best_qkfold_resfuse     20.897    23.417   1.982x      70.8    71.783   +0.00094     167.7
  256 fu_best_dwnorm     18.491    18.845   2.240x     112.3    71.863   +0.00061     191.7
  256 fu_all             21.937    22.991   1.888x     109.7    71.785   +0.00092     167.7
  512 fu_eager           62.064    62.472   1.000x       2.5    71.965   -0.00012    1196.3
  512 fu_best            42.962    43.031   1.445x      76.4    72.243   -0.00038     591.9
  512 fu_best_resfuse     41.386    41.551   1.500x      71.4    72.093   -0.00036     495.9
  512 fu_best_qkfold_resfuse     38.676    38.800   1.605x      69.2    72.105   -0.00043     495.9
  512 fu_best_dwnorm     42.949    43.101   1.445x     117.9    72.239   -0.00035     591.9
  512 fu_all             41.648    41.697   1.490x      96.4    72.113   -0.00046     495.9
 1024 fu_eager          289.094   289.172   1.000x       2.7    71.577   -0.00032    4600.1
 1024 fu_best           183.520   183.666   1.575x      74.7    71.748   -0.00069    2188.6
 1024 fu_best_resfuse    181.868   182.023   1.590x      69.0    71.685   -0.00068    1804.6
 1024 fu_best_qkfold_resfuse    170.257   170.401   1.698x      68.3    71.684   -0.00066    1804.6
 1024 fu_best_dwnorm    180.415   180.556   1.602x      99.1    71.745   -0.00066    2188.6
 1024 fu_all            179.773   179.848   1.608x      81.8    71.691   -0.00066    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_eager       SM median 2685 MHz (min 210), power median 161 W, throttled samples 64.5%
  fu_best        SM median 2520 MHz (min 210), power median 60 W, throttled samples 23.1%
  fu_best_resfuse SM median 2520 MHz (min 210), power median 60 W, throttled samples 19.6%
  fu_best_qkfold_resfuse SM median 2520 MHz (min 210), power median 59 W, throttled samples 19.5%
  fu_best_dwnorm SM median 1110 MHz (min 210), power median 43 W, throttled samples 15.8%
  fu_all         SM median 2520 MHz (min 210), power median 57 W, throttled samples 15.0%

optimization_results/20261127-1746
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 fu_eager           36.860    38.122   1.000x       2.5    71.592   +0.00124     343.4
  256 fu_best            17.987    18.531   2.049x      67.4    71.826   +0.00074     191.7
  256 fu_best_resfuse     18.728    19.675   1.968x      62.4    71.729   +0.00054     167.7
  256 fu_best_qkfold_resfuse     18.338    19.596   2.010x      61.2    71.783   +0.00094     167.7
  256 fu_best_dwnorm     16.205    17.674   2.275x      97.3    71.861   +0.00056     191.7
  256 fu_all             17.249    17.633   2.137x      94.1    71.785   +0.00092     167.7
  512 fu_eager           62.082    62.310   1.000x       2.2    71.965   -0.00012    1196.3
  512 fu_best            42.961    43.012   1.445x      66.5    72.236   -0.00038     591.9
  512 fu_best_resfuse     41.385    41.469   1.500x      61.5    72.096   -0.00049     495.9
  512 fu_best_qkfold_resfuse     38.683    38.747   1.605x      59.2    72.108   -0.00047     495.9
  512 fu_best_dwnorm     42.972    43.034   1.445x     100.2    72.242   -0.00044     591.9
  512 fu_all             41.640    41.699   1.491x      95.6    72.113   -0.00046     495.9
 1024 fu_eager          289.413   289.480   1.000x       2.4    71.577   -0.00032    4600.1
 1024 fu_best           183.543   183.685   1.577x      65.0    71.736   -0.00079    2188.6
 1024 fu_best_resfuse    181.893   182.032   1.591x      60.4    71.685   -0.00068    1804.6
 1024 fu_best_qkfold_resfuse    170.282   170.400   1.700x      59.1    71.684   -0.00066    1804.6
 1024 fu_best_dwnorm    180.440   180.507   1.604x      86.0    71.745   -0.00066    2188.6
 1024 fu_all            179.785   179.894   1.610x      81.6    71.693   -0.00075    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  fu_all         SM median 2520 MHz (min 210), power median 57 W, throttled samples 15.6%
  fu_best_dwnorm SM median 2520 MHz (min 210), power median 58 W, throttled samples 17.6%
  fu_best_qkfold_resfuse SM median 2520 MHz (min 210), power median 60 W, throttled samples 21.4%
  fu_best_resfuse SM median 2520 MHz (min 210), power median 60 W, throttled samples 22.1%
  fu_best        SM median 2520 MHz (min 210), power median 60 W, throttled samples 23.9%
  fu_eager       SM median 2685 MHz (min 480), power median 188 W, throttled samples 72.0%
```
