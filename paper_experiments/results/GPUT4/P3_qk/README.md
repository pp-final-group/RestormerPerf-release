# P3. 最終系統的模組判定：qkfold 與 Residual Fusion 的 2x2 拆解

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set qk` | [`20261127-1857`](20261127-1857/)（正序） | ✅ |
| `python tools/open_items.py whole --set qk --reverse` | [`20261127-1939`](20261127-1939/)（反序） | ✅ |
| `python tools/open_items.py summary --set qk` | — | ✅ |

## `python tools/open_items.py summary --set qk`

```text
optimization_results/20261127-1857
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager          102.141   103.149   1.000x       3.0    71.618   +0.00114     343.4
  256 qk_best            65.775    66.610   1.553x     123.7    71.884   +0.00046     191.7
  256 qk_best_qkfold     59.251    59.884   1.724x     121.7    71.862   +0.00053     191.7
  256 qk_best_resfuse     60.124    60.798   1.699x      94.7    71.746   +0.00046     167.7
  256 qk_best_qkfold_resfuse     56.731    57.765   1.800x      94.5    71.798   +0.00092     167.7
  512 qk_eager          399.879   403.690   1.000x       3.4    71.956   -0.00012    1196.3
  512 qk_best           244.289   247.970   1.637x     120.8    72.226   -0.00045     591.9
  512 qk_best_qkfold    227.085   230.266   1.761x     119.7    72.238   -0.00044     591.9
  512 qk_best_resfuse    229.308   232.569   1.744x      87.4    72.118   -0.00038     495.9
  512 qk_best_qkfold_resfuse    215.383   219.035   1.857x      85.8    72.098   -0.00036     495.9
 1024 qk_eager         1643.707  1670.197   1.000x       5.0    71.584   -0.00025    4600.1
 1024 qk_best          1035.611  1061.160   1.587x     124.7    71.722   -0.00084    2188.6
 1024 qk_best_qkfold    973.955   998.613   1.688x     120.1    71.734   -0.00075    2188.6
 1024 qk_best_resfuse    973.125   996.873   1.689x      89.0    71.653   -0.00067    1804.6
 1024 qk_best_qkfold_resfuse    919.409   944.433   1.788x      86.3    71.659   -0.00066    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_eager       SM median 885 MHz (min 585), power median 67 W, throttled samples 86.6%
  qk_best        SM median 585 MHz (min 570), power median 31 W, throttled samples 35.2%
  qk_best_qkfold SM median 585 MHz (min 570), power median 31 W, throttled samples 34.1%
  qk_best_resfuse SM median 585 MHz (min 585), power median 31 W, throttled samples 37.4%
  qk_best_qkfold_resfuse SM median 585 MHz (min 585), power median 31 W, throttled samples 36.3%

optimization_results/20261127-1939
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 qk_eager          106.967   108.759   1.000x       3.1    71.618   +0.00114     343.4
  256 qk_best            65.169    66.198   1.641x     128.2    71.880   +0.00062     191.7
  256 qk_best_qkfold     62.160    62.861   1.721x     124.5    71.862   +0.00053     191.7
  256 qk_best_resfuse     60.047    60.559   1.781x      98.3    71.717   +0.00042     167.7
  256 qk_best_qkfold_resfuse     54.699    55.368   1.956x      98.0    71.793   +0.00094     167.7
  512 qk_eager          419.930   427.169   1.000x       4.3    71.956   -0.00012    1196.3
  512 qk_best           275.521   281.179   1.524x     124.5    72.222   -0.00046     591.9
  512 qk_best_qkfold    261.114   265.188   1.608x     122.3    72.237   -0.00043     591.9
  512 qk_best_resfuse    257.111   261.584   1.633x      89.9    72.123   -0.00039     495.9
  512 qk_best_qkfold_resfuse    209.833   212.612   2.001x      90.0    72.092   -0.00046     495.9
 1024 qk_eager         1652.937  1690.175   1.000x       3.7    71.584   -0.00025    4600.1
 1024 qk_best          1056.527  1086.785   1.565x     129.6    71.723   -0.00086    2188.6
 1024 qk_best_qkfold   1000.863  1029.056   1.652x     123.7    71.734   -0.00075    2188.6
 1024 qk_best_resfuse    997.080  1022.404   1.658x      90.5    71.644   -0.00062    1804.6
 1024 qk_best_qkfold_resfuse    910.644   930.786   1.815x      86.2    71.679   -0.00058    1804.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  qk_best_qkfold_resfuse SM median 585 MHz (min 585), power median 29 W, throttled samples 35.7%
  qk_best_resfuse SM median 585 MHz (min 540), power median 31 W, throttled samples 37.5%
  qk_best_qkfold SM median 585 MHz (min 525), power median 31 W, throttled samples 34.2%
  qk_best        SM median 585 MHz (min 540), power median 31 W, throttled samples 35.1%
  qk_eager       SM median 870 MHz (min 570), power median 67 W, throttled samples 86.4%
```
