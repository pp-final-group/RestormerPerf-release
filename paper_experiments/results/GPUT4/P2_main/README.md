# P2. 主要結果：各棒最終版與最終系統同批比較

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set main` | [`20261127-1654`](20261127-1654/)（正序） | ✅ |
| `python tools/open_items.py whole --set main --reverse` | [`20261127-1755`](20261127-1755/)（反序） | ✅ |
| `python tools/open_items.py summary --set main` | — | ✅ |

## `python tools/open_items.py summary --set main`

```text
optimization_results/20261127-1654
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager          101.260   103.709   1.000x       2.9    71.618   +0.00114     343.4
  256 mn_hybrid_m1       78.992    80.299   1.282x     110.0    71.833   +0.00073     223.7
  256 mn_h0_final        86.274    87.299   1.174x     134.3    71.845   +0.00075     191.7
  256 mn_b_rows          70.543    71.367   1.435x     168.8    71.845   +0.00075     191.7
  256 mn_bloop_mdta      62.849    63.504   1.611x     122.9    71.862   +0.00055     191.7
  256 mn_final           63.772    64.860   1.588x     123.7    71.846   +0.00067     191.7
  512 mn_eager          393.384   396.716   1.000x       3.9    71.956   -0.00012    1196.3
  512 mn_hybrid_m1      298.267   301.796   1.319x     111.0    72.245   -0.00018     719.9
  512 mn_h0_final       333.310   337.510   1.180x     137.7    72.236   -0.00045     591.9
  512 mn_b_rows         268.768   273.097   1.464x     173.7    72.234   -0.00047     591.9
  512 mn_bloop_mdta     242.418   247.296   1.623x     121.8    72.238   -0.00046     591.9
  512 mn_final          261.776   266.752   1.503x     122.4    72.238   -0.00044     591.9
 1024 mn_eager         1644.170  1661.904   1.000x       5.3    71.584   -0.00025    4600.1
 1024 mn_hybrid_m1     1237.984  1248.812   1.328x     116.6    71.711   -0.00067    2700.6
 1024 mn_h0_final      1369.825  1384.506   1.200x     142.9    71.681   -0.00075    2188.6
 1024 mn_b_rows        1124.829  1146.562   1.462x     198.3    71.680   -0.00074    2188.6
 1024 mn_bloop_mdta    1052.294  1090.511   1.562x     138.7    71.723   -0.00088    2188.6
 1024 mn_final         1000.752  1030.944   1.643x     129.1    71.734   -0.00075    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_eager       SM median 885 MHz (min 585), power median 67 W, throttled samples 86.4%
  mn_hybrid_m1   SM median 585 MHz (min 585), power median 31 W, throttled samples 42.2%
  mn_h0_final    SM median 585 MHz (min 585), power median 31 W, throttled samples 39.7%
  mn_b_rows      SM median 585 MHz (min 585), power median 30 W, throttled samples 29.3%
  mn_bloop_mdta  SM median 585 MHz (min 525), power median 31 W, throttled samples 34.8%
  mn_final       SM median 585 MHz (min 525), power median 31 W, throttled samples 34.1%

optimization_results/20261127-1755
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager          107.170   108.431   1.000x       3.0    71.618   +0.00114     343.4
  256 mn_hybrid_m1       77.962    78.928   1.375x     109.8    71.827   +0.00082     223.7
  256 mn_h0_final        85.941    87.103   1.247x     137.5    71.851   +0.00065     191.7
  256 mn_b_rows          70.009    70.857   1.531x     171.0    71.857   +0.00065     191.7
  256 mn_bloop_mdta      62.614    63.236   1.712x     123.6    71.865   +0.00048     191.7
  256 mn_final           57.240    58.270   1.872x     129.8    71.846   +0.00067     191.7
  512 mn_eager          415.577   420.109   1.000x       2.9    71.956   -0.00012    1196.3
  512 mn_hybrid_m1      296.186   299.254   1.403x     111.0    72.245   -0.00019     719.9
  512 mn_h0_final       331.689   335.646   1.253x     138.3    72.234   -0.00037     591.9
  512 mn_b_rows         268.366   271.119   1.549x     172.0    72.236   -0.00041     591.9
  512 mn_bloop_mdta     239.450   243.075   1.736x     122.1    72.222   -0.00046     591.9
  512 mn_final          221.290   223.666   1.878x     120.5    72.238   -0.00042     591.9
 1024 mn_eager         1648.111  1691.179   1.000x       5.1    71.584   -0.00025    4600.1
 1024 mn_hybrid_m1     1234.110  1244.695   1.335x     117.1    71.710   -0.00066    2700.6
 1024 mn_h0_final      1365.809  1388.991   1.207x     144.4    71.697   -0.00063    2188.6
 1024 mn_b_rows        1121.740  1144.137   1.469x     199.3    71.697   -0.00063    2188.6
 1024 mn_bloop_mdta    1020.257  1051.170   1.615x     124.0    71.723   -0.00086    2188.6
 1024 mn_final          964.841   982.722   1.708x     123.4    71.734   -0.00075    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_final       SM median 585 MHz (min 570), power median 29 W, throttled samples 33.0%
  mn_bloop_mdta  SM median 585 MHz (min 555), power median 31 W, throttled samples 34.6%
  mn_b_rows      SM median 585 MHz (min 570), power median 30 W, throttled samples 29.2%
  mn_h0_final    SM median 585 MHz (min 585), power median 31 W, throttled samples 39.5%
  mn_hybrid_m1   SM median 585 MHz (min 585), power median 31 W, throttled samples 42.3%
  mn_eager       SM median 870 MHz (min 570), power median 67 W, throttled samples 87.2%
```
