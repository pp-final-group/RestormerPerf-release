# P2. 主要結果：各棒最終版與最終系統同批比較

| 結果組別 | 內容 |
|---|---|
| [`20261127-2220`](20261127-2220/) | `whole --set main`（正序） |
| [`20261127-2249`](20261127-2249/) | `whole --set main --reverse`（反序） |

## `summary --set main`

```text
optimization_results/20261127-2220
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager           50.038    52.007   1.000x       2.8    71.592   +0.00124     343.4
  256 mn_hybrid_m1       17.758    18.655   2.818x      56.4    71.849   +0.00068     223.7
  256 mn_h0_final        20.382    22.350   2.455x      77.0    71.859   +0.00071     191.7
  256 mn_b_rows          17.782    18.293   2.814x      83.1    71.830   +0.00074     191.7
  256 mn_bloop_mdta      19.103    20.122   2.619x      69.7    71.858   +0.00070     191.7
  256 mn_final           19.033    20.205   2.629x      67.3    71.842   +0.00071     192.6
  512 mn_eager           62.037    62.312   1.000x       2.3    71.965   -0.00012    1196.3
  512 mn_hybrid_m1       51.760    51.820   1.199x      55.1    72.241   -0.00024     719.9
  512 mn_h0_final        46.631    46.702   1.330x      76.7    72.245   -0.00035     591.9
  512 mn_b_rows          45.801    45.869   1.354x      76.1    72.237   -0.00037     591.9
  512 mn_bloop_mdta      43.020    43.084   1.442x      68.1    72.243   -0.00038     591.9
  512 mn_final           40.091    40.149   1.547x      65.4    72.253   -0.00033     591.9
 1024 mn_eager          289.063   289.126   1.000x       2.5    71.577   -0.00032    4600.1
 1024 mn_hybrid_m1      233.265   233.395   1.239x      56.4    71.730   -0.00078    2700.6
 1024 mn_h0_final       208.761   208.893   1.385x      79.1    71.692   -0.00089    2188.6
 1024 mn_b_rows         206.245   206.367   1.402x      74.6    71.693   -0.00087    2188.6
 1024 mn_bloop_mdta     183.457   183.569   1.576x      67.3    71.748   -0.00069    2188.6
 1024 mn_final          170.852   170.982   1.692x      66.1    71.726   -0.00070    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_eager       SM median 2685 MHz (min 210), power median 165 W, throttled samples 64.9%
  mn_hybrid_m1   SM median 2520 MHz (min 210), power median 61 W, throttled samples 32.1%
  mn_h0_final    SM median 2520 MHz (min 210), power median 60 W, throttled samples 23.6%
  mn_b_rows      SM median 2520 MHz (min 210), power median 59 W, throttled samples 22.9%
  mn_bloop_mdta  SM median 2520 MHz (min 210), power median 60 W, throttled samples 23.9%
  mn_final       SM median 2520 MHz (min 210), power median 60 W, throttled samples 22.9%

optimization_results/20261127-2249
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager           38.807    39.598   1.000x       2.6    71.592   +0.00124     343.4
  256 mn_hybrid_m1       17.992    18.724   2.157x      55.1    71.850   +0.00056     223.7
  256 mn_h0_final        18.521    20.294   2.095x      76.8    71.847   +0.00075     191.7
  256 mn_b_rows          17.776    18.630   2.183x      80.3    71.838   +0.00066     191.7
  256 mn_bloop_mdta      18.186    18.761   2.134x      68.2    71.871   +0.00073     191.7
  256 mn_final           17.253    18.215   2.249x      66.3    71.866   +0.00064     192.6
  512 mn_eager           62.109    62.380   1.000x       2.2    71.965   -0.00012    1196.3
  512 mn_hybrid_m1       51.746    51.811   1.200x      54.5    72.247   -0.00025     719.9
  512 mn_h0_final        46.625    46.704   1.332x      77.3    72.233   -0.00035     591.9
  512 mn_b_rows          45.818    45.879   1.356x      76.7    72.242   -0.00040     591.9
  512 mn_bloop_mdta      42.985    43.054   1.445x      67.9    72.243   -0.00038     591.9
  512 mn_final           40.068    40.126   1.550x      66.4    72.247   -0.00031     591.9
 1024 mn_eager          289.207   289.273   1.000x       2.5    71.577   -0.00032    4600.1
 1024 mn_hybrid_m1      233.266   233.408   1.240x      56.7    71.733   -0.00073    2700.6
 1024 mn_h0_final       208.795   208.953   1.385x      81.1    71.698   -0.00092    2188.6
 1024 mn_b_rows         206.227   206.344   1.402x      75.5    71.698   -0.00092    2188.6
 1024 mn_bloop_mdta     183.463   183.581   1.576x      68.8    71.748   -0.00069    2188.6
 1024 mn_final          170.809   170.954   1.693x      66.3    71.726   -0.00070    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_final       SM median 2520 MHz (min 210), power median 58 W, throttled samples 22.8%
  mn_bloop_mdta  SM median 2520 MHz (min 210), power median 59 W, throttled samples 23.3%
  mn_b_rows      SM median 2520 MHz (min 210), power median 59 W, throttled samples 22.6%
  mn_h0_final    SM median 2520 MHz (min 210), power median 59 W, throttled samples 22.9%
  mn_hybrid_m1   SM median 2520 MHz (min 210), power median 61 W, throttled samples 31.9%
  mn_eager       SM median 2685 MHz (min 555), power median 179 W, throttled samples 69.3%
```
