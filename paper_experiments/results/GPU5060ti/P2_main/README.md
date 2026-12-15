# P2. 主要結果：各棒最終版與最終系統同批比較

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set main` | [`20261128-1850`](20261128-1850/)（正序） | ✅ |
| `python tools/open_items.py whole --set main --reverse` | [`20261128-1915`](20261128-1915/)（反序） | ✅ |
| `python tools/open_items.py summary --set main` | — | ✅ |

## `python tools/open_items.py summary --set main`

```text
optimization_results/20261128-1850
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager           40.481    44.130   1.000x       2.1    71.592   +0.00092     343.4
  256 mn_hybrid_m1       28.564    31.498   1.417x      37.2    71.819   +0.00077     223.7
  256 mn_h0_final        26.920    27.881   1.504x      48.5    71.843   +0.00062     191.7
  256 mn_b_rows          25.545    29.856   1.585x      50.4    71.841   +0.00078     191.7
  256 mn_bloop_mdta      25.851    26.485   1.566x      44.6    71.862   +0.00061     191.7
  256 mn_final           24.121    26.939   1.678x      44.0    71.839   +0.00075     191.7
  512 mn_eager          167.943   168.997   1.000x       1.7    71.954   -0.00024    1196.3
  512 mn_hybrid_m1      126.122   132.510   1.332x      40.5    72.233   -0.00027     719.9
  512 mn_h0_final       116.937   119.151   1.436x      53.6    72.232   -0.00051     591.9
  512 mn_b_rows         110.719   116.386   1.517x      58.5    72.228   -0.00053     591.9
  512 mn_bloop_mdta     105.796   108.985   1.587x      46.3    72.225   -0.00038     591.9
  512 mn_final           98.615   100.085   1.703x      45.7    72.230   -0.00051     591.9
 1024 mn_eager          713.368   725.845   1.000x       2.3    71.645   -0.00017    4600.1
 1024 mn_hybrid_m1      529.353   533.014   1.348x      43.0    71.764   -0.00054    2700.6
 1024 mn_h0_final       480.567   481.138   1.484x      52.9    71.744   -0.00068    2188.6
 1024 mn_b_rows         465.864   468.388   1.531x      81.8    71.744   -0.00069    2188.6
 1024 mn_bloop_mdta     436.219   437.710   1.635x      47.3    71.740   -0.00065    2188.6
 1024 mn_final          405.780   407.581   1.758x      45.8    71.750   -0.00060    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_eager       SM median 2760 MHz (min 322), power median 166 W, throttled samples 0.0%
  mn_hybrid_m1   SM median 2745 MHz (min 180), power median 90 W, throttled samples 0.0%
  mn_h0_final    SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  mn_b_rows      SM median 570 MHz (min 172), power median 13 W, throttled samples 0.0%
  mn_bloop_mdta  SM median 2610 MHz (min 180), power median 25 W, throttled samples 0.0%
  mn_final       SM median 2602 MHz (min 180), power median 24 W, throttled samples 0.0%

optimization_results/20261128-1915
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 mn_eager           40.933    52.468   1.000x       2.0    71.592   +0.00092     343.4
  256 mn_hybrid_m1       30.154    39.144   1.357x      38.1    71.837   +0.00065     223.7
  256 mn_h0_final        27.315    31.453   1.499x      51.5    71.877   +0.00071     191.7
  256 mn_b_rows          26.373    29.340   1.552x      52.2    71.869   +0.00070     191.7
  256 mn_bloop_mdta      25.756    31.196   1.589x      46.0    71.865   +0.00057     191.7
  256 mn_final           24.033    28.986   1.703x      43.8    71.842   +0.00073     191.7
  512 mn_eager          171.435   175.888   1.000x       1.7    71.954   -0.00024    1196.3
  512 mn_hybrid_m1      126.552   132.848   1.355x      42.1    72.236   -0.00029     719.9
  512 mn_h0_final       114.886   115.738   1.492x      55.2    72.231   -0.00048     591.9
  512 mn_b_rows         110.682   111.644   1.549x      62.0    72.233   -0.00056     591.9
  512 mn_bloop_mdta     105.453   106.427   1.626x      45.9    72.220   -0.00044     591.9
  512 mn_final           98.864    99.869   1.734x      44.3    72.231   -0.00054     591.9
 1024 mn_eager          709.631   727.136   1.000x       2.0    71.645   -0.00017    4600.1
 1024 mn_hybrid_m1      536.948   556.422   1.322x      44.4    71.761   -0.00060    2700.6
 1024 mn_h0_final       484.841   502.828   1.464x      57.5    71.734   -0.00066    2188.6
 1024 mn_b_rows         467.987   486.285   1.516x      82.6    71.747   -0.00071    2188.6
 1024 mn_bloop_mdta     435.192   436.136   1.631x      46.4    71.763   -0.00056    2188.6
 1024 mn_final          405.588   407.793   1.750x      45.7    71.750   -0.00058    2188.6

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  mn_final       SM median 2602 MHz (min 172), power median 24 W, throttled samples 0.0%
  mn_bloop_mdta  SM median 2617 MHz (min 172), power median 25 W, throttled samples 0.0%
  mn_b_rows      SM median 772 MHz (min 180), power median 13 W, throttled samples 0.0%
  mn_h0_final    SM median 2595 MHz (min 180), power median 24 W, throttled samples 0.0%
  mn_hybrid_m1   SM median 2745 MHz (min 180), power median 84 W, throttled samples 0.0%
  mn_eager       SM median 2760 MHz (min 337), power median 167 W, throttled samples 0.0%
```
