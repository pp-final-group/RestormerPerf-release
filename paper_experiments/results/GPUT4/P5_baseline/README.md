# P5. §3.1.1 的動機：plain Inductor 的 layout 退化，Hybrid 與 M1 各自的效果

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set baseline` | [`20261129-1537`](20261129-1537/)（正序） | ✅ |
| `python tools/open_items.py whole --set baseline --reverse` | [`20261129-1842`](20261129-1842/)（反序） | ✅ |
| `python tools/open_items.py summary --set baseline` | — | ✅ |

## `python tools/open_items.py summary --set baseline`

```text
optimization_results/20261129-1537
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager           97.745    98.360   1.000x       4.4    71.618   +0.00114     343.4
  256 bl_inductor       153.315   154.554   0.638x     118.0    71.837   +0.00074     223.2
  256 bl_hybrid          89.224    90.000   1.096x     118.1    71.821   +0.00062     224.0
  256 bl_hybrid_m1       72.760    74.005   1.343x     114.1    71.829   +0.00066     223.7
  256 bl_full_default     78.214    78.911   1.250x     104.2    71.830   +0.00061     227.8
  256 bl_full_reduce_overhead     77.809    78.660   1.256x     104.9    71.854   +0.00055      54.3
  512 bl_eager          375.837   378.117   1.000x       2.9    71.956   -0.00012    1196.3
  512 bl_inductor       669.007   670.762   0.562x     119.5    72.227   -0.00017     718.8
  512 bl_hybrid         345.507   350.249   1.088x     117.4    72.220   -0.00020     719.3
  512 bl_hybrid_m1      281.818   283.178   1.334x     115.4    72.243   -0.00024     719.9
  512 bl_full_default    303.930   306.570   1.237x      99.7    72.249   -0.00044     722.6
  512 bl_full_reduce_overhead    304.038   306.164   1.236x     102.8    72.232   -0.00043      55.4
 1024 bl_eager         1605.414  1632.948   1.000x       3.6    71.584   -0.00025    4600.1
 1024 bl_inductor      2901.705  2921.527   0.553x     126.9    71.693   -0.00068    2692.1
 1024 bl_hybrid        1481.649  1503.895   1.084x     123.3    71.720   -0.00075    2692.8
 1024 bl_hybrid_m1     1179.961  1196.623   1.361x     121.2    71.706   -0.00064    2700.6
 1024 bl_full_default   1294.130  1315.569   1.241x     110.6    71.711   -0.00081    2705.0
 1024 bl_full_reduce_overhead   1288.655  1310.935   1.246x     111.8    71.739   -0.00074      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_eager       SM median 945 MHz (min 585), power median 67 W, throttled samples 83.5%
  bl_inductor    SM median 975 MHz (min 585), power median 63 W, throttled samples 58.5%
  bl_hybrid      SM median 645 MHz (min 585), power median 32 W, throttled samples 44.6%
  bl_hybrid_m1   SM median 585 MHz (min 585), power median 31 W, throttled samples 39.7%
  bl_full_default SM median 690 MHz (min 435), power median 32 W, throttled samples 44.5%
  bl_full_reduce_overhead SM median 660 MHz (min 465), power median 32 W, throttled samples 44.1%

optimization_results/20261129-1842
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager          119.916   122.176   1.000x       5.4    71.618   +0.00114     343.4
  256 bl_inductor       192.456   197.041   0.623x     137.6    71.844   +0.00080     223.2
  256 bl_hybrid         122.415   125.144   0.980x     132.2    71.827   +0.00060     224.0
  256 bl_hybrid_m1       96.951    98.704   1.237x     130.6    71.827   +0.00083     223.7
  256 bl_full_default    102.840   104.990   1.166x     117.5    71.830   +0.00063     227.8
  256 bl_full_reduce_overhead    104.144   107.451   1.151x     120.0    71.846   +0.00061      54.3
  512 bl_eager          506.786   522.750   1.000x       4.0    71.956   -0.00012    1196.3
  512 bl_inductor       763.476   788.275   0.664x     136.0    72.214   -0.00018     718.8
  512 bl_hybrid         463.911   481.458   1.092x     132.1    72.223   -0.00026     719.3
  512 bl_hybrid_m1      377.565   385.136   1.342x     133.2    72.242   -0.00026     719.9
  512 bl_full_default    406.111   416.489   1.248x     114.0    72.242   -0.00053     722.6
  512 bl_full_reduce_overhead    404.075   416.371   1.254x     114.0    72.236   -0.00054      55.4
 1024 bl_eager         2016.147  2153.237   1.000x       4.4    71.584   -0.00025    4600.1
 1024 bl_inductor      3221.017  3262.245   0.626x     143.3    71.699   -0.00066    2692.1
 1024 bl_hybrid        1826.172  1888.097   1.104x     139.7    71.724   -0.00067    2692.8
 1024 bl_hybrid_m1     1454.916  1531.223   1.386x     137.7    71.699   -0.00066    2700.6
 1024 bl_full_default   1564.114  1645.797   1.289x     121.5    71.726   -0.00078    2705.0
 1024 bl_full_reduce_overhead   1563.572  1648.230   1.289x     123.2    71.724   -0.00084      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_full_reduce_overhead SM median 585 MHz (min 300), power median 36 W, throttled samples 45.0%
  bl_full_default SM median 585 MHz (min 300), power median 38 W, throttled samples 45.7%
  bl_hybrid_m1   SM median 585 MHz (min 300), power median 35 W, throttled samples 41.0%
  bl_hybrid      SM median 585 MHz (min 300), power median 37 W, throttled samples 46.3%
  bl_inductor    SM median 585 MHz (min 300), power median 62 W, throttled samples 57.3%
  bl_eager       SM median 585 MHz (min 360), power median 66 W, throttled samples 85.0%
```
