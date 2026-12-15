# P5. §3.1.1 的動機：plain Inductor 的 layout 退化，Hybrid 與 M1 各自的效果

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/open_items.py whole --set baseline` | [`20261128-2106`](20261128-2106/)（正序） | ✅ |
| `python tools/open_items.py whole --set baseline --reverse` | [`20261128-2132`](20261128-2132/)（反序） | ✅ |
| `python tools/open_items.py summary --set baseline` | — | ✅ |

## `python tools/open_items.py summary --set baseline`

```text
optimization_results/20261128-2106
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager           40.679    52.657   1.000x       1.9    71.592   +0.00092     343.4
  256 bl_inductor        52.955    57.254   0.768x      39.6    71.813   +0.00062     223.2
  256 bl_hybrid          33.517    38.689   1.214x      38.6    71.838   +0.00066     224.0
  256 bl_hybrid_m1       30.064    37.273   1.353x      39.5    71.822   +0.00069     223.7
  256 bl_full_default     33.686    35.744   1.208x      36.6    71.849   +0.00066     227.8
  256 bl_full_reduce_overhead     31.441    32.224   1.294x      36.2    71.828   +0.00072      54.3
  512 bl_eager          168.346   172.373   1.000x       1.6    71.954   -0.00024    1196.3
  512 bl_inductor       291.298   298.796   0.578x      46.1    72.238   -0.00033     718.8
  512 bl_hybrid         154.633   162.573   1.089x      38.6    72.247   -0.00037     719.3
  512 bl_hybrid_m1      127.884   131.528   1.316x      45.4    72.236   -0.00020     719.9
  512 bl_full_default    144.936   146.309   1.162x      40.4    72.252   -0.00045     722.6
  512 bl_full_reduce_overhead    143.067   147.993   1.177x      41.2    72.242   -0.00047      55.4
 1024 bl_eager          703.720   718.641   1.000x       2.0    71.645   -0.00017    4600.1
 1024 bl_inductor      1349.777  1389.602   0.521x      48.9    71.765   -0.00066    2692.1
 1024 bl_hybrid         655.306   671.417   1.074x      43.2    71.783   -0.00068    2692.8
 1024 bl_hybrid_m1      529.630   545.784   1.329x      46.1    71.762   -0.00061    2700.6
 1024 bl_full_default    600.847   601.576   1.171x      42.4    71.762   -0.00081    2705.0
 1024 bl_full_reduce_overhead    602.826   618.632   1.167x      44.8    71.749   -0.00078      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_eager       SM median 2760 MHz (min 180), power median 167 W, throttled samples 0.0%
  bl_inductor    SM median 2767 MHz (min 180), power median 119 W, throttled samples 0.0%
  bl_hybrid      SM median 2745 MHz (min 180), power median 107 W, throttled samples 0.0%
  bl_hybrid_m1   SM median 2745 MHz (min 180), power median 75 W, throttled samples 0.0%
  bl_full_default SM median 2730 MHz (min 172), power median 101 W, throttled samples 0.0%
  bl_full_reduce_overhead SM median 2730 MHz (min 180), power median 101 W, throttled samples 0.0%

optimization_results/20261128-2132
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager           40.654    50.758   1.000x       1.9    71.592   +0.00092     343.4
  256 bl_inductor        53.566    55.832   0.759x      37.6    71.802   +0.00071     223.2
  256 bl_hybrid          33.068    34.819   1.229x      38.0    71.813   +0.00068     224.0
  256 bl_hybrid_m1       28.412    31.573   1.431x      36.2    71.819   +0.00060     223.7
  256 bl_full_default     32.906    33.487   1.235x      35.2    71.829   +0.00075     227.8
  256 bl_full_reduce_overhead     31.134    31.796   1.306x      36.5    71.841   +0.00052      54.3
  512 bl_eager          167.703   167.980   1.000x       1.6    71.954   -0.00024    1196.3
  512 bl_inductor       289.648   290.854   0.579x      46.5    72.238   -0.00043     718.8
  512 bl_hybrid         146.830   147.625   1.142x      41.7    72.236   -0.00027     719.3
  512 bl_hybrid_m1      125.838   126.081   1.333x      41.2    72.238   -0.00029     719.9
  512 bl_full_default    144.205   144.513   1.163x      39.6    72.245   -0.00048     722.6
  512 bl_full_reduce_overhead    143.150   147.257   1.172x      40.8    72.229   -0.00044      55.4
 1024 bl_eager          700.584   703.179   1.000x       2.1    71.645   -0.00017    4600.1
 1024 bl_inductor      1315.008  1343.873   0.533x      44.8    71.773   -0.00068    2692.1
 1024 bl_hybrid         630.952   641.410   1.110x      44.2    71.795   -0.00061    2692.8
 1024 bl_hybrid_m1      527.914   528.365   1.327x      44.0    71.767   -0.00058    2700.6
 1024 bl_full_default    600.802   601.485   1.166x      45.2    71.754   -0.00078    2705.0
 1024 bl_full_reduce_overhead    599.890   600.350   1.168x      42.2    71.737   -0.00083      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_full_reduce_overhead SM median 2730 MHz (min 180), power median 102 W, throttled samples 0.1%
  bl_full_default SM median 2730 MHz (min 172), power median 101 W, throttled samples 0.0%
  bl_hybrid_m1   SM median 2745 MHz (min 172), power median 88 W, throttled samples 0.0%
  bl_hybrid      SM median 2745 MHz (min 172), power median 101 W, throttled samples 0.0%
  bl_inductor    SM median 2767 MHz (min 180), power median 120 W, throttled samples 0.0%
  bl_eager       SM median 2760 MHz (min 180), power median 169 W, throttled samples 0.0%
```
