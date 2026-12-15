# P5. §3.1.1 的動機：plain Inductor 的 layout 退化，Hybrid 與 M1 各自的效果

| 結果組別 | 內容 |
|---|---|
| [`20261127-1821`](20261127-1821/) | `whole --set baseline`（正序） |
| [`20261127-1851`](20261127-1851/) | `whole --set baseline --reverse`（反序） |

## `summary --set baseline`

```text
optimization_results/20261127-1821
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager           36.823    38.086   1.000x       2.4    71.592   +0.00124     343.4
  256 bl_inductor        21.838    22.391   1.686x      54.0    71.853   +0.00065     222.7
  256 bl_hybrid          17.873    18.408   2.060x      53.8    71.852   +0.00067     223.5
  256 bl_hybrid_m1       17.318    17.809   2.126x      53.4    71.843   +0.00063     223.7
  256 bl_full_default     16.043    16.808   2.295x      50.1    71.817   +0.00055     227.8
  256 bl_full_reduce_overhead     11.422    11.471   3.224x      50.0    71.840   +0.00059      54.3
  512 bl_eager           62.048    62.266   1.000x       2.2    71.965   -0.00012    1196.3
  512 bl_inductor        81.415    81.464   0.762x      54.8    72.239   -0.00030     718.8
  512 bl_hybrid          52.920    52.973   1.173x      53.6    72.231   -0.00025     719.3
  512 bl_hybrid_m1       51.779    51.829   1.198x      53.2    72.248   -0.00032     719.9
  512 bl_full_default     56.533    56.579   1.098x      50.5    72.234   -0.00050     722.6
  512 bl_full_reduce_overhead     55.944    55.988   1.109x      51.0    72.241   -0.00052      55.4
 1024 bl_eager          289.098   289.195   1.000x       2.4    71.577   -0.00032    4600.1
 1024 bl_inductor       456.126   456.232   0.634x      56.5    71.733   -0.00064    2692.1
 1024 bl_hybrid         235.459   235.606   1.228x      54.7    71.701   -0.00069    2692.8
 1024 bl_hybrid_m1      233.323   233.476   1.239x      54.5    71.723   -0.00074    2700.6
 1024 bl_full_default    247.062   247.159   1.170x      52.4    71.728   -0.00078    2705.0
 1024 bl_full_reduce_overhead    246.409   246.521   1.173x      52.3    71.731   -0.00075      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_eager       SM median 2685 MHz (min 210), power median 184 W, throttled samples 71.9%
  bl_inductor    SM median 2520 MHz (min 210), power median 62 W, throttled samples 41.4%
  bl_hybrid      SM median 2520 MHz (min 210), power median 63 W, throttled samples 32.4%
  bl_hybrid_m1   SM median 2520 MHz (min 210), power median 62 W, throttled samples 33.1%
  bl_full_default SM median 2520 MHz (min 210), power median 63 W, throttled samples 34.9%
  bl_full_reduce_overhead SM median 2520 MHz (min 210), power median 63 W, throttled samples 35.0%

optimization_results/20261127-1851
 size arm            GPU med ms       p95 vs eager 1st fwd s PSNR vs32  dGT u8 dB alloc MiB
  256 bl_eager           39.444    43.371   1.000x       2.7    71.592   +0.00124     343.4
  256 bl_inductor        25.145    25.756   1.569x      61.1    71.834   +0.00076     222.7
  256 bl_hybrid          19.975    21.581   1.975x      59.1    71.860   +0.00060     223.5
  256 bl_hybrid_m1       17.030    18.718   2.316x      53.7    71.856   +0.00069     223.7
  256 bl_full_default     15.789    16.631   2.498x      49.4    71.826   +0.00058     227.8
  256 bl_full_reduce_overhead     11.381    11.420   3.466x      50.4    71.827   +0.00055      54.3
  512 bl_eager           62.132    62.444   1.000x       2.4    71.965   -0.00012    1196.3
  512 bl_inductor        81.396    81.479   0.763x      60.5    72.245   -0.00035     718.8
  512 bl_hybrid          52.883    52.943   1.175x      58.6    72.230   -0.00025     719.3
  512 bl_hybrid_m1       51.756    51.802   1.200x      54.0    72.243   -0.00024     719.9
  512 bl_full_default     56.516    56.566   1.099x      50.3    72.242   -0.00046     722.6
  512 bl_full_reduce_overhead     55.975    56.015   1.110x      51.2    72.238   -0.00047      55.4
 1024 bl_eager          289.349   289.412   1.000x       2.6    71.577   -0.00032    4600.1
 1024 bl_inductor       455.938   456.204   0.635x      62.0    71.733   -0.00065    2692.1
 1024 bl_hybrid         235.423   235.532   1.229x      61.1    71.701   -0.00069    2692.8
 1024 bl_hybrid_m1      233.301   233.425   1.240x      58.6    71.731   -0.00074    2700.6
 1024 bl_full_default    247.126   247.262   1.171x      52.2    71.717   -0.00073    2705.0
 1024 bl_full_reduce_overhead    246.381   246.471   1.174x      52.2    71.729   -0.00079      60.5

GPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)
  bl_full_reduce_overhead SM median 2520 MHz (min 210), power median 60 W, throttled samples 34.6%
  bl_full_default SM median 2520 MHz (min 210), power median 62 W, throttled samples 35.2%
  bl_hybrid_m1   SM median 2520 MHz (min 210), power median 62 W, throttled samples 32.1%
  bl_hybrid      SM median 2520 MHz (min 210), power median 62 W, throttled samples 31.0%
  bl_inductor    SM median 2520 MHz (min 210), power median 62 W, throttled samples 39.5%
  bl_eager       SM median 2685 MHz (min 270), power median 174 W, throttled samples 66.4%
```
