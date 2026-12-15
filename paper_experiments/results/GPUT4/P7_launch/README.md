# P7. 256² 的分析（不計時、不使用 GPU；解釋小尺寸結果，不作優化，列為未來工作）

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/launch_count.py "$(dirname "$(ls -d optimization_results/*/pf_audit \| tail…` | [`20261129-2055`](20261129-2055/) | ✅ |

## `python tools/launch_count.py "$(dirname "$(ls -d optimization_results/*/pf_audit | tail -1)")" --…`

```text
--- 256²: per forward ---
arm                          kernels  launches    gpu ms  host launch ms
pf_b_rows                        914       912     70.69           13.74
pf_bloop_mdta                    926       924     62.93           11.34
pf_final                         838       836     63.52            9.96
pf_best_qkfold_resfuse           919       830     55.19            9.78

--- 512²: per forward ---
arm                          kernels  launches    gpu ms  host launch ms
pf_b_rows                        915       914    306.11          120.52
pf_bloop_mdta                    935       934    290.97           93.99
pf_final                         847       846    280.89           78.80
pf_best_qkfold_resfuse           931       843    264.65           76.85

source: /content/RestormerPerf/optimization_results/20261129-1959 (torch.profiler; inflated vs. uninstrumented, compare arms only)
saved optimization_results/20261129-2055/pf_launch/launch_count.csv
```
