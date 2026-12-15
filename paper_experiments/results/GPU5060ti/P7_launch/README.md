# P7. 256² 的分析（不計時、不使用 GPU；解釋小尺寸結果，不作優化，列為未來工作）

本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。

| 指令 | 結果組別 | 狀態 |
|---|---|---|
| `python tools/launch_count.py "$(dirname "$(ls -d optimization_results/*/pf_audit \| tail…` | [`20261128-2217`](20261128-2217/) | ✅ |

## `python tools/launch_count.py "$(dirname "$(ls -d optimization_results/*/pf_audit | tail -1)")" --…`

```text
--- 256²: per forward ---
arm                          kernels  launches    gpu ms  host launch ms
pf_b_rows                        876       876     24.76           10.15
pf_bloop_mdta                    888       888     32.26           10.01
pf_final                         800       800     27.69            6.40
pf_best_qkfold_resfuse           881       794     24.97            6.20

--- 512²: per forward ---
arm                          kernels  launches    gpu ms  host launch ms
pf_b_rows                        870       870    112.25           44.60
pf_bloop_mdta                    890       882    107.40           46.27
pf_final                         802       794    100.60           44.54
pf_best_qkfold_resfuse           886       791    100.65           32.08

source: <repo>/optimization_results/20261128-2157 (torch.profiler; inflated vs. uninstrumented, compare arms only)
saved optimization_results/20261128-2217/pf_launch/launch_count.csv
```
