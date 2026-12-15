# RCTM 實驗結果（RTX 4090 工作站，2026-12-09）

完整 run 資料夾（log、git 狀態、GPU 時脈）留在 RTX 4090 工作站的 `optimization_results/`，此處只收 rebuttal 引用的 summary。

| 檔案 | 來源 | 說明 |
|---|---|---|
| `r1_summary.csv` | `rctm_r1/summary.csv` | 3 個 session、隨機順序；speedup 為同 session 比值的 median 與 IQR |
| `r2_summary.csv` | `rctm_r2_selection/summary.csv` | 使用 P1 4090 tile 表；`tuned=False` 表示該形狀不在 tile 表 |
| `r3_timing.csv`、`r3_kernels.csv` | `rctm_r3_mdta/` | 各 MDTA 層 Gram／output GEMM 時間、kernel 名稱與 grid |
