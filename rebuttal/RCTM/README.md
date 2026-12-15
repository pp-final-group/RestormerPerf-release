# Reviewer RCTM（Rating 7, Confidence 4）

RCTM 的三點意見對應三組實驗。所有程式只新增在本資料夾，不修改 `optimizations/`、`tools/` 或既有結果；輸出一律寫入新的 `optimization_results/YYYYMMDD-HHMM/`。

| 實驗 | 回應 | 內容 | 建議 GPU |
|---|---|---|---|
| R1 `r1_sessions.py` | W3 / Q3 | Eager、Exp E、早期手寫版本，各自有無 CUDA Graph；5 個獨立 session、每 session 隨機順序；報告同 session 加速比的 median 與 IQR | RTX 4090（2.44x 來源） |
| R2 `r2_selection.py` | W1 / Q2 | 固定 Exp E vs 依 GPU 啟用模組（`module_policy.json`）；tile 表 vs 預設 tile；per-head vs block-diagonal；含 720×1280 等未調參尺寸 | T4 必跑，其餘 GPU 各一次 |
| R3 `r3_mdta_microbench.py` | W2 / Q1 | 各 MDTA 層形狀上 Gram 與 output GEMM 分開計時、實際 kernel 與 grid、layout-matched split-K 對照；可配合 Nsight Compute 取 SM 活躍度與 DRAM 流量 | RTX 4090 |

## 執行

在 repo 根目錄、專案環境內執行（GPU 須閒置）。可直接交給佇列：

```bash
python tools/run_when_idle.py rebuttal/RCTM/queue_rctm.txt --gpus 0 --dedicated
```

或單獨執行：

```bash
python rebuttal/RCTM/r1_sessions.py --sessions 5 --sizes 256 512
python rebuttal/RCTM/r2_selection.py
python rebuttal/RCTM/r3_mdta_microbench.py
# SM 活躍度與 DRAM 流量（需 GPU performance counter 權限）
ncu --nvtx --nvtx-include "regex:rctm.*/" \
    --metrics gpu__time_duration.sum,launch__grid_size,launch__block_size,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum \
    --csv --log-file rctm_r3_ncu.csv python rebuttal/RCTM/r3_mdta_microbench.py --ncu-pass
```

R1 每個 arm 仍會對 24 張影像計算品質，總時間約為 `whole` 的 sessions 倍，建議排在夜間。

## 輸出與 rebuttal 對應

| 輸出 | 填入 rebuttal 的位置 |
|---|---|
| R1 `rctm_r1/summary.csv`：`final` 的 `vs_eager`、`final_cg` 的 `vs_paired`（相對 Eager+CUDA Graph）、`manual_cg` | W3/Q3 的 median speedup 與 IQR；Eager 256² 的 median 延遲（回答 50.0 vs 38.8 ms） |
| R2 `rctm_r2_selection/summary.csv`：`final_auto`、`final_resfuse`、`final_fallback_tiles` 的 `vs_paired`；`blockdiag_bloop` 對 `perhead_bloop` | W1/Q2：T4 啟用 Exp F 的增益、tile 表相對預設 tile 的增益、per-head 何時較快 |
| R3 `rctm_r3_mdta/timing.csv`、`kernels.csv`、`rctm_r3_ncu.csv` | W2/Q1：各變體 kernel 名稱與 grid、Gram/output GEMM 時間、split-K 對照、SM 活躍度與 DRAM 流量 |

## 說明

- `manual` / `manual_cg` 為 `teammate_reproduction.build_full` / `build_full_reduce_overhead`（P5 的 `bl_full_default` / `bl_full_reduce_overhead`），對應論文 Table 6 的早期手寫版本；送出前請對照論文確認。
- `eager_cg` 對每個輸入形狀捕捉一次 CUDA Graph，計時包含輸入拷貝與輸出 clone。
- R2 的非正方形與 768² 輸入沒有 tile 表項目，`final` 與 `final_fallback_tiles` 在這些尺寸上本應相同；這正是 inzq 所問的 fallback 行為，結果可同時用於 inzq W2 與 ASXq Q3。
- R2 輸入為一張 GoPro 參考影像以 bicubic 縮放至各尺寸，用於延遲與相對 FP32 Eager 的數值保真度，不代表 GoPro 原生 PSNR。
