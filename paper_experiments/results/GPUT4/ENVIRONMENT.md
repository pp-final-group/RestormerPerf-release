# GPUT4

本檔由 `tools/collect_results.py` 產生；「備註」一節為手寫，重新產生時保留。

| 項目 | 值 |
|---|---|
| 執行平台 | Colab |
| GPU | Tesla T4 |
| 記憶體 | 15360 MiB |
| Compute capability | 7.5 |
| Driver | 580.82.07 |
| 功耗上限 | 70.00 W |
| 作業系統 | Linux 6.6.159+ (Colab, Ubuntu 24.04.4 LTS) |
| Python | 3.13.16 |
| PyTorch／CUDA | 2.10.0+cu130／13.0 |
| cuDNN | 91501 |
| Triton | 3.6.0 |
| repo commit（收集時） | `493918684cb5a03dbaa99021b6a8cabcbc370af8` |

## 自動檢查

- 佇列步驟實際使用的 GPU index：0。
- 所有步驟皆一次完成，沒有中止重跑。

## 備註

- **資料夾名稱：** `GPUT4-Colab/` 內是組員先前上傳、依舊版實驗清單（`whole --set final`／`full`，`baseline` 未完成）的 T4 結果。為不修改他人的資料夾，本環境依目前的 `experiment_commands.txt`（P0–P8，24 步）所得的結果另存於本資料夾，兩者如何合併由組內決定。
- **平台：** Google Colab（網頁介面），Tesla T4 為 Colab 指派的 VM 專用 GPU，未與他人共用。Python 為 Colab 內建的 3.13.16（README 規定 3.10.12）；其餘套件依 `environment_requirements.txt` 安裝，PyTorch／Triton／cuDNN 版本與規定一致。
- **VM 中途被回收、以 Google Drive 接續：** 因 Colab 的用量與閒置限制，執行期間 VM 被回收 3 次（2026-11-27 ~ 11-29，共 4 段 VM 工作階段）。每完成一步即以 `tools/colab_sync.py` 將 `optimization_results/`（含佇列狀態與 log）存到 Google Drive，新 VM 還原後由 `run_when_idle.py` 從第一個未完成的步驟接續，已完成的步驟不重跑。最後一段改用另一個 Google 帳號的 Colab 執行階段，經共用的同一個 Drive 資料夾接續同一份進度與 reference。
- **被中斷而整步重跑的步驟：** `whole --set full --reverse`、`whole --set baseline`、`whole --set baseline --reverse` 各在 VM 被回收時中斷一次，於新 VM 上整步重跑；中斷的那次未產生完成的 group，結果只來自完整完成的那次。因每台新 VM 的佇列計數重新開始，上方「自動檢查」與 STATUS.md 的執行次數皆顯示 1。
- **Reference：** 於 2026-11-27 在本環境的 T4 上以 commit `cfe298a7` 建立（`verify_reference.py` 通過），之後各 VM 由 Drive 還原同一份，未從其他 GPU 複製。
- **程式版本：** P0–P4 正序於 `cfe298a7`、P4 反序於 `2eb64787`、P5–P8 於 `49391868` 執行。三個 commit 之間只有結果檔案與文件不同（`162ecbd3` 的 `open_items.py` 改動已由 `8ddda335` 還原），實驗程式相同；各 run 的 `reproducibility/git_diff.json` 皆為空。
- **時脈：** T4 在 70 W 功耗上限下明顯降頻（編譯版本執行期間 SM 時脈中位數約 585 MHz，見各 group 的 `oi_audit/gpu_clock.csv`），同一 group 內正序與反序的倍數差異主要來自此順序效應。
- **P8 收集方式：** P8（`collect_results.py`）在 Colab 上已完成，但 VM 於下載前被回收。本資料夾為在本機以同一版 `tools/collect_results.py`（commit `49391868`）從 Drive 上的同一份 `optimization_results/` 重新產生；因本機沒有 GPU，GPU、driver 與 Python 欄位改填 runs 自己記錄的值（`reproducibility/nvidia_smi.json`、`environment.json`），其餘內容由程式自動產生。
