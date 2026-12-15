# 結果資料夾格式

本文件規定各環境上傳實驗結果的目錄結構、必填文件與上傳範圍。

**整理由佇列最後一步（P8，`tools/collect_results.py`）自動完成**：依本文件的格式建立 `results/<環境>/`，複製本次佇列產生的 group、log 與 tile 表，並產生 `ENVIRONMENT.md` 與 `STATUS.md`。執行者只需確認 `ENVIRONMENT.md` 的「負責人」「執行平台」「備註」三項，再 commit 與 push。以下說明供核對。格式統一的目的是讓三個環境的結果能以相同方式彙整成論文表格，且每個數字都能追溯到原始量測。

## 1. 環境資料夾

每個環境使用一個固定名稱的資料夾，只可修改自己的資料夾。P8 依 GPU 名稱自動選取下表的資料夾；新環境預設為 `GPU<型號>`，可於啟動佇列前以環境變數 `RESULTS_ENV` 指定：

| 環境 | 資料夾 |
|---|---|
| Tesla T4（Colab） | `GPUT4-Colab/` |
| RTX 5060 Ti | `GPU5060ti/` |
| RTX 4090 | `GPU4090/` |

## 2. 目錄結構

```
<環境>/
├── ENVIRONMENT.md                     必填：硬體與軟體環境（第 3 節）
├── STATUS.md                          必填：各步驟狀態與對應的 group（第 4 節）
├── P0_correctness/README.md           正確性測試的輸出
├── P1_tile_tables/
│   ├── README.md                      check 的輸出
│   ├── gdfn_rows_<gpu>.json           複製自 optimizations/gdfn_rows_configs/<gpu>.json
│   ├── mdta_dw_<gpu>.json             複製自 optimizations/mdta_dw_configs/<gpu>.json
│   └── <YYYYMMDD-HHMM>/               b3、mdta_dw_sweep 的 group（該 GPU 已有表時不會產生）
├── P2_main/ … P7_launch/
│   ├── README.md                      該階段的指令、group（正序／反序）與彙整表，點進資料夾即顯示
│   └── <YYYYMMDD-HHMM>/               從 optimization_results/ 原樣複製的 group，保留原名稱
└── logs/
    ├── NN.log                         optimization_results/queue_runs/experiment_commands.logs/ 的全部檔案
    └── experiment_commands.state.json optimization_results/queue_runs/ 中的佇列進度紀錄
```

各階段資料夾的 `README.md` 即該階段的結果：P2–P5 為 `summary` 的延遲倍數、Fidelity 與記憶體表，P6 為 kernel 時間分類，P7 為 kernel 數與 launch 開銷。group 內為原始資料。

`<gpu>` 為工具產生的 GPU 名稱：`tesla_t4`、`nvidia_geforce_rtx_5060_ti`、`nvidia_geforce_rtx_4090`。

### 2.1 各類 group 的內容

工具每次執行會在 `optimization_results/` 產生一個以時間命名的 group。複製時**保留原名稱與內部結構**，不可重新命名或合併。

**只複製本環境此次執行產生的 group。** `optimization_results/` 中可能已有 repo 內其他環境的歷史結果；P8 只複製佇列 log 中記錄為本次產生的 group。

| 產生自 | group 內的主要內容 | 用途 |
|---|---|---|
| `whole --set <組>`（P2–P5） | `<arm>/`（例如 `fn_eager/`）：`experiment_config.json`、`reproduce_commands.sh`、`gopro_<S>/{summary.json, per_image.csv, run_config.json}`、`gopro_<S>.log`、`reproducibility/` | 延遲、記憶體、首次執行時間的原始資料 |
| 〃 | `oi_audit/`：`arm_windows.json`（各 arm 的執行順序與時段）、`gpu_clock.csv`（每 100 ms 的時脈、功耗、溫度、降頻原因）、`git.txt`、各 arm 的執行 log | 判讀順序效應與時脈影響 |
| 〃 | `<前綴>_fidelity_audit/`：`summary.csv`、`summary.json`、`protocol.json`、`source_sha256.json`、逐張影像的 CSV | **論文表格的直接來源**（延遲倍數、Fidelity、GT 品質） |
| `profile`（P6） | `pf_audit/`；`pf_<arm>/profile_torch_<S>/ops_by_cuda_time.txt` | kernel 層級的原始資料 |
| `profile_breakdown.py`（P6） | `pf_breakdown/category_breakdown.csv`、`busy_summary.json` | 各類 kernel 時間表 |
| `launch_count.py`（P7） | `pf_launch/launch_count.csv` | 每次 forward 的 kernel 數與 launch 開銷 |
| `b3`、`mdta_dw_sweep.py`（P1） | `t4_gdfn_rows_sweep/`、`mdta_dw_sweep/`：各形狀、各 tile 設定的量測結果 | tile 查找表的依據 |

`<前綴>` 對應：`main` → `mn`、`qk` → `qk`、`full` → `fu`、`baseline` → `bl`。`b3` 的輸出資料夾固定命名為 `t4_gdfn_rows_sweep`，與實際 GPU 無關。

### 2.2 不上傳的檔案

| 檔案 | 原因 |
|---|---|
| `*_cache/` | 編譯快取，數 GB 且無分析價值 |
| `*.npy` | 預測輸出，數 GB；Fidelity 已計算並記錄於 `*_fidelity_audit/` |
| `trace.json` | profiler 原始 trace，單檔可達數百 MB；彙整結果已在 `ops_by_cuda_time.txt` 與 `category_breakdown.csv` |

## 3. ENVIRONMENT.md

所有欄位必填。各欄位的取得方式：

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv
python -c "import sys,torch,triton;print(sys.version.split()[0],torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),triton.__version__,torch.cuda.get_device_capability(0))"
git rev-parse HEAD
```

範例：

```markdown
# GPU4090

| 項目 | 值 |
|---|---|
| 負責人 | |
| 執行平台 | 共用工作站／個人電腦／Colab |
| GPU | NVIDIA GeForce RTX 4090 |
| 記憶體 | 24564 MiB |
| Compute capability | 8.9 |
| 使用的 GPU index | 0 |
| Driver | |
| 功耗上限 | W |
| 最高 SM 時脈 | MHz |
| 作業系統 | 例如 Ubuntu 22.04／WSL2／Colab |
| Python | 3.10.12 |
| PyTorch／CUDA | 2.10.0+cu130／13.0 |
| cuDNN | 91501 |
| Triton | 3.6.0 |
| 安裝方式 | environment_requirements.txt／其他（須說明差異） |
| repo commit | `git rev-parse HEAD` 的完整 hash |
| 備註 | 影響量測的情況，例如：與他人共用 GPU、Colab 中途更換 VM |
```

任一版本與 README「環境規定」不同時，須在備註說明原因；該環境的結果不可與其他環境直接比較。

## 4. STATUS.md

`experiment_commands.txt` 中的每個指令一列，依檔案順序填寫；計時步驟的正序與反序分列。

| 欄位 | 內容 |
|---|---|
| 步驟 | P0–P8 |
| 指令 | `experiment_commands.txt` 中的指令（可省略 `python` 與路徑） |
| 方向 | 正序／反序；不計時的步驟填 — |
| group | 對應的 group 名稱（位於該階段資料夾中）；不產生 group 的步驟填 — |
| 狀態 | ✅ 完成、⏳ 進行中、❌ 失敗、— 未執行 |
| 備註 | 失敗或未執行時必填原因與對應的 log 檔名；P1 註明 tile 表為「新產生」或「沿用 repo」 |

範例：

```markdown
| 步驟 | 指令 | 方向 | group | 狀態 | 備註 |
|---|---|---|---|---|---|
| P0 | initialize_reference.sh | — | — | ✅ | |
| P0 | verify_reference.py | — | — | ✅ | |
| P0 | b_steps.py b2 | — | — | ✅ | |
| P0 | test_mdta_dwnorm.py | — | — | ✅ | |
| P0 | test_full_system.py | — | — | ✅ | |
| P1 | b_steps.py b3 | — | 20261127-1410 | ✅ | 新產生 |
| P1 | mdta_dw_sweep.py | — | 20261127-1425 | ✅ | 新產生 |
| P1 | open_items.py check | — | — | ✅ | |
| P2 | whole --set main | 正序 | 20261127-1440 | ✅ | |
| P2 | whole --set main | 反序 | 20261127-1555 | ✅ | |
| P3 | whole --set qk | 正序 | | ⏳ | |
| … | | | | | |
| P6 | profile | — | | ❌ | 512² 記憶體不足，logs/27.log |
```

## 5. 判讀規則

- 只比較**同一個 group 內**相對 FP16 Eager 的倍數，不跨 group、跨 GPU 比較毫秒數。
- 正序與反序皆完成後才下結論。一項優化視為有效的條件：512² 與 1024² 在正序與反序皆較比較基準快至少 1%，且 Fidelity 不低於 FP16 Eager（HANDOFF-2 附錄）。
- 失敗與負結果一律上傳，不可刪除或只上傳有利的結果。
