# GPU4090

| 項目 | 值 |
|---|---|
| 執行平台 | 共用工作站 |
| GPU | NVIDIA GeForce RTX 4090 |
| 記憶體 | 24564 MiB |
| Compute capability | 8.9 |
| 使用的 GPU index | 1（`run_when_idle.py --gpus 1 2 3 --no-stick`，全部步驟實際皆在 GPU 1） |
| Driver | 620.73.04 |
| 功耗上限 | 450 W |
| 最高 SM 時脈 | 計時期間 SM 時脈中位數：優化組 2520 MHz、FP16 Eager 組 2685 MHz（`oi_audit/gpu_clock.csv`） |
| 作業系統 | Linux（CSIE 工作站） |
| Python | 3.10.12（uv 安裝） |
| PyTorch／CUDA | 2.10.0+cu130／13.0 |
| cuDNN | 91501 |
| Triton | 3.6.0 |
| 安裝方式 | `environment_requirements.txt`，venv 位於 `/var/tmp`（本機磁碟） |
| repo commit | 多數步驟：`c11b48ca1b19f47109d1001cf294a4017832aaa3`；qkfold／resfuse 2×2（`--set qk`）：`753f0994`；MDTA 變體 profile：`d5be3274`。後兩者只新增實驗組與 `build_best_qkfold`，既有程式未變。各步驟對應見 `STATUS.md` |
| 備註 | 見下 |

## 備註

- 共用工作站。實驗全程使用 GPU 1；GPU 0 在執行期間有其他使用者，GPU 1 未被他人使用：每一步皆一次完成（`attempt 1`），沒有因 GPU 被占用而中止重跑。
- 512² 與 1024² 的 FP16 Eager 在 5 批計時實驗中分別為 62.02–62.13 ms 與 289.10–289.41 ms（跨批差異 ≤ 0.2%），各優化組正反序相差 ≤ 0.1%。
- 256² 的 FP16 Eager 跨批為 36.6–44.5 ms（約 20%），正序批次固定較慢。256² 受 kernel launch 主導，可能受主機 CPU 負載或執行順序影響，無法區分；判定準則只使用 512²／1024²。
- FP16 Eager 組的 SM 時脈中位數高於優化組，加速倍數偏保守。
