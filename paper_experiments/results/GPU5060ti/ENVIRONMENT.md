# GPU5060ti

本檔由 `tools/collect_results.py` 產生；「備註」一節為手寫，重新產生時保留。

| 項目 | 值 |
|---|---|
| 執行平台 | Local PC (Windows 11 + WSL2) |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| 記憶體 | 16310 MiB |
| Compute capability | 12.0 |
| Driver | 610.88 |
| 功耗上限 | 180.00 W |
| 作業系統 | Linux 6.6.87.2-microsoft-standard-WSL2 |
| Python | 3.10.12 |
| PyTorch／CUDA | 2.10.0+cu130／13.0 |
| cuDNN | 91501 |
| Triton | 3.6.0 |
| repo commit（收集時） | `2eb64787bde0af77eb0f24477d1a09e626a1ad2d` |

## 自動檢查

- 佇列步驟實際使用的 GPU index：0。
- 有步驟被中止重跑：`python tools/open_items.py whole --set main`：2 次。

## 備註

- 由於 Windows + WSL2 桌面環境常駐占用約 2.4 GB VRAM，原始 GPU idle checking 會誤判 GPU 為 busy。因此修改 tools/open_items.py，使 VRAM threshold 可透過環境變數設定，本次實驗設為 3500 MiB（原預設值為 1000 MiB）。GPU utilization threshold（10%）及其餘量測參數皆維持不變，未使用 --force。修改後的實驗腳本另存於 paper-experiments-GPU5060ti-idle branch。
