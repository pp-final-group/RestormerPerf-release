# GPU4090 執行狀態

依目前的 `experiment_commands.txt`（P0–P7）整理。清單調整前的 log 在 `logs/before_reorg/`（步驟編號為舊清單）；調整後的 log 在 `logs/`。實驗清單調整前已完成的步驟，其指令文字未變者沿用；調整前另有的組別列於第 2 節，仍為有效數據。

## 1. 目前清單

| 步驟 | 指令 | 方向 | group | 狀態 | 備註 |
|---|---|---|---|---|---|
| P0 | initialize_reference.sh | — | — | ✅ | `logs/before_reorg/00.log` |
| P0 | verify_reference.py | — | — | ✅ | |
| P0 | b_steps.py b2 | — | — | ✅ | |
| P0 | test_mdta_dwnorm.py | — | — | ✅ | |
| P0 | test_full_system.py | — | — | ✅ | FP32 與官方差 2.7–3.0e-7 |
| P1 | b_steps.py b3 | — | 20261127-1548 | ✅ | 新產生 |
| P1 | mdta_dw_sweep.py | — | 20261127-1600 | ✅ | 新產生 |
| P1 | open_items.py check | — | — | ✅ | |
| P2 | whole --set main | 正序 | 20261127-2220 | ✅ | |
| P2 | whole --set main | 反序 | 20261127-2249 | ✅ | |
| P2 | summary --set main | — | — | ✅ | `logs/10.log` |
| P3 | whole --set qk | 正序 | 20261127-2100 | ✅ | |
| P3 | whole --set qk | 反序 | 20261127-2123 | ✅ | |
| P3 | summary --set qk | — | — | ✅ | `logs/before_reorg/23.log` |
| P4 | whole --set full | 正序 | 20261127-1709 | ✅ | |
| P4 | whole --set full | 反序 | 20261127-1746 | ✅ | |
| P4 | summary --set full | — | — | ✅ | `logs/before_reorg/13.log` |
| P5 | whole --set baseline | 正序 | 20261127-1821 | ✅ | |
| P5 | whole --set baseline | 反序 | 20261127-1851 | ✅ | |
| P5 | summary --set baseline | — | — | ✅ | `logs/before_reorg/16.log` |
| P6 | profile（9 組，含 `pf_final`） | — | 20261127-2318 | ✅ | |
| P6 | profile_breakdown.py | — | — | ✅ | `logs/21.log` |
| P7 | launch_count.py | — | 20261128-0008 | ✅ | 256² 分析 |

## 2. 清單調整前的其他結果（仍為有效數據）

| 指令 | 方向 | group | 狀態 | 備註 |
|---|---|---|---|---|
| whole --set final | 正序 | 20261127-1607 | ✅ | 各棒最終版（不含最終系統），HANDOFF-2 §4B.2 |
| whole --set final | 反序 | 20261127-1638 | ✅ | |
| summary --set final | — | — | ✅ | `logs/before_reorg/10.log` |
| profile（7 組） | — | 20261127-1922 | ✅ | |
| profile_breakdown.py（7 組） | — | 20261127-1945 | ✅ | `logs/before_reorg/18.log`，HANDOFF-2「三」3.3 |
| profile（4 組：MDTA 變體） | — | 20261127-2039 | ✅ | |
| profile_breakdown.py（4 組） | — | 20261127-2055 | ✅ | `logs/before_reorg/20.log`，HANDOFF-2 §4B.5 |

## 3. 各模組判定（README 第 5 節；增益 = 基準時間 ÷ 候選時間 − 1，正序／反序；256² 僅記錄）

| 模組 | 候選組 vs 比較基準 | 512² | 1024² | Fidelity（PSNR vs FP32，512²） | 判定 | 256²（記錄） |
|---|---|---|---|---|---|---|
| Hybrid Layout | `bl_hybrid` vs `bl_inductor` | +53.8%／+53.9% | +93.7%／+93.7% | 72.23 ≥ 71.97 | ✅ | +22%／+26% |
| M1 Channel Padding | `bl_hybrid_m1` vs `bl_hybrid` | +2.2%／+2.2% | +0.9%／+0.9% | 72.24–72.25 ≥ 71.97 | 不退步（顯著增益見 3090） | +3.2%／+17.3% |
| Pipelined GDFN（B） | `fn_b_rows` vs `fn_h0_final` | +1.8%／+1.9% | +1.2%／+1.3% | 72.23–72.24 ≥ 71.97 | ✅ | +12.5%／+1.8% |
| Block-Diagonal MDTA | `fn_bloop_mdta` vs `fn_b_rows` | +6.5%／+6.6% | +12.4%／+12.4% | 72.24 ≥ 71.97 | ✅ | −6.7%／−3.2% |
| qkfold | `qk_best_qkfold` vs `qk_best` | +7.2%／+7.3% | +7.4%／+7.4% | 72.24 ≥ 71.97 | ✅ | +5.9%／+6.3% |
| Residual Fusion | `qk_best_qkfold_resfuse` vs `qk_best_qkfold` | +3.7%／+3.7% | +0.3%／+0.4% | 72.11 ≥ 71.97 | 1024² < 1% | −1.4%／−17.0% |
| Depthwise-Norm MDTA | `fu_best_dwnorm` vs `fu_best` | +0.0%／−0.0% | +1.7%／+1.7% | 72.24 ≥ 71.97 | 512² 反序退步 | +24%／+11% |
| 四項模組同時啟用 | `fu_all` vs `fu_best_qkfold_resfuse` | −7.1%／−7.1% | −5.3%／−5.3% | 72.11 ≥ 71.97 | 退步 | −4.7%／+6.3% |

本表為本環境的結果；是否採用由所有環境共同決定（README 5.1）。Pipelined GDFN 與 Block-Diagonal MDTA 使用清單調整前的 `--set final`（已由 P2 `--set main` 同批結果 `mn_*` 確認，見 `logs/10.log`）。

## 4. P2 `--set main` 同批結果（GPU 中位時間 ms，正序 2220 / 反序 2249）

| 組別 | 256² | 512² | 1024² | 512² vs Eager | 1024² vs Eager |
|---|---|---|---|---|---|
| mn_eager | 50.04 / 38.81 | 62.04 / 62.11 | 289.06 / 289.21 | 1.000× | 1.000× |
| mn_hybrid_m1 | 17.76 / 17.99 | 51.76 / 51.75 | 233.27 / 233.27 | 1.199 / 1.200× | 1.239 / 1.240× |
| mn_h0_final | 20.38 / 18.52 | 46.63 / 46.63 | 208.76 / 208.80 | 1.330 / 1.332× | 1.385× |
| mn_b_rows | 17.78 / 17.78 | 45.80 / 45.82 | 206.25 / 206.23 | 1.354 / 1.356× | 1.402× |
| mn_bloop_mdta | 19.10 / 18.19 | 43.02 / 42.99 | 183.46 / 183.46 | 1.442 / 1.445× | 1.576× |
| **mn_final** | 19.03 / 17.25 | 40.09 / 40.07 | 170.85 / 170.81 | **1.547 / 1.550×** | **1.692 / 1.693×** |

256² 的 Eager 在兩批間相差 29%（50.0 / 38.8 ms），mn_final 相對 mn_hybrid_m1 正序 −6.7%、反序 +4.3%，方向不一致，屬量測雜訊範圍。
