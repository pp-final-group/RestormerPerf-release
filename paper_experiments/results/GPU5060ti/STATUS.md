# GPU5060ti：實驗狀態

本檔由 `tools/collect_results.py` 依佇列狀態（`logs/experiment_commands.state.json`）產生，重新執行會覆寫。
完成 24／24 個步驟。結果組別依階段複製到 `P<n>_<名稱>/`（不含 `*_cache`、`*.npy`、`trace.json`），各階段資料夾的 README.md 列出該階段的結果表。

| 階段 | 指令 | 結果組別 | 狀態 | 執行次數 | log |
|---|---|---|---|---|---|
| P0 | `[ -f optimization_reference/reference_index.json ] \|\| (PYTORCH_ALLOC_CONF=expandable_se…` | — | ✅ | 1 | logs/00.log |
| P0 | `python scripts/verify_reference.py` | — | ✅ | 1 | logs/01.log |
| P0 | `NVIDIA_TF32_OVERRIDE=0 python colab/b_steps.py b2` | — | ✅ | 1 | logs/02.log |
| P0 | `NVIDIA_TF32_OVERRIDE=0 python tests/test_mdta_dwnorm.py` | — | ✅ | 1 | logs/03.log |
| P0 | `NVIDIA_TF32_OVERRIDE=0 python tests/test_full_system.py` | — | ✅ | 1 | logs/04.log |
| P1 | `[ -f "optimizations/gdfn_rows_configs/$(python -c "import re,torch;print(re.sub('[^a-z0…` | — | ✅ | 1 | logs/05.log |
| P1 | `[ -f "optimizations/mdta_dw_configs/$(python -c "import re,torch;print(re.sub('[^a-z0-9…` | — | ✅ | 1 | logs/06.log |
| P1 | `NVIDIA_TF32_OVERRIDE=0 python tools/open_items.py check` | — | ✅ | 1 | logs/07.log |
| P2 | `python tools/open_items.py whole --set main` | 20261128-1850 | ✅ | 2 | logs/08.log |
| P2 | `python tools/open_items.py whole --set main --reverse` | 20261128-1915 | ✅ | 1 | logs/09.log |
| P2 | `python tools/open_items.py summary --set main` | — | ✅ | 1 | logs/10.log |
| P3 | `python tools/open_items.py whole --set qk` | 20261128-1939 | ✅ | 1 | logs/11.log |
| P3 | `python tools/open_items.py whole --set qk --reverse` | 20261128-1958 | ✅ | 1 | logs/12.log |
| P3 | `python tools/open_items.py summary --set qk` | — | ✅ | 1 | logs/13.log |
| P4 | `python tools/open_items.py whole --set full` | 20261128-2017 | ✅ | 1 | logs/14.log |
| P4 | `python tools/open_items.py whole --set full --reverse` | 20261128-2041 | ✅ | 1 | logs/15.log |
| P4 | `python tools/open_items.py summary --set full` | — | ✅ | 1 | logs/16.log |
| P5 | `python tools/open_items.py whole --set baseline` | 20261128-2106 | ✅ | 1 | logs/17.log |
| P5 | `python tools/open_items.py whole --set baseline --reverse` | 20261128-2132 | ✅ | 1 | logs/18.log |
| P5 | `python tools/open_items.py summary --set baseline` | — | ✅ | 1 | logs/19.log |
| P6 | `python tools/open_items.py profile --only pf_eager pf_inductor pf_hybrid pf_hybrid_m1 p…` | 20261128-2157 | ✅ | 1 | logs/20.log |
| P6 | `python tools/profile_breakdown.py "$(dirname "$(ls -d optimization_results/*/pf_audit \|…` | 20261128-2216 | ✅ | 1 | logs/21.log |
| P7 | `python tools/launch_count.py "$(dirname "$(ls -d optimization_results/*/pf_audit \| tail…` | 20261128-2217 | ✅ | 1 | logs/22.log |
| P8 | `python tools/collect_results.py` | — | ✅（本步驟） | 1 | logs/23.log |

Tile 表：gdfn_rows_nvidia_geforce_rtx_5060_ti.json, mdta_dw_nvidia_geforce_rtx_5060_ti.json（`P1_tile_tables/`）。
