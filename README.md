# RestormerPerf: Faster GPU Inference for Pretrained Restormer

Inference-only optimization of the **pretrained Restormer Motion Deblurring model** (Zamir et al., CVPR 2022) on
NVIDIA GPUs. We rewrite the whole `model(x)` forward pass into custom Triton kernels and layout-aware GEMMs. The
weights are not retrained or finetuned, and every output is checked against the FP32 Eager model and the GoPro ground truth.

The **final system** ("Exp E" in the paper) is `optimizations/full_system.py:build_best_qkfold`:

1. **Hybrid NCHW/NHWC layout + M1 channel padding**: the backbone stays channels-last, and the GDFN hidden channels are zero-padded to a multiple of 8.
2. **Register-pipelined GDFN (B-loop)**: the depthwise 3x3 convolution, GELU and gate are fused into one row-sliding Triton kernel, with tile sizes tuned per GPU.
3. **Block-diagonal MDTA**: the multi-head q·kᵀ and attn·v products each run as one GEMM.
4. **qkfold**: the Q/K L2 normalisation is applied after the Gram GEMM.

Everything is compiled with TorchInductor (`default` mode, `dynamic=False`), FP16, batch 1.

## Hardware and software used for the reported results

| | RTX 4090 | RTX 5060 Ti | Tesla T4 |
|---|---|---|---|
| Architecture (compute capability) | Ada (8.9) | Blackwell (12.0) | Turing (7.5) |
| Memory | 24 GB | 16 GB | 16 GB |
| Power limit | 450 W | 180 W | 70 W |
| NVIDIA driver | 620.73.04 | 610.88 | 580.82.07 |
| Platform | Native Linux, shared workstation (dedicated GPU) | Windows 11 + WSL2 (Linux 6.6.87.2), desktop PC | Google Colab VM (Ubuntu 24.04) |
| Python | 3.10.12 | 3.10.12 | 3.13.16 (Colab built-in) |
| PyTorch / CUDA | 2.10.0+cu130 / 13.0 | 2.10.0+cu130 / 13.0 | 2.10.0+cu130 / 13.0 |
| cuDNN / Triton | 9.15.1 / 3.6.0 | 9.15.1 / 3.6.0 | 9.15.1 / 3.6.0 |

All three GPUs used identical package versions (`requirements.txt`). Full per-machine records, including GPU clock and
power during the timed runs, are in `paper_experiments/results/<GPU>/ENVIRONMENT.md`.

**Requirements to run:** an NVIDIA GPU with ≥ 16 GB of memory (tested on sm_75, sm_89 and sm_120), a driver that supports CUDA 13.0,
Linux or WSL2, Python 3.10 and internet access for the one-time data download.

## Quick start

```bash
git clone <this repository> RestormerPerf && cd RestormerPerf

# 1. Build: create .venv with the pinned packages (PyTorch 2.10.0+cu130, Triton 3.6.0, ...)
bash setup_env.sh                      # PYTHON_BIN=/path/to/python3.10 bash setup_env.sh
source ./activate_env.sh               # in every new shell

# 2. Run: data download, correctness tests, then timing of FP16 Eager vs. the final system
bash scripts/run_quick.sh              # CUDA_VISIBLE_DEVICES=<id> to choose the GPU
```

`scripts/run_quick.sh` runs these steps:

1. **Reference data** (`scripts/initialize_reference.sh`, run once). It downloads 24 GoPro test blurred/sharp pairs (a range read of the
   public archive, not the full dataset) and the official `motion_deblurring.pth` checkpoint. It builds fixed 256²/512²/1024² crops
   and saves the FP32 and FP16 Eager outputs as `.npy` files. Everything goes into `optimization_reference/`, which is not tracked by git.
   `scripts/verify_reference.py` checks the hashes.
2. **Correctness**: `tests/test_full_system.py` compares the uncompiled final system against the official model in FP32, using random
   weights and with TF32 off.
3. **Tile tables**: these are shipped for the RTX 4090, RTX 5060 Ti and Tesla T4. On any other GPU, the script first runs the tile sweep
   (`colab/b_steps.py b3`, about 10 min, plus `tools/mdta_dw_sweep.py`).
4. **Kernel checks** on this GPU (`tools/open_items.py check`).
5. **Timing** (`tools/open_items.py whole --set quick`, run in forward and then reverse arm order). Each arm runs in its own subprocess with
   its own compile cache. The timed IDs are 2 images per size, with 5 warm-up and 20 timed iterations, repeated twice, and the median of
   CUDA events is reported. Fidelity and quality are computed on all 24 images. In the shipped runs, the two arms took about 6 min per
   order on the RTX 4090 and RTX 5060 Ti and about 15 min on the T4, plus the fidelity computation.

The script prints one table per order: GPU median and p95 ms, speedup against the FP16 Eager of the same batch, PSNR vs. FP32 Eager,
the GT-PSNR change vs. FP32 Eager, and peak allocated memory. Each run writes a new `optimization_results/YYYYMMDD-HHMM/` folder that
contains raw timings, predictions, environment and git state. Existing results are never overwritten.

> The timing step refuses to start if the GPU is busy (more than 1000 MiB used or more than 10% utilization). On a desktop or WSL2 machine
> with a display attached, set `RESTORMER_IDLE_MAX_MEM_MIB=3500`. The RTX 5060 Ti results used this setting.

### Run a single variant: baseline vs. optimized

After `run_quick.sh` has prepared `optimization_reference/` (or after `bash scripts/initialize_reference.sh --n 24`), use
`scripts/run_experiment.py` to run any one variant by itself:

```bash
# Baseline: unmodified official model, FP16 Eager
python scripts/run_experiment.py --name eager_fp16 --backend eager --precision fp16 --sizes 512

# Baseline: plain torch.compile (TorchInductor default mode)
python scripts/run_experiment.py --name inductor_fp16 --backend inductor --precision fp16 --sizes 512

# Optimized: the final system
python scripts/run_experiment.py --name final_fp16 --backend custom \
    --adapter optimizations/full_system.py:build_best_qkfold --precision fp16 --sizes 512
```

Each run writes `optimization_results/YYYYMMDD-HHMM/<name>/gopro_<size>/`, which holds `summary.json` (latency, memory,
first-forward/compile time, PSNR/SSIM against the sharp GT) and `per_image.csv`. Use `--sizes 256 512 1024` for all three sizes. Any other
adapter in `optimizations/` (see `optimizations/README.md`) runs the same way, for example the intermediate versions
`optimizations/gdfn_dwgate_rows.py:build_rows` and `optimizations/mdta_blockdiag.py:build_rows_loop_mdta`.

Separate runs are timed at different moments. For a fair speedup, use `tools/open_items.py whole` (what `run_quick.sh` does). It runs
the baseline and the optimized arms in one batch, in both orders, and adds fidelity against FP32 Eager.

### Using the final system in your own code

```python
import sys, torch
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
sys.path.insert(0, "tools/baseline")
from common import build_official_model

model = build_official_model(Path("basicsr/models/archs/restormer_arch.py"),
                             Path("optimization_reference/checkpoints/motion_deblurring.pth"), "motion_deblur")
model = model.to("cuda", torch.float16).eval()

spec = spec_from_file_location("full_system", "optimizations/full_system.py")
full_system = module_from_spec(spec); spec.loader.exec_module(full_system)
fast = full_system.build_best_qkfold(model)          # compiles on the first call for each input shape

x = torch.rand(1, 3, 512, 512, device="cuda", dtype=torch.float16)   # H and W must be multiples of 8
with torch.inference_mode():
    y = fast(x)
```

## Full paper reproduction

```bash
bash scripts/run_paper.sh              # GPU=<id>; DEDICATED=1 on GPUs with <= 16 GB (T4, 5060 Ti)
```

This script runs `paper_experiments/experiment_commands.txt` (steps P0–P8) through `tools/run_when_idle.py`. If interrupted, it resumes from the first
unfinished step. The timing steps alone take roughly 3.5–4 h on an RTX 4090 or RTX 5060 Ti and 8–10 h on a T4 (estimated from the
per-arm durations of the shipped runs).

| Step | Command | Content |
|---|---|---|
| P0 | `initialize_reference.sh`, `verify_reference.py`, tests | Reference data and correctness, no timing |
| P1 | `colab/b_steps.py b3`, `tools/mdta_dw_sweep.py`, `open_items.py check` | Per-GPU tile tables and kernel checks |
| P2 | `open_items.py whole --set main [--reverse]` | Main table: earlier optimizations and the final system, one paired batch |
| P3 | `--set qk` | 2×2 study: qkfold × Residual Projection Fusion |
| P4 | `--set full` | Depthwise-Norm MDTA and the all-modules variant |
| P5 | `--set baseline` | Plain TorchInductor, Hybrid layout, M1 padding, earlier hand-written version |
| P6 | `open_items.py profile`, `tools/profile_breakdown.py` | torch.profiler kernel-time breakdown at 256²/512² (kept separate from timing) |
| P7 | `tools/launch_count.py` | Kernel launches per forward pass (256² analysis) |
| P8 | `tools/collect_results.py` | Collects the results into `paper_experiments/results/$RESULTS_ENV/` |

The rebuttal experiments (multi-session runs with and without CUDA Graphs, per-GPU module selection on unseen and non-square shapes,
and an MDTA GEMM microbenchmark) are in `rebuttal/RCTM/`. Their RTX 4090 summaries are in `rebuttal/RCTM/results_4090/`.

## Results (P2, from `paper_experiments/results/<GPU>/P2_main/README.md`)

Final-system speedup over FP16 Eager in the same batch, shown as **forward / reverse** arm order (latency is the median GPU time):

| Input | RTX 4090 | RTX 5060 Ti | Tesla T4 |
|---|---|---|---|
| 512² | 1.55× / 1.55× (62.0 → 40.1 ms) | 1.70× / 1.73× (168 → 98.6 ms) | 1.50× / 1.88× (393 → 262 ms) |
| 1024² | 1.69× / 1.69× (289 → 171 ms) | 1.76× / 1.75× (713 → 406 ms) | 1.64× / 1.71× (1644 → 1001 ms) |
| 256² | 2.63× / 2.25× | 1.68× / 1.70× | 1.59× / 1.87× |

- **256² is launch-bound and not stable across runs.** On the RTX 4090, the same FP16 Eager took 50.0 ms in one batch and 38.8 ms in the
  next. Over 3 independent randomized sessions, the median speedup is 2.18× (IQR 2.15–2.20; `rebuttal/RCTM/results_4090/r1_summary.csv`).
  Please use 512² and 1024² for comparisons.
- **The T4 throttles hard at its 70 W limit.** The SM clock median is about 585 MHz during optimized arms, so forward and reverse order differ.
- **Peak allocated memory** drops from 1196 to 592 MiB at 512² and from 4600 to 2189 MiB at 1024².
- **Fidelity:** PSNR against FP32 Eager is about 72 dB at all sizes, comparable to FP16 Eager (about 72 dB). The GT-PSNR change against
  FP32 Eager is below 0.001 dB.
- **Data:** 1024² inputs are enlarged and then cropped (a stress test), so they are not a native-resolution GoPro benchmark. All sizes use a
  fixed 24-pair subset, not the official full test set.

`paper_experiments/results/` contains summaries only (`ENVIRONMENT.md`, `STATUS.md`, one `README.md` per step, and tile tables). The raw
per-run folders and logs (more than 11,000 files) are not included, so links inside those READMEs to `YYYYMMDD-HHMM/` folders do not
resolve. Absolute paths in quoted logs were replaced with `<repo>/`. Code comments mentioning `HANDOFF-*` refer to internal development
notes that are not part of this release.

## Repository layout

```text
basicsr/models/archs/restormer_arch.py   official Restormer architecture (unmodified)
optimizations/                           model rewrites, Triton kernels, per-GPU tile tables (see optimizations/README.md)
references/teammate/                     Hybrid-layout / M1-M7 transforms used by optimizations/teammate_reproduction.py
scripts/                                 run_quick.sh, run_paper.sh, initialize/verify reference, run_experiment.py
tools/                                   open_items.py (timing harness), baseline/ (evaluator, FP32 fidelity backfill),
                                         reference/ (data download), sweeps, profiling, run_when_idle.py, collect_results.py
colab/b_steps.py                         GDFN kernel correctness (b2) and tile sweep (b3)
tests/                                   CPU and GPU correctness tests
paper_experiments/                       experiment list (P0-P8) and per-GPU result summaries
rebuttal/RCTM/                           rebuttal experiments r1-r3 and RTX 4090 summaries
```

## License and credits

This repository is released under the MIT License (`LICENSE.md`). The Restormer architecture and the pretrained checkpoint come from
[swz30/Restormer](https://github.com/swz30/Restormer), which is also MIT-licensed; its copyright notice is kept in `LICENSE.md`. The GoPro
dataset (Nah et al., CVPR 2017) is downloaded from its public sources and is not redistributed here.
