#!/usr/bin/env bash
# Quick end-to-end check of the final system on one GPU:
#   data + checkpoint -> reference check -> correctness tests -> per-GPU tile tables -> timing (FP16 Eager vs final)
#
#   source ./activate_env.sh
#   bash scripts/run_quick.sh                 # uses GPU 0
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_quick.sh
#
# Desktop / WSL2 machines keep some VRAM resident; if the idle check refuses to start, raise it:
#   RESTORMER_IDLE_MAX_MEM_MIB=3500 bash scripts/run_quick.sh
#
# Output: a new optimization_results/YYYYMMDD-HHMM/ folder and a table printed at the end
# (GPU median ms, p95, speedup vs. same-batch FP16 Eager, PSNR vs. FP32 Eager, GT-quality delta, peak memory).
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

step() { echo; echo "==== $* ===="; }

step "1/5 reference data (24 GoPro test pairs, official checkpoint, FP32/FP16 Eager outputs)"
if [[ -f optimization_reference/reference_index.json ]]; then
  echo "optimization_reference/ already exists: not rebuilding."
else
  PYTORCH_ALLOC_CONF=expandable_segments:True bash scripts/initialize_reference.sh --n 24
fi
python scripts/verify_reference.py

step "2/5 correctness of the final system vs. the official model (FP32, TF32 off)"
NVIDIA_TF32_OVERRIDE=0 python tests/test_full_system.py

step "3/5 per-GPU tile tables"
GPU_KEY="$(python -c "import re,torch;print(re.sub('[^a-z0-9]+','_',torch.cuda.get_device_name(0).lower()).strip('_'))")"
echo "GPU key: $GPU_KEY"
if [[ -f "optimizations/gdfn_rows_configs/$GPU_KEY.json" ]]; then
  echo "GDFN tile table found."
else
  echo "No GDFN tile table for this GPU: running the sweep (~10 min)."
  python colab/b_steps.py b3
fi
if [[ -f "optimizations/mdta_dw_configs/$GPU_KEY.json" ]]; then
  echo "MDTA depthwise tile table found."
else
  echo "No MDTA depthwise tile table for this GPU: running the sweep."
  python tools/mdta_dw_sweep.py
fi

step "4/5 kernel checks on this GPU (B-loop == B bitwise, block-diagonal MDTA FP16 error)"
NVIDIA_TF32_OVERRIDE=0 python tools/open_items.py check

step "5/5 timing: FP16 Eager vs. final system, 256/512/1024, forward then reverse order"
python tools/open_items.py whole --set quick
python tools/open_items.py whole --set quick --reverse

echo
echo "Done. Speedups are relative to the FP16 Eager of the same batch; compare the forward and reverse tables."
