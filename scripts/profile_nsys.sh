#!/usr/bin/env bash
# Capture one warm CUDA forward profile into a NEW optimization_results/timestamp folder.
# Usage: bash scripts/profile_nsys.sh eager fp16 512 [optional_adapter]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
backend="${1:-eager}"
precision="${2:-fp16}"
size="${3:-512}"
adapter="${4:-}"
command -v nsys >/dev/null || { echo 'nsys not found; use --profile-torch instead.' >&2; exit 1; }
stamp="$(date +%Y%m%d-%H%M)"
out="optimization_results/$stamp/nsys_${backend}_${precision}_${size}"
if [ -e "$out" ]; then echo "Output already exists: $out" >&2; exit 1; fi
mkdir -p "$out"
{ git rev-parse HEAD || true; git status --short || true; } > "$out/git_readonly.txt" 2>&1
{ sha256sum basicsr/models/archs/restormer_arch.py optimization_reference/checkpoints/motion_deblurring.pth \
  "optimization_reference/datasets/gopro_${size}/manifest.json" || true; } > "$out/source_sha256.txt" 2>&1
{ nvidia-smi || true; } > "$out/nvidia_smi.txt" 2>&1
args=(--arch basicsr/models/archs/restormer_arch.py \
      --weights optimization_reference/checkpoints/motion_deblurring.pth \
      --pairs "optimization_reference/datasets/gopro_${size}" \
      --out "$out/forward_run" --precision "$precision" --backend "$backend" \
      --warmup 15 --iters 10 --repeats 1 --nvtx)
if [ "$backend" = custom ]; then
  if [ -z "$adapter" ]; then echo 'Custom backend requires adapter' >&2; exit 1; fi
  args+=(--adapter "$adapter")
fi
nsys profile --force-overwrite=false --trace=cuda,nvtx,osrt --sample=none \
  --output "$out/trace" python tools/baseline/evaluate.py "${args[@]}" \
  2>&1 | tee "$out/command.log"
printf '%q ' nsys profile --trace=cuda,nvtx,osrt --output "$out/trace" python tools/baseline/evaluate.py "${args[@]}" > "$out/reproduce_command.sh"
echo >> "$out/reproduce_command.sh"

# Optional aggregate kernel and CUDA API summaries from the same NSYS trace.
if command -v nsys >/dev/null && [ -f "$out/trace.nsys-rep" ]; then
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$out/trace.nsys-rep" \
    > "$out/nsys_kernel_and_api_summary.txt" 2> "$out/nsys_stats_errors.txt" || true
fi
