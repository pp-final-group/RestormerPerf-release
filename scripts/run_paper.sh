#!/usr/bin/env bash
# Full reproduction of the paper experiments P0-P8 (paper_experiments/experiment_commands.txt) on one GPU.
# The timing steps P2-P5 alone run 46 model arms; from the per-arm durations of the shipped runs this is roughly
# 3.5-4 h on an RTX 4090 / RTX 5060 Ti and 8-10 h on a Tesla T4 (estimate). Interrupting and re-running resumes
# from the first unfinished step.
#
#   source ./activate_env.sh
#   bash scripts/run_paper.sh                  # GPU 0; add DEDICATED=1 on GPUs with <= 16 GB (T4, 5060 Ti)
#   GPU=1 bash scripts/run_paper.sh
#
# P8 collects the results into paper_experiments/results/$RESULTS_ENV/ (default: run-YYYYMMDD-HHMM, so the
# summaries shipped with this repository are not touched).
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export RESULTS_ENV="${RESULTS_ENV:-run-$(date +%Y%m%d-%H%M)}"
ARGS=(--gpus "${GPU:-0}")
[[ "${DEDICATED:-0}" == 1 ]] && ARGS+=(--dedicated)
python tools/run_when_idle.py paper_experiments/experiment_commands.txt "${ARGS[@]}"
