#!/usr/bin/env bash
# Manual one-time initialization: official GoPro test + official pretrained weights
# + deterministic 256/512/1024 paired subsets + original Eager predictions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python tools/reference/bootstrap.py "$@"
