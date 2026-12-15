#!/usr/bin/env bash
# Build the Python environment for RestormerPerf (native Linux or WSL2).
#
#   bash setup_env.sh                       # creates ./.venv with the pinned packages
#   PYTHON_BIN=/path/to/python3.10 bash setup_env.sh
#   source ./activate_env.sh                # in every new shell
#
# Results were produced with Python 3.10.12 (RTX 4090, RTX 5060 Ti) and the Colab built-in
# Python 3.13 (Tesla T4); package versions are identical everywhere (requirements.txt).
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REQ="$ROOT/requirements.txt"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV="$ROOT/.venv"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON_BIN not found. Install Python 3.10 (3.10.12 recommended) or set PYTHON_BIN." >&2
  exit 1
fi
PYVER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
if [[ "$PYVER" != "3.10.12" ]]; then
  echo "WARNING: $PYTHON_BIN is Python $PYVER; the reported results used 3.10.12 (T4: 3.13)." >&2
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo 'NVIDIA GPU / driver:'
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
else
  echo 'WARNING: nvidia-smi not found. An NVIDIA driver (or WSL2 GPU passthrough) is required.' >&2
fi

echo "Creating environment: $VENV"
"$PYTHON_BIN" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install --extra-index-url "$TORCH_INDEX" -r "$REQ"
python -m pip check

source "$ROOT/activate_env.sh"
python - <<'PY'
import torch, triton
print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| Triton', triton.__version__)
print('cuDNN', torch.backends.cudnn.version())
if torch.version.cuda != '13.0':
    raise SystemExit('ERROR: expected a PyTorch CUDA 13.0 build; check requirements.txt / TORCH_INDEX.')
if not torch.cuda.is_available():
    raise SystemExit('ERROR: CUDA GPU unavailable. Check nvidia-smi / driver / WSL2 passthrough.')
print('GPU:', torch.cuda.get_device_name(0), '| compute capability', torch.cuda.get_device_capability(0))
x = torch.ones((32, 32), device='cuda')
print('CUDA smoke test:', float((x @ x)[0, 0]))
PY

echo 'SETUP COMPLETE. In new shells run: source ./activate_env.sh'
