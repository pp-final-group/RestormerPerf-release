#!/usr/bin/env bash
# Use: source ./activate_env.sh (do not run with bash)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'ERROR: Use: source ./activate_env.sh' >&2
  exit 1
fi
_RESTORMER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_RESTORMER_ROOT/.venv/bin/activate"
# Put the pip-installed NVIDIA runtime libraries on LD_LIBRARY_PATH.
for _cuda_lib in "$_RESTORMER_ROOT"/.venv/lib/python3.*/site-packages/nvidia/*/lib; do
  if [[ -d "$_cuda_lib" ]]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$_cuda_lib:"*) ;;
      *) export LD_LIBRARY_PATH="$_cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
  fi
done
unset _cuda_lib _RESTORMER_ROOT
