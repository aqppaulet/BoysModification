#!/usr/bin/env bash
set -euo pipefail
BOYS_OPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BOYS_OPT_ROOT"
for BOYS_CUDA_ROOT in /usr/local/cuda-12.8 /usr/local/cuda /opt/cuda; do
  if [[ -x "$BOYS_CUDA_ROOT/bin/nvcc" ]]; then
    export PATH="$BOYS_CUDA_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$BOYS_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    break
  fi
done
mkdir -p results
exec 9>results/.execution.lock
flock -n 9 || { printf 'Ya hay una prueba de optimización en esta carpeta.\n'; exit 1; }
if [[ -f MANIFEST.sha256 ]]; then sha256sum --check MANIFEST.sha256 >/dev/null; fi
export PYTHONUNBUFFERED=1
exec python3 scripts/run_optimization.py "$@"
