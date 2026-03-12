#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

export JAX_ENABLE_X64="${JAX_ENABLE_X64:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.50}"

if command -v python >/dev/null 2>&1; then
  CUDA_SITE_LIBS="$(
    python - <<'PY'
import site
from pathlib import Path

lib_dirs = []
for site_dir in site.getsitepackages():
    nvidia_dir = Path(site_dir) / "nvidia"
    if not nvidia_dir.exists():
        continue
    for lib_dir in sorted(nvidia_dir.glob("*/lib")):
        lib_dirs.append(str(lib_dir))

print(":".join(lib_dirs))
PY
  )"
  if [[ -n "${CUDA_SITE_LIBS}" ]]; then
    export LD_LIBRARY_PATH="${CUDA_SITE_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
fi

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  echo "Using LD_LIBRARY_PATH=${LD_LIBRARY_PATH}" >&2
fi

if [[ -z "${JAX_PLATFORMS:-}" ]]; then
  if nvidia-smi -L >/dev/null 2>&1; then
    export JAX_PLATFORMS="cuda,cpu"
  else
    export JAX_PLATFORMS="cpu"
  fi
fi

exec "$@"
