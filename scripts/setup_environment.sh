#!/usr/bin/env bash
set -euo pipefail

if ! python - <<'PY' >/dev/null 2>&1
import torch
PY
then
  cat >&2 <<'EOF'
PyTorch is not installed in this Python environment.

Install the correct PyTorch build FIRST using the official selector:
  https://pytorch.org/get-started/locally/

Choose the operating system, package manager, Python version, and CUDA build
that match this server. Then rerun this script. This script intentionally does
not guess a CUDA version or download a GPU runtime onto your machine.
EOF
  exit 2
fi

python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python scripts/doctor.py
