#!/usr/bin/env bash
# Reproduce the probe from ADR-0007: how far does the pinned allocator .cpp get when compiled on
# a CPU machine with headers from wheels? Needs: g++ >= 11, a venv with a torch wheel installed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCHINC="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include"))')"
WORK="$(mktemp -d)"
mkdir -p "$WORK/inc/c10/cuda/impl"
printf '#pragma once\n#define C10_CUDA_BUILD_SHARED_LIBS\n' >"$WORK/inc/c10/cuda/impl/cuda_cmake_macros.h"
CUDAINC="${CUDAINC:-}"   # a directory containing cuda_runtime_api.h and crt/ (e.g. from the triton wheel)
echo "== first compile errors (syntax only) =="
g++ -std=c++20 -fsyntax-only -I"$WORK/inc" -I"$TORCHINC" ${CUDAINC:+-I"$CUDAINC"} \
  -DUSE_CUDA -DPYTORCH_C10_DRIVER_API_SUPPORTED -x c++ \
  "$ROOT/refs/pytorch-v2.15.0/c10/cuda/CUDACachingAllocator.cpp" 2>&1 | grep -E "error|fatal" | head -15 || true
