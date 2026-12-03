#!/usr/bin/env bash
# usage: run_tests.sh [with-grammar|no-grammar] [tail-lines]
# Unit tests, CPU only (the GPU is hidden so a running training job is never touched).
# Python: $PY if set, else the active virtualenv, else the Poetry environment of this project.
# with-grammar runs from the folder holding the tree-sitter-python clone: $TS_DIR if set, else this
# project (where the README says to clone it), else ~/ts_test.
set -o pipefail
export CUDA_VISIBLE_DEVICES=""
P="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
if [ -z "$PY" ]; then
  if [ -n "$VIRTUAL_ENV" ]; then PY="$VIRTUAL_ENV/bin/python"
  else PY="$(cd "$P" && poetry env info --executable 2>/dev/null)"; PY="${PY:-python3}"; fi
fi
if [ "$1" = "no-grammar" ]; then
  cd "$(mktemp -d)" || exit 1
else
  if [ -z "$TS_DIR" ]; then
    if [ -d "$P/tree-sitter-python" ]; then TS_DIR="$P"; else TS_DIR="$HOME/ts_test"; fi
  fi
  if [ ! -d "$TS_DIR/tree-sitter-python" ]; then
    echo "No tree-sitter-python clone found. In $P run:"
    echo "  git clone --branch v0.21.0 https://github.com/tree-sitter/tree-sitter-python"
    exit 1
  fi
  cd "$TS_DIR" || exit 1
fi
PYTHONPATH="$P" PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$P/tests" -t "$P" 2>&1 | tail -n "${2:-40}"
