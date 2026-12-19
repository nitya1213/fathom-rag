#!/usr/bin/env bash
# One-time setup on macOS or Linux: Python 3.11 venv, CPU PyTorch, pinned dependencies, sample index.
#
#   ./setup.sh                 full setup
#   ./setup.sh --skip-ingest   skip indexing the sample documents (and the ~100 MB model download)
#
# The Windows equivalent is setup.ps1.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

skip_ingest=0
if [[ "${1:-}" == "--skip-ingest" ]]; then skip_ingest=1; fi

step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required (it also installs Python 3.11 for you). Install it with:"
    echo "    curl -LsSf https://astral.sh/uv/install.sh | sh      (or: brew install uv)"
    echo "then open a new terminal and run this script again."
    exit 1
fi

step "Creating .venv with Python 3.11 (downloaded by uv if missing)"
uv venv .venv --python 3.11 --allow-existing

step "Installing CPU-only PyTorch (~200 MB)"
if [[ "$(uname -s)" == "Darwin" ]]; then
    # The macOS wheels on PyPI are already CPU (and Apple GPU) builds; there is no separate CPU index.
    uv pip install --python .venv torch==2.5.1
else
    uv pip install --python .venv torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
fi

step "Installing pinned dependencies from requirements.lock"
# The lock is universal: on Linux it also lists the CUDA packages a GPU build of PyTorch needs
# (nvidia-*, triton; ~3 GB). The CPU build does not use them, so they are filtered out.
grep -vE '^(nvidia-|triton)' requirements.lock > .venv/requirements.cpu.txt
uv pip install --python .venv -r .venv/requirements.cpu.txt

if [[ ! -f .env ]]; then
    cp .env.example .env
    printf '\nCreated .env from .env.example (no API key needed; edit it to enable an LLM).\n'
fi

if (( ! skip_ingest )); then
    step "Indexing sample documents (first run downloads two small models)"
    .venv/bin/python scripts/ingest_documents.py
fi

printf '\n\033[32mSetup complete. Start the app with:\033[0m\n    ./run.sh\n'
