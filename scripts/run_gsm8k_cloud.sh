#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-formal}"
case "$profile" in pilot|formal) ;; *) echo "Choose pilot or formal"; exit 2 ;; esac
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13), "Use Python 3.11, 3.12 or 3.13"'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 is required"'
export HF_HOME="${HF_HOME:-$PWD/outputs/model_cache}"
export PYTHONUNBUFFERED=1
mkdir -p outputs/gsm8k_reproduction
.venv/bin/python scripts/43_reproduce_gsm8k.py plan --profile "$profile"
.venv/bin/python scripts/43_reproduce_gsm8k.py all --profile "$profile" 2>&1 | tee -a "outputs/gsm8k_reproduction/${profile}_console.log"
