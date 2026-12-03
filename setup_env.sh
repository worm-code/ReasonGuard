#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${TORCH_SEED_PYTHON:-}" ]]; then
  "$TORCH_SEED_PYTHON" -c 'import torch; assert torch.__version__ == "2.7.0+cu126"'
  "$TORCH_SEED_PYTHON" -m venv --system-site-packages .venv
else
  "${PYTHON_BOOTSTRAP:-python3}" -m venv .venv
  .venv/bin/python -m pip install --disable-pip-version-check --retries 2 --timeout 40 \
    torch==2.7.0+cu126 --index-url https://download.pytorch.org/whl/cu126
fi
.venv/bin/python -m pip install --disable-pip-version-check --retries 2 --timeout 40 -r requirements.txt
.venv/bin/python -c 'import torch,transformers,peft; assert torch.__version__ == "2.7.0+cu126"; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda",dtype=torch.bfloat16).sum().item())'
mkdir -p outputs
.venv/bin/python -m pip freeze > outputs/environment.freeze.txt
.venv/bin/python -m pip freeze --local > outputs/environment.overlay.freeze.txt
