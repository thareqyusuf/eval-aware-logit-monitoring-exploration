#!/usr/bin/env bash
# One-time setup on the pod. Run from the repo root:
#   export HF_HOME=/workspace/hf HF_TOKEN=...
#   bash scripts/pod_setup.sh
# Not yet run on a real pod; read the output and fix as needed.
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf}"
MODEL="${MODEL:-Qwen/Qwen3-32B}"

pip install -U uv

# The scripts use the template's own Python and PyTorch.
uv pip install --system -e .
uv pip install --system pytest

# vLLM gets its own environment so its PyTorch pin cannot replace the
# template's build.
uv venv /workspace/vllm-env
uv pip install --python /workspace/vllm-env/bin/python -U vllm

python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(0), f"| {total / 2**30:.0f} GB total, {free / 2**30:.0f} GB free")
PY

python -m pytest -q

python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
print("downloaded to", snapshot_download(sys.argv[1]))
PY

echo "Setup done. Next: python scripts/00_fetch_data.py"
