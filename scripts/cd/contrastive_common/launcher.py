"""Preflight and load the selected model on one isolated GPU."""
from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys

from .models import resolve_model
from .storage import read_json


def load_qa_runtime(args):
    path = resolve_model(args.model)
    for package, expected in (("transformers", "5.18.0"), ("vllm", "0.29.0")):
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise ValueError(f"QA requires {package}=={expected}, found {actual}")
    index = path / "model.safetensors.index.json"
    weights = set(read_json(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    missing = sorted(name for name in weights if not (path / name).is_file())
    if missing:
        raise ValueError(f"Incomplete offline {args.model} model cache: {missing}")

    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    if query.returncode:
        raise ValueError("GPU preflight failed: " + (query.stderr.strip() or query.stdout.strip()))
    devices = {}
    for line in query.stdout.splitlines():
        index, uuid, memory = (item.strip() for item in line.split(","))
        devices[int(index)] = (uuid, int(memory))
    if args.gpu not in devices:
        raise ValueError(f"Physical GPU {args.gpu} is unavailable")
    gpu_uuid, memory = devices[args.gpu]
    if not gpu_uuid.startswith("GPU-") or memory < 80_000:
        raise ValueError(f"GPU {args.gpu} must expose a GPU UUID and at least 80 GB of memory")
    environment = {
        "CUDA_VISIBLE_DEVICES": gpu_uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    probe = subprocess.run(
        [sys.executable, "-B", "-c",
         "import torch; assert torch.cuda.device_count() == 1, 'Expected one isolated GPU'; "
         "print(torch.cuda.get_device_properties(0).uuid)"],
        env={**os.environ, **environment}, capture_output=True, text=True, timeout=60,
    )
    if probe.returncode or gpu_uuid[4:].lower() not in probe.stdout.lower():
        raise ValueError(f"GPU {args.gpu}: isolated CUDA mapping check failed: {probe.stderr.strip() or probe.stdout.strip()}")
    os.environ.update(environment)
    args.model_path = str(path)
    from .adapters import load_runtime
    return load_runtime(args.model, args.model_path, args.device, args.dtype)
