import hashlib
import json
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def save_checkpoint(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    # Our format contains tensors and primitive containers only; no arbitrary pickle objects.
    return torch.load(path, map_location="cpu", weights_only=True)


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch build, or use --device cpu.")
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("v1 supports CPU and NVIDIA CUDA; other backends are not validated")
    return device


def precision_mode(device, requested):
    if requested not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("precision must be auto/fp32/fp16/bf16")
    if device.type == "cpu":
        if requested in {"fp16", "bf16"}:
            raise ValueError("Use fp32/auto on CPU in v1")
        return "fp32"
    with torch.cuda.device(device):
        bf16_supported = torch.cuda.is_bf16_supported()
    if requested == "auto":
        return "bf16" if bf16_supported else "fp16"
    if requested == "bf16" and not bf16_supported:
        raise ValueError("This GPU does not support BF16; use auto/fp16")
    return requested


def autocast(device, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32")


def seed_everything(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # grid_sample CUDA backward is nondeterministic. Do not promise bitwise CUDA replay.
    torch.backends.cudnn.deterministic = True


def source_hash(project):
    paths = sorted((Path(project)/"emipi").glob("*.py")) + [Path(project)/"main.py"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment(device, precision):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": str(np.__version__),
            "Pillow": version("Pillow"), "scipy": version("scipy"), "tqdm": version("tqdm"),
            "cuda_runtime": torch.version.cuda, "device": str(device), "precision": precision,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "reproducibility_note": "Fixed data/seed/order; CUDA grid_sample backward may be nondeterministic."}
