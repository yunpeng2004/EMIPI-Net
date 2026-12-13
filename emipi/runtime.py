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
    return torch.load(path, map_location="cpu", weights_only=True)


def check_checkpoint(checkpoint, **expected):
    mismatches = [name for name, value in expected.items() if checkpoint.get(name) != value]
    if mismatches:
        raise ValueError(f"Checkpoint mismatch: {', '.join(mismatches)}")


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def precision_mode(device, requested):
    if requested == "auto":
        if device.type == "cpu":
            return "fp32"
        with torch.cuda.device(device):
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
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
            "reproducibility_note": "CUDA grid_sample backward may be nondeterministic."}
