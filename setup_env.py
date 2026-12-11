"""Explicit one-time installer. Installs into the Python environment running this file."""
import argparse
import shutil
import subprocess
import sys
from importlib.metadata import version as package_version, PackageNotFoundError
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="One-time dependency install; use an isolated Python 3.10-3.13 environment.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--reinstall-torch", action="store_true",
                        help="Explicitly replace the current torch wheel; otherwise reuse torch>=2.6")
    args = parser.parse_args()
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        raise SystemExit("Use Python 3.10-3.13.")
    index = "cpu" if args.cpu or not shutil.which("nvidia-smi") else "cu128"
    print("Installing into:", sys.executable)
    try:
        installed = package_version("torch")
        compatible = (2, 6) <= tuple(map(int, installed.split("+")[0].split(".")[:2])) < (3, 0)
    except PackageNotFoundError:
        compatible = False
        installed = "not installed"
    if compatible and not args.reinstall_torch:
        print("Reusing installed PyTorch:", installed, "(no CUDA wheel replacement)")
    else:
        print("PyTorch wheel:", index, "(download may be several GB)")
        wheel = "torch==2.8.0" if sys.platform == "darwin" else f"torch==2.8.0+{index}"
        subprocess.check_call([sys.executable, "-m", "pip", "install", wheel,
                               "--index-url", f"https://download.pytorch.org/whl/{index}"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(Path(__file__).with_name("requirements.txt"))])
    subprocess.check_call([sys.executable, "-c", "import torch; print('torch=',torch.__version__,'CUDA=',torch.cuda.is_available())"])
    print("Ready. Put images/ and masks/ beside main.py, then run: python main.py")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
