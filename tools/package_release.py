"""Create a clean source ZIP, excluding data, runs, environments and caches."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def package(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite an existing release ZIP")
    output.parent.mkdir(parents=True, exist_ok=True)
    excluded = {"runs", "__pycache__", ".pytest_cache", ".venv", "data", "dist", ".git"}
    allowed = {".py", ".json", ".md", ".txt", ".csv", ".bat", ".sh", ".xml"}
    files, manifest = [], {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.as_posix().startswith("validation/profile_default/"):
            continue  # incomplete early counter diagnostic, retained locally but not released
        if any(part in excluded for part in relative.parts) or not path.is_file():
            continue
        if relative.parts[0] in {"images", "masks"} and path.name != ".gitkeep":
            continue
        if path.suffix not in allowed and path.name != ".gitkeep":
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"External/symlink file in release: {path}")
        files.append(path)
        manifest[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, root.name+"/"+path.relative_to(root).as_posix())
        archive.writestr(root.name+"/RELEASE_SHA256.json", json.dumps(manifest, indent=2))
    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity error: {bad}")
    print(json.dumps({"zip": str(output), "source_files": len(files), "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    package(p.parse_args().output)
