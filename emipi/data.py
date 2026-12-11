"""Strict image/mask pairing, audited frozen splits, deterministic paired augmentation."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]


def image_files(folder):
    return sorted((p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS),
                  key=lambda p: p.as_posix().casefold())


def find_root(project, requested=None):
    if requested:
        root = Path(requested).expanduser().resolve()
        if not (root/"images").is_dir() or not (root/"masks").is_dir():
            raise ValueError(f"Data root must contain images/ and masks/: {root}")
        return root
    candidates = [Path(project), Path(project)/"data"]
    found = [p for p in candidates if (p/"images").is_dir() and (p/"masks").is_dir() and image_files(p/"images")]
    if len(found) != 1:
        raise ValueError("Place your images/ and masks/ beside main.py (or inside data/). "
                         "If both locations contain data, specify --data-root explicitly.")
    return found[0].resolve()


def load_mask(path):
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim == 3:
        rgb = arr[..., :3]
        if not np.all(rgb == rgb[..., :1]):
            raise ValueError(f"Colored/multiclass mask is not an unambiguous binary mask: {path}")
        arr = rgb[..., 0]
    if arr.ndim != 2 or not np.isfinite(arr).all() or arr.min() < 0:
        raise ValueError(f"Invalid binary mask: {path}")
    maximum = float(arr.max())
    if maximum <= 1:
        return arr > .5
    if maximum <= 127:
        raise ValueError(f"Ambiguous low-range mask: {path}; convert explicitly to 0/1 or 0/255")
    if maximum <= 255:
        return arr > 127
    if maximum <= 65535 and np.isin(arr, [0, 65535]).all():
        return arr > 32767
    raise ValueError(f"Unsupported mask values (expected 0/1 or 0/255): {path}")


def pair_files(root):
    def index(folder):
        out = {}
        for p in image_files(folder):
            key = p.relative_to(folder).with_suffix("").as_posix().casefold()
            if key in out:
                raise ValueError(f"Ambiguous duplicate stem (different extensions/case): {key}")
            out[key] = p
        return out
    images, masks = index(root/"images"), index(root/"masks")
    if not images:
        raise ValueError("No supported images found")
    used, pairs = set(), []
    for key, img in images.items():
        choices = [k for k in (key, key+"_mask", key+"_segmentation") if k in masks]
        if len(choices) != 1 or choices[0] in used:
            raise ValueError(f"Missing/ambiguous mask for {img}. Keep matching relative names.")
        mk = choices[0]
        used.add(mk)
        pairs.append({"id": key, "image": img.relative_to(root).as_posix(),
                      "mask": masks[mk].relative_to(root).as_posix(),
                      "dataset": key.split("/")[0] if "/" in key else "custom", "group": ""})
    extra = set(masks)-used
    if extra:
        raise ValueError(f"Unpaired masks: {sorted(extra)[:10]}")
    return pairs


def read_metadata(path, require_split):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {"id", "split"} if require_split else {"id", "group"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns: {sorted(needed)}")
        result = {}
        for row in reader:
            key = row["id"].strip().replace("\\", "/").casefold()
            if not key or key in result:
                raise ValueError(f"Empty/duplicate metadata id: {key}")
            row = {k: (v or "").strip() for k, v in row.items() if k is not None}
            if require_split:
                row["split"] = {"validation": "val", "valid": "val"}.get(row["split"].lower(), row["split"].lower())
                if row["split"] not in {"train", "val", "test"}:
                    raise ValueError(f"Missing/invalid split for {key}; never inferred from requested loader")
            result[key] = row
    return result


def prepare_data(root, seed=42, val_fraction=.1, test_fraction=.1, manifest=None):
    records = pair_files(root)
    if not manifest:
        reserved = {"etis", "etislaribpolypdb", "colondb", "cvccolondb", "cvc300", "endoscene"}
        folders = {"".join(ch for ch in part if ch.isalnum()) for r in records for part in r["id"].split("/")[:-1]}
        if folders & reserved:
            raise ValueError("Conventional EXTERNAL test datasets detected in the auto-split pool. "
                             "Keep them separate or provide --manifest; they must not silently enter training.")
    metadata = read_metadata(manifest, True) if manifest else None
    if not metadata and (root/"groups.csv").exists():
        metadata = read_metadata(root/"groups.csv", False)
    if metadata is not None and set(metadata) != {r["id"] for r in records}:
        raise ValueError("Metadata ids must exactly match paired image ids (relative path without extension)")
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(j)] = find(i)
    hashes, groups, mask_hashes = {}, {}, {}
    empty = 0
    for i, r in enumerate(records):
        if metadata:
            for field in ("group", "dataset", "split"):
                if metadata[r["id"]].get(field):
                    r[field] = metadata[r["id"]][field]
        with Image.open(root/r["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        mask = load_mask(root/r["mask"])
        if rgb.shape[:2] != mask.shape:
            raise ValueError(f"Native image/mask size mismatch: {r['id']}")
        r["image_sha256"] = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        r["mask_sha256"] = hashlib.sha256(str(mask.shape).encode()+mask.tobytes()).hexdigest()
        empty += int(not mask.any())
        ih = r["image_sha256"]
        if ih in hashes:
            if mask_hashes[ih] != r["mask_sha256"]:
                raise ValueError(f"Identical decoded image has conflicting labels: {r['id']}")
            union(i, hashes[ih])
        hashes[ih], mask_hashes[ih] = i, r["mask_sha256"]
        if r["group"]:
            # Group identifiers are GLOBAL: use dataset/patient if ids repeat across datasets.
            if r["group"] in groups:
                union(i, groups[r["group"]])
            groups[r["group"]] = i
    components = defaultdict(list)
    for i, r in enumerate(records):
        components[find(i)].append(r)
    if manifest:
        for members in components.values():
            if len({r["split"] for r in members}) > 1:
                raise ValueError("Train/val/test leakage: identical images or same declared group cross splits")
        protocol = "explicit_manifest"
    else:
        if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction+test_fraction < 1):
            raise ValueError("val/test fractions must be positive and sum to less than 1")
        strata, small = defaultdict(list), []
        for members in components.values():
            datasets = {r["dataset"] for r in members}
            strata[next(iter(datasets)) if len(datasets) == 1 else "mixed"].append(members)
        for key in list(strata):
            if len(strata[key]) < 3:
                small.extend(strata.pop(key))
        if small:
            if len(small) >= 3 or not strata:
                strata["__pooled_small__"] = small
            else:
                strata[sorted(strata)[0]].extend(small)
        for name, chunks in sorted(strata.items()):
            if len(chunks) < 3:
                raise ValueError("Need at least three independent groups for train/val/test. Supply more data.")
            rng = random.Random(f"{seed}:{name}")
            rng.shuffle(chunks)
            n = len(chunks)
            nv = max(1, min(n-2, round(n*val_fraction)))
            nt = max(1, min(n-nv-1, round(n*test_fraction)))
            for j, members in enumerate(chunks):
                split = "val" if j < nv else ("test" if j < nv+nt else "train")
                for r in members:
                    r["split"] = split
        protocol = "quickstart_grouped_random_NOT_official_benchmark"
    if not all(any(r["split"] == s for r in records) for s in ("train", "val", "test")):
        raise ValueError("train, val and test must all be non-empty")
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    audit = {"protocol": protocol, "counts": {s: sum(r["split"] == s for r in records) for s in ("train", "val", "test")},
             "empty_masks": empty, "decoded_duplicate_images": len(records)-len(hashes),
             "independent_components": len(components), "data_fingerprint": fingerprint,
             "warning": "Exact duplicate protection does not identify near-duplicates or unknown patient/video groups."}
    return records, audit


def save_manifest(records, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class PolypDataset(Dataset):
    def __init__(self, root, records, size=352, augment=False, seed=42, spatial_augment=False):
        self.root, self.records, self.size = Path(root), records, size
        self.augment, self.seed, self.epoch = augment, seed, 0
        self.spatial_augment = spatial_augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(self.root/r["image"]) as im:
            image = im.convert("RGB")
        mask = Image.fromarray(load_mask(self.root/r["mask"]).astype(np.uint8)*255)
        rng = random.Random(f"{self.seed}:{self.epoch}:{r['id']}")
        if self.augment:
            if rng.random() < .5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if rng.random() < .5:
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            # Endoscopic camera orientation is not fixed; paired right-angle rotations.
            rotations = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
            operation = rotations[rng.randrange(4)]
            if operation is not None:
                image, mask = image.transpose(operation), mask.transpose(operation)
            if self.spatial_augment and rng.random() < .5:
                # Paired crop/resize changes lesion scale. Never used at validation/test.
                w, h = image.size
                scale = rng.uniform(.8, 1.)
                cw, ch = max(1, round(w*scale)), max(1, round(h*scale))
                left, top = rng.randint(0, w-cw), rng.randint(0, h-ch)
                box = (left, top, left+cw, top+ch)
                image, mask = image.crop(box), mask.crop(box)
            if rng.random() < .5:
                image = ImageEnhance.Brightness(image).enhance(rng.uniform(.85, 1.15))
                image = ImageEnhance.Contrast(image).enhance(rng.uniform(.85, 1.15))
                image = ImageEnhance.Color(image).enhance(rng.uniform(.9, 1.1))
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1)/255)
        y = torch.from_numpy((np.array(mask) > 127).astype(np.float32))[None]
        return {"image": (x-MEAN)/STD, "mask": y, "id": r["id"], "dataset": r["dataset"],
                "image_path": str(self.root/r["image"]), "mask_path": str(self.root/r["mask"])}


def collate(batch):
    return {key: torch.stack([r[key] for r in batch]) if key in {"image", "mask"}
            else [r[key] for r in batch] for key in batch[0]}
