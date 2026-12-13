"""Image and mask pairing, dataset splits and paired augmentation."""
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
        return Path(requested).expanduser().resolve()
    project = Path(project)
    if (project/"masks").is_dir() and image_files(project/"images"):
        return project.resolve()
    return (project/"data").resolve()


def load_mask(path):
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim == 3 and np.all(arr[..., :3] == arr[..., :1]):
        arr = arr[..., 0]
    if arr.ndim == 2 and arr.size and np.isfinite(arr).all() and arr.min() >= 0:
        maximum = float(arr.max())
        if maximum <= 1:
            return arr > .5
        if 127 < maximum <= 255:
            return arr > 127
        if maximum <= 65535 and np.isin(arr, [0, 65535]).all():
            return arr > 32767
    raise ValueError(f"Expected a binary mask with 0/1, 0/255 or 0/65535 values: {path}")


def image_index(folder):
    paths = image_files(folder)
    files = {p.relative_to(folder).with_suffix("").as_posix().casefold(): p for p in paths}
    if not files or len(files) != len(paths):
        problem = "No supported images" if not files else "Duplicate file stems"
        raise ValueError(f"{problem} in {folder}")
    return files


def match_pairs(root, issues):
    images, masks = image_index(root/"images"), image_index(root/"masks")
    used, pairs = set(), []
    for key, img in images.items():
        choices = [k for k in (key, key+"_mask", key+"_segmentation") if k in masks]
        if len(choices) != 1 or choices[0] in used:
            issues.append(f"Expected one matching mask for {img.relative_to(root)}")
            continue
        mk = choices[0]
        used.add(mk)
        pairs.append({"id": key, "image": img.relative_to(root).as_posix(),
                      "mask": masks[mk].relative_to(root).as_posix(),
                      "dataset": key.split("/")[0] if "/" in key else "custom", "group": ""})
    extra = set(masks)-used
    if extra:
        issues.append(f"Unpaired masks: {sorted(extra)[:10]}")
    return pairs


def read_metadata(path, require_split, issues):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {"id", "split"} if require_split else {"id", "group"}
        if not needed.issubset(set(reader.fieldnames or [])):
            issues.append(f"{path} must contain columns: {sorted(needed)}")
            return {}
        result = {}
        for line_number, row in enumerate(reader, start=2):
            row = {k: (v or "").strip() for k, v in row.items() if k is not None}
            key = row["id"].replace("\\", "/").casefold()
            if require_split:
                row["split"] = {"validation": "val", "valid": "val"}.get(row["split"].lower(), row["split"].lower())
            if not key or key in result or (require_split and row["split"] not in {"train", "val", "test"}):
                issues.append(f"Invalid id or split in {path} at line {line_number}")
                continue
            result[key] = row
    return result


def prepare_data(root, seed=42, val_fraction=.1, test_fraction=.1, manifest=None, training_hashes=None):
    issues = []
    records = match_pairs(root, issues)
    external = training_hashes is not None
    metadata = read_metadata(manifest, True, issues) if manifest else None
    if not external and metadata is None and (root/"groups.csv").exists():
        metadata = read_metadata(root/"groups.csv", False, issues)
    if metadata is not None and set(metadata) != {r["id"] for r in records}:
        issues.append("Metadata ids must match paired image ids")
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
        if metadata is not None and r["id"] in metadata:
            for field in ("group", "dataset", "split"):
                if metadata[r["id"]].get(field):
                    r[field] = metadata[r["id"]][field]
        with Image.open(root/r["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        mask = load_mask(root/r["mask"])
        if rgb.shape[:2] != mask.shape:
            issues.append(f"Image and mask sizes differ: {r['id']}")
        r["image_sha256"] = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        r["mask_sha256"] = hashlib.sha256(str(mask.shape).encode()+mask.tobytes()).hexdigest()
        empty += int(not mask.any())
        ih = r["image_sha256"]
        if external and ih in training_hashes:
            issues.append(f"Evaluation image was used for training: {r['id']}")
        if ih in hashes:
            if mask_hashes[ih] != r["mask_sha256"]:
                issues.append(f"Identical image has conflicting labels: {r['id']}")
            union(i, hashes[ih])
        hashes[ih], mask_hashes[ih] = i, r["mask_sha256"]
        if r["group"]:
            if r["group"] in groups:
                union(i, groups[r["group"]])
            groups[r["group"]] = i
    components = defaultdict(list)
    for i, r in enumerate(records):
        components[find(i)].append(r)
    protocol = "quickstart_grouped_random_NOT_official_benchmark"
    if external:
        protocol = "external"
    elif manifest:
        for members in components.values():
            if len({r.get("split") for r in members}) > 1:
                issues.append(f"An image or group belongs to multiple splits: {members[0]['id']}")
        protocol = "explicit_manifest"
    elif not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction+test_fraction < 1):
        issues.append("Validation and test fractions must be positive and sum to less than one")
    else:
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
            rng = random.Random(f"{seed}:{name}")
            rng.shuffle(chunks)
            n = len(chunks)
            nv = max(1, min(n-2, round(n*val_fraction)))
            nt = max(1, min(n-nv-1, round(n*test_fraction)))
            for j, members in enumerate(chunks):
                split = "val" if j < nv else ("test" if j < nv+nt else "train")
                for r in members:
                    r["split"] = split
    counts = {s: sum(r.get("split") == s for r in records) for s in ("train", "val", "test")}
    if not external and not all(counts.values()):
        issues.append("Train, val and test must all be non-empty")
    if issues:
        raise ValueError("\n".join(issues[:10]))
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    audit = {"protocol": protocol, "counts": counts,
             "empty_masks": empty, "decoded_duplicate_images": len(records)-len(hashes),
             "independent_components": len(components), "data_fingerprint": fingerprint,
             "warning": "Grouping uses declared IDs and exact image matches."}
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
            rotations = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
            operation = rotations[rng.randrange(4)]
            if operation is not None:
                image, mask = image.transpose(operation), mask.transpose(operation)
            if self.spatial_augment and rng.random() < .5:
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
