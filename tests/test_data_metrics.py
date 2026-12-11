import csv
import shutil
import numpy as np
import pytest
from PIL import Image
from emipi.data import prepare_data, pair_files, load_mask, save_manifest, PolypDataset
from emipi.metrics import binary_metrics
from tools.make_synthetic import make_synthetic


def test_fixed_split_mask_encoding_and_roundtrip(tmp_path):
    make_synthetic(tmp_path/"data", count=12, size=32)
    root = tmp_path/"data"
    records, audit = prepare_data(root)
    assert all(audit["counts"][s] > 0 for s in ("train", "val", "test"))
    records2, audit2 = prepare_data(root)
    assert audit == audit2 and records == records2
    save_manifest(records, tmp_path/"split.csv")
    again, check = prepare_data(root, manifest=tmp_path/"split.csv")
    assert check["data_fingerprint"] == audit["data_fingerprint"]
    assert all(load_mask(root/r["mask"]).any() for r in records)
    dataset = PolypDataset(root, records, size=32, augment=True)
    assert np.array_equal(dataset[0]["image"].numpy(), dataset[0]["image"].numpy())
    assert set(dataset[0]["mask"].unique().tolist()).issubset({0., 1.})


def test_duplicate_images_stay_in_same_split(tmp_path):
    make_synthetic(tmp_path/"data", count=8, size=32)
    root = tmp_path/"data"
    shutil.copyfile(root/"images/toy_000.png", root/"images/copy.png")
    shutil.copyfile(root/"masks/toy_000.png", root/"masks/copy.png")
    records, audit = prepare_data(root)
    by_id = {r["id"]: r for r in records}
    assert by_id["toy_000"]["split"] == by_id["copy"]["split"]
    assert audit["decoded_duplicate_images"] == 1
    for r in records:
        if r["id"] == "copy":
            r["split"] = "val" if by_id["toy_000"]["split"] != "val" else "train"
    save_manifest(records, tmp_path/"leak.csv")
    with pytest.raises(ValueError, match="leakage"):
        prepare_data(root, manifest=tmp_path/"leak.csv")


def test_missing_split_and_unpaired_files_fail(tmp_path):
    make_synthetic(tmp_path/"data", count=6, size=32)
    root = tmp_path/"data"
    (tmp_path/"bad.csv").write_text("id\ntoy_000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        prepare_data(root, manifest=tmp_path/"bad.csv")
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(root/"masks/orphan.png")
    with pytest.raises(ValueError, match="Unpaired masks"):
        pair_files(root)


def test_nested_duplicate_basename_not_collapsed(tmp_path):
    for name in ("ClinicDB", "Kvasir"):
        make_synthetic(tmp_path/name, count=6, size=32, seed=1 if name == "ClinicDB" else 2)
        for kind in ("images", "masks"):
            (tmp_path/"combined"/kind).mkdir(parents=True, exist_ok=True)
            shutil.copytree(tmp_path/name/kind, tmp_path/"combined"/kind/name)
    records, _ = prepare_data(tmp_path/"combined")
    assert len(records) == 12 and len({r["id"] for r in records}) == 12


def test_metrics_native_geometry_and_empty_policy():
    a = np.zeros((17, 23), bool)
    a[6:10, 7:12] = True
    perfect = binary_metrics(a.astype(float), a)
    assert perfect["dice"] == 1 and perfect["iou"] == 1 and perfect["hd95_px"] == 0
    shifted = np.roll(a, 2, axis=1)
    assert binary_metrics(shifted.astype(float), a)["hd95_px"] == 2
    empty = np.zeros_like(a)
    assert binary_metrics(empty.astype(float), empty)["dice"] == 1
    failed = binary_metrics(empty.astype(float), a)
    assert failed["dice"] == 0 and failed["empty_mismatch"] == 1
    assert failed["hd95_px"] == pytest.approx(np.hypot(16, 22))


def test_ambiguous_low_range_mask_fails(tmp_path):
    path = tmp_path/"low.png"
    Image.fromarray(np.full((8, 8), 100, dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="Ambiguous low-range"):
        load_mask(path)


def test_known_external_dataset_not_auto_trained(tmp_path):
    make_synthetic(tmp_path/"source", count=6, size=32)
    for kind in ("images", "masks"):
        (tmp_path/"pool"/kind).mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp_path/"source"/kind, tmp_path/"pool"/kind/"ETIS")
    with pytest.raises(ValueError, match="EXTERNAL"):
        prepare_data(tmp_path/"pool")
