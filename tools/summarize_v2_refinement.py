"""Summarize real validation-only refinement pilots, including initialization."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emipi.model import build_model
from emipi.runtime import save_json


def main():
    rows, origins = [], []
    for variant in ("control", "refine"):
        run = ROOT/"validation"/(variant+"_pilot")
        if (run/"heldout_test").exists():
            raise ValueError("Pilot must not inspect held-out test")
        read = lambda name: json.loads((run/name).read_text(encoding="utf-8"))
        history, cfg = read("history.json"), read("config_resolved.json")
        initial, origin = read("initial_validation.json")["overall"], read("initialization.json")
        origins.append(origin["checkpoint_sha256"])
        best = max([{"epoch": 0, "val_dice": initial["dice"], "val_iou": initial["iou"],
                     "val_hd95_px": initial["hd95_px"]}]+history, key=lambda x: x["val_dice"])
        rows.append({"variant": variant, "epochs_completed": len(history), "planned_epochs": cfg["training"]["epochs"],
                     "parameters": sum(p.numel() for p in build_model(cfg["model"]).parameters()),
                     "initial_val_dice": initial["dice"], "best_val_dice_including_initial": best["val_dice"],
                     "best_epoch": best["epoch"], "last_val_dice": history[-1]["val_dice"],
                     "last_val_iou": history[-1]["val_iou"], "last_val_hd95_px": history[-1]["val_hd95_px"]})
    if len(set(origins)) != 1 or len({r["epochs_completed"] for r in rows}) != 1:
        raise ValueError("Pilots must share initialization and completed epoch budget")
    original = Path(r"C:/Users/default.LAPTOP-H0OJGGUD/PycharmProjects/ASPnet/new/EMIPI_Net_v2_Recovery_20261125")
    identities = {}
    for name in ("unet.py", "kernel.py", "model.py", "interfaces.py"):
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        identities[name] = digest(ROOT/"emipi"/name) == digest(original/"emipi"/name)
    if not all(identities.values()):
        raise ValueError("Unexpected inference-model change")
    report = {"scope": "Real same-initialization V2 fine-tuning diagnostic, one seed, validation only",
              "test_evaluated": False, "inference_source_identical_to_v2": identities,
              "checkpoint_sha256": origins[0], "rows": rows,
              "warning": "Composite training recipe; not independent module evidence, a 95% result or final benchmark."}
    save_json(report, ROOT/"validation/refinement_comparison.json")
    with (ROOT/"validation/refinement_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
