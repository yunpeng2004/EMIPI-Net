"""Summarize completed real runs; never insert target or synthetic scores."""
from pathlib import Path
import csv
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emipi.model import build_model
from emipi.runtime import save_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows, fingerprints = [], set()
    for name in ("legacy", "static", "unet"):
        run = ROOT/"validation"/("pilot_"+name)
        with (run/"history.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        if len(history) < 6 or int(history[-1]["epoch"]) != 6:
            raise RuntimeError("Do not summarize an incomplete six-epoch run: "+name)
        if (run/"heldout_test").exists():
            raise RuntimeError("Pilot should not have evaluated held-out test data")
        config = json.loads((run/"config_resolved.json").read_text(encoding="utf-8"))
        audit = json.loads((run/"data_audit.json").read_text(encoding="utf-8"))
        fingerprints.add(audit["data_fingerprint"])
        params = sum(p.numel() for p in build_model(config["model"]).parameters())
        best = max(history, key=lambda row: float(row["val_dice"]))
        last = history[-1]
        rows.append({"variant": name, "parameters": params, "epochs_completed": len(history),
                     "val_count": int(last["val_count"]), "epoch6_dice": float(last["val_dice"]),
                     "epoch6_iou": float(last["val_iou"]), "epoch6_hd95_px": float(last["val_hd95_px"]),
                     "best_val_dice": float(best["val_dice"]), "best_epoch": int(best["epoch"])})
    if len(fingerprints) != 1:
        raise RuntimeError("Matched pilots must have identical data/split fingerprints")
    report = {"scope": "Real ClinicDB diagnostic pilot, one seed, 192px, same 490/61/61 automatic split.",
              "test_evaluated": False, "rows": rows,
              "warning": "Early learning only. Different capacities, no patient/video grouping metadata; not a final benchmark or proof of independent module contributions."}
    save_json(report, ROOT/"validation"/"pilot_comparison.json")
    with (ROOT/"validation"/"pilot_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

