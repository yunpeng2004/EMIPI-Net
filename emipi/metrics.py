"""Per-image binary scores. HD95 uses pooled bidirectional 4-connected surface distances."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def binary_metrics(probability, target, threshold=.5):
    if probability.shape != target.shape or not np.isfinite(probability).all():
        raise ValueError("Metric inputs must be finite and have matching native shapes")
    target, pred = target.astype(bool), probability >= threshold
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    tn = int((~pred & ~target).sum())
    both_empty = not pred.any() and not target.any()
    empty_mismatch = bool(pred.any()) != bool(target.any())
    dice = 1.0 if 2*tp+fp+fn == 0 else 2*tp/(2*tp+fp+fn)
    iou = 1.0 if tp+fp+fn == 0 else tp/(tp+fp+fn)
    if both_empty:
        hd95 = 0.0
    elif empty_mismatch:
        # Explicit finite failure penalty; not silently omitted from the average.
        hd95 = float(np.hypot(max(0, target.shape[0]-1), max(0, target.shape[1]-1)))
    else:
        structure = generate_binary_structure(2, 1)
        ps = pred ^ binary_erosion(pred, structure=structure, border_value=0)
        ts = target ^ binary_erosion(target, structure=structure, border_value=0)
        distances = np.concatenate((distance_transform_edt(~ts)[ps], distance_transform_edt(~ps)[ts]))
        hd95 = float(np.percentile(distances, 95))
    return {"dice": dice, "iou": iou, "hd95_px": hd95,
            "precision": tp/(tp+fp) if tp+fp else float(not target.any()),
            "recall": tp/(tp+fn) if tp+fn else 1.0,
            "specificity": tn/(tn+fp) if tn+fp else 1.0,
            "mae": float(np.abs(probability-target.astype(np.float32)).mean()),
            "empty_mismatch": int(empty_mismatch)}


def summarize(rows):
    if not rows:
        raise ValueError("Cannot average an empty evaluation set")
    keys = ["dice", "iou", "hd95_px", "precision", "recall", "specificity", "mae"]
    return {"count": len(rows), **{key: float(np.mean([r[key] for r in rows])) for key in keys},
            "empty_mismatch_count": sum(r["empty_mismatch"] for r in rows)}
