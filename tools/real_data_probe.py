"""Real-image IN-SAMPLE optimization diagnostic, not held-out polyp accuracy."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from emipi.data import PolypDataset, collate, pair_files
from emipi.engine import evaluate, make_loader
from emipi.losses import segmentation_loss
from emipi.model import build_model
from emipi.runtime import seed_everything, choose_device, precision_mode, autocast, save_json, environment, source_hash

PROJECT = Path(__file__).resolve().parents[1]
IDS = ("1", "50", "81", "156", "251", "351", "386", "591")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--model", choices=["legacy", "unet", "static"], required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", default="auto")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    seed_everything(42, 4)
    device = choose_device(args.device)
    precision = precision_mode(device, args.precision)
    all_records = {r["id"]: r for r in pair_files(args.data_root)}
    records = [all_records[key] for key in IDS]
    ds = PolypDataset(args.data_root, records, args.size, augment=False)
    loader = make_loader(ds, 4, 0, device)
    batches = [collate([ds[i] for i in range(j, j+4)]) for j in (0, 4)]
    options = dict(width=args.width, architecture="legacy" if args.model == "legacy" else "unet")
    if args.model == "static":
        options.update(dynamic=False, gcra=False)
    model = build_model(options).to(device)
    metadata = {**environment(device, precision), "model": args.model, "options": options,
                "parameters": sum(p.numel() for p in model.parameters()), "ids": list(IDS),
                "size": args.size, "steps": args.steps, "source_sha256": source_hash(PROJECT),
                "scope": "Eight real ClinicDB training images, no augmentation, no held-out data.",
                "warning": "IN-SAMPLE debugging only. Not generalization, SOTA, an ablation conclusion or clinical evidence."}
    save_json(metadata, args.output/"protocol.json")
    initial = evaluate(model, loader, device, precision, progress=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    history = []
    started = time.perf_counter()
    for step in range(args.steps):
        model.train()
        batch = batches[step % len(batches)]
        x, y = batch["image"].to(device), batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, precision):
            loss = segmentation_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite real-image loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        history.append({"step": step+1, "loss": float(loss.detach()), "grad_norm": float(norm)})
        if step == 0 or (step+1) % 20 == 0:
            print(f"{args.model} step {step+1}/{args.steps}: loss={float(loss.detach()):.5f}", flush=True)
            save_json(history, args.output/"history.json")
    final = evaluate(model, loader, device, precision, args.output/"training_subset_predictions",
                     save_predictions=True, progress=False)
    result = {**metadata, "elapsed_seconds": time.perf_counter()-started,
              "initial": initial["overall"], "final": final["overall"],
              "initial_loss": initial["resized_validation_loss"],
              "final_loss": final["resized_validation_loss"],
              "finite_optimization": True,
              "loss_decreased": final["resized_validation_loss"] < initial["resized_validation_loss"]}
    save_json(history, args.output/"history.json")
    save_json(result, args.output/"result.json")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result["loss_decreased"]:
        raise SystemExit("Real-image optimization failed to reduce the in-sample loss")


if __name__ == "__main__":
    main()

