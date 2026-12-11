import csv
import math
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data import PolypDataset, collate, load_mask
from .losses import segmentation_loss
from .ema import ModelEMA
from .metrics import binary_metrics, summarize
from .runtime import autocast, save_json, save_checkpoint, load_checkpoint


def make_loader(dataset, batch_size, workers, device, shuffle=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda", persistent_workers=False, drop_last=False,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def save_prediction(prob, image_path, output, identifier, overlay=False):
    # IDs come from validated image relative paths. Never overwrite source images.
    destination = Path(output)/"masks"/(identifier+".png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((prob >= .5).astype(np.uint8)*255).save(destination)
    probability_path = Path(output)/"probabilities"/(identifier+".png")
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(prob, 0, 1)*65535).astype(np.uint16)).save(probability_path)
    if overlay:
        with Image.open(image_path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.float32)
        pred = prob >= .5
        rgb[pred] = .6*rgb[pred] + .4*np.array([0, 255, 80])
        out = Path(output)/"overlays"/(identifier+".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(out)


@torch.inference_mode()
def evaluate(model, loader, device, precision, output=None, save_predictions=False, progress=True):
    model.eval()
    rows = []
    loss_sum, count = 0., 0
    for batch in tqdm(loader, desc="Evaluate", leave=False, disable=not progress):
        image, target = batch["image"].to(device, non_blocking=True), batch["mask"].to(device, non_blocking=True)
        with autocast(device, precision):
            logits = model(image)
            loss = segmentation_loss(logits, target)
        loss_sum += float(loss)*len(image)
        count += len(image)
        probabilities = logits.float().sigmoid()
        for j, identifier in enumerate(batch["id"]):
            native_target = load_mask(batch["mask_path"][j])
            probability = F.interpolate(probabilities[j:j+1], size=native_target.shape,
                                        mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            rows.append({"id": identifier, "dataset": batch["dataset"][j], **binary_metrics(probability, native_target)})
            if save_predictions and output:
                save_prediction(probability, batch["image_path"][j], output, identifier, overlay=len(rows) <= 20)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    result = {"overall": summarize(rows), "per_dataset": {k: summarize(v) for k, v in grouped.items()},
              "resized_validation_loss": loss_sum/count,
              "metric_protocol": "native-size probabilities; threshold=0.5; per-image macro mean; "
                                 "HD95 pooled bidirectional 4-connected boundaries in pixels; empty mismatch=diagonal"}
    if output:
        Path(output).mkdir(parents=True, exist_ok=True)
        save_json(result, Path(output)/"metrics.json")
        with open(Path(output)/"per_image.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


def lr_at_epoch(epoch, epochs, base, minimum, warmup):
    if epoch < warmup:
        return base*(epoch+1)/max(1, warmup)
    progress = (epoch-warmup)/max(1, epochs-warmup-1)
    return minimum + .5*(base-minimum)*(1+math.cos(math.pi*min(1., progress)))


def train(model, root, records, audit, config, run_dir, device, precision, code_hash,
          resume=None, max_epochs_this_run=None, initialization=None):
    options = config["training"]
    train_set = PolypDataset(root, [r for r in records if r["split"] == "train"], config["image_size"], True,
                            config["seed"], spatial_augment=options.get("spatial_augmentation", False))
    val_set = PolypDataset(root, [r for r in records if r["split"] == "val"], config["image_size"])
    val_loader = make_loader(val_set, options["eval_batch_size"], options["workers"], device)
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim > 1 and not name.endswith("bias"):
            decay.append(param)
        else:
            no_decay.append(param)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": options["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.}], lr=options["lr"], eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_epoch, best_dice, best_epoch, history = 0, -1., -1, []
    checkpoint = None
    if resume:
        checkpoint = load_checkpoint(resume)
        if checkpoint["data_fingerprint"] != audit["data_fingerprint"]:
            raise ValueError("Data/split fingerprint changed; do not resume this run")
        if checkpoint["source_sha256"] != code_hash:
            raise ValueError("Model/training source changed. Start a new run instead of silently resuming.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best_dice, best_epoch = checkpoint["epoch"]+1, checkpoint["best_dice"], checkpoint["best_epoch"]
        history = checkpoint["history"]
        initialization = checkpoint.get("initialization")
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint.get("cuda_rng"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    ema = ModelEMA(model, options["ema_decay"]) if options.get("ema_decay", 0.) else None
    if checkpoint and ema:
        if "ema" not in checkpoint:
            raise ValueError("EMA state missing on resume")
        ema.load_state_dict(checkpoint["ema"])
    run_dir = Path(run_dir)

    def state_for(epoch, selected=False):
        state = {
            "format_version": 2,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": config,
            "precision": precision,
            "best_dice": best_dice,
            "best_epoch": best_epoch,
            "history": history,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "data_fingerprint": audit["data_fingerprint"],
            "source_sha256": code_hash,
            "training_image_hashes": [record["image_sha256"] for record in records if record["split"] == "train"],
            "initialization": initialization,
            "model_weights": "raw",
        }
        if ema:
            state["ema"] = ema.state_dict()
            if selected:
                state["model"], state["model_weights"] = ema.module.state_dict(), "ema"
        return state

    # Keep the warm-start weights if fine-tuning never improves validation Dice.
    if initialization and not resume:
        metrics = evaluate(ema.module if ema else model, val_loader, device, precision)
        best_dice, best_epoch = metrics["overall"]["dice"], 0
        save_json(metrics, run_dir/"initial_validation.json")
        save_json(metrics, run_dir/"best_validation.json")
        save_checkpoint(state_for(-1, selected=True), run_dir/"best.pt")
        print(f"Initial V2 validation Dice={best_dice:.5f}; initialization retained if fine-tuning degrades.")
    epochs = options["epochs"]
    if start_epoch >= epochs:
        print("Training already completed. Existing held-out results are preserved; no test re-evaluation.")
        return False
    end_epoch = min(epochs, start_epoch+max_epochs_this_run) if max_epochs_this_run else epochs
    print(f"Training {len(train_set)} / validation {len(val_set)}; epochs {start_epoch+1}..{end_epoch}; {device} {precision}")
    try:
        for epoch in range(start_epoch, end_epoch):
            model.train()
            train_set.epoch = epoch
            loader = make_loader(train_set, options["batch_size"], options["workers"], device, True, config["seed"]+epoch)
            lr = lr_at_epoch(epoch, epochs, options["lr"], options["min_lr"], options["warmup_epochs"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            loss_sum, samples, skipped = 0., 0, 0
            batches = iter(loader)
            bar = tqdm(total=len(loader), desc=f"Epoch {epoch+1}/{epochs}")
            while True:
                step_batches = list(islice(batches, options["accumulation_steps"]))
                if not step_batches:
                    break
                # Weight each batch by its size, including a shorter last batch.
                total_samples = sum(len(batch["image"]) for batch in step_batches)
                optimizer.zero_grad(set_to_none=True)
                for batch in step_batches:
                    images = batch["image"].to(device, non_blocking=True)
                    masks = batch["mask"].to(device, non_blocking=True)
                    with autocast(device, precision):
                        loss = segmentation_loss(model(images), masks, options.get("boundary_weight", 0.),
                                                 options.get("boundary_kernel", 15))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}; inspect inputs/gradients")
                    batch_size = len(images)
                    scaler.scale(loss * batch_size / total_samples).backward()
                    loss_sum += float(loss.detach()) * batch_size
                    samples += batch_size
                    bar.update(1)
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"])
                if not torch.isfinite(grad_norm) and precision != "fp16":
                    raise FloatingPointError("Non-finite gradients; FP32/BF16 update aborted")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < old_scale:
                    skipped += 1
                elif ema:
                    ema.update(model)
                bar.set_postfix(loss=f"{loss_sum/samples:.4f}", lr=f"{lr:.2g}")
            bar.close()
            if skipped > 5:
                raise FloatingPointError(f"{skipped} FP16 overflow-skipped updates; use bf16/fp32 or lower LR")
            train_seconds = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None
            metrics = evaluate(ema.module if ema else model, val_loader, device, precision)
            score = metrics["overall"]["dice"]
            improved = score > best_dice
            if improved:
                best_dice, best_epoch = score, epoch+1
            row = {"epoch": epoch+1, "lr": lr, "train_loss": loss_sum/samples,
                   "val_loss": metrics["resized_validation_loss"], **{f"val_{k}": v for k, v in metrics["overall"].items()},
                   "train_seconds": train_seconds, "train_peak_MiB": peak, "fp16_skipped_updates": skipped}
            history.append(row)
            if improved:
                save_checkpoint(state_for(epoch, selected=True), run_dir/"best.pt")
                save_json(metrics, run_dir/"best_validation.json")
            save_checkpoint(state_for(epoch), run_dir/"last.pt")
            save_json(history, run_dir/"history.json")
            with open(run_dir/"history.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(f"val Dice={score:.5f} IoU={metrics['overall']['iou']:.5f} HD95={metrics['overall']['hd95_px']:.3f}px; best epoch={best_epoch}")
    except KeyboardInterrupt:
        if (run_dir/"last.pt").exists():
            print("Interrupted. Last COMPLETED epoch is preserved in last.pt; the current partial epoch is not saved.")
        else:
            print("Interrupted before any complete epoch. No resumable checkpoint exists yet; start a new run.")
        return False
    if end_epoch < epochs:
        print("Requested bounded run completed. Resume last.pt to continue; held-out test has NOT been evaluated.")
        return False
    return True
