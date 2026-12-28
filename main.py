import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PROJECT = Path(__file__).resolve().parent


def merge(base, changes):
    result = copy.deepcopy(base)
    for key, value in changes.items():
        current = result[key]
        result[key] = merge(current, value) if isinstance(current, dict) else value
    return result


def new_run(label, output=None):
    if output:
        path = Path(output).expanduser().resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = PROJECT / "runs" / f"{label}_{timestamp}_{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def parser():
    p = argparse.ArgumentParser(description="Train or evaluate EMIPI-Net.")
    p.add_argument("--mode", choices=["train", "check", "profile", "evaluate", "predict", "smoke"], default="train")
    p.add_argument("--config", help="JSON overrides; default is config.json beside main.py")
    p.add_argument("--data-root", help="Directory containing images/ and masks/")
    p.add_argument("--manifest", help="Explicit CSV with id,split and optional group,dataset")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--image-size", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--output", help="Path for a new run directory")
    checkpoints = p.add_mutually_exclusive_group()
    checkpoints.add_argument("--resume", help="Resume training from last.pt")
    checkpoints.add_argument("--init-checkpoint", help="Start a run with V2 weights and their saved data split")
    checkpoints.add_argument("--checkpoint", help="Checkpoint for evaluation, prediction or profiling")
    p.add_argument("--input", help="Image directory for prediction")
    p.add_argument("--hrc", action="store_true",
                   help="Enable experimental fixed-coordinate HRC with soft connectivity protection")
    p.add_argument("--max-epochs-this-run", type=int, help="Limit this run to N epochs of the saved schedule")
    return p


def parse_args(command):
    args = command.parse_args()
    errors = []
    if args.resume and (args.mode != "train" or args.output or args.manifest or Path(args.resume).name != "last.pt"):
        errors.append("Use --resume last.pt in train mode with the saved output directory and split")
    if args.init_checkpoint and args.mode != "train":
        errors.append("--init-checkpoint is for training")
    if args.checkpoint and args.mode not in {"evaluate", "predict", "profile"}:
        errors.append("--checkpoint is for evaluate, predict and profile modes")
    if args.hrc and args.mode not in {"evaluate", "predict"}:
        errors.append("--hrc is available in evaluate and predict modes")
    if args.mode == "predict" and (not args.checkpoint or not args.input):
        errors.append("predict requires --checkpoint and --input")
    if args.mode == "evaluate" and (not args.checkpoint or not args.data_root or args.manifest):
        errors.append("evaluate takes --checkpoint and --data-root for a separate dataset")
    if args.mode == "smoke" and (args.data_root or args.manifest):
        errors.append("smoke mode generates its own data")
    if args.resume or args.checkpoint:
        overrides = (args.config, args.epochs, args.batch_size, args.image_size, args.seed)
        if any(value is not None for value in overrides):
            errors.append("Checkpoint modes load the saved configuration")
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        errors.append("--max-epochs-this-run must be positive")
    if errors:
        command.error("\n".join(errors))
    return args


def validate(config, command):
    training = config["training"]
    model = config["model"]
    profiling = config["profiling"]
    kernel_size = training.get("boundary_kernel", 15)
    checks = (
        (all(isinstance(training[k], int) and training[k] > 0 for k in ("epochs", "accumulation_steps")),
         "epochs and accumulation_steps must be positive integers"),
        (training["warmup_epochs"] >= 0 and 0 <= training["min_lr"] <= training["lr"] and training["lr"] > 0,
         "Invalid learning-rate schedule"),
        (training["grad_clip"] > 0 and 0 <= training.get("ema_decay", 0.) < 1,
         "grad_clip must be positive and ema_decay must be in [0, 1)"),
        (0 <= training.get("boundary_weight", 0.) < float("inf")
         and isinstance(kernel_size, int) and kernel_size > 0 and kernel_size % 2 == 1,
         "Use a finite nonnegative boundary_weight and a positive odd boundary_kernel"),
        (model.get("geometry", "elastic") in {"elastic", "fixed", "independent"}
         and all(model.get(k, default) > 0 for k, default in (("rank", 2), ("steps", 2), ("max_offset", .75))),
         "Invalid sampling geometry"),
        (0 <= model.get("diffusion_weight", 0.) <= 1.25
         and 0 <= model.get("diffusion_beta", 2.) < float("inf"),
         "Use diffusion_weight in [0, 1.25] and finite nonnegative diffusion_beta"),
        (model.get("diffusion_weight", 0.) == 0 or
         (model.get("geometry", "elastic") == "elastic" and model.get("dynamic", True)),
         "Positive diffusion_weight requires elastic dynamic sampling"),
        (profiling["repeats"] > 0 and profiling["warmup"] >= 0, "Invalid profiling repeats/warmup"),
    )
    errors = [message for valid, message in checks if not valid]
    if errors:
        command.error("\n".join(errors))


def predict_images(model, input_path, image_size, device, precision, run_dir):
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional as F
    from emipi.data import MEAN, STD, image_index
    from emipi.engine import save_prediction
    from emipi.metrics import require_finite
    from emipi.runtime import autocast

    model.eval()
    input_root = Path(input_path).resolve()
    files = image_index(input_root)
    with torch.inference_mode():
        for path in files.values():
            identifier = path.relative_to(input_root).with_suffix("").as_posix()
            with Image.open(path) as source:
                rgb = source.convert("RGB")
                width, height = rgb.size
                resized = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
            pixels = np.array(resized, dtype=np.float32).transpose(2, 0, 1) / 255
            image = torch.from_numpy(pixels)
            with autocast(device, precision):
                logits = model(((image - MEAN) / STD)[None].to(device))

            probability = F.interpolate(logits.float().sigmoid(), (height, width),
                                        mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            require_finite(np.isfinite(probability).all(), f"prediction for {identifier}")
            save_prediction(probability, path, run_dir, identifier, overlay=True)
    print(f"Saved {len(files)} native-resolution predictions")


def evaluate_external(model, data_root, checkpoint, config, device, precision, run_dir):
    from emipi.data import PolypDataset, find_root, prepare_data
    from emipi.engine import evaluate, make_loader

    root = find_root(PROJECT, data_root)
    training_hashes = set(checkpoint.get("training_image_hashes", []))
    records, _ = prepare_data(root, training_hashes=training_hashes)

    dataset = PolypDataset(root, records, config["image_size"])
    training = config["training"]
    loader = make_loader(dataset, training["eval_batch_size"], training["workers"], device)
    result = evaluate(model, loader, device, precision, run_dir / "evaluation", True)
    print(json.dumps(result, indent=2))


def run(args, command):
    from emipi.data import PolypDataset, find_root, prepare_data, save_manifest
    from emipi.engine import evaluate, make_loader, train
    from emipi.model import build_model
    from emipi.profile import profile_model
    from emipi.runtime import (save_json, load_checkpoint, check_checkpoint, choose_device, precision_mode, seed_everything,
                               environment, source_hash)
    with open(PROJECT/"config.json", encoding="utf-8") as f:
        config = json.load(f)
    if args.config:
        with open(args.config, encoding="utf-8-sig") as f:
            config = merge(config, json.load(f))
    checkpoint_path = args.resume or args.checkpoint
    checkpoint = load_checkpoint(checkpoint_path) if checkpoint_path else None
    initial = load_checkpoint(args.init_checkpoint) if args.init_checkpoint else None
    initialization = None
    if checkpoint:
        config = checkpoint["config"]
    for name in ("epochs", "batch_size", "workers", "precision"):
        value = getattr(args, name)
        if value is not None:
            config["training"][name] = value
    if args.image_size is not None:
        config["image_size"] = args.image_size
    if args.seed is not None:
        config["seed"] = args.seed
    if args.mode == "smoke":
        config = merge(config, {"image_size": args.image_size or 64,
                               "model": {"width": 16, "port_channels": 16, "blocks": 2, "levels": 3},
                               "training": {"epochs": args.epochs or 2, "batch_size": 2, "eval_batch_size": 2,
                                            "warmup_epochs": 0, "workers": 0},
                               "profiling": {"warmup": 1, "repeats": 2}})
    validate(config, command)
    seed_everything(config["seed"], config["training"]["threads"])
    device = choose_device(args.device)
    precision = precision_mode(device, config["training"]["precision"])
    if device.type not in {"cpu", "cuda"} or precision not in ({"fp32"} if device.type == "cpu" else {"fp32", "fp16", "bf16"}):
        command.error(f"Unsupported device or precision: {device}, {precision}")
    print("EMIPI-Net V2 refinement |", config["model"].get("architecture", "legacy"),
          "|", "V2 weight initialization" if initial else "no external pretrained weights",
          "|", device, precision)
    code_hash = source_hash(PROJECT)
    if args.resume:
        run_dir = Path(args.resume).resolve().parent
        manifest = run_dir/"split_manifest.csv"
    else:
        run_dir = new_run(args.mode, args.output)
        manifest = Path(args.manifest).resolve() if args.manifest else None
        if initial and manifest is None:
            manifest = Path(args.init_checkpoint).resolve().parent/"split_manifest.csv"
    print("Outputs:", run_dir)
    if not args.resume:
        save_json(config, run_dir/"config_resolved.json")
        save_json({**environment(device, precision), "source_sha256": code_hash,
                   "inference_hrc": "fixed_soft_protection" if args.hrc else "off"},
                  run_dir/"environment.json")
    if args.mode in {"train", "check", "smoke"}:
        if args.mode == "smoke":
            from tools.make_synthetic import make_synthetic
            root = run_dir/"synthetic_data"
            make_synthetic(root, count=12, size=config["image_size"])
        else:
            requested_root = args.data_root
            local_data = any((p/"images").is_dir() and (p/"masks").is_dir()
                             for p in (PROJECT, PROJECT/"data"))
            if not requested_root and not local_data and not args.resume:
                requested_root = config.get("data_root")
            if args.resume and not requested_root:
                with open(run_dir/"data_location.json", encoding="utf-8") as f:
                    requested_root = json.load(f)["data_root"]
            root = find_root(PROJECT, requested_root)
        records, audit = prepare_data(root, config["seed"], **config["data"], manifest=manifest)
        if initial:
            check_checkpoint(initial, data_fingerprint=audit["data_fingerprint"])
            initialization = {"checkpoint": str(Path(args.init_checkpoint).resolve()),
                              "checkpoint_sha256": hashlib.sha256(Path(args.init_checkpoint).read_bytes()).hexdigest(),
                              "source_epoch": initial["epoch"]+1, "source_sha256": initial["source_sha256"]}
            save_json(initialization, run_dir/"initialization.json")
        if not args.resume:
            save_manifest(records, run_dir/"split_manifest.csv")
            save_json(audit, run_dir/"data_audit.json")
            save_json({"data_root": str(root)}, run_dir/"data_location.json")
        print("Data audit:", json.dumps(audit, ensure_ascii=False))
        if not manifest:
            print("Using the automatic split. Pass --manifest for a benchmark split.")
        if args.mode == "check":
            return
    model = build_model(config["model"]).to(device)
    if initial:
        model.load_state_dict(initial["model"], strict=True)
        print("Initialized compatible V2 weights; optimizer/schedule start fresh.")
    if checkpoint and not args.resume:
        model.load_state_dict(checkpoint["model"])
    if args.hrc:
        from emipi.hrc import SoftProtectedHRC
        hrc = SoftProtectedHRC()
        model.register_forward_hook(lambda _module, _inputs, logits: hrc(logits))
        print("HRC enabled | fixed coordinates | soft connectivity protection")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    if args.mode == "profile":
        result = profile_model(model, config["image_size"], device, precision,
                               config["profiling"]["warmup"], config["profiling"]["repeats"])
        save_json(result, run_dir/"profile.json")
        print(json.dumps(result, indent=2))
        return
    if args.mode == "predict":
        predict_images(model, args.input, config["image_size"], device, precision, run_dir)
        return
    if args.mode == "evaluate":
        evaluate_external(model, args.data_root, checkpoint, config, device, precision, run_dir)
        return
    finished = train(model, root, records, audit, config, run_dir, device, precision, code_hash,
                     resume=checkpoint if args.resume else None,
                     max_epochs_this_run=args.max_epochs_this_run, initialization=initialization)
    if not finished:
        return
    best = load_checkpoint(run_dir/"best.pt")
    model.load_state_dict(best["model"])
    test = PolypDataset(root, [r for r in records if r["split"] == "test"], config["image_size"])
    test_loader = make_loader(test, config["training"]["eval_batch_size"], config["training"]["workers"], device)
    result = evaluate(model, test_loader, device, precision, run_dir/"heldout_test", True)
    if config["profiling"]["after_training"]:
        report = profile_model(model, config["image_size"], device, precision,
                               config["profiling"]["warmup"], config["profiling"]["repeats"])
        save_json(report, run_dir/"profile.json")
    summary = {"status": "complete", "best_epoch": best["best_epoch"], "best_val_dice": best["best_dice"],
               "heldout_test": result, "protocol": audit["protocol"],
               "warning": "Synthetic data and automatic splits are for development."}
    save_json(summary, run_dir/"summary.json")
    print("Finished. Best model:", run_dir/"best.pt")
    print("Held-out test:", json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    command = parser()
    run(parse_args(command), command)
