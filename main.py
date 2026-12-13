import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PROJECT = Path(__file__).resolve().parent


def dependencies():
    missing = [module for module in ("torch", "numpy", "PIL", "scipy", "tqdm") if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(f"Missing dependencies: {', '.join(missing)}. Run python -m pip install -r requirements.txt.")


def merge(base, changes, prefix=""):
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected object for {prefix}{key}")
            result[key] = merge(result[key], value, prefix+key+".")
        else:
            result[key] = value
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
    p.add_argument("--resume", help="Resume training from last.pt")
    p.add_argument("--init-checkpoint", help="Start a run with V2 weights and their saved data split")
    p.add_argument("--checkpoint", help="Checkpoint for evaluation, prediction or profiling")
    p.add_argument("--input", help="Image directory for prediction")
    p.add_argument("--max-epochs-this-run", type=int, help="Limit this run to N epochs of the saved schedule")
    return p


def validate(config):
    training = config["training"]
    if not isinstance(config["image_size"], int) or not 32 <= config["image_size"] <= 1024:
        raise ValueError("image_size must be an integer between 32 and 1024")
    for name in ("epochs", "batch_size", "eval_batch_size", "accumulation_steps", "threads"):
        if not isinstance(training[name], int) or training[name] < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    if (training["workers"] < 0 or training["warmup_epochs"] < 0 or training["lr"] <= 0
            or not 0 <= training["min_lr"] <= training["lr"] or training["grad_clip"] <= 0):
        raise ValueError("Invalid training hyperparameters")
    if config["profiling"]["repeats"] < 1 or config["profiling"]["warmup"] < 0:
        raise ValueError("Invalid profiling repeats/warmup")
    if not 0 <= training.get("ema_decay", 0.) < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    if not 0 <= training.get("boundary_weight", 0.) < float("inf"):
        raise ValueError("boundary_weight must be finite and nonnegative")
    kernel_size = training.get("boundary_kernel", 15)
    if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("boundary_kernel must be positive and odd")


def predict_images(model, input_path, image_size, device, precision, run_dir):
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional as F
    from emipi.data import MEAN, STD, image_files
    from emipi.engine import save_prediction
    from emipi.runtime import autocast

    model.eval()
    input_root = Path(input_path).resolve()
    files = image_files(input_root)
    if not files:
        raise ValueError(f"No supported images in {input_root}")
    seen = set()
    with torch.inference_mode():
        for path in files:
            identifier = path.relative_to(input_root).with_suffix("").as_posix()
            key = identifier.casefold()
            if key in seen:
                raise ValueError(f"Duplicate prediction ID: {identifier}")
            seen.add(key)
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
            if not np.isfinite(probability).all():
                raise FloatingPointError(f"Non-finite prediction for {identifier}")
            save_prediction(probability, path, run_dir, identifier, overlay=True)
    print(f"Saved {len(files)} native-resolution predictions")


def evaluate_external(model, data_root, checkpoint, config, device, precision, run_dir):
    import numpy as np
    from PIL import Image
    from emipi.data import PolypDataset, find_root, load_mask, pair_files
    from emipi.engine import evaluate, make_loader

    root = find_root(PROJECT, data_root)
    records = pair_files(root)
    training_hashes = set(checkpoint.get("training_image_hashes", []))
    for record in records:
        with Image.open(root / record["image"]) as source:
            rgb = np.asarray(source.convert("RGB"))
        image_hash = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        if load_mask(root / record["mask"]).shape != rgb.shape[:2]:
            raise ValueError(f"External image/mask native size mismatch: {record['id']}")
        if image_hash in training_hashes:
            raise ValueError(f"Evaluation image was used for training: {record['id']}")

    dataset = PolypDataset(root, records, config["image_size"])
    training = config["training"]
    loader = make_loader(dataset, training["eval_batch_size"], training["workers"], device)
    result = evaluate(model, loader, device, precision, run_dir / "evaluation", True)
    print(json.dumps(result, indent=2))


def run(args):
    dependencies()
    if args.resume and args.checkpoint:
        raise ValueError("Use either --resume or --checkpoint")
    if args.init_checkpoint and (args.resume or args.checkpoint or args.mode != "train"):
        raise ValueError("--init-checkpoint requires a new training run")
    if args.checkpoint and args.mode not in {"evaluate", "predict", "profile"}:
        raise ValueError("Use --checkpoint for evaluate, predict or profile. Resume training with --resume last.pt.")
    from emipi.data import PolypDataset, find_root, prepare_data, save_manifest
    from emipi.engine import evaluate, make_loader, train
    from emipi.model import build_model
    from emipi.profile import profile_model
    from emipi.runtime import (save_json, load_checkpoint, choose_device, precision_mode, seed_everything,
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
        if args.config or args.epochs or args.batch_size or args.image_size or args.seed is not None:
            raise ValueError("Checkpoint configuration is loaded from the saved run")
        config = checkpoint["config"]
    for name in ("epochs", "batch_size", "workers", "precision"):
        value = getattr(args, name)
        if value is not None:
            config["training"][name] = value
    if args.image_size is not None:
        config["image_size"] = args.image_size
    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        raise ValueError("--max-epochs-this-run must be positive")
    if args.mode == "smoke":
        if checkpoint or args.data_root or args.manifest:
            raise ValueError("Smoke mode generates synthetic data and starts with fresh weights")
        config = merge(config, {"image_size": args.image_size or 64,
                               "model": {"width": 16, "port_channels": 16, "blocks": 2, "levels": 3},
                               "training": {"epochs": args.epochs or 2, "batch_size": 2, "eval_batch_size": 2,
                                            "warmup_epochs": 0, "workers": 0},
                               "profiling": {"warmup": 1, "repeats": 2}})
    validate(config)
    seed_everything(config["seed"], config["training"]["threads"])
    device = choose_device(args.device)
    precision = precision_mode(device, config["training"]["precision"])
    if args.resume and precision != checkpoint["precision"]:
        raise ValueError(f"Checkpoint precision is {checkpoint['precision']}; got {precision}")
    if device.type == "cpu" and args.mode == "train":
        print("Training on CPU. Use --device cuda to train on a compatible GPU.")
    print("EMIPI-Net V2 refinement |", config["model"].get("architecture", "legacy"),
          "|", "V2 weight initialization" if initial else "no external pretrained weights",
          "|", device, precision)
    code_hash = source_hash(PROJECT)
    if args.resume:
        if checkpoint["source_sha256"] != code_hash:
            raise ValueError("Resume with the source version used to save this checkpoint")
        if args.mode != "train" or args.output or args.manifest:
            raise ValueError("Resume in train mode using the saved run directory and split")
        if Path(args.resume).name != "last.pt":
            raise ValueError("--resume requires last.pt")
        run_dir = Path(args.resume).resolve().parent
        manifest = run_dir/"split_manifest.csv"
    else:
        run_dir = new_run(args.mode, args.output)
        manifest = Path(args.manifest).resolve() if args.manifest else None
        if initial and manifest is None:
            manifest = Path(args.init_checkpoint).resolve().parent/"split_manifest.csv"
            if not manifest.is_file():
                raise ValueError("Supply the checkpoint's split_manifest.csv with --manifest")
    print("Outputs:", run_dir)
    if not args.resume:
        save_json(config, run_dir/"config_resolved.json")
        save_json({**environment(device, precision), "source_sha256": code_hash}, run_dir/"environment.json")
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
            if audit["data_fingerprint"] != initial["data_fingerprint"]:
                raise ValueError("Training data or split differs from the initialization checkpoint")
            initialization = {"checkpoint": str(Path(args.init_checkpoint).resolve()),
                              "checkpoint_sha256": hashlib.sha256(Path(args.init_checkpoint).read_bytes()).hexdigest(),
                              "source_epoch": initial["epoch"]+1, "source_sha256": initial["source_sha256"]}
            save_json(initialization, run_dir/"initialization.json")
        if args.resume:
            if audit["data_fingerprint"] != checkpoint["data_fingerprint"]:
                raise ValueError("Training data or split differs from the checkpoint")
            save_json({**environment(device, precision), "source_sha256": code_hash},
                      run_dir/("resume_environment_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".json"))
        else:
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
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    if args.mode == "profile":
        result = profile_model(model, config["image_size"], device, precision,
                               config["profiling"]["warmup"], config["profiling"]["repeats"])
        save_json(result, run_dir/"profile.json")
        print(json.dumps(result, indent=2))
        return
    if args.mode == "predict":
        if not checkpoint or not args.input:
            raise ValueError("predict requires --checkpoint best.pt and --input images_directory")
        predict_images(model, args.input, config["image_size"], device, precision, run_dir)
        return
    if args.mode == "evaluate":
        if not checkpoint or not args.data_root:
            raise ValueError("evaluate requires --checkpoint and --data-root")
        if args.manifest:
            raise ValueError("External evaluation uses all pairs in --data-root")
        evaluate_external(model, args.data_root, checkpoint, config, device, precision, run_dir)
        return
    finished = train(model, root, records, audit, config, run_dir, device, precision, code_hash,
                     resume=args.resume, max_epochs_this_run=args.max_epochs_this_run, initialization=initialization)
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
    run(parser().parse_args())
