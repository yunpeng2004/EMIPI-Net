"""One-batch plumbing check; reports toy loss/Dice, never clinical performance."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from emipi.model import build_model
from emipi.losses import segmentation_loss
from emipi.runtime import seed_everything, choose_device, precision_mode, autocast, save_json, environment


def probe(device, steps=200, precision="auto"):
    seed_everything(4, 2)
    precision = precision_mode(device, precision)
    model = build_model({"architecture": "unet", "width": 16}).to(device)
    yy, xx = torch.meshgrid(torch.arange(48, device=device), torch.arange(48, device=device), indexing="ij")
    target = torch.stack((((xx-20)/10)**2+((yy-22)/12)**2 < 1,
                          ((xx-29)/9)**2+((yy-25)/10)**2 < 1)).float()[:, None]
    image = torch.randn(2, 3, 48, 48, device=device)*.05
    image[:, 1:2] += target
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, precision):
            loss = segmentation_loss(model(image), target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite toy loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        history.append(float(loss.detach()))
        if step % 20 == 0:
            print(f"Toy overfit step={step} loss={history[-1]:.5f}", flush=True)
    model.eval()
    with torch.no_grad(), autocast(device, precision):
        pred = model(image).float().sigmoid() >= .5
    dice = float((2*(pred*target).sum()+1)/(pred.sum()+target.sum()+1))
    result = {**environment(device, precision), "steps": steps, "initial_loss": history[0],
              "final_loss": history[-1], "toy_dice": dice, "passed": dice > .95 and history[-1] < .3*history[0],
              "warning": "Synthetic one-batch optimization check ONLY; no evidence of real polyp accuracy."}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--precision", default="auto")
    p.add_argument("--output", default="overfit_probe.json")
    a = p.parse_args()
    result = probe(choose_device(a.device), a.steps, a.precision)
    save_json(result, a.output)
    print(result)
    if not result["passed"]:
        raise SystemExit("Toy overfit criterion not reached; inspect before training real data")
