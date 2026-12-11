import json
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from torch.nn import functional as F
from emipi.ema import ModelEMA
from emipi.losses import segmentation_loss
from emipi.runtime import load_checkpoint
from tools.make_synthetic import make_synthetic

PROJECT = Path(__file__).resolve().parents[1]


def test_zero_boundary_weight_preserves_v2_loss():
    torch.manual_seed(1)
    logits = torch.randn(2, 1, 12, 16)
    target = (torch.rand_like(logits) > .7).float()
    p = logits.sigmoid()
    dice = (2*(p*target).sum((1, 2, 3))+1)/(p.sum((1, 2, 3))+target.sum((1, 2, 3))+1)
    expected = (F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((1, 2, 3))+1-dice).mean()
    torch.testing.assert_close(segmentation_loss(logits, target), expected, rtol=0, atol=0)


@pytest.mark.parametrize("foreground", [0., 1.])
def test_contour_loss_constant_masks_and_gradients(foreground):
    logits = torch.full((2, 1, 8, 8), -4., requires_grad=True)
    target = torch.full_like(logits, foreground)
    loss = segmentation_loss(logits, target, boundary_weight=3.)
    torch.testing.assert_close(loss, segmentation_loss(logits, target), rtol=1e-6, atol=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_contour_loss_is_finite_and_rejects_bad_options():
    logits = torch.zeros(1, 1, 32, 32, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, 7:18, 8:16] = 1
    segmentation_loss(logits, target, 3., 15).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    for weight, kernel in [(-1., 15), (float("nan"), 15), (3., 0), (3., 4)]:
        with pytest.raises(ValueError):
            segmentation_loss(logits, target, weight, kernel)


def test_ema_warmup_buffers_and_state_roundtrip():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    with torch.no_grad():
        model[0].weight.zero_()
    ema = ModelEMA(model, .99)
    with torch.no_grad():
        model[0].weight.fill_(2.)
        model[1].num_batches_tracked.fill_(7)
    ema.update(model)
    torch.testing.assert_close(ema.module[0].weight, torch.full((2, 2), 18/11))
    assert ema.module[1].num_batches_tracked.item() == 7
    assert not any(p.requires_grad for p in ema.module.parameters())
    restored = ModelEMA(model, .99)
    restored.load_state_dict(ema.state_dict())
    assert restored.updates == 1
    for name, tensor in ema.module.state_dict().items():
        torch.testing.assert_close(tensor, restored.module.state_dict()[name], rtol=0, atol=0)


def test_ema_cli_resume_and_v2_initialization(tmp_path):
    data = tmp_path/"data"
    make_synthetic(data, count=8, size=32)
    cfg = {"image_size": 32, "model": {"width": 16},
           "training": {"epochs": 2, "batch_size": 2, "eval_batch_size": 2, "warmup_epochs": 0,
                        "threads": 2, "ema_decay": .99, "boundary_weight": 3., "spatial_augmentation": True},
           "profiling": {"after_training": False}}
    path = tmp_path/"cfg.json"
    path.write_text(json.dumps(cfg))
    def cli(*args, fail=False):
        run = subprocess.run([sys.executable, str(PROJECT/"main.py"), *map(str, args)], cwd=tmp_path,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        assert (run.returncode != 0) if fail else (run.returncode == 0), run.stdout+run.stderr
        return run
    base = ["--config", path, "--data-root", data, "--device", "cpu"]
    continuous, resumed = tmp_path/"continuous", tmp_path/"resumed"
    cli(*base, "--output", continuous)
    cli(*base, "--output", resumed, "--max-epochs-this-run", 1)
    assert not (resumed/"heldout_test").exists()
    cli("--resume", resumed/"last.pt", "--device", "cpu")
    a, b = load_checkpoint(continuous/"last.pt"), load_checkpoint(resumed/"last.pt")
    assert a["ema"]["updates"] == b["ema"]["updates"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        torch.testing.assert_close(a["ema"]["model"][key], b["ema"]["model"][key], rtol=0, atol=0)
    best = load_checkpoint(continuous/"best.pt")
    assert best["model_weights"] == "ema"
    for key in best["model"]:
        torch.testing.assert_close(best["model"][key], best["ema"]["model"][key], rtol=0, atol=0)
    initialized = tmp_path/"initialized"
    cli(*base, "--output", initialized, "--init-checkpoint", continuous/"best.pt", "--max-epochs-this-run", 1)
    state = load_checkpoint(initialized/"last.pt")
    assert state["epoch"] == 0 and len(state["history"]) == 1
    assert state["initialization"]["checkpoint_sha256"]
    assert (initialized/"initial_validation.json").is_file()
    assert not (initialized/"heldout_test").exists()
    other = tmp_path/"different_data"
    make_synthetic(other, count=9, size=32)
    result = cli("--config", path, "--data-root", other, "--device", "cpu",
                 "--init-checkpoint", continuous/"best.pt", "--output", tmp_path/"rejected", fail=True)
    assert "fingerprint differs" in result.stdout+result.stderr or "Metadata ids" in result.stdout+result.stderr
