import json
import subprocess
import sys
from pathlib import Path
import torch
from emipi.profile import ArithmeticCounter, einsum_cost, profile_model
from emipi.runtime import save_checkpoint, load_checkpoint
from emipi.engine import lr_at_epoch
from tools.make_synthetic import make_synthetic

PROJECT = Path(__file__).resolve().parents[1]


def test_safe_checkpoint_roundtrip(tmp_path):
    x = {"model": {"a": torch.randn(2, 3)}, "config": {"geometry": "elastic", "many_body": True},
         "optimizer": {"state": {}, "param_groups": [{"lr": .001}]}, "torch_rng": torch.get_rng_state()}
    save_checkpoint(x, tmp_path/"test.pt")
    restored = load_checkpoint(tmp_path/"test.pt")
    torch.testing.assert_close(x["model"]["a"], restored["model"]["a"])


def test_convolution_counter_and_schedule():
    layer = torch.nn.Conv2d(3, 8, 3, padding=1, bias=False)
    counter = ArithmeticCounter()
    with counter:
        layer(torch.zeros(1, 3, 16, 16))
    assert counter.categories["conv_matmul"] == 2*16*16*8*3*3*3
    assert lr_at_epoch(0, 10, .001, .00001, 2) == .0005
    assert abs(lr_at_epoch(9, 10, .001, .00001, 2)-.00001) < 1e-12


def test_composite_arithmetic_in_inference_mode():
    layer = torch.nn.Conv2d(3, 8, 3, padding=1, bias=False)
    counter = ArithmeticCounter()
    with torch.inference_mode(), counter:
        layer(torch.zeros(1, 3, 16, 16))
    assert counter.categories["conv_matmul"] == 2*16*16*8*3*3*3
    assert not counter.unknown
    a, b = torch.zeros(2, 9, 4), torch.zeros(2, 9, 3)
    assert einsum_cost("...kr,...kc->...rc", [a, b], 2*4*3) == 2*2*4*3*9
    from emipi.model import EMIPINet
    report = profile_model(EMIPINet(width=16, port_channels=16, blocks=2), 32,
                           torch.device("cpu"), "fp32", warmup=0, repeats=1)
    assert report["conv_matmul_GMACs"] > 0
    assert report["estimated_GFLOPs"] > 2*report["conv_matmul_GMACs"]
    assert report["counting_coverage_complete_for_this_trace"], report["unaccounted_operator_calls"]


def test_cli_train_resume_and_predict(tmp_path):
    data = tmp_path/"data"
    make_synthetic(data, count=8, size=32)
    config = {"image_size": 32, "model": {"width": 16, "port_channels": 16, "blocks": 2},
              "training": {"epochs": 2, "batch_size": 2, "eval_batch_size": 2, "warmup_epochs": 0, "threads": 2},
              "profiling": {"after_training": False}}
    path = tmp_path/"config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    run_a, run_b = tmp_path/"continuous", tmp_path/"续训结果"
    def cli(*args):
        result = subprocess.run([sys.executable, str(PROJECT/"main.py"), *map(str, args)],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=tmp_path, timeout=240)
        assert result.returncode == 0, result.stdout+result.stderr
    base = ["--config", path, "--data-root", data, "--device", "cpu"]
    cli(*base, "--output", run_a)
    cli(*base, "--output", run_b, "--max-epochs-this-run", "1")
    assert not (run_b/"heldout_test").exists()
    cli("--resume", run_b/"last.pt", "--data-root", data, "--device", "cpu")
    a, b = load_checkpoint(run_a/"last.pt"), load_checkpoint(run_b/"last.pt")
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    assert len(b["history"]) == 2
    metrics = json.loads((run_b/"heldout_test/metrics.json").read_text())
    assert metrics["overall"]["count"] > 0
    predictions = tmp_path/"prediction"
    cli("--mode", "predict", "--checkpoint", run_b/"best.pt", "--input", data/"images", "--device", "cpu", "--output", predictions)
    assert len(list((predictions/"masks").glob("*.png"))) == 8
