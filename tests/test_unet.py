import pytest
import torch
from emipi.model import build_model, EMIPINet
from emipi.unet import EMIPIUNet, GCRA, sample_grouped
from emipi.kernel import ManyBodyKernel, lattice
from emipi.losses import segmentation_loss


@pytest.mark.parametrize("shape", [(32, 32), (65, 73), (96, 112)])
def test_unet_reconstructs_odd_shapes_and_receives_all_gradients(shape):
    torch.manual_seed(44)
    model = EMIPIUNet(width=16)
    x = torch.randn(2, 3, *shape)
    y = (torch.rand(2, 1, *shape) > .7).float()
    out = model(x)
    assert out.shape == y.shape
    segmentation_loss(out, y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.encoder[0][-1].dynamic.condition[-1].weight.grad.abs().sum() > 0
    assert model.attention["1"].shallow.weight.grad.abs().sum() > 0
    assert model.attention["1"].deep.weight.grad.abs().sum() > 0


def test_default_attention_budget_is_4195_not_a_whole_network_claim():
    model = EMIPIUNet()
    assert model.widths == (24, 48, 96, 192, 256)
    assert sum(p.numel() for p in model.attention.parameters()) == 4195
    assert len(model.attention) == 3


def test_kernel_coordinate_return_does_not_change_response():
    torch.manual_seed(8)
    kernel = ManyBodyKernel(16)
    x = torch.randn(2, 16, 8, 11)
    response = kernel(x)
    cached_response, q = kernel(x, return_geometry=True)
    torch.testing.assert_close(response, cached_response)
    assert q.shape == (2, 4, 8, 11, 9, 2)
    assert q.requires_grad


def test_gcra_reuses_coordinates_with_finite_coordinate_gradients():
    torch.manual_seed(9)
    attention = GCRA(16, 32)
    shallow, deep = torch.randn(2, 16, 8, 9), torch.randn(2, 32, 4, 5)
    q = (lattice()[0]+torch.randn(2, 4, 8, 9, 9, 2)*.1).requires_grad_()
    gain = attention.gain(shallow, deep, q)
    assert gain.shape == (2, 4, 8, 9)
    assert (gain >= .5).all() and (gain <= 1.5).all()
    attention(shallow, deep, q).square().mean().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0


def test_constant_regions_and_zero_relation_are_finite():
    attention = GCRA(16, 32)
    shallow, deep = torch.zeros(1, 16, 8, 9), torch.zeros(1, 32, 4, 5)
    q = lattice()[0].expand(1, 4, 8, 9, 9, 2)
    assert torch.isfinite(attention.gain(shallow, deep, q)).all()


@pytest.mark.parametrize("options", [
    {"gcra": False}, {"dynamic": False, "gcra": False}, {"dynamic": False},
    {"geometry": "fixed"}, {"many_body": False}, {"shared_geometry": False},
    {"detach_skip_geometry": True}])
def test_unet_ablation_is_executable(options):
    model = EMIPIUNet(width=16, **options)
    out = model(torch.randn(1, 3, 64, 64))
    segmentation_loss(out, torch.zeros_like(out)).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_legacy_factory_and_unknown_architecture():
    assert isinstance(build_model({"width": 16, "port_channels": 16, "blocks": 2}), EMIPINet)
    assert isinstance(build_model({"architecture": "unet", "width": 16}), EMIPIUNet)
    with pytest.raises(ValueError):
        build_model({"architecture": "unknown"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_unet_cuda_amp_forward_backward(precision):
    from emipi.runtime import autocast
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    model = EMIPIUNet(width=16).cuda()
    x, y = torch.randn(2, 3, 64, 64, device="cuda"), torch.zeros(2, 1, 64, 64, device="cuda")
    with autocast(torch.device("cuda"), precision):
        loss = segmentation_loss(model(x), y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

