import torch
from emipi.interfaces import InterfacePyramid, split_patches


def test_partial_patch_mask():
    x = torch.randn(2, 16, 9, 11)
    patches, valid = split_patches(x, 4)
    assert patches.shape == (2, 3, 3, 16, 16)
    assert valid.sum() == 9*11
    assert valid[0, -1, -1].sum() == 3


def test_coarse_constant_exterior_and_masked_interior():
    network = InterfacePyramid(16, 16)
    torch.nn.init.eye_(network.summary.weight)
    torch.nn.init.zeros_(network.summary.bias)
    p = torch.ones(2, 3, 5, 8, 16)
    parent = network.coarsen(p)
    assert parent.shape == (2, 2, 3, 8, 16)
    torch.testing.assert_close(parent, torch.full_like(parent, 1.1))


def test_odd_regions_and_all_levels_receive_gradients():
    network = InterfacePyramid(16, 16, levels=4)
    x = torch.randn(1, 16, 41, 45, requires_grad=True)
    out = network(x)
    assert out.shape == x.shape
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for name in ("keys", "summary", "qkv", "read_out"):
        assert getattr(network, name).weight.grad.abs().sum() > 0
