import pytest
import torch
from emipi.kernel import ElasticGeometry, ManyBodyKernel, off_diagonal_interaction, cross2
from emipi.model import EMIPINet
from emipi.losses import segmentation_loss


def test_factorization_matches_explicit_distinct_pairs():
    torch.manual_seed(12)
    z = torch.randn(2, 9, 3, dtype=torch.float64, requires_grad=True)
    u = torch.randn(2, 9, 2, dtype=torch.float64, requires_grad=True)
    v = torch.randn_like(u, requires_grad=True)
    actual = off_diagonal_interaction(z, u, v)
    expected = sum(u[:, i, :, None]*v[:, j, :, None]*z[:, i, None, :]*z[:, j, None, :]
                   for i in range(9) for j in range(9) if i != j)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    ga = torch.autograd.grad(actual.sum(), (z, u, v), retain_graph=True)
    ge = torch.autograd.grad(expected.sum(), (z, u, v))
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)


def test_analytic_material_force_matches_autograd():
    torch.manual_seed(3)
    geometry = ElasticGeometry().double()
    q = (geometry.reference[None]+torch.randn(2, 9, 2, dtype=torch.float64)*.1).requires_grad_()
    stiffness = torch.rand(2, 3, dtype=torch.float64)+.1
    d = torch.einsum("ek,bkd->bed", geometry.incidence, q)
    k = torch.cat((stiffness[:, :1].expand(-1, 12), stiffness[:, 1:2].expand(-1, 4)), -1)
    tri = geometry.triangles
    areas = cross2(q[:, tri[:, 1]]-q[:, tri[:, 0]], q[:, tri[:, 2]]-q[:, tri[:, 0]])/2
    energy = .5*(k*(d.norm(dim=-1)-geometry.rest).square()).sum()
    energy += .5*(stiffness[:, 2:3]*(areas-geometry.rest_area).square()).sum()
    energy += .05*(q-geometry.reference).square().sum()
    expected = torch.autograd.grad(energy, q)[0]
    torch.testing.assert_close(geometry.gradient(q, stiffness), expected, atol=1e-10, rtol=1e-10)


def test_lattice_bounds_center_and_input_gradient():
    geometry = ElasticGeometry(steps=2, max_offset=.75)
    controls = torch.randn(2, 4, 3, 5, 7, requires_grad=True)
    q = geometry(controls)
    assert q.shape == (2, 4, 3, 5, 9, 2)
    assert (q-geometry.reference).abs().max() <= .75001
    assert q[..., 4, :].abs().max() == 0
    q.square().sum().backward()
    assert torch.isfinite(controls.grad).all()
    assert controls.grad[..., :4].abs().sum() > 0
    assert controls.grad[..., 4:].abs().sum() > 0


def test_zero_offset_center_sampling():
    kernel = ManyBodyKernel(16)
    values = torch.randn(2, 16, 5, 7)
    q = kernel.geometry.reference.expand(2, 4, 5, 7, 9, 2)
    samples = kernel.sample(values, q)
    center = samples[..., 4, :].permute(0, 1, 4, 2, 3).reshape_as(values)
    torch.testing.assert_close(center, values, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("shape", [(32, 32), (35, 41), (64, 64), (80, 92)])
def test_full_model_shapes_backward(shape):
    torch.manual_seed(7)
    model = EMIPINet(width=16, port_channels=16, blocks=2)
    x = torch.randn(2, 3, *shape)
    y = (torch.rand(2, 1, *shape) > .7).float()
    logits = model(x)
    assert logits.shape == y.shape
    loss = segmentation_loss(logits, y)
    loss.backward()
    gradients = {n: p.grad for n, p in model.named_parameters()}
    assert all(torch.isfinite(g).all() for g in gradients.values() if g is not None)
    if max(shape) > 48:  # small inputs can bypass all parent-level operations
        assert all(g is not None for g in gradients.values())
    assert gradients["before.0.dynamic.condition.3.weight"].abs().sum() > 0
    assert gradients["before.0.dynamic.geo_weights"].abs().sum() > 0
    assert gradients["communication.queries"].abs().sum() > 0


@pytest.mark.parametrize("options", [{"geometry": "fixed"}, {"geometry": "independent"}, {"area": False},
                                    {"many_body": False}, {"shared_geometry": False}, {"interfaces": False}])
def test_ablation_forward_backward(options):
    model = EMIPINet(width=16, port_channels=16, blocks=2, **options)
    loss = segmentation_loss(model(torch.randn(1, 3, 32, 32)), torch.zeros(1, 1, 32, 32))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_cuda_precision_backward(precision):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported")
    from emipi.runtime import autocast
    device = torch.device("cuda")
    model = EMIPINet(width=16, port_channels=16, blocks=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    x = torch.randn(2, 3, 64, 64, device=device)
    y = (torch.rand(2, 1, 64, 64, device=device) > .5).float()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, precision):
            logits = model(x)
            loss = segmentation_loss(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(optimizer)
        scaler.update()
    assert torch.isfinite(loss)
