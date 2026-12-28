"""Elastic sampling on a nine-point lattice and geometry-conditioned pair interactions."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def lattice():
    y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
    points = torch.stack((x.flatten(), y.flatten()), -1)
    edges = [(i, i + 1) for i in range(9) if i % 3 < 2]
    edges += [(i, i + 3) for i in range(6)]
    edges += [(0, 4), (2, 4), (4, 6), (4, 8)]
    incidence = torch.zeros(len(edges), 9)
    for edge, (start, end) in enumerate(edges):
        incidence[edge, start], incidence[edge, end] = 1, -1
    ring = [0, 1, 2, 5, 8, 7, 6, 3]
    triangles = torch.tensor([[4, ring[i], ring[(i + 1) % 8]] for i in range(8)])
    modes = torch.stack((
        torch.stack((x, x * 0), -1),
        torch.stack((y * 0, y), -1),
        torch.stack((y, x), -1),
        torch.stack((x * y, (x * x - y * y) / 2), -1),
    ))
    return points, incidence, triangles, modes.reshape(4, 9, 2)


def cross2(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def off_diagonal_interaction(z, u, v):
    """Sum ordered pairs of distinct neighbors using factors u and v."""
    left = torch.einsum("...kr,...kc->...rc", u, z)
    right = torch.einsum("...kr,...kc->...rc", v, z)
    # The product includes pairs of each neighbor with itself. Remove those terms.
    self_term = torch.einsum("...kr,...kc->...rc", u*v, z.square())
    return left * right - self_term


def edge_conductance(features, groups, beta):
    b, c, h, w = features.shape
    z = features.reshape(b, groups, c // groups, h, w).permute(0, 1, 3, 4, 2)
    z = F.normalize(z, dim=-1, eps=1e-6)
    wx = torch.exp(-beta * (z[:, :, :, 1:] - z[:, :, :, :-1]).square().sum(-1))
    wy = torch.exp(-beta * (z[:, :, 1:] - z[:, :, :-1]).square().sum(-1))
    return wx, wy


def weighted_diffusion(q, wx, wy):
    fx = wx[..., None, None] * (q[:, :, :, 1:] - q[:, :, :, :-1])
    fy = wy[..., None, None] * (q[:, :, 1:] - q[:, :, :-1])
    zx = torch.zeros_like(q[:, :, :, :1])
    zy = torch.zeros_like(q[:, :, :1])
    return (torch.cat((fx, zx), dim=3) - torch.cat((zx, fx), dim=3)
            + torch.cat((fy, zy), dim=2) - torch.cat((zy, fy), dim=2))


class ElasticGeometry(nn.Module):
    def __init__(self, steps=2, max_offset=0.75, area=True, diffusion_weight=0.):
        super().__init__()
        points, incidence, triangles, modes = lattice()
        self.register_buffer("reference", points)
        self.register_buffer("incidence", incidence)
        self.register_buffer("rest", (incidence @ points).norm(dim=-1))
        self.register_buffer("triangles", triangles)
        self.register_buffer("tri_maps", F.one_hot(triangles, 9).float())
        side_a = points[triangles[:, 1]] - points[triangles[:, 0]]
        side_b = points[triangles[:, 2]] - points[triangles[:, 0]]
        self.register_buffer("rest_area", cross2(side_a, side_b) / 2)
        self.register_buffer("modes", modes)
        mask = torch.ones(9, 1)
        mask[4] = 0
        self.register_buffer("movable", mask)
        self.steps, self.max_offset, self.area = steps, max_offset, area
        if not math.isfinite(diffusion_weight) or not 0 <= diffusion_weight <= 1.25:
            raise ValueError("diffusion_weight must be in [0, 1.25] for the explicit diffusion step")
        self.diffusion_weight = diffusion_weight

    def gradient(self, q, stiffness):
        """Gradient of 1/2 spring + 1/2 area + 0.05 anchor energies."""
        edges = torch.einsum("ek,...kd->...ed", self.incidence, q)
        lengths = edges.square().sum(-1).clamp_min(1e-8).sqrt()
        side_stiffness = stiffness[..., 0:1].expand(*q.shape[:-2], 12)
        diagonal_stiffness = stiffness[..., 1:2].expand(*q.shape[:-2], 4)
        edge_stiffness = torch.cat((side_stiffness, diagonal_stiffness), -1)
        stretch = 1 - self.rest / lengths
        force = edge_stiffness[..., None] * stretch[..., None] * edges
        grad = torch.einsum("ek,...ed->...kd", self.incidence, force)
        if self.area:
            center, point_a, point_b = (q[..., self.triangles[:, i], :] for i in range(3))
            side_a, side_b = point_a - center, point_b - center
            area_error = cross2(side_a, side_b) / 2 - self.rest_area
            grad_a = torch.stack((side_b[..., 1], -side_b[..., 0]), -1) / 2
            grad_b = torch.stack((-side_a[..., 1], side_a[..., 0]), -1) / 2
            area_grad = torch.stack((-grad_a - grad_b, grad_a, grad_b), -2)
            area_force = stiffness[..., 2, None, None, None] * area_error[..., None, None] * area_grad
            grad = grad + torch.einsum("tjk,...tjd->...kd", self.tri_maps, area_force)
        return grad + 0.1 * (q - self.reference)

    def forward(self, controls, conductance=None):
        if self.diffusion_weight and conductance is None:
            raise ValueError("Positive diffusion_weight requires feature conductance")
        drive = torch.einsum("...m,mkd->...kd", 0.8 * controls[..., :4].tanh(), self.modes)
        stiffness = 0.1 + 0.9 * controls[..., 4:7].sigmoid()
        coords = self.reference.expand(*controls.shape[:-1], 9, 2)
        for _ in range(self.steps):
            velocity = drive - self.gradient(coords, stiffness)
            if self.diffusion_weight:
                velocity = velocity + self.diffusion_weight * weighted_diffusion(coords, *conductance)
            candidate = coords + 0.2 * velocity
            shift = self.max_offset * torch.tanh((candidate - self.reference) / self.max_offset)
            coords = self.reference + shift * self.movable
        return coords


class ManyBodyKernel(nn.Module):
    def __init__(self, channels, groups=4, rank=2, geometry="elastic", steps=2,
                 max_offset=0.75, area=True, many_body=True, shared_geometry=True,
                 diffusion_weight=0., diffusion_beta=2.):
        super().__init__()
        self.groups, self.rank, self.geometry_mode = groups, rank, geometry
        self.many_body, self.shared_geometry = many_body, shared_geometry
        self.geom_size = 18 if geometry == "independent" else 7
        self.fields = self.geom_size+9+rank
        hidden = max(16, channels//2)
        self.condition = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                                       nn.Conv2d(channels, hidden, 1), nn.SiLU(),
                                       nn.Conv2d(hidden, groups*self.fields, 1))
        nn.init.normal_(self.condition[-1].weight, std=0.01)
        nn.init.zeros_(self.condition[-1].bias)
        self.value = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GroupNorm(groups, channels))
        if not math.isfinite(diffusion_beta) or diffusion_beta < 0:
            raise ValueError("diffusion_beta must be finite and nonnegative")
        self.diffusion_beta = diffusion_beta
        self.geometry = ElasticGeometry(steps, max_offset, area, diffusion_weight)
        self.geo_weights = nn.Parameter(torch.randn(groups, 5, 1+2*rank)*0.15)
        self.node_weights = nn.Parameter(torch.randn(groups, 9, 2*rank)*0.1)
        self.out = nn.Conv2d(channels, channels, 1)

    def sample(self, values, coordinates):
        batch, channels, height, width = values.shape
        groups = self.groups
        rows = torch.arange(height, device=values.device, dtype=torch.float32)
        cols = torch.arange(width, device=values.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(rows, cols, indexing="ij")
        centers = torch.stack((xx, yy), -1)[None, None, :, :, None, :]
        locations = centers + coordinates
        # align_corners=False: pixel center i maps to 2*(i+0.5)/size-1.
        scale = values.new_tensor([width, height])
        grid = 2 * (locations + 0.5) / scale - 1
        grid = grid.reshape(batch * groups, height, width * 9, 2)
        per_group = channels // groups
        sampled = F.grid_sample(values.reshape(batch * groups, per_group, height, width), grid,
                                mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.reshape(batch, groups, per_group, height, width, 9).permute(0, 1, 3, 4, 5, 2)

    def forward(self, x, return_geometry=False):
        batch, channels, height, width = x.shape
        params = self.condition(x).reshape(batch, self.groups, self.fields, height, width)
        params = params.permute(0, 1, 3, 4, 2)
        values = self.value(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            params, values = params.float(), values.float()
            if self.geometry_mode == "elastic":
                conductance = None
                if self.geometry.diffusion_weight:
                    conductance = edge_conductance(x.float(), self.groups, self.diffusion_beta)
                coords = self.geometry(params[..., :7], conductance)
            elif self.geometry_mode == "independent":
                shift = params[..., :18].reshape(batch, self.groups, height, width, 9, 2).tanh()
                coords = self.geometry.reference + self.geometry.max_offset * shift * self.geometry.movable
            else:
                coords = self.geometry.reference.expand(batch, self.groups, height, width, 9, 2)

            samples = self.sample(values, coords).tanh()
            interaction_coords = coords
            if not self.shared_geometry:
                interaction_coords = self.geometry.reference.expand_as(coords)
            dx, dy = interaction_coords[..., 0], interaction_coords[..., 1]
            basis = torch.stack((dx, dy, dx * dx, dy * dy, dx * dy), -1)
            coeff = torch.einsum("bghwkf,gfo->bghwko", basis, self.geo_weights.float())
            logits = params[..., self.geom_size:self.geom_size + 9] + coeff[..., 0]
            weights = logits.softmax(-1)
            response = (weights[..., None] * samples).sum(-2)

            if self.many_body:
                factors = (coeff[..., 1:] + self.node_weights[None, :, None, None].float()).tanh() / 3
                factors = factors * self.geometry.movable  # Only neighbors contribute to pairs.
                left, right = factors.split(self.rank, -1)
                pair_response = off_diagonal_interaction(samples, left, right)
                gate = params[..., -self.rank:].sigmoid() / self.rank
                response = response + (gate[..., None] * pair_response).sum(-2)
            response = response.permute(0, 1, 4, 2, 3).reshape(batch, channels, height, width)
        result = self.out(response.to(x.dtype))
        if return_geometry:
            return result, coords
        return result
