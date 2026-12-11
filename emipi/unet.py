"""Five-level U-Net with geometry-aware skip connections."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .kernel import ManyBodyKernel, lattice


def norm(c):
    return nn.GroupNorm(math.gcd(8, c), c)


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         norm(cout), nn.SiLU())


class StaticBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(conv(channels, channels), conv(channels, channels))

    def forward(self, x):
        return x + self.net(x)


class GeometryBlock(nn.Module):
    def __init__(self, channels, options, dynamic=True):
        super().__init__()
        self.groups = options["groups"]
        self.dynamic = ManyBodyKernel(channels, **options) if dynamic else None
        self.norm1, self.norm2 = norm(channels), norm(channels)
        self.static = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), .1)) if dynamic else None
        self.ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), .1))
        self.ffn = nn.Sequential(nn.Conv2d(channels, channels*2, 1), nn.SiLU(),
                                 nn.Conv2d(channels*2, channels, 1))
        if not dynamic:
            self.register_buffer("reference", lattice()[0])

    def forward(self, x, return_geometry=False):
        features = self.norm1(x)
        coords = None
        if self.dynamic is None:
            x = x + self.static(features)
            if return_geometry:
                batch, _, height, width = x.shape
                coords = self.reference.float().expand(batch, self.groups, height, width, 9, 2)
        else:
            if return_geometry:
                response, coords = self.dynamic(features, return_geometry=True)
            else:
                response = self.dynamic(features)
            x = x + self.static(features) + self.scale.tanh() * response

        x = x + self.ffn_scale.tanh() * self.ffn(self.norm2(x))
        if return_geometry:
            return x, coords
        return x


def sample_grouped(values, q):
    """Sample projected channels at exactly the cached encoder coordinates."""
    batch, channels, height, width = values.shape
    groups = q.shape[1]
    if q.shape != (batch, groups, height, width, 9, 2) or channels % groups:
        raise ValueError("GCRA sampling shape/group mismatch")
    rows = torch.arange(height, device=values.device, dtype=torch.float32)
    cols = torch.arange(width, device=values.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    centers = torch.stack((xx, yy), -1)[None, None, :, :, None]
    grid = 2 * (centers + q.float() + .5) / values.new_tensor([width, height]) - 1
    per_group = channels // groups
    sampled = F.grid_sample(
        values.reshape(batch * groups, per_group, height, width),
        grid.reshape(batch * groups, height, width * 9, 2),
        mode="bilinear", padding_mode="border", align_corners=False,
    )
    return sampled.reshape(batch, groups, per_group, height, width, 9).permute(0, 1, 3, 4, 5, 2)


class GCRA(nn.Module):
    def __init__(self, shallow_channels, deep_channels, groups=4, embedding=4):
        super().__init__()
        if shallow_channels % groups or deep_channels % groups:
            raise ValueError("GCRA channels must be divisible by groups")
        self.groups = groups
        channels = groups * embedding
        self.shallow = nn.Conv2d(shallow_channels, channels, 1, groups=groups, bias=False)
        self.deep = nn.Conv2d(deep_channels, channels, 1, groups=groups, bias=False)
        self.mlp = nn.Sequential(nn.Linear(26, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.normal_(self.mlp[-1].weight, std=.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def gain(self, shallow, deep, q):
        # Project coarse features before upsampling to reduce pointwise work.
        shallow_proj = self.shallow(shallow)
        deep_proj = F.interpolate(self.deep(deep), shallow.shape[-2:],
                                  mode="bilinear", align_corners=False)
        with torch.autocast(shallow.device.type, enabled=False):
            shallow_samples = sample_grouped(shallow_proj.float(), q)
            deep_samples = sample_grouped(deep_proj.float(), q)
            # Compare each sampled point to the center, then drop the center itself.
            shallow_dist = (shallow_samples - shallow_samples[..., 4:5, :]).square().mean(-1)
            deep_dist = (deep_samples - deep_samples[..., 4:5, :]).square().mean(-1)
            shallow_dist = torch.cat((shallow_dist[..., :4], shallow_dist[..., 5:]), -1)
            deep_dist = torch.cat((deep_dist[..., :4], deep_dist[..., 5:]), -1)
            shallow_mean = shallow_dist.mean(-1, keepdim=True)
            deep_mean = deep_dist.mean(-1, keepdim=True)
            shallow_rel = shallow_dist / (shallow_mean + 1e-4)
            deep_rel = deep_dist / (deep_mean + 1e-4)
            descriptor = torch.cat((shallow_rel, deep_rel, (shallow_rel - deep_rel).abs(),
                                    torch.log1p(shallow_mean), torch.log1p(deep_mean)), -1)
            return 1 + .5 * self.mlp(descriptor).squeeze(-1).tanh()

    def forward(self, shallow, deep, q):
        gain = self.gain(shallow, deep, q)
        batch, channels, height, width = shallow.shape
        with torch.autocast(shallow.device.type, enabled=False):
            grouped = shallow.float().reshape(batch, self.groups, channels // self.groups, height, width)
            weighted = grouped * gain[:, :, None]
        return weighted.reshape_as(shallow).to(shallow.dtype)


class Decode(nn.Module):
    def __init__(self, deep, shallow, options, dynamic=True, geometric=True):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(deep+shallow, shallow, 1, bias=False),
                                  norm(shallow), nn.SiLU())
        self.block = GeometryBlock(shallow, options, dynamic) if geometric else StaticBlock(shallow)

    def forward(self, deep, skip):
        deep = F.interpolate(deep, skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(self.fuse(torch.cat((deep, skip), 1)))


class EMIPIUNet(nn.Module):
    def __init__(self, width=48, groups=4, rank=2, geometry="elastic", steps=2,
                 max_offset=.75, area=True, many_body=True, shared_geometry=True,
                 gcra=True, dynamic=True, detach_skip_geometry=False):
        super().__init__()
        if width < 16 or width % 16 or groups < 1:
            raise ValueError("width must be a multiple of 16 >=16; groups must be positive")
        widths = [width//2, width, width*2, width*4, int(math.ceil(width*16/3/8))*8]
        if any(c % groups for c in widths):
            raise ValueError("Every stage width must be divisible by kernel groups")
        self.widths = tuple(widths)
        self.use_gcra = bool(gcra)
        self.detach_skip_geometry = bool(detach_skip_geometry)
        options = dict(groups=groups, rank=rank, geometry=geometry, steps=steps,
                       max_offset=max_offset, area=area, many_body=many_body,
                       shared_geometry=shared_geometry)
        self.stem = conv(3, widths[0], 2)
        self.first = nn.Sequential(StaticBlock(widths[0]), StaticBlock(widths[0]))
        self.down = nn.ModuleList(conv(a, b, 2) for a, b in zip(widths, widths[1:]))
        self.encoder = nn.ModuleList(nn.ModuleList(
            GeometryBlock(c, options, dynamic) for _ in range(depth))
            for c, depth in zip(widths[1:], (1, 2, 2, 1)))
        c = widths[-1]
        self.bottleneck = nn.Sequential(norm(c), nn.Conv2d(c, c, 7, padding=3, groups=c),
                                         nn.SiLU(), nn.Conv2d(c, c, 1))
        self.attention = nn.ModuleDict({
            str(i): GCRA(widths[i], widths[i+1], groups) for i in (1, 2, 3)
        }) if gcra else nn.ModuleDict()
        self.decoder = nn.ModuleList(Decode(widths[i+1], widths[i], options, dynamic,
                                            geometric=i > 0) for i in (3, 2, 1, 0))
        self.head = nn.Sequential(StaticBlock(widths[0]), nn.Conv2d(widths[0], 1, 1))

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected RGB input [B,3,H,W]")
        if min(image.shape[-2:]) < 32:
            raise ValueError("EMIPIUNet requires both spatial dimensions >=32")
        image_size = image.shape[-2:]
        x = self.first(self.stem(image))
        skips = [x]
        skip_coords = {}
        for level, (down, stage) in enumerate(zip(self.down, self.encoder), start=1):
            x = down(x)
            for index, block in enumerate(stage):
                # GCRA uses the final block's coordinates at levels 1 through 3.
                save_coords = self.use_gcra and level < 4 and index == len(stage) - 1
                if not save_coords:
                    x = block(x)
                    continue
                x, coords = block(x, return_geometry=True)
                if self.detach_skip_geometry:
                    coords = coords.detach()
                skip_coords[level] = coords
            skips.append(x)

        x = x + self.bottleneck(x)
        for level, decoder in zip((3, 2, 1, 0), self.decoder):
            skip = skips[level]
            if self.use_gcra and level > 0:
                skip = self.attention[str(level)](skip, x, skip_coords[level])
            x = decoder(x, skip)
        x = F.interpolate(x, size=image_size, mode="bilinear", align_corners=False)
        return self.head(x)

