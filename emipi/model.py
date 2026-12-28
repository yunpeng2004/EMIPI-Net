import torch
from torch import nn
from torch.nn import functional as F
from .kernel import ManyBodyKernel
from .interfaces import InterfacePyramid


def norm(c):
    return nn.GroupNorm(min(8, c), c)


def conv_block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), norm(cout), nn.SiLU())


class LocalBlock(nn.Module):
    def __init__(self, channels, options):
        super().__init__()
        self.norm1, self.norm2 = norm(channels), norm(channels)
        self.static = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dynamic = ManyBodyKernel(channels, **options)
        self.dynamic_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.ffn = nn.Sequential(nn.Conv2d(channels, 2*channels, 1), nn.SiLU(), nn.Conv2d(2*channels, channels, 1))
        self.ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.static(z) + self.dynamic_scale.tanh()*self.dynamic(z)
        return x + self.ffn_scale.tanh()*self.ffn(self.norm2(x))


class EMIPINet(nn.Module):
    def __init__(self, width=48, port_channels=48, groups=4, rank=2, blocks=3,
                 geometry="elastic", steps=2, max_offset=0.75, area=True,
                 many_body=True, shared_geometry=True, interfaces=True, tile=4, levels=4,
                 diffusion_weight=0., diffusion_beta=2.):
        super().__init__()
        half = width//2
        self.stem = conv_block(3, half, 2)
        self.to_fine = conv_block(half, width, 2)
        opts = dict(groups=groups, rank=rank, geometry=geometry, steps=steps, max_offset=max_offset,
                    area=area, many_body=many_body, shared_geometry=shared_geometry,
                    diffusion_weight=diffusion_weight, diffusion_beta=diffusion_beta)
        self.before = nn.Sequential(*(LocalBlock(width, opts) for _ in range(blocks-1)))
        self.communication = InterfacePyramid(width, port_channels, tile, levels) if interfaces else nn.Identity()
        self.after = LocalBlock(width, opts)
        self.half_projection = nn.Conv2d(width, half, 1)
        self.readout = nn.Sequential(conv_block(half, half), nn.Conv2d(half, 1, 1))

    def forward(self, image):
        size = image.shape[-2:]
        half = self.stem(image)
        fine = self.after(self.communication(self.before(self.to_fine(half))))
        read = F.interpolate(self.half_projection(fine), size=half.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.readout(read+half)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def build_model(options):
    """Old checkpoints without architecture keep their original v1 computation."""
    options = dict(options)
    architecture = options.pop("architecture", "legacy")
    new_keys = ("gcra", "dynamic", "detach_skip_geometry")
    from .unet import EMIPIUNet
    builders = {"legacy": EMIPINet, "unet": EMIPIUNet}
    unused = new_keys if architecture == "legacy" else ("port_channels", "blocks", "interfaces", "tile", "levels")
    for key in unused:
        options.pop(key, None)
    return builders[architecture](**options)
