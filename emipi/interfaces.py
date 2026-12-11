"""Fine content remains resident; eight oriented interfaces communicate in a tree.

This is a learned finite-depth interface network, NOT an exact Schur/PDE solver.
Slots: north-left/right, east-top/bottom, south-left/right, west-top/bottom.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def split_patches(x, tile):
    b, c, h, w = x.shape
    hp, wp = math.ceil(h/tile), math.ceil(w/tile)
    padded = F.pad(x, (0, wp*tile-w, 0, hp*tile-h))
    patches = padded.reshape(b, c, hp, tile, wp, tile).permute(0, 2, 4, 3, 5, 1)
    valid = F.pad(torch.ones(1, 1, h, w, device=x.device), (0, wp*tile-w, 0, hp*tile-h))
    valid = valid.reshape(1, 1, hp, tile, wp, tile).permute(0, 2, 4, 3, 5, 1)
    return patches.reshape(b, hp, wp, tile*tile, c), valid.reshape(1, hp, wp, tile*tile).bool()


class InterfaceExchange(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.edge = nn.Sequential(nn.Linear(3*channels, channels), nn.GELU(), nn.Linear(channels, channels))
        self.region = nn.Sequential(nn.Linear(8*channels, 2*channels), nn.GELU(), nn.Linear(2*channels, 8*channels))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, p):
        b, h, w, _, c = p.shape
        z = self.norm(p)
        yy = torch.arange(h, device=p.device)[None, :, None, None, None]
        xx = torch.arange(w, device=p.device)[None, None, :, None, None]
        incoming = torch.cat((torch.roll(z[..., 4:6, :], 1, 1)*(yy > 0),
                              torch.roll(z[..., 6:8, :], -1, 2)*(xx < w-1),
                              torch.roll(z[..., 0:2, :], -1, 1)*(yy < h-1),
                              torch.roll(z[..., 2:4, :], 1, 2)*(xx > 0)), -2)
        message = self.edge(torch.cat((z, incoming, incoming-z), -1))
        region = self.region(z.reshape(b, h, w, 8*c)).reshape_as(p)
        return p + self.scale.tanh()*(message+region)


class InterfacePyramid(nn.Module):
    def __init__(self, channels, port_channels=48, tile=4, levels=4):
        super().__init__()
        if tile < 2 or levels < 1 or port_channels < 4 or port_channels % 4:
            raise ValueError("tile>=2, levels>=1 and port_channels divisible by 4 required")
        self.tile, self.levels, self.dim = tile, levels, port_channels
        self.keys = nn.Linear(channels, port_channels)
        self.values = nn.Linear(channels, port_channels)
        self.queries = nn.Parameter(torch.randn(8, port_channels)*0.02)
        self.position = nn.Linear(2, port_channels)
        self.exchange = InterfaceExchange(port_channels)  # shared over scales
        self.summary = nn.Linear(port_channels, port_channels)
        self.norm = nn.LayerNorm(port_channels)
        self.qkv = nn.Linear(port_channels, 3*port_channels)
        self.global_out = nn.Linear(port_channels, port_channels)
        self.down = nn.Sequential(nn.Linear(2*port_channels, port_channels), nn.GELU(),
                                  nn.Linear(port_channels, port_channels))
        self.read_query = nn.Linear(channels, port_channels)
        self.read_out = nn.Linear(port_channels, channels)
        axis = torch.linspace(-1, 1, tile)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        xy = torch.stack((xx.flatten(), yy.flatten()), -1)
        ports = torch.tensor([[-.5, -1], [.5, -1], [1, -.5], [1, .5],
                              [-.5, 1], [.5, 1], [-1, -.5], [-1, .5]])
        self.register_buffer("spatial_bias", -(ports[:, None]-xy[None]).square().sum(-1))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def coarsen(self, p):
        b, h, w, _, c = p.shape
        # Zero-pad only missing children. Masked mean keeps padding out of summaries.
        padded = F.pad(p.permute(0, 3, 4, 1, 2), (0, w % 2, 0, h % 2))
        hp, wp = (h+1)//2, (w+1)//2
        child = padded.reshape(b, 8, c, hp, 2, wp, 2).permute(0, 3, 5, 4, 6, 1, 2)
        tl, tr, bl, br = child[:, :, :, 0, 0], child[:, :, :, 0, 1], child[:, :, :, 1, 0], child[:, :, :, 1, 1]
        # Ragged edge: missing children do not create a fictitious exterior.
        # Reuse the last valid half-edge slot, while the interior mean below still
        # counts ONLY actual children. This is not a zero-padded physical domain.
        rows = torch.arange(hp, device=p.device)*2
        cols = torch.arange(wp, device=p.device)*2
        tl = p.index_select(1, rows).index_select(2, cols)
        tr = p.index_select(1, rows).index_select(2, (cols+1).clamp_max(w-1))
        bl = p.index_select(1, (rows+1).clamp_max(h-1)).index_select(2, cols)
        br = p.index_select(1, (rows+1).clamp_max(h-1)).index_select(2, (cols+1).clamp_max(w-1))
        # Parent exterior: preserve direction and the two half-edge positions.
        exterior = torch.stack((tl[..., :2, :].mean(-2), tr[..., :2, :].mean(-2),
                                tr[..., 2:4, :].mean(-2), br[..., 2:4, :].mean(-2),
                                bl[..., 4:6, :].mean(-2), br[..., 4:6, :].mean(-2),
                                tl[..., 6:8, :].mean(-2), bl[..., 6:8, :].mean(-2)), -2)
        mask = F.pad(torch.ones(h, w, device=p.device), (0, w % 2, 0, h % 2))
        count = mask.reshape(hp, 2, wp, 2).sum((1, 3)).clamp_min(1)
        summary = child.sum((3, 4, 5))/(count[None, :, :, None]*8)
        return exterior + 0.1*self.summary(summary)[..., None, :]

    def global_exchange(self, p):
        b, h, w, _, c = p.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=p.device),
                                torch.linspace(-1, 1, w, device=p.device), indexing="ij")
        xy = torch.stack((xx, yy), -1).to(p.dtype)
        z = self.norm(p+self.position(xy)[None, :, :, None]+self.queries)
        z = z.reshape(b, h*w*8, c)
        q, k, v = self.qkv(z).reshape(b, -1, 3, 4, c//4).permute(2, 0, 3, 1, 4).unbind(0)
        # Explicit matmul keeps accounting transparent; the coarsest graph is small.
        attn = ((q @ k.transpose(-2, -1))/math.sqrt(c//4)).float().softmax(-1).to(v.dtype)
        out = (attn @ v).transpose(1, 2).reshape(b, h*w*8, c)
        return p + 0.1*self.global_out(out).reshape_as(p)

    def forward(self, x):
        patches, valid = split_patches(x, self.tile)
        k, v = self.keys(patches), self.values(patches)
        logits = torch.einsum("pc,bhwtc->bhwpt", self.queries, k)/math.sqrt(self.dim)
        logits = logits.float()+self.spatial_bias
        logits = logits.masked_fill(~valid[..., None, :], -1e4)
        ports = logits.softmax(-1).to(v.dtype) @ v
        levels = []
        for level in range(self.levels):
            ports = self.exchange(ports)
            levels.append(ports)
            if max(ports.shape[1:3]) <= 3 or level == self.levels-1:
                break
            ports = self.coarsen(ports)
        ports = self.global_exchange(ports)
        for child in reversed(levels[:-1]):
            parent = ports.repeat_interleave(2, 1).repeat_interleave(2, 2)
            parent = parent[:, :child.shape[1], :child.shape[2]]
            ports = self.exchange(child + 0.1*self.down(torch.cat((child, parent), -1)))
        q = self.read_query(patches)
        scores = (q @ ports.transpose(-2, -1))/math.sqrt(self.dim)
        scores = scores.float()+self.spatial_bias.T
        message = scores.softmax(-1).to(ports.dtype) @ ports
        content = self.read_out(message)
        b, hp, wp, _, c = content.shape
        t = self.tile
        content = content.reshape(b, hp, wp, t, t, c).permute(0, 5, 1, 3, 2, 4)
        content = content.reshape(b, c, hp*t, wp*t)[..., :x.shape[-2], :x.shape[-1]]
        return x + self.scale.tanh()*content
