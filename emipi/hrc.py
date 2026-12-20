"""Experimental zero-parameter HRC for binary segmentation logits."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SoftProtectedHRC(nn.Module):
    """Suppress small weak regions using fixed-grid background evidence."""

    stride = 8
    max_cells = 12
    max_pixels = 384
    anchor_logit = math.log(3)  # p = 0.75
    bridge_probability = .35
    bridge_logit = math.log(bridge_probability / (1 - bridge_probability))

    def component_labels(self, active):
        h, w = active.shape[-2:]
        labels = torch.arange(1, h * w + 1, device=active.device, dtype=torch.float32).view(1, 1, h, w)
        labels = labels * active
        for _ in range(self.max_cells - 1):
            labels = F.max_pool2d(labels, 3, stride=1, padding=1) * active
        upper = F.max_pool2d(labels, 3, stride=1, padding=1)
        lower = -F.max_pool2d(-torch.where(active, labels, h * w + 1), 3, stride=1, padding=1)
        unresolved = active & ((upper > labels) | (lower < labels))
        return labels.long().flatten(2), unresolved

    def protected_cells(self, region_peak, strong):
        soft = region_peak >= self.bridge_logit
        ids, unresolved = self.component_labels(soft)
        b, _, h, w = soft.shape
        # Keep components connected to a confident core or with unresolved labels.
        seeds = (strong | unresolved).float().flatten(2)
        protected = seeds.new_zeros(b, 1, h * w + 1).scatter_add_(2, ids, seeds)
        return soft & (protected.gather(2, ids).view_as(soft) > 0)

    def forward(self, logits):
        with torch.autocast(logits.device.type, enabled=False):
            return self.refine(logits)

    def refine(self, logits):
        scores = logits.float()
        positive = scores >= 0
        stride = self.stride
        counts = F.avg_pool2d(positive.float(), stride, ceil_mode=True, divisor_override=1)
        active = counts > 0
        region_peak = F.max_pool2d(scores, stride, ceil_mode=True)
        strong = region_peak >= self.anchor_logit
        ids, unresolved = self.component_labels(active)
        b, _, h, w = counts.shape

        def pool_components(values):
            return values.new_zeros(b, 1, h * w + 1).scatter_add_(2, ids, values.float().flatten(2))

        def to_grid(values):
            return values.gather(2, ids).view(b, 1, h, w)

        cells = pool_components(active.float())
        area = pool_components(counts)
        seeds = pool_components(strong.float())
        incomplete = pool_components(unresolved.float())
        largest_anchor = torch.where(seeds > 0, area, 0.).amax(2, keepdim=True)
        protected = pool_components(self.protected_cells(region_peak, strong).float())
        eligible = ((cells > 0) & (cells <= self.max_cells) & (area <= self.max_pixels)
                    & (seeds == 0) & (incomplete == 0) & (protected == 0)
                    & (largest_anchor >= (2 * area).clamp_min(256)))
        suspect = to_grid(eligible) & active

        region = F.avg_pool2d(scores.clamp(-4, 4), stride, ceil_mode=True, count_include_pad=False)
        background_strength = (-region).clamp_min(0)
        background = ~active
        east = (suspect[..., :-1] & background[..., 1:]).float()
        west = (suspect[..., 1:] & background[..., :-1]).float()
        south = (suspect[:, :, :-1] & background[:, :, 1:]).float()
        north = (suspect[:, :, 1:] & background[:, :, :-1]).float()

        def inbound(e, w, s, n):
            return (F.pad(e, (0, 1)) + F.pad(w, (1, 0))
                    + F.pad(s, (0, 0, 0, 1)) + F.pad(n, (0, 0, 1, 0)))

        # The regular 3x3 lattice gives a fixed conductance of 0.5 on every face.
        pressure = inbound(east * .5 * background_strength[..., 1:],
                           west * .5 * background_strength[..., :-1],
                           south * .5 * background_strength[:, :, 1:],
                           north * .5 * background_strength[:, :, :-1])
        faces = inbound(east, west, south, north)
        pressure = pool_components(pressure) / pool_components(faces).clamp_min(1)
        readback = F.interpolate(to_grid(pressure * eligible), scale_factor=stride, mode="nearest")
        readback = readback[..., :scores.shape[-2], :scores.shape[-1]]
        return logits - (.70 * positive * readback).to(logits.dtype)
