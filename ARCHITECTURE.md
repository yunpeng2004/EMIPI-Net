# EMIPI-Net v2 Recovery: implementation record

This is a new runnable candidate derived from the local v1 source, not a
demonstrated state-of-the-art model. v1 remains available through
model.architecture="legacy".

## What changed

The v1 code kept its principal features at quarter resolution and used one
half-resolution readout skip. That was not the five-level U-Net discussed later.

The current encoder has widths (24,48,96,192,256), at strides (2,4,8,16,32).
Its geometric stages contain (1,2,2,1) GDB blocks. The first level uses static
residual CNN blocks. A depthwise 7x7 bottleneck supplies coarse context.
The decoder upsamples to the actual matching skip shape, concatenates, projects,
and refines at each level. The finest skip and readout remain static CNN blocks.

The original connected nine-site elastic kernel and factored distinct-neighbor
interaction are retained. Its optional return_geometry output exposes the
coordinates already used for its value samples; it does not recompute offsets.

GCRA is used at the three intermediate skips only. Four channel groups each
project to four channels. Both shallow and coarser decoder projections are
sampled with the same cached encoder coordinates. Eight squared center-to-
neighbor relations per stream are mean-normalized with epsilon=1e-4. Their
difference and two log-magnitude summaries form a 26-dimensional descriptor.
A shared 26->8->1 MLP predicts gain 1+0.5*tanh(score), bounded to [0.5,1.5]
in floating-point arithmetic. Coordinates are differentiable by default; the
detached-coordinate control is explicit.

The full default model has 2,352,032 parameters. The three GCRA blocks account
for 4195 parameters. Those numbers are not the previous flat architecture's
0.186M illustrative target. Profile results, including approximation boundaries
and unaccounted operators, are saved separately.

## Controls

- legacy_flat.json: original flat v1 network.
- static_unet.json: same five-level reconstruction scaffold with dynamic
  operators and GCRA disabled. It is a diagnostic scaffold, not a capacity-
  matched proof about kernel novelty.
- no_gcra.json / no_interfaces.json: disable GCRA, retaining the dynamic kernel.
- fixed_geometry_gcra.json: fixed regular-grid sampling throughout.
- detached_gcra.json: retain sampling geometry but stop the skip-attention
  gradient to it.
- Existing kernel controls retain their meanings.

## Numerical and scientific boundaries

Only images enter the model. No masks, GT contours or target-domain labels
are fed into inference. Coordinates, sampled products, GCRA descriptors, and
losses use FP32 under autocast. Convolution may use BF16/FP16. GradScaler is
used for FP16; clipping and nonfinite checks remain active.

A one-batch/8-image fit diagnoses optimization, not generalization. Pilot
validation uses one seed and six completed epochs of a fixed 12-epoch
schedule; it is not a final benchmark. The 61 held-out test images are not
evaluated in the bounded pilots. The local automatic split cannot detect
unknown same-video or same-patient near-duplicates. A verified external manifest
and long-run multi-seed experiments remain necessary before research claims.

