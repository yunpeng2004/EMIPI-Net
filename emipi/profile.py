"""Transparent arithmetic estimate plus measured uninstrumented latency.

Conv/matmul: multiply-add=2 FLOPs. Nonlinear/reduction/interpolation costs are
explicit approximations. Unknown operators are disclosed, never silently zeroed.
This is not an exact hardware-instruction count or a cross-paper FLOPs guarantee.
"""
import math
import time
from collections import Counter
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .runtime import autocast, environment


def einsum_cost(equation, operands, output_elements):
    """Two-operand einsum MAC count, including broadcast ellipses and sparse-valued dense factors."""
    if len(operands) != 2 or "->" not in equation:
        return None
    left, right = equation.replace(" ", "").split("->")
    specs = left.split(",")
    ellipsis_count = max(t.ndim-len(s.replace("...", "")) for s, t in zip(specs, operands))
    ellipsis = [f"@{i}" for i in range(ellipsis_count)]
    dimensions = {}
    for spec, tensor in zip(specs, operands):
        if "..." in spec:
            prefix, suffix = spec.split("...")
            count = tensor.ndim-len(prefix)-len(suffix)
            labels = list(prefix)+(ellipsis[-count:] if count else [])+list(suffix)
        else:
            labels = list(spec)
        for label, size in zip(labels, tensor.shape):
            dimensions[label] = max(dimensions.get(label, 1), size)
    output_labels = set(right.replace("...", ""))
    if "..." in right:
        output_labels.update(ellipsis)
    reduced = set(dimensions)-output_labels
    return output_elements*(2*math.prod(dimensions[k] for k in reduced) if reduced else 1)


class ArithmeticCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.categories, self.unknown, self.calls = Counter(), Counter(), Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[-1]
        self.calls[name] += 1
        tensor = out[0] if isinstance(out, (tuple, list)) and out else out
        n = tensor.numel() if isinstance(tensor, torch.Tensor) else 0
        if name in {"convolution", "_convolution", "conv2d"}:
            weight = args[1]
            cost = 2*n*math.prod(weight.shape[1:])
            self.categories["conv_matmul"] += cost
            if len(args) > 2 and args[2] is not None:
                self.categories["elementwise"] += n
        elif name == "linear":
            self.categories["conv_matmul"] += 2*n*args[1].shape[-1]
            if len(args) > 2 and args[2] is not None:
                self.categories["elementwise"] += n
        elif name == "matmul":
            self.categories["conv_matmul"] += 2*n*args[0].shape[-1]
        elif name == "einsum":
            cost = einsum_cost(args[0], args[1], n)
            if cost is None:
                self.unknown["einsum_unsupported_equation"] += 1
            else:
                self.categories["conv_matmul"] += cost
        elif name in {"mm", "bmm", "addmm", "baddbmm"}:
            a = args[1] if name in {"addmm", "baddbmm"} else args[0]
            self.categories["conv_matmul"] += 2*n*a.shape[-1]
            if name in {"addmm", "baddbmm"}:
                self.categories["elementwise"] += n
        elif name in {"sum", "mean", "amax", "amin", "linalg_vector_norm"}:
            self.categories["reduction_estimate"] += args[0].numel()*(2 if name == "mean" else 1)
        elif name in {"native_group_norm", "native_layer_norm", "group_norm", "layer_norm"}:
            self.categories["normalization_estimate"] += 8*n
        elif name in {"_softmax", "softmax"}:
            self.categories["nonlinear_estimate"] += 5*n
        elif name in {"grid_sampler_2d", "grid_sampler", "upsample_bilinear2d"}:
            # Four interpolation weights/values: ~7 ops per channel; ~20 per grid location.
            self.categories["interpolation_estimate"] += 7*n + 20*n//max(1, tensor.shape[1])
        elif name in {"silu", "gelu", "log1p"}:
            self.categories["nonlinear_estimate"] += 5*n
        elif name in {"add", "sub", "rsub", "mul", "div", "pow", "square", "sqrt", "rsqrt", "tanh", "sigmoid", "neg", "abs", "clamp", "clamp_min", "clamp_max", "lerp"}:
            self.categories["elementwise_unit_cost_estimate"] += n
        elif name not in {"view", "_unsafe_view", "reshape", "reshape_as", "permute", "transpose", "t", "numpy_T", "expand", "slice", "select", "unsqueeze", "squeeze", "detach", "detach_", "alias", "clone", "contiguous", "copy_", "_to_copy", "to", "empty", "empty_like", "empty_strided", "new_empty", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like", "arange", "linspace", "meshgrid", "lift_fresh", "cat", "stack", "split", "split_with_sizes", "unbind", "index", "index_select", "gather", "roll", "repeat", "repeat_interleave", "constant_pad_nd", "pad", "masked_fill", "where", "gt", "ge", "lt", "le", "eq", "ne", "bitwise_not", "fill_", "_local_scalar_dense", "is_same_size", "sym_size", "sym_numel"}:
            self.unknown[name] += 1
        return out


@torch.inference_mode()
def profile_model(model, size, device, precision, warmup=3, repeats=10):
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    counter = ArithmeticCounter()
    with counter, autocast(device, precision):
        model(x)
    for _ in range(warmup):
        with autocast(device, precision):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with autocast(device, precision):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append((time.perf_counter()-start)*1000)
    total = sum(counter.categories.values())
    return {**environment(device, precision), "input_shape": [1, 3, size, size],
            "parameters": sum(p.numel() for p in model.parameters()),
            "conv_matmul_GMACs": counter.categories["conv_matmul"]/2e9,
            "estimated_GFLOPs": total/1e9,
            "arithmetic_convention": "multiply-add=2 FLOPs; elementary nonlinear operations approximated; conv_matmul_GMACs excludes other arithmetic",
            "arithmetic_by_category": dict(counter.categories), "unaccounted_operator_calls": dict(counter.unknown),
            "counting_coverage_complete_for_this_trace": not bool(counter.unknown),
            "latency_ms_median": float(np.median(durations)), "latency_ms_p90": float(np.percentile(durations, 90)),
            "latency_repeats": repeats, "peak_inference_allocated_MiB": torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
            "scope": "Whole forward incl. kernel generation, sampling, interfaces and readout. Excludes input loading/CPU metrics.",
            "warning": "Estimated FLOPs, not hardware instructions. Inspect unknown operators; use matched counting for papers."}
