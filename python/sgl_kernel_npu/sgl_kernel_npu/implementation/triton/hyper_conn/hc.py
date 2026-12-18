"""BF16 HC wrappers: validate model shapes and bound FP32 projection scratch.

Mix reuses the Triton sigmoid multiplication implementation.
Mix/combine use direct execution through 8192 rows and 4096-row chunks above it.
All conversions are per call, including during graph capture.
"""

import torch

from . import hc_core as core


def _tensors(values):
    if any(not isinstance(x, torch.Tensor) for x in values):
        raise ValueError("Expected tensors")
    device = values[0].device
    if device.type != "npu" or any(x.device != device for x in values):
        raise ValueError("Expected tensors on the same NPU")
    if any(x.dtype != torch.bfloat16 or not x.is_contiguous() for x in values):
        raise ValueError("Expected contiguous BF16 tensors")


def _dimensions(hc, hs):
    if type(hc) is not int or type(hs) is not int or hc <= 0 or hs <= 0:
        raise ValueError("Expected positive integer HC and H")
    if hc > 8 or hc & (hc - 1):
        raise ValueError("Expected HC to be a power of two in [1, 8]")
    if hs > 4096 or hs % 16:
        raise ValueError("Expected H to be a multiple of 16 up to 4096")


def mix(x, down, up, hc, hs):
    _dimensions(hc, hs)
    _tensors((x, down, up))
    total_width = hc * hs
    if (
        x.ndim != 2
        or down.ndim != 2
        or up.ndim != 2
        or x.shape[1] != total_width
        or down.shape[1] != total_width
        or down.shape[0] == 0
        or up.shape != (total_width, down.shape[0])
    ):
        raise ValueError(
            "Expected x[R,hc*hs], down[low_rank,hc*hs], up[hc*hs,low_rank]"
        )
    if x.shape[0] == 0:
        return x.new_empty((0, hs))
    implementation = core.mix if x.shape[0] <= core.DIRECT_ROWS else core.mix_chunked
    return implementation(x, down, up, hc, hs)


def combine(block, residual, normed, weight, hc, hs):
    _dimensions(hc, hs)
    _tensors((block, residual, normed, weight))
    total_width = hc * hs
    if (
        residual.ndim != 2
        or residual.shape[1] != total_width
        or normed.shape != residual.shape
        or block.shape != (residual.shape[0], hs)
        or weight.shape != (hc, total_width)
    ):
        raise ValueError(
            "Expected block[R,hs], residual/normed[R,hc*hs], weight[hc,hc*hs]"
        )
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    implementation = (
        core.combine if residual.shape[0] <= core.DIRECT_ROWS else core.combine_chunked
    )
    return implementation(block, residual, normed, weight, hc, hs)
