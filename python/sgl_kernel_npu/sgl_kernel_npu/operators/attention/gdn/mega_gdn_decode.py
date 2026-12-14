"""Public fused single-token gated delta-rule decode step."""

import torch

from ...utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "attention.gdn.mega_gdn_decode"

# The native operator fuses the causal convolution, the decay/beta gating, the
# recurrent delta-rule update and the gated RMSNorm for one token per request.
# Both the plain and the strided entries share this contract; the strided ones
# additionally address the caller's page pool by explicit slot strides.
_STRIDED_BATCH = "mega_gdn_decode_strided_batch"
_STRIDED = "mega_gdn_decode_strided"
# The plain entry bounds-checks the pool against its tiling data.
_MAX_POOL_SLOTS = 1024


def _has_native(name):
    """Whether this wheel exported a given native entry point."""
    try:
        return hasattr(torch.ops.npu, name)
    except Exception:
        return False


def _inner_dense(state):
    """Whether every slot row of a page-pool tensor is a dense inner span.

    The strided entries walk slots with an explicit stride but still read each
    slot as one dense row, which is what a pooled state cache provides.
    """
    row = 1
    for dim in range(state.dim() - 1, 0, -1):
        if state.stride(dim) != row:
            return False
        row *= state.size(dim)
    return state.stride(0) >= row


def _select_entry(batch, conv_state, ssm_state):
    """Pick the widest native entry point this wheel built and the state allows.

    Ascend950 wheels also ship the strided entries, which address the caller's
    page pool through explicit slot strides instead of a gather and scatter. The
    plain entry instead consumes the state tensors directly, so it needs dense
    tensors and the smallest pool the Kernel bounds-checks.

    Raises:
        ValueError: No native entry point can run this state layout.
    """
    strided_ok = _inner_dense(conv_state) and _inner_dense(ssm_state)
    if strided_ok and 1 <= batch <= 32 and _has_native(_STRIDED_BATCH):
        return getattr(torch.ops.npu, _STRIDED_BATCH)
    if strided_ok and batch == 1 and _has_native(_STRIDED):
        return getattr(torch.ops.npu, _STRIDED)
    if (
        conv_state.is_contiguous()
        and ssm_state.is_contiguous()
        and conv_state.shape[0] <= _MAX_POOL_SLOTS
    ):
        return torch.ops.npu.mega_gdn_decode
    raise ValueError(
        "no mega_gdn_decode entry can address this state layout: the strided "
        "entries need dense slot rows and this wheel built neither, and the "
        f"plain entry needs contiguous state with at most {_MAX_POOL_SLOTS} slots"
    )


def mega_gdn_decode_state_ok(batch, conv_state, ssm_state):
    """Return whether the fused decode step can run on this state layout.

    Public because a caller that owns the page pool has to decide between the
    fused step and its unfused alternative before it builds any other input.

    Args:
        batch: Positive int number of packed requests, at most 32.
        conv_state: BF16 Tensor [slots, 3, packed width], the convolution cache.
        ssm_state: FP32 Tensor [slots, Nv, 128, 128], the recurrent cache.

    Returns:
        True when a native entry point can address both state tensors.
    """
    if not isinstance(batch, int) or not 1 <= batch <= 32:
        return False
    try:
        _select_entry(batch, conv_state, ssm_state)
    except ValueError:
        return False
    return True


def _validate(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state, norm_weight
):
    """Reject the mistakes that are cheapest to explain in Python.

    The Torch bridge re-checks every tensor against the CANN contract with
    TORCH_CHECK, so this stays a short guard that a decode loop can afford: it
    inspects only the dtypes and shapes that decide which entry point can run.
    """
    if not isinstance(qkv, torch.Tensor) or qkv.device.type != "npu":
        raise ValueError("qkv must be a Tensor on an NPU")
    if qkv.dtype != torch.bfloat16:
        raise ValueError(f"qkv must be bfloat16, got {qkv.dtype}")
    if conv_state.dtype != torch.bfloat16:
        raise ValueError(f"conv_state must be bfloat16, got {conv_state.dtype}")
    if ssm_state.dtype != torch.float32:
        raise ValueError(f"ssm_state must be float32, got {ssm_state.dtype}")
    if conv_state.dim() != 3 or conv_state.shape[1] != 3:
        raise ValueError("conv_state must be [slots, 3, packed width]")
    if ssm_state.dim() != 4 or ssm_state.shape[-2:] != (128, 128):
        raise ValueError("ssm_state must be [slots, num_v_heads, 128, 128]")
    if z.dim() != 3 or z.shape[-1] != 128:
        raise ValueError("z must be [batch, num_v_heads, 128]")
    if conv_state.shape[2] != qkv.shape[1] or z.shape[1] * 128 > qkv.shape[1]:
        raise ValueError("qkv packed width must hold every Q, K and V head")


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "ascendc")
def _ascendc_impl(
    qkv,
    z,
    b,
    a,
    conv_weight,
    conv_state,
    a_log,
    dt_bias,
    ssm_state,
    read_indices,
    write_indices,
    norm_weight,
    fla_ssm_state_layout,
):
    _validate(
        qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state, norm_weight
    )
    entry = _select_entry(qkv.shape[0], conv_state, ssm_state)
    return entry(
        qkv,
        z,
        b,
        a,
        conv_weight,
        conv_state,
        a_log,
        dt_bias,
        ssm_state,
        read_indices,
        write_indices,
        norm_weight,
        fla_ssm_state_layout,
    )


_native_fn = None


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _native_fn
    if _native_fn is None:
        from ....implementation.torch_native.attention.gdn.mega_gdn_decode import (
            mega_gdn_decode as reference,
        )

        _native_fn = reference
    return _native_fn(*args, **kwargs)


@register_operator(_OP_NAME)
def mega_gdn_decode(
    qkv,
    z,
    b,
    a,
    conv_weight,
    conv_state,
    a_log,
    dt_bias,
    ssm_state,
    read_indices,
    write_indices,
    norm_weight,
    *,
    fla_ssm_state_layout=True,
    impl="auto",
):
    """Run one fused decode step and update the selected state slots in place.

    Args:
        qkv: BF16 Tensor [B, (2*Nk+Nv)*128], packed Q, K and V before the conv.
        z: BF16 Tensor [B, Nv, 128], gate input of the gated RMSNorm.
        b: BF16 Tensor [B, Nv], pre-sigmoid beta logits.
        a: BF16 Tensor [B, Nv], pre-softplus decay input.
        conv_weight: BF16 Tensor [4, (2*Nk+Nv)*128], causal-conv taps.
        conv_state: BF16 Tensor [slots, 3, (2*Nk+Nv)*128], mutated in place.
        a_log: FP32 Tensor [Nv], per-head decay scale.
        dt_bias: FP32 Tensor [Nv], per-head decay bias.
        ssm_state: FP32 Tensor [slots, Nv, 128, 128], mutated in place.
        read_indices: int32 Tensor [B], state slot read per request.
        write_indices: int32 Tensor [B], state slot written per request.
        norm_weight: BF16 Tensor [128], gated-RMSNorm weight.
        fla_ssm_state_layout: Keyword-only bool, True (default) for the
            [slot, Nv, K, V] recurrent layout.
        impl: Keyword-only str, "auto" (default) or "ascendc".

    Returns:
        Tuple of BF16 Tensors: the convolution output [B, packed width] and the
        gated, normalized attention output [B, Nv, 128].

    ``auto`` selects the widest entry this wheel built for the given state
    layout: on Ascend950 the batch-strided entry when every slot row is dense
    (B=1..32), otherwise the plain entry when both state tensors are contiguous
    and the pool has at most 1024 slots. State slots are updated in place, so the
    caller keeps ownership of its page pool. Every head dimension is 128, and
    ``mega_gdn_decode_state_ok`` reports the same decision before any work is
    done.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        qkv,
        z,
        b,
        a,
        conv_weight,
        conv_state,
        a_log,
        dt_bias,
        ssm_state,
        read_indices,
        write_indices,
        norm_weight,
        fla_ssm_state_layout,
    )
