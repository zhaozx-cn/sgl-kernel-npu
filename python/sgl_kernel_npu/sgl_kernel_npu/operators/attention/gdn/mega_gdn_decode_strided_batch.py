"""Public batch-strided gated delta-rule decode step."""

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from .mega_gdn_decode import _validate

_OP_NAME = "attention.gdn.mega_gdn_decode_strided_batch"


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH35})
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
    return torch.ops.npu.mega_gdn_decode_strided_batch(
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


@register_operator(_OP_NAME)
def mega_gdn_decode_strided_batch(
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
    fla_ssm_state_layout=False,
    impl="auto",
):
    """Run one fused decode step for 1 <= B <= 32 requests, updating state.

    Args:
        qkv: BF16 Tensor [B, (2*Nk+Nv)*128], packed Q, K and V before the conv.
        z: BF16 Tensor [B, Nv, 128], gate input of the gated RMSNorm.
        b: BF16 Tensor [B, Nv], pre-sigmoid beta logits.
        a: BF16 Tensor [B, Nv], pre-softplus decay input.
        conv_weight: BF16 Tensor [4, (2*Nk+Nv)*128], causal-conv taps.
        conv_state: BF16 Tensor [slots, 3, packed width], mutated in place.
        a_log: FP32 Tensor [Nv], per-head decay scale.
        dt_bias: FP32 Tensor [Nv], per-head decay bias.
        ssm_state: FP32 Tensor [slots, Nv, 128, 128], mutated in place.
        read_indices: int32 Tensor [B], state slot read per request.
        write_indices: int32 Tensor [B], state slot written per request.
        norm_weight: BF16 Tensor [128], gated-RMSNorm weight.
        fla_ssm_state_layout: Keyword-only bool, False (default) for this entry.
        impl: Keyword-only str, "auto" (default) or "ascendc".

    Returns:
        Tuple of BF16 Tensors: the convolution output [B, packed width] and the
        gated, normalized attention output [B, Nv, 128].

    Only Ascend950 builds the operator. The slot count and both slot strides are
    taken from the state tensors, so a padded page pool needs no gather or
    scatter. The Kernel never touches reserved slot 0 when B == 1.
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
