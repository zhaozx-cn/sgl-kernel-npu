#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import torch
import triton
import triton.language as tl

try:
    import triton.language.extra.cann.extension as _cann_extension
except ImportError:
    _cann_extension = None


def _resolve_ascend_op(name):
    if _cann_extension is not None and hasattr(_cann_extension, name):
        return getattr(_cann_extension, name)
    return getattr(tl, name)


extract_slice = _resolve_ascend_op("extract_slice")
insert_slice = _resolve_ascend_op("insert_slice")


def get_vectorcore_num():
    properties = triton.runtime.driver.active.utils.get_device_properties(
        torch.npu.current_device()
    )
    vectorcore_num = properties.get("num_vectorcore", -1)
    if vectorcore_num <= 0:
        raise RuntimeError("Failed to detect the Ascend vector core count")
    return vectorcore_num


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
    ]
)
def split_qkv_rmsnorm_mrope_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    mrope_section_t: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
    has_bias: tl.constexpr,
    is_interleaved: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope_dim: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    gate_size: tl.constexpr,
):
    block_idx = tl.program_id(0)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core * front_core_num
            + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    head_offsets = tl.arange(0, head_size)
    q_rmsnorm_weight = tl.load(q_weight_ptr + head_offsets).to(tl.float32)
    k_rmsnorm_weight = tl.load(k_weight_ptr + head_offsets).to(tl.float32)

    if has_bias:
        q_bias = tl.load(q_bias_ptr + head_offsets).to(tl.float32)
        k_bias = tl.load(k_bias_ptr + head_offsets).to(tl.float32)

    q_indices = tl.arange(0, q_size)
    kv_indices = tl.arange(0, kv_size)
    if gate_size > 0:
        gate_indices = tl.arange(0, gate_size)
    in_qkv_row_stride = q_size + gate_size + 2 * kv_size

    half_offsets = tl.arange(0, half_rope_dim)
    rope_offsets = tl.arange(0, rope_dim)
    if is_interleaved:
        h_mask = ((half_offsets % 3) == 1) & (half_offsets <= 3 * mrope_section_h)
        w_mask = ((half_offsets % 3) == 2) & (half_offsets <= 3 * mrope_section_w)
        t_mask = ~(h_mask | w_mask)
    else:
        t_mask = half_offsets < mrope_section_t
        h_mask = (mrope_section_t - 1 < half_offsets) & (
            half_offsets < mrope_section_t + mrope_section_h
        )

    q_head_col_base = (
        tl.arange(0, num_q_heads)[:, None] * head_size
        + half_offsets[None, :]
    )
    k_head_col_base = (
        tl.arange(0, num_kv_heads)[:, None] * head_size
        + half_offsets[None, :]
    )

    cos_row_stride = num_tokens * rope_dim

    for index in range(loop_num):
        ## load ##
        row_idx = block_offset + index
        in_q_offset = in_qkv_ptr + row_idx * in_qkv_row_stride
        if gate_size > 0:
            in_q_gate_raw = tl.load(
                in_q_offset + tl.arange(0, q_size + gate_size)
            ).reshape(num_q_heads, head_size * 2)
            in_q_raw = extract_slice(
                in_q_gate_raw,
                offsets=(0, 0),
                sizes=(num_q_heads, head_size),
                strides=(1, 1),
            )
            in_q_tensor = in_q_raw.to(tl.float32)
            in_gate_tensor = extract_slice(
                in_q_gate_raw,
                offsets=(0, head_size),
                sizes=(num_q_heads, head_size),
                strides=(1, 1),
            ).reshape(q_size)
        else:
            in_q_raw = tl.load(in_q_offset + q_indices).reshape(
                num_q_heads, head_size
            )
            in_q_tensor = in_q_raw.to(tl.float32)

        # k
        in_k_offset = in_q_offset + q_size + gate_size
        in_k_raw = tl.load(in_k_offset + kv_indices).reshape(
            num_kv_heads, head_size
        )
        in_k_tensor = in_k_raw.to(tl.float32)
        # v
        in_v_offset = in_k_offset + kv_size
        in_v_tensor = tl.load(in_v_offset + kv_indices)

        # Store V and gate immediately so MTE3 overlaps with Q/K compute.
        out_k_offset = out_k_ptr + row_idx * kv_size
        out_v_offset = out_v_ptr + row_idx * kv_size
        tl.store(out_v_offset + kv_indices, in_v_tensor)
        if gate_size > 0:
            out_gate_offset = out_gate_ptr + row_idx * gate_size
            tl.store(out_gate_offset + gate_indices, in_gate_tensor)

        # cos, sin: one contiguous load per axis row (cos half followed by sin half)
        t_cos_offset = cos_sin_ptr + row_idx * rope_dim
        h_cos_offset = t_cos_offset + cos_row_stride
        w_cos_offset = h_cos_offset + cos_row_stride

        t_row = tl.load(t_cos_offset + rope_offsets)
        h_row = tl.load(h_cos_offset + rope_offsets)
        w_row = tl.load(w_cos_offset + rope_offsets)

        t_cos = extract_slice(t_row, (0,), (half_rope_dim,), (1,))
        h_cos = extract_slice(h_row, (0,), (half_rope_dim,), (1,))
        w_cos = extract_slice(w_row, (0,), (half_rope_dim,), (1,))
        t_sin = extract_slice(t_row, (half_rope_dim,), (half_rope_dim,), (1,))
        h_sin = extract_slice(h_row, (half_rope_dim,), (half_rope_dim,), (1,))
        w_sin = extract_slice(w_row, (half_rope_dim,), (half_rope_dim,), (1,))

        cos_half = tl.where(t_mask, t_cos, tl.where(h_mask, h_cos, w_cos)).to(
            tl.float32
        )
        sin_half = tl.where(t_mask, t_sin, tl.where(h_mask, h_sin, w_sin)).to(
            tl.float32
        )

        ## compute ##
        # q-rmsnorm
        q_squares = in_q_tensor * in_q_tensor
        q_variances = tl.sum(q_squares, axis=1) / head_size
        q_reciprocal_std = tl.rsqrt(q_variances + eps).reshape(num_q_heads, 1)
        q_normalized = in_q_tensor * q_reciprocal_std
        q_normalized = q_normalized * q_rmsnorm_weight
        if has_bias:
            q_normalized = q_normalized + q_bias

        # k-rmsnorm
        k_squares = in_k_tensor * in_k_tensor
        k_variances = tl.sum(k_squares, axis=1) / head_size
        k_reciprocal_std = tl.rsqrt(k_variances + eps).reshape(num_kv_heads, 1)
        k_normalized = in_k_tensor * k_reciprocal_std
        k_normalized = k_normalized * k_rmsnorm_weight
        if has_bias:
            k_normalized = k_normalized + k_bias

        # q-mrope: rotate the two halves of the first rope_dim columns
        q_x1 = extract_slice(
            q_normalized,
            offsets=(0, 0),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        q_x2 = extract_slice(
            q_normalized,
            offsets=(0, half_rope_dim),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        q_roped_1 = q_x1 * cos_half - q_x2 * sin_half
        q_roped_2 = q_x2 * cos_half + q_x1 * sin_half

        # k-mrope
        k_x1 = extract_slice(
            k_normalized,
            offsets=(0, 0),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        k_x2 = extract_slice(
            k_normalized,
            offsets=(0, half_rope_dim),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        k_roped_1 = k_x1 * cos_half - k_x2 * sin_half
        k_roped_2 = k_x2 * cos_half + k_x1 * sin_half

        ## store ##
        out_q_offset = out_q_ptr + row_idx * q_size

        if IS_PARTIAL_ROPE:
            # Cast to the output dtype before merging so the UB merge copies
            # operate on 16-bit elements instead of FP32.
            q_out = insert_slice(
                q_normalized.to(in_q_raw.dtype),
                q_roped_1.to(in_q_raw.dtype),
                offsets=(0, 0),
                sizes=(num_q_heads, half_rope_dim),
                strides=(1, 1),
            )
            q_out = insert_slice(
                q_out,
                q_roped_2.to(in_q_raw.dtype),
                offsets=(0, half_rope_dim),
                sizes=(num_q_heads, half_rope_dim),
                strides=(1, 1),
            )
            k_out = insert_slice(
                k_normalized.to(in_k_raw.dtype),
                k_roped_1.to(in_k_raw.dtype),
                offsets=(0, 0),
                sizes=(num_kv_heads, half_rope_dim),
                strides=(1, 1),
            )
            k_out = insert_slice(
                k_out,
                k_roped_2.to(in_k_raw.dtype),
                offsets=(0, half_rope_dim),
                sizes=(num_kv_heads, half_rope_dim),
                strides=(1, 1),
            )
            tl.store(out_q_offset + q_indices, q_out.reshape(q_size))
            tl.store(out_k_offset + kv_indices, k_out.reshape(kv_size))
        else:
            tl.store(out_q_offset + q_head_col_base, q_roped_1)
            tl.store(
                out_q_offset + q_head_col_base + half_rope_dim,
                q_roped_2,
            )
            tl.store(out_k_offset + k_head_col_base, k_roped_1)
            tl.store(
                out_k_offset + k_head_col_base + half_rope_dim,
                k_roped_2,
            )



def split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    IS_PARTIAL_ROPE = rope_dim != head_size

    front_core_num = core_num
    if num_tokens % core_num != 0:
        front_core_num = num_tokens % core_num

    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num

    tail_core_num = 0
    if num_tokens > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tokens // core_num

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
        qkv,
        q_weight,
        q_bias,
        k_weight,
        k_bias,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        has_bias,
        is_interleaved,
        rope_dim,
        rope_dim // 2,
        IS_PARTIAL_ROPE,
        gate_size,
    )

    return q_output, k_output, v_output, gate_output


def triton_split_qkv_rmsnorm_mrope_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0

    q_output = torch.empty(
        num_tokens,
        q_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    k_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    v_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    gate_output = torch.empty(
        num_tokens,
        gate_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    return q_output, k_output, v_output, gate_output
