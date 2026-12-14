# mega_gdn_decode

## Hardware support

| Implementation | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` picks the widest native entry point this build exported for the given
state layout: the strided batch entry on arch 3510 when every state slot row is a
dense span (B=1..32), otherwise the plain entry when both state tensors are
contiguous and the pool holds at most 1024 slots. `mega_gdn_decode_state_ok`
reports the same decision before any tensor is built.

## Signature

```python
from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode

def mega_gdn_decode(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
    read_indices, write_indices, norm_weight,
    *, fla_ssm_state_layout=True, impl="auto",
):
    ...  # -> (conv_out, out)
```

## Description

One fused step of gated-delta-net decoding: the causal convolution, the decay and
beta gating, one recurrent delta-rule update and the gated RMSNorm. For value
head `h`, use Q/K head `h // (Nv // Nk)`:

```text
beta_h = sigmoid(b_h)
g_h = exp(-exp(A_log_h) * softplus(a_h + dt_bias_h))
window = [hist0, hist1, hist2, qkv_row]        # four convolution taps
conv = silu(conv_weight[0]*hist0 + conv_weight[1]*hist1
            + conv_weight[2]*hist2 + conv_weight[3]*qkv_row)
q = (q_raw / sqrt(sum(q_raw*q_raw) + 1e-6)) / sqrt(128)
k = k_raw / sqrt(sum(k_raw*k_raw) + 1e-6)
H = g_h * H
delta = beta_h * (v - H^T @ k)
H = H + outer(k, delta)
core = H^T @ q
out = (core / sqrt(mean(core*core) + 1e-6)) * norm_weight
      * (z_h * sigmoid(z_h))
```

The reference orientation is `[Dk,Dv]`, so `out = q @ H`. With
`fla_ssm_state_layout=True` the stored matrix is `[Dk,Dv]`; with the default
`False` it is the transposed `[Dv,Dk]` layout of the mamba pool.

The convolution state is rolled by one token for every request that is read:
the previous three inputs become `[hist1, hist2, qkv_row]`. Both state tensors
are mutated in place at `write_indices`, so the caller keeps ownership of its
page pool and no state copy is made.

## Parameters and return value

| Parameter | Shape / dtype | Meaning |
| --- | --- | --- |
| `qkv` | `[B,(2*Nk+Nv)*128]`, BF16 | Packed Q, K, V before the convolution. |
| `z` | `[B,Nv,128]`, BF16 | Gate input of the gated RMSNorm. |
| `b` | `[B,Nv]`, BF16 | Pre-sigmoid beta logits. |
| `a` | `[B,Nv]`, BF16 | Pre-softplus decay input. |
| `conv_weight` | `[4,(2*Nk+Nv)*128]`, BF16 | Causal convolution taps, oldest first. |
| `conv_state` | `[slots,3,(2*Nk+Nv)*128]`, BF16 | Mutable convolution cache. |
| `a_log` | `[Nv]`, FP32 | Per-head decay scale. |
| `dt_bias` | `[Nv]`, FP32 | Per-head decay bias. |
| `ssm_state` | `[slots,Nv,128,128]`, FP32 | Mutable recurrent cache. |
| `read_indices` | `[B]`, int32 | State slot read per request. |
| `write_indices` | `[B]`, int32 | State slot written per request. |
| `norm_weight` | `[128]`, BF16 | Gated-RMSNorm weight. |
| `fla_ssm_state_layout` | bool, keyword-only | `True` for `[Dk,Dv]`, `False` (default) for `[Dv,Dk]`. |

| Return value | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `conv_out` | `torch.Tensor` | `[B,(2*Nk+Nv)*128]` | BF16 | Convolution output after SiLU. |
| `out` | `torch.Tensor` | `[B,Nv,128]` | BF16 | Gated, normalized attention output. Both state tensors are updated in place. |

Requirements: `1 <= B <= 32`, `Nk` in `{1,2,4,8,16}`, `1 <= Nv/Nk <= 4`, every
head width 128, and four convolution taps. Slot 0 is a reserved graph-padding
slot for the strided entries, which never touch the state of an invalid slot.

## ascendc backend

The CANN operator fuses the convolution, gating, recurrence and norm into one
launch over the packed QKV width. It reads `read_indices` and writes
`write_indices`, so the caller's page pool is updated without a state copy. The
plain entry reads the state tensors directly, which requires contiguous state and
at most 1024 slots; the strided entries accept any padding between slots. Conv
history is stored oldest first, matching the other GDN convolution operators.

## torch_native backend

Uses independent PyTorch equations with FP32 recurrence and BF16 convolution and
output rounding. It mutates the same state slots as the native backend and is
meant for accuracy comparison, not production decode.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode

num_k_heads, num_v_heads, head_dim = 4, 8, 128
packed = (2 * num_k_heads + num_v_heads) * head_dim
slots = 5

qkv = torch.randn(4, packed, dtype=torch.bfloat16, device="npu")
z = torch.randn(4, num_v_heads, head_dim, dtype=torch.bfloat16, device="npu")
b = torch.randn(4, num_v_heads, dtype=torch.bfloat16, device="npu")
a = torch.randn(4, num_v_heads, dtype=torch.bfloat16, device="npu")
conv_weight = torch.randn(4, packed, dtype=torch.bfloat16, device="npu")
conv_state = torch.randn(slots, 3, packed, dtype=torch.bfloat16, device="npu")
ssm_state = torch.randn(
    slots, num_v_heads, head_dim, head_dim, dtype=torch.float32, device="npu"
)
indices = torch.arange(1, 5, dtype=torch.int32, device="npu")

conv_out, out = mega_gdn_decode(
    qkv, z, b, a, conv_weight, conv_state,
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    ssm_state, indices, indices,
    torch.ones(head_dim, dtype=torch.bfloat16, device="npu"),
)
print(conv_out.shape, out.shape)  # torch.Size([4, 2048]) torch.Size([4, 8, 128])
```
