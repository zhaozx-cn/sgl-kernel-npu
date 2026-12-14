# mega_gdn_decode_strided_batch

## Hardware support

| Implementation | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` / `auto` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode_strided_batch

def mega_gdn_decode_strided_batch(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
    read_indices, write_indices, norm_weight,
    *, fla_ssm_state_layout=False, impl="auto",
):
    ...  # -> (conv_out, out)
```

## Description

The same fused decode step as `mega_gdn_decode`, restricted to the Ascend950
Kernel that addresses a page pool through explicit slot strides. Every argument
means the same thing, with two differences:

1. The slot count and both slot strides are read from `conv_state` and
   `ssm_state`, so a pool padded between slots needs no gather or scatter and no
   state copy is made.
2. `1 <= B <= 32` requests are packed; request `i` reads `read_indices[i]` and
   writes `write_indices[i]`. With `B == 1`, slot 0 is a reserved graph-padding
   slot that the Kernel never touches.

The inner dimensions of both state tensors must be dense, so each slot is one
contiguous row. See `mega_gdn_decode` for the equations, the required geometry
and the returned tensors.

## Parameters and return value

All parameters and the two BF16 return tensors match `mega_gdn_decode`. This
entry defaults `fla_ssm_state_layout` to `False`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode_strided_batch

num_k_heads, num_v_heads, head_dim = 4, 8, 128
packed = (2 * num_k_heads + num_v_heads) * head_dim

qkv = torch.randn(2, packed, dtype=torch.bfloat16, device="npu")
z = torch.randn(2, num_v_heads, head_dim, dtype=torch.bfloat16, device="npu")
b = torch.randn(2, num_v_heads, dtype=torch.bfloat16, device="npu")
a = torch.randn(2, num_v_heads, dtype=torch.bfloat16, device="npu")
conv_weight = torch.randn(4, packed, dtype=torch.bfloat16, device="npu")
conv_state = torch.randn(5, 3, packed, dtype=torch.bfloat16, device="npu")
ssm_state = torch.randn(
    5, num_v_heads, head_dim, head_dim, dtype=torch.float32, device="npu"
)
indices = torch.arange(1, 3, dtype=torch.int32, device="npu")

conv_out, out = mega_gdn_decode_strided_batch(
    qkv, z, b, a, conv_weight, conv_state,
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    ssm_state, indices, indices,
    torch.ones(head_dim, dtype=torch.bfloat16, device="npu"),
)
print(conv_out.shape, out.shape)  # torch.Size([2, 2048]) torch.Size([2, 8, 128])
```
