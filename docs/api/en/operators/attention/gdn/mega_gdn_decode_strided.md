# mega_gdn_decode_strided

## Hardware support

| Implementation | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` / `auto` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode_strided

def mega_gdn_decode_strided(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
    read_indices, write_indices, norm_weight,
    *, fla_ssm_state_layout=False, impl="auto",
):
    ...  # -> (conv_out, out)
```

## Description

The same fused decode step as `mega_gdn_decode_strided_batch`, restricted to one
packed request (`B == 1`). The slot count and both slot strides are read from
`conv_state` and `ssm_state`, so a pool padded between slots needs no gather or
scatter. `read_indices` and `write_indices` are `[1]`, and slot 0 is a reserved
graph-padding slot the Kernel never touches.

The inner dimensions of both state tensors must be dense, so each slot is one
contiguous row. See `mega_gdn_decode` for the equations and required geometry.

## Parameters and return value

All parameters and the two BF16 return tensors match `mega_gdn_decode`. This
entry defaults `fla_ssm_state_layout` to `False`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode_strided

num_k_heads, num_v_heads, head_dim = 4, 8, 128
packed = (2 * num_k_heads + num_v_heads) * head_dim

qkv = torch.randn(1, packed, dtype=torch.bfloat16, device="npu")
z = torch.randn(1, num_v_heads, head_dim, dtype=torch.bfloat16, device="npu")
b = torch.randn(1, num_v_heads, dtype=torch.bfloat16, device="npu")
a = torch.randn(1, num_v_heads, dtype=torch.bfloat16, device="npu")
conv_weight = torch.randn(4, packed, dtype=torch.bfloat16, device="npu")
conv_state = torch.randn(5, 3, packed, dtype=torch.bfloat16, device="npu")
ssm_state = torch.randn(
    5, num_v_heads, head_dim, head_dim, dtype=torch.float32, device="npu"
)
index = torch.tensor([1], dtype=torch.int32, device="npu")

conv_out, out = mega_gdn_decode_strided(
    qkv, z, b, a, conv_weight, conv_state,
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    torch.randn(num_v_heads, dtype=torch.float32, device="npu"),
    ssm_state, index, index,
    torch.ones(head_dim, dtype=torch.bfloat16, device="npu"),
)
print(conv_out.shape, out.shape)  # torch.Size([1, 2048]) torch.Size([1, 8, 128])
```
