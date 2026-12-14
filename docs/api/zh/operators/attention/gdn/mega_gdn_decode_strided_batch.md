# mega_gdn_decode_strided_batch

## 硬件支持

| 实现 | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` / `auto` | 不支持 | 支持 |

## 签名

```python
from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode_strided_batch

def mega_gdn_decode_strided_batch(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
    read_indices, write_indices, norm_weight,
    *, fla_ssm_state_layout=False, impl="auto",
):
    ...  # -> (conv_out, out)
```

## 说明

与 `mega_gdn_decode` 相同的融合解码步，但使用 Ascend950 上按显式槽 stride 寻址
page pool 的 Kernel。参数含义一致，差异有两点：

1. 槽数与两个槽 stride 直接从 `conv_state`、`ssm_state` 推导，因此槽之间有填充的
   池不需要 gather/scatter，也不产生状态拷贝。
2. 打包 `1 <= B <= 32` 个请求；第 `i` 个请求读 `read_indices[i]`、写
   `write_indices[i]`。当 `B == 1` 时槽 0 是保留的图填充槽，Kernel 不会访问它。

两个状态张量的内层维度必须是稠密的，即每个槽是一行连续数据。公式、几何约束与
返回值同 `mega_gdn_decode`。

## 参数与返回值

参数与返回的两个 BF16 张量同 `mega_gdn_decode`。本入口的
`fla_ssm_state_layout` 默认为 `False`。

## 示例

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
