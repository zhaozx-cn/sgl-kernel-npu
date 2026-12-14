# mega_gdn_decode

## 硬件支持

| 实现 | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 按当前 build 导出的入口与状态布局选择：arch 3510 且每个状态槽行都是连续
稠密段（B=1..32）时使用 strided batch 入口；否则在两个状态张量都连续且池不超过
1024 槽时使用普通入口。`mega_gdn_decode_state_ok` 在构造任何张量前给出同一判定。

## 签名

```python
from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode

def mega_gdn_decode(
    qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
    read_indices, write_indices, norm_weight,
    *, fla_ssm_state_layout=True, impl="auto",
):
    ...  # -> (conv_out, out)
```

## 说明

一次融合的 GDN 解码步：因果卷积、decay 与 beta 门控、一次循环 delta 规则更新、
以及带门控的 RMSNorm。对 value head `h`，使用 Q/K head `h // (Nv // Nk)`：

```text
beta_h = sigmoid(b_h)
g_h = exp(-exp(A_log_h) * softplus(a_h + dt_bias_h))
window = [hist0, hist1, hist2, qkv_row]        # 四个卷积抽头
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

参考实现以 `[Dk,Dv]` 为存储方向，因此 `out = q @ H`。`fla_ssm_state_layout=True`
表示存储为 `[Dk,Dv]`；默认 `False` 对应 mamba pool 的转置布局 `[Dv,Dk]`。

每个被读取的请求都会把卷积状态后移一个 token：最近三次输入变为
`[hist1, hist2, qkv_row]`。两个状态张量在 `write_indices` 处原地更新，调用方保持对
page pool 的所有权，不产生状态拷贝。

## 参数与返回值

| 参数 | 形状 / 数据类型 | 说明 |
| --- | --- | --- |
| `qkv` | `[B,(2*Nk+Nv)*128]`, BF16 | 卷积前的 Q、K、V 打包结果。 |
| `z` | `[B,Nv,128]`, BF16 | 门控 RMSNorm 的 gate 输入。 |
| `b` | `[B,Nv]`, BF16 | 未过 sigmoid 的 beta 输入。 |
| `a` | `[B,Nv]`, BF16 | 未过 softplus 的 decay 输入。 |
| `conv_weight` | `[4,(2*Nk+Nv)*128]`, BF16 | 因果卷积抽头，最旧在前。 |
| `conv_state` | `[slots,3,(2*Nk+Nv)*128]`, BF16 | 会被原地更新的卷积缓存。 |
| `a_log` | `[Nv]`, FP32 | 每颗 head 的 decay 缩放。 |
| `dt_bias` | `[Nv]`, FP32 | 每颗 head 的 decay 偏置。 |
| `ssm_state` | `[slots,Nv,128,128]`, FP32 | 会被原地更新的循环状态缓存。 |
| `read_indices` | `[B]`, int32 | 每个请求读取的状态槽。 |
| `write_indices` | `[B]`, int32 | 每个请求写回的状态槽。 |
| `norm_weight` | `[128]`, BF16 | 门控 RMSNorm 权重。 |
| `fla_ssm_state_layout` | bool，关键字参数 | `True` 为 `[Dk,Dv]`，默认 `False` 为 `[Dv,Dk]`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `conv_out` | `torch.Tensor` | `[B,(2*Nk+Nv)*128]` | BF16 | 经过 SiLU 的卷积输出。 |
| `out` | `torch.Tensor` | `[B,Nv,128]` | BF16 | 带门控归一化的注意力输出。两个状态张量均原地更新。 |

约束：`1 <= B <= 32`、`Nk` 取 `{1,2,4,8,16}`、`1 <= Nv/Nk <= 4`、所有 head 宽度
为 128、卷积抽头为 4。槽 0 是 strided 入口保留的图填充槽，无效槽不会访问状态。

## ascendc 后端

CANN 算子把卷积、门控、循环更新与归一化融合成一次 launch，作用在打包的 QKV 宽度
上。它读取 `read_indices` 并写回 `write_indices`，因此调用方的 page pool 原地更新，
不产生状态拷贝。普通入口直接按张量读取状态，要求状态连续且不超过 1024 个槽；
strided 入口允许槽之间存在填充。卷积历史按最旧在前存储，与其他 GDN 卷积算子一致。

## torch_native 后端

使用独立的 PyTorch 公式，循环状态为 FP32，卷积与输出按 BF16 舍入。它与原生后端
更新相同的状态槽，仅用于精度对比，不用于生产解码。

## 示例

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
