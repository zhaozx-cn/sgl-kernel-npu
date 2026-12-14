"""Independent equations for the fused GDN decode step; no custom backend calls.

Protocol source: csrc/attention/mega_gdn_decode at the vLLM-ascend feat branch.
The operator fuses the four-tap causal convolution (with SiLU), the decay and
beta gating, one recurrent delta-rule update and the gated RMSNorm. The
convolution output and the recurrent state are written back, so the reference
mutates the same slots the Kernel does.
"""

import torch

HEAD_DIM = 128
CONV_HISTORY = 3


def _l2norm(value):
    return value / torch.sqrt((value * value).sum(-1, keepdim=True) + 1e-6)


def _softplus(value):
    # Matches the Kernel's log1p(exp(x)) formulation for the decay input.
    return torch.log1p(torch.exp(-value.abs())) + value.clamp(min=0)


@torch.no_grad()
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
    fla_ssm_state_layout=True,
):
    if qkv.dim() != 2 or z.dim() != 3 or z.shape[2] != HEAD_DIM:
        raise ValueError("qkv must be [B, packed] and z must be [B, nv, 128]")
    batch, packed = qkv.shape
    num_v_heads = z.shape[1]
    qk_width = packed - num_v_heads * HEAD_DIM
    if qk_width <= 0 or qk_width % (2 * HEAD_DIM):
        raise ValueError("packed width must be 2*nk*128 + nv*128")
    num_k_heads = qk_width // (2 * HEAD_DIM)
    if num_v_heads % num_k_heads:
        raise ValueError("nv must be a multiple of nk")
    if conv_state.shape != (conv_state.shape[0], CONV_HISTORY, packed):
        raise ValueError("conv_state must be [slots, 3, packed]")
    if ssm_state.shape[1:] != (num_v_heads, HEAD_DIM, HEAD_DIM):
        raise ValueError("ssm_state must be [slots, nv, 128, 128]")

    beta = torch.sigmoid(b.float())
    decay = torch.exp(
        -torch.exp(a_log.float()) * _softplus(a.float() + dt_bias.float())
    )
    weights = conv_weight.float()
    values_per_head = num_v_heads // num_k_heads
    heads_per_key = torch.arange(num_v_heads, device=qkv.device) // values_per_head

    conv_out = qkv.new_empty(qkv.shape)
    out = z.new_empty(z.shape)
    for row in range(batch):
        read_slot = int(read_indices[row].item())
        write_slot = int(write_indices[row].item())
        if not 0 <= read_slot < conv_state.shape[0]:
            raise ValueError("read index outside the convolution pool")
        if not 0 <= write_slot < conv_state.shape[0]:
            raise ValueError("write index outside the convolution pool")
        history = conv_state[read_slot].float()
        x = qkv[row].float()
        acc = (
            weights[0] * history[0] + weights[1] * history[1] + weights[2] * history[2]
        )
        acc = acc + weights[3] * x
        activated = (acc * torch.sigmoid(acc)).to(qkv.dtype)
        conv_state[write_slot, 0] = history[1].to(conv_state.dtype)
        conv_state[write_slot, 1] = history[2].to(conv_state.dtype)
        conv_state[write_slot, 2] = qkv[row]
        conv_out[row] = activated

        query, key, value = torch.split(
            activated.float(),
            [num_k_heads * HEAD_DIM, num_k_heads * HEAD_DIM, num_v_heads * HEAD_DIM],
            dim=-1,
        )
        # Q is normalized and scaled, K only normalized; the Kernel applies the
        # 1/sqrt(128) factor to Q alone.
        query = _l2norm(query.reshape(num_k_heads, HEAD_DIM)) * HEAD_DIM**-0.5
        key = _l2norm(key.reshape(num_k_heads, HEAD_DIM))
        value = value.reshape(num_v_heads, HEAD_DIM)
        state = ssm_state[read_slot].float()
        for head in range(num_v_heads):
            key_head = key[heads_per_key[head]]
            # Work in [key, value] orientation: out = q @ recurrent, and the
            # update adds outer(k, delta). The FLA layout stores that matrix
            # directly; the mamba pool stores its transpose.
            recurrent = (
                state[head].clone() if fla_ssm_state_layout else state[head].T.clone()
            )
            recurrent = recurrent * decay[row, head]
            delta = (value[head] - recurrent.T @ key_head) * beta[row, head]
            recurrent = recurrent + torch.outer(key_head, delta)
            core = recurrent.T @ query[heads_per_key[head]]
            ssm_state[write_slot, head] = (
                recurrent if fla_ssm_state_layout else recurrent.T
            ).to(ssm_state.dtype)
            gate = z[row, head].float()
            rms = torch.sqrt((core * core).mean() + 1e-6)
            out[row, head] = (
                (core / rms) * norm_weight.float() * (gate * torch.sigmoid(gate))
            ).to(out.dtype)
    return conv_out, out
