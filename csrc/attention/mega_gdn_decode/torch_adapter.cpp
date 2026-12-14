// Torch bridge for the fused GDN decode operator.
//
// The CANN contract writes the updated convolution and recurrent state into
// separate output ports while the Kernel reads the incoming state from its input
// ports. The caller already owns that state, and the Kernel touches every slot
// it reads before writing it back, so the adapter passes one descriptor per
// state tensor in both the input and the matching output position. That keeps
// the state update in place instead of adding a full state copy per layer.
#include "aclnn_runtime.h"
#include "aclnn_sgl_mega_gdn_decode.h"
#include <torch/library.h>

#include <vector>

namespace {

void check_mega_gdn_decode(const at::Tensor &qkv, const at::Tensor &z, const at::Tensor &b, const at::Tensor &a,
                           const at::Tensor &conv_weight, const at::Tensor &conv_state, const at::Tensor &a_log,
                           const at::Tensor &dt_bias, const at::Tensor &ssm_state, const at::Tensor &read_indices,
                           const at::Tensor &write_indices, const at::Tensor &norm_weight)
{
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1, "mega_gdn_decode requires an NPU qkv");
    for (const auto &tensor : {qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state, read_indices,
                               write_indices, norm_weight}) {
        TORCH_CHECK(tensor.device() == qkv.device(), "mega_gdn_decode tensors must share one NPU");
        TORCH_CHECK(tensor.is_contiguous(), "mega_gdn_decode requires contiguous tensors");
    }
    for (const auto &tensor : {qkv, z, b, a, conv_weight, conv_state, norm_weight}) {
        TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, "mega_gdn_decode requires BF16 activations and conv state");
    }
    for (const auto &tensor : {a_log, dt_bias, ssm_state}) {
        TORCH_CHECK(tensor.scalar_type() == at::kFloat, "mega_gdn_decode requires FP32 decay weights and state");
    }
    for (const auto &tensor : {read_indices, write_indices}) {
        TORCH_CHECK(tensor.scalar_type() == at::kInt, "mega_gdn_decode indices must be int32");
    }
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(0) >= 1 && qkv.size(0) <= 32,
                "mega_gdn_decode requires packed qkv [B, (2*nk+nv)*128] with 1 <= B <= 32");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == qkv.size(0) && z.size(2) == 128,
                "mega_gdn_decode requires z [B, nv, 128] matching qkv rows");
    // The Kernel reads a/b as one flat [B*Nv] span, so both must be dense.
    TORCH_CHECK(b.dim() == 2 && b.size(0) == qkv.size(0) && b.size(1) == z.size(1),
                "mega_gdn_decode requires b [B, nv]");
    TORCH_CHECK(a.sizes() == b.sizes(), "mega_gdn_decode requires matching b and a");
    TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(0) == 4 && conv_weight.size(1) == qkv.size(1),
                "mega_gdn_decode requires conv_weight [4, packed width]");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == 3 && conv_state.size(2) == qkv.size(1),
                "mega_gdn_decode requires conv_state [slots, 3, packed width]");
    TORCH_CHECK(ssm_state.dim() == 4 && ssm_state.size(0) == conv_state.size(0) && ssm_state.size(1) == z.size(1) &&
                    ssm_state.size(2) == 128 && ssm_state.size(3) == 128,
                "mega_gdn_decode requires ssm_state [slots, nv, 128, 128]");
    TORCH_CHECK(read_indices.dim() == 1 && read_indices.numel() == qkv.size(0), "read_indices must be [B]");
    TORCH_CHECK(write_indices.sizes() == read_indices.sizes(), "write_indices must be [B]");
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == 128, "norm_weight must be [128]");
}

std::tuple<at::Tensor, at::Tensor> mega_gdn_decode(const at::Tensor &qkv, const at::Tensor &z, const at::Tensor &b,
                                                   const at::Tensor &a, const at::Tensor &conv_weight,
                                                   const at::Tensor &conv_state, const at::Tensor &a_log,
                                                   const at::Tensor &dt_bias, const at::Tensor &ssm_state,
                                                   const at::Tensor &read_indices, const at::Tensor &write_indices,
                                                   const at::Tensor &norm_weight, bool fla_ssm_state_layout)
{
    check_mega_gdn_decode(qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state, read_indices,
                          write_indices, norm_weight);

    static auto query = reinterpret_cast<decltype(&aclnnSglMegaGdnDecodeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMegaGdnDecodeGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglMegaGdnDecode)>(sgl_cann::op_api_symbol("aclnnSglMegaGdnDecode"));

    // Force densification of any 1-element trailing view so b/a stay dense spans.
    auto bias_term = b.contiguous();
    auto decay_term = a.contiguous();
    auto conv_out = at::empty_like(qkv, at::MemoryFormat::Contiguous);
    auto out = at::empty_like(z, at::MemoryFormat::Contiguous);

    auto qkv_desc = sgl_cann::tensor_descriptor(qkv, ACL_BF16);
    auto z_desc = sgl_cann::tensor_descriptor(z, ACL_BF16);
    auto b_desc = sgl_cann::tensor_descriptor(bias_term, ACL_BF16);
    auto a_desc = sgl_cann::tensor_descriptor(decay_term, ACL_BF16);
    auto conv_weight_desc = sgl_cann::tensor_descriptor(conv_weight, ACL_BF16);
    auto conv_state_desc = sgl_cann::tensor_descriptor(conv_state, ACL_BF16);
    auto a_log_desc = sgl_cann::tensor_descriptor(a_log, ACL_FLOAT);
    auto dt_bias_desc = sgl_cann::tensor_descriptor(dt_bias, ACL_FLOAT);
    auto ssm_state_desc = sgl_cann::tensor_descriptor(ssm_state, ACL_FLOAT);
    auto read_desc = sgl_cann::tensor_descriptor(read_indices, ACL_INT32);
    auto write_desc = sgl_cann::tensor_descriptor(write_indices, ACL_INT32);
    auto norm_weight_desc = sgl_cann::tensor_descriptor(norm_weight, ACL_BF16);
    auto conv_out_desc = sgl_cann::tensor_descriptor(conv_out, ACL_BF16);
    auto out_desc = sgl_cann::tensor_descriptor(out, ACL_BF16);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    // Argument order is inputs, attributes, outputs. The state outputs reuse the
    // incoming state descriptors so the update lands in the caller's cache.
    const auto status = query(
        qkv_desc.get(), z_desc.get(), b_desc.get(), a_desc.get(), conv_weight_desc.get(), conv_state_desc.get(),
        a_log_desc.get(), dt_bias_desc.get(), ssm_state_desc.get(), read_desc.get(), write_desc.get(),
        norm_weight_desc.get(), static_cast<bool>(fla_ssm_state_layout), conv_out_desc.get(), conv_state_desc.get(),
        ssm_state_desc.get(), out_desc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "MegaGdnDecode workspace query failed: ", aclGetRecentErrMsg());

    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, qkv.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    auto aclStream = stream.stream(false);
    // The queue keeps every descriptor and tensor alive past this call.
    std::vector<at::Tensor> tensors{qkv, z, bias_term, decay_term, conv_weight, conv_state, a_log, dt_bias,
                                    ssm_state, read_indices, write_indices, norm_weight, conv_out, out, workspace};
    std::vector<std::shared_ptr<aclTensor>> descriptors{
        qkv_desc,   z_desc,         b_desc,          a_desc,          conv_weight_desc, conv_state_desc,
        a_log_desc, dt_bias_desc,   ssm_state_desc,  read_desc,       write_desc,       norm_weight_desc,
        conv_out_desc, out_desc};
    auto launch = [tensors, descriptors, workspace, workspaceSize, executor, aclStream]() -> int {
        const auto result =
            execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "MegaGdnDecode ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglMegaGdnDecode", launch);
    return {conv_out, out};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mega_gdn_decode(Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_weight, "
        "Tensor(a!) conv_state, Tensor a_log, Tensor dt_bias, Tensor(b!) ssm_state, "
        "Tensor read_indices, Tensor write_indices, Tensor norm_weight, "
        "bool fla_ssm_state_layout=True) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mega_gdn_decode", &mega_gdn_decode);
}
