// Torch bridge for the strided (B=1..32) fused GDN decode operator.
//
// The page pool keeps its slots apart by an opaque stride, so the Kernel receives
// one flat storage span per state tensor plus the slot count and both strides as
// attributes. No gather or scatter of the state is needed, and the updated state
// is written back through the same span because the output ports reuse the input
// descriptors.
#include "aclnn_runtime.h"
#include "aclnn_sgl_mega_gdn_decode_strided_batch.h"
#include <torch/library.h>

#include <limits>
#include <vector>

namespace {

// A view of the complete addressed span, keeping the original storage offset.
// The Kernel walks slots with the explicit stride instead of tensor strides.
at::Tensor storage_span(const at::Tensor &state)
{
    TORCH_CHECK(state.dim() >= 2 && state.size(0) > 0, "mega_gdn_decode state needs at least one slot");
    int64_t row = 1;
    for (int64_t dim = state.dim(); dim-- > 1;) {
        TORCH_CHECK(state.stride(dim) == row, "mega_gdn_decode state inner dimensions must be contiguous");
        row *= state.size(dim);
    }
    const int64_t stride = state.stride(0);
    TORCH_CHECK(stride >= row, "mega_gdn_decode state slots must not overlap");
    const int64_t maxElements = std::numeric_limits<int64_t>::max() / state.element_size();
    TORCH_CHECK(state.size(0) - 1 <= (maxElements - row) / stride, "mega_gdn_decode state span is too large");
    return state.as_strided({(state.size(0) - 1) * stride + row}, {1}, state.storage_offset());
}

void check_mega_gdn_decode_strided_batch(const at::Tensor &qkv, const at::Tensor &z, const at::Tensor &b,
                                         const at::Tensor &a, const at::Tensor &conv_weight,
                                         const at::Tensor &conv_state, const at::Tensor &a_log,
                                         const at::Tensor &dt_bias, const at::Tensor &ssm_state,
                                         const at::Tensor &read_indices, const at::Tensor &write_indices,
                                         const at::Tensor &norm_weight)
{
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1, "mega_gdn_decode requires an NPU qkv");
    for (const auto &tensor : {qkv, z, b, a, conv_weight, a_log, dt_bias, read_indices, write_indices, norm_weight}) {
        TORCH_CHECK(tensor.device() == qkv.device(), "mega_gdn_decode tensors must share one NPU");
        TORCH_CHECK(tensor.is_contiguous(), "mega_gdn_decode requires contiguous dense inputs");
    }
    for (const auto &tensor : {conv_state, ssm_state}) {
        TORCH_CHECK(tensor.device() == qkv.device(), "mega_gdn_decode state must share the activation NPU");
    }
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(0) >= 1 && qkv.size(0) <= 32,
                "mega_gdn_decode_strided_batch requires packed qkv [B, (2*nk+nv)*128] with 1 <= B <= 32");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == qkv.size(0) && z.size(2) == 128,
                "mega_gdn_decode requires z [B, nv, 128] matching qkv rows");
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
    for (const auto &tensor : {qkv, z, b, a, conv_weight, norm_weight}) {
        TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, "mega_gdn_decode requires BF16 activations");
    }
    TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16, "mega_gdn_decode requires a BF16 conv state");
    for (const auto &tensor : {a_log, dt_bias, ssm_state}) {
        TORCH_CHECK(tensor.scalar_type() == at::kFloat, "mega_gdn_decode requires FP32 decay weights and state");
    }
    for (const auto &tensor : {read_indices, write_indices}) {
        TORCH_CHECK(tensor.scalar_type() == at::kInt, "mega_gdn_decode indices must be int32");
    }
}

std::tuple<at::Tensor, at::Tensor> mega_gdn_decode_strided_batch(
    const at::Tensor &qkv, const at::Tensor &z, const at::Tensor &b, const at::Tensor &a,
    const at::Tensor &conv_weight, const at::Tensor &conv_state, const at::Tensor &a_log, const at::Tensor &dt_bias,
    const at::Tensor &ssm_state, const at::Tensor &read_indices, const at::Tensor &write_indices,
    const at::Tensor &norm_weight, bool fla_ssm_state_layout)
{
    check_mega_gdn_decode_strided_batch(qkv, z, b, a, conv_weight, conv_state, a_log, dt_bias, ssm_state,
                                        read_indices, write_indices, norm_weight);

    static auto query = reinterpret_cast<decltype(&aclnnSglMegaGdnDecodeStridedBatchGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMegaGdnDecodeStridedBatchGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglMegaGdnDecodeStridedBatch)>(
        sgl_cann::op_api_symbol("aclnnSglMegaGdnDecodeStridedBatch"));

    auto conv_span = storage_span(conv_state);
    auto ssm_span = storage_span(ssm_state);
    const int64_t num_slots = conv_state.size(0);
    const int64_t conv_slot_stride = conv_state.stride(0);
    const int64_t ssm_slot_stride = ssm_state.stride(0);

    auto conv_out = at::empty_like(qkv, at::MemoryFormat::Contiguous);
    auto out = at::empty_like(z, at::MemoryFormat::Contiguous);

    auto qkv_desc = sgl_cann::tensor_descriptor(qkv, ACL_BF16);
    auto z_desc = sgl_cann::tensor_descriptor(z, ACL_BF16);
    auto b_desc = sgl_cann::tensor_descriptor(b, ACL_BF16);
    auto a_desc = sgl_cann::tensor_descriptor(a, ACL_BF16);
    auto conv_weight_desc = sgl_cann::tensor_descriptor(conv_weight, ACL_BF16);
    auto conv_span_desc = sgl_cann::tensor_descriptor(conv_span, ACL_BF16);
    auto a_log_desc = sgl_cann::tensor_descriptor(a_log, ACL_FLOAT);
    auto dt_bias_desc = sgl_cann::tensor_descriptor(dt_bias, ACL_FLOAT);
    auto ssm_span_desc = sgl_cann::tensor_descriptor(ssm_span, ACL_FLOAT);
    auto read_desc = sgl_cann::tensor_descriptor(read_indices, ACL_INT32);
    auto write_desc = sgl_cann::tensor_descriptor(write_indices, ACL_INT32);
    auto norm_weight_desc = sgl_cann::tensor_descriptor(norm_weight, ACL_BF16);
    auto conv_out_desc = sgl_cann::tensor_descriptor(conv_out, ACL_BF16);
    auto out_desc = sgl_cann::tensor_descriptor(out, ACL_BF16);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    // Argument order is inputs, attributes, outputs. The state outputs reuse the
    // span descriptors, so the update lands in the caller's page pool.
    const auto status = query(
        qkv_desc.get(), z_desc.get(), b_desc.get(), a_desc.get(), conv_weight_desc.get(), conv_span_desc.get(),
        a_log_desc.get(), dt_bias_desc.get(), ssm_span_desc.get(), read_desc.get(), write_desc.get(),
        norm_weight_desc.get(), num_slots, conv_slot_stride, ssm_slot_stride,
        static_cast<bool>(fla_ssm_state_layout), conv_out_desc.get(), conv_span_desc.get(), ssm_span_desc.get(),
        out_desc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "MegaGdnDecodeStridedBatch workspace query failed: ", aclGetRecentErrMsg());

    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, qkv.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    auto aclStream = stream.stream(false);
    std::vector<at::Tensor> tensors{qkv, z,         b,            a,        conv_weight, conv_state,
                                    a_log, dt_bias, ssm_state,    read_indices, write_indices, norm_weight,
                                    conv_out, out,  workspace};
    std::vector<std::shared_ptr<aclTensor>> descriptors{
        qkv_desc,     z_desc,        b_desc,        a_desc,       conv_weight_desc, conv_span_desc,
        a_log_desc,   dt_bias_desc,  ssm_span_desc, read_desc,    write_desc,       norm_weight_desc,
        conv_out_desc, out_desc};
    auto launch = [tensors, descriptors, workspace, workspaceSize, executor, aclStream]() -> int {
        const auto result =
            execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "MegaGdnDecodeStridedBatch ACLNN execution failed: ",
                    aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglMegaGdnDecodeStridedBatch", launch);
    return {conv_out, out};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mega_gdn_decode_strided_batch(Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_weight, "
        "Tensor(a!) conv_state, Tensor a_log, Tensor dt_bias, Tensor(b!) ssm_state, "
        "Tensor read_indices, Tensor write_indices, Tensor norm_weight, "
        "bool fla_ssm_state_layout=False) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mega_gdn_decode_strided_batch", &mega_gdn_decode_strided_batch);
}
