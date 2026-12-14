// Host tiling for the strided (B=1..32) fused GDN decode step.
// The state ports are flat storage spans; numSlots and the two slot strides come
// from attributes because they describe the caller's page pool, not the shape of
// the span passed as input.
#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "../op_kernel/mega_gdn_decode_strided_batch_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kConvTaps = kConvStateLen + 1;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxNumKHeads = 16;
constexpr int64_t kMinUbBytes = 178688;

bool Shape(const gert::Shape &shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t index = 0;
    for (auto dim : dims) {
        if (shape.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

// A span must be large enough for every addressed slot and must not overflow.
bool Fits(int64_t slots, int64_t stride, int64_t row, int64_t elementBytes, int64_t capacity)
{
    if (slots < 1 || slots > std::numeric_limits<int32_t>::max() || stride < row) {
        return false;
    }
    const int64_t maxElements = std::numeric_limits<int64_t>::max() / elementBytes;
    if (slots - 1 > (maxElements - row) / stride) {
        return false;
    }
    return (slots - 1) * stride + row <= capacity;
}

}  // namespace

static ge::graphStatus TilingMegaGdnDecodeStridedBatch(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *slots = attrs->GetAttrPointer<int64_t>(0);
    const auto *convStride = attrs->GetAttrPointer<int64_t>(1);
    const auto *ssmStride = attrs->GetAttrPointer<int64_t>(2);
    const auto *flaSsmStateLayout = attrs->GetAttrPointer<bool>(3);
    if (slots == nullptr || convStride == nullptr || ssmStride == nullptr || flaSsmStateLayout == nullptr) {
        return ge::GRAPH_FAILED;
    }
    constexpr std::array<ge::DataType, 12> types = {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                                    ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
                                                    ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16};
    for (size_t index = 0; index < types.size(); ++index) {
        if (context->GetInputShape(index) == nullptr || context->GetInputDesc(index) == nullptr ||
            context->GetInputDesc(index)->GetDataType() != types[index]) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto &qkv = context->GetInputShape(0)->GetStorageShape();
    const auto &z = context->GetInputShape(1)->GetStorageShape();
    if (qkv.GetDimNum() != 2 || qkv.GetDim(0) < 1 || qkv.GetDim(0) > kMaxBatchSize || z.GetDimNum() != 3 ||
        z.GetDim(0) != qkv.GetDim(0) || z.GetDim(2) != kHeadDim) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = qkv.GetDim(0);
    const int64_t numVHeads = z.GetDim(1);
    const int64_t convDim = qkv.GetDim(1);
    const int64_t qkWidth = convDim - numVHeads * kHeadDim;
    if (qkWidth < 2 * kHeadDim || qkWidth % (2 * kHeadDim) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numKHeads = qkWidth / (2 * kHeadDim);
    if (numKHeads < 1 || numKHeads > kMaxNumKHeads || (numKHeads & (numKHeads - 1)) != 0 ||
        numVHeads % numKHeads != 0 || numVHeads / numKHeads < 1 || numVHeads / numKHeads > 4) {
        return ge::GRAPH_FAILED;
    }
    const auto &conv = context->GetInputShape(5)->GetStorageShape();
    const auto &ssm = context->GetInputShape(8)->GetStorageShape();
    const int64_t ssmRow = numVHeads * kHeadDim * kHeadDim;
    if (conv.GetDimNum() != 1 || ssm.GetDimNum() != 1 ||
        !Fits(*slots, *convStride, kConvStateLen * convDim, 2, conv.GetDim(0)) ||
        !Fits(*slots, *ssmStride, ssmRow, 4, ssm.GetDim(0)) ||
        !Shape(context->GetInputShape(2)->GetStorageShape(), {batch, numVHeads}) ||
        !Shape(context->GetInputShape(3)->GetStorageShape(), {batch, numVHeads}) ||
        !Shape(context->GetInputShape(4)->GetStorageShape(), {kConvTaps, convDim}) ||
        !Shape(context->GetInputShape(6)->GetStorageShape(), {numVHeads}) ||
        !Shape(context->GetInputShape(7)->GetStorageShape(), {numVHeads}) ||
        !Shape(context->GetInputShape(9)->GetStorageShape(), {batch}) ||
        !Shape(context->GetInputShape(10)->GetStorageShape(), {batch}) ||
        !Shape(context->GetInputShape(11)->GetStorageShape(), {kHeadDim})) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    // The strided Kernel uses Ascend950 vector primitives only.
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize < kMinUbBytes) {
        return ge::GRAPH_FAILED;
    }

    const SglMegaGdnDecodeStridedBatchTilingData tiling{batch, numKHeads, numVHeads, *slots, *convStride,
                                                        *ssmStride};
    auto *raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tiling)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));

    context->SetTilingKey((batch == 1 ? 2 : 1) + (*flaSsmStateLayout ? 0 : 10));
    // Two value heads share one convolution tile in the B=1 packing.
    const int64_t tasks = std::max((convDim / kHeadDim) * ((batch + 1) / 2), batch * numVHeads);
    context->SetBlockDim(std::min<uint32_t>(static_cast<uint32_t>(tasks), platform.GetCoreNumAiv()));
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglMegaGdnDecodeStridedBatch)
    .Tiling(TilingMegaGdnDecodeStridedBatch);
}  // namespace optiling
