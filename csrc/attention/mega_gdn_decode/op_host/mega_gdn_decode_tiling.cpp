// Host tiling for the fused GDN decode step. Both the arch22 and the Ascend950
// implementation share one OpDef and one tiling transport; only the tiling-key
// selection and block-dimension arithmetic differ.
#include <algorithm>
#include <cstring>

#include "../op_kernel/mega_gdn_decode_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "mega_gdn_decode_tiling_a5.inc"

namespace optiling {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr int64_t kMaxBatchSize = 32;
constexpr size_t kFlaSsmStateLayoutAttr = 0;
constexpr uint64_t kNonFlaTilingKeyOffset = 10;

bool IsSupportedShape(int64_t numKHeads, int64_t numVHeads)
{
    if (numKHeads < 1 || numKHeads > 16 || (numKHeads & (numKHeads - 1)) != 0 || numVHeads % numKHeads != 0) {
        return false;
    }
    const int64_t vHeadsPerK = numVHeads / numKHeads;
    return vHeadsPerK >= 1 && vHeadsPerK <= 4;
}

ge::graphStatus GetShapeInfo(gert::TilingContext *context, int64_t &batchSize, int64_t &convTileCount, int64_t &numVHeads,
                             int64_t &numKHeads)
{
    const auto *qkvShape = context->GetInputShape(0);
    const auto *zShape = context->GetInputShape(1);
    const auto *convWeightShape = context->GetInputShape(4);
    const auto *convStateShape = context->GetInputShape(5);
    const auto *ssmStateShape = context->GetInputShape(8);
    const auto *readStateIndicesShape = context->GetInputShape(9);
    const auto *writeStateIndicesShape = context->GetInputShape(10);
    if (qkvShape == nullptr || zShape == nullptr || convWeightShape == nullptr || convStateShape == nullptr ||
        ssmStateShape == nullptr || readStateIndicesShape == nullptr || writeStateIndicesShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &qkv = qkvShape->GetStorageShape();
    const gert::Shape &z = zShape->GetStorageShape();
    const gert::Shape &convWeight = convWeightShape->GetStorageShape();
    const gert::Shape &convState = convStateShape->GetStorageShape();
    const gert::Shape &ssmState = ssmStateShape->GetStorageShape();
    const gert::Shape &readStateIndices = readStateIndicesShape->GetStorageShape();
    const gert::Shape &writeStateIndices = writeStateIndicesShape->GetStorageShape();
    if (qkv.GetDimNum() != 2 || z.GetDimNum() != 3 || convWeight.GetDimNum() != 2 || convState.GetDimNum() != 3 ||
        ssmState.GetDimNum() != 4 || readStateIndices.GetDimNum() != 1 || writeStateIndices.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    batchSize = qkv.GetDim(0);
    const int64_t convDim = qkv.GetDim(1);
    numVHeads = z.GetDim(1);
    const int64_t qkWidth = convDim - numVHeads * kHeadDim;
    if (batchSize < 1 || batchSize > kMaxBatchSize || convDim <= 0 || convDim % kHeadDim != 0 || qkWidth <= 0 ||
        qkWidth % (2 * kHeadDim) != 0 || z.GetDim(0) != batchSize || z.GetDim(2) != kHeadDim ||
        convWeight.GetDim(0) != 4 || convWeight.GetDim(1) != convDim || convState.GetDim(0) < 1 ||
        convState.GetDim(0) > kMaxNumCacheSlots || convState.GetDim(1) != kConvStateLen ||
        convState.GetDim(2) != convDim || ssmState.GetDim(0) != convState.GetDim(0) ||
        ssmState.GetDim(1) != numVHeads || ssmState.GetDim(2) != kHeadDim || ssmState.GetDim(3) != kHeadDim ||
        readStateIndices.GetDim(0) != batchSize || writeStateIndices.GetDim(0) != batchSize) {
        return ge::GRAPH_FAILED;
    }

    numKHeads = qkWidth / (2 * kHeadDim);
    if (!IsSupportedShape(numKHeads, numVHeads)) {
        return ge::GRAPH_FAILED;
    }
    convTileCount = convDim / kHeadDim;
    return ge::GRAPH_SUCCESS;
}

// One writer keeps the Host/Kernel transport byte-identical for both paths.
ge::graphStatus StoreTiling(gert::TilingContext *context, int64_t batchSize, int64_t numKHeads, int64_t numVHeads)
{
    const SglMegaGdnDecodeTilingData tiling{batchSize, numKHeads, numVHeads};
    auto *raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tiling)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus MegaGdnDecodeTiling(gert::TilingContext *context)
{
    if (platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetSocVersion() ==
        platform_ascendc::SocVersion::ASCEND950) {
        return gdn_a5_backend::optiling::MegaGdnDecodeTiling(context);
    }

    int64_t batchSize = 0;
    int64_t convTileCount = 0;
    int64_t numVHeads = 0;
    int64_t numKHeads = 0;
    if (GetShapeInfo(context, batchSize, convTileCount, numVHeads, numKHeads) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (StoreTiling(context, batchSize, numKHeads, numVHeads) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto *attrs = context->GetAttrs();
    const bool *flaSsmStateLayout = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
    if (flaSsmStateLayout == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t tilingKey = batchSize == 1 ? 2 : 1;
    if (!*flaSsmStateLayout) {
        tilingKey += kNonFlaTilingKeyOffset;
    }
    context->SetTilingKey(tilingKey);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aicCoreNum = platform.GetCoreNumAic();
    const uint32_t aivCoreNum = platform.GetCoreNumAiv();
    const uint32_t headCount = static_cast<uint32_t>(batchSize * numVHeads);
    const uint32_t convTaskCount = static_cast<uint32_t>(convTileCount);
    // B=1 reuses every Q/K pair across two value heads, so its vector load is
    // half a convolution tile.
    const uint32_t taskCount = batchSize == 1 ? std::max((convTaskCount + 1) / 2, headCount)
                                              : std::max(convTaskCount, headCount);
    const uint32_t usedAivCoreNum = std::min(taskCount, aivCoreNum);
    const uint32_t blockDim = platform.CalcTschBlockDim(usedAivCoreNum, aicCoreNum, aivCoreNum);
    if (blockDim == 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(blockDim);
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglMegaGdnDecode).Tiling(MegaGdnDecodeTiling);
}  // namespace optiling

