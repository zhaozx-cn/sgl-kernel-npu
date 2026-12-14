// Shape inference only reads tensor metadata; no Torch or device values.
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeMegaGdnDecode(gert::InferShapeContext *context)
{
    const gert::Shape *qkvShape = context->GetInputShape(0);
    const gert::Shape *zShape = context->GetInputShape(1);
    const gert::Shape *convStateShape = context->GetInputShape(5);
    const gert::Shape *ssmStateShape = context->GetInputShape(8);
    auto *convOutShape = context->GetOutputShape(0);
    auto *convStateOutShape = context->GetOutputShape(1);
    auto *ssmStateOutShape = context->GetOutputShape(2);
    auto *outShape = context->GetOutputShape(3);
    if (!qkvShape || !zShape || !convStateShape || !ssmStateShape || !convOutShape || !convStateOutShape ||
        !ssmStateOutShape || !outShape) {
        return ge::GRAPH_FAILED;
    }
    // The convolution output keeps the packed QKV width, the gated output the
    // z width, and both state outputs the incoming slot geometry.
    *convOutShape = *qkvShape;
    *convStateOutShape = *convStateShape;
    *ssmStateOutShape = *ssmStateShape;
    *outShape = *zShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnDecode(gert::InferDataTypeContext *context)
{
    // BF16 activations and convolution state, FP32 recurrent state.
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(5));
    context->SetOutputDataType(2, context->GetInputDataType(8));
    context->SetOutputDataType(3, context->GetInputDataType(1));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SglMegaGdnDecode)
    .InferShape(InferShapeMegaGdnDecode)
    .InferDataType(InferDataTypeMegaGdnDecode);
}  // namespace ops
