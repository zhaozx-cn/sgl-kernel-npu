// Native CANN interface for the strided (B=1..32) fused GDN decode step.
// State is addressed through flat storage spans plus explicit slot strides.
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"

namespace ops {
class SglMegaGdnDecodeStridedBatch : public OpDef
{
public:
    explicit SglMegaGdnDecodeStridedBatch(const char *name) : OpDef(name)
    {
        // The declaration order is the generated ACLNN argument order: packed
        // activations, state spans, FP32 decay weights, recurrent span, int32
        // indices, then the norm weight.
        for (const auto *input : {"qkv", "z", "b", "a", "convWeight", "convState"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const auto *input : {"aLog", "dtBias", "ssmState"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const auto *input : {"readStateIndices", "writeStateIndices"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("normWeight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("numSlots").AttrType(REQUIRED).Int();
        this->Attr("convSlotStride").AttrType(REQUIRED).Int();
        this->Attr("ssmSlotStride").AttrType(REQUIRED).Int();
        this->Attr("flaSsmStateLayout").AttrType(OPTIONAL).Bool(false);

        this->Output("convOut")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("convStateOut")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("ssmStateOut")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // The strided addressing relies on Ascend950 vector primitives only.
        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
    }
};
OP_ADD(SglMegaGdnDecodeStridedBatch);
}  // namespace ops
