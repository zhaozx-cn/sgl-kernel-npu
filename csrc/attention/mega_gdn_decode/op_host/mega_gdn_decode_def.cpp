// Native CANN interface for the fused non-speculative GDN decode step.
// Shape inference lives in mega_gdn_decode_infer.cpp and tiling in
// mega_gdn_decode_tiling.cpp; only the port contract is declared here.
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"

namespace ops {
class SglMegaGdnDecode : public OpDef
{
public:
    explicit SglMegaGdnDecode(const char *name) : OpDef(name)
    {
        // The declaration order is the generated ACLNN argument order: packed
        // activations, convolution state, FP32 decay weights, recurrent state,
        // int32 indices, then the norm weight. The Kernel entry and the Torch
        // adapter use this same order.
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
        // true selects the FLA [slot, nv, k, v] recurrent layout.
        this->Attr("flaSsmStateLayout").AttrType(OPTIONAL).Bool(true);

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

        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
    }
};
OP_ADD(SglMegaGdnDecode);
}  // namespace ops
