# The single-request strided entry needs explicit Ascend950 slot strides and
# vector primitives, so it is declared for arch35 only.
sgl_register_operator(
    ID mega_gdn_decode_strided
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMegaGdnDecodeStrided
    SUPPORTED_ARCHS 3510
    OPDEF_SOURCES op_host/mega_gdn_decode_strided_def.cpp
    INFER_SOURCES op_host/mega_gdn_decode_strided_infer.cpp
    TILING_SOURCES op_host/mega_gdn_decode_strided_tiling.cpp
    KERNEL_SOURCES op_kernel/mega_gdn_decode_strided.cpp
    # Paths resolve against this declaration's directory, not op_kernel/.
    KERNEL_INCLUDE_DIRECTORIES op_kernel ../../../third_party/pto-isa/include
    KERNEL_COMPILE_OPTIONS "--cce-auto-sync=on" "-Wno-deprecated-declarations" "-Wno-error"
    TORCH_ADAPTER torch_adapter.cpp
)
