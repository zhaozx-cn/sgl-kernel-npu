# One OpDef and one Kernel entry serve arch22 and Ascend950: the entry keeps the
# upstream internal __NPU_ARCH__ dispatch between the generic and arch35 bodies,
# and the Host tiler selects the Ascend950 tiling keys at run time.
sgl_register_operator(
    ID mega_gdn_decode
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMegaGdnDecode
    SUPPORTED_ARCHS 2201 3510
    OPDEF_SOURCES op_host/mega_gdn_decode_def.cpp
    INFER_SOURCES op_host/mega_gdn_decode_infer.cpp
    TILING_SOURCES op_host/mega_gdn_decode_tiling.cpp
    KERNEL_SOURCES op_kernel/mega_gdn_decode.cpp
    # Paths resolve against this declaration's directory, not op_kernel/.
    KERNEL_INCLUDE_DIRECTORIES op_kernel ../../../third_party/pto-isa/include
    KERNEL_COMPILE_OPTIONS "--cce-auto-sync=on" "-Wno-deprecated-declarations" "-Wno-error"
    TORCH_ADAPTER torch_adapter.cpp
)
