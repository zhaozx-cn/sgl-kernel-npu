// Shared, fixed-width CANN transport for the single-request strided decode
// launch. The state slots arrive as flat storage spans plus explicit strides.
#ifndef SGL_CANN_MEGA_GDN_DECODE_STRIDED_TILING_DATA_H
#define SGL_CANN_MEGA_GDN_DECODE_STRIDED_TILING_DATA_H

#include <cstdint>

namespace optiling {
struct SglMegaGdnDecodeStridedTilingData {
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t num_slots;
    int64_t conv_slot_stride;
    int64_t ssm_slot_stride;
};
static_assert(sizeof(SglMegaGdnDecodeStridedTilingData) == 5 * sizeof(int64_t),
              "Host and Kernel must share the strided launch layout");
}  // namespace optiling
#endif
