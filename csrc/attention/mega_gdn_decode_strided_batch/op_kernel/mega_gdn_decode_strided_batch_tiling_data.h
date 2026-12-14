// Shared, fixed-width CANN transport for the strided batch decode launch.
// The state slots arrive as flat storage spans plus explicit slot strides, so
// the Kernel can address the caller's page pool without a gather or scatter.
#ifndef SGL_CANN_MEGA_GDN_DECODE_STRIDED_BATCH_TILING_DATA_H
#define SGL_CANN_MEGA_GDN_DECODE_STRIDED_BATCH_TILING_DATA_H

#include <cstdint>

namespace optiling {
struct SglMegaGdnDecodeStridedBatchTilingData {
    int64_t batch_size;
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t num_slots;
    int64_t conv_slot_stride;
    int64_t ssm_slot_stride;
};
static_assert(sizeof(SglMegaGdnDecodeStridedBatchTilingData) == 6 * sizeof(int64_t),
              "Host and Kernel must share the strided launch layout");
}  // namespace optiling
#endif
