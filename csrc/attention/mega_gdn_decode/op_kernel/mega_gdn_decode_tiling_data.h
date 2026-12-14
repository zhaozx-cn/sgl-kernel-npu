// Shared, fixed-width CANN transport for the MegaGdnDecode launch parameters.
// Host tiling fills exactly this layout with memcpy; the Kernel reads it back
// through GET_TILING_DATA, so the two sides must stay byte-identical.
#ifndef SGL_CANN_MEGA_GDN_DECODE_TILING_DATA_H
#define SGL_CANN_MEGA_GDN_DECODE_TILING_DATA_H

#include <cstdint>

namespace optiling {
struct SglMegaGdnDecodeTilingData {
    int64_t batch_size;
    int64_t num_k_heads;
    int64_t num_v_heads;
};
static_assert(sizeof(SglMegaGdnDecodeTilingData) == 3 * sizeof(int64_t),
              "Host and Kernel must share the scalar launch layout");
}  // namespace optiling
#endif
