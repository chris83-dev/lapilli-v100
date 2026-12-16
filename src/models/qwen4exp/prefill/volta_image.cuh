#pragma once

#include "basalt/kernels/f16_bits.hpp"

namespace basalt::prefill::volta {
// Gemm::bf16_to_f16 on a BF16 word. A normal FP16 needs only an exponent
// rebias and a shift. Preserve signed zero, quiet NaNs and infinities. For the
// subnormal interval use the same moving rounding point as the scalar path.
__device__ __forceinline__ uint16_t image_bits(uint16_t h) {
    const unsigned sign = h & 0x8000u, mag = h & 0x7fffu;
    if (mag - 0x3880u < 0x4780u - 0x3880u) return sign | ((mag - 0x3800u) << 3);
    if (mag < 0x3300u) return sign;
    if (mag >= 0x4780u && mag < 0x7f80u) return sign | 0x7bffu;
    return basalt::kernels::f16_from_f32(__uint_as_float((unsigned) h << 16));
}
}  // namespace basalt::prefill::volta
