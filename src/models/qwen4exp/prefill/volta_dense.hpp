#pragma once

#include "basalt/models/qwen4exp/prefill/gemm.hpp"

namespace basalt::prefill::volta {

// BASALT_VOLTA_DENSE=1: A3B with the Volta BF16-through-FP16 path on every card.
bool enabled();

// A3B only. These write FP16 *after* BF16 rounding, not the direct FP16 image
// used by the native projections. A non-null bo also applies the residual write.
void norm(float* R, const float* bo, const float* inj, const float* w, float eps, float* rs,
          uint16_t* x, int64_t rows, void* stream);
void silu(const float* lo, uint16_t* x, int64_t rows, void* stream);
void mix(const float* R, const float* rs, const float* w, const float* gates, float* out,
         uint16_t* bf, uint16_t* half, uint16_t* image, int64_t rows, void* stream);
void prepare(const float* src, uint16_t* image, int64_t n, void* stream);
void convert(const uint16_t* src, uint16_t* image, int64_t n, void* stream);

// Prepared activation, BF16 or owned HC8 weight. The caller checks the entire
// weight fits dequant scratch. Keep Gemm::bf16's row boundaries on both cards.
void project(Gemm& gm, const uint16_t* x, const uint16_t* w, float* y,
             int64_t rows, int64_t n, int64_t k, int64_t ld = 0);

// Only projection calls issued synchronously by this half can borrow its
// collapse image. No pointer survives a return, a relayout or a cancelled run;
// a different GEMM/stream (including a parallel shared expert) sees real BF16.
struct MixedImage {
    Gemm& gemm;
    const uint16_t* bf;
    const uint16_t* image;
    int64_t rows;
    static inline thread_local const MixedImage* current = nullptr;
    const MixedImage* previous = current;
    MixedImage(Gemm& gm, const uint16_t* src, const uint16_t* fp16, int64_t t)
        : gemm(gm), bf(src), image(fp16), rows(t) { current = this; }
    MixedImage(const MixedImage&) = delete;
    MixedImage& operator=(const MixedImage&) = delete;
    ~MixedImage() { current = previous; }
};

}  // namespace basalt::prefill::volta
