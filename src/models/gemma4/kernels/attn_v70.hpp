// src/models/gemma4/kernels/attn_v70.hpp - (Lapilli, V100) the attention's launches on Volta's own tensor cores (attn_v70.cu), taken by
// attn_prompt and attn_decode on such a card (volta_card).
#pragma once

#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::gemma4 {

/// Whether the card is a V100 (sm_70 to sm_74) and BASALT_G4_ATTN (read once) does not turn these launches off (=0: attn_mma.cu's).
bool attn_v70_on();

/// attn_prompt's rows over an fp16 cache whose keys are stored: [cap][n_kv][hd] K and V, key p in cell p % cap.
struct PromptV70 {
    const float* q = nullptr;
    const __half* k = nullptr;
    const __half* v = nullptr;
    float* out = nullptr;
    int64_t pos0 = 0, span_end = 0, cap = 0;
    int64_t cs = 0, vcs = 0;   // (v0.13) SegKv's: bytes from a cell to the next with the KV pool (0: [cap][n_kv][hd])
    int n_head = 0, n_kv = 0, window = 0;
};
void attn_prompt_v70(const PromptV70& a, int hd, int rows, cudaStream_t st);

/// attn_decode's rows over an fp16 cache: a window layer's of head width 256 (stored keys) or a full layer's of 512 whose keys are its
/// values.  False: another shape or cache (attn_mma.cu's chunks).
struct DecodeV70 {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    const __half* k = nullptr;
    const __half* v = nullptr;
    const float *k_norm = nullptr, *rope_lo = nullptr, *rope_hi = nullptr;
    float* part = nullptr;
    float* out = nullptr;
    void* act = nullptr;
    int64_t cap = 0;
    int64_t cs = 0, vcs = 0;   // (v0.13) SegKv's: bytes from a cell to the next with the KV pool (0: [cap][n_kv][hd])
    int n_head = 0, n_kv = 0, window = 0, rot = 0;
};
bool attn_decode_v70(const Attn& d, int rows, cudaStream_t st);

}  // namespace basalt::models::gemma4
