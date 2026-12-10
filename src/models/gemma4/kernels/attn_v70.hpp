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

/// (v0.13) SegKv's strides with the KV pool: bytes from a cell to the next, K's and V's (0: [cap][n_kv][hd]).  A kernel argument
/// of its own, after the others: PromptV70 and DecodeV70 keep their v0.12 layout, the kernels without the pool their v0.12 bytes.
struct KvStrides {
    int64_t cs = 0, vcs = 0;
};

/// attn_prompt's rows over an fp16 cache whose keys are stored: [cap][n_kv][hd] K and V, key p in cell p % cap.
struct PromptV70 {
    const float* q = nullptr;
    const __half* k = nullptr;
    const __half* v = nullptr;
    float* out = nullptr;
    int64_t pos0 = 0, span_end = 0, cap = 0;
    int n_head = 0, n_kv = 0, window = 0;
};
void attn_prompt_v70(const PromptV70& a, int hd, int rows, cudaStream_t st, KvStrides pool = {});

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
    int n_head = 0, n_kv = 0, window = 0, rot = 0;
};
bool attn_decode_v70(const Attn& d, int rows, cudaStream_t st);

}  // namespace basalt::models::gemma4
