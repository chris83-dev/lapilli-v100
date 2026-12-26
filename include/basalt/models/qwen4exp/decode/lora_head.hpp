// include/basalt/models/qwen4exp/decode/lora_head.hpp - (Lapilli) an adapter's tables on a model's output head
// (output.weight): every placed adapter's packed A and B, as the verify window's head applies them (kernels/lora.hpp).
#pragma once

#include "basalt/kernels/lora.hpp"

#include <cstdint>

namespace basalt::core {

/// The placed adapters of the head, in increasing number: each reads the head's input rows (FP32, n_embd) and adds its
/// B (A x) to the logits' rows.  One output per adapter (the whole vocabulary), so every r0 is 0.
struct HeadLoraTables {
    int n = 0;
    int id[kernels::lora::kAdapters] = {};
    const uint16_t* a[kernels::lora::kAdapters] = {};   ///< device FP16 [rank][k], 16-byte aligned
    int rank[kernels::lora::kAdapters] = {};            ///< the padded rank, a multiple of 8
    const uint16_t* b[kernels::lora::kAdapters] = {};   ///< device FP16 [n_vocab][rank], 16-byte aligned
    float unscale[kernels::lora::kAdapters] = {};
    int hr = 0;   ///< the largest padded rank: what the kernels' h scratch holds per row and slot
};

}  // namespace basalt::core