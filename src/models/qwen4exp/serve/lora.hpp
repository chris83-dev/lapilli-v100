// src/models/qwen4exp/serve/lora.hpp - (Lapilli) the head's adapters (output.weight): their tables placed on the card
// between requests (HeadLora), each slot's request mix, and the wiring into the verify windows (verify/lora.cpp).
#pragma once

#include "basalt/kernels/lora.hpp"
#include "basalt/lora/adapter.hpp"
#include "basalt/lora/pack.hpp"
#include "basalt/models/qwen4exp/decode/lora_head.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::serve {

/// The adapters placed on the head, by number: each one's packed FP16 A and B in a single allocation, and the view the
/// verify windows run with (rebuilt by every placement and drop).
struct HeadLora {
    struct Placed {
        bool on = false;
        void* buf = nullptr;
        const uint16_t* a = nullptr;   ///< device FP16 [rank][k], the rank padded to 8 with zero rows
        const uint16_t* b = nullptr;   ///< device FP16 [n_vocab][rank], the rank padded to 8 with zero columns
        int rank = 0;                  ///< the padded rank
        float unscale = 1.0f;
    };
    std::array<Placed, basalt::kernels::lora::kAdapters> at_{};
    basalt::core::HeadLoraTables view_{};   ///< the placed ones, in increasing number

    HeadLora() = default;
    ~HeadLora();
    HeadLora(const HeadLora&) = delete;
    HeadLora& operator=(const HeadLora&) = delete;

    bool placed(int n) const { return n >= 0 && n < basalt::kernels::lora::kAdapters && at_[(size_t) n].on; }
    bool any() const { return view_.n > 0; }
    const basalt::core::HeadLoraTables& view() const { return view_; }
    /// Adapter `n` fitted to the head: its one table on output.weight, packed and placed. False with `err` when nothing
    /// is placed (a table anywhere else, or no room on the card).
    bool load(int n, const basalt::lora::Fitted& f, std::string& err);
    bool drop(int n, std::string& err);
    /// The view from the placed ones.
    void rebuild();
};

}  // namespace basalt::models::qwen4exp::serve