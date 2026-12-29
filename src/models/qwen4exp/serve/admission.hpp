// src/models/qwen4exp/serve/admission.hpp - how far a request's KV may take the expert cache down.
//
// The cache never goes below the slots a 256-token prompt chunk needs, so any prompt can be read.  A read admitted
// beside other slots' cells that leaves the cache only that floor reads in chunks of 256 tokens on CUDA0 alone (the
// layer split reads chunks of kSplitMinChunk and more), several times slower, while the slots beside it starve behind
// it; those slots end and give their cells back, so the read waits for room instead.  Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The smallest chunk the prompt split reads across the cards: a part whose chunk is below it is read on CUDA0 alone.
constexpr int64_t kSplitMinChunk = 4096;

/// The positions a cold prompt's KV is backed in steps of while it reads (Session::kv_admit): a long prompt reads with the
/// larger expert cache and its wider chunks until the KV needs the room.
constexpr int64_t kPrefillGrowth = 32768;

/// The device memory the admission of a deferred read keeps beside the reserve and the window headroom, for the kernels the read
/// loads on first use.
constexpr int64_t kLazyKernelsMib = 96;

/// How far the read going on from position `at` toward `target` backs its KV next: to the end of the growth step `at` is in,
/// or to `target` when that is within the step.
inline int64_t prefill_limit(int64_t at, int64_t target) {
    if (at >= target) return target;
    const int64_t remaining = kPrefillGrowth - at % kPrefillGrowth;
    return target - at <= remaining ? target : at + remaining;
}

/// The slots the cache keeps for a fit that backs `new_cells` more cells of KV beside `peers` other slots that hold cells.
/// `floor`: the cache's floor for any prompt; `split_floor`: the slots of a chunk of kSplitMinChunk (0 without a layer
/// split); `read_cells`: the new cells from which the fit is a read's (a window's grow backs a few more than its slot holds).
inline int64_t admission_floor_slots(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells, int peers) {
    return peers > 0 && new_cells >= read_cells ? std::max(floor, split_floor) : floor;
}

}  // namespace basalt::models::qwen4exp::serve
