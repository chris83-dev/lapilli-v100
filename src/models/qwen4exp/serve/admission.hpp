// The minimum expert-cache capacity retained when admitting a prompt beside active slots.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

constexpr int64_t kSplitMinChunk = 4096;

inline int64_t admission_floor_slots(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells, int peers) {
    return peers > 0 && new_cells >= read_cells ? std::max(floor, split_floor) : floor;
}

}  // namespace basalt::models::qwen4exp::serve
