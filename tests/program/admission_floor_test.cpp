#include "admission.hpp"

#include <cstdio>
#include <limits>

using basalt::models::qwen4exp::serve::admission_floor_slots;
using basalt::models::qwen4exp::serve::kPrefillGrowth;
using basalt::models::qwen4exp::serve::prefill_limit;

int main() {
    constexpr int64_t floor = 320, split = 762, read = 32768;
    const bool ok = admission_floor_slots(floor, split, read, read, 1) == split &&
                    admission_floor_slots(floor, split, read - 1, read, 1) == floor &&
                    admission_floor_slots(floor, split, read, read, 0) == floor &&
                    admission_floor_slots(floor, 0, read, read, 1) == floor &&
                    admission_floor_slots(900, split, read, read, 1) == 900;
    if (!ok) std::printf("admission floor regression\n");
    const int64_t max = std::numeric_limits<int64_t>::max();
    const bool growth_ok = prefill_limit(0, 3 * kPrefillGrowth) == kPrefillGrowth &&
                           prefill_limit(kPrefillGrowth, 3 * kPrefillGrowth) == 2 * kPrefillGrowth &&
                           prefill_limit(kPrefillGrowth + 1, 3 * kPrefillGrowth) == 2 * kPrefillGrowth &&
                           prefill_limit(kPrefillGrowth - 1, 3 * kPrefillGrowth) == kPrefillGrowth &&
                           prefill_limit(10, 15) == 15 &&
                           prefill_limit(kPrefillGrowth, kPrefillGrowth + 1) == kPrefillGrowth + 1 &&
                           prefill_limit(0, kPrefillGrowth) == kPrefillGrowth &&
                           prefill_limit(kPrefillGrowth, kPrefillGrowth) == kPrefillGrowth &&
                           prefill_limit(kPrefillGrowth + 1, kPrefillGrowth) == kPrefillGrowth &&
                           prefill_limit(max - 1, max) == max;
    if (!growth_ok) std::printf("prefill growth regression\n");
    return ok && growth_ok ? 0 : 1;
}
