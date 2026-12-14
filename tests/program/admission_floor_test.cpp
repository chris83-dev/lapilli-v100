#include "admission.hpp"

#include <cstdio>

using basalt::models::qwen4exp::serve::admission_floor_slots;

int main() {
    constexpr int64_t floor = 320, split = 762, read = 32768;
    const bool ok = admission_floor_slots(floor, split, read, read, 1) == split &&
                    admission_floor_slots(floor, split, read - 1, read, 1) == floor &&
                    admission_floor_slots(floor, split, read, read, 0) == floor &&
                    admission_floor_slots(floor, 0, read, read, 1) == floor &&
                    admission_floor_slots(900, split, read, read, 1) == 900;
    if (!ok) std::printf("admission floor regression\n");
    return ok ? 0 : 1;
}
