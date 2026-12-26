#pragma once
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// The rows one microbatch of the layer split's pipeline takes at most (the two chains' windows each; a round of the
/// pipeline holds twice this). At 8 slots with drafts it leaves a slot four rows (its anchor and three drafts), where the
/// ordinary windows' 8 rows leave one.
inline constexpr int kPipeWindowRows = 16;

/// The rows auto_window_rows keeps when the experts cannot all stay in VRAM beside wider windows: a slot's drafts' rows
/// at least, never more than the slots' whole windows.
inline int floor_window_rows(int batch, int spec) {
    using namespace basalt::kernels;
    return std::min(verify_window_rows(batch, spec), std::max({spec, std::min(batch, kVerifyHostMaxT), 2}));
}

/// The rows a microbatch of the layer split's pipeline wants for `batch` slots: half the slots' whole draft windows, up to
/// kPipeWindowRows; 0 without a second slot or without drafts. A figure no wider than the ordinary windows' rows widens
/// nothing (the caller compares them).
inline int pipe_window_rows(int batch, int spec) {
    using namespace basalt::kernels;
    if (batch < 2 || spec < 2) return 0;
    return std::min(kPipeWindowRows, basalt::model::batch_window_rows((batch + 1) / 2, kVerifySegMaxT, kVerifyMaxT));
}

/// The layer cut's allowance on each card for the pipeline's wider windows: both chains' verifiers grow with the rows,
/// counted at 6 MiB a row (cache_size and cache_fill price the exact buffers later).
inline int64_t pipe_wide_cut_mib(int batch, int spec) {
    constexpr int64_t kWindowRowMib = 6;
    return 2 * std::max(0, pipe_window_rows(batch, spec) - floor_window_rows(batch, spec)) * kWindowRowMib;
}

/// Batch window row count for an auto-sized expert cache: every slot's whole draft window when every expert fits beside
/// it, else the widest step that keeps every expert resident. When experts already spill at the minimum floor, keeps up
/// to the device-planned MoE tail's row cap (bounded by slots x spec and a small share of available VRAM) so partial-
/// resident cards do not throttle 2-8 slot rounds down to one window of solo rows.
template<class WindowBytes>
inline int auto_window_rows(int batch, int spec, int64_t k_routed, bool batch_windows, bool multi_gpu,
                            int64_t avail_bytes, int64_t expert_total_bytes, WindowBytes&& window_b) {
    using namespace basalt::kernels;
    const int want = verify_window_rows(batch, spec);
    const int min_floor = floor_window_rows(batch, spec);
    for (int r = want; r > min_floor; r -= kVerifySegMaxT)
        if (avail_bytes - (int64_t) window_b(r) >= expert_total_bytes) return r;
    if (avail_bytes - (int64_t) window_b(min_floor) >= expert_total_bytes) return min_floor;
    if (!batch_windows || multi_gpu || spec <= 1) return min_floor;
    const int dm_cap = std::min(kVerifyDmMaxRows, (int) (kDmCap / (std::max)((int64_t) 1, k_routed)));
    const int dm_want = std::min(want, std::max(1, batch) * spec);
    const int target = std::min(dm_want, std::max(min_floor, dm_cap));
    const int64_t base_b = (int64_t) window_b(min_floor);
    const int64_t cache_at_min = avail_bytes - base_b;
    const int64_t budget = cache_at_min > 0 ? cache_at_min / 16 : 0;
    for (int r = target; r > min_floor; r -= kVerifySegMaxT)
        if ((int64_t) window_b(r) - base_b <= budget) return r;
    return min_floor;
}

}  // namespace basalt::models::qwen4exp::generate
