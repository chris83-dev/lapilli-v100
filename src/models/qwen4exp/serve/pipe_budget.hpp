#pragma once

#include <cstdint>

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::models::qwen4exp::serve {
inline constexpr int kPipeReserveMib = 280;
inline constexpr uint64_t kPipeGraphBudgetBytes = 28ull << 20;
inline constexpr int kPipeMtpRows = 32;
inline int verify_rows(int spec, int batch, bool wide_mtp) {
    return std::min(basalt::kernels::kVerifyMaxT,
                    std::max({spec, std::min(batch, basalt::kernels::kVerifyMaxT), 2, wide_mtp ? kPipeMtpRows / 2 : 0}));
}
inline int split_mtp_spec_rows(int verifier_rows) {
    return 2 * std::min(kPipeMtpRows / 2, verifier_rows);
}
// Both verifier chains grow; this is the same per-row allowance used for batch windows.
inline int64_t wide_verify_mib(int spec, int batch, bool wide_mtp) {
    return 2LL * (verify_rows(spec, batch, wide_mtp) - verify_rows(spec, batch, false)) * 6;
}
inline bool pipe_graph_room(uint64_t free, uint64_t reserve, uint64_t headroom, uint64_t graph) {
    return free >= reserve && free - reserve >= headroom && free - reserve - headroom >= graph;
}

enum class PipeGraphs { Off, Narrow, Wide };

// Capture and hold every row on every verifier. Wide work is optional, but the
// narrow set must remain complete, including after a failed wide capture evicts it.
template<class Capture, class Held, class ClearWide, class Check>
PipeGraphs warm_pipe_graphs(int count, int narrow, int maximum, bool wide, Capture capture, Held held,
                           ClearWide clear_wide, Check check, int& warmed, std::string& error,
                           std::string& wide_error) {
    auto all_held = [&](int first, int last) {
        for (int k = 0; k < count; ++k)
            for (int r = first; r <= last; ++r)
                if (!held(k, r)) return false;
        return true;
    };
    warmed = 0;
    int failed = 0;
    if (error.empty()) check(error);
    for (int r = 1; error.empty() && r <= maximum; ++r) {
        for (int k = 0; k < count && error.empty(); ++k) capture(k, r, error);
        if (error.empty()) {
            ++warmed;
            if (r == narrow && !all_held(1, narrow))
                error = "a narrow graph was evicted during warm-up";
        }
        if (!error.empty()) failed = r;
    }
    if (error.empty()) check(error);
    if (error.empty() && !all_held(1, maximum)) {
        error = "a warmed graph was evicted";
        failed = maximum;
    }
    if (error.empty()) return wide ? PipeGraphs::Wide : PipeGraphs::Narrow;
    if (!wide || failed <= narrow) return PipeGraphs::Off;

    wide_error = error;
    error.clear();
    clear_wide();
    for (int r = 1; r <= narrow && error.empty(); ++r)
        for (int k = 0; k < count && error.empty(); ++k)
            if (!held(k, r)) capture(k, r, error);
    if (error.empty()) check(error);
    if (error.empty() && !all_held(1, narrow))
        error = "a narrow graph was evicted during recovery";
    if (!error.empty()) return PipeGraphs::Off;
    warmed = narrow;
    return PipeGraphs::Narrow;
}

template<class Held>
PipeGraphs pipe_graphs_held(int count, int narrow, int maximum, bool wide, Held held) {
    for (int k = 0; k < count; ++k)
        for (int r = 1; r <= narrow; ++r)
            if (!held(k, r)) return PipeGraphs::Off;
    if (wide)
        for (int k = 0; k < count; ++k)
            for (int r = narrow + 1; r <= maximum; ++r)
                if (!held(k, r)) return PipeGraphs::Narrow;
    return wide ? PipeGraphs::Wide : PipeGraphs::Narrow;
}
}
