#include "pipe_gate.hpp"
#include "pipe_budget.hpp"

#include <chrono>
#include <thread>
#include <vector>

using namespace basalt::models::qwen4exp::serve;
using namespace std::chrono_literals;

namespace {
struct GraphFixture {
    static constexpr int count = 4, narrow = 8, maximum = 16;
    bool graphs[count][maximum + 1]{};
    int fail_row = 0;
    bool evict_narrow = false;
    bool evicted = false;
    bool usable = true;
    bool invalidate_after_full = false;
    bool invalidate_during_restore = false;
    int restores = 0;

    PipeGraphs warm(std::string& error) {
        int warmed = 0;
        std::string wide_error;
        return warm_pipe_graphs(count, narrow, maximum, true,
            [&](int k, int r, std::string& e) {
                if (r == fail_row && k == 1) { e = "capture failed"; return; }
                if (evict_narrow && !evicted && r == narrow + 1 && k == 0) {
                    graphs[2][3] = false;
                    evicted = true;
                }
                if (evicted && r == 3 && k == 2) {
                    ++restores;
                    if (invalidate_during_restore) usable = false;
                }
                if (invalidate_after_full && r == maximum && k == count - 1) usable = false;
                graphs[k][r] = true;
            },
            [&](int k, int r) { return graphs[k][r]; },
            [&] {
                for (auto& verifier : graphs)
                    for (int r = narrow + 1; r <= maximum; ++r) verifier[r] = false;
            },
            [&](std::string& e) { if (!usable) e = "verifier unavailable"; },
            warmed, error, wide_error);
    }
    PipeGraphs available(bool wide) const {
        return pipe_graphs_held(count, narrow, maximum, wide,
                                [&](int k, int r) { return graphs[k][r]; });
    }
};

bool graph_fallback_tests() {
    {
        GraphFixture f;
        f.fail_row = 11;
        std::string error;
        if (f.warm(error) != PipeGraphs::Narrow || !error.empty() ||
            f.available(false) != PipeGraphs::Narrow || f.graphs[0][9]) return false;
    }
    for (int fail_row : {0, 12}) {
        GraphFixture f;
        f.evict_narrow = true;
        f.fail_row = fail_row;
        std::string error;
        if (f.warm(error) != PipeGraphs::Narrow || !error.empty() ||
            f.restores != 1 || !f.graphs[2][3] || f.available(false) != PipeGraphs::Narrow) return false;
    }
    {
        GraphFixture f;
        f.fail_row = 5;
        std::string error;
        if (f.warm(error) != PipeGraphs::Off || error.empty()) return false;
    }
    {
        GraphFixture f;
        f.invalidate_after_full = true;
        std::string error;
        if (f.warm(error) != PipeGraphs::Off || error != "verifier unavailable" ||
            !f.graphs[GraphFixture::count - 1][GraphFixture::maximum]) return false;
    }
    {
        GraphFixture f;
        f.evict_narrow = true;
        f.fail_row = 12;
        f.invalidate_during_restore = true;
        std::string error;
        if (f.warm(error) != PipeGraphs::Off || error != "verifier unavailable" ||
            f.restores != 1 || !f.graphs[2][3]) return false;
    }
    {
        GraphFixture f;
        std::string error;
        if (f.warm(error) != PipeGraphs::Wide || !error.empty()) return false;
        f.graphs[1][12] = false;
        if (f.available(true) != PipeGraphs::Narrow || f.available(false) != PipeGraphs::Narrow) return false;
        f.graphs[3][4] = false;
        if (f.available(true) != PipeGraphs::Off) return false;
    }
    return true;
}
}

int main() {
    if (!graph_fallback_tests()) return 1;
    PipeGate gate;
    if (!gate.land(1ms)) return 1;
    gate.open();
    gate.open();
    std::thread worker([&] { gate.enter(); gate.close(); });
    worker.join();
    if (gate.land(1ms)) return 1;  // the second window still owns its state
    gate.close();
    if (gate.land(1ms)) return 1;  // timeout breaks the gate permanently
    if (!experts_home(std::vector<int32_t>{1, 2, -1}, 0, 2)) return 1;
    if (experts_home(std::vector<int32_t>{1, 2, -1}, 0, 3)) return 1;
    if (!pipe_text_rope(0, 0, false)) return 1;   // vision-enabled startup's identity table, text request
    if (pipe_text_rope(1, 0, false) || pipe_text_rope(0, -4, false) || pipe_text_rope(0, 0, true)) return 1;
    const uint64_t reserve = 980ull << 20, headroom = 112ull << 20, graph = kPipeGraphBudgetBytes;
    if (!pipe_graph_room(reserve + headroom + graph, reserve, headroom, graph)) return 1;
    if (pipe_graph_room(reserve + headroom + graph - 1, reserve, headroom, graph)) return 1;
    if (pipe_graph_room(reserve - 1, reserve, headroom, 0)) return 1;
    return 0;
}
