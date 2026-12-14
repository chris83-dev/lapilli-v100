#include "pipe_gate.hpp"
#include "pipe_budget.hpp"

#include <chrono>
#include <thread>
#include <vector>

using namespace basalt::models::qwen4exp::serve;
using namespace std::chrono_literals;

int main() {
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
