// Qwen4 layer-split [R][bo][inj] handoffs, in both directions and with either GPU owning the handoff.
// CUDA_VISIBLE_DEVICES may select and order the two GPUs by UUID. Exit 77 without two peer-capable GPUs.
// Do not use compute-sanitizer --force-blocking-launches: the flag waits require asynchronous launches.
// Pass --prefill for the full 4096-row, 2048-wide prefill residual instead of decode cases.
#include "basalt/kernels/elementwise.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <thread>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr uint32_t kGuard = 0xa5a5a5a5u;
constexpr int kHC = 4;

using Clock = std::chrono::steady_clock;
std::atomic<const char*> stage{"device setup"};
std::atomic<int> case_width{0}, case_t{0}, case_owner{0}, case_graph{0}, case_round{-1}, case_direction{-1};
std::atomic<int64_t> last_progress{0};

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

void progress(const char* next) {
    stage.store(next);
    last_progress.store(now_ms());
}

class Watchdog {
public:
    Watchdog() : thread_([this] {
        while (!done_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (now_ms() - last_progress.load() > 10000) {
                std::fprintf(stderr, "TIMEOUT: stage=%s width=%d T=%d owner=%s graph=%d round=%d direction=%d\n",
                             stage.load(), case_width.load(), case_t.load(),
                             case_owner.load() ? "consumer" : "producer", case_graph.load(),
                             case_round.load(), case_direction.load());
                std::fflush(stderr);
                std::_Exit(1);
            }
        }
    }) {}
    ~Watchdog() { done_.store(true); thread_.join(); }
private:
    std::atomic<bool> done_{false};
    std::thread thread_;
};

uint32_t pattern(size_t i, int round, int direction) {
    switch (round % 4) {
        case 0: return ((i + round / 4) & 1) ? 0x80000000u : 0u; // signed zeros
        case 1: return ((i + round / 4) & 1) ? 0x7f800000u : 0xff800000u; // infinities
        case 2: return 0x7fc00000u | (uint32_t(i + direction * 31 + round * 103) & 0x003fffffu); // NaN payloads
        default: {
            uint32_t x = uint32_t(i) ^ (0x9e3779b9u * uint32_t(round + 3 * direction + 1));
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            return x;
        }
    }
}

struct Chain {
    int producer, consumer, owner;
    float *src = nullptr, *handoff = nullptr, *dst = nullptr;
    uint32_t *input = nullptr, *observed = nullptr, *mailbox = nullptr;
    cudaStream_t ps = nullptr, cs = nullptr;
    cudaGraph_t pg = nullptr, cg = nullptr;
    uint32_t *flag = nullptr, *producer_flag = nullptr, *consumer_flag = nullptr;
    cudaGraphExec_t pe = nullptr, ce = nullptr;
};

void copies(Chain& c, size_t offset, int t, int width, bool producer, bool prefill) {
    const int64_t sizes[] = {int64_t(t) * kHC * width, int64_t(t) * width, int64_t(t) * kHC};
    int64_t pos = int64_t(offset);
    const int segments = prefill ? 1 : 3;
    for (int segment = 0; segment < segments; ++segment) {
        const int64_t n = sizes[segment];
        if (producer) basalt::kernels::copy_to_peer_visible(c.handoff + pos, c.src + pos, n, c.ps);
        else basalt::kernels::copy_from_peer_visible(c.dst + pos, c.handoff + pos, n, c.cs);
        pos += n;
    }
}

void setup(Chain& c, size_t words, size_t offset, int t, int width, bool graphs, bool prefill) {
    const size_t bytes = words * sizeof(uint32_t);
    ck(cudaMallocHost(&c.input, bytes), "allocate input");
    ck(cudaMallocHost(&c.observed, bytes), "allocate result");
    ck(cudaMallocHost(&c.mailbox, bytes), "allocate mailbox result");
    ck(cudaHostAlloc(&c.flag, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable), "allocate mapped flag");
    ck(cudaSetDevice(c.producer), "set producer");
    ck(cudaHostGetDevicePointer(&c.producer_flag, c.flag, 0), "map producer flag");
    ck(cudaStreamCreateWithFlags(&c.ps, cudaStreamNonBlocking), "create producer stream");
    ck(cudaMalloc(&c.src, bytes), "allocate source");
    ck(cudaSetDevice(c.consumer), "set consumer");
    ck(cudaHostGetDevicePointer(&c.consumer_flag, c.flag, 0), "map consumer flag");
    ck(cudaStreamCreateWithFlags(&c.cs, cudaStreamNonBlocking), "create consumer stream");
    ck(cudaMalloc(&c.dst, bytes), "allocate destination");
    ck(cudaSetDevice(c.owner), "set mailbox owner");
    ck(cudaMalloc(&c.handoff, bytes), "allocate mailbox");
    ck(cudaMemset(c.handoff, 0xa5, bytes), "initialize mailbox guards");
    ck(cudaSetDevice(c.consumer), "set destination owner");
    ck(cudaMemset(c.dst, 0xa5, bytes), "initialize destination guards");
    if (graphs) {
        ck(cudaSetDevice(c.producer), "set producer for capture");
        ck(cudaStreamBeginCapture(c.ps, cudaStreamCaptureModeThreadLocal), "begin producer capture");
        copies(c, offset, t, width, true, prefill);
        basalt::kernels::signal_flag(c.producer_flag, 1, c.ps);
        ck(cudaStreamEndCapture(c.ps, &c.pg), "end producer capture");
        ck(cudaGraphInstantiate(&c.pe, c.pg, nullptr, nullptr, 0), "instantiate producer graph");
        ck(cudaSetDevice(c.consumer), "set consumer for capture");
        ck(cudaStreamBeginCapture(c.cs, cudaStreamCaptureModeThreadLocal), "begin consumer capture");
        basalt::kernels::wait_flag_ge(c.consumer_flag, 1, c.cs);
        copies(c, offset, t, width, false, prefill);
        ck(cudaStreamEndCapture(c.cs, &c.cg), "end consumer capture");
        ck(cudaGraphInstantiate(&c.ce, c.cg, nullptr, nullptr, 0), "instantiate consumer graph");
    }
}

void cleanup(Chain& c) {
    ck(cudaSetDevice(c.producer), "set producer for cleanup");
    if (c.pe) ck(cudaGraphExecDestroy(c.pe), "destroy producer graph executable");
    if (c.pg) ck(cudaGraphDestroy(c.pg), "destroy producer graph");
    ck(cudaStreamDestroy(c.ps), "destroy producer stream");
    ck(cudaFree(c.src), "free source");
    ck(cudaSetDevice(c.consumer), "set consumer for cleanup");
    if (c.ce) ck(cudaGraphExecDestroy(c.ce), "destroy consumer graph executable");
    if (c.cg) ck(cudaGraphDestroy(c.cg), "destroy consumer graph");
    ck(cudaStreamDestroy(c.cs), "destroy consumer stream");
    ck(cudaFree(c.dst), "free destination");
    ck(cudaSetDevice(c.owner), "set mailbox owner for cleanup");
    ck(cudaFree(c.handoff), "free mailbox");
    ck(cudaFreeHost(c.input), "free input");
    ck(cudaFreeHost(c.observed), "free result");
    ck(cudaFreeHost(c.mailbox), "free mailbox result");
    ck(cudaFreeHost(c.flag), "free mapped flag");
}

bool run_case(int width, int t, size_t offset, bool mailbox_on_consumer, bool graphs) {
    case_width.store(width);
    case_t.store(t);
    case_owner.store(int(mailbox_on_consumer));
    case_graph.store(int(graphs));
    case_round.store(-1);
    case_direction.store(-1);
    std::fprintf(stderr, "START width=%d T=%d offset=%zu owner=%s graph=%d\n",
                 width, t, offset, mailbox_on_consumer ? "consumer" : "producer", int(graphs));
    progress("case setup");
    const size_t count = size_t(t) * (kHC * width + width + kHC);
    const size_t words = offset + count + 32;
    const size_t bytes = words * sizeof(uint32_t);
    Chain chains[2];
    for (int d = 0; d < 2; ++d) {
        chains[d].producer = d;
        chains[d].consumer = 1 - d;
        chains[d].owner = mailbox_on_consumer ? 1 - d : d;
        setup(chains[d], words, offset, t, width, graphs, false);
    }
    // cudaMemset uses the default stream, which does not order our nonblocking streams.
    progress("buffer initialization");
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device for initialization");
        ck(cudaDeviceSynchronize(), "synchronize buffer initialization");
    }
    size_t mismatches = 0, compared = 0;
    // Reuse the buffers with signed zeros, infinities, NaN payloads and random bits.
    for (int round = 0; round < 8; ++round) {
        case_round.store(round);
        progress("prepare inputs");
        for (int d = 0; d < 2; ++d) {
            Chain& c = chains[d];
            for (size_t i = 0; i < words; ++i) c.input[i] = pattern(i, round, d);
            *c.flag = 0;
        }
        // Queue producers first: a spinning consumer may otherwise prevent a producer kernel
        // on the same GPU from being scheduled. CUDA does not guarantee concurrent kernels.
        for (Chain& c : chains) {
            case_direction.store(c.producer);
            progress("upload input");
            ck(cudaSetDevice(c.producer), "set producer for upload");
            ck(cudaMemcpyAsync(c.src, c.input, bytes, cudaMemcpyHostToDevice, c.ps), "upload producer data");
        }
        for (Chain& c : chains) {
            case_direction.store(c.producer);
            progress("launch producer");
            ck(cudaSetDevice(c.producer), "set producer for launch");
            if (graphs) ck(cudaGraphLaunch(c.pe, c.ps), "launch producer graph");
            else {
                copies(c, offset, t, width, true, false);
                basalt::kernels::signal_flag(c.producer_flag, 1, c.ps);
            }
        }
        for (Chain& c : chains) {
            case_direction.store(c.producer);
            progress("launch consumer");
            ck(cudaSetDevice(c.consumer), "set consumer for launch");
            if (graphs) ck(cudaGraphLaunch(c.ce, c.cs), "launch consumer graph");
            else {
                basalt::kernels::wait_flag_ge(c.consumer_flag, 1, c.cs);
                copies(c, offset, t, width, false, false);
            }
            ck(cudaMemcpyAsync(c.observed, c.dst, bytes, cudaMemcpyDeviceToHost, c.cs), "download result");
        }
        for (Chain& c : chains) {
            case_direction.store(c.producer);
            progress("synchronize consumer");
            ck(cudaSetDevice(c.consumer), "set consumer for synchronization");
            ck(cudaStreamSynchronize(c.cs), "synchronize consumer");
            progress("synchronize producer");
            ck(cudaSetDevice(c.producer), "set producer for synchronization");
            ck(cudaStreamSynchronize(c.ps), "synchronize producer");
            progress("download mailbox");
            ck(cudaSetDevice(c.owner), "set mailbox owner for download");
            ck(cudaMemcpy(c.mailbox, c.handoff, bytes, cudaMemcpyDeviceToHost), "download mailbox");
            progress("compare results");
            for (size_t i = 0; i < words; ++i) {
                const uint32_t expected = i >= offset && i < offset + count ? c.input[i] : kGuard;
                const uint32_t values[] = {c.mailbox[i], c.observed[i]};
                for (int buffer = 0; buffer < 2; ++buffer) {
                    ++compared;
                    if (values[buffer] != expected) {
                        if (mismatches < 8)
                            std::fprintf(stderr, "width=%d T=%d offset=%zu owner=%s graph=%d round=%d direction=%d buffer=%s word=%zu expected=%08x got=%08x\n",
                                         width, t, offset, mailbox_on_consumer ? "consumer" : "producer", int(graphs), round,
                                         c.producer, buffer ? "result" : "mailbox", i, expected, values[buffer]);
                        ++mismatches;
                    }
                }
            }
        }
    }
    progress("case cleanup");
    for (Chain& c : chains) cleanup(c);
    std::printf("width=%d T=%d offset=%zu owner=%s graph=%d: %zu/%zu mismatches (%.4f%%)\n", width, t, offset,
                mailbox_on_consumer ? "consumer" : "producer", int(graphs), mismatches, compared,
                100.0 * double(mismatches) / double(compared));
    return mismatches == 0;
}

bool run_prefill() {
    constexpr int width = 2048, rows = 4096, slice_rows = 1100;
    constexpr size_t row_words = size_t(kHC) * width;
    constexpr size_t offset = 16, count = size_t(rows) * row_words;
    constexpr size_t words = offset + count + 32, bytes = words * sizeof(uint32_t);
    case_width.store(width);
    case_t.store(rows);
    case_owner.store(0);
    case_graph.store(0);
    case_round.store(-1);
    std::fprintf(stderr, "START prefill width=%d rows=%d slices=4 slots=2\n", width, rows);
    Chain slots[2][2];
    for (int d = 0; d < 2; ++d) {
        for (int slot = 0; slot < 2; ++slot) {
            case_direction.store(d);
            progress("prefill slot setup");
            Chain& c = slots[d][slot];
            c.producer = d;
            c.consumer = 1 - d;
            c.owner = d;
            setup(c, words, offset, rows, width, false, true);
        }
    }
    for (int d = 0; d < 2; ++d) {
        progress("prefill initialization");
        ck(cudaSetDevice(d), "set device for prefill initialization");
        ck(cudaDeviceSynchronize(), "synchronize prefill initialization");
    }
    size_t mismatches = 0, compared = 0;
    std::thread successors[2][2];
    std::atomic<bool> consumer_started[2][2]{};
    int slot_round[2] = {-1, -1};
    auto prepare = [&](int slot, int round) {
        for (int d = 0; d < 2; ++d) {
            Chain& c = slots[d][slot];
            case_direction.store(d);
            for (size_t i = 0; i < words; ++i) {
                if ((i % (1u << 20)) == 0) progress("prefill prepare input");
                c.input[i] = pattern(i, round, d);
            }
        }
    };
    auto drain = [&](int slot) {
        const int round = slot_round[slot];
        if (round < 0) return;
        case_round.store(round);
        progress("prefill join successors");
        for (int d = 0; d < 2; ++d) successors[d][slot].join();
        for (int d = 0; d < 2; ++d) {
            Chain& c = slots[d][slot];
            case_direction.store(d);
            progress("prefill download mailbox");
            ck(cudaSetDevice(d), "set prefill mailbox owner");
            ck(cudaMemcpy(c.mailbox, c.handoff, bytes, cudaMemcpyDeviceToHost), "download prefill mailbox");
            for (size_t i = 0; i < words; ++i) {
                if ((i % (1u << 20)) == 0) progress("prefill compare");
                const uint32_t expected = i >= offset && i < offset + count ? c.input[i] : kGuard;
                const uint32_t values[] = {c.mailbox[i], c.observed[i]};
                for (int buffer = 0; buffer < 2; ++buffer) {
                    ++compared;
                    if (values[buffer] != expected) {
                        if (mismatches < 8)
                            std::fprintf(stderr, "prefill round=%d direction=%d slot=%d buffer=%s word=%zu expected=%08x got=%08x\n",
                                         round, d, slot, buffer ? "result" : "mailbox", i, expected, values[buffer]);
                        ++mismatches;
                    }
                }
            }
        }
        slot_round[slot] = -1;
    };
    // Prepare both initial inputs before either successor starts, so the next producer can be
    // submitted while the prior slot's successor is still reading it.
    prepare(0, 0);
    prepare(1, 1);
    for (int round = 0; round < 4; ++round) {
        const int slot = round % 2;
        if (round >= 2) {
            drain(slot);
            prepare(slot, round);
        }
        case_round.store(round);
        for (int d = 0; d < 2; ++d) {
            Chain& c = slots[d][slot];
            case_direction.store(d);
            progress("prefill launch producer");
            ck(cudaSetDevice(d), "set prefill producer");
            ck(cudaMemcpyAsync(c.src, c.input, bytes, cudaMemcpyHostToDevice, c.ps), "upload prefill input");
            basalt::kernels::copy_to_peer_visible(c.handoff + offset, c.src + offset, count, c.ps);
        }
        // The host launches the successor only after this producer's stream has completed.
        for (int d = 0; d < 2; ++d) {
            case_direction.store(d);
            progress("prefill synchronize producer");
            ck(cudaSetDevice(d), "set prefill producer for synchronization");
            ck(cudaStreamSynchronize(slots[d][slot].ps), "synchronize prefill producer");
        }
        slot_round[slot] = round;
        progress("prefill launch successors");
        for (int d = 0; d < 2; ++d) {
            consumer_started[d][slot].store(false);
            successors[d][slot] = std::thread([&, d, slot] {
                Chain& c = slots[d][slot];
                ck(cudaSetDevice(c.consumer), "set prefill consumer");
                for (int row = 0; row < rows; row += slice_rows) {
                    const int nrows = rows - row < slice_rows ? rows - row : slice_rows;
                    const size_t pos = offset + size_t(row) * row_words;
                    basalt::kernels::copy_from_peer_visible(c.dst + pos, c.handoff + pos,
                                                            size_t(nrows) * row_words, c.cs);
                    progress("prefill successor slice submitted");
                    if (row == 0) consumer_started[d][slot].store(true);
                }
                ck(cudaMemcpyAsync(c.observed, c.dst, bytes, cudaMemcpyDeviceToHost, c.cs), "download prefill result");
                ck(cudaStreamSynchronize(c.cs), "synchronize prefill consumer");
            });
        }
        progress("prefill wait for successor submission");
        for (int d = 0; d < 2; ++d)
            while (!consumer_started[d][slot].load()) std::this_thread::yield();
    }
    drain(0);
    drain(1);
    for (auto& direction : slots) {
        for (Chain& c : direction) {
            progress("prefill cleanup");
            cleanup(c);
        }
    }
    std::printf("prefill: %zu/%zu mismatches (%.4f%%)\n", mismatches, compared,
                100.0 * double(mismatches) / double(compared));
    return mismatches == 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool prefill = argc == 2 && std::strcmp(argv[1], "--prefill") == 0;
    if (argc != 1 && !prefill) {
        std::fprintf(stderr, "usage: %s [--prefill]\n", argv[0]);
        return 1;
    }
    const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (blocking && std::strcmp(blocking, "1") == 0) {
        std::printf("SKIP: CUDA_LAUNCH_BLOCKING=1 prevents concurrent producer and consumer launches\n");
        return 77;
    }
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice) {
        std::printf("SKIP: fewer than two visible CUDA devices\n");
        return 77;
    }
    if (status != cudaSuccess) ck(status, "enumerate CUDA devices");
    if (count < 2) {
        std::printf("SKIP: fewer than two visible CUDA devices\n");
        return 77;
    }
    for (int d = 0; d < 2; ++d) {
        int can = 0;
        ck(cudaDeviceCanAccessPeer(&can, d, 1 - d), "query peer access");
        if (!can) {
            std::printf("SKIP: CUDA device %d cannot access peer %d\n", d, 1 - d);
            return 77;
        }
        ck(cudaSetDevice(d), "set device for peer access");
        status = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else ck(status, "enable peer access");
    }
    progress("case setup");
    Watchdog watchdog;
    bool ok = true;
    if (prefill) {
        ok = run_prefill();
    } else {
        for (int width : {2048, 2560})
            for (int t : {1, 3, 4, 16, 64})
                for (bool owner : {false, true})
                    for (bool graphs : {false, true})
                        ok = run_case(width, t, size_t(16 + 4 * t), owner, graphs) && ok;
    }
    return ok ? 0 : 1;
}
