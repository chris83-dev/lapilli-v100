// Compare Volta HMMA plus boundary repair to the production FP32 scorer + selector. No model required.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template<class T> struct Buffer {
    T* ptr;
    size_t n;
    explicit Buffer(size_t len) : n(len) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    void put(const std::vector<T>& x) { check(cudaMemcpy(ptr, x.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

template<class F> float time_ms(int reps, F run) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    check(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) run();
    check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    return ms / reps;
}

enum Pattern { Normal, Ragged, Ties, Exceptional };
bool compare(int cells, int n, Pattern pattern, int reps) {
    auto s = k::qsa_real_shapes();
    s.n_head = 16;
    const int blocks = cells / 4, stride = blocks + 7, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int start = pattern == Ragged ? 3 : 0;
    std::mt19937 rng(712 + cells);
    std::normal_distribution<float> draw;
    std::vector<float> keys(blocks * 128), q((n + start) * 512), dead(128);
    for (auto* v : {&keys, &q, &dead}) for (float& x : *v) x = draw(rng);
    if (pattern == Ties) {
        // Nearly identical keys: FP16 rounds the deciding coefficient away. Include a completely tied row.
        for (int i = 0; i < blocks; ++i) {
            if (i) std::copy_n(keys.begin(), 128, keys.begin() + i * 128);
            keys[i * 128] = 1.f + (i % 13) * 0x1p-20f;
        }
        std::fill_n(q.begin(), 512, 0.f);
    }
    if (pattern == Exceptional) {
        keys[(blocks - 1) * 128 + 7] = 0x1p60f;
        q[5] = -0x1p58f;
        std::fill_n(q.begin() + 512, 512, 0x1p-61f);
        q[2 * 512 + 4] = 0x1p-40f;
    }
    std::vector<int32_t> steps(n * k::kStepCount);
    for (int i = 0; i < n; ++i) {
        int len = cells - n + i + 1;
        if (pattern == Ragged && i % 3 == 0) len = (i * 521) % cells + 1;
        int* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = len - 1;
        st[k::kStepNKv] = len;
        st[k::kStepNBid] = len / 4;
        st[k::kStepWidth] = k::qsa_selection_width(len, s);
    }
    Buffer<float> dk(keys.size()), dq(q.size()), dd(dead.size()), scores((size_t) n * stride);
    Buffer<int32_t> ds(steps.size()), ids((size_t) n * cap);
    Buffer<unsigned char> scratch((size_t) blocks * 272 + (size_t) (n + start) * 1040);
    dk.put(keys); dq.put(q); dd.put(dead); ds.put(steps);
    auto select = [&] { k::qsa_block_topk(scores.ptr, ds.ptr, n, stride, cap, s, ids.ptr, nullptr, blocks + 1); };
    auto ref = [&] {
        // No active count: rows of unequal length need the per-row kernel (the tiles assume n_bid rises with the row).
        k::qsa_block_scores(dk.ptr, 128, dd.ptr, dq.ptr + start * 512, ds.ptr, n, stride, s, scores.ptr, nullptr);
    };
    ref(); select();
    const auto expected = ids.get();
    const auto ref_scores = scores.get();
    const float ref_ms = time_ms(reps, ref);
    const float select_ms = time_ms(reps, select);
    k::QsaVoltaScores plan;
    if (k::qsa_volta_prepare(plan, dk.ptr, 128, dq.ptr, blocks, n + start, s, scratch.ptr, scratch.n - 1, nullptr)) {
        std::fprintf(stderr, "undersized scoring workspace accepted\n");
        return false;
    }
    auto prep = [&] {
        if (!k::qsa_volta_prepare(plan, dk.ptr, 128, dq.ptr, blocks, n + start, s, scratch.ptr, scratch.n, nullptr)) {
            std::fprintf(stderr, "Q64 scorer refused %d cells\n", cells); std::exit(2);
        }
    };
    auto run = [&] {
        k::qsa_volta_scores(plan, dd.ptr, ds.ptr, start, n, stride, blocks + 1, scores.ptr, nullptr);
    };
    check(cudaMemset(scores.ptr, 0xff, scores.n * sizeof(float)));
    check(cudaMemset(ids.ptr, 0xff, ids.n * sizeof(int)));
    prep(); run(); select();
    const auto got = ids.get();
    const auto sc = scores.get();
    for (int i = 0; i < n; ++i) {
        const int* st = steps.data() + i * k::kStepCount;
        const int nb = st[k::kStepNBid], width = st[k::kStepWidth];
        for (int j = 0; j < width; ++j) {
            const int at = i * cap + j;
            if (got[at] != expected[at] || got[at] >= st[k::kStepNKv]) {
                std::fprintf(stderr, "Q64 ctx=%d pattern=%d row=%d j=%d cell %d != %d\n", cells, pattern,
                             i, j, got[at], expected[at]);
                return false;
            }
        }
        // The dead-key tail must always be exact, and no future block may be overwritten.
        const int at = i * stride + nb;
        if (sc[at] != ref_scores[at] || !std::isnan(sc[at + 1])) return false;
        if (pattern == Exceptional && (i < 2 || nb == blocks) &&
            !std::equal(sc.begin() + i * stride, sc.begin() + at, ref_scores.begin() + i * stride)) return false;
    }
    const float prep_ms = time_ms(reps, prep);
    const float candidate_ms = time_ms(reps, run);
    // What a V100 prompt batch runs without the opt-in: the tiled FP32 scorer, for rows of rising positions only.
    const float tiled_ms = pattern == Ragged ? 0.f : time_ms(reps, [&] {
        k::qsa_block_scores(dk.ptr, 128, dd.ptr, dq.ptr + start * 512, ds.ptr, n, stride, s, scores.ptr, nullptr, blocks + 1);
    });
    std::printf("Q64 ctx=%d rows=%d pattern=%d exact IDs, ms: warp=%.4f tiled=%.4f prep=%.4f HMMA+repair=%.4f topk=%.4f\n",
                cells, n, pattern, ref_ms, tiled_ms, prep_ms, candidate_ms, select_ms);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0) return 77;
    const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
    if (!compare(512, 65, Normal, reps) || !compare(2055, 19, Ragged, reps) || !compare(4113, 17, Ties, reps) ||
        !compare(8127, 11, Exceptional, reps) || !compare(16384, 129, Ragged, reps) ||
        !compare(32768, 256, Normal, reps) || !compare(60003, 256, Normal, reps) ||
        !compare(131073, 7, Ragged, reps)) return 1;
    return 0;
}
