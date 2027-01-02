// src/kernels/cuda/gdn_window.cu - see include/basalt/kernels/gdn_window.hpp: one window's recurrence and its norm.
#include "gdn_window_launch.cuh"

namespace basalt::kernels {
namespace {
// one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}

// (Lapilli, V100) rec_norm_kernel's rows as dense_mmvq's activations: the same values, each 32-value block quantized as
// dense_quantize_q8_kernel does and stored in its chunked layout, in one launch instead of two
__global__ void __launch_bounds__(128) rec_norm_dense_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, nvl = a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    constexpr int kChunkBytes = kDenseChunk + kDenseChunk / 32 * 2;
    float oc[4], q[4], z[4], g[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) z[r] = a.z[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) g[r] = a.gamma[32 * r + lane];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float scale = rsqrtf(ss / (float) S + a.eps);
        const float act = a.gate_act == GdnGate::Silu ? z[r] / (1.0f + __expf(-z[r])) : 1.0f / (1.0f + __expf(-z[r]));
        const float yv = oc[r] * scale * g[r] * act;   // norm_q8's
        float amax = fabsf(yv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = q8_1_finite(amax / 127.0f);
        const int p = head * S + 32 * r, at = p % kDenseChunk;
        uint8_t* c = a.dense_q8 + ((size_t) (p / kDenseChunk) * T + t) * kChunkBytes;
        ((int8_t*) c)[at + lane] = q8_1_quant(yv, d, amax);
        if (lane == 0) ((__half*) (c + kDenseChunk))[at >> 5] = __float2half(q8_1_finite(d));
    }
}
}  // namespace

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 1024 || n_embd == 2048 || n_embd == 2560 || n_embd == 3072 || n_embd == 5120; }

bool dec_gdn_clusters() {
    static int known[64] = {};   // per card: 0 not read yet, 1 yes, -1 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) { (void) cudaGetLastError(); major = 0; }
        known[dev] = major >= 9 ? 1 : -1;
    }
    return known[dev] > 0;
}

template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct PairK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, false>; };
template<int MAXT, int NJ> struct PairTreeK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, true>; };

// Pair 48 heads into one wave on 48..95 SMs, except when collecting per-block timestamps.
static bool pair_heads() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int previous = -1, sms = 0;
    if (dev != previous) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
        previous = dev;
    }
    return sms >= 48 && sms < 96;
}

template<int NJ>
static void launch_tree32(const DecRecArgs& a, int n_tok, dim3 grid, dim3 block, cudaStream_t s) {
    constexpr size_t smem = sizeof(RecSmem<NJ, 32>);
    static thread_local int previous = -1;   // the opt-in is per device and kernel
    int dev;
    check_gdn(cudaGetDevice(&dev), "dec_gdn_rec");
    if (dev != previous) {
        check_gdn(cudaFuncSetAttribute(rec_tree32_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "dec_gdn_rec");
        previous = dev;
    }
    launch_pdl(rec_tree32_kernel<NJ>, grid, block, smem, s, a, n_tok);
}

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
    gdn_files::load_modules();
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    if (!dec_gdn_clusters()) {   // no block clusters: the two launches instead (the same bits)
        if (!a.o) {
            basalt::log::error("basalt", "dec_gdn_rec: this card has no block clusters and the call gives no a.o");
            std::exit(1);
        }
        dec_gdn_rec_split(a, n_tok, stream);
        dec_gdn_rec_norm(a, n_tok, stream);
        return;
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > kSegMaxT) {
        by_nj(a.n_embd, [&](auto nj) { launch_tree32<decltype(nj)::value>(a, n_tok, grid, block, s); });
    } else if (a.n_embd == 5120 && mapped_heads(a) == 48 && !a.stamps && pair_heads()) {
        const auto launch = [&](auto k) { launch_pdl(k, dim3(grid.x / 2), dim3(2 * S), 0, s, a, n_tok); };
        if (a.tree_parent) by_rows<PairTreeK, 20>(n_tok, launch);
        else by_rows<PairK, 20>(n_tok, launch);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    check_gdn(cudaGetLastError(), "dec_gdn_rec");
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    gdn_files::load_modules();
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    if (a.dense_q8 != nullptr && (a.nk != 0 || a.h_v * S % kDenseChunk != 0)) {
        basalt::log::error("basalt", "dec_gdn_rec_norm: no dense activations of %d value heads", a.h_v);
        std::exit(1);
    }
    if (a.dense_q8 != nullptr) launch_pdl(rec_norm_dense_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    else launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    check_gdn(cudaGetLastError(), "dec_gdn_rec_norm");
}

void gdn_files::load_window() { cuda_launch::load_module<rec_norm_kernel>(); }

}  // namespace basalt::kernels
