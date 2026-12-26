// src/models/qwen4exp/kernels/qsa_select_volta.cuh - the opt-in V100 prompt block scorer of qsa_select.cu: HMMA.884
// scores with the blocks near the top-k cut-off scored again in FP32.
#pragma once

#include "qsa_select_common.cuh"
#include "qsa_select_entry.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_topk.cuh"
#include "qsa_select_two_pass.cuh"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <mutex>

namespace basalt::kernels {
// The existing TF32 scorer and its two-pass bounds do not apply to HMMA.884.
namespace {
constexpr int VQ = IDX_HEADS * IDX_DIM;
constexpr int VK = 64;   // keys in shared memory, two sets of four 8-column quad pairs
constexpr int VS = IDX_DIM / 4 + 1;   // uint2 row: +1 avoids conflicts reading a column of 16 rows
constexpr int QT = 64;   // 16 warps per CTA, four queries per warp

struct PackedScores {
    uint2 *k, *q;
    float4 *kn, *qn;
    explicit PackedScores(const QsaVoltaScores& p) {
        k = static_cast<uint2*>(p.scratch);
        q = k + (size_t) p.keys * (IDX_DIM / 4);
        kn = reinterpret_cast<float4*>(q + (size_t) p.queries * (VQ / 4));
        qn = kn + p.keys;
    }
};

// One scale per key or four-head query. Normalise max into [2^14,2^15), using only exact exponent shifts.
// Keep L2 norms of the original and its conversion error, in original units. Tiny entries are set to zero
// rather than depending on tensor-core denormal handling. Only such warps need the extra Hölder term:
// |tiny . other| <= ||tiny||_1 ||other||_inf <= ||tiny||_1 ||other||_2. Out-of-range vectors are flagged,
// not clamped: every affected query is computed in FP32. The exponent limits also keep the error math finite.
template<int N>
__device__ __forceinline__ void pack_vector(const float* in, uint2* out, float4* meta) {
    constexpr int Runs = N / IDX_DIM;
    const int lane = threadIdx.x & 31;
    float4 x[Runs];
    float peak = 0;
#pragma unroll
    for (int r = 0; r < Runs; ++r) {
        x[r] = reinterpret_cast<const float4*>(in)[lane + 32 * r];
        const float4 a = x[r];
        const float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        peak = (isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(a.w)) ? fmaxf(peak, m) : INFINITY;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const bool bad = peak >= 0x1p48f || (peak > 0 && peak < 0x1p-48f);
    const int shift = bad || peak == 0 ? 0 : 141 - (__float_as_int(peak) >> 23);
    const float up = __int_as_float((127 + shift) << 23), down = __int_as_float((127 - shift) << 23);
    float sum = 0, err = 0, tiny = 0;
#pragma unroll
    for (int r = 0; r < Runs; ++r) {
        const float a[] = {x[r].x, x[r].y, x[r].z, x[r].w};
        __half h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = bad ? 0.f : a[i];
            const float y = v * up;
            const bool small = fabsf(y) < 0x1p-14f;
            h[i] = __float2half_rn(small ? 0.f : y);
            const float delta = small ? 0.f : v - __half2float(h[i]) * down;
            if (small) tiny = __fadd_ru(tiny, fabsf(v));
            sum = __fmaf_ru(v, v, sum);
            err = __fmaf_ru(delta, delta, err);
        }
        out[lane + r * 32] = make_uint2(__half_as_ushort(h[0]) | ((unsigned) __half_as_ushort(h[1]) << 16),
                                         __half_as_ushort(h[2]) | ((unsigned) __half_as_ushort(h[3]) << 16));
    }
    if (__any_sync(0xffffffff, tiny > 0)) {
#pragma unroll
        for (int d = 16; d; d >>= 1) tiny = __fadd_ru(tiny, __shfl_xor_sync(0xffffffff, tiny, d));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffff, sum, d));
        err = __fadd_ru(err, __shfl_xor_sync(0xffffffff, err, d));
    }
    // Sum of four head norms <= 2 times the concatenated norm.
    if (!lane) {
        const float mult = Runs == 4 ? 2.f : 1.f;
        *meta = make_float4(down, mult * __fsqrt_ru(sum), mult * __fadd_ru(__fsqrt_ru(err), tiny), bad ? 1.f : 0.f);
    }
}

__global__ void v70_pack(QsaVoltaScores p, PackedScores a) {
    const int b = blockIdx.x * 8 + threadIdx.x / 32;
    if (b < p.keys)
        pack_vector<IDX_DIM>(p.pooled + (size_t) b * p.pooled_stride, a.k + (size_t) b * (IDX_DIM / 4), a.kn + b);
    else if (b - p.keys < p.queries) {
        const int i = b - p.keys;
        pack_vector<VQ>(p.q + (size_t) i * VQ, a.q + (size_t) i * (VQ / 4), a.qn + i);
    }
}

__device__ __forceinline__ void score_mma(float (&c)[8], uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

// 4 queries (16 rows) x 64 blocks per warp. Input lanes write consecutive 8-byte chunks; each half warp
// emits two contiguous 16-float runs per query, even when the output stride is odd. The B permutation maps
// C column bit 0 to key bit 4 and C bit 2 to key bit 0. Lanes differing in bit 0 then share their head sums
// but write different keys. Each CTA reuses the Q tile across four stripes of K.
__global__ void __launch_bounds__(QT * 8) v70_score(PackedScores a, const int32_t* steps, int start, int count,
                                                    int64_t stride, float* scores) {
    extern __shared__ __align__(16) uint2 vtiles[];
    uint2* sk = vtiles + QT * IDX_HEADS * VS;
    __shared__ int end[QT], last;
    const int t = threadIdx.x, warp = t / 32, lane = t & 31;
    const int q0 = blockIdx.y * QT, b0 = blockIdx.x * VK * 4;
    if (t == 0) last = 0;
    if (t < QT) {
        int n = 0;
        if (q0 + t < count) {
            const int* s = steps + (q0 + t) * kStepCount;
            if (s[kStepNKv] > s[kStepWidth]) n = s[kStepNBid];
        }
        end[t] = n;
    }
    __syncthreads();
    if (t < QT) atomicMax(&last, end[t]);
    __syncthreads();
    if (b0 >= last) return;
#pragma unroll
    for (int i = t; i < QT * VQ / 4; i += QT * 8) {
        const int row = i / 32;
        vtiles[row * VS + lane] = q0 + row / 4 < count ? a.q[(start + q0) * (VQ / 4) + i] : make_uint2(0, 0);
    }
    const int j = (lane & 3) + 4 * (lane / 16);
    const int col = (lane & 12) + (j & 2) + (j >> 2) + (j & 1) * 16;
    for (int base = b0; base < b0 + VK * 4 && base < last; base += VK) {
        __syncthreads();
#pragma unroll
        for (int i = t; i < VK * 32; i += QT * 8) {
            const int row = i / 32;
            sk[row * VS + lane] = base + row < last ? a.k[base * 32 + i] : make_uint2(0, 0);
        }
        __syncthreads();
        float c[2][2][8] = {};
#pragma unroll 4
        for (int d = 0; d < 32; ++d) {
            const uint2 k0 = sk[col * VS + d], k1 = sk[(32 + col) * VS + d];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint2 x = vtiles[(warp * 16 + q * 8 + j) * VS + d];
                score_mma(c[q][0], x, k0);
                score_mma(c[q][1], x, k1);
            }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int row = warp * 4 + 2 * q + lane / 16;
            const int qi = q0 + row;
            const int n = end[row];
            const float down = n ? a.qn[start + qi].x : 0;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float u = fmaxf(0, c[q][b][i]) + fmaxf(0, c[q][b][i + 2]);
                    float v = fmaxf(0, c[q][b][i + 4]) + fmaxf(0, c[q][b][i + 6]);
                    u += __shfl_xor_sync(0xffffffff, u, 1);
                    v += __shfl_xor_sync(0xffffffff, v, 1);
                    const int key = base + 32 * b + 16 * i + (lane & 15);
                    if (key < n) scores[qi * stride + key] = (lane & 1 ? v : u) * (down * a.kn[key].x);
                }
            }
        }
    }
}

// |q.k - q'.k'| <= Q Ek + Eq K + Eq Ek. Also allow 2^-13 times the absolute product sum for
// 32 HMMA steps (assuming 16 float ulps/step as in qsa_two_pass.hpp), the FP32 reduction and both head sums.
// ReLU is 1-Lipschitz. q.y and q.z bound the sums of the four head norms and residual norms respectively.
__device__ __forceinline__ float score_bound(float4 q, float4 k) {
    const float qh = __fadd_ru(q.y, q.z), kh = __fadd_ru(k.y, k.z);
    return __fmaf_ru(qh, k.z, __fmaf_ru(q.z, k.y, __fmaf_ru(0x1p-13f * qh, kh, 0x1p-100f)));
}

// The weighted cutoff need only be located to two bytes. If the approximate cutoff is in [L,U] and the
// largest error is E, the exact cutoff is in [L-E,U+E]. Recompute every intersecting interval, including
// equality (the top-k ties by cell ID). No bounded lists, so even an entire row of ties is handled exactly.
// Give ptxas room for the FP32 repair operands rather than spilling them to fit four CTAs per SM.
__global__ void __launch_bounds__(512, 2) v70_repair(PackedScores a, const float* pooled, int64_t ps, const float* q,
                                                     const int32_t* steps, int start, int64_t stride, float* scores) {
    __shared__ int hist[256], digit, next;
    __shared__ unsigned maxerr;
    const int t = threadIdx.x, lane = t & 31, qi = blockIdx.x;
    const int* st = steps + qi * kStepCount;
    const int n = st[kStepNBid], width = st[kStepWidth], cells = st[kStepNKv];
    if (cells <= width) return;
    const float4 qm = a.qn[start + qi];
    float* row = scores + qi * stride;
    if (!t) maxerr = 0;
    unsigned prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 16; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        float e = 0;
        for (int i = 0; i <= n; i += 512) {
            const int b = i + t;
            const int w = b < n ? R : b == n ? cells % R : 0;
            const unsigned key = w ? order_key(row[b]) : 0;
            if (shift == 24 && b < n) {
                const float4 km = a.kn[b];
                e = km.w || qm.w ? INFINITY : fmaxf(e, score_bound(qm, km));
            }
            const bool match = w && (shift == 24 || (key & 0xff000000u) == prefix);
            const int d = match ? (key >> shift) & 255 : 256;
            const unsigned group = __match_any_sync(0xffffffff, b < n ? d : 256);
            if (match && b < n && lane == __ffs(group) - 1) atomicAdd(hist + d, R * __popc(group));
            if (match && b == n) atomicAdd(hist + d, w);
        }
        if (shift == 24) {
#pragma unroll
            for (int d = 16; d; d >>= 1) e = fmaxf(e, __shfl_xor_sync(0xffffffff, e, d));
            if (!lane) atomicMax(&maxerr, __float_as_uint(e));
        }
        __syncthreads();
        if (t < 32) choose_topk_digit(hist, width, above, digit, next);
        __syncthreads();
        prefix |= (unsigned) digit << shift;
        above = next;
        __syncthreads();
    }
    const float E = __uint_as_float(maxerr);
    const bool full = !isfinite(E);
    const float low = __fsub_rd(tp_key_float(prefix), E), high = __fadd_ru(tp_key_float(prefix | 65535), E);
    for (int base = t - lane; base < n; base += 512) {
        const int b = base + lane;
        bool repair = full;
        if (!full && b < n) {
            const float eps = score_bound(qm, a.kn[b]);
            repair = __fadd_ru(row[b], eps) >= low && __fsub_rd(row[b], eps) <= high;
        }
        unsigned mask = __ballot_sync(0xffffffff, b < n && repair);
        while (mask) {
            const int key = base + __ffs(mask) - 1;
            const float value = warp_score(pooled + key * ps, q + (start + qi) * VQ, lane);
            if (!lane) row[key] = value;
            mask &= mask - 1;
        }
    }
}

constexpr int v70_smem = (QT * IDX_HEADS + VK) * VS * sizeof(uint2);

bool v70_available() {
    static std::atomic<int> available[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int result = available[dev].load(std::memory_order_acquire);
    if (!result) {
        std::lock_guard<std::mutex> lock(opt_in_mutex());
        result = available[dev].load(std::memory_order_relaxed);
        if (result) return result > 0;
        int major, minor;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        major == 7 && minor == 0 &&
                        cudaFuncSetAttribute(v70_score, cudaFuncAttributeMaxDynamicSharedMemorySize, v70_smem) == cudaSuccess;
        if (!ok) cudaGetLastError();
        result = ok ? 1 : -1;
        available[dev].store(result, std::memory_order_release);
    }
    return result > 0;
}
}  // namespace

bool qsa_volta_prepare(QsaVoltaScores& p, const float* pooled, int64_t pooled_stride, const float* q, int64_t keys,
                       int64_t queries, const QsaShapes& s, void* scratch, uint64_t bytes, void* stream) {
    if (s.n_head != 16 || s.n_head_kv != 2 || s.head_dim != 256 || s.idx_dim != IDX_DIM ||
        s.idx_block != R || s.idx_n_head != IDX_HEADS || queries <= 0 || queries > 65535 ||
        keys < 0 || keys > INT_MAX / IDX_DIM || !scratch || (uintptr_t(scratch) & 15)) return false;
    const uint64_t need = keys * (IDX_DIM * 2 + sizeof(float4)) + queries * (VQ * 2 + sizeof(float4));
    if (bytes < need || !v70_available()) return false;
    p = {pooled, q, scratch, (int) keys, (int) queries, pooled_stride};
    v70_pack<<<(keys + queries + 7) / 8, 256, 0, (cudaStream_t) stream>>>(p, PackedScores(p));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_volta_prepare: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

void qsa_volta_scores(const QsaVoltaScores& p, const float* dead, const int32_t* steps, int start, int count,
                      int64_t stride, int64_t active, float* scores, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    const PackedScores a(p);
    const dim3 grid((active + 4 * VK - 1) / (4 * VK), (count + QT - 1) / QT);
    v70_score<<<grid, QT * 8, v70_smem, st>>>(a, steps, start, count, stride, scores);
    block_scores_tail_kernel<<<count, 32, 0, st>>>(dead, p.q + start * VQ, steps, stride, scores);
    v70_repair<<<count, 512, 0, st>>>(a, p.pooled, p.pooled_stride, p.q, steps, start, stride, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_volta_scores: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

}  // namespace basalt::kernels
