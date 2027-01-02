// src/kernels/cuda/gdn_prompt_v70.cu - see gdn_prompt_v70.hpp.
//
// A chunk's recurrence in blocks of 16 tokens, the mathematics of gdn_prompt.cu's chunked kernels (adapted from Infernix, see there):
// with K, Q the blocks' normalized keys and queries, S the state before them and G_i the running sum of the gates,
//   Delta = (I + L)^-1 diag(beta) (V - diag(exp G) K S),  L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i),
//   out = diag(exp G) Q S + M Delta,  M_ij = exp(G_i - G_j) q_i.k_j (j <= i),
//   S <- exp(G_last) S + K^T diag(exp(G_last - G)) Delta.
// Volta's tensor cores take FP16 and add in FP32: K, Q, the solve and M are FP16; S stays in FP32 in registers and enters its two
// products as FP16 rows under a power of two of its own, as Delta does (eleven bits, where the newer cards' kernels give BF16
// its eight).  The token-by-token kernel waits for two sums over the keys at each token; this one for the products of sixteen.
// Both kernels compute the convolution on the rows they read: a pass of its own reads and writes every row once more, and a short chunk
// pays its launch and its code.
#include "gdn_prompt_v70.hpp"

#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/silu.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int S = 128, HK = 16, CK = 16;   // keys and values of a head, key heads, tokens of a block
constexpr int DV = 16;                     // value columns of a launch block: a warp's products take eight columns each, two pairs of them
constexpr int QS = S + 8;                  // a row of q or k in shared memory: rows 16 bytes apart in the banks
constexpr int LEAD = 3;                    // the tokens before its own that the convolution reads
static_assert(LEAD * DV == 48, "a head's history: one or two values a lane");
constexpr int NT = 128;

// what a (key head, block of tokens) needs, made once for the four column blocks: q and k, then each value head's matrices
struct alignas(16) Head {
    __half solve[CK][CK], mqk[CK][CK];
    float prefix[CK], suffix[CK];          // exp(G_i), exp(G_last - G_i)
};
template <int VPK> struct alignas(16) Packet {
    __half q[CK][S], k[CK][S];
    Head head[VPK];
};
static_assert(sizeof(Head) == 1152 && sizeof(Packet<3>) == 11648, "packet sizes");

__device__ __forceinline__ uint32_t half2_of(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// the power of two that brings `m` under 2^15 and over 2^14, between 2^-40 and 2^40: the product of three stays in FP32's range (1
// for a zero, an infinity or a NaN)
__device__ __forceinline__ float scale_for(float m) {
    const int e = (int) ((__float_as_uint(m) >> 23) & 255);
    return e == 0 || e == 255 ? 1.0f : __uint_as_float((uint32_t) (127 + max(-40, min(40, 141 - e))) << 23);
}
__device__ __forceinline__ float warp_max(float m) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    return m;
}
// the convolution and its SiLU at a token, four channels: their inputs from three tokens before to this one, and each one's taps.
// gdn_conv's expression (gdn_prompt.cu), so its bits; its quotient without the branch (silu.cuh)
__device__ __forceinline__ float4 convolved(float4 a, float4 b, float4 c, float4 d, const float4 (&w)[4]) {
    const auto one = [](float v0, float v1, float v2, float x, const float4& t) { return silu_quotient(v0 * t.x + v1 * t.y + v2 * t.z + x * t.w); };
    return make_float4(one(a.x, b.x, c.x, d.x, w[0]), one(a.y, b.y, c.y, d.y, w[1]), one(a.z, b.z, c.z, d.z, w[2]), one(a.w, b.w, c.w, d.w, w[3]));
}
// d += A B with A column-major (.col.row): a_i = A[i + 4 (lane >= 16)][lane % 4], b_i = B[lane % 4][i + 4 (lane >= 16)]
__device__ __forceinline__ void mma884_cr(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// ---- a (key head, block)'s packet.  x: the convolution's inputs, w [channel][4] its taps, hist [channel][3] the three before the chunk
template <int VPK>
__global__ void __launch_bounds__(NT) gdn_v70_prepare_kernel(const float* __restrict__ x, const float* __restrict__ hist, const float* __restrict__ w,
                                                             const float* __restrict__ gate, const float* __restrict__ beta, float eps, int T,
                                                             Packet<VPK>* __restrict__ out) {
    constexpr int HV = VPK * HK, C = 2 * HK * S + HV * S;
    __shared__ __align__(16) __half sq[CK][QS];
    __shared__ __align__(16) __half sk[CK][QS];
    __shared__ float kk[CK][CK], qk[CK][CK], low[VPK][CK][CK], inv[VPK][CK][CK], sum[VPK][CK];
    const int qh = blockIdx.y, t0 = blockIdx.x * CK, n = min(CK, T - t0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Packet<VPK>& p = out[(size_t) qh * gridDim.x + blockIdx.x];
    // A warp's four tokens of q, then of k, four values a lane; for the convolution its taps and the three tokens before them.  The reads
    // of the chunk's history come last: ahead of the others, they would have every warp wait for its first reads before the next ones.
    const int ch[2] = {qh * S + 4 * lane, (HK + qh) * S + 4 * lane};
    float4 in[2][LEAD + 4] = {}, tap[2][4];
    const auto read = [&](int i) {
        const int t = t0 + 4 * warp + i - LEAD;
        if (t < 0 || t >= T) return;
#pragma unroll
        for (int j = 0; j < 2; ++j) in[j][i] = *reinterpret_cast<const float4*>(x + (size_t) t * C + ch[j]);
    };
#pragma unroll
    for (int i = LEAD; i < LEAD + 4; ++i) read(i);
#pragma unroll
    for (int i = 0; i < 8; ++i) tap[i >> 2][i & 3] = reinterpret_cast<const float4*>(w)[ch[i >> 2] + (i & 3)];
#pragma unroll
    for (int i = 0; i < LEAD; ++i) read(i);
    if (t0 + warp == 0)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < LEAD; ++i) {
                const float* const s = hist + (size_t) ch[j] * LEAD + i;
                in[j][i] = make_float4(s[0], s[LEAD], s[2 * LEAD], s[3 * LEAD]);
            }
    // one copy of the code for the eight rows, the inputs moving down by a token (a short chunk pays for the code it fetches)
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const int i = 4 * warp + (r & 3), isk = r >> 2;
        const float4 v = i < n ? convolved(in[0][0], in[0][1], in[0][2], in[0][3], tap[0]) : make_float4(0.f, 0.f, 0.f, 0.f);
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inverse = rsqrtf(ss + eps);
        const uint2 b = make_uint2(half2_of(v.x * inverse, v.y * inverse), half2_of(v.z * inverse, v.w * inverse));
        *reinterpret_cast<uint2*>(isk ? &sk[i][4 * lane] : &sq[i][4 * lane]) = b;
        *reinterpret_cast<uint2*>(isk ? &p.k[i][4 * lane] : &p.q[i][4 * lane]) = b;
#pragma unroll
        for (int m = 0; m < LEAD + 4; ++m) in[0][m] = r == 3 ? in[1][m] : in[0][min(m + 1, LEAD + 3)];
        if (r == 3)
#pragma unroll
            for (int m = 0; m < 4; ++m) tap[0][m] = tap[1][m];
    }
    // the running sums of the gates
    if (warp < VPK && lane < CK) {
        float g = lane < n ? gate[(size_t) (t0 + lane) * HV + qh + warp * HK] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float before = __shfl_up_sync(0xffffu, g, o, CK);
            if (lane >= o) g += before;
        }
        const float last = __shfl_sync(0xffffu, g, CK - 1, CK);
        sum[warp][lane] = g;
        p.head[warp].prefix[lane] = __expf(g);
        p.head[warp].suffix[lane] = __expf(last - g);
    }
    __syncthreads();
    if (warp < 2) {   // K K^T and Q K^T from the rounded rows the recurrence reads: a quad pair a tile of 8 x 8
        const int q = (lane >> 2) & 3, ab = mma884_ab_index(lane);
        const __half* const a = warp == 0 ? &sk[8 * (q & 1) + ab][0] : &sq[8 * (q & 1) + ab][0];
        const __half* const b = &sk[8 * (q >> 1) + ab][0];
        float acc[8] = {};
#pragma unroll 4
        for (int s = 0; s < S; s += 8) {
            const uint4 x = *reinterpret_cast<const uint4*>(a + s), y = *reinterpret_cast<const uint4*>(b + s);
            mma884(acc, x.x, x.y, y.x, y.y);
            mma884(acc, x.z, x.w, y.z, y.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) (warp == 0 ? kk : qk)[8 * (q & 1) + mma884_c_row(lane, i)][8 * (q >> 1) + mma884_c_col(lane, i)] = acc[i];
    }
    __syncthreads();
    if (warp < VPK) {
        const int c = lane & 15, half = lane >> 4;   // a column of the matrices; its upper rows, its lower ones
        const float gc = sum[warp][c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {   // (no exponential above the diagonal: the sums can be large negatives)
            const int r = 8 * half + i;
            const float e = r >= c ? __expf(sum[warp][r] - gc) : 0.0f;
            const float b = r < n ? beta[(size_t) (t0 + r) * HV + qh + warp * HK] : 0.0f;
            low[warp][r][c] = r > c ? b * e * kk[r][c] : 0.0f;
            p.head[warp].mqk[r][c] = __float2half_rn(e * qk[r][c]);
        }
        __syncwarp();
        if (lane < CK) {   // (I + L)^-1 by forward substitution, a column a lane
            const float bc = c < n ? beta[(size_t) (t0 + c) * HV + qh + warp * HK] : 0.0f;
#pragma unroll
            for (int r = 0; r < CK; ++r) {
                float v = r == c ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < r; ++j) v = fmaf(-low[warp][r][j], inv[warp][j][c], v);
                inv[warp][r][c] = v;
                p.head[warp].solve[r][c] = __float2half_rn(v * bc);
            }
        }
    }
}

// ---- the recurrence
template <int VPK> struct Stage {
    __half q[CK][QS], k[CK][QS];
    Head head[VPK];
    float v[VPK][LEAD + CK][DV];              // after the inputs of the three tokens before (the loading warp's alone)
};
template <int VPK> struct Shared {
    Stage<VPK> stage[2];
    __half s[VPK][S][DV];                     // the state before the block's tokens
    __half r[VPK][CK][DV], d[VPK][CK][DV];    // the residual, then Delta; Delta as the state's update takes it
    float4 tap[VPK][DV];                      // the convolution's
};
static_assert(2 * sizeof(Shared<3>) <= 96 * 1024, "two launch blocks an SM: each waits for its own chains of products");

// Block (DV value columns, key head): warp j holds value head qh + 16 j, its last warp brings the next tokens' data.  Quad pair q
// owns eight columns (q / 2), of them the tokens' tile of eight rows q % 2 and the same half of S's tiles of eight keys, in
// registers as the accumulators of its update.
template <int VPK>
__global__ void __launch_bounds__(NT, 2) gdn_v70_chunk_kernel(float* __restrict__ state, const float* __restrict__ x, const float* __restrict__ hist,
                                                              const float* __restrict__ w, const Packet<VPK>* __restrict__ packets,
                                                              float* __restrict__ y, int T) {
    constexpr int HV = VPK * HK, C = 2 * HK * S + HV * S, KT = S / 16;
    extern __shared__ __align__(16) unsigned char raw[];
    Shared<VPK>& sm = *reinterpret_cast<Shared<VPK>*>(raw);
    const int col0 = blockIdx.x * DV, qh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int blocks = (T + CK - 1) / CK;
    if (warp == NT / 32 - 1) {
        // Block c's data into its stage, by the last warp, 512 bytes a load: all its loads leave together, while the others compute
        // block c - 2, and wait in registers for the stage to be free.
        constexpr int HB = (int) sizeof(Head) / 16, HL = (VPK * HB + 31) / 32;   // pieces of 16 bytes a head, loads
        uint4 q[8], k[8], m[HL];
        float4 v[VPK][2];
        const int vr = lane >> 2, vc = 4 * (lane & 3);   // of the values: 16 rows of 16, eight rows a load
        const int ch = (2 * HK + qh) * S + col0;         // their first channel; a value head's are HK S further than the last one's
        const auto fetch = [&](int c) {
            const Packet<VPK>& p = packets[(size_t) qh * blocks + c];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = reinterpret_cast<const uint4*>(p.q)[32 * i + lane];   // two rows a load
#pragma unroll
            for (int i = 0; i < 8; ++i) k[i] = reinterpret_cast<const uint4*>(p.k)[32 * i + lane];
#pragma unroll
            for (int i = 0; i < HL; ++i)
                if (32 * i + lane < VPK * HB) m[i] = reinterpret_cast<const uint4*>(p.head)[32 * i + lane];
#pragma unroll
            for (int j = 0; j < VPK; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int at = c * CK + 8 * i + vr;
                    v[j][i] = at < T ? *reinterpret_cast<const float4*>(x + (size_t) at * C + ch + j * HK * S + vc) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
        };
        const auto put = [&](int c) {
            Stage<VPK>& st = sm.stage[c & 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(&st.q[2 * i + (lane >> 4)][8 * (lane & 15)]) = q[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(&st.k[2 * i + (lane >> 4)][8 * (lane & 15)]) = k[i];
#pragma unroll
            for (int i = 0; i < HL; ++i)
                if (32 * i + lane < VPK * HB) reinterpret_cast<uint4*>(st.head)[32 * i + lane] = m[i];
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
#pragma unroll
                for (int i = 0; i < 2; ++i) *reinterpret_cast<float4*>(&st.v[j][LEAD + 8 * i + vr][vc]) = v[j][i];
                // (the last three, for the next block: the other stage's rows that only this warp reads)
                if (vr >= 8 - LEAD) *reinterpret_cast<float4*>(&sm.stage[~c & 1].v[j][vr - (8 - LEAD)][vc]) = v[j][1];
            }
        };
        // The convolution of the values' rows, in place: eight rows of a head at a time, the later ones first.
        const auto convolve = [&](int c) {
            Stage<VPK>& st = sm.stage[c & 1];
#pragma unroll 1
            for (int g = 2 * VPK - 1; g >= 0; --g) {
                const int j = g >> 1, row = 8 * (g & 1) + vr;
                __syncwarp();
                const float4* const a = reinterpret_cast<const float4*>(&st.v[j][row][vc]);   // three tokens before
                const float4* const t = &sm.tap[j][vc];
                const float4 taps[4] = {t[0], t[1], t[2], t[3]};
                const float4 r = convolved(a[0], a[DV / 4], a[2 * (DV / 4)], a[3 * (DV / 4)], taps);
                __syncwarp();
                if (c * CK + row < T) *reinterpret_cast<float4*>(&st.v[j][LEAD + row][vc]) = r;
            }
        };
        fetch(0);
        // the taps and the chunk's history [channel][3]: read together, then stored
        const bool two = lane < DV;   // a head's 48 values of history are a lane's one or two
        float4 taps[VPK];
        float before[VPK][2];
#pragma unroll
        for (int j = 0; j < VPK; ++j) {
            const int at = ch + j * HK * S;
            if (two) taps[j] = reinterpret_cast<const float4*>(w)[at + lane];
            before[j][0] = hist[(size_t) at * LEAD + lane];
            if (two) before[j][1] = hist[(size_t) at * LEAD + 32 + lane];
        }
#pragma unroll
        for (int j = 0; j < VPK; ++j) {
            auto& lead = sm.stage[0].v[j];
            if (two) sm.tap[j][lane] = taps[j];
            lead[lane % LEAD][lane / LEAD] = before[j][0];
            if (two) lead[(32 + lane) % LEAD][(32 + lane) / LEAD] = before[j][1];
        }
        for (int c = 0; c < blocks; ++c) {
            put(c);   // its stage is free: the others are past block c - 2
            if (c + 1 < blocks) fetch(c + 1);
            convolve(c);
            __syncthreads();
        }
        return;
    }
    const int tile = (lane >> 2) & 1, ab = mma884_ab_index(lane), up = 4 * (lane >> 4), col = 8 * ((lane >> 3) & 1);
    const int r0 = 8 * tile + (lane & 1) + up, c0 = col + (lane & 2);   // accumulators 0 and 1; + 2 rows for 2 and 3, + 4 columns for 4 to 7
    const size_t rs = (size_t) HV * S;
    const int head = qh + warp * HK;
    float st[KT][8];   // S times `su`
    float su = 1.0f;
    if (warp < VPK) {
#pragma unroll
        for (int m = 0; m < KT; ++m)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float2 a = *reinterpret_cast<const float2*>(state + (size_t) (16 * m + r0 + (i & 2)) * rs + (size_t) head * S + col0 + c0 + (i & 4));
                st[m][i] = a.x;
                st[m][i + 1] = a.y;
            }
    }
    for (int b = 0; b < blocks; ++b) {
        __syncthreads();   // the stage of block b is filled
        if (warp >= VPK) continue;
        const Stage<VPK>& sg = sm.stage[b & 1];
        const Head& hd = sg.head[warp];
        auto& rr = sm.r[warp];
        auto& dd = sm.d[warp];
        // S in FP16, under a power of two
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < KT; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(st[k][i]));
        const float ups = scale_for(warp_max(m));
#pragma unroll
        for (int k = 0; k < KT; ++k)
#pragma unroll
            for (int i = 0; i < 8; i += 2)
                *reinterpret_cast<uint32_t*>(&sm.s[warp][16 * k + r0 + (i & 2)][c0 + (i & 4)]) = half2_of(st[k][i] * ups, st[k][i + 1] * ups);
        __syncwarp();
        // K S and Q S, four keys a step
        float ks[8] = {}, qs[8] = {};
#pragma unroll 4
        for (int s = 0; s < S; s += 8) {
            const uint4 ka = *reinterpret_cast<const uint4*>(&sg.k[8 * tile + ab][s]), qa = *reinterpret_cast<const uint4*>(&sg.q[8 * tile + ab][s]);
            const uint2 s0 = *reinterpret_cast<const uint2*>(&sm.s[warp][s + (lane & 3)][col + up]);
            const uint2 s1 = *reinterpret_cast<const uint2*>(&sm.s[warp][s + 4 + (lane & 3)][col + up]);
            mma884_rr(ks, ka.x, ka.y, s0.x, s0.y);
            mma884_rr(qs, qa.x, qa.y, s0.x, s0.y);
            mma884_rr(ks, ka.z, ka.w, s1.x, s1.y);
            mma884_rr(qs, qa.z, qa.w, s1.x, s1.y);
        }
        const float down = 1.0f / (ups * su);
        // the residual V - diag(exp G) K S
        float mr = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = r0 + (i & 2);
            const float2 v = *reinterpret_cast<const float2*>(&sg.v[warp][LEAD + row][c0 + (i & 4)]);
            const float e = hd.prefix[row] * down;
            ks[i] = fmaf(-e, ks[i], v.x);
            ks[i + 1] = fmaf(-e, ks[i + 1], v.y);
            mr = fmaxf(mr, fmaxf(fabsf(ks[i]), fabsf(ks[i + 1])));
        }
        const float upr = scale_for(warp_max(mr));
#pragma unroll
        for (int i = 0; i < 8; i += 2) *reinterpret_cast<uint32_t*>(&rr[r0 + (i & 2)][c0 + (i & 4)]) = half2_of(ks[i] * upr, ks[i + 1] * upr);
        __syncwarp();
        // Delta = solve R
        float dl[8];
        const auto times = [&](float (&acc)[8], const __half (&a)[CK][CK]) {   // acc = A rr, four tokens a step
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int s = 0; s < CK; s += 8) {
                const uint4 x = *reinterpret_cast<const uint4*>(&a[8 * tile + ab][s]);
                const uint2 r = *reinterpret_cast<const uint2*>(&rr[s + (lane & 3)][col + up]), n = *reinterpret_cast<const uint2*>(&rr[s + 4 + (lane & 3)][col + up]);
                mma884_rr(acc, x.x, x.y, r.x, r.y);
                mma884_rr(acc, x.z, x.w, n.x, n.y);
            }
        };
        times(dl, hd.solve);
        float md = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) md = fmaxf(md, fabsf(dl[i]));
        const float upd = scale_for(warp_max(md));   // of Delta times upr
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = r0 + (i & 2), cc = c0 + (i & 4);
            const float f = hd.suffix[row] * upd;
            *reinterpret_cast<uint32_t*>(&rr[row][cc]) = half2_of(dl[i] * upd, dl[i + 1] * upd);
            *reinterpret_cast<uint32_t*>(&dd[row][cc]) = half2_of(dl[i] * f, dl[i + 1] * f);
        }
        __syncwarp();
        // out = diag(exp G) Q S + M Delta
        const float ud = upr * upd, downd = 1.0f / ud, norm = rsqrtf((float) S);
        times(dl, hd.mqk);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = r0 + (i & 2), at = b * CK + row;
            const float e = hd.prefix[row] * down;
            if (at < T)
                *reinterpret_cast<float2*>(y + ((size_t) at * HV + head) * S + col0 + c0 + (i & 4)) =
                    make_float2(fmaf(dl[i], downd, e * qs[i]) * norm, fmaf(dl[i + 1], downd, e * qs[i + 1]) * norm);
        }
        // S = exp(G_last) S + K^T diag(exp(G_last - G)) Delta, from now on times ud
        const float decay = hd.prefix[CK - 1] * (ud / su);
        su = ud;
        uint2 db[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) db[s] = *reinterpret_cast<const uint2*>(&dd[4 * s + (lane & 3)][col + up]);
#pragma unroll
        for (int k = 0; k < KT; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) st[k][i] *= decay;
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int k = 0; k < KT; ++k) {
                const uint2 a = *reinterpret_cast<const uint2*>(&sg.k[4 * s + (lane & 3)][16 * k + 8 * tile + up]);
                mma884_cr(st[k], a.x, a.y, db[s].x, db[s].y);
            }
    }
    if (warp < VPK) {
        const float down = 1.0f / su;
#pragma unroll
        for (int m = 0; m < KT; ++m)
#pragma unroll
            for (int i = 0; i < 8; i += 2)
                *reinterpret_cast<float2*>(state + (size_t) (16 * m + r0 + (i & 2)) * rs + (size_t) head * S + col0 + c0 + (i & 4)) =
                    make_float2(st[m][i] * down, st[m][i + 1] * down);
    }
}

// the closing norm rmsnorm(o) * gamma * act(z) over a head's 128 columns, into the out projection's rows
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
template <int HV>
__global__ void __launch_bounds__(S) gdn_v70_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                                                         const float* __restrict__ y, uint16_t* __restrict__ y16, float* __restrict__ yn,
                                                         GdnGate act) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = oc * oc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float zv = z[at];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
    if (y16) y16[at] = __half_as_ushort(__float2half_rn(v));
    if (yn) yn[at] = v;
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <int HV>
__global__ void gdn_v70_history_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    constexpr int C = 2 * HK * S + HV * S;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[LEAD];
    for (int k = 0; k < LEAD; ++k) {
        const int64_t t = T - LEAD + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * LEAD + (int) (t + LEAD)];
    }
    for (int k = 0; k < LEAD; ++k) hist[c * LEAD + k] = v[k];
}

template <int HV>
void run(float* state, float* hist, const float* qkv, const float* conv_w, const float* gate, const float* beta, const float* z,
         const float* gamma, float eps, void* work, float* y, uint16_t* y16, int64_t T, cudaStream_t s, GdnGate act, float* yn) {
    constexpr int VPK = HV / HK;
    auto* const packets = static_cast<Packet<VPK>*>(work);
    const unsigned blocks = (unsigned) ((T + CK - 1) / CK);
    if ((uintptr_t) conv_w % 16 != 0) {
        basalt::log::error("basalt", "gdn recurrence (V100): the convolution's taps are not aligned to 16 bytes");
        std::abort();
    }
    // the shared-memory opt-in is per device
    if (cudaFuncSetAttribute(gdn_v70_chunk_kernel<VPK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Shared<VPK>)) != cudaSuccess) {
        basalt::log::error("basalt", "gdn recurrence (V100): shared-memory opt-in failed");
        std::abort();
    }
    gdn_v70_prepare_kernel<VPK><<<dim3(blocks, HK), NT, 0, s>>>(qkv, hist, conv_w, gate, beta, eps, (int) T, packets);
    gdn_v70_chunk_kernel<VPK><<<dim3(S / DV, HK), NT, sizeof(Shared<VPK>), s>>>(state, qkv, hist, conv_w, packets, y, (int) T);
    gdn_v70_history_kernel<HV><<<(2 * HK * S + HV * S) / 128, 128, 0, s>>>(hist, qkv, T);   // once both have read the one before it
    if (y16 || yn) gdn_v70_norm_kernel<HV><<<dim3((unsigned) T, HV), S, 0, s>>>(z, gamma, eps, y, y16, yn, act);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "gdn recurrence (V100): %s", cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

uint64_t gdn_work_bytes_v70(int64_t T, int v_heads) {
    const uint64_t blocks = (uint64_t) (T + CK - 1) / CK;
    const uint64_t packet = sizeof(Packet<1>) + (uint64_t) (v_heads / HK - 1) * sizeof(Head);   // Packet<v_heads / HK>
    return blocks * HK * packet;
}
static_assert(sizeof(Packet<2>) == sizeof(Packet<1>) + sizeof(Head) && sizeof(Packet<3>) == sizeof(Packet<1>) + 2 * sizeof(Head));

void gdn_recurrence_v70(float* state, float* history, const float* qkv, const float* conv_w, const float* gate, const float* beta,
                        const float* z, const float* gamma, float eps, void* work, float* y, uint16_t* y16, int64_t T, void* stream,
                        GdnGate act, float* yn, int v_heads) {
    if (T <= 0) return;
    if (v_heads == 16) run<16>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, y, y16, T, (cudaStream_t) stream, act, yn);
    else if (v_heads == 32) run<32>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, y, y16, T, (cudaStream_t) stream, act, yn);
    else run<48>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, y, y16, T, (cudaStream_t) stream, act, yn);
}

}  // namespace basalt::kernels
