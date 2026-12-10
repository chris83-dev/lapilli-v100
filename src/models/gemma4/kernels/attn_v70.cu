// src/models/gemma4/kernels/attn_v70.cu - (Lapilli, V100) the attention on Volta's own tensor cores (WMMA 16x16x16: fp16 in, fp32
// accumulate), in place of attn_mma.cu's kernels, whose m16n8k16 products, ldmatrix and cp.async a V100 only emulates: a prompt chunk's
// rows over an fp16 cache whose keys are stored (attn_prompt_v70), and a decode window's rows over an fp16 cache (attn_decode_v70).
//
// The arithmetic is attn_mma.cu's (queries, keys, values and probabilities rounded to fp16, the scores and the output summed in fp32,
// an online softmax base 2 per row over tiles of keys on a fixed grid of positions) in another order of summation, laid out as
// gqa_attn.cu's prompt_wmma8_kernel on this card.  A tile none of whose keys a row sees leaves the row as it was (its
// maximum, its sum and its output: times one, plus zero), so a row's bits depend on its own keys alone, whatever the rows beside it.
// Volta's WMMA accumulator layout is relied on (gqa_attn.hpp's gqa_wmma_layout_ok measures it): element e of a lane is in row
// r0 + (e & 2), r0 = (lane & 1) + 8 ((lane >> 2) & 1) + 4 ((lane >> 4) & 1), column 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1).
#include "attn_v70.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4 {
namespace {

using namespace nvcuda;

constexpr float kLog2e = 1.4426950408889634f;
constexpr int kMaxSplits = 64;   // a decode row's keys, split over at most that many blocks (attn_scratch_floats holds kMaxChunks)
constexpr float kNeg = -1e30f;   // a row's maximum before its first key (finite: the first factor is 0 or 1, never NaN)

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int acc_row(int lane) { return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1); }
__device__ __forceinline__ int acc_col(int lane, int e) { return 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1); }
__device__ __forceinline__ float row_max(float v) {   // over the four lanes of a row
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
}
__device__ __forceinline__ float row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}

// ---------------------------------------------------------------- a prompt chunk

// A block: eight warps.  Head width 256: a warp 16 rows (a row a query head of one position), 128 rows a block, tiles of 32 keys.
// Width 512: a warp 16 rows and half the width (its partial scores added to the other half's through shared memory, in one order),
// 64 rows a block, tiles of 16 keys (the queries, the tile and the exchange fit a V100's 96 KB).
template <int HD>
struct PromptCfg {
    static constexpr int NW = 8, NTH = 32 * NW, SW = 256, DS = HD / SW, RG = NW / DS, ROWS = 16 * RG;
    static constexpr int KT = HD == 256 ? 32 : 16, CT = KT / 16;   // keys a tile, 16-key fragments of it
    static constexpr int LD = HD + 8, NDF = SW / 16;
    static constexpr int CPR = HD / 8, LPT = KT * CPR / NTH;       // 8-value pieces a key, pieces of a tile a thread
    struct Smem {
        alignas(32) __half q[ROWS][LD];
        alignas(32) __half kv[KT][LD];
        alignas(32) __half p[RG][16][KT + 8];
        float sx[DS > 1 ? NW : 1][32][DS > 1 ? CT * 8 : 1];
    };
    static_assert(sizeof(Smem) <= 98304, "a V100's dynamic shared memory");
};

// (v0.13) POOL: the KV pool's strides (p.cs, p.vcs) read; false (no pool, the only case under Windows) the v0.12 reads exactly
template <int HD, bool POOL>
__global__ void __launch_bounds__(PromptCfg<HD>::NTH, 1) prompt_v70_kernel(PromptV70 a, int rows, KvStrides p) {
    using C = PromptCfg<HD>;
    constexpr int KT = C::KT, LD = C::LD, NDF = C::NDF, LPT = C::LPT, CPR = C::CPR, DS = C::DS;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    typename C::Smem& sm = *reinterpret_cast<typename C::Smem*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rg = warp / DS, ds = warp % DS;
    const int G = a.n_head / a.n_kv, PB = C::ROWS / G, W = a.window;
    const int kvh = blockIdx.y;
    const int first = (int) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest key runs first
    const int last = min(first + PB, rows) - 1;
    const bool span = W > 0 && a.span_end > 0;
    const int kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int kmax = span ? (int) a.span_end - 1 : (int) a.pos0 + last;
    for (int i = tid; i < C::ROWS * HD / 4; i += C::NTH) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int row = first + r / G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < PB * G && row < rows) v = *reinterpret_cast<const float4*>(a.q + ((size_t) row * a.n_head + kvh * G + r % G) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z, v.w);
    }
    // the lane's two rows of the warp's 16, the keys each sees
    const int r0 = acc_row(lane), ra = rg * 16 + r0, rb = ra + 2;
    const int row_a = first + ra / G, row_b = first + rb / G;
    const bool live_a = ra < PB * G && row_a < rows, live_b = rb < PB * G && row_b < rows;
    const bool mine = rg * 16 < PB * G && first + rg * 16 / G < rows;   // the warp has a row (it keeps the barriers)
    const int hi_a = span ? kmax : (int) a.pos0 + row_a, hi_b = span ? kmax : (int) a.pos0 + row_b;
    const int lo_a = W > 0 ? (int) a.pos0 + row_a - W + 1 : 0, lo_b = W > 0 ? (int) a.pos0 + row_b - W + 1 : 0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NDF];
#pragma unroll
    for (int j = 0; j < NDF; ++j) wmma::fill_fragment(fo[j], 0.0f);
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int t0 = kmin / KT, t1 = kmax / KT;
    // the tiles whose keys every row of the block sees (past the window's start of its last row, up to its first row)
    const int all0 = W > 0 ? ((int) a.pos0 + last - W + 1 + KT - 1) / KT : 0, all1 = ((int) a.pos0 + first + 1) / KT;
    const int cap = (int) a.cap;
    const int cell_t = tid / CPR, d8 = (tid % CPR) * 8;
    constexpr int CSTEP = C::NTH / CPR;   // keys between a thread's pieces
    uint4 fk[LPT], fv[LPT];               // the next tile's K and V
    const auto fetch = [&](int ti, bool v_too) {
        const __half* base = v_too ? a.v : a.k;
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int key = ti * KT + cell_t + CSTEP * u;
            uint4 w = make_uint4(0, 0, 0, 0);
            if (key >= kmin && key <= kmax) {
                if constexpr (POOL) w = *reinterpret_cast<const uint4*>(base + kv_elem(v_too ? p.vcs : p.cs, key % cap, a.n_kv, kvh, HD, 2) + d8);
                else w = *reinterpret_cast<const uint4*>(base + ((size_t) (key % cap) * a.n_kv + kvh) * HD + d8);   // the v0.12 read
            }
            if (v_too) fv[u] = w;
            else fk[u] = w;
        }
    };
    const auto commit = [&](const uint4 (&f)[LPT]) {
#pragma unroll
        for (int u = 0; u < LPT; ++u) *reinterpret_cast<uint4*>(&sm.kv[cell_t + CSTEP * u][d8]) = f[u];
    };
    fetch(t0, false);
    fetch(t0, true);
    for (int ti = t0; ti <= t1; ++ti) {
        const int k0 = ti * KT;
        const bool more = ti < t1;
        __syncthreads();   // the previous tile's V is read (and the queries are written)
        commit(fk);
        __syncthreads();
        if (more) fetch(ti + 1, false);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[C::CT];
#pragma unroll
        for (int ct = 0; ct < C::CT; ++ct) wmma::fill_fragment(fs[ct], 0.0f);
        if (mine) {
#pragma unroll
            for (int k = 0; k < C::SW; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sm.q[rg * 16][ds * C::SW + k], LD);
#pragma unroll
                for (int ct = 0; ct < C::CT; ++ct) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &sm.kv[ct * 16][ds * C::SW + k], LD);
                    wmma::mma_sync(fs[ct], fa, fb, fs[ct]);
                }
            }
            if constexpr (DS > 1) {
#pragma unroll
                for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                    for (int e = 0; e < 8; ++e) sm.sx[warp][lane][ct * 8 + e] = fs[ct].x[e];
            }
        }
        __syncthreads();   // K is read (and the halves' scores are in)
        commit(fv);
        if (mine) {
            if constexpr (DS > 1) {   // the head's scores: its halves' in order
#pragma unroll
                for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float s = sm.sx[rg * DS][lane][ct * 8 + e];
#pragma unroll
                        for (int d = 1; d < DS; ++d) s += sm.sx[rg * DS + d][lane][ct * 8 + e];
                        fs[ct].x[e] = s;
                    }
            }
#pragma unroll
            for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) fs[ct].x[e] *= kLog2e;
            const bool all = !span && ti >= all0 && ti < all1;
            if (!all) {
#pragma unroll
                for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int key = k0 + 16 * ct + acc_col(lane, e);
                        const bool vis = (e & 2) ? key >= lo_b && key <= hi_b : key >= lo_a && key <= hi_a;
                        fs[ct].x[e] = vis ? fs[ct].x[e] : -INFINITY;
                    }
            }
            float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
            for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (e & 2) mx_b = fmaxf(mx_b, fs[ct].x[e]);
                    else mx_a = fmaxf(mx_a, fs[ct].x[e]);
                }
            mx_a = row_max(mx_a);
            mx_b = row_max(mx_b);
            const float na = fmaxf(m_a, mx_a), nb = fmaxf(m_b, mx_b);
            const bool moved = __any_sync(0xffffffffu, na != m_a || nb != m_b);
            float ps_a = 0.0f, ps_b = 0.0f;
            __half (*pw)[KT + 8] = sm.p[rg];
#pragma unroll
            for (int ct = 0; ct < C::CT; ++ct)
#pragma unroll
                for (int e = 0; e < 8; e += 2) {   // two keys of one row side by side
                    const float m = (e & 2) ? nb : na;
                    float p0 = exp2f(fs[ct].x[e] - m), p1 = exp2f(fs[ct].x[e + 1] - m);
                    if (!all) {
                        if (fs[ct].x[e] == -INFINITY) p0 = 0.0f;
                        if (fs[ct].x[e + 1] == -INFINITY) p1 = 0.0f;
                    }
                    if (e & 2) {
                        ps_b += p0;
                        ps_b += p1;
                    } else {
                        ps_a += p0;
                        ps_a += p1;
                    }
                    if (ds == 0) *reinterpret_cast<__half2*>(&pw[r0 + (e & 2)][16 * ct + acc_col(lane, e)]) = __floats2half2_rn(p0, p1);
                }
            ps_a = row_sum(ps_a);
            ps_b = row_sum(ps_b);
            float al_a = 1.0f, al_b = 1.0f;
            if (moved) {
                al_a = exp2f(m_a - na);
                al_b = exp2f(m_b - nb);
#pragma unroll
                for (int j = 0; j < NDF; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) fo[j].x[e] *= (e & 2) ? al_b : al_a;
            }
            m_a = na;
            m_b = nb;
            l_a = fmaf(l_a, al_a, ps_a);
            l_b = fmaf(l_b, al_b, ps_b);
        }
        __syncthreads();   // V is in (and the rows' probabilities)
        if (more) fetch(ti + 1, true);
        if (mine) {
#pragma unroll
            for (int kk = 0; kk < KT; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, &sm.p[rg][0][kk], KT + 8);
#pragma unroll
                for (int j = 0; j < NDF; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, &sm.kv[kk][ds * C::SW + 16 * j], LD);
                    wmma::mma_sync(fo[j], fp, fb, fo[j]);
                }
            }
        }
    }
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;
#pragma unroll
    for (int j = 0; j < NDF; ++j)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const int d = ds * C::SW + 16 * j + acc_col(lane, e);
            if (e & 2) {
                if (live_b) *reinterpret_cast<float2*>(&a.out[((size_t) row_b * a.n_head + head_b) * HD + d]) = make_float2(fo[j].x[e] * ib, fo[j].x[e + 1] * ib);
            } else {
                if (live_a) *reinterpret_cast<float2*>(&a.out[((size_t) row_a * a.n_head + head_a) * HD + d]) = make_float2(fo[j].x[e] * ia, fo[j].x[e + 1] * ia);
            }
        }
}

template <int HD>
void launch_prompt(const PromptV70& a, int rows, cudaStream_t st, KvStrides p) {
    using C = PromptCfg<HD>;
    const int PB = C::ROWS / (a.n_head / a.n_kv);
    const auto kernel = p.cs || p.vcs ? prompt_v70_kernel<HD, true> : prompt_v70_kernel<HD, false>;   // (v0.13)
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(typename C::Smem));
    kernel<<<dim3((unsigned) ((rows + PB - 1) / PB), (unsigned) a.n_kv), C::NTH, sizeof(typename C::Smem), st>>>(a, rows, p);
}

// ---------------------------------------------------------------- a decode window

// A block: one tile of 16 (row, query head) pairs of one key/value head, and one split of the keys: tiles of KT keys on the positions'
// grid, tile t in split t % splits, so a row's keys fall in splits and in their order by their positions alone, and a window's rows
// read each key once.  NW warps, a warp 64 dims of the head: its part of the scores (as attn_mma.cu's decode: the queries as two fp16
// terms, a derived key too, so the scores keep the fp32 queries and keys), then its columns of the output.  ONE: the keys are the
// values, K = rope(V k_norm).  The split's (maximum, sum, unnormalized output) per row go to the scratch [row][head][split][HD + 2],
// merged by merge_v70_kernel.
template <int HD, bool ONE>
struct DecCfg {
    static constexpr int SW = 64, NW = HD / SW, NTH = 32 * NW, KT = HD == 256 ? 32 : 16, CT = KT / 16, LD = HD + 8, NDF = SW / 16;
    static constexpr int H = HD / 2, CPR = HD / 8, PAIRS = HD / 16;
    static constexpr int LPT = KT * CPR / NTH;   // a thread's 8-value pieces of a tile (ONE: half as many pairs of pieces)
    struct Smem {
        alignas(32) __half q[2][16][LD];          // the queries' two terms
        alignas(32) __half kv[KT][LD];            // the tile's K, then its V
        alignas(32) __half kl[ONE ? KT : 1][LD];  // ONE: the keys' second terms
        alignas(32) float ss[NW][16][KT + 4];     // the warps' partial scores
        alignas(32) __half p[16][KT + 8];
        float rm[16], rl[16], ra[16];         // a row's maximum, sum, and the factor of what came before
        int rlo[16], rhi[16];                 // the keys a row sees
    };
    static_assert(sizeof(Smem) <= 98304, "a V100's dynamic shared memory");
};

template <int HD, bool ONE, bool POOL>   // (v0.13) POOL: as prompt_v70_kernel's
__global__ void __launch_bounds__(DecCfg<HD, ONE>::NTH) decode_v70_kernel(DecodeV70 a, int rows, int splits, KvStrides p) {
    using C = DecCfg<HD, ONE>;
    constexpr int KT = C::KT, LD = C::LD, NW = C::NW, NTH = C::NTH, LPT = C::LPT, CPR = C::CPR, NDF = C::NDF, H = C::H;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    typename C::Smem& sm = *reinterpret_cast<typename C::Smem*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = a.n_head / a.n_kv, M = rows * G, W = a.window, kvh = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int first = m0 / G, last = (min(m0 + 16, M) - 1) / G;   // the tile's rows (consecutive positions)
    const int kmax = a.pos[last], kmin = W > 0 ? max(0, a.pos[first] - W + 1) : 0;
    const int t0 = kmin / KT, t1 = kmax / KT;
    int ti = t0 + (((int) blockIdx.x - t0 % splits) + splits) % splits;   // the split's first tile at or after t0
    if (ti > t1) return;
    const int cap = (int) a.cap;
    // the queries, four values a load
    for (int i = tid; i < 16 * HD / 4; i += NTH) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4, m = m0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < M) v = *reinterpret_cast<const float4*>(a.q + ((size_t) (m / G) * a.n_head + kvh * G + m % G) * HD + c);
        const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        *reinterpret_cast<__half2*>(&sm.q[0][r][c]) = h0;
        *reinterpret_cast<__half2*>(&sm.q[0][r][c + 2]) = h1;
        *reinterpret_cast<__half2*>(&sm.q[1][r][c]) = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
        *reinterpret_cast<__half2*>(&sm.q[1][r][c + 2]) = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
    }
    if (tid < 16) {
        const int m = m0 + tid, p = m < M ? a.pos[m / G] : -1;   // a padding row sees no key
        sm.rlo[tid] = W > 0 ? p - W + 1 : 0;
        sm.rhi[tid] = p;
        sm.rm[tid] = kNeg;
        sm.rl[tid] = 0.0f;
    }
    // the next tile's values (and keys) in registers.  ONE: pairs of pieces, dims 8 p.. and H + 8 p..
    uint4 fk[ONE ? 1 : LPT], fv[LPT];
    const int cell_t = tid / CPR, d8 = (tid % CPR) * 8;
    constexpr int CSTEP = NTH / CPR;
    const int pp = tid % C::PAIRS, cell_p = tid / C::PAIRS;
    constexpr int PSTEP = NTH / C::PAIRS;
    const auto fetch = [&](int t) {
        if constexpr (ONE) {
#pragma unroll
            for (int u = 0; u < LPT / 2; ++u) {
                const int key = t * KT + cell_p + PSTEP * u;
                fv[2 * u] = fv[2 * u + 1] = make_uint4(0, 0, 0, 0);
                if (key >= kmin && key <= kmax) {
                    // (v0.13) with the KV pool its cells' stride; without it the v0.12 read
                    const __half* src = POOL ? a.k + kv_elem(p.cs, key % cap, a.n_kv, kvh, HD, 2) + 8 * pp
                                             : a.k + ((size_t) (key % cap) * a.n_kv + kvh) * HD + 8 * pp;
                    fv[2 * u] = *reinterpret_cast<const uint4*>(src);
                    fv[2 * u + 1] = *reinterpret_cast<const uint4*>(src + H);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < LPT; ++u) {
                const int key = t * KT + cell_t + CSTEP * u;
                fk[u] = fv[u] = make_uint4(0, 0, 0, 0);
                if (key >= kmin && key <= kmax) {
                    if constexpr (POOL) {   // (v0.13) K and V each through kv_elem: with the KV pool their cells sit cs / vcs bytes apart
                        fk[u] = *reinterpret_cast<const uint4*>(a.k + kv_elem(p.cs, key % cap, a.n_kv, kvh, HD, 2) + d8);
                        fv[u] = *reinterpret_cast<const uint4*>(a.v + kv_elem(p.vcs, key % cap, a.n_kv, kvh, HD, 2) + d8);
                    } else {   // the v0.12 reads
                        const size_t at = ((size_t) (key % cap) * a.n_kv + kvh) * HD + d8;
                        fk[u] = *reinterpret_cast<const uint4*>(a.k + at);
                        fv[u] = *reinterpret_cast<const uint4*>(a.v + at);
                    }
                }
            }
        }
    };
    const auto commit_k = [&](int t) {
        if constexpr (ONE) {
#pragma unroll
            for (int u = 0; u < LPT / 2; ++u) {
                const int cell = cell_p + PSTEP * u, key = t * KT + cell;
                const __half2* vx = reinterpret_cast<const __half2*>(&fv[2 * u]);
                const __half2* vy = reinterpret_cast<const __half2*>(&fv[2 * u + 1]);
                const float4* lo = reinterpret_cast<const float4*>(a.rope_lo + 2 * ((size_t) (key & 255) * H + 8 * pp));
                const float4* hi = reinterpret_cast<const float4*>(a.rope_hi + 2 * ((size_t) (key >> 8) * H + 8 * pp));
#pragma unroll
                for (int c = 0; c < 4; ++c) {   // two pairs (i, i + H)
                    const int i = 8 * pp + 2 * c;
                    const float2 x = __half22float2(vx[c]), y = __half22float2(vy[c]);
                    const float2 nx = __ldg(reinterpret_cast<const float2*>(a.k_norm + i)), ny = __ldg(reinterpret_cast<const float2*>(a.k_norm + H + i));
                    const float4 tl = __ldg(lo + c), th = __ldg(hi + c);   // (cos, sin) of two dims
                    float2 ox, oy;
                    const float kx0 = x.x * nx.x, ky0 = y.x * ny.x, kx1 = x.y * nx.y, ky1 = y.y * ny.y;
                    const float co0 = th.x * tl.x - th.y * tl.y, si0 = th.y * tl.x + th.x * tl.y;
                    const float co1 = th.z * tl.z - th.w * tl.w, si1 = th.w * tl.z + th.z * tl.w;
                    ox.x = i < a.rot ? kx0 * co0 - ky0 * si0 : kx0;
                    oy.x = i < a.rot ? ky0 * co0 + kx0 * si0 : ky0;
                    ox.y = i + 1 < a.rot ? kx1 * co1 - ky1 * si1 : kx1;
                    oy.y = i + 1 < a.rot ? ky1 * co1 + kx1 * si1 : ky1;
                    const __half2 hx = __floats2half2_rn(ox.x, ox.y), hy = __floats2half2_rn(oy.x, oy.y);
                    const float2 gx = __half22float2(hx), gy = __half22float2(hy);
                    *reinterpret_cast<__half2*>(&sm.kv[cell][i]) = hx;
                    *reinterpret_cast<__half2*>(&sm.kv[cell][i + H]) = hy;
                    *reinterpret_cast<__half2*>(&sm.kl[cell][i]) = __floats2half2_rn(ox.x - gx.x, ox.y - gx.y);
                    *reinterpret_cast<__half2*>(&sm.kl[cell][i + H]) = __floats2half2_rn(oy.x - gy.x, oy.y - gy.y);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < LPT; ++u) *reinterpret_cast<uint4*>(&sm.kv[cell_t + CSTEP * u][d8]) = fk[u];
        }
    };
    const auto commit_v = [&]() {
        if constexpr (ONE) {
#pragma unroll
            for (int u = 0; u < LPT / 2; ++u) {
                *reinterpret_cast<uint4*>(&sm.kv[cell_p + PSTEP * u][8 * pp]) = fv[2 * u];
                *reinterpret_cast<uint4*>(&sm.kv[cell_p + PSTEP * u][8 * pp + H]) = fv[2 * u + 1];
            }
        } else {
#pragma unroll
            for (int u = 0; u < LPT; ++u) *reinterpret_cast<uint4*>(&sm.kv[cell_t + CSTEP * u][d8]) = fv[u];
        }
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NDF];
#pragma unroll
    for (int j = 0; j < NDF; ++j) wmma::fill_fragment(fo[j], 0.0f);
    const int dim0 = warp * C::SW;
    fetch(ti);
    for (; ti <= t1; ti += splits) {
        const int k0 = ti * KT;
        __syncthreads();   // the previous tile's V is read (and the queries and the rows' keys are written)
        commit_k(ti);
        __syncthreads();
        // this warp's 64 dims of the scores
#pragma unroll
        for (int ct = 0; ct < C::CT; ++ct) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
            wmma::fill_fragment(fs, 0.0f);
#pragma unroll
            for (int k = 0; k < C::SW; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.kv[ct * 16][dim0 + k], LD);
                wmma::load_matrix_sync(fa, &sm.q[0][0][dim0 + k], LD);
                wmma::mma_sync(fs, fa, fb, fs);
                if constexpr (ONE) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fl;
                    wmma::load_matrix_sync(fl, &sm.kl[ct * 16][dim0 + k], LD);
                    wmma::mma_sync(fs, fa, fl, fs);
                }
                wmma::load_matrix_sync(fa, &sm.q[1][0][dim0 + k], LD);
                wmma::mma_sync(fs, fa, fb, fs);
            }
            wmma::store_matrix_sync(&sm.ss[warp][0][ct * 16], fs, KT + 4, wmma::mem_row_major);
        }
        __syncthreads();   // K is read, the partial scores are in
        commit_v();
        // the online softmax: HD 256, a warp 4 rows of 32 keys (a lane a key); HD 512, 2 rows of 16 keys (a lane 16 keys of one row)
        {
            constexpr int NR = KT == 32 ? 4 : 1;
            const int key_l = KT == 32 ? lane : (lane & 15);
            const int key = k0 + key_l;
            float sc[NR], mx[NR], mn[NR], al[NR], pr[NR], l[NR];
            bool in[NR];
            int row[NR];
#pragma unroll
            for (int k = 0; k < NR; ++k) {
                row[k] = KT == 32 ? warp + 4 * k : 2 * warp + (lane >> 4);
                in[k] = key >= sm.rlo[row[k]] && key <= sm.rhi[row[k]];
                float s = sm.ss[0][row[k]][key_l];
#pragma unroll
                for (int d = 1; d < NW; ++d) s += sm.ss[d][row[k]][key_l];
                sc[k] = s * kLog2e;
                mx[k] = in[k] ? sc[k] : -INFINITY;
            }
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < NR; ++k) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], o));
#pragma unroll
            for (int k = 0; k < NR; ++k) {
                const float m_old = sm.rm[row[k]];
                mn[k] = fmaxf(m_old, mx[k]);
                al[k] = exp2f(m_old - mn[k]);
                pr[k] = in[k] ? exp2f(sc[k] - mn[k]) : 0.0f;
                sm.p[row[k]][key_l] = __float2half_rn(pr[k]);
                l[k] = pr[k];
            }
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < NR; ++k) l[k] += __shfl_xor_sync(0xffffffffu, l[k], o);
            __syncwarp();   // every lane has read rm before the row's first lane moves it
            if (key_l == 0)
#pragma unroll
                for (int k = 0; k < NR; ++k) {
                    sm.rm[row[k]] = mn[k];
                    sm.rl[row[k]] = fmaf(sm.rl[row[k]], al[k], l[k]);
                    sm.ra[row[k]] = al[k];
                }
        }
        __syncthreads();   // V, the probabilities and the factors are in
        if (ti + splits <= t1) fetch(ti + splits);
        {   // O = O alpha + P V: this warp's 64 columns
            const int r0 = acc_row(lane);
            const float a0 = sm.ra[r0], a2 = sm.ra[r0 + 2];
#pragma unroll
            for (int j = 0; j < NDF; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) fo[j].x[e] *= (e & 2) ? a2 : a0;
#pragma unroll
            for (int kk = 0; kk < KT; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, &sm.p[0][kk], KT + 8);
#pragma unroll
                for (int j = 0; j < NDF; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, &sm.kv[kk][dim0 + 16 * j], LD);
                    wmma::mma_sync(fo[j], fp, fb, fo[j]);
                }
            }
        }
    }
    __syncthreads();
    // the split's partial of each row: two values a store
    const int r0 = acc_row(lane);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = r0 + 2 * h, m = m0 + i;
        if (m >= M) continue;
        float* out = a.part + (((size_t) (m / G) * a.n_head + kvh * G + m % G) * splits + blockIdx.x) * (HD + 2);
        if (warp == 0 && (lane & 10) == 0) *reinterpret_cast<float2*>(out) = make_float2(sm.rm[i], sm.rl[i]);
#pragma unroll
        for (int j = 0; j < NDF; ++j)
#pragma unroll
            for (int e = 2 * h; e < 8; e += 4)
                *reinterpret_cast<float2*>(out + 2 + dim0 + 16 * j + acc_col(lane, e)) = make_float2(fo[j].x[e], fo[j].x[e + 1]);
    }
}

// grid (row * n_head): the row's splits merged in their order, each one's weight 2^(max - M) computed once.  A row's splits are those
// of the tiles its own keys touch.  A thread two values, eight splits' loads at a time.
template <int HD>
__global__ void __launch_bounds__(HD / 2) merge_v70_kernel(DecodeV70 a, int kt, int rows, int splits) {
    __shared__ float sm[kMaxSplits], sl[kMaxSplits], wt[kMaxSplits];
    const int tid = threadIdx.x, r = blockIdx.x / a.n_head, head = blockIdx.x % a.n_head;
    if (r >= rows) return;
    const int pos = a.pos[r], t0 = (a.window > 0 ? max(0, pos - a.window + 1) : 0) / kt, n = min(splits, pos / kt - t0 + 1);
    const float* part = a.part + ((size_t) r * a.n_head + head) * splits * (HD + 2);
    if (tid < splits) {   // a split's maximum and sum
        const bool on = (tid - t0 % splits + splits) % splits < n;
        const float2 v = on ? *reinterpret_cast<const float2*>(part + (size_t) tid * (HD + 2)) : make_float2(-INFINITY, 0.0f);
        sm[tid] = v.x;
        sl[tid] = v.y;
    }
    __syncthreads();
    if (tid < 32) {
        float M = -INFINITY;
        for (int s = tid; s < splits; s += 32) M = fmaxf(M, sm[s]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        for (int s = tid; s < splits; s += 32) wt[s] = sm[s] == -INFINITY ? 0.0f : exp2f(sm[s] - M);
    }
    __syncthreads();
    float L = 0.0f;
    for (int s = 0; s < splits; ++s) L += sl[s] * wt[s];
    const float inv_l = 1.0f / L;
    const float2* p = reinterpret_cast<const float2*>(part + 2) + tid;
    float x = 0.0f, y = 0.0f;
#pragma unroll 1
    for (int s = 0; s < splits; s += 8) {   // splits: a multiple of 8
        float2 v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = p[(size_t) (s + j) * (HD / 2 + 1)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = wt[s + j];
            if (w != 0.0f) {
                x += v[j].x * w;
                y += v[j].y * w;
            }
        }
    }
    const size_t at = (((size_t) r * a.n_head + head) * HD) / 2 + tid;
    if (a.act)
        static_cast<uint32_t*>(a.act)[at] = (uint32_t) basalt::kernels::bf16_from_f32(x * inv_l) |
                                            (uint32_t) basalt::kernels::bf16_from_f32(y * inv_l) << 16;
    else reinterpret_cast<float2*>(a.out)[at] = make_float2(x * inv_l, y * inv_l);
}

template <int HD, bool ONE>
void launch_decode(const DecodeV70& a, int rows, int splits, cudaStream_t st, KvStrides p) {
    using C = DecCfg<HD, ONE>;
    const int M = rows * (a.n_head / a.n_kv);
    const auto kernel = p.cs || p.vcs ? decode_v70_kernel<HD, ONE, true> : decode_v70_kernel<HD, ONE, false>;   // (v0.13)
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(typename C::Smem));
    kernel<<<dim3((unsigned) splits, (unsigned) a.n_kv, (unsigned) ((M + 15) / 16)), C::NTH, sizeof(typename C::Smem), st>>>(
        a, rows, splits, p);
}

}  // namespace

bool attn_decode_v70(const Attn& d, int rows, cudaStream_t st) {
    const LayerShape& sh = d.sh;
    if (d.kv_type != KvType::F16 || !((sh.hd == 256 && !sh.one) || (sh.hd == 512 && sh.one))) return false;
    // about 128 blocks a tile of rows: the same splits for every row of a layer, whatever the window
    int splits = kMaxSplits;
    while (splits > 8 && splits * sh.n_kv > 128) splits >>= 1;
    DecodeV70 a;
    a.q = d.q, a.pos = d.pos, a.k_norm = d.k_norm, a.rope_lo = d.rope.lo, a.rope_hi = d.rope.hi;
    a.part = d.scratch, a.out = d.out, a.act = d.act;
    a.n_head = sh.n_head, a.n_kv = sh.n_kv, a.window = sh.window, a.rot = sh.rot;
    const int segs = d.kv.at.n > 0 ? d.kv.at.n : 1;
    for (int s = 0; s < segs; ++s) {   // a conversation's rows a launch (a block reads one cache)
        const int row0 = d.kv.at.n > 0 ? d.kv.at.row0[s] : 0, n = (d.kv.at.n > 0 ? d.kv.at.row0[s + 1] : rows) - row0;
        if (n <= 0) continue;
        DecodeV70 b = a;
        b.q = a.q + (size_t) row0 * sh.n_head * sh.hd;
        b.pos = a.pos + row0;
        b.part = a.part + (size_t) row0 * sh.n_head * splits * (sh.hd + 2);
        b.k = static_cast<const __half*>(d.kv.c[s].k), b.v = static_cast<const __half*>(d.kv.c[s].v), b.cap = d.kv.c[s].cap;
        KvStrides p;   // (v0.13) the KV pool's strides
        p.cs = d.kv.c[s].cs, p.vcs = d.kv.c[s].vcs;
        if (sh.hd == 256) launch_decode<256, false>(b, n, splits, st, p);
        else launch_decode<512, true>(b, n, splits, st, p);
    }
    const unsigned blocks = (unsigned) (rows * sh.n_head);
    if (sh.hd == 256) merge_v70_kernel<256><<<blocks, 128, 0, st>>>(a, 32, rows, splits);
    else merge_v70_kernel<512><<<blocks, 256, 0, st>>>(a, 16, rows, splits);
    check("attn_decode (V100)");
    return true;
}

void attn_prompt_v70(const PromptV70& a, int hd, int rows, cudaStream_t st, KvStrides pool) {
    if (hd == 256) launch_prompt<256>(a, rows, st, pool);
    else launch_prompt<512>(a, rows, st, pool);
    check("attn_prompt (V100)");
}

bool attn_v70_on() {
    static const bool on = [] {   // the card of the first call
        const char* e = std::getenv("BASALT_G4_ATTN");
        if (e != nullptr && e[0] == '0' && e[1] == 0) return false;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return major == 7 && minor < 5;
    }();
    return on;
}

}  // namespace basalt::models::gemma4
