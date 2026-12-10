// src/models/inkling2/kernels/attn_prompt.cu - Inkling 2's prompt attention: a chunk's rows against every key before them,
// flash style on the tensor cores, with each query's relative bias over the last kExtent positions and its sink.
//
// A block takes kPos positions of the chunk and one key/value head. Its rows are the group's three query heads over those
// positions, head-major: warp w owns query head w / kWarpsPerHead of the group at 16 consecutive positions. Keys stream through shared
// memory in tiles of kKeys. S = Q K^T runs on fp16 tensor cores with fp32 accumulation. The relative bias of a warp's rows
// against a tile is one more product, R (the rows' relative states) times the band of the bias table the tile's distances
// span, moved through shared memory into the scores' layout. The softmax is online in fp32 (base 2), O += P V runs on fp16
// tensor cores with fp32 accumulation, and the sink joins the denominator at the end. A key at or after the chunk's first
// position comes from the chunk's own buffer (a full layer's cache, a sliding-window layer's stage), an earlier one from
// the cache (a window ring or the full cache).
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_compat.cuh"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "attn_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace bk = basalt::kernels;

namespace basalt::models::inkling2 {
const int* attention_decode_int8_slices_device();

namespace {

constexpr int kPos = 64;                  // positions a block
constexpr int kWarpsPerHead = kPos / 16;  // 16 positions a warp
constexpr int kWarps = 3 * kWarpsPerHead;
constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 32;                 // keys a tile
constexpr int kLd = kHeadDim + 8;         // padded fp16 row of a key tile (halves): ldmatrix without bank conflicts
constexpr int kBand = 96;                 // band rows: the distances a tile spans for the block (kPos + kKeys - 1)
constexpr int kBandLd = kRel + 8;         // padded band row (halves)
constexpr int kGCols = 48;                // distances a warp's rows span against a tile (16 + kKeys - 1), whole n-tiles
constexpr int kGLd = 55;                  // padded row of the exchanged bias (floats): two-way bank conflicts at most
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kBand >= kPos + kKeys - 1 && kGCols >= 16 + kKeys - 1 && kGCols % 8 == 0 && kGLd >= kGCols, "band sizes");

struct KvTile {
    __half k[kKeys][kLd];
    __half v[kKeys][kLd];
};

enum class KvKind { F16, Fp8, Int8, Nvfp4 };

template <KvKind K>
struct RawKvTile {
    static constexpr int kRowB = K == KvKind::Fp8 ? kHeadDim : K == KvKind::Nvfp4 ? kKvNvfp4RowBytes : kKvInt8RowBytes;
    alignas(16) uint8_t k[kKeys][kRowB];
    alignas(16) uint8_t v[kKeys][kRowB];
};

// Keep K/V ping-pong tiles separate from the relative-bias exchange so every tile (including sliding-window and near
// tiles within kExtent) overlaps its cp.async transfer with tensor-core compute.
constexpr int kFarStages = 4;
template <KvKind K>
union Smem {
    struct {
        RawKvTile<K> raw[kFarStages];
        KvTile kt[2];
    } far_q;
    struct {
        RawKvTile<K> raw[2];
        KvTile kt;
        __half band[kBand][kBandLd];
        float gx[kWarps][16][kGLd];
    } near_q;
};

template <>
union Smem<KvKind::F16> {
    KvTile tf[kFarStages];
    struct {
        KvTile t0;
        KvTile t1;
        __half band[kBand][kBandLd];
        float gx[kWarps][16][kGLd];
    } near_t;   // (Lapilli) not `near`: Windows' minwindef.h defines it as an empty macro
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

using attn_mma::ldsm_x2;
using attn_mma::ldsm_x4;
using attn_mma::ldsm_x4_t;
using attn_mma::mma16816;
using attn_mma::smem_u32;

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    basalt::volta::cp_async_cg16(smem_u32(dst), src, ok ? 16 : 0);
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint16_t u) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) u, __NV_E4M3);
    return (uint32_t) h.x | ((uint32_t) h.y << 16);
}

__device__ __forceinline__ int64_t wrap_key(int64_t key, int64_t cap, bool pow2) {
    if (key < cap) return key;
    return pow2 ? (key & (cap - 1)) : (key % cap);
}

__device__ __forceinline__ uint32_t tile_slot0(int64_t k0, int64_t cap, bool pow2) {
    if (k0 < cap) return (uint32_t) k0;
    if (pow2) return (uint32_t) (k0 & (cap - 1));
    return (uint32_t) ((uint64_t) k0 % (uint32_t) cap);
}

__device__ __forceinline__ void load_tile_f16(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_t lo, int64_t hi,
                                              int tid, bool cap_pow2, bool chunk_pow2) {
    constexpr int kPieces = kKeys * kHeadDim / 8;
    if (k0 >= lo && k0 + kKeys - 1 <= hi && (k0 + kKeys <= a.pos0 || k0 >= a.pos0)) {
        const bool fresh = k0 >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t s0 = tile_slot0(k0, cap, fresh ? chunk_pow2 : cap_pow2);
        const __half* kc = static_cast<const __half*>(fresh ? a.k_chunk : a.k_cache) + (size_t) kvh * kHeadDim;
        const __half* vc = static_cast<const __half*>(fresh ? a.v_chunk : a.v_cache) + (size_t) kvh * kHeadDim;
        if (s0 + kKeys <= cap32) {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem >> 4, col = (rem & 15) * 8;
                const size_t off = (size_t) (s0 + (uint32_t) j) * (kKvHeads * kHeadDim) + col;
                cp16(isv ? &sm.v[j][col] : &sm.k[j][col], (isv ? vc : kc) + off, true);
            }
        } else {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem >> 4, col = (rem & 15) * 8;
                uint32_t sl = s0 + (uint32_t) j;
                if (sl >= cap32) sl -= cap32;
                const size_t off = (size_t) sl * (kKvHeads * kHeadDim) + col;
                cp16(isv ? &sm.v[j][col] : &sm.k[j][col], (isv ? vc : kc) + off, true);
            }
        }
        return;
    }
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem >> 4, col = (rem & 15) * 8;
        const int64_t key = k0 + j;
        const bool ok = key >= lo && key <= hi;
        const bool fresh = key >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const int64_t slot = ok ? wrap_key(key, cap, fresh ? chunk_pow2 : cap_pow2) : 0;
        const __half* base = static_cast<const __half*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
        const __half* src = base + ((size_t) slot * kKvHeads + kvh) * kHeadDim + col;
        cp16(isv ? &sm.v[j][col] : &sm.k[j][col], src, ok);
    }
}

template <KvKind K>
__device__ __forceinline__ void load_raw_tile(const AttnPromptArgs& a, RawKvTile<K>& rt, int kvh, int64_t k0, int64_t lo,
                                              int64_t hi, int tid, bool cap_pow2, bool chunk_pow2) {
    constexpr int kRowB = RawKvTile<K>::kRowB;
    constexpr int kVecs = kRowB / 16;
    constexpr int kPieces = kKeys * kVecs;
    if (k0 >= lo && k0 + kKeys - 1 <= hi && (k0 + kKeys <= a.pos0 || k0 >= a.pos0)) {
        const bool fresh = k0 >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t s0 = tile_slot0(k0, cap, fresh ? chunk_pow2 : cap_pow2);
        const uint8_t* kc = static_cast<const uint8_t*>(fresh ? a.k_chunk : a.k_cache) + (size_t) kvh * kRowB;
        const uint8_t* vc = static_cast<const uint8_t*>(fresh ? a.v_chunk : a.v_cache) + (size_t) kvh * kRowB;
        if (s0 + kKeys <= cap32) {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
                const size_t off = (size_t) (s0 + (uint32_t) j) * (kKvHeads * kRowB) + col;
                cp16(isv ? &rt.v[j][col] : &rt.k[j][col], (isv ? vc : kc) + off, true);
            }
        } else {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
                uint32_t sl = s0 + (uint32_t) j;
                if (sl >= cap32) sl -= cap32;
                const size_t off = (size_t) sl * (kKvHeads * kRowB) + col;
                cp16(isv ? &rt.v[j][col] : &rt.k[j][col], (isv ? vc : kc) + off, true);
            }
        }
        return;
    }
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
        const int64_t key = k0 + j;
        const bool ok = key >= lo && key <= hi;
        const bool fresh = key >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const int64_t slot = ok ? wrap_key(key, cap, fresh ? chunk_pow2 : cap_pow2) : 0;
        const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
        const uint8_t* src = base + ((size_t) slot * kKvHeads + kvh) * kRowB + col;
        cp16(isv ? &rt.v[j][col] : &rt.k[j][col], src, ok);
    }
}

template <KvKind K>
__device__ __forceinline__ void unpack_raw_tile(const RawKvTile<K>& rt, KvTile& sm, int tid) {
    constexpr int kPieces = kKeys * kHeadDim / 16;
#pragma unroll
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem >> 3, col = (rem & 7) * 16;
        const uint8_t* rptr = isv ? rt.v[j] : rt.k[j];
        __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];
        if constexpr (K == KvKind::Nvfp4) {
            const uint2 u = *reinterpret_cast<const uint2*>(rptr + col / 2);
            const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) rptr[kHeadDim / 2 + col / 16], __NV_E4M3);
            const unsigned sc_u = __byte_perm(*reinterpret_cast<const unsigned*>(&sh), *reinterpret_cast<const unsigned*>(&sh), 0x1010u);
            const __half2 k16384 = __half2half2(__ushort_as_half(0x7400u));
            const __half2 sc = *reinterpret_cast<const __half2*>(&sc_u);
            auto dec8 = [&](uint32_t codes) {
                uint32_t r[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t b = (codes >> (8 * e)) & 0xffu;
                    const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                                         ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
                    const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), k16384), sc);
                    r[e] = *reinterpret_cast<const uint32_t*>(&v);
                }
                return make_uint4(r[0], r[1], r[2], r[3]);
            };
            *reinterpret_cast<uint4*>(dst) = dec8(u.x);
            *reinterpret_cast<uint4*>(dst + 8) = dec8(u.y);
        } else {
            const uint4 u = *reinterpret_cast<const uint4*>(rptr + col);
            uint32_t h[8];
            if constexpr (K == KvKind::Fp8) {
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                    h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
                }
            } else {
                const __half sc = reinterpret_cast<const __half*>(rptr + kHeadDim)[col / 64];
                const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
                const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(sc);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j2 = 0; j2 < 2; ++j2) {
                        const uint32_t b = __byte_perm(w[i], 0x64646464u, j2 ? 0x7362u : 0x5140u);
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                        h[2 * i + j2] = *reinterpret_cast<const uint32_t*>(&v);
                    }
            }
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    }
}

template <KvKind K>
__global__ void __launch_bounds__(kThreads, 1) attn_prompt_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<K>& sm = *reinterpret_cast<Smem<K>*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int n_pos_blk = (int) gridDim.x;
    const int cta = (int) blockIdx.y * n_pos_blk + (int) blockIdx.x;
    const int64_t kv_span = a.window > 0 ? min(a.pos0 + rows, (int64_t) a.window + rows) : (a.pos0 + rows);
    const int kv_grp = (kv_span <= 16384) ? kKvHeads : (kv_span <= 49152 ? 2 : 1);
    const int super = cta / (n_pos_blk * kv_grp);
    const int rem_cta = cta - super * (n_pos_blk * kv_grp);
    const int pos_blk = rem_cta / kv_grp;
    const int kvh = super * kv_grp + (rem_cta % kv_grp);
    const int i0 = (n_pos_blk - 1 - pos_blk) * kPos;
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * 3 + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;
    const int64_t pw = q0 + jw;
    const int ia = i0 + jw + g, ib = ia + 8;
    const bool va = ia < rows, vb = ib < rows;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos) - 1;
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;

    uint32_t qf[kHeadDim / 16][4];
    {
        const float* qa = a.q + ((size_t) (va ? ia : 0) * kHeads + head) * kHeadDim + 2 * tq;
        const float* qb = a.q + ((size_t) (vb ? ib : 0) * kHeads + head) * kHeadDim + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + 16 * kk);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + 16 * kk);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + 16 * kk + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + 16 * kk + 8);
            qf[kk][0] = pack_h2(x0.x, x0.y);
            qf[kk][1] = pack_h2(x1.x, x1.y);
            qf[kk][2] = pack_h2(x2.x, x2.y);
            qf[kk][3] = pack_h2(x3.x, x3.y);
        }
    }

    float o[kHeadDim / 8][4];
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = a.scale * kLog2e;
    const bool cap_pow2 = a.cap > 0 && (a.cap & (a.cap - 1)) == 0;
    const bool chunk_pow2 = a.chunk_cap > 0 && (a.chunk_cap & (a.chunk_cap - 1)) == 0;

    int64_t k_first = (lo / kKeys) * kKeys;
    if (a.window == 0) {
        const int64_t k_fast_end = min(a.pos0 - kKeys, q0 - kExtent - (kKeys - 1));
        const int n_fast = (k_fast_end >= k_first) ? (int) ((k_fast_end - k_first) / kKeys + 1) : 0;
        if (n_fast >= kFarStages) {
            if constexpr (K == KvKind::F16) {
#pragma unroll
                for (int s = 0; s < kFarStages - 1; ++s) {
                    load_tile_f16(a, sm.tf[s], kvh, k_first + (int64_t) s * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                    basalt::volta::cp_async_commit();
                }
            } else {
#pragma unroll
                for (int s = 0; s < kFarStages - 1; ++s) {
                    load_raw_tile<K>(a, sm.far_q.raw[s], kvh, k_first + (int64_t) s * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                    basalt::volta::cp_async_commit();
                }
                basalt::volta::cp_async_wait<2>();
                __syncthreads();
                unpack_raw_tile<K>(sm.far_q.raw[0], sm.far_q.kt[0], tid);
                load_raw_tile<K>(a, sm.far_q.raw[3], kvh, k_first + 3 * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                basalt::volta::cp_async_commit();
            }
            for (int ti = 0; ti < n_fast; ++ti) {
                if constexpr (K == KvKind::F16) {
                    const int rem_after = min(kFarStages - 2, (n_fast - 1) - ti);
                    if (rem_after == 2) basalt::volta::cp_async_wait<2>();
                    else if (rem_after == 1) basalt::volta::cp_async_wait<1>();
                    else basalt::volta::cp_async_wait<0>();
                    __syncthreads();
                    if (ti + 3 < n_fast) {
                        load_tile_f16(a, sm.tf[(ti + 3) & 3], kvh, k_first + (int64_t) (ti + 3) * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                        basalt::volta::cp_async_commit();
                    }
                } else {
                    if (ti + 1 < n_fast) {
                        const int last_issued = min(n_fast - 1, ti + 3);
                        const int rem_after = last_issued - (ti + 1);
                        if (rem_after == 2) basalt::volta::cp_async_wait<2>();
                        else if (rem_after == 1) basalt::volta::cp_async_wait<1>();
                        else basalt::volta::cp_async_wait<0>();
                    }
                    __syncthreads();
                    if (ti + 4 < n_fast) {
                        load_raw_tile<K>(a, sm.far_q.raw[ti & 3], kvh, k_first + (int64_t) (ti + 4) * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                        basalt::volta::cp_async_commit();
                    }
                    if (ti + 1 < n_fast) {
                        unpack_raw_tile<K>(sm.far_q.raw[(ti + 1) & 3], sm.far_q.kt[(ti + 1) & 1], tid);
                    }
                }
                const KvTile& kt = [&]() -> const KvTile& {
                    if constexpr (K == KvKind::F16) return sm.tf[ti & 3];
                    else return sm.far_q.kt[ti & 1];
                }();
                float s[kKeys / 8][4];
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
                for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
                    for (int n = 0; n < kKeys / 8; n += 2) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                        mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                    }
                }
                float mx_a = m_a, mx_b = m_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] *= scale2; s[n][1] *= scale2; s[n][2] *= scale2; s[n][3] *= scale2;
                    mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                    mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
                }
                mx_a = quad_max(mx_a);
                mx_b = quad_max(mx_b);
                const float ca = exp2f(m_a - mx_a), cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
                float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
                l_a = l_a * ca + ps_a;
                l_b = l_b * cb + ps_b;
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][0] *= ca; o[n][1] *= ca; o[n][2] *= cb; o[n][3] *= cb;
                }
                unsigned pf[kKeys / 16][4];
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                    pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                    pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                    pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
                }
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
                    for (int j = 0; j < kKeys / 16; ++j) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                        mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                        mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                    }
            }
            __syncthreads();
            k_first += (int64_t) n_fast * kKeys;
        }
    }

    uint32_t rf[4];
    {
        const float* ra = a.r + ((size_t) (va ? ia : 0) * kHeads + head) * kRel + 2 * tq;
        const float* rb = a.r + ((size_t) (vb ? ib : 0) * kHeads + head) * kRel + 2 * tq;
        rf[0] = pack_h2(ra[0], ra[1]);
        rf[1] = pack_h2(rb[0], rb[1]);
        rf[2] = pack_h2(ra[8], ra[9]);
        rf[3] = pack_h2(rb[8], rb[9]);
    }
    const int bt = tid / 24, bb = (tid % 24) * 4;
    static_assert(kThreads == kRel * 24 && kBand == 24 * 4, "band tile thread map");
    const auto far_tile = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };

    __half (*band)[kBandLd] = [&]() -> __half (*)[kBandLd] {
        if constexpr (K == KvKind::F16) return sm.near_t.band;
        else return sm.near_q.band;
    }();
    float (*gx)[kGLd] = [&]() -> float (*)[kGLd] {
        if constexpr (K == KvKind::F16) return sm.near_t.gx[w];
        else return sm.near_q.gx[w];
    }();

    int cur = 0;
    if (k_first <= hi) {
        if constexpr (K == KvKind::F16)
            load_tile_f16(a, sm.near_t.t0, kvh, k_first, lo, hi, tid, cap_pow2, chunk_pow2);
        else
            load_raw_tile<K>(a, sm.near_q.raw[0], kvh, k_first, lo, hi, tid, cap_pow2, chunk_pow2);
        basalt::volta::cp_async_commit();
    }
    for (int64_t k0 = k_first; k0 <= hi; k0 += kKeys) {
        const bool has_next = k0 + kKeys <= hi;
        if (has_next) {
            if constexpr (K == KvKind::F16)
                load_tile_f16(a, cur ? sm.near_t.t0 : sm.near_t.t1, kvh, k0 + kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
            else
                load_raw_tile<K>(a, sm.near_q.raw[cur ^ 1], kvh, k0 + kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
            basalt::volta::cp_async_commit();
        }
        if (!far_tile(k0)) {
            const int64_t d0 = q0 - k0 - (kKeys - 1) + bb;
            const float* row = a.rel_table + (size_t) bt * kExtent;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int64_t d = d0 + u;
                band[bb + u][bt] = __float2half_rn(d >= 0 && d < kExtent ? row[d] : 0.f);
            }
        }
        if (has_next) basalt::volta::cp_async_wait<1>();
        else basalt::volta::cp_async_wait<0>();
        __syncthreads();
        if constexpr (K != KvKind::F16) {
            unpack_raw_tile<K>(sm.near_q.raw[cur], sm.near_q.kt, tid);
            __syncthreads();
        }
        const KvTile& kt = [&]() -> const KvTile& {
            if constexpr (K == KvKind::F16) return cur ? sm.near_t.t1 : sm.near_t.t0;
            else return sm.near_q.kt;
        }();

        const int64_t p_first = pw, p_last = pw + 15;
        const bool active = !(k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window));
        if (active) {
            const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);
            float s[kKeys / 8][4];
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                    mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                }
            }
            if (p_first - (k0 + kKeys - 1) < kExtent) {
                float ga[kGCols / 8][4];
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.f;
                    unsigned b0, b1;
                    ldsm_x2(b0, b1, &band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                    mma16816(ga[nt], rf[0], rf[1], rf[2], rf[3], b0, b1);
                }
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    gx[g][nt * 8 + 2 * tq] = ga[nt][0];
                    gx[g][nt * 8 + 2 * tq + 1] = ga[nt][1];
                    gx[g + 8][nt * 8 + 2 * tq] = ga[nt][2];
                    gx[g + 8][nt * 8 + 2 * tq + 1] = ga[nt][3];
                }
                __syncwarp();
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int j = g + (e >> 1) * 8, kk = n * 8 + 2 * tq + (e & 1);
                        s[n][e] = fmaf(s[n][e], scale2, gx[j][j - kk + kKeys - 1] * kLog2e);
                    }
                __syncwarp();
            } else {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
            }
            if (!whole) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int64_t key = k0 + n * 8 + 2 * tq + (e & 1), p = pw + g + (e >> 1) * 8;
                        if (key > p || (a.window > 0 && key <= p - a.window)) s[n][e] = -INFINITY;
                    }
            }
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) {
                mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
            }
            mx_a = quad_max(mx_a);
            mx_b = quad_max(mx_b);
            float ca, cb, ps_a = 0.f, ps_b = 0.f;
            if (whole) {
                ca = exp2f(m_a - mx_a);
                cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            } else {
                ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a);
                cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = s[n][0] == -INFINITY ? 0.f : exp2f(s[n][0] - m_a);
                    s[n][1] = s[n][1] == -INFINITY ? 0.f : exp2f(s[n][1] - m_a);
                    s[n][2] = s[n][2] == -INFINITY ? 0.f : exp2f(s[n][2] - m_b);
                    s[n][3] = s[n][3] == -INFINITY ? 0.f : exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            }
            l_a = l_a * ca + ps_a;
            l_b = l_b * cb + ps_b;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                o[n][0] *= ca;
                o[n][1] *= ca;
                o[n][2] *= cb;
                o[n][3] *= cb;
            }
            unsigned pf[kKeys / 16][4];
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
            }
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                    mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                    mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                }
        }
        __syncthreads();
        cur ^= 1;
    }

    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float sa = va ? a.sink[(size_t) ia * kHeads + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * kHeads + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma)), inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) {
        const int col = n * 8 + 2 * tq;
        if (va) *reinterpret_cast<float2*>(out + ((size_t) ia * kHeads + head) * kHeadDim + col) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
        if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * kHeads + head) * kHeadDim + col) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
}

// ---------------------------------------------------------------- (Lapilli, V100) the prompt on Volta's tensor cores
// (Lapilli, V100) Basalt 0.5.6's load_tile, kept for attn_prompt_v70_kernel (upstream's prompt kernel now loads its tiles
// by kind: load_tile_f16, load_raw_tile).
// One tile of keys and values into shared memory: key k0 + j at row j, zero outside [lo, hi].  fp16 tiles are requested
// (cp.async, the caller commits and waits), E4M3 tiles converted and stored before the return.
template <bool FP8, bool INT8, int NT = kThreads>
__device__ __forceinline__ void load_tile_v70(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_t lo, int64_t hi, int tid) {
    if constexpr (!FP8 && !INT8) {
        constexpr int kPieces = kKeys * kHeadDim / 8;   // 16-byte pieces of one tile
        for (int c = tid; c < 2 * kPieces; c += NT) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 8), col = (rem % (kHeadDim / 8)) * 8;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            const bool fresh = key >= a.pos0;
            const int64_t cap = fresh ? a.chunk_cap : a.cap;
            const __half* base = static_cast<const __half*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
            const __half* src = base + ((size_t) (ok ? key % cap : 0) * kKvHeads + kvh) * kHeadDim + col;
            cp16(isv ? &sm.v[j][col] : &sm.k[j][col], src, ok);
        }
    } else {
        constexpr int kPieces = kKeys * kHeadDim / 16;  // 16 codes a piece
        for (int c = tid; c < 2 * kPieces; c += NT) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 16), col = (rem % (kHeadDim / 16)) * 16;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            __half sc = __float2half(1.f);   // INT8: the scale of the piece's 16 codes (one 64-channel group)
            if (ok) {
                const bool fresh = key >= a.pos0;
                const int64_t cap = fresh ? a.chunk_cap : a.cap;
                const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
                const size_t row = ((size_t) (key % cap) * kKvHeads + kvh) * (FP8 ? kHeadDim : INT8 ? kKvInt8RowBytes : 2 * kHeadDim);
                u = *reinterpret_cast<const uint4*>(base + row + col);
                if constexpr (INT8) sc = reinterpret_cast<const __half*>(base + row + kHeadDim)[col / 64];
            }
            uint32_t h[8];
            if constexpr (FP8) {
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                    h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
                }
            } else {
                // a code times its fp16 scale rounded once (the product is exact before it), as the decode path's values
                const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
                const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(sc);   // 1152
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t b = __byte_perm(w[i], 0x64646464u, j ? 0x7362u : 0x5140u);
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                        h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
                    }
            }
            __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    }
}

// attn_prompt_v70_kernel: attn_prompt_kernel's arithmetic on nvcuda::wmma 16x16x16 (fp16 in, fp32 accumulate), the V100's own
// tensor cores, where the m16n8k16 mma and ldmatrix above are emulated with shuffles and FMAs (2.4 TFLOP/s: 46 % of a 16K
// prompt's GPU time on a V100). The same tiles of kKeys keys at absolute multiples of kKeys and the same steps for a row
// (S = Q K^T, the bias G = R band, the masks, the online softmax in base 2, O = O c + P V, the sink at the end), so a row's
// bits do not depend on the chunk it is read in; another rounding than the emulated kernel (the tensor cores' order of a
// 16-deep product). A block is kPos70 positions x the group's 3 heads, 6 warps of 16 rows (half the emulated kernel's
// positions: Q in shared memory beside the warps' G and P). Volta's WMMA accumulator layout (measured for the 27B,
// gqa_attn.cu): element e of a lane is row r0 + (e & 2), column 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1),
// r0 = (lane & 1) + 8 ((lane >> 2) & 1) + 4 ((lane >> 4) & 1); the 4 lanes of a row differ in bits 1 and 3.
constexpr int kPos70 = 32;                  // positions a block
constexpr int kWph70 = kPos70 / 16;         // warps a head
constexpr int kWarps70 = 3 * kWph70;
constexpr int kThreads70 = kWarps70 * 32;
constexpr int kRows70 = 3 * kPos70;
constexpr int kGCols70 = 48;                // the distances a warp's rows span against a tile (16 + kKeys - 1): three tiles of 16
constexpr int kBand70 = kPos70 - 16 + kGCols70;   // band rows: warp jw reads jw .. jw + kGCols70 - 1
constexpr int kRLd70 = kRel + 8;            // halves
constexpr int kPLd70 = kKeys + 8;           // halves
static_assert(kGCols70 >= 16 + kKeys - 1 && kGCols70 % 16 == 0 && kKeys % 16 == 0, "v70 tile sizes");
static_assert(kRel == 16, "G = R band is one 16-deep WMMA step");

union alignas(32) WarpX70 {   // a warp's G (read into its scores), then its P (written after)
    float g[16][kGCols70];
    __half p[16][kPLd70];
};
struct alignas(32) Smem70 {
    alignas(32) __half q[kRows70][kLd];     // warp w's 16 rows at 16 w, fp16 (as the emulated kernel's fragments)
    alignas(32) __half r[kRows70][kRLd70];  // their relative states
    alignas(32) KvTile t;
    alignas(32) __half band[kBand70][kBandLd];
    WarpX70 x[kWarps70];
};

// the column (key or dimension) of accumulator element e of this lane, within its 16x16 tile
__device__ __forceinline__ int acc_col70(int lane, int e) { return 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1); }

template <bool FP8, bool INT8 = false>
__global__ void __launch_bounds__(kThreads70, 1) attn_prompt_v70_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    Smem70& sm = *reinterpret_cast<Smem70*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int kvh = blockIdx.y;
    const int i0 = (int) (gridDim.x - 1 - blockIdx.x) * kPos70;   // the block's first row: the blocks with the most keys first
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * 3 + w / kWph70;
    const int jw = (w % kWph70) * 16;                              // the warp's first position in the block
    const int64_t pw = q0 + jw;
    const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
    const int ia = i0 + jw + r0, ib = ia + 2;                      // the lane's two rows (elements 0, 1, 4, 5 and 2, 3, 6, 7)
    const bool va = ia < rows, vb = ib < rows;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos70) - 1;        // the block's last position: its last key
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;   // its first key

    // the block's queries and relative states in fp16 (rows past the chunk read row 0 and are never stored)
    for (int idx = tid; idx < kRows70 * kHeadDim / 2; idx += kThreads70) {
        const int rr = idx / (kHeadDim / 2), c = (idx % (kHeadDim / 2)) * 2, ww = rr / 16;
        const int irow = i0 + (ww % kWph70) * 16 + rr % 16, hh = kvh * 3 + ww / kWph70;
        const float2 x = *reinterpret_cast<const float2*>(a.q + ((size_t) (irow < rows ? irow : 0) * kHeads + hh) * kHeadDim + c);
        *reinterpret_cast<__half2*>(&sm.q[rr][c]) = __floats2half2_rn(x.x, x.y);
    }
    for (int idx = tid; idx < kRows70 * kRel / 2; idx += kThreads70) {
        const int rr = idx / (kRel / 2), c = (idx % (kRel / 2)) * 2, ww = rr / 16;
        const int irow = i0 + (ww % kWph70) * 16 + rr % 16, hh = kvh * 3 + ww / kWph70;
        const float2 x = *reinterpret_cast<const float2*>(a.r + ((size_t) (irow < rows ? irow : 0) * kHeads + hh) * kRel + c);
        *reinterpret_cast<__half2*>(&sm.r[rr][c]) = __floats2half2_rn(x.x, x.y);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[kHeadDim / 16];
#pragma unroll
    for (int n = 0; n < kHeadDim / 16; ++n) wmma::fill_fragment(fo[n], 0.0f);
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;   // l: this lane's share of its rows' sums
    const float scale2 = a.scale * kLog2e;
    WarpX70& wx = sm.x[w];

    const auto far_tile = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };
    for (int64_t k0 = lo / kKeys * kKeys; k0 <= hi; k0 += kKeys) {
        __syncthreads();   // every warp is done with the previous tile (and the queries are written)
        load_tile_v70<FP8, INT8, kThreads70>(a, sm.t, kvh, k0, lo, hi, tid);
        basalt::volta::cp_async_commit();
        basalt::volta::cp_async_wait<0>();
        // the bias band: row b holds the table's column d = q0 - k0 - (kKeys - 1) + b, zero outside [0, kExtent)
        if (!far_tile(k0))
            for (int idx = tid; idx < kBand70 * kRel; idx += kThreads70) {
                const int t = idx / kBand70, b = idx % kBand70;
                const int64_t d = q0 - k0 - (kKeys - 1) + b;
                sm.band[b][t] = __float2half_rn(d >= 0 && d < kExtent ? a.rel_table[(size_t) t * kExtent + d] : 0.f);
            }
        __syncthreads();

        // a warp none of whose rows sees a key of the tile skips it; one whose rows see every key needs no mask
        const int64_t p_first = pw, p_last = pw + 15;
        if (k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window)) continue;
        const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);

        // S = Q K^T: the warp's 16 rows against keys 0..15 and 16..31 of the tile
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[kKeys / 16];
#pragma unroll
        for (int ct = 0; ct < kKeys / 16; ++ct) wmma::fill_fragment(fs[ct], 0.0f);
#pragma unroll
        for (int kk = 0; kk < kHeadDim; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sm.q[w * 16][kk], kLd);
#pragma unroll
            for (int ct = 0; ct < kKeys / 16; ++ct) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.t.k[ct * 16][kk], kLd);
                wmma::mma_sync(fs[ct], fa, fb, fs[ct]);
            }
        }
        // the scores in base 2 with the bias: G[j][c] = r_j . band[jw + c], and key kk of row j sits at c = j - kk + kKeys - 1
        if (p_first - (k0 + kKeys - 1) < kExtent) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fr;
            wmma::load_matrix_sync(fr, &sm.r[w * 16][0], kRLd70);
#pragma unroll
            for (int nt = 0; nt < kGCols70 / 16; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.band[jw + nt * 16][0], kBandLd);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fg;
                wmma::fill_fragment(fg, 0.0f);
                wmma::mma_sync(fg, fr, fb, fg);
                wmma::store_matrix_sync(&wx.g[0][nt * 16], fg, kGCols70, wmma::mem_row_major);
            }
            __syncwarp();
#pragma unroll
            for (int ct = 0; ct < kKeys / 16; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = r0 + (e & 2), kk = 16 * ct + acc_col70(lane, e);
                    fs[ct].x[e] = fmaf(fs[ct].x[e], scale2, wx.g[j][j - kk + kKeys - 1] * kLog2e);
                }
        } else {
#pragma unroll
            for (int ct = 0; ct < kKeys / 16; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) fs[ct].x[e] *= scale2;
        }
        if (!whole) {
#pragma unroll
            for (int ct = 0; ct < kKeys / 16; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int64_t key = k0 + 16 * ct + acc_col70(lane, e), p = pw + r0 + (e & 2);
                    if (key > p || (a.window > 0 && key <= p - a.window)) fs[ct].x[e] = -INFINITY;
                }
        }
        // the online softmax: rows a (elements 0, 1, 4, 5) and b (2, 3, 6, 7), a row's 4 lanes in bits 1 and 3
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int ct = 0; ct < kKeys / 16; ++ct)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (e & 2) mx_b = fmaxf(mx_b, fs[ct].x[e]);
                else mx_a = fmaxf(mx_a, fs[ct].x[e]);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
        const float ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a), cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        __syncwarp();   // G is read: the warp's room takes P
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int ct = 0; ct < kKeys / 16; ++ct)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = fs[ct].x[e];
                const float pr = v == -INFINITY ? 0.f : exp2f(v - ((e & 2) ? m_b : m_a));
                if (e & 2) ps_b += pr;
                else ps_a += pr;
                wx.p[r0 + (e & 2)][16 * ct + acc_col70(lane, e)] = __float2half_rn(pr);
            }
        l_a = l_a * ca + ps_a;
        l_b = l_b * cb + ps_b;
#pragma unroll
        for (int n = 0; n < kHeadDim / 16; ++n)
#pragma unroll
            for (int e = 0; e < 8; ++e) fo[n].x[e] *= (e & 2) ? cb : ca;
        __syncwarp();
        // O += P V
#pragma unroll
        for (int ks = 0; ks < kKeys; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, &wx.p[0][ks], kPLd70);
#pragma unroll
            for (int n = 0; n < kHeadDim / 16; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, &sm.t.v[ks][n * 16], kLd);
                wmma::mma_sync(fo[n], fp, fv, fo[n]);
            }
        }
    }

    // the sink beside the keys, then the rows out
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 8);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 8);
    const float sa = va ? a.sink[(size_t) ia * kHeads + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * kHeads + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma)), inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < kHeadDim / 16; ++n)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const int col = 16 * n + acc_col70(lane, e);
            if (e & 2) {
                if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * kHeads + head) * kHeadDim + col) =
                            make_float2(fo[n].x[e] * inv_b, fo[n].x[e + 1] * inv_b);
            } else if (va) {
                *reinterpret_cast<float2*>(out + ((size_t) ia * kHeads + head) * kHeadDim + col) =
                    make_float2(fo[n].x[e] * inv_a, fo[n].x[e + 1] * inv_a);
            }
        }
}

// (Lapilli) the current card is a Volta (compute capability 7.x) and BASALT_INK_ATTN_V70 is not 0 (read once): the prompt
// runs attn_prompt_v70_kernel there (=0: the emulated kernel, to compare)
bool prompt_v70() {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_INK_ATTN_V70");
        return e != nullptr && e[0] == '0' && e[1] == 0;
    }();
    if (off) return false;
    static int cc[kOptInDevices] = {};
    const int d = opt_in_device();
    if (cc[d] == 0) {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            major = -1;
        }
        cc[d] = major;
    }
    return cc[d] == 7;
}

// (Lapilli) the INT8 cache's prompt runs on the tensor-core kernel too: its tiles are dequantised to fp16 as the emulated
// kernel's are. BASALT_INK_PROMPT_INT8_V70=0 (read once) sends it back to the emulated kernel.
bool prompt_int8_v70() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_INK_PROMPT_INT8_V70");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

// ---------------------------------------------------------------- (Lapilli, V100) a decode window on the tensor cores
// attn_decode_v70_kernel: the rows of a decode window (a conversation's, or one segment of a batch window: its own cache) over
// one slice of the keys and one key/value head, for attn_combine_kernel. The slices are attn.cu's (a row's own key count fixes
// its slice size). The rows go in groups of kDecodeGroupRows: the three heads of each row of a group are the 16 rows of one
// product (row 3 i + h: head h of group row i), and a block's four warps per group score 16 keys each of a 64-key round with
// one key tile in shared memory, as fp16 (a code times its scale, rounded once): S = Q K^T on WMMA 16x16x16 (fp16 q, fp32
// accumulation), the relative bias in fp32 from the table for the keys within kExtent of a row, the online softmax in base 2,
// O += P V with fp16 P. A key outside a row's own slice (or past its position) is -inf. The softmax state (m, l) and the
// output are per product row, and the four warps' parts of a slice merge in warp order at the end, so a row's bits are the
// same whatever the window's row count, its place in the window or the other segments: a group of the block shares the tile
// with the block's other group (NG = 2) or reads it again in a block of its own. (m, l) go out in natural log, the combine
// kernel's.
constexpr int kSmWarps = 4;
constexpr int kSmThreads = kSmWarps * 32;                        // threads a group
constexpr int kSmKeys = kSmWarps * 16;                           // keys a round
constexpr int kSmPieces = kSmKeys * kHeadDim / 16;               // 16-code pieces of a round's K (or V)
constexpr int kSmPLd = 16 + 8;                                   // halves a row of a warp's P
constexpr int kGrp = kDecodeGroupRows;
static_assert(3 * kGrp <= 16, "the product has 16 rows");

__device__ __forceinline__ int dec_span_of(int n, int slices) {
    const int units = (n + kDecodeSpanUnit * slices - 1) / (kDecodeSpanUnit * slices);
    return (units > 1 ? units : 1) * kDecodeSpanUnit;
}

template <int NG>
struct alignas(32) SmemDec {
    union {
        struct {
            __half k[kSmKeys][kLd];
            __half v[kSmKeys][kLd];
        } t;
        struct {   // after the rounds: each warp's part of the slice
            float acc[NG][kSmWarps][16][kHeadDim];
            float m[NG][kSmWarps][16], l[NG][kSmWarps][16];
        } mg;
    };
    alignas(32) __half q[NG][16][kLd];
    alignas(32) __half p[NG][kSmWarps][16][kSmPLd];
    float rs[NG][16][kRel];
    int64_t rlo[NG * kGrp], rhi[NG * kGrp];   // each row's keys in this slice (rhi < rlo: none)
};

// A round's raw cache pieces for one thread of NT: 16 INT8 codes each, K for even i and V for odd, and their fp16 scales,
// fetched a round ahead of their use (the registers hide the global latency).
template <int NT>
struct DecPre {
    static constexpr int kPer = 2 * kSmPieces / NT;
    static_assert(2 * kSmPieces % NT == 0 && kPer % 2 == 0, "a thread's pieces alternate K and V");
    uint4 u[kPer];
    __half sc[kPer];
};

template <int NT>
__device__ __forceinline__ void dec_fetch(const AttnArgs& d, const void* kc, const void* vc, DecPre<NT>& pre, int kvh, int64_t k0, int64_t lo, int64_t hi, int tid) {
#pragma unroll
    for (int i = 0; i < DecPre<NT>::kPer; ++i) {
        const int c = tid + (i >> 1) * NT, isv = i & 1;
        const int j = c / (kHeadDim / 16), col = (c % (kHeadDim / 16)) * 16;
        const int64_t key = k0 + j;
        pre.u[i] = make_uint4(0u, 0u, 0u, 0u);
        pre.sc[i] = __float2half(1.f);
        if (key >= lo && key <= hi) {
            const uint8_t* base = static_cast<const uint8_t*>(isv ? vc : kc);
            const size_t row = ((size_t) (key >= d.cap ? key % d.cap : key) * kKvHeads + kvh) * kKvInt8RowBytes;
            pre.u[i] = *reinterpret_cast<const uint4*>(base + row + col);
            pre.sc[i] = reinterpret_cast<const __half*>(base + row + kHeadDim)[col / 64];
        }
    }
}
// the pieces as fp16 in the tile: a code times its scale, rounded once (as load_tile's INT8 tiles)
template <int NT>
__device__ __forceinline__ void dec_store(const DecPre<NT>& pre, __half (*tk)[kLd], __half (*tv)[kLd], int tid) {
#pragma unroll
    for (int i = 0; i < DecPre<NT>::kPer; ++i) {
        const int c = tid + (i >> 1) * NT, isv = i & 1;
        const int j = c / (kHeadDim / 16), col = (c % (kHeadDim / 16)) * 16;
        const uint32_t w[4] = {pre.u[i].x ^ 0x80808080u, pre.u[i].y ^ 0x80808080u, pre.u[i].z ^ 0x80808080u, pre.u[i].w ^ 0x80808080u};
        const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(pre.sc[i]);   // 1152
        uint32_t h[8];
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const uint32_t b = __byte_perm(w[q], 0x64646464u, x ? 0x7362u : 0x5140u);
                const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                h[2 * q + x] = *reinterpret_cast<const uint32_t*>(&v);
            }
        __half* dst = isv ? &tv[j][col] : &tk[j][col];
        *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
    }
}

// A block takes the kvh-th key/value head, slice s of segment `seg` (the whole window: segment 0) and up to NG groups of the
// segment's rows, from group chunk * NG. Block x = chunk * kKvHeads + kvh: a chunk's eight heads side by side.
template <int NG>
__global__ void __launch_bounds__(kSmThreads * NG, NG == 1 ? 2 : 1) attn_decode_v70_kernel(const AttnArgs d, const int rows, const int z,
                                                                                           const int* slices_device, float* __restrict__ part_ml, float* __restrict__ part_acc) {
    using namespace nvcuda;
    constexpr int kThreads = kSmThreads * NG;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    SmemDec<NG>& sm = *reinterpret_cast<SmemDec<NG>*>(smem_raw);
    const int tid = threadIdx.x, ltid = tid % kSmThreads, grp = tid / kSmThreads, lane = tid & 31, w = ltid >> 5;
    const int kvh = blockIdx.x % kKvHeads, chunk = blockIdx.x / kKvHeads, s = blockIdx.y, seg = blockIdx.z;
    const int slices = *slices_device;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const bk::WindowSegs& at = seg_table(d.seg);
    const bool segmented = at.n > 0;
    if (segmented && seg >= at.n) return;
    const int row0 = segmented ? at.row0[seg] : 0;
    const int seg_rows = (segmented ? at.row0[seg + 1] : rows) - row0;
    const void* kc = segmented ? d.seg.c[seg].k : d.k_cache;
    const void* vc = segmented ? d.seg.c[seg].v : d.v_cache;
    const int bfirst = row0 + chunk * NG * kGrp;                     // the block's first row
    const int nb = min(NG * kGrp, seg_rows - chunk * NG * kGrp);     // the block's rows
    if (nb <= 0) return;
    int64_t ulo = INT64_MAX, uhi = -1, pmin = INT64_MAX;
    for (int i = 0; i < nb; ++i) {
        const int p = d.pos[bfirst + i], n = p + 1, span = dec_span_of(n, slices);
        pmin = min(pmin, (int64_t) p);
        if ((int64_t) s * span < n) {
            const int64_t slo = (int64_t) s * span, shi = min((int64_t) p, slo + span - 1);
            ulo = min(ulo, slo);
            uhi = max(uhi, shi);
        }
    }
    if (uhi < 0) return;
    const int gfirst = bfirst + grp * kGrp;                          // the group's first row
    const int nr = max(0, min(kGrp, nb - grp * kGrp));               // the group's rows
    for (int idx = ltid; idx < 16 * kHeadDim / 2; idx += kSmThreads) {
        const int m = idx / (kHeadDim / 2), c = (idx % (kHeadDim / 2)) * 2, i = m / 3, hh = m % 3;
        float2 x = make_float2(0.f, 0.f);
        if (i < nr) x = *reinterpret_cast<const float2*>(d.q + ((size_t) (gfirst + i) * kHeads + kvh * 3 + hh) * kHeadDim + c);
        *reinterpret_cast<__half2*>(&sm.q[grp][m][c]) = __floats2half2_rn(x.x, x.y);
    }
    for (int idx = ltid; idx < 16 * kRel; idx += kSmThreads) {
        const int m = idx / kRel, t = idx % kRel, i = m / 3, hh = m % 3;
        sm.rs[grp][m][t] = i < nr ? d.r[((size_t) (gfirst + i) * kHeads + kvh * 3 + hh) * kRel + t] : 0.f;
    }
    if (tid < NG * kGrp) {
        int64_t lo = 0, hi = -1;
        if (tid < nb) {
            const int p = d.pos[bfirst + tid], n = p + 1, span = dec_span_of(n, slices);
            if ((int64_t) s * span < n) {
                lo = (int64_t) s * span;
                hi = min((int64_t) p, lo + span - 1);
            }
        }
        sm.rlo[tid] = lo;
        sm.rhi[tid] = hi;
    }
    const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);   // the lane's product rows: r0 (a) and r0 + 2 (b)
    int64_t pos_[2] = {-1, -1}, slo_[2] = {0, 0}, shi_[2] = {-1, -1};
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        const int i = (r0 + 2 * x) / 3;
        if (i < nr) {
            const int p = d.pos[gfirst + i], n = p + 1, span = dec_span_of(n, slices);
            pos_[x] = p;
            if ((int64_t) s * span < n) {
                slo_[x] = (int64_t) s * span;
                shi_[x] = min((int64_t) p, slo_[x] + span - 1);
            }
        }
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[kHeadDim / 16];
#pragma unroll
    for (int n = 0; n < kHeadDim / 16; ++n) wmma::fill_fragment(fo[n], 0.0f);
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = d.scale * kLog2e;
    __half(*pw)[kSmPLd] = sm.p[grp][w];
    __syncthreads();   // the queries and the rows' slices are written
    const auto next_round = [&](int64_t k) {
        for (; k <= uhi; k += kSmKeys) {
            bool any = false;
            for (int i = 0; i < nb; ++i) any = any || (k + kSmKeys - 1 >= sm.rlo[i] && k <= sm.rhi[i]);
            if (any) break;
        }
        return k;
    };
    int64_t k0 = next_round(ulo / kSmKeys * kSmKeys);
    DecPre<kThreads> pre;
    if (k0 <= uhi) dec_fetch<kThreads>(d, kc, vc, pre, kvh, k0, ulo, uhi, tid);
    while (k0 <= uhi) {
        __syncthreads();   // the previous round is done with
        dec_store<kThreads>(pre, sm.t.k, sm.t.v, tid);
        __syncthreads();
        const int64_t kn = next_round(k0 + kSmKeys);
        if (kn <= uhi) dec_fetch<kThreads>(d, kc, vc, pre, kvh, kn, ulo, uhi, tid);   // in flight while this round is worked
        const int64_t wk0 = k0 + 16 * w;   // the warp's 16 keys
        bool live = false;
        for (int i = 0; i < nr; ++i) live = live || (wk0 + 15 >= sm.rlo[grp * kGrp + i] && wk0 <= sm.rhi[grp * kGrp + i]);
        if (live) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs, fs1;
            wmma::fill_fragment(fs, 0.0f);
            wmma::fill_fragment(fs1, 0.0f);
#pragma unroll
            for (int kk = 0; kk < kHeadDim; kk += 32) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa, fa1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb, fb1;
                wmma::load_matrix_sync(fa, &sm.q[grp][0][kk], kLd);
                wmma::load_matrix_sync(fb, &sm.t.k[16 * w][kk], kLd);
                wmma::load_matrix_sync(fa1, &sm.q[grp][0][kk + 16], kLd);
                wmma::load_matrix_sync(fb1, &sm.t.k[16 * w][kk + 16], kLd);
                wmma::mma_sync(fs, fa, fb, fs);
                wmma::mma_sync(fs1, fa1, fb1, fs1);
            }
            const bool in_reach = pmin - (wk0 + 15) < kExtent;   // some row's keys here are within the bias's reach (its smallest position is nearest)
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int x = (e & 2) ? 1 : 0, j = r0 + (e & 2);
                const int64_t key = wk0 + acc_col70(lane, e);
                float v = (fs.x[e] + fs1.x[e]) * scale2;
                if (in_reach) {
                    const int64_t dist = pos_[x] - key;
                    if (dist >= 0 && dist < kExtent) {
                        float b = 0.f;
#pragma unroll
                        for (int t = 0; t < kRel; ++t) b = fmaf(sm.rs[grp][j][t], __ldg(d.rel_table + (size_t) t * kExtent + dist), b);
                        v = fmaf(b, kLog2e, v);
                    }
                }
                v = (key < slo_[x] || key > shi_[x]) ? -INFINITY : v;
                fs.x[e] = v;
                if (x) mx_b = fmaxf(mx_b, v);
                else mx_a = fmaxf(mx_a, v);
            }
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
            const float ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a), cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
            m_a = mx_a;
            m_b = mx_b;
            __syncwarp();   // the previous round's P is read
            float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = fs.x[e];
                const float pr = v == -INFINITY ? 0.f : exp2f(v - ((e & 2) ? m_b : m_a));
                if (e & 2) ps_b += pr;
                else ps_a += pr;
                pw[r0 + (e & 2)][acc_col70(lane, e)] = __float2half_rn(pr);
            }
            l_a = l_a * ca + ps_a;
            l_b = l_b * cb + ps_b;
            if (__any_sync(0xffffffffu, ca != 1.f || cb != 1.f)) {   // a multiply by one changes no bit
#pragma unroll
                for (int n = 0; n < kHeadDim / 16; ++n)
#pragma unroll
                    for (int e = 0; e < 8; ++e) fo[n].x[e] *= (e & 2) ? cb : ca;
            }
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, &pw[0][0], kSmPLd);
#pragma unroll
            for (int n = 0; n < kHeadDim / 16; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, &sm.t.v[16 * w][n * 16], kLd);
                wmma::mma_sync(fo[n], fp, fv, fo[n]);
            }
        }
        k0 = kn;
    }
    // the warps' parts of the slice, merged in warp order
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 8);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 8);
    __syncthreads();   // the rounds are done with the tiles: the merge takes their place
#pragma unroll
    for (int n = 0; n < kHeadDim / 16; ++n) wmma::store_matrix_sync(&sm.mg.acc[grp][w][0][n * 16], fo[n], kHeadDim, wmma::mem_row_major);
    if ((lane & 2) == 0 && ((lane >> 3) & 1) == 0) {
        sm.mg.m[grp][w][r0] = m_a;
        sm.mg.m[grp][w][r0 + 2] = m_b;
        sm.mg.l[grp][w][r0] = l_a;
        sm.mg.l[grp][w][r0 + 2] = l_b;
    }
    __syncthreads();
    for (int t = ltid; t < 3 * nr * kHeadDim; t += kSmThreads) {
        const int m = t / kHeadDim, dd = t % kHeadDim, i = m / 3, hh = m % 3;
        if (sm.rhi[grp * kGrp + i] < sm.rlo[grp * kGrp + i]) continue;
        float mm = -INFINITY;
        for (int ww = 0; ww < kSmWarps; ++ww) mm = fmaxf(mm, sm.mg.m[grp][ww][m]);
        float ll = 0.f, aa = 0.f;
        for (int ww = 0; ww < kSmWarps; ++ww) {
            if (sm.mg.m[grp][ww][m] == -INFINITY) continue;
            const float f = exp2f(sm.mg.m[grp][ww][m] - mm);
            ll = fmaf(sm.mg.l[grp][ww][m], f, ll);
            aa = fmaf(sm.mg.acc[grp][ww][m][dd], f, aa);
        }
        const size_t slot = ((size_t) (gfirst + i) * kHeads + kvh * 3 + hh) * z + s;
        part_acc[slot * kHeadDim + dd] = aa;
        if (dd == 0) {
            part_ml[slot * 2] = mm * 0.6931471805599453f;
            part_ml[slot * 2 + 1] = ll;
        }
    }
}

// (Lapilli) BASALT_INK_DECODE_V70=0 disables tensor-core decode (read once)
bool decode_v70_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_INK_DECODE_V70");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

}  // namespace

void attention_prompt(const AttnPromptArgs& a, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    if (prompt_v70() && (!a.int8 || prompt_int8_v70())) {   // (Lapilli) a V100: the tensor-core kernel (attn_prompt_v70_kernel), fp16, E4M3 and INT8 caches
        const dim3 grid70((unsigned) ((rows + kPos70 - 1) / kPos70), kKvHeads);
        static bool sized70[kOptInDevices] = {};
        if (bool& z = sized70[opt_in_device()]; !z) {
            cudaFuncSetAttribute(attn_prompt_v70_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem70));
            cudaFuncSetAttribute(attn_prompt_v70_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem70));
            cudaFuncSetAttribute(attn_prompt_v70_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem70));
            z = true;
        }
        if (a.int8) attn_prompt_v70_kernel<false, true><<<grid70, kThreads70, sizeof(Smem70), s>>>(a, rows, out);
        else if (a.fp8) attn_prompt_v70_kernel<true><<<grid70, kThreads70, sizeof(Smem70), s>>>(a, rows, out);
        else attn_prompt_v70_kernel<false><<<grid70, kThreads70, sizeof(Smem70), s>>>(a, rows, out);
        check("attention_prompt (V100)");
        return;
    }
    const dim3 grid((unsigned) ((rows + kPos - 1) / kPos), kKvHeads);
    static bool sized[kOptInDevices] = {};   // the opt-in is per device
    if (bool& z = sized[opt_in_device()]; !z) {
        cudaFuncSetAttribute(attn_prompt_kernel<KvKind::Fp8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem<KvKind::Fp8>));
        cudaFuncSetAttribute(attn_prompt_kernel<KvKind::F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem<KvKind::F16>));
        cudaFuncSetAttribute(attn_prompt_kernel<KvKind::Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem<KvKind::Int8>));
        cudaFuncSetAttribute(attn_prompt_kernel<KvKind::Nvfp4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem<KvKind::Nvfp4>));
        z = true;
    }
    if (a.nvfp4) attn_prompt_kernel<KvKind::Nvfp4><<<grid, kThreads, sizeof(Smem<KvKind::Nvfp4>), s>>>(a, rows, out);
    else if (a.int8) attn_prompt_kernel<KvKind::Int8><<<grid, kThreads, sizeof(Smem<KvKind::Int8>), s>>>(a, rows, out);
    else if (a.fp8) attn_prompt_kernel<KvKind::Fp8><<<grid, kThreads, sizeof(Smem<KvKind::Fp8>), s>>>(a, rows, out);
    else attn_prompt_kernel<KvKind::F16><<<grid, kThreads, sizeof(Smem<KvKind::F16>), s>>>(a, rows, out);
    check("attention_prompt");
}

// The segments of a call and the most rows of one (attn.cu's launch sizing for a batch window: the host's table, or the
// device's with the count and the bound the session gives).
static void decode_shape(const AttnArgs& a, int rows, int& nseg, int& max_rows) {
    if (a.seg.at_d != nullptr) {
        nseg = a.seg.n_segs > 0 ? a.seg.n_segs : std::min(rows, (int) bk::kWindowSegsMax);
        max_rows = a.seg.max_seg_rows > 0 ? a.seg.max_seg_rows
                                          : (a.seg.n_segs > 0 ? std::min(kDecodeRows, std::max(1, rows - (a.seg.n_segs - 1))) : std::min(rows, kDecodeRows));
    } else if (a.seg.at.n > 0) {
        nseg = a.seg.at.n;
        max_rows = 1;
        for (int k = 0; k < nseg; ++k) max_rows = std::max(max_rows, a.seg.at.row0[k + 1] - a.seg.at.row0[k]);
    } else {
        nseg = 1;
        max_rows = rows;
    }
}

bool attention_decode_v70_applies(const AttnArgs& a, int rows) {
    if (!(decode_v70_on() && prompt_v70() && a.int8 && a.window == 0 && rows > 0)) return false;
    int nseg, max_rows;
    decode_shape(a, rows, nseg, max_rows);
    return rows <= (a.seg.at.n > 0 || a.seg.at_d != nullptr ? kBatchRows : kDecodeRows) && max_rows <= kDecodeRows;
}

bool attention_decode_partials_v70(const AttnArgs& a, int rows, int z, float* part_ml, float* part_acc, void* stream) {
    if (!attention_decode_v70_applies(a, rows)) return false;
    static bool sized[kOptInDevices] = {};
    if (bool& done = sized[opt_in_device()]; !done) {
        cudaFuncSetAttribute(attn_decode_v70_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemDec<1>));
        cudaFuncSetAttribute(attn_decode_v70_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(attn_decode_v70_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemDec<2>));
        cudaFuncSetAttribute(attn_decode_v70_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
        done = true;
    }
    int nseg, max_rows;
    decode_shape(a, rows, nseg, max_rows);
    const int* slices = attention_decode_int8_slices_device();
    const int groups = (max_rows + kGrp - 1) / kGrp;
    cudaStream_t s = (cudaStream_t) stream;
    if (groups == 1)
        bk::launch_pdl(attn_decode_v70_kernel<1>, dim3(kKvHeads, (unsigned) z, (unsigned) nseg), dim3(kSmThreads), sizeof(SmemDec<1>), s, a, rows, z,
                       slices, part_ml, part_acc);
    else
        bk::launch_pdl(attn_decode_v70_kernel<2>, dim3((unsigned) (kKvHeads * ((groups + 1) / 2)), (unsigned) z, (unsigned) nseg), dim3(2 * kSmThreads),
                       sizeof(SmemDec<2>), s, a, rows, z, slices, part_ml, part_acc);
    check("attention_decode (V100 tensor cores)");
    return true;
}

}  // namespace basalt::models::inkling2
