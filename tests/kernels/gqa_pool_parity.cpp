// tests/kernels/gqa_pool_parity.cpp - (Lapilli, v0.13) a cache laid out as the KV pool lays it out (KvInt8::cs,
// basalt/kernels/gqa_attn.hpp): a sequence's caches in one range, a position's cells side by side, `cs` bytes from one cell
// to the next.  On a V100 under Windows the engine has no virtual memory management, so the pool never runs there; on
// Linux it does, and the V100's own attention kernels read every cell at row * HD, without the stride: the 27B then wrote
// only "!" (token 0).  This test needs no pool: one plain allocation holds the same cells side by side.  At the 27B's
// attention geometry (24 query heads, 4 KV heads, 256 wide), fp16 and int8 caches:
//
//   - attn_qk_prepare writes each cell where it lives: the pooled range holds the one-buffer cells;
//   - gqa_decode_attn (windows of 1 to 16 rows, a device first cell), gqa_decode_attn_segs, gqa_prompt_attn
//     and gqa_prompt_attn_bf16 (narrow, split and 8-warp launches) are bitwise their one-buffer launches.
//
// Exit 77 without a GPU.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int NH = 24, NKV = 4, HD = 256, ROW = NKV * HD;   // ROW: values of one cell
constexpr int64_t kPad = 96;                                  // bytes after a cell's buffers (another cache's, in the pool)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void* dev_bytes(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n), "cudaMalloc");
    ck(cudaMemset(p, 0x7f, n), "cudaMemset");   // what is not a cell is not zero: a read off the cells shows
    return p;
}

// One layer's cache of `cells` cells twice: end to end (one buffer per K, V and their scales), and pooled (one range,
// cell c of every buffer at c * cs, its K, V and scales side by side).
struct Cache {
    bool int8 = false;
    int64_t cells = 0, cs = 0;
    uint16_t *k = nullptr, *v = nullptr;   // end to end, fp16
    basalt::kernels::KvInt8 q8;            // end to end, int8
    uint8_t* pool = nullptr;               // pooled
    uint16_t *pk = nullptr, *pv = nullptr;
    basalt::kernels::KvInt8 p8;            // pooled: its cs set (the fp16 cache's too, k null)
    // the bytes of one cell of one buffer: codes or fp16 values, or the int8 codes' scales
    static int64_t part(bool int8, bool scales) { return scales ? ROW / 64 * 2 : (int64_t) ROW * (int8 ? 1 : 2); }
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    ~Cache() {
        for (void* p : {(void*) k, (void*) v, (void*) q8.k, (void*) q8.v, (void*) q8.ks, (void*) q8.vs, (void*) pool})
            if (p) cudaFree(p);
    }
    Cache(bool i8, int64_t n, std::mt19937& rng) : int8(i8), cells(n) {
        const int64_t c = part(int8, false), s = int8 ? part(true, true) : 0;
        cs = 2 * c + 2 * s + kPad;
        pool = (uint8_t*) dev_bytes((size_t) (n * cs));
        if (!int8) {
            k = (uint16_t*) dev_bytes((size_t) (n * c));
            v = (uint16_t*) dev_bytes((size_t) (n * c));
            pk = (uint16_t*) pool;
            pv = (uint16_t*) (pool + c);
            p8.cs = cs;
        } else {
            q8 = {(int8_t*) dev_bytes((size_t) (n * c)), (int8_t*) dev_bytes((size_t) (n * c)), (uint16_t*) dev_bytes((size_t) (n * s)),
                  (uint16_t*) dev_bytes((size_t) (n * s))};
            p8 = {(int8_t*) pool, (int8_t*) (pool + c), (uint16_t*) (pool + 2 * c), (uint16_t*) (pool + 2 * c + s)};
            p8.cs = cs;
        }
        fill(rng);
    }
    // the buffers of a form, in order: (device pointer, bytes a cell, whether it is a scale buffer)
    struct Buf {
        void* one;
        void* pooled;
        int64_t bytes;
    };
    std::vector<Buf> bufs() const {
        const int64_t c = part(int8, false), s = part(true, true);
        if (!int8) return {{k, pk, c}, {v, pv, c}};
        return {{q8.k, p8.k, c}, {q8.v, p8.v, c}, {q8.ks, p8.ks, s}, {q8.vs, p8.vs, s}};
    }
    void fill(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_int_distribution<int> code(-127, 127);
        const auto bs = bufs();
        for (size_t b = 0; b < bs.size(); ++b) {
            const bool scales = int8 && b >= 2;
            std::vector<uint8_t> h((size_t) (cells * bs[b].bytes));
            for (size_t i = 0; i < h.size(); i += (int8 && !scales) ? 1 : 2) {
                if (int8 && !scales) {
                    h[i] = (uint8_t) (int8_t) code(rng);
                } else {
                    const uint16_t x = basalt::kernels::f16_from_f32(scales ? 0.004f + 0.02f * std::fabs(nd(rng)) : nd(rng));
                    std::memcpy(&h[i], &x, 2);
                }
            }
            ck(cudaMemcpy(bs[b].one, h.data(), h.size(), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy2D(bs[b].pooled, (size_t) cs, h.data(), (size_t) bs[b].bytes, (size_t) bs[b].bytes, (size_t) cells,
                            cudaMemcpyHostToDevice), "copy2d");
        }
    }
    // the pooled form's cells, read back end to end, equal the one buffer's
    bool same() const {
        for (const Buf& b : bufs()) {
            std::vector<uint8_t> x((size_t) (cells * b.bytes)), y(x.size());
            ck(cudaMemcpy(x.data(), b.one, x.size(), cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy2D(y.data(), (size_t) b.bytes, b.pooled, (size_t) cs, (size_t) b.bytes, (size_t) cells, cudaMemcpyDeviceToHost),
               "copy2d");
            if (x != y) return false;
        }
        return true;
    }
};

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}

int fails = 0;
void report(const char* what, bool ok) {
    std::printf("%s: %s\n", what, ok ? "bitwise" : "DIFFERENT");
    if (!ok) ++fails;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t L = 6000;
    const int TP = 300, TB = 2048;
    std::vector<float> q((size_t) TB * NH * HD), qf((size_t) 16 * NH * 2 * HD), kr((size_t) 16 * ROW), vr(kr.size());
    for (auto& x : q) x = 2.0f * nd(rng);
    for (auto& x : qf) x = nd(rng);
    for (auto& x : kr) x = nd(rng);
    for (auto& x : vr) x = nd(rng);
    std::vector<uint16_t> qb(q.size());
    for (size_t i = 0; i < q.size(); ++i) qb[i] = basalt::kernels::bf16_from_f32(q[i]);
    float* d_q = (float*) dev_bytes(q.size() * 4);
    uint16_t* d_qb = (uint16_t*) dev_bytes(qb.size() * 2);
    float *d_qf = (float*) dev_bytes(qf.size() * 4), *d_kr = (float*) dev_bytes(kr.size() * 4), *d_vr = (float*) dev_bytes(vr.size() * 4);
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_kr, kr.data(), kr.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_vr, vr.data(), vr.size() * 4, cudaMemcpyHostToDevice), "copy");
    std::vector<float> norm(HD, 1.0f);
    float* d_norm = (float*) dev_bytes(HD * 4);
    ck(cudaMemcpy(d_norm, norm.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
    const size_t out_floats = (size_t) TB * NH * HD;
    float *d_o1 = (float*) dev_bytes(out_floats * 4), *d_o2 = (float*) dev_bytes(out_floats * 4);
    float* d_qo = (float*) dev_bytes((size_t) 16 * NH * HD * 4);
    float* d_scr = (float*) dev_bytes(basalt::kernels::gqa_decode_scratch_floats(L, basalt::kernels::kGqaMaxWindow, NH) * 4);
    const size_t split_floats = basalt::kernels::gqa_prompt_split_floats(TP, NH, 8);
    float* d_split = (float*) dev_bytes(split_floats * 4);
    int32_t* d_pos = (int32_t*) dev_bytes(16 * 3 * 4);
    int32_t* d_at = (int32_t*) dev_bytes(2 * 4);
    basalt::kernels::RopeSpec rope;
    rope.rot = 64;
    rope.theta = 1e7f;
    const auto same = [&](size_t floats) { return down(d_o1, floats) == down(d_o2, floats); };

    for (const bool int8 : {false, true}) {
        const char* kv = int8 ? "int8" : "fp16";
        char what[160];
        {   // the cache writes: rows at cells 1000 .. 1004
            Cache c(int8, L, rng);
            const int T = 5;
            const int64_t cell0 = 1000;
            std::vector<int32_t> pos((size_t) T * 3);
            for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = (int32_t) (cell0 + t);
            ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::attn_qk_prepare(d_qf, d_kr, d_vr, d_norm, d_norm, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, c.k, c.v, cell0,
                                             nullptr, 256, true, 0, nullptr, c.q8);
            basalt::kernels::attn_qk_prepare(d_qf, d_kr, d_vr, d_norm, d_norm, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, c.pk, c.pv, cell0,
                                             nullptr, 256, true, 0, nullptr, c.p8);
            ck(cudaDeviceSynchronize(), "prepare");
            std::snprintf(what, sizeof what, "%s attn_qk_prepare: the pooled range holds the one buffer's cells", kv);
            report(what, c.same());
        }
        Cache c(int8, L, rng);
        bool ok = true;
        for (int T = 1; T <= basalt::kernels::kGqaMaxWindow; ++T) {   // the decode windows, near the end and from the start
            for (const int64_t p0 : {L - T, (int64_t) 40}) {
                basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, p0, T, d_scr, L, d_o1, nullptr, nullptr, c.q8);
                basalt::kernels::gqa_decode_attn(d_q, c.pk, c.pv, NH, NKV, p0, T, d_scr, L, d_o2, nullptr, nullptr, c.p8);
                ok = ok && same((size_t) T * NH * HD);
            }
        }
        std::snprintf(what, sizeof what, "%s gqa_decode_attn, windows of 1-16 rows", kv);
        report(what, ok);
        {   // a device first cell (a captured window)
            const int32_t a2[2] = {(int32_t) (L - 8), 0};
            ck(cudaMemcpy(d_at, a2, sizeof a2, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, L - 8, 8, d_scr, L, d_o1, nullptr, d_at, c.q8);
            basalt::kernels::gqa_decode_attn(d_q, c.pk, c.pv, NH, NKV, L - 8, 8, d_scr, L, d_o2, nullptr, d_at, c.p8);
            std::snprintf(what, sizeof what, "%s gqa_decode_attn, a device first cell", kv);
            report(what, same((size_t) 8 * NH * HD));
        }
        {   // two segments in one launch: a pooled cache beside a one-buffer one
            basalt::kernels::GqaSeg s1[2], s2[2];
            s1[0].T = s2[0].T = 5;
            s1[0].pos0 = s2[0].pos0 = L - 5;
            s1[1].T = s2[1].T = 7;
            s1[1].pos0 = s2[1].pos0 = 2500;
            s1[0].k_cache = s1[1].k_cache = s2[1].k_cache = c.k;
            s1[0].v_cache = s1[1].v_cache = s2[1].v_cache = c.v;
            s1[0].q8 = s1[1].q8 = s2[1].q8 = c.q8;
            s2[0].k_cache = c.pk;
            s2[0].v_cache = c.pv;
            s2[0].q8 = c.p8;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, s1, 2, d_scr, L, d_o1, nullptr);
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, s2, 2, d_scr, L, d_o2, nullptr);
            std::snprintf(what, sizeof what, "%s gqa_decode_attn_segs, a pooled segment beside a one-buffer one", kv);
            report(what, same((size_t) 12 * NH * HD));
        }
        for (int cfg = 0; cfg < 3; ++cfg) {   // prompt chunks
            const int T = cfg < 2 ? TP : TB;
            const int64_t p0 = L - T;
            float* sp = cfg == 1 ? d_split : nullptr;
            const size_t sf = cfg == 1 ? split_floats : 0;
            basalt::kernels::gqa_prompt_attn(d_q, c.k, c.v, NH, NKV, p0, T, d_o1, nullptr, c.q8, sp, sf);
            basalt::kernels::gqa_prompt_attn(d_q, c.pk, c.pv, NH, NKV, p0, T, d_o2, nullptr, c.p8, sp, sf);
            bool okp = same((size_t) T * NH * HD);
            if (int8) {   // the BF16 form
                basalt::kernels::gqa_prompt_attn_bf16(d_qb, NH, NKV, p0, T, (uint16_t*) d_o1, nullptr, c.q8, sp, sf);
                basalt::kernels::gqa_prompt_attn_bf16(d_qb, NH, NKV, p0, T, (uint16_t*) d_o2, nullptr, c.p8, sp, sf);
                okp = okp && same((size_t) T * NH * HD / 2);
            }
            static const char* shape[3] = {"300 rows", "300 rows split", "2048 rows"};
            std::snprintf(what, sizeof what, "%s gqa_prompt_attn%s, %s", kv, int8 ? " (and _bf16)" : "", shape[cfg]);
            report(what, okp);
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
