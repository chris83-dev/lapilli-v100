// src/models/gemma4/kernels/pool_parity.cpp - (Lapilli, v0.13) Gemma 4's attention over a cache laid out as the KV pool lays
// it out (SegKv::cs / vcs: a conversation's caches in one range, a position's K and V cells side by side): attn_prep writes
// each cell where it lives, and attn_decode and attn_prompt (on a V100 its own kernels, attn_v70.cu, which read every cell at
// (cell * n_kv + head) * hd before v0.13) are bitwise their launches over the same cells end to end.  On a V100 under Windows
// the pool never runs (no virtual memory management); one plain allocation holds the cells side by side here.  A window
// layer (16x256, 8 kv, window 1024) and a full layer whose keys are its values (16x512, 2 kv), fp16 caches.  Exit 77 without
// a GPU.
#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::gemma4;

namespace {

int failures = 0;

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
std::vector<float> randv(size_t n, std::mt19937& rng, float s) {
    std::normal_distribution<float> nd(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
float* dev(const std::vector<float>& h) {
    float* p = (float*) dev_bytes(h.size() * 4);
    ck(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "copy");
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}
void report(const char* what, bool ok) {
    std::printf("%s: %s\n", what, ok ? "bitwise" : "DIFFERENT");
    if (!ok) ++failures;
}

void one_case(const char* name, const LayerShape& sh, int past, int C, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd, N = past + C;
    const int64_t cap = sh.window > 0 ? sh.window + C : N;
    const int64_t cell = (int64_t) kd * 2;                     // one cell's fp16 K (or V) of every head
    const int64_t cs = 2 * cell + 64;                          // the pooled range: K, V and another cache's bytes a position
    auto qn = randv(hd, rng, 0.3f), kn = randv(hd, rng, 0.3f);
    for (float& x : qn) x += 1.f;
    for (float& x : kn) x += 1.f;
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
    rope_tables(hd, sh.rot, sh.window > 0 ? 1e4 : 1e6, N, lo.data(), hi.data());
    const RopeTab rt{dev(lo), dev(hi)};
    float *dqn = dev(qn), *dkn = dev(kn);
    auto q = randv((size_t) N * qd, rng, 2.f), k = randv((size_t) N * kd, rng, 2.f), v = randv((size_t) N * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v);
    // the two forms of the conversation's caches
    SegKv one{dev_bytes((size_t) (cap * cell)), dev_bytes((size_t) (cap * cell)), cap};
    uint8_t* pool = (uint8_t*) dev_bytes((size_t) (cap * cs));
    SegKv pooled{pool, pool + cell, cap, cs, cs};
    float *qp1 = (float*) dev_bytes((size_t) C * qd * 4), *qp2 = (float*) dev_bytes((size_t) C * qd * 4);
    float *o1 = (float*) dev_bytes((size_t) C * qd * 4), *o2 = (float*) dev_bytes((size_t) C * qd * 4);
    float* scr = (float*) dev_bytes(attn_scratch_floats(C, nq, hd) * 4);
    int32_t* dpos = (int32_t*) dev_bytes((size_t) C * 4);
    std::vector<int32_t> pos(C);
    char what[200];
    // every position written into both forms: the earlier ones C at a time, then the rows' C in one last call (the prepared
    // queries are theirs)
    for (int p0 = 0; p0 < N; p0 = p0 + C < past ? p0 + C : (p0 < past ? past : N)) {
        const int n = p0 < past ? std::min(C, past - p0) : C;
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        ck(cudaMemcpy(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "copy");
        for (int f = 0; f < 2; ++f) {
            Prep pr;
            pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd;
            pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn;
            pr.rope = rt, pr.sh = sh, pr.kv_type = KvType::F16, pr.q_out = f ? qp2 : qp1;
            pr.kv.c[0] = f ? pooled : one;
            attn_prep(pr, n, nullptr);
        }
    }
    ck(cudaDeviceSynchronize(), "prep");
    bool same_cells = true;
    for (int b = 0; b < (sh.one ? 1 : 2); ++b) {   // a layer whose keys are its values keeps only k
        std::vector<uint8_t> x((size_t) (cap * cell)), y(x.size());
        ck(cudaMemcpy(x.data(), b ? one.v : one.k, x.size(), cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy2D(y.data(), (size_t) cell, b ? pooled.v : pooled.k, (size_t) cs, (size_t) cell, (size_t) cap,
                        cudaMemcpyDeviceToHost), "copy2d");
        same_cells = same_cells && x == y;
    }
    std::snprintf(what, sizeof what, "%s: attn_prep, the pooled range holds the cells end to end", name);
    report(what, same_cells);
    // (dpos holds the rows' positions: the last call's)
    std::snprintf(what, sizeof what, "%s: the prepared queries", name);
    report(what, host(qp1, (size_t) C * qd) == host(qp2, (size_t) C * qd));
    for (int f = 0; f < 2; ++f) {
        Attn a;
        a.q = qp1, a.pos = dpos, a.k_norm = dkn, a.rope = rt, a.sh = sh, a.kv_type = KvType::F16;
        a.kv.c[0] = f ? pooled : one;
        a.max_keys = sh.window > 0 ? sh.window : N, a.scratch = scr, a.out = f ? o2 : o1;
        attn_decode(a, C, nullptr);
    }
    ck(cudaDeviceSynchronize(), "decode");
    std::snprintf(what, sizeof what, "%s: attn_decode of %d rows", name, C);
    report(what, host(o1, (size_t) C * qd) == host(o2, (size_t) C * qd));
    if (!sh.one) {   // the prompt kernel reads stored keys (a layer whose keys are its values derives them first)
        for (int f = 0; f < 2; ++f) {
            AttnPrompt ap;
            ap.q = qp1, ap.pos0 = past, ap.k_norm = dkn, ap.rope = rt, ap.sh = sh, ap.kv_type = KvType::F16;
            ap.kv = f ? pooled : one, ap.out = f ? o2 : o1;
            attn_prompt(ap, C, nullptr);
        }
        ck(cudaDeviceSynchronize(), "prompt");
        std::snprintf(what, sizeof what, "%s: attn_prompt of %d rows", name, C);
        report(what, host(o1, (size_t) C * qd) == host(o2, (size_t) C * qd));
    }
    for (void* p : {(void*) dqn, (void*) dkn, (void*) dq, (void*) dk, (void*) dv, one.k, one.v, (void*) pool, (void*) qp1, (void*) qp2,
                    (void*) o1, (void*) o2, (void*) scr, (void*) dpos, (void*) rt.lo, (void*) rt.hi})
        cudaFree(p);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(17);
    one_case("window layer (16x256, 8 kv, window 1024), 8 rows at 3000", {16, 8, 256, 128, 1024, false}, 3000, 8, rng);
    one_case("window layer, 128 rows at 3000", {16, 8, 256, 128, 1024, false}, 3000, 128, rng);
    one_case("full layer (16x512, 2 kv, one cache), 4 rows at 4000", {16, 2, 512, 64, 0, true}, 4000, 4, rng);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
