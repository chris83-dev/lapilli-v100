// tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp - qsa_dec_attn against qsa_decode_attn_batch (+ native_qsa_gate_apply), bitwise,
// on random Q4_0, NVFP4, INT8 and FP16 pools through a permuted page table with masked pages.
//   qsa_dec_attn_parity [iters]
//   qsa_dec_attn_parity --a3b-draft [iters]
//   qsa_dec_attn_parity --a3b-draft-bench [iters]  (also event-times warm calls; default 20)
//   qsa_dec_attn_parity --a3b-draft-output <file>  (write attention and gated outputs for A/B comparison)
//   qsa_dec_attn_parity --compare-a3b-draft <native-file> <original-file>
//   On Volta, the native path is the default; BASALT_DRAFT_V70=0 selects the original path.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <fstream>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
uint16_t f16(float x) { __half h = __float2half(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }

struct Pools {
    int8_t *kq = nullptr, *vq = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr, *kp = nullptr, *vp = nullptr;
    int32_t* table = nullptr;
};
// Focused A3B draft coverage, separate from the larger Flash parity suite.
int a3b_draft(bool bench, int iters, const char* output_path = nullptr) {
    namespace model = basalt::models::qwen4exp;
    model::active_shape_index_ref() = model::kA3bShape;
    const char* draft_v70 = std::getenv("BASALT_DRAFT_V70");
    int device = 0, major = 0, minor = 0;
    ck(cudaGetDevice(&device), "get device");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "get compute capability major");
    ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "get compute capability minor");
    std::printf("A3B draft: device %d compute capability %d.%d, BASALT_DRAFT_V70=%s\n",
                device, major, minor, draft_v70 ? draft_v70 : "<unset>");
    if (output_path && (major * 10 + minor < 70 || major * 10 + minor >= 75)) {
        std::printf("A3B direct comparison requires compute capability 7.0-7.4\n");
        return 77;
    }
    if (draft_v70 && draft_v70[0] == '1' && (major * 10 + minor < 70 || major * 10 + minor >= 75)) {
        std::fprintf(stderr, "BASALT_DRAFT_V70=1 requested on an incompatible device (requires compute capability 7.0-7.4)\n");
        return 1;
    }
    std::ofstream output;
    if (output_path) {
        output.open(output_path, std::ios::binary);
        if (!output) {
            std::fprintf(stderr, "cannot open output file %s\n", output_path);
            return 2;
        }
    }
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = model::kA3b.heads;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = (int) s.n_head, P = (int) s.page_size;
    const int max_cells = 32768 + 780, pages = (max_cells + P - 1) / P;
    const size_t rows = (size_t) pages * H * P, nout = (size_t) NH * D;
    std::mt19937 rng(71);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    std::vector<int8_t> kq(rows * D), vq(rows * D);
    std::vector<uint16_t> ks(rows * D / 64), vs(rows * D / 64);
    for (auto& x : kq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : vq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : ks) x = f16(ud(rng));
    for (auto& x : vs) x = f16(ud(rng));
    std::vector<float> hq(nout), hfull(nout * 2);
    for (auto& x : hq) x = nd(rng) * 2.f;
    for (auto& x : hfull) x = nd(rng) * 3.f;
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);

    Pools p;
    p.kq = dalloc<int8_t>(kq.size()); p.vq = dalloc<int8_t>(vq.size());
    p.ks = dalloc<uint16_t>(ks.size()); p.vs = dalloc<uint16_t>(vs.size());
    p.table = dalloc<int32_t>(pages);
    up(p.kq, kq); up(p.vq, vq); up(p.ks, ks); up(p.vs, vs);
    float* q = dalloc<float>(nout); up(q, hq);
    float* qfull = dalloc<float>(hfull.size()); up(qfull, hfull);
    float* ref = dalloc<float>(nout); float* out = dalloc<float>(nout);
    float* gated_ref = dalloc<float>(nout); float* gated = dalloc<float>(nout);
    int32_t* ids = dalloc<int32_t>(32768);
    int32_t* steps = dalloc<int32_t>(k::kStepCount);
    float* scratch = dalloc<float>(k::qsa_decode_attn_scratch_floats(32768, s));
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    k::QsaAttnPools a;
    a.page_table = p.table; a.k_q = p.kq; a.v_q = p.vq; a.k_scale = p.ks; a.v_scale = p.vs;
    if (!k::qsa_dec_attn_supported(a, s)) {
        std::fprintf(stderr, "A3B INT8 attention is not supported\n");
        return 1;
    }
    struct Case { int cap, width; bool masked; };
    const Case cases[] = {{4096, 1250, false}, {8191, 1250, false},
                          {8192, 1, false}, {8192, 63, false}, {8192, 64, false},
                          {8192, 257, false}, {8192, 1250, false},
                          {8192, 8192, false}, {8192, 8192, true},
                          {32768, 1250, false}, {32768, 1250, true},
                          // 6250 uses two tiles per chunk; 16584 uses four, ending in its fourth tile.
                          {32768, 6250, false}, {32768, 16584, false},
                          {32768, 20000, false}, {32768, 20000, true},
                          {32768, 32768, false}, {32768, 32768, true}};
    auto h2f = [](uint16_t b) { return (double) __half2float(__ushort_as_half(b)); };
    for (const auto& c : cases) {
        auto tb = table;
        const int start = 777, n_kv = start + c.width;
        if (c.masked) {
            for (int i = 0; i < pages; i += 7) tb[i] = -1;
            // Mask a complete 256-cell span, leaving valid cells on both sides.
            for (int page = (start + 256) / P; page <= (start + 511) / P; ++page) tb[page] = -1;
        }
        up(p.table, tb);
        std::vector<int32_t> hid(c.cap, 0), hs(k::kStepCount);
        for (int i = 0; i < c.width; ++i) hid[i] = start + i;
        k::qsa_step_fill(hs.data(), n_kv - 1, s);
        hs[k::kStepWidth] = c.width;
        up(ids, hid); up(steps, hs);
        auto reference = [&] {
            k::qsa_decode_attn_batch(q, a, ids, steps, c.cap, s, scratch, ref, 1, st);
            k::native_qsa_gate_apply(ref, qfull, gated_ref, NH, D, st);
        };
        auto candidate = [&] {
            k::qsa_dec_attn(q, a, ids, steps, c.cap, s, scratch, out, 1, st, qfull, gated);
        };
        reference(); candidate();
        ck(cudaStreamSynchronize(st), "draft sync");
        const auto old = down(ref, nout), actual = down(out, nout);
        const auto old_gated = down(gated_ref, nout), actual_gated = down(gated, nout);
        if (output_path) {
            const int header[] = {c.cap, c.width, c.masked ? 1 : 0, NH, D};
            output.write(reinterpret_cast<const char*>(header), sizeof(header));
            output.write(reinterpret_cast<const char*>(actual.data()), nout * sizeof(float));
            output.write(reinterpret_cast<const char*>(actual_gated.data()), nout * sizeof(float));
            if (!output) {
                std::fprintf(stderr, "failed writing A3B outputs\n");
                return 2;
            }
        }
        double max_ref = 0, old_err = 0, new_err = 0, gated_err = 0, max_gated = 0;
        double worst_head_old = 0, worst_head_new = 0, worst_head_gated = 0;
        int bad_heads = 0;
        bool finite = true;
        for (int h = 0; h < NH; ++h) {
            double head_ref = 0, head_old = 0, head_new = 0, head_gated_ref = 0, head_gated_err = 0;
            const int kvh = h / (NH / H);
            std::vector<double> scores;
            std::vector<size_t> selected;
            scores.reserve(c.width); selected.reserve(c.width);
            for (int i = 0; i < c.width; ++i) {
                const int cell = hid[i], page = tb[cell / P];
                if (page < 0) continue;
                const size_t row = ((size_t) page * H + kvh) * P + cell % P;
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += (double) hq[(size_t) h * D + d] * kq[row * D + d] * h2f(ks[row * (D / 64) + d / 64]);
                scores.push_back(dot / std::sqrt((double) D));
                selected.push_back(row);
            }
            if (scores.empty()) {
                std::fprintf(stderr, "A3B cap %d width %d head %d has no valid cells\n", c.cap, c.width, h);
                ++bad_heads;
                continue;
            }
            const double mx = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            std::vector<double> acc(D, 0);
            for (size_t i = 0; i < scores.size(); ++i) {
                const double weight = std::exp(scores[i] - mx);
                sum += weight;
                const size_t row = selected[i];
                for (int d = 0; d < D; ++d)
                    acc[d] += weight * vq[row * D + d] * h2f(vs[row * (D / 64) + d / 64]);
            }
            for (int d = 0; d < D; ++d) {
                const size_t j = (size_t) h * D + d;
                const double expected = acc[d] / sum;
                finite &= std::isfinite(old[j]) && std::isfinite(actual[j]) &&
                          std::isfinite(old_gated[j]) && std::isfinite(actual_gated[j]);
                max_ref = std::max(max_ref, std::fabs(expected));
                old_err = std::max(old_err, std::fabs(expected - old[j]));
                new_err = std::max(new_err, std::fabs(expected - actual[j]));
                max_gated = std::max(max_gated, (double) std::fabs(old_gated[j]));
                gated_err = std::max(gated_err, (double) std::fabs(old_gated[j] - actual_gated[j]));
                head_ref = std::max(head_ref, std::fabs(expected));
                head_old = std::max(head_old, std::fabs(expected - old[j]));
                head_new = std::max(head_new, std::fabs(expected - actual[j]));
                head_gated_ref = std::max(head_gated_ref, (double) std::fabs(old_gated[j]));
                head_gated_err = std::max(head_gated_err, (double) std::fabs(old_gated[j] - actual_gated[j]));
            }
            const double old_ratio = head_old / std::max(head_ref, 1e-6);
            const double new_ratio = head_new / std::max(head_ref, 1e-6);
            const double gated_ratio = head_gated_err / std::max(head_gated_ref, 1e-6);
            worst_head_old = std::max(worst_head_old, old_ratio);
            worst_head_new = std::max(worst_head_new, new_ratio);
            worst_head_gated = std::max(worst_head_gated, gated_ratio);
            if (old_ratio > 4e-3 || new_ratio > 4e-3 || gated_ratio > 4e-3) {
                ++bad_heads;
                std::printf("   head %d FAIL: ref/CPU %.3g new/CPU %.3g gated/ref %.3g (relative max errors)\n",
                            h, old_ratio, new_ratio, gated_ratio);
            }
        }
        int unstable = 0;
        for (int rep = 0; rep < 8; ++rep) {
            candidate();
            ck(cudaStreamSynchronize(st), "repeat sync");
            const auto again = down(out, nout), again_gated = down(gated, nout);
            if (std::memcmp(again.data(), actual.data(), nout * sizeof(float)) ||
                std::memcmp(again_gated.data(), actual_gated.data(), nout * sizeof(float))) ++unstable;
        }
        const bool ok = finite && !unstable && !bad_heads && old_err <= 4e-3 * std::max(max_ref, 1e-6) &&
                        new_err <= 4e-3 * std::max(max_ref, 1e-6) &&
                        gated_err <= 4e-3 * std::max(max_gated, 1e-6);
        if (!ok) ++g_fail;
        std::printf("A3B INT8 cap %5d width %5d%s: CPU max %.3g ref err %.3g new err %.3g gated vs ref %.3g repeats %d/8 %s\n",
                    c.cap, c.width, c.masked ? " masked" : "       ", max_ref, old_err, new_err, gated_err, unstable,
                    ok ? "ok" : "FAIL");
        std::printf("   worst per-head relative max errors: ref/CPU %.3g new/CPU %.3g gated/ref %.3g; %d failing heads\n",
                    worst_head_old, worst_head_new, worst_head_gated, bad_heads);
        if (bench) {
            cudaEvent_t begin, end;
            ck(cudaEventCreate(&begin), "event create"); ck(cudaEventCreate(&end), "event create");
            for (int which = 0; which < 2; ++which) {
                ck(cudaEventRecord(begin, st), "event record");
                for (int i = 0; i < iters; ++i) { if (which) candidate(); else reference(); }
                ck(cudaEventRecord(end, st), "event record");
                ck(cudaEventSynchronize(end), "event sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, begin, end), "event elapsed");
                std::printf("   warm %s attention+gate: %.2f us/call (%d iterations)\n",
                            which ? "qsa_dec_attn" : "reference", ms * 1000.0 / iters, iters);
            }
            cudaEventDestroy(begin); cudaEventDestroy(end);
        }
    }
    cudaFree(p.kq); cudaFree(p.vq); cudaFree(p.ks); cudaFree(p.vs); cudaFree(p.table);
    cudaFree(q); cudaFree(qfull); cudaFree(ref); cudaFree(out); cudaFree(gated_ref); cudaFree(gated);
    cudaFree(ids); cudaFree(steps); cudaFree(scratch); cudaStreamDestroy(st);
    if (output_path) {
        output.close();
        if (!output) {
            std::fprintf(stderr, "failed closing A3B output file\n");
            return 2;
        }
    }
    std::printf("qsa_dec_attn_parity A3B draft: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}

// Compare corresponding heads, including the gate, rather than comparing each path only to the CPU oracle.
int compare_draft_outputs(const char* native_path, const char* fallback_path) {
    std::ifstream native(native_path, std::ios::binary), fallback(fallback_path, std::ios::binary);
    if (!native || !fallback) {
        std::fprintf(stderr, "cannot open A3B comparison outputs\n");
        return 2;
    }
    int cases = 0, failures = 0;
    for (;;) {
        int nhdr[5], fhdr[5];
        native.read(reinterpret_cast<char*>(nhdr), sizeof(nhdr));
        fallback.read(reinterpret_cast<char*>(fhdr), sizeof(fhdr));
        if (native.gcount() == 0 && fallback.gcount() == 0 && native.eof() && fallback.eof()) break;
        if (native.gcount() != (std::streamsize) sizeof(nhdr) || fallback.gcount() != (std::streamsize) sizeof(fhdr) ||
            std::memcmp(nhdr, fhdr, sizeof(nhdr)) || nhdr[3] <= 0 || nhdr[4] <= 0) {
            std::fprintf(stderr, "mismatched or truncated A3B comparison headers\n");
            return 2;
        }
        const int heads = nhdr[3], dim = nhdr[4];
        const size_t n = (size_t) heads * dim;
        std::vector<float> a(2 * n), b(2 * n);
        native.read(reinterpret_cast<char*>(a.data()), a.size() * sizeof(float));
        fallback.read(reinterpret_cast<char*>(b.data()), b.size() * sizeof(float));
        if (!native || !fallback) {
            std::fprintf(stderr, "truncated A3B comparison outputs\n");
            return 2;
        }
        double max_abs = 0, max_rel = 0;
        bool ok = true;
        for (int kind = 0; kind < 2; ++kind) {
            for (int h = 0; h < heads; ++h) {
                double ref_max = 0, err = 0;
                for (int d = 0; d < dim; ++d) {
                    const size_t i = (size_t) kind * n + (size_t) h * dim + d;
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ok = false;
                    ref_max = std::max(ref_max, std::fabs((double) b[i]));
                    err = std::max(err, std::fabs((double) a[i] - b[i]));
                }
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(ref_max, 1e-6));
                if (err > 1e-4 * std::max(ref_max, 1e-6)) ok = false;
            }
        }
        std::printf("A3B native vs original cap %d width %d%s: max absolute %.6g, max per-head relative %.6g %s\n",
                    nhdr[0], nhdr[1], nhdr[2] ? " masked" : "", max_abs, max_rel, ok ? "ok" : "FAIL");
        ++cases;
        if (!ok) ++failures;
    }
    if (!cases) {
        std::fprintf(stderr, "no A3B comparison outputs\n");
        return 2;
    }
    return failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && !std::strcmp(argv[1], "--compare-a3b-draft"))
        return compare_draft_outputs(argv[2], argv[3]);
    if (argc == 3 && !std::strcmp(argv[1], "--a3b-draft-output"))
        return a3b_draft(false, 1, argv[2]);
    if (argc > 1 && (!std::strcmp(argv[1], "--a3b-draft") || !std::strcmp(argv[1], "--a3b-draft-bench"))) {
        const int count = argc > 2 ? std::atoi(argv[2]) : 20;
        if (argc > 3 || count <= 0) {
            std::fprintf(stderr, "usage: %s --a3b-draft[-bench] [positive iterations]\n", argv[0]);
            return 2;
        }
        return a3b_draft(!std::strcmp(argv[1], "--a3b-draft-bench"), count);
    }
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = (int) s.n_head, P = (int) s.page_size;
    const int max_cells = 40000, pages = max_cells / P, MAXQ = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    const size_t rows = (size_t) pages * H * P;
    Pools p;
    p.kq = dalloc<int8_t>(rows * D); p.vq = dalloc<int8_t>(rows * D);
    p.ks = dalloc<uint16_t>(rows * D / 64); p.vs = dalloc<uint16_t>(rows * D / 64);
    p.kp = dalloc<uint16_t>(rows * D); p.vp = dalloc<uint16_t>(rows * D);
    p.table = dalloc<int32_t>(pages);
    {
        std::vector<int8_t> c(rows * D);
        std::vector<uint16_t> sc(rows * D / 64), hp(rows * D);
        for (int which = 0; which < 2; ++which) {
            for (auto& x : c) x = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& x : sc) x = f16(ud(rng));
            for (auto& x : hp) x = f16(nd(rng) * 0.7f);
            up(which ? p.vq : p.kq, c);
            up(which ? p.vs : p.ks, sc);
            up(which ? p.vp : p.kp, hp);
        }
    }
    const int q4_blocks = D / k::QK4_0;
    std::mt19937 q4_rng(13);
    std::vector<k::block_q4_0> q4[2];
    uint8_t* q4_pool[2];
    for (int plane = 0; plane < 2; ++plane) {
        q4[plane].resize(rows * q4_blocks);
        for (auto& b : q4[plane]) {
            b.d = f16((q4_rng() & 1 ? 1.0f : -1.0f) * ud(q4_rng));
            for (auto& code : b.qs) code = (uint8_t) q4_rng();
        }
        auto* pool = dalloc<k::block_q4_0>(q4[plane].size());
        up(pool, q4[plane]);
        q4_pool[plane] = reinterpret_cast<uint8_t*>(pool);
    }
    auto dequant_q4 = [&](int plane, size_t row, int d) {
        const auto& b = q4[plane][row * q4_blocks + d / k::QK4_0];
        const int i = d % k::QK4_0;
        const int code = (b.qs[i % (k::QK4_0 / 2)] >> (i < k::QK4_0 / 2 ? 0 : 4)) & 15;
        return (double) (code - 8) * __half2float(__ushort_as_half(b.d));
    };
    // NVFP4 (mode 6): the same 18-byte slots, two E4M3 group scales and E2M1 nibbles, laid down by the encoder the
    // append kernels use so the pools hold what a real run would.
    std::mt19937 fp4_rng(17);
    std::vector<k::block_q4_0> fp4[2];
    uint8_t* fp4_pool[2];
    for (int plane = 0; plane < 2; ++plane) {
        fp4[plane].resize(rows * q4_blocks);
        std::vector<float> vals(32);
        for (auto& b : fp4[plane]) {
            for (auto& x : vals) x = nd(fp4_rng) * (fp4_rng() % 16 == 0 ? 8.0f : 1.0f);
            nvfp4::block_from_values(vals.data(), b);
        }
        auto* pool = dalloc<k::block_q4_0>(fp4[plane].size());
        up(pool, fp4[plane]);
        fp4_pool[plane] = reinterpret_cast<uint8_t*>(pool);
    }
    auto dequant_fp4 = [&](int plane, size_t row, int d) {
        return nvfp4::value_of(fp4[plane][row * q4_blocks + d / k::QK4_0], d % k::QK4_0);
    };
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    float* q = dalloc<float>((size_t) MAXQ * NH * D);
    float* qfull = dalloc<float>((size_t) MAXQ * NH * 2 * D);
    {
        std::vector<float> h((size_t) MAXQ * NH * D), hf((size_t) MAXQ * NH * 2 * D);
        for (auto& x : h) x = nd(rng) * 2.0f;   // scores of a few units: many probabilities far below the max
        for (auto& x : hf) x = nd(rng) * 3.0f;
        up(q, h);
        up(qfull, hf);
    }
    int32_t* steps = dalloc<int32_t>((size_t) MAXQ * k::kStepCount);
    float* out_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_fm = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_fm = dalloc<float>((size_t) MAXQ * NH * D);
    const size_t q8b = k::native_q8_1_bytes(NH * D, MAXQ);
    uint8_t* xq_ref = dalloc<uint8_t>(q8b);
    uint8_t* xq_fm = dalloc<uint8_t>(q8b);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    auto pools_of = [&](int mode) {
        k::QsaAttnPools a;
        a.page_table = p.table;
        if (mode == 1) { a.k_q = p.kq; a.v_q = p.vq; a.k_scale = p.ks; a.v_scale = p.vs; }
        else if (mode == 5) { a.k_q4 = q4_pool[0]; a.v_q4 = q4_pool[1]; }
        else if (mode == 6) { a.k_q4 = fp4_pool[0]; a.v_q4 = fp4_pool[1]; a.kv_fp4 = true; }
        else { a.k_pool = p.kp; a.v_pool = p.vp; }
        return a;
    };
    // one case: n_q queries of widths w[i] over cap; masked: some pages -1; ident: the identity selection
    auto run_case = [&](int mode, int cap, int n_q, const std::vector<int>& w, bool masked, bool ident, bool bench,
                        const char* label) {
        std::vector<int32_t> tb = table;
        if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
        up(p.table, tb);
        std::vector<int32_t> hs((size_t) n_q * k::kStepCount), hid((size_t) n_q * cap, 0);
        for (int i = 0; i < n_q; ++i) {
            const int n_kv = ident ? w[i] : std::min(max_cells, w[i] * 3 + 11);
            k::qsa_step_fill(hs.data() + i * k::kStepCount, n_kv - 1, s);
            hs[i * k::kStepCount + k::kStepWidth] = w[i];
            std::vector<int32_t> cells(n_kv);
            for (int c = 0; c < n_kv; ++c) cells[c] = c;
            if (!ident) { std::shuffle(cells.begin(), cells.end(), rng); cells.resize(w[i]); std::sort(cells.begin(), cells.end()); }
            for (int c = 0; c < w[i]; ++c) hid[(size_t) i * cap + c] = cells[c];
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        up(ids, hid);
        up(steps, hs);
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr_ref = dalloc<float>(sf * n_q);
        float* scr_new = dalloc<float>(sf * n_q);
        const k::QsaAttnPools a = pools_of(mode);
        k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
        k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
        k::native_quantize_q8_1(gated_ref, xq_ref, NH * D, (int) n_q, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
        ck(cudaStreamSynchronize(st), "sync");
        {   // the merge writing the q8_1 rows too
            const size_t nn = (size_t) n_q * NH * D, nb = k::native_q8_1_bytes(NH * D, (int) n_q);
            const auto r0 = down(out_ref, nn), x0 = down(out_fm, nn), g0 = down(gated_ref, nn), g1 = down(gated_fm, nn);
            const auto q0 = down(xq_ref, nb), q1 = down(xq_fm, nb);
            size_t b0 = 0, b1 = 0, b2 = 0;
            for (size_t i = 0; i < nn; ++i) {
                b0 += std::memcmp(&r0[i], &x0[i], 4) != 0;
                b1 += std::memcmp(&g0[i], &g1[i], 4) != 0;
            }
            for (size_t i = 0; i < nb; ++i) b2 += q0[i] != q1[i];
            if (b0 || b1 || b2) ++g_fail;
            std::printf("%-34s merge + q8_1 rows: %s (attn %zu / gated %zu / q8_1 bytes %zu differ)\n", label,
                        b0 || b1 || b2 ? "FAIL" : "bitwise", b0, b1, b2);
        }
        const size_t n = (size_t) n_q * NH * D;
        const auto r = down(out_ref, n), x = down(out_new, n), gr = down(gated_ref, n), gx = down(gated_new, n);
        size_t bad = 0, gbad = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&r[i], &x[i], 4) != 0) { ++bad; maxd = std::max(maxd, (double) std::fabs(r[i] - x[i])); }
            if (std::memcmp(&gr[i], &gx[i], 4) != 0) ++gbad;
        }
        if (bad || gbad) ++g_fail;
        std::printf("%-34s mode %d cap %5d nq %d: %s (attn %zu / gated %zu of %zu differ, max |d| %.3g)\n", label, mode, cap,
                    n_q, bad || gbad ? "FAIL" : "bitwise", bad, gbad, n, maxd);
        if (mode == 5 || mode == 6) {
            const auto hq = down(q, n);
            auto deq = [&](int plane, size_t row, int d) {
                return mode == 6 ? dequant_fp4(plane, row, d) : dequant_q4(plane, row, d);
            };
            double max_ref = 0.0, max_error = 0.0, rel_l2 = 0.0, ref_l2 = 0.0;
            size_t batch_diff = 0;
            for (int i = 0; i < n_q; ++i) {
                const size_t query = (size_t) i * NH * D;
                k::qsa_dec_attn(q + query, a, ids + (size_t) i * cap, steps + (size_t) i * k::kStepCount, w[i],
                                s, scr_new, out_fm, 1, st);
                ck(cudaStreamSynchronize(st), "single query");
                const auto single = down(out_fm, (size_t) NH * D);
                for (size_t j = 0; j < single.size(); ++j)
                    batch_diff += std::memcmp(&single[j], &x[query + j], sizeof(float)) != 0;

                for (int head = 0; head < NH; ++head) {
                    const size_t offset = query + (size_t) head * D;
                    const int kvh = head / (NH / H);
                    std::vector<double> scores;
                    std::vector<size_t> selected;
                    for (int j = 0; j < w[i]; ++j) {
                        const int cell = hid[(size_t) i * cap + j], page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t row = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += hq[offset + d] * deq(0, row, d);
                        scores.push_back(dot / std::sqrt((double) D));
                        selected.push_back(row);
                    }
                    std::vector<double> acc(D);
                    double sum = 0.0;
                    if (!scores.empty()) {
                        const double max_score = *std::max_element(scores.begin(), scores.end());
                        for (size_t j = 0; j < scores.size(); ++j) {
                            const double weight = std::exp(scores[j] - max_score);
                            sum += weight;
                            for (int d = 0; d < D; ++d) acc[d] += weight * deq(1, selected[j], d);
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = sum > 0.0 ? acc[d] / sum : 0.0;
                        const double error = ref - x[offset + d];
                        max_ref = std::max(max_ref, std::fabs(ref));
                        max_error = std::max(max_error, std::fabs(error));
                        ref_l2 += ref * ref;
                        rel_l2 += error * error;
                    }
                }
            }
            const bool ok = batch_diff == 0 && max_error <= 1e-5 * std::max(max_ref, 1e-6);
            if (!ok) ++g_fail;
            std::printf("   %s CPU: max abs %.3g | relative L2 %.3g | solo vs batched %zu differ | %s\n",
                        mode == 6 ? "NVFP4" : "Q4_0", max_error, std::sqrt(rel_l2 / std::max(ref_l2, 1e-30)), batch_diff,
                        ok ? "ok" : "FAIL");
        }
        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            double bytes = 0;
            for (int i = 0; i < n_q; ++i)
                bytes += (double) w[i] * H * (mode == 1 ? (2.0 * D + 2.0 * (D / 64) * 2) :
                         (mode == 5 || mode == 6) ? 2.0 * k::kv_q4_bytes_per_head(D) : 4.0 * D) + 4.0 * w[i];
            float ms_ref = 0, ms_new = 0;
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it) {
                    k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
                    k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
                }
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_ref, e0, e1);
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it)
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_new, e0, e1);
            }
            float ms_fm = 0;
            cudaEventRecord(e0, st);
            for (int it = 0; it < iters; ++it)
                k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms_fm, e0, e1);
            std::printf("   bench: with the q8_1 rows %7.2f us\n", 1e3 * ms_fm / iters);
            const double ur = 1e3 * ms_ref / iters, un = 1e3 * ms_new / iters;
            std::printf("   bench: ref (attn+merge+gate) %7.2f us %6.1f GB/s | new %7.2f us %6.1f GB/s | %.2fx\n", ur,
                        bytes / ur / 1e3, un, bytes / un / 1e3, ur / un);
        }
        cudaFree(ids);
        cudaFree(scr_ref);
        cudaFree(scr_new);
    };
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);
    for (int mode = 1; mode >= 0; --mode) {
        run_case(mode, cap, 1, {1}, false, true, false, "first cell");
        run_case(mode, cap, 3, {63, 64, 65}, false, true, false, "chunk edges");
        run_case(mode, cap, 3, {1250, 1251, 1252}, false, true, true, "prose window (identity)");
        run_case(mode, cap, 2, {cap, cap}, false, false, true, "full selection");
        run_case(mode, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, false, "masked pages");
        run_case(mode, cap, 8, {cap, cap, cap, cap, cap, cap, cap, cap}, false, false, true, "T=8 full");
        run_case(mode, 4096, 1, {4096}, false, true, true, "draft window 4096");
        run_case(mode, 4096, 1, {1250}, false, true, true, "draft window, 1250 cells");
    }
    run_case(5, cap, 1, {1}, false, true, false, "first cell");
    run_case(5, cap, 3, {63, 64, 65}, false, true, true, "chunk edges");
    run_case(5, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, true, "masked pages");
    run_case(5, cap, 8, {cap, cap, cap, cap, cap, cap, cap, cap}, false, false, true, "T=8 full");
    run_case(6, cap, 1, {1}, false, true, false, "first cell");
    run_case(6, cap, 3, {63, 64, 65}, false, true, true, "chunk edges");
    run_case(6, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, true, "masked pages");
    run_case(6, cap, 8, {cap, cap, cap, cap, cap, cap, cap, cap}, false, false, true, "T=8 full");

    // ---- the draft layer's wide window (qsa_dec_attn takes tensor-core chunks of up to 256 cells there, not bitwise):
    // against the reference batch kernel and a double-precision CPU reference
    {
        const auto hkq = down(p.kq, (size_t) rows * D), hvq = down(p.vq, (size_t) rows * D);
        const auto hks = down(p.ks, (size_t) rows * D / 64), hvs = down(p.vs, (size_t) rows * D / 64);
        const auto hq = down(q, (size_t) NH * D);
        auto h2f = [](uint16_t b) { return (double) __half2float(__ushort_as_half(b)); };
        const int cap = 32768;
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr = dalloc<float>(sf);
        int32_t* ids = dalloc<int32_t>(cap);
        std::vector<int32_t> hid(cap);
        const k::QsaAttnPools a = pools_of(1);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        char* flush = nullptr;
        const size_t fn = 256u << 20;
        cudaMalloc(&flush, fn);
        for (int masked = 0; masked < 2; ++masked)
            for (const int w : {32768, 20000, 1250, 257, 64, 63, 1}) {
                std::vector<int32_t> tb = table;
                if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
                up(p.table, tb);
                // the drafter's window: the last w of a longer context, cells ascending
                const int n_kv = std::min(max_cells, w + 777), start = n_kv - w;
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), n_kv - 1, s);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = start + c;
                up(ids, hid);
                up(steps, hs);
                std::vector<float> out[2];
                k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, 1, st);
                ck(cudaStreamSynchronize(st), "sync");
                out[0] = down(out_ref, (size_t) NH * D);
                out[1] = down(out_new, (size_t) NH * D);
                // CPU double reference
                double max_ref = 0, e_old = 0, e_new = 0, e_vs_old = 0;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / 12;
                    std::vector<double> sc;
                    std::vector<int> rowv;
                    for (int c = 0; c < w; ++c) {
                        const int cell = start + c;
                        const int page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t r = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0;
                        for (int d = 0; d < D; ++d)
                            dot += (double) hq[(size_t) h * D + d] * (double) hkq[r * D + d] * h2f(hks[r * (D / 64) + d / 64]);
                        sc.push_back(dot / 16.0);
                        rowv.push_back((int) r);
                    }
                    double mx = -1e300;
                    for (double x : sc) mx = std::max(mx, x);
                    double l = 0;
                    std::vector<double> acc(D, 0.0);
                    for (size_t i = 0; i < sc.size(); ++i) {
                        const double pw = std::exp(sc[i] - mx);
                        l += pw;
                        const size_t r = (size_t) rowv[i];
                        for (int d = 0; d < D; ++d) acc[d] += pw * (double) hvq[r * D + d] * h2f(hvs[r * (D / 64) + d / 64]);
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = l > 0 ? acc[d] / l : 0.0;
                        max_ref = std::max(max_ref, std::fabs(ref));
                        e_old = std::max(e_old, std::fabs(ref - out[0][(size_t) h * D + d]));
                        e_new = std::max(e_new, std::fabs(ref - out[1][(size_t) h * D + d]));
                        e_vs_old = std::max(e_vs_old, (double) std::fabs(out[0][(size_t) h * D + d] - out[1][(size_t) h * D + d]));
                    }
                }
                // the same call again and again: the same bits every time
                size_t unstable = 0;
                for (int rep = 0; rep < 200; ++rep) {
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto again = down(out_ref, (size_t) NH * D);
                    if (std::memcmp(again.data(), out[1].data(), again.size() * 4) != 0) ++unstable;
                }
                if (unstable) std::printf("draft attention w=%d: %zu of 200 repeats differ\n", w, unstable);
                if (unstable) ++g_fail;
                const bool ok = e_new <= 4e-3 * std::max(max_ref, 1e-6);
                if (!ok) ++g_fail;
                std::printf("draft attention w=%5d%s: max|ref| %.3g | reference kernel err %.3g | tensor-core err %.3g (%.2g of max) | new vs old %.3g  %s\n",
                            w, masked ? " masked" : "       ", max_ref, e_old, e_new, e_new / std::max(max_ref, 1e-30), e_vs_old, ok ? "ok" : "FAIL");
            }
        // microbench: one row, window 32768 and 1250, keys warm / flushed
        {
            std::vector<int32_t> tb = table;
            up(p.table, tb);
            for (const int w : {32768, 1250}) {
                const int n_kv = w;
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), n_kv - 1, s);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = c;
                up(ids, hid);
                up(steps, hs);
                for (int on = 0; on < 2; ++on) {
                    for (int cold = 0; cold < 2; ++cold) {
                        double tot = 0;
                        const int it_n = cold ? 50 : iters;
                        auto call = [&] {
                            if (on) k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, 1, st, qfull, gated_new);
                            else {
                                k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                                k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH, D, st);
                            }
                        };
                        if (!cold) cudaEventRecord(e0, st);
                        for (int it = 0; it < it_n; ++it) {
                            if (cold) {
                                cudaMemsetAsync(flush, it, fn, st);
                                cudaEventRecord(e0, st);
                            }
                            call();
                            if (cold) {
                                cudaEventRecord(e1, st);
                                cudaEventSynchronize(e1);
                                float ms = 0;
                                cudaEventElapsedTime(&ms, e0, e1);
                                tot += ms;
                            }
                        }
                        if (!cold) {
                            cudaEventRecord(e1, st);
                            cudaEventSynchronize(e1);
                            float ms = 0;
                            cudaEventElapsedTime(&ms, e0, e1);
                            tot = ms;
                        }
                        std::printf("   bench draft window %5d, %-18s %s: %7.2f us/call\n", w, on ? "tensor cores" : "reference kernel",
                                    cold ? "cold (L2 flushed, event-timed)" : "warm (back to back)      ", tot / it_n * 1000.0);
                    }
                }
            }
        }
        cudaFree(flush);
    }
    {   // microbench: the verify window at long context - 3 rows each selecting cap cells as random 4-cell blocks out of
        // the pools (a block's rows are contiguous), the pools' lines evicted before every call
        up(p.table, table);
        const int n_q = 3, n_kv = max_cells;
        std::vector<int32_t> hs((size_t) n_q * k::kStepCount), hid((size_t) n_q * cap, 0);
        for (int i = 0; i < n_q; ++i) {
            k::qsa_step_fill(hs.data() + i * k::kStepCount, n_kv - 1 - i, s);
            hs[i * k::kStepCount + k::kStepWidth] = cap;
            std::vector<int32_t> blocks(n_kv / 4);
            for (int b = 0; b < (int) blocks.size(); ++b) blocks[b] = b;
            std::shuffle(blocks.begin(), blocks.end(), rng);
            blocks.resize((cap + 3) / 4);
            std::sort(blocks.begin(), blocks.end());
            for (int c = 0; c < cap; ++c) hid[(size_t) i * cap + c] = blocks[c / 4] * 4 + c % 4;
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        up(ids, hid);
        up(steps, hs);
        float* scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cap, s) * n_q);
        const size_t fn = 256u << 20;
        char* flush = dalloc<char>(fn);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int mode = 1; mode >= 0; --mode) {
            const k::QsaAttnPools a = pools_of(mode);
            for (int cold = 0; cold < 2; ++cold) {
                double tot = 0;
                for (int it = 0; it < iters; ++it) {
                    if (cold) cudaMemsetAsync(flush, it, fn, st);
                    cudaEventRecord(e0, st);
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, n_q, st, qfull, gated_new, xq_fm);
                    cudaEventRecord(e1, st);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot += ms;
                }
                std::printf("   bench verify window 3 x %d cells in blocks, mode %d, pools %-6s: %7.2f us/call (chunk + merge)\n", cap,
                            mode, cold ? "cold" : "warm", tot / iters * 1000.0);
            }
        }
    }
    std::printf("%s\n", g_fail ? "qsa_dec_attn_parity: FAIL" : "qsa_dec_attn_parity: OK (bitwise)");
    return g_fail ? 1 : 0;
}
