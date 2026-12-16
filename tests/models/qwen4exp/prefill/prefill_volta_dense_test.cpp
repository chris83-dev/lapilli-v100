// Synthetic SM70 parity test. Run with BASALT_VOLTA_DENSE=1, no pack required.
#include "common.hpp"
#include "volta_dense.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace P = basalt::prefill;
namespace V = P::volta;
namespace M = basalt::models::qwen4exp;
constexpr int N = M::kA3b.embd, D = 4 * N, LR = M::kA3b.lr;

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
void check(cudaError_t e) {
    if (e != cudaSuccess) fail(cudaGetErrorString(e));
}

template<class T> struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(p)); }
    void fill(unsigned seed) {
        std::vector<T> host(n);
        for (auto& a : host) {
            seed = 1664525 * seed + 1013904223;
            const float x = (int(seed >> 8) - 8388608) * 0x1p-22f;
            if constexpr (sizeof(T) == 2) a = std::bit_cast<uint32_t>(x * 0.015625f) >> 16;
            else a = x;
        }
        check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void compare(const char* name, const T* other) const {
        std::vector<T> a(n), b(n);
        check(cudaMemcpy(a.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), other, n * sizeof(T), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), n * sizeof(T))) fail(name);
    }
};

void all_bf16_words() {
    std::vector<uint16_t> bits(65536), expected(bits.size());
    for (unsigned i = 0; i < bits.size(); ++i) {
        const float x = std::bit_cast<float>(i << 16);
        bits[i] = i;
        expected[i] = basalt::kernels::f16_from_f32(std::isfinite(x) ? std::clamp(x, -65504.f, 65504.f) : x);
    }
    Buffer<uint16_t> image(bits.size());
    check(cudaMemcpy(image.p, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice));
    V::convert(image.p, image.p, bits.size(), nullptr);
    check(cudaMemcpy(bits.data(), image.p, bits.size() * 2, cudaMemcpyDeviceToHost));
    if (expected != bits) fail("in-place BF16 to FP16: finite saturation, subnormals, NaNs or infinities");
}

void projections(P::Gemm& gm, int t, const uint16_t* down, const uint16_t* weight) {
    Buffer<float> r(t * D), r2(t * D), w(D), bo(t * N), inj(4 * t), rs(t * 4), rs2(t * 4);
    Buffer<uint16_t> bf(t * D), image(t * D), expected(t * D);
    r.fill(19); w.fill(21); bo.fill(23); inj.fill(25);
    check(cudaMemcpy(r2.p, r.p, t * D * sizeof(float), cudaMemcpyDeviceToDevice));
    P::gr_write_norm_rs(r.p, bo.p, inj.p, 4, w.p, 1e-6f, rs.p, bf.p, t, nullptr);
    V::norm(r2.p, bo.p, inj.p, w.p, 1e-6f, rs2.p, image.p, t, nullptr);
    V::convert(bf.p, expected.p, t * D, nullptr);
    r.compare("residual", r2.p); rs.compare("norm scales", rs2.p); expected.compare("norm image", image.p);

    Buffer<float> lo(t * LR), lo2(t * LR), gates(t * D), out(t * N), out2(t * N);
    Buffer<uint16_t> low(t * LR), low2(t * LR), b(t * N), b2(t * N), h(t * N), h2(t * N);
    gm.bf16_w(bf.p, down, lo.p, t, LR, D);
    V::project(gm, image.p, down, lo2.p, t, LR, D);
    lo.compare("down including partial row block", lo2.p);
    P::gr_silu(lo.p, low.p, t, nullptr);
    V::silu(lo2.p, low2.p, t, nullptr);
    V::convert(low.p, expected.p, t * LR, nullptr);
    low2.compare("SiLU", expected.p);

    // bo becomes the second, BF16-rounded FP16 image until the output projection.
    auto* mixed = reinterpret_cast<uint16_t*>(bo.p);
    gates.fill(27);
    P::gr_mix_r(r.p, rs.p, w.p, gates.p, out.p, b.p, t, nullptr, h.p);
    V::mix(r2.p, rs2.p, w.p, gates.p, out2.p, b2.p, h2.p, mixed, t, nullptr);
    out.compare("collapse", out2.p); b.compare("BF16", b2.p); h.compare("native half", h2.p);
    V::prepare(out.p, expected.p, t * N, nullptr);
    check(cudaMemcpy(h.p, mixed, t * N * 2, cudaMemcpyDeviceToDevice));
    h.compare("PLE preparation vs fused collapse", expected.p);

    basalt::core::WeightRef router;
    router.kind = basalt::core::WeightKind::Bf16InF32;
    router.ne0 = N; router.ne1 = 256; router.data = weight;
    Buffer<float> logits(t * 256), logits2(t * 256);
    std::string err;
    auto compare_router = [&] {
        gm.bf16_w(b2.p, weight, logits.p, t, 256, N);
        if (!P::detail::bf16_proj(gm, &router, b2.p, logits2.p, t, "router", err)) fail(err.c_str());
        logits.compare("router after scratch reuse", logits2.p);
    };
    {
        V::MixedImage borrowed(gm, b2.p, mixed, t);
        compare_router();
    }
    // The next half reuses the same address with different rows. A leaked
    // image binding would multiply the block output instead of the new input.
    b2.fill(29); bo.fill(31);
    compare_router();
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    for (int dev = 0; dev < count; ++dev) {
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, dev));
        if (p.major != 7 || p.minor != 0) return 77;
    }
    M::active_shape_index_ref() = M::kA3bShape;
    if (!V::enabled()) fail("requires BASALT_VOLTA_DENSE=1 and Volta BF16 images");
    P::detail::g_dims = P::detail::Dims(M::kA3b);
    all_bf16_words();
    Buffer<uint16_t> down(D * LR), router(N * 256);
    P::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, D * LR, err)) fail(err.c_str());
    down.fill(11); router.fill(13);
    const auto* hc8 = static_cast<const uint16_t*>(basalt::kernels::hc8_adopt(down.p, LR, D));
    if (!hc8) fail("HC8 weight preparation");
    projections(gm, 33, hc8, router.p);
    projections(gm, 1025, down.p, router.p);
    std::puts("A3B Volta dense parity passed");
}
