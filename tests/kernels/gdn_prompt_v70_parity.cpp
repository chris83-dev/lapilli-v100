// tests/kernels/gdn_prompt_v70_parity.cpp - (Lapilli, V100) a prompt chunk's gated delta net on a V100 (gdn_prompt_v70.cu) against the same
// mathematics token by token in double precision on the CPU: the output before and after the closing norm and the state, for a head of
// each kind, 48, 32 and 16 value heads, chunks of 1 to 1,281 tokens and chunks cut in two or more at odd places; the convolution's history
// bitwise; nothing read past the rows (they are NaN there) nor written past a buffer; and the chunk's time.
// Exit 77 without a GPU or on a card that does not run these kernels, 1 on a difference.
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
constexpr int S = 128, HK = 16, BLOCK = 16;
constexpr size_t kGuard = 4096;   // bytes after each buffer that nobody may touch
constexpr double kEps = 1e-6;
// the relative RMS difference a head may show: keys and queries are FP16 in the kernels (eleven bits)
constexpr double kClose = 2e-3;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
// a device buffer of n values and its guard, all bytes 0xFF (a NaN) until written
template <typename T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        ck(cudaMalloc((void**) &p, bytes() + kGuard), "cudaMalloc");
        ck(cudaMemset(p, 0xFF, bytes() + kGuard), "memset");
    }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) { set(h); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    size_t bytes() const { return n * sizeof(T); }
    void set(const std::vector<T>& h) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, bytes(), cudaMemcpyDeviceToHost), "copy");
        return h;
    }
    bool guarded() const {
        std::vector<unsigned char> h(kGuard);
        ck(cudaMemcpy(h.data(), (const char*) p + bytes(), kGuard, cudaMemcpyDeviceToHost), "copy");
        return std::all_of(h.begin(), h.end(), [](unsigned char c) { return c == 0xFF; });
    }
};

struct Inputs {   // of a chunk of T tokens, channels C, value heads HV
    int HV;
    size_t T, C;
    std::vector<float> qkv, taps, history, gate, beta, z, gamma, state;
};
struct Head {
    std::vector<double> y, yn, state;   // [T][S], [T][S], [S][S]
};
double convolved(const Inputs& in, size_t t, size_t c) {
    double v = 0;
    for (int i = 0; i < 4; ++i) {
        const int64_t at = (int64_t) t - 3 + i;
        v += (double) in.taps[c * 4 + i] * (at >= 0 ? in.qkv[(size_t) at * in.C + c] : in.history[c * 3 + (size_t) (at + 3)]);
    }
    return v / (1.0 + std::exp(-v));
}
Head reference(const Inputs& in, int head) {
    const int qh = head % HK;
    const size_t VD = (size_t) in.HV * S;
    Head r{std::vector<double>(in.T * S), std::vector<double>(in.T * S), std::vector<double>((size_t) S * S)};
    for (int a = 0; a < S; ++a)
        for (int b = 0; b < S; ++b) r.state[(size_t) a * S + b] = in.state[(size_t) a * VD + (size_t) head * S + b];
    std::vector<double> q(S), key(S), v(S), delta(S);
    for (size_t t = 0; t < in.T; ++t) {
        double qq = kEps, kk = kEps;
        for (int i = 0; i < S; ++i) {
            q[i] = convolved(in, t, (size_t) qh * S + i);
            key[i] = convolved(in, t, (size_t) (HK + qh) * S + i);
            v[i] = convolved(in, t, (size_t) (2 * HK + head) * S + i);
            qq += q[i] * q[i], kk += key[i] * key[i];
        }
        const double g = std::exp((double) in.gate[t * in.HV + head]), b = in.beta[t * in.HV + head];
        for (int i = 0; i < S; ++i) q[i] /= std::sqrt(qq), key[i] /= std::sqrt(kk);
        for (int j = 0; j < S; ++j) delta[j] = v[j];
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j) delta[j] -= key[i] * (r.state[(size_t) i * S + j] *= g);
        double* const y = &r.y[t * S];
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j) y[j] += q[i] * (r.state[(size_t) i * S + j] += key[i] * b * delta[j]);
        double ss = 0;
        for (int j = 0; j < S; ++j) y[j] /= std::sqrt((double) S), ss += y[j] * y[j];
        for (int j = 0; j < S; ++j) {
            const double z = in.z[t * VD + (size_t) head * S + j];
            r.yn[t * S + j] = y[j] / std::sqrt(ss / S + kEps) * in.gamma[j] * z / (1.0 + std::exp(-z));
        }
    }
    return r;
}
// the relative RMS difference of rows [n][S] of one head, `stride` values apart on the card's side
double apart(const std::vector<float>& x, size_t at, size_t stride, const std::vector<double>& r) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const double v = x[at + i / S * stride + i % S];
        if (!std::isfinite(v)) return INFINITY;
        d2 += (v - r[i]) * (v - r[i]), r2 += r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-300));
}
}  // namespace

int main() {
    int devices = 0, major = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "attribute");
    if (major >= 8) {
        std::printf("this card runs gdn_prompt.cu's kernels: skipped\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    const auto noise = [&](size_t n, float scale) {
        std::vector<float> h(n);
        for (auto& v : h) v = scale * normal(rng);
        return h;
    };
    const auto uniform = [&](size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (auto& v : h) v = lo + (hi - lo) * (float) (rng() >> 8) / 16777216.0f;
        return h;
    };
    const std::vector<std::vector<int>> cases = {{1}, {3}, {15}, {16}, {17}, {300}, {1281}, {1, 1, 1, 14}, {151, 149}, {2, 1279},
                                                {4099}};   // past the 2,048 tokens upstream's kernels take at a time: the work buffer holds them all here
    int fails = 0;
    if (!k::gdn_prompt_supported(S, HK, 16, 4) || k::gdn_prompt_supported(S, 8, 16, 4)) {
        std::fprintf(stderr, "V100 GDN geometry support is incorrect\n");
        ++fails;
    }
    for (const int HV : {48, 32, 16}) {
        for (const std::vector<int>& parts : cases) {
            size_t T = 0, widest = 0;
            for (const int n : parts) T += n, widest = std::max<size_t>(widest, n);
            const size_t C = (size_t) (2 * HK + HV) * S, VD = (size_t) HV * S;
            const Inputs in{HV, T, C, noise(T * C, 1.0f), noise(C * 4, 0.5f), noise(C * 3, 1.0f), uniform(T * HV, -0.52f, -0.02f),
                            uniform(T * HV, 0.f, 1.f), noise(T * VD, 1.0f), uniform(S, 0.5f, 1.5f), noise(S * VD, 0.1f)};
            Buffer<float> qkv((T + BLOCK) * C), hist(in.history), st(in.state), y(T * VD), yn(T * VD);
            qkv.set(in.qkv);   // NaN in the rows of the block after the chunk
            const Buffer<float> taps(in.taps), gate(in.gate), beta(in.beta), z(in.z), gamma(in.gamma);
            Buffer<uint16_t> y16(T * VD);
            Buffer<uint8_t> work(k::gdn_work_bytes((int64_t) widest, HV));
            const auto run = [&] {
                size_t at = 0;
                for (const int n : parts) {
                    k::gdn_recurrence(st.p, hist.p, qkv.p + at * C, taps.p, gate.p + at * HV, beta.p + at * HV, z.p + at * VD, gamma.p, (float) kEps,
                                      work.p, y.p + at * VD, y16.p + at * VD, n, nullptr, k::GdnGate::Silu, yn.p + at * VD, nullptr, nullptr, HV);
                    at += n;
                }
            };
            run();
            ck(cudaDeviceSynchronize(), "sync");
            const std::vector<float> yh = y.get(), ynh = yn.get(), sh = st.get(), hh = hist.get();
            const std::vector<uint16_t> y16h = y16.get();
            double worst = 0;
            for (const int head : {0, 5, (HK + 5) % HV, HV - 1}) {
                const Head r = reference(in, head);
                worst = std::max({worst, apart(yh, (size_t) head * S, VD, r.y), apart(ynh, (size_t) head * S, VD, r.yn), apart(sh, (size_t) head * S, VD, r.state)});
            }
            bool history = true, written = true;
            for (size_t c = 0; c < C; ++c)
                for (int i = 0; i < 3; ++i) {
                    const int64_t t = (int64_t) T - 3 + i;
                    const float want = t >= 0 ? in.qkv[(size_t) t * C + c] : in.history[c * 3 + (size_t) (t + 3)];
                    history = history && std::memcmp(&want, &hh[c * 3 + i], 4) == 0;
                }
            for (const uint16_t v : y16h) written = written && (v & 0x7C00) != 0x7C00;
            const bool kept = y.guarded() && yn.guarded() && y16.guarded() && work.guarded() && st.guarded() && hist.guarded();
            std::string name;
            for (const int n : parts) name += (name.empty() ? "" : " + ") + std::to_string(n);
            const bool ok = worst <= kClose && history && written && kept;
            std::printf("%d value heads, %s tokens: %.1e from double%s%s%s%s", HV, name.c_str(), worst, worst <= kClose ? "" : ", TOO FAR",
                        history ? "" : ", the history DIFFERS", written ? "" : ", FP16 rows NOT FINITE", kept ? "" : ", WRITTEN PAST A BUFFER");
            fails += !ok;
            if (parts.size() == 1) {
                std::vector<float> ms;
                for (int i = 0; i < 9; ++i) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0), cudaEventCreate(&e1);
                    cudaEventRecord(e0);
                    run();
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float t = 0;
                    cudaEventElapsedTime(&t, e0, e1);
                    cudaEventDestroy(e0), cudaEventDestroy(e1);
                    ms.push_back(t);
                }
                std::sort(ms.begin(), ms.end());
                std::printf("; %.3f ms", ms[ms.size() / 2]);
            }
            std::printf("\n");
        }
    }
    std::printf("%s\n", fails ? "FAILED" : "all within bounds");
    return fails ? 1 : 0;
}
