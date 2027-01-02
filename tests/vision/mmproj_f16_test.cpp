// (Lapilli) A projector stored in F16 (llama.cpp publishes one beside the BF16 file), read by a model that asks for BF16 matrices
// and F32 vectors: the same values as from the BF16 file, and a tensor of the wrong size or type refused as before.
//
//   vision_mmproj_f16_test
#include "basalt/artifact/dequant.hpp"
#include "basalt/vision/mmproj.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::vision::Mmproj;
using basalt::vision::TensorRef;

namespace {

int g_fail = 0;

void check(const std::string& what, bool ok) {
    std::printf("%-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    g_fail += !ok;
}

struct Gguf {
    std::string kv, infos, data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void text(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void f32s(const char* k, const std::vector<float>& v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, uint32_t type, const void* p, size_t elems, size_t esz) {
        str(infos, name); put<uint32_t>(infos, 1); put<uint64_t>(infos, elems); put(infos, type); put<uint64_t>(infos, data.size());
        data.append((const char*) p, elems * esz);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    bool write(const char* path) const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        h += data;
        std::FILE* f = std::fopen(path, "wb");
        if (!f) return false;
        const bool ok = std::fwrite(h.data(), 1, h.size(), f) == h.size();
        return std::fclose(f) == 0 && ok;
    }
};

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
/// The BF16 nearest to f, the even one of two as near.
uint16_t to_bf16(float f) {
    const uint32_t u = bits(f), low = u & 0xFFFFu, up = u >> 16;
    return (uint16_t) (low > 0x8000u || (low == 0x8000u && (up & 1u)) ? up + 1 : up);
}

constexpr int kEmbd = 64, kFfn = 128, kProj = 32;
const char* const kF16 = "vision_mmproj_f16_test.f16.gguf";
const char* const kBf16 = "vision_mmproj_f16_test.bf16.gguf";

void header(Gguf& g) {
    g.text("general.architecture", "clip");
    g.text("clip.projector_type", "deepseek41v");
    g.u32("clip.vision.image_size", 1024); g.u32("clip.vision.patch_size", 14); g.u32("clip.vision.embedding_length", kEmbd);
    g.u32("clip.vision.feed_forward_length", kFfn); g.u32("clip.vision.block_count", 1);
    g.u32("clip.vision.attention.head_count", 4); g.u32("clip.vision.projection_dim", kProj);
    g.u32("clip.vision.spatial_merge_size", 3);
    g.f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f}); g.f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
}

}  // namespace

int main() {
    // every F16 bit pattern once, NaN and the infinities included, as a matrix; a bias in F32 in both files
    std::vector<uint16_t> all(1u << 16), as_bf16(all.size());
    std::vector<float> as_f32(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
        all[i] = (uint16_t) i;
        as_f32[i] = basalt::fp16_to_fp32((uint16_t) i);
        as_bf16[i] = to_bf16(as_f32[i]);
    }
    std::vector<float> bias(kProj);
    for (int i = 0; i < kProj; ++i) bias[(size_t) i] = 0.1f * (float) i;
    // and a model's own weights: BF16 values that llama.cpp wrote as F16, each of them exact there
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> mant(0, 127), expo(127 - 14, 127 + 15), sign(0, 1);
    std::vector<uint16_t> own(4096), own_f16(own.size());
    for (size_t i = 0; i < own.size(); ++i) {
        const int s = sign(rng), e = expo(rng), m = mant(rng);
        own[i] = (uint16_t) (s << 15 | e << 7 | m);
        own_f16[i] = (uint16_t) (s << 15 | (e - 127 + 15) << 10 | m << 3);
    }
    Gguf f, b;
    header(f); header(b);
    f.tensor("mm.1.weight", 1, all.data(), all.size(), 2);
    b.tensor("mm.1.weight", 30, as_bf16.data(), as_bf16.size(), 2);
    f.tensor("mm.2.weight", 1, own_f16.data(), own_f16.size(), 2);
    b.tensor("mm.2.weight", 30, own.data(), own.size(), 2);
    f.tensor("mm.2.bias", 0, bias.data(), bias.size(), 4);
    b.tensor("mm.2.bias", 0, bias.data(), bias.size(), 4);
    if (!f.write(kF16) || !b.write(kBf16)) { std::printf("cannot write the two files here\n"); return 2; }
    std::string err;
    {
        Mmproj mf, mb;
        check("the F16 projector opens: " + err, mf.open(basalt::core::FileRange(kF16), err, "deepseek41v"));
        check("the BF16 projector opens: " + err, mb.open(basalt::core::FileRange(kBf16), err, "deepseek41v"));
        for (const char* n : {"mm.1.weight", "mm.2.weight"}) {
            const int64_t elems = n[3] == '1' ? (int64_t) all.size() : (int64_t) own.size();
            const TensorRef *x = mf.need(n, 30, elems, err), *y = mb.need(n, 30, elems, err);
            check(std::string(n) + ": asked as BF16, the BF16 file's own bits",
                  x && y && x->type == 30 && x->bytes == y->bytes && x->elems() == elems && std::memcmp(x->data, y->data, y->bytes) == 0);
            check(std::string(n) + ": asked again, the same copy", x && mf.need(n, 30, elems, err) == x);
        }
        const TensorRef* w = mf.need("mm.1.weight", 0, (int64_t) all.size(), err);
        check("asked as F32, every F16 value exactly",
              w && w->type == 0 && w->bytes == all.size() * 4 && std::memcmp(w->data, as_f32.data(), w->bytes) == 0);
        const TensorRef* raw = mf.need("mm.1.weight", 1, (int64_t) all.size(), err);
        check("asked as F16, the file's own bytes", raw && raw == mf.find("mm.1.weight") && std::memcmp(raw->data, all.data(), raw->bytes) == 0);
        const TensorRef* v = mf.need("mm.2.bias", 0, kProj, err);
        check("an F32 vector is the file's own", v && v == mf.find("mm.2.bias"));
        err.clear();
        check("the wrong size is refused", !mf.need("mm.1.weight", 30, 7, err) && err == "tensor mm.1.weight has an unexpected type or size");
        err.clear();
        check("F32 is not read as BF16", !mf.need("mm.2.bias", 30, kProj, err) && err == "tensor mm.2.bias has an unexpected type or size");
        err.clear();
        check("nor BF16 as F32", !mb.need("mm.1.weight", 0, (int64_t) all.size(), err) && err == "tensor mm.1.weight has an unexpected type or size");
        err.clear();
        check("a missing tensor is named", !mf.need("mm.3.weight", 30, 7, err) && err == "the projector has no tensor mm.3.weight");
        mf.release();
        check("once released, no tensor is left", mf.find("mm.1.weight") == nullptr);
        // the same reader on another file of the same names: nothing of the first one is given again
        std::reverse(own.begin(), own.end());
        std::reverse(own_f16.begin(), own_f16.end());
        Gguf g;
        header(g);
        g.tensor("mm.2.weight", 1, own_f16.data(), own_f16.size(), 2);
        const bool again = g.write(kF16) && mf.open(basalt::core::FileRange(kF16), err, "deepseek41v");
        const TensorRef* z = again ? mf.need("mm.2.weight", 30, (int64_t) own.size(), err) : nullptr;
        check("opened on another file, that file's values", z && std::memcmp(z->data, own.data(), z->bytes) == 0);
    }
    std::remove(kF16);
    std::remove(kBf16);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
