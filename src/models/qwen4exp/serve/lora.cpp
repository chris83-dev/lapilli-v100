// src/models/qwen4exp/serve/lora.cpp - (Lapilli) the head's adapters: the tables' placement, the engine's hooks the
// served model forwards to (lora_book.hpp), and the rows' mixes the verify windows stage per window.
#include "engine.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

namespace basalt::models::qwen4exp::serve {

namespace L = basalt::kernels::lora;

namespace {

uint64_t round256(uint64_t b) { return (b + 255) / 256 * 256; }

}  // namespace

HeadLora::~HeadLora() {
    for (Placed& p : at_)
        if (p.buf != nullptr) cudaFree(p.buf);
}

bool HeadLora::load(int n, const basalt::lora::Fitted& f, std::string& err) {
    if (n < 0 || n >= L::kAdapters || placed(n)) {
        err = "lora: adapter " + std::to_string(n) + " cannot be placed there";
        return false;
    }
    if (f.tables.size() != 1 || f.tables[0].site != "output.weight") {
        err = "lora: qwen4exp applies adapters to the head alone";
        return false;
    }
    const basalt::lora::Table& t = f.tables[0];
    if (t.k % 8 != 0 || t.rank < 1) {   // the kernels read inputs eight at a time (kernels/lora.hpp)
        err = "lora: output.weight reads " + std::to_string(t.k) + " values, which the LoRA kernels cannot take (a multiple of 8)";
        return false;
    }
    basalt::lora::Packed pk;
    if (!basalt::lora::pack(t, 1.0, pk, err)) return false;   // the head's own scale is applied by its kernels
    const uint64_t r8 = (uint64_t) (t.rank + 7) / 8 * 8;
    const uint64_t a_bytes = round256(2 * r8 * (uint64_t) t.k), ab = a_bytes + round256(2 * (uint64_t) t.n * r8);
    std::vector<uint8_t> image((size_t) ab, 0);
    for (int64_t i = 0; i < t.rank; ++i)   // A: the rank's rows, the padding left at zero
        std::copy_n(pk.a.begin() + (size_t) i * (size_t) t.k, (size_t) t.k,
                    reinterpret_cast<uint16_t*>(image.data()) + (size_t) i * (size_t) t.k);
    uint16_t* b = reinterpret_cast<uint16_t*>(image.data()) + (size_t) (a_bytes / 2);
    for (int64_t i = 0; i < t.n; ++i)   // B: each of the vocabulary's rows, its columns padded to the padded rank
        std::copy_n(pk.b.begin() + (size_t) i * (size_t) t.rank, (size_t) t.rank, b + (size_t) i * (size_t) r8);
    void* buf = nullptr;
    if (cudaMalloc(&buf, (size_t) ab) != cudaSuccess) {
        (void) cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t mib = (ab + (1ull << 20) - 1) >> 20;   // the room kept is counted by the server, beside the others
        err = "lora: the adapter needs " + std::to_string(mib) + " MiB on the card, " + std::to_string(free_b >> 20) +
              " are free: start with a larger --lora-vram-mib";
        return false;
    }
    if (cudaMemcpy(buf, image.data(), image.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(buf);
        err = "lora: the adapter's tables did not reach the card";
        return false;
    }
    Placed p;
    p.on = true;
    p.buf = buf;
    p.a = reinterpret_cast<const uint16_t*>(buf);
    p.b = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(buf) + a_bytes);
    p.rank = (int) r8;
    p.unscale = pk.unscale;
    at_[(size_t) n] = p;
    rebuild();
    return true;
}

bool HeadLora::drop(int n, std::string& err) {
    if (!placed(n)) {
        err = "lora: no adapter " + std::to_string(n);
        return false;
    }
    cudaDeviceSynchronize();   // between requests: whatever read its tables is done
    cudaFree(at_[(size_t) n].buf);
    at_[(size_t) n] = Placed{};
    rebuild();
    return true;
}

void HeadLora::rebuild() {
    view_ = basalt::core::HeadLoraTables{};
    for (int a = 0; a < L::kAdapters; ++a) {
        const Placed& p = at_[(size_t) a];
        if (!p.on) continue;
        const int i = view_.n++;
        view_.id[i] = a;
        view_.a[i] = p.a;
        view_.rank[i] = p.rank;
        view_.b[i] = p.b;
        view_.unscale[i] = p.unscale;
        view_.hr = std::max(view_.hr, p.rank);
    }
}

// ================================ the engine's side ================================

basalt::model::Result Engine::lora_load(int number, const basalt::lora::Fitted& fitted, uint64_t fingerprint) {
    (void) fingerprint;   // the server keys the conversations by it; the tables are what the engine needs
    const basalt::core::OnDevice on(last_st != nullptr ? last_st->dev : 0);   // where the head runs
    std::string err;
    if (!head_lora_.load(number, fitted, err)) return {basalt::model::Status::Refused, err};
    if (!lora_attach(&err)) {   // a window's scratch has no room: the placement goes back, nothing is half-placed
        std::string e2, e3;
        (void) head_lora_.drop(number, e2);
        (void) lora_attach(&e3);   // the verifiers that took the tables run without them again
        return {basalt::model::Status::Refused, err};
    }
    basalt::log::info("basalt lora", "adapter %d on the head", number);
    return {};
}

basalt::model::Result Engine::lora_drop(int number) {
    const basalt::core::OnDevice on(last_st != nullptr ? last_st->dev : 0);
    std::string err;
    if (!head_lora_.drop(number, err)) return {basalt::model::Status::Error, err};
    std::string aerr;
    if (!lora_attach(&aerr)) return {basalt::model::Status::Error, aerr};
    return {};
}

// The windows run with the view as it is now; the graphs captured with the tables before go (their heads read them).
bool Engine::lora_attach(std::string* err) {
    const basalt::core::HeadLoraTables* t = head_lora_.any() ? &head_lora_.view() : nullptr;
    for (basalt::core::Verifier* v : head_vers_) {
        std::string e;
        if (!v->set_lora(t, [this](L::Mix* rows, int T, const int32_t* slots, const int* lens, int S) {
                lora_rows(rows, T, slots, lens, S);
            }, e)) {
            if (err != nullptr) *err = e;
            return false;
        }
        v->invalidate_window_graphs();
    }
    return true;
}

// A window's rows' mixes: a solo window's rows all take the bound slot's, a batch window's each segment its slot's.
void Engine::lora_rows(L::Mix* rows, int T, const int32_t* slots, const int* lens, int S) {
    const L::Mix none = [] {
        L::Mix m{};
        for (int s = 0; s < L::kMixed; ++s) m.who[s] = -1;
        return m;
    }();
    const auto mix = [this, &none](int b) -> const L::Mix* {
        return b >= 0 && (size_t) b < slot_mix_.size() ? &slot_mix_[(size_t) b] : &none;
    };
    if (slots == nullptr) {
        const L::Mix* m = mix(solo_b_ >= 0 ? solo_b_ : 0);
        for (int t = 0; t < T; ++t) rows[t] = *m;
        return;
    }
    for (int r0 = 0, sg = 0; sg < S; r0 += lens != nullptr ? lens[sg] : 1, ++sg) {
        const L::Mix* m = mix(slots[sg]);
        const int n = lens != nullptr ? lens[sg] : 1;
        for (int j = 0; j < n; ++j) rows[r0 + j] = *m;
    }
}

}  // namespace basalt::models::qwen4exp::serve