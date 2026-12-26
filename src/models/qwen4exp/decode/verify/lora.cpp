// src/models/qwen4exp/decode/verify/lora.cpp - (Lapilli) the head's adapters: their tables placed between requests, the
// window rows' mixes staged per window, and the window graphs recaptured when the tables change.
#include "common.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace basalt::core {
namespace L = basalt::kernels::lora;

// The pinned staging's slots: a window's mix copy is queued on the window's stream behind the window before it, and the
// host fills the next slot meanwhile (the same rule as the other staged tables).
static constexpr int kLoraRing = 4;

bool Verifier::set_lora(const HeadLoraTables* tables,
                        std::function<void(L::Mix* rows, int T, const int32_t* slots, const int* lens, int S)> rows,
                        std::string& err) {
    // The scratch is had here, between requests: the first window after this captures the head with these pointers in it
    if (tables != nullptr && lora_mix_d_ == nullptr) {
        const OnDevice on_device(device_);
        if (cudaMalloc((void**) &lora_mix_d_, (size_t) basalt::kernels::kVerifyMaxT * sizeof(L::Mix)) != cudaSuccess ||
            cudaMallocHost((void**) &lora_ring_, (size_t) kLoraRing * (size_t) basalt::kernels::kVerifyMaxT * sizeof(L::Mix)) != cudaSuccess ||
            cudaMalloc((void**) &lora_h_, (size_t) std::max(max_t_, 1) * L::kMixed * (size_t) std::max(tables->hr, 8) *
                                     sizeof(float)) !=
            cudaSuccess) {
            (void) cudaGetLastError();
            cudaFree(lora_mix_d_);
            cudaFreeHost(lora_ring_);
            cudaFree(lora_h_);
            lora_mix_d_ = nullptr;
            lora_ring_ = nullptr;
            lora_h_ = nullptr;
            err = "lora: no room for the head's adapters' mixes and scratch";
            return false;
        }
    }
    lora_tables_ = tables;
    lora_rows_ = std::move(rows);
    return true;
}

bool Verifier::stage_lora(int T, const int32_t* slots, const int* lens, int S, std::string& err) {
    if (lora_tables_ == nullptr) return true;
    L::Mix* ring = lora_ring_ + (size_t) lora_slot_ * basalt::kernels::kVerifyMaxT;
    lora_slot_ = (lora_slot_ + 1) % kLoraRing;
    for (int t = 0; t < basalt::kernels::kVerifyMaxT; ++t) {   // every row without an adapter until the provider says otherwise
        ring[t].who[0] = -1;
        for (int s = 1; s < L::kMixed; ++s) ring[t].who[s] = -1;
        for (int s = 0; s < L::kMixed; ++s) ring[t].scale[s] = 0.0f;
    }
    if (lora_rows_) lora_rows_(ring, T, slots, lens, S);
    if (cudaMemcpyAsync(lora_mix_d_, ring, (size_t) basalt::kernels::kVerifyMaxT * sizeof(L::Mix), cudaMemcpyHostToDevice,
                        cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora: the head's adapters' mixes did not reach the card";
        return false;
    }
    return true;
}

void Verifier::invalidate_window_graphs() {
    // Between requests: whatever read a graph or its tables is done before the tables go
    (void) cudaDeviceSynchronize();
    for (int T = 0; T < 9; ++T) {   // the solo window graphs, by row count (a solo window holds at most 8 rows)
        if (exec_[T] != nullptr) cudaGraphExecDestroy(exec_[T]);
        if (exec_nr_[T] != nullptr) cudaGraphExecDestroy(exec_nr_[T]);
        exec_[T] = exec_nr_[T] = nullptr;
        stale_[T] = stale_nr_[T] = false;
    }
    for (auto& kv : solo_sets_) {
        SoloGraphs& sg = kv.second;
        for (int T = 0; T < 9; ++T) {
            if (sg.exec[T] != nullptr) cudaGraphExecDestroy(sg.exec[T]);
            if (sg.exec_nr[T] != nullptr) cudaGraphExecDestroy(sg.exec_nr[T]);
            sg.exec[T] = sg.exec_nr[T] = nullptr;
        }
    }
    for (auto& kv : exec_bm_)
        if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    bm_used_.clear();
}

}  // namespace basalt::core