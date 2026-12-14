#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include <exception>
#include <string>

namespace basalt::prefill {
using namespace detail;

float* Prefill::hand_buffer(int b) const { return b == 0 || b == 1 ? impl_->hand[b] : nullptr; }

int64_t Prefill::hand_rows() const { return impl_->hand[0] != nullptr && impl_->hand[1] != nullptr ? impl_->hand_rows : 0; }

bool Prefill::reserve_hand_off(int64_t rows, std::string& err) {
    Impl& m = *impl_;
    if (m.hand[0] != nullptr && m.hand[1] != nullptr && m.hand_rows >= rows) return true;
    for (int b = 0; b < 2; ++b) {
        if (m.hand[b] != nullptr) cudaFreeHost(m.hand[b]);
        m.hand[b] = nullptr;
    }
    m.hand_rows = 0;
    for (int b = 0; b < 2; ++b)
        if (core::host_alloc((void**) &m.hand[b], (size_t) rows * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    m.hand_rows = rows;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}
void Prefill::wait_pipeline() {
    if (next_run_.valid()) {
        try { (void) next_run_.get(); } catch (...) {}
    }
    if (next_ != nullptr) next_->wait_pipeline();
}


void Prefill::release_peer_handoffs() {
    Impl& m = *impl_;
    {
        const core::OnDevice on(m.device);
        for (float*& p : m.hand_peer) { if (p) cudaFree(p); p = nullptr; }
    }
    m.hand_peer_tried = false;
    hand_in_peer_ = nullptr;
    if (next_ != nullptr) next_->release_peer_handoffs();
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    // Drain and release on exceptions too, after every successor has stopped using its input.
    const int exceptions = std::uncaught_exceptions();
    const auto cleanup = [exceptions](Prefill* self) {
        if (std::uncaught_exceptions() > exceptions) {
            self->impl_->warm.stop.store(true, std::memory_order_release);
            self->impl_->warm.pending = false;
            if (self->impl_->warm.fut.valid()) self->impl_->warm.fut.wait();
        }
        self->wait_pipeline();
        self->release_peer_handoffs();
    };
    std::unique_ptr<Prefill, decltype(cleanup)> hand_guard(this, cleanup);
    const bool body_ok = run_impl(tokens, n, pos0, err);
    // the tokens the warm-up reads belong to this request: wait for it once the run that reads them is over
    impl_->warm.pending = false;
    const bool stop_warm = !body_ok || (should_stop && should_stop());
    if (impl_->warm.fut.valid() && (stop_warm || pos0 + n >= impl_->warm.to)) {
        if (stop_warm) impl_->warm.stop.store(true, std::memory_order_release);
        impl_->warm.fut.wait();
    }

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
