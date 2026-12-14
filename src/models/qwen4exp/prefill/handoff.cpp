#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
#include <future>

namespace basalt::prefill {
using namespace detail;

int Prefill::Run::Chunk::finish() {
    if (!ple_land()) return -1;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
    if (issuer.joinable()) {
        issuer.join();
        owner.stats_.ms_experts_host += iss_ms;
        owner.stats_.experts_streamed += iss_streamed;
        owner.stats_.experts_dma += iss_dma;
    }
    owner.stats_.tokens += T;
    core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
    if (owner.next_ != nullptr && owner.keep_last_ && c0 + T >= n) return 0;   // kept: its later layers run on this card next
    if (owner.next_ != nullptr && owner.keep_last_ && owner.keep_here && owner.keep_here(p0 + T)) return 1;   // kept, and the run ends with it
    if (owner.next_ != nullptr) {
        if (T > m.hand_rows || m.hand[owner.hand_buf_] == nullptr) {
            err = "prefill: the layer split's hand-off buffers are too small for the chunk";
            return -1;
        }
        // Each edge owns two device slots. Keep the pinned slots for the MTP relay and
        // for fallback; only the chunk-sized prefix needs device storage.
        if (!m.hand_peer_tried) {
            m.hand_peer_tried = true;
            const char* opt = std::getenv("BASALT_SPLIT_PEER_HANDOFF");
            int count = 0, can = 0;
            const int dst = owner.next_->impl_->device;
            bool requested = opt && std::strcmp(opt, "1") == 0 && dst >= 0 && dst != m.device;
            if (requested && cudaGetDeviceCount(&count) != cudaSuccess) {
                (void) cudaGetLastError();
                requested = false;
            }
            if (requested && !core::peer_access_off(count)) {
                if (cudaDeviceCanAccessPeer(&can, dst, m.device) != cudaSuccess) {
                    (void) cudaGetLastError();
                    can = 0;
                }
                if (can) {
                    const core::OnDevice on_dst(dst);
                    const cudaError_t enabled = cudaDeviceEnablePeerAccess(m.device, 0);
                    if (enabled == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
                    else if (enabled != cudaSuccess) { (void) cudaGetLastError(); can = 0; }
                }
                if (can) {
                    const size_t bytes = (size_t) m.T * D * sizeof(float);
                    size_t free_bytes = 0, total_bytes = 0;
                    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
                        free_bytes >= owner.hand_reserve_ &&
                        bytes <= (free_bytes - owner.hand_reserve_) / 2) {
                        if (cudaMalloc((void**) &m.hand_peer[0], bytes) != cudaSuccess ||
                            cudaMalloc((void**) &m.hand_peer[1], bytes) != cudaSuccess) {
                            (void) cudaGetLastError();
                            for (float*& p : m.hand_peer) { if (p) cudaFree(p); p = nullptr; }
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            const int peer = m.hand_peer[0] != nullptr;
            if (opt && std::strcmp(opt, "1") == 0 && dst != m.device &&
                (peer != m.hand_peer_logged || dst != m.hand_peer_logged_dst)) {
                basalt::log::info("basalt prefill", "handoff CUDA%d -> CUDA%d: %s",
                                  m.device, dst, peer ? "peer" : "pinned host");
                m.hand_peer_logged = peer;
                m.hand_peer_logged_dst = dst;
            }
        }
        // The current hand-off slot was used two chunks ago.
        float* h = m.hand[owner.hand_buf_];
        float* peer = m.hand_peer[owner.hand_buf_];
        if (peer) {
            basalt::kernels::copy_to_peer_visible(peer, m.R, T * D, m.cs);
        } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * sizeof(float),
                                   cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
            err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (const cudaError_t done = cudaStreamSynchronize(m.cs); done != cudaSuccess) {
            err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(done);
            return -1;
        }
        // Wait only for the DIRECT successor's previous chunk. That successor
        // may already have forwarded its older chunk to later GPUs.
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.next_run_.valid() && !owner.next_run_.get()) { err = owner.next_err_; return -1; }
        owner.next_err_.clear();
        owner.next_->hand_in_ = h;
        owner.next_->hand_in_peer_ = peer;
        owner.next_->single_chunk_ = single_chunk;
        owner.next_run_ = std::async(std::launch::async, [&owner = owner, tokens = tokens, c0 = c0, T = T, p0 = p0] {
            return owner.next_->run_impl(tokens + c0, T, p0, owner.next_err_);
        });
        // A host tap buffer holds one chunk. Do not let any stage overwrite it until the tail consumed this chunk.
        if (owner.df_taps_host_ && !owner.drain_pipeline(err)) return -1;
        owner.hand_buf_ ^= 1;
        return 0;   // the last stage reports the chunk (on_chunk)
    }
    if (owner.on_chunk || owner.on_stage_chunk) {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.on_chunk && !owner.on_chunk(m.R, T, p0, err)) return -1;
    }
    return 0;
}

}  // namespace basalt::prefill
