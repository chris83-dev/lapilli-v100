// src/models/gemma4/session_internal.hpp - one conversation of Gemma 4: its caches (a window ring per sliding-window layer, a cell
// per position for each full layer) and the forward of a decode window, replayed from a CUDA graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per row, the
// experts compute per (row, slot) entry, the attention splits a row's keys by its own key count and the glue runs a block
// per row. The positions and tokens are read on the card, and the full layers' launch bound (a power of two of keys)
// only sizes their grid. A batch window (docs/architecture/batching.md) is the same forward over several sessions' rows, each
// segment's attention reading and writing its own session's caches.
#pragma once

#include "basalt/core/cell_copy.hpp"

#include "basalt/core/capture_or_direct.hpp"   // (Lapilli) a window whose graph finds no memory
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/dense_mmvq.hpp"   // (Lapilli, V100) the drafter's head: the index's activations
#include "basalt/core/head_draws.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/head_recent.hpp"   // (Lapilli, V100) the drafter's head: the conversation's tokens
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/lora/adapter.hpp"   // (Lapilli) kScratchRows
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"
#include "models/gemma4/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>   // (Lapilli) std::getenv
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::gemma4 {

// (Lapilli) the adapters' scratches (a prompt chunk's rows, a batch window's, a side window's): within what the server counts
static_assert(kChunk + kBatchRows + kRows <= basalt::lora::kScratchRows, "the adapters' scratches outgrow the server's count");

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions
// with the KV pool: the device memory a slot's own graphs take while it runs, counted in the pool's budget

// The forward scratch every session of the model shares (one call at a time: each call syncs its stream before it
// returns, and a batch window syncs every session's stream before it starts) for R rows, and the batch windows' graphs.
// The main one holds a batch window's rows and the prompt path; `side` a decode window's, for a slot's short prompt chunk
// read beside the batch windows (on the reading thread).  One session runs no batch window and reads nothing beside one:
// it has neither `side` nor the batch logits.
struct Shared {
    int R = kRows;
    float *x = nullptr, *tmp = nullptr, *mlp = nullptr, *xr = nullptr, *xn = nullptr;   // [R][E]
    float *q = nullptr, *k = nullptr, *v = nullptr, *qp = nullptr;                      // [R][qmax] / [R][kmax]
    float *g = nullptr, *u = nullptr;                                                   // [R][n_ff_pad]
    void* act = nullptr;                                                                // wgemm activations
    wg::Workspace ws;   // the NVFP4 MLP products' split-K sums (FP8 products take none: the drafters' chains never touch it)
    float *rlog = nullptr, *rw = nullptr;
    int32_t* ids = nullptr;
    void* xq = nullptr;                                                                 // q8_1 of the experts' input
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* ex_rows = nullptr;                                                           // [R * k][E]
    float* attn_scr = nullptr;
    float* blog = nullptr;                                                              // a batch's logits [R][V]
    int32_t* io = nullptr;                                                              // tokens [R], positions [R]
    model::BatchShared batch;
    LoraScratch lora;          // (Lapilli) the adapters of a window's rows: their mixes and h (none until one is placed)
    uint64_t lora_gen = 0;     // the model's adapters the batch graphs captured with them were made for
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    const Gemma4Model* owner = nullptr;   // registered the prompt path as the image encoder's lender
    std::vector<void*> bufs;
    // session.cpp
    ~Shared();
    bool init(const Gemma4Model& m, int rows, bool main, std::string& err);
    template <class F>
    void g_alloc(F& f, int64_t R, int64_t FF) {
        g = f(R * FF), u = f(R * FF);
    }
};

// A session's drafter state: the chain's buffers (the drafts of several sessions may be in flight at once, each on its
// session's stream), its staged inputs and its graphs by draft count.
struct Drafts {
    float *in = nullptr, *hs = nullptr, *q = nullptr, *qp = nullptr, *att = nullptr, *tmp = nullptr, *xn = nullptr;
    float *gt = nullptr, *up = nullptr, *h = nullptr, *mlp = nullptr, *logits = nullptr, *lp = nullptr, *lp_scr = nullptr;
    float* attn_scr = nullptr;
    void* act = nullptr;
    bk::HeadIndex ix;               // (Lapilli, V100) the index of its head, with this session's part and ticket (blocks 0: none)
    bk::HeadRecent recent;          // the tokens of the conversation its picks always score,
    size_t noted = 0;               // the history's tokens it has
    void* xq = nullptr;             // and a step's normed state as a pick reads it
    void* ix_mem = nullptr;         // (Lapilli) the index's part and ticket, and the recent tokens' memory, as lay_own takes them
    void* recent_mem = nullptr;
    int32_t* io = nullptr;          // [0] pos, [1] pos - 1, [2..] the anchor then each draft
    int32_t* io_h = nullptr;        // pinned
    float* lp_h = nullptr;          // pinned: each draft's log probability row
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct;
    int pending = 0;
};

class Session final : public model::BatchSession {
public:
    explicit Session(Gemma4Model& m) : m_(m), g_(m.geo()) {
        for (int s = 0; s < bk::lora::kMixed; ++s) mix_.who[s] = -1, mix_.scale[s] = 0.0f;   // (Lapilli) no adapter
    }
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;

    int batch_rows() const override { return sh_->R; }

    // (Lapilli) the adapters this session's next requests run with (model/adapter.hpp; lora.hpp): the attention's output of
    // every layer; a window of rows without adapters runs as before, on its graphs of before
    model::Result set_adapters(const bk::lora::Mix& m) override {
        for (int s = 0; s < bk::lora::kMixed && m.who[s] >= 0; ++s)
            if (!m_.lora().placed(m.who[s])) return {model::Status::Error, "gemma4: no adapter " + std::to_string(m.who[s]) + " is placed"};
        mix_ = m;
        return {};
    }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "gemma4"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    }
public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, const vision::ImageSizing&, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void images_done() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                     const model::PrefillCallbacks&) override;
    // session_decode.cpp
    model::Result set_logit_bias(const float* bias) override;
    bool slot_logit_bias() const override { return true; }
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;

    // ---- the assistant drafter: its drafts after an anchor read the model's state at the row before it (the tap of the
    // last window) and the caches of the model's last layer of each kind, all at the anchor's position.
    int max_window() const override { return m_.drafter() ? std::clamp(m_.flags().spec, 1, kRows) : 1; }
    int max_verify_window() const override { return kRows; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    bool drafts_in_turn() const override { return m_.drafter(); }   // (Lapilli) its drafter is a chain, a step a draft
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;

    // ---- conversations: the full layers' cells by position (save_cells / restore_cells), the window rings by checkpoint
    // (running_state). A checkpoint at `pos` holds a ring's cells of the window's positions before `pos`, the only ones a
    // row at `pos` or later reads; the ring holds them while the session has not run more than kChunk rows past `pos`.
    // (Lapilli) A prompt part is read in chunks of kChunk from its start (prefill_chunk), whatever its length: the server
    // puts a turn checkpoint on that grid, so the next turn reads the chunks of a read from token 0 (on a V100 its window
    // attention and its MMQ products give a row other bits in another cut: measured, the next turn went on differently).
    int64_t prompt_grid() const override { return kChunk; }
    size_t ring_bytes(int l) const { return (size_t) caches_[(size_t) l].cap * cell_bytes(l); }
    // session_state.cpp
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    int64_t checkpoint_lag_rows() const override { return kChunk; }
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    int cell_format() const { return m_.kv_type() == KvType::F4 ? 5 : m_.kv_type() == KvType::F8 ? 1 : 3; }   // 3: fp16, 1: E4M3, 5: NVFP4
    size_t cell_bytes(int l) const;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    int prefill_window_rows() const override { return pooled_.empty() ? 0 : kChunk; }
    // with experts off the card a chunk's prompt path takes the tier's copies for its staging (PromptPath::begin shrinks
    // it): its chunks read between the windows, which run on the whole tier
    int prefill_beside_rows() const override { return m_.experts_off() ? std::numeric_limits<int>::max() : 1; }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    size_t cells_bytes_layer(int l) const { return (g_.shape(l).one ? 1 : 2) * (size_t) m_.context() * cell_bytes(l); }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;

private:
    bool cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const;
    static model::Result stale() {
        return {model::Status::Error, "gemma4: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    static int64_t full_keys_of(int64_t last);
    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const bk::lora::Mix* mixes = nullptr);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows);
    void product(const Mat& m, float* y, int64_t ld_y, int rows);
    void body(int rows, int head, int64_t full_keys, float* logits, float* tap);
    void dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales = false);
    void draft_chain(int n);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);

    Gemma4Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr, moe_stream_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    core::PooledKv pooled_;                  // with the KV pool: the full layers' cells, the rings and the logits
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // the scratch this session's forward runs on: sh_'s, or its side one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: full layers' bound, head rows, rows ((Lapilli) adapters)
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    uint8_t graphs_mask_ = 0;                          // (Lapilli) the adapters whose window graphs graphs_ holds beside the model's own
    // (Lapilli) adapters: this session's mix (set_adapters), the adapters of the window being staged (0: none), the rows'
    // mixes, their pinned staging (a slot of kBatchRows a stage slot) and the model's adapters this session's graphs were made for
    bk::lora::Mix mix_{};
    uint8_t lora_mask_ = 0;
    std::vector<bk::lora::Mix> row_mix_;
    bk::lora::Mix* mix_ring_ = nullptr;
    uint64_t lora_gen_ = 0;
    static constexpr uint64_t kLoraKey = 0xA000000000000000ull;   // a batch graph key's first word when its rows hold adapters
    // the rows of a window of this session alone: its mix on each when it holds adapters; which (0: none)
    uint8_t lora_solo(int rows) {
        if (mix_.who[0] < 0 || !m_.lora().any()) return 0;
        row_mix_.assign((size_t) rows, mix_);
        return m_.lora().mask(&mix_, 1);
    }
    // the room the window's adapters need on its scratch, and this session's graphs made with adapters that have changed since
    bool lora_ready(std::string& err) {
        if (!mix_ring_) {
            if (cudaMallocHost((void**) &mix_ring_, (size_t) kStage * kBatchRows * sizeof(bk::lora::Mix)) != cudaSuccess) {
                (void) cudaGetLastError();
                mix_ring_ = nullptr;
                err = "lora: no pinned memory for the adapters' mixes";
                return false;
            }
            pinned_.push_back(mix_ring_);
        }
        if (lora_gen_ != m_.lora().generation()) {
            lora_gen_ = m_.lora().generation();
            drop_lora_graphs();
        }
        return x_->lora.ready(x_->R, m_.lora().hr(), err);
    }
    core::GraphPause graph_pause_{256};                // (Lapilli) windows (and drafts) that run without a try at a graph
    // (Lapilli) The card has no memory for a graph: what it was made for runs without one. The graphs of the launch bounds the
    // conversation is past go back first (a set for each power of two of positions, kept for good: 8 MiB a graph on a V100), and
    // the next window tries again; with none to give back, the next 256 go without a try.
    bool graph_short(int64_t keys, std::string& err) {
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the session stream failed";
            return false;
        }
        const size_t past = std::erase_if(graphs_, [&](const auto& g) { return ((g.first << 8) >> 24) != (uint64_t) keys; });
        if (past == 0 && graph_pause_.start())
            basalt::log::warn("basalt gemma4", "no device memory for a window's graph: its kernels are launched one by one");
        return true;
    }
    // (Lapilli) the window graphs made with adapters, and the shapes they ran direct (destroying a graph waits for a launch of it)
    void drop_lora_graphs() {
        for (auto it = graphs_.begin(); it != graphs_.end();) it = (it->first >> 56) != 0 ? graphs_.erase(it) : std::next(it);
        for (auto it = direct_.begin(); it != direct_.end();) it = (*it >> 56) != 0 ? direct_.erase(it) : std::next(it);
        graphs_mask_ = 0;
        graph_pause_.reset();
    }
    const model::BatchView* view_ = nullptr;
    float* logits_ = nullptr;
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // the last window's rows' final normed states (with a drafter)
    int64_t win_pos_ = 0;                    // the last window's first position and rows
    int win_rows_ = 0;
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    int64_t cells_valid_ = 0;                // completed contiguous cells; history alone does not establish them
    std::vector<std::pair<Session*, int64_t>> batch_cells_;
    bool stale_ = false;
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
};

}  // namespace basalt::models::gemma4
