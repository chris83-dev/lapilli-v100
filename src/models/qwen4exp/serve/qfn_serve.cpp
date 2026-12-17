// src/models/qwen4exp/serve/qfn_serve.cpp - Flash-Next's engine handed to the shared server: the slots' sessions, the model they
// belong to, and the checks that run in place of serving.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/session_engine.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {

// The engine's face as a loaded model: what the shared server asks of a model besides its sessions.  The start itself ran
// before (the engine's own placement of every byte), so plan and attach have nothing left to do.
class QfnModel final : public basalt::model::LoadedModel {
public:
    QfnModel(int64_t n_vocab, int64_t n_embd, int64_t n_layers) {
        desc_.arch = "qwen4exp";
        desc_.n_vocab = n_vocab;
        desc_.n_embd = n_embd;
        desc_.n_layers = n_layers;
    }
    const basalt::model::ModelDesc& desc() const override { return desc_; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }
    basalt::model::Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }

private:
    basalt::model::ModelDesc desc_;
};

}  // namespace

int QfnEngine::init_slots() {
    rviews = std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1));
    sviews.assign(stages.size(), std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1)));
    stage_evicted.assign(stages.size(), {});   // sized once here: kv_side() hands out pointers into it
    vis_slot.assign((size_t) std::max(o.batch, 1), SlotVision{});
    for (Chain& c : chains_) c.commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot)
    batch_spec = ((mtp_on && mtp.main_store() > 0) || df_on) && o.batch > 0;
    S_all = S;
    bt_draft = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr
    logit_hash = basalt::core::exp_flag("concur9_logit_hash", 0) != 0;
    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    if (batch_adapt)   // (Lapilli) when a round's steps land decides which experts the CPU computes (QfnEngine::round_begin)
        basalt::log::info("basalt serve", "adaptive tier: a round every %d window%s, %s", o.adapt_every,
                          o.adapt_every == 1 ? "" : "s",
                          o.adapt_fixed ? "each step at a fixed window (--adapt-fixed)"
                                        : "each step at the first window whose copies are done");
    ba_win = ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_h_l = ba_m_l = ba_noplace = 0;
    ba_ms = 0;
    ba_job = false;
    bt_run = bt_commit = bt_wait0 = bt_pool0 = 0;
    bt_miss0 = bt_hits0 = bt_pcie0 = 0;
    bt_windows = bt_rows = bt_tokens = 0;
    bt_start = Clock::now();
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    // (the idle link; the windows measure what the copies reach beside the pool)
    drive.d.bus_gbps = main_link_gbps;   // the probe seeds it; the batch windows' own copies then set it (QfnEngine::measure_link)
    ver.set_staged_link(main_link_gbps > 0.0 ? main_link_gbps : basalt::kernels::kStagedLinkGBps);
    if (pipe_batch_on) {
        basalt::core::Verifier* const vs[4] = {chains_[0].v0, chains_[0].v1, chains_[1].v0, chains_[1].v1};
        const int devices[4] = {0, stages[0]->dev, 0, stages[0]->dev};
        const int pipe_rows = ver.max_t();
        const int narrow_rows = pipe_narrow_rows();
        const uint64_t reserve = (uint64_t) o.vram_reserve_mib << 20;
        const uint64_t headroom = (uint64_t) pool_headroom();
        int warmed = 0;
        std::string why;
        if (!batch_spec || turns) why = "batch speculation or batch KV kernels unavailable";
        const auto check_verifiers = [&](std::string& error) {
            for (int k = 0; k < 4 && error.empty(); ++k) {
                if (!vs[k]->zero_doorbell() && (!partial_pipe() || vs[k]->dm_rows() < pipe_rows))
                    error = "a verifier requires host-planned experts";
                else if (vs[k]->batch_streamed()) error = "a verifier streams KV from host memory";
                else {
                    const basalt::core::OnDevice on(devices[k]);
                    size_t free = 0, total = 0;
                    if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess ||
                        !pipe_graph_room(free, reserve, headroom, 0))
                        error = "graph capture consumed the elastic KV reserve or window headroom";
                }
            }
        };
        const auto capture_row = [&](int k, int rows, std::string& error) {
            const basalt::core::OnDevice on(devices[k]);
            size_t free = 0, total = 0;
            if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess)
                error = "free-VRAM query failed";
            else if (!pipe_graph_room(free, reserve, headroom, kPipeGraphBudgetBytes))
                error = "graph would consume the elastic KV reserve or window headroom";
            else {
                std::string capture_error;
                if (!vs[k]->capture_batch_rows(rows, capture_error))
                    error = capture_error.empty() ? "graph capture failed" : capture_error;
                else if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess ||
                         !pipe_graph_room(free, reserve, headroom, 0))
                    error = "graph capture consumed the elastic KV reserve or window headroom";
            }
            return error.empty();
        };
        const auto held = [&](int k, int rows) { return vs[k]->batch_rows_held(rows); };
        const auto clear_wide = [&]() {
            for (int k = 0; k < 4; ++k) {
                const basalt::core::OnDevice on(devices[k]);
                (void) cudaGetLastError();
                vs[k]->clear_batch_graphs_above(narrow_rows);
            }
        };
        std::string wide_why;
        const PipeGraphs graphs = warm_pipe_graphs(4, narrow_rows, pipe_rows, pipe_wide_mtp_, capture_row,
                                                   held, clear_wide, check_verifiers, warmed, why, wide_why);
        if (graphs == PipeGraphs::Narrow && pipe_wide_mtp_) {
            pipe_wide_mtp_ = false;
            basalt::log::warn("basalt serve", "pipe batch: wide warm-up failed: %s; retaining narrow pipeline",
                             wide_why.c_str());
        }
        if (!why.empty()) {
            (void) cudaGetLastError();
            for (auto* v : vs) v->clear_batch_graphs();
            basalt::log::warn("basalt serve", "pipe batch: warm-up stopped after %d row counts: %s", warmed, why.c_str());
            std::string release_error;
            if (!pipe_give_back(release_error)) {
                basalt::log::error("basalt serve", "pipe batch: cannot release the unused chain: %s", release_error.c_str());
                return 1;
            }
        } else {
            basalt::log::info("basalt serve", "pipe batch: warmed %d row counts above the KV reserve and window headroom", warmed);
        }
    }
    return 0;
}

int QfnEngine::serve() {
    const int n = std::max(o.batch, 1);
    basalt::model::Started started;
    started.model = std::make_unique<QfnModel>(n_vocab, g.n_embd, g.n_layers);
    for (int b = 0; b < n; ++b) started.sessions.push_back(std::make_unique<QfnSession>(*this, b));
    const basalt::model::ModelAdapter* adapter = basalt::model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        basalt::log::error("basalt serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    if (o.diag_batch_check) return batch_check(started);
    const int code = basalt::program::serve::run_session(o, model_file, *adapter, started);
    at_exit();
    return code;
}

// --diag-batch-check: the shared batch check over the slots' sessions (model/batch_check.hpp) in place of serving
int QfnEngine::batch_check(basalt::model::Started& started) {
    if (started.sessions.size() < 2) {
        basalt::log::error("basalt batch", "the batch check needs --max-running 2 or more slots");
        return 1;
    }
    std::vector<basalt::model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());
    const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
    const bool pipe_at_start = pipe_batch_on;
    basalt::model::BatchCheck bc;
    basalt::model::Result r = basalt::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4), n_vocab, bc);
    if (std::string ce; r.ok() && !commit_settle(ce)) r = {basalt::model::Status::Error, ce};
    std::printf("%s", bc.report.c_str());
    std::fflush(stdout);
    basalt::log::info("basalt batch", "%s", bc.report.c_str());
    if (!r.ok()) {
        basalt::log::error("basalt batch", "%s", r.message.c_str());
        return 1;
    }
    if (pipe_at_start && multi_gpu && stages.size() == 1 && o.batch > 1 && mtp_on && !df_on && !o.adapt_fixed && !turns &&
        (bc.staged_compared == 0 || bc.overlap_compared == 0)) {
        basalt::log::error("basalt batch", "split batch pipeline conformance was not exercised (staged %d, overlapped %d); pipeline may be disabled or out of room",
                           bc.staged_compared, bc.overlap_compared);
        return 1;
    }
    std::printf("%s", bc.summary().c_str());
    return bc.failed() ? 1 : 0;
}

}  // namespace basalt::models::qwen4exp::serve
