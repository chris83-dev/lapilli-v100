// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// Only CPU dispatch is shared. Each stage has its own device plan, ring and completion flags.
struct PipePool {
    std::mutex& mutex;
    void* split;
    std::string& error;
    int64_t hits = 0, calls = 0;

    ~PipePool() {
        if (!hits) return;
        std::lock_guard<std::mutex> lock(mutex);
        auto& drive = *static_cast<SplitDrive*>(split)->base;
        drive.d.cache_hits += hits;
        drive.d.experts += hits;
        drive.calls += calls;
    }

    static void run(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t layer) {
        auto& p = *static_cast<PipePool*>(user);
        auto& split = *static_cast<SplitDrive*>(p.split);
        auto& d = split.base->d;
        // Stages own disjoint usage rows. A resident layer need not wait for the other card's CPU misses.
        const auto* plan = split.plan[layer >= split.end[0]];
        const int64_t entries = n * k;
        if (!d.map && !split.base->routing && plan && plan->ext_kind) {
            int64_t i = 0;
            while (i < entries && plan->ext_kind[i] == 0 && ids[i] >= 0 && ids[i] < d.n_expert) ++i;
            if (i == entries) {
                if (!d.usage.empty()) {
                    float* usage = d.usage.data() + layer * d.n_expert;
                    for (i = 0; i < entries; ++i) ++usage[ids[i]];
                }
                p.hits += entries;
                ++p.calls;
                return;
            }
        }
        std::lock_guard<std::mutex> lock(p.mutex);
        d.failed = false;
        drive_pool_split(p.split, x, ids, n, k, out, layer);
        if (d.failed && p.error.empty()) p.error = d.fail ? d.fail : "pipeline: CPU expert dispatch failed";
    }
};
}

uint64_t QfnEngine::row_hash(int t, int c) {
    lh_buf.resize((size_t) n_vocab);
    if (!chain(c).v0->copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.  (Lapilli) Whether an
// expert is computed in VRAM or by the CPU (they round differently) then follows the copies' timing, and a greedy reply
// may differ from run to run.  --adapt-fixed lands each step of a round at a fixed window instead, one window after the
// step before it, waiting for its copies when they are not done, as Lapilli v0.11's requests did ("a fixed window, so
// reproducible"), and the peer tiers' swaps likewise, issued at one window and landed at the next: the same reply each
// time, the windows a little slower.
bool QfnEngine::round_begin(int running, std::string& e) {
    pipe_ok_ = false;
    pipe_since_upkeep_ = 0;
    chains_[1].unkept = false;
    if (give_back_due_) {
        give_back_due_ = false;
        std::string why;
        if (!pipe_give_back(why) && !why.empty()) basalt::log::warn("basalt serve", "pipe batch: %s", why.c_str());
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms, stage0 %.2f ms, stage1 %.2f ms, pipelined %lld (chain A %lld, chain B %lld)",
                          (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w, bt_gap / w, bt_up / w,
                          (ver.ms_stage_run + (pipe_batch_on ? ver_b.ms_stage_run : 0.0)) / w,
                          (n_stages > 1 ? stage_ver(1).ms_stage_run + (pipe_batch_on ? stage_verb(1).ms_stage_run : 0.0) : 0.0) / w,
                          (long long) bt_pipe_, (long long) bt_chain_[0], (long long) bt_chain_[1]);
        for (int st = 0; st < n_stages; ++st) stage_ver(st).ms_stage_run = 0;
        if (pipe_batch_on) for (int st = 0; st < 2; ++st) stage_verb(st).ms_stage_run = 0;
        bt_pipe_ = bt_chain_[0] = bt_chain_[1] = 0;
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    room_take();
    const bool fixed = o.adapt_fixed;   // (Lapilli) --adapt-fixed: the steps at fixed windows (above)
    apply_pending(fixed);
    if (batch_adapt) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        if (fixed) ba_join();   // the copies the worker queued beside the last window land here, whatever their timing
        else if (ba_job && ba_thr.finished()) ba_join();
        if (!ba_job) {
            if (xq_stage != 0) {
                if (fixed || cudaEventQuery(adapt_ev) == cudaSuccess) {
                    const int was = xq_stage;
                    // (Lapilli) a fixed step, as v0.11's: the evictions' copies are waited for; the incoming ones are
                    // not, when the landed words are on (the next window's launches wait for each layer's own)
                    ok = xq_advance(!fixed);
                    // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                    // for them while the worker runs them
                    if (ok && was == 1 && xq_stage == 2)
                        if (std::function<void()> copies = ver.take_post_launch()) {
                            ba_thr.run(std::move(copies));
                            ba_job = true;
                        }
                    acted = true;
                }
            } else if (ba_win % o.adapt_every == 0) {
                const int64_t np0 = xq_noplace;
                ok = xq_round();
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    } else if (multi_gpu && !drive.d.usage.empty() && o.adapt_every > 0) {
        // a layer split: the plain round; each swap stays inside its layer's own stage cache
        const Clock::time_point ta = Clock::now();
        if (++ba_win % o.adapt_every == 0 && pending.empty()) {
            if (!adapt()) { e = "an adaptive refill failed"; return false; }
            if (!pending.empty()) {
                res_upload();   // the evicted experts leave every device's table before the next window
                ba_swaps += (int64_t) pending.size();
            }
            ++ba_rounds;
        }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "split window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    if (pipe_batch_on) {
        int why = 0;
        if (n_stages != 2) why = 1;
        // Split swaps unpublish the victim before launch and publish the replacement only after both copies land.
        else if (xq_stage != 0 || ba_job || (!pending.empty() && !partial_pipe())) why = 2;
        else if (!g.dense() && !partial_pipe() && !experts_home(host_res, 0, g.n_layers * g.n_expert)) why = 3;
        else {
            basalt::core::Verifier* const vs[4] = {chains_[0].v0, chains_[0].v1, chains_[1].v0, chains_[1].v1};
            const int narrow_rows = pipe_narrow_rows();
            for (auto* v : vs) {
                if (v->zero_doorbell()) {
                    const bool first = v == chains_[0].v0 || v == chains_[1].v0;
                    if (!g.dense() && partial_pipe() && !experts_home(host_res, first ? 0 : split_at[0] * g.n_expert,
                                                                    (first ? split_at[0] : g.n_layers) * g.n_expert)) {
                        why = 3;
                        break;
                    }
                } else if (!partial_pipe() || v->dm_rows() < ver.max_t()) { why = 4; break; }
                if (v->batch_streamed()) { why = 5; break; }
            }
            if (!why) {
                const PipeGraphs graphs = pipe_graphs_held(4, narrow_rows, ver.max_t(), pipe_wide_mtp_,
                    [&](int k, int rows) { return vs[k]->batch_rows_held(rows); });
                if (graphs == PipeGraphs::Off) why = 6;
                else if (graphs == PipeGraphs::Narrow && pipe_wide_mtp_) {
                    pipe_wide_mtp_ = false;
                    for (auto* v : vs) v->clear_batch_graphs_above(narrow_rows);
                    basalt::log::warn("basalt batch", "pipe batch: a wide graph was evicted; retaining narrow pipeline");
                }
            }
        }
        pipe_ok_ = why == 0;
        if (why != pipe_why_) {
            static const char* const reasons[] = {"on", "off: not a two-card split", "off: expert swap in flight",
                "off: experts out of VRAM", "off: host-planned verifier",
                "off: streamed KV", "off: a captured batch graph was evicted"};
            basalt::log::info("basalt batch", "pipe batch: %s", reasons[why]);
            pipe_why_ = why;
        }
        if (why == 6) {
            std::string release_error;
            if (!pipe_give_back(release_error) && !release_error.empty()) { e = release_error; return false; }
        }
    }
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    return true;
}

// One window of the slots' segments on its own chain; its stage halves may overlap another chain.
bool QfnEngine::slot_windows(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    WinArgs w;
    return slot_windows_s0(ss, reqs, n, 0, w, e) && slot_windows_s1(w, e);
}

bool QfnEngine::slot_windows_s0(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    solo_leave(e);
    if (!commit_settle(e)) return false;
    w.chain = c & 1;
    Chain& ch = chain(c);
    int* const slots = w.slots;
    int* const lens = w.lens;
    int64_t* const pos = w.pos;
    int32_t* const tok = w.tok;
    int R = 0, pen_h = 0;
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        QfnSession& s = *ss[i];
        s.chain_ = c & 1;
        slots[i] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            basalt::kernels::SamplerParams sp;
            sp.greedy = true;
            if (r.sampling != nullptr) sp = *r.sampling;
            ch.v0->set_slot_sampling(s.b_, sp);
        }
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    int32_t* const dh = c != 0 ? d_hist_b : d_hist;
    if (pen_h > 0) {
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(dh, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    ch.v0->set_batch_history(pen_h > 0 ? dh : nullptr, pen_h);
    if (!w.piped) {
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
    }
    w.n = n;
    w.R = R;
    w.w0 = Clock::now();
    void* user = c != 0 ? (void*) &split_drive_b : win_pool_user;
    PipePool pool{pipe_pool_mu, user, e};
    if (!ch.v0->run_slot_segs_one(slots, lens, n, tok, pos, w.piped ? PipePool::run : win_pool_fn,
                                   w.piped ? &pool : user, ch.out, e, w.piped) || (w.piped && !e.empty())) {
        if (!w.piped && drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    w.s0_ms = std::chrono::duration<double, std::milli>(Clock::now() - w.w0).count();
    return true;
}

bool QfnEngine::slot_windows_s1(WinArgs& w, std::string& e) {
    const Clock::time_point s1_start = Clock::now();
    bool ok = true;
    Chain& ch = chain(w.chain);
    for (basalt::core::Verifier* v = ch.v0; ok && v->continues();) {
        basalt::core::Verifier* next = v->next_stage();
        PipePool pool{pipe_pool_mu, v->next_user(), e};
        ok = next->run_slot_segs_one(w.slots, w.lens, w.n, w.tok, w.pos, w.piped ? PipePool::run : win_pool_fn,
                                     w.piped ? &pool : v->next_user(), ch.out, e, w.piped) && (!w.piped || e.empty());
        v = next;
    }
    if (!ok || (!w.piped && drive.d.failed)) {
        if (!w.piped && drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    ch.rows = w.R;
    ch.segs = w.n;
    if (!w.piped) measure_link();
    bt_run += w.s0_ms + std::chrono::duration<double, std::milli>(Clock::now() - s1_start).count();
    ++bt_windows;
    bt_rows += w.R;
    last_window_end_ = Clock::now();
    return true;
}

void QfnEngine::measure_link() {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    if (fg.empty() || chain(0).rows <= (ver.dm_rows() > 0 ? ver.dm_rows() : basalt::kernels::kVerifyDmMaxT)) return;
    std::vector<unsigned long long> st;
    if (!ver.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
    if (link_n_ % 64 == 0) ver.set_staged_link(link_gbps_);
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool QfnEngine::commit_settle(std::string& e) {
    return commit_settle(0, e) && commit_settle(1, e);
}

bool QfnEngine::commit_settle(int c, std::string& e) {
    Chain& ch = chain(c);
    if (!ch.commit_open) return true;
    ch.commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ch.v0->commit_slots_end(e);
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool QfnEngine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
