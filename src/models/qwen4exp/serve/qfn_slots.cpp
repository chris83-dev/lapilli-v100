// src/models/qwen4exp/serve/qfn_slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include <optional>
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include "qfn_session.hpp"
#include "slot_read.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// the slot's state; a start without slots (a KV format whose windows cannot batch) has one conversation: the solo session
basalt::core::SessionState& QfnEngine::slot_state(int b) { return bslot_ss.empty() ? ss : *bslot_ss[0][(size_t) b]; }

// (Lapilli) slot b's state on stage k (a start without slots: each card's own session, as zero_slot takes them)
basalt::core::SessionState& QfnEngine::stage_state(size_t k, int b) {
    if (k == 0) return slot_state(b);
    return bslot_ss.empty() ? stages[k - 1]->ss : *bslot_ss[k][(size_t) b];
}

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void QfnEngine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = bslot_ss.empty() ? (stage == 0 ? ss : stages[stage - 1]->ss)
                                                           : *bslot_ss[stage][(size_t) b];
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool QfnEngine::zero_slot(int b, std::string& e) {
    // the last window's commit lands first, on the state it belongs to: a batch window's left open beside the drafts (the slot
    // may have run in it), a slot bound to the solo windows, or the main session that a start without slots runs every window
    // on, unbound (a commit that lands after the zeroing lands on the new sequence)
    if (!commit_settle(e)) return false;
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    const size_t n_stage = bslot_ss.empty() ? stages.size() + 1 : bslot_ss.size();
    for (size_t k = 0; k < n_stage; ++k) {
        basalt::core::SessionState& u = bslot_ss.empty() ? (k == 0 ? ss : stages[k - 1]->ss) : *bslot_ss[k][(size_t) b];
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == &ss || bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    return true;
}

// ---- the elastic KV

// The cells slot state `u` needs for `positions`: the positions and the next window.
static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;   // a slot's window
    return std::min<int64_t>(positions + 2 * MR + 64, u.max_cells);
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t QfnEngine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result QfnEngine::slot_kv_back(int b, int64_t positions) {
    if (kv_floor <= 0) return {};
    const int n_sides = (int) stages.size() + 1;   // side 0 is CUDA0, k >= 1 the stages
    if (stages.empty()) {   // one card: no side to agree with, so no vectors unless a grow is due
        basalt::core::SessionState& u = slot_state(b);
        if (cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) return {};
    }
    std::vector<int64_t> before((size_t) n_sides, -1);   // cells each side's slot held before its fit; -1: no grow due there
    std::vector<bool> fresh((size_t) n_sides, false);
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t need = cells_needed(u, positions);
        if (need <= basalt::core::session_kv_cells(u)) continue;
        fresh[(size_t) k] = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
        before[(size_t) k] = basalt::core::session_kv_cells(u);
        std::string ke;
        if (!kv_fit_side(kv_side(k), u, slot_cells(u, positions), ke, true, need)) {
            const bool short_now = kv_short;
            // all-or-rollback: the sides before k give back the cells they took
            for (int j = 0; j < k; ++j) {
                if (before[(size_t) j] < 0) continue;
                std::string re;
                if (!kv_release_side(kv_side(j), stage_state((size_t) j, b), before[(size_t) j], re, false))
                    basalt::log::warn("basalt serve", "elastic KV: %s", re.c_str());
            }
            if (!stages.empty()) regrow_due_ = true;   // a split side that fell short is mapped again later
            kv_short = short_now;
            return {short_now ? Status::Refused : Status::Error, ke};
        }
    }
    // kv_fit_side may trim a side to min_cells, so the sides can hold different cells: give the extra back on the larger
    // ones so every side holds the least one granted (no regrow here: room_take maps the freed room later)
    int64_t agreed = -1;
    for (int k = 0; k < n_sides; ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state((size_t) k, b));
        if (agreed < 0 || c < agreed) agreed = c;
    }
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        if (basalt::core::session_kv_cells(u) <= agreed) continue;
        std::string re;
        const uint64_t was = basalt::core::session_kv_mapped_bytes(u);
        // a failed give-back only leaves that side more cells than it needs: said, not refused
        if (!kv_release_side(kv_side(k), u, agreed, re, false))
            basalt::log::warn("basalt serve", "slot %d, KV side %d keeps its extra cells: %s", b, k, re.c_str());
        if (basalt::core::session_kv_mapped_bytes(u) != was) regrow_due_ = true;
    }
    for (int k = 0; k < n_sides; ++k) {
        if (!fresh[(size_t) k]) continue;
        const std::optional<basalt::core::OnDevice> dev_on = k > 0 ? std::optional<basalt::core::OnDevice>(std::in_place, stages[(size_t) k - 1]->dev) : std::nullopt;   // (the page tables are on the side's card)
        basalt::core::slot_state_remap(stage_state((size_t) k, b));
    }
    return {};
}

void QfnEngine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    if (kv_floor <= 0) return;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        e.clear();
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
        if (!kv_release_side(kv_side(k), u, keep, e, false, positions <= 0 && b > 0))
            basalt::log::warn("basalt serve", "elastic KV: %s", e.c_str());
    }
    regrow_due_ = true;
}

// the cache maps its tail again where the cells left room, on every side (best effort: a side that fails is logged, the others still map)
void QfnEngine::room_take() {
    if (!stages.empty() && !pending.empty()) return;   // a swap in flight owns its slot: regrow after it lands (regrow_due_ stays set)
    if (!regrow_due_) return;
    // a prompt's loan is out between its parts: its experts are not home yet, so regrow waits (regrow_due_ stays set)
    for (const PfPart& p : pf_parts)
        if (!stages.empty() && !p.lent.empty()) return;
    bool all = true;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        std::string e;
        if (!cache_regrow_side(kv_side(k), e)) {
            all = false;
            basalt::log::warn("basalt serve", "%s", e.c_str());
        }
    }
    regrow_due_ = !stages.empty() && !all;   // a split side that failed stays due, so the next room_take retries it
}

// the most VRAM any one side's device is short of for slot b's grow (each device has its own room, so the sides do not add up)
uint64_t QfnEngine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    uint64_t want = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        if (o.batch > 0 && cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) continue;   // no grow is due (slot_kv_back)
        const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
        const int64_t add = std::max<int64_t>(0, (int64_t) basalt::core::session_kv_grow_bytes(u, cells));
        if (add <= 0) continue;
        const std::optional<basalt::core::OnDevice> dev_on = sd.dev >= 0 ? std::optional<basalt::core::OnDevice>(std::in_place, sd.dev) : std::nullopt;
        const int64_t room = room_above_reserve();
        if (add > room) want = std::max<uint64_t>(want, (uint64_t) (add - room));
    }
    return want;
}

int64_t QfnEngine::room_above_reserve() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom());
}

int64_t QfnEngine::slot_kv_bytes(int b) {
    // CUDA0's share only: kv_bytes() is read per card, and a stage's KV would land on CUDA0's row
    basalt::core::SessionState& u = slot_state(b);
    return (int64_t) (basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0));
}

std::string QfnEngine::kv_line(int b) {
    if (kv_floor <= 0) return "KV: whole";
    // the cells the slot backs on every side: the least over the sides
    int64_t cells = -1;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state(k, b));
        cells = cells < 0 ? c : std::min(cells, c);
    }
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) cells, (long long) xcache.slots(), (long long) xcache.full_slots());
    std::string out = line;
    for (const auto& st : stages) {
        char part[80];
        std::snprintf(part, sizeof part, ", CUDA%d %lld of %lld", st->dev, (long long) st->cache.slots(),
                      (long long) st->cache.full_slots());
        out += part;
    }
    return out;
}

// ---- the running state and the cells

size_t QfnEngine::running_bytes(int b) {
    // (Lapilli) every card's part: a layer split's later stages hold their own layers' rows and tails (slot_running_state)
    size_t n = kHeadBytes;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& u = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        std::string err;
        if (!basalt::core::conversation_session_sizes(g, u, z, err)) return 0;
        n += z.gdn + (u.ple_hist ? z.ple : 0) + (size_t) u.qsa_alloc * (z.tail + z.dead + z.block_pos);
    }
    return n;
}

// the head holds the PLE hash's last two tokens; the regions: the GDN rows, the PLE's history, each layer's indexer tail
bool QfnEngine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;
    basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    if (save) {   // the commit of the last window lands, and every stream is idle (on every card: Lapilli)
        if (!commit_settle(e) || !ver.wait_commit(e)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (size_t k = 0; k < stages.size(); ++k) {
            const basalt::core::OnDevice on(stages[k]->dev);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
        const int32_t n = (int32_t) imgs.size();
        std::memcpy(s.head.data() + 2 * sizeof(int32_t), &n, sizeof n);
        if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
    }
    // one card's part: its GDN rows, the PLE's history (the main card's), the indexer tails of the layers it holds
    const auto part = [](basalt::core::SessionState& w, const basalt::core::ConversationStateSizes& zw,
                         std::vector<basalt::core::DeviceRegion>& to) {
        to.push_back({w.gdn_state, zw.gdn});
        if (w.ple_hist) to.push_back({w.ple_hist, zw.ple});
        for (int64_t j = 0; j < w.qsa_alloc; ++j) {
            basalt::core::QsaState& st = w.qsa_states[w.qsa_ord0 + j];
            to.push_back({st.idx_tail, zw.tail});
            to.push_back({st.idx_dead, zw.dead});
            to.push_back({st.idx_block_pos, zw.block_pos});
        }
    };
    s.regions.clear();
    part(u, z, s.regions);
    s.stream = nullptr;
    // (Lapilli) a layer split's later stages hold their own layers' rows and tails, each on its card: the second card's
    // part as the peer's, each card after it as a later card (the shared engine copies each part on its own device). Without
    // them a checkpoint brought back the main card's layers only, and the later stages' went on from the state the slot's
    // last request had left there (two cards: every answer whose start came from the prompt cache changed).
    s.peer_regions.clear();
    s.peer_stream = nullptr;
    s.peer_device = -1;
    s.further.clear();
    for (size_t k = 1; k <= stages.size(); ++k) {
        basalt::core::SessionState& w = stage_state(k, b);
        basalt::core::ConversationStateSizes zw;
        if (!basalt::core::conversation_session_sizes(g, w, zw, e)) return false;
        if (k == 1) {
            part(w, zw, s.peer_regions);
            s.peer_device = stages[0]->dev;
        } else {
            s.further.emplace_back();
            part(w, zw, s.further.back().regions);
            s.further.back().device = stages[k - 1]->dev;
        }
    }
    return true;
}

bool QfnEngine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    solo_leave(e);
    if (!commit_settle(e)) return false;   // a batch window's commit lands before the restored state takes the slot
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    // the indexer's spare pooled row is a copy of the partial block's dead keys
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (int64_t j = 0; z.dead > 0 && j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) g.idx_key_dim, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
            e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (size_t k = 1; k <= stages.size(); ++k) {   // (Lapilli) the same on a layer split's later stages, each on its card
        basalt::core::SessionState& w = stage_state(k, b);
        basalt::core::ConversationStateSizes zw;
        if (!basalt::core::conversation_session_sizes(g, w, zw, e)) return false;
        const basalt::core::OnDevice on(stages[k - 1]->dev);
        for (int64_t j = 0; zw.dead > 0 && j < w.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = w.qsa_states[w.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) g.idx_key_dim, st.idx_dead, zw.dead, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

size_t QfnEngine::slot_cells_bytes(int b, int64_t positions) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {   // (Lapilli) every card's layers: a layer split's later stages hold theirs
        const basalt::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true);
    }
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool QfnEngine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;
    basalt::core::SessionState& u = slot_state(b);
    if (!ver.wait_commit(e) || cudaDeviceSynchronize() != cudaSuccess) {
        if (e.empty()) e = std::string("saving cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    kv.clear();
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        kv.emplace_back();
        if (!basalt::core::conversation_kv_save(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    for (size_t k = 1; k <= stages.size(); ++k) {   // (Lapilli) a layer split's later stages: their layers' cells, on their cards
        basalt::core::SessionState& w = stage_state(k, b);
        const basalt::core::OnDevice on(stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("saving cells: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int64_t j = 0; j < w.qsa_alloc; ++j) {
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save(kv.back(), w.qsa_states[w.qsa_ord0 + j], g, positions, true, e)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool QfnEngine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!commit_settle(e)) return false;   // a batch window's commit lands before the cells are replaced
    basalt::core::SessionState& u = slot_state(b);
    int64_t layers = 0;   // (Lapilli) every card's layers, the main card's first (slot_save_cells)
    for (size_t k = 0; k <= stages.size(); ++k) layers += stage_state(k, b).qsa_alloc;
    if ((int64_t) kv.size() != layers + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int64_t j = 0; j < u.qsa_alloc; ++j)
        if (!basalt::core::conversation_kv_restore(kv[(size_t) j], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    size_t at = (size_t) u.qsa_alloc;
    for (size_t k = 1; k <= stages.size(); ++k) {   // (Lapilli) a layer split's later stages: their layers' cells, on their cards
        basalt::core::SessionState& w = stage_state(k, b);
        const basalt::core::OnDevice on(stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int64_t j = 0; j < w.qsa_alloc; ++j, ++at)
            if (!basalt::core::conversation_kv_restore(kv[at], w.qsa_states[w.qsa_ord0 + j], g, positions, true, e)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess || (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)))
            return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void QfnEngine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); (void) commit_settle(e); }   // a commit that lands later would advance the history again
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
}

// ---- the prompt

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t QfnEngine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self) {
    solo_leave(e);
    if (!commit_settle(e)) return 1;   // a batch window's commit lands before the read takes up the slot's state
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= r.pos && !(embedding_read_ && im.start == r.pos); }), imgs.end());
        if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) return 1;
    }
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // the read's draft rows: the main sequence
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        if (!reading_.count(b)) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && !reading_.count(b)) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    df_read_sess = b;
    reading_.insert(b);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        bool& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && r.n_tokens <= o.short_read && read_windows_ok(r.pos, r.pos + r.n_tokens);
    // (Lapilli) So do the last few tokens of a longer part just past a whole number of chunks, when the read lends its buffers
    // from the expert cache (each chunk then streams again the experts the cards lack: 0.7 s on two V100s for
    // Qwen3.8-Flash-Next): the fewest last tokens, at most --short-read, whose reading through the windows saves a chunk go
    // there once the chunks are read.  8,193 tokens read in 2 chunks and 3 windowed tokens instead of 3 chunks.  Lapilli v0.11
    // cut a prompt's read before the reply's header and read the header through the windows; the session models read to the
    // prompt's last token (Basalt ee7ed1fa), which put a prompt a few tokens past a multiple of the chunk one chunk over.
    int64_t tail = 0;
    if (!window && self != nullptr && !own_table && !split_ready && !pf_parts.empty() && o.short_read > 0) {
        const int64_t n = r.n_tokens, chunks = QfnRead::chunks_alone(*this, n);
        for (int64_t t = 1; chunks > 1 && t <= o.short_read && t < n; ++t)
            if (const int64_t fewer = QfnRead::chunks_alone(*this, n - t); fewer < chunks) {
                if (read_windows_ok(r.pos + n - t, r.pos + n)) {
                    tail = t;
                    basalt::log::info("basalt serve", "prompt part: the last %lld of %lld tokens through the windows, %lld chunks "
                                      "instead of %lld", (long long) t, (long long) n, (long long) fewer, (long long) chunks);
                }
                break;
            }
    }
    const auto read_window = [&] {
        // the windows read with the whole expert cache: an earlier part's loan (it stays out between the batched parts)
        // goes back first, as at the prompt's end - the solo windows' room is drained from a cache with no loan out
        QfnRead back(*this, nullptr, nullptr, 0);
        return back.finish(e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        const int64_t head = r.n_tokens - tail;
        bool ok = false;
        {
            QfnRead rd(*this, &view, ids, last);
            ok = rd.read(r.pos, r.pos + head, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
            // the read advanced the PLE hash's token window on the view: it is the slot's
            slot.ple_prev[0] = view.ple_prev[0];
            slot.ple_prev[1] = view.ple_prev[1];
            slot.ple_token = view.ple_token;
        }
        if (!ok || tail == 0) return ok;
        // (Lapilli) the part's last tokens through the windows, as read_window reads a short part: the chunks' loan goes
        // back first; the progress counts from the part's start
        basalt::model::PrefillRequest rest = r;
        if (r.progress) rest.progress = [&r, head](int done) { r.progress((int) (head + done)); };
        QfnRead back(*this, nullptr, nullptr, 0);
        return back.finish(e) && read_windows(*self, ids, r.pos + head, r.pos + r.n_tokens, rest, e);
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    return ok ? 0 : 1;
}

bool QfnEngine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool QfnEngine::read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    basalt::model::ModelSession* ms = &self;
    // (Lapilli) the server's expert map counts the decode only: its tally comes back as the read ends, whichever way
    struct NoExpertMap {
        basalt::core::ExpertMapTally*& m;
        basalt::core::ExpertMapTally& tally;
        NoExpertMap(basalt::core::ExpertMapTally*& x, basalt::core::ExpertMapTally& t) : m(x), tally(t) { m = nullptr; }
        ~NoExpertMap() { m = tally.is_open() ? &tally : nullptr; }
    } no_expert_map(drive.d.map, map_tally_);
    std::vector<int32_t> win((size_t) S), nxt((size_t) S);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(S, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            const bool own = !self.solo_now();
            if (own) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = batch_spec ? mtp.prefill_store(self.slot(), ver.final_R_all(), nxt.data(), T, q, e)
                                       : mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e);
            if (own) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool QfnEngine::read_finish(int b, std::string& e) {
    reading_.erase(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    QfnRead rd(*this, nullptr, nullptr, 0);
    const bool ok = rd.finish(e);
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
