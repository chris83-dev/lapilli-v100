// src/model/batch_check.cpp - the batch conformance check (batch_check.hpp): solo windows against the same windows batched.
#include "basalt/model/batch_check.hpp"
#include "basalt/model/beside.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>

namespace basalt::model {

namespace {

struct Win {
    std::vector<int32_t> tokens, picks;
    std::vector<float> logits;
    DecodeRequest req() {
        DecodeRequest r;
        r.tokens = tokens.data();
        r.n_tokens = (int) tokens.size();
        r.row_tokens = picks.data();
        r.logits = logits.data();
        return r;
    }
};

}  // namespace

std::string BatchCheck::summary() const {
    return "batch check: " + std::to_string(compared) + " windows compared, " + std::to_string(differ) + " differ, " +
           std::to_string(unstable) + " not repeatable alone, " + std::to_string(staged_differ) +
           " differ in the staged pass, " + std::to_string(overlap_differ) + " differ in the overlapped pass, " +
           std::to_string(control_differ) + " differ in the control pass: " + (failed() ? "FAILED" : "PASSED") + "\n";
}

Result check_batch(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, BatchCheck& out) {
    if (n < 2) return {Status::Error, "the batch check needs at least two sessions (--max-running 2)"};
    const int cap = ss[0]->batch_rows();
    if (cap < 2) return {Status::Error, "this model's sessions do not batch two rows"};
    if ((int64_t) prompt.size() < (int64_t) 7 * n + 8) return {Status::Error, "the batch check needs a longer prompt"};
    const auto read_prompt = [&](int i, std::vector<int32_t>& seq) -> Result {
        seq.assign(prompt.begin() + (ptrdiff_t) i * 7, prompt.end());
        PrefillRequest p;
        p.tokens = seq.data();
        p.n_tokens = (int) seq.size() - 1;
        p.total_tokens = p.n_tokens;
        Result r = ss[i]->prefill_chunk(p);
        ss[i]->end_prompt();
        return r;
    };
    const auto logits_sum = [](const std::vector<float>& logits) {
        uint64_t h = 1469598103934665603ull;
        const auto* bytes = reinterpret_cast<const unsigned char*>(logits.data());
        for (size_t i = 0; i < logits.size() * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
        return h;
    };
    struct Signature { std::vector<int32_t> picks; uint64_t sum = 0; };
    const auto signature = [&](const Win& w) { return Signature{w.picks, logits_sum(w.logits)}; };
    const auto same = [&](const Win& w, const Signature& s) { return w.picks == s.picks && logits_sum(w.logits) == s.sum; };
    struct Record { Win win; Signature sig; int64_t pos = 0; };
    struct Part { int session, step; };
    std::vector<std::vector<Part>> plan;
    std::vector<int> counts((size_t) n, 0);
    std::vector<std::vector<int>> orders;
    std::vector<int> all((size_t) n);
    for (int i = 0; i < n; ++i) all[(size_t) i] = i;
    orders.push_back(all);
    std::reverse(all.begin(), all.end());
    orders.push_back(all);
    for (int i = 0; i + 1 < n; ++i) orders.push_back({i, i + 1});
    const auto rows_of = [&](int i, int k) { return std::min(1 + (k + i) % 3, cap / 2); };
    for (int round = 0; round < steps; ++round) for (const auto& order : orders) {
        std::vector<Part> call;
        int rows = 0;
        for (int i : order) {
            const int want = rows_of(i, counts[(size_t) i]);
            if (rows + want > cap) continue;
            rows += want;
            call.push_back({i, counts[(size_t) i]++});
        }
        if (call.size() < 2) {
            for (const Part& part : call) --counts[(size_t) part.session];
        } else plan.push_back(std::move(call));
    }
    for (int i = 0; i < n; ++i)
        if (Result r = ss[i]->kv_back((int64_t) prompt.size() + counts[(size_t) i] + 64); !r.ok() ||
            !(r = ss[i]->prepare()).ok()) return r;
    std::vector<std::vector<Record>> ref((size_t) n);
    for (int i = 0; i < n; ++i) {
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<int32_t> seq;
            if (Result r = read_prompt(i, seq); !r.ok()) return r;
            for (int k = 0; k < counts[(size_t) i]; ++k) {
                Record rec;
                rec.pos = (int64_t) seq.size() - 1;
                const int rows = rows_of(i, k);
                rec.win.tokens.push_back(seq.back());
                for (int j = 1; j < rows; ++j) rec.win.tokens.push_back(prompt[(size_t) (k * 5 + j * 3 + i) % prompt.size()]);
                rec.win.picks.assign((size_t) rows, -1);
                rec.win.logits.assign((size_t) rows * (size_t) n_vocab, 0.f);
                DecodeRequest req = rec.win.req();
                req.pos = rec.pos;
                if (Result r = ss[i]->decode_window(req); !r.ok()) return r;
                ModelSession* self = ss[i];
                const int one = 1;
                if (Result r = ss[i]->decode_kept(&self, &one, 1); !r.ok()) return r;
                seq.push_back(rec.win.picks[0]);
                if (rep == 0) {
                    rec.sig = signature(rec.win);
                    std::vector<float>().swap(rec.win.logits);
                    ref[(size_t) i].push_back(std::move(rec));
                } else if (!same(rec.win, ref[(size_t) i][(size_t) k].sig)) ++out.unstable;
            }
        }
    }
    const auto reset = [&]() -> Result {
        for (int i = 0; i < n; ++i) {
            std::vector<int32_t> seq;
            if (Result r = read_prompt(i, seq); !r.ok()) return r;
        }
        return ss[0]->round_begin(n);
    };
    const auto pass_line = [](const char* name, int count, int bad, const std::string& first) {
        return std::string(name) + ": " + std::to_string(count) + " windows compared, " + std::to_string(bad) +
               " differ, first differing window: " + (first.empty() ? std::string("none") : first) + "\n";
    };
    std::vector<Signature> company_windows;
    std::string first_company, first_control, first_staged, first_overlap;
    const auto company = [&](int pass, int& bad, std::string& first) -> Result {
        if (Result r = reset(); !r.ok()) return r;
        int count = 0;
        for (const auto& call : plan) {
            std::vector<Win> windows;
            std::vector<DecodeRequest> reqs;
            std::vector<ModelSession*> peers;
            windows.reserve(call.size());
            reqs.reserve(call.size());
            peers.reserve(call.size());
            for (const Part& p : call) {
                windows.push_back(ref[(size_t) p.session][(size_t) p.step].win);
                Win& w = windows.back();
                std::fill(w.picks.begin(), w.picks.end(), -1);
                w.logits.assign(w.tokens.size() * (size_t) n_vocab, 0.f);
                reqs.push_back(w.req());
                reqs.back().pos = ref[(size_t) p.session][(size_t) p.step].pos;
                peers.push_back(ss[p.session]);
            }
            Result r = pass == 2 ? peers[0]->decode_batch_stage0(peers.data(), reqs.data(), (int) peers.size())
                                 : peers[0]->decode_batch(peers.data(), reqs.data(), (int) peers.size());
            if (r.ok() && pass == 2) r = peers[0]->decode_batch_stage1(peers.data(), reqs.data(), (int) peers.size());
            if (!r.ok()) return r;
            const std::vector<int> kept(peers.size(), 1);
            if (Result kr = peers[0]->decode_kept(peers.data(), kept.data(), (int) peers.size()); !kr.ok()) return kr;
            for (size_t j = 0; j < call.size(); ++j) {
                const Part& p = call[j];
                const bool differs = pass == 0 ? !same(windows[j], ref[(size_t) p.session][(size_t) p.step].sig)
                                               : !same(windows[j], company_windows[(size_t) count]);
                if (differs) {
                    ++bad;
                    if (first.empty()) first = "session " + std::to_string(p.session) + ":window " + std::to_string(p.step);
                }
                if (pass == 0) company_windows.push_back(signature(windows[j]));
                ++count;
            }
        }
        if (pass == 0) out.compared = count;
        return {};
    };
    if (Result r = company(0, out.differ, first_company); !r.ok()) return r;
    out.report += pass_line("company pass", out.compared, out.differ, first_company);
    if (Result r = company(1, out.control_differ, first_control); !r.ok()) return r;
    out.report += pass_line("control pass (company again)", out.compared, out.control_differ, first_control);
    if (ss[0]->split_pipeline_capable()) {
        if (Result r = company(2, out.staged_differ, first_staged); !r.ok()) return r;
        out.staged_compared = out.compared;
        out.report += pass_line("staged pass (stage 0 then stage 1 per call)", out.compared, out.staged_differ, first_staged);
    } else {
        out.report += "staged pass: not run (split pipeline unavailable)\n";
        return {};
    }
    if (Result r = reset(); !r.ok()) return r;
    if (!ss[0]->split_pipeline_overlap_check()) {
        out.report += "overlapped pass: not run (overlap is unavailable after reset)\n";
        return {};
    }
    std::vector<std::vector<Part>> overlap_plan;
    std::vector<int> used((size_t) n, 0);
    const auto append = [&](const std::vector<int>& group) {
        std::vector<Part> call;
        for (int i : group) call.push_back({i, used[(size_t) i]++});
        overlap_plan.push_back(std::move(call));
    };
    if (n >= 4) {
        const int pairs = std::min({counts[0], counts[1], counts[2], counts[3]}) / 2;
        for (int k = 0; k < pairs; ++k) {
            if (rows_of(0, used[0]) + rows_of(1, used[1]) > cap ||
                rows_of(2, used[2]) + rows_of(3, used[3]) > cap) break;
            append({0, 1});
            append({2, 3});
        }
    }
    while (used[0] < counts[0] && used[1] < counts[1]) {
        append({0});
        append({1});
    }
    if (overlap_plan.size() < 2) {
        out.report += "overlapped pass: not run (too few windows or rows)\n";
        return {};
    }
    struct Job {
        std::vector<Part> parts;
        std::vector<Win> windows;
        std::vector<ModelSession*> peers;
        std::vector<DecodeRequest> reqs;
        Result result{};
    };
    int count = 0;
    const auto finish = [&](Job& job) -> Result {
        if (!job.result.ok()) return job.result;
        const std::vector<int> kept(job.peers.size(), 1);
        if (Result r = job.peers[0]->decode_kept(job.peers.data(), kept.data(), (int) job.peers.size()); !r.ok()) return r;
        for (size_t i = 0; i < job.parts.size(); ++i) {
            const Part& p = job.parts[i];
            if (!same(job.windows[i], ref[(size_t) p.session][(size_t) p.step].sig)) {
                ++out.overlap_differ;
                if (first_overlap.empty()) first_overlap = "session " + std::to_string(p.session) + ":window " + std::to_string(p.step);
            }
            ++count;
        }
        return {};
    };
    std::unique_ptr<Job> previous;
    std::thread worker;
    for (const auto& parts : overlap_plan) {
        auto job = std::make_unique<Job>();
        job->parts = parts;
        job->windows.reserve(parts.size());
        job->peers.reserve(parts.size());
        job->reqs.reserve(parts.size());
        for (const Part& p : parts) {
            job->windows.push_back(ref[(size_t) p.session][(size_t) p.step].win);
            Win& w = job->windows.back();
            std::fill(w.picks.begin(), w.picks.end(), -1);
            w.logits.assign(w.tokens.size() * (size_t) n_vocab, 0.f);
            job->reqs.push_back(w.req());
            job->reqs.back().pos = ref[(size_t) p.session][(size_t) p.step].pos;
            job->peers.push_back(ss[p.session]);
        }
        const Result first = job->peers[0]->decode_batch_stage0(job->peers.data(), job->reqs.data(), (int) job->peers.size());
        if (worker.joinable()) worker.join();
        if (previous) if (Result r = finish(*previous); !r.ok()) return r;
        if (!first.ok()) return first;
        previous = std::move(job);
        Job* active = previous.get();
        worker = std::thread([active] {
            active->result = active->peers[0]->decode_batch_stage1(active->peers.data(), active->reqs.data(), (int) active->peers.size());
        });
    }
    if (worker.joinable()) worker.join();
    if (previous) if (Result r = finish(*previous); !r.ok()) return r;
    out.overlap_compared = count;
    out.report += pass_line("overlapped pass (stage 0 beside the call before's stage 1)", count, out.overlap_differ, first_overlap);
    return {};
}

Result check_mixed(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int64_t n_vocab, BatchCheck& out) {
    if (n < 3) return {Status::Error, "the mixed-step check needs at least three sessions (--max-running 3)"};
    const int cap = ss[0]->batch_rows();
    const int chunk = ss[0]->prefill_window_rows();
    if (cap <= 0 || chunk <= 0) return {Status::Error, "this model's sessions do not batch or read no prompt chunks"};
    const int skip = 7;
    if ((int64_t) prompt.size() < (int64_t) skip * n + 8) return {Status::Error, "the mixed-step check needs a longer prompt"};
    for (int i = 0; i < n; ++i)
        if (Result r = ss[i]->kv_back((int64_t) prompt.size() + 256); !r.ok() || !(r = ss[i]->prepare()).ok()) return r;
    // the long prompt: two and a half chunks and a few rows, so its read ends in a part chunk
    std::vector<int32_t> lp;
    while ((int) lp.size() < 2 * chunk + chunk / 2 + 3) lp.insert(lp.end(), prompt.begin(), prompt.end());
    lp.resize((size_t) (2 * chunk + chunk / 2 + 3));
    const auto read_long = [&](ModelSession* s, const std::function<void()>& beside) -> Result {
        Result res;
        std::atomic<bool> done{false};
        std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
            for (int64_t at = 0; at < (int64_t) lp.size() - 1 && res.ok();) {   // chunk by chunk, as a batch admission reads
                const int64_t end = std::min<int64_t>((int64_t) lp.size() - 1, (at / chunk + 1) * chunk);
                PrefillRequest p;
                p.tokens = lp.data() + at;
                p.n_tokens = (int) (end - at);
                p.pos = at;
                p.total_tokens = (int) ((int64_t) lp.size() - 1 - at);
                p.more = end < (int64_t) lp.size() - 1;
                p.beside = beside != nullptr;
                res = s->prefill_chunk(p);
                at = end;
            }
            done.store(true);
        });
        while (!done.load()) {
            if (beside) beside();
            else std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        worker.join();
        if (res.ok()) s->end_prompt();
        return res;
    };
    const auto first_window = [&](ModelSession* s, Win& w) -> Result {
        w.tokens = {lp.back()};
        w.picks.assign(1, -1);
        w.logits.assign((size_t) n_vocab, 0.f);
        DecodeRequest r = w.req();
        r.pos = (int64_t) lp.size() - 1;
        return s->decode_window(r);
    };
    basalt::model::beside_credit().store(INT64_MAX / 2);   // the check's rounds run beside the chunks unpaced
    if (Result r = read_long(ss[0], nullptr); !r.ok()) return r;
    Win alone;
    if (Result r = first_window(ss[0], alone); !r.ok()) return r;
    std::vector<std::vector<int32_t>> seq((size_t) n);
    for (int i = 1; i < n; ++i) {
        std::vector<int32_t>& s = seq[(size_t) i];
        s.assign(prompt.begin() + (ptrdiff_t) i * skip, prompt.end());
        PrefillRequest p;
        p.tokens = s.data();
        p.n_tokens = (int) s.size() - 1;
        p.total_tokens = p.n_tokens;
        if (Result r = ss[i]->prefill_chunk(p); !r.ok()) return r;
        ss[i]->end_prompt();
    }
    const auto same = [&](const Win& a, const Win& b) {
        return a.picks == b.picks && std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
    };
    Result failed;
    int round = 0, beside_rounds = 0;
    const auto rounds = [&] {   // the other sessions' windows alone, then batched, then each keeps its first pick
        if (!failed.ok()) return;
        std::vector<Win> solo, batch;
        std::vector<DecodeRequest> reqs;
        std::vector<ModelSession*> peers;
        int sum = 0;
        for (int i = 1; i < n; ++i) {
            const int rows = std::min(1 + (round + i) % 3, cap - sum - (n - 1 - i));
            if (rows < 1) break;
            sum += rows;
            const std::vector<int32_t>& s = seq[(size_t) i];
            Win w;
            w.tokens.push_back(s.back());
            for (int j = 1; j < rows; ++j) w.tokens.push_back(prompt[(size_t) (round * 5 + j * 3 + i) % prompt.size()]);
            w.picks.assign((size_t) rows, -1);
            w.logits.assign((size_t) rows * (size_t) n_vocab, 0.f);
            batch.push_back(w);
            solo.push_back(w);
            DecodeRequest r = solo.back().req();
            r.pos = (int64_t) s.size() - 1;
            if (Result e = ss[i]->decode_window(r); !e.ok()) { failed = e; return; }
            peers.push_back(ss[i]);
        }
        for (size_t k = 0; k < peers.size(); ++k) {
            DecodeRequest r = batch[k].req();
            r.pos = (int64_t) seq[k + 1].size() - 1;
            reqs.push_back(r);
        }
        if (Result e = peers[0]->decode_batch(peers.data(), reqs.data(), (int) peers.size()); !e.ok()) { failed = e; return; }
        const std::vector<int> ones(peers.size(), 1);
        if (Result e = peers[0]->decode_kept(peers.data(), ones.data(), (int) peers.size()); !e.ok()) { failed = e; return; }
        int bad = 0;
        for (size_t k = 0; k < peers.size(); ++k) {
            ++out.compared;
            if (!same(solo[k], batch[k])) {
                ++bad;
                ++out.differ;
            }
            seq[k + 1].push_back(solo[k].picks[0]);
        }
        if (bad) out.report += "mixed round " + std::to_string(round) + ": " + std::to_string(bad) + " windows DIFFER\n";
        ++round;
        ++beside_rounds;
    };
    if (Result r = read_long(ss[0], rounds); !r.ok()) return r;
    if (!failed.ok()) return failed;
    Win mixed;
    if (Result r = first_window(ss[0], mixed); !r.ok()) return r;
    ++out.compared;
    const bool ok = same(alone, mixed);
    if (!ok) ++out.differ;
    out.report += "mixed: a prompt of " + std::to_string(lp.size()) + " tokens read beside " + std::to_string(beside_rounds) +
                  " rounds of " + std::to_string(n - 1) + " sessions; its first window " + (ok ? "identical" : "DIFFERS") +
                  " to the read alone\n";
    if (beside_rounds == 0) return {Status::Error, "the mixed-step check ran no round beside the prompt read"};
    return {};
}

}  // namespace basalt::model
