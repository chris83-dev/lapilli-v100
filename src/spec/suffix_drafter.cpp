// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::spec {

namespace {
// Compare a fixed-order newest match plus a continuation cursor with the
// default longest match. Reuse the index and history, never scan the prompt.
bool recent() {
    static const bool enabled = [] {
        const char* e = std::getenv("BASALT_SUFFIX_RECENT");
        return e && *e == '1' && !e[1];
    }();
    return enabled;
}

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    if (!recent()) table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    period_ = 0;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    if (!recent()) table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    last_match_ = 0;
    period_ = 0;
    const size_t h = hist_.size();
    if (h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0)) {
        if (n > h) append(tokens + h, n - h);
        return;
    }
    reset();
    if (n > 0) append(tokens, n);
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    const int order = recent() ? std::min(min_match_, LONG_ORDER) : LONG_ORDER;
    for (int i = 0; i < order; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    const bool newest = recent();
    const int order = newest ? std::min(min_match_, LONG_ORDER) : LONG_ORDER;
    for (size_t i = 0; i < n; ++i) {
        if (period_ && hist_[hist_.size() - period_] != tokens[i]) period_ = 0;
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        if (!newest) push(find_slot(table_, key_at(end), true), end);
        if (end + 1 >= (size_t) order) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return lookup(nullptr, 0, max_k, out, &last_match_, &period_);
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    return lookup(extra, extra_n, max_k, out, match_out, nullptr);
}

int SuffixDrafter::lookup(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out,
                          uint32_t* period) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const bool newest = recent();
    size_t best_end = 0;
    int best_len = 0;
    const auto consider = [&](size_t p) {
        if (p >= cur || (newest && (best_len >= min_match_ || cur - p > 262144))) return;
        int len = 0;
        while (len < max_match_ && (size_t) len <= p && at(p - len) == at(cur - len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    };
    // Each accepted token has advanced (or invalidated) the cursor. A
    // speculative extension must check its own tokens without advancing it.
    if (period_) {
        size_t i = base_n;
        while (i < tot && at(i) == at(i - period_)) ++i;
        if (i == tot) consider(cur - period_);
    }
    for (size_t p = cur; p > base_n;) consider(--p);
    if (best_len < min_match_ || !newest) {
        const auto tri_key = [&] {
            if (!extra_n) return key_at(cur);
            const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
            return uint64_t(mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull);
        };
        const int order = newest ? std::min(min_match_, LONG_ORDER) : LONG_ORDER;
        const auto long_key = [&] {
            if (!extra_n) return long_key_at(cur);
            uint64_t h = 0x9E3779B97F4A7C15ull;
            for (int i = 0; i < order; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
            return uint64_t(h | 1ull);
        };
        const Slot* slots[2] = {tot >= (size_t) order ? find_slot_ro(long_, long_key()) : nullptr,
                                newest ? nullptr : find_slot_ro(table_, tri_key())};
        for (const Slot* s : slots) {
            if (s == nullptr) continue;
            for (int w = 0; w < s->n; ++w) consider(s->pos[w]);
        }
    }
    if (newest && period) *period = best_len >= min_match_ ? (uint32_t) (cur - best_end) : 0;
    if (best_len < min_match_) return 0;
    if (match_out) *match_out = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

}  // namespace basalt::spec
