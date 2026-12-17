// tests/model/batch_window_test.cpp - several sessions' windows as one window of segments: rows, positions, the device
// segment table and a row's segment, the refusals, and the composition graphs' least recently used eviction (CPU).
#include "basalt/model/batch_window.hpp"

#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::model::BatchWindow;
    using basalt::model::DecodeRequest;
    namespace bk = basalt::kernels;
    const int32_t a[3] = {11, 12, 13}, b[1] = {21}, c[4] = {31, 32, 33, 34};
    DecodeRequest r[3];
    r[0].tokens = a, r[0].n_tokens = 3, r[0].pos = 100;
    r[1].tokens = b, r[1].n_tokens = 1, r[1].pos = 7;
    r[2].tokens = c, r[2].n_tokens = 4, r[2].pos = 101;
    BatchWindow w;
    std::string err;
    check(w.build(r, 3, 8, 4096, err), "three windows of 8 rows in all build");
    check(w.rows == 8 && w.segs.size() == 3 && w.segs[1].row0 == 3 && w.segs[2].row0 == 4 && w.segs[2].pos0 == 101, "segments in order");
    check(w.tokens == std::vector<int32_t>({11, 12, 13, 21, 31, 32, 33, 34}), "tokens in row order");
    check(w.positions == std::vector<int32_t>({100, 101, 102, 7, 101, 102, 103, 104}), "each row its own position");
    check(w.max_pos == 104, "the last position");
    const bk::WindowSegs s = w.device_segs();
    check(s.n == 3 && s.row0[0] == 0 && s.row0[1] == 3 && s.row0[2] == 4 && s.row0[3] == 8, "the device table");
    const int seg[8] = {0, 0, 0, 1, 2, 2, 2, 2}, first[8] = {0, 0, 0, 3, 4, 4, 4, 4};
    bool ok = true;
    for (int i = 0; i < 8; ++i) ok = ok && bk::seg_of(s, i) == seg[i] && bk::seg_first(s, i) == first[i];
    check(ok, "each row's segment and first row");
    const bk::WindowSegs solo;
    check(bk::seg_of(solo, 5) == 0 && bk::seg_first(solo, 5) == 0, "no table: one conversation");
    check(!w.build(r, 3, 7, 4096, err), "more rows than the cap refused");
    check(!w.build(r, 3, 8, 104, err), "a window past the context refused");
    r[1].n_tokens = 0;
    check(!w.build(r, 3, 8, 4096, err), "an empty window refused");

    // Aggregate verifier rows retain their session mapping at wide capacity.
    for (const int count : {1, 5, 8}) {
        std::vector<int32_t> ids((size_t) count * 4);
        std::vector<DecodeRequest> req((size_t) count);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < 4; ++j) ids[(size_t) i * 4 + j] = 100 * i + j;
            req[(size_t) i].tokens = ids.data() + 4 * i;
            req[(size_t) i].n_tokens = 4;
            req[(size_t) i].pos = 20 * i;
        }
        BatchWindow wide;
        const bool built = wide.build(req.data(), count, 32, 4096, err);
        bool mapped = built && wide.rows == 4 * count;
        if (built) {
            const auto table = wide.device_segs();
            for (int i = 0; i < count; ++i)
                for (int j = 0; j < 4; ++j) {
                    const int row = 4 * i + j;
                    mapped = mapped && wide.tokens[(size_t) row] == 100 * i + j &&
                             wide.positions[(size_t) row] == 20 * i + j &&
                             bk::seg_of(table, row) == i && bk::seg_first(table, row) == 4 * i;
                }
        }
        check(mapped, "wide verifier keeps each session's tokens, positions and segment");
        if (count > 3)
            check(!wide.build(req.data(), count, 12, 4096, err),
                  "a tail with twelve rows refuses a larger aggregate window");
    }

    basalt::model::GraphLru<std::unique_ptr<int>> lru(2);
    lru.insert({1}, std::make_unique<int>(1));
    lru.insert({2}, std::make_unique<int>(2));
    check(lru.find({1}) && **lru.find({1}) == 1, "a composition found");
    lru.insert({3}, std::make_unique<int>(3));   // {2} was used longest ago
    check(lru.size() == 2 && lru.find({2}) == nullptr && lru.find({1}) && lru.find({3}), "the least recently used goes");
    lru.find({1});
    lru.make_room();   // {3} was used longest ago
    check(lru.size() == 1 && lru.find({3}) == nullptr && lru.find({1}), "room for one more before an insert");
    check(lru.evict_oldest() && lru.size() == 0 && !lru.evict_oldest(), "the last entry goes, then none");
    basalt::model::GraphLru<int, std::pair<uint64_t, uint64_t>> pairs(1);
    pairs.insert({1, 2}, 12);
    check(pairs.find({1, 2}) && *pairs.find({1, 2}) == 12 && !pairs.find({2, 1}), "a fixed key compared whole");
    return failures ? 1 : 0;
}
