// src/program/serve/batch_identity.hpp - which request of a batch slot a BGEN starts and a BSTOP ends.
#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::program::serve {

/// `<slot> <rid>` at `text`: the slot and the identity (1 or more) of the request. `end` is where the text after them starts.
inline bool parse_batch_identity(const char* text, int& slot, uint64_t& rid, const char*& end) {
    const auto blank = [](const char* p) { while (*p == ' ') ++p; return p; };
    const char* const last = text + std::strlen(text);
    const char* p = blank(text);
    const auto s = std::from_chars(p, last, slot);
    if (s.ec != std::errc{} || slot < 0 || *s.ptr != ' ') return false;
    p = blank(s.ptr);
    const auto r = std::from_chars(p, last, rid);
    if (r.ec != std::errc{} || rid == 0 || (*r.ptr != '\0' && *r.ptr != ' ')) return false;
    end = r.ptr;
    return true;
}

/// The request each slot holds now. A stop names its request: one for an earlier request of the slot does not match
/// and ends nothing.
class SlotRequests {
public:
    /// A new request takes the slot.
    void begin(int slot, uint64_t rid) {
        if ((size_t) slot >= entries_.size()) entries_.resize((size_t) slot + 1);
        entries_[(size_t) slot] = {rid, false};
    }
    /// True: `rid` is the slot's current request, now stopped.
    bool stop(int slot, uint64_t rid) {
        if ((size_t) slot >= entries_.size() || entries_[(size_t) slot].rid != rid) return false;
        entries_[(size_t) slot].stop = true;
        return true;
    }
    bool stopped(int slot) const { return (size_t) slot < entries_.size() && entries_[(size_t) slot].stop; }

private:
    struct Entry {
        uint64_t rid = 0;
        bool stop = false;
    };
    std::vector<Entry> entries_;
};

}  // namespace basalt::program::serve
