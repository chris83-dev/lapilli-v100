#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp::serve {

// A stage-0 window stays open until its stage-1 worker closes it. Cache and KV
// moves must land all open windows before changing addresses or residency.
class PipeGate {
public:
    void open() { std::lock_guard<std::mutex> lock(m_); ++open_; }
    void enter() { std::lock_guard<std::mutex> lock(m_); owner_ = std::this_thread::get_id(); entered_ = true; }
    void close() {
        { std::lock_guard<std::mutex> lock(m_); if (open_ > 0) --open_; entered_ = false; }
        cv_.notify_all();
    }
    bool entered_here() const {
        std::lock_guard<std::mutex> lock(m_);
        return entered_ && owner_ == std::this_thread::get_id();
    }
    bool land(std::chrono::milliseconds limit) {
        std::unique_lock<std::mutex> lock(m_);
        if (broken_) return false;
        if (open_ == 0 || (entered_ && owner_ == std::this_thread::get_id())) return true;
        if (cv_.wait_for(lock, limit, [this] { return open_ == 0; })) return true;
        broken_ = true;
        return false;
    }
private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    int64_t open_ = 0;
    bool entered_ = false, broken_ = false;
    std::thread::id owner_{};
};

// Chain B has no per-slot image-position offsets. A text-only slot may still use the allocated identity table.
inline bool pipe_text_rope(int range, int32_t offset, bool has_images) {
    return range == 0 && offset == 0 && !has_images;
}

inline bool experts_home(const std::vector<int32_t>& res, int64_t lo, int64_t hi) {
    const int64_t end = std::min<int64_t>(hi, (int64_t) res.size());
    for (int64_t i = std::max<int64_t>(lo, 0); i < end; ++i)
        if (res[(size_t) i] < 0) return false;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
