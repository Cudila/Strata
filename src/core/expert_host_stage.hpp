#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

// Each slot is submitted once, then waited for before its next submission. The caller owns the buffers and
// waits for any device transfer using a slot before submitting another write into it.
class ExpertHostStagePool {
public:
    ExpertHostStagePool(std::vector<std::uint8_t*> buffers, std::size_t workers)
        : buffers_(std::move(buffers)), done_(buffers_.size(), true) {
        threads_.reserve(workers);
        for (std::size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { work(); });
    }

    ExpertHostStagePool(const ExpertHostStagePool&) = delete;
    ExpertHostStagePool& operator=(const ExpertHostStagePool&) = delete;

    ~ExpertHostStagePool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    void submit(std::size_t slot, const std::uint8_t* up, std::size_t up_bytes,
                const std::uint8_t* down, std::size_t down_bytes) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_[slot] = false;
            jobs_.push_back({slot, up, up_bytes, down, down_bytes});
        }
        changed_.notify_all();
    }

    void wait(std::size_t slot) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return done_[slot]; });
    }

private:
    struct Job {
        std::size_t slot;
        const std::uint8_t* up;
        std::size_t up_bytes;
        const std::uint8_t* down;
        std::size_t down_bytes;
    };

    void work() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = jobs_.front();
                jobs_.pop_front();
            }
            std::uint8_t* dst = buffers_[job.slot];
            std::memcpy(dst, job.up, job.up_bytes);
            std::memcpy(dst + job.up_bytes, job.down, job.down_bytes);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                done_[job.slot] = true;
            }
            changed_.notify_all();
        }
    }

    std::vector<std::uint8_t*> buffers_;
    std::vector<bool> done_;
    std::deque<Job> jobs_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::thread> threads_;
    bool stopping_ = false;
};

}  // namespace strata::core
