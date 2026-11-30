#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace rpctri_turbo {

// A process-wide pool of worker threads.
//
// The previous implementation created and joined std::threads on every batch
// call and handed out work one point at a time through a shared atomic. Both
// cost more the wider the machine: thread creation is tens of microseconds per
// thread, and a per-point fetch_add turns one cache line into a contention
// point for every core. This pool creates threads once, hands out contiguous
// chunks, and lets the calling thread take part so no core sits idle.
//
// Chunked dynamic scheduling also absorbs the performance/efficiency core split
// of hybrid CPUs, where a static range split would leave the P-cores waiting.
class ThreadPool {
public:
    using Task = void (*)(void* context, std::size_t begin, std::size_t end);

    static ThreadPool& instance();

    // Runs `task` over [0, count) using at most `threads` participants,
    // including the calling thread. `grain` is the smallest chunk worth
    // handing to a worker.
    void run(Task task, void* context, std::size_t count, unsigned threads,
             std::size_t grain);

    unsigned hardware_threads() const { return hardware_threads_; }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

private:
    ThreadPool();
    ~ThreadPool();

    void grow(unsigned workers);
    void worker_loop(unsigned index);
    void drain();

    unsigned hardware_threads_ = 1;

    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;

    // Job description, published under `mutex_` and read after the generation
    // counter changes.
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::size_t count_ = 0;
    std::size_t chunk_ = 1;
    unsigned participants_ = 0;

    alignas(64) std::atomic<std::uint64_t> generation_{0};
    alignas(64) std::atomic<std::size_t> cursor_{0};
    alignas(64) std::atomic<unsigned> outstanding_{0};
};

}  // namespace rpctri_turbo
