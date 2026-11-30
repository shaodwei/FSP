#include "thread_pool.hpp"

#include <algorithm>

#if defined(_MSC_VER)
#include <intrin.h>
#define RPCTRI_TURBO_PAUSE() _mm_pause()
#elif defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#define RPCTRI_TURBO_PAUSE() _mm_pause()
#else
#define RPCTRI_TURBO_PAUSE() ((void)0)
#endif

namespace rpctri_turbo {
namespace {

// Long enough to catch back-to-back batch calls without blocking, short enough
// not to steal cycles from whatever else the machine is running.
constexpr int kSpinRounds = 256;

}  // namespace

ThreadPool& ThreadPool::instance() {
    // Deliberately leaked. Joining worker threads from a static destructor runs
    // under the Windows loader lock during DLL unload and deadlocks; the OS
    // reclaims the threads at process exit anyway.
    static ThreadPool* pool = new ThreadPool();
    return *pool;
}

ThreadPool::ThreadPool() {
    const unsigned detected = std::thread::hardware_concurrency();
    hardware_threads_ = detected == 0 ? 1u : detected;
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    generation_.fetch_add(1, std::memory_order_release);
    wake_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
}

void ThreadPool::grow(unsigned workers) {
    while (workers_.size() < workers) {
        const unsigned index = static_cast<unsigned>(workers_.size());
        workers_.emplace_back([this, index]() { worker_loop(index); });
    }
}

void ThreadPool::drain() {
    for (;;) {
        const std::size_t begin = cursor_.fetch_add(chunk_, std::memory_order_relaxed);
        if (begin >= count_) return;
        task_(context_, begin, std::min(begin + chunk_, count_));
    }
}

void ThreadPool::worker_loop(unsigned index) {
    std::uint64_t seen = 0;
    for (;;) {
        for (int spin = 0; spin < kSpinRounds; ++spin) {
            if (generation_.load(std::memory_order_acquire) != seen) break;
            RPCTRI_TURBO_PAUSE();
        }
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&]() {
                return stopping_ ||
                       (generation_.load(std::memory_order_relaxed) != seen &&
                        index < participants_);
            });
            if (stopping_) return;
            seen = generation_.load(std::memory_order_relaxed);
        }
        drain();
        if (outstanding_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_.notify_one();
        }
    }
}

void ThreadPool::run(Task task, void* context, std::size_t count, unsigned threads,
                     std::size_t grain) {
    if (count == 0) return;
    if (threads == 0) threads = hardware_threads_;
    threads = std::max(1u, threads);
    if (grain == 0) grain = 1;
    if (threads == 1 || count <= grain) {
        task(context, 0, count);
        return;
    }

    // Aim for roughly 32 chunks per participant: enough to keep fast cores fed
    // when slower cores fall behind, few enough that the shared cursor is not a
    // bottleneck.
    std::size_t chunk = count / (static_cast<std::size_t>(threads) * 32);
    chunk = std::max(chunk, grain);
    chunk = std::min<std::size_t>(chunk, 8192);
    const unsigned workers = threads - 1;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        grow(workers);
        task_ = task;
        context_ = context;
        count_ = count;
        chunk_ = chunk;
        participants_ = workers;
        cursor_.store(0, std::memory_order_relaxed);
        outstanding_.store(workers, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();

    drain();  // the calling thread is a participant too

    std::unique_lock<std::mutex> lock(mutex_);
    finished_.wait(lock,
                   [&]() { return outstanding_.load(std::memory_order_acquire) == 0; });
}

}  // namespace rpctri_turbo
