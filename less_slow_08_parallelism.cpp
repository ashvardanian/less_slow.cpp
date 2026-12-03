/**
 *  @brief  Worker startup, task dispatch, shared buffers, and contention.
 *  @file   less_slow_08_parallelism.cpp
 */
#include "less_slow.hpp"

#include <asio/post.hpp>
#include <asio/thread_pool.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <future>
#include <numeric>
#include <span>
#include <utility>

#pragma region - Parallelism

namespace {

constexpr std::size_t max_workers_k = 16;
constexpr std::size_t chunk_elements_k = 1 << 19;
constexpr std::uint64_t increments_k = 20'000;

enum class execution_t { serial, fresh, pooled };
enum class transfer_t { serial, borrow, copy };
enum class layout_t { shared, adjacent, padded, private_accumulator };

std::size_t batch_workers() { return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8); }

/**
 *  Submit the entire batch before waiting for results. std::async with
 *  launch::async starts a thread for each task. An ASIO thread pool reuses
 *  workers across batches. Both paths return futures
 *  so the measured operation includes the wait and final reduction.
 */
template <typename task_type>
std::uint64_t dispatch_batch(std::size_t workers, asio::thread_pool *pool, task_type task) {
    std::array<std::future<std::uint64_t>, max_workers_k> futures;
    for (std::size_t index = 0; index != workers; ++index) {
        if (pool) {
            std::packaged_task<std::uint64_t()> work([task, index] { return task(index); });
            futures[index] = work.get_future();
            // Capture the task by value so posted work owns its callable.
            asio::post(*pool, std::move(work));
        }
        else
            futures[index] = std::async(std::launch::async, task, index);
    }
    std::uint64_t sum = 0;
    for (std::size_t index = 0; index != workers; ++index) sum += futures[index].get();
    return sum;
}

std::uint64_t count_primes(std::uint64_t limit) {
    std::uint64_t count = 0;
    for (std::uint64_t candidate = 2; candidate < limit; ++candidate) {
        std::uint64_t divisor = 2;
        while (divisor * divisor <= candidate && candidate % divisor != 0) ++divisor;
        count += divisor * divisor > candidate;
    }
    return count;
}

/**
 *  Trial division does substantial work for each small input. Empty tasks
 *  below show the scheduling cost that useful work has to amortize.
 */
void parallel_compute(bm::State &state, execution_t execution) {
    auto workers = batch_workers();
    auto task = [](std::size_t index) {
        std::uint64_t limit = 40'000 + index * 512;
        bm::DoNotOptimize(limit);
        return count_primes(limit);
    };
    std::uint64_t expected = 0;
    for (std::size_t index = 0; index != workers; ++index) expected += task(index);
    std::unique_ptr<asio::thread_pool> pool;
    if (execution == execution_t::pooled) {
        pool = std::make_unique<asio::thread_pool>(workers);
        if (dispatch_batch(workers, pool.get(), task) != expected) {
            state.SkipWithError("Prime counts disagree");
            return;
        }
    }
    auto sum = expected;
    for (auto _ : state) {
        if (execution == execution_t::serial) {
            sum = 0;
            for (std::size_t index = 0; index != workers; ++index) sum += task(index);
        }
        else
            sum = dispatch_batch(workers, pool.get(), task);
        bm::DoNotOptimize(sum);
    }
    if (sum != expected) state.SkipWithError("Prime counts disagree");
}

BENCHMARK_CAPTURE(parallel_compute, serial, execution_t::serial)->UseRealTime();
BENCHMARK_CAPTURE(parallel_compute, fresh_threads, execution_t::fresh)->UseRealTime();
BENCHMARK_CAPTURE(parallel_compute, warm_pool, execution_t::pooled)->UseRealTime();

void parallel_empty_tasks(bm::State &state, bool reuse_workers) {
    auto workers = batch_workers();
    std::unique_ptr<asio::thread_pool> pool;
    if (reuse_workers) pool = std::make_unique<asio::thread_pool>(workers);
    auto task = [](std::size_t index) -> std::uint64_t {
        bm::DoNotOptimize(index);
        return index;
    };
    if (pool) bm::DoNotOptimize(dispatch_batch(workers, pool.get(), task));
    for (auto _ : state) bm::DoNotOptimize(dispatch_batch(workers, pool.get(), task));
}

BENCHMARK_CAPTURE(parallel_empty_tasks, spawn_join, false)->UseRealTime();
BENCHMARK_CAPTURE(parallel_empty_tasks, warm_dispatch, true)->UseRealTime();

/**
 *  A reduction over a large buffer has little work per input byte. A span
 *  shares the original bytes as long as the owner outlives the tasks.
 *  An owned copy pays for a second buffer and the traffic to populate it.
 */
void parallel_transfer(bm::State &state, transfer_t transfer) {
    auto workers = batch_workers();
    std::vector<std::uint64_t> values(workers * chunk_elements_k);
    for (std::size_t index = 0; index != values.size(); ++index) values[index] = index % 251;
    auto reduce = [](std::span<std::uint64_t const> chunk) {
        bm::DoNotOptimize(chunk);
        return std::accumulate(chunk.begin(), chunk.end(), std::uint64_t {});
    };
    auto task = [&, reduce](std::size_t index) {
        std::span<std::uint64_t const> chunk(values.data() + index * chunk_elements_k, chunk_elements_k);
        if (transfer == transfer_t::copy) {
            std::vector<std::uint64_t> owned(chunk.begin(), chunk.end());
            return reduce(owned);
        }
        return reduce(chunk);
    };
    std::unique_ptr<asio::thread_pool> pool;
    if (transfer != transfer_t::serial) pool = std::make_unique<asio::thread_pool>(workers);
    std::uint64_t sum = 0;
    for (auto _ : state) {
        if (pool) sum = dispatch_batch(workers, pool.get(), task);
        else {
            sum = 0;
            for (std::size_t index = 0; index != workers; ++index) sum += task(index);
        }
        bm::DoNotOptimize(sum);
    }
    auto expected = std::accumulate(values.begin(), values.end(), std::uint64_t {});
    if (sum != expected) state.SkipWithError("Buffer sums disagree");
    state.SetBytesProcessed(state.iterations() * values.size() * sizeof(values[0]));
}

BENCHMARK_CAPTURE(parallel_transfer, serial, transfer_t::serial)->UseRealTime();
BENCHMARK_CAPTURE(parallel_transfer, borrow, transfer_t::borrow)->UseRealTime();
BENCHMARK_CAPTURE(parallel_transfer, copy, transfer_t::copy)->UseRealTime();

struct alignas(128) padded_counter_t {
    std::atomic<std::uint64_t> value {0};
};

/**
 *  Relaxed fetch_add keeps the increments correct even with many writers.
 *  Every increment still needs exclusive ownership of its cache line.
 *  Adjacent counters can share a line, while 128-byte alignment separates
 *  slots on CPUs with cache lines up to that size. A private accumulator
 *  lets other threads see its count only at the final reduction.
 *  @see Fedor Pikus, C++ atomics from basic to advanced, https://youtu.be/ZQFzMfHIxng
 */
template <layout_t layout>
void parallel_counters(bm::State &state) {
    auto workers = static_cast<std::size_t>(state.range(0));
    std::atomic<std::uint64_t> shared {0};
    alignas(128) std::array<std::atomic<std::uint64_t>, max_workers_k> adjacent {};
    std::array<padded_counter_t, max_workers_k> padded {};
    auto counter = [&](std::size_t index) -> std::atomic<std::uint64_t> & {
        if constexpr (layout == layout_t::shared) return shared;
        if constexpr (layout == layout_t::adjacent) return adjacent[index];
        return padded[index].value;
    };
    auto task = [&](std::size_t index) -> std::uint64_t {
        if constexpr (layout == layout_t::private_accumulator) {
            std::uint64_t total = 0, one = 1;
            for (std::uint64_t step = 0; step != increments_k; ++step) {
                bm::DoNotOptimize(one);
                total += one;
            }
            return total;
        }
        else {
            auto &slot = counter(index);
            for (std::uint64_t step = 0; step != increments_k; ++step) slot.fetch_add(1, std::memory_order_relaxed);
            return increments_k;
        }
    };
    asio::thread_pool pool(workers);
    std::uint64_t total = 0;
    for (auto _ : state) {
        total = dispatch_batch(workers, &pool, task);
        bm::DoNotOptimize(total);
    }
    auto expected = workers * increments_k;
    if constexpr (layout != layout_t::private_accumulator) {
        expected *= state.iterations();
        total = 0;
        auto slots = layout == layout_t::shared ? 1 : workers;
        for (std::size_t index = 0; index != slots; ++index) total += counter(index).load(std::memory_order_relaxed);
    }
    if (total != expected) state.SkipWithError("Counter lost updates");
    state.SetItemsProcessed(state.iterations() * workers * increments_k);
}

BENCHMARK_TEMPLATE(parallel_counters, layout_t::shared)->RangeMultiplier(2)->Range(1, max_workers_k)->UseRealTime();
BENCHMARK_TEMPLATE(parallel_counters, layout_t::adjacent)->RangeMultiplier(2)->Range(1, max_workers_k)->UseRealTime();
BENCHMARK_TEMPLATE(parallel_counters, layout_t::padded)->RangeMultiplier(2)->Range(1, max_workers_k)->UseRealTime();
BENCHMARK_TEMPLATE(parallel_counters, layout_t::private_accumulator)
    ->RangeMultiplier(2)
    ->Range(1, max_workers_k)
    ->UseRealTime();

} // namespace

#pragma endregion // - Parallelism
