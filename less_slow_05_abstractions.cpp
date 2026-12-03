/**
 *  @brief  Coroutines, ranges, iterators, and virtual dispatch.
 *  @file   less_slow_05_abstractions.cpp
 *
 *  Chapter 05 of `less_slow.cpp`. Shared symbols live in `less_slow.hpp`;
 *  everything else is declared next to its first use, as in the original.
 */
#include "less_slow.hpp"

// ! Standard headers this chapter inherited from earlier ones before the
// ! split. The file declares its own includes next to first use, so these
// ! are only the ones it never declared.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <filesystem>
#include <fstream>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#pragma region - Pipelines and Abstractions

/**
 *  Designing efficient kernels is only the first step; composing them
 *  into full programs without losing performance is the real challenge.
 *
 *  Consider a hypothetical numeric processing pipeline:
 *
 *    1. Generate all integers in a given range (e.g., [1, 49]).
 *    2. Filter out integers that are perfect squares.
 *    3. Expand each remaining number into its prime factors.
 *    4. Sum all prime factors from the filtered numbers.
 *
 *  We'll explore four implementations of this pipeline:
 *
 *    - C++11 using `template`-based @b lambda functions.
 *    - C++11 using @b `std::function` for dynamic callbacks.
 *    - C++20 @b coroutines using a lightweight generator.
 *    - C++20 @b ranges with a lazily evaluated factorization.
 */
constexpr std::uint64_t pipe_start = 3;
constexpr std::uint64_t pipe_end = 49;

/**
 *  @brief Checks if a number is a power of three using modulo division.
 *      The largest power of three fitting in a 64-bit integer is 3^40.
 */
LESS_SLOW_ALWAYS_INLINE bool is_power_of_three(std::uint64_t x) noexcept {
    constexpr std::uint64_t max_power_of_three = 12157665459056928801ull;
    return x > 0 && max_power_of_three % x == 0;
}

#pragma region Coroutines and Asynchronous Programming

/**
 *  @brief Supplies the prime factors to a template-based callback.
 */
template <typename callback_type_>
LESS_SLOW_ALWAYS_INLINE void prime_factors_lambdas( //
    std::uint64_t input, callback_type_ &&callback) noexcept {
    // Handle factor 2 separately
    while ((input & 1) == 0) {
        callback(2);
        input >>= 1; // equivalent to `input /= 2`
    }

    // Now factor is always odd, start from 3 and go up by 2
    for (std::uint64_t factor = 3; factor * factor <= input; factor += 2) {
        while (input % factor == 0) {
            callback(factor);
            input /= factor;
        }
    }

    // If input is still greater than 1, then it's a prime factor
    if (input > 1) callback(input);
}

static void pipeline_cpp11_lambdas(bm::State &state) {
    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        sum = 0, count = 0;
        for (std::uint64_t value = pipe_start; value <= pipe_end; ++value) {
            if (!is_power_of_two(value) && !is_power_of_three(value))
                prime_factors_lambdas(value, [&](std::uint64_t factor) { sum += factor, count++; });
        }
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

BENCHMARK(pipeline_cpp11_lambdas);

/**
 *  A more conventional approach using @b `std::function` callbacks.
 *  While this simplifies the interface, it introduces heap allocations,
 *  and brings a lot of noisy source code into your translation unit:
 *  up to @b 27'400 lines of code, being one of the largest standard
 *  headers according to Philip Trettner's "C++ Compile Health Watchdog".
 *
 *  @see Headers length: https://artificial-mind.net/projects/compile-health/
 */
#include <functional> // `std::function`

static void for_range_stl(std::uint64_t start, std::uint64_t end, std::function<void(std::uint64_t)> const &callback) {
    for (std::uint64_t i = start; i <= end; ++i) callback(i);
}

static void filter_stl( //
    std::uint64_t value, std::function<bool(std::uint64_t)> const &predicate,
    std::function<void(std::uint64_t)> const &callback) {
    if (!predicate(value)) callback(value);
}

static void prime_factors_stl(std::uint64_t input, std::function<void(std::uint64_t)> const &callback) {
    prime_factors_lambdas(input, callback);
}

static void pipeline_cpp11_std_function(bm::State &state) {
    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        sum = 0, count = 0;
        for_range_stl(pipe_start, pipe_end, [&](std::uint64_t value) {
            filter_stl(value, is_power_of_two, [&](std::uint64_t value) {
                filter_stl(value, is_power_of_three, [&](std::uint64_t value) {
                    prime_factors_stl(value, [&](std::uint64_t factor) { sum += factor, count++; });
                });
            });
        });
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

BENCHMARK(pipeline_cpp11_std_function);

#if defined(__cpp_lib_coroutine) && defined(__cpp_impl_coroutine)
/**
 *  C++20 introduces @b coroutines in the language, but not in the library,
 *  so we need to provide a minimal implementation of a "generator" class.
 *
 *  @see "Asymmetric Transfer" blogposts on coroutines by Lewis Baker:
 *       https://lewissbaker.github.io/
 */
#include <coroutine> // `std::coroutine_handle`

template <typename integer_type_>
struct [[nodiscard]] toy_generator {
    using integer_type = integer_type_;

    struct promise_type {
        integer_type value_;

        std::suspend_always yield_value(integer_type value) noexcept {
            value_ = value;
            return {};
        }

        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        toy_generator get_return_object() noexcept {
            return toy_generator {std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { std::terminate(); }
    };

    std::coroutine_handle<promise_type> handle_;

    explicit toy_generator(std::coroutine_handle<promise_type> h) noexcept : handle_(h) {}
    toy_generator(toy_generator const &) = delete;
    toy_generator(toy_generator &&other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }
    ~toy_generator() noexcept {
        if (handle_) handle_.destroy();
    }

    struct iterator {
        std::coroutine_handle<promise_type> handle_;

        iterator &operator++() noexcept {
            handle_.resume();
            return *this;
        }
        bool operator!=(iterator const &) const noexcept { return !handle_.done(); }
        integer_type const &operator*() const noexcept { return handle_.promise().value_; }
    };

    iterator begin() noexcept {
        handle_.resume();
        return {handle_};
    }
    iterator end() noexcept { return {nullptr}; }
};

template <typename generator_type_>
generator_type_ for_range_generator(std::uint64_t start, std::uint64_t end) noexcept {
    for (std::uint64_t value = start; value <= end; ++value) co_yield value;
}

/**
 *  Sadly, we can't mark the output type as `auto` in the coroutine, like this:
 *  auto filter_generator(auto &&values, bool (*predicate)(std::uint64_t)) noexcept;
 */
template <typename generator_type_>
generator_type_ filter_generator(generator_type_ &&values, bool (*predicate)(std::uint64_t)) noexcept {
    for (std::uint64_t value : values)
        if (!predicate(value)) co_yield value;
}

template <typename generator_type_>
generator_type_ prime_factors_generator(generator_type_ &&values) noexcept {
    for (std::uint64_t value : values) {
        // Factor out 2 first
        while ((value & 1) == 0) {
            co_yield 2;
            value >>= 1; // Equivalent to `value /= 2`
        }

        // Only consider odd factors from here on
        for (std::uint64_t factor = 3; factor * factor <= value; factor += 2) {
            while (value % factor == 0) {
                co_yield factor;
                value /= factor;
            }
        }

        // If value is still greater than 1, it's a prime number
        if (value > 1) co_yield value;
    }
}

template <typename generator_type_>
static void pipeline_cpp20_coroutine(bm::State &state) {
    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        auto range = for_range_generator<generator_type_>(pipe_start, pipe_end);
        auto filtered_twos = filter_generator<generator_type_>(std::move(range), is_power_of_two);
        auto filtered_threes = filter_generator<generator_type_>(std::move(filtered_twos), is_power_of_three);
        auto factors = prime_factors_generator<generator_type_>(std::move(filtered_threes));
        // Reduce
        sum = 0, count = 0;
        for (auto factor : factors) sum += factor, count++;
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

using toy_generator_t = toy_generator<std::uint64_t>;

BENCHMARK(pipeline_cpp20_coroutine<toy_generator_t>);

/**
 *  The most complete co-routine implementation is probably Lewis Baker's `cppcoro`
 *  library, currently maintained by Andreas Buhr. We can directly replace our
 *  "generator" with its `cppcoro::generator` and `cppcoro::recursive_generator` types.
 *  The `async_generator` is also available, but it's not compatible with the rest of
 *  our logic.
 *
 *  The library also implements Symmetric Transfer, which is supposed to accelerate
 *  the transfer of control between co-routines. This requires compiler support for tail
 *  calls, that isn't universally available. Moreover, the current logic of checking
 *  for compiler support only applies to Clang, so we override it here.
 *
 *  It doesn't pay off at this shape. `recursive_generator` is the @b slowest of the
 *  three at @b 1554ns, against @b 1201ns for `cppcoro::generator` and @b 1102ns for
 *  our naive `toy_generator`, which never hands control off at all; @b 688ns against
 *  @b 456ns and @b 422ns on an M5 Pro. Collapsing nested resumptions into a tail call
 *  needs a @b deep delegation chain to repay its extra indirection, and this pipeline
 *  is four stages pulled one value at a time.
 *
 *  @see Github issue: https://github.com/ashvardanian/less_slow.cpp/issues/15
 */
#define CPPCORO_COMPILER_SUPPORTS_SYMMETRIC_TRANSFER 1
#include <cppcoro/generator.hpp>
#include <cppcoro/recursive_generator.hpp>

using cppcoro_generator_t = cppcoro::generator<std::uint64_t>;
using cppcoro_recursive_generator_t = cppcoro::recursive_generator<std::uint64_t>;

BENCHMARK(pipeline_cpp20_coroutine<cppcoro_generator_t>);
BENCHMARK(pipeline_cpp20_coroutine<cppcoro_recursive_generator_t>);

#pragma endregion // Coroutines and Asynchronous Programming
#endif            // defined(__cpp_lib_coroutine) && defined(__cpp_impl_coroutine)

#pragma region Ranges and Iterators
#if defined(__cpp_lib_ranges)

/**
 *  C++20 ranges are a double-edged sword. They offer powerful abstractions,
 *  making complex tasks concise and expressive. But there's a price: they can
 *  be infamously hard to debug. If your compiler ever throws a range-related
 *  error, expect a wall of template gibberish that looks like a corrupted
 *  stack trace from a parallel universe.
 *
 *  Debugging them is a remarkable exercise in patience. It's highly recommended
 *  to use `-fconcepts-diagnostics-depth=10` to make meta-template errors more
 *  readable—assuming you're into that kind of suffering.
 *
 *  One especially maddening issue is handling non-homogeneous ranges, where
 *  the begin and end iterators are different types. The end iterator is often
 *  a "sentinel" like @b `std::default_sentinel_t`. But STL concepts don't always
 *  recognize such ranges as valid, causing these assertions to fail:
 *
 *      static_assert(std::ranges::view<prime_factors_view>);
 *      static_assert(std::ranges::input_range<prime_factors_view>);
 *
 *  As a result, operations like `std::views::join` may refuse to compile.
 */

#include <iterator> // `std::input_iterator_tag`
#include <ranges>   // `std::ranges`

class prime_factors_view : public std::ranges::view_interface<prime_factors_view> {
  private:
    std::uint64_t number_ = 0;

  public:
    constexpr prime_factors_view() noexcept {}
    explicit constexpr prime_factors_view(std::uint64_t n) noexcept : number_(n) {}

    class iterator {
        std::uint64_t number_ = 0;
        std::uint64_t factor_ = 0;

        constexpr void advance() noexcept {
            // Handle factor 2 separately
            if (factor_ == 2) {
                // Keep dividing by 2 as long as the number is even
                if ((number_ & 1) == 0) {
                    number_ >>= 1; // Equivalent to `number_ /= 2`
                    return;        // Still yielding factor = 2
                }
                else { factor_ = 3; } // No more factors of 2, move on to the next odd factor (3)
            }

            // Now handle only odd factors
            while (factor_ * factor_ <= number_) {
                if (number_ % factor_ == 0) {
                    number_ /= factor_;
                    return;
                }
                factor_ += 2; // Skip even numbers
            }

            // If we exit the loop, `number_` is either 1 or a prime:
            if (number_ > 1) { factor_ = number_, number_ = 0; } // The last entry
            else { factor_ = 0; }                                // Mark as end
        }

      public:
        using value_type = std::uint64_t;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::input_iterator_tag;
        using iterator_concept = std::input_iterator_tag;

        constexpr iterator() = default;
        constexpr iterator(std::uint64_t n) noexcept : number_(n), factor_(2) { advance(); }
        constexpr std::uint64_t operator*() const noexcept { return factor_; }
        constexpr iterator &operator++() noexcept {
            advance();
            return *this;
        }
        constexpr iterator operator++(int) noexcept {
            iterator temp = *this;
            ++(*this);
            return temp;
        }

        constexpr bool operator==(iterator const &other) const noexcept { return factor_ == other.factor_; }
        constexpr bool operator!=(iterator const &other) const noexcept { return factor_ != other.factor_; }
    };

    constexpr iterator begin() const noexcept { return iterator(number_); }
    constexpr iterator end() const noexcept { return iterator(); }
};

static_assert(std::ranges::view<prime_factors_view>, "The range must model `std::ranges::view`");
static_assert(std::ranges::input_range<prime_factors_view>, "The range must model `std::ranges::input_range`");

/**
 *  @brief Inverts the output of a boolean-returning function. Useful for search predicates.
 */
template <typename function_type_>
constexpr auto not_fn(function_type_ f) noexcept {
    return [f](auto &&...args) { return !f(std::forward<decltype(args)>(args)...); };
}

static void pipeline_cpp20_std_ranges(bm::State &state) {
    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        auto pipeline =                                                                    //
            std::views::iota(pipe_start, pipe_end + 1) |                                   //
            std::views::filter(not_fn(is_power_of_two)) |                                  //
            std::views::filter(not_fn(is_power_of_three)) |                                //
            std::views::transform([](std::uint64_t x) { return prime_factors_view(x); }) | //
            std::views::join;

        // Interestingly, STL still struggles with non-homogeneous ranges,
        // if the `begin` and `end` iterators are of different types:
        //
        //      std::uint64_t sum = std::accumulate(
        //          pipeline.begin(), pipeline.end(), std::uint64_t{0});
        //
        sum = 0, count = 0;
        for (std::uint64_t factor : pipeline) sum += factor, count++;
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

BENCHMARK(pipeline_cpp20_std_ranges);
#endif // defined(__cpp_lib_ranges)

/**
 *  The results for the input range [3, 49] on one Intel Xeon 4 core are as follows:
 *
 *      - `pipeline_cpp11_lambdas`:        @b 358ns
 *      - `pipeline_cpp11_std_function`:   @b 932ns
 *      - `pipeline_cpp20_coroutines`:     @b 841ns for toy, @b 887ns for `cppcoro`
 *      - `pipeline_cpp20_std_ranges`:     @b 295ns
 *      - `pipeline_unifex`:               @b 499ns
 *
 *  On Apple M5 Pro:
 *
 *      - `pipeline_cpp11_lambdas`:        @b 55ns
 *      - `pipeline_cpp11_std_function`:   @b 369ns
 *      - `pipeline_cpp20_coroutines`:     @b 422ns for toy, @b 456ns for `cppcoro`
 *      - `pipeline_cpp20_std_ranges`:     @b 244ns
 *      - `pipeline_unifex`:               @b 232ns
 *
 *  Why is STL slower than C++11 lambdas? STL's `std::function` allocates memory!
 *  Why are coroutines slower than lambdas? Coroutines allocate state and have
 *  additional overhead for resuming and suspending. Those are fairly simple to grasp.
 *
 *  But how can ranges be faster than lambdas? If that happens, the primary cause is
 *  the cost of moving data from registers to stack and back. Lambdas are closures,
 *  they capture their environment, and need to address it using the `rsp` register
 *  on x86. So if you see many `mov`-es and `rsp` arithmetic like:
 *
 *      mov     rax, QWORD PTR [rsp-16]
 *      xor     edx, edx
 *      add     rax, rcx
 *      mov     QWORD PTR [rsp-16], rax
 *      mov     rax, QWORD PTR [rsp-8]
 *      inc     rax
 *      mov     QWORD PTR [rsp-8], rax
 *      mov     rax, rsi
 *
 *  ... then you are probably looking at a lambda. Ranges, on the other hand, are
 *  lazy and don't need to capture anything. On the practical side, when implementing
 *  ranges, make sure to avoid branching even more than with regular code.
 *
 *  Meta's `libunifex` expresses the same pipeline as a chain of "streams" — the
 *  asynchronous cousin of ranges, and an ancestor of C++26 senders. It lands between
 *  ranges and coroutines, being lazy and stack-allocated, with no type erasure and no
 *  per-stage allocation. Its conventions differ from ours in three ways that each
 *  yield a wrong answer rather than a compile error, marked inline below.
 *
 *  @see "Standard Ranges" by Eric Niebler: https://ericniebler.com/2018/12/05/standard-ranges/
 *  @see "Should we stop writing functions?"" by Jonathan Müller:
 *       https://www.think-cell.com/en/career/devblog/should-we-stop-writing-functions
 *  @see "Lambdas, Nested Functions, and Blocks, oh my!" by JeanHeyd Meneide:
 *       https://thephd.dev/lambdas-nested-functions-block-expressions-oh-my
 */
#include <unifex/adapt_stream.hpp>
#include <unifex/filter_stream.hpp>
#include <unifex/range_stream.hpp>
#include <unifex/reduce_stream.hpp>
#include <unifex/sync_wait.hpp>
#include <unifex/transform_stream.hpp>

static void pipeline_unifex(bm::State &state) {
    using sum_and_count_t = std::pair<std::uint64_t, std::uint64_t>;
    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        auto range = unifex::range_stream(pipe_start, pipe_end + 1); //! Half-open, unlike our other pipelines
        //! Inverted: `filter_stream` keeps what the predicate accepts
        auto filtered_twos = unifex::filter_stream(std::move(range), std::not_fn(&is_power_of_two));
        auto filtered_threes = unifex::filter_stream(std::move(filtered_twos), std::not_fn(&is_power_of_three));

        auto factors = unifex::transform_stream(std::move(filtered_threes), [](std::uint64_t x) -> sum_and_count_t {
            sum_and_count_t local(0ull, 0ull);
            for (auto factor : prime_factors_view(x)) local.first += factor, local.second += 1;
            return local;
        });
        auto pipeline = unifex::reduce_stream( //! State comes before the reducer
            std::move(factors), sum_and_count_t(0ull, 0ull),
            [](sum_and_count_t total, sum_and_count_t local) -> sum_and_count_t {
                return sum_and_count_t(total.first + local.first, total.second + local.second);
            });

        // Execute the pipeline
        std::optional<sum_and_count_t> sum_and_count = unifex::sync_wait(std::move(pipeline));
        if (!sum_and_count.has_value()) state.SkipWithError("Pipeline failed");
        sum = sum_and_count->first, count = sum_and_count->second;
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

BENCHMARK(pipeline_unifex);
#pragma endregion // Ranges and Iterators

#pragma region Virtual Functions and Polymorphism

/**
 *  Now that we've explored how to write modern, performant C++ code,
 *  let's dive into how @b not to do it. Ironically, this style of programming
 *  is still taught in universities and used in legacy systems across the industry.
 *  If you see something like this in a codebase at a prospective job — run 🙂
 */

#include <memory> // `std::unique_ptr`

class base_virtual_class {
  public:
    virtual ~base_virtual_class() = default;
    virtual void process(std::vector<std::uint64_t> &data) const = 0;
};

class for_range_virtual : public base_virtual_class {
    std::uint64_t start_, end_;

  public:
    for_range_virtual(std::uint64_t start, std::uint64_t end) : start_(start), end_(end) {}
    void process(std::vector<std::uint64_t> &data) const override {
        data.clear();
        for (std::uint64_t value = start_; value <= end_; ++value) data.push_back(value);
    }
};

class filter_virtual : public base_virtual_class {
    bool (*predicate_)(std::uint64_t);

  public:
    filter_virtual(bool (*predicate)(std::uint64_t)) : predicate_(predicate) {}
    void process(std::vector<std::uint64_t> &data) const override {
        data.erase(std::remove_if(data.begin(), data.end(), predicate_), data.end());
    }
};

class prime_factors_virtual : public base_virtual_class {
  public:
    void process(std::vector<std::uint64_t> &data) const override {
        std::vector<std::uint64_t> expanded;
        for (auto input : data) prime_factors_lambdas(input, [&](std::uint64_t factor) { expanded.push_back(factor); });
        data.swap(expanded);
    }
};

class homogeneous_virtual_pipeline : public base_virtual_class {
    std::vector<std::unique_ptr<base_virtual_class>> stages_;

  public:
    void add_stage(std::unique_ptr<base_virtual_class> stage) { stages_.push_back(std::move(stage)); }
    void process(std::vector<std::uint64_t> &data) const override {
        for (auto const &stage : stages_) stage->process(data);
    }
};

static void pipeline_virtual_functions(bm::State &state) {
    homogeneous_virtual_pipeline pipeline;
    pipeline.add_stage(std::make_unique<for_range_virtual>(pipe_start, pipe_end));
    pipeline.add_stage(std::make_unique<filter_virtual>(is_power_of_two));
    pipeline.add_stage(std::make_unique<filter_virtual>(is_power_of_three));
    pipeline.add_stage(std::make_unique<prime_factors_virtual>());

    std::uint64_t sum = 0, count = 0;
    for (auto _ : state) {
        std::vector<std::uint64_t> data;
        pipeline.process(data);
        sum = std::accumulate(data.begin(), data.end(), std::uint64_t {0});
        count = data.size();
        if (count != 84 || sum != 645) state.SkipWithError("Incorrect result");
    }
}

BENCHMARK(pipeline_virtual_functions);

/**
 *  Performance-wise, on this specific micro-example, the virtual functions
 *  are somewhere in the middle between C++20 ranges and C++11 STL solution.
 *
 *      - `pipeline_cpp11_lambdas`:      @b 358ns
 *      - `pipeline_cpp11_std_function`: @b 932ns
 *      - `pipeline_cpp20_coroutines`:   @b 841ns
 *      - `pipeline_cpp20_std_ranges`:   @b 295ns
 *      - `pipeline_virtual_functions`:  @b 652ns
 *
 *  This code is a hazard for multiple reasons:
 *
 *  - @b Spaghetti_Code_Guaranteed: As the code evolves, additional abstraction
 *    layers will accumulate. Each layer will add new APIs and constraints until
 *    developers are forced to skip-connect grandkids to grandparents, creating
 *    a tangled mess.
 *
 *  - @b Dynamic_Allocations_Everywhere: Memory allocations occur at every stage,
 *    slowing execution and increasing fragmentation risks. In real-world scenarios,
 *    allocations frequently overlap and can overwhelm allocators, forcing them
 *    to fall back on expensive heuristics.
 *
 *  - @b Data_Packing_Overhead: This approach inevitably leads to passing data
 *    using `std::any`, arrays of strings, or even JSON objects. CPUs will spend
 *    more time chasing pointers and repacking values than performing meaningful
 *    computations.
 *
 *  - @b Unscalable_Design: Abstract Syntax Trees, interpreters, and similar
 *    constructs built this way become unsalvageable, with performance hitting a
 *    hard ceiling due to constant memory indirections and hidden costs.
 *
 *  This design is so systemically bad that after reading earlier sections, you
 *  probably don't need further convincing. We're not writing a grant proposal,
 *  so let's skip proving that bad ideas are indeed bad — and focus on the good ones.
 *
 *  Contributions are welcome — but not using `virtual` functions! 😉
 */

#pragma endregion // Virtual Functions and Polymorphism

#pragma region Inline Assembly

/**
 *  TODO: Inline Assembly version: https://github.com/ashvardanian/less_slow.cpp/issues/20
 */

#pragma endregion // Inline Assembly

#pragma endregion // - Abstractions
