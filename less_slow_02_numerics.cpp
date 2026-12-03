/**
 *  @brief  Accuracy against efficiency, integer tricks, and compute-bound algebra.
 *  @file   less_slow_02_numerics.cpp
 *
 *  Chapter 02 of `less_slow.cpp`. Shared symbols live in `less_slow.hpp`;
 *  everything else is declared next to its first use, as in the original.
 */
#include "less_slow.hpp"

// ! Standard headers this chapter inherited from earlier ones before the
// ! split. The file declares its own includes next to first use, so these
// ! are only the ones it never declared.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#pragma region - Numerics

#pragma region Accuracy vs Efficiency of Standard Libraries

/**
 *  Numerical computing is a core subject in high-performance computing (HPC)
 *  research and graduate studies, yet its foundational concepts are more
 *  accessible than they seem. Let's start with one of the most basic operations
 *  — computing the @b sine of a number.
 *
 *  @note For simplicity, we will stick to the [-π/2, π/2] range of inputs.
 */
#include <cmath> // `std::sin`

static void f64_sin(bm::State &state) {
    double argument = -M_PI_2, step = M_PI / 1e7, result = 0;
    for (auto _ : state) bm::DoNotOptimize(result = std::sin(argument += step));
    state.SetBytesProcessed(state.iterations() * sizeof(double));
}

BENCHMARK(f64_sin)->Iterations(1e7);

/**
 *  Standard C library functions like `sin` and `sinf` are designed for maximum
 *  accuracy, often at the cost of performance. We can explore approximations
 *  to trade precision for speed.
 *
 *  A common approach is using the Taylor-Maclaurin @b series — a polynomial
 *  expansion of a function around a point. By limiting the expansion to a few
 *  terms, we can approximate `sin(x)` as:
 *
 *      sin(x) ≈ x - (x^3)/3! + (x^5)/5!
 *
 *  This reduces the computational cost but comes with reduced accuracy.
 *
 *  @see Taylor series: https://en.wikipedia.org/wiki/Taylor_series
 */

static void f64_sin_maclaurin(bm::State &state) {
    double argument = -M_PI_2, step = M_PI / 1e7, result = 0;
    for (auto _ : state) {
        argument += step;
        result = argument - std::pow(argument, 3) / 6 + std::pow(argument, 5) / 120;
        bm::DoNotOptimize(result);
    }
    state.SetBytesProcessed(state.iterations() * sizeof(double));
}

BENCHMARK(f64_sin_maclaurin)->Iterations(1e7);

/**
 *  Result: latency reduction from @b 31ns down to @b 21ns on Intel.
 *  But on Apple M5 Pro, the latency grew from @b 1.6ns to @b 9.2ns 🤯
 *  Doesn't feel like a win!
 *
 *  The @b `std::pow` function is highly generic and not optimized for small,
 *  constant integer exponents. It can be the case, that:
 *
 *      - `std::pow(1.00000000000001, 1.4)` takes 53ns
 *      - `std::pow(1.00000000000001, 1.5)` takes 63,348ns (1000x slower)
 *
 *  We can implement a specialized version for faster @b and slightly more
 *  accurate results, targeting only our specific integer powers.
 *
 *  @see "Slow power computation by 64-bit glibc" by Jason Summers:
 *       https://entropymine.com/imageworsener/slowpow/
 *  @see "When a Microsecond Is an Eternity" by Carl Cook at CppCon 2017:
 *       https://youtu.be/NH1Tta7purM
 */

static void f64_sin_maclaurin_powless(bm::State &state) {
    double argument = -M_PI_2, step = M_PI / 1e7, result = 0;
    for (auto _ : state) {
        argument += step;
        result = (argument) - (argument * argument * argument) / 6.0 +
                 (argument * argument * argument * argument * argument) / 120.0;
        bm::DoNotOptimize(result);
    }
    state.SetBytesProcessed(state.iterations() * sizeof(double));
}

BENCHMARK(f64_sin_maclaurin_powless)->Iterations(1e7);

/**
 *  Result: latency reduction to @b 2ns - a @b 15x speedup on Intel.
 *  On Apple M5 Pro, the latency dropped from @b 9.2ns to @b 0.66ns 🚀
 *  Now this is a win!
 *
 *  We can force the compiler to bypass IEEE-754 compliance checks using
 *  "fast-math" attributes, enabling aggressive floating-point optimizations.
 *
 *  Different compilers support this via:
 *  - Clang and GCC: `-ffast-math`
 *  - ICC: `-fp-model=fast`
 *  - MSVC: `/fp:fast`
 *
 *  Among other things, this may reorder floating-point operations, ignoring
 *  that floating-point arithmetic isn't strictly associative. So if you have
 *  long chains of arithmetic operations, with a arguments significantly
 *  differing in magnitude, you may get highly inaccurate results.
 *
 *  Worse, it isn't only the numbers that change — your @b checks disappear.
 *  `-ffast-math` implies `-ffinite-math-only`, which lets the compiler assume
 *  no NaN or infinity can arise, so `std::isnan(x) || std::isinf(x)` folds to
 *  a constant `false`. GCC emits `xor eax, eax; ret` for that guard, while the
 *  value it was meant to catch is still infinite.
 *
 *  The danger and the speed live in different flags. Summing 2^20 `float`s,
 *  where the win comes from vectorizing a reduction that strict ordering
 *  forbids, on one Intel Xeon 4 core:
 *
 *      - `-O2`:                         @b 3.32us, guard works
 *      - `-ffast-math`:                 @b 1.49us, guard @b deleted
 *      - `-funsafe-math-optimizations`: @b 1.26us, guard works
 *      - `-ffinite-math-only`:          @b 3.46us, guard @b deleted
 *
 *  Reassociation is the whole win, and it keeps your guards. `-ffinite-math-only`
 *  buys nothing and silently removes them — it even makes `-ffast-math` slower
 *  here than the safe subset alone.
 *
 *  @see "Beware of fast-math" by Simon Byrne: https://simonbyrne.github.io/notes/fastmath/
 */
#if defined(__GNUC__)
#pragma float_control(precise, off, push)
#endif

static void f64_sin_maclaurin_with_fast_math(bm::State &state) {
    double argument = -M_PI_2, step = M_PI / 1e7, result = 0;
    for (auto _ : state) {
        argument += step;
        result = (argument) - (argument * argument * argument) / 6.0 +
                 (argument * argument * argument * argument * argument) / 120.0;
        bm::DoNotOptimize(result);
    }
    state.SetBytesProcessed(state.iterations() * sizeof(double));
}

BENCHMARK(f64_sin_maclaurin_with_fast_math)->Iterations(1e7);

#if defined(__GNUC__)
#pragma float_control(pop)
#endif

/**
 *  Alternatively, we can just manually rearrange the arithmetic operations
 *  using Horner's method for the same polynomial, which is only one of many
 *  possible approximation schemes.
 *
 *  @see Horner's method: https://en.wikipedia.org/wiki/Horner%27s_method
 *  @see Chebyshev polynomials: https://en.wikipedia.org/wiki/Chebyshev_polynomials
 */

static void f64_sin_maclaurin_with_horner(bm::State &state) {
    double argument = -M_PI_2, step = M_PI / 1e7, result = 0;
    constexpr double reciprocal_6 = 1.0 / 6.0;
    constexpr double reciprocal_120 = 1.0 / 120.0;
    for (auto _ : state) {
        argument += step;
        result = argument * (1.0 - (argument * argument) * (reciprocal_6 - (argument * argument) * reciprocal_120));
        bm::DoNotOptimize(result);
    }
    state.SetBytesProcessed(state.iterations() * sizeof(double));
}

BENCHMARK(f64_sin_maclaurin_with_horner)->Iterations(1e7);

/**
 *  Result: latency of @b 0.8ns - almost @b 40x faster than the standard
 *  on Intel; on Arm it only edges from @b 0.66ns to @b 0.63ns.
 *
 *  Advanced libraries like SimSIMD and SLEEF can achieve even better
 *  performance through SIMD-optimized implementations, sometimes trading
 *  accuracy or the breadth of the input range for speed. SLEEF also explicitly
 *  differentiates 1 ULP (unit in the last place) and 3.5 ULP accuracy kernels.
 *
 *  @see SimSIMD repository: https://github.com/ashvardanian/simsimd
 *  @see SLEEF repository: https://github.com/shibatch/sleef
 */

#pragma endregion // Accuracy vs Efficiency of Standard Libraries

#pragma region Expensive Integer Operations

template <typename scalar_type_>
scalar_type_ square(scalar_type_ x) noexcept {
    return x * x;
}

/**
 *  It's common knowledge that floating-point math can be costly, but even
 *  integer operations can be surprisingly expensive. @b Division and modulo
 *  operations are notorious examples.
 */
static void integral_division(bm::State &state) {
    std::int64_t a = square<std::int64_t>(std::rand()), b = square<std::int64_t>(std::rand()), c;
    for (auto _ : state) bm::DoNotOptimize(c = (++a) / (++b));
}

BENCHMARK(integral_division);

/**
 *  Division takes around ~10 CPU cycles or @b 2.5ns. However, if the divisor
 *  is known at compile time, the compiler can replace the division with
 *  faster shift and multiply instructions — even for large prime numbers
 *  like  `2147483647`.
 *
 *  @see More Details: https://www.sciencedirect.com/science/article/pii/S2405844021015450
 */
static void integral_division_by_constexpr(bm::State &state) {
    constexpr std::int64_t b = 2147483647;
    std::int64_t a = std::rand(), c;
    for (auto _ : state) bm::DoNotOptimize(c = (++a) / b);
}

BENCHMARK(integral_division_by_constexpr);

/**
 *  The @b `constexpr` specifier is not strictly required if the compiler can
 *  deduce that a value is constant at compile time. However, this optimization
 *  can affect benchmarking results by eliminating divisions entirely through
 *  strength reduction (replacing division with faster operations like shifts
 *  and multiplications).
 *
 *  To ensure the division is evaluated at runtime, forcing the compiler to
 *  treat the divisor as a mutable value, wrap it with @b `std::launder`. This
 *  prevents constant propagation and keeps the benchmark realistic.
 */
#include <new> // `std::launder`

static void integral_division_by_const(bm::State &state) {
    std::int64_t b = 2147483647;
    std::int64_t a = square<std::int64_t>(std::rand()), c = 0;
    for (auto _ : state) bm::DoNotOptimize(c = (++a) / *std::launder(&b));
}

BENCHMARK(integral_division_by_const);

/**
 *  An important optimization trick is that 32-bit integer division can be
 *  performed using 64-bit double-precision floating-point division. This
 *  technique takes advantage of the CPU's highly optimized floating-point
 *  division unit, reducing the operation's latency from approximately
 *  @b 2.5ns to @b 0.5ns.
 *
 *  Since 64-bit doubles can exactly represent all 32-bit signed integers,
 *  this method introduces @b no precision loss, making it a safe and efficient
 *  alternative when division performance is critical.
 *
 *  - The `float` can fit 24-bit integers exactly in its significand/mantissa.
 *  - The `double` can fit 52-bit integers exactly in its significand/mantissa.
 */
static void integral_division_with_floats(bm::State &state) {
    std::int32_t a = std::rand(), b = std::rand(), c = 0;
    for (auto _ : state)
        bm::DoNotOptimize(c = static_cast<std::int32_t>(static_cast<float>(++a) / static_cast<float>(++b)));
}

static void integral_division_with_doubles(bm::State &state) {
    std::int32_t a = std::rand(), b = std::rand(), c = 0;
    for (auto _ : state)
        bm::DoNotOptimize(c = static_cast<std::int32_t>(static_cast<double>(++a) / static_cast<double>(++b)));
}

BENCHMARK(integral_division_with_floats);
BENCHMARK(integral_division_with_doubles);

/**
 *  Understanding how compilation settings affect performance is crucial.
 *  The @b `-O3` optimization flag alone isn't always sufficient. Even when
 *  using compiler intrinsics like @b `__builtin_popcountll`, the actual
 *  implementation depends on the target CPU generation. If the CPU lacks
 *  a native Assembly instruction for population count, the compiler will
 *  fall back to a slower, software-emulated version.
 *
 *  To ensure optimal performance, we can use GCC attributes to specify
 *  the target CPU architecture at the function level. The only difference
 *  between the following functions is the applied target attribute,
 *  while the internal logic remains identical.
 */

#if defined(__GNUC__)

#if defined(__x86_64__) || defined(__i386__)
[[gnu::target("arch=core2")]]
int bits_popcount_emulated(std::uint64_t x) {
    return __builtin_popcountll(x);
}

[[gnu::target("arch=corei7")]]
int bits_popcount_native(std::uint64_t x) {
    return __builtin_popcountll(x);
}
#elif defined(__aarch64__)
[[gnu::target("arch=armv8-r")]]
int bits_popcount_emulated(std::uint64_t x) {
    return __builtin_popcountll(x);
}

[[gnu::target("arch=armv8-a")]]
int bits_popcount_native(std::uint64_t x) {
    return __builtin_popcountll(x);
}
#endif

static void bits_population_count_emulated(bm::State &state) {
    auto a = static_cast<std::uint64_t>(std::rand());
    for (auto _ : state) bm::DoNotOptimize(bits_popcount_emulated(++a));
}

BENCHMARK(bits_population_count_emulated);

static void bits_population_count_native(bm::State &state) {
    auto a = static_cast<std::uint64_t>(std::rand());
    for (auto _ : state) bm::DoNotOptimize(bits_popcount_native(++a));
}

BENCHMARK(bits_population_count_native);
#endif

/**
 *  The performance difference is substantial — a @b 3x improvement:
 *  - Core 2 variant: 2.4ns
 *  - Core i7 variant: 0.8ns
 *
 *  Fun fact: Only a few integer operations on select AMD CPUs can take as long
 *  as @b ~100 CPU cycles. This includes BMI2 bit-manipulation instructions such
 *  as @b `pdep` and @b `pext`, particularly on AMD Zen 1 and Zen 2 architectures.
 *
 *  @see BMI2 details: https://www.chessprogramming.org/BMI2
 */

#pragma endregion // Expensive Integer Operations

#pragma region Compute Bound Linear Algebra

/**
 *  Understanding common algorithmic design patterns across various computational
 *  complexity levels is invaluable. So far, most tasks we've examined have
 *  featured linear complexity in both space and time. Broadly, the following
 *  distinctions are useful:
 *
 *  - Sublinear (e.g., @b O(logN) ): Often found in search workloads, typically IO-bound.
 *  - Linear and sub-quadratic (e.g., @b O(N) to @b O(N*logN) ): Most conventional "coding" tasks.
 *  - Low polynomial (e.g., @b O(N^1.5) to @b O(N^4) ): Common in matrix operations and graph algorithms.
 *  - High polynomial and exponential (e.g., O(N^5) and @b beyond): Rarely practical to solve.
 *
 *  Among low-polynomial tasks, matrix operations stand out as particularly important.
 *  Matrix multiplication forms the foundation of linear algebra and is critical in
 *  fields such as artificial intelligence, computer graphics, and physics simulations.
 *  Given their significance, many CPUs provide native instructions for small matrix
 *  multiplications (e.g., 4x4 or 8x8). Larger matrix multiplications are decomposed
 *  into smaller ones to take advantage of these optimizations.
 *
 *  Let's emulate such operations and explore the underlying principles.
 */

struct f32x4x4_t {
    float scalars[4][4];
};

f32x4x4_t f32x4x4_matmul_kernel(f32x4x4_t const &a, f32x4x4_t const &b) noexcept {
    f32x4x4_t c {};
    // This code gets auto-vectorized regardless of the loop order,
    // be it "ijk", "ikj", "jik", "jki", "kij", or "kji".
    // That's not necessarily the case for other matrix sizes:
    // https://lemire.me/blog/2024/06/13/rolling-your-own-fast-matrix-multiplication-loop-order-and-vectorization/
    for (std::size_t i = 0; i != 4; ++i)
        for (std::size_t j = 0; j != 4; ++j)
            for (std::size_t k = 0; k != 4; ++k) c.scalars[i][j] += a.scalars[i][k] * b.scalars[k][j];

    return c;
}

static void f32x4x4_matmul(bm::State &state) {
    f32x4x4_t a, b, c;
    std::iota(&a.scalars[0][0], &a.scalars[0][0] + 16, 16);
    std::iota(&b.scalars[0][0], &b.scalars[0][0] + 16, 0);

    for (auto _ : state) bm::DoNotOptimize(c = f32x4x4_matmul_kernel(a, b));

    std::size_t tops_per_cycle = 4 * 4 * (4 /* multiplications */ + 3 /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
}

BENCHMARK(f32x4x4_matmul);

/**
 *  Multiplying two NxN matrices requires up to NxNxN multiplications and NxNx(N-1)
 *  additions. The asymptotic complexity is O(N^3), with the operation count scaling
 *  cubically with the matrix side. Surprisingly, the naive kernel is fully unrolled
 *  and vectorized by the compiler, achieving @b exceptional_performance:
 *  @b ~3.1ns for 112 arithmetic operations (64 multiplications + 48 additions).
 *
 *  Most of these operations are data-parallel (each cell is independent of others),
 *  enabling the CPU to execute them in parallel. Since the matrix size is small and
 *  known at compile time, the compiler optimizes via loop unrolling—a critical
 *  optimization technique every HPC developer should understand.
 *
 *  Every @b `for` loop is, in essence, a combination of a @b `goto` and an @b `if`.
 *  As we've seen in sections on recursion and branching, jumps and conditions introduce
 *  overhead. Knowing the loop bounds allows us to unroll them manually, expressing every
 *  operation explicitly.
 */

f32x4x4_t f32x4x4_matmul_unrolled_kernel(f32x4x4_t const &a_matrix, f32x4x4_t const &b_matrix) {
    f32x4x4_t c_matrix;
    float const(&a)[4][4] = a_matrix.scalars;
    float const(&b)[4][4] = b_matrix.scalars;
    float (&c)[4][4] = c_matrix.scalars;

    c[0][0] = a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0] + a[0][3] * b[3][0];
    c[0][1] = a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1] + a[0][3] * b[3][1];
    c[0][2] = a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2] + a[0][3] * b[3][2];
    c[0][3] = a[0][0] * b[0][3] + a[0][1] * b[1][3] + a[0][2] * b[2][3] + a[0][3] * b[3][3];

    c[1][0] = a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0] + a[1][3] * b[3][0];
    c[1][1] = a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1] + a[1][3] * b[3][1];
    c[1][2] = a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2] + a[1][3] * b[3][2];
    c[1][3] = a[1][0] * b[0][3] + a[1][1] * b[1][3] + a[1][2] * b[2][3] + a[1][3] * b[3][3];

    c[2][0] = a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0] + a[2][3] * b[3][0];
    c[2][1] = a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1] + a[2][3] * b[3][1];
    c[2][2] = a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2] + a[2][3] * b[3][2];
    c[2][3] = a[2][0] * b[0][3] + a[2][1] * b[1][3] + a[2][2] * b[2][3] + a[2][3] * b[3][3];

    c[3][0] = a[3][0] * b[0][0] + a[3][1] * b[1][0] + a[3][2] * b[2][0] + a[3][3] * b[3][0];
    c[3][1] = a[3][0] * b[0][1] + a[3][1] * b[1][1] + a[3][2] * b[2][1] + a[3][3] * b[3][1];
    c[3][2] = a[3][0] * b[0][2] + a[3][1] * b[1][2] + a[3][2] * b[2][2] + a[3][3] * b[3][2];
    c[3][3] = a[3][0] * b[0][3] + a[3][1] * b[1][3] + a[3][2] * b[2][3] + a[3][3] * b[3][3];

    return c_matrix;
}

static void f32x4x4_matmul_unrolled(bm::State &state) {
    f32x4x4_t a, b, c;
    std::iota(&a.scalars[0][0], &a.scalars[0][0] + 16, 16);
    std::iota(&b.scalars[0][0], &b.scalars[0][0] + 16, 0);

    for (auto _ : state) bm::DoNotOptimize(c = f32x4x4_matmul_unrolled_kernel(a, b));

    std::size_t tops_per_cycle = 4 * 4 * (4 /* multiplications */ + 3 /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
}

BENCHMARK(f32x4x4_matmul_unrolled);

/**
 *  The unrolled variant completes in @b 3.1ns, benefiting from auto-vectorization
 *  using SIMD. Modern CPUs leverage super-scalar execution, often called SIMD
 *  (Single Instruction, Multiple Data). These units operate on 128-, 256-, or
 *  512-bit words, containing multiple smaller components (e.g., 64-, 32-, 16-,
 *  or 8-bit integers or floats). While compilers handle auto-vectorization in
 *  many cases, they often fall short of manual optimizations. Achieving a 5x
 *  speedup is common with hand-tuned SIMD code, with some operations seeing
 *  10-100x improvements for certain data types.
 *
 *  @see "Understanding SIMD: Infinite Complexity of Trivial Problems"
 *       https://www.modular.com/blog/understanding-simd-infinite-complexity-of-trivial-problems
 *  @see "GCC Compiler vs Human - 119x Faster Assembly"
 *       https://ashvardanian.com/posts/gcc-12-vs-avx512fp16/
 *
 *  To push the limits of performance further, let's switch from scalar
 *  operations in the unrolled kernel to @b SSE4.1 SIMD instructions—among the
 *  earliest SIMD instruction sets available on most x86 CPUs—and explore how
 *  close we can get to the theoretical 100x improvement.
 */

#if defined(__SSE2__)
#include <smmintrin.h> // `_mm_dp_ps` and `_MM_TRANSPOSE4_PS`

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("sse2", "sse3", "sse4.1")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse2,sse3,sse4.1"))), apply_to = function)
#endif

f32x4x4_t f32x4x4_matmul_sse41_kernel(f32x4x4_t const &a, f32x4x4_t const &b) noexcept {
    f32x4x4_t c;
    // Load a continuous vector of 4x floats in a single instruction., invoked
    // by the `_mm_loadu_ps` intrinsic.
    __m128 a_row_0 = _mm_loadu_ps(&a.scalars[0][0]);
    __m128 a_row_1 = _mm_loadu_ps(&a.scalars[1][0]);
    __m128 a_row_2 = _mm_loadu_ps(&a.scalars[2][0]);
    __m128 a_row_3 = _mm_loadu_ps(&a.scalars[3][0]);

    // Load the columns of the matrix B, by loading the 4 rows and then
    // transposing with an SSE macro:
    // https://randombit.net/bitbashing/posts/integer_matrix_transpose_in_sse2.html
    __m128 b_col_0 = _mm_loadu_ps(&b.scalars[0][0]);
    __m128 b_col_1 = _mm_loadu_ps(&b.scalars[1][0]);
    __m128 b_col_2 = _mm_loadu_ps(&b.scalars[2][0]);
    __m128 b_col_3 = _mm_loadu_ps(&b.scalars[3][0]);
    _MM_TRANSPOSE4_PS(b_col_0, b_col_1, b_col_2, b_col_3);

    // Multiply A rows by B columns and store the result in C.
    // Use bitwise "OR" to aggregate dot products and store results.
    //
    // The individual dot products are calculated with the `_mm_dp_ps`
    // intrinsic, which is a dot product of two vectors, with the result stored
    // in a single float. The last argument is a mask, which specifies which
    // components of the vectors should be multiplied and added.
    __m128 c_row_0 = _mm_or_ps( //
        _mm_or_ps(_mm_dp_ps(a_row_0, b_col_0, 0xF1), _mm_dp_ps(a_row_0, b_col_1, 0xF2)),
        _mm_or_ps(_mm_dp_ps(a_row_0, b_col_2, 0xF4), _mm_dp_ps(a_row_0, b_col_3, 0xF8)));
    _mm_storeu_ps(&c.scalars[0][0], c_row_0);

    __m128 c_row_1 = _mm_or_ps( //
        _mm_or_ps(_mm_dp_ps(a_row_1, b_col_0, 0xF1), _mm_dp_ps(a_row_1, b_col_1, 0xF2)),
        _mm_or_ps(_mm_dp_ps(a_row_1, b_col_2, 0xF4), _mm_dp_ps(a_row_1, b_col_3, 0xF8)));
    _mm_storeu_ps(&c.scalars[1][0], c_row_1);

    __m128 c_row_2 = _mm_or_ps( //
        _mm_or_ps(_mm_dp_ps(a_row_2, b_col_0, 0xF1), _mm_dp_ps(a_row_2, b_col_1, 0xF2)),
        _mm_or_ps(_mm_dp_ps(a_row_2, b_col_2, 0xF4), _mm_dp_ps(a_row_2, b_col_3, 0xF8)));
    _mm_storeu_ps(&c.scalars[2][0], c_row_2);

    __m128 c_row_3 = _mm_or_ps( //
        _mm_or_ps(_mm_dp_ps(a_row_3, b_col_0, 0xF1), _mm_dp_ps(a_row_3, b_col_1, 0xF2)),
        _mm_or_ps(_mm_dp_ps(a_row_3, b_col_2, 0xF4), _mm_dp_ps(a_row_3, b_col_3, 0xF8)));
    _mm_storeu_ps(&c.scalars[3][0], c_row_3);

    return c;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma clang attribute pop
#endif

static void f32x4x4_matmul_sse41(bm::State &state) {
    f32x4x4_t a, b, c;
    std::iota(&a.scalars[0][0], &a.scalars[0][0] + 16, 16);
    std::iota(&b.scalars[0][0], &b.scalars[0][0] + 16, 0);

    for (auto _ : state) bm::DoNotOptimize(c = f32x4x4_matmul_sse41_kernel(a, b));

    std::size_t tops_per_cycle = 4 * 4 * (4 /* multiplications */ + 3 /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
}

BENCHMARK(f32x4x4_matmul_sse41);
#endif // defined(__SSE2__)

/**
 *  The result is @b 19.6ns compared to the @b 3.1ns from the unrolled kernel.
 *  It turns out we were not as clever as we thought. Disassembling the unrolled
 *  kernel reveals that the compiler was already optimizing it better than we did.
 *  Each line compiles into a series of efficient instructions like:
 *
 *      vmovss  xmm0, dword ptr [rdi]
 *      vmovss  xmm1, dword ptr [rdi + 4]
 *      vmulss  xmm1, xmm1, dword ptr [rsi + 16]
 *      vfmadd231ss     xmm1, xmm0, dword ptr [rsi]
 *      vmovss  xmm0, dword ptr [rdi + 8]
 *      vfmadd132ss     xmm0, xmm1, dword ptr [rsi + 32]
 *      vmovss  xmm1, dword ptr [rdi + 12]
 *      vfmadd132ss     xmm1, xmm0, dword ptr [rsi + 48]
 *      vmovss  dword ptr [rdx], xmm1
 *
 *  Instructions like `vfmadd132ss` and `vfmadd231ss` operating on @b `xmm`
 *  registers show how smart the compiler was at exploiting SIMD capabilities.
 *  But the game isn't over—there's still room to optimize for larger instruction
 *  sets.
 *
 *  @see Explore the unrolled kernel assembly on GodBolt:
 *       https://godbolt.org/z/bW5nnTKs1
 *  @see Explore instruction latencies on @b uops.info:
 *       https://uops.info/table.html
 *
 *  With AVX-512 on modern CPUs, we can fit an entire matrix into a single
 *  @b `zmm` register (512 bits wide). This Instruction Set Extension is available
 *  on Intel Skylake-X, Ice Lake, and AMD Zen4 CPUs, offering powerful functionality.
 *  However, on Zen4, AVX-512 is emulated as two 256-bit operations, so the performance
 *  isn't as strong as on Intel CPUs. Native support comes with Zen5.
 */
#if defined(__AVX512F__)
#include <immintrin.h> // `_mm512_loadu_ps`
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512bw", "avx512vl", "bmi2")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512bw,avx512vl,bmi2"))), apply_to = function)
#endif

f32x4x4_t f32x4x4_matmul_avx512_kernel(f32x4x4_t const &a, f32x4x4_t const &b) noexcept {
    __m512 a_mat = _mm512_loadu_ps(&a.scalars[0][0]);
    __m512 b_mat = _mm512_loadu_ps(&b.scalars[0][0]);

    __m512 a_vec_1 = _mm512_permute_ps(a_mat, 0x0);
    __m512 b_vec_1 = _mm512_broadcast_f32x4(_mm512_castps512_ps128(b_mat));
    __m512 c_vec = _mm512_mul_ps(a_vec_1, b_vec_1);

    __m512 a_vec_2 = _mm512_permute_ps(a_mat, 0x55);
    b_mat = _mm512_castsi512_ps(_mm512_alignr_epi64(_mm512_castps_si512(b_mat), _mm512_castps_si512(b_mat), 0x2));
    __m512 b_vec_2 = _mm512_broadcast_f32x4(_mm512_castps512_ps128(b_mat));
    c_vec = _mm512_fmadd_ps(a_vec_2, b_vec_2, c_vec);

    __m512 a_vec_3 = _mm512_permute_ps(a_mat, 0xAA);
    b_mat = _mm512_castsi512_ps(_mm512_alignr_epi64(_mm512_castps_si512(b_mat), _mm512_castps_si512(b_mat), 0x2));
    __m512 b_vec_3 = _mm512_broadcast_f32x4(_mm512_castps512_ps128(b_mat));
    c_vec = _mm512_fmadd_ps(a_vec_3, b_vec_3, c_vec);

    __m512 a_vec_4 = _mm512_permute_ps(a_mat, 0xFF);
    b_mat = _mm512_castsi512_ps(_mm512_alignr_epi64(_mm512_castps_si512(b_mat), _mm512_castps_si512(b_mat), 0x2));
    __m512 b_vec_4 = _mm512_broadcast_f32x4(_mm512_castps512_ps128(b_mat));
    c_vec = _mm512_fmadd_ps(a_vec_4, b_vec_4, c_vec);

    f32x4x4_t c;
    _mm512_storeu_ps(&c.scalars[0][0], c_vec);
    return c;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma clang attribute pop
#endif

static void f32x4x4_matmul_avx512(bm::State &state) {
    f32x4x4_t a, b, c;
    std::iota(&a.scalars[0][0], &a.scalars[0][0] + 16, 16);
    std::iota(&b.scalars[0][0], &b.scalars[0][0] + 16, 0);

    for (auto _ : state) bm::DoNotOptimize(c = f32x4x4_matmul_avx512_kernel(a, b));

    std::size_t tops_per_cycle = 4 * 4 * (4 /* multiplications */ + 3 /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
}
BENCHMARK(f32x4x4_matmul_avx512);

#endif // defined(__AVX512F__)

/**
 *  The result is @b 3.65ns on Intel Xeon 4, against @b 3.68ns for the unrolled
 *  scalar version — under 1% apart, so AVX-512 buys nothing here. To fully
 *  leverage it, we need larger matrices where horizontal reductions don't
 *  dominate latency. For small sizes like 4x4, the wide ZMM registers aren't
 *  fully utilized.
 *
 *  As an exercise, try implementing matrix multiplication for 3x3 matrices.
 *  Despite requiring fewer operations (27 multiplications and 18 additions
 *  compared to 64 multiplications and 48 additions for 4x4), the compiler
 *  may peak at @b 5.3ns — whopping @b 71% slower for a @b 60% smaller task!
 *
 *  AVX-512 includes advanced instructions like `_mm512_mask_compressstoreu_ps`
 *  and `_mm512_maskz_expandloadu_ps`, which could be used with a mask like
 *  @b 0b0000'0111'0111'0111 to handle 3x3 matrices. However, their high latency
 *  means the performance will still degrade—@b around 5ns in practice.
 *
 *  Benchmark everything! Don't assume less work translates to faster execution.
 *  Read the specs of your hardware to understand it's theoretical upper limits,
 *  and double-check them with stress-tests. Pure @b Assembly is perfect for this!
 *
 *  Let's implement a few simple Assembly kernels for Fused-Multiply-Add @b (FMA)
 *  operations, assuming the data is already in our registers and aligned and
 *  represents a small slice of a very large matrix. That way we can infer the
 *  theoretical upper bounds for matrix multiplication throughput on our CPU.
 */

typedef std::uint32_t (*theoretic_tops_kernel_t)(void);
typedef void (*theoretic_tops_prepare_t)(void);

static void theoretic_tops(                        //
    bm::State &state,                              //
    theoretic_tops_kernel_t theoretic_tops_kernel, //
    theoretic_tops_prepare_t prepare = nullptr) {

    // If there is some preparation to be done, do it.
    if (prepare) try {
            prepare();
        }
        catch (std::exception const &e) {
            state.SkipWithError(e.what());
            return;
        }

    // Each kernel returns the number of TOPS.
    std::size_t tops = 0;
    for (auto _ : state) bm::DoNotOptimize(tops = theoretic_tops_kernel());
    //! Benchmark already sums this across threads; scaling by `state.threads()` would double-count.
    state.counters["TOP"] = bm::Counter(tops * state.iterations() * 1.0, bm::Counter::kIsRate);
}

/**
 *  Denormals are the single biggest confounder in these kernels. They never
 *  load their inputs, operating on whatever the caller left in the registers,
 *  and a stray denormal drags the whole loop into microcode assists. On
 *  Intel Xeon 4 `tops_f64_avx512fma` reports @b 2.7 GFLOP/s with the flags
 *  below cleared, against @b 66 with them set — a 24x swing that has nothing
 *  to do with the instruction under test.
 */
#if defined(__AVX512F__) || defined(__AVX2__)
void configure_x86_denormals(void) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);         // Flush results to zero
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON); // Treat denormal inputs as zero
}
#elif defined(__aarch64__) && !defined(_MSC_VER)
void configure_arm_denormals(void) {
    std::uint64_t flags;
    asm volatile("mrs %0, fpcr" : "=r"(flags));
    flags |= (1ull << 24) | (1ull << 19); // `FZ` for f32 and f64, `FZ16` for f16
    asm volatile("msr fpcr, %0" ::"r"(flags));
}
#endif

/**
 *  Assuming we are not aiming for dynamic dispatch, we can simply check for
 *  the available features at compile time with more preprocessing directives:
 *
 *  To list all available macros for x86, take a recent compiler, like GCC, and run:
 *       gcc -march=sapphirerapids -dM -E - < /dev/null | egrep "SSE|AVX" | sort
 *  On Arm machines you may want to check for other flags:
 *       gcc -march=native -dM -E - < /dev/null | egrep "NEON|SVE|FP16|FMA" | sort
 *
 *  @see Arm Feature Detection: https://developer.arm.com/documentation/101028/0010/Feature-test-macros
 */
#if !defined(_MSC_VER)
#if defined(__AVX512F__)
extern "C" std::uint32_t tops_f64_avx512ma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx512ma, tops_f64_avx512ma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx512ma, tops_f64_avx512ma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f64_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx512fma, tops_f64_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx512fma, tops_f64_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());

extern "C" std::uint32_t tops_f32_avx512ma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx512ma, tops_f32_avx512ma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx512ma, tops_f32_avx512ma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f32_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx512fma, tops_f32_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx512fma, tops_f32_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AVX512F__)

#if defined(__AVX512FP16__)
extern "C" std::uint32_t tops_f16_avx512ma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f16_avx512ma, tops_f16_avx512ma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f16_avx512ma, tops_f16_avx512ma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f16_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f16_avx512fma, tops_f16_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f16_avx512fma, tops_f16_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AVX512FP16__)

#if defined(__AVX512BF16__)
extern "C" std::uint32_t tops_bf16_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, bf16_avx512fma, tops_bf16_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, bf16_avx512fma, tops_bf16_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AVX512BF16__)

#if defined(__AVX512VNNI__)
extern "C" std::uint32_t tops_i16_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, i16_avx512fma, tops_i16_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, i16_avx512fma, tops_i16_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_i7_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, i7_avx512fma, tops_i7_avx512fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, i7_avx512fma, tops_i7_avx512fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AVX512VNNI__)

#if defined(__AVX2__)
extern "C" std::uint32_t tops_f64_avx2ma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx2ma, tops_f64_avx2ma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx2ma, tops_f64_avx2ma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f64_avx2fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx2fma, tops_f64_avx2fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f64_avx2fma, tops_f64_avx2fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f32_avx2ma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx2ma, tops_f32_avx2ma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx2ma, tops_f32_avx2ma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f32_avx2fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx2fma, tops_f32_avx2fma_asm_kernel, configure_x86_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f32_avx2fma, tops_f32_avx2fma_asm_kernel, configure_x86_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AVX2__)

#if defined(__ARM_NEON)
extern "C" std::uint32_t tops_f64_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f64_neon, tops_f64_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f64_neon, tops_f64_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_f32_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f32_neon, tops_f32_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f32_neon, tops_f32_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__ARM_NEON)

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
extern "C" std::uint32_t tops_f16_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, f16_neon, tops_f16_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, f16_neon, tops_f16_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
extern "C" std::uint32_t tops_bf16_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, bf16_neon, tops_bf16_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, bf16_neon, tops_bf16_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)

#if defined(__ARM_FEATURE_DOTPROD)
extern "C" std::uint32_t tops_i8_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, i8_neon, tops_i8_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, i8_neon, tops_i8_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_u8_neon_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, u8_neon, tops_u8_neon_asm_kernel, configure_arm_denormals)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, u8_neon, tops_u8_neon_asm_kernel, configure_arm_denormals)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__ARM_FEATURE_DOTPROD)
#endif // !defined(_MSC_VER)

#if defined(__AMX_TILE__)
/**
 *  Most modern chip vendors introduce specialized instructions for matrix
 *  multiplications! On Intel (unlike AMD), they are called Advanced Matrix
 *  Extensions @b (AMX).
 *
 *  There are 8 specialized @b TMM registers, most compilers don't even have
 *  working intrinsics for them, but even writing Assembly is not enough to
 *  use them - you need to instruct the Linux kernel to enable them.
 */

bool enable_amx() {
    constexpr int _SYS_arch_prctl = 158;
    constexpr int ARCH_REQ_XCOMP_PERM = 0x1023;
    constexpr int ARCH_GET_XCOMP_PERM = 0x1022;
    constexpr int XFEATURE_XTILEDATA = 18;
    constexpr int XFEATURE_XTILECFG = 17;
    constexpr unsigned long XFEATURE_MASK_XTILE = (1UL << XFEATURE_XTILECFG) | (1UL << XFEATURE_XTILEDATA);
    unsigned long bitmask = 0;

    // Request `XTILEDATA` permission
    if (syscall(_SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0) return false;
    // Validate `XTILEDATA` and `XTILECFG` permissions
    if (syscall(_SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask) != 0) return false;
    return (bitmask & XFEATURE_MASK_XTILE) != 0;
}

void configure_amx() {
    if (!enable_amx()) throw std::runtime_error("AMX not enabled!");

    // Using Intel AMX instructions we can perform 16x32x16 brain-float
    // multiplication using specialized matrix-multiplication hardware,
    // accumulating the results in a 16x16 single-precision matrix.
    // Alternatively we can perform 16x64x16 `int8` multiplications.
    alignas(64) char tiles_config[64];

    // Memset in one cycle, like a boss :)
    // As opposed to: `std::memset(tiles_config, 0, sizeof(tiles_config))`.
    _mm512_storeu_si512((__m512i *)tiles_config, _mm512_setzero_si512());

    // Only one palette is currently supported:
    std::uint8_t *palette_id_ptr = (std::uint8_t *)(&tiles_config[0]);
    *palette_id_ptr = 1;

    // The geniuses behind AMX decided to use different precisions for
    // the rows and columns. Wasted 2 hours of my life not noticing this!
    std::uint16_t *tiles_colsb_ptr = (std::uint16_t *)(&tiles_config[16]);
    std::uint8_t *tiles_rows_ptr = (std::uint8_t *)(&tiles_config[48]);

    // Important to note, AMX doesn't care about the real shape of our matrix,
    // it only cares about it's own tile shape. Keep it simple, otherwise
    // the next person reading this will be painting the walls with their brains :)
    tiles_rows_ptr[0] = tiles_rows_ptr[1] = tiles_rows_ptr[2] = tiles_rows_ptr[3] = 16;
    tiles_colsb_ptr[0] = tiles_colsb_ptr[1] = tiles_colsb_ptr[2] = tiles_colsb_ptr[3] = 64;
    // If you forget to set any one of those, you'll see an "Illegal Instruction"!
    tiles_rows_ptr[4] = tiles_rows_ptr[5] = tiles_rows_ptr[6] = tiles_rows_ptr[7] = 16;
    tiles_colsb_ptr[4] = tiles_colsb_ptr[5] = tiles_colsb_ptr[6] = tiles_colsb_ptr[7] = 64;

    // We will use 4 registers for inputs, and 4 registers for outputs
    _tile_loadconfig(&tiles_config);
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
}

#if defined(__AMX_BF16__)
extern "C" std::uint32_t tops_bf16_amx_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, bf16_amx, tops_bf16_amx_asm_kernel, configure_amx)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, bf16_amx, tops_bf16_amx_asm_kernel, configure_amx)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AMX_BF16__)

#if defined(__AMX_INT8__)
extern "C" std::uint32_t tops_u8_amx_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, u8_amx, tops_u8_amx_asm_kernel, configure_amx)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, u8_amx, tops_u8_amx_asm_kernel, configure_amx)
    ->MinTime(10)
    ->Threads(physical_cores());
extern "C" std::uint32_t tops_i8_amx_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, i8_amx, tops_i8_amx_asm_kernel, configure_amx)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, i8_amx, tops_i8_amx_asm_kernel, configure_amx)
    ->MinTime(10)
    ->Threads(physical_cores());
#endif // defined(__AMX_INT8__)

#endif // defined(__AMX_TILE__)

/**
 *  For starters, Nvidia H100, the most common GPU in current HPC workloads,
 *  claims the following numbers for its scalar operations and tensor cores:
 *
 *                  Scalar Operations       Tensor Operations
 *
 *  - `f64`:        @b 34 T                 @b 67 T
 *  - `f32`:        @b 67 T                 @b 989 T
 *  - `bf16`:                               @b 1.9 P
 *  - `f16`:                                @b 2.9 P
 *  - `i8`:                                 @b 3.9 P
 *
 *  This requires up to 700 W of power. A typical high-end server CPU uses
 *  under 500 W of power, and has similar number of cores to the GPUs number
 *  of Streaming Multiprocessors @b (SMs). The CPU can also run at a higher
 *  frequency, and has a larger cache, which is crucial for many workloads.
 *  On a single CPU core, we can achieve the following FMA throughput:
 *
 *                              Intel Xeon 4      Apple M5 Pro
 *    @b FMA in AVX-512 & NEON:
 *    - `f64`:                  @b 66 G           @b 42 G
 *    - `f32`:                  @b 129 G          @b 82 G
 *    - `bf16`:                 @b 95 G           @b 68 G ²
 *    - `f16`:                  @b 296 G 🤯🤯      @b 167 G
 *    - `i16`:                  @b 293 G 🤯🤯      -
 *    - `i7`: ¹                 @b 572 G          -
 *    - `i8`, `u8`:             -                 @b 340 G
 *    @b Mat-Mul in AMX & SME:
 *    - `bf16`:                 @b 3.0 T          -
 *    - `i8`, `u8`:             @b 6.4 T 🤯🤯🤯    -
 *
 *  Across every core of the same machines — 16 Xeon 4 cores against an 18-core
 *  M5 Pro, 6 performance and 12 efficiency:
 *
 *                              Intel Xeon 4      Apple M5 Pro
 *    @b FMA in AVX-512 & NEON:
 *    - `f64`:                  @b 683 G          @b 646 G
 *    - `f32`:                  @b 1.4 T          @b 1.3 T
 *    - `bf16`:                 @b 811 G          @b 1.0 T ²
 *    - `f16`:                  @b 3.5 T          @b 2.6 T
 *    - `i16`:                  @b 3.5 T          -
 *    - `i7`:                   @b 6.8 T          -
 *    - `i8`, `u8`:             -                 @b 5.3 T
 *    @b Mat-Mul in AMX & SME:
 *    - `bf16`:                 @b 23.5 T         -
 *    - `i8`, `u8`:             @b 48.4 T 🤯🤯🤯   -
 *
 *  > ¹ AVX-512's `i8` by `u8` multiplication instructions look unusable for real
 *      8-bit problems, and are obviously handy for 7-bit representations. Algebra
 *      makes them general: `a XOR 0x80` reinterprets a signed operand as unsigned,
 *      so `SUM a[i] * b[i]` becomes `SUM (a[i] + 128) * b[i] - 128 * SUM b[i]`,
 *      and `SUM b` is a property of `b` alone — precompute it once per vector.
 *      @see NumKong's `nk_dot_i8_icelake`:
 *      https://github.com/ashvardanian/NumKong/blob/a35ddcdeefa511d34838b04134080e6a416ffacf/include/numkong/dot/icelake.h#L99-L156
 *  > ² `BFMMLA` retires the same 32 operations as `SDOT`, yet takes 5x longer per
 *      instruction on Apple silicon. `SME` is the matrix path there, not NEON.
 *
 *  The Fused-Multiply-Add performance should be higher than separate Multiply
 *  and Add operations. Moreover, there is no direct support for `bf16` math
 *  in x86, so for some numeric types FMA is the only option.
 */

#pragma endregion // Compute Bound Linear Algebra

#pragma region // Port Interleaving and Latency Hiding

/**
 *  You may have noticed, that we sometimes have multiple pieces of silicon
 *  with same functionality. If we know that different instructions are
 *  executed on different ports (or execution units), we can interleave them
 *  saturating the CPU even further!
 */

#if defined(__AVX512VNNI__) && defined(__AMX_INT8__)

extern "C" std::uint32_t tops_i7_amx_avx512fma_asm_kernel(void);
BENCHMARK_CAPTURE(theoretic_tops, i7_amx_avx512, tops_i7_amx_avx512fma_asm_kernel, configure_amx)->MinTime(10);
BENCHMARK_CAPTURE(theoretic_tops, i7_amx_avx512, tops_i7_amx_avx512fma_asm_kernel, configure_amx)
    ->MinTime(10)
    ->Threads(physical_cores());

#endif // defined(__AVX512VNNI__) && defined(__AMX_INT8__)

/**
 *  Combining "AMX_INT8" and "AVX512_VNNI" instructions, we can grow
 *  from 7.5 Tera-OPS and 708 Giga-OPS to @b 7.8 Tera-OPS. Granted, its not
 *  a life-altering improvement, but in other applications it could be!
 *
 *  A great can be CRC32 hashing, combining dedicated `CRC32` and `VPCLMULQDQ`
 *  instructions to achieve 31 GB/s throughput, hiding the latency of some
 *  instructions while others execute on a different port.
 *
 *  - `CRC32 (R64, R64)`: 3 cycle latency on port 1 on Intel Ice Lake.
 *  - `VPCLMULQDQ (ZMM, ZMM, ZMM, I8)`: 8 cycle latency, which starts execution
 *    on ports 0 or 5 and retires from port 5 on the same CPU.
 *
 *  @see "Faster CRC32-C on x86" by Peter Cawley:
 *       https://www.corsix.org/content/fast-crc32c-4k
 *       https://github.com/corsix/fast-crc32
 */

#pragma endregion // Port Interleaving and Latency Hiding

#pragma region GPGPU Programming

#if USE_NVIDIA_CCCL
#include <cuda.h>
#include <cuda_runtime.h>

/**
 *  Different generations of matrix multiplication instructions on GPUs use
 *  different synchronization/cooperation scales across generations.
 */
enum class tensor_core_scale_t : int {
    unknown_k = 0,

    /**
     *  Before Volta, individual CUDA cores would compute matrix multiplication
     *  as many individual scalar FMA operations over tiles in shared cache.
     *  Applies to SM levels @b <7.0.
     */
    single_k = 1,
    /**
     *  On Volta and newer, 8 consecutive threads compute the MMA together.
     *  Applies to SM level @b ≥7.0.
     */
    quadpair_k = 8,
    /**
     *  On Ampere and newer, 32 consecutive threads in a single warp compute
     *  WMMA together. Applies to SM level @b ≥8.0.
     */
    warp_k = 32,
    /**
     *  On Hopper and newer, 128 consecutive threads in 4 consecutive warps
     *  compute larger Warp Group MMA together. Applies to SM level @b ≥9.0.
     */
    warpgroup_k = 128,

};

tensor_core_scale_t tensor_core_scale(int sm_capability) {
    if (sm_capability >= 90) return tensor_core_scale_t::warpgroup_k;
    if (sm_capability >= 80) return tensor_core_scale_t::warp_k;
    if (sm_capability >= 70) return tensor_core_scale_t::quadpair_k;
    return tensor_core_scale_t::single_k;
}

/**
 *  @brief Runs the benchmark loop for precompiled CUDA C++ kernels using
 *  the high-level @b runtime API. It counts TOPS (Tensor Operations Per
 *  Second) as the number of scalar multiplications in $A * B$, ignoring
 *  the $D$ additive part of $A * B + D$.
 *
 *  @param m,n,k Dimensions of matrices multiplied by one instruction.
 *  @param required_capability GPU's Streaming Multiprocessor generation needed.
 *  @param scale Number of threads in each block, computing MMA collectively.
 */
static void theoretic_tops_cuda(                   //
    bm::State &state, __global__ void (*kernel)(), //
    std::size_t m, std::size_t n, std::size_t k,   //
    int required_capability,                       //
    std::size_t repetitions,                       //
    tensor_core_scale_t scale = tensor_core_scale_t::unknown_k) {

    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, 0);
    int const blocks = properties.multiProcessorCount;
    // On Hopper and newer, 4 warps need to synchronize WGMMAs.
    int const threads_per_block = properties.warpSize * 4;
    if (scale == tensor_core_scale_t::unknown_k) scale = tensor_core_scale(required_capability);

    for (auto _ : state) {
        // A typical CUDA kernel invocation would look like this:
        //
        //      kernel<<<blocks, threads_per_block>>>();
        //
        // However, that syntactic sugar will break compilation, unless we use
        // NVCC. Instead we can use the CUDA API directly:
        void *kernel_args = nullptr;
        cudaError_t error = cudaLaunchKernel( //
            kernel,                           // kernel function pointer
            dim3(blocks),                     // grid dimensions
            dim3(threads_per_block),          // block dimensions
            &kernel_args,                     // kernel arguments
            0,                                // shared memory size
            0);                               // default stream
        if (error != cudaSuccess) state.SkipWithError("CUDA error after kernel launch: "s + cudaGetErrorString(error));
        cudaDeviceSynchronize();
    }

    std::size_t const threads = static_cast<std::size_t>(blocks * threads_per_block);
    std::size_t const tops_per_cycle = m * n * k * 2 * repetitions;
    std::size_t const tops_per_gpu = tops_per_cycle * threads / static_cast<std::size_t>(scale);
    state.counters["TOP"] = benchmark::Counter(tops_per_gpu * state.iterations(), benchmark::Counter::kIsRate);
}

extern __global__ void tops_f32f32_sm60fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_f64f64_sm60fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_i32i32_sm60fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_i64i64_sm60fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_u8u32_sm60fma_16x16x64_loop128_cuda_kernel();
extern __global__ void tops_u24u32_sm60fma_16x16x16_loop128_cuda_kernel();

BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, f32f32_sm60fma, tops_f32f32_sm60fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, f64f64_sm60fma, tops_f64f64_sm60fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, i32i32_sm60fma, tops_i32i32_sm60fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, i64i64_sm60fma, tops_i64i64_sm60fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                       //
    theoretic_tops_cuda, u8u32_sm60fma, tops_u8u32_sm60fma_16x16x64_loop128_cuda_kernel, //
    16, 16, 64, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, u24u32_sm60fma, tops_u24u32_sm60fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 60, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);

extern __global__ void tops_f16f16_sm70fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_f16f16_sm70wmma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_f16f32_sm70wmma_16x16x16_loop128_cuda_kernel();

BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, f16f16_sm60fma, tops_f16f16_sm70fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 70, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                           //
    theoretic_tops_cuda, f16f16_sm70wmma, tops_f16f16_sm70wmma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 70, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                           //
    theoretic_tops_cuda, f16f32_sm70wmma, tops_f16f32_sm70wmma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 70, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

extern __global__ void tops_u8i32_sm75wmma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_u4i32_sm75wmma_8x8x32_loop128_cuda_kernel();
extern __global__ void tops_b1i32xor_sm75wmma_8x8x128_loop128_cuda_kernel();

BENCHMARK_CAPTURE(                                                                         //
    theoretic_tops_cuda, u8i32_sm75wmma, tops_u8i32_sm75wmma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 75, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                       //
    theoretic_tops_cuda, u4i32_sm75wmma, tops_u4i32_sm75wmma_8x8x32_loop128_cuda_kernel, //
    8, 8, 32, 75, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                              //
    theoretic_tops_cuda, b1i32xor_sm75wmma, tops_b1i32xor_sm75wmma_8x8x128_loop128_cuda_kernel, //
    8, 8, 128, 75, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

extern __global__ void tops_bf16bf16_sm80fma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_bf16f32_sm80wmma_16x16x16_loop128_cuda_kernel();
extern __global__ void tops_tf32f32_sm80wmma_16x16x8_loop128_cuda_kernel();
extern __global__ void tops_f64f64_sm80wmma_8x8x4_loop128_cuda_kernel();
extern __global__ void tops_b1i32and_sm80wmma_8x8x128_loop128_cuda_kernel();

BENCHMARK_CAPTURE(                                                                             //
    theoretic_tops_cuda, bf16bf16_sm60fma, tops_bf16bf16_sm80fma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 75, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                             //
    theoretic_tops_cuda, bf16f32_sm80wmma, tops_bf16f32_sm80wmma_16x16x16_loop128_cuda_kernel, //
    16, 16, 16, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                            //
    theoretic_tops_cuda, tf32f32_sm80wmma, tops_tf32f32_sm80wmma_16x16x8_loop128_cuda_kernel, //
    16, 16, 8, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                        //
    theoretic_tops_cuda, f64f64_sm80wmma, tops_f64f64_sm80wmma_8x8x4_loop128_cuda_kernel, //
    8, 8, 4, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                              //
    theoretic_tops_cuda, b1i32and_sm80wmma, tops_b1i32and_sm80wmma_8x8x128_loop128_cuda_kernel, //
    8, 8, 128, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

extern __global__ void tops_f16f32_sm90wgmma_64x256x16_loop128_cuda_kernel();
extern __global__ void tops_bf16f32_sm90wgmma_64x256x16_loop128_cuda_kernel();
extern __global__ void tops_tf32f32_sm90wgmma_64x256x8_loop128_cuda_kernel();

BENCHMARK_CAPTURE(                                                                              //
    theoretic_tops_cuda, f16f32_sm90wgmma, tops_f16f32_sm90wgmma_64x256x16_loop128_cuda_kernel, //
    64, 256, 16, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                                //
    theoretic_tops_cuda, bf16f32_sm90wgmma, tops_bf16f32_sm90wgmma_64x256x16_loop128_cuda_kernel, //
    64, 256, 16, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                               //
    theoretic_tops_cuda, tf32f32_sm90wgmma, tops_tf32f32_sm90wgmma_64x256x8_loop128_cuda_kernel, //
    64, 256, 8, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);

extern __global__ void tops_u16u32_sm90dpx_16x16x32_loop128_floyd_warshall_cuda_kernel();
extern __global__ void tops_i16i32_sm90dpx_16x16x32_loop128_needleman_wunsch_cuda_kernel();
extern __global__ void tops_i32i32_sm90dpx_16x16x16_loop128_smith_waterman_cuda_kernel();

BENCHMARK_CAPTURE(                                                                                        //
    theoretic_tops_cuda, u16u32_sm90dpx, tops_u16u32_sm90dpx_16x16x32_loop128_floyd_warshall_cuda_kernel, //
    16, 16, 32, 90, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                                          //
    theoretic_tops_cuda, i16i32_sm90dpx, tops_i16i32_sm90dpx_16x16x32_loop128_needleman_wunsch_cuda_kernel, //
    16, 16, 32, 90, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);
BENCHMARK_CAPTURE(                                                                                        //
    theoretic_tops_cuda, i32i32_sm90dpx, tops_i32i32_sm90dpx_16x16x16_loop128_smith_waterman_cuda_kernel, //
    16, 16, 16, 90, 128, tensor_core_scale_t::single_k)
    ->MinTime(10);

#include <filesystem> // `std::filesystem::absolute` to locate PTX IR file

/**
 *  @brief Runs the benchmark loop for precompiled CUDA C++ kernels using
 *  the low-level @b driver API. It counts TOPS (Tensor Operations Per
 *  Second) as the number of scalar multiplications in $A * B$, ignoring
 *  the $D$ additive part of $A * B + D$.
 *
 *  @param m,n,k Dimensions of matrices multiplied by one instruction.
 *  @param required_capability GPU's Streaming Multiprocessor generation needed.
 *
 *  @param file_name The name of the @b `.ptx` file in current directory.
 *  @param kernel_name The name of a specific @b `.visible` entry function.
 *  @param scale Number of threads in each block, computing MMA collectively.
 */
static void theoretic_tops_ptx(                  //
    bm::State &state,                            //
    std::string file_name,                       //
    std::string kernel_name,                     //
    std::size_t m, std::size_t n, std::size_t k, //
    int required_capability,                     //
    std::size_t repetitions,                     //
    tensor_core_scale_t scale = tensor_core_scale_t::unknown_k) {

    // Resolve the absolute path to the PTX file
    std::string ptx_file = file_name;
    std::filesystem::path ptx_path = std::filesystem::absolute(ptx_file);
    if (!std::filesystem::exists(ptx_path)) {
        state.SkipWithError("Failed to find PTX file.");
        return;
    }
    ptx_file = ptx_path.string();

    CUdevice device = 0;
    CUcontext context = nullptr;
    CUmodule module_ = nullptr;
    CUfunction kernel = nullptr;
    CUresult result = CUDA_SUCCESS;
    auto last_error_string = [&result]() -> std::string {
        char const *error_string = nullptr;
        cuGetErrorString(result, &error_string);
        return error_string;
    };

    // Initialize CUDA
    result = cuInit(0);
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to initialize CUDA: " + last_error_string());
        return;
    }

    // Get the first device
    result = cuDeviceGet(&device, 0);
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to get CUDA device: " + last_error_string());
        return;
    }

    // Reset its error!
    cuDevicePrimaryCtxReset(device);

    // Get compute capability
    int capability_major = 0, capability_minor = 0;
    result = cuDeviceGetAttribute(&capability_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    result = cuDeviceGetAttribute(&capability_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to query compute capability: " + last_error_string());
        return;
    }

    int const capability = capability_major * 10 + capability_minor;
    if (capability < required_capability) {
        std::string error_msg =
            "Insufficient compute capability. Required: " + std::to_string(required_capability / 10) + "." +
            std::to_string(required_capability % 10) + ", Detected: " + std::to_string(capability_major) + "." +
            std::to_string(capability_minor);
        state.SkipWithError(error_msg.c_str());
        return;
    }

    // Create context
    int context_flags = 0; // CU_CTX_SCHED_SPIN | CU_CTX_LMEM_RESIZE_TO_MAX | CU_CTX_SYNC_MEMOPS;
    result = cuCtxCreate(&context, context_flags, device);
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to create CUDA context: " + last_error_string());
        return;
    }

    // Load the PTX file and JIT it!
    // If the compilation is taking long, consider using the `CUDA_CACHE_PATH`
    // environment variable to cache already compiled modules:
    // https://developer.nvidia.com/blog/cuda-pro-tip-understand-fat-binaries-jit-caching/
    result = cuModuleLoad(&module_, ptx_file.c_str());
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to load PTX file: " + last_error_string());
        cuCtxDestroy(context);
        return;
    }

    // Access the kernel function
    result = cuModuleGetFunction(&kernel, module_, kernel_name.c_str());
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to get kernel function from PTX file: " + last_error_string());
        cuModuleUnload(module_);
        cuCtxDestroy(context);
        return;
    }

    // Query device properties
    int num_sms = 0;
    int warp_size = 0;
    result = cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
    result = cuDeviceGetAttribute(&warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, device);
    if (result != CUDA_SUCCESS) {
        state.SkipWithError("Failed to query device properties: " + last_error_string());
        cuCtxDestroy(context);
        return;
    }

    // Set kernel launch configuration, same way as in `theoretic_tops_cuda`.
    dim3 grid_dim(num_sms);
    dim3 block_dim(warp_size * 4);
    void *kernel_args[] = {nullptr};

    // We need shared memory for matrix multiplications on Hopper:
    // - on V100 we have 96 KB per SM
    // - on H100 we have 228 KB per SM
    unsigned int shared_memory = 0; // 32 * 1024;
    if (scale == tensor_core_scale_t::unknown_k) scale = tensor_core_scale(required_capability);

    for (auto _ : state) {
        result = cuLaunchKernel(                   //
            kernel,                                //
            grid_dim.x, grid_dim.y, grid_dim.z,    //
            block_dim.x, block_dim.y, block_dim.z, //
            shared_memory, nullptr, kernel_args, nullptr);
        if (result != CUDA_SUCCESS) {
            state.SkipWithError("Failed to launch the kernel: " + last_error_string());
            break;
        }
        result = cuCtxSynchronize();
        if (result != CUDA_SUCCESS) {
            state.SkipWithError("Failed while running the kernel: " + last_error_string());
            break;
        }
    }

    std::size_t const threads = static_cast<std::size_t>(grid_dim.x * block_dim.x);
    std::size_t const tops_per_cycle = m * n * k * 2 * repetitions;
    std::size_t const tops_per_gpu = tops_per_cycle * threads / static_cast<std::size_t>(scale);
    state.counters["TOP"] = benchmark::Counter(tops_per_gpu * state.iterations(), benchmark::Counter::kIsRate);

    // Clean up
    cuModuleUnload(module_);
    cuCtxDestroy(context);
}

BENCHMARK_CAPTURE(                                                        //
    theoretic_tops_ptx, f16f16_sm70mma,                                   //
    "less_slow_sm70.ptx", "tops_f16f16_sm70mma_8x8x4_loop128_ptx_kernel", //
    16, 16, 16, 70, 128, tensor_core_scale_t::quadpair_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                        //
    theoretic_tops_ptx, f16f32_sm70mma,                                   //
    "less_slow_sm70.ptx", "tops_f16f32_sm70mma_8x8x4_loop128_ptx_kernel", //
    16, 16, 16, 70, 128, tensor_core_scale_t::quadpair_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                            //
    theoretic_tops_ptx, f16f16_sm80wmma,                                      //
    "less_slow_sm80.ptx", "tops_f16f16_sm80wmma_16x16x16_loop128_ptx_kernel", //
    16, 16, 16, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                            //
    theoretic_tops_ptx, f16f32_sm80wmma,                                      //
    "less_slow_sm80.ptx", "tops_f16f32_sm80wmma_16x16x16_loop128_ptx_kernel", //
    16, 16, 16, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                        //
    theoretic_tops_ptx, f64f64_sm80mma,                                   //
    "less_slow_sm80.ptx", "tops_f64f64_sm80mma_8x8x4_loop128_ptx_kernel", //
    8, 8, 4, 80, 128, tensor_core_scale_t::quadpair_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                            //
    theoretic_tops_ptx, tf32f32_sm80wmma,                                     //
    "less_slow_sm80.ptx", "tops_tf32f32_sm80wmma_16x16x8_loop128_ptx_kernel", //
    16, 16, 8, 80, 128, tensor_core_scale_t::warp_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                             //
    theoretic_tops_ptx, f16f32_sm90wgmma,                                      //
    "less_slow_sm90a.ptx", "tops_f16f32_sm90tc_m64n256k16_loop128_ptx_kernel", //
    64, 256, 16, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                              //
    theoretic_tops_ptx, bf16f32_sm90wgmma,                                      //
    "less_slow_sm90a.ptx", "tops_bf16f32_sm90tc_m64n256k16_loop128_ptx_kernel", //
    64, 256, 16, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                             //
    theoretic_tops_ptx, tf32f32_sm90wgmma,                                     //
    "less_slow_sm90a.ptx", "tops_tf32f32_sm90tc_m64n256k8_loop128_ptx_kernel", //
    64, 256, 8, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);

BENCHMARK_CAPTURE(                                                                //
    theoretic_tops_ptx, b1i32and_sm90wgmma,                                       //
    "less_slow_sm90a.ptx", "tops_b1i32and_sm90tc_m64n256k256_loop128_ptx_kernel", //
    64, 256, 256, 90, 128, tensor_core_scale_t::warpgroup_k)
    ->MinTime(10);

/**
 *  The results on H200 are quite interesting.
 *
 *  - The identical SM 70 and SM 90 will compile to the same SASS and will have
 *    the same throughput of around 150 TOPs, or only around @b 15% of the
 *    number recommended in the datasheet. Similar for double-precision.
 *
 *  - The highest-precision "properly accelerated" type - TF32, will yield only
 *    @b 25 TOPs when using the old Warp-level primitives, but will skyrocket
 *    to @b 600 TOPS when using the Warp-Group-level MMA.
 */

#endif

#pragma endregion // GPGPU Programming

#pragma endregion // - Numerics
