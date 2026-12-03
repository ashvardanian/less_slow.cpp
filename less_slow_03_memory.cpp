/**
 *  @brief  Alignment, gather and scatter, and memory-bound linear algebra.
 *  @file   less_slow_03_memory.cpp
 *
 *  Chapter 03 of `less_slow.cpp`. Shared symbols live in `less_slow.hpp`;
 *  everything else is declared next to its first use, as in the original.
 */
#include "less_slow.hpp"

// ! Standard headers this chapter inherited from earlier ones before the
// ! split. The file declares its own includes next to first use, so these
// ! are only the ones it never declared.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <filesystem>
#include <new>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

// ! `_mm_clflush` is used far above this file's own `<immintrin.h>`, which
// ! only worked while the Numerics chapter had already pulled it in.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#pragma region - Memory

#pragma region Alignment of Memory Accesses

/**
 *  @b Force-inline is the first macro that many High-Performance Computing
 *  libraries define. It will bloat the binary, but will reduce the number
 *  of function calls and stack frames, which can be crucial for small kernels.
 *  The name of the attribute, however, differs between compilers!
 */

/**
 *  @brief Checks if a number is a power of two.
 *
 *  An unsigned integer is a power of two if and only if it has exactly one
 *  bit set. This can be checked by using the bitwise AND operator with the
 *  number and its predecessor: `x & (x - 1)` will be zero only for powers
 *  of two.
 *
 *  The same thing can be achieved with the `std::popcount` function, which
 *  is available in C++20 or compiler intrinsics like `__builtin_popcountll`
 *  on GCC. Most modern compilers will optimize this to a single instruction.
 *
 *  @see "Bit Twiddling Hacks" by Sean Eron Anderson:
 *       https://graphics.stanford.edu/~seander/bithacks
 *  @see Book "Hacker's Delight" by Henry S. Warren Jr.:
 *       https://en.wikipedia.org/wiki/Hacker%27s_Delight
 */

/**
 *  When designing high-performance kernels, memory alignment is crucial.
 *  Misaligned memory accesses split data across cache lines, causing extra
 *  loads and reducing efficiency. While split loads are unavoidable for large
 *  data structures, smaller kernels can benefit significantly from careful
 *  memory management.
 *
 *  Modern CPUs typically have 64-byte cache lines, though Apple's M-series
 *  uses 128 bytes. This means assuming @b `alignas(64)` won't ensure compatibility.
 *  Instead, cache properties must be inferred at runtime for optimal performance.
 *
 *  In this benchmark, we demonstrate how `std::sort` behaves when processing
 *  cache-line-sized objects that are either correctly aligned or intentionally
 *  misaligned. This covers:
 *
 *  - Using a custom strided iterator (`strided_ptr`) to simulate offset memory access.
 *  - Generating semi-random integers using Knuth's multiplicative hash.
 *  - Reading cache properties with platform-specific APIs.
 *  - Flushing the CPU cache between runs to ensure consistent results.
 */

#include <cassert>  // `assert`
#include <memory>   // `std::assume_aligned`, `std::unique_ptr`
#include <string>   // `std::string`, `std::stoull`
#include <iterator> // `std::random_access_iterator_tag`
#include <fstream>  // `std::ifstream`


/**
 *  @brief Fetches the cache line size using OS-specific APIs.
 *      Supports Linux, macOS, and Windows.
 *
 *  It's easier to use the @b `std::hardware_destructive_interference_size`
 *  in C++ 17 and newer, if the `__cpp_lib_hardware_interference_size` feature
 *  macro is defined. But this will be incorrect, if the compilation platform
 *  is different from the runtime platform.
 *
 *  A more advanced approach would be to use hardware-specific instructions,
 *  like the @b `cpuid` on x86, and infer the cache line size from the returned
 *  bitmasks. That's however, not only different on Arm, but also differs
 *  between Intel and AMD!
 */

/**
 *  @brief A minimalistic pointer with non-unit stride/step.
 */
template <typename value_type_>
class strided_ptr {
    std::byte *data_;
    std::size_t stride_;

  public:
    using value_type = value_type_;
    using pointer = value_type_ *;
    using reference = value_type_ &;
    using difference_type = std::ptrdiff_t;
    using iterator_category = std::random_access_iterator_tag;

    strided_ptr(std::byte *data, std::size_t stride_bytes) : data_(data), stride_(stride_bytes) {
        assert(data_ && "Pointer must not be null, as NULL arithmetic is undefined");
    }
#if defined(__cpp_lib_assume_aligned)
    reference operator*() const noexcept {
        return *std::launder(std::assume_aligned<1>(reinterpret_cast<pointer>(data_)));
    }
    reference operator[](difference_type i) const noexcept {
        return *std::launder(std::assume_aligned<1>(reinterpret_cast<pointer>(data_ + i * stride_)));
    }
#else
    reference operator*() const noexcept { return *reinterpret_cast<pointer>(data_); }
    reference operator[](difference_type i) const noexcept { return *reinterpret_cast<pointer>(data_ + i * stride_); }
#endif // defined(__cpp_lib_assume_aligned)

    // clang-format off
    pointer operator->() const noexcept { return &operator*(); }
    strided_ptr &operator++() noexcept { data_ += stride_; return *this; }
    strided_ptr operator++(int) noexcept { strided_ptr temp = *this; ++(*this); return temp; }
    strided_ptr &operator--() noexcept { data_ -= stride_; return *this; }
    strided_ptr operator--(int) noexcept { strided_ptr temp = *this; --(*this); return temp; }
    strided_ptr &operator+=(difference_type offset) noexcept { data_ += offset * stride_; return *this; }
    strided_ptr &operator-=(difference_type offset) noexcept { data_ -= offset * stride_; return *this; }
    strided_ptr operator+(difference_type offset) const noexcept { strided_ptr temp = *this; return temp += offset; }
    strided_ptr operator-(difference_type offset) const noexcept { strided_ptr temp = *this; return temp -= offset; }
    friend difference_type operator-(strided_ptr const &a, strided_ptr const &b) noexcept { assert(a.stride_ == b.stride_); return (a.data_ - b.data_) / static_cast<difference_type>(a.stride_); }
    friend bool operator==(strided_ptr const &a, strided_ptr const &b) noexcept { return a.data_ == b.data_; }
    friend bool operator<(strided_ptr const &a, strided_ptr const &b) noexcept { return a.data_ < b.data_; }
    friend bool operator!=(strided_ptr const &a, strided_ptr const &b) noexcept { return !(a == b); }
    friend bool operator>(strided_ptr const &a, strided_ptr const &b) noexcept { return b < a; }
    friend bool operator<=(strided_ptr const &a, strided_ptr const &b) noexcept { return !(b < a); }
    friend bool operator>=(strided_ptr const &a, strided_ptr const &b) noexcept { return !(a < b); }
    // clang-format on
};

#if defined(__aarch64__)
/**
 *  @brief Helper derived from `__aarch64_sync_cache_range` in `libgcc`, used to
 *      @b flush the cache on Arm64, where the x86 `_mm_clflush` intrinsic is not available.
 *  @param address The address to flush from the cache, must be aligned to the cache line size.
 */
void _mm_clflush(void const *address) { asm volatile("dc\tcvau, %0" : : "r"(address) : "memory"); }
#endif

enum class alignment_mode_t { unaligned_k, aligned_k };

template <alignment_mode_t alignment_>
static void memory_access(bm::State &state) {
    constexpr std::size_t typical_l2_size = 1024u * 1024u;
    std::size_t const cache_line_width = fetch_cache_line_width();
    assert( //
        cache_line_width > 0 && is_power_of_two(cache_line_width) &&
        "The cache line width must be a power of two greater than 0");

    // We are using a fairly small L2-cache-sized buffer to show, that this is
    // not just about Big Data. Anything beyond a few megabytes with irregular
    // memory accesses may suffer from the same issues. For split-loads, pad our
    // buffer with an extra `cache_line_width` bytes of space.
    std::size_t const buffer_size = typical_l2_size + cache_line_width;
    aligned_array<std::byte> buffer(buffer_size, cache_line_width);
    std::byte *const buffer_ptr = buffer.begin();

    // Let's initialize a strided range using out `strided_ptr` template, but
    // for `alignment_mode_t::unaligned_k` make sure that the scalar-of-interest in each
    // stride is located exactly at the boundary between two cache lines.
    std::size_t const offset_within_page =
        alignment_ == alignment_mode_t::unaligned_k ? (cache_line_width - sizeof(std::uint32_t) / 2) : 0;
    strided_ptr<std::uint32_t> integers(buffer_ptr + offset_within_page, cache_line_width);

    // We will start with a random seed position and walk through the buffer.
    std::uint32_t semi_random_state = 0xFFFFFFFFu;
    std::size_t const count_pages = typical_l2_size / cache_line_width;
    for (auto _ : state) {
        // Generate some semi-random data, using Knuth's multiplicative hash
        // number derived from the golden ratio.
        std::generate_n(integers, count_pages, [&semi_random_state] { return semi_random_state *= 2654435761u; });

        // Flush all of the pages out of the cache.
        // The `__builtin___clear_cache(buffer_ptr, buffer_ptr + buffer.size())`
        // compiler intrinsic can't be used for the data cache, only the
        // instructions cache. For Arm, GCC provides a `__aarch64_sync_cache_range`
        // intrinsic, but it's not available in Clang.
        for (std::size_t i = 0; i != count_pages; ++i) _mm_clflush(&integers[i]);
        bm::ClobberMemory();

        std::sort(integers, integers + count_pages);
    }
}

static void memory_access_unaligned(bm::State &state) { memory_access<alignment_mode_t::unaligned_k>(state); }
static void memory_access_aligned(bm::State &state) { memory_access<alignment_mode_t::aligned_k>(state); }

BENCHMARK(memory_access_unaligned)->MinTime(10);
BENCHMARK(memory_access_aligned)->MinTime(10);

/**
 *  One variant executes in 5.8 miliseconds, and the other in 5.2 miliseconds,
 *  consistently resulting a @b 10% performance difference.
 */

#pragma endregion // Alignment of Memory Accesses

#pragma region Gather & Scatter Operations for Spread Data

/**
 *  Sometimes, the variables of interest are scattered across memory, and we
 *  need to gather them into a contiguous buffer for processing. This is already
 *  common in sparse matrix operations, where only a few elements are non-zero,
 *  but can apply to any irregular data structure...
 *
 *  The only question is: is there some smart way to gather these elements?
 *
 *  Our benchmarks is following - generate 32-bit unsigned integers from 0 to N,
 *  random-shuffle and use them as gathering indices. For scatter operations,
 *  we will use the same indicies to overwrite information in a separate buffer.
 *
 *  We will be looking at the ideal simplest case when the offset type and the
 *  data have identical size.
 */
using spread_index_t = std::uint32_t;
using spread_data_t = float;

/**
 * @brief Perform a scalar gather operation.
 * @param data The data buffer to gather from.
 * @param indices The indices used to gather data.
 * @param result The buffer where gathered data will be stored.
 * @param size The number of elements to process.
 */
void spread_gather_scalar( //
    spread_data_t const *data, spread_index_t const *indices, spread_data_t *result, std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) result[i] = data[indices[i]];
}

/**
 * @brief Perform a scalar scatter operation.
 * @param data The buffer to scatter data into.
 * @param indices The indices used to scatter data.
 * @param source The buffer containing data to scatter.
 * @param size The number of elements to process.
 */
void spread_scatter_scalar( //
    spread_data_t *data, spread_index_t const *indices, spread_data_t const *source, std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) data[indices[i]] = source[i];
}

template <typename kernel_type_>
static void spread_memory(bm::State &state, kernel_type_ kernel, std::size_t align = sizeof(spread_data_t)) {
    std::size_t const size = static_cast<std::size_t>(state.range(0));
    aligned_array<spread_index_t> indices(size, align);
    aligned_array<spread_data_t> first(size, align);
    aligned_array<spread_data_t> second(size, align);

    std::iota(indices.begin(), indices.begin() + size, 0);
    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::shuffle(indices.begin(), indices.begin() + size, generator);

    for (auto _ : state) kernel(first.begin(), indices.begin(), second.begin(), size);
}

BENCHMARK_CAPTURE(spread_memory, gather_scalar, spread_gather_scalar)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);
BENCHMARK_CAPTURE(spread_memory, scatter_scalar, spread_scatter_scalar)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);

#if defined(__AVX512F__)
void spread_gather_avx512( //
    spread_data_t const *data, spread_index_t const *indices, spread_data_t *result, std::size_t size) {
    constexpr std::size_t simd_width_k = sizeof(__m512i) / sizeof(spread_data_t);
    static_assert( //
        sizeof(spread_data_t) == sizeof(spread_index_t), "Data and index types must have the same size");
    std::size_t i = 0;
    for (; i + simd_width_k <= size; i += simd_width_k)
        _mm512_storeu_si512(&result[i], _mm512_i32gather_epi32(_mm512_loadu_si512(&indices[i]), data, 4));
    for (; i < size; ++i) result[i] = data[indices[i]];
}

void spread_scatter_avx512( //
    spread_data_t *data, spread_index_t const *indices, spread_data_t const *source, std::size_t size) {
    constexpr std::size_t simd_width_k = sizeof(__m512i) / sizeof(spread_data_t);
    static_assert( //
        sizeof(spread_data_t) == sizeof(spread_index_t), "Data and index types must have the same size");
    std::size_t i = 0;
    for (; i + simd_width_k <= size; i += simd_width_k)
        _mm512_i32scatter_epi32(data, _mm512_loadu_si512(&indices[i]), _mm512_loadu_si512(&source[i]), 4);
    for (; i < size; ++i) data[indices[i]] = source[i];
}

BENCHMARK_CAPTURE(spread_memory, gather_avx512, spread_gather_avx512, 64)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);
BENCHMARK_CAPTURE(spread_memory, scatter_avx512, spread_scatter_avx512, 64)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);

/**
 *  For consistent timing, for AVX-512 we align allocations to the ZMM register
 *  size, which also coincides with the cache line width on x86 CPUs: @b 64!
 *
 *  For short arrays under 4K elements, gathers can get up to 50% faster,
 *  dropping from @b 270ns to @b 136ns. On larger sizes gather can @b lose
 *  to serial code. Like on arrays of 65K entries it can be 50% slower!
 *  Scatters are even more questionable!
 */
#endif

#if defined(__ARM_FEATURE_SVE) // Arm NEON has no gather/scatter instructions, but SVE does 🥳

/**
 *  Arm Scalable Vector Extension @b (SVE) is one of the weirdest current SIMD
 *  extensions. Unlike AVX2, AVX-512, or even RVV on RISC-V, it doesn't preset
 *  the register width at the ISA level! It's up to the physical implementation
 *  to choose any power of two between 128 and @b 2048 bits.
 *
 *  In practice, Fugaku supercomputer likely has the largest SVE implementation
 *  at 512-bits length. The Arm Neoverse N2 core has 256-bit SVE. It also
 *  handles masking differently from AVX-512! Definitely worth reading about!
 *
 *  @see "ARM's Scalable Vector Extensions: A Critical Look at SVE2 For Integer
 *       Workloads" by @ zingaburga:
 *       https://gist.github.com/zingaburga/805669eb891c820bd220418ee3f0d6bd
 *
 */
#include <arm_sve.h>

constexpr std::size_t max_sve_size_k = 2048 / CHAR_BIT;

void spread_gather_sve( //
    spread_data_t const *data, spread_index_t const *indices, spread_data_t *result, std::size_t size) {
    for (std::size_t i = 0; i < size; i += svcntw()) {
        svbool_t pg = svwhilelt_b32(i, size);
        svuint32_t sv_indices = svld1(pg, &indices[i]);
        svfloat32_t sv_data = svld1_gather_offset(pg, data, sv_indices);
        svst1(pg, &result[i], sv_data);
    }
}

void spread_scatter_sve( //
    spread_data_t *data, spread_index_t const *indices, spread_data_t const *source, std::size_t size) {
    for (std::size_t i = 0; i < size; i += svcntw()) {
        svbool_t pg = svwhilelt_b32(i, size);
        svuint32_t sv_indices = svld1(pg, &indices[i]);
        svfloat32_t sv_data = svld1(pg, &source[i]);
        svst1_scatter_offset(pg, data, sv_indices, sv_data);
    }
}

BENCHMARK_CAPTURE(spread_memory, gather_sve, spread_gather_sve, max_sve_size_k)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);
BENCHMARK_CAPTURE(spread_memory, scatter_sve, spread_scatter_sve, max_sve_size_k)
    ->Range(1 << 10, 1 << 20)
    ->MinTime(5)
    ->MinWarmUpTime(1);

/**
 *  @b Finally! This may just be the first place where SVE supersedes NEON
 *  in functionality and may have a bigger improvement over scalar code than
 *  AVX-512 on a similar-level x86 platform!
 *
 *  Measured on AWS Graviton, the only SVE hardware within reach — Apple exposes
 *  @b SME rather than SVE, so this whole region is unreachable there:
 *
 *  If you are very lucky with your input sizes, on small arrays under 65K,
 *  gathers can be up to 4x faster compared to serial code! On larger sizes,
 *  they again start losing to serial code. This makes their applicability
 *  very limited 😡
 *
 *  Vectorized scatters are universally slower than serial code for small
 *  inputs, but on larger ones over 1MB start winning up to 50%!
 *  Great way to get everyone confused 🤬
 */
#endif

#pragma endregion // Gather & Scatter Operations for Spread Data

#pragma region Non Uniform Memory Access

/**
 *  Takes a string like "64K" and "128M" and returns the corresponding size in
 *  bytes, expanding the multiple prefixes to the actual size, like "65536" and
 *  "134217728", respectively.
 */
std::size_t parse_size_string(std::string const &str) {
    std::size_t value = std::stoull(str);
    if (str.find("K") != std::string::npos || str.find("k") != std::string::npos) { value *= 1024; }
    else if (str.find("M") != std::string::npos || str.find("m") != std::string::npos) { value *= 1024 * 1024; }
    else if (str.find("G") != std::string::npos || str.find("g") != std::string::npos) { value *= 1024 * 1024 * 1024; }
    return value;
}

#pragma endregion // Non Uniform Memory Access

#pragma region Memory Bound Linear Algebra

#if !defined(USE_BLAS)
#if defined(__has_include)
#if __has_include(<cblas.h>)
#define USE_BLAS 1
#else
#define USE_BLAS 0
#endif // __has_include(<cblas.h>)
#else
#define USE_BLAS 0
#endif // defined(__has_include)
#endif // !defined(USE_BLAS)

#if USE_BLAS
#include <cblas.h>
/**
 *  ! OpenBLAS defines a `SIZE` macro for internal use, which conflicts with `fmt`
 *  ! and other code trying to use that name for variable names, so we must undefine it.
 */
#undef SIZE

template <typename scalar_type_>
static void cblas_tops(bm::State &state) {
    // ! Not all versions of OpenBLAS define the `openblas_set_num_threads`
    // ! symbol, so we use CMake's `CheckFunctionExists` for that.
#if defined(LESS_SLOW_HAS_OPENBLAS_SET_NUM_THREADS)
    openblas_set_num_threads(physical_cores());
#endif

    // BLAS expects leading dimensions: `lda` = `ldb` = `ldc` = `n` for square inputs.
    std::size_t n = static_cast<std::size_t>(state.range(0));
    int const lda = static_cast<int>(n), ldb = static_cast<int>(n), ldc = static_cast<int>(n);

    // Allocate and initialize data
    aligned_array<scalar_type_> a(n * n), b(n * n), c(n * n);
    std::iota(a.begin(), a.end(), 0);
    std::iota(b.begin(), b.end(), 0);

    // BLAS defines GEMM routines as: alpha * a * b + beta * c
    for (auto _ : state)
        if constexpr (std::is_same_v<scalar_type_, float>)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, //
                        /* alpha: */ 1, a.begin(), lda, b.begin(), ldb,     //
                        /* beta: */ 0, c.begin(), ldc);
        else
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, //
                        /* alpha: */ 1, a.begin(), lda, b.begin(), ldb,     //
                        /* beta: */ 0, c.begin(), ldc);

    std::size_t tops_per_cycle = n * n * (n /* multiplications */ + (n - 1) /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
    state.SetComplexityN(n);
}

BENCHMARK(cblas_tops<float>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(cblas_tops<double>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);

#endif // USE_BLAS

/**
 *  Eigen is a high-level C++ library for linear algebra that provides a
 *  convenient templated API for matrix operations.
 *
 *  @see Supported Preprocessor Directives:
 *       https://eigen.tuxfamily.org/dox/TopicPreprocessorDirectives.html
 */
#define EIGEN_FAST_MATH 1             // Affects mostly trigonometry, less relevant for GEMM
#define EIGEN_NO_IO 1                 // Faster compilation
#define EIGEN_NO_AUTOMATIC_RESIZING 1 // Cleaner logic
#include <Eigen/Dense>

template <typename scalar_type_>
static void eigen_tops(bm::State &state) {
    Eigen::setNbThreads(physical_cores());

    // Matrix dimension
    std::size_t n = static_cast<std::size_t>(state.range(0));

    // Allocate Eigen matrices
    Eigen::Matrix<scalar_type_, Eigen::Dynamic, Eigen::Dynamic> a(n, n);
    Eigen::Matrix<scalar_type_, Eigen::Dynamic, Eigen::Dynamic> b(n, n);
    Eigen::Matrix<scalar_type_, Eigen::Dynamic, Eigen::Dynamic> c(n, n);
    std::iota(a.data(), a.data() + (n * n), scalar_type_(0));
    std::iota(b.data(), b.data() + (n * n), scalar_type_(0));

    for (auto _ : state) {
        c.noalias() = a * b;         // `noalias()` avoids temporary accumulation overhead
        bm::DoNotOptimize(c.data()); // prevent compiler from optimizing out
    }

    std::size_t tops_per_cycle = n * n * (n /* multiplications */ + (n - 1) /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
    state.SetComplexityN(n);
}

BENCHMARK(eigen_tops<double>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(eigen_tops<float>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(eigen_tops<std::int16_t>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(eigen_tops<std::int8_t>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);

/**
 *  Arm provides C language extensions for half-precision numbers, like
 *  the @b `__fp16` and @b `__bf16` types. When `__ARM_BF16_FORMAT_ALTERNATIVE`
 *  is defined to 1 the only scalar instructions available are conversion
 *  intrinsics between `bfloat16_t` and `float32_t`.
 *
 *  @see Arm C extensions: https://developer.arm.com/documentation/101028/0010/C-language-extensions?lang=en
 */
#if defined(__ARM_FEATURE_FP16_FML) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
#include <arm_fp16.h>
BENCHMARK(eigen_tops<__fp16>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
#endif

#if defined(__ARM_FEATURE_BF16) //! May not be defined even if `__ARM_FEATURE_BF16_VECTOR_ARITHMETIC` is!
#include <arm_bf16.h>
BENCHMARK(eigen_tops<__bf16>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
#endif

#if defined(__AVX512FP16__) //! With NVCC, we have to use `half`
#include <immintrin.h>
BENCHMARK(eigen_tops<_Float16>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
#endif

/**
 *  Now we can compare the theoretical limits to the actual performance of Eigen
 *  and BLAS, across the same 16 Intel Xeon 4 cores:
 *
 *                    Theoretical             OpenBLAS     Eigen
 *
 *  - `f64`           @b 683 G (AVX-512)      @b 472 G     @b 453 G
 *  - `f32`           @b 1.4 T (AVX-512)      @b 855 G     @b 869 G
 *  - `bf16`          @b 23.5 T (AMX)         -            -
 *  - `f16`           @b 3.5 T (AVX-512)      -            @b 44 G
 *  - `i16`:          @b 3.5 T (AVX-512)      -            @b 142 G
 *  - `i8` & `u8`     @b 48.4 T (AMX)         -            @b 98 G
 *
 *  Important to note, for different libraries and data types, the highest
 *  throughput was achieved with different shapes and the best number is shown.
 *
 *  Both libraries reach roughly two thirds of the AVX-512 ceiling on `f32` and
 *  `f64`, and neither touches AMX at all — which is why the 8-bit and `bf16` rows
 *  sit two to three orders of magnitude below it. The tile instructions are only
 *  worth their setup cost if something actually issues them.
 */

#if USE_NVIDIA_CCCL
#include <cublas_v2.h>

/**
 *  @brief A minimalistic replacement for `std::vector`, wrapping a "Unified
 *      Memory" allocation managed by @b `cudaMallocManaged`.
 *
 *  "Unified Memory" is a single memory space accessible by both the host (CPU)
 *  and some external device (like a GPU). It simplifies memory management by
 *  outsourcing memory migration to the system, but can introduce performance
 *  considerations due to page migrations. Those can be mitigated by using
 *  `cudaMemAdvise` and `cudaMemPrefetchAsync` to control memory placement,
 *  but are more relevant for linear-complexity problems.
 *
 *  Nvidia's NVLink is just one of the examples of underlying technologies used
 *  in HPC. Compute Express Link @b (CXL) is another emerging standard that has
 *  the potential to provide shared memory across CPUs, GPUs, and accelerators.
 */
template <typename type_>
class unified_array {
    type_ *data_ = nullptr;
    std::size_t size_ = 0;

  public:
    unified_array(std::size_t size) : size_(size) {
        if (cudaMallocManaged(&data_, sizeof(type_) * size_) != cudaSuccess) throw std::bad_alloc();
    }

    ~unified_array() noexcept { cudaFree(data_); }

    type_ *begin() const noexcept { return data_; }
    type_ *end() const noexcept { return data_ + size_; }
    type_ &operator[](std::size_t index) noexcept { return data_[index]; }
    type_ operator[](std::size_t index) const noexcept { return data_[index]; }
    std::size_t size() const noexcept { return size_; }
};

template <typename>
struct dependent_false : std::false_type {};

void cublas_check(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    throw std::runtime_error(std::string("cuBLAS error: ") + cublasGetStatusName(status) + " - " +
                             cublasGetStatusString(status));
}

template <typename input_scalar_type_, typename output_scalar_type_ = input_scalar_type_>
static void cublas_tops(bm::State &state) {
    // Matrix size and leading dimensions
    std::size_t n = static_cast<std::size_t>(state.range(0));
    int lda = static_cast<int>(n), ldb = static_cast<int>(n), ldc = static_cast<int>(n);
    constexpr bool same_type = std::is_same_v<input_scalar_type_, output_scalar_type_>;

    // Unified memory for large matrices
    unified_array<input_scalar_type_> a(n * n), b(n * n);
    unified_array<output_scalar_type_> c(n * n);

    // With unified memory, we don't even need Thrust to initialize the data
    std::iota(a.begin(), a.end(), 0);
    std::iota(b.begin(), b.end(), 0);
    std::fill(c.begin(), c.end(), 0);

    // cuBLAS handle
    cublasHandle_t handle;
    cublas_check(cublasCreate(&handle));

    // Perform the GEMM operation
    // https://docs.nvidia.com/cuda/cublas/#cublas-t-gemm
    for (auto _ : state) {
        if constexpr (std::is_same_v<input_scalar_type_, float> && same_type) {
            input_scalar_type_ alpha = 1, beta = 0;
            cublas_check(cublasSgemm(                      //
                handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, //
                &alpha, a.begin(), lda, b.begin(), ldb,    //
                &beta, c.begin(), ldc));
        }
        else if constexpr (std::is_same_v<input_scalar_type_, double> && same_type) {
            input_scalar_type_ alpha = 1, beta = 0;
            cublas_check(cublasDgemm(                      //
                handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, //
                &alpha, a.begin(), lda, b.begin(), ldb,    //
                &beta, c.begin(), ldc));
        }
        else if constexpr (std::is_same_v<input_scalar_type_, __half> && same_type) {
            input_scalar_type_ alpha = 1, beta = 0;
            cublas_check(cublasHgemm(                      //
                handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, //
                &alpha, a.begin(), lda, b.begin(), ldb,    //
                &beta, c.begin(), ldc));
        }
        else if constexpr (std::is_same_v<input_scalar_type_, int8_t> && std::is_same_v<output_scalar_type_, int32_t>) {
            // Scaling factors must correspond to the accumulator type
            // https://docs.nvidia.com/cuda/cublas/#cublasgemmex
            int32_t alpha_int = 1, beta_int = 0;
            cublas_check(cublasGemmEx(                     //
                handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, //
                &alpha_int, a.begin(), CUDA_R_8I, lda,     //
                b.begin(), CUDA_R_8I, ldb,                 //
                &beta_int, c.begin(), CUDA_R_32I, ldc,     //
                CUDA_R_32I, CUBLAS_GEMM_DEFAULT));
        }
        // Trigger a compile-time error for unsupported type combinations
        else {
            static_assert(dependent_false<input_scalar_type_>::value,
                          "Unsupported combination of input and output types for cuBLAS");
        }

        // Synchronize to ensure that the GEMM call completes before timing stops.
        // Otherwise 10'000 calls will be scheduled and we will block forever until all complete!
        cudaDeviceSynchronize();
    }

    std::size_t tops_per_cycle = n * n * (n /* multiplications */ + (n - 1) /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
    state.SetComplexityN(n);

    // Cleanup
    cublas_check(cublasDestroy(handle));
}

BENCHMARK(cublas_tops<float>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(cublas_tops<double>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(cublas_tops<__half>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);
BENCHMARK(cublas_tops<int8_t, int32_t>)->RangeMultiplier(2)->Range(8, 16384)->Complexity(benchmark::oNCubed);

/**
 *  To use newer numeric types, cuBLAS API isn't enough. "cuBLASLt" provides a more flexible interface.
 *  One of its' major changes is allowing input "scaling factors". Since SM89 one can provide a `CUDA_R_32F`
 *  multiplier scalar for all of `CUDA_R_8F_E4M3` and `CUDA_R_8F_E5M2` inputs and since SM100 black-scaling
 *  with different factors is also supported - a common technique used in extreme quantization both on
 *  CPUs and GPUs.
 *
 *  ! Both "A" and "B" inputs can't be `e5m2`, it's either `e4m3 * e4m3` or `e5m2 * e4m3`.
 *  ! Even if `e4m3 * e4m3` scheme is used, very specific set of "C" and "D" types can be used.
 *  ! The "A" matrix must be transposed on Ada, Hopper, and Blackwell!
 *  ! For `FP4`, similarly the only consistently used configuration is `e2m1 * e2m1`.
 *  ! The compute type must be `CUBLAS_COMPUTE_32F` for both single- and half-precision outputs.
 *
 *  @see "Using the cuBLASLt API" docs: https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api
 *  @note To avoid including the `<cuda_fp8.h>` header, we define alternatives to `__nv_fp8_e4m3` & `__nv_fp8_e5m2`.
 */
#include <cublasLt.h>

enum fp8_e4m3_t : unsigned char {};
enum fp8_e5m2_t : unsigned char {};
enum fp4_e2m1_t : unsigned char {};
static_assert(!std::is_same_v<fp8_e4m3_t, fp8_e5m2_t>);

template <typename scalar_type_>
cudaDataType_t to_cuda_data_type() {
    if constexpr (std::is_same_v<scalar_type_, fp8_e4m3_t>) return CUDA_R_8F_E4M3;
    if constexpr (std::is_same_v<scalar_type_, fp8_e5m2_t>) return CUDA_R_8F_E5M2;
    if constexpr (std::is_same_v<scalar_type_, fp4_e2m1_t>) return CUDA_R_4F_E2M1;
    if constexpr (std::is_same_v<scalar_type_, float>) return CUDA_R_32F;
    if constexpr (std::is_same_v<scalar_type_, __half>) return CUDA_R_16F;
    if constexpr (std::is_same_v<scalar_type_, std::int8_t>) return CUDA_R_8I;
    if constexpr (std::is_same_v<scalar_type_, std::uint8_t>) return CUDA_R_8U;
    throw std::invalid_argument("Unknown CUDA type");
}

template <typename scalar_type_>
cublasComputeType_t to_cublas_compute_type() {
    if constexpr (std::is_same_v<scalar_type_, double>) return CUBLAS_COMPUTE_64F;
    if constexpr (std::is_same_v<scalar_type_, float>) return CUBLAS_COMPUTE_32F;
    if constexpr (std::is_same_v<scalar_type_, __half>) return CUBLAS_COMPUTE_16F;
    if constexpr (std::is_same_v<scalar_type_, std::int32_t>) return CUBLAS_COMPUTE_32I;
    throw std::invalid_argument("Unknown CUDA type");
}

template <typename input_scalar_type_, typename output_scalar_type_ = input_scalar_type_>
static void cublaslt_tops(bm::State &state) {

    // Matrix size and leading dimensions
    std::size_t n = static_cast<std::size_t>(state.range(0));
    // To use tensor- or block-scaled FP8 kernels, all matrix dimensions must meet the optimal
    // requirements listed in Tensor Core Usage (i.e. pointers and matrix dimension must support
    // 16-byte alignment).
    if (n % 16 != 0) throw std::invalid_argument("Tensor side not properly aligned.");
    int lda = static_cast<int>(n), ldb = static_cast<int>(n), ldc = static_cast<int>(n), ldd = static_cast<int>(n);

    // "A" must be transposed and "B" non-transposed (The "TN" format) on Ada (compute capability 8.9),
    // Hopper (compute capability 9.0), and Blackwell GeForce (compute capability 12.x) GPUs.
    cublasOperation_t const a_transpose = CUBLAS_OP_T;
    cublasOperation_t const b_transpose = CUBLAS_OP_N;

    // Unified memory for large matrices
    unified_array<input_scalar_type_> a(n * n), b(n * n);
    unified_array<output_scalar_type_> c(n * n), d(n * n);

    // With unified memory, we don't even need Thrust to initialize the data,
    // but we can't use `std::iota` with `enum` types, as they don't provide
    // an implicit conversion operator, so let's use a `std::transform` with
    // a mutable lambda state:
    {
        std::uint64_t counter;
        auto iota_lambda = [&counter](auto) mutable { return static_cast<input_scalar_type_>(counter++); };
        counter = 0, std::transform(a.begin(), a.end(), a.begin(), iota_lambda);
        counter = 0, std::transform(b.begin(), b.end(), b.begin(), iota_lambda);
    }
    std::fill(c.begin(), c.end(), 0);
    std::fill(d.begin(), d.end(), 0);

    cublasLtHandle_t handle;
    cublas_check(cublasLtCreate(&handle));

    // Create the matmul descriptor.
    cublasLtMatmulDesc_t descriptor = nullptr;
    cublas_check(cublasLtMatmulDescCreate(&descriptor, to_cublas_compute_type<float>(),
                                          to_cuda_data_type<output_scalar_type_>()));
    cublas_check(
        cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSA, &a_transpose, sizeof(a_transpose)));
    cublas_check(
        cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSB, &b_transpose, sizeof(b_transpose)));

    // We can also set the per-tensor scaling attributes, but they must be pre-allocated in the device memory!
    // If not specified, or set to NULL, the scaling factor is assumed to be 1.
    //
    //      float a_scale = 1.0f, b_scale = 1.0f, c_scale = 1.0f, d_scale = 1.0f; //! Can't be on the host like this
    //      cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale));
    //      cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale));
    //      cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_C_SCALE_POINTER, &c_scale, sizeof(c_scale));
    //      cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale, sizeof(d_scale));
    //
    // Create matrix layout descriptors for A, B, C, and D (output)
    // https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuBLASLt/LtFp8Matmul/sample_cublasLt_LtFp8Matmul.cu
    cublasLtMatrixLayout_t a_descriptor = nullptr, b_descriptor = nullptr, c_descriptor = nullptr,
                           d_descriptor = nullptr;
    cublas_check(cublasLtMatrixLayoutCreate(&a_descriptor, to_cuda_data_type<input_scalar_type_>(), n, n, lda));
    cublas_check(cublasLtMatrixLayoutCreate(&b_descriptor, to_cuda_data_type<input_scalar_type_>(), n, n, ldb));
    cublas_check(cublasLtMatrixLayoutCreate(&c_descriptor, to_cuda_data_type<output_scalar_type_>(), n, n, ldc));
    cublas_check(cublasLtMatrixLayoutCreate(&d_descriptor, to_cuda_data_type<output_scalar_type_>(), n, n, ldd));

    // Create a preference handle and set workspace limit (0 in this example).
    cublasLtMatmulPreference_t preference = nullptr;
    cublas_check(cublasLtMatmulPreferenceCreate(&preference));
    std::size_t workspace_size = 0;
    cublas_check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &workspace_size, sizeof(workspace_size)));

    // Query the heuristic for the best available algorithm.
    int heuristics_count = 0;
    cublasLtMatmulHeuristicResult_t heuristic_result = {};
    cublas_check(cublasLtMatmulAlgoGetHeuristic(handle, descriptor, a_descriptor, b_descriptor, c_descriptor,
                                                d_descriptor, preference, 1, &heuristic_result, &heuristics_count));
    if (heuristics_count == 0) throw std::runtime_error("No suitable heuristic found for cuBLASLt matmul");

    // Define scaling factors (using FP32 scalars)
    float alpha = 1.0f;
    float beta = 0.0f; // Can be non-zero only starting with 12.0

    for (auto _ : state) {

        cublasLtMatmul(                                       //
            handle, descriptor,                               //
            &alpha,                                           //
            a.begin(), a_descriptor, b.begin(), b_descriptor, //
            &beta,                                            //
            c.begin(), c_descriptor, d.begin(), d_descriptor, //
            &heuristic_result.algo, nullptr, 0,               // No workspace
            nullptr);                                         // Default stream

        // Synchronize to ensure that the GEMM call completes before timing stops.
        // Otherwise 10'000 calls will be scheduled and we will block forever until all complete!
        cudaDeviceSynchronize();
    }

    std::size_t tops_per_cycle = n * n * (n /* multiplications */ + (n - 1) /* additions */);
    state.counters["TOP"] = bm::Counter(state.iterations() * tops_per_cycle, bm::Counter::kIsRate);
    state.SetComplexityN(n);

    // Cleanup
    cublas_check(cublasLtMatrixLayoutDestroy(a_descriptor));
    cublas_check(cublasLtMatrixLayoutDestroy(b_descriptor));
    cublas_check(cublasLtMatrixLayoutDestroy(c_descriptor));
    cublas_check(cublasLtMatrixLayoutDestroy(d_descriptor));
    cublas_check(cublasLtMatmulDescDestroy(descriptor));
    cublas_check(cublasLtDestroy(handle));
}

BENCHMARK(cublaslt_tops<fp8_e4m3_t, float>)->RangeMultiplier(2)->Range(256, 16384)->Complexity(benchmark::oNCubed);

/**
 *  Here are the numbers one can expect on a Nvidia H200 GPUs:
 *
 *                    Datasheet    MMA kernels  cuBLAS
 *
 *  - `f64`           @b 67 T      @b 17 T      @b 60 T
 *  - `f32`           @b 67 T      -            @b 49 T
 *  - `tf32`          @b 500 T     @b 520 T     -
 *  - `bf16`          @b 1'000 T   @b 1'047 T   -
 *  - `f16`           @b 1'000 T   @b 1'056 T   @b 764 T
 *  - `i8` & `u8`     @b 2'000 T   -            @b 122 T
 *  - `e4m3`          @b 2'000 T   -            @b 1'338 T
 *  - `b1` XOR-based  -            @b 79 T      -
 *  - `b1` AND-based  -            @b 8'439 T   -
 *
 *  For comparison, on AMD MI 300X accelerators:
 *  - 80 T arithmetic and 160 T matrix multiplications for `f64`.
 *  - 160 T arithmetic and matrix multiplications for `f32`.
 *  - 1.3 P matrix multiplications for `bf16` & `f16` into `f32`.
 *  - 2.6 P matrix multiplications for `i8` & `f8`.
 *
 *  On Nvidia GB200 super-chip with 1 Grace CPU and 2 Blackwell GPUs:
 *  - 90 T for `f64` matrix multiplications.
 *  - 90 T for `f64` arithmetic and 180 T for `f32` arithmetic.
 *  - 5 P for 19-bit `tf32` matrix multiplications into `f32`.
 *  - 10 P for `i8` matrix multiplications into `i32`.
 */

#endif // USE_NVIDIA_CCCL

#pragma endregion // Memory Bound Linear Algebra

#pragma endregion // - Memory
