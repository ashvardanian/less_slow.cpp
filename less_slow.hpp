/**
 *  @brief  Symbols shared by more than one chapter of `less_slow.cpp`.
 *  @file   less_slow.hpp
 *
 *  The benchmarks live in numbered chapter translation units, linked into one
 *  binary. Almost everything is declared next to its first use inside a
 *  chapter; this header carries only what genuinely crosses a chapter
 *  boundary. Everything here is `inline`, so every TU may include it.
 *
 *  The numbering is a spine shared with the Python and Rust ports, so `NN`
 *  names the same lesson in each:
 *
 *      01  basics          05  abstractions      09  accelerators
 *      02  numerics        06  errors            10  networking
 *      03  memory          07  reflection
 *      04  structures      08  parallelism
 */
#pragma once

#if defined(_WIN32) && !defined(_USE_MATH_DEFINES)
#define _USE_MATH_DEFINES // `M_PI`, `M_PI_2` on MSVC
#endif

#include <benchmark/benchmark.h>

namespace bm = benchmark;

#include <cstddef>   // `std::size_t`
#include <cstdint>   // `std::uint64_t`
#include <fstream>   // `std::ifstream`
#include <memory>    // `std::unique_ptr`
#include <new>       // `std::align_val_t`
#include <stdexcept> // `std::runtime_error`
#include <string>    // `std::string`
#include <thread>    // `std::thread::hardware_concurrency`
#include <vector>    // `std::vector`

#if defined(__linux__)
#include <unistd.h> // `sysconf`
#elif defined(__APPLE__)
#include <sys/sysctl.h> // `sysctlbyname`
#elif defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <Windows.h>
#include <WinBase.h>
#endif

/**
 *  Chapters 02 and 10 use the `""s` literal. It leaked into the global
 *  namespace from two different chapters before the split.
 */
using namespace std::string_literals;

/**
 *       https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#nvcc-identification-macro
 */
#if !defined(USE_NVIDIA_CCCL)
#if defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#define USE_NVIDIA_CCCL 1
#else
#define USE_NVIDIA_CCCL 0
#endif // __has_include(<cuda_runtime.h>)
#else
#define USE_NVIDIA_CCCL 0
#endif // defined(__has_include)
#endif // !defined(USE_NVIDIA_CCCL)

/**
 *  @brief Returns the number of physical cores available on the system,
 *      as opposed to the logical cores, which include hyper-threading.
 */
inline std::size_t physical_cores() {
#if defined(__linux__)
    int nproc = sysconf(_SC_NPROCESSORS_ONLN);
    return static_cast<std::size_t>(nproc);
#elif defined(__APPLE__)
    int nproc = 0;
    size_t len = sizeof(nproc);
    sysctlbyname("hw.physicalcpu", &nproc, &len, nullptr, 0);
    return static_cast<std::size_t>(nproc);
#elif defined(_WIN32)
    // On Windows, both `std::thread::hardware_concurrency` and `GetSystemInfo`
    // return at most 64 cores, as limited by a single windows processor group.
    // However, starting with newer versions of Windows, applications can seamlessly
    // span across multiple processor groups.
    DWORD buffer_size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size);
    if (buffer_size == 0) throw std::runtime_error("GetLogicalProcessorInformationEx failed to get buffer size");

    using core_info_t = PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    std::vector<BYTE> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<core_info_t>(buffer.data()),
                                          &buffer_size))
        throw std::runtime_error("GetLogicalProcessorInformationEx failed to get core info");

    std::size_t core_count = 0;

    for (DWORD buffer_progress = 0; buffer_progress < buffer_size;) {
        core_info_t ptr = reinterpret_cast<core_info_t>(buffer.data() + buffer_progress);
        if (ptr->Relationship == RelationProcessorCore) ++core_count;
        buffer_progress += ptr->Size;
    }

    return core_count;
#else
    return std::thread::hardware_concurrency();
#endif
}

/**
 */
#include <algorithm> // `std::sort`
#include <numeric>   // `std::iota`

/**
 *  @brief A minimalistic `std::vector` replacement, wrapping an aligned
 *      allocation similar to `std::unique_ptr`.
 *  @see https://stackoverflow.com/a/79363156/2766161
 */
template <typename type_>
class aligned_array {

    type_ *data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t alignment_ = 0;

  public:
    aligned_array(std::size_t size, std::size_t alignment = 64) : size_(size), alignment_(alignment) {
        // With `std::aligned_alloc` in C++17, an exception won't be raised, which may be preferred in
        // some environments. MSVC was late to adopt it, and developers would often use a combination
        // of lower-level `posix_memalign` and `_aligned_malloc`/`_aligned_free` across Unix and Windows.
        data_ = (type_ *)::operator new(sizeof(type_) * size_, std::align_val_t(alignment_));
    }
    ~aligned_array() noexcept { ::operator delete(data_, sizeof(type_) * size_, std::align_val_t(alignment_)); }

    aligned_array(aligned_array const &) = delete;
    aligned_array &operator=(aligned_array const &) = delete;
    aligned_array(aligned_array &&) = delete;
    aligned_array &operator=(aligned_array &&) = delete;

    type_ *begin() const noexcept { return data_; }
    type_ *end() const noexcept { return data_ + size_; }
    type_ &operator[](std::size_t index) noexcept { return data_[index]; }
    type_ operator[](std::size_t index) const noexcept { return data_[index]; }
};

/**
 *  The name of the attribute, however, differs between compilers!
 */
#if defined(_MSC_VER)
#define LESS_SLOW_ALWAYS_INLINE [[msvc::forceinline]] inline // `__forceinline`
#elif defined(__GNUC__)
#define LESS_SLOW_ALWAYS_INLINE [[gnu::always_inline]] inline
#elif defined(__clang__)
#define LESS_SLOW_ALWAYS_INLINE [[clang::always_inline]] inline
#else
#define LESS_SLOW_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

/**
 *  @brief Checks if a number is a power of two.
 *
 *  A power of two has exactly one bit set, so `x & (x - 1)` clears it and
 *  yields zero. `std::has_single_bit` in C++20 says the same thing, as does
 *  `__builtin_popcountll` on GCC; all three compile to one instruction.
 *
 *  @see "Bit Twiddling Hacks" by Sean Eron Anderson:
 *       https://graphics.stanford.edu/~seander/bithacks
 */
LESS_SLOW_ALWAYS_INLINE bool is_power_of_two(std::uint64_t x) noexcept { return x && !(x & (x - 1)); }

/**
 *  @brief Reads the contents of a file from the specified path into a string.
 */
inline std::string read_file_contents(std::string const &path) {
    std::ifstream file(path);
    std::string content;
    if (!file.is_open()) return "";
    std::getline(file, content);
    file.close();
    return content;
}

/**
 *  in C++ 17 and newer, if the `__cpp_lib_hardware_interference_size` feature
 *  macro is defined. But this will be incorrect, if the compilation platform
 *  is different from the runtime platform.
 *
 *  A more advanced approach would be to use hardware-specific instructions,
 *  like the @b `cpuid` on x86, and infer the cache line size from the returned
 *  bitmasks. That's however, not only different on Arm, but also differs
 *  between Intel and AMD!
 */
inline std::size_t fetch_cache_line_width() {

#if defined(__linux__)
    // On Linux, we can read the cache line size and the L2 cache size from the
    // "sysfs" virtual filesystem. It can provide the properties of each individual
    // CPU core.
    std::string file_contents = read_file_contents("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size");
    std::size_t cache_line_size = std::stoull(file_contents);
    return cache_line_size;

#elif defined(__APPLE__)
    // On macOS, we can use the `sysctlbyname` function to read the
    // `hw.cachelinesize` and `hw.l2cachesize` values into unsigned integers.
    // You can achieve the same by using the `sysctl -a` command-line utility.
    size_t size;
    size_t len = sizeof(size);
    if (sysctlbyname("hw.cachelinesize", &size, &len, nullptr, 0) == 0) return size;

#elif defined(_WIN32)
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION buffer[256];
    DWORD len = sizeof(buffer);
    if (GetLogicalProcessorInformation(buffer, &len))
        for (size_t i = 0; i < len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION); ++i)
            if (buffer[i].Relationship == RelationCache && buffer[i].Cache.Level == 1) return buffer[i].Cache.LineSize;
#endif

    return 0;
}


/**
 *  Chapter 10 and `main` both need these. `fetch_linux_kernel_version` used to
 *  live behind an io_uring kernel-version guard while `main` guarded its call
 *  with only `__linux__` — a mismatch that would not have linked on an older
 *  kernel. Here it needs nothing but `uname`.
 */
#include <array>     // `std::array`
#include <cstdio>    // `popen`, `fgets`, `pclose`
#include <stdexcept> // `std::runtime_error`
#include <utility>   // `std::pair`
#if defined(__linux__)
#include <sys/utsname.h> // `uname`
#endif

#if defined(__linux__) || defined(__APPLE__)
inline std::string execute_system_call(std::string const &command) {
    std::array<char, 1024> buffer {};
    std::string result;
    if (FILE *pipe = popen(command.c_str(), "r")) {
        while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) result += buffer.data();
        pclose(pipe);
    }
    return result;
}
#endif

/**
 *  @brief Fetches the public IP address of the default networking
 *         interface on the current machine.
 */
inline std::string fetch_public_ip() {
#if defined(__linux__)
    // Try Linux approach
    std::string command = R"(ip route get 8.8.8.8 | sed -nE 's/.*src ([0-9\.]+).*/\1/p')";
    std::string output = execute_system_call(command);
    // Trim whitespace
    if (!output.empty())
        while (!output.empty() && isspace(output.back())) output.pop_back();
    return output;
#elif defined(__APPLE__)
    // Try macOS approach with `ipconfig getifaddr en0`
    std::string command = "ipconfig getifaddr en0";
    std::string output = execute_system_call(command);
    // Trim whitespace
    if (!output.empty())
        while (!output.empty() && isspace(output.back())) output.pop_back();

    return output; // Could still be empty
#else
    return {};
#endif
}

#if defined(__linux__)
inline std::pair<int, int> fetch_linux_kernel_version() {
    struct utsname buffer;
    if (uname(&buffer) < 0) throw std::runtime_error("Failed to fetch Linux kernel version");
    int major = 0, minor = 0;
    // Attempt to parse something like "5.19.0-38-generic" into major=5, minor=19
    std::sscanf(buffer.release, "%d.%d", &major, &minor);
    return {major, minor};
}
#endif // defined(__linux__)
