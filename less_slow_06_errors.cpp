/**
 *  @brief  Exceptions against status codes, and the cost of a log line.
 *  @file   less_slow_06_errors.cpp
 *
 *  Chapter 06 of `less_slow.cpp`. Shared symbols live in `less_slow.hpp`;
 *  everything else is declared next to its first use, as in the original.
 */
#include "less_slow.hpp"

// ! Standard headers this chapter inherited from earlier ones before the
// ! split. The file declares its own includes next to first use, so these
// ! are only the ones it never declared.
#include <algorithm>
#include <any>
#include <atomic>
#include <cassert>
#include <cmath>
#include <compare>
#include <coroutine>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <ranges>
#include <regex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#pragma region - Exceptions, Backups, Logging

#pragma region Errors

/**
 *  In the real world, control-flow gets messy, as different methods will
 *  break in different places. Let's imagine a system, that:
 *
 *  - Reads an integer from a text file.
 *  - Increments it.
 *  - Saves it back to the text file.
 *
 *  As soon as we start dealing with "external devices", as opposed to the CPU itself,
 *  failures become regular. The file may not exist, the integer may not be a number,
 *  the file may be read-only, the disk may be full, the file may be locked, etc.
 */
#include <charconv>  // `std::from_chars`, `std::to_chars`
#include <stdexcept> // `std::runtime_error`, `std::out_of_range`

constexpr std::size_t fail_period_read_integer_k = 6;
constexpr std::size_t fail_period_convert_to_integer_k = 11;
constexpr std::size_t fail_period_next_string_k = 17;
constexpr std::size_t fail_period_write_back_k = 23;

double get_max_value(std::vector<double> const &v) noexcept { return *(std::max_element(std::begin(v), std::end(v))); }

static std::string read_integer_from_file_or_throw( //
    [[maybe_unused]] std::string const &filename, std::size_t iteration_index) noexcept(false) {
    if (iteration_index % fail_period_read_integer_k == 0) throw std::runtime_error("File read failed");
    if (iteration_index % fail_period_convert_to_integer_k == 0) return "abc";
    // Technically, the constructor may throw `std::bad_alloc` if the allocation fails,
    // but given the Small String Optimization, it shouldn't happen in practice.
    return "1";
}

static std::size_t string_to_integer_or_throw( //
    std::string const &value, [[maybe_unused]] std::size_t iteration_index) noexcept(false) {
    // The `std::stoull` function may throw:
    // - `std::invalid_argument` if no conversion could be performed.
    // - `std::out_of_range` if the converted value would fall out of the range of the
    //   result type or if the underlying function sets `errno` to `ERANGE`.
    // The cleaner modern way to implement this is using `std::from_chars` in C++17.
    std::size_t integral_value = 0;
    std::from_chars_result result = std::from_chars(value.data(), value.data() + value.size(), integral_value);
    if (result.ec != std::errc()) throw std::out_of_range("Conversion failed");
    return integral_value;
}

static std::string integer_to_next_string_or_throw(std::size_t value, std::size_t iteration_index) noexcept(false) {
    if (iteration_index % fail_period_next_string_k == 0) throw std::runtime_error("Increment failed");
    value++;
    constexpr std::size_t buffer_size = 10;
    char buffer[buffer_size] {};
    std::to_chars_result result = std::to_chars(buffer, buffer + buffer_size, value);
    if (result.ec != std::errc()) throw std::out_of_range("Conversion failed");
    return std::string(buffer, result.ptr - buffer);
}

static void write_to_file_or_throw( //
    [[maybe_unused]] std::string const &filename, [[maybe_unused]] std::string const &value,
    std::size_t iteration_index) noexcept(false) {
    if (iteration_index % fail_period_write_back_k == 0) throw std::runtime_error("File write failed");
}

static void errors_throw(bm::State &state) {
    std::string const filename = "test.txt";
    std::size_t iteration_index = 0;
    for (auto _ : state) {
        iteration_index++;
        try {
            std::string read_value = read_integer_from_file_or_throw(filename, iteration_index);
            std::size_t integer_value = string_to_integer_or_throw(read_value, iteration_index);
            std::string next_value = integer_to_next_string_or_throw(integer_value, iteration_index);
            write_to_file_or_throw(filename, next_value, iteration_index);
        }
        catch (std::exception const &) {
        }
    }
}

BENCHMARK(errors_throw)->ComputeStatistics("max", get_max_value)->MinTime(2);
BENCHMARK(errors_throw)->ComputeStatistics("max", get_max_value)->MinTime(2)->Threads(physical_cores());

/**
 *  Until C++23, we don't have a `std::expected` implementation,
 *  but it's easy to design one using `std::variant` and `std::error_code`.
 */
#include <system_error> // `std::error_code`
#include <variant>      // `std::variant`

using std::operator""s;

template <typename value_type_>
class expected {
    std::variant<value_type_, std::error_code> value_;

  public:
    expected(value_type_ const &value) noexcept : value_(value) {}
    expected(std::error_code const &error) noexcept : value_(error) {}

    explicit operator bool() const noexcept { return std::holds_alternative<value_type_>(value_); }
    value_type_ const &value() const noexcept { return std::get<value_type_>(value_); }
    std::error_code const &error() const noexcept { return std::get<std::error_code>(value_); }
    template <typename function_type_>
    auto and_then(function_type_ &&f) const noexcept {
        if (std::holds_alternative<value_type_>(value_)) return f(std::get<value_type_>(value_));
        return *this;
    }
};

static expected<std::string> read_integer_from_file_or_variants( //
    [[maybe_unused]] std::string const &filename, std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_read_integer_k == 0) return std::error_code {EIO, std::generic_category()};
    if (iteration_index % fail_period_convert_to_integer_k == 0) return "abc"s;
    // Technically, the constructor may throw `std::bad_alloc` if the allocation fails,
    // but given the Small String Optimization, it shouldn't happen in practice.
    return "1"s;
}

static expected<std::size_t> string_to_integer_or_variants( //
    std::string const &value, [[maybe_unused]] std::size_t iteration_index) noexcept {
    std::size_t integral_value = 0;
    std::from_chars_result result = std::from_chars(value.data(), value.data() + value.size(), integral_value);
    if (result.ec != std::errc()) return std::make_error_code(result.ec);
    return integral_value;
}

static expected<std::string> integer_to_next_string_or_variants(std::size_t value,
                                                                std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_next_string_k == 0) return std::error_code {EIO, std::generic_category()};
    value++;
    constexpr std::size_t buffer_size = 10;
    char buffer[buffer_size] {};
    std::to_chars_result result = std::to_chars(buffer, buffer + buffer_size, value);
    if (result.ec != std::errc()) return std::make_error_code(result.ec);
    return std::string(buffer, result.ptr - buffer);
}

static std::error_code write_to_file_or_variants( //
    [[maybe_unused]] std::string const &filename, [[maybe_unused]] std::string const &value,
    std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_write_back_k == 0) return std::error_code {EIO, std::generic_category()};
    return std::error_code {};
}

static void errors_variants(bm::State &state) {
    std::string const filename = "test.txt";
    std::size_t iteration_index = 0;
    for (auto _ : state) {
        iteration_index++;
        auto read_result = read_integer_from_file_or_variants(filename, iteration_index);
        if (!read_result) continue;
        auto integer_result = string_to_integer_or_variants(read_result.value(), iteration_index);
        if (!integer_result) continue;
        auto next_result = integer_to_next_string_or_variants(integer_result.value(), iteration_index);
        if (!next_result) continue;
        auto write_error = write_to_file_or_variants(filename, next_result.value(), iteration_index);
        bm::DoNotOptimize(write_error);
    }
}

BENCHMARK(errors_variants)->ComputeStatistics("max", get_max_value)->MinTime(2);
BENCHMARK(errors_variants)->ComputeStatistics("max", get_max_value)->MinTime(2)->Threads(physical_cores());

/**
 *  As practice shows, STL is almost never the performance-oriented choice!
 *  It's often good enough to get started, but every major player reimplements
 *  STL-like primitives for its own needs. In some cases, no primitives are
 *  needed at all, as the language itself provides the necessary tools.
 *
 *  Instead of using the heavy `std::variant`, that will contain an integer
 *  to distinguish between the value and the error, plus the heavy error object
 *  itself, we can use a simple `struct` with a status code.
 */
enum class status : unsigned int {
    success,
    read_failed,
    convert_failed,
    increment_failed,
    write_failed,
};

template <typename value_type_>
struct result {
    value_type_ value;
    status status_code;
};

static result<std::string> read_integer_from_file_with_status( //
    [[maybe_unused]] std::string const &filename, std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_read_integer_k == 0) return {{}, status::read_failed};
    if (iteration_index % fail_period_convert_to_integer_k == 0) return {"abc"s, status::success};
    // Technically, the constructor may throw `std::bad_alloc` if the allocation fails,
    // but given the Small String Optimization, it shouldn't happen in practice.
    return {"1"s, status::success};
}

static result<std::size_t> string_to_integer_with_status( //
    std::string const &value, [[maybe_unused]] std::size_t iteration_index) noexcept {
    std::size_t integral_value = 0;
    std::from_chars_result result = std::from_chars(value.data(), value.data() + value.size(), integral_value);
    if (result.ec != std::errc()) return {0, status::convert_failed};
    return {integral_value, status::success};
}

static result<std::string> integer_to_next_string_with_status(std::size_t value, std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_next_string_k == 0) return {{}, status::increment_failed};
    value++;
    constexpr std::size_t buffer_size = 10;
    char buffer[buffer_size] {};
    std::to_chars_result result = std::to_chars(buffer, buffer + buffer_size, value);
    if (result.ec != std::errc()) return {{}, status::increment_failed};
    return {std::string(buffer, result.ptr - buffer), status::success};
}

static status write_to_file_with_status( //
    [[maybe_unused]] std::string const &filename, [[maybe_unused]] std::string const &value,
    std::size_t iteration_index) noexcept {
    if (iteration_index % fail_period_write_back_k == 0) return status::write_failed;
    return status::success;
}

static void errors_with_status(bm::State &state) {
    std::string const filename = "test.txt";
    std::size_t iteration_index = 0;
    for (auto _ : state) {
        iteration_index++;
        auto [read_result, read_status] = read_integer_from_file_with_status(filename, iteration_index);
        if (read_status != status::success) continue; // In large programs, consider adding `[[unlikely]]`
        auto [integer_result, integer_status] = string_to_integer_with_status(read_result, iteration_index);
        if (integer_status != status::success) continue; // In large programs, consider adding `[[unlikely]]`
        auto [next_result, next_status] = integer_to_next_string_with_status(integer_result, iteration_index);
        if (next_status != status::success) continue; // In large programs, consider adding `[[unlikely]]`
        auto write_status = write_to_file_with_status(filename, next_result, iteration_index);
        bm::DoNotOptimize(write_status);
    }
}

BENCHMARK(errors_with_status)->ComputeStatistics("max", get_max_value)->MinTime(2);
BENCHMARK(errors_with_status)->ComputeStatistics("max", get_max_value)->MinTime(2)->Threads(physical_cores());

/**
 *  On 16 Intel Xeon 4 cores:
 *  - Throwing an STL exception: @b 256ns single-threaded, @b 583ns multi-threaded.
 *  - Returning an STL error code: @b 12ns single-threaded, @b 24ns multi-threaded.
 *  - Returning a custom status code: @b 7ns single-threaded, @b 15ns multi-threaded.
 *
 *  On Apple M5 Pro, across 6 performance and 12 efficiency cores:
 *  - Throwing an STL exception: @b 540ns single-threaded, @b 767ns multi-threaded.
 *  - Returning an STL error code: @b 6ns single-threaded, @b 8ns multi-threaded.
 *  - Returning a custom status code: @b 4ns single-threaded, @b 5ns multi-threaded.
 *
 *  Those numbers explain, why over 20% of the industry members explicitly ban exceptions
 *  in their codebases, according to the 2020 Developer Ecosystem Survey by JetBrains.
 *
 *  @see "De-fragmenting C++: Making Exceptions and RTTI More Affordable and Usable"
 *       by Herb Sutter at CppCon 2019: https://youtu.be/ARYP83yNAWk
 *  @see "The State of Developer Ecosystem 2020" from JetBrains:
 *       https://www.jetbrains.com/lp/devecosystem-2020/cpp/
 *  @see "Better 'Goodput' Performance through C++ Exception Handling" from ScyllaDB:
 *       https://www.scylladb.com/2024/05/14/better-goodput-performance-through-c-exception-handling/
 */

#pragma endregion // Errors

#pragma region Logs
#if defined(__cpp_lib_source_location)

/**
 *  Similar to error handling, logging can be done in different ways.
 *  Nice logs may look like this:
 *
 *      [time] | [filename]:[source-line] <[code]> "[message]"
 *
 *  The time should be in a ISO 8601 format, and a line for `EPERM` may look like this:
 *
 *      YYYY-MM-DDTHH:MM:SS.mmm | less_slow.cpp:2053 <1> "Operation not permitted"
 *
 *  C++ has one of the best standard libraries for time - `std::chrono`, and one of
 *  the most powerful formatting libraries - `std::format`, derived from `fmt::`.
 *  Both are more capable than most users realize!
 */
#include <chrono>          // `std::chrono`
#include <source_location> // `std::source_location`
#include <string_view>     // `std::string_view`

using std::string_view_literals::operator""sv;

template <typename logger_type_>
static void logging(bm::State &state) {
    struct {
        int code;
        std::string_view message;
    } errors[3] = {
        {1, "Operation not permitted"sv},
        {12, "Cannot allocate memory"sv},
        {113, "No route to host"sv},
    };
    char buffer[1024];
    logger_type_ logger;
    std::size_t iteration_index = 0;
    std::size_t bytes_logged = 0;
    for (auto _ : state) {
        bytes_logged += logger(              //
            buffer, sizeof(buffer),          //
            std::source_location::current(), //
            errors[iteration_index % 3].code, errors[iteration_index % 3].message);
        iteration_index++;
    }
    state.SetBytesProcessed(bytes_logged);
}

struct log_printf_t {
    std::size_t operator()(                    //
        char *buffer, std::size_t buffer_size, //
        std::source_location const &location, int code, std::string_view message) const noexcept {
        // On MSVC, the `high_resolution_clock` is the `steady_clock`, which won't work with `to_time_t`.
        // `std::chrono::high_resolution_clock` is usually just an alias to either `system_clock` or
        // `steady_clock`. There is debate on whether using it is a good idea at all.
        // https://en.cppreference.com/w/cpp/chrono/high_resolution_clock
#if defined(_MSC_VER) || defined(__APPLE__)
        auto now = std::chrono::system_clock::now();
#else
        auto now = std::chrono::high_resolution_clock::now();
#endif
        auto time_since_epoch = now.time_since_epoch();

        // Extract seconds and milliseconds
        auto seconds = std::chrono::duration_cast<std::chrono::seconds>(time_since_epoch);
        auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(time_since_epoch) - seconds;

        // Format as ISO 8601: YYYY-MM-DDTHH:MM:SS.mmm
        auto time_t_now = std::chrono::system_clock::to_time_t(now);
        auto tm = std::gmtime(&time_t_now); // UTC only, no local timezone dependency

        int count_bytes = std::snprintf( //
            buffer, buffer_size,
            "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ | "                                     // time format
            "%s:%d <%03d> "                                                              // location and code format
            "\"%.*s\"\n",                                                                // message format
            tm->tm_year + 1900, tm->tm_mon + 1, tm->tm_mday,                             // date
            tm->tm_hour, tm->tm_min, tm->tm_sec, static_cast<int>(milliseconds.count()), // time
            location.file_name(), location.line(), code,                                 // location and code
            static_cast<int>(message.size()), message.data()                             // message of known length
        );
        return static_cast<std::size_t>(count_bytes);
    }
};

BENCHMARK(logging<log_printf_t>)->Name("log_printf")->MinTime(2);

/**
 *  Formatting `std::chrono` with `std::format` fails on both Windows and MacOS.
 */
#if !defined(_MSC_VER) && !defined(__APPLE__)
#if defined(__cpp_lib_format)
#include <format> // `std::format_to_n`

struct log_format_t {
    std::size_t operator()(                    //
        char *buffer, std::size_t buffer_size, //
        std::source_location const &location, int code, std::string_view message) const noexcept {

        auto now = std::chrono::high_resolution_clock::now();
        auto time_since_epoch = now.time_since_epoch();

        // Extract seconds and milliseconds
        auto seconds = std::chrono::duration_cast<std::chrono::seconds>(time_since_epoch);
        auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(time_since_epoch) - seconds;

        // ISO 8601 defines the format as: YYYY-MM-DDTHH:MM:SS.mmm
        // `%F` unpacks to `%Y-%m-%d`, implementing the "YYYY-MM-DD" part
        // `%T` would expand to `%H:%M:%S`, implementing the "HH:MM:SS" part
        // To learn more about syntax, read: https://fmt.dev/11.0/syntax/
        std::format_to_n_result<char *> result = std::format_to_n( //
            buffer, buffer_size,
            "{:%FT%R}:{:0>2}.{:0>3}Z | "                     // time format
            "{}:{} <{:0>3}> "                                // location and code format
            "\"{}\"\n",                                      // message format
            now, static_cast<unsigned int>(seconds.count()), // date and time
            static_cast<unsigned int>(milliseconds.count()), // milliseconds
            location.file_name(), location.line(), code,     // location and code
            message                                          // message of known length
        );
        return static_cast<std::size_t>(result.size);
    }
};

BENCHMARK(logging<log_format_t>)->Name("log_format")->MinTime(2);

#endif                   // defined(__cpp_lib_format)
#include <fmt/core.h>    // `std::format_to_n`
#include <fmt/compile.h> // compile-time format strings
#include <fmt/chrono.h>  // formatting for `std::chrono` types

struct log_fmt_t {
    std::size_t operator()(                    //
        char *buffer, std::size_t buffer_size, //
        std::source_location const &location, int code, std::string_view message) const noexcept {
        auto now = std::chrono::high_resolution_clock::now();
        auto time_since_epoch = now.time_since_epoch();

        // Extract seconds and milliseconds
        auto seconds = std::chrono::duration_cast<std::chrono::seconds>(time_since_epoch);
        auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(time_since_epoch) - seconds;

        // ISO 8601 defines the format as: YYYY-MM-DDTHH:MM:SS.mmm
        // `%F` unpacks to `%Y-%m-%d`, implementing the "YYYY-MM-DD" part
        // `%T` would expand to `%H:%M:%S`, implementing the "HH:MM:SS" part
        // To learn more about syntax, read: https://fmt.dev/11.0/syntax/
        fmt::format_to_n_result<char *> result = fmt::format_to_n( //
            buffer, buffer_size,
            FMT_COMPILE(                                     //
                "{:%FT%R}:{:0>2}.{:0>3}Z | "                 // time format
                "{}:{} <{:0>3}> "                            // location and code format
                "\"{}\"\n"),                                 // message format
            now, static_cast<unsigned int>(seconds.count()), // date and time
            static_cast<unsigned int>(milliseconds.count()), // milliseconds
            location.file_name(), location.line(), code,     // location and code
            message                                          // message of known length
        );
        return static_cast<std::size_t>(result.size);
    }
};

BENCHMARK(logging<log_fmt_t>)->Name("log_fmt")->MinTime(2);

/**
 *  The results for the logging benchmarks are as follows:
 *  - `log_printf`: @b 321ns
 *  - `log_format`: @b 416ns
 *  - `log_fmt`: @b 171ns
 *
 *  The `std::format` is based on the `fmt`, but it's clearly very far behind.
 *  The lack of compile-time format definitions and custom allocators support
 *  make the adaptation unusable for high-performance logging.
 *
 *  @see "{fmt} is Addictive! Using {fmt} and spdlog"
 *       by Jason Turner for C++ Weekly - Ep. 135: https://youtu.be/KeS1ehp9IiI
 *  @see "A modern formatting library for C++" by Victor Zverovich at CppCon 2017:
 *       https://youtu.be/ptba_AqFYCM
 */

#endif            // !defined(_MSC_VER)
#endif            // defined(__cpp_lib_source_location)
#pragma endregion // Logs

#pragma endregion // - Exceptions, Backups, Logging
