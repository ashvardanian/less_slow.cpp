/**
 *  @brief  Direct member access, compile-time inspection, and runtime lookup.
 *  @file   less_slow_07_reflection.cpp
 */
#include "less_slow.hpp"

#include <array>
#include <concepts>
#include <string_view>
#include <utility>

#pragma region - Reflection

namespace {

struct object_t {
    virtual ~object_t() = default;
};

struct sample_t final : object_t {
    std::uint64_t value = 7;
    std::uint64_t count = 3;
};

template <typename object_type>
concept has_value = requires(object_type const &object) {
    { object.value } -> std::convertible_to<std::uint64_t>;
};

static_assert(has_value<sample_t>);
static_assert(!has_value<object_t>);

/**
 *  A requires expression can inspect a member the caller names in the source.
 *  C++20 provides no equivalent of Python's getattr for a runtime string.
 *  Publish the members clients may ask for in a table of pointers to members.
 *  A client using the same field repeatedly can resolve it once and cache it.
 */
using member_t = std::uint64_t sample_t::*;
constexpr std::array fields {
    std::pair {std::string_view {"count"}, &sample_t::count},
    std::pair {std::string_view {"value"}, &sample_t::value},
};

constexpr member_t field_named(std::string_view name) {
    for (auto [field, member] : fields)
        if (field == name) return member;
    return nullptr;
}

enum class access_t { direct, constrained, by_name, cached };

template <access_t access>
void reflection_field_access(bm::State &state) {
    sample_t sample;
    sample_t const *row = &sample;
    auto cached = field_named("value");
    if constexpr (access == access_t::cached) bm::DoNotOptimize(cached);

    for (auto _ : state) {
        bm::DoNotOptimize(row);
        std::uint64_t value;
        if constexpr (access == access_t::direct) value = row->value;
        else if constexpr (access == access_t::constrained) {
            auto read_value = []<has_value object_type>(object_type const &object) { return object.value; };
            value = read_value(*row);
        }
        else if constexpr (access == access_t::cached)
            value = row->*cached;
        else {
            std::string_view name = "value";
            bm::DoNotOptimize(name);
            auto member = field_named(name);
            if (member == nullptr) {
                state.SkipWithError("Unknown field");
                break;
            }
            value = row->*member;
        }
        bm::DoNotOptimize(value);
    }
}

BENCHMARK_TEMPLATE(reflection_field_access, access_t::direct);
BENCHMARK_TEMPLATE(reflection_field_access, access_t::constrained);
BENCHMARK_TEMPLATE(reflection_field_access, access_t::by_name);
BENCHMARK_TEMPLATE(reflection_field_access, access_t::cached);

/**
 *  A polymorphic base preserves the dynamic type of the object. RTTI can
 *  check that type and recover a derived pointer through dynamic_cast.
 *  It describes type identity and inheritance, so member names still use
 *  the separate table. Compare repeating the cast with keeping its result.
 */
template <bool cast_each_read>
void reflection_rtti(bm::State &state) {
    sample_t sample;
    object_t const *base = &sample;
    bm::DoNotOptimize(base);
    auto *row = dynamic_cast<sample_t const *>(base);
    if (row == nullptr) {
        state.SkipWithError("Unexpected dynamic type");
        return;
    }
    for (auto _ : state) {
        if constexpr (cast_each_read) {
            bm::DoNotOptimize(base);
            row = dynamic_cast<sample_t const *>(base);
            if (row == nullptr) {
                state.SkipWithError("Unexpected dynamic type");
                break;
            }
        }
        else
            bm::DoNotOptimize(row);
        auto value = row->value;
        bm::DoNotOptimize(value);
    }
}

BENCHMARK_TEMPLATE(reflection_rtti, true)->Name("reflection_rtti/cast_each_read");
BENCHMARK_TEMPLATE(reflection_rtti, false)->Name("reflection_rtti/cast_once");

} // namespace

#pragma endregion // - Reflection
