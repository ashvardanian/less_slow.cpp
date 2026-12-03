/**
 *  @brief  Entry point: system metadata, then Google Benchmark.
 *  @file   less_slow_main.cpp
 *
 *  Registration happens through static initialization in each chapter TU, so
 *  this file only has to start the harness. Benchmark ordering now follows
 *  link order rather than file order.
 */
#include <cstdio> // `std::printf`, no longer arriving transitively

#include "less_slow.hpp"

/**
 *  The default variant is to invoke the `BENCHMARK_MAIN()` macro.
 *  Alternatively, we can unpack it, if we want to augment the main function
 *  with more system logging logic or pre-process some datasets before running.
 */

int main(int argc, char **argv) {

    // Let's log the CPU specs:
    std::size_t const cache_line_width = fetch_cache_line_width();
    std::string const public_ip = fetch_public_ip();
    std::printf("Cache line width: %zu bytes\n", cache_line_width);
    std::printf("Public IP address: %s\n", public_ip.c_str());

// On Linux we can print more metadata:
#if defined(__linux__)
    auto [major, minor] = fetch_linux_kernel_version();
    std::printf("Linux kernel version: %d.%d\n", major, minor);
#endif

    // Make sure the defaults are set correctly:
    char arg0_default[] = "benchmark";
    char *args_default = arg0_default;
    if (!argv) argc = 1, argv = &args_default;
    bm::Initialize(&argc, argv);
    if (bm::ReportUnrecognizedArguments(argc, argv)) return 1;
    bm::RunSpecifiedBenchmarks();
    bm::Shutdown();
    return 0;
}
