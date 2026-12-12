#pragma once
#include <cstddef>

// Test-only per-thread count of calls to the C++ replaceable allocation
// functions, including aligned allocation. Direct malloc in other code is
// not intercepted; this probe is not a general-purpose heap profiler.
class PreparedAllocationProbe {
public:
    PreparedAllocationProbe() noexcept;
    ~PreparedAllocationProbe();
    PreparedAllocationProbe(const PreparedAllocationProbe&) = delete;
    PreparedAllocationProbe& operator=(const PreparedAllocationProbe&) = delete;
    std::size_t finish() noexcept;
};
