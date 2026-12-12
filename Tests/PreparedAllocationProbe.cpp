#include "PreparedAllocationProbe.h"
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
thread_local bool tracking = false;
thread_local std::size_t allocations = 0;
void count() noexcept {
    if (tracking) ++allocations;
}
void* allocate(std::size_t n) {
    count();
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* allocateAligned(std::size_t n, std::size_t alignment) {
    count();
    if (!n) n = 1;
#ifdef _WIN32
    if (auto* p = _aligned_malloc(n, alignment)) return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, n) == 0) return p;
#endif
    throw std::bad_alloc();
}
void freeAligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}

PreparedAllocationProbe::PreparedAllocationProbe() noexcept { allocations = 0; tracking = true; }
PreparedAllocationProbe::~PreparedAllocationProbe() { tracking = false; }
std::size_t PreparedAllocationProbe::finish() noexcept { tracking = false; return allocations; }

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocateAligned(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocateAligned(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { freeAligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { freeAligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { freeAligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { freeAligned(p); }
