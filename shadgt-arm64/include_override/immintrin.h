#pragma once

#include <cstdint>

#if defined(__aarch64__) || defined(_M_ARM64)
static inline void _mm_pause() noexcept {
    asm volatile("yield" ::: "memory");
}

static inline std::uint64_t __rdtsc() noexcept {
    std::uint64_t val = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(val));
    return val;
}
#else
#include_next <immintrin.h>
#endif
