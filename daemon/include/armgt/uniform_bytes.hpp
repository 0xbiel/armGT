#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace armgt {
namespace detail {

// Probe distant words to reject ordinary images quickly. A positive result
// always requires an exact scan, including unaligned heads and partial tails.
template <bool zero>
inline bool MatchesByte(const void* data, std::size_t size, std::uint8_t value) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    const auto pattern = zero ? 0ull : std::uint64_t{value} * 0x0101010101010101ull;
    if (size >= 24) {
        std::uint64_t head, middle, tail;
        std::memcpy(&head, p, 8);
        std::memcpy(&middle, p + size / 2 - 4, 8);
        std::memcpy(&tail, p + size - 8, 8);
        if (((head ^ pattern) | (middle ^ pattern) | (tail ^ pattern)) != 0) return false;
    }
#if defined(__aarch64__)
    // Keep independent vector accumulators across several cache lines.
    // Reducing every 64 bytes serializes long runs of uniform render targets.
    const auto bytes = vdupq_n_u8(zero ? 0 : value);
    while (size >= 512) {
        uint8x16_t a{}, b{}, c{}, d{};
        for (std::size_t i = 0; i < 512; i += 64) {
            a = vorrq_u8(a, veorq_u8(vld1q_u8(p + i), bytes));
            b = vorrq_u8(b, veorq_u8(vld1q_u8(p + i + 16), bytes));
            c = vorrq_u8(c, veorq_u8(vld1q_u8(p + i + 32), bytes));
            d = vorrq_u8(d, veorq_u8(vld1q_u8(p + i + 48), bytes));
        }
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) return false;
        p += 512;
        size -= 512;
    }
    if (size >= 16) {
        uint8x16_t mismatch{};
        do {
            mismatch = vorrq_u8(mismatch, veorq_u8(vld1q_u8(p), bytes));
            p += 16;
            size -= 16;
        } while (size >= 16);
        if (vmaxvq_u8(mismatch)) return false;
    }
#endif
    while (size >= 8) {
        std::uint64_t word;
        std::memcpy(&word, p, 8);
        if (word != pattern) return false;
        p += 8;
        size -= 8;
    }
    for (std::size_t i = 0; i < size; ++i) {
        if (p[i] != value) return false;
    }
    return true;
}

} // namespace detail

inline bool IsAllZeroBytes(const void* data, std::size_t size) noexcept {
    return detail::MatchesByte<true>(data, size, 0);
}

inline bool IsUniformByte(const void* data, std::size_t size, std::uint8_t& value) noexcept {
    value = size ? *static_cast<const std::uint8_t*>(data) : 0;
    return value == 0 ? IsAllZeroBytes(data, size) : detail::MatchesByte<false>(data, size, value);
}

} // namespace armgt
