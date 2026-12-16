#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace armgt::metal {

// The caller must pin the entire CPU-owned color subresource. Short probes
// only reject candidates. Acceptance requires every byte to match the first
// stored word, including the final word. Unaligned input is valid.
inline std::optional<std::uint32_t> UniformRg11SeedWord(
    std::span<const std::byte> bytes, bool repack) noexcept {
    constexpr std::size_t width = sizeof(std::uint32_t);
    if (bytes.size() < width || bytes.size() % width) return std::nullopt;
    std::uint32_t first;
    std::memcpy(&first, bytes.data(), width);
    if (first == 0) return std::nullopt; // The ordinary zero path handles this.
    // Match CopyPackedFloat<false> in the unoptimized guest detiler.
    const std::uint32_t word = repack ?
        (first >> 21) | (((first >> 10) & 0x7ffu) << 11) | ((first & 0x3ffu) << 22) : first;
    const auto normal_or_zero = [](std::uint32_t bits, unsigned mantissa) {
        const auto exp = bits >> mantissa;
        return bits == 0 || (exp != 0 && exp != 31);
    };
    // Avoid driver-dependent NaN, infinity and subnormal conversion.
    if (!normal_or_zero(word & 0x7ffu, 6) || !normal_or_zero((word >> 11) & 0x7ffu, 6) ||
        !normal_or_zero(word >> 22, 5)) return std::nullopt;
    const auto* raw = bytes.data();
    if (bytes.size() >= 4 * width) {
        const auto middle = (bytes.size() / (2 * width)) * width;
        if (std::memcmp(raw + middle, &first, width) ||
            std::memcmp(raw + bytes.size() - width, &first, width)) return std::nullopt;
    }
#if defined(__aarch64__)
    // Compare stored words before channel conversion. Load each cache line
    // once with independent accumulators. No alignment or extra padding is required.
    const auto expected = vreinterpretq_u8_u32(vdupq_n_u32(first));
    auto* p = reinterpret_cast<const std::uint8_t*>(raw);
    auto left = bytes.size();
    while (left >= 512) {
        uint8x16_t a{}, b{}, c{}, d{};
        for (unsigned i = 0; i < 512; i += 64) {
            a = vorrq_u8(a, veorq_u8(vld1q_u8(p + i), expected));
            b = vorrq_u8(b, veorq_u8(vld1q_u8(p + i + 16), expected));
            c = vorrq_u8(c, veorq_u8(vld1q_u8(p + i + 32), expected));
            d = vorrq_u8(d, veorq_u8(vld1q_u8(p + i + 48), expected));
        }
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) return std::nullopt;
        p += 512;
        left -= 512;
    }
    if (left >= 16) {
        uint8x16_t mismatch{};
        do {
            mismatch = vorrq_u8(mismatch, veorq_u8(vld1q_u8(p), expected));
            p += 16;
            left -= 16;
        } while (left >= 16);
        if (vmaxvq_u8(mismatch)) return std::nullopt;
    }
    while (left) {
        if (std::memcmp(p, &first, width)) return std::nullopt;
        p += width;
        left -= width;
    }
#else
    if (bytes.size() > width && std::memcmp(raw, raw + width, bytes.size() - width)) {
        return std::nullopt;
    }
#endif
    if (std::memcmp(raw, &first, width)) return std::nullopt;
    return word;
}

} // namespace armgt::metal
