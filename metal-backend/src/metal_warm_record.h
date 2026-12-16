#pragma once

#include "armgt/metal_msl_source.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <cstdint>
#include <string_view>

namespace armgt::msl {

inline constexpr char kLibraryFolder[] = "armgt_metallib_31_safe_v1";
inline constexpr std::uint32_t kWarmListMagic = 0x4D57304Du; // M0WM in file order

inline std::uint64_t Fnv(std::string_view a, std::string_view b, std::uint64_t seed, std::uint64_t prime) {
    std::uint64_t h = seed;
    for (unsigned char c : a) {
        h ^= c;
        h *= prime;
    }
    h ^= 0xffu;
    h *= prime;
    for (unsigned char c : b) {
        h ^= c;
        h *= prime;
    }
    return h;
}

// Two independent 64-bit hashes plus lengths identify a source without keeping a copy.
struct WarmKey {
    std::uint64_t h1 = 0;
    std::uint64_t h2 = 0;
    std::uint32_t entry_bytes = 0;
    std::uint32_t source_bytes = 0;
    bool operator==(const WarmKey&) const = default;
};
static_assert(sizeof(WarmKey) == 24);

inline WarmKey SourceKey(const MetalMslSource& program) {
    return {Fnv(program.entry_point, program.source, 14695981039346656037ull, 1099511628211ull),
            Fnv(program.source, program.entry_point, 0x9e3779b97f4a7c15ull, 0x100000001b3ull ^ 0x5bd1e995ull),
            static_cast<std::uint32_t>(program.entry_point.size()), static_cast<std::uint32_t>(program.source.size())};
}

inline std::string LibraryDigest(const MetalMslSource& program) {
    if (program.source.size() > UINT32_MAX) return {};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256(program.source.data(), static_cast<CC_LONG>(program.source.size()), digest.data());
    constexpr char hex[] = "0123456789abcdef";
    std::string name;
    name.reserve(2 * digest.size() + 9);
    for (const auto byte : digest) {
        name.push_back(hex[byte >> 4]);
        name.push_back(hex[byte & 15]);
    }
    return name;
}

} // namespace armgt::msl
