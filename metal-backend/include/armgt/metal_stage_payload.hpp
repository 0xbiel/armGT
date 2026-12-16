#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <compression.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace armgt::stage_payload {

// GCN5 stores a word count and raw SPIR-V. A GCN6 record may instead
// set the high bit and store the byte count of the compressed block.
// The stage key and specialization data stay available for lazy lookups.
inline constexpr std::uint32_t kPacked = 1u << 31;
inline constexpr std::uint32_t kMaxWords = 1u << 20;
inline constexpr std::uint32_t kMaxSource = 8u << 20;
inline constexpr std::size_t kHeader = sizeof(std::uint32_t) + CC_SHA256_DIGEST_LENGTH;

inline std::size_t PayloadBytes(std::uint32_t field) {
    if (field & kPacked) {
        const auto size = field & ~kPacked;
        return size > kHeader && size < kMaxWords * sizeof(std::uint32_t) ? size : 0;
    }
    return field <= kMaxWords ? field * sizeof(std::uint32_t) : 0;
}

// An empty result tells the writer to keep the original representation.
template <typename Unit>
inline std::vector<std::uint8_t> PackBlock(std::span<const Unit> data, std::size_t limit) {
    if (data.size_bytes() < 1024 || data.size() > limit) return {};
    std::vector<std::uint8_t> packed(data.size_bytes() - 1);
    auto* bytes = reinterpret_cast<const std::uint8_t*>(data.data());
    const auto size = compression_encode_buffer(packed.data() + kHeader, packed.size() - kHeader,
                                                bytes, data.size_bytes(), nullptr, COMPRESSION_LZFSE);
    if (!size) return {};
    const auto count = static_cast<std::uint32_t>(data.size());
    std::memcpy(packed.data(), &count, sizeof(count));
    CC_SHA256(bytes, static_cast<CC_LONG>(data.size_bytes()), packed.data() + sizeof(count));
    packed.resize(kHeader + size);
    return packed;
}

template <typename Output>
inline bool UnpackBlock(std::span<const std::uint8_t> packed, Output& output, std::size_t limit) {
    constexpr auto stride = sizeof(typename Output::value_type);
    if (packed.size() <= kHeader) return false;
    std::uint32_t count;
    std::memcpy(&count, packed.data(), sizeof(count));
    const auto size = count * stride;
    if (!count || count > limit || packed.size() >= size) return false;
    // A full destination can also mean the stream was truncated. Leave
    // one extra element so that an overlong stream cannot pass the size check.
    Output decoded;
    decoded.resize(count + 1);
    auto* bytes = reinterpret_cast<std::uint8_t*>(decoded.data());
    if (compression_decode_buffer(bytes, size + stride, packed.data() + kHeader,
                                  packed.size() - kHeader, nullptr, COMPRESSION_LZFSE) != size) return false;
    std::array<std::uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256(bytes, static_cast<CC_LONG>(size), digest.data());
    if (std::memcmp(digest.data(), packed.data() + sizeof(count), digest.size()) != 0) return false;
    decoded.resize(count);
    output.swap(decoded);
    return true;
}

inline std::vector<std::uint8_t> Pack(std::span<const std::uint32_t> words) {
    return PackBlock(words, kMaxWords);
}

inline bool Unpack(std::span<const std::uint8_t> packed, std::vector<std::uint32_t>& words) {
    return UnpackBlock(packed, words, kMaxWords);
}

inline std::vector<std::uint8_t> PackSource(const std::string& source) {
    return PackBlock(std::span<const char>{source}, kMaxSource);
}

inline bool UnpackSource(std::span<const std::uint8_t> packed, std::string& source) {
    return UnpackBlock(packed, source, kMaxSource);
}

} // namespace armgt::stage_payload
