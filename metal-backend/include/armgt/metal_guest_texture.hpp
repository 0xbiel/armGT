#pragma once

#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

// A T# encodes a 46-bit byte address, while Liverpool accepts 40-bit GPU addresses.
inline constexpr std::uint64_t kLiverpoolGpuAddressLimit = std::uint64_t{1} << 40;
inline constexpr std::uint32_t kMaxMetalGuestArrayLayers = 2048;
inline constexpr std::uint32_t kMaxMetalGuestVolumeExtent = 2048;

constexpr std::uint64_t MetalGuestTextureAddress(std::uint32_t word0, std::uint32_t word1) noexcept {
    return ((std::uint64_t{word1 & 63u} << 32) | word0) << 8;
}

constexpr bool IsAddressableMetalGuestTexture(std::uint64_t address) noexcept {
    return address != 0 && address < kLiverpoolGpuAddressLimit;
}

constexpr bool HasInvalidMsaaArrayLevels(std::uint32_t word3) noexcept {
    return (word3 >> 28) == 15u && (word3 & 0x000cf000u) != 0;
}

// Each 3-bit channel selector accepts constants 0/1 and components 4..7.
// Test for 2/3 (middle bit set, high bit clear) across all four channels.
constexpr bool HasReservedTextureSelector(std::uint32_t word3) noexcept {
    return (word3 & ~(word3 >> 1) & 0x492u) != 0;
}

constexpr bool HasNonSquareCubeFaces(std::span<const std::uint32_t, 8> words) noexcept {
    return (words[3] >> 28) == 11u && (words[2] & 0x3fffu) != ((words[2] >> 14) & 0x3fffu);
}

// Array T#s store a count minus one. Cube counts expand into six layers
// each before power-of-two padding and before selecting a view.
constexpr std::uint32_t MetalGuestArrayBackingLayers(std::span<const std::uint32_t, 8> words) noexcept {
    const auto count = (words[4] & 0x1fffu) + 1u;
    const auto layers = (words[3] >> 28) == 11u ? count * 6u : count;
    return (words[3] & (1u << 25)) ? std::bit_ceil(layers) : layers;
}

enum class MetalGuestTextureType { Texture2D, Texture2DArray, Texture3D, Texture2DMultisample };

// GT7 leaves old data in slots that a draw doesn't use. Read as a T#, it can name a multisampled
// array, which no translated shader samples as an array: such a slot is compiled and bound as an
// empty texture. A shader without an array read samples the same T# as a plain multisampled one.
constexpr bool IsUnusableMsaaArray(std::uint32_t word3, MetalGuestTextureType compiled) noexcept {
    return (word3 >> 28) == 15u && compiled != MetalGuestTextureType::Texture2DMultisample;
}
enum class MetalGuestTextureFormat {
    Rgba8Unorm, Rgba8Srgb, Bc7Unorm, Bc7Srgb, Rg11b10Float, Rgba16Float, Rg32Uint,
    Depth16, Depth32, Bc3Unorm, R8Unorm, R32Float,
    R32Uint, R32Sint, R16Float, R16Unorm, R16Uint, Rg8Unorm, Rg16Float,
    Rgba8Uint, Rgba16Unorm, Rgba16Uint, Rgba32Float, Rgba32Uint, Rgb10a2Unorm,
    Bc1Unorm, Bc1Srgb, Bc3Srgb, Bc4Unorm, Bc5Unorm, Bc6hUfloat,
    R8Uint, Bc6hSfloat,
};
enum class MetalGuestTextureLayout {
    Linear, Thin1D, Thin2D, Thick1D, Depth2DThin64, Display2DThin, Depth2DThinPrt256, Depth2DThin128,
    ThinPrt, Thin2DPrt
};

constexpr bool IsSparsePrtLayout(MetalGuestTextureLayout layout) noexcept {
    return layout == MetalGuestTextureLayout::Depth2DThinPrt256 ||
           layout == MetalGuestTextureLayout::ThinPrt ||
           layout == MetalGuestTextureLayout::Thin2DPrt;
}
enum class MetalGuestSwizzle { Zero, One, Red, Green, Blue, Alpha };

struct MetalGuestTextureLayers {
    std::uint32_t first;
    std::uint32_t count;
};

struct MetalGuestTextureMip {
    std::uint64_t guest_offset;
    std::uint64_t guest_slice_bytes;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t depth;
    std::uint32_t pitch_blocks;
    std::optional<MetalGuestTextureLayout> storage_layout{};

    bool operator==(const MetalGuestTextureMip&) const = default;
};

struct MetalGuestTextureMipList {
    static constexpr std::size_t kCapacity = 16;
    std::array<MetalGuestTextureMip, kCapacity> elems{};
    std::uint8_t count = 0;

    constexpr MetalGuestTextureMipList() = default;
    MetalGuestTextureMipList(const MetalGuestTextureMipList& o) noexcept : count(o.count) {
        if (count) std::memcpy(elems.data(), o.elems.data(), count * sizeof(MetalGuestTextureMip));
    }
    MetalGuestTextureMipList& operator=(const MetalGuestTextureMipList& o) noexcept {
        if (this != &o) {
            count = o.count;
            if (count) std::memcpy(elems.data(), o.elems.data(), count * sizeof(MetalGuestTextureMip));
        }
        return *this;
    }
    MetalGuestTextureMipList(std::initializer_list<MetalGuestTextureMip> init) {
        for (const auto& m : init) {
            if (count < kCapacity) elems[count++] = m;
        }
    }
    explicit MetalGuestTextureMipList(std::size_t n) { resize(n); }

    bool empty() const noexcept { return count == 0; }
    std::size_t size() const noexcept { return count; }
    void clear() noexcept { count = 0; }
    void reserve(std::size_t) noexcept {}
    void resize(std::size_t n) noexcept {
        const auto capped = static_cast<std::uint8_t>(n < kCapacity ? n : kCapacity);
        for (std::uint8_t i = count; i < capped; ++i) elems[i] = MetalGuestTextureMip{};
        count = capped;
    }
    void push_back(const MetalGuestTextureMip& m) noexcept {
        if (count < kCapacity) elems[count++] = m;
    }
    template <class... Args>
    MetalGuestTextureMip& emplace_back(Args&&... args) noexcept {
        if (count < kCapacity) {
            elems[count] = MetalGuestTextureMip{std::forward<Args>(args)...};
            return elems[count++];
        }
        return elems[kCapacity - 1];
    }
    MetalGuestTextureMip& operator[](std::size_t i) noexcept { return elems[i]; }
    const MetalGuestTextureMip& operator[](std::size_t i) const noexcept { return elems[i]; }
    MetalGuestTextureMip& front() noexcept { return elems[0]; }
    const MetalGuestTextureMip& front() const noexcept { return elems[0]; }
    MetalGuestTextureMip& back() noexcept { return elems[count - 1]; }
    const MetalGuestTextureMip& back() const noexcept { return elems[count - 1]; }
    MetalGuestTextureMip* data() noexcept { return elems.data(); }
    const MetalGuestTextureMip* data() const noexcept { return elems.data(); }
    MetalGuestTextureMip* begin() noexcept { return elems.data(); }
    const MetalGuestTextureMip* begin() const noexcept { return elems.data(); }
    MetalGuestTextureMip* end() noexcept { return elems.data() + count; }
    const MetalGuestTextureMip* end() const noexcept { return elems.data() + count; }

    bool operator==(const MetalGuestTextureMipList& o) const noexcept {
        if (count != o.count) return false;
        for (std::uint8_t i = 0; i < count; ++i) {
            if (!(elems[i] == o.elems[i])) return false;
        }
        return true;
    }
};

struct MetalGuestTexture {
    MetalGuestTextureFormat format;
    MetalGuestTextureType type;
    MetalGuestTextureLayout layout;
    std::uint64_t address;
    std::array<MetalGuestSwizzle, 4> swizzle;
    MetalGuestTextureMipList mips;
    std::uint32_t layers;
    bool repack_11_11_10 = false;
    std::uint32_t guest_first_layer = 0;
    std::uint32_t sample_count = 1;
    std::uint16_t min_lod_fixed = 0;

    std::uint32_t MinLodLevel() const noexcept { return min_lod_fixed >> 8; }

    bool operator==(const MetalGuestTexture& o) const noexcept {
        return address == o.address && mips.count == o.mips.count && format == o.format &&
               layers == o.layers && guest_first_layer == o.guest_first_layer &&
               type == o.type && layout == o.layout &&
               sample_count == o.sample_count && min_lod_fixed == o.min_lod_fixed &&
               repack_11_11_10 == o.repack_11_11_10 && swizzle == o.swizzle && mips == o.mips;
    }

    static MetalGuestTexture Unbacked(MetalGuestTextureFormat format, MetalGuestTextureType type);

    std::uint32_t BlockExtent() const;
    std::uint32_t BytesPerBlock() const;
    MetalGuestTextureLayout MipLayout(const MetalGuestTextureMip& mip) const {
        return mip.storage_layout.value_or(layout);
    }
    std::uint64_t GuestLayerBytes(const MetalGuestTextureMip& mip) const;
    std::uint64_t GuestReadBytes() const;
    std::uint64_t TightRowBytes(const MetalGuestTextureMip& mip) const;
    std::uint64_t TightSliceBytes(const MetalGuestTextureMip& mip) const;

    // Converts one layer in this view (all depth slices for a 3D texture) to tight Metal upload order.
    [[nodiscard]] bool Detile(const MetalGuestTextureMip& mip, std::span<const std::byte> source,
                              std::span<std::byte> dest, std::uint32_t layer = 0) const;
    // Writes visible texels from Metal's tight layout and preserves guest padding.
    [[nodiscard]] bool Retile(const MetalGuestTextureMip& mip, std::span<const std::byte> source,
                              std::span<std::byte> dest, std::uint32_t layer = 0) const;
};

struct MetalGuestTextureHash {
    std::size_t operator()(const MetalGuestTexture& tex) const noexcept {
        auto mix = [](std::size_t h, std::uint64_t v) noexcept {
            h ^= std::hash<std::uint64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        std::size_t h = 0;
        h = mix(h, tex.address);
        h = mix(h, (static_cast<std::uint64_t>(tex.format) << 32) |
                       (static_cast<std::uint64_t>(tex.type) << 16) |
                       (static_cast<std::uint64_t>(tex.layout) << 8) |
                       static_cast<std::uint64_t>(tex.repack_11_11_10 ? 1u : 0u));
        h = mix(h, (static_cast<std::uint64_t>(tex.layers) << 32) | tex.guest_first_layer);
        if (tex.sample_count != 1) h = mix(h, tex.sample_count);
        if (tex.min_lod_fixed != 0) h = mix(h, tex.min_lod_fixed);
        const std::uint64_t swz =
            static_cast<std::uint64_t>(tex.swizzle[0]) |
            (static_cast<std::uint64_t>(tex.swizzle[1]) << 8) |
            (static_cast<std::uint64_t>(tex.swizzle[2]) << 16) |
            (static_cast<std::uint64_t>(tex.swizzle[3]) << 24) |
            (static_cast<std::uint64_t>(tex.mips.size()) << 32);
        h = mix(h, swz);
        for (const auto& mip : tex.mips) {
            h = mix(h, mip.guest_offset);
            h = mix(h, mip.guest_slice_bytes);
            h = mix(h, (static_cast<std::uint64_t>(mip.width) << 32) | mip.height);
            h = mix(h, (static_cast<std::uint64_t>(mip.depth) << 32) | mip.pitch_blocks);
            if (mip.storage_layout) {
                h = mix(h, static_cast<std::uint64_t>(*mip.storage_layout) + 1u);
            }
        }
        return h;
    }
};

// Expected format and type are the selected shader permutation's image view.
[[nodiscard]] std::optional<MetalGuestTexture> DecodeMetalGuestTexture(
    std::span<const std::uint32_t, 8> words, MetalGuestTextureFormat format, MetalGuestTextureType type);
// Returns a pointer into a thread-local decode cache (valid until the next call on the same thread).
[[nodiscard]] const MetalGuestTexture* DecodeMetalGuestTextureCached(
    std::span<const std::uint32_t, 8> words, MetalGuestTextureFormat format, MetalGuestTextureType type,
    bool* exceeds_resource_limits = nullptr);

enum class MetalGuestClamp { Repeat, MirrorRepeat, Edge, MirrorEdge, Border };
enum class MetalGuestMipFilter { None, Nearest, Linear };
enum class MetalGuestBorder { TransparentBlack, OpaqueBlack, White };
enum class MetalGuestReduction { WeightedAverage, Minimum, Maximum };

struct MetalGuestSampler {
    std::array<MetalGuestClamp, 3> address;
    MetalGuestMipFilter mip_filter;
    MetalGuestBorder border;
    std::optional<std::uint8_t> depth_compare;
    float min_lod;
    float max_lod;
    float lod_bias;
    std::uint8_t anisotropy;
    bool min_linear;
    bool mag_linear;
    MetalGuestReduction reduction = MetalGuestReduction::WeightedAverage;

    auto operator<=>(const MetalGuestSampler&) const = default;
};

[[nodiscard]] std::optional<MetalGuestSampler> DecodeMetalGuestSampler(
    std::span<const std::uint32_t, 4> words, bool depth_comparison, bool lowered_2d_addressing = false);

// Decodes the live T# word 1 (DataFormat + NumberFormat) for non-depth, non-integer
// float-sampled formats whose NumberConversion is None (UNORM/SNORM/FLOAT/SRGB).
[[nodiscard]] std::optional<MetalGuestTextureFormat> DecodeMetalGuestFloatTextureFormat(
    std::uint32_t word1) noexcept;

// The native shader compiler and DirectMetalBackend use the system's default Metal device.
[[nodiscard]] bool CanBindMetalGuestSamplerReduction(const MetalGuestSampler& sampler);

} // namespace armgt
