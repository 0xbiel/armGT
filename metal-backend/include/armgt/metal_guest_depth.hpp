#pragma once

#include "armgt/metal_guest_texture.hpp"

#include <bitset>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt {

enum class MetalDepthCompare : std::uint8_t { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always };

enum class MetalStencilOp : std::uint8_t {
    Keep, Zero, Replace, IncrementClamp, DecrementClamp, Invert, IncrementWrap, DecrementWrap,
};

struct MetalStencilFace {
    MetalDepthCompare compare = MetalDepthCompare::Always;
    MetalStencilOp stencil_fail = MetalStencilOp::Keep;
    MetalStencilOp pass = MetalStencilOp::Keep;
    MetalStencilOp depth_fail = MetalStencilOp::Keep;
    std::uint8_t read_mask = 0xff;
    std::uint8_t write_mask = 0;

    auto operator<=>(const MetalStencilFace&) const = default;
};

struct MetalStencilState {
    MetalStencilFace front;
    MetalStencilFace back;

    auto operator<=>(const MetalStencilState&) const = default;
};

struct MetalStencilReferences {
    std::uint8_t front = 0;
    std::uint8_t back = 0;
};

struct MetalGuestDepthRegisters {
    std::uint32_t render_control = 0;
    std::uint32_t view = 0;
    std::uint32_t htile_base = 0;
    std::uint32_t htile_surface = 0;
    std::uint32_t z_info = 0;
    std::uint32_t z_read_base = 0;
    std::uint32_t z_write_base = 0;
    std::uint32_t stencil_info = 0;
    std::uint32_t stencil_read_base = 0;
    std::uint32_t stencil_write_base = 0;
    std::uint32_t stencil_control = 0;
    std::uint32_t stencil_ref_front = 0;
    std::uint32_t stencil_ref_back = 0;
    std::uint32_t stencil_clear = 0;
    std::uint32_t size = 0;
    std::uint32_t slice = 0;
    std::uint32_t control = 0;
    std::uint32_t clear_value_bits = 0;
    bool control_written = false;

    bool operator==(const MetalGuestDepthRegisters&) const = default;
};

struct MetalGuestDepthSurface {
    std::uint64_t address;
    std::uint32_t width;
    std::uint32_t height;
    MetalGuestTextureFormat format;
    std::uint32_t tile_mode;
    std::uint32_t sample_count = 1;

    bool IsSparseDepth16() const {
        return tile_mode == 6 && sample_count == 1 && format == MetalGuestTextureFormat::Depth16;
    }

    bool operator==(const MetalGuestDepthSurface&) const = default;
};

inline constexpr std::uint32_t kMetalDepthSliceLimit = 2048;
// Bound both CPU recovery and the GPU detile permutation table (256² D32).
inline constexpr unsigned kMetalDirectShadowLayers = 10;

struct MetalDepthSlices {
    std::uint32_t first = 0;
    std::uint32_t count = 1;

    bool Valid() const { return first < kMetalDepthSliceLimit && count && count <= kMetalDepthSliceLimit - first; }
    std::uint32_t End() const { return first + count; }
    bool operator==(const MetalDepthSlices&) const = default;
};

struct MetalGuestStencilPass {
    std::uint64_t address;
    std::uint32_t width;
    std::uint32_t height;
    MetalDepthSlices slices;
    MetalStencilState state;
    MetalStencilReferences references;
    std::uint32_t sample_count = 1;

    bool Writes() const { return state.front.write_mask || state.back.write_mask; }
};

class MetalDepthContents {
public:
    void Initialize(MetalDepthSlices slices);
    void Invalidate(MetalDepthSlices slices);
    void Merge(const MetalDepthContents& other) { slices_ |= other.slices_; }
    void Remove(const MetalDepthContents& other) { slices_ &= ~other.slices_; }
    bool Has(MetalDepthSlices slices) const;
    bool Intersects(MetalDepthSlices slices) const;
    bool Any() const { return slices_.any(); }
    bool HasSlice(std::uint32_t slice) const { return slice < kMetalDepthSliceLimit && slices_[slice]; }

private:
    std::bitset<kMetalDepthSliceLimit> slices_;
};

struct MetalGuestDepthPass {
    std::optional<MetalGuestDepthSurface> surface;
    MetalDepthSlices slices;
    std::uint64_t guest_slice_bytes = 0;
    MetalDepthCompare compare = MetalDepthCompare::Less;
    bool write = true;
    std::optional<float> clear;
    std::optional<MetalGuestStencilPass> stencil;
    bool raw_write = false;
};

struct MetalGuestSampledDepth {
    struct Crop {
        std::uint32_t width;
        std::uint32_t height;
        std::uint64_t guest_slice_bytes;
    };

    MetalGuestDepthSurface surface;
    MetalDepthSlices slices;
    MetalGuestTextureType type;
    std::optional<Crop> crop;

    std::uint64_t RequiredSliceBytes() const { return crop ? crop->guest_slice_bytes : 0; }
    // Bytes needed to bound a feedback read. An uncropped view still
    // accepts a padded backing stride when matching an attachment.
    [[nodiscard]] std::uint64_t FeedbackSliceBytes() const;
    bool MatchesBacking(const MetalGuestDepthSurface& backing, std::uint64_t stride) const {
        return surface == backing && (!crop || stride == crop->guest_slice_bytes);
    }
};

// A default-initialized fixture can use an implicit depth attachment. Programmed guest
// depth targets require an exact surface and stored sample count.
[[nodiscard]] std::optional<MetalGuestDepthPass> ResolveMetalGuestDepth(
    const MetalGuestDepthRegisters& regs, std::string& error);
[[nodiscard]] std::optional<MetalGuestSampledDepth> DecodeMetalGuestSampledDepth(
    std::span<const std::uint32_t, 8> words, MetalGuestTextureFormat format,
    MetalGuestTextureType type);
[[nodiscard]] std::optional<MetalGuestTexture> DescribeMetalDepthBacking(
    const MetalGuestDepthSurface& surface, std::uint64_t guest_slice_bytes, std::uint32_t layers);
[[nodiscard]] std::optional<MetalGuestTexture> DescribeMetalStencilBacking(
    const MetalGuestDepthSurface& surface, std::uint64_t stencil_address, std::uint32_t layers);
[[nodiscard]] bool AliasesMetalDepthFloatBacking(const MetalGuestDepthSurface& surface,
                                                 std::uint64_t guest_slice_bytes,
                                                 const MetalGuestTexture& image);

} // namespace armgt
