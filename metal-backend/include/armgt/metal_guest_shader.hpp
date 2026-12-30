#pragma once

#include "armgt/metal_guest_texture.hpp"
#include "armgt/metal_guest_depth.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace armgt {

class GuestMemoryMap;
using MetalShaderInputReader = std::function<bool(std::uint64_t, std::span<std::byte>)>;
// Borrowed only for consecutive reads in one synchronous shader-table walk.
// The backend may expose a page after checking the whole mapping and its GPU hazards.
struct MetalShaderReadPage {
    std::uint64_t address = 0;
    std::span<const std::uint8_t> bytes;
    std::uint64_t mapping_generation = 0;
    std::uint64_t write_sequence = 0;
};
using MetalShaderInputFastReadFn = bool (*)(void*, std::uint64_t, std::span<std::byte>, MetalShaderReadPage*);

// A shader operation can materialize the exact guest inputs it reads. Standalone
// compilers and snapshots use the CPU-owned contents of the supplied map.
struct MetalShaderInputMemory {
    const GuestMemoryMap& map;
    MetalShaderInputReader read;
    MetalShaderInputFastReadFn fast_read_fn = nullptr;
    void* fast_read_ctx = nullptr;
    // Nonzero while guest memory may be treated as unchanged: the guest synchronization
    // epoch and the renderer write sequence. SRT walks with equal keys and user data
    // may reuse an earlier result. Zero disables reuse.
    std::uint64_t reuse_epoch = 0;
    std::uint64_t reuse_write_sequence = 0;
    enum class Queue { Graphics, Compute };
    Queue queue = Queue::Graphics;
    // Accept a shader built with an empty buffer even if the slot now looks like a real one.
    // Only for a draw whose own shader is still being built. Never combine it with a reuse epoch.
    bool ignore_empty_slots = false;

    MetalShaderInputMemory(const GuestMemoryMap& memory, MetalShaderInputReader reader = {},
                           std::uint64_t epoch = 0, std::uint64_t write_sequence = 0)
        : map(memory), read(std::move(reader)), reuse_epoch(epoch), reuse_write_sequence(write_sequence) {}
    MetalShaderInputMemory(const GuestMemoryMap& memory, MetalShaderInputFastReadFn fast_fn, void* fast_ctx,
                           std::uint64_t epoch = 0, std::uint64_t write_sequence = 0)
        : map(memory), fast_read_fn(fast_fn), fast_read_ctx(fast_ctx),
          reuse_epoch(epoch), reuse_write_sequence(write_sequence) {}
    [[nodiscard]] bool HasReader() const noexcept { return fast_read_fn != nullptr || static_cast<bool>(read); }
    [[nodiscard]] bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (fast_read_fn) return fast_read_fn(fast_read_ctx, address, bytes, nullptr);
        if (read) return read(address, bytes);
        return false;
    }
    operator const GuestMemoryMap&() const { return map; }
};

struct MetalGuestGraphicsProgram;
struct MetalGuestViewport;
struct MetalTessellationBinding;
struct MetalVerifiedShaderBuffer;
struct MetalVerifiedShaderStage;

struct alignas(16) MetalShadGtAuxData {
    float xoffset;
    float yoffset;
    float xscale;
    float yscale;
    std::array<std::uint8_t, 40> buffer_offsets{};
    std::array<std::uint32_t, 2> valid_buffers{};
    std::array<std::uint32_t, 2> valid_images{};
    std::array<std::uint32_t, 2> pixel_samplers{}; // bit per native Metal sampler slot

    [[nodiscard]] bool MarkBufferValid(std::uint32_t shader_index);
};

static_assert(offsetof(MetalShadGtAuxData, buffer_offsets) == 16);
static_assert(offsetof(MetalShadGtAuxData, valid_buffers) == 56);
static_assert(offsetof(MetalShadGtAuxData, valid_images) == 64);
static_assert(offsetof(MetalShadGtAuxData, pixel_samplers) == 72);
static_assert(sizeof(MetalShadGtAuxData) == 80);

[[nodiscard]] MetalShadGtAuxData MakeMetalShadGtAuxData(const MetalGuestViewport& viewport);

struct MetalGuestShader {
    std::vector<std::uint32_t> code;
    std::uint64_t hash;
};

inline constexpr std::size_t kMaxMetalGraphicsShaderWords = 0x4000;

struct MetalGuestShaderBuffer {
    std::uint64_t address;
    std::uint64_t byte_size;
    std::uint32_t stride;
    std::uint32_t control_word;
    bool swizzled = false;
    bool open_ended = false;
};

// Draws that bound a null image / default sampler for a binding with no verified descriptor.
extern std::atomic<std::uint64_t> g_metal_missing_binding_fallbacks;

struct MetalShaderStageInputs {
    struct NullBuffer {};
    struct FlatBuffer {};
    struct AuxData {};
    struct SharedMemory {};
    // The shader cannot sample this descriptor, but Metal still requires a typed binding.
    struct InactiveSampledImage {
        MetalGuestTextureFormat format;
        MetalGuestTextureType type;
    };
    struct GdsBuffer {
        bool writable = false;
    };
    struct TextureIndex { std::size_t value; };
    struct CachedTexture {};
    struct CachedBuffer {
        std::uint64_t address;
        std::uint64_t byte_size;
    };
    struct CachedSampler {
        MetalGuestSampler decoded;
    };
    struct RawTextureKey {
        std::size_t binding_index = 0;
        std::array<std::uint32_t, 8> words{};
        MetalGuestTextureFormat format{};
        MetalGuestTextureType type{};
        std::uint32_t layer_prefix = 0;
    };
    struct RawSamplerKey {
        std::size_t binding_index = 0;
        std::array<std::uint32_t, 4> words{};
        bool depth_comparison = false;
        bool lowered_2d_addressing = false;
    };
    // Guest buffer indices can repeat when several Metal arguments view one descriptor.
    using Binding = std::variant<std::size_t, NullBuffer, FlatBuffer, AuxData, SharedMemory, GdsBuffer,
                                 TextureIndex, MetalGuestSampledDepth, MetalGuestSampler,
                                 InactiveSampledImage, CachedTexture, CachedSampler, CachedBuffer>;
    std::vector<Binding> bindings;
    // Raster resolves cache hits directly. Keep the original indices for guard and LOD reads.
    std::vector<std::size_t> pending_bindings;
    // Keep the mip tables out of the hot array of buffer indices, samplers and cache hits.
    std::vector<MetalGuestTexture> textures;

    const MetalGuestTexture* GetTexture(const Binding& binding) const {
        const auto* index = std::get_if<TextureIndex>(&binding);
        return index ? &textures[index->value] : nullptr;
    }

    std::vector<RawTextureKey> binding_raw_textures;
    std::vector<RawSamplerKey> binding_raw_samplers;
    std::vector<MetalGuestShaderBuffer> guest_buffers;
    std::vector<std::uint8_t> guest_buffer_writable;
    std::vector<std::uint32_t> flat_words;
    std::span<const std::uint32_t> flat_words_view;
    MetalShadGtAuxData aux{};

    std::span<const std::uint32_t> FlatWords() const noexcept {
        return !flat_words_view.empty() ? flat_words_view : std::span<const std::uint32_t>{flat_words};
    }
};

struct MetalStageFastResolver {
    void* ctx = nullptr;
    bool (*try_texture)(void* ctx, std::size_t index, std::span<const std::uint32_t, 8> words,
                               MetalGuestTextureFormat format, MetalGuestTextureType type,
                               std::uint32_t layer_prefix) = nullptr;
    bool (*try_sampler)(void* ctx, std::size_t index, std::span<const std::uint32_t, 4> words,
                               bool depth_comparison, bool lowered_2d_addressing,
                               MetalGuestSampler& decoded) = nullptr;
    bool (*try_buffer)(void* ctx, std::size_t index, std::uint64_t address,
                              std::uint64_t byte_size) = nullptr;
};

// Record prefixes only when all shader accesses fit and the stage's null-buffer
// specializations force the required validity bits off.
void ProveMetalSampledLayerPrefixes(MetalVerifiedShaderStage& stage);

struct MetalSampledCubeSelector {
    std::uint32_t location;
    std::uint32_t component;
    static constexpr std::uint32_t faces_per_selector = 6;
    static constexpr std::uint32_t max_selector = 255;

    bool operator==(const MetalSampledCubeSelector&) const = default;
};

// For each triangle, resolve the linked vertex output at location/component
// and require all three values to be the same integer in [0, max_selector].
// Every sample then lies in the six layers beginning at faces_per_selector * value.
// The caller must verify the range fits and retain the full image and every mip.
[[nodiscard]] std::optional<MetalSampledCubeSelector> ProveMetalSampledCubeSelector(
    std::span<const std::uint32_t> spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding);

// ASC only: distinguish transient descriptor failures from unrelated input errors.
struct MetalComputeBufferCheck {
    std::uint64_t max_length;
    bool final_attempt;
    std::uint64_t invalid_address = 0;
    std::uint64_t invalid_size = 0;
    bool descriptor_mismatch = false;
};

[[nodiscard]] bool PrepareMetalShaderStageInputsInto(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
    const MetalVerifiedShaderStage& verified, const MetalGuestViewport& viewport,
    std::span<const MetalTessellationBinding> bindings, MetalShaderStageInputs& inputs,
    std::string& error, const MetalStageFastResolver* fast_resolver = nullptr,
    bool specialization_verified = false, std::uint32_t pixel_samplers = 0,
    MetalComputeBufferCheck* compute_check = nullptr);

[[nodiscard]] std::optional<MetalShaderStageInputs> PrepareMetalShaderStageInputs(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
    const MetalVerifiedShaderStage& verified, const MetalGuestViewport& viewport,
    std::span<const MetalTessellationBinding> bindings, std::string& error);

// Decodes a bounded, linear Sea Islands V# resource descriptor from shader user data.
[[nodiscard]] std::optional<MetalGuestShaderBuffer> DecodeMetalGuestShaderBuffer(
    std::span<const std::uint32_t, 4> words);

// Resolves a draw's buffer and validates its bounds and specialized descriptor fields.
[[nodiscard]] std::optional<MetalGuestShaderBuffer> ResolveMetalGuestShaderBuffer(
    const MetalVerifiedShaderBuffer& source, const MetalGuestGraphicsProgram& program,
    std::span<const std::uint32_t> words, const GuestMemoryMap* memory = nullptr,
    bool skip_mapping_check = false);

// Same, for a draw whose shader is already chosen. If that shader has no buffer in a slot, nothing is bound,
// whatever GT7 left there. An error here would drop everything that was submitted together with the draw.
[[nodiscard]] std::optional<MetalGuestShaderBuffer> ResolveBoundMetalGuestShaderBuffer(
    const MetalVerifiedShaderBuffer& source, const MetalGuestGraphicsProgram& program,
    std::span<const std::uint32_t> words, const GuestMemoryMap* memory, bool specialization_verified);

// Check specialization guards without computing the final upload extents.
// GT7 leaves old data in the slots of buffers that a draw doesn't use. A V# with an invalid type or a
// range outside the 40-bit address space is an empty buffer. The shader compiler and the check before
// every draw must agree on this, or the draw could never use the shader that was just built for it.
[[nodiscard]] constexpr bool IsImpossibleGuestBuffer(std::uint32_t w0, std::uint32_t w1, std::uint32_t records,
                                                     std::uint32_t control) noexcept {
    constexpr auto limit = std::uint64_t{1} << 40;
    const auto base = (std::uint64_t{w1 & 0xfffu} << 32) | w0;
    const std::uint64_t stride = (w1 >> 16) & 0x3fffu;
    if ((control >> 30) != 0 || base >= limit) return true;
    return records != UINT32_MAX && (stride ? stride * records : std::uint64_t{records}) > limit - base;
}

// No real buffer is this big and also runs past the end of the memory that it starts in.
inline constexpr std::uint64_t kHugeGuestBuffer = std::uint64_t{2} << 30;

[[nodiscard]] bool MatchMetalGuestShaderBuffers(std::span<const MetalVerifiedShaderBuffer> buffers,
                                                const MetalGuestGraphicsProgram& program,
                                                std::span<const std::uint32_t> words,
                                                const GuestMemoryMap& memory,
                                                bool ignore_empty_slots = false);

// Returns owned shader code and its OrbShdr hash, or an empty result for an invalid or unmapped binary.
[[nodiscard]] std::optional<MetalGuestShader> ReadMetalGuestShader(const GuestMemoryMap& memory,
    std::uint64_t shader_address,
    std::size_t max_code_words = std::numeric_limits<std::size_t>::max());

// Materializes GPU-written shader code pages via memory.read when needed before snapshotting.
[[nodiscard]] std::optional<MetalGuestShader> ReadMetalGuestShader(const MetalShaderInputMemory& memory,
    std::uint64_t shader_address,
    std::size_t max_code_words = std::numeric_limits<std::size_t>::max());

} // namespace armgt
