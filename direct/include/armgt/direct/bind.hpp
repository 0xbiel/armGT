#pragma once

#include <armgt/direct/buffer.hpp>
#include <armgt/direct/compiler.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace armgt::direct {

// The renderer accepts a narrower domain than the raw GCN descriptor.
inline constexpr std::uint64_t kBindingAddressLimit = std::uint64_t{1} << 40;

// A fixed layout keeps the same descriptor offsets for every draw using the
// same ordered Resource list. The first 16 dwords are the current user data.
inline constexpr std::uint32_t kMaxBindingResources = kBufferSlots - 1 + 128 + 16;
constexpr std::uint32_t BindingDword(std::size_t index) noexcept {
    return index < kMaxBindingResources ? 16u + 8u * static_cast<std::uint32_t>(index) : kNoResource;
}
constexpr std::uint32_t BindingDwords(std::size_t count) noexcept {
    return count <= kMaxBindingResources ? 16u + 8u * static_cast<std::uint32_t>(count) : 0u;
}

struct BindingReader {
    // Return the explicitly permitted contiguous byte count starting at
    // guest_base. nullopt means no permission. The root SGPR identifies
    // an original user address pair, or kNoSgpr for a decoded buffer.
    // A root's index is its RootMemory binding, or the first consumer
    // when resolving just a descriptor. Authorize the pair as a whole.
    // A mapped address alone does not grant access to neighboring data.
    std::function<std::optional<std::uint64_t>(std::uint32_t resource_index, ResourceKind kind,
                                              std::uint32_t root_sgpr, std::uint64_t guest_base)> extent;
    // Synchronous copy of only the proven RootWord requests. Return the
    // exact number of dwords copied. Never return or retain a host pointer.
    std::function<std::size_t(std::uint32_t resource_index, std::uint32_t root_sgpr,
                              std::uint64_t guest_address, std::span<std::uint32_t> out)> read;
    // The default callback accepts one descriptor. A range-aware reader
    // can accept up to 128 contiguous requested words from the same root.
    bool batch_adjacent_words{};
    // Optional non-owning fast callbacks (avoid std::function heap allocation on
    // hot draw paths). When non-null, these take precedence over extent/read.
    void* extent_ctx{};
    std::optional<std::uint64_t> (*extent_fn)(void*, std::uint32_t, ResourceKind,
                                              std::uint32_t, std::uint64_t){};
    void* read_ctx{};
    std::size_t (*read_fn)(void*, std::uint32_t, std::uint32_t,
                           std::uint64_t, std::span<std::uint32_t>){};
};

struct BindingLimits {
    std::uint32_t max_root_bytes{64u << 10}; // includes dynamic scalar reads
    std::uint32_t max_buffer_bytes{~std::uint32_t{0}};
    bool allow_checked_empty{};
    bool liverpool_raw_buffers{};
    // Compiled fragment bindings only. A zero-stride UINT_MAX descriptor
    // may use its full proven read prefix instead of its declared extent.
    bool bounded_open_ended{};
    // A nonempty buffer may be shorter than its proven read prefix: GCN
    // returns zero past the descriptor range. The caller must bind a copy
    // of byte_length bytes zero-filled to provenance.min_bytes.
    bool pad_short_buffers{};
};

struct ResolvedResource {
    Resource provenance;
    std::array<std::uint32_t, 8> words{};
    std::uint32_t word_count{};
    std::uint32_t flat_dword{};
    std::uint32_t slot{}; // Metal index within its buffer, texture or sampler space
    std::uint64_t address{};  // guest address for roots and buffers only
    std::uint32_t byte_length{}; // actually approved bytes, including any cap
    std::optional<BufferBinding> buffer; // full decoded declared range for Buffer
    bool dummy{}; // requires a safe zero buffer when binding a null descriptor
    bool bounded_open_ended{}; // byte_length covers every compiled access
    bool short_padded{}; // byte_length < provenance.min_bytes; see pad_short_buffers

    [[nodiscard]] std::span<const std::uint32_t> Words() const noexcept {
        return word_count <= words.size() ? std::span(words).first(word_count)
                                          : std::span<const std::uint32_t>{};
    }
};

// Diagnostics only: the last ShortRange on this thread. site 1 = mapping
// shorter than required, 2 = root table read, 3 = descriptor range below the
// proven read prefix, 4 = R32F view clipped by the budget.
struct ShortRangeInfo {
    std::uint32_t site{}, need{}, have{}, stride{};
    bool formatted{};
};
[[nodiscard]] ShortRangeInfo LastShortRange() noexcept;

enum class BindingError : std::uint8_t {
    None, BadPlan, BadSlot, BadRegister, BadAddress, Misaligned, Overflow, Limit,
    NoExtent, ShortRange, NoReader, ShortRead, BadBuffer, Callback, Allocation, NullBufferAddress
};

struct BindingPlan {
    BindingError error{BindingError::None};
    bool error_at_root{};
    std::uint8_t normalized_raw{};
    std::uint32_t error_resource{kNoResource};
    std::vector<ResolvedResource> resources;
    std::vector<std::uint32_t> flat_words;
    Parameters parameters{};
    BindingPlan() = default;
    BindingPlan(const BindingPlan&) = default;
    BindingPlan& operator=(const BindingPlan&) = default;
    BindingPlan(BindingPlan&&) noexcept = default;
    BindingPlan& operator=(BindingPlan&&) noexcept = default;
    ~BindingPlan();
    [[nodiscard]] explicit operator bool() const noexcept { return error == BindingError::None; }
};

// Supply only the active user SGPR prefix, no more than 16 words. All
// callbacks must refer to the same coherent draw epoch. No read state is
// retained across calls. On error the plan has no partial bindings.
[[nodiscard]] BindingPlan ResolveBindings(std::span<const Resource> resources,
    std::span<const std::uint32_t> user_sgprs, const BindingReader& reader,
    BindingLimits limits = {}) noexcept;
[[nodiscard]] BindingPlan ResolveBindings(std::span<const Binding> bindings,
    std::span<const std::uint32_t> user_sgprs, const BindingReader& reader,
    BindingLimits limits = {}) noexcept;
[[nodiscard]] inline BindingPlan ResolveBinding(const Resource& resource,
    std::span<const std::uint32_t> user_sgprs, const BindingReader& reader,
    BindingLimits limits = {}) noexcept {
    return ResolveBindings(std::span<const Resource>(&resource, 1), user_sgprs, reader, limits);
}

// Validation-only overload for a single implicit-slot binding. It runs the
// same authorizer and decoder without allocating a flat binding table.
[[nodiscard]] std::optional<ResolvedResource> ResolveSingleBinding(const Resource&,
    std::span<const std::uint32_t> user_sgprs, const BindingReader&,
    BindingLimits limits = {}, BindingError* error = nullptr) noexcept;

// Mirror the generated dynamic SMRD guard. Offset inputs are byte displacements.
// On success return a dword index inside the already approved range.
[[nodiscard]] std::optional<std::uint32_t> CheckedScalarIndex(
    const ResolvedResource& resource, std::uint32_t byte_offset, std::uint32_t width_bytes) noexcept;

} // namespace armgt::direct
