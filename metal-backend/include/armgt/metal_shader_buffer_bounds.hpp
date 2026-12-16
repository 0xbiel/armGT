#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

struct MetalShaderFlatWord {
    std::uint32_t offset;
    std::uint32_t value;
};

struct MetalShaderBufferExtent {
    std::uint64_t byte_size;
    std::vector<MetalShaderFlatWord> flat_words;
    // Runtime-only alternative to an exact specialization. Every unsigned
    // value through this inclusive limit was proved, including zero.
    std::optional<MetalShaderFlatWord> max_flat_word = std::nullopt;
};

struct MetalVertexByteSelector {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t vertex_stride;
};

// Proves a vertex output is an unsigned byte at VertexIndex * vertex_stride,
// or zero when the shader's uniform binding-validity check fails. The caller
// must bind an immutable snapshot and prove every evaluated index is in bounds.
std::optional<MetalVertexByteSelector> ProveMetalVertexByteSelector(
    std::span<const std::uint32_t> spirv, std::uint32_t location, std::uint32_t component);

// The caller must check the recorded flat words and only shrink a read-only buffer whose mapped
// extent covers the proven prefix. The prefix preserves any supported array-length guards.
std::optional<MetalShaderBufferExtent> ProveMetalShaderBufferExtent(
    std::span<const std::uint32_t> spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    std::uint32_t flat_set, std::uint32_t flat_binding, std::span<const std::uint32_t> flat_words);

// A loop over a small, draw-varying count read from the immutable flat
// binding. Never persist this result in the exact specialization format.
std::optional<MetalShaderBufferExtent> ProveMetalShaderLoopReadExtent(
    std::span<const std::uint32_t> spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    std::uint32_t flat_set, std::uint32_t flat_binding, std::size_t flat_dwords);

struct MetalShaderLoopTarget {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::optional<MetalShaderBufferExtent> extent = std::nullopt;
};

// Parse the module once. Each read-only target must pass its own proof.
void ProveMetalShaderLoopReadExtents(std::span<const std::uint32_t> spirv,
    std::span<MetalShaderLoopTarget> targets, std::uint32_t flat_set,
    std::uint32_t flat_binding, std::size_t flat_dwords);

// A dynamic loop limit has to come from an immutable copy of this buffer.
// The same copy must be bound to Metal for the entire dispatch.
struct MetalComputeCountWord {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t dword;
    bool operator==(const MetalComputeCountWord&) const = default;
};

struct MetalComputeReadExtent {
    std::uint64_t byte_size;
    std::array<std::uint32_t, 3> max_groups;
    std::optional<MetalComputeCountWord> count_word = std::nullopt;
    std::uint64_t stride_bytes = 0;
    std::uint32_t max_count = UINT32_MAX;

    [[nodiscard]] std::optional<std::uint64_t> Resolve(
        const std::array<std::uint32_t, 3>& groups, std::optional<std::uint32_t> count = {}) const {
        for (std::size_t axis = 0; axis < groups.size(); ++axis) {
            if (!groups[axis] || groups[axis] > max_groups[axis]) return std::nullopt;
        }
        if (!count_word) return byte_size;
        if (!count || *count > max_count) return std::nullopt;
        return byte_size + stride_bytes * *count;
    }

    [[nodiscard]] bool Covers(const std::array<std::uint32_t, 3>& groups) const {
        return Resolve(groups).has_value();
    }

    [[nodiscard]] std::optional<std::uint64_t> ResolveFlat(
        const std::array<std::uint32_t, 3>& groups, std::uint32_t set, std::uint32_t binding,
        std::span<const std::uint32_t> words) const {
        if (!count_word || count_word->descriptor_set != set || count_word->descriptor_binding != binding ||
            count_word->dword >= words.size()) return std::nullopt;
        return Resolve(groups, words[count_word->dword]);
    }
};

// Bound every load and length check, including loop iterations. Only the
// workgroup coordinates used in the proof constrain later direct dispatches
// starting at zero.
std::optional<MetalComputeReadExtent> ProveMetalComputeReadExtent(
    std::span<const std::uint32_t> spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    const std::array<std::uint32_t, 3>& groups);

// Remove branches selected by immutable, per-draw flat SRT words. When `missing_bindings`
// is non-empty, only fold branches whose eliminated arm reaches a resource variable in
// `flat_set` with one of those bindings, avoiding unnecessary shader permutations for
// live material/lighting uniform flags. On success the caller must match every returned
// word before reusing the specialized shader.
std::vector<MetalShaderFlatWord> SpecializeMetalFlatBranches(
    std::vector<std::uint32_t>& spirv, std::uint32_t flat_set, std::uint32_t flat_binding,
    std::span<const std::uint32_t> flat_words,
    std::span<const std::uint32_t> missing_bindings = {});

} // namespace armgt
