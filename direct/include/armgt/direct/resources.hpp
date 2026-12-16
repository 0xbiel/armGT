#pragma once

#include <armgt/direct/decode.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace armgt::direct {

inline constexpr std::uint32_t kNoResource = ~std::uint32_t{0};
inline constexpr std::uint32_t kNoSgpr = ~std::uint32_t{0};

enum class WordSource : std::uint8_t { UserSGPR, RootWord, Constant };

// UserSGPR uses value as the user register index. Constant uses value as
// the exact 32-bit pattern. RootWord uses root_sgpr for the low half of
// the original 64-bit user address, and value for a DWORD index from it.
// The caller validates that root's alignment and readable extent first.
struct ResourceWord {
    WordSource source{};
    std::uint32_t value{};
    std::uint32_t root_sgpr{kNoSgpr};
    bool operator==(const ResourceWord&) const = default;
};

enum class ResourceKind : std::uint8_t { RootMemory, Buffer, Image, Sampler };

struct Resource {
    ResourceKind kind{};
    std::uint32_t word_count{};
    std::array<ResourceWord, 8> words{};
    // Maximum static offset plus access width in BYTES. A dynamic resource
    // needs a validated runtime bound and a check for each computed offset.
    // Format-dependent loads also require a descriptor-derived byte width.
    std::uint64_t min_bytes{};
    bool dynamic{};
    bool formatted{};
};

struct ResourceUse {
    std::uint32_t resource{kNoResource}; // index into ResourcePlan::resources
    std::uint32_t sampler{kNoResource};  // only for sampler-using MIMG
    // BYTES. SMRD IMM and literal fields count dwords. SGPR offsets
    // count bytes and the final address is rounded down to a dword.
    // MUBUF immediate and scalar offsets count bytes. Index, VGPR offset,
    // and a non-constant scalar offset are applied separately at runtime.
    std::uint32_t offset_bytes{};
    std::uint32_t width_bytes{}; // zero for images and descriptor-dependent formats
    std::uint32_t offset_sgpr{kNoSgpr};
    bool dynamic{};
    bool formatted{};
    bool vector_offset{};
    bool vector_index{};
    bool reachable{};
};

enum class ResourceError : std::uint8_t {
    None, BadInput, BadControlFlow, Unsupported, InvalidRegister, Uninitialized,
    Divergent, Unresolved, Overflow, Complexity
};

struct ResourcePlan {
    ResourceError error{ResourceError::None};
    std::uint32_t error_pc{}; // dwords
    std::vector<Resource> resources;
    // One entry per decoded instruction, including non-resource operations.
    std::vector<ResourceUse> uses;
    [[nodiscard]] explicit operator bool() const noexcept { return error == ResourceError::None; }
};

// Analyze a complete, consecutively decoded stream. No guest memory, device,
// or runtime values are read. On failure discard this path and use normal
// translation. The returned plan contains no partial bindings on failure.
[[nodiscard]] ResourcePlan AnalyzeResources(std::span<const std::uint32_t> code,
                                             std::span<const Instruction> instructions,
                                             unsigned user_sgprs);

} // namespace armgt::direct
