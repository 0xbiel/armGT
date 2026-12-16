#pragma once

#include <cstdint>
#include <vector>
#include <span>

namespace armgt {

struct MetalGuestSampler;

bool MetalSamplerUsesOnly2DImages(std::span<const std::uint32_t> spirv, std::uint32_t descriptor_set,
                                 std::uint32_t binding, bool require_explicit_lod = false);

// Lower all uses of a normalized, repeating 2D sampler to texel reads and explicit reduction.
// A mixed or unsupported use leaves the module intact.
bool EmulateMetalSamplerReduction(std::vector<std::uint32_t>& spirv, std::uint32_t descriptor_set,
                                 std::uint32_t binding, const MetalGuestSampler& sampler);

} // namespace armgt
