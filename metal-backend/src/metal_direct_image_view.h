#pragma once

#import <Metal/Metal.h>
#include <armgt/metal_direct_images.hpp>

namespace armgt {

// Shape checks alone cannot establish residency or guest ownership. Supply
// only a validated producer for this draw after hazard/alias processing and
// a successful plan.Matches. A cleared, inactive or substitute view is invalid.
[[nodiscard]] bool MatchesMetalDirectImageView(
    id<MTLTexture> view, const MetalDirectImageRequirement& requirement);

// Exclusively for a validated BGRA8 or BGR10A2 color producer. The caller must
// have proved the view is this color or an independent snapshot of it.
[[nodiscard]] bool MatchesMetalDirectBgraColorView(id<MTLTexture> view, id<MTLTexture> producer,
                                                  const MetalDirectImageRequirement& requirement);

// Input is already cropped to the requested mip and layer range by the normal
// texture resolver. Pin the returned view through batch encoding. A nil result
// rejects the entire Direct draw before touching the render encoder.
[[nodiscard]] id<MTLTexture> MakeMetalDirectImageView(
    id<MTLTexture> backing, const MetalDirectImageRequirement& requirement);

// The compute binding is already a resolved, owned six-face source.
[[nodiscard]] id<MTLTexture> MakeMetalDirectComputeCubeView(
    id<MTLTexture> backing, const MetalGuestTexture& image);

} // namespace armgt
