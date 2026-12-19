#pragma once

#include "metal_direct.h"
#include "metal_direct_link.h"
#include "metal_direct_state.h"
#include "metal_direct_vertex_bindings.h"
#include "metal_direct_vertex_output.h"
#include "metal_shader_resources.h"
#include "armgt/direct/air_quad.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"

namespace armgt {

// An installed profile contains only compiled functions, immutable interface
// data and a fetch specialization. All buffers are reacquired per draw.
struct MetalDirectQuadPrograms {
    struct Kernel {
        id<MTLComputePipelineState> pipeline = nil;
        std::shared_ptr<const direct::air::VertexEntry> entry;
        std::vector<MetalTessellationBinding> slots;
    };
    Kernel local, hull;
    id<MTLComputePipelineState> indexed = nil;
    std::uint32_t config{}, points{direct::QuadGroups::points}, patch_bytes{direct::QuadGroups::patch_bytes};
    std::vector<std::uint32_t> fetch, controls;
};

namespace metal {
struct DirectQuadSource {
    std::shared_ptr<MetalDirectQuadStages> stages;
    std::vector<std::uint32_t> fetch, controls;
    MetalDirectAir local, hull;
    std::string indexed;
    std::uint32_t indexed_config{};
    std::size_t OwnedBytes() const;
};

void TraceDirectQuad(const char* stage, const std::string& detail = {});

[[nodiscard]] std::optional<MetalDirectAir> CaptureDirectQuad(const MetalShaderInputMemory&,
    const MetalGuestDraw&, std::span<const std::uint32_t> domain, const DirectLink&,
    DirectQuadSource&, std::string& error);

[[nodiscard]] bool CompileDirectQuad(id<MTLDevice>, DirectQuadSource&);
[[nodiscard]] bool MatchDirectQuad(const MetalShaderInputMemory&, const MetalGuestDraw&,
    const MetalVerifiedRasterPrograms&);

struct DirectQuadCommands {
    using Kernel = MetalDirectQuadPrograms::Kernel;
    struct Inputs {
        DirectVertexUpload upload;
        std::vector<MetalTessellationBuffer> buffers;
    };
    Inputs local, hull;
    MetalTessellationBuffer rows{}, factors{}, surface{};
    id<MTLTexture> hierarchy = nil;
    direct::FragmentInfo image;
    [[nodiscard]] const char* CaptureSurface(const MetalShaderInputMemory&, const MetalGuestDraw&,
        std::span<const std::uint32_t> hull_code, DirectBufferBudget&, const std::function<bool(GuestMemoryRange)>&,
        const std::function<std::optional<MetalTessellationBuffer>(std::size_t)>&);
    unsigned patches{};

    [[nodiscard]] bool Stable(const GuestMemoryMap& map) const {
        return (image.bindings.empty() ? local.upload.Stable(map) : true) && hull.upload.Stable(map);
    }
    [[nodiscard]] bool Encode(id<MTLCommandBuffer>, const MetalDirectQuadPrograms&) const;

    // CPU-owned roots are uploaded as one aligned snapshot per stage.
    // Large V# inputs use the exact same tracked UMA views as raster.
    template<class Upload, class View>
    static bool Bind(Inputs& inputs, const Kernel& kernel, const Upload& upload, const View& view) {
        const auto& src = inputs.upload;
        if (!src.plan || src.slices.size() != kernel.slots.size() || src.bytes.empty()) return false;
        const auto copy = upload(src.bytes);
        if (!copy) return false;
        inputs.buffers.reserve(kernel.slots.size());
        for (std::size_t j = 0; j < src.slices.size(); ++j) {
            const auto [offset,length] = src.slices[j];
            if (length) {
                if (offset > copy->length || length > copy->length - offset) return false;
                inputs.buffers.push_back({copy->buffer, copy->offset + offset, length});
            } else {
                const auto n = kernel.slots[j].descriptor_binding;
                if (n >= src.plan->resources.size()) return false;
                const auto& live = src.plan->resources[n];
                if (!live.buffer || live.dummy || !live.byte_length) return false;
                auto buffer = view(live.address, live.byte_length);
                if (!buffer || buffer->length < live.byte_length) return false;
                inputs.buffers.push_back(*buffer);
            }
        }
        return true;
    }
};
} // namespace metal
} // namespace armgt
