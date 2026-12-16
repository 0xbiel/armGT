#pragma once

#include "armgt/direct/air_vertex.hpp"
#include "armgt/metal_direct_images.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "metal_direct_signal.h"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace armgt::metal {
namespace composite_probe {

// Shape notes only. No command submission, guest reads, texture readback,
// resource identities, addresses, shader data or descriptor words.
inline bool Enabled(std::size_t words) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_PASS_PROBE");
        return flag && *flag;
    }();
    return enabled && DirectCompositeSeries::Tracks(words);
}

template<std::size_t Limit, class Shape>
bool First(std::size_t words, const Shape& shape) {
    // Identical inputs in different composites are independent evidence.
    struct History {
        std::array<Shape, Limit> seen{};
        std::size_t used{};
        std::mutex mutex;
    };
    static std::array<History, DirectCompositeSeries::count> histories{};
    const auto index = DirectCompositeSeries::Index(words);
    if (index >= histories.size()) return false;
    auto& [seen, used, mutex] = histories[index];
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock || used == Limit) return false;
    for (std::size_t i = 0; i < used; ++i)
        if (seen[i] == shape) return false;
    seen[used++] = shape;
    return true;
}

} // namespace composite_probe

// Called after the image plan's final ownership and stability checks.
// Native slot numbers are independent of descriptor binding ordinals.
template<class Colors, class Compute>
void ProbeDirectCompositeImages(std::size_t words, const MetalDirectImagePlan& plan,
                                const Colors& gpu_colors, const Compute& compute) {
    if (!composite_probe::Enabled(words) || plan.images.size() > 128 ||
        plan.images.size() != plan.requirements.size() ||
        plan.images.size() != plan.paired_samplers.size()) return;
    struct Summary {
        std::size_t active, omitted, samplers;
        bool operator==(const Summary&) const = default;
    };
    const Summary summary{plan.images.size(), plan.omitted.size(), plan.samplers.size()};
    if (composite_probe::First<8>(words, summary))
        std::fprintf(stderr, "[armgt-direct-composite] ps_words=%zu phase=images live=%zu omitted=%zu samplers=%zu\n",
                     words, summary.active, summary.omitted, summary.samplers);
    enum class Source { Upload, Color, Feedback, ComputeImage, Depth };
    struct Image {
        unsigned slot, format, width, height, depth, layers, levels, samplers;
        Source source;
        bool sparse;
        bool operator==(const Image&) const = default;
    };
    for (std::size_t i = 0; i < plan.images.size(); ++i) {
        const auto slot = plan.images[i].shader_image_index;
        if (!slot || *slot >= 128) continue;
        const auto& req = plan.requirements[i];
        auto source = req.comparison ? Source::Depth : Source::Upload;
        for (const auto& color : gpu_colors)
            if (color.req == &req) source = color.snapshot ? Source::Feedback : Source::Color;
        for (const auto& read : compute)
            if (read.binding == i) source = Source::ComputeImage;
        const auto& n = req.native;
        const Image shape{*slot, unsigned(n.format), n.width, n.height, n.depth, n.layers, n.levels,
                          unsigned(std::popcount(plan.paired_samplers[i])), source, req.prt};
        if (!composite_probe::First<128>(words, shape)) continue;
        const char* label = source == Source::Depth ? "depth" : source == Source::Color ? "gpu" :
                            source == Source::Feedback ? "feedback" : source == Source::ComputeImage ? "compute" : "cpu";
        std::fprintf(stderr, "[armgt-direct-composite] ps_words=%zu phase=image slot=%u format=%u "
                     "size=%ux%ux%u layers=%u levels=%u samplers=%u source=%s sparse=%u\n",
                     words, shape.slot, shape.format, shape.width, shape.height, shape.depth, shape.layers,
                     shape.levels, shape.samplers, label, unsigned(shape.sparse));
    }
}

// A successful encode does not guarantee coverage. Distinguish an empty
// position/UV stream, a constant fetch and a full four-record strip.
inline void ProbeDirectCompositeDraw(std::size_t words, const MetalGuestDraw& draw,
                                     const direct::air::VertexEntry& vs, const direct::BindingPlan& plan) {
    if (!composite_probe::Enabled(words) || draw.count != 4 || draw.state.primitive != 5 || !plan ||
        plan.resources.size() != vs.bindings.size() || vs.fetch_begin > plan.resources.size()) return;
    struct Summary {
        std::size_t attributes;
        bool indexed, matrix_span, blend, flip_y, prediv_xy, prediv_z, absolute_w;
        bool operator==(const Summary&) const = default;
    };
    const auto& output = vs.output.state;
    const auto ctl = output.viewport_control;
    const bool matrix = vs.fetch_begin == 1 && !plan.resources.front().dummy &&
                        vs.bindings[0].resource.min_bytes == 64 && plan.resources.front().byte_length >= 64;
    const Summary shape{vs.fetch ? vs.fetch->attributes.size() : 0, bool(draw.indices), matrix,
                        bool(draw.state.shaders.blend_control[0] & (1u << 30)), output.flip_y,
                        bool(ctl & (1u << 8)), bool(ctl & (1u << 9)), bool(ctl & (1u << 10))};
    if (composite_probe::First<8>(words, shape))
        std::fprintf(stderr, "[armgt-direct-composite] ps_words=%zu phase=encoded fetches=%zu indexed=%u "
                     "matrix_span=%u blend=%u flip_y=%u prediv_xy=%u prediv_z=%u absolute_w=%u\n",
                     words, shape.attributes, unsigned(shape.indexed), unsigned(shape.matrix_span),
                     unsigned(shape.blend), unsigned(shape.flip_y), unsigned(shape.prediv_xy),
                     unsigned(shape.prediv_z), unsigned(shape.absolute_w));
    if (!vs.fetch || shape.attributes != plan.resources.size() - vs.fetch_begin) return;
    struct Fetch {
        unsigned slot, lanes, stride;
        bool empty, four_records;
        bool operator==(const Fetch&) const = default;
    };
    for (std::size_t i = 0; i < shape.attributes; ++i) {
        const auto& attr = vs.fetch->attributes[i];
        const auto& binding = plan.resources[vs.fetch_begin + i];
        if (!binding.buffer || binding.slot != attr.slot) continue;
        const auto& b = *binding.buffer;
        const Fetch f{binding.slot, attr.count, b.stride, binding.dummy || b.unbound,
                      bool(b.stride && b.num_records >= 4)};
        if (composite_probe::First<32>(words, f))
            std::fprintf(stderr, "[armgt-direct-composite] ps_words=%zu phase=fetch slot=%u lanes=%u "
                         "stride=%u empty=%u four_records=%u\n", words, f.slot, f.lanes, f.stride,
                         unsigned(f.empty), unsigned(f.four_records));
    }
}

} // namespace armgt::metal
