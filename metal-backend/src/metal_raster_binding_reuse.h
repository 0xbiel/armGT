#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_tessellation_shader.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace armgt {

// Immutable per-pipeline description. Reuse unchanged T# and S# bindings,
// resolving changes against the same hazard-checked caches as a full snapshot.
// Guest buffers may move independently, and flat constants cover the entire SRT.
class MetalRasterBindingReuse {
public:
    struct Entry {
        std::size_t binding;
        std::size_t source;
    };
    struct Masks {
        std::array<std::uint32_t, 2> buffers;
        std::array<std::uint32_t, 2> images;
        bool depth;
        bool null_buffers;
    };
    using DepthLookup = bool (*)(void*, std::size_t, const MetalGuestSampledDepth&);

    explicit MetalRasterBindingReuse(const MetalVerifiedShaderStage& stage,
                                     std::span<const MetalTessellationBinding> bindings) {
        using Kind = MetalTessellationResourceKind;
        const auto count = stage.srt ? stage.srt->dword_count : 16;
        if (count < 16 || count > std::numeric_limits<std::uint16_t>::max()) return;
        for (const auto& image : stage.images) {
            if (image.writable || !image.FitsIn(count)) return;
            if (!image.multi_load) {
                fixed_.push_back({image.descriptor_dword, 8});
            } else {
                for (std::size_t j = 0; j < 8; ++j) {
                    if (image.multi_load->load_mask & (1u << j)) {
                        fixed_.push_back({image.multi_load->offsets[j], 1});
                    }
                }
            }
        }
        for (const auto& sampler : stage.samplers) {
            if (const auto* offset = std::get_if<std::uint32_t>(&sampler.source)) {
                if (*offset > count - 4) return;
                fixed_.push_back({*offset, 4});
            }
        }
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const auto& binding = bindings[i];
            if (binding.count != 1 || binding.writable) return;
            const auto matches = [&](const auto& source) {
                return source.descriptor_binding == binding.descriptor_binding &&
                       source.descriptor_set == binding.descriptor_set;
            };
            if (binding.kind == Kind::Texture || binding.kind == Kind::Sampler) {
                const auto add = [&](const auto& sources, auto& entries) {
                    const auto it = std::ranges::find_if(sources, matches);
                    if (it == sources.end() || std::find_if(it + 1, sources.end(), matches) != sources.end()) {
                        can_refresh_ = false;
                        return;
                    }
                    entries.push_back(Entry{i, static_cast<std::size_t>(it - sources.begin())});
                };
                if (binding.kind == Kind::Texture) add(stage.images, images_);
                else add(stage.samplers, samplers_);
                continue;
            }
            if (binding.kind == Kind::PushConstants && binding.shadgt_aux_data) {
                if (aux_ || !stage.bind_shadgt_aux_data) return;
                aux_ = i;
                continue;
            }
            if (binding.kind != Kind::StorageBuffer && binding.kind != Kind::UniformBuffer) return;
            const auto it = std::ranges::find_if(stage.buffers, matches);
            if (stage.srt && stage.srt->flat_buffer && matches(*stage.srt->flat_buffer)) {
                if (flat_ || it != stage.buffers.end() || binding.kind != Kind::StorageBuffer) return;
                flat_ = i;
                continue;
            }
            if (it == stage.buffers.end() || it->kind != MetalVerifiedShaderBuffer::Kind::Guest ||
                it->writable || std::find_if(it + 1, stage.buffers.end(), matches) != stage.buffers.end()) return;
            // A custom resolver can read outside the flat table. Refresh just
            // that binding even when the complete SRT matches byte for byte.
            has_callbacks_ |= UsesCallback(*it);
            buffers_.push_back({i, static_cast<std::size_t>(it - stage.buffers.begin())});
        }
        std::ranges::sort(fixed_, {}, &Range::first);
        std::size_t n = 0;
        for (const auto range : fixed_) {
            if (n && range.first <= fixed_[n - 1].End()) {
                auto& last = fixed_[n - 1];
                last.count = std::max(last.End(), range.End()) - last.first;
            } else {
                fixed_[n++] = range;
            }
        }
        fixed_.resize(n);
        words_ = count;
        // This plan can bind a complete stage without walking reflected
        // descriptors again. Custom bindings use the general path.
        if (buffers_.size() + images_.size() + samplers_.size() + flat_.has_value() +
            aux_.has_value() != bindings.size() || !can_refresh_ || has_callbacks_ ||
            (stage.srt && !stage.srt->refresh)) return;
        MetalShadGtAuxData mask{};
        std::array<std::uint32_t, 2> null_bits{};
        bool has_depth = false;
        const auto mark = [&](const auto& source) {
            return !stage.bind_shadgt_aux_data ||
                   (source.shader_buffer_index && mask.MarkBufferValid(*source.shader_buffer_index));
        };
        if (flat_ && !mark(*stage.srt->flat_buffer)) return;
        for (const auto& entry : buffers_) {
            const auto& source = stage.buffers[entry.source];
            if (!source.null_descriptor) {
                if (!mark(source)) return;
                continue;
            }
            // A null V# needs a zero buffer and a *clear* shadGT validity bit.
            // A live binding must never share that bit, regardless of reflection order.
            const auto index = source.shader_buffer_index.value_or(64);
            if (!aux_ || index >= 64) return;
            null_bits[index / 32] |= 1u << (index % 32);
        }
        if ((mask.valid_buffers[0] & null_bits[0]) || (mask.valid_buffers[1] & null_bits[1])) return;
        for (const auto& entry : images_) {
            const auto& image = stage.images[entry.source];
            has_depth |= image.format == MetalGuestTextureFormat::Depth16 ||
                         image.format == MetalGuestTextureFormat::Depth32;
            if (!stage.bind_shadgt_aux_data) continue;
            const auto index = image.shader_image_index.value_or(64);
            if (index >= 64) return;
            mask.valid_images[index / 32] |= 1u << (index % 32);
        }
        masks_ = Masks{mask.valid_buffers, mask.valid_images, has_depth, (null_bits[0] | null_bits[1]) != 0};
    }

    bool Enabled() const noexcept { return words_ != 0; }
    // A changed depth descriptor always fails RefreshSampled. For unchanged
    // depth, retain the previous binding only while the same pass, command
    // and hazard generations are valid. Inactive views still need a full bind.
    bool CanRefreshSampled(const MetalShaderStageInputs& inputs,
                           const MetalVerifiedShaderStage* depth_stage = nullptr) const {
        return Enabled() && can_refresh_ && (!images_.empty() || !samplers_.empty()) &&
               std::ranges::all_of(images_, [&](const auto& entry) {
                   if (entry.binding >= inputs.bindings.size()) return false;
                   const auto& binding = inputs.bindings[entry.binding];
                   if (std::holds_alternative<MetalShaderStageInputs::CachedTexture>(binding)) return true;
                   if (!depth_stage || entry.source >= depth_stage->images.size()) return false;
                   const auto* depth = std::get_if<MetalGuestSampledDepth>(&binding);
                   const auto& source = depth_stage->images[entry.source];
                   return depth && !depth->crop && depth->slices.Valid() && depth->surface.format == source.format &&
                          depth->type == source.type && (source.format == MetalGuestTextureFormat::Depth16 ||
                                                        source.format == MetalGuestTextureFormat::Depth32);
               });
    }
    // The caller may refresh other descriptors only within the same
    // stamped pass. A changed inactive slot always forces a complete bind.
    std::uint64_t StableInactiveImages(const MetalVerifiedShaderStage& stage,
                                       const MetalShaderStageInputs& inputs,
                                       std::span<const std::uint32_t> current, bool allow_depth) const;
    bool RefreshSampled(const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> previous,
                        std::span<const std::uint32_t> current, const MetalStageFastResolver& resolver,
                        std::uint64_t stable_inactive = 0) const;
    bool BindSampled(const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> current,
                     const MetalStageFastResolver& resolver, DepthLookup depth = nullptr,
                     bool allow_null_buffers = false) const;
    bool HasSampled() const noexcept { return !images_.empty() || !samplers_.empty(); }
    bool Matches(std::span<const std::uint32_t> previous, std::span<const std::uint32_t> current) const {
        if (!Enabled() || previous.size() != words_ || current.size() != words_) return false;
        for (const auto range : fixed_) {
            if (std::memcmp(previous.data() + range.first, current.data() + range.first,
                            range.count * sizeof(std::uint32_t))) return false;
        }
        return true;
    }
    const auto& Buffers() const { return buffers_; }
    std::optional<std::size_t> Flat() const { return flat_; }
    std::optional<std::size_t> Aux() const { return aux_; }
    const std::optional<Masks>& FastMasks(bool allow_depth = false, bool allow_null = false) const {
        static constexpr std::optional<Masks> none;
        if (masks_ && ((masks_->depth && !allow_depth) || (masks_->null_buffers && !allow_null))) return none;
        return masks_;
    }
    bool HasCallbacks() const noexcept { return has_callbacks_; }

    static bool BufferChanged(const MetalVerifiedShaderBuffer& source,
                              std::span<const std::uint32_t> previous,
                              std::span<const std::uint32_t> current) {
        if (UsesCallback(source)) return true;
        if (source.read_extent) {
            if (const auto& limit = source.read_extent->max_flat_word) {
                if (limit->offset >= previous.size() || limit->offset >= current.size() ||
                    (previous[limit->offset] <= limit->value) != (current[limit->offset] <= limit->value)) {
                    return true;
                }
            }
            for (const auto& guard : source.read_extent->flat_words) {
                if (guard.offset >= previous.size() || guard.offset >= current.size() ||
                    previous[guard.offset] != current[guard.offset]) return true;
            }
        }
        if (source.fast_single_load_offset == kNoOffset && source.fast_multi_load) {
            const auto& ml = *source.fast_multi_load;
            for (std::size_t i = 0; i < 4; ++i) {
                if (!(ml.load_mask & (1u << i))) continue;
                const auto offset = ml.offsets[i];
                if (offset >= current.size() || offset >= previous.size() ||
                    current[offset] != previous[offset]) return true;
            }
            return false;
        }
        const std::size_t start = source.fast_single_load_offset == kNoOffset
            ? source.descriptor_dword : source.fast_single_load_offset;
        return start + 4 > current.size() || start + 4 > previous.size() ||
               std::memcmp(previous.data() + start, current.data() + start, 4 * sizeof(std::uint32_t));
    }

private:
    template <bool refresh>
    bool ResolveSampled(const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> previous,
                        std::span<const std::uint32_t> current, const MetalStageFastResolver& resolver,
                        DepthLookup depth = nullptr, std::uint64_t stable_inactive = 0) const;
    static constexpr auto kNoOffset = std::numeric_limits<std::uint32_t>::max();
    static bool UsesCallback(const MetalVerifiedShaderBuffer& source) noexcept {
        return source.resolve && !source.fast_multi_load && source.fast_single_load_offset == kNoOffset;
    }
    struct Range {
        std::uint32_t first;
        std::uint32_t count;
        std::uint32_t End() const { return first + count; }
    };
    std::size_t words_ = 0;
    bool has_callbacks_ = false;
    bool can_refresh_ = true;
    std::optional<std::size_t> flat_;
    std::optional<std::size_t> aux_;
    std::optional<Masks> masks_;
    std::vector<Range> fixed_;
    std::vector<Entry> buffers_;
    std::vector<Entry> images_;
    std::vector<Entry> samplers_;
};

} // namespace armgt
