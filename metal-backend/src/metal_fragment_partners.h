#pragma once

#include "armgt/metal_backend.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>

namespace armgt::metal {

// A hint from a previously admitted, immutable two-output fragment. No guest
// pointers or transient bindings are retained. Equality here only permits
// comparing the generated shaders. It never authorizes a function or PSO hit.
class FragmentPartners {
public:
    struct Source {
        MetalShaderWords gcn;
        std::uint32_t resources1 = 0;
        std::uint32_t resources2 = 0;

        bool Matches(const Source& other) const noexcept {
            return gcn.Hash() == other.gcn.Hash() && gcn.size() == other.gcn.size() &&
                   resources1 == other.resources1 && resources2 == other.resources2;
        }
    };

    static constexpr std::size_t kCapacity = 128;
    static constexpr std::size_t kMaxBytes = 16u << 20;

    static Source Identify(const MetalVerifiedRasterPrograms& programs, std::uint32_t targets) {
        if (!programs.vertex.srt || !programs.fragment || !programs.vertex.has_only_raster_effects) return {};
        return IdentifyFragment(*programs.fragment, targets);
    }

    static Source IdentifyFragment(const MetalVerifiedShaderStage& stage, std::uint32_t targets) {
        if (!stage.has_only_raster_effects || (targets != 1 && targets != 3)) return {};
        const auto& p = stage.program;
        if (p.gcn.empty() || p.gcn.size() > 16384 || p.spirv.empty() || p.spirv.size() > 65536)
            return {};
        std::uint32_t mask = 0;
        for (std::size_t i = 0; i < stage.color_write_masks.size(); ++i) {
            if (!stage.color_write_masks[i]) return {};
            if (*stage.color_write_masks[i]) mask |= 1u << i;
        }
        if (targets != mask) return {};
        return {p.gcn, p.resources1, p.resources2};
    }

    void Observe(const MetalVerifiedRasterPrograms& verified) {
        if (!verified.vertex.srt || !verified.vertex.has_only_raster_effects || !verified.fragment) return;
        ObserveFragment(*verified.fragment);
    }

    // Tessellation can encounter the same pixel shader first. Nothing from
    // its domain or vertex stages can qualify a later raster pipeline.
    void ObserveFragment(const MetalVerifiedShaderStage& fragment) {
        auto source = IdentifyFragment(fragment, 3);
        if (source.gcn.empty()) return;
        auto spirv = fragment.program.spirv;
        const auto bytes = (source.gcn.size() + spirv.size()) * sizeof(std::uint32_t);
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < size_; ++i) {
            const auto& slot = entries_[(first_ + size_ - 1 - i) % kCapacity];
            // A collision may suppress a hint, never cause a shader match.
            if (slot.source.Matches(source) && slot.spirv.Hash() == spirv.Hash() &&
                slot.spirv.size() == spirv.size()) return;
        }
        while (size_ == kCapacity || bytes_ + bytes > kMaxBytes) {
            auto& old = entries_[first_];
            bytes_ -= old.bytes;
            old = {};
            first_ = (first_ + 1) % kCapacity;
            --size_;
        }
        entries_[(first_ + size_) % kCapacity] = {std::move(source), std::move(spirv), bytes};
        bytes_ += bytes;
        ++size_;
    }

    MetalShaderWords Find(const Source& source) const {
        if (source.gcn.empty()) return {};
        Entry candidate;
        {
            std::lock_guard lock(mutex_);
            for (std::size_t i = 0; i < size_; ++i) {
                const auto& item = entries_[(first_ + size_ - 1 - i) % kCapacity];
                if (item.source.Matches(source)) {
                    candidate = item;
                    break;
                }
            }
        }
        if (candidate.source.gcn.empty() || !(candidate.source.gcn == source.gcn)) return {};
        return candidate.spirv;
    }

private:
    struct Entry {
        Source source;
        MetalShaderWords spirv;
        std::size_t bytes = 0;
    };
    mutable std::mutex mutex_;
    std::array<Entry, kCapacity> entries_{};
    std::size_t first_ = 0, size_ = 0, bytes_ = 0;
};

// Borrowed for the duration of a single worker's synchronous pipeline build.
// Delay the lookup until the single source is known to be cold.
struct FragmentLookup {
    const FragmentPartners* partners = nullptr;
    FragmentPartners::Source single;
    std::uint32_t set = 0, binding = 0;
    std::size_t dwords = 0;

    FragmentLookup() = default;
    FragmentLookup(const FragmentPartners* table, const MetalVerifiedRasterPrograms& verified)
        : partners(table) {
        if (!table) return;
        single = FragmentPartners::Identify(verified, 1);
        if (single.gcn.empty() || !verified.fragment->srt) return;
        const auto& srt = *verified.fragment->srt;
        if (srt.flat_buffer) {
            set = srt.flat_buffer->descriptor_set;
            binding = srt.flat_buffer->descriptor_binding;
            dwords = srt.dword_count;
        }
    }

    explicit operator bool() const { return partners && !single.gcn.empty(); }
    MetalShaderWords Find() const { return *this ? partners->Find(single) : MetalShaderWords{}; }
};

} // namespace armgt::metal
