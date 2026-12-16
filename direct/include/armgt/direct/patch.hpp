#pragma once

#include <cstdint>
#include <optional>

namespace armgt::direct {

// Byte units, except patch_count (physical capacity, not the draw count).
struct PatchLayout {
    std::uint32_t local_stride, domain_stride, patch_count, domain_base, patch_stride;
};

// Single-thread passthrough hull: the domain stage reads the original four
// LS rows. Other hulls can put their outputs after the entire LS allocation.
// Do not apply this mapping to those layouts, even on a short final group.
class QuadGroups {
    using U = std::uint32_t;
    U patches_, capacity_;
    constexpr QuadGroups(U patches, U capacity) : patches_(patches), capacity_(capacity) {}
public:
    static constexpr U points = 4, row_bytes = 36, patch_bytes = points * row_bytes;
    // The passthrough HS stores six scalar factors, each in the first
    // component of a float4 LDS slot. The separate output buffer is packed;
    // its 24-byte record is not an LDS stride.
    static constexpr U factors = 6, factor_step = 16, factor_bytes = factors * factor_step;
    struct Group {
        U first_patch, active_patches, capacity;
        constexpr U LocalBytes() const { return capacity * patch_bytes; }
        constexpr U StorageBytes() const { return LocalBytes() + capacity * factor_bytes; }
        constexpr std::optional<U> Factor(U patch, U index) const {
            if (patch >= active_patches || index >= factors) return {};
            return LocalBytes() + patch * factor_bytes + index * factor_step;
        }
        constexpr std::optional<U> Vertex(U lane) const {
            if (lane >= active_patches * points) return {};
            return first_patch * points + lane;
        }
        // Offsets are relative to the group's LDS, never to the draw start.
        constexpr std::optional<U> Row(U patch, U point) const {
            if (patch >= active_patches || point >= points) return {};
            return patch * patch_bytes + point * row_bytes;
        }
    };
    static constexpr std::optional<QuadGroups> Plan(PatchLayout layout, U ls_hs_config,
            U vertex_count, U vertex_stride, U local_storage_limit) {
        const U capacity = ls_hs_config & 255;
        if ((ls_hs_config >> 8) != (points | (1u << 6)) || !capacity || capacity > 64 ||
            !vertex_count || vertex_count % points || vertex_stride != row_bytes ||
            layout.patch_count != capacity || layout.local_stride != row_bytes ||
            layout.domain_stride != row_bytes || layout.domain_base != 0 ||
            layout.patch_stride != patch_bytes || capacity * (patch_bytes + factor_bytes) > local_storage_limit)
            return {};
        return QuadGroups(vertex_count / points, capacity);
    }
    constexpr U Count() const { return 1 + (patches_ - 1) / capacity_; }
    constexpr std::optional<Group> At(U group) const {
        if (group >= Count()) return {};
        const U first = group * capacity_;
        const U remaining = patches_ - first;
        return Group{first, remaining < capacity_ ? remaining : capacity_, capacity_};
    }
};
} // namespace armgt::direct
