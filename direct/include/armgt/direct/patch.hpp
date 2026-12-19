#pragma once

#include <cstdint>
#include <optional>
#include <span>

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

// A separate surface ABI: eighteen indexed source rows, four output
// control points, and one 16-byte LDS slot per factor plus a scalar that
// the domain shader reads. Only that last scalar follows the four rows
// in the dense HS-to-DS transfer; the six factors have their own buffer.
struct IndexedQuad {
    using U = std::uint32_t;
    static constexpr U points = 18, lanes = 4, local_stride = 16, row_bytes = 160;
    static constexpr U capacity = 14, input_bytes = capacity * points * local_stride;
    static constexpr U control_bytes = lanes * row_bytes, mirror_bytes = 7 * 16;
    static constexpr U mirror_base = input_bytes + capacity * control_bytes;
    static constexpr U patch_bytes = control_bytes + 16;
    static constexpr U config = (lanes << 14) | (points << 8) | capacity;
    static constexpr U limit = 4096;
    static constexpr bool Matches(PatchLayout layout, U config_word, U count, U mirror_stride, U mirror_start) {
        return config_word == config && layout.patch_count == capacity &&
               layout.local_stride == local_stride && layout.domain_stride == row_bytes &&
               layout.domain_base == input_bytes && layout.patch_stride == control_bytes &&
               mirror_stride == mirror_bytes && mirror_start == mirror_base && count &&
               count % points == 0 && count / points <= limit;
    }
};

// Multi-attribute indexed surfaces: input positions and attributes live
// together, followed by four HS output rows per patch. The domain prologue
// reads offsets 6,3,1 of the verified layout and never reads the factor
// mirrors. Transfer just the four rows to the Metal patch buffer.
struct IndexedMesh {
    using U = std::uint32_t;
    U config, points, capacity, local_stride, row_bytes;
    static constexpr U lanes = 4;
    constexpr U InputBytes() const { return capacity * points * local_stride; }
    constexpr U PatchBytes() const { return lanes * row_bytes; }
    constexpr bool Matches(PatchLayout layout) const {
        return layout.local_stride == local_stride && layout.domain_stride == row_bytes &&
               layout.patch_count == capacity && layout.domain_base == InputBytes() &&
               layout.patch_stride == PatchBytes();
    }
    // The three VGT_LS_HS_CONFIG count fields occupy bits 0..19. Only
    // observed register images are accepted; keep the full value in the key
    // and validate the associated HS table before dispatch.
    static constexpr bool Packed20(U word) {
        return word == 0x1140c || word == 0x4001140c ||
               word == 0xbf31140c || word == 0xc001140c;
    }
    // More four-lane kernels using the same 24-byte local and 176-byte
    // domain rows. Preserve the observed upper bits in the program key.
    struct PackedKernel {
        U config, local_regs, hull_words;
        constexpr bool ShortRow() const { return hull_words == 1223; }
    };
    static constexpr std::optional<PackedKernel> Packed(U word) {
        constexpr PackedKernel kernels[] = {
            {0x8021120d,0x1008,1229}, {0xbe81130d,0x1008,1229}, {0x8021140c,0xf08,1229},
            {0x11a09,0xd08,1229}, {0x11c09,0xd08,1223}, {0x11e08,0xc08,1229},
        };
        for (auto k : kernels) if (k.config == word) return k;
        return {};
    }
    // A VGT count does not fix the output stride. Five-column hulls
    // allocate 56 dwords per row instead of 52. Match both stages, not
    // just the allocation: two 20-point variants use different DS roots.
    struct Extended {
        U config, hull_words, lane, domain_words, domain_regs;
        U domain_start[4];
        constexpr bool Hull(std::span<const U> hs) const {
            return hs.size() == hull_words && hs[4] == 0xc0880314 &&
                   hs[13] == (0xd2900000u | lane);
        }
        constexpr bool Domain(std::span<const U> ds) const {
            if (ds.size() != domain_words) return false;
            for (U i = 0; i < 4; ++i) if (ds[i+2] != domain_start[i]) return false;
            return true;
        }
    };
    static constexpr Extended extended[] = {
        {0x1120a,1256,13,1240,0x32c031b,{0x08b402f2,0xc2040506,0xc2048503,0xc2020501}},
        {0x1120a,1257,13,1240,0x32c031b,{0x08b402f2,0xc2040506,0xc2048503,0xc2020501}},
        {0x1120a,1257,23,1263,0x32c031a,{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
        {0x1140a,1257,23,1263,0x32c031a,{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
        {0x1140a,1264,17,982, 0x32c031c,{0x06060300,0xc2120506,0xc2128503,0xc2130501}},
        {0x1100a,1257,21,1231,0x32c031a,{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
        {0x1100a,1275,21,1231,0x32c031a,{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
        {0x11609,1257,23,1263,0x32c031a,{0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501}},
        {0x11609,1255,21,1231,0x32c031a,{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
        {0x11809,1270,21,1231,0x32c031a,{0x08b002f2,0xc2040506,0xc2048503,0xc2020501}},
    };
    // The 18/22-point compact variants with a five-column attribute table
    // skip the fourth descriptor: they load the tangent from offset 16
    // and patch ranges from offset 20. Their domain still consumes 176 B.
    static constexpr bool TailTangent(U word, std::span<const U> hs) {
        return (word == 0x1120d || word == 0x1160b) && hs.size() == 1229 &&
               hs[4] == 0xc0880314 && hs[567] == 0xc0900310 &&
               hs[33] == 0xb00e02c0 && hs[15] == 0xc00780ff && hs[16] == 390 &&
               hs[17] == 0xc04400ff && hs[18] == 388 && hs[21] == 0xc0a201d4 &&
               hs[22] == 0xc0d800ff &&
               hs[23] == 264 && hs[24] == 0xc0a400ff && hs[25] == 340 &&
               hs[27] == 0xc0a600ff && hs[28] == 312 && hs[37] == 0xc01d80ff &&
               hs[38] == 420 && hs[914] == 0xc04000ff && hs[915] == 411;
    }
    // The local ZW fetch is independent of the HS tangent descriptor.
    // The 26-point kernel still uses a four-column corner table.
    static constexpr bool LocalZW(U word, std::span<const U> hs) {
        return (word == 0x11a09 && hs.size() == 1229 && hs[4] == 0xc0880310) || TailTangent(word,hs);
    }
    constexpr bool Paired(std::span<const U> hs, std::span<const U> ds, U regs) const {
        if (TailTangent(config,hs))
            return row_bytes == 176 && ds.size() == 979 && regs == 0x32c0313 &&
                   ds[2]==0x087602f2 && ds[3]==0xc2048506 && ds[4]==0xc2040503 && ds[5]==0xc2030501;
        if (!Extra()) return hs.size() > 4 && hs[4] == 0xc0880310;
        for (const auto& e : extended)
            if (e.config == config && e.domain_regs == regs && e.Hull(hs) && e.Domain(ds))
                return true;
        return false;
    }
    static constexpr std::optional<IndexedMesh> ForDomain(U word, std::span<const U> ds) {
        auto m = Find(word);
        if (!m) return {};
        for (const auto& e : extended) if (e.config == word && e.Domain(ds)) {
            m->row_bytes = 224;
            return m;
        }
        if (m->Extra()) return {};
        return m;
    }
    static constexpr std::optional<IndexedMesh> ForHull(U word, std::span<const U> hs) {
        auto m = Find(word);
        if (!m) return {};
        for (const auto& e : extended) if (e.config == word && e.Hull(hs)) {
            m->row_bytes = 224;
            return m;
        }
        if (TailTangent(word,hs)) return m;
        if (m->Extra() || (hs.size() > 4 && hs[4] == 0xc0880314)) return {};
        return m;
    }
    constexpr bool Extra() const { return row_bytes == 224; }
    constexpr U AttributeWords() const { return Extra() ? 6 : 5; }
    constexpr bool Eight() const { return config == 0x1080f; }
    static constexpr std::optional<IndexedMesh> Find(U word) {
        if (Packed(word)) return IndexedMesh{word, (word >> 8) & 63u, word & 255u, 24, 176};
        if (Packed20(word)) return IndexedMesh{word, 20, 12, 24, 176};
        switch (word) {
        case 0x1080f: return IndexedMesh{word, 8, 15, 24, 192};
        case 0x1120a: return IndexedMesh{word, 18, 10, 32, 224};
        case 0x1100d: return IndexedMesh{word, 16, 13, 24, 176};
        case 0x1120d: return IndexedMesh{word, 18, 13, 24, 176};
        case 0x1130d: return IndexedMesh{word, 19, 13, 24, 176};
        case 0x1160b: return IndexedMesh{word, 22, 11, 24, 176};
        case 0x1140a: return IndexedMesh{word, 20, 10, 32, 208};
        case 0x1100a: return IndexedMesh{word, 16, 10, 32, 224};
        case 0x11609: return IndexedMesh{word, 22,  9, 32, 224};
        case 0x1100b: return IndexedMesh{word, 16, 11, 32, 208};
        case 0x1160a: return IndexedMesh{word, 22, 10, 32, 208};
        case 0x11809: return IndexedMesh{word, 24,  9, 32, 208};
        default: return {};
        }
    }
};
} // namespace armgt::direct
