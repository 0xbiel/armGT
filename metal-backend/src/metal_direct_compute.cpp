#include "metal_direct_compute.h"
#include "metal_direct_cube_probe.h"
#include "metal_direct_tree_probe.h"
#include "metal_direct_cube_copy.h"
#include "metal_direct_cube.h"
#include "metal_direct_cube_filter.h"
#include "metal_direct_cube_convolve.h"
#include "metal_direct_cube_projection.h"
#include "metal_direct_sky.h"
#include "metal_direct_reflection.h"
#include "metal_direct_mip_tail.h"
#include "metal_direct_packed_filter.h"
#include "metal_direct_wave_coverage.h"
#include "metal_direct_volume_filter.h"
#include "metal_direct_volume_seed.h"
#include "metal_direct_volume_light.h"
#include "metal_direct_volume_scatter.h"
#include "metal_direct_weighted_images.h"
#include "metal_direct_row_reduce.h"
#include "metal_direct_color_lut.h"
#include "metal_direct_visibility.h"
#include "metal_direct_bounds.h"
#include "metal_direct_instances.h"

#include <armgt/direct/buffer.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/guest_memory_map.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armgt {
namespace {

using U = std::uint32_t;
using Text = std::string;
using direct::Format;
using direct::Instruction;
using Kind = MetalTessellationResourceKind;
using TextureFormat = MetalGuestTextureFormat;
constexpr auto kImageType = MetalGuestTextureType::Texture2D;
constexpr U kImageBinding = 16;

constexpr U kInvalid = ~0u;
constexpr U kExec = 126;
constexpr U kVcc = 106;
constexpr U kScalarCount = 108;
constexpr U kUserWords = 16;
constexpr U kMaxTable = kUserWords + 96;
constexpr U kMaxSnapshot = 200; // 16 user words, 28 root, 6 V#, 11 T#, 11 S#
constexpr U kMaxBuffers = metal::bounds::triangleBuffers.size();
constexpr U kImageWords = 8;
constexpr U kCoverageLimit = 64u << 20;

Text Number(U n) { return std::to_string(n) + "u"; }

struct Buffer {
    U offset;
    U stride;
    U control;
    U minimum = 0;
    bool writable = false;
    bool vector_access = false;
    bool liverpool = false;
    bool covered = false;
    bool null = false;
    bool unbound = false;

    std::optional<MetalGuestShaderBuffer> Resolve(std::span<const U> words,
                                                  const GuestMemoryMap* map = nullptr) const {
        if (offset > words.size() || words.size() - offset < 4) return {};
        // Liverpool V# bits 40..47 are padding. Descriptor() proves the
        // four words are contiguous and unchanged. Normalize only a local
        // copy, never a root pointer or the SGPR values seen by the kernel.
        std::array<U, 4> desc;
        std::copy_n(words.data() + offset, desc.size(), desc.data());
        if (liverpool) desc[1] &= ~0xff00u;
        if (desc[3] != control || ((desc[1] >> 16) & 0x3fffu) != stride) return {};
        if (!vector_access) {
            // S_BUFFER_LOAD_DWORD reads a static prefix. A 0xffffffff
            // record count is common for unsized constant data. Bind just
            // the proven bytes even when the descriptor's extent is huge.
            const auto address = desc[0] | (std::uint64_t{desc[1] & 0xffu} << 32);
            if (!minimum || !address || (address & 3u) || (desc[1] & 0xc000ff00u) ||
                (control & 0xc7800000u) || address > (1ull << 40) - minimum ||
                std::uint64_t{desc[2]} * std::max(1u, stride) < minimum) return {};
            return MetalGuestShaderBuffer{address, minimum, stride, control};
        }
        if (!writable && !covered && desc[2] == 0xffffffffu) {
            // Read-only unsized V# (num_records == 0xffffffff, e.g. large scene
            // structured table with stride=0x70 or raw stride=0). Handle before
            // DecodeBuffer, which rejects stride*0xffffffff > UINT32_MAX.
            constexpr U swizzles = (1u << 30) | (1u << 31);
            constexpr U unsupported = (1u << 23) | (1u << 24) | (1u << 25) |
                                      (1u << 26) | (3u << 30);
            const auto address = desc[0] | (std::uint64_t{desc[1] & 0xffffu} << 32);
            if ((desc[1] & swizzles) || (desc[3] & unsupported) ||
                !address || (address & 3u) || address >= (1ull << 40)) return {};
            std::uint64_t size = 64u << 10;
            if (map) {
                const auto region = map->FindUmaRegion(address, 4);
                if (!region) return {};
                size = std::min<std::uint64_t>(region->guest_vaddr + region->size_bytes - address, 64u << 20);
            }
            size &= ~std::uint64_t{3};
            if (size < std::max(4u, minimum)) return {};
            return MetalGuestShaderBuffer{address, size, stride, control, false, true};
        }
        const auto range = direct::DecodeBuffer(desc);
        if (!range || range->unbound || range->byte_length < std::max(4u, minimum) ||
            (range->byte_length & 3u) || (covered && range->byte_length > kCoverageLimit)) return {};
        return DecodeMetalGuestShaderBuffer(desc);
    }
};

struct UniformMip {
    U word = kInvalid;
    bool previous = false;

    bool operator==(const UniformMip&) const = default;
    U Level(std::span<const U> words) const { return words[word] - U(previous); }
};

enum class ImageOp { Clear, Depth, Filter, Reduction, Volume };

struct Image {
    U offset = kInvalid;
    TextureFormat format{};
    ImageOp op = ImageOp::Clear;
    bool require_depth_layout = false;
    UniformMip mip{};
    U view = kInvalid;

    U BindingOffset() const { return view == kInvalid ? offset : view; }

    // The guest's original T# still participates in shader arithmetic.
    // Append a separate, exact single-level descriptor for Metal access.
    void AppendView(std::span<U> words) const {
        if (view == kInvalid) return;
        std::copy_n(words.data() + offset, kImageWords, words.data() + view);
        const U level = op == ImageOp::Filter ? ((words[offset + 3] >> 12) & 15u) : mip.Level(words);
        words[view + 3] = (words[view + 3] & ~0xff000u) | (level << 12) | (level << 16);
    }

    static std::optional<TextureFormat> FormatFor(U word) {
        const auto number = (word >> 26) & 15u;
        switch ((word >> 20) & 63u) {
        case 1:
            if (number == 4) return TextureFormat::R8Uint;
            break;
        case 10:
            if (number == 0) return TextureFormat::Rgba8Unorm;
            if (number == 4) return TextureFormat::Rgba8Uint;
            break;
        case 12:
            if (number == 0) return TextureFormat::Rgba16Unorm;
            if (number == 4) return TextureFormat::Rgba16Uint;
            if (number == 7) return TextureFormat::Rgba16Float;
            break;
        case 14:
            if (number == 4) return TextureFormat::Rgba32Uint;
            if (number == 7) return TextureFormat::Rgba32Float;
            break;
        }
        return {};
    }

    static std::optional<TextureFormat> FilterFormat(std::span<const U> d) {
        if (d.size() < kImageWords || (d[3] >> 28) != 9 || (d[1] & 0xfff00u)) return {};
        const U layout = (d[3] >> 20) & 31u, selectors = d[3] & 0xfffu;
        const U data = (d[1] >> 20) & 63u, number = (d[1] >> 26) & 15u;
        if (number != 7) return {};
        if (data == 5 && layout == 14 && selectors == 0x02c) return TextureFormat::Rg16Float;
        if (data == 12 && layout == 14 && selectors == 0xfac) return TextureFormat::Rgba16Float;
        // Both packed layouts become RGB1 after the guest detiler's
        // exact 10:11:11 to 11:11:10 bit permutation for data format 7.
        if (layout == 13 && !(d[3] & 0xff000u) && ((data == 6 && selectors == 0x3ac) ||
            (data == 7 && selectors == 0x32e))) return TextureFormat::Rg11b10Float;
        return {};
    }

    bool Integer() const {
        return format == TextureFormat::R8Uint || format == TextureFormat::Rgba8Uint ||
               format == TextureFormat::Rgba16Uint || format == TextureFormat::Rgba32Uint;
    }

    std::optional<GuestMemoryRange> Resolve(std::span<const U> words) const {
        if (offset > words.size() || words.size() - offset < 8) return {};
        const auto d = words.subspan(offset, 8).first<8>();
        if (op == ImageOp::Volume) {
            if (format != TextureFormat::Rg11b10Float) return {};
            const auto* t = metal::DirectVolumeFilterImage(d);
            if (!t) return {};
            return GuestMemoryRange{t->address, t->GuestReadBytes()};
        }
        if (op == ImageOp::Reduction) {
            if (format != TextureFormat::Rg11b10Float || (d[3] >> 28) != 9 || (d[3] & 0xfffffu) != 0x3acu ||
                ((d[3] >> 20) & 31u) != 14 || (d[1] & 0xfff00u) ||
                ((d[1] >> 20) & 63u) != 6 || ((d[1] >> 26) & 15u) != 7) return {};
            const auto* t = DecodeMetalGuestTextureCached(d, format, kImageType);
            if (!t || t->guest_first_layer || t->layers != 1 || t->mips.size() != 1 || t->sample_count != 1 ||
                IsSparsePrtLayout(t->layout)) return {};
            return GuestMemoryRange{t->address, t->GuestReadBytes()};
        }
        if (op == ImageOp::Filter) {
            // LZ sampling and unqualified stores both select the first level.
            if (FilterFormat(d) != format) return {};
            const auto* texture = DecodeMetalGuestTextureCached(d, format, kImageType);
            if (!texture || texture->layers != 1 || texture->mips.empty()) return {};
            const auto& first = texture->mips.front();
            return GuestMemoryRange{texture->address + first.guest_offset, texture->GuestLayerBytes(first)};
        }
        if (op == ImageOp::Depth) {
            if ((d[3] >> 28) != 9 || (d[3] & 0xf007u) != 4) return {};
            const auto* texture = DecodeMetalGuestTextureCached(d, format, kImageType);
            if (!texture || texture->layers != 1 || IsSparsePrtLayout(texture->layout) ||
                (format == TextureFormat::R16Float && texture->layout != MetalGuestTextureLayout::Thin2D) ||
                (require_depth_layout && texture->layout != MetalGuestTextureLayout::Depth2DThin64)) return {};
            if (view != kInvalid) {
                if (mip.word >= words.size()) return {};
                const U level = mip.Level(words);
                if (level >= texture->mips.size()) return {};
                const auto& selected = texture->mips[level];
                return GuestMemoryRange{texture->address + selected.guest_offset, texture->GuestLayerBytes(selected)};
            }
            return GuestMemoryRange{texture->address, texture->GuestReadBytes()};
        }
        // A full zero store is invariant under channel permutations.
        // R8 exposes a single red channel, with zero selectors for GBA.
        if ((d[3] >> 28) != 9 || (d[3] & 0xff000u) || FormatFor(d[1]) != format) return {};
        if (format == TextureFormat::R8Uint) {
            if ((d[3] & 0xfffu) != 4u) return {};
        } else {
            U channels = 0;
            for (U i = 0; i < 4; ++i) channels |= 1u << ((d[3] >> (i * 3)) & 7u);
            if (channels != 0xf0u) return {};
        }
        const auto* image = DecodeMetalGuestTextureCached(d, format, kImageType);
        if (!image || image->mips.size() != 1 || image->layers != 1 ||
            IsSparsePrtLayout(image->layout)) return {};
        return GuestMemoryRange{image->address, image->GuestReadBytes()};
    }
};

struct Condition {
    U offset;
    U mask;

    bool Evaluate(std::span<const U> words) const {
        return (words[offset] & mask) != 0;
    }
};

// Keep each live SMRD table in its own part of the bounded flat SRT. The
// record kernel uses two direct user pointers, not a pointer chase.
struct Inputs {
    struct Table {
        U start;
        U reg = kInvalid;
        U length = 0;

        GuestMemoryRange Range(std::span<const U> words) const {
            return {words[reg] | (std::uint64_t{words[reg + 1]} << 32), length * 4u};
        }
    };
    Table primary{kUserWords}, auxiliary{kUserWords + 64};
    U count = kUserWords;
    U view_words = 0;
    U FlatCount() const { return count + view_words; }
    std::vector<Buffer> buffers;
    std::optional<Image> image, source, second;
    std::vector<std::pair<Condition, bool>> guards;
    enum class Visibility { None, Cull, Prefix, Batch, Reset } visibility = Visibility::None;
    // The guest uses S_BUFFER_LOAD on its two immutable descriptor-table
    // views. Keep their copied records distinct from both SGPRs and root.
    struct Nested {
        U slot, start, records, stride = 16;
        GuestMemoryRange Range(std::span<const U> words) const {
            return {words[slot] | (std::uint64_t{words[slot + 1] & 255u} << 32), records * stride};
        }
        template<class Read>
        bool Snapshot(std::span<U> words, Read read) const {
            const auto view = Range(words);
            if (words[slot + 1] >> 8 != (stride << 8) || words[slot + 2] != records ||
                words[slot + 3] != 0x20077facu || !view.address || (view.address & 3u) ||
                view.address > (1ull << 40) - view.size) return false;
            return read(view.address, std::as_writable_bytes(words.subspan(start, (stride / 4) * records)));
        }
    };
    Nested batchSrc{}, batchDst{};
    metal::instances::Layout instances{};
    bool object_bounds = false;
    bool refine_bounds = false;
    bool triangles = false, clipped = false;
    std::optional<metal::bounds::Pass> raster;
    std::optional<metal::bounds::Pass> depth_pyramid;
    Nested textures{}, samplers{};

    TextureFormat InstanceFormat(U index) const {
        return instances.Producer() && index != 1 ? TextureFormat::R32Float : TextureFormat::Rgba8Unorm;
    }
    MetalGuestTextureType InstanceType(U index) const {
        return !instances.Producer() && index == 1 ? MetalGuestTextureType::Texture3D : kImageType;
    }
    bool InstanceTextures(std::span<const U> words, std::span<GuestMemoryRange, 3> ranges) const {
        if (!instances.ImageCount()) return true;
        // The constexpr sampler states in the emitted code are specialized
        // to these descriptor modes. Do not ignore a changed border or LOD.
        constexpr std::array<std::array<U, 4>, 4> bank{{
            {0x36, 0xfff000, 0x6500000, 0x80000000}, {0x36, 0xfff000, 0x6500000, 0},
            {0, 0xfff000, 0x5000000, 0}, {0, 0, 0xa500000, 0}}};
        constexpr std::array<U, 4> mirror{9, 0xfff000, 0x6500000, 0};
        for (U j = 0; j < (instances.Producer() ? 4u : 2u); ++j) {
            const auto& expected = instances.Producer() ? bank[j] : mirror;
            if (!std::ranges::equal(expected, words.subspan(samplers.start + 4 * j, 4))) return false;
        }
        for (U j = 0; j < instances.Records(); ++j) {
            const auto t = words.subspan(textures.start + 8 * j, 8).first<8>();
            if (j >= instances.ImageCount()) {
                // Optional bank entries are not bound, so every component
                // must be the constant-zero selector, not merely a black texel.
                if (t[3] & 0xfffu) return false;
                continue;
            }
            const auto* image = DecodeMetalGuestTextureCached(t, InstanceFormat(j), InstanceType(j));
            if (!image || image->mips.size() != 1 || image->sample_count != 1 ||
                image->layers != 1 || IsSparsePrtLayout(image->layout) || !image->address) return false;
            ranges[j] = {image->address, image->GuestReadBytes()};
        }
        return true;
    }


    std::optional<U> LoadOffset(U reg, U offset, U width, bool records) {
        if (primary.reg == kInvalid) primary.reg = reg;
        auto& table = primary.reg == reg ? primary : auxiliary;
        if (&table == &auxiliary) {
            if (!records || (primary.reg != 0 && primary.reg != 2) || reg != 2 - primary.reg ||
                primary.start + primary.length > auxiliary.start) return {};
            auxiliary.reg = reg;
        }
        const U limit = &table == &primary && auxiliary.length ? auxiliary.start : kMaxTable;
        if (table.start + offset + width > limit) return {};
        table.length = std::max(table.length, offset + width);
        count = std::max(count, table.start + table.length);
        return table.start + offset;
    }

    template<class Read>
    bool Snapshot(std::span<const U, kUserWords> regs, std::span<U> words, Read read) const {
        if (words.size() != count) return false;
        std::ranges::copy(regs, words.begin());
        if (auxiliary.length) {
            // Do not fetch padding between tables from the guest.
            std::fill(words.begin() + primary.start + primary.length, words.begin() + auxiliary.start, 0u);
        }
        for (const auto& t : {primary, auxiliary}) {
            if (!t.length) continue;
            const auto range = t.Range(regs);
            if (!range.address || (range.address & 3u) || range.address > (1ull << 40) - range.size ||
                !read(range.address, std::as_writable_bytes(words.subspan(t.start, t.length)))) return false;
        }
        if (batchSrc.records)
            return batchSrc.Snapshot(words, read) && batchDst.Snapshot(words, read) &&
                (!textures.records || (textures.Snapshot(words, read) && samplers.Snapshot(words, read)));
        return true;
    }

    // One level, pixel XY, linear min/mag, edge clamp and no reduction.
    static constexpr std::array<U, 4> reduction_sampler{0x8012u, 0xfff000u, 0x2500000u, 0};
    bool Validate(std::span<const U> words, const GuestMemoryMap* map = nullptr) const {
        std::array<GuestMemoryRange, 3> sampled{};
        if (object_bounds && !metal::bounds::Valid(words)) return false;
        if (refine_bounds && !metal::bounds::ValidRefinement(words)) return false;
        if (triangles && !metal::bounds::ValidTriangles(words)) return false;
        if (clipped && !metal::bounds::ValidClip(words)) return false;
        if (raster && !metal::bounds::ValidBins(words, *raster)) return false;
        if (depth_pyramid) {
            const bool base = *depth_pyramid == metal::bounds::Pass::BaseDepth;
            const U offset = base ? 20 : 16;
            if (words.size() != kUserWords + (base ? 21u : 14u) || words[offset + 2] != 218880) return false;
            // Verify that the packed input is the very same base as the
            // scalar view. The one Metal binding resolves the full range.
            if (base) {
                const Buffer source{.offset=16, .stride=8, .control=0x20027204u,
                    .vector_access=true, .liverpool=buffers[0].liverpool};
                const auto read = source.Resolve(words);
                const auto target = buffers[0].Resolve(words);
                if (!read || !target || read->address != target->address ||
                    read->byte_size != 512u * 256u * 4u) return false;
            }
            if (!metal::bounds::DepthLevels(words.subspan(kUserWords), base)) return false;
        }
        if (instances.pass != metal::instances::Pass::None &&
            (!instances.Valid(words) || !InstanceTextures(words, sampled))) return false;
        if (visibility == Visibility::Reset) {
            if (words.size() != metal::visibility::resetWords ||
                words[38] != 1 || words[42] != 96 || words[46] != 96) return false;
        } else if (visibility == Visibility::Batch) {
            if (words.size() != metal::visibility::batchWords ||
                words[38] != 1 || !words[42] || words[42] > 96 ||
                words[46] != 96 || words[50] != 97 || words[54] != 96 ||
                words[58] != 8 || words[62] != 8) return false;
        } else if (visibility != Visibility::None &&
                   !metal::visibility::Layout(words, visibility == Visibility::Cull)) return false;
        for (const auto& [condition, enabled] : guards) {
            if (condition.Evaluate(words) != enabled) return false;
        }
        const auto overlap = [map](GuestMemoryRange a, GuestMemoryRange b) {
            if (a.address < b.address + b.size && b.address < a.address + a.size) return true;
            return map && map->RangeMayFileAlias(a.address, a.size) && map->MayAlias(a, b);
        };
        if (auxiliary.length && (image || source || second ||
            overlap(primary.Range(words), auxiliary.Range(words)))) return false;
        std::array<GuestMemoryRange, kMaxBuffers> ranges{};
        const auto target = image ? image->Resolve(words) : std::optional<GuestMemoryRange>{};
        const auto extra = second ? second->Resolve(words) : std::optional<GuestMemoryRange>{};
        if ((image && !target) || (second && (!extra || !source))) return false;
        if (source) {
            const auto from = source->Resolve(words);
            if (!from || !target || overlap(*from, *target)) return false;
            if (source->op == ImageOp::Volume) {
                if (source->offset != kUserWords + 8 || image->offset != kUserWords ||
                    image->op != ImageOp::Volume || extra || !buffers.empty() ||
                    primary.reg || count != kUserWords + 19 ||
                    overlap(*from, {words[0] | (std::uint64_t{words[1]} << 32), 19 * 4})) return false;
            } else if (source->op == ImageOp::Reduction) {
                if (source->offset != 0 || image->offset != kUserWords || image->op != ImageOp::Reduction ||
                    extra || primary.reg != 12 || count != kUserWords + 12 ||
                    !std::ranges::equal(reduction_sampler, words.subspan(8, 4)) || buffers.size() != 1 ||
                    buffers[0].offset != kUserWords + 8 || buffers[0].writable || buffers[0].vector_access) return false;
                const auto cb = buffers[0].Resolve(words);
                const auto table = primary.Range(words);
                if (!cb || overlap(*from, {cb->address, cb->byte_size}) || overlap(*from, table) ||
                    overlap({cb->address, cb->byte_size}, table)) return false;
            } else if (!buffers.empty()) return false;
            if (extra && (overlap(*extra, *from) || overlap(*extra, *target))) return false;
        }
        if (target && primary.length) {
            const auto table = primary.Range(words);
            if (overlap(*target, table) || (extra && overlap(*extra, table))) return false;
        }
        for (U i = 0; i < buffers.size(); ++i) {
            const auto& b = buffers[i];
            const auto desc = b.Resolve(words);
            if (!desc) return false;
            ranges[i] = {desc->address, desc->byte_size};
            if (target && (b.vector_access || overlap(ranges[i], *target))) return false;
            // Distinct Metal arguments must never alias a writable resource.
            for (U j = 0; j < i; ++j) {
                if ((b.writable || buffers[j].writable) && overlap(ranges[i], ranges[j])) return false;
            }
            if (b.writable && textures.records) {
                if (overlap(ranges[i], textures.Range(words)) || overlap(ranges[i], samplers.Range(words)))
                    return false;
                for (U j = 0; j < instances.ImageCount(); ++j)
                    if (overlap(ranges[i], sampled[j])) return false;
            }
            if (b.writable && batchSrc.records &&
                (overlap(ranges[i], batchSrc.Range(words)) || overlap(ranges[i], batchDst.Range(words)))) return false;
            if (b.writable && ((primary.length && overlap(ranges[i], primary.Range(words))) ||
                               (auxiliary.length && overlap(ranges[i], auxiliary.Range(words))))) return false;
        }
        return true;
    }

    bool Refresh(const MetalShaderInputMemory& memory, std::span<const U, kUserWords> regs,
                 std::span<U> words) const {
        if (words.size() != FlatCount()) return false;
        const auto raw = words.first(count);
        if (!Snapshot(regs, raw, [&](auto a, auto bytes) { return memory.Read(a, bytes); }) ||
            !Validate(raw, &memory.map)) return false;
        if (image) image->AppendView(words);
        if (source) source->AppendView(words);
        if (second) second->AppendView(words);
        return true;
    }
};

// Restricted provenance for depth and filtered mip stores. Any other operation clears
// the tag, including a write under a narrower EXEC mask.
enum class Coord {
    Unknown, LocalX, LocalY, GroupX, GroupY, BaseX, BaseY, GlobalX, GlobalY,
    EvenX, EvenY, OddX, OddY // 2 * global ID, with optional +1
};
using Bounds = std::array<U, 3>;

struct Value {
    Text expr;
    U word = kInvalid; // original inline or root-table word, only through unmodified moves
    U scope = 1;
    U zero_scope = 0;
    UniformMip mip{};
    U mip_scope = 0;
    std::optional<U> literal{};
    bool integer_coordinate = false;
    Coord coord = Coord::Unknown;
};

struct Mask {
    Text expr;
    U parent;
    U outside_x = kInvalid;
    U outside_y = kInvalid;
    std::optional<Bounds> rectangle{};
};

struct Region {
    enum class Branch { Exec, Taken, Skipped, Dead };

    U entry_mask;
    std::bitset<kScalarCount> modified{};
    Branch branch = Branch::Exec;

    bool Skipped() const { return branch == Branch::Skipped || branch == Branch::Dead; }
};

// A wave-level EXECZ can be eliminated only if its region cannot reactivate
// lanes outside the incoming mask. The region's scalar writes are discarded
// at the join. Scalar branches can only depend on rechecked table guards.
// Only the explicit 8x8 reduction permits cross-lane exchanges.
// No scratch, arbitrary LDS or atomic operations are admitted.
class Kernel {
public:
    Kernel(const MetalGuestComputeDispatch& d, bool liverpool_raw_buffers, MetalDirectComputeOptions options)
        : dispatch(d), liverpool(liverpool_raw_buffers),
          records(d.pgm_rsrc1 == 0x2c0041u && d.pgm_rsrc2 == 0x88u && d.workgroup_size == std::array<U, 3>{64, 1, 1}),
          record_math(records && options.record_math),
          linear_depth(options.linear_depth && d.workgroup_size == std::array<U, 3>{8, 8, 1} &&
                       d.pgm_rsrc1 == 0x2c0042u && d.pgm_rsrc2 == 0x984u),
          depth_coverage(linear_depth && options.depth_coverage),
          volume_filter(options.volume_filter && d.workgroup_size == std::array<U, 3>{4, 4, 4} &&
                        d.pgm_rsrc1 == 0x2c0088u && d.pgm_rsrc2 == 0x1384u),
          filtered_mips(options.filtered_mips && d.workgroup_size == std::array<U, 3>{8, 8, 1} &&
                        (d.pgm_rsrc1 == 0x2c00c5u || d.pgm_rsrc1 == 0x2c0085u) && d.pgm_rsrc2 == 0x984u),
          reduction(options.wave_reduction && d.workgroup_size == std::array<U, 3>{8, 8, 1} &&
                    d.pgm_rsrc2 == 0x99cu && (d.pgm_rsrc1 == 0x2c0142u || d.pgm_rsrc1 == 0x2c0102u)),
          track_stores(options.store_coverage && d.workgroup_size == std::array<U, 3>{256, 1, 1} &&
                       d.pgm_rsrc2 == 0x90u) {}

    bool DepthPyramid(metal::bounds::Pass pass, std::span<const U> code,
                      const MetalShaderInputReader& read, Text& error) {
        namespace b = metal::bounds;
        const bool base = pass == b::Pass::BaseDepth;
        if (dispatch.workgroup_size != (base ? Bounds{64, 1, 1} : Bounds{8, 8, 1}) ||
            dispatch.group_count != (base ? Bounds{32, 16, 1} : Bounds{2, 1, 1}) ||
            dispatch.group_start != Bounds{} || dispatch.partial_workgroup_size != Bounds{} ||
            dispatch.indirect_args_address) {
            error = "Direct depth pyramid requires complete waves";
            return false;
        }
        const auto& layout = base ? b::baseDepth : b::reduceDepth;
        inputs.depth_pyramid = pass;
        const U length = base ? 21 : 14;
        inputs.primary = {kUserWords, 0, length};
        inputs.count = kUserWords + length;
        const auto& slot = layout[0];
        inputs.buffers.push_back({.offset = slot.offset, .stride = slot.stride, .control = slot.control,
            .minimum = 4, .writable = true, .vector_access = true, .liverpool = liverpool});
        if (!ReadInputs(read) || !inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error = "Direct depth pyramid layout unavailable";
            return false;
        }
        if (!b::Emitter(layout, length, pass).Build(code, body, error)) {
            if (error.empty()) error = "Direct depth pyramid operations not proven";
            return false;
        }
        uses_words = uses_vector_helpers = true;
        return true;
    }

    bool TriangleBins(std::span<const U> code, const MetalShaderInputReader& read, Text& error, bool clip) {
        namespace b = metal::bounds;
        const auto& g=dispatch.group_count;
        const bool groups = clip ? dispatch.indirect_args_address && !(dispatch.indirect_args_address&3) :
            !dispatch.indirect_args_address && g[0] && g[0]<=1024 && g[1]==1 && g[2]==1;
        if (!groups || dispatch.workgroup_size != Bounds{clip ? 32u:64u,1,1} || dispatch.group_start!=Bounds{} ||
            dispatch.partial_workgroup_size!=Bounds{}) {
            error="Direct triangle bins require complete waves";
            return false;
        }
        const auto slots = clip ? std::span<const b::Binding>(b::clippedBuffers) :
                                  std::span<const b::Binding>(b::triangleBuffers);
        const U mesh = clip ? 4 : b::meshWords;
        inputs.triangles=!clip;
        inputs.clipped=clip;
        inputs.primary={kUserWords,0,b::screenWords};
        inputs.auxiliary={b::meshStart,2,mesh};
        inputs.count=b::meshStart+mesh;
        if (!ReadInputs(read)) {
            error="Direct triangle tables unavailable";
            return false;
        }
        for (const auto& slot : slots) {
            inputs.buffers.push_back({.offset=slot.offset,.stride=slot.stride,.control=slot.control,
                .minimum=std::max(slot.stride,4u),.writable=slot.writable,
                .vector_access=true,.liverpool=liverpool});
        }
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error="Direct triangle ranges or tables invalid";
            return false;
        }
        if (!b::Emitter(slots,b::screenWords,clip ? b::Pass::Clipped : b::Pass::Triangles).Build(code,body,error)) {
            if (error.empty()) error="Direct triangle bin flow not proven";
            return false;
        }
        uses_words=uses_vector_helpers=true;
        return true;
    }

    bool Rasterize(metal::bounds::Pass pass, std::span<const U> code, const MetalShaderInputReader& read, Text& error) {
        namespace b = metal::bounds;
        if (!dispatch.indirect_args_address || (dispatch.indirect_args_address&3) ||
            dispatch.workgroup_size != Bounds{8,8,1} || dispatch.group_start!=Bounds{} ||
            dispatch.partial_workgroup_size!=Bounds{}) {
            error="Direct raster bins require complete indirect waves";
            return false;
        }
        const auto layout = b::BinSlots(pass);
        const U length = U(layout.size())*4 + 3;
        inputs.raster=pass;
        inputs.primary={kUserWords,0,length};
        inputs.count=kUserWords+length;
        if (!ReadInputs(read)) {
            error="Direct raster table unavailable";
            return false;
        }
        for (const auto& slot : layout) {
            inputs.buffers.push_back({.offset=slot.offset,.stride=slot.stride,.control=slot.control,
                .minimum=std::max(slot.stride,4u),.writable=slot.writable,
                .vector_access=true,.liverpool=liverpool});
        }
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error="Direct raster ranges or table invalid";
            return false;
        }
        if (!b::Emitter(layout,length,pass).Build(code,body,error)) {
            if (error.empty()) error="Direct raster bin flow not proven";
            return false;
        }
        uses_words=uses_vector_helpers=true;
        return true;
    }

    bool ObjectBounds(std::span<const U> code, const MetalShaderInputReader& read, Text& error,
                      bool refine) {
        namespace b = metal::bounds;
        static_assert(b::objectBuffers.size() <= kMaxBuffers);
        const auto groups = dispatch.group_count;
        const bool valid_groups = refine ? dispatch.indirect_args_address && !(dispatch.indirect_args_address & 3)
                                         : !dispatch.indirect_args_address && groups[0] && groups[0] <= 8192 &&
                                             groups[1] == 1 && groups[2] == 1;
        if (dispatch.workgroup_size != Bounds{64, 1, 1} || dispatch.group_start != Bounds{} ||
            dispatch.partial_workgroup_size != Bounds{} || !valid_groups) {
            error = "Direct object bounds requires complete waves";
            return false;
        }
        inputs.object_bounds = !refine;
        inputs.refine_bounds = refine;
        const std::span<const b::Binding> layout = refine ? std::span<const b::Binding>(b::refinement)
                                                          : std::span<const b::Binding>(b::objectBuffers);
        const U length = refine ? 20 : b::rootWords;
        inputs.primary = {kUserWords, 0, length};
        inputs.count = kUserWords + length;
        if (!ReadInputs(read)) {
            error = "Direct object bounds table unavailable";
            return false;
        }
        for (const auto& slot : layout) {
            inputs.buffers.push_back({.offset = slot.offset, .stride = slot.stride, .control = slot.control,
                .minimum = std::max(slot.stride, 4u), .writable = slot.writable,
                .vector_access = true, .liverpool = liverpool});
        }
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error = "Direct object bounds input or alias check failed";
            return false;
        }
        if (!b::Emitter(layout, length, refine ? b::Pass::Refine : b::Pass::Objects).Build(code, body, error)) {
            if (error.empty()) error = "Direct object bounds operation sequence not proven";
            return false;
        }
        uses_words = uses_vector_helpers = true;
        return true;
    }

    bool InstanceKernel(metal::instances::Layout layout, std::span<const U> code,
                        const MetalShaderInputReader& read, Text& error) {
        const auto groups = dispatch.group_count;
        if (dispatch.workgroup_size != Bounds{32, 1, 1} || dispatch.group_start != Bounds{} ||
            dispatch.partial_workgroup_size != Bounds{} || dispatch.indirect_args_address ||
            !groups[0] || groups[0] > 65535 || !groups[1] ||
            groups[1] > (layout.Producer() ? 1u : 96u) || groups[2] != 1) {
            error = "Direct instance pass requires complete half waves";
            return false;
        }
        inputs.instances = layout;
        inputs.primary = {kUserWords, 2, layout.RootWords()};
        inputs.batchSrc = {kUserWords + 12, layout.Inputs(), layout.Sources()};
        inputs.batchDst = {kUserWords + 16, layout.Output(), 1};
        if (layout.ImageCount()) {
            inputs.textures = {kUserWords, layout.Textures(), layout.Records(), 32};
            inputs.samplers = {kUserWords + 4, layout.Samplers(), layout.SamplerCount()};
        }
        inputs.count = layout.Words();
        if (inputs.count > snapshot.size() || !ReadInputs(read)) {
            error = "Direct instance table unavailable";
            return false;
        }
        for (auto slot : layout.Slots()) {
            const U control = !slot.writable ? 0x20077facu : slot.stride ? 0x18027204u : 0x1800c004u;
            inputs.buffers.push_back({.offset = slot.offset, .stride = slot.stride, .control = control,
                .minimum = std::max(slot.stride, 4u), .writable = slot.writable,
                .vector_access = true, .liverpool = liverpool});
        }
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error = "Direct instance bindings changed, unsupported or aliased";
            return false;
        }
        if (!metal::instances::Emitter(layout).Build(code, body, error)) {
            if (error.empty()) error = "Direct instance instruction sequence not proven";
            return false;
        }
        uses_words = true;
        uses_vector_helpers = true;
        return true;
    }

    bool BatchKernel(const direct::Program& p, bool reset, const MetalShaderInputReader& read, Text& error) {
        namespace vis = metal::visibility;
        using Bounds = std::array<U, 3>;
        static_assert(vis::batchWords <= kMaxTable && std::size(vis::kBatch) <= kMaxBuffers);
        const Bounds groups{reset ? 2u : 1u, 1, 1};
        if (!p || dispatch.workgroup_size != Bounds{64, 1, 1} ||
            dispatch.group_count != groups || dispatch.group_start != Bounds{} ||
            dispatch.partial_workgroup_size != Bounds{} || dispatch.indirect_args_address ||
            !(reset ? vis::Reset(p) : vis::BatchPrefix(p))) {
            error = "Direct batch kernel requires the exact wave layout";
            return false;
        }
        inputs.visibility = reset ? Inputs::Visibility::Reset : Inputs::Visibility::Batch;
        inputs.primary = {kUserWords, 2, 20};
        inputs.batchSrc = {kUserWords + 12, vis::batchInputs, reset ? 2u : 3u};
        inputs.batchDst = {kUserWords + 16, reset ? vis::resetOutputs : vis::batchOutputs, reset ? 1u : 4u};
        inputs.count = reset ? vis::resetWords : vis::batchWords;
        if (!ReadInputs(read)) {
            error = "Direct batch kernel cannot resolve its descriptor arrays";
            return false;
        }
        using Layout = std::span<const vis::Slot>;
        for (auto slot : reset ? Layout{vis::kReset} : Layout{vis::kBatch})
            inputs.buffers.push_back({.offset = slot.offset, .stride = slot.stride,
                .control = slot.writable ? 0x18027204u : 0x20077facu, .minimum = slot.stride,
                .writable = slot.writable, .vector_access = true, .liverpool = liverpool});
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error = "Direct batch kernel invalid or aliased bindings";
            return false;
        }
        uses_words = true;
        if (reset) body = vis::kResetCounts;
        else {
            body = "    uint lane=lid.x;\n";
            body += vis::kBatchPrefix;
        }
        return true;
    }

    bool Visibility(const direct::Program& p, bool cull, const MetalShaderInputReader& read, Text& error) {
        namespace vis = metal::visibility;
        static_assert(vis::a == kUserWords && vis::b == kUserWords + 64);
        static_assert(std::size(vis::kCull) <= kMaxBuffers);
        if (!p || dispatch.workgroup_size != Bounds{64, 1, 1} || dispatch.group_start != Bounds{} ||
            dispatch.partial_workgroup_size != Bounds{} || dispatch.indirect_args_address ||
            !dispatch.group_count[0] || dispatch.group_count[0] > 65535 ||
            dispatch.group_count[1] != 1 || dispatch.group_count[2] != 1 ||
            (!cull && dispatch.group_count[0] != 1)) {
            error = "Direct visibility requires a complete X wave grid";
            return false;
        }
        Text code;
        if (cull ? !vis::Cull{}.Translate(p, code, error) : !vis::Prefix(p)) {
            if (error.empty()) error = "Direct visibility cannot prove wave operations";
            return false;
        }
        inputs.visibility = cull ? Inputs::Visibility::Cull : Inputs::Visibility::Prefix;
        if (!inputs.LoadOffset(0, 0, cull ? 55 : 25, true) ||
            (cull && !inputs.LoadOffset(2, 0, 22, true)) || !ReadInputs(read)) {
            error = "Direct visibility cannot read descriptor tables";
            return false;
        }
        const auto slots = cull ? std::span<const vis::Slot>(vis::kCull) :
                                  std::span<const vis::Slot>(&vis::kCounters, 1);
        for (auto slot : slots) {
            inputs.buffers.push_back({.offset = slot.offset, .stride = slot.stride,
                .control = snapshot[slot.offset + 3], .minimum = slot.stride,
                .writable = slot.writable, .vector_access = true, .liverpool = liverpool});
        }
        if (!inputs.Validate(std::span(snapshot).first(snapshot_count))) {
            error = "Direct visibility descriptor layout changed or writable ranges overlap";
            return false;
        }
        uses_words = true;
        uses_vector_helpers = cull;
        body = "    uint lane=lid.x;\n";
        body += cull ? code : vis::kPrefix;
        return true;
    }

    bool Translate(const direct::Program& p, const MetalShaderInputReader& read, std::string& error) {
        volume_filter = volume_filter && metal::DirectVolumeFilterProgram(p);
        filtered_mips = filtered_mips && std::ranges::any_of(p.instructions, [](const auto& ins) {
            return ins.format == Format::Mimg && ins.opcode == 39;
        });
        const U users = (dispatch.pgm_rsrc2 >> 1) & 31u;
        const U tid = (dispatch.pgm_rsrc2 >> 11) & 3u;
        const auto wg = dispatch.workgroup_size;
        if (users > kUserWords || tid > 2 || (dispatch.pgm_rsrc2 & 1u) ||
            !wg[0] || !wg[1] || !wg[2] || wg[0] > 1024 || wg[1] > 1024 || wg[2] > 1024 ||
            wg[0] * wg[1] * wg[2] > 1024 || dispatch.group_start != std::array<U, 3>{} ||
            dispatch.partial_workgroup_size != std::array<U, 3>{}) {
            error = "Direct compute requires full workgroups and a supported register layout";
            return false;
        }
        for (U r = 0; r < users; ++r) scalar[r] = Input(r);
        U next = users;
        for (U axis = 0; axis < 3; ++axis) {
            if (dispatch.pgm_rsrc2 & (128u << axis)) scalar[next++] = {"group." + Text(1, "xyz"[axis])};
            if (axis <= tid) vector[axis] = {"lid." + Text(1, "xyz"[axis])};
        }
        if (depth_coverage || filtered_mips) { // both require the 8x8 XY-only register ABI
            scalar[2].coord = Coord::GroupX;
            scalar[3].coord = Coord::GroupY;
            vector[0].coord = Coord::LocalX;
            vector[1].coord = Coord::LocalY;
        }
        for (U i = 0; i < p.instructions.size(); ++i) {
            const auto& inst = p.instructions[i];
            const auto& step = p.control[i];
            if (step.close > regions.size()) {
                error = "Direct compute could not match the guest branch target";
                return false;
            }
            for (U j = 0; j < step.close; ++j) {
                const auto dirty = regions.back().modified;
                regions.pop_back();
                for (U r = 0; r < kScalarCount; ++r) if (dirty[r]) Kill(r);
            }
            if (reduction && inst.format == Format::Ds) {
                if (!ReductionSwizzle(p, i)) {
                    error = "Direct compute invalid lane exchange at dword " + std::to_string(inst.pc);
                    return false;
                }
                i += 3;
                continue;
            }
            if (!Step(inst, step, i + 1 == p.instructions.size(), read) ||
                (!regions.empty() && !Within(regions.back().entry_mask))) {
                error = "Direct compute declined instruction at dword " + std::to_string(inst.pc);
                ImageProbe(error);
                return false;
            }
        }
        if (!ReadInputs(read)) {
            error = "Direct compute cannot read the guest descriptor table";
            return false;
        }
        const auto flat = std::span{snapshot}.first(snapshot_count);
        for (U i = 0; i < inputs.buffers.size(); ++i) {
            auto& b = inputs.buffers[i];
            const auto d = flat.subspan(b.offset, 4);
            b.stride = (d[1] >> 16) & 0x3fffu;
            b.control = d[3];
            const U numeric = (b.control >> 12) & 7u;
            if ((b.vector_access && (b.stride & 3u)) || (indexed[i] && b.stride != 4) ||
                (record_end[i] && b.stride < record_end[i]) || (raw[i] && b.stride != 0) ||
                (typed[i] && (((b.control >> 15) & 15u) != 4 || (b.control & 7u) != 4 ||
                              (numeric != 4 && numeric != 5 && numeric != 7)))) {
                error = "Direct compute needs linear 32-bit buffer elements";
                return false;
            }
        }
        if (volume_filter) {
            if (!inputs.source || !inputs.image || inputs.source->op != ImageOp::Volume ||
                inputs.image->op != ImageOp::Volume) {
                error = "Direct compute incomplete volume filter";
                return false;
            }
        } else if (reduction) {
            if (swizzles != 8 || stores_at_reduction != 2 || !inputs.source || !inputs.image ||
                inputs.source->op != ImageOp::Reduction || inputs.image->op != ImageOp::Reduction) {
                error = "Direct compute incomplete reduction";
                return false;
            }
        } else if (filtered_mips) {
            if (!inputs.source || !inputs.image) {
                error = "Direct compute requires sampled and writable mip views";
                return false;
            }
            const auto format = Image::FilterFormat(flat.subspan(inputs.image->offset));
            if (!format) {
                error = "Direct compute unsupported filtered image view";
                ImageProbe(error);
                return false;
            }
            for (Image* img : {&*inputs.image, &*inputs.source, inputs.second ? &*inputs.second : nullptr}) {
                if (!img) continue;
                img->format = *format;
                if (*format == TextureFormat::Rgba16Float || *format == TextureFormat::Rg16Float) {
                    img->view = inputs.FlatCount();
                    inputs.view_words += kImageWords;
                }
            }
        } else if (inputs.source) {
            if (!inputs.image || inputs.image->op != ImageOp::Depth) {
                error = "Direct compute requires a single-channel image store";
                return false;
            }
            auto& dst = *inputs.image;
            auto& src = *inputs.source;
            if (src.mip.word != kInvalid && src.mip.word != dst.mip.word) {
                error = "Direct compute needs adjacent mip views";
                return false;
            }
            for (Image* img : {&dst, &src}) {
                if (img->mip.word == kInvalid) continue;
                img->view = inputs.FlatCount();
                inputs.view_words += kImageWords;
                if (DecodeMetalGuestFloatTextureFormat(flat[img->offset + 1]) == TextureFormat::R16Float) {
                    img->format = TextureFormat::R16Float;
                }
            }
        }
        if (inputs.image && inputs.image->op == ImageOp::Clear) {
            const auto format = Image::FormatFor(flat[inputs.image->offset + 1]);
            if (!format) {
                error = "Direct compute unsupported clear image format";
                return false;
            }
            inputs.image->format = *format;
        }
        if (!inputs.Validate(flat)) {
            error = "Direct compute invalid, short or overlapping resource range";
            if (records && std::getenv("ARMGT_DIRECT_COMPUTE_PROBE")) {
                for (const auto& b : inputs.buffers) {
                    const auto d = flat.subspan(b.offset, 4);
                    error += Text(b.writable ? " dst=" : " src=") + std::to_string(b.offset) +
                        "/" + std::to_string(b.stride) + "/" + std::to_string(d[2]) +
                        "/" + std::to_string((d[1] & 0xff00u) != 0) +
                        "/" + std::to_string(bool(b.Resolve(flat)));
                }
            }
            ImageProbe(error);
            return false;
        }
        if (!inputs.image && std::ranges::none_of(inputs.buffers, &Buffer::writable)) {
            error = "Direct compute found no supported buffer write";
            return false;
        }
        return true;
    }

    std::optional<MetalDirectComputeOverwrite> Overwrite(const direct::Program& program) const {
        // Each unmasked lane covers a 2x2 block in the first output. The
        // optional next mip has its own proof; never infer it from the first.
        if (filtered_mips && filter_quadrants == 0xf && inputs.guards.empty() &&
            std::ranges::none_of(program.instructions, [](const auto& i) {
                return i.format == Format::Sopp && i.opcode == 8;
            })) {
            MetalDirectComputeOverwrite proof{
                .lod = {0, kImageBinding, 0, false, true, {}},
                .coverage = {.descriptor_set = 0, .descriptor_binding = kImageBinding,
                             .group_size = dispatch.workgroup_size, .texels_per_thread = {2, 2, 1}}
            };
            if (filter_second_full) {
                auto& [lod, coverage] = proof.additional.emplace_back(proof.lod, proof.coverage);
                lod.descriptor_binding = coverage.descriptor_binding = kImageBinding + 2;
                coverage.texels_per_thread = {1, 1, 1};
            }
            return proof;
        }
        if (reduction && metal::DirectReductionCoversEvenLanes(program)) {
            return MetalDirectComputeOverwrite{
                .lod = {0, kImageBinding, 0, false, true, {}},
                .coverage = {.descriptor_set = 0, .descriptor_binding = kImageBinding,
                             .group_size = dispatch.workgroup_size, .group_divisor = {2, 2, 1}}
            };
        }
        if (volume_filter) {
            return MetalDirectComputeOverwrite{
                .lod = {0, kImageBinding, 0, false, true, {}},
                .coverage = {.descriptor_set = 0, .descriptor_binding = kImageBinding,
                             .group_size = dispatch.workgroup_size, .dimensions = 3,
                             .inclusive_bounds = Bounds{kUserWords + 16, kUserWords + 17, kUserWords + 18}}
            };
        }
        if (!rectangle || !inputs.image || inputs.image->view == kInvalid ||
            inputs.image->format != TextureFormat::R16Float || !inputs.source) return {};
        // After the base depth pass the source is the previous R16F mip.
        // Translate checks the shared uniform level and Validate rechecks
        // that the selected byte ranges are disjoint on each dispatch.
        const auto& src = *inputs.source;
        if (!src.require_depth_layout && !(src.format == TextureFormat::R16Float &&
            src.view != kInvalid && src.mip.previous && src.mip.word == inputs.image->mip.word)) return {};
        // The proven uniform mip is rebound as a one-level view. The signed
        // limits and dispatch extents are checked against that view at use.
        return MetalDirectComputeOverwrite{
            .lod = {0, kImageBinding, 0, false, true, {}},
            .coverage = {.descriptor_set = 0, .descriptor_binding = kImageBinding,
                         .group_size = dispatch.workgroup_size, .inclusive_bounds = rectangle}
        };
    }

    void Build(MetalVerifiedComputeProgram& program, MetalTessellationMslStage& msl) {
        auto& stage = program.stage;
        auto& src = msl.shader.source;
        msl.shader.entry_point = "armgt_direct_compute";
        msl.uses_buffer_sizes = true;
        src = "#include <metal_stdlib>\nusing namespace metal;\n";
        if (uses_vector_helpers) src += direct::VectorHelpers();
        if (filtered_mips || reduction || volume_filter) {
            if (inputs.image->format == TextureFormat::Rg11b10Float) {
                src += metal::kPackedFilterWrite;
            } else {
                src += "inline half4 csFilteredPixel(float4 v) { return half4(v); }\n";
            }
        }
        if (filtered_mips) {
            // A pixel-space integer samples the midpoint of four texels.
            // Native linear sampling can quantize ties before the guest's
            // subsequent additions. Keep each tap in float until the store.
            src += R"MSL(
inline float4 csRead(texture2d<float, access::read> image, uint2 p) {
    if (p.x >= image.get_width() || p.y >= image.get_height()) return float4(0.0f);
    )MSL";
            // RG00 views have a zero alpha, unlike a raw two-channel Metal read.
            src += inputs.image->format == TextureFormat::Rg16Float
                ? "return float4(image.read(p).xy, 0.0f, 0.0f);" : "return image.read(p);";
            src += R"MSL(
}
inline uint4 csBilinear(texture2d<float, access::read> image, float2 p) {
    if (p.x > image.get_width() || p.y > image.get_height()) return uint4(0);
    uint2 q = uint2(p);
    float4 top = csRead(image, q - 1u) + csRead(image, q - uint2(0, 1));
    float4 bottom = csRead(image, q - uint2(1, 0)) + csRead(image, q);
    return as_type<uint4>((top + bottom) * 0.25f);
}
)MSL";
        }
        src += "kernel void " + msl.shader.entry_point +
              "(\n    uint3 group [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]],\n"
              "    constant uint* bytes [[buffer(" + std::to_string(MetalTessellationBufferSlots::sizes) + ")]]";
        MetalVerifiedShaderSrt srt{};
        if (uses_words) {
            src += ",\n    const device uint* u [[buffer(0)]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, 0, 0, {}, 1});
            srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, {}};
        }
        for (U i = 0; i < inputs.buffers.size(); ++i) {
            const auto& b = inputs.buffers[i];
            const U slot = i + 1;
            const auto name = std::to_string(slot);
            src += ",\n    ";
            if (!b.writable) src += "const ";
            const bool atomic = (inputs.visibility == Inputs::Visibility::Cull &&
                                 b.offset == metal::visibility::kCounters.offset) ||
                                (inputs.object_bounds && metal::bounds::objectBuffers[i].atomic) ||
                                (inputs.triangles && metal::bounds::triangleBuffers[i].atomic) ||
                                (inputs.clipped && metal::bounds::clippedBuffers[i].atomic) ||
                                (inputs.raster && metal::bounds::BinSlots(*inputs.raster)[i].atomic) ||
                                (inputs.instances.Producer() && b.offset == kUserWords + 24);
            src += atomic ? "device atomic_uint* b" : "device uint* b";
            src += name + " [[buffer(" + name + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, slot, slot, {}, 1, false, b.writable, true});
            auto& binding = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{
                0, slot, b.offset, b.stride, b.control, {}, {}, b.writable});
            if (!b.vector_access || b.liverpool) {
                binding.relaxed_bounds = !b.vector_access;
                binding.resolve = [b](const auto&, auto words, const auto*) { return b.Resolve(words); };
            }
        }
        if (inputs.depth_pyramid) src += ",\n    uint width [[threads_per_simdgroup]]";
        if (inputs.object_bounds || inputs.refine_bounds || inputs.triangles || inputs.clipped || inputs.raster) {
            const U slot = 1 + static_cast<U>(inputs.buffers.size());
            src += ",\n    uint width [[threads_per_simdgroup]], device atomic_uint* gds [[buffer(" +
                   std::to_string(slot) + ")]]";
            msl.resources.push_back({Kind::StorageBuffer, 0, slot, slot, {}, 1, false, true, true});
            auto& gds = stage.buffers.emplace_back(MetalVerifiedShaderBuffer{0, slot, 0, 0, 0, {}, {}, true});
            gds.kind = MetalVerifiedShaderBuffer::Kind::GdsBuffer;
        }
        AddCoverage(program, msl);
        if (inputs.instances.pass != metal::instances::Pass::None) {
            src += ",\n    uint width [[threads_per_simdgroup]]";
            for (U j = 0; j < inputs.instances.ImageCount(); ++j) {
                const auto type = inputs.InstanceType(j);
                const auto name = std::to_string(j);
                src += type == kImageType ? ",\n    texture2d<float, access::sample> tex"
                                          : ",\n    texture3d<float, access::sample> tex";
                src += name + " [[texture(" + name + ")]]";
                msl.resources.push_back({Kind::Texture, 0, kImageBinding + j, j, {}, 1});
                stage.images.push_back({0, kImageBinding + j, inputs.textures.start + 8 * j,
                                        inputs.InstanceFormat(j), type, {}});
            }
        }
        if (inputs.image) {
            const auto& dst = *inputs.image;
            // Explicit half conversion gives nearest-even rounding. A float
            // texture store into R16Float can truncate toward zero on Metal.
            const bool half = dst.format == TextureFormat::R16Float ||
                              (dst.op == ImageOp::Filter && (dst.format == TextureFormat::Rgba16Float ||
                                                             dst.format == TextureFormat::Rg16Float));
            const Text scalar_type = dst.Integer() ? "uint" : half ? "half" : "float";
            const auto type = volume_filter ? MetalGuestTextureType::Texture3D : kImageType;
            src += volume_filter ? ",\n    texture3d<float, access::write> dst [[texture(0)]]"
                                 : ",\n    texture2d<" + scalar_type + ", access::write> dst [[texture(0)]]";
            msl.resources.push_back({Kind::StorageTexture, 0, kImageBinding, 0, {}, 1, false, true});
            stage.images.push_back({0, kImageBinding, dst.BindingOffset(), dst.format, type, {}, false, true});
            if (inputs.source) {
                const auto& from = *inputs.source;
                src += volume_filter ? ",\n    texture3d<float, access::read> src [[texture(1)]]"
                       : reduction ? ",\n    texture2d<float, access::sample> src [[texture(1)]]"
                                 : ",\n    texture2d<float, access::read> src [[texture(1)]]";
                // Read-only depth may be a live render attachment. Use the
                // sampled binding so the renderer can resolve that producer.
                // The integer-coordinate MSL read still selects red directly.
                const auto kind = (reduction || from.require_depth_layout) ? Kind::Texture : Kind::StorageTexture;
                msl.resources.push_back({kind, 0, kImageBinding + 1, 1, {}, 1});
                stage.images.push_back({0, kImageBinding + 1, from.BindingOffset(), from.format, type, {}});
            }
            if (inputs.second) {
                const auto& next = *inputs.second;
                src += ",\n    texture2d<" + scalar_type + ", access::write> dst2 [[texture(2)]]";
                msl.resources.push_back({Kind::StorageTexture, 0, kImageBinding + 2, 2, {}, 1, false, true});
                stage.images.push_back({0, kImageBinding + 2, next.BindingOffset(), next.format,
                                        kImageType, {}, false, true});
            }
            src += ") {\n";
            if (!filtered_mips && !reduction && !volume_filter) src += "    using Pixel = " + scalar_type + "4;\n";
        } else {
            src += ") {\n";
        }
        for (U i = 0; i < inputs.buffers.size(); ++i) {
            if (record_end[i])
                src += "    constexpr uint stride" + std::to_string(i + 1) + " = " + Number(inputs.buffers[i].stride / 4) + ";\n";
        }
        src += body + "}\n";
        srt.dword_count = inputs.FlatCount();
        srt.refresh = [layout = inputs](const auto& memory, auto regs, auto out, auto& error) {
            if (layout.Refresh(memory, regs, out)) return true;
            error = "Direct compute descriptor or table changed";
            return false;
        };
        if (inputs.primary.length || inputs.image) {
            stage.program.matches_specialization = [layout = inputs](const auto& memory, const auto& program) {
                std::array<U, kMaxSnapshot + 3 * kImageWords> table{};
                return layout.Refresh(memory, program.UserData(), std::span{table}.first(layout.FlatCount()));
            };
        }
        stage.srt = std::move(srt);
    }

private:
    const MetalGuestComputeDispatch& dispatch;
    const bool liverpool;
    const bool records;
    const bool record_math;
    const bool linear_depth;
    const bool depth_coverage;
    bool volume_filter;
    std::optional<Bounds> rectangle;
    bool filtered_mips;
    U filter_quadrants = 0;
    bool filter_second_full = false;
    const bool reduction;
    U swizzles{}, stores_at_reduction{};
    bool track_stores;
    struct Store {
        std::size_t insertion;
        U buffer;
        Text index;
    };
    std::vector<Store> stores;
    std::uint16_t used_registers = 0;
    Inputs inputs;
    std::bitset<kMaxBuffers> indexed, raw, typed;
    std::array<U, kMaxBuffers> record_end{};
    std::array<Value, kScalarCount> scalar{};
    std::array<Value, 256> vector{};
    std::array<U, kScalarCount / 2> predicates{};
    std::vector<Mask> masks{{"", 0}, {"true", 0}};
    std::vector<Region> regions;
    std::optional<Condition> next_branch;
    std::array<U, kMaxSnapshot> snapshot{};
    U snapshot_count = 0;
    Text body;
    U active = 1;
    U temp = 0;
    bool uses_words = false;
    bool uses_vector_helpers = false;

    // The renderer provides a separate, zeroed mask for a store-only
    // output. It uses this mask to publish only the written dwords and to
    // remember a full overwrite for identical future coverage inputs.
    void AddCoverage(MetalVerifiedComputeProgram& program, MetalTessellationMslStage& msl) {
        if (!track_stores || stores.empty() || inputs.image || inputs.primary.length ||
            uses_vector_helpers || inputs.buffers.size() != 2) return;
        const U output = stores.front().buffer;
        const U constants = 1u - output;
        auto& dst = inputs.buffers[output];
        const auto& params = inputs.buffers[constants];
        if (dst.minimum || !dst.writable || params.vector_access || !params.minimum ||
            params.minimum > 16 || snapshot[dst.offset + 2] > kCoverageLimit / 4) return;
        dst.covered = true;
        auto& stage = program.stage;
        // A mask duplicates only the descriptor. The backend allocates its
        // storage independently, even if the output is directly UMA-backed.
        stage.buffers[output].resolve = [dst](const auto&, auto words, const auto*) { return dst.Resolve(words); };
        auto mask = stage.buffers[output];
        constexpr U slot = 3;
        mask.descriptor_binding = slot;
        stage.buffers.push_back(std::move(mask));
        msl.resources.push_back({Kind::StorageBuffer, 0, slot, slot, {}, 1, false, true, true});
        msl.shader.source += ",\n    device uint* covered [[buffer(" + std::to_string(slot) + ")]]";
        for (auto it = stores.rbegin(); it != stores.rend(); ++it)
            body.insert(it->insertion, " covered[" + it->index + "] = ~0u;");

        program.store_coverage = std::array{output + 1, slot};
        auto& keys = program.store_coverage_inputs;
        // The runtime key already contains grid dimensions and the
        // destination's byte length, stride and controls. The fixed ABI
        // leaves only the used inline values and scalar data as inputs.
        // Because inputs.buffers has only the store-only output and scalar
        // params (<= 16 B) with no image/primary/vector-helper reads, both
        // coverage and stored values are pure functions of these inputs.
        // FinishComputeBatch probes the actual written output once and only
        // caches uniform fills when every dword matches (blacklisting non-uniform
        // outputs into proven_non_uniform_fills).
        keys.pure = true;
        keys.user_data_mask = used_registers;
        for (U word = 0; word < params.minimum / 4; ++word)
            keys.const_buf_dwords.emplace_back(constants + 1, word);
        keys.value_pure = true;
        keys.value_user_data_mask = keys.user_data_mask;
        keys.value_const_buf_dwords = keys.const_buf_dwords;
    }

    bool ReadInputs(const MetalShaderInputReader& read) {
        snapshot_count = 0;
        const auto flat = std::span{snapshot}.first(inputs.count);
        if (!inputs.Snapshot(dispatch.user_data, flat, [&](auto a, auto b) { return read && read(a, b); }))
            return false;
        snapshot_count = inputs.count;
        return true;
    }

    // Only enrich the backend's bounded miss report. No additional reads,
    // guest addresses or arbitrary table words are included in diagnostics.
    void ImageProbe(Text& error) const {
        if ((!inputs.source && !inputs.image) || !std::getenv("ARMGT_DIRECT_COMPUTE_PROBE")) return;
        if (!inputs.guards.empty()) {
            error += " branches=";
            for (const auto& guard : inputs.guards) error += guard.second ? '1' : '0';
        }
        const auto report = [&](const auto& img, const char* label) {
            if (!img || img->offset > snapshot_count || snapshot_count - img->offset < 8) return;
            const auto* d = snapshot.data() + img->offset;
            error += Text(label) + std::to_string((d[1] >> 20) & 63u) + "/" +
                std::to_string((d[1] >> 26) & 15u) + "/" + std::to_string((d[3] >> 20) & 31u) +
                "/" + std::to_string((d[3] >> 12) & 255u);
            if (img->op == ImageOp::Filter) {
                error += "/" + std::to_string(d[3] >> 28) + "/" + std::to_string(d[3] & 0xfffu);
            }
        };
        report(inputs.source, " src=");
        report(inputs.image, " dst=");
        report(inputs.second, " dst2=");
    }

    static Value Input(U index) { return {"u[" + Number(index) + "]", index}; }

    Text Declare(const Text& expr, bool boolean = false) {
        const Text name = "t" + std::to_string(temp++);
        body += boolean ? "    [[maybe_unused]] const bool " :
                (reduction || volume_filter) ? "    [[maybe_unused]] const uint " : "    const uint ";
        body += name + " = " + expr + ";\n";
        return name;
    }

    bool Within(U scope) const {
        for (U mask = active; mask; mask = masks[mask].parent) if (mask == scope) return true;
        return false;
    }

    U Narrow(U parent, const Text& condition) {
        const auto expr = Declare(masks[parent].expr + " && (" + condition + ")", true);
        masks.push_back({expr, parent});
        return static_cast<U>(masks.size() - 1);
    }

    static bool Register(U r) { return r < 104 || r == kVcc || r == kVcc + 1; }

    void Kill(U reg) {
        scalar[reg] = {};
        predicates[reg / 2] = 0;
        for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
            if (it->branch == Region::Branch::Exec) {
                it->modified.set(reg);
                break;
            }
        }
    }

    void PutScalar(U reg, Value value) {
        Kill(reg);
        scalar[reg] = std::move(value);
    }

    void PutMask(U pair, U mask) {
        Kill(pair);
        Kill(pair + 1);
        predicates[pair / 2] = mask;
    }

    void PutVector(U reg, const Text& expr) {
        auto& dst = vector[reg];
        const bool preserve = !dst.expr.empty() && Within(dst.scope);
        const Text value = active == 1 ? expr :
            masks[active].expr + " ? " + expr + " : " + (preserve ? dst.expr : "0u");
        dst = {Declare(value), kInvalid, preserve ? dst.scope : active};
    }

    Text Source(U r, U literal = 0) {
        if (Register(r)) {
            if (scalar[r].word != kInvalid) uses_words = true;
            if (scalar[r].word < kUserWords) used_registers |= 1u << scalar[r].word;
            return scalar[r].expr;
        }
        if (r >= 128 && r <= 192) return Number(r - 128);
        if (r >= 193 && r <= 208) return Number(192u - r);
        if ((reduction || volume_filter) && r >= 240 && r <= 247) {
            constexpr std::array<U, 4> magnitude{0x3f000000u, 0x3f800000u, 0x40000000u, 0x40800000u};
            return Number(magnitude[(r - 240) / 2] | ((r & 1u) << 31));
        }
        if (r == 255) return Number(literal);
        if (r >= 256 && r < 512 && Within(vector[r - 256].scope)) return vector[r - 256].expr;
        return {};
    }

    bool Scalar(const Instruction& ins) {
        const U dst = (ins.lo >> 16) & 127, x = ins.lo & 255, y = (ins.lo >> 8) & 255;
        if (ins.format == Format::Sopk) {
            if (!reduction || ins.opcode || !Register(dst)) return false;
            PutScalar(dst, {Number(static_cast<U>(static_cast<std::int16_t>(ins.lo)))});
            return true;
        }
        if (ins.format == Format::Sop1) {
            if (ins.opcode == 3 && Register(dst)) { // S_MOV_B32
                Value value = Register(x) ? scalar[x] : Value{Source(x, ins.hi)};
                if (value.expr.empty()) return false;
                if (filtered_mips) {
                    if (x == 255) value.literal = ins.hi;
                    if (x >= 128 && x <= 192) value.literal = x - 128;
                }
                PutScalar(dst, std::move(value));
                return true;
            }
            if (records && ins.opcode == 4 && x == kExec && dst < 104 && !(dst & 1u)) {
                PutMask(dst, active); // S_MOV_B64 saved, EXEC
                return true;
            }
            if (!Register(x) || x % 2 || !predicates[x / 2]) return false;
            const auto m = predicates[x / 2];
            if (ins.opcode == 4 && dst == kExec) { // S_MOV_B64 EXEC, saved
                active = m;
                return true;
            }
            if (ins.opcode == 36 && Register(dst) && dst % 2 == 0) { // S_AND_SAVEEXEC_B64
                PutMask(dst, active);
                const auto incoming = active;
                active = Narrow(active, masks[m].expr);
                if (incoming == 1) masks[active].rectangle = masks[m].rectangle;
                return true;
            }
            return false;
        }
        if ((reduction || volume_filter || (records && active == 1 && ins.opcode == 15)) &&
            (ins.opcode == 15 || ins.opcode == 17) && Register(dst) &&
            Register(x) && Register(y) && !((dst | x | y) & 1u)) {
            const auto a = predicates[x / 2], b = predicates[y / 2];
            if (!a || !b) return false;
            PutMask(dst, Narrow(1, masks[a].expr + (ins.opcode == 15 ? " && " : " || ") + masks[b].expr));
            return true;
        }
        if (ins.opcode == 27 && Register(dst) && Register(x) && Register(y) &&
            ((dst | x | y) & 1) == 0) { // S_NOR_B64 on lane predicates
            const auto a = predicates[x / 2], b = predicates[y / 2];
            if (!a || !b) return false;
            const auto m = Narrow(1, "!(" + masks[a].expr + " || " + masks[b].expr + ")");
            // !(x > signed_max_x || y > signed_max_y).
            if (masks[a].outside_x != kInvalid && masks[b].outside_y != kInvalid) {
                masks[m].rectangle = Bounds{masks[a].outside_x, masks[b].outside_y, 0};
            }
            PutMask(dst, m);
            return true;
        }
        if (ins.opcode == 21 && dst == kExec && y == kExec && Register(x) && !(x & 1)) {
            // S_ANDN2_B64 EXEC, saved, EXEC selects the other arm.
            const U saved = predicates[x / 2];
            if (!saved || !Within(saved)) return false;
            active = Narrow(saved, "!" + masks[active].expr);
            return true;
        }
        if (!Register(dst)) return false;
        // Fold only immediate BFM/LSHL pairs used to form a constant sampler.
        if (filtered_mips && (ins.opcode == 36 || ins.opcode == 30) &&
            x >= 128 && x <= 192 && y >= 128 && y <= 192) {
            const U value = ins.opcode == 36 ? (1u << (x & 31u)) - 1 : x - 128;
            const U bits = value << (y & 31u);
            PutScalar(dst, {.expr = Number(bits), .literal = bits});
            return true;
        }
        const auto a = Source(x, ins.hi), b = Source(y, ins.hi);
        if (a.empty() || b.empty()) return false;
        Text expr;
        switch (ins.opcode) {
        case 0: case 2: expr = a + " + " + b; break; // SCC consumers require a preceding SOPC
        case 30: expr = a + " << (" + b + " & 31u)"; break;
        case 38: expr = a + " * " + b; break; // S_MUL_I32, low 32 bits
        default: return false;
        }
        Coord coord = Coord::Unknown;
        if (ins.opcode == 30 && Register(x) &&
            ((depth_coverage && y == 131) || (filtered_mips && y == 132))) {
            if (scalar[x].coord == Coord::GroupX) coord = Coord::BaseX;
            if (scalar[x].coord == Coord::GroupY) coord = Coord::BaseY;
        }
        PutScalar(dst, {.expr = Declare(expr), .coord = coord});
        return true;
    }

    // Integer address calculation for the record gather. The guest builds
    // the quotient with a reciprocal estimate, high products and per-lane
    // carries. Never conflate those carries with a scalar branch condition.
    bool RecordArithmetic(const Instruction& ins, U op) {
        if (op == 427) { // V_RCP_IFLAG_F32: no exception flag consumer
            if (!record_math || ins.format != Format::Vop1 || ins.words != 1) return false;
            const auto x = Source(ins.lo & 511u);
            if (x.empty()) return false;
            uses_vector_helpers = true;
            PutVector((ins.lo >> 17) & 255u, "dvU(1.0f / dvF(" + x + "))");
            return true;
        }
        if (op == 294) { // V_SUB_I32, VCC receives the unsigned borrow
            if (ins.format != Format::Vop2) return false;
            const auto a = Source(ins.lo & 511u, ins.hi), b = Source(256 + ((ins.lo >> 9) & 255u));
            if (a.empty() || b.empty()) return false;
            PutVector((ins.lo >> 17) & 255u, "(" + a + " - " + b + ")");
            PutMask(kVcc, Narrow(active, a + " < " + b));
            return true;
        }
        if (ins.format != Format::Vop3 || (ins.hi >> 27)) return false;
        const U dst = ins.lo & 255u, c = (ins.hi >> 18) & 511u;
        const U x = ins.hi & 511u, y = (ins.hi >> 9) & 511u;
        if (x == 255 || y == 255) return false;
        const auto a = Source(x), b = Source(y);
        if (a.empty() || b.empty()) return false;
        const U flags = (ins.lo >> 8) & 511u;
        if (op == 362 && !flags && !c) { // V_MUL_HI_U32
            PutVector(dst, "mulhi(" + a + ", " + b + ")");
            return true;
        }
        if (flags != kVcc) return false; // VOP3b, no modifiers
        if (op == 374 && c == 128 && dst < 255) { // V_MAD_U64_U32 with zero addend
            PutVector(dst, "(" + a + " * " + b + ")");
            PutVector(dst + 1, "mulhi(" + a + ", " + b + ")");
            PutMask(kVcc, Narrow(active, "false"));
            return true;
        }
        if (op == 296 && c < kScalarCount && !(c & 1u) && predicates[c / 2]) {
            const auto carry = masks[predicates[c / 2]].expr;
            PutVector(dst, "(" + a + " + " + b + " + uint(" + carry + "))");
            PutMask(kVcc, Narrow(active, a + " > ~" + b + " || (" + carry + " && " + a + " == ~" + b + ")"));
            return true;
        }
        return false;
    }

    bool Vector(const Instruction& ins) {
        const U op = ins.opcode + (ins.format == Format::Vop1 ? 384 : ins.format == Format::Vop2 ? 256 : 0);
        if (records && (op == 294 || op == 362 || op == 374 || op == 427 ||
                        (op == 296 && ins.format == Format::Vop3))) return RecordArithmetic(ins, op);
        if (filtered_mips && ins.format == Format::Vop3 && op == 323) {
            // V_MAD_U32_U24, without input or output modifiers.
            if ((ins.lo & 0x1ff00u) || (ins.hi >> 27)) return false;
            const U a = ins.hi & 511u, b = (ins.hi >> 9) & 511u, c = (ins.hi >> 18) & 511u;
            if (a < 256 || b != 130 || c != kVcc) return false;
            const auto lane = Source(a), offset = Source(c);
            if (lane.empty() || offset.empty()) return false;
            const auto local = vector[a - 256].coord, base = scalar[c].coord;
            PutVector(ins.lo & 255u, "(" + lane + " & 0xffffffu) * 2u + " + offset);
            if (active == 1) {
                auto& coord = vector[ins.lo & 255u].coord;
                if (local == Coord::LocalX && base == Coord::BaseX) coord = Coord::EvenX;
                if (local == Coord::LocalY && base == Coord::BaseY) coord = Coord::EvenY;
            }
            return true;
        }
        // Keep float min/max on Direct's integer ranking path, including
        // ties, subnormals and NaNs. No float scaling or output modifiers.
        if (volume_filter) {
            switch (op) {
            case 2: case 4: case 193: case 256: case 259: case 264: case 273: case 274:
            case 287: case 293: case 321: case 349: case 385: case 398: case 426:
                uses_vector_helpers = true;
                break;
            default: return false;
            }
        } else if (reduction) {
            switch (op) {
            case 8: case 130: case 136: case 195: case 256: case 259: case 261:
            case 264: case 280: case 283: case 287: case 288: case 289: case 293:
            case 321: case 328: case 349: case 385: case 389: case 426:
                uses_vector_helpers = true;
                break;
            default: return false;
            }
        } else if (op == 271 || op == 272) {
            if (ins.format != Format::Vop2 || (ins.lo & 511u) < 256u) return false;
            uses_vector_helpers = true;
        } else if (op == 337 || op == 340) {
            if (ins.format != Format::Vop3 || (ins.lo & 0xf00u) || (ins.hi >> 27)) return false;
            uses_vector_helpers = true;
        } else if (op == 287 || op == 321 || op == 426) {
            // V_MAC_F32, V_MAD_F32 and V_RCP_F32 with the observed
            // round-to-nearest, flush-to-zero compute ABI. Direct's dvMad
            // disables contraction. Admit no output modifiers or scaling.
            if (!linear_depth || !inputs.source || inputs.image ||
                (op == 287 && ins.format != Format::Vop2) ||
                (op == 321 && (ins.format != Format::Vop3 || (ins.lo & 0xf00u) || (ins.hi >> 27))) ||
                (op == 426 && ins.format != Format::Vop1)) return false;
            inputs.source->require_depth_layout = true;
            uses_vector_helpers = true;
        } else if (filtered_mips && ((ins.format == Format::Vop1 && op == 390) ||
                   (ins.format == Format::Vop2 && (op == 259 || op == 264 || op == 278)))) {
            uses_vector_helpers = true;
        } else if (record_math && ((ins.format == Format::Vop1 && (op == 390 || op == 391)) ||
                                   (ins.format == Format::Vop2 && op == 264))) {
            uses_vector_helpers = true;
        } else if (op >= 128 && op <= 135) {
            uses_vector_helpers = true; // signed integer comparisons need dvI
        } else if (!(op == 385 || op == 290 || op == 293 || op == 349 ||
                     (records && (op == 256 || op == 296 || op == 363)) ||
                     (op >= 281 && op <= 285) || (op >= 192 && op <= 199) ||
                     (op >= 208 && op <= 215))) return false;
        const auto d = direct::DecodeVector(ins);
        if (!d || d->form != direct::VectorForm::Normal) return false;
        std::array<Text, 3> args;
        for (U j = 0; j < d->count; ++j) args[j] = Source(d->src[j], ins.hi);
        Text predicate;
        if (d->mask_src != 0xffff) {
            if ((!reduction && !volume_filter && !records) || d->mask_src >= kScalarCount || (d->mask_src & 1) ||
                !predicates[d->mask_src / 2]) return false;
            predicate = masks[predicates[d->mask_src / 2]].expr;
        }
        auto out = direct::EmitVector(ins, args, predicate);
        if (out.value.empty() && out.mask.empty()) return false;
        if (!out.value.empty()) {
            // Keep the exact uniform level only through unmodified moves
            // and the unsigned SAD(-1, 0, level) decrement idiom.
            UniformMip mip{};
            if (linear_depth && ins.format == Format::Vop1 && op == 385) {
                const U src = d->src[0];
                if (Register(src)) {
                    mip.word = scalar[src].word;
                } else if (src >= 256 && src < 512 && Within(vector[src - 256].mip_scope)) {
                    mip = vector[src - 256].mip;
                }
            } else if (linear_depth && ins.format == Format::Vop3 && op == 349 && !(ins.lo & 0xf00u) &&
                       !(ins.hi >> 27) && d->src[0] == 193 && d->src[1] == 128 &&
                       Register(d->src[2])) {
                mip = {scalar[d->src[2]].word, true};
            }
            const bool coordinate = filtered_mips && active == 1 && ins.format == Format::Vop1 &&
                (op == 390 || (op == 385 && d->src[0] >= 256 && d->src[0] < 512 &&
                               vector[d->src[0] - 256].integer_coordinate));
            Coord coord = Coord::Unknown;
            if (filtered_mips && active == 1) {
                if (ins.format == Format::Vop1 && op == 385 && d->src[0] >= 256 && d->src[0] < 512)
                    coord = vector[d->src[0] - 256].coord;
                if (ins.format == Format::Vop2 && d->src[0] == 129 && d->src[1] >= 256 && d->src[1] < 512) {
                    const auto src = vector[d->src[1] - 256].coord;
                    if (op == 290) { // V_BCNT_U32_B32(1, even) adds one
                        if (src == Coord::EvenX) coord = Coord::OddX;
                        if (src == Coord::EvenY) coord = Coord::OddY;
                    } else if (op == 278) { // V_LSHRREV_B32(1, even)
                        if (src == Coord::EvenX) coord = Coord::GlobalX;
                        if (src == Coord::EvenY) coord = Coord::GlobalY;
                    }
                }
            }
            if (depth_coverage && active == 1 && Register(d->src[0])) {
                const auto base = scalar[d->src[0]].coord;
                if (ins.format == Format::Vop2 && op == 293 && base == Coord::BaseX &&
                    d->src[1] == 256 && vector[0].coord == Coord::LocalX) coord = Coord::GlobalX;
                if (ins.format == Format::Vop3 && op == 349 && !(ins.lo & 0xf00u) && !(ins.hi >> 27) &&
                    base == Coord::BaseY && d->src[1] == 128 &&
                    d->src[2] == 257 && vector[1].coord == Coord::LocalY) coord = Coord::GlobalY;
            }
            PutVector(d->dst - 256u, out.value);
            auto& dst = vector[d->dst - 256u];
            dst.integer_coordinate = coordinate;
            dst.coord = coord;
            if (op == 385 && out.value == "0u") dst.zero_scope = active;
            if (mip.word >= kUserWords && mip.word < inputs.count) {
                dst.mip = mip;
                dst.mip_scope = active;
            }
        }
        if (!out.mask.empty()) {
            const auto m = Narrow(active, out.mask);
            if (depth_coverage && active == 1 && op == 129 && Register(d->src[0]) &&
                (ins.format == Format::Vopc || (ins.format == Format::Vop3 &&
                 !(ins.lo & 0xf00u) && !(ins.hi >> 27)))) {
                const U bound = scalar[d->src[0]].word;
                if (bound >= kUserWords && bound < inputs.count) {
                    if (d->src[1] == 256 && vector[0].coord == Coord::GlobalX) masks[m].outside_x = bound;
                    if (d->src[1] == 257 && vector[1].coord == Coord::GlobalY) masks[m].outside_y = bound;
                }
            }
            PutMask(d->mask_dst, m);
            if (d->writes_exec) active = m;
        }
        return true;
    }

    std::optional<U> Descriptor(U base) {
        if (base > 100) return {};
        const U offset = scalar[base].word;
        if (offset == kInvalid || offset + 4 > inputs.count ||
            (inputs.auxiliary.length && offset < inputs.auxiliary.start && offset + 4 > inputs.auxiliary.start)) return {};
        for (U j = 1; j < 4; ++j) if (scalar[base + j].word != offset + j) return {};
        auto& buffers = inputs.buffers;
        for (U i = 0; i < buffers.size(); ++i) if (buffers[i].offset == offset) return i;
        if (buffers.size() >= 8) return {};
        // A structured SMRD load aligns the SGPR tuple, not necessarily
        // its source in the table. The four provenance checks above are
        // the proof that this is a complete, unmodified V#.
        const bool tuple = !(offset & 3u) || (records && offset >= kUserWords);
        buffers.push_back({.offset = offset, .stride = 0, .control = 0,
                           .liverpool = liverpool && tuple});
        return static_cast<U>(buffers.size() - 1);
    }

    bool ScalarLoad(const Instruction& ins) {
        const U dst = (ins.lo >> 15) & 127, base = ((ins.lo >> 9) & 63) * 2, offset = ins.lo & 255;
        if (!(ins.lo & 256) || base >= 104 || ins.opcode > (reduction ? 12 : 9) ||
            (ins.opcode > 4 && ins.opcode < 8)) return false;
        const U count = 1u << (ins.opcode & 7u);
        if (dst + count > 104 || (dst % std::min(count, 4u))) return false;
        if (ins.opcode <= 4) {
            const U root = scalar[base].word;
            if (root >= kUserWords - 1 || scalar[base + 1].word != root + 1) return false;
            const auto start = inputs.LoadOffset(root, offset, count, records);
            if (!start) return false;
            for (U j = 0; j < count; ++j) PutScalar(dst + j, Input(*start + j));
            return true;
        }
        const auto index = Descriptor(base);
        if (!index) return false;
        auto& b = inputs.buffers[*index];
        b.minimum = std::max(b.minimum, (offset + count) * 4u);
        const auto slot = std::to_string(*index + 1);
        for (U j = 0; j < count; ++j) {
            const auto expr = "b" + slot + "[" + Number(offset + j) + "]";
            PutScalar(dst + j, {Declare(expr)});
        }
        return true;
    }

    // Linear IDXEN records only. The table stride is specialized and checked
    // again on every bind. Prove the whole vector fits in one record before
    // encoding; bound the index before multiplying to avoid wraparound.
    bool RecordOp(U idx, U index, U data, U imm, U width, bool store) {
        if ((imm & 3u) || data + width > vector.size()) return false;
        const auto pos = Source(256 + index);
        if (pos.empty()) return false;
        const auto slot = std::to_string(idx + 1);
        const auto stride = "stride" + slot;
        const auto valid = Declare(masks[active].expr + " && " + pos +
                                   " < (bytes[" + slot + "] >> 2u) / " + stride, true);
        record_end[idx] = std::max(record_end[idx], imm + width * 4);
        track_stores = false;
        if (store) {
            inputs.buffers[idx].writable = true;
            body += "    if (" + valid + ") {\n";
        }
        for (U j = 0; j < width; ++j) {
            const auto element = "b" + slot + "[" + pos + " * " + stride + " + " + Number(imm / 4 + j) + "]";
            if (store) {
                const auto value = Source(256 + data + j);
                if (value.empty()) return false;
                body += "        " + element + " = " + value + ";\n";
            } else {
                PutVector(data + j, "(" + valid + " ? " + element + " : 0u)");
            }
        }
        if (store) body += "    }\n";
        return true;
    }

    bool BufferOp(const Instruction& ins) {
        const bool formatted = ins.opcode == 0 || ins.opcode == 4;
        const bool store = ins.opcode == 4 || (ins.opcode >= 28 && ins.opcode <= 31);
        if ((!store && !formatted && (ins.opcode < 12 || ins.opcode > 15)) ||
            (ins.lo & 0x0203c000u) || (ins.hi & 0x00e00000u) || ins.hi >> 24 != 128) return false;
        const U mode = (ins.lo >> 12) & 3, imm = ins.lo & 4095;
        const U data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        const bool record = records && mode == 2 && !formatted;
        if ((!record && ((mode == 2 && imm) || (ins.opcode & 3u))) ||
            mode == 3 || (formatted && mode != 2)) return false;
        const auto idx = Descriptor(((ins.hi >> 16) & 31) * 4);
        if (!idx) return false;
        inputs.buffers[*idx].vector_access = true;
        if (record) {
            constexpr std::array<U, 4> lanes{1, 2, 4, 3};
            return RecordOp(*idx, addr, data, imm, lanes[ins.opcode & 3u], store);
        }
        if (formatted) typed.set(*idx);
        if (mode == 2) indexed.set(*idx);
        else raw.set(*idx);
        const Text slot = std::to_string(*idx + 1);
        const Text size = "(bytes[" + slot + "] >> 2u)";
        Text pos = mode ? Source(256 + addr) : "0u";
        if (pos.empty()) return false;
        Text valid = masks[active].expr;
        if (mode != 2) {
            if (imm) valid += " && " + pos + " <= " + Number(~imm);
            pos = Declare("(" + pos + " + " + Number(imm) + ") >> 2u");
        }
        valid += " && " + pos + " < " + size;
        const Text element = "b" + slot + "[" + pos + "]";
        if (!store || !formatted) track_stores = false;
        if (store) {
            const auto value = Source(256 + data);
            if (value.empty()) return false;
            inputs.buffers[*idx].writable = true;
            body += "    if (" + valid + ") { " + element + " = " + value + ";";
            if (track_stores) stores.push_back({body.size(), *idx, pos});
            body += " }\n";
        } else {
            PutVector(data, "(" + valid + " ? " + element + " : 0u)");
        }
        return true;
    }

    bool ReductionSwizzle(const direct::Program& p, U start) {
        // DS_SWIZZLE bit mode identity AND, zero OR, XOR by one then
        // eight. With an 8x8 group this exchanges adjacent columns, then
        // rows. Each group models a full 64-lane wave in guest row order,
        // independent of the host SIMD width. Inactive source lanes read
        // as zero. Barriers must execute on every lane, including padding.
        const U step = swizzles ? 8 : 1;
        if (swizzles >= 8 || !inputs.source || p.instructions.size() - start < 4) return false;
        Text values;
        std::array<U, 4> destinations{};
        std::bitset<256> written;
        for (U j = 0; j < 4; ++j) {
            const auto& ins = p.instructions[start + j];
            const auto& flow = p.control[start + j];
            if (flow.action != direct::FlowAction::Execute || (j && flow.close) ||
                ins.format != Format::Ds || ins.opcode != 53 ||
                (ins.lo & 0x3ffffu) != (31u | (step << 10)) || (ins.hi & 0xffff00u)) return false;
            const U source = ins.hi & 255u, dst = ins.hi >> 24;
            if (written[source] || written[dst]) return false;
            const auto value = Source(256 + source);
            if (value.empty()) return false;
            if (j) values += ", ";
            values += value;
            destinations[j] = dst;
            written.set(dst);
        }
        const Text tap = "tap" + std::to_string(swizzles);
        body += "    threadgroup uint4 " + tap + "[64];\n";
        body += "    " + tap + "[lane] = " + masks[active].expr + " ? uint4(" + values + ") : uint4(0);\n";
        body += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        for (U j = 0; j < 4; ++j)
            PutVector(destinations[j], tap + "[lane ^ " + Number(step) + "][" + Number(j) + "]");
        swizzles += 4;
        return true;
    }

    bool VolumeImage(const Instruction& ins) {
        const bool store = ins.opcode == 8;
        const U base = ((ins.hi >> 16) & 31u) * 4, data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        const U offset = kUserWords + (store ? 0u : 8u);
        if (base > 96 || data > 253 || addr > 253 || inputs.image) return false;
        for (U j = 0; j < 8; ++j) if (scalar[base+j].word != offset+j) return false;
        Text xyz, rgb;
        for (U j = 0; j < 3; ++j) {
            const auto coord = Source(256 + addr + j);
            if (coord.empty()) return false;
            if (j) xyz += ", ";
            xyz += coord;
            if (store) {
                const auto value = Source(256 + data + j);
                if (value.empty()) return false;
                rgb += value + ", ";
            }
        }
        const Text point = "point" + std::to_string(temp++);
        const Text tex = store ? "dst" : "src";
        const Text valid = masks[active].expr + " && all(" + point + " < uint3(" + tex +
            ".get_width(), " + tex + ".get_height(), " + tex + ".get_depth()))";
        body += "    const uint3 " + point + " = uint3(" + xyz + ");\n";
        if (store) {
            inputs.image = {offset, TextureFormat::Rg11b10Float, ImageOp::Volume};
            body += "    if (" + valid + ") dst.write(csFilteredPixel(as_type<float4>(uint4(" +
                    rgb + "0u))), " + point + ");\n";
        } else {
            inputs.source = {offset, TextureFormat::Rg11b10Float, ImageOp::Volume};
            const Text pixel = "voxel" + std::to_string(temp++);
            body += "    const uint4 " + pixel + " = " + valid + " ? as_type<uint4>(src.read(" +
                    point + ")) : uint4(0u);\n";
            for (U j = 0; j < 3; ++j) PutVector(data+j, pixel + "[" + Number(j) + "]");
        }
        return true;
    }

    bool ReductionImage(const Instruction& ins) {
        const bool sample = ins.opcode == 39;
        if ((!sample && ins.opcode != 8) || ins.lo != (0xf0000f00u | (U(ins.opcode) << 18)) ||
            ins.hi >> (sample ? 26 : 21)) return false;
        const U base = ((ins.hi >> 16) & 31) * 4, data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        if (base > 96 || data > 252 || addr > 254) return false;
        const U offset = sample ? 0 : kUserWords;
        for (U j = 0; j < 8; ++j) if (scalar[base + j].word != offset + j) return false;
        const auto x = Source(256 + addr), y = Source(257 + addr);
        if (x.empty() || y.empty()) return false;
        const Text xy = "uint2(" + x + ", " + y + ")";
        if (sample) {
            const U sampler = ((ins.hi >> 21) & 31) * 4;
            if (inputs.source || sampler > 100 || stores_at_reduction != 1) return false;
            for (U j = 0; j < 4; ++j) if (scalar[sampler + j].word != 8 + j) return false;
            inputs.source = {offset, TextureFormat::Rg11b10Float, ImageOp::Reduction};
            body += "    const uint lane = lid.x + lid.y * 8u;\n";
            body += "    constexpr sampler reduction(coord::pixel, filter::linear, address::clamp_to_edge);\n";
            body += "    const uint4 payload = " + masks[active].expr +
                    " ? as_type<uint4>(src.sample(reduction, as_type<float2>(" + xy + "))) : uint4(0);\n";
            for (U j = 0; j < 4; ++j) PutVector(data + j, "payload[" + Number(j) + "]");
            return true;
        }
        if (++stores_at_reduction > 2) return false;
        inputs.image = {offset, TextureFormat::Rg11b10Float, ImageOp::Reduction};
        Text pixel;
        for (U j = 0; j < 4; ++j) {
            const auto value = Source(256 + data + j);
            if (value.empty()) return false;
            if (j) pixel += ", ";
            pixel += value;
        }
        body += "    if (" + masks[active].expr + " && " + x + " < dst.get_width() && " + y +
                " < dst.get_height()) dst.write(csFilteredPixel(as_type<float4>(uint4(" + pixel + "))), " + xy + ");\n";
        return true;
    }

    bool FilterImage(const Instruction& ins) {
        const bool sample = ins.opcode == 39; // IMAGE_SAMPLE_LZ
        if ((!sample && ins.opcode != 8) || active != 1 ||
            ins.lo != (0xf0000f00u | (U(ins.opcode) << 18)) || ins.hi >> (sample ? 26 : 21)) return false;
        const U base = ((ins.hi >> 16) & 31) * 4, data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        if (base > 96 || data > 252 || addr > 254) return false;
        const U offset = scalar[base].word;
        if (offset < kUserWords || offset == kInvalid || offset + 8 > inputs.count) return false;
        for (U j = 1; j < 8; ++j) if (scalar[base + j].word != offset + j) return false;
        const auto x = Source(256 + addr), y = Source(257 + addr);
        if (x.empty() || y.empty()) return false;
        const Image img{.offset = offset, .op = ImageOp::Filter};
        if (sample) {
            // Unnormalized, linear XY, zero border in both axes, no mip
            // filtering, bias, anisotropy, depth test or sampler reduction.
            constexpr std::array<U, 4> pixel_linear{0x8036, 0xfff000, 0x2500000, 0};
            const U sampler = ((ins.hi >> 21) & 31) * 4;
            if (sampler > 100 || !vector[addr].integer_coordinate ||
                !vector[addr + 1].integer_coordinate) return false;
            for (U j = 0; j < 4; ++j) if (scalar[sampler + j].literal != pixel_linear[j]) return false;
            if (inputs.source && inputs.source->offset != offset) return false;
            inputs.source = img;
            const auto name = "rgba" + std::to_string(temp++);
            body += "    const uint4 " + name + " = csBilinear(src, "
                    "as_type<float2>(uint2(" + x + ", " + y + ")));\n";
            for (U i = 0; i < 4; ++i) PutVector(data + i, name + "[" + Number(i) + "]");
            return true;
        }
        if (!inputs.source) return false;
        if (!inputs.image) inputs.image = img;
        const bool first = offset == inputs.image->offset;
        if (!first) {
            if (inputs.second && inputs.second->offset != offset) return false;
            inputs.second = img;
        }
        Text value;
        for (U i = 0; i < 4; ++i) {
            const auto word = Source(256 + data + i);
            if (word.empty()) return false;
            if (i) value += ", ";
            value += word;
        }
        const auto cx = vector[addr].coord, cy = vector[addr + 1].coord;
        if (first && (cx == Coord::EvenX || cx == Coord::OddX) &&
            (cy == Coord::EvenY || cy == Coord::OddY)) {
            filter_quadrants |= 1u << ((cx == Coord::OddX) + 2u * (cy == Coord::OddY));
        }
        if (!first && cx == Coord::GlobalX && cy == Coord::GlobalY) filter_second_full = true;
        const Text dst = first ? "dst" : "dst2";
        body += "    if (" + x + " < " + dst + ".get_width() && " + y +
                " < " + dst + ".get_height()) " + dst + ".write(csFilteredPixel(as_type<float4>(uint4(" +
                value + "))), uint2(" + x + ", " + y + "));\n";
        return true;
    }

    bool ImageClear(const Instruction& ins) {
        // IMAGE_STORE with all four data lanes statically zero. The only
        // permitted companion resources are read-only scalar constants.
        if (inputs.image || (ins.lo & ~0x1000u) != 0xf0200f00u || ins.hi >> 21) return false;
        const U base = ((ins.hi >> 16) & 31) * 4, data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        if (base > 96 || data > 252 || addr > 254) return false;
        const U offset = scalar[base].word;
        if (offset == kInvalid || offset + 8 > kUserWords) return false;
        for (U i = 1; i < 8; ++i) if (scalar[base + i].word != offset + i) return false;
        Text value;
        for (U i = 0; i < 4; ++i) {
            if (!Within(vector[data + i].zero_scope)) return false;
            if (i) value += ", ";
            value += vector[data + i].expr;
        }
        const Text x = Source(256 + addr), y = Source(257 + addr);
        if (x.empty() || y.empty()) return false;
        inputs.image = Image{offset};
        body += "    if (" + masks[active].expr + " && " + x + " < dst.get_width() && " + y +
                " < dst.get_height()) dst.write(as_type<Pixel>(uint4(" + value + ")), uint2(" +
                x + ", " + y + "));\n";
        return true;
    }

    // Accept a single floating-point channel. The guest's integer coordinates
    // select a texel directly. Bound the mip first, before querying its size.
    bool DepthImage(const Instruction& ins) {
        const bool store = ins.opcode == 9;
        const bool mip = ins.opcode != 0;
        if ((!store && ins.opcode != 0 && ins.opcode != 1) || inputs.image ||
            ins.lo != (0xf0000100u | (U(ins.opcode) << 18)) || ins.hi >> 21) return false;
        const U base = ((ins.hi >> 16) & 31) * 4, data = (ins.hi >> 8) & 255, addr = ins.hi & 255;
        if (base > 96 || addr > (mip ? 253u : 254u)) return false;
        const U offset = scalar[base].word;
        if (offset == kInvalid || offset + 8 > inputs.count) return false;
        for (U i = 1; i < 8; ++i) if (scalar[base + i].word != offset + i) return false;
        const Text x = Source(256 + addr), y = Source(257 + addr);
        Text level = mip ? Source(258 + addr) : "0u";
        if (x.empty() || y.empty() || level.empty()) return false;
        Image img{offset, TextureFormat::R32Float, ImageOp::Depth};
        // Only the previous-level read and current-level write can be
        // narrowed. The register proof must cover all active lanes here.
        if (mip && Within(vector[addr + 2].mip_scope) && vector[addr + 2].mip.previous == !store) {
            img.mip = vector[addr + 2].mip;
            level = "0u"; // the SRT will bind precisely this mip
        }
        const Text name = store ? "dst" : "src";
        const Text valid = masks[active].expr + " && " + level + " < " + name +
            ".get_num_mip_levels() && " + x + " < " + name + ".get_width(" + level +
            ") && " + y + " < " + name + ".get_height(" + level + ")";
        const Text coord = "uint2(" + x + ", " + y + "), " + level;
        if (store) {
            const auto value = Source(256 + data);
            if (value.empty() || !inputs.source) return false;
            inputs.image = img;
            if (depth_coverage && addr == 0 && vector[0].coord == Coord::GlobalX &&
                vector[1].coord == Coord::GlobalY) rectangle = masks[active].rectangle;
            body += "    if (" + valid + ") dst.write(Pixel(as_type<float>(" + value +
                    "), 0.0f, 0.0f, 0.0f), " + coord + ");\n";
        } else {
            if (inputs.source && (inputs.source->offset != offset || inputs.source->mip != img.mip)) return false;
            if (!inputs.source) inputs.source = img;
            PutVector(data, "(" + valid + " ? as_type<uint>(src.read(" + coord + ").x) : 0u)");
        }
        return true;
    }

    bool CompareScalar(const Instruction& ins) {
        const U a = ins.lo & 255, b = (ins.lo >> 8) & 255;
        // S_CMP_LG_I32 0, sN and S_BITCMP1_B32 sN, constant.
        if ((ins.opcode == 1 || (records && ins.opcode == 7)) && a == 128 && Register(b)) {
            next_branch = Condition{scalar[b].word, ~0u};
        } else if (ins.opcode == 13 && Register(a) && b >= 128 && b < 160) {
            next_branch = Condition{scalar[a].word, 1u << (b - 128)};
        } else return false;
        return next_branch->offset >= kUserWords && next_branch->offset < inputs.count;
    }

    bool Step(const Instruction& ins, const direct::Control& step, bool last,
              const MetalShaderInputReader& read) {
        using Branch = Region::Branch;
        using Action = direct::FlowAction;
        // Keep the original table word across instructions that cannot
        // change SCC. Recheck specialized branches on every hit and bind.
        if (next_branch) {
            if (records && !step.close && step.action == Action::Execute) {
                if (ins.format == Format::Smrd) return ScalarLoad(ins);
                if (ins.format == Format::Sopp && ins.opcode == 12) return true;
                if (ins.format == Format::Vop2 && (ins.opcode == 37 || ins.opcode == 38)) return Vector(ins);
                // S_CSELECT_B64 VCC, EXEC, 0 consumes SCC dynamically.
                if (ins.format == Format::Sop2 && ins.opcode == 11 && ((ins.lo >> 16) & 127u) == kVcc &&
                    (ins.lo & 0xffffu) == ((128u << 8) | kExec)) {
                    uses_words = true;
                    PutMask(kVcc, Narrow(active, "(" + Input(next_branch->offset).expr + " & " +
                                                 Number(next_branch->mask) + ") != 0u"));
                    next_branch.reset();
                    return true;
                }
            }
            if (ins.format != Format::Sopp || ins.opcode != 4 || step.close ||
                step.action != Action::SkipIf || inputs.guards.size() >= 4) return false;
            if (!ReadInputs(read)) return false;
            const bool take = next_branch->Evaluate(snapshot);
            inputs.guards.emplace_back(*next_branch, take);
            next_branch.reset();
            regions.push_back({active, {}, take ? Branch::Taken : Branch::Skipped});
            return true;
        }
        if (step.action == Action::Else) {
            if (regions.empty()) return false;
            auto& branch = regions.back().branch;
            if (branch == Branch::Dead) return true;
            if (branch == Branch::Exec) return false;
            branch = branch == Branch::Taken ? Branch::Skipped : Branch::Taken;
            return true;
        }
        if (!regions.empty() && regions.back().Skipped()) {
            if (step.action == Action::SkipIf) regions.push_back({active, {}, Branch::Dead});
            return true;
        }
        switch (ins.format) {
        case Format::Sopp:
            if (ins.opcode == 1) return last && ins.lo == 0xbf810000u;
            if (ins.opcode == 0 || ins.opcode == 12) return true;
            if (ins.opcode != 8 || step.action != direct::FlowAction::SkipIf) return false;
            regions.push_back({active});
            return true;
        case Format::Sopc: return CompareScalar(ins);
        case Format::Sopk: case Format::Sop1: case Format::Sop2: return Scalar(ins);
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: return Vector(ins);
        case Format::Smrd: return ScalarLoad(ins);
        case Format::Mubuf: return BufferOp(ins);
        case Format::Mimg:
            if (volume_filter) return VolumeImage(ins);
            if (reduction) return ReductionImage(ins);
            if (filtered_mips) return FilterImage(ins);
            return ins.opcode == 8 ? ImageClear(ins) : DepthImage(ins);
        default: return false;
        }
    }
};

#include "metal_direct_compute_generic.inc"

} // namespace

// Called once per declined kernel, within the existing compute probe cap.
// Do not materialize a resource for diagnostics or print guest table words.
void ProbeMetalDirectReduction(const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
                               const GuestMemoryMap& memory, const std::function<bool(GuestMemoryRange)>& readable) {
    static const bool enabled = [] {
        const char* option = std::getenv("ARMGT_DIRECT_PASS_STATS");
        return option && std::string_view(option) == "1";
    }();
    if (!enabled) return;
    metal::ProbeDirectCubeImages(dispatch, shader, memory, readable);
    metal::ProbeDirectTreeBuffers(dispatch, shader, memory, readable);
    const auto& regs = dispatch.user_data;
    if (dispatch.workgroup_size == std::array<U, 3>{8, 8, 4} && dispatch.pgm_rsrc1 == 0x2c0106u &&
        dispatch.pgm_rsrc2 == 0x41004u && shader.code.size() == 269 &&
        dispatch.group_count == std::array<U, 3>{1, 1, 1}) {
        std::array<std::array<U, 8>, 7> table{};
        const auto address = regs[0] | (std::uint64_t{regs[1]} << 32);
        const bool ready = address && !(address & 3u) && address <= (1ull << 40) - sizeof(table) &&
            memory.HasUniqueBacking({address, sizeof(table)}) && readable && readable({address, sizeof(table)}) &&
            memory.VisitCpuSubresource(address, sizeof(table), [](void* out, std::span<const std::byte> bytes) noexcept {
                std::memcpy(out, bytes.data(), bytes.size());
            }, table.data());
        if (!ready) {
            std::fprintf(stderr, "[armgt-direct-mip-tail] table_ready=0\n");
            return;
        }
        const auto& src = table.back();
        for (U i = 0; i != table.size(); ++i) {
            const auto& t = table[i];
            const bool same_view = t[0] == src[0] && t[1] == src[1] && t[2] == src[2] &&
                !((t[3] ^ src[3]) & ~0xff000u) && t[4] == src[4] && t[5] == src[5] &&
                t[6] == src[6] && t[7] == src[7];
            std::fprintf(stderr, "[armgt-direct-mip-tail] image=%u size=%ux%u data=%u number=%u layout=%u "
                         "kind=%u levels=%u/%u channels=%u/%u/%u/%u shares_source=%u pitch_field=%u "
                         "padded=%u min_lod=%u planar=%u compressed=%u same_view=%u\n",
                         i, (t[2] & 16383u) + 1, ((t[2] >> 14) & 16383u) + 1, (t[1] >> 20) & 63u,
                         (t[1] >> 26) & 15u, (t[3] >> 20) & 31u, t[3] >> 28, (t[3] >> 12) & 15u,
                         (t[3] >> 16) & 15u, t[3] & 7u, (t[3] >> 3) & 7u, (t[3] >> 6) & 7u,
                         (t[3] >> 9) & 7u, unsigned(t[0] == src[0] && !((t[1] ^ src[1]) & 255u)),
                         (t[4] >> 13) & 16383u, (t[3] >> 25) & 1u, (t[1] >> 8) & 4095u,
                         unsigned(!(t[4] & 8191u) && !(t[5] & 0x3ffffffu)),
                         unsigned(bool(t[6] & 0x01e00000u)), unsigned(same_view));
        }
        return;
    }
    if (dispatch.workgroup_size != std::array<U, 3>{8, 8, 1} || dispatch.pgm_rsrc2 != 0x99cu ||
        !((dispatch.pgm_rsrc1 == 0x2c0142u && shader.code.size() == 188) ||
          (dispatch.pgm_rsrc1 == 0x2c0102u && shader.code.size() == 176))) return;
    if ((regs[3] >> 28) != 9 || (regs[3] & 0xfff) != 0x3ac || ((regs[1] >> 20) & 0x3ff) != 454) return;
    std::array<U, 8> target{};
    const auto address = regs[12] | (std::uint64_t{regs[13]} << 32);
    const bool ready = address && !(address & 3u) && address <= (1ull << 40) - sizeof(target) &&
        memory.HasUniqueBacking({address, sizeof(target)}) && readable && readable({address, sizeof(target)}) &&
        memory.VisitCpuSubresource(address, sizeof(target), [](void* out, std::span<const std::byte> bytes) noexcept {
            std::memcpy(out, bytes.data(), bytes.size());
        }, target.data());
    const U s = regs[8], t = regs[9], f = regs[10], b = regs[11];
    std::fprintf(stderr, "[armgt-direct-reduction] words=%zu source=%ux%u target_ready=%u target=%ux%u "
                 "data=%u number=%u layout=%u kind=%u levels=%u/%u channels=%u/%u/%u/%u "
                 "clamp=%u/%u/%u pixel=%u min_mag=%u/%u mip=%u z=%u border=%u default_lod=%u other=%u\n",
                 shader.code.size(), (regs[2] & 16383u) + 1, ((regs[2] >> 14) & 16383u) + 1, unsigned(ready),
                 (target[2] & 16383u) + ready, ((target[2] >> 14) & 16383u) + ready, (target[1] >> 20) & 63u,
                 (target[1] >> 26) & 15u, (target[3] >> 20) & 31u, target[3] >> 28, (target[3] >> 12) & 15u,
                 (target[3] >> 16) & 15u, target[3] & 7u, (target[3] >> 3) & 7u, (target[3] >> 6) & 7u,
                 (target[3] >> 9) & 7u, s & 7u, (s >> 3) & 7u, (s >> 6) & 7u, (s >> 15) & 1u,
                 (f >> 22) & 3u, (f >> 20) & 3u, (f >> 26) & 3u, (f >> 24) & 3u, b >> 30,
                 unsigned(t == 0xfff000u), unsigned((s & ~0x81ffu) || (f & ~0xff00000u) || (b & 0x3fffffffu)));
}

MetalDirectComputeOptions MetalDirectComputeEnvironment() {
    static const auto options = [] {
        const auto enabled = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::string_view(value) == "1";
        };
        const char* mode = std::getenv("ARMGT_METAL_MATH_MODE");
        return MetalDirectComputeOptions{
            .record_math = !mode || std::string_view(mode) != "relaxed",
            .store_coverage = enabled("ARMGT_DIRECT_COMPUTE_COVERAGE"),
            .linear_depth = enabled("ARMGT_DIRECT_COMPUTE_DEPTH") &&
                            (!mode || std::string_view(mode) != "relaxed"),
            .filtered_mips = enabled("ARMGT_DIRECT_COMPUTE_FILTER") &&
                             (!mode || std::string_view(mode) != "relaxed"),
            .wave_reduction = enabled("ARMGT_DIRECT_COMPUTE_REDUCTION") &&
                              (!mode || std::string_view(mode) != "relaxed"),
            .depth_coverage = enabled("ARMGT_DIRECT_COMPUTE_DEPTH_COVERAGE"),
            .mip_tail = enabled("ARMGT_DIRECT_COMPUTE_MIP_TAIL") &&
                        (!mode || std::string_view(mode) != "relaxed"),
            .cube_copy = enabled("ARMGT_DIRECT_COMPUTE_CUBE_COPY") &&
                         (!mode || std::string_view(mode) != "relaxed"),
            .cube_filter = enabled("ARMGT_DIRECT_COMPUTE_CUBE_FILTER") && MetalDirectCubeArraysEnabled() &&
                           (!mode || std::string_view(mode) != "relaxed"),
            .cube_convolve = enabled("ARMGT_DIRECT_COMPUTE_CUBE_CONVOLVE") && MetalDirectCubeArraysEnabled() &&
                             (!mode || std::string_view(mode) != "relaxed"),
            .sky = enabled("ARMGT_DIRECT_COMPUTE_SKY") && MetalDirectCubeArraysEnabled() &&
                   (!mode || std::string_view(mode) != "relaxed"),
            .volume_filter = enabled("ARMGT_DIRECT_VOLUME_FILTER") &&
                             (!mode || std::string_view(mode) != "relaxed"),
            .volume_seed = enabled("ARMGT_DIRECT_VOLUME_SEED") &&
                           (!mode || std::string_view(mode) != "relaxed"),
            .volume_light = enabled("ARMGT_DIRECT_VOLUME_LIGHT") &&
                            (!mode || std::string_view(mode) != "relaxed"),
            .visibility = enabled("ARMGT_DIRECT_VISIBILITY") &&
                          (!mode || std::string_view(mode) != "relaxed"),
            .visibility_batches = enabled("ARMGT_DIRECT_VISIBILITY_BATCHES") &&
                                  (!mode || std::string_view(mode) != "relaxed"),
            .color_lut = enabled("ARMGT_DIRECT_COLOR_LUT") && enabled("ARMGT_DIRECT_COMPUTE_VOLUME") &&
                         (!mode || std::string_view(mode) != "relaxed"),
        };
    }();
    return options;
}

namespace {

std::optional<MetalVerifiedComputeProgram> CompileMetalDirectComputeSpecialized(
    const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
    MetalTessellationMslStage& msl, std::string& error, const MetalShaderInputReader& read,
    bool liverpool_raw_buffers, MetalDirectComputeOptions options,
    std::optional<MetalDirectComputeOverwrite>* overwrite);

bool GenericComputeEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_DIRECT_COMPUTE_GENERIC");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

} // namespace

std::optional<MetalVerifiedComputeProgram> CompileMetalDirectCompute(
    const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
    MetalTessellationMslStage& msl, std::string& error, const MetalShaderInputReader& read,
    bool liverpool_raw_buffers, MetalDirectComputeOptions options,
    std::optional<MetalDirectComputeOverwrite>* overwrite) {
    auto result = CompileMetalDirectComputeSpecialized(dispatch, shader, msl, error, read,
                                                       liverpool_raw_buffers, options, overwrite);
    if (result || !GenericComputeEnabled() || !dispatch.shader_address) return result;
    // The specialized emitters declined. Translate the whole kernel with
    // the generic wave-accurate model instead.
    Generic generic(dispatch, liverpool_raw_buffers);
    std::string generic_error;
    if (!generic.Translate(shader.code, read, generic_error)) {
        error += " | generic: " + generic_error;
        return {};
    }
    if (overwrite) *overwrite = generic.Overwrite();
    msl = {};
    MetalVerifiedComputeProgram program{};
    program.workgroup_size = dispatch.workgroup_size;
    program.pgm_rsrc1 = dispatch.pgm_rsrc1;
    program.pgm_rsrc2 = dispatch.pgm_rsrc2;
    program.stage.program.gcn = shader.code;
    program.stage.program.resources1 = dispatch.pgm_rsrc1;
    program.stage.program.resources2 = dispatch.pgm_rsrc2;
    program.stage.program.orb_hash = shader.hash;
    generic.Build(program, msl);
    error.clear();
    if (std::getenv("ARMGT_DIRECT_GENERIC_LOG")) {
        static thread_local std::unordered_map<std::uint64_t, bool> logged_generic;
        const auto key = (shader.hash * 0x9e3779b97f4a7c15ull) ^ msl.shader.source.size();
        if (logged_generic.emplace(key, true).second) {
            std::fprintf(stderr, "[armgt-direct-generic] hash=%llx words=%zu wg=%ux%ux%u msl=%zu\n",
                         static_cast<unsigned long long>(shader.hash), shader.code.size(),
                         dispatch.workgroup_size[0], dispatch.workgroup_size[1], dispatch.workgroup_size[2],
                         msl.shader.source.size());
        }
    }
    return program;
}

namespace {

std::optional<MetalVerifiedComputeProgram> CompileMetalDirectComputeSpecialized(
    const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
    MetalTessellationMslStage& msl, std::string& error, const MetalShaderInputReader& read,
    bool liverpool_raw_buffers, MetalDirectComputeOptions options,
    std::optional<MetalDirectComputeOverwrite>* overwrite) {
    if (overwrite) overwrite->reset();
    msl = {};
    error.clear();
    if (options.mip_tail && dispatch.shader_address && dispatch.pgm_rsrc1 == 0x2c0106u &&
        dispatch.pgm_rsrc2 == 0x41004u && shader.code.size() == 269)
        return metal::mip_tail::Compile(dispatch, shader, msl, read, error, overwrite);
    if (options.sky && shader.code.size() == direct::ReflectionKernel::code_words &&
        metal::reflection::Supports(dispatch))
        return metal::reflection::Compile(dispatch,shader,msl,read,error);
    if (options.wave_reduction && shader.code.size()==57 && dispatch.pgm_rsrc1==0x2c0082u &&
        dispatch.pgm_rsrc2==0x99cu)
        return metal::volume::rows::Compile(dispatch,shader,msl,error,read,overwrite);
    if (options.sky) {
        if (auto kind=metal::volume::blend::KindFor(dispatch,shader.code.size()))
            return metal::volume::blend::Compile(*kind,dispatch,shader,msl,error,read,overwrite);
    }
    if (options.volume_light && shader.code.size() == 630 && metal::volume::scatter::Grid(dispatch))
        return metal::volume::scatter::Compile(dispatch, shader, msl, error, read, overwrite);
    if (options.volume_light && dispatch.shader_address && dispatch.pgm_rsrc1 == 0x2c01cau &&
        dispatch.pgm_rsrc2 == 0x984u && shader.code.size() == 744)
        return metal::volume::CompileLight(dispatch, shader, msl, error, read, overwrite);
    if (options.color_lut && dispatch.pgm_rsrc1 == 0x2c00c4u && dispatch.pgm_rsrc2 == 0x1398u &&
        shader.code.size() == metal::volume::lut::kProgramWords) {
        return metal::volume::lut::Compile(dispatch, shader, msl, error, read, overwrite,
            [liverpool_raw_buffers](std::span<const U,16> regs) {
                const Buffer constants{.offset=8, .stride=(regs[9] >> 16) & 0x3fffu,
                    .control=regs[11], .minimum=metal::volume::lut::kWords * 4,
                    .liverpool=liverpool_raw_buffers};
                const auto resolved = constants.Resolve(regs);
                return resolved ? resolved->address : std::uint64_t{};
            });
    }
    if (options.sky && dispatch.shader_address && dispatch.pgm_rsrc1 == 0x2c024au &&
        dispatch.pgm_rsrc2 == 0xba0u && shader.code.size() == 3295)
        return metal::sky::Compile<true>(dispatch, shader, msl, read, liverpool_raw_buffers, error, overwrite);
    if (options.sky && dispatch.shader_address && dispatch.pgm_rsrc1 == 0x2c0186u &&
        dispatch.pgm_rsrc2 == 0xba0u && shader.code.size() <= 1198)
        return metal::sky::Compile(dispatch, shader, msl, read, liverpool_raw_buffers, error, overwrite);
    if (options.cube_convolve && dispatch.shader_address && (shader.code.size()==907 || shader.code.size()==954) &&
        metal::cube_projection::Supports(dispatch))
        return metal::cube_projection::Compile(dispatch,shader,msl,read,liverpool_raw_buffers,error);
    std::optional<metal::bounds::Pass> raster;
    if (options.visibility_batches && dispatch.pgm_rsrc2==0x886u) {
        if (dispatch.pgm_rsrc1==0x2c0105u && shader.code.size()==351) raster=metal::bounds::Pass::Coarse;
        if (dispatch.pgm_rsrc1==0x2c0106u && shader.code.size()==434) raster=metal::bounds::Pass::Middle;
        if (dispatch.pgm_rsrc1==0x2c0082u && shader.code.size()==126) raster=metal::bounds::Pass::Fine;
    }
    const bool clipped = options.visibility_batches && dispatch.pgm_rsrc1==0x2c00c5u &&
                         dispatch.pgm_rsrc2==0x808au && shader.code.size()==687;
    const bool triangles = options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c00c6u &&
                           dispatch.pgm_rsrc2 == 0x8au && shader.code.size()==863;
    const bool refine = options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0081u &&
                        dispatch.pgm_rsrc2 == 0x86u && shader.code.size() == 343;
    const bool bounds = options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0105u &&
                        dispatch.pgm_rsrc2 == 0x86u && shader.code.size() == 355;
    const bool cull = options.visibility && dispatch.pgm_rsrc1 == 0x2c00cbu &&
                      dispatch.pgm_rsrc2 == 0x88u && shader.code.size() == 903;
    using Pass = metal::instances::Pass;
    Pass pass = Pass::None;
    if (options.visibility_batches && dispatch.shader_address) {
        if (dispatch.pgm_rsrc1 == 0x2c01c9u && dispatch.pgm_rsrc2 == 0x88u && shader.code.size() == 1064)
            pass = Pass::Populate;
        if (dispatch.pgm_rsrc1 == 0x2c0188u && dispatch.pgm_rsrc2 == 0x188u && shader.code.size() == 460)
            pass = Pass::Expand;
        if (dispatch.pgm_rsrc1 == 0x2c0249u && dispatch.pgm_rsrc2 == 0x188u && shader.code.size() == 813)
            pass = Pass::ExpandTextured;
    }
    const bool reset = options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0040u &&
                       dispatch.pgm_rsrc2 == 0x88u && shader.code.size() == 30;
    const bool batch = options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0102u &&
                       dispatch.pgm_rsrc2 == 0x88u && shader.code.size() == 229;
    const bool prefix = options.visibility && dispatch.pgm_rsrc1 == 0x2c0042u &&
                        dispatch.pgm_rsrc2 == 0x84u && shader.code.size() == 103;
    if (!dispatch.shader_address || (!cull && !bounds && !refine && !triangles && !clipped && !raster && pass == Pass::None && shader.code.size() > 256)) {
        error = "Direct compute requires a bounded guest kernel";
        return {};
    }
    auto program = direct::AnalyzeFlow(shader.code);
    if (options.cube_convolve && program && program.loops == 1 && dispatch.pgm_rsrc1 == 0x2c00c5u &&
        dispatch.pgm_rsrc2 == 0xb9cu)
        return metal::cube_convolve::Compile(dispatch, shader, program, msl, read, liverpool_raw_buffers,
                                            error, overwrite);
    if (options.cube_filter && program && program.loops == 1 &&
        dispatch.pgm_rsrc1 == 0x2c0104u && dispatch.pgm_rsrc2 == 0xb88u)
        return metal::cube_filter::Compile(dispatch, shader, program, msl, read, error, overwrite);
    if (options.volume_seed && program && program.loops == 1 && shader.code.size() == 107 &&
        dispatch.pgm_rsrc1 == 0x2c0102u && dispatch.pgm_rsrc2 == 0x988u) {
        return metal::volume::CompileSeed(dispatch, shader, msl, error, read, overwrite);
    }
    // The clipping kernel has a trailing loop body and an early return.
    // Its emitter verifies both backedges and the plane induction itself.
    if (pass == Pass::None && !clipped && (!program || (program.loops && !cull && !prefix && !batch && !refine && !triangles))) {
        error = "Direct compute cannot prove the guest control flow";
        return {};
    }
    if (options.cube_copy && dispatch.pgm_rsrc1 == 0x2c00c2u && dispatch.pgm_rsrc2 == 0xb84u) {
        if (const auto limits = metal::cube_copy::Proof::Limits(program))
            return metal::cube_copy::Compile(dispatch, shader, *limits, msl, read, error, overwrite);
    }
    Kernel kernel(dispatch, liverpool_raw_buffers, options);
    if (options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0084u &&
        dispatch.pgm_rsrc2 == 0x8184u && shader.code.size() == 230) {
        if (!kernel.DepthPyramid(metal::bounds::Pass::BaseDepth, shader.code, read, error)) return {};
    } else if (options.visibility_batches && dispatch.pgm_rsrc1 == 0x2c0042u &&
               dispatch.pgm_rsrc2 == 0x984u && shader.code.size() == 166) {
        if (!kernel.DepthPyramid(metal::bounds::Pass::ReduceDepth, shader.code, read, error)) return {};
    } else if (triangles || clipped) {
        if (!kernel.TriangleBins(shader.code, read, error, clipped)) return {};
    } else if (raster) {
        if (!kernel.Rasterize(*raster, shader.code, read, error)) return {};
    } else if (bounds || refine) {
        if (!kernel.ObjectBounds(shader.code, read, error, refine)) return {};
    } else if (pass != Pass::None) {
        if (!kernel.InstanceKernel({pass}, shader.code, read, error)) return {};
    } else if (batch || reset) {
        if (!kernel.BatchKernel(program, reset, read, error)) return {};
    } else if (cull || prefix) {
        if (!kernel.Visibility(program, cull, read, error)) return {};
    } else if (!kernel.Translate(program, read, error)) return {};
    MetalVerifiedComputeProgram result{};
    result.workgroup_size = dispatch.workgroup_size;
    result.pgm_rsrc1 = dispatch.pgm_rsrc1;
    result.pgm_rsrc2 = dispatch.pgm_rsrc2;
    result.stage.program.gcn = shader.code;
    result.stage.program.resources1 = dispatch.pgm_rsrc1;
    result.stage.program.resources2 = dispatch.pgm_rsrc2;
    result.stage.program.orb_hash = shader.hash;
    kernel.Build(result, msl);
    if (overwrite && pass == Pass::None) *overwrite = kernel.Overwrite(program);
    return result;
}

} // namespace

} // namespace armgt
