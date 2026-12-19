#include <armgt/metal_direct_images.hpp>
#include "metal_direct_cube.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>

namespace armgt {
namespace {

using U = std::uint32_t;
using Format = MetalGuestTextureFormat;
using Type = MetalGuestTextureType;
using Kind = direct::ImageKind;
using Scalar = direct::ImageScalar;
using Inactive = direct::InactiveImage;
using R = direct::ResourceKind;
using Resource = direct::Resource;
using Resolved = direct::ResolvedResource;
using BindingKind = MetalTessellationResourceKind;
using Requirement = MetalDirectImageRequirement;

bool CubePrefixEnabled() noexcept {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_CUBE_PREFIX");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

constexpr bool Cube(Kind kind) { return kind == Kind::Cube || kind == Kind::CubeArray; }

bool SameResource(const Resource& a, const Resource& b) {
    return a.kind == b.kind && a.word_count == b.word_count && a.words == b.words &&
           a.min_bytes == b.min_bytes && a.dynamic == b.dynamic && a.formatted == b.formatted;
}

bool ExactLane(const direct::BindingPlan& plan, U index, const Resource& expected, U slot) {
    if (index >= plan.resources.size()) return false;
    const auto& r = plan.resources[index];
    const U n = expected.kind == R::Image ? 8 : 4;
    if (r.slot != slot || r.flat_dword != direct::BindingDword(index) || r.dummy ||
        r.word_count != n || expected.word_count != n || !SameResource(r.provenance, expected) ||
        std::size_t(r.flat_dword) + n > plan.flat_words.size()) return false;
    for (U w = 0; w < n; ++w) {
        if (plan.flat_words[r.flat_dword + w] != r.words[w]) return false;
        const auto& source = expected.words[w];
        switch (source.source) {
        case direct::WordSource::UserSGPR:
            if (source.value >= 16 || plan.flat_words[source.value] != r.words[w]) return false;
            break;
        case direct::WordSource::RootWord:
            if (source.root_sgpr > 14 || (source.root_sgpr & 1u)) return false;
            break;
        case direct::WordSource::Constant:
            if (source.value != r.words[w]) return false;
            break;
        default: return false;
        }
    }
    return true;
}

// Match only complete, readable descriptors. A missing mapping, stale
// address or unsupported live format is never evidence of an empty image.
bool MatchesInactive(const Resolved& r, Inactive profile) {
    if (r.provenance.kind != R::Image || r.provenance.word_count != 8 || r.word_count != 8 ||
        r.dummy || r.provenance.dynamic || r.provenance.formatted || r.provenance.min_bytes)
        return false;
    // An all-zero T#, any T# whose TYPE lacks bit 3 (types 0-7 are not image
    // resources), and an image T# with base address 0 or DATA_FORMAT 0
    // (invalid) all read as zero. shadGT binds its null image in each case.
    // The live words are still checked again at every draw.
    if (profile == Inactive::EmptyDescriptor) {
        const bool typed = r.words[3] & 0x80000000u;
        const bool no_address = !r.words[0] && !(r.words[1] & 0xffu);
        const bool no_format = !((r.words[1] >> 20) & 63u);
        return !typed || no_address || no_format;
    }
    // NullShaderImage rejects a depth comparison on R8_UNORM. Retain the
    // existing 2D comparison profile. For feedback also require tile 8,
    // min LOD 0 and base/last level 0.
    if ((r.words[1] & 0x3ff00000u) != (1u<<20) || (r.words[3]>>28) != 9u) return false;
    return profile == Inactive::None ||
           (profile == Inactive::R8Feedback && !(r.words[1] & 0xfff00u) &&
            (r.words[3] & 0x01fff000u) == (8u<<20));
}

std::optional<Format> GuestFormat(U word, bool comparison, Scalar& scalar) {
    const U data = (word >> 20) & 63u, number = (word >> 26) & 15u;
    if (comparison) {
        scalar = Scalar::Depth;
        if (data == 2 && number == 0) return Format::Depth16;
        if (data == 4 && number == 7) return Format::Depth32;
        return std::nullopt;
    }
    if (number == 4) {
        scalar = Scalar::UInt;
        switch (data) {
        case 1: return Format::R8Uint;
        case 2: return Format::R16Uint;
        case 4: return Format::R32Uint;
        case 10: return Format::Rgba8Uint;
        case 11: return Format::Rg32Uint;
        case 12: return Format::Rgba16Uint;
        case 14: return Format::Rgba32Uint;
        default: return std::nullopt;
        }
    }
    if (number == 5 && data == 4) {
        scalar = Scalar::SInt;
        return Format::R32Sint;
    }
    scalar = Scalar::Float;
    if (number == 7 && data == 7) return Format::Rg11b10Float; // backend swaps R and B
    return DecodeMetalGuestFloatTextureFormat(word);
}

std::optional<Requirement> Describe(const Resolved& r, bool comparison, bool array, bool allow_prt,
                                    const char** rejection = nullptr) {
    const auto reject = [&](const char* label) {
        if (rejection) *rejection = label;
        return std::nullopt;
    };
    if (r.provenance.kind != R::Image || r.word_count != 8 || r.provenance.word_count != 8 ||
        r.provenance.dynamic || r.provenance.formatted || r.provenance.min_bytes || r.dummy) return reject("source");
    const auto& w = r.words;
    if (HasReservedTextureSelector(w[3])) return reject("selector");
    if (HasNonSquareCubeFaces(w)) return reject("cube-aspect");
    if (!IsAddressableMetalGuestTexture(MetalGuestTextureAddress(w[0], w[1]))) return reject("address");
    const U type = w[3] >> 28;
    const U tile = (w[3] >> 20) & 31;
    // Direct cannot implement a fractional image-level minimum LOD or
    // substitute values for missing pages. Only proven complete PR views
    // qualify. Tile 6 is specifically a single-layer D16 comparison view.
    const bool prt = tile == 6 || tile == 16 || tile == 17;
    if (prt && !allow_prt) return reject("prt-disabled");
    if (tile == 6 && !comparison) return reject("depth-tile");
    if ((w[1] >> 8) & 0xfffu) return reject("min-lod");
    Requirement req;
    req.prt = prt;
    req.words = w;
    req.array = array;
    req.comparison = comparison;
    auto& shape = req.native;
    const auto format = GuestFormat(w[1], comparison, shape.scalar);
    if (!format) return reject("format");
    shape.format = *format;
    switch (type) {
    case 9:
        // A declared array index is ignored by a non-indexed 2D descriptor.
        req.backing = Type::Texture2D;
        shape.kind = Kind::D2;
        break;
    case 13:
        req.backing = Type::Texture2DArray;
        shape.kind = Kind::D2Array;
        break;
    case 10:
        if (array || comparison) return reject("volume");
        req.backing = Type::Texture3D;
        shape.kind = Kind::D3;
        break;
    case 11:
        if (comparison) return reject("cube-depth");
        req.backing = Type::Texture2DArray;
        shape.kind = array ? Kind::CubeArray : Kind::Cube;
        break;
    case 14:
        if (array || comparison) return reject("msaa");
        req.backing = Type::Texture2DMultisample;
        shape.kind = Kind::D2MS;
        break;
    default: return reject("type"); // backend has no 1D or MS array backing
    }
    if (type == 11 || type == 13) {
        const U logical = ((w[4] & 8191u) + 1) * (type == 11 ? 6u : 1u);
        const U first = w[5] & 8191u, last = (w[5] >> 13) & 8191u;
        // Do not turn the alignment padding or a clamped descriptor into layers.
        if (first > last || last >= logical || logical > kMaxMetalGuestArrayLayers ||
            MetalGuestArrayBackingLayers(w) > kMaxMetalGuestArrayLayers) return reject("layers");
        if (type == 11) {
            if (first % 6 || (last + 1) % 6) return reject("cube-layers");
            if (!array && last - first != 5) {
                // DA describes the instruction, not the number of cubes in
                // the T#. Both Direct emitters select view-relative index
                // zero for DA=0. Preserve every face and mip in the backing.
                if (!MetalDirectCubeArraysEnabled() || last + 1 != logical ||
                    tile != 13 || *format != Format::Rg11b10Float || (w[3] & 0xf000u))
                    return reject("cube-layers");
                shape.kind = Kind::CubeArray;
            }
        }
    }

    if (comparison) {
        if ((w[3] & 7u) != 4) return reject("depth-channel");
        const auto depth = DecodeMetalGuestSampledDepth(w, *format, req.backing);
        if (!depth || !depth->slices.Valid()) return reject("depth-view");
        if (depth->surface.IsSparseDepth16() != prt) return reject("depth-layout");
        req.address = depth->surface.address;
        req.first_layer = depth->slices.first;
        req.backing_layers = depth->slices.count;
        req.guest_bytes = depth->FeedbackSliceBytes();
        shape.width = depth->crop ? depth->crop->width : depth->surface.width;
        shape.height = depth->crop ? depth->crop->height : depth->surface.height;
        shape.depth = 1;
        shape.levels = 1;
        shape.layers = req.backing_layers;
        shape.samples = depth->surface.sample_count;
        using C = MetalGuestSwizzle;
        shape.swizzle = {C::Red, C::Green, C::Blue, C::Alpha};
        const std::uint64_t minimum = std::uint64_t(depth->surface.width) * depth->surface.height *
                                      depth->slices.End() * (*format == Format::Depth16 ? 2u : 4u);
        if (minimum > kLiverpoolGpuAddressLimit - req.address) return reject("depth-span");
    } else {
        bool oversized = false;
        const auto* texture = DecodeMetalGuestTextureCached(w, *format, req.backing, &oversized);
        // This pointer belongs to a thread-local cache. Copy the needed values now.
        if (oversized) return reject("oversize");
        if (!texture || texture->mips.empty() || !texture->layers) return reject("decode");
        if (shape.kind == Kind::CubeArray && !array && !MetalDirectCubeBacking(*texture))
            return reject("cube-backing");
        if (IsSparsePrtLayout(texture->layout) != prt || texture->format != *format ||
            texture->type != req.backing || texture->min_lod_fixed) return reject("layout");
        if ((shape.kind == Kind::D2MS) != (texture->sample_count > 1)) return reject("samples");
        req.address = texture->address;
        req.guest_bytes = texture->GuestReadBytes();
        req.first_layer = texture->guest_first_layer;
        req.backing_layers = texture->layers;
        shape.width = texture->mips.front().width;
        shape.height = texture->mips.front().height;
        shape.depth = texture->mips.front().depth;
        shape.levels = static_cast<U>(texture->mips.size());
        shape.layers = Cube(shape.kind) ? texture->layers / 6 : texture->layers;
        shape.samples = texture->sample_count;
        shape.swizzle = texture->swizzle;
        if (!req.guest_bytes || !shape.layers || (Cube(shape.kind) &&
            (shape.width != shape.height || texture->layers != 6 * shape.layers))) return reject("extent");
    }
    if (req.guest_bytes > kLiverpoolGpuAddressLimit - req.address) return reject("span");
    return req;
}

bool Prove(const Requirement& req, const MetalDirectStatusProof& proof) {
    if (!proof || (!req.sparse_depth_status && req.lod_warning && (req.words[6] & 0xfffu)))
        return false; // MIN_LOD_WARN matters only when promising a constant status
    try { return proof(req); }
    catch (...) { return false; }
}

// A T# constant is selected after sampling. DST_SEL_ONE stays one even on
// a transparent border tap, including partial linear footprints. The Metal
// texture must carry that exact selector (checked by MatchesMetalDirectImageView).
// This does not make an implicit alpha one on an RGB/RG texture equivalent
// to an explicit component. Single-component guest alpha aliases red.
bool TransparentBorder(const Requirement& req) {
    using C = MetalGuestSwizzle;
    const auto& view = req.native;
    const bool repack = view.format == Format::Rg11b10Float && ((req.words[1]>>20)&63u)==7;
    bool alpha = false;
    for (unsigned i=0; i<4; ++i) {
        const unsigned lane = repack && !(i&1u) ? 2-i : i;
        const bool explicit_one = ((req.words[3]>>(lane*3)) & 7u)==1;
        if ((view.swizzle[i]==C::One) != explicit_one) return false;
        alpha |= view.swizzle[i]==C::Alpha;
    }
    if (!alpha) return true;
    switch (view.format) {
    case Format::Rgba8Unorm: case Format::Rgba8Srgb: case Format::Rgba16Float:
    case Format::Rgba16Unorm: case Format::Rgba32Float: case Format::Rgb10a2Unorm:
    case Format::Bc1Unorm: case Format::Bc1Srgb: case Format::Bc3Unorm: case Format::Bc3Srgb:
    case Format::Bc7Unorm: case Format::Bc7Srgb: return true;
    default: return false;
    }
}

struct Usage {
    bool used{}, comparison{}, ordinary{}, array{}, status{}, lod_warning{};
    bool integer{}, volume{}, cube{}, sparse_compare{}, live_sampler{}, pixel_array{}, pixel_single{};
    const char* pixel_rejection{};
    bool plain_cube_samples{true};
    std::uint16_t sampler_mask{};
};

// Report only view and sampler properties, never texture bases or
// address-bearing fields. Probe only on a draw-time mismatch.
bool ProbeEnabled() {
    static const bool enabled = [] {
        const auto* dir = std::getenv("ARMGT_DIRECT_PASS_PROBE");
        return dir && *dir;
    }();
    return enabled;
}

bool TakeProbeSlot(std::atomic<unsigned>& count) {
    return ProbeEnabled() && count.load(std::memory_order_relaxed) < 32 &&
           count.fetch_add(1, std::memory_order_relaxed) < 32;
}

// One observation per format and channel mapping. The border guard can
// decline a physical alpha channel or accept an explicit guest constant.
void TracePixelBorder(const MetalDirectImageShape& view, bool supported) {
    static std::atomic<unsigned> count{};
    if (!ProbeEnabled() || count.load(std::memory_order_relaxed) >= 32) return;
    const auto& s = view.swizzle;
    using Key = std::array<unsigned,6>;
    const Key key{unsigned(view.format),unsigned(s[0]),unsigned(s[1]),unsigned(s[2]),unsigned(s[3]),
                  supported ? 1u : 2u};
    static thread_local std::array<Key,16> seen{};
    const auto it = std::ranges::find_if(seen,[&](const Key& x) { return !x.back() || x==key; });
    if (it == seen.end() || it->back() || !TakeProbeSlot(count)) return;
    *it = key;
    std::fprintf(stderr,"[armgt-direct-pixel-border] format=%u swizzle=%u/%u/%u/%u supported=%u\n",
                 key[0],key[1],key[2],key[3],key[4],unsigned(supported));
}

void TraceMismatch(const direct::Binding& b, const Resolved& r, const Usage& usage) {
    static std::atomic<unsigned> count{};
    if (!b.image || !TakeProbeSlot(count)) return;
    const auto& view = *b.image;
    const auto& w = r.words;
    std::fprintf(stderr, "[armgt-direct-image-change] slot=%u expected=%u/%u inactive=%u depth_null=%u "
                 "type=%u fmt=%u.%u tile=%u comparison=%u array=%u empty=%u\n",
                 b.slot, unsigned(view.kind), unsigned(view.scalar), unsigned(view.inactive),
                 unsigned(view.null_depth_comparison), w[3] >> 28, (w[1] >> 20) & 63u,
                 (w[1] >> 26) & 15u, (w[3] >> 20) & 31u, unsigned(usage.comparison),
                 unsigned(usage.array), unsigned(w == std::array<U,8>{}));
}

// A sampler may serve several live views. On a trace-only rejection, pair
// each tap with its own decoded dimensions, even for sampler-first bindings.
// Never read guest memory or log descriptor words or addresses.
void TraceSamplerPair(const direct::FragmentInfo& fragment, const direct::BindingPlan& bound,
                      U sampler, const char* reason) {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_PASS_STATS");
        return v && std::strcmp(v,"1")==0;
    }();
    static std::atomic<unsigned> count{};
    if (!enabled || count.load(std::memory_order_relaxed) >= 32) return;
    const U control = bound.resources[sampler].words[0];
    using Key = std::array<U,14>;
    static thread_local std::array<Key,32> seen{};
    for (const auto& use : fragment.images) {
        if (use.sampler != sampler) continue;
        const auto& b = fragment.bindings[use.resource];
        if (b.metadata_only || !ExactLane(bound, use.resource, b.resource, b.slot)) continue;
        const auto& i = use.instruction;
        const auto req = Describe(bound.resources[use.resource], i.comparison, i.da, true);
        if (!req) continue;
        const auto& v = req->native;
        const Key key{fragment.instruction_count, b.slot, fragment.bindings[sampler].slot, i.opcode, i.dmask,
                      U(i.da), U(v.kind), U(v.scalar), U(v.format), v.width, v.height, v.layers, v.levels,
                      (control & 63u) | ((control >> 15 & 1u) << 6)};
        const auto slot = std::ranges::find_if(seen,[&](const Key& k) { return !k[3] || k==key; });
        if (slot == seen.end() || (*slot)[3]) continue;
        *slot = key;
        if (count.fetch_add(1, std::memory_order_relaxed) >= 32) return;
        std::fprintf(stderr, "[armgt-direct-sampler-pair] reason=%s instructions=%u texture=%u sampler=%u "
                     "op=%u mask=%x da=%u kind=%u scalar=%u format=%u size=%ux%u layers=%u levels=%u "
                     "pixel=%u clamp=%u/%u\n", reason, key[0], key[1], key[2], key[3], key[4], key[5],
                     key[6], key[7], key[8], key[9], key[10], key[11], key[12],
                     key[13] >> 6, key[13] & 7u, (key[13] >> 3) & 7u);
    }
}

bool ValidSample(const std::array<U, 4>& words, const Usage& usage, bool repeat, const char*& issue) {
    const auto reject = [&](const char* reason) {
        issue = reason;
        static std::atomic<unsigned> count{};
        if (ProbeEnabled() && count.load(std::memory_order_relaxed) < 32) {
            // A single early menu sampler can be used thousands of times.
            // Preserve probe slots for other draw-time rejection reasons.
            static thread_local std::array<const char*,32> seen{};
            const auto slot = std::ranges::find_if(seen,[&](auto s) { return !s || s==reason; });
            if (slot == seen.end() || *slot || !TakeProbeSlot(count)) return false;
            *slot = reason;
            const U ctrl = words[0] & 0x0fff0000u, extra = words[2] & 0x300fc000u;
            std::fprintf(stderr, "[armgt-direct-sampler-reject] reason=%s comparison=%u volume=%u cube=%u "
                         "clamp=%u/%u/%u filter=%u/%u/%u/%u aniso=%u reduction=%u border=%u "
                         "pixel=%u min_lod=%u bias=%u first_control_bit=%d first_filter_bit=%d\n",
                         reason, unsigned(usage.comparison), unsigned(usage.volume), unsigned(usage.cube),
                         words[0] & 7u, (words[0] >> 3) & 7u, (words[0] >> 6) & 7u,
                         (words[2] >> 20) & 3u, (words[2] >> 22) & 3u, (words[2] >> 24) & 3u,
                         (words[2] >> 26) & 3u, (words[0] >> 9) & 7u, (words[0] >> 29) & 3u, words[3] >> 30,
                         (words[0] >> 15) & 1u, words[1] & 0xfffu, unsigned((words[2] & 0x3fffu) != 0),
                         ctrl ? std::countr_zero(ctrl) : -1, extra ? std::countr_zero(extra) : -1);
        }
        return false;
    };
    if (words[0] & 0x0fff0000u) return reject("control");
    if (words[2] & 0x300fc000u) return reject("filter-control");
    if (usage.cube && (words[0] & (1u << 28))) return reject("cube");
    if ((words[1] & 0xfffu) > ((words[1] >> 12) & 0xfffu)) return reject("lod");
    if (usage.sparse_compare) {
        // Only this normalized PCF footprint is eligible for the runtime
        // parity check. In particular, half-border mode 4 differs from 6.
        constexpr U border = 6, less_equal = 3, linear = 1, z_linear = 2, opaque_white = 2;
        constexpr U max_lod = 4095;
        if (words[0] != (border | (border << 3) | (less_equal << 12)) ||
            words[1] != (max_lod << 12) ||
            words[2] != ((linear << 20) | (linear << 22) | (z_linear << 24)) ||
            words[3] != (opaque_white << 30)) return reject("sparse");
    }
    const auto s = DecodeMetalGuestSampler(words, usage.comparison, false);
    if (!s) return reject("decode");
    if (s->reduction != MetalGuestReduction::WeightedAverage ||
        s->depth_compare.has_value() != usage.comparison) return reject("operation");
    // Direct normally emits coordinates unchanged. For force-unnormalized
    // S# entries the backend binds a separate Metal pixel sampler. Restrict
    // it to plain D2 taps and the observed unused R setting. Full border
    // (6) and half-border (4) have different guest filtering behavior.
    if (words[0] & (1u << 15)) {
        if (usage.pixel_rejection) return reject(usage.pixel_rejection);
        const U clamp = words[0] & 0xfffu;
        if (usage.pixel_single && (words[0] != ((1u << 15) | 2u | (2u << 3)) ||
                                   words[2] != (1u << 24) || words[3]))
            return reject("pixel-single");
        if (usage.pixel_array) {
            static const bool enabled = [] {
                const auto* v = std::getenv("ARMGT_DIRECT_PIXEL_ARRAY");
                return v && std::strcmp(v,"1")==0;
            }();
            constexpr U nearest_edge = (1u << 15) | 2u | (2u << 3);
            if (!enabled || words[0]!=nearest_edge || words[2]!=(1u << 24) || words[3])
                return reject("pixel-array");
        }
        if (clamp == (6u | (6u << 3))) {
            static const bool enabled = [] {
                const auto* v = std::getenv("ARMGT_DIRECT_PIXEL_BORDER");
                return v && std::strcmp(v,"1")==0;
            }();
            if (!enabled || (words[3] >> 30)) return reject("pixel-border");
        } else if (clamp != (2u | (2u << 3)) && !(repeat && !clamp)) {
            static const bool linear_wrap = [] {
                const auto* v = std::getenv("ARMGT_DIRECT_PIXEL_LINEAR_WRAP");
                return v && std::strcmp(v, "1") == 0;
            }();
            if (!linear_wrap || clamp || usage.pixel_array || usage.comparison ||
                !s->min_linear || !s->mag_linear)
                return reject("pixel-clamp");
        }
        if (s->min_lod != 0 || s->lod_bias != 0 || s->mip_filter != MetalGuestMipFilter::None)
            return reject("pixel-lod");
        if (s->min_linear != s->mag_linear || s->anisotropy != 1 || (words[2] & (10u << 20)))
            return reject("pixel-filter");
    }
    if (usage.integer && (s->min_linear || s->mag_linear ||
        s->mip_filter == MetalGuestMipFilter::Linear || s->anisotropy != 1)) return reject("integer");
    if (usage.volume) {
        const U z = (words[2] >> 24) & 3u;
        if (z == 3 || (z == 2) != s->min_linear || s->min_linear != s->mag_linear) return reject("volume");
    }
    return true;
}

bool Gather(const direct::FragmentInfo& fragment, std::span<Usage> usages) {
    const auto& bindings = fragment.bindings;
    for (const auto& use : fragment.images) {
        if (use.resource >= bindings.size()) return false;
        const auto& b = bindings[use.resource];
        if (b.resource.kind != R::Image || !b.image) return false;
        const auto& i = use.instruction;
        if (b.metadata_only != b.image->IsInactive() ||
            (b.metadata_only && !direct::InactiveResultCount(i,*b.image))) return false;
        switch (i.opcode) {
        case 0: case 1: case 14: case 32: case 36: case 39: case 40: case 47: case 48: case 96: break;
        default: return false;
        }
        if (!direct::ValidTexelOffset(i, b.image->kind, b.image->scalar) ||
            i.needs_sampler != (i.opcode >= 32) || i.comparison != (i.opcode == 40 || i.opcode == 47) ||
            i.r128 || !i.dmask || i.dmask > 15 || (i.lwe && !i.tfe) ||
            (i.needs_sampler && i.unorm) || (i.comparison && i.dmask != 1) ||
            (i.auxiliary_bit && i.opcode != 32 && i.opcode != 40) ||
            (i.opcode == 96 && (i.dmask & 12)) ||
            (i.tfe && (i.opcode == 14 || i.opcode == 96)) ||
            (b.image->kind == Kind::D2MS && i.opcode != 0 && i.opcode != 14) ||
            (b.image->scalar == Scalar::Depth && i.dmask != 1 && i.opcode != 14 && i.opcode != 96))
            return false;
        if (b.image->sparse_depth_status && !direct::SparseDepthStatus(i,
                {.kind = b.image->kind, .scalar = b.image->scalar,
                 .known_zero_status = b.image->known_zero_status, .sparse_depth_status = true})) return false;
        auto& image = usages[use.resource];
        image.used = true;
        image.array |= i.da;
        // The opt-in DA=0 path covers normalized samples and mip-count
        // queries only. A cropped view cannot supply the original depth.
        if (b.image->kind == Kind::CubeArray && !i.da &&
            !((i.opcode == 14 && i.dmask == 8) ||
              ((i.opcode == 32 || i.opcode == 36 || i.opcode == 39) && !i.tfe)))
            image.plain_cube_samples = false;
        image.comparison |= i.comparison;
        image.ordinary |= i.needs_sampler && !i.comparison && i.opcode != 96;
        image.status |= i.tfe;
        image.lod_warning |= i.lwe;
        if (image.comparison && image.ordinary) return false;
        if (!i.needs_sampler) {
            if (use.sampler != direct::kNoResource) return false;
            continue;
        }
        if (use.sampler >= bindings.size()) return false;
        const auto& sampler = bindings[use.sampler];
        if (sampler.resource.kind != R::Sampler || sampler.slot >= 16) return false;
        image.sampler_mask |= static_cast<std::uint16_t>(1u << sampler.slot);
        auto& s = usages[use.sampler];
        s.used = true;
        if (b.metadata_only) continue;
        s.live_sampler = true;
        // IMAGE_SAMPLE_LZ on float 2D arrays. DA=0 uses layer zero of
        // the bound view. The plan still validates every level and layer.
        if (b.image->kind == Kind::D2Array && b.image->scalar == Scalar::Float &&
            i.opcode == 39 && i.dmask == 15 && !i.da && !i.tfe)
            s.pixel_array = true;
        else if (b.image->kind != Kind::D2 || b.image->scalar != Scalar::Float) s.pixel_rejection = "pixel-view";
        // A D2 T# ignores an encoded layer. Only the single-channel,
        // nearest pixel tap below has a verified non-array specialization.
        else if (i.da && !i.tfe && !i.lwe && !i.comparison && !i.offset &&
                 i.opcode == 32 && i.dmask == 1) s.pixel_single = true;
        else if (i.da || i.tfe) s.pixel_rejection = "pixel-flags";
        else if (i.opcode != 32 && i.opcode != 39 && i.opcode != 48) s.pixel_rejection = "pixel-op";
        s.comparison |= i.comparison;
        s.sparse_compare |= b.image->sparse_depth_status;
        s.ordinary |= !i.comparison;
        s.integer |= b.image->scalar == Scalar::UInt || b.image->scalar == Scalar::SInt;
        s.volume |= b.image->kind == Kind::D3;
        s.cube |= Cube(b.image->kind);
        if (s.comparison && s.ordinary) return false;
    }
    return true;
}

} // namespace

// Cache both variants when the same PS switches between repeat and edge.
// Restrict specialization to the single observed tap, with both descriptors
// taken directly from the draw. No mutable descriptor tables or guest reads.
bool MetalDirectPixelRepeatEligible(const direct::FragmentInfo& info) noexcept {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_PIXEL_REPEAT");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || info.images.size() != 1) return false;
    const auto& op = info.images.front();
    const auto& i = op.instruction;
    if (i.opcode != 32 || !i.auxiliary_bit || i.dmask != 15 || i.da || i.tfe ||
        !i.needs_sampler || i.comparison || i.unorm || i.r128 || i.lwe || i.offset ||
        op.resource >= info.bindings.size() || op.sampler >= info.bindings.size()) return false;
    const auto& image = info.bindings[op.resource];
    const auto& sampler = info.bindings[op.sampler];
    if (!image.image || image.image->IsInactive() || image.image->kind != Kind::D2 ||
        image.image->scalar != Scalar::Float || image.metadata_only || sampler.metadata_only)
        return false;
    const auto from_users = [](const Resource& r, R kind, U start, U count) {
        if (r.kind != kind || r.word_count != count || r.dynamic || r.formatted || r.min_bytes)
            return false;
        for (U j = 0; j < count; ++j)
            if (r.words[j] != direct::ResourceWord{direct::WordSource::UserSGPR,start+j}) return false;
        return true;
    };
    return from_users(image.resource,R::Image,0,8) && from_users(sampler.resource,R::Sampler,8,4);
}

bool MetalDirectPixelRepeat(const direct::FragmentInfo& info, std::span<const U> users) noexcept {
    if (!MetalDirectPixelRepeatEligible(info) || users.size() < 12) return false;
    // Repeat works in texel coordinates before the format swizzle, including
    // single-channel R32F reductions. The image plan separately verifies the
    // complete descriptor including dimensions, backing, swizzle and layout.
    const auto format = (users[1] >> 20) & 63u;
    if ((format != 4 && format != 6 && format != 7) || ((users[1] >> 26) & 15u) != 7 ||
        (users[3] >> 28) != 9 || ((users[3] >> 12) & 15u) != ((users[3] >> 16) & 15u)) return false;
    return users[8] == (1u << 15) && !(users[9] & 0xfffu) &&
           users[10] == (1u << 24) && !users[11];
}

bool MetalDirectPrtColorEnabled() noexcept {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_PRT_COLOR");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

bool MetalDirectImageRequirement::FullColorPrtShape() const noexcept {
    return !ColorPrtRejection();
}

const char* MetalDirectImageRequirement::ColorPrtRejection() const noexcept {
    // Only the observed BC7 color case. DA can supply a coordinate to a
    // plain D2 descriptor, but it never makes this backing into an array.
    if (!prt || comparison || status || lod_warning || sparse_depth_status) return "prt-status";
    if (backing != MetalGuestTextureType::Texture2D || first_layer || backing_layers != 1) return "prt-layers";
    if (!address || address % 65536) return "prt-align";
    if (!guest_bytes || guest_bytes > (64u << 20) ||
        address >= kLiverpoolGpuAddressLimit || guest_bytes > kLiverpoolGpuAddressLimit - address)
        return "prt-span";
    if (native.kind != direct::ImageKind::D2 || native.scalar != direct::ImageScalar::Float ||
        native.depth != 1 || native.layers != 1 || native.samples != 1) return "prt-kind";
    if (native.width < 4 || native.height < 4 || !std::has_single_bit(native.width) ||
        !std::has_single_bit(native.height)) return "prt-size";
    if (native.levels != static_cast<std::uint32_t>(std::bit_width(std::max(native.width, native.height))))
        return "prt-mips";
    if (native.format != MetalGuestTextureFormat::Bc7Unorm && native.format != MetalGuestTextureFormat::Bc7Srgb)
        return "prt-format";
    if ((words[3] >> 28) != 9 || ((words[3] >> 20) & 31) != 16) return "prt-tile";
    const U base_level = (words[3] >> 12) & 15;
    if (base_level > 2 || ((words[1] >> 8) & 4095) ||
        (words[4] & 8191) || (words[5] & 0x03ffffffu)) return "prt-base";
    // Re-derive the precise compressed tile and all tail-mip extents. No
    // callback or guest memory lookup while borrowing the decoder result.
    bool big = false;
    const auto* image = DecodeMetalGuestTextureCached(words, native.format, backing, &big);
    if (!image || big || image->layout != MetalGuestTextureLayout::ThinPrt ||
        image->address != address || image->format != native.format || image->type != backing ||
        image->layers != 1 || image->guest_first_layer || image->sample_count != 1 ||
        image->min_lod_fixed || image->swizzle != native.swizzle || image->mips.size() != native.levels ||
        image->mips.front().width != native.width || image->mips.front().height != native.height) return "prt-decode";
    // Mip-1 and mip-2 BC7 views keep offsets relative to the parent T#. Staging
    // still proves the entire backing; only the selected tail is sampled.
    std::uint64_t bytes = image->mips.front().guest_offset;
    if (bytes >= guest_bytes || (base_level == 0) != (bytes == 0)) return "prt-tail";
    if (base_level && (((words[2] & 0x3fffu) + 1) != (native.width << base_level) ||
                       (((words[2] >> 14) & 0x3fffu) + 1) != (native.height << base_level)))
        return "prt-size";
    for (const auto& mip : image->mips) {
        const auto n = image->GuestLayerBytes(mip);
        if (mip.guest_offset != bytes || !n || n > guest_bytes - bytes) return "prt-tail";
        bytes += n;
    }
    return bytes == guest_bytes ? nullptr : "prt-bytes";
}

std::optional<direct::ImageView> ResolveMetalDirectImage(
    const Resolved& r, bool comparison, bool array, const MetalDirectStatusProof& proof,
    MetalDirectImageOptions options) {
    if (options.rejection) *options.rejection = nullptr;
    const auto reject = [&](const char* label) {
        if (options.rejection) *options.rejection = label;
        return std::nullopt;
    };
    if (options.lwe && !options.tfe) return reject("status");
    if (options.null_depth_comparison && comparison && array && MatchesInactive(r,Inactive::None))
        return direct::ImageView{Kind::D2,Scalar::Depth,false,false,true};
    if (options.null_images) {
        if (MatchesInactive(r,Inactive::EmptyDescriptor))
            return direct::ImageView{Kind::D2, comparison ? Scalar::Depth : Scalar::Float,
                                     false,false,false,Inactive::EmptyDescriptor};
        if (comparison && !array && options.tfe && options.lwe && MatchesInactive(r,Inactive::R8Feedback))
            return direct::ImageView{Kind::D2,Scalar::Depth,false,false,false,Inactive::R8Feedback};
    }
    auto req = Describe(r, comparison, array, options.allow_resident_prt, options.rejection);
    if (!req) return std::nullopt;
    if (options.defer_prt_color && !comparison && req->prt) {
        // A type query knows neither the actual status uses nor the current
        // texels. The returned ABI supplies no TFE/LWE result.
        if (const auto* label = req->ColorPrtRejection()) return reject(label);
        return direct::ImageView{Kind::D2, Scalar::Float};
    }
    req->status = options.tfe;
    req->lod_warning = options.lwe;
    if (options.sparse_depth_status && req->prt && req->comparison) {
        if (req->array || !req->status || !req->lod_warning || req->native.kind != Kind::D2 ||
            req->native.format != Format::Depth16) return reject("sparse-depth");
        // Select an ABI only. No draw is authorized by a type lookup.
        return direct::ImageView{Kind::D2, Scalar::Depth, false, true};
    }
    const bool proven = (req->status || req->prt) && Prove(*req, proof);
    if (req->prt && !proven) return reject("prt-proof");
    return direct::ImageView{req->native.kind, req->native.scalar, req->status && proven};
}

std::optional<MetalDirectImagePlan> MakeMetalDirectImagePlan(
    const direct::FragmentInfo& fragment, const direct::BindingPlan& bound, const MetalDirectStatusProof& proof,
    bool allow_resident_prt, const char** rejection) {
    if (rejection) *rejection = nullptr;
    const auto reject = [&](const char* why) {
        if (rejection) *rejection = why;
        return std::nullopt;
    };
    const auto n = fragment.bindings.size();
    if (fragment.failure != direct::Failure::None || !bound || n > direct::kMaxBindingResources ||
        n != bound.resources.size() || bound.flat_words.size() != direct::BindingDwords(n)) return reject("plan");
    std::array<Usage, direct::kMaxBindingResources> usage_buf{};
    std::span<Usage> usages(usage_buf.data(), n);
    if (!Gather(fragment, usages)) return reject("usage");
    if (fragment.repeat_pixels && !MetalDirectPixelRepeat(fragment, bound.flat_words))
        return reject("pixel-repeat-state");
    std::bitset<128> textures;
    std::bitset<16> samplers;
    std::uint16_t pixel_borders{}, pixel_arrays{}, pixel_singles{};
    MetalDirectImagePlan plan;
    plan.resource_count = static_cast<U>(n);
    const auto img_n = fragment.images.size();
    plan.resources.reserve(n);
    plan.provenance.reserve(n);
    plan.images.reserve(img_n);
    plan.requirements.reserve(img_n);
    plan.paired_samplers.reserve(img_n);
    const auto smp_cap = std::min<std::size_t>(n, 8);
    plan.samplers.reserve(smp_cap);
    plan.sampler_words.reserve(smp_cap);
    for (U idx = 0; idx < n; ++idx) {
        const auto& b = fragment.bindings[idx];
        const auto& source = b.resource;
        if (source.kind != R::Image && source.kind != R::Sampler) continue;
        const auto& resolved = bound.resources[idx];
        const auto& usage = usages[idx];
        if (!usage.used || !ExactLane(bound, idx, source, b.slot)) return reject("lane");
        const bool image = source.kind == R::Image;
        if (!image && b.metadata_only == usage.live_sampler) return reject("sampler-live");
        if (b.metadata_only) {
            if (image) {
                if (!b.image || !MatchesInactive(resolved,b.image->inactive) ||
                    b.slot >= textures.size() || textures.test(b.slot)) {
                    if (rejection) TraceMismatch(b, resolved, usage);
                    return reject("inactive");
                }
                textures.set(b.slot);
            } else {
                if (b.image || b.slot >= samplers.size() || samplers.test(b.slot) ||
                    source.dynamic || source.formatted || source.min_bytes) return reject("sampler-inactive");
                samplers.set(b.slot);
            }
            plan.omitted.push_back({idx,b.slot,source,resolved.words,
                                    image ? b.image->inactive : Inactive::None});
            continue;
        }
        if (image) {
            if (!b.image || b.slot >= textures.size() || textures.test(b.slot)) return reject("texture-slot");
            textures.set(b.slot);
            auto req = Describe(resolved, usage.comparison, usage.array, allow_resident_prt, rejection);
            if (!req) return std::nullopt;
            if (req->native.kind != b.image->kind || req->native.scalar != b.image->scalar) {
                if (rejection) TraceMismatch(b, resolved, usage);
                return reject(req->native.kind != b.image->kind ? "kind" : "scalar");
            }
            if (fragment.repeat_pixels && ((req->native.format != Format::Rg11b10Float &&
                req->native.format != Format::R32Float) ||
                req->native.levels != 1 || req->native.layers != 1 || req->prt))
                return reject("pixel-repeat-view");
            if (req->native.kind == Kind::CubeArray && !usage.array && !usage.plain_cube_samples)
                return reject("cube-use");
            req->status = usage.status;
            req->lod_warning = usage.lod_warning;
            req->sparse_depth_status = b.image->sparse_depth_status;
            if (req->sparse_depth_status && (!req->prt || !req->comparison || req->array ||
                req->native.format != Format::Depth16 || !usage.sampler_mask)) return reject("depth-status");
            if (usage.status && !b.image->known_zero_status && !req->sparse_depth_status) return reject("status");
            if ((usage.status || req->prt) && !Prove(*req, proof)) return reject("proof");
            MetalVerifiedShaderImage target{};
            target.descriptor_binding = idx;
            target.descriptor_dword = resolved.flat_dword;
            target.format = req->native.format;
            target.type = req->backing;
            target.shader_image_index = b.slot;
            // DA=0 always selects the first cube in this descriptor. A
            // mip-count query is invariant under this slice restriction.
            if (req->native.kind == Kind::CubeArray && !usage.array && usage.ordinary &&
                usage.plain_cube_samples && !usage.status && CubePrefixEnabled()) {
                req->first_cube_only = true;
                req->native.layers = 1;
                if (!req->UploadLayers()) return reject("cube-prefix");
                target.sampled_layer_prefix = req->UploadLayers();
            }
            plan.images.push_back(target);
            plan.requirements.push_back(*req);
            plan.paired_samplers.push_back(usage.sampler_mask);
        } else {
            if (b.image || b.slot >= samplers.size() || samplers.test(b.slot) ||
                source.dynamic || source.formatted || source.min_bytes) return reject("sampler-slot");
            samplers.set(b.slot);
            std::array<U, 4> words;
            std::copy_n(resolved.words.begin(), 4, words.begin());
            const char* issue = nullptr;
            if (!ValidSample(words, usage, fragment.repeat_pixels, issue)) {
                if (rejection) TraceSamplerPair(fragment, bound, idx, issue);
                return reject("sampler-shape");
            }
            if (usage.pixel_single && (words[0] & (1u << 15)))
                pixel_singles |= static_cast<std::uint16_t>(1u << b.slot);
            if (usage.pixel_array && (words[0] & (1u << 15)))
                pixel_arrays |= static_cast<std::uint16_t>(1u << b.slot);
            if ((words[0] & (1u << 15)) && (words[0] & 7u) == 6)
                pixel_borders |= static_cast<std::uint16_t>(1u << b.slot);
            MetalVerifiedShaderSampler target{};
            target.descriptor_binding = idx;
            target.depth_comparison = usage.comparison;
            if (std::all_of(source.words.begin(), source.words.begin() + 4,
                            [](const auto& w) { return w.source == direct::WordSource::Constant; }))
                target.source = words;
            else target.source = resolved.flat_dword;
            plan.samplers.push_back(target);
            plan.sampler_words.push_back(words);
        }
        plan.resources.push_back({image ? BindingKind::Texture : BindingKind::Sampler,
                                  0, idx, b.slot, std::nullopt, 1});
        plan.provenance.push_back(source);
    }
    if (pixel_borders || pixel_arrays || pixel_singles) {
        for (std::size_t i=0; i<plan.requirements.size(); ++i) {
            const auto& view = plan.requirements[i].native;
            if ((plan.paired_samplers[i] & pixel_singles) &&
                (view.kind != Kind::D2 || view.format != Format::R32Float ||
                 view.layers != 1 || view.levels != 1 || view.samples != 1))
                return reject("pixel-single-view");
            if ((plan.paired_samplers[i] & pixel_arrays) && view.kind == Kind::D2Array &&
                (view.format != Format::Rg11b10Float || view.levels != 1 || view.layers > 6))
                return reject("pixel-array-view");
            if (!(plan.paired_samplers[i] & pixel_borders)) continue;
            const bool supported = TransparentBorder(plan.requirements[i]);
            if (rejection) TracePixelBorder(view,supported);
            if (!supported) return reject("pixel-alpha");
        }
    }
    return plan;
}

bool MetalDirectImagePlan::Matches(const direct::BindingPlan& bound, const MetalDirectStatusProof& proof) const {
    if (!bound || bound.resources.size() != resource_count ||
        bound.flat_words.size() != direct::BindingDwords(resource_count) ||
        resources.size() != provenance.size() || images.size() != requirements.size() ||
        samplers.size() != sampler_words.size()) return false;
    std::size_t image = 0, sampler = 0;
    for (const auto& item : omitted) {
        if (!ExactLane(bound,item.index,item.source,item.slot)) return false;
        const auto& r = bound.resources[item.index];
        if (r.words != item.words ||
            (item.source.kind == R::Image && !MatchesInactive(r,item.inactive))) return false;
    }
    for (std::size_t n = 0; n < resources.size(); ++n) {
        const auto& row = resources[n];
        if (!ExactLane(bound, row.descriptor_binding, provenance[n], row.metal_index)) return false;
        const auto& words = bound.resources[row.descriptor_binding].words;
        if (row.kind == BindingKind::Texture) {
            if (image >= requirements.size()) return false;
            const auto& req = requirements[image++];
            if ((req.first_cube_only && !req.UploadLayers()) ||
                images[image-1].sampled_layer_prefix.value_or(0) !=
                    (req.first_cube_only ? req.UploadLayers() : 0)) return false;
            if (words != req.words || ((req.status || req.prt) && !Prove(req, proof))) return false;
        } else if (row.kind == BindingKind::Sampler) {
            if (sampler >= sampler_words.size()) return false;
            const auto& expected = sampler_words[sampler++];
            if (!std::equal(expected.begin(), expected.end(), words.begin())) return false;
        } else return false;
    }
    return image == requirements.size() && sampler == sampler_words.size();
}

bool MetalDirectImagePlan::MatchesCached(const direct::BindingPlan& bound, const MetalDirectStatusProof& proof) const {
    if (!bound || bound.resources.size() != resource_count ||
        bound.flat_words.size() != direct::BindingDwords(resource_count) ||
        resources.size() != provenance.size() || images.size() != requirements.size() ||
        samplers.size() != sampler_words.size()) return false;
    std::size_t image = 0, sampler = 0;
    for (const auto& item : omitted) {
        if (item.index >= bound.resources.size()) return false;
        const auto& r = bound.resources[item.index];
        if (r.dummy || r.slot != item.slot || r.words != item.words ||
            (item.source.kind == R::Image && !MatchesInactive(r, item.inactive))) return false;
    }
    for (std::size_t n = 0; n < resources.size(); ++n) {
        const auto& row = resources[n];
        if (row.descriptor_binding >= bound.resources.size()) return false;
        const auto& r = bound.resources[row.descriptor_binding];
        if (r.dummy || r.slot != row.metal_index) return false;
        const auto& words = r.words;
        if (row.kind == BindingKind::Texture) {
            if (image >= requirements.size()) return false;
            const auto& req = requirements[image++];
            if (std::memcmp(words.data(), req.words.data(), sizeof(req.words)) != 0 ||
                ((req.status || req.prt) && !Prove(req, proof))) return false;
        } else if (row.kind == BindingKind::Sampler) {
            if (sampler >= sampler_words.size()) return false;
            const auto& expected = sampler_words[sampler++];
            if (std::memcmp(expected.data(), words.data(), sizeof(expected)) != 0) return false;
        } else return false;
    }
    return image == requirements.size() && sampler == sampler_words.size();
}

} // namespace armgt
