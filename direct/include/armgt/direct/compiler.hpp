#pragma once

#include <armgt/direct/image.hpp>
#include <armgt/direct/io.hpp>
#include <armgt/direct/resources.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace armgt::direct {

inline constexpr std::string_view kFragmentEntry = "armgt_direct_fragment";
inline constexpr unsigned kBufferSlots = 31;

// Constant buffer 0 is only present when uses_parameters is true. Resource
// lengths are the actual accessible byte counts at each Metal buffer slot.
struct Parameters {
    std::uint32_t user[16]{};
    std::uint32_t bytes[kBufferSlots]{};
    std::uint32_t stride[kBufferSlots]{};
};
static_assert(sizeof(Parameters) == 4 * (16 + 2 * kBufferSlots));

// These profiles require an exact, revalidated guest descriptor. A failed
// lookup, stale mapping or unsupported live texture is never an inactive view.
enum class InactiveImage : std::uint8_t { None, EmptyDescriptor, R8Feedback };

struct ImageView {
    ImageKind kind;
    ImageScalar scalar;
    bool known_zero_status{};
    // Opt in only for a matching D16 sparse depth view, sampler and resident
    // pages. Any absent tap must set guest failure bit 0 and vice versa.
    // Prepare separately proves that no other status bit can be observed
    // and that a failed comparison's data is ignored.
    bool sparse_depth_status{};
    // Only an explicitly verified inactive comparison descriptor may opt in.
    // Every use must be a zero-producing tap with no status word.
    bool null_depth_comparison{};
    InactiveImage inactive{};

    [[nodiscard]] constexpr bool IsInactive() const noexcept {
        return null_depth_comparison || inactive != InactiveImage::None;
    }
};

[[nodiscard]] inline constexpr bool NullDepthComparison(const ImageInstruction& i,
                                                        const ImageView& v) noexcept {
    return v.null_depth_comparison && v.inactive == InactiveImage::None &&
           v.kind == ImageKind::D2 && v.scalar == ImageScalar::Depth &&
           !v.known_zero_status && !v.sparse_depth_status && i.comparison && i.needs_sampler &&
           i.da && i.vaddr <= 252 && !i.unorm && !i.r128 && !i.tfe && !i.lwe && i.dmask == 1 &&
           ((i.opcode == 40 && i.auxiliary_bit) || (i.opcode == 47 && !i.auxiliary_bit));
}

// Number of packed zero words from the ordinary shader's invalid-image
// branch. Reject mixed comparison/color uses and unobserved instruction
// shapes. Feedback additionally requires the control-flow proof in Prepare.
[[nodiscard]] inline constexpr unsigned InactiveResultCount(const ImageInstruction& i,
                                                             const ImageView& v) noexcept {
    if (v.null_depth_comparison) return NullDepthComparison(i,v) ? 1 : 0;
    const bool empty = v.inactive == InactiveImage::EmptyDescriptor;
    if ((!empty && v.inactive != InactiveImage::R8Feedback) || v.known_zero_status ||
        v.sparse_depth_status || v.kind != ImageKind::D2 || i.r128 || i.unorm ||
        !i.dmask || i.dmask > 15 || i.needs_sampler != (i.opcode >= 32) ||
        i.comparison != (i.opcode == 40 || i.opcode == 47)) return 0;
    if (i.tfe || i.lwe) {
        return i.tfe && i.lwe && i.opcode == 40 && i.auxiliary_bit && !i.da &&
               i.dmask == 1 && i.vaddr <= 253 && i.vdata <= 254 &&
               v.scalar == ImageScalar::Depth ? 2 : 0;
    }
    if (!empty) return 0;
    if (i.comparison)
        return NullDepthComparison(i,{ImageKind::D2,v.scalar,false,false,true}) ? 1 : 0;
    if (v.scalar != ImageScalar::Float || !ValidTexelOffset(i,v.kind,v.scalar) ||
        (i.auxiliary_bit && i.opcode != 32)) return 0;
    switch (i.opcode) {
    case 0:  if (i.dmask != (i.da ? 3 : 1)) return 0; break;
    case 14: if (i.dmask != 8) return 0; break;
    case 32:
        if (i.auxiliary_bit || (!i.da && i.dmask == 1)) break;
        [[fallthrough]];
    case 48: if (i.da || i.dmask != 7) return 0; break;
    case 36: if (i.dmask != 7) return 0; break;
    case 39: if (i.dmask != 7 && (i.da || i.dmask != 15)) return 0; break;
    default: return 0;
    }
    const unsigned coords = i.opcode == 14 ? 1 : 2 + i.da + (i.opcode == 36) + i.offset.has_value();
    const unsigned count = std::popcount(i.dmask);
    return i.vaddr + coords <= 256 && i.vdata + count <= 256 ? count : 0;
}

struct FragmentState {
    IoState io;
    unsigned user_sgprs{};
    unsigned vgprs{256};
    unsigned sgprs{104};
    // Called only for images and never on an unvalidated address. The caller
    // decides how to validate and resolve a symbolic descriptor. A null
    // response keeps the entire stage on the normal compilation path.
    std::function<std::optional<ImageView>(const Resource&, bool comparison, bool array)> resolve_image;
    // Bytes of private pixel-shader LDS. A zero or unknown allocation rejects spills.
    std::uint32_t extra_lds_bytes{};
    // Experimental scheduling variant. It reduces IR size but may increase
    // device pipeline latency, so benchmark independently on each target.
    bool deferred_merges{};
    bool prove_root_alias{};
    bool indexed_r32_float{}; // Requires per-draw ResolveBindings on the compiled bindings.
};

struct Binding {
    Resource resource;
    std::uint32_t slot{};
    std::optional<ImageView> image;
    // Retain descriptor provenance and its original index for draw checks.
    // No Metal parameter is emitted for an inactive image or for a sampler
    // used exclusively by inactive images.
    bool metadata_only{};
    // Proven at PS compile time. Every access uses the checked raw dword
    // helper. A zero-record V# may bind a dummy with zero visible bytes.
    bool checked_raw_only{};
    // All raw accesses index a previously validated row of root_bound.
    bool root_alias{};
    // Every variable displacement is an IDXEN term on a raw dword load.
    // With a zero-stride V# the index contributes no bytes to the address.
    bool index_only{};
    bool require_r32_float{}; // FORMAT_X lowered to a checked dword, not an arbitrary raw view.
};

// Inline, open-ended, linear byte buffer constructed from the same user
// address pair as the immutable table. Dynamic descriptor words never match.
[[nodiscard]] inline bool IsInlineRoot(const Binding& b, const Resource& root) noexcept {
    const auto& r=b.resource;
    return root.kind==ResourceKind::RootMemory && root.dynamic &&
           r.kind==ResourceKind::Buffer && r.word_count==4 && r.min_bytes==64 &&
           r.dynamic && !r.formatted && b.checked_raw_only &&
           r.words[0]==root.words[0] && r.words[1]==root.words[1] &&
           r.words[2]==ResourceWord{WordSource::Constant,~0u} &&
           r.words[3]==ResourceWord{WordSource::Constant,0x2000c004u};
}

struct ImageUse {
    std::uint32_t resource; // Index into FragmentInfo::bindings.
    std::uint32_t sampler;  // Same index space, kNoResource when absent.
    ImageInstruction instruction;
};

enum class Failure : std::uint8_t {
    None, State, Control, Exports, Resource, Interface, Limits, Image,
    Buffer, Scalar, Vector, Lane, Register, Unsupported
};

// A dynamic row is guarded by an unsigned index < count comparison.
// Count comes from a static dword in the same root as the dynamic reads.
struct RootBound {
    std::uint32_t resource{}, count_resource{}, count_offset{}, stride{}, width{};
    // The paired row-selection loop relies on a successful first iteration.
    bool nonempty_alias{};
    bool empty_pair_safe{}; // Proven sentinel bypass when the table has no rows.
    [[nodiscard]] bool Fits(std::uint32_t count, std::uint64_t bytes) const noexcept {
        if (stride < 4 || stride > 65536 || (stride & (stride-1)) || !width || (width & 3u) ||
            width > stride || (count_offset & 3u) ||
            std::uint64_t{count_offset} + 4 > bytes) return false;
        return !count || std::uint64_t{count-1} * stride + width <= bytes;
    }
};

struct FragmentInfo {
    Failure failure{Failure::None};
    std::uint32_t error_pc{};
    std::string reason;
    std::vector<Binding> bindings;
    std::uint32_t outputs{};
    bool uses_parameters{};
    bool may_discard{};
    bool writes_depth{}; // Separate from the color attachment mask in outputs.
    bool approximate{};
    std::uint32_t instruction_count{};
    std::uint32_t removed_writes{};
    std::uint32_t retained_writes{};
    std::uint32_t relative_loops{};
    std::vector<ImageUse> images;
    // Separate from resource bindings and Parameters. See triangle_gather.hpp.
    std::optional<triangle::Link> triplet{};
    std::optional<RootBound> root_bound{};
    // A real fragment stage may kill pixels while fixed-function Z is written.
    bool raster_depth_only{};
    // AIR folds nearest repeat into a single pixel-space tap. Check its
    // sampler again on every draw before binding a clamped pixel sampler.
    bool repeat_pixels{};
    // One logical attachment. AIR also writes color(0), index(1) as
    // (0, A, A, A) for the corresponding fixed-function blend.
    bool abgr_source_alpha{};
    // Single-sample ABGR RGBA8 target with dual-source pre-multiplied factors
    // (color0 = pre-weighted source, color1 = 1 - dst_factor).
    bool abgr_source_factors{};
    std::uint32_t reversed_float_targets{};
};

// The proof is specific to one root and its static prefix. Dynamic buffer
// descriptors have independent hardware byte counts.
[[nodiscard]] inline bool HasBoundedRoots(const FragmentInfo& info) noexcept {
    bool matched=false;
    for (std::size_t n=0; n<info.bindings.size(); ++n) {
        const auto& r=info.bindings[n].resource;
        if (r.kind!=ResourceKind::RootMemory || !r.dynamic) continue;
        if (!info.root_bound || matched || !info.uses_parameters) return false;
        const auto& bound=*info.root_bound;
        if (bound.resource!=n || bound.count_resource!=n || !bound.Fits(0,r.min_bytes)) return false;
        matched=true;
    }
    return matched==bool(info.root_bound);
}

struct Fragment : FragmentInfo {
    std::string msl;
    explicit operator bool() const noexcept { return failure == Failure::None && !msl.empty(); }
};

// Takes only guest ISA words and explicit stage state. Failure returns no
// source or bindings. Generated source requires precise floating-point math.
[[nodiscard]] Fragment CompileFragment(std::span<const std::uint32_t> words,
                                       const FragmentState& state);

} // namespace armgt::direct
