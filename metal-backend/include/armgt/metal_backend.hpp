#pragma once

#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_guest_texture.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_shader_buffer_bounds.hpp"
#include "armgt/protocol.hpp"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace armgt {

class GuestMemoryMap;
struct CmdBufDesc;
struct MetalGraphicsPm4Flip;
struct MetalGuestDraw;
class MetalAsyncProgramCompiler;
struct MetalGuestGraphicsProgram;
struct MetalGraphicsState;
struct MetalGraphicsImageSampleUsage;
struct VideoOutFlipPayload;
enum class Status : std::int32_t;
enum class GraphicsSubmissionMode : std::uint8_t;

enum class RendererBackendKind : std::uint8_t {
    MoltenVK = 0,
    DirectMetal = 1,
};

enum class MetalFxMode : std::uint8_t {
    Off = 0,
    Spatial = 1,
    Temporal = 2,
};

// Native profiles keep their own bindings and specialization checks. Only the
// guest GCN and translated SPIR-V words can be shared across profiles.
class MetalShaderWords {
public:
    using Words = std::vector<std::uint32_t>;
    MetalShaderWords() = default;
    MetalShaderWords(Words words);
    MetalShaderWords(std::initializer_list<std::uint32_t> words) : MetalShaderWords(Words(words)) {}
    template <std::input_iterator It>
    MetalShaderWords(It begin, It end) : MetalShaderWords(Words(begin, end)) {}

    const Words& Get() const {
        static const Words empty;
        if (words_) return *words_;
        return packed_ ? Unpack() : empty;
    }
    const std::uint32_t* data() const { return Get().data(); }
    std::size_t size() const { return words_ ? words_->size() : packed_ ? PackedCount() : 0; }
    bool empty() const { return !words_ && !packed_; }
    // Process-local lookup hash. Keep the full code comparison for collisions.
    std::size_t Hash() const noexcept { return empty() ? 0 : hash_; }
    auto begin() const { return Get().begin(); }
    auto end() const { return Get().end(); }
    bool operator==(const MetalShaderWords& other) const {
        return (words_ == other.words_ && packed_ == other.packed_) || Get() == other.Get();
    }
    bool operator==(const Words& other) const { return Get() == other; }

    // Like assignment, invalidates borrowed spans. Only compact between
    // submissions, after compilation and all borrowed reads have finished.
    // A later pipeline variant restores the words once for all readers.
    std::size_t Compact();

    // At publication the compiler still needs the original words. Give its
    // long-lived cache a cold copy and let live profiles share that storage
    // when they later compact. A hit can still borrow the original allocation.
    MetalShaderWords CacheCopy();
    void PinCachedSource();

private:
    struct PackedWords;
    std::size_t Pack();
    std::size_t PackedCount() const;
    const Words& Unpack() const;
    std::shared_ptr<const Words> words_;
    std::shared_ptr<PackedWords> packed_;
    std::size_t hash_ = 0;
};

struct MetalVerifiedShaderProgram {
    struct RegisterMatch {
        std::uint8_t user_register;
        std::uint32_t mask;
        std::uint32_t value;
    };
    struct QuickDescWord {
        std::uint32_t offset = 0;
        std::uint32_t mask = 0;
        std::uint32_t value = 0;
    };
    MetalShaderWords gcn;
    MetalShaderWords spirv;
    std::uint32_t resources1 = 0;
    std::uint32_t resources2 = 0;
    std::optional<std::uint64_t> orb_hash;
    std::vector<RegisterMatch> user_registers;
    std::uint16_t spec_reg_mask = 0xffffu;
    std::uint64_t srt_prog_hash = 0;
    std::vector<QuickDescWord> quick_desc_words;
    std::function<bool(const MetalShaderInputMemory&, const MetalGuestGraphicsProgram&)> matches_specialization{};
    // The selector has already matched user registers and quick_desc_words on this live table.
    std::function<bool(const MetalShaderInputMemory&, const MetalGuestGraphicsProgram&,
                       std::span<const std::uint32_t>)> matches_screened_flat{};
    // Identifies the persisted specialization (GCN + runtime and binding guards).
    // The Metal stage key checks the translated instructions independently.
    std::array<std::uint64_t, 2> disk_specialization{};
};

struct MetalVerifiedShaderBuffer {
    enum class Kind : std::uint8_t { Guest, SharedMemory, GdsBuffer };
    enum class AddressMode : std::uint8_t { Descriptor, ProgramRelative, ScalarPointer };
    struct FastMultiLoad {
        std::array<std::uint32_t, 4> offsets{};
        std::array<std::uint32_t, 4> immediates{};
        std::uint8_t load_mask = 0;
    };
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t descriptor_dword;
    std::uint32_t stride;
    std::uint32_t control_word;
    std::optional<std::uint32_t> shader_buffer_index;
    std::function<std::optional<MetalGuestShaderBuffer>(const MetalGuestGraphicsProgram&,
                                                        std::span<const std::uint32_t>, const GuestMemoryMap*)> resolve{};
    bool writable = false;
    bool relaxed_bounds = false;
    Kind kind = Kind::Guest;
    bool null_descriptor = false;
    bool swizzled = false;
    std::uint32_t fast_single_load_offset = std::numeric_limits<std::uint32_t>::max();
    bool fast_graphics = false;
    AddressMode fast_address_mode = AddressMode::Descriptor;
    std::optional<FastMultiLoad> fast_multi_load{};
    // Both direct and callback V# loads must validate the same bounds proof.
    std::shared_ptr<const MetalShaderBufferExtent> read_extent{};
};

struct MetalVerifiedShaderSrt {
    struct Binding {
        std::uint32_t descriptor_set;
        std::uint32_t descriptor_binding;
        std::optional<std::uint32_t> shader_buffer_index;
    };
    std::optional<Binding> flat_buffer;
    std::size_t dword_count;
    // Runs the compiled stage's SRT walk against this draw's guest memory and user registers.
    std::function<bool(const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>,
                       std::span<std::uint32_t>, std::string&)> refresh;
    // Optional fast path when the caller already verified this draw's specialization in the
    // same reuse epoch; populates `flat` from the thread-local shared walk cache if still valid.
    std::function<bool(const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>,
                       std::span<std::uint32_t>)> refresh_verified{};
    // Zero-copy shared SRT walk lookup/populate for fast specialization screening in SelectBatches.
    // Returns a span into the thread-local shared walk cache (dwords >= 16 are walked guest words).
    std::function<std::span<const std::uint32_t>(
        const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>)> peek_shared_flat{};

    // The walk key only covers registers that affect indirect reads. A full view
    // also needs the current draw's inline words at the start of the table.
    std::span<const std::uint32_t> PeekVerifiedWords(
        const MetalShaderInputMemory& memory, std::span<const std::uint32_t, 16> registers) const {
        if (!peek_shared_flat || dword_count < registers.size()) return {};
        const auto words = peek_shared_flat(memory, registers);
        if (words.size() != dword_count || std::memcmp(words.data(), registers.data(), registers.size_bytes())) {
            return {};
        }
        return words;
    }
};

struct MetalVerifiedShaderImage {
    struct MultiLoad {
        std::array<std::uint32_t, 8> offsets{};
        std::array<std::uint32_t, 8> immediates{};
        std::uint8_t load_mask = 0;
    };
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t descriptor_dword;
    MetalGuestTextureFormat format;
    MetalGuestTextureType type;
    std::optional<std::uint32_t> shader_image_index;
    bool allow_null = false;
    bool writable = false;
    bool convert_cube_to_2d_array = false;
    std::optional<std::uint32_t> sampled_layer_prefix{};
    std::optional<MultiLoad> multi_load{};
    bool dynamic_float_format = false;

    bool FitsIn(std::size_t dword_count) const noexcept {
        if (!multi_load) return dword_count >= 8 && descriptor_dword <= dword_count - 8;
        for (std::size_t w = 0; w < 8; ++w) {
            if ((multi_load->load_mask & (1u << w)) && multi_load->offsets[w] >= dword_count) {
                return false;
            }
        }
        return true;
    }

    bool ReadWords(std::span<const std::uint32_t> words, std::array<std::uint32_t, 8>& out) const noexcept {
        if (!FitsIn(words.size())) return false;
        if (!multi_load) {
            for (std::size_t w = 0; w < 8; ++w) out[w] = words[descriptor_dword + w];
            return true;
        }
        for (std::size_t w = 0; w < 8; ++w) {
            out[w] = (multi_load->load_mask & (1u << w)) ? words[multi_load->offsets[w]] : multi_load->immediates[w];
        }
        return true;
    }
};

struct MetalVerifiedShaderSampler {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    // Some shader permutations use an inline sampler instead of an S# from user data.
    std::variant<std::uint32_t, std::array<std::uint32_t, 4>> source;
    bool depth_comparison = false;
    bool lowered_2d_addressing = false;
};

struct MetalVerifiedShaderStage {
    MetalVerifiedShaderProgram program;
    std::vector<MetalVerifiedShaderBuffer> buffers;
    std::vector<MetalVerifiedShaderImage> images;
    std::vector<MetalVerifiedShaderSampler> samplers;
    std::optional<MetalVerifiedShaderSrt> srt;
    bool bind_shadgt_aux_data = false;
    // Logical attachment channels after the fragment export swizzle.
    std::optional<std::uint32_t> color_write_mask;
    std::array<std::optional<std::uint32_t>, kMetalColorTargetCount> color_write_masks{};
    // Verified shader effects are limited to raster exports and fragment discard.
    bool has_only_raster_effects = false;
    struct BindingLookupCache {
        static constexpr std::uint32_t kMaxFastBinding = 128;
        using SamplerMask = std::bitset<kMaxFastBinding>;
        static constexpr std::int16_t kMissing = -1;
        static constexpr std::int16_t kAmbiguous = -2;
        std::size_t buf_count = 0;
        std::size_t img_count = 0;
        std::size_t smp_count = 0;
        std::array<std::int16_t, kMaxFastBinding> buf_idx{};
        std::array<std::int16_t, kMaxFastBinding> img_idx{};
        std::array<std::int16_t, kMaxFastBinding> smp_idx{};
        SamplerMask cube_samplers{};
    };
    mutable std::shared_ptr<BindingLookupCache> binding_lookup_cache{};
    mutable std::shared_ptr<const std::vector<MetalGraphicsImageSampleUsage>> cached_image_sample_usage{};
};

struct MetalPreparedRasterStages;
struct MetalDirectRasterPipeline;
namespace metal { struct DirectGeometryPlan; }

// Original guest stages for a Direct line draw. The normal vertex program
// stores the guest copy shader. Never use the synthesized pass-through
// vertex function as the guest code identity.
struct MetalDirectGeometryStages {
    MetalVerifiedShaderProgram es, gs;
    std::shared_ptr<const metal::DirectGeometryPlan> plan;
};

struct MetalDirectQuadPrograms;
struct MetalDirectQuadStages {
    MetalVerifiedShaderProgram ls, hs;
    std::shared_ptr<const MetalDirectQuadPrograms> programs;
};

struct MetalVerifiedRasterPrograms {
    MetalVerifiedShaderStage vertex;
    std::optional<MetalVerifiedShaderStage> fragment;
    std::function<bool(const MetalGraphicsState&)> matches_context{};
    std::uint32_t deferred_draws = 0;
    bool restored_from_load = false;
    std::shared_ptr<const MetalPreparedRasterStages> prepared_stages{};
    // Published only after a complete Direct pipeline passes reflection.
    std::shared_ptr<const MetalDirectRasterPipeline> direct{};
    std::shared_ptr<const MetalDirectGeometryStages> direct_geometry{};
    std::shared_ptr<const MetalDirectQuadStages> direct_quad{};

    std::size_t FragmentHash() const { return fragment ? fragment->program.spirv.Hash() : 0; }
};

// No guest pointers, user data or executable code. Restore from the same
// graphics stage cache used on a cold miss, with all specialization guards.
struct MetalRecordedRasterProgram {
    struct Stage {
        std::uint64_t hash = 0;
        std::uint32_t resources1 = 0, resources2 = 0;
        std::array<std::uint64_t, 2> specialization{};
        bool operator==(const Stage&) const = default;
    };
    Stage vertex, fragment;
    MetalGuestShaderContext context{};
    std::uint32_t color_target_mask = 0, color_export = 0;
    bool operator==(const MetalRecordedRasterProgram&) const = default;
};

using MetalRasterProgramRestore = std::optional<MetalVerifiedRasterPrograms> (*)(const MetalRecordedRasterProgram&);
using MetalFragmentTransition = std::optional<MetalRecordedRasterProgram::Stage> (*)(
    const MetalRecordedRasterProgram::Stage&);

struct MetalGeometryComputeLayout {
    std::uint32_t input_vertex_dwords = 0;
    std::uint32_t max_vertices = 0;
    std::uint32_t max_indices = 0;
    std::uint32_t component_count = 0;
    std::uint32_t layer_component = 0;
    std::uint32_t es_input_binding = 0;
    std::uint32_t es_output_binding = 0;
    std::uint32_t gs_input_binding = 0;
    std::uint32_t gs_output_binding = 0;
    std::uint32_t pull_scratch_binding = 0;
};

struct MetalVerifiedGeometryPrograms {
    MetalVerifiedShaderStage export_stage;
    MetalVerifiedShaderStage geometry_stage;
    MetalVerifiedShaderProgram copy_shader; // Guest VS copy program, consumed by the GS compiler.
    std::vector<std::uint32_t> vertex_pull_spirv;
    MetalVerifiedShaderStage fragment;
    MetalGeometryComputeLayout layout;
    std::function<bool(const MetalGraphicsState&)> matches_context{};
};

struct MetalVerifiedTessellationPrograms {
    MetalVerifiedShaderStage local;
    MetalVerifiedShaderStage hull;
    MetalVerifiedShaderStage domain;
    MetalVerifiedShaderStage fragment;
    std::uint32_t ls_hs_config = 0;
    std::uint32_t tess_config = 0;
    std::function<bool(const MetalGraphicsState&)> matches_context{};

    std::array<const MetalVerifiedShaderStage*, 4> Stages() const {
        return {&local, &hull, &domain, &fragment};
    }
};

struct MetalGuestComputeDispatch {
    using WorkgroupIds = std::array<std::optional<std::uint32_t>, 3>;

    std::uint64_t shader_address = 0;
    std::array<std::uint32_t, 16> user_data{};
    std::array<std::uint32_t, 3> workgroup_size{1, 1, 1};
    std::array<std::uint32_t, 3> partial_workgroup_size{};
    std::array<std::uint32_t, 3> group_count{1, 1, 1};
    std::uint64_t indirect_args_address = 0;
    std::uint32_t pgm_rsrc1 = 0;
    std::uint32_t pgm_rsrc2 = 0;
    std::array<std::uint32_t, 3> group_start{};

    [[nodiscard]] constexpr WorkgroupIds KnownWorkgroupIds() const noexcept {
        WorkgroupIds ids{};
        if (indirect_args_address) return ids;
        for (std::size_t axis = 0; axis < group_count.size(); ++axis) {
            if (group_count[axis] == 1 && (pgm_rsrc2 & (1u << (7 + axis)))) {
                ids[axis] = group_start[axis];
            }
        }
        return ids;
    }

    [[nodiscard]] constexpr std::uint8_t KnownZeroWorkgroupMask() const noexcept {
        const auto ids = KnownWorkgroupIds();
        std::uint8_t mask = 0;
        for (std::size_t axis = 0; axis < ids.size(); ++axis) {
            if (ids[axis] == 0u) mask |= 1u << axis;
        }
        return mask;
    }
};

struct MetalStoreCoverageInputs {
    bool pure = false;
    std::uint16_t user_data_mask = 0;
    std::vector<std::uint32_t> flat_dwords;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> const_buf_dwords;
    bool value_pure = false;
    std::uint16_t value_user_data_mask = 0;
    std::vector<std::uint32_t> value_flat_dwords;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> value_const_buf_dwords;
};

struct MetalVerifiedComputeProgram {
    MetalVerifiedShaderStage stage;
    std::array<std::uint32_t, 3> workgroup_size{1, 1, 1};
    // Metal threads per threadgroup when they differ from the guest
    // workgroup, e.g. two guest lanes per thread in the generic translator.
    std::optional<std::array<std::uint32_t, 3>> host_threads;
    std::uint32_t pgm_rsrc1 = 0;
    std::uint32_t pgm_rsrc2 = 0;
    // Descriptor bindings for a store-only guest output and its per-word coverage.
    std::optional<std::array<std::uint32_t, 2>> store_coverage;
    bool unresolved_storage_descriptor = false;
    MetalStoreCoverageInputs store_coverage_inputs{};
};

// Reads the exact guest bytes used by compilation, specialization matching and SRT binding.
using MetalComputeProgramCompiler = std::function<std::optional<MetalVerifiedComputeProgram>(
    const GuestMemoryMap&, const MetalGuestComputeDispatch&, std::string&, const MetalShaderInputReader&)>;

using MetalPatchProgramCompiler = std::function<std::optional<MetalVerifiedTessellationPrograms>(
    const MetalShaderInputMemory&, const MetalGuestDraw&, std::string&)>;
using MetalRasterProgramCompiler = std::function<std::optional<MetalVerifiedRasterPrograms>(
    const MetalShaderInputMemory&, const MetalGuestDraw&, std::string&)>;

using MetalGeometryProgramCompiler = std::function<std::optional<MetalVerifiedGeometryPrograms>(
    const MetalShaderInputMemory&, const MetalGuestDraw&, std::string&)>;

// Each successful Direct pixel compiler returns a complete, immutable
// program. Unproven inputs, effects or output conversions must decline.
using MetalDirectFragmentCompiler = std::optional<MetalDirectFragment> (*)(
    std::span<const std::uint32_t>, const MetalGraphicsState&, std::string&, const MetalDirectInputs&);
using MetalDirectRasterBuild = std::function<std::optional<MetalVerifiedRasterPrograms>()>;
// Capture returns immutable work. Report its owned byte count so it can
// share the bounded overflow budget without displacing new descriptor reads.
using MetalDirectRasterCapture = std::function<MetalDirectRasterBuild(
    const MetalShaderInputMemory&, const MetalGuestDraw&, std::size_t& owned_bytes)>;

struct MetalGraphicsProgramCompilers {
    MetalRasterProgramCompiler raster;
    MetalPatchProgramCompiler patch;

    MetalGeometryProgramCompiler geometry;

    // Optional concurrent compilation of one submission's cache misses (the PS4 compiles
    // nothing at draw time; serial GCN->SPIR-V on the render thread stalls whole frames).
    // Workers call these compilers with `memory`, which must have no reader side effects
    // (no GPU syncs, no backend state changes). Guest memory must stay unchanged while
    // the workers run; the render thread blocks on them. A program a worker cannot build
    // is simply recompiled by the serial path, and worker results are only used after the
    // normal live-memory match, so this never changes which program a draw selects.
    struct Parallel {
        MetalRasterProgramCompiler raster;
        MetalPatchProgramCompiler patch;
        MetalGeometryProgramCompiler geometry;
        const MetalShaderInputMemory* memory = nullptr;
        unsigned max_threads = 0;
        // Optional, run on the worker right after a successful build: thread-safe, memoized
        // backend preparation (SPIR-V -> MSL) so encode-time pipeline creation hits caches.
        std::function<void(const MetalGuestDraw&, const MetalVerifiedRasterPrograms&)> warm_raster;
        std::function<void(const MetalGuestDraw&, const MetalVerifiedTessellationPrograms&)> warm_patch;
        std::function<void(const MetalGuestDraw&, const MetalVerifiedGeometryPrograms&)> warm_geometry;
        // Called on the calling thread after workers join.
        std::function<void(std::uint64_t wall_ns, std::size_t jobs, std::size_t compiled)> on_complete;
        // An async reader can finish a new specialization immediately if the
        // matching Metal pipeline is already prepared. This is a cache query
        // only. Normal live program and pipeline selection still apply.
        std::function<bool(const MetalGuestDraw&, const MetalVerifiedRasterPrograms&)> raster_prepared;
        // Boost only the immutable Metal work during an explicitly marked race load.
        std::function<bool()> race_loading;
        // Allow idle warm workers to build a single already-captured raster job.
        // No guest reads or waiting for a job, and no recursive callbacks.
        std::function<bool()> assist_raster;
        // Async only. The reader owns guest access. Its returned job owns
        // all inputs and builds the pipeline on a separate warm worker.
        MetalDirectRasterCapture capture_direct{};
        explicit operator bool() const { return memory && max_threads > 1 && (raster || patch || geometry); }
    } parallel;

    // Optional: never block on a first-seen program (see MetalAsyncProgramCompiler). Takes
    // precedence over `parallel`.
    MetalAsyncProgramCompiler* async = nullptr;
    // Optional per-draw predicate gating `async`: returns true when skipping `draw_index`
    // while its program builds off-thread is safe (e.g. non-initializing 3D geometry).
    // Draws returning false compile synchronously (via `parallel` when multiple miss).
    std::function<bool(std::size_t draw_index)> async_can_defer;

    // An optional disk-only lookup. Does not read guest memory or compile.
    MetalRasterProgramRestore restore_raster = nullptr;
    MetalFragmentTransition fragment_transition = nullptr;
    // Set by the caller only for explicit Direct opt-in.
    MetalDirectFragmentCompiler direct_fragment = nullptr;
    // A diagnostic backend with no guest SPIR-V compilers or seed caches.
    bool direct_only = false;
    // Direct-only diagnostics. Separate *actual* omissions from first-use
    // requests that can complete before a submission is encoded.
    std::function<void(std::size_t)> direct_missing;
    struct MetalDirectFirstUse* direct_first_use = nullptr;

    explicit operator bool() const { return raster || patch || geometry || (direct_only && direct_fragment); }
};

struct MetalBackendConfig {
    std::uint32_t window_width = 1280;
    std::uint32_t window_height = 720;
    // Optional MetalFX base/input resolution (0 = use guest scanout dimensions).
    std::uint32_t base_width = 0;
    std::uint32_t base_height = 0;
    MetalFxMode metalfx_mode = MetalFxMode::Off;
    bool metalfx_frame_interpolation = false;
    bool fullscreen = false;
    std::string app_icon_path;
    std::string window_title = "armGT - Gran Turismo 7 (Direct Metal arm64)";
    std::string game_dir;
    std::string user_dir;
    bool create_window = true;
    bool (*compile_empty_compute)(std::vector<std::uint32_t>&, std::string&) = nullptr;
    MetalComputeProgramCompiler compile_compute_program;
    // Opts into native rendering with pretranslated shader permutations.
    std::vector<MetalVerifiedRasterPrograms> verified_raster_programs;
    std::vector<MetalVerifiedTessellationPrograms> verified_tessellation_programs;
    std::vector<MetalVerifiedGeometryPrograms> verified_geometry_programs;
    MetalGraphicsProgramCompilers compile_graphics_programs;
    std::function<bool(const MetalGraphicsPm4Flip&)> publish_graphics_flip;
    std::function<bool(std::uint32_t)> publish_graphics_irq;
    std::function<bool(const VideoOutFlipPayload&)> publish_flip_completed;
    std::function<bool(const VideoOutFlipPayload&, Status)> publish_queued_flip_result;
    std::function<bool()> publish_vblank;
    // Non-blocking page write-watch for static sampled textures (returns reverse seq or 0).
    std::function<std::uint64_t(std::uint64_t, std::uint64_t, std::uint32_t)> protect_guest_memory;
    std::function<std::uint64_t()> protect_ack_seq;
    std::string native_present_trace_path;
    // Live daemon mode: keep compute-written storage textures GPU-resident and commit
    // zero-copy UMA compute command buffers asynchronously (PS4 ACE/GFX execution model).
    bool async_compute_execution = false;
    // Allow independent ASC kernels to share a concurrent Metal compute encoder.
    bool concurrent_ace_dispatches = true;
    // Build first-seen graphics programs on background threads and skip their draws until
    // ready (brief pop-in) instead of stalling the frame. See MetalAsyncProgramCompiler.
    bool async_shader_compilation = false;
    bool gpu_color_reinterpret = false;
    // Poll private ACE releases before resuming their queues. Call SynchronizeGuestMemory before external map changes.
    bool defer_private_ace_releases = false;
    // Yield a time-sliced GFX cursor between operations when an ACE doorbell
    // has arrived. Does not publish a label or change guest command order.
    std::function<bool()> compute_doorbell_pending;
    // Allow 4-byte..15-byte compute buffer writes on zero-copy UMA (live daemon direct memory).
    bool uma_small_buffers = false;
    // Render an extra shared-memory copy of every presented frame for CaptureFramePng().
    // Disabled in interactive windowed mode unless periodic captures are enabled.
    bool enable_capture_readback = true;
};

struct MetalTelemetry {
    std::string device_name;
    bool has_unified_memory = false;
    std::uint64_t recommended_max_working_set_bytes = 0;
    std::uint64_t command_buffers_submitted = 0;
    std::uint64_t frames_presented = 0;
    std::uint64_t spirv_to_msl_compiles = 0;
    std::uint64_t graphics_draws_decoded = 0;
    std::uint64_t tessellation_draws_encoded = 0;
    std::uint64_t geometry_draws_encoded = 0;
    std::uint64_t compute_dispatches_encoded = 0;
    std::uint64_t ace_batches_submitted = 0;
    std::uint64_t ace_independent_dispatches = 0;
    std::uint64_t ace_dispatch_barriers = 0;
    std::uint64_t ace_queues_failed = 0;
    std::uint64_t compute_inputs_recovered = 0;
    std::uint64_t graphics_scanouts_completed = 0;
    std::uint64_t graphics_submissions_rejected = 0;
    std::uint64_t uma_nocopy_buffers_created = 0;
    std::uint64_t metalfx_upscaled_frames = 0;
    std::uint64_t metalfx_interpolated_frames = 0;
    double last_submit_wait_us = 0.0;
    std::uint64_t compute_mips_merged = 0;
    std::uint64_t uma_covered_views_retired = 0;
};

#if ARMGT_BUILD_COMPARE
struct MetalCompareTelemetry {
    std::uint64_t draws_submitted{}, draws_encoded{}, draws_skipped{};
    std::uint64_t compute_encoded{}, compute_skipped{};
    double compile_ms = -1, gpu_ms = -1;
    bool complete = false;
    std::string passes_json = "[]";
    std::string details_json = "{}";
};
#endif

struct MetalComputePipelineHandle {
    void* opaque = nullptr;
    std::string msl_source;
};

struct MetalComputeBuffer {
    std::uint32_t descriptor_set;
    std::uint32_t binding;
    std::uint64_t guest_vaddr;
    std::size_t size_bytes;
};

// Direct Apple Silicon Metal renderer backend for armGT (optional replacement for MoltenVK).
// Uses Metal.framework + QuartzCore CAMetalLayer + SPIRV-Cross MSL directly with zero Vulkan loader.
class DirectMetalBackend {
public:
    DirectMetalBackend();
    ~DirectMetalBackend();

    DirectMetalBackend(const DirectMetalBackend&) = delete;
    DirectMetalBackend& operator=(const DirectMetalBackend&) = delete;

    bool Initialize(const MetalBackendConfig& config, GuestMemoryMap* memory_map);
    void PumpEventsOnce();
    PadInput ReadHostPadInput() const;
    // Controller motion and touchpad in the PS4 frame (none without a window).
    std::optional<PadMotion> ReadHostPadMotion(std::uint32_t orientation_resets);
    // Rumble and light bar requested by the game.
    void ApplyHostPadFeedback(const PadFeedback& feedback);
    bool IsWindowOpen() const;
    void Shutdown();

    // Compile SPIR-V directly to Apple Metal Shading Language (MSL) and native MTLComputePipelineState.
    bool CompileSpirvComputePipeline(const std::vector<std::uint32_t>& spirv_words,
                                     MetalComputePipelineHandle& out_handle,
                                     std::string& out_error);
    void DestroyComputePipeline(MetalComputePipelineHandle& handle);
    bool DispatchCompute(const MetalComputePipelineHandle& handle,
                         std::array<std::uint32_t, 3> group_count,
                         std::span<const MetalComputeBuffer> buffers, std::string& out_error);

    // Zero-copy Apple Silicon UMA test/dispatch: wraps page-aligned guest memory via
    // newBufferWithBytesNoCopy: and executes a Metal compute shader directly on shared UMA pages.
    bool RunZeroCopyUmaComputeTest(std::uint64_t guest_vaddr,
                                   std::size_t size_bytes,
                                   std::uint32_t xor_mask,
                                   std::string& out_error);

    // Benchmarks direct MTLCommandBuffer commit + waitUntilCompleted latency (microseconds).
    bool BenchmarkEmptyCommitUs(std::uint32_t iterations,
                                double& out_p50_us,
                                double& out_mean_us,
                                std::string& out_error);

    // PM4 & VideoOut compatibility surface (mirrors ShadGtEngine so daemon can switch backends via --backend metal).
    // Check all command ranges before the bridge reads them and copies the accepted roots in order.
    GraphicsSubmissionMode PrepareGraphicsIngress(std::span<const CmdBufDesc> buffers, bool allow_async);
    void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                   const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords,
                   std::uint64_t dcb_gpu_addr = 0);
    void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                   const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords,
                   std::uint64_t dcb_gpu_addr, GraphicsSubmissionMode mode);
    void SubmitDone();
    bool SubmissionIdle() const;
    bool HasInFlightWork() const;
    std::uint32_t IdleWaitReasonMask() const;
    void SetCompletionWakeCallback(std::function<void()> cb);
    void SynchronizeGuestMemory();
    void SynchronizeGuestMemoryRange(std::uint64_t address, std::uint64_t size,
                                     bool is_new_map = false);
    bool PollCompletions();
    void SetDeferComputeFlush(bool defer);
    void NotifyMemoryMappingChanged(std::uint64_t address, std::uint64_t size);
    void NotifyGuestWrite(std::uint64_t address, std::uint64_t size);
    void MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id, std::uint64_t ring_base,
                         std::uint64_t read_ptr_addr, std::uint32_t ring_size_dw);
    void UnmapComputeQueue(std::uint32_t vqueue_id);
    void DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw);
    void SubmitAsc(std::uint32_t vqueue_id, const std::uint32_t* acb_ptr,
                   std::uint32_t acb_dwords, std::uint64_t acb_gpu_addr = 0);

    int VideoOutOpen();
    int VideoOutRegisterBuffers(int handle, int start_index, const std::uint64_t* addresses,
                                int buffer_num, std::uint32_t width, std::uint32_t height,
                                std::uint32_t pitch, std::uint32_t pixel_format,
                                std::uint32_t tiling_mode);
    bool VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg, bool is_eop);
    Status QueueVideoOutFlip(const VideoOutFlipPayload& flip);

    // Presents the current VideoOut framebuffer or GT7 splash texture directly via CAMetalLayer.
    bool PresentCurrentFrame();

    // Ask the render worker for a fresh readback while the main thread keeps pumping input.
    void RequestFrameCapture();
    bool FrameCapturePending() const;
    // Saves the most recent completed readback via ImageIO.
    bool CaptureFramePng(const std::string& out_png_path);

    MetalTelemetry GetTelemetry() const;
#if ARMGT_BUILD_COMPARE
    // Headless development replay only. Begin after resetting guest memory
    // and draining the previous iteration. Keep compiled pipelines warm.
    void BeginCompareSample();
    void SetCompareSubmission(std::size_t submission);
    bool ResolveCompareOutput(std::uint64_t address, std::size_t size);
    MetalCompareTelemetry GetCompareTelemetry() const;
#endif
    std::string LastError() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace armgt
