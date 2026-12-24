#include "armgt/metal_tessellation_shader.hpp"

#include "armgt/metal_backend.hpp"
#include "armgt/metal_stage_index.hpp"
#include "armgt/metal_stage_budget.hpp"
#include "metal_fragment_hints.h"
#include "metal_stage_file.h"
#include "metal_raster_shader.h"
#include "metal_spirv_compiler.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sys/file.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace armgt {
namespace {

using Slots = MetalTessellationBufferSlots;
using Kind = MetalTessellationResourceKind;
using stage_file::kDomainSimdWidth;
constexpr unsigned kMaxControlPoints = 32;

struct Varying {
    unsigned location;
    unsigned component;
    spvc_basetype type;
    unsigned bit_width;
    unsigned vector_width;
    unsigned columns;
    std::vector<unsigned> arrays;

    bool operator==(const Varying&) const = default;
};

struct ControlPointArray {
    unsigned count;
    bool exact;
};

std::optional<std::vector<Varying>> ReadVaryings(
    const MetalSpirvCompiler& shader, spvc_resource_type direction, bool patch,
    std::optional<ControlPointArray> control_points, std::string& error) {
    const auto compiler = shader.Handle();
    const spvc_reflected_resource* resources = nullptr;
    std::size_t count = 0;
    if (!shader.Check(spvc_resources_get_resource_list_for_type(
                          shader.Resources(), direction, &resources, &count), "reflect varyings")) {
        return std::nullopt;
    }
    std::vector<Varying> varyings;
    for (const auto& resource : std::span{resources, count}) {
        if (static_cast<bool>(spvc_compiler_has_decoration(compiler, resource.id,
                                                          SpvDecorationPatch)) != patch) {
            continue;
        }
        if (!spvc_compiler_has_decoration(compiler, resource.id, SpvDecorationLocation)) {
            error = "Tessellation interface has an active varying without a location";
            return std::nullopt;
        }
        const auto type = spvc_compiler_get_type_handle(compiler, resource.type_id);
        Varying varying{
            spvc_compiler_get_decoration(compiler, resource.id, SpvDecorationLocation),
            spvc_compiler_get_decoration(compiler, resource.id, SpvDecorationComponent),
            spvc_type_get_basetype(type), spvc_type_get_bit_width(type),
            spvc_type_get_vector_size(type), spvc_type_get_columns(type), {},
        };
        for (unsigned i = 0; i < spvc_type_get_num_array_dimensions(type); ++i) {
            if (!spvc_type_array_dimension_is_literal(type, i) ||
                spvc_type_get_array_dimension(type, i) == 0) {
                error = "Tessellation interface requires fixed-size array varyings";
                return std::nullopt;
            }
            varying.arrays.push_back(spvc_type_get_array_dimension(type, i));
        }
        if (control_points) {
            if (varying.arrays.empty() || varying.arrays.back() < control_points->count ||
                (control_points->exact && varying.arrays.back() != control_points->count)) {
                error = "Tessellation interface has the wrong control-point array size";
                return std::nullopt;
            }
            varying.arrays.pop_back();
        }
        varyings.push_back(std::move(varying));
    }
    std::ranges::sort(varyings, {}, [](const Varying& v) { return std::pair{v.location, v.component}; });
    return varyings;
}

std::optional<unsigned> Float4Stride(std::span<const Varying> varyings, std::string& error) {
    constexpr unsigned max_vectors = std::numeric_limits<unsigned>::max() / 16;
    unsigned total = 0;
    std::uint64_t next_location = 0;
    for (const auto& varying : varyings) {
        if (varying.type != SPVC_BASETYPE_FP32 || varying.bit_width != 32 ||
            varying.vector_width != 4 || varying.columns != 1 || varying.component != 0 ||
            varying.location < next_location) {
            error = "Packed tessellation buffers require nonoverlapping float4 varyings";
            return std::nullopt;
        }
        unsigned vectors = 1;
        for (unsigned length : varying.arrays) {
            if (length > max_vectors / vectors) {
                error = "Packed tessellation varying exceeds the buffer layout range";
                return std::nullopt;
            }
            vectors *= length;
        }
        if (vectors > max_vectors - total) {
            error = "Packed tessellation record exceeds the buffer layout range";
            return std::nullopt;
        }
        total += vectors;
        next_location = std::uint64_t{varying.location} + vectors;
    }
    return total * 16;
}

bool HasPackedBuiltins(const MetalSpirvCompiler& shader, SpvStorageClass storage) {
    auto compiler = shader.Handle();
    spvc_compiler_update_active_builtins(compiler);
    constexpr std::array builtins{SpvBuiltInPosition, SpvBuiltInPointSize, SpvBuiltInClipDistance,
                                  SpvBuiltInCullDistance};
    return std::ranges::any_of(builtins, [&](auto builtin) {
        return spvc_compiler_has_active_builtin(compiler, builtin, storage);
    });
}

struct ResourceClass {
    spvc_resource_type type;
    Kind kind;
};

std::optional<MetalTessellationMslStage> CompileStage(const MetalSpirvCompiler& compiler,
                                                     std::string& error, bool guest_readonly = false,
                                                     std::optional<unsigned> generated_output = {}) {
    if (guest_readonly) {
        constexpr std::array unsupported{
            SPVC_RESOURCE_TYPE_SUBPASS_INPUT, SPVC_RESOURCE_TYPE_ATOMIC_COUNTER,
            SPVC_RESOURCE_TYPE_ACCELERATION_STRUCTURE,
            SPVC_RESOURCE_TYPE_SHADER_RECORD_BUFFER, SPVC_RESOURCE_TYPE_GL_PLAIN_UNIFORM,
            SPVC_RESOURCE_TYPE_TENSOR, SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
        };
        for (const auto type : unsupported) {
            const spvc_reflected_resource* list = nullptr;
            std::size_t count = 0;
            if (!compiler.Check(spvc_resources_get_resource_list_for_type(compiler.Resources(), type,
                                                                          &list, &count),
                                "reflect Metal descriptor bindings")) {
                return std::nullopt;
            }
            if (count != 0) {
                error = "Guest graphics shader uses unsupported SPIR-V resource type " + std::to_string(type);
                return std::nullopt;
            }
        }
    }

    auto shader = compiler.Compile();
    if (!shader) {
        return std::nullopt;
    }
    const auto handle = compiler.Handle();
    if (spvc_compiler_msl_needs_swizzle_buffer(handle)) {
        error = "Metal shader requires unsupported texture swizzle data";
        return std::nullopt;
    }
    constexpr ResourceClass classes[]{
        {SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, Kind::UniformBuffer},
        {SPVC_RESOURCE_TYPE_STORAGE_BUFFER, Kind::StorageBuffer},
        {SPVC_RESOURCE_TYPE_PUSH_CONSTANT, Kind::PushConstants},
        {SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, Kind::Texture},
        {SPVC_RESOURCE_TYPE_STORAGE_IMAGE, Kind::StorageTexture},
        {SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS, Kind::Sampler},
        {SPVC_RESOURCE_TYPE_SAMPLED_IMAGE, Kind::SampledTexture},
    };
    const auto is_shadgt_aux_data = [&](spvc_type type) {
        constexpr std::array offsets{0u, 4u, 8u, 12u, 16u, 32u, 48u, 56u, 64u};
        constexpr std::array widths{1u, 1u, 1u, 1u, 4u, 4u, 2u, 2u, 2u};
        if (spvc_type_get_basetype(type) != SPVC_BASETYPE_STRUCT ||
            spvc_type_get_num_member_types(type) != offsets.size()) {
            return false;
        }
        for (unsigned i = 0; i < offsets.size(); ++i) {
            unsigned offset = 0;
            const auto member = spvc_compiler_get_type_handle(handle, spvc_type_get_member_type(type, i));
            if (spvc_compiler_type_struct_member_offset(handle, type, i, &offset) != SPVC_SUCCESS ||
                offset != offsets[i] ||
                spvc_type_get_basetype(member) != (i < 4 ? SPVC_BASETYPE_FP32 : SPVC_BASETYPE_UINT32) ||
                spvc_type_get_vector_size(member) != widths[i] || spvc_type_get_columns(member) != 1 ||
                spvc_type_get_num_array_dimensions(member) != 0) {
                return false;
            }
        }
        return true;
    };
    std::vector<MetalTessellationBinding> resources;
    for (const auto [type, kind] : classes) {
        const spvc_reflected_resource* list = nullptr;
        std::size_t count = 0;
        if (!compiler.Check(spvc_resources_get_resource_list_for_type(compiler.Resources(), type,
                                                                     &list, &count),
                            "reflect Metal descriptor bindings")) {
            return std::nullopt;
        }
        for (const auto& resource : std::span{list, count}) {
            const bool push = kind == Kind::PushConstants;
            const auto index = spvc_compiler_msl_get_automatic_resource_binding(handle, resource.id);
            if (index == ~0u || (!push &&
                (!spvc_compiler_has_decoration(handle, resource.id, SpvDecorationDescriptorSet) ||
                 !spvc_compiler_has_decoration(handle, resource.id, SpvDecorationBinding)))) {
                error = "Shader resource has no Metal slot or guest descriptor binding";
                return std::nullopt;
            }
            const auto set = push ? SPVC_MSL_PUSH_CONSTANT_DESC_SET
                                  : spvc_compiler_get_decoration(handle, resource.id, SpvDecorationDescriptorSet);
            const auto binding = push ? SPVC_MSL_PUSH_CONSTANT_BINDING
                                      : spvc_compiler_get_decoration(handle, resource.id, SpvDecorationBinding);
            const auto descriptor = spvc_compiler_get_type_handle(handle, resource.type_id);
            unsigned array_count = 1;
            for (unsigned i = 0; i < spvc_type_get_num_array_dimensions(descriptor); ++i) {
                const auto length = spvc_type_get_array_dimension(descriptor, i);
                if (!spvc_type_array_dimension_is_literal(descriptor, i) ||
                    length == 0 || length > std::numeric_limits<unsigned>::max() / array_count) {
                    error = "Shader resource has an unsupported descriptor array";
                    return std::nullopt;
                }
                array_count *= length;
            }
            std::optional<std::uint32_t> sampler;
            if (kind == Kind::SampledTexture) {
                const auto secondary =
                    spvc_compiler_msl_get_automatic_resource_binding_secondary(handle, resource.id);
                if (secondary == ~0u) {
                    error = "Combined shader resource has no Metal sampler slot";
                    return std::nullopt;
                }
                sampler = secondary;
            }
            bool writable = kind == Kind::StorageBuffer || kind == Kind::StorageTexture;
            bool runtime_array_at_zero = false;
            if (kind == Kind::StorageBuffer) {
                const auto block = spvc_compiler_get_type_handle(handle, resource.base_type_id);
                if (spvc_type_get_num_member_types(block) == 1) {
                    const auto member = spvc_compiler_get_type_handle(handle, spvc_type_get_member_type(block, 0));
                    unsigned offset = 0;
                    runtime_array_at_zero = spvc_type_get_num_array_dimensions(member) == 1 &&
                        spvc_type_array_dimension_is_literal(member, 0) &&
                        spvc_type_get_array_dimension(member, 0) == 0 &&
                        spvc_compiler_type_struct_member_offset(handle, block, 0, &offset) == SPVC_SUCCESS && !offset;
                }
                const SpvDecoration* decorations = nullptr;
                std::size_t decoration_count = 0;
                if (!compiler.Check(spvc_compiler_get_buffer_block_decorations(handle, resource.id,
                                                                               &decorations, &decoration_count),
                                    "reflect storage buffer access")) {
                    return std::nullopt;
                }
                const auto flags = std::span{decorations, decoration_count};
                writable = std::ranges::find(flags, SpvDecorationNonWritable) == flags.end();
                if (guest_readonly && writable && !(set == 0 && generated_output == binding)) {
                    error = kUnsupportedGraphicsWrite;
                    return std::nullopt;
                }
            }
            resources.push_back({
                kind, set, binding, index, sampler, array_count,
                push && is_shadgt_aux_data(spvc_compiler_get_type_handle(handle, resource.base_type_id)),
                writable, runtime_array_at_zero,
            });
        }
    }
    return MetalTessellationMslStage{std::move(*shader), std::move(resources),
                                    static_cast<bool>(spvc_compiler_msl_needs_buffer_size_buffer(handle))};
}

bool SetBufferSlots(const MetalSpirvCompiler& shader) {
    return shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_INDEX_BUFFER_INDEX, Slots::index) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_INPUT_BUFFER_INDEX, Slots::control_point_input) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_PATCH_INPUT_BUFFER_INDEX, Slots::patch_constant_input) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, Slots::sizes) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_TESS_FACTOR_OUTPUT_BUFFER_INDEX, Slots::factors) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_PATCH_OUTPUT_BUFFER_INDEX, Slots::patch_constant_output) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_SHADER_OUTPUT_BUFFER_INDEX, Slots::control_point_output) &&
           shader.SetUint(SPVC_COMPILER_OPTION_MSL_INDIRECT_PARAMS_BUFFER_INDEX, Slots::hull_parameters);
}

} // namespace

bool ValidateMetalRasterVertex(const MetalSpirvCompiler& shader, std::string& error) {
    const spvc_reflected_resource* list = nullptr;
    std::size_t count = 0;
    if (!shader.Check(spvc_resources_get_resource_list_for_type(shader.Resources(),
                          SPVC_RESOURCE_TYPE_STAGE_INPUT, &list, &count), "reflect vertex inputs")) {
        return false;
    }
    if (count != 0) {
        error = "Vertex shader requires an unsupported vertex attribute at location " +
                std::to_string(spvc_compiler_get_decoration(shader.Handle(), list[0].id,
                                                            SpvDecorationLocation));
        return false;
    }
    return true;
}

namespace {

struct FragmentColorInterface {
    std::uint32_t locations = 0;
    bool dual_source = false;
};

std::optional<FragmentColorInterface> ReadFragmentColorInterface(
    const MetalSpirvCompiler& shader, bool guest, std::string& error) {
    const auto compiler = shader.Handle();
    const SpvExecutionMode* modes = nullptr;
    const spvc_reflected_resource* list = nullptr;
    std::size_t mode_count = 0;
    std::size_t count = 0;
    if (!shader.Check(spvc_compiler_get_execution_modes(compiler, &modes, &mode_count),
                      "reflect fragment execution modes") ||
        !shader.Check(spvc_resources_get_resource_list_for_type(shader.Resources(),
                          SPVC_RESOURCE_TYPE_STAGE_OUTPUT, &list, &count), "reflect fragment outputs")) {
        return std::nullopt;
    }
    const auto execution_modes = std::span{modes, mode_count};
    if (std::ranges::find(execution_modes, SpvExecutionModeOriginUpperLeft) == execution_modes.end()) {
        error = "Fragment shader requires OriginUpperLeft";
        return std::nullopt;
    }
    if (!guest && count != 1) {
        error = "Fragment shader requires one color output at location 0, index 0";
        return std::nullopt;
    }
    FragmentColorInterface outputs;
    for (const auto& resource : std::span{list, count}) {
        const auto location = spvc_compiler_get_decoration(compiler, resource.id, SpvDecorationLocation);
        const auto index = spvc_compiler_get_decoration(compiler, resource.id, SpvDecorationIndex);
        if (!spvc_compiler_has_decoration(compiler, resource.id, SpvDecorationLocation) ||
            spvc_compiler_get_decoration(compiler, resource.id, SpvDecorationComponent) != 0 ||
            location >= 8 || index > 1 || (index != 0 && location != 0) ||
            (!guest && (location != 0 || index != 0))) {
            error = "Unsupported fragment color output location, component, or index";
            return std::nullopt;
        }
        const auto bit = 1u << location;
        if (index == 0 ? (outputs.locations & bit) != 0 : outputs.dual_source) {
            error = "Duplicate fragment color output location and index";
            return std::nullopt;
        }
        const auto type = spvc_compiler_get_type_handle(compiler, resource.type_id);
        if (spvc_type_get_basetype(type) != SPVC_BASETYPE_FP32 || spvc_type_get_columns(type) != 1 ||
            spvc_type_get_num_array_dimensions(type) != 0 ||
            (!guest && spvc_type_get_vector_size(type) != 4)) {
            error = guest ? "Fragment shader color output at location " + std::to_string(location) +
                                " must use 32-bit floating point"
                          : "Fragment shader color output at location 0 must be a float4";
            return std::nullopt;
        }
        if (index == 0) {
            outputs.locations |= bit;
        } else {
            outputs.dual_source = true;
        }
    }
    if (outputs.dual_source && outputs.locations != 1u) {
        error = "Dual-source fragment output requires a pair at color location 0";
        return std::nullopt;
    }
    return outputs;
}

} // namespace

std::optional<bool> CheckMetalRasterFragmentColor(const MetalSpirvCompiler& shader,
                                                  bool guest, std::string& error) {
    const auto outputs = ReadFragmentColorInterface(shader, guest, error);
    if (!outputs) return std::nullopt;
    return outputs->locations != 0;
}

namespace {

// SPIR-V -> MSL translation is a pure function of the stage words and these flags, and it
// dominates new-pipeline cost (spirv-opt + SPIRV-Cross). Render-state variants of one
// program, and worker-thread warming, reuse a single translation. Thread-safe.
template <typename Value>
class TranslationMemo {
public:
    std::optional<Value> Find(const std::vector<std::uint32_t>& key, std::uint64_t hash) {
        std::lock_guard lock(mutex_);
        const auto [b, e] = entries_.equal_range(hash);
        for (auto it = b; it != e; ++it) {
            if (it->second.key == key) return *it->second.value;
        }
        return std::nullopt;
    }
    void Insert(std::vector<std::uint32_t> key, std::uint64_t hash, const Value& value) {
        std::lock_guard lock(mutex_);
        const auto [b, e] = entries_.equal_range(hash);
        for (auto it = b; it != e; ++it) {
            if (it->second.key == key) return;
        }
        const auto cost = key.size();
        if (words_ + cost > kMaxWords) {
            entries_.clear();
            words_ = 0;
        }
        words_ += cost;
        entries_.emplace(hash, Entry{std::move(key), std::make_shared<const Value>(value)});
    }

private:
    static constexpr std::size_t kMaxWords = 32ull << 20; // 128 MiB of key words
    struct Entry {
        std::vector<std::uint32_t> key;
        std::shared_ptr<const Value> value;
    };
    std::mutex mutex_;
    std::unordered_multimap<std::uint64_t, Entry> entries_;
    std::size_t words_ = 0;
};

struct TranslationKey {
    std::vector<std::uint32_t> words;
    void Add(std::span<const std::uint32_t> span) {
        words.push_back(static_cast<std::uint32_t>(span.size()));
        words.insert(words.end(), span.begin(), span.end());
    }
    void Add(std::uint32_t value) { words.push_back(value); }
    std::uint64_t Hash() const {
        std::uint64_t h = 14695981039346656037ull;
        for (const auto w : words) {
            h ^= w;
            h *= 1099511628211ull;
        }
        return h;
    }
};

// Persistent disk + in-memory per-stage cache for SPIR-V -> MSL translation.
// Keyed by stage kind, extra option word (flip_y or output binding), word count, and dual 64-bit hashes.
using StageDiskKey = MetalRasterStageId;

struct StageDiskKeyHash {
    std::size_t operator()(const StageDiskKey& k) const noexcept {
        return static_cast<std::size_t>(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull) ^
                                        (std::uint64_t{k.kind_extra} << 32) ^ k.words);
    }
};

struct CachedStageMsl {
    MetalTessellationMslStage stage{};
    std::uint32_t fragment_color_outputs = 0;
    bool fragment_dual_source = false;
};

using namespace stage_file;

StageDiskKey MakeStageDiskKey(std::uint32_t kind, std::uint32_t extra, std::span<const std::uint32_t> spirv) noexcept {
    std::uint64_t h1 = 0xcbf29ce484222325ull ^ (std::uint64_t{kind} << 32) ^ extra;
    std::uint64_t h2 = 0x84222325cbf29ce4ull ^ (std::uint64_t{extra} << 32) ^ kind;
    for (const std::uint32_t w : spirv) {
        h1 ^= w;
        h1 *= 0x100000001b3ull;
        h2 ^= (std::uint64_t{w} + 0x9e3779b97f4a7c15ull + (h2 << 6) + (h2 >> 2));
        h2 *= 0xbf58476d1ce4e5b9ull;
        h2 ^= (h2 >> 31);
    }
    return StageDiskKey{h1, h2, static_cast<std::uint32_t>(spirv.size()), (kind << 24) | (extra & 0x00ffffffu)};
}

class SpirvMslDiskCache {
public:
    static constexpr std::uint32_t kMagic = kMslMagic;
    static constexpr std::uint32_t kPackedMagic = kPackedMslMagic;
    // Several race grids can exceed 64K distinct translations. Only the
    // index is resident, so bound it separately from the V1 payload and
    // the in-memory fallback used when storage is unavailable or full.
    static constexpr std::size_t kMaxDiskEntries = 262144;
    static constexpr off_t kMaxDiskBytes = off_t{8} << 30;
    static constexpr std::size_t kMaxMemoryEntries = 65536;

    void Open(const std::filesystem::path& directory, bool read_only,
              const std::filesystem::path& raster_seed = {}) {
        std::unique_lock lock(mutex_);
        seed_.reset();
        if (!directory.empty() && raster_seed.is_absolute() && raster_seed != directory) {
            seed_ = std::make_unique<SpirvMslDiskCache>();
            seed_->Open(raster_seed, true);
        }
        file_.reset();
        records_.clear();
        compute_keys_.clear();
        memory_.clear();
        memory_bytes_ = 0;
        writable_ = false;
        graphics_full_ = false;
        packed_ = false;
        if (directory.empty()) return;
        std::error_code ec;
        if (!read_only) std::filesystem::create_directories(directory, ec);
        if (ec) return;
        const auto legacy = directory / "armgt_spirv_msl_v1.bin";
        const auto packed = directory / "armgt_spirv_msl_v2.bin";
        limit_ = StageFileLimit();
        const auto format = UsePackedStageFile(legacy, packed, limit_.has_value());
        if (!format) return;
        packed_ = *format;
        const auto& path = packed_ ? packed : legacy;
        const auto expected = packed_ ? kPackedMagic : kMagic;
        if (read_only) {
            // Preparing a private seed must never repair a torn tail or
            // replace the live game's optional index.
            const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
            if (fd < 0) return;
            file_.reset(::fdopen(fd, "rb"));
            if (!file_) ::close(fd);
        } else {
            if (!limit_ || *limit_ >= sizeof(kMagic)) file_.reset(std::fopen(path.c_str(), "a+b"));
            if (file_) writable_ = ::flock(::fileno(file_.get()), LOCK_EX | LOCK_NB) == 0;
            else file_.reset(std::fopen(path.c_str(), "rb"));
        }
        if (!file_) return;

        // The index and positional reads share this inode even if the cache path is replaced.
        const int fd = ::fileno(file_.get());
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            writable_ = false;
            return;
        }
        if (!st.st_size && writable_) {
            writable_ = std::fwrite(&expected, 1, sizeof(expected), file_.get()) == sizeof(expected) &&
                        std::fflush(file_.get()) == 0;
            return;
        }
        off_t pos = 0;
        std::uint32_t magic = 0;
        if (!ReadStageBytes(fd, pos, &magic, sizeof(magic)) || magic != expected) {
            writable_ = false;
            return;
        }
        MetalStageIndex<kStageHeaderBytes> index(path, fd);
        const bool indexed = index.Load([this](const std::byte* data) -> std::size_t {
            StageRecordHeader h{};
            std::memcpy(&h, data, kStageHeaderBytes);
            return h.Valid(packed_) ? kStageHeaderBytes + StagePayloadBytes(h) : 0;
        });
        while (pos < st.st_size && records_.size() < kMaxDiskEntries) {
            StageRecordHeader h{};
            const off_t record_start = pos;
            if (indexed) {
                if (!index.Next(&h)) break;
                pos += kStageHeaderBytes;
            } else if (!ReadStageBytes(fd, pos, &h, kStageHeaderBytes) || !h.Valid(packed_) ||
                       static_cast<off_t>(StagePayloadBytes(h)) > st.st_size - pos) {
                // Earlier complete records are still usable. A torn tail (process killed mid-append)
                // is cut off so the cache stays writable; otherwise every later run would miss.
                if (!writable_ || ::ftruncate(fd, record_start) != 0) writable_ = false;
                break;
            }
            index.Add(&h);
            const bool inserted = records_.try_emplace(h.key, Record{pos, h}).second;
            if (inserted && (h.key.kind_extra >> 24) == kStageKindCompute &&
                compute_keys_.size() < kMaxComputeWarmup) {
                compute_keys_.push_back(h.key);
            }
            pos += static_cast<off_t>(StagePayloadBytes(h));
        }
        if (writable_ && !limit_ && pos == st.st_size) index.Save();
        if (limit_ && st.st_size >= 0) {
            graphics_full_ = static_cast<std::uint64_t>(st.st_size) >= GraphicsMslLimit(*limit_);
        }
        if (writable_) writable_ = ::fseeko(file_.get(), 0, SEEK_END) == 0;
    }

    std::vector<StageDiskKey> ComputeKeys() const {
        std::shared_lock lock(mutex_);
        return compute_keys_;
    }

    bool OnDisk(const MetalRasterStagePair& pair) const {
        std::shared_lock lock(mutex_);
        const auto has = [&](const StageDiskKey& key) {
            return records_.contains(key) || (seed_ && seed_->records_.contains(key));
        };
        return has(pair.vertex) && (pair.fragment == StageDiskKey{} || has(pair.fragment));
    }

    std::optional<CachedStageMsl> Find(const StageDiskKey& key) const {
        std::shared_lock lock(mutex_);
        if (const auto it = memory_.find(key); it != memory_.end()) return it->second;
        const auto it = records_.find(key);
        if (it == records_.end()) {
            // An existing installation keeps its original writable cache.
            // Bundled vertices and fragments can still fill missing entries
            // without concatenating, migrating or replacing either file.
            const auto kind = key.kind_extra >> 24;
            if (seed_ && (kind == kStageKindVertex || kind == kStageKindFragment))
                return seed_->Find(key);
            return std::nullopt;
        }
        const auto& h = it->second.header;
        off_t pos = it->second.payload;
        const int fd = ::fileno(file_.get());
        // The data file remains authoritative for every lazy lookup.
        off_t start = pos - static_cast<off_t>(kStageHeaderBytes);
        StageRecordHeader actual{};
        if (!ReadStageBytes(fd, start, &actual, kStageHeaderBytes) ||
            std::memcmp(&actual, &h, kStageHeaderBytes) != 0) return std::nullopt;
        CachedStageMsl val{};
        val.stage.shader.entry_point.resize(h.ep_len);
        if (!ReadStageBytes(fd, pos, val.stage.shader.entry_point.data(), h.ep_len)) return std::nullopt;
        auto& source = val.stage.shader.source;
        if (h.flags & StageRecordHeader::kPackedSource) {
            std::vector<std::uint8_t> block(h.src_len);
            if (!ReadStageBytes(fd, pos, block.data(), block.size()) ||
                !stage_payload::UnpackSource(block, source)) return std::nullopt;
        } else {
            source.resize(h.src_len);
            if (!ReadStageBytes(fd, pos, source.data(), source.size())) return std::nullopt;
        }
        std::vector<StageDiskBinding> bindings(h.res_count);
        if (!ReadStageBytes(fd, pos, bindings.data(), bindings.size() * sizeof(StageDiskBinding))) {
            return std::nullopt;
        }
        const std::uint32_t stage_kind = key.kind_extra >> 24;
        if (stage_kind == kStageKindFragment || stage_kind == kStageKindTessFragment) {
            NormalizeMetalFragmentSource(val.stage.shader.source);
        }
        val.stage.uses_buffer_sizes = (h.flags & 1u) != 0;
        val.fragment_dual_source = (h.flags & 2u) != 0;
        val.fragment_color_outputs = h.fragment_outputs;
        val.stage.resources.reserve(h.res_count);
        for (const auto& db : bindings) {
            auto& b = val.stage.resources.emplace_back();
            b.kind = static_cast<MetalTessellationResourceKind>(db.kind);
            b.descriptor_set = db.set;
            b.descriptor_binding = db.binding;
            b.metal_index = db.metal_index;
            if (db.flags & 1u) b.sampler_index = db.sampler_index;
            b.count = db.count;
            b.shadgt_aux_data = (db.flags & 2u) != 0;
            b.writable = (db.flags & 4u) != 0;
            b.runtime_array_at_zero = (db.flags & 8u) != 0;
        }
        return val;
    }

    void Insert(const StageDiskKey& key, const CachedStageMsl& val) {
        const auto& stage = val.stage;
        if (stage.shader.entry_point.size() > 1024 || stage.shader.source.size() > stage_payload::kMaxSource ||
            stage.resources.size() > 512 || stage.shader.entry_point.empty() || stage.shader.source.empty()) return;
        StageRecordHeader h{key, static_cast<std::uint32_t>(stage.shader.entry_point.size()),
            static_cast<std::uint32_t>(stage.shader.source.size()), static_cast<std::uint32_t>(stage.resources.size()),
            val.fragment_color_outputs, static_cast<std::uint8_t>((stage.uses_buffer_sizes ? 1u : 0u) |
                                                                 (val.fragment_dual_source ? 2u : 0u))};
        const auto bytes = StagePayloadBytes(h);
        const bool compute = (key.kind_extra >> 24) == kStageKindCompute;
        bool try_pack;
        {
            std::shared_lock lock(mutex_);
            if (records_.contains(key) || memory_.contains(key)) return;
            if (!writable_ || (!compute && graphics_full_) || records_.size() >= kMaxDiskEntries) {
                // Avoid packing and copying a disk record that cannot be appended.
                lock.unlock();
                std::unique_lock write_lock(mutex_);
                if (!records_.contains(key) && !memory_.contains(key)) RememberLocked(key, val, bytes);
                return;
            }
            try_pack = packed_;
        }
        const auto block = try_pack ? stage_payload::PackSource(stage.shader.source) : std::vector<std::uint8_t>{};
        if (!block.empty()) {
            h.flags |= StageRecordHeader::kPackedSource;
            h.src_len = static_cast<std::uint32_t>(block.size());
        }
        // Build the contiguous on-disk record BEFORE taking the exclusive lock so concurrent
        // compiler threads reading the cache never stall on serialization or multiple syscalls.
        std::vector<std::byte> wire;
        wire.resize(kStageHeaderBytes + h.ep_len + h.src_len + stage.resources.size() * sizeof(StageDiskBinding));
        std::size_t off = 0;
        const auto pack = [&](const void* data, std::size_t bytes) {
            if (bytes) {
                std::memcpy(wire.data() + off, data, bytes);
                off += bytes;
            }
        };
        pack(&h, kStageHeaderBytes);
        pack(stage.shader.entry_point.data(), h.ep_len);
        if (block.empty()) pack(stage.shader.source.data(), h.src_len);
        else pack(block.data(), block.size());
        for (const auto& b : stage.resources) {
            const StageDiskBinding db{static_cast<std::uint32_t>(b.kind), b.descriptor_set, b.descriptor_binding,
                b.metal_index, b.sampler_index.value_or(0u), b.count,
                static_cast<std::uint8_t>((b.sampler_index ? 1u : 0u) | (b.shadgt_aux_data ? 2u : 0u) |
                                          (b.writable ? 4u : 0u) | (b.runtime_array_at_zero ? 8u : 0u))};
            pack(&db, sizeof(db));
        }
        std::unique_lock lock(mutex_);
        if (records_.contains(key) || memory_.contains(key)) return;
        if (writable_ && (compute || !graphics_full_) && (packed_ || block.empty()) &&
            records_.size() < kMaxDiskEntries) {
            auto* file = file_.get();
            const auto start = ::ftello(file);
            const auto ceiling = limit_ && !compute ? GraphicsMslLimit(*limit_) : limit_.value_or(kMaxDiskBytes);
            if (start < 0) {
                writable_ = false;
            } else if (!FitsStageFile(ceiling, start, wire.size())) {
                // An oversized record is not an I/O failure. A smaller
                // compute kernel can still fit in the remaining space.
                if (!compute) graphics_full_ = true;
            } else {
                writable_ = std::fwrite(wire.data(), 1, wire.size(), file) == wire.size() &&
                            std::fflush(file) == 0;
                if (writable_) {
                    records_.emplace(key, Record{start + static_cast<off_t>(kStageHeaderBytes), h});
                    return;
                }
            }
        }
        RememberLocked(key, val, bytes);
    }

private:
    void RememberLocked(const StageDiskKey& key, const CachedStageMsl& val, std::size_t bytes) {
        constexpr std::size_t kMemoryLimit = 32u * 1024u * 1024u;
        if (memory_bytes_ + bytes > kMemoryLimit || memory_.size() == kMaxMemoryEntries) {
            memory_.clear();
            memory_bytes_ = 0;
        }
        memory_.emplace(key, val);
        memory_bytes_ += bytes;
    }

    struct Record {
        off_t payload;
        StageRecordHeader header;
    };
    mutable std::shared_mutex mutex_;
    std::unique_ptr<SpirvMslDiskCache> seed_;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    bool writable_ = false;
    bool graphics_full_ = false;
    bool packed_ = false;
    std::optional<std::uint64_t> limit_;
    std::unordered_map<StageDiskKey, Record, StageDiskKeyHash> records_;
    static constexpr std::size_t kMaxComputeWarmup = 256;
    std::vector<StageDiskKey> compute_keys_;
    std::unordered_map<StageDiskKey, CachedStageMsl, StageDiskKeyHash> memory_;
    std::size_t memory_bytes_ = 0;
};

SpirvMslDiskCache& GetSpirvMslDiskCache() {
    static SpirvMslDiskCache cache;
    return cache;
}

std::optional<MetalTessellationMslStage> PrepareGuestVertexStage(
    std::span<const std::uint32_t> spirv, bool flip_vertex_y, std::string& error) {
    const auto key = MakeStageDiskKey(kStageKindVertex, flip_vertex_y ? 1u : 0u, spirv);
    if (auto hit = GetSpirvMslDiskCache().Find(key)) {
        return std::move(hit->stage);
    }
    const auto vertex = MetalSpirvCompiler::Create(spirv, SpvExecutionModelVertex, "Vertex shader", error);
    if (!vertex || !ValidateMetalRasterVertex(*vertex, error) ||
        !vertex->SetBool(SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, flip_vertex_y) ||
        !vertex->SetUint(SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, Slots::sizes)) {
        return std::nullopt;
    }
    auto vertex_msl = CompileStage(*vertex, error, true);
    if (!vertex_msl) return std::nullopt;
    if (spvc_compiler_msl_is_rasterization_disabled(vertex->Handle())) {
        error = "Vertex shader resulted in rasterization-disabled MSL";
        return std::nullopt;
    }
    GetSpirvMslDiskCache().Insert(key, CachedStageMsl{*vertex_msl, 0u, false});
    return vertex_msl;
}

std::optional<CachedStageMsl> PrepareGuestFragmentStage(
    std::span<const std::uint32_t> spirv, std::string& error) {
    const auto key = MakeStageDiskKey(kStageKindFragment, 0u, spirv);
    if (auto hit = GetSpirvMslDiskCache().Find(key)) {
        return hit;
    }
    const auto fragment = MetalSpirvCompiler::Create(spirv, SpvExecutionModelFragment, "Fragment shader", error);
    if (!fragment || !fragment->SetUint(SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, Slots::sizes)) {
        return std::nullopt;
    }
    const auto outputs = ReadFragmentColorInterface(*fragment, true, error);
    if (!outputs) return std::nullopt;
    auto fragment_msl = CompileStage(*fragment, error, true);
    if (!fragment_msl) return std::nullopt;
    CachedStageMsl cached{std::move(*fragment_msl), outputs->locations, outputs->dual_source};
    GetSpirvMslDiskCache().Insert(key, cached);
    return cached;
}

} // namespace

std::optional<MetalMslSource> PrepareGuestFragmentHint(
    std::span<const std::uint32_t> words, std::string& error) {
    auto result = PrepareGuestFragmentStage(words, error);
    if (!result) return {};
    return std::move(result->stage.shader);
}

std::optional<MetalTessellationMslStage> PrepareCompanionFragmentStage(
    std::span<const std::uint32_t> words) {
    if (words.empty()) return {};
    std::string ignored;
    auto result = PrepareGuestFragmentStage(words, ignored);
    if (!result || result->fragment_color_outputs != 3 || result->fragment_dual_source) return {};
    return std::move(result->stage);
}

void OpenMetalSpirvMslCache(const std::filesystem::path& directory, bool read_only,
                           const std::filesystem::path& raster_seed) {
    GetSpirvMslDiskCache().Open(directory, read_only, raster_seed);
}

void VisitCachedMetalComputeShaders(const std::function<bool(const MetalMslSource&)>& visitor) {
    auto& cache = GetSpirvMslDiskCache();
    for (const auto& key : cache.ComputeKeys()) {
        const auto stage = cache.Find(key);
        if (stage && !visitor(stage->stage.shader)) break;
    }
}

MetalRasterStagePair IdentifyRasterStages(const MetalRasterPrograms& programs) {
    if (!programs.guest_bindings || programs.vertex.empty()) return {};
    return {MakeStageDiskKey(kStageKindVertex, programs.flip_vertex_y ? 1u : 0u, programs.vertex),
            programs.fragment.empty() ? StageDiskKey{} : MakeStageDiskKey(kStageKindFragment, 0u, programs.fragment)};
}

bool RasterStagesOnDisk(const MetalRasterStagePair& stages) {
    return GetSpirvMslDiskCache().OnDisk(stages);
}

std::optional<MetalGuestRasterMslPrograms> FindRecordedRasterStages(const MetalRasterStagePair& stages) {
    if (!stages.vertex.words || (stages.vertex.kind_extra & ~1u) != (kStageKindVertex << 24)) {
        return std::nullopt;
    }
    auto& cache = GetSpirvMslDiskCache();
    auto vertex = cache.Find(stages.vertex);
    if (!vertex) return std::nullopt;
    if (stages.fragment == StageDiskKey{}) {
        return MetalGuestRasterMslPrograms{.vertex = std::move(vertex->stage), .fragment = std::nullopt};
    }
    if (!stages.fragment.words || stages.fragment.kind_extra != (kStageKindFragment << 24)) {
        return std::nullopt;
    }
    auto fragment = cache.Find(stages.fragment);
    if (!fragment) return std::nullopt;
    AddFirstCornerOutputs(vertex->stage.shader.source, fragment->stage.shader.source);
    return MetalGuestRasterMslPrograms{std::move(vertex->stage), std::move(fragment->stage),
                                       fragment->fragment_color_outputs, fragment->fragment_dual_source};
}

std::optional<MetalGuestRasterMslPrograms> PrepareMetalGuestRasterPrograms(
    const MetalRasterPrograms& programs, std::string& error) {
    error.clear();
    auto vertex_msl = PrepareGuestVertexStage(programs.vertex, programs.flip_vertex_y, error);
    if (!vertex_msl) return std::nullopt;
    MetalGuestRasterMslPrograms result{.vertex = std::move(*vertex_msl), .fragment = std::nullopt};
    if (programs.fragment.empty()) return result;
    auto fragment_cached = PrepareGuestFragmentStage(programs.fragment, error);
    if (!fragment_cached) return std::nullopt;
    result.fragment = std::move(fragment_cached->stage);
    AddFirstCornerOutputs(result.vertex.shader.source, result.fragment->shader.source);
    result.fragment_color_outputs = fragment_cached->fragment_color_outputs;
    result.fragment_dual_source = fragment_cached->fragment_dual_source;
    return result;
}

std::optional<MetalTessellationMslStage> PrepareMetalGuestComputeStage(
    std::span<const std::uint32_t> spirv, std::string& error) {
    error.clear();
    const auto key = MakeStageDiskKey(kStageKindCompute, 0u, spirv);
    if (auto hit = GetSpirvMslDiskCache().Find(key)) {
        return std::move(hit->stage);
    }
    const auto compute = MetalSpirvCompiler::Create(spirv, SpvExecutionModelGLCompute,
                                                    "Compute shader", error);
    if (!compute || !SetBufferSlots(*compute)) {
        return std::nullopt;
    }
    auto stage = CompileStage(*compute, error, false);
    if (stage) GetSpirvMslDiskCache().Insert(key, CachedStageMsl{*stage, 0u, false});
    return stage;
}

std::optional<MetalGeometryMslPrograms> PrepareMetalGeometryPrograms(
    const MetalVerifiedGeometryPrograms& programs, bool flip_vertex_y, std::string& error) {
    error.clear();
    const auto compute = [&](std::span<const std::uint32_t> spirv, const char* stage,
                             unsigned output) -> std::optional<MetalTessellationMslStage> {
        const auto key = MakeStageDiskKey(kStageKindGeomCompute, output, spirv);
        if (auto hit = GetSpirvMslDiskCache().Find(key)) {
            return std::move(hit->stage);
        }
        const auto shader = MetalSpirvCompiler::Create(spirv, SpvExecutionModelGLCompute, stage, error);
        if (!shader || !shader->SetUint(SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, Slots::sizes)) {
            return std::nullopt;
        }
        const auto handle = shader->Handle();
        if (spvc_compiler_get_execution_mode_argument_by_index(handle, SpvExecutionModeLocalSize, 0) != 64 ||
            spvc_compiler_get_execution_mode_argument_by_index(handle, SpvExecutionModeLocalSize, 1) != 1 ||
            spvc_compiler_get_execution_mode_argument_by_index(handle, SpvExecutionModeLocalSize, 2) != 1) {
            error = std::string(stage) + " must use a 64 × 1 × 1 workgroup";
            return std::nullopt;
        }
        auto msl = CompileStage(*shader, error, true, output);
        if (msl) GetSpirvMslDiskCache().Insert(key, CachedStageMsl{*msl, 0u, false});
        return msl;
    };
    auto export_msl = compute(programs.export_stage.program.spirv, "Export shader",
                              programs.layout.es_output_binding);
    if (!export_msl) return std::nullopt;
    auto geometry_msl = compute(programs.geometry_stage.program.spirv, "Geometry shader",
                                programs.layout.gs_output_binding);
    if (!geometry_msl) return std::nullopt;
    auto raster = PrepareMetalGuestRasterPrograms({
        .vertex = programs.vertex_pull_spirv, .fragment = programs.fragment.program.spirv,
        .guest_bindings = true, .flip_vertex_y = flip_vertex_y,
    }, error);
    if (!raster) return std::nullopt;
    return MetalGeometryMslPrograms{std::move(*export_msl), std::move(*geometry_msl), std::move(*raster)};
}

namespace {
std::optional<MetalTessellationMslPrograms> PrepareMetalTessellationProgramsUncached(
    const MetalTessellationPrograms& programs, std::string& error) {
    error.clear();
    if (programs.input_control_points == 0 || programs.input_control_points > kMaxControlPoints) {
        error = "Tessellation input control-point count is outside [1, 32]";
        return std::nullopt;
    }
    auto vertex = MetalSpirvCompiler::Create(programs.vertex, SpvExecutionModelVertex, "Local shader", error);
    if (!vertex) return std::nullopt;
    auto hull = MetalSpirvCompiler::Create(programs.hull, SpvExecutionModelTessellationControl, "Hull shader", error);
    if (!hull) return std::nullopt;
    auto domain = MetalSpirvCompiler::Create(programs.domain, SpvExecutionModelTessellationEvaluation,
                                            "Domain shader", error);
    if (!domain) return std::nullopt;
    auto fragment = MetalSpirvCompiler::Create(programs.fragment, SpvExecutionModelFragment,
                                              "Fragment shader", error);
    if (!fragment) return std::nullopt;

    const unsigned output_count =
        spvc_compiler_get_execution_mode_argument(hull->Handle(), SpvExecutionModeOutputVertices);
    const SpvExecutionMode* modes = nullptr;
    std::size_t count = 0;
    if (!domain->Check(spvc_compiler_get_execution_modes(domain->Handle(), &modes, &count),
                       "reflect tessellation domain modes")) {
        return std::nullopt;
    }
    const auto has_mode = [modes = std::span{modes, count}](SpvExecutionMode mode) {
        return std::ranges::find(modes, mode) != modes.end();
    };
    const bool triangle = has_mode(SpvExecutionModeTriangles);
    const bool quad = has_mode(SpvExecutionModeQuads);
    const bool equal = has_mode(SpvExecutionModeSpacingEqual);
    const bool even = has_mode(SpvExecutionModeSpacingFractionalEven);
    const bool odd = has_mode(SpvExecutionModeSpacingFractionalOdd);
    const bool clockwise = has_mode(SpvExecutionModeVertexOrderCw);
    const bool counter_clockwise = has_mode(SpvExecutionModeVertexOrderCcw);
    if (triangle == quad || equal + even + odd != 1 || clockwise == counter_clockwise ||
        has_mode(SpvExecutionModePointMode) || output_count == 0 || output_count > kMaxControlPoints) {
        error = "Tessellation requires triangle or quad patches, spacing, winding, and a hull output count";
        return std::nullopt;
    }

    constexpr auto input = SPVC_RESOURCE_TYPE_STAGE_INPUT;
    constexpr auto output = SPVC_RESOURCE_TYPE_STAGE_OUTPUT;
    const auto vertex_input = ReadVaryings(*vertex, input, false, {}, error);
    if (!vertex_input) return std::nullopt;
    if (!vertex_input->empty()) {
        error = "Tessellation local shaders must fetch vertex attributes from guest buffers";
        return std::nullopt;
    }
    const auto vertex_output = ReadVaryings(*vertex, output, false, {}, error);
    if (!vertex_output) return std::nullopt;
    const auto hull_input = ReadVaryings(*hull, input, false,
                                         ControlPointArray{programs.input_control_points, false}, error);
    if (!hull_input) return std::nullopt;
    const auto hull_output = ReadVaryings(*hull, output, false, ControlPointArray{output_count, true}, error);
    if (!hull_output) return std::nullopt;
    const auto domain_input = ReadVaryings(*domain, input, false, ControlPointArray{output_count, false}, error);
    if (!domain_input) return std::nullopt;
    const auto patch_output = ReadVaryings(*hull, output, true, {}, error);
    if (!patch_output) return std::nullopt;
    const auto patch_input = ReadVaryings(*domain, input, true, {}, error);
    if (!patch_input) return std::nullopt;
    const auto domain_output = ReadVaryings(*domain, output, false, {}, error);
    if (!domain_output) return std::nullopt;
    const auto fragment_input = ReadVaryings(*fragment, input, false, {}, error);
    if (!fragment_input) return std::nullopt;
    const bool missing_fragment_input = std::ranges::any_of(*fragment_input, [&](auto varying) {
        // The flat copy of an attribute is added to the domain shader's source below.
        if (varying.location >= kFirstCornerLocation) varying.location -= kFirstCornerLocation;
        return std::ranges::find(*domain_output, varying) == domain_output->end();
    });
    if (*vertex_output != *hull_input || *hull_output != *domain_input ||
        std::ranges::any_of(*patch_input, [&](const Varying& v) {
            return std::ranges::find(*patch_output, v) == patch_output->end();
        }) || missing_fragment_input) {
        error = "Tessellation stages have incompatible varying interfaces";
        return std::nullopt;
    }
    if (HasPackedBuiltins(*vertex, SpvStorageClassOutput) ||
        HasPackedBuiltins(*hull, SpvStorageClassInput) || HasPackedBuiltins(*hull, SpvStorageClassOutput) ||
        HasPackedBuiltins(*domain, SpvStorageClassInput)) {
        error = "Packed tessellation stages use unsupported per-control-point builtins";
        return std::nullopt;
    }
    const auto vertex_stride = Float4Stride(*vertex_output, error);
    if (!vertex_stride) return std::nullopt;
    const auto hull_stride = Float4Stride(*hull_output, error);
    if (!hull_stride) return std::nullopt;
    // Metal indexes a packed patch record in both stages. Omit hull exports the
    // domain does not consume so the remaining members have identical offsets.
    if (!patch_input->empty()) {
        for (const auto& varying : *patch_output) {
            if (std::ranges::find(*patch_input, varying) != patch_input->end()) continue;
            if (!hull->Check(spvc_compiler_mask_stage_output_by_location(
                        hull->Handle(), varying.location, varying.component), "mask unused patch export")) {
                return std::nullopt;
            }
        }
    }
    const auto patch_stride = Float4Stride(patch_input->empty() ? *patch_output : *patch_input, error);
    if (!patch_stride) return std::nullopt;
    const bool domain_writes_layer =
        spvc_compiler_has_active_builtin(domain->Handle(), SpvBuiltInLayer, SpvStorageClassOutput);

    // Each SPIR-V stage declares only its own execution modes. Metal needs the paired mode too.
    spvc_compiler_set_execution_mode(hull->Handle(), triangle ? SpvExecutionModeTriangles : SpvExecutionModeQuads);
    spvc_compiler_set_execution_mode_with_arguments(domain->Handle(), SpvExecutionModeOutputVertices,
                                                    output_count, 0, 0);
    auto index_type = SPVC_MSL_INDEX_TYPE_NONE;
    if (programs.index_format) {
        index_type = *programs.index_format == MetalIndexFormat::Uint16
                         ? SPVC_MSL_INDEX_TYPE_UINT16 : SPVC_MSL_INDEX_TYPE_UINT32;
    }
    if (!SetBufferSlots(*vertex) || !SetBufferSlots(*hull) ||
        !SetBufferSlots(*domain) || !SetBufferSlots(*fragment) ||
        !vertex->SetBool(SPVC_COMPILER_OPTION_MSL_VERTEX_FOR_TESSELLATION, true) ||
        !vertex->SetUint(SPVC_COMPILER_OPTION_MSL_VERTEX_INDEX_TYPE, index_type) ||
        !hull->SetBool(SPVC_COMPILER_OPTION_MSL_MULTI_PATCH_WORKGROUP, true) ||
        !domain->SetUint(SPVC_COMPILER_OPTION_MSL_FIXED_SUBGROUP_SIZE, kDomainSimdWidth) ||
        !domain->SetBool(SPVC_COMPILER_OPTION_MSL_RAW_BUFFER_TESE_INPUT, true) ||
        !domain->SetBool(SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, programs.flip_vertex_y)) {
        return std::nullopt;
    }
    auto msl_vertex = CompileStage(*vertex, error);
    if (!msl_vertex) return std::nullopt;
    auto msl_hull = CompileStage(*hull, error);
    if (!msl_hull) return std::nullopt;
    auto msl_domain = CompileStage(*domain, error);
    if (!msl_domain) return std::nullopt;
    auto msl_fragment = CompileStage(*fragment, error);
    if (!msl_fragment) return std::nullopt;
    AddFirstCornerOutputs(msl_domain->shader.source, msl_fragment->shader.source);

    return MetalTessellationMslPrograms{
        std::move(*msl_vertex), std::move(*msl_hull), std::move(*msl_domain), std::move(*msl_fragment),
        triangle ? MetalPatchTopology::Triangle : MetalPatchTopology::Quad,
        equal ? MetalPatchPartition::Integer
              : (even ? MetalPatchPartition::FractionalEven : MetalPatchPartition::FractionalOdd),
        clockwise ? MetalPatchWinding::Clockwise : MetalPatchWinding::CounterClockwise,
        programs.input_control_points, output_count,
        *vertex_stride, *hull_stride, *patch_stride, !patch_input->empty(), domain_writes_layer,
    };
}

} // namespace

std::optional<MetalTessellationMslPrograms> PrepareMetalTessellationPrograms(
    const MetalTessellationPrograms& programs, std::string& error) {
    static TranslationMemo<MetalTessellationMslPrograms> memo;
    TranslationKey key;
    key.Add(programs.vertex);
    key.Add(programs.hull);
    key.Add(programs.domain);
    key.Add(programs.fragment);
    key.Add(programs.input_control_points);
    key.Add(programs.index_format ? 1u + static_cast<std::uint32_t>(*programs.index_format) : 0u);
    key.Add(programs.flip_vertex_y ? 1u : 0u);
    const auto hash = key.Hash();
    if (auto hit = memo.Find(key.words, hash)) {
        error.clear();
        return hit;
    }
    auto& disk = GetSpirvMslDiskCache();
    std::array<StageDiskKey, 5> disk_keys;
    for (std::uint32_t i = 0; i < disk_keys.size(); ++i) {
        const auto kind = kStageKindTessVertex + i;
        // Previously cached domain programs can still contain the illegal input.
        disk_keys[i] = MakeStageDiskKey(kind, kind == kStageKindTessDomain ? kDomainSimdWidth : 0u, key.words);
    }
    if (auto meta = disk.Find(disk_keys[4])) {
        std::array<std::optional<CachedStageMsl>, 4> stages;
        bool complete = true;
        for (std::size_t i = 0; i < stages.size() && complete; ++i) complete = (stages[i] = disk.Find(disk_keys[i])).has_value();
        std::array<unsigned, 10> m{};
        if (complete && std::sscanf(meta->stage.shader.source.c_str(), "%u %u %u %u %u %u %u %u %u %u", &m[0], &m[1],
                                    &m[2], &m[3], &m[4], &m[5], &m[6], &m[7], &m[8], &m[9]) == 10 &&
            m[0] <= 1 && m[1] <= 2 && m[2] <= 1) {
            MetalTessellationMslPrograms cached{
                std::move(stages[0]->stage), std::move(stages[1]->stage), std::move(stages[2]->stage),
                std::move(stages[3]->stage), static_cast<MetalPatchTopology>(m[0]),
                static_cast<MetalPatchPartition>(m[1]), static_cast<MetalPatchWinding>(m[2]),
                m[3], m[4], m[5], m[6], m[7], m[8] != 0, m[9] != 0};
            error.clear();
            memo.Insert(std::move(key.words), hash, cached);
            return cached;
        }
    }
    auto result = PrepareMetalTessellationProgramsUncached(programs, error);
    if (result) {
        const std::array stages{&result->vertex, &result->hull, &result->domain, &result->fragment};
        for (std::size_t i = 0; i < stages.size(); ++i) disk.Insert(disk_keys[i], CachedStageMsl{*stages[i], 0u, false});
        char meta[160];
        std::snprintf(meta, sizeof(meta), "%u %u %u %u %u %u %u %u %u %u", static_cast<unsigned>(result->topology),
                      static_cast<unsigned>(result->partition), static_cast<unsigned>(result->winding),
                      result->input_control_points, result->output_control_points,
                      result->vertex_control_point_stride, result->hull_control_point_stride,
                      result->patch_constant_stride, result->domain_reads_patch_constants ? 1u : 0u,
                      result->domain_writes_layer ? 1u : 0u);
        // The metadata record goes last so a reader never sees it without all four stages.
        disk.Insert(disk_keys[4], CachedStageMsl{MetalTessellationMslStage{{meta, "tessmeta"}, {}, false}, 0u, false});
        memo.Insert(std::move(key.words), hash, *result);
    }
    return result;
}

void WarmMetalSpirvTranslation(std::span<const std::uint32_t> words) {
    if (!words.empty()) (void)PrepareSpirvForMetalShared(words);
}


bool MatchesMetalGuestPatchState(const MetalTessellationMslPrograms& programs,
                                std::uint32_t tess_config,
                                const MetalGuestPatchGeometry& geometry) {
    const std::uint32_t type = programs.topology == MetalPatchTopology::Triangle ? 1u : 2u;
    const std::uint32_t partition = programs.partition == MetalPatchPartition::Integer ? 0u
        : programs.partition == MetalPatchPartition::FractionalOdd ? 2u : 3u;
    const std::uint32_t winding = programs.winding == MetalPatchWinding::Clockwise ? 2u : 3u;
    // shadGT emits one output per input control point for a single-thread passthrough hull.
    const bool output_matches = programs.output_control_points == geometry.hull_threads_per_patch ||
        (geometry.hull_threads_per_patch == 1 &&
         programs.output_control_points == geometry.input_control_points);
    return tess_config == (type | (partition << 2) | (winding << 5)) &&
           programs.input_control_points == geometry.input_control_points && output_matches;
}

std::optional<MetalTessellationDrawPlan> PlanMetalTessellationDraw(
    const MetalTessellationMslPrograms& programs, std::uint32_t elements_per_instance,
    std::uint32_t instance_count, std::uint32_t vertex_simd_width, std::uint32_t hull_simd_width,
    std::uint32_t hull_max_threads, std::uint64_t max_buffer_length, std::string& error) {
    error.clear();
    const auto input_points = programs.input_control_points;
    const auto output_points = programs.output_control_points;
    if (input_points == 0 || input_points > kMaxControlPoints ||
        output_points == 0 || output_points > kMaxControlPoints ||
        elements_per_instance == 0 || elements_per_instance % input_points || instance_count == 0) {
        error = "Metal tessellation draw requires whole, nonempty input patches";
        return std::nullopt;
    }
    if (vertex_simd_width == 0 || hull_simd_width == 0 || hull_max_threads < output_points) {
        error = "Metal tessellation compute limits cannot hold one output patch";
        return std::nullopt;
    }
    const auto vertex_threads = std::uint64_t{elements_per_instance} * instance_count;
    const auto patch_count = vertex_threads / input_points;
    constexpr auto max_threads = std::numeric_limits<std::uint32_t>::max();
    if (vertex_threads > max_threads || patch_count > max_threads / output_points) {
        error = "Metal tessellation draw exceeds 32-bit shader indexing";
        return std::nullopt;
    }
    const auto hull_threads = patch_count * output_points;
    auto simd = hull_simd_width;
    auto group_width = std::lcm(std::uint64_t{simd}, std::uint64_t{output_points});
    while (group_width > hull_max_threads) {
        simd /= 2;
        group_width = std::lcm(std::uint64_t{simd}, std::uint64_t{output_points});
    }
    const std::uint32_t factor_stride = programs.topology == MetalPatchTopology::Triangle ? 8 : 12;
    const auto vertex_bytes = vertex_threads * programs.vertex_control_point_stride;
    const auto hull_bytes = hull_threads * programs.hull_control_point_stride;
    const auto patch_bytes = patch_count * programs.patch_constant_stride;
    const auto factor_bytes = patch_count * factor_stride;
    if (std::max({vertex_bytes, hull_bytes, patch_bytes, factor_bytes}) > max_buffer_length) {
        error = "Metal tessellation buffer exceeds the device buffer limit";
        return std::nullopt;
    }
    return MetalTessellationDrawPlan{
        elements_per_instance, instance_count, vertex_simd_width,
        static_cast<std::uint32_t>(hull_threads), static_cast<std::uint32_t>(group_width),
        static_cast<std::uint32_t>(patch_count), factor_stride,
        vertex_bytes, hull_bytes, patch_bytes, factor_bytes,
    };
}

} // namespace armgt
