#include "armgt/metal_guest_shader.hpp"

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_tessellation_shader.hpp"
#include "metal_compute_image_lod.h"
#include "metal_raster_binding_reuse.h"
#include "metal_pixel_sampling.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <compression.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <iterator>
#include <limits>
#include <mutex>
#include <string_view>

namespace armgt {

struct MetalShaderWords::PackedWords {
    std::size_t count;
    std::weak_ptr<const Words> original;
    std::vector<std::uint8_t> bytes;
    std::once_flag once;
    Words decoded;
};

std::size_t MetalShaderWords::PackedCount() const {
    return packed_->count;
}

std::size_t MetalShaderWords::Compact() {
    if (packed_) {
        words_.reset();
        return 0;
    }
    // Compressing a shared copy could cost more than it saves. Leave shared
    // code interned, and keep small modules out of the compression path.
    if (!words_ || words_.use_count() != 1 || words_->size() < 1024) return 0;
    const auto saved = Pack();
    if (saved) words_.reset();
    return saved;
}

MetalShaderWords MetalShaderWords::CacheCopy() {
    if (!packed_ && words_ && words_->size() >= 1024) Pack();
    if (!packed_) return *this;
    MetalShaderWords cold;
    cold.packed_ = packed_;
    cold.hash_ = hash_;
    return cold;
}

void MetalShaderWords::PinCachedSource() {
    if (packed_ && !words_) words_ = packed_->original.lock();
}

std::size_t MetalShaderWords::Pack() {
    const auto size = words_->size() * sizeof(std::uint32_t);
    std::vector<std::uint8_t> buffer(size * 3 / 4);
    const auto n = compression_encode_buffer(buffer.data(), buffer.size(),
        reinterpret_cast<const std::uint8_t*>(words_->data()), size, nullptr, COMPRESSION_LZ4_RAW);
    if (!n) return 0;
    auto packed = std::make_shared<PackedWords>();
    packed->count = words_->size();
    packed->original = words_;
    packed->bytes.assign(buffer.begin(), buffer.begin() + n);
    packed_ = std::move(packed);
    return size - n;
}

const MetalShaderWords::Words& MetalShaderWords::Unpack() const {
    auto& p = *packed_;
    std::call_once(p.once, [&p] {
        p.decoded.resize(p.count);
        const auto size = p.count * sizeof(std::uint32_t);
        const auto written = compression_decode_buffer(reinterpret_cast<std::uint8_t*>(p.decoded.data()),
            size, p.bytes.data(), p.bytes.size(), nullptr, COMPRESSION_LZ4_RAW);
        // These are private, immutable, in-process blocks. Never pass a
        // partially decoded module on to a compiler.
        if (written != size) std::terminate();
        std::vector<std::uint8_t>().swap(p.bytes);
    });
    return p.decoded;
}

MetalShaderWords::MetalShaderWords(Words words) {
    if (words.empty()) return;
    // Bound the index independently of the number of programs. A collision
    // only replaces a weak reference. No shader stays alive for the index.
    static std::array<std::weak_ptr<const Words>, 65536> slots;
    static std::array<std::mutex, 32> locks;
    const std::string_view bytes{reinterpret_cast<const char*>(words.data()),
                                 words.size() * sizeof(std::uint32_t)};
    hash_ = std::hash<std::string_view>{}(bytes);
    const auto slot = hash_ % slots.size();
    std::lock_guard lock(locks[slot % locks.size()]);
    if (auto match = slots[slot].lock(); match && *match == words) {
        words_ = std::move(match);
    } else {
        words_ = std::make_shared<const Words>(std::move(words));
        slots[slot] = words_;
    }
}

namespace {

// OrbShdr fields follow AmdGpu::BinaryInfo in shadGT's video_core/amdgpu/regs_shader.h.
// The record ends at crc32, before any host structure padding.
constexpr char kSignature[] = "OrbShdr";
constexpr std::size_t kMetadataBytes = 28;
constexpr std::size_t kLengthOffset = 8;
constexpr std::size_t kHashOffset = 16;
constexpr std::uint32_t kMetadataOffsetToken = 0xBEEB03FF;
constexpr std::size_t kWordBytes = sizeof(std::uint32_t);
constexpr std::size_t kSearchBytes = 0x4000 * kWordBytes;
constexpr std::size_t kChunkBytes = 4096;
constexpr std::size_t kChunkOverlap = kMetadataBytes - kWordBytes;
constexpr std::uint32_t kBufferStrideMask = 0x3fffu;
constexpr std::uint32_t kBufferUnsupportedControl = 0xc0800000u;
constexpr auto kBufferRecordLimit = std::numeric_limits<std::uint32_t>::max();

static_assert(std::endian::native == std::endian::little);

struct ShaderMetadata {
    std::size_t code_bytes;
    std::uint64_t hash;
    std::uint64_t record_offset;
};

std::optional<ShaderMetadata> DecodeMetadata(const std::uint8_t* record,
                                             std::uint64_t record_offset) {
    if (std::memcmp(record, kSignature, sizeof(kSignature) - 1) != 0) {
        return std::nullopt;
    }

    std::uint32_t flags_and_length;
    std::memcpy(&flags_and_length, record + kLengthOffset, sizeof(flags_and_length));
    const std::size_t code_bytes = flags_and_length >> 8;
    if (code_bytes == 0 || code_bytes % kWordBytes != 0 || code_bytes > record_offset) {
        return std::nullopt;
    }

    std::uint64_t hash;
    std::memcpy(&hash, record + kHashOffset, sizeof(hash));
    return ShaderMetadata{code_bytes, hash, record_offset};
}

std::optional<ShaderMetadata> FindMetadata(const GuestMemoryMap& memory, std::uint64_t address) {
    const auto address_space_left = std::numeric_limits<std::uint64_t>::max() - address;
    std::array<std::uint32_t, 2> prologue;
    if (!memory.ReadNonFaulting(address, prologue.data(), sizeof(prologue))) {
        return std::nullopt;
    }

    if (prologue[0] == kMetadataOffsetToken) {
        const auto offset = (std::uint64_t{prologue[1]} + 1) * 2 * kWordBytes;
        std::array<std::uint8_t, kMetadataBytes> record;
        if (offset + record.size() <= address_space_left &&
            memory.ReadNonFaulting(address + offset, record.data(), record.size())) {
            if (const auto metadata = DecodeMetadata(record.data(), offset)) {
                return metadata;
            }
        }
    }

    const auto search_end = address + std::min<std::uint64_t>(address_space_left,
                                                             kSearchBytes + kChunkOverlap);
    const auto mapped_end = std::min(search_end, memory.MappedAreaEnd(address, search_end));
    if (mapped_end <= address) {
        return std::nullopt;
    }

    const auto mapped_bytes = static_cast<std::size_t>(mapped_end - address);
    std::array<std::uint8_t, kChunkBytes + kChunkOverlap> chunk;
    for (std::size_t offset = 0; offset + kMetadataBytes <= mapped_bytes; offset += kChunkBytes) {
        const auto bytes = std::min(chunk.size(), mapped_bytes - offset);
        if (!memory.ReadNonFaulting(address + offset, chunk.data(), bytes)) {
            return std::nullopt;
        }
        for (std::size_t index = 0; index + kMetadataBytes <= bytes; index += kWordBytes) {
            if (const auto metadata = DecodeMetadata(chunk.data() + index, offset + index)) {
                return metadata;
            }
        }
    }
    return std::nullopt;
}

bool HasBufferDescriptorWords(std::span<const std::uint32_t> words, std::size_t offset) {
    return offset <= words.size() && words.size() - offset >= 4;
}

bool IsBoundedLinearBuffer(const MetalGuestShaderBuffer& buffer, std::uint64_t records) {
    return buffer.address != 0 && buffer.address < kLiverpoolGpuAddressLimit && buffer.byte_size != 0 &&
           buffer.byte_size <= kLiverpoolGpuAddressLimit - buffer.address && buffer.stride <= kBufferStrideMask &&
           !(buffer.control_word & kBufferUnsupportedControl) && records < kBufferRecordLimit;
}

} // namespace

bool MetalShadGtAuxData::MarkBufferValid(std::uint32_t shader_index) {
    if (shader_index >= buffer_offsets.size()) {
        return false;
    }
    valid_buffers[shader_index / 32] |= 1u << (shader_index % 32);
    return true;
}

MetalShadGtAuxData MakeMetalShadGtAuxData(const MetalGuestViewport& viewport) {
    const auto control = viewport.control;
    return {
        .xoffset = (control & 2u) ? viewport.xoffset : 0.0f,
        .yoffset = (control & 8u) ? viewport.yoffset : 0.0f,
        .xscale = (control & 1u) ? viewport.xscale : 1.0f,
        .yscale = (control & 4u) ? viewport.yscale : 1.0f,
    };
}

std::optional<MetalGuestShaderBuffer> DecodeMetalGuestShaderBuffer(
    std::span<const std::uint32_t, 4> words) {
    constexpr std::uint32_t unsupported_high = 0xc000ff00u;
    const auto address = (std::uint64_t{words[1] & 0xffu} << 32) | words[0];
    const auto stride = (words[1] >> 16) & kBufferStrideMask;
    const auto size = std::uint64_t{std::max(stride, 1u)} * words[2];
    const MetalGuestShaderBuffer buffer{address, size, stride, words[3]};
    if ((words[1] & unsupported_high) || !IsBoundedLinearBuffer(buffer, words[2])) {
        return std::nullopt;
    }
    return buffer;
}

// Keep the validation loop independent of the return structure used by snapshots.
// Inlining lets the compiler remove descriptor construction on that path.
[[clang::always_inline]] static inline std::optional<MetalGuestShaderBuffer> ResolveBufferDescriptor(
    const MetalVerifiedShaderBuffer& source, const MetalGuestGraphicsProgram& program,
    std::span<const std::uint32_t> words, const GuestMemoryMap* memory,
    bool skip_mapping_check) {
    const auto cached_mapped_area_end = [](const GuestMemoryMap& mem, std::uint64_t address,
                                           std::uint64_t limit) noexcept -> std::uint64_t {
        struct MappedEndSlot {
            const GuestMemoryMap* map = nullptr;
            std::uint64_t map_gen = 0;
            std::uint64_t address = 0;
            std::uint64_t limit = 0;
            std::uint64_t result = 0;
        };
        static thread_local std::array<MappedEndSlot, 32> cache{};
        const std::uint64_t gen = mem.MappingGeneration();
        const std::size_t idx =
            static_cast<std::size_t>(((address >> 12) ^ (limit >> 16) ^ (address >> 24)) & (cache.size() - 1));
        auto& slot = cache[idx];
        if (slot.map == &mem && slot.map_gen == gen && slot.address == address && slot.limit == limit) {
            return slot.result;
        }
        const std::uint64_t end = std::min(limit, mem.MappedAreaEnd(address, limit));
        slot = {&mem, gen, address, limit, end};
        return end;
    };
    const bool use_fast_single = source.fast_single_load_offset != std::numeric_limits<std::uint32_t>::max();
    if (use_fast_single || source.fast_multi_load.has_value()) {
        std::uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (use_fast_single) {
            const std::size_t off = source.fast_single_load_offset;
            if (off > words.size() || words.size() - off < 4) return std::nullopt;
            w0 = words[off];
            w1 = words[off + 1];
            w2 = words[off + 2];
            w3 = words[off + 3];
        } else {
            const auto& ml = *source.fast_multi_load;
            std::array<std::uint32_t, 4> ws{};
            for (std::size_t i = 0; i < 4; ++i) {
                if (ml.load_mask & (1u << i)) {
                    if (ml.offsets[i] >= words.size()) return std::nullopt;
                    ws[i] = words[ml.offsets[i]];
                } else {
                    ws[i] = ml.immediates[i];
                }
            }
            w0 = ws[0];
            w1 = ws[1];
            w2 = ws[2];
            w3 = ws[3];
        }
        if (source.fast_address_mode == MetalVerifiedShaderBuffer::AddressMode::ScalarPointer) {
            // Mirror ReadConstPointer. Drop the tag above bit 47, then reject
            // pointers outside the 40-bit guest address space as null.
            if (w1 & 0xff00u) w0 = w1 = 0;
            w1 &= 0xffu;
            w2 = UINT32_MAX;
            w3 = 0;
        }
        // An empty buffer has no stride or format to compare. GT7 leaves old data in the slots that a draw
        // doesn't use, and it changes all the time. Comparing it asked for a new shader on every change.
        const auto empty = [&]() -> std::optional<MetalGuestShaderBuffer> {
            if (!source.null_descriptor) return std::nullopt;
            return MetalGuestShaderBuffer{0, 0, source.stride, source.control_word, source.swizzled, false};
        };
        const std::uint32_t stride = (w1 >> 16) & kBufferStrideMask;
        const bool swizzled = ((w1 >> 31) & 1u) != 0;
        if (source.fast_graphics && source.fast_address_mode == MetalVerifiedShaderBuffer::AddressMode::Descriptor &&
            IsImpossibleGuestBuffer(w0, w1, w2, w3)) return empty();
        if ((w3 >> 30) != 0u) return std::nullopt;
        std::uint64_t address = (std::uint64_t{w1 & 0xffu} << 32) | w0;
        if (source.fast_address_mode == MetalVerifiedShaderBuffer::AddressMode::ProgramRelative) {
            const std::uint64_t prog_addr = program.Address();
            if (prog_addr >= kLiverpoolGpuAddressLimit || address >= kLiverpoolGpuAddressLimit - prog_addr) {
                return std::nullopt;
            }
            address += prog_addr;
        }
        const std::uint64_t raw_size = stride == 0 ? std::uint64_t{w2} : std::uint64_t{stride} * w2;
        const bool open_ended = (w2 == std::numeric_limits<std::uint32_t>::max());
        std::uint64_t mapped_end = 0;
        bool unmapped = false;
        if (source.fast_graphics && memory && address && w2) {
            if (open_ended) {
                const auto limit = address + std::min(raw_size, kLiverpoolGpuAddressLimit - address);
                mapped_end = cached_mapped_area_end(*memory, address, limit);
                unmapped = (mapped_end <= address) && memory->MappedRanges(address, raw_size).empty();
            } else if (!skip_mapping_check || source.null_descriptor) {
                unmapped = !memory->IsValidMapping(address, 1) && memory->MappedRanges(address, raw_size).empty();
            }
            if (!open_ended && raw_size > kHugeGuestBuffer) {
                unmapped |= cached_mapped_area_end(*memory, address, address + raw_size) < address + raw_size;
            }
        }
        if (!w2 || !address || unmapped) return empty();
        if (source.null_descriptor || stride != source.stride || w3 != source.control_word ||
            swizzled != source.swizzled) return std::nullopt;
        std::uint64_t byte_size = raw_size;
        if (open_ended) {
            if (!memory) return std::nullopt;
            if (!mapped_end) {
                const auto limit = address + std::min(byte_size, kLiverpoolGpuAddressLimit - address);
                mapped_end = cached_mapped_area_end(*memory, address, limit);
            }
            if (mapped_end <= address) return std::nullopt;
            byte_size = mapped_end - address;
        }
        if (byte_size == 0 || byte_size > kLiverpoolGpuAddressLimit - address) {
            return std::nullopt;
        }
        MetalGuestShaderBuffer descriptor{address, byte_size, stride, w3, swizzled, open_ended};
        if (source.relaxed_bounds) {
            if (address >= kLiverpoolGpuAddressLimit || (w3 & 0xc0000000u) != 0) return std::nullopt;
        } else {
            const auto record_bytes = std::max(stride, 1u);
            if (byte_size % record_bytes != 0 || !IsBoundedLinearBuffer(descriptor, byte_size / record_bytes)) {
                return std::nullopt;
            }
        }
        return descriptor;
    }
    std::optional<MetalGuestShaderBuffer> descriptor;
    if (source.resolve) {
        descriptor = source.resolve(program, words, memory);
        if (!descriptor) {
            return std::nullopt;
        }
        if (source.null_descriptor) {
            if (descriptor->address || descriptor->byte_size) return std::nullopt;
        } else if (source.relaxed_bounds) {
            if (descriptor->address == 0 || descriptor->address >= kLiverpoolGpuAddressLimit ||
                descriptor->byte_size == 0 ||
                descriptor->byte_size > kLiverpoolGpuAddressLimit - descriptor->address ||
                (descriptor->control_word & 0xc0000000u) != 0) {
                return std::nullopt;
            }
        } else {
            const auto record_bytes = std::max(descriptor->stride, 1u);
            if (descriptor->byte_size % record_bytes != 0 ||
                !IsBoundedLinearBuffer(*descriptor, descriptor->byte_size / record_bytes)) {
                return std::nullopt;
            }
        }
    } else if (HasBufferDescriptorWords(words, source.descriptor_dword)) {
        descriptor = DecodeMetalGuestShaderBuffer(
            std::span<const std::uint32_t, 4>{words.data() + source.descriptor_dword, 4});
    }
    if (!descriptor || descriptor->stride != source.stride ||
        descriptor->control_word != source.control_word || descriptor->swizzled != source.swizzled) {
        return std::nullopt;
    }
    return descriptor;
}

static bool IsEmptyBufferSlot(const MetalVerifiedShaderBuffer& buffer) noexcept {
    return buffer.null_descriptor && buffer.fast_graphics &&
           buffer.fast_address_mode == MetalVerifiedShaderBuffer::AddressMode::Descriptor;
}

bool MatchMetalGuestShaderBuffers(std::span<const MetalVerifiedShaderBuffer> buffers,
                                 const MetalGuestGraphicsProgram& program,
                                 std::span<const std::uint32_t> words, const GuestMemoryMap& memory,
                                 bool ignore_empty_slots) {
    for (const auto& buffer : buffers) {
        if (ignore_empty_slots && IsEmptyBufferSlot(buffer)) continue;
        if (buffer.kind == MetalVerifiedShaderBuffer::Kind::Guest &&
            !ResolveBufferDescriptor(buffer, program, words, &memory, false)) return false;
    }
    return true;
}

std::optional<MetalGuestShaderBuffer> ResolveMetalGuestShaderBuffer(
    const MetalVerifiedShaderBuffer& source, const MetalGuestGraphicsProgram& program,
    std::span<const std::uint32_t> words, const GuestMemoryMap* memory,
    bool skip_mapping_check) {
    auto descriptor = ResolveBufferDescriptor(source, program, words, memory, skip_mapping_check);
    // A read extent can only narrow a valid binding. Its guards are evaluated
    // for the actual draw even if a specialization check was cached.
    const auto* extent = source.read_extent.get();
    if (!descriptor || !extent || source.writable || !source.relaxed_bounds ||
        !extent->byte_size || extent->byte_size > descriptor->byte_size) return descriptor;
    if (extent->max_flat_word) {
        const auto limit = *extent->max_flat_word;
        if (!descriptor->open_ended || descriptor->swizzled || descriptor->stride ||
            descriptor->address % sizeof(std::uint32_t) || limit.offset >= words.size() ||
            words[limit.offset] > limit.value) return descriptor;
    }
    for (const auto& guard : extent->flat_words) {
        if (guard.offset >= words.size() || words[guard.offset] != guard.value) return descriptor;
    }
    descriptor->byte_size = extent->byte_size;
    descriptor->open_ended = false;
    return descriptor;
}

std::optional<MetalGuestShaderBuffer> ResolveBoundMetalGuestShaderBuffer(
    const MetalVerifiedShaderBuffer& source, const MetalGuestGraphicsProgram& program,
    std::span<const std::uint32_t> words, const GuestMemoryMap* memory, bool specialization_verified) {
    if (specialization_verified && IsEmptyBufferSlot(source)) {
        return MetalGuestShaderBuffer{0, 0, source.stride, source.control_word, source.swizzled, false};
    }
    return ResolveMetalGuestShaderBuffer(source, program, words, memory, specialization_verified);
}

std::atomic<std::uint64_t> g_metal_missing_binding_fallbacks{0};

namespace {
// Qualify the existing aggregate only on a real missing binding. No
// descriptor payload, guest address or extra shader decompression.
void RecordMissingBinding(const MetalVerifiedShaderStage& stage, const MetalTessellationBinding& binding,
                          bool graphics) {
    g_metal_missing_binding_fallbacks.fetch_add(1, std::memory_order_relaxed);
    static const bool trace = [] {
        const auto* v = std::getenv("ARMGT_PROFILE_MISSING_BINDINGS");
        return v && !std::strcmp(v, "1");
    }();
    if (!trace) return;
    struct Key {
        std::uint64_t shader;
        std::array<std::uint64_t, 2> specialization;
        std::uint32_t set, slot;
        bool sampler, graphics;
        bool operator==(const Key&) const = default;
    };
    struct Entry {
        Key key;
        std::uint64_t count;
    };
    static std::mutex lock;
    static std::array<Entry, 64> seen{};
    static std::size_t n = 0;
    const Key key{stage.program.orb_hash.value_or(0), stage.program.disk_specialization,
                  binding.descriptor_set, binding.descriptor_binding,
                  binding.kind == MetalTessellationResourceKind::Sampler, graphics};
    std::scoped_lock guard(lock);
    std::size_t index = 0;
    while (index < n && !(seen[index].key == key)) ++index;
    if (index == n) {
        if (index == seen.size()) return;
        seen[n++] = {key, 0};
    }
    const auto count = ++seen[index].count;
    if (count != 1 && count != 16 && count != 256) return;
    std::fprintf(stderr,
                 "[armgt-binding-fallback] shader=%llx spec=%016llx%016llx set=%u binding=%u kind=%s graphics=%u seen=%llu\n",
                 static_cast<unsigned long long>(key.shader),
                 static_cast<unsigned long long>(key.specialization[0]),
                 static_cast<unsigned long long>(key.specialization[1]),
                 key.set, key.slot, key.sampler ? "sampler" : "image", unsigned(key.graphics),
                 static_cast<unsigned long long>(count));
}

// A variant compiled while a T#/S# could not be decoded keeps that binding in its MSL but has no
// verified entry; it is selected only while the live descriptor is still unsupported (or still
// bitwise equal), i.e. a dead material slot holding leftover constants. Rejecting the draw used to
// drop the whole frame (~16% of race flips). Bind a null image instead (its shadGT validity bit stays
// clear, so every image op returns zero without touching it) or a default sampler.
// ARMGT_STRICT_MISSING_BINDINGS=1 restores the rejection.
bool MissingBindingFallbackEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ARMGT_STRICT_MISSING_BINDINGS");
        return !env || std::strcmp(env, "1") != 0;
    }();
    return enabled;
}

// A stale specialization or compression flag can prevent decoding an
// optional sparse texture before the normal residency check. Tile mode 6
// is a single-level, single-slice R16 depth PRT. Its 14-bit pitch and height
// cannot exceed 16384 texels even after power-of-two and tile alignment.
// Check that entire upper bound so a resident tail still reaches the error
// path, even when the descriptor cannot supply a reliable footprint.
bool UnbackedDepthPrt(std::span<const std::uint32_t, 8> words, const GuestMemoryMap& memory) {
    const auto type = words[3] >> 28;
    const auto layout = (words[3] >> 20) & 31u;
    if (type != 9 || layout != 6 || (words[3] & 0xff000u) ||
        DecodeMetalGuestFloatTextureFormat(words[1]) != MetalGuestTextureFormat::R16Unorm) return false;
    constexpr std::uint64_t max_side = 1u << 14;
    constexpr auto max_bytes = max_side * max_side * sizeof(std::uint16_t);
    const auto address = MetalGuestTextureAddress(words[0], words[1]);
    return IsAddressableMetalGuestTexture(address) && address <= kLiverpoolGpuAddressLimit - max_bytes &&
           memory.MappedRanges(address, max_bytes).empty() &&
           !memory.IsSubresourceGpuWritten(address, max_bytes);
}

// Inactive sampled slots can retain valid format bits alongside impossible view bounds.
bool InvalidSampledViewBounds(std::span<const std::uint32_t, 8> words, const GuestMemoryMap& memory) {
    const auto type = words[3] >> 28;
    // A cube with an inverted face range can retain a small nonzero offset
    // in the null page. Keep unsupported layouts at real addresses visible.
    if (type == 11) {
        if (MetalGuestArrayBackingLayers(words) > kMaxMetalGuestArrayLayers) return true;
        return MetalGuestTextureAddress(words[0], words[1]) < kPs4PageSize &&
               (words[5] & 0x1fffu) > ((words[5] >> 13) & 0x1fffu);
    }
    if (type == 10) {
        // The layout decoder can reject a tile mode before checking the
        // volume limit. Apply the same geometry rule to optional samples.
        const auto width = (words[2] & 0x3fffu) + 1;
        const auto height = ((words[2] >> 14) & 0x3fffu) + 1;
        const auto depth = (words[4] & 0x1fffu) + 1;
        return std::max({width, height, depth}) > kMaxMetalGuestVolumeExtent;
    }
    if (type != 8 && type != 9 && type != 12 && type != 13) return false;
    const auto width = (words[2] & 0x3fffu) + 1;
    // As in the texture decoder, zero encodes an implicit pitch of width.
    // A shorter explicit row cannot describe the base level of this view.
    const auto pitch_field = (words[4] >> 13) & 0x3fffu;
    if (pitch_field && pitch_field + 1 < width) return true;
    const auto height = (type == 8 || type == 12) ? 1u : ((words[2] >> 14) & 0x3fffu) + 1;
    const auto first_mip = (words[3] >> 12) & 15u;
    const auto last_mip = (words[3] >> 16) & 15u;
    if (first_mip > last_mip || last_mip >= std::bit_width(std::max(width, height))) return true;
    if (type != 12 && type != 13) return false;
    const auto backing_layers = MetalGuestArrayBackingLayers(words);
    // Apply the same backing limit as DecodeMetalGuestTexture even when
    // an unsupported tile mode prevented it from reaching that check.
    if (backing_layers > kMaxMetalGuestArrayLayers) return true;
    const auto first = words[5] & 0x1fffu;
    const auto last = (words[5] >> 13) & 0x1fffu;
    // A non-array instruction can still select a valid base layer of
    // an array descriptor. Keep decode failures at mapped bases visible.
    return first >= backing_layers ||
           (first > last && !memory.IsValidMapping(MetalGuestTextureAddress(words[0], words[1]), 1));
}

const MetalGuestSampler& DefaultFallbackSampler() {
    static const MetalGuestSampler sampler = [] {
        constexpr std::array<std::uint32_t, 4> words{0, 0xfff000u, 1u << 26, 0};
        return DecodeMetalGuestSampler(words, false, false).value_or(MetalGuestSampler{});
    }();
    return sampler;
}
void ConvertSampledCube(std::array<std::uint32_t, 8>& image) {
    const auto cubes = (image[4] & 0x1fffu) + 1u;
    // Keep an unrepresentable cube intact for the normal bounds check.
    // Truncating 1,366 cubes to 13 bits would expose a four-layer array.
    if ((image[3] >> 28) == 11u && cubes * 6u > 0x2000u) return;
    image[3] = (image[3] & 0x0fffffffu) | (13u << 28);
    image[4] = (image[4] & ~0x1fffu) | ((cubes * 6u - 1u) & 0x1fffu);
}

bool NullShaderImage(std::span<const std::uint32_t, 8> image, bool depth, bool writable,
                     MetalGuestTextureType compiled) {
    const auto data_format = (image[1] >> 20) & 63u;
    const auto address = MetalGuestTextureAddress(image[0], image[1]);
    return !IsAddressableMetalGuestTexture(address) || !(image[3] & (1u << 31)) ||
           data_format == 0u || HasNonSquareCubeFaces(image) ||
           (!writable && (HasInvalidMsaaArrayLevels(image[3]) || IsUnusableMsaaArray(image[3], compiled))) ||
           (depth && data_format != 2u && data_format != 4u);
}

MetalGuestTextureFormat LiveImageFormat(const MetalVerifiedShaderImage& source, std::uint32_t word1,
                                        bool depth) {
    if (source.dynamic_float_format && !depth) {
        if (const auto live = DecodeMetalGuestFloatTextureFormat(word1)) return *live;
    }
    return source.format;
}

// A cube lowered to a 2D array has six ordinary layer boundaries. Only use
// face-edge addressing for samplers proven to sample cubes exclusively. A
// regular array, including one with six layers, retains its guest border.
void FindCubeSamplers(const MetalVerifiedShaderStage& stage, MetalVerifiedShaderStage::BindingLookupCache& lookup) {
    using Lookup = MetalVerifiedShaderStage::BindingLookupCache;
    if (stage.samplers.empty() || !std::ranges::any_of(stage.images, [](const auto& image) {
            return image.type == MetalGuestTextureType::Texture2DArray;
        })) return;
    const auto* usage = GraphicsImageSampleUsage(stage);
    if (!usage) return;
    const auto is_cube = [&](const MetalGraphicsImageSampleUsage& use) {
        if (use.descriptor_set != 0 || use.descriptor_binding >= Lookup::kMaxFastBinding) return false;
        const auto idx = lookup.img_idx[use.descriptor_binding];
        if (idx < 0) return false;
        const auto& image = stage.images[idx];
        if (image.writable || image.type != MetalGuestTextureType::Texture2DArray) return false;
        constexpr std::uint32_t type_mask = 0xf0000000u, cube = 11u << 28;
        auto offset = image.descriptor_dword + 3;
        if (const auto& multi = image.multi_load) {
            if (!(multi->load_mask & (1u << 3))) return (multi->immediates[3] & type_mask) == cube;
            offset = multi->offsets[3];
        }
        return std::ranges::any_of(stage.program.quick_desc_words, [&](const auto& word) {
            return word.offset == offset && (word.mask & type_mask) == type_mask && (word.value & type_mask) == cube;
        });
    };
    Lookup::SamplerMask other;
    for (const auto& use : *usage) {
        if (use.paired_samplers.none()) continue;
        (is_cube(use) ? lookup.cube_samplers : other) |= use.paired_samplers;
    }
    lookup.cube_samplers &= ~other;
}

// Optional per-shape metadata for the world-space shadow boundary. This
// samples S# use in both bind paths without dumping T#, guest data or code.
void TraceDepthSampler(const MetalVerifiedShaderStage& stage, const MetalVerifiedShaderSampler& source,
                          std::span<const std::uint32_t, 4> samp, std::span<const std::uint32_t> flat) {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_PROFILE_DEPTH_SAMPLERS");
        return v && !std::strcmp(v, "1");
    }();
    if (!enabled || stage.images.empty()) return;
    struct Key {
        std::uint32_t width, height, first, count, tile, bits, type, mode, filters;
        bool dref, depth, layered, inline_sampler, paired, lowered;
        bool operator==(const Key&) const = default;
    };
    static thread_local struct History {
        std::array<Key, 128> seen{};
        unsigned entries = 0, draws = 0, ordinary = 0;
    } h;
    if (source.depth_comparison) {
        if (++h.draws > 512 && h.draws % 61) return;
    } else {
        if (++h.ordinary > 512 && h.ordinary % 127) return;
    }
    const auto* const uses = stage.cached_image_sample_usage.get();
    for (const auto& im : stage.images) {
        const bool typed = im.format == MetalGuestTextureFormat::Depth16 || im.format == MetalGuestTextureFormat::Depth32;
        if (!typed && im.format != MetalGuestTextureFormat::R16Unorm) continue;
        std::array<std::uint32_t, 8> image;
        if (!im.ReadWords(flat, image)) continue;
        const auto data = (image[1] >> 20) & 63u, tile = (image[3] >> 20) & 31u;
        if (!typed && (tile != 6 || data != 2)) continue;
        const auto t = image[3] >> 28;
        const std::uint32_t w = (image[2] & 0x3fffu) + 1, z = ((image[2] >> 14) & 0x3fffu) + 1;
        const bool layered = im.type == MetalGuestTextureType::Texture2DArray;
        const std::uint32_t first = t == 13 ? image[5] & 8191u : 0;
        const std::uint32_t last = layered && t == 13 ? (image[5] >> 13) & 8191u : first;
        const bool paired = uses && std::ranges::any_of(*uses, [&](const auto& u) {
            return u.descriptor_set == im.descriptor_set && u.descriptor_binding == im.descriptor_binding &&
                   !source.descriptor_set && source.descriptor_binding < u.paired_samplers.size() &&
                   u.paired_samplers[source.descriptor_binding];
        });
        if (!paired && !source.depth_comparison) continue;
        const std::uint32_t mode = (samp[0] & 0xffffu) | ((samp[3] >> 30) << 16);
        const std::uint32_t filters = (samp[2] >> 20) & 255u;
        const Key key{w, z, first, last >= first ? 1u + last - first : 0u, tile, data, t, mode, filters,
                      source.depth_comparison, typed, layered,
                      std::holds_alternative<std::array<std::uint32_t, 4>>(source.source), paired,
                      source.lowered_2d_addressing};
        if (h.entries == h.seen.size() || std::find(h.seen.begin(), h.seen.begin() + h.entries, key)
            != h.seen.begin() + h.entries) continue;
        h.seen[h.entries++] = key;
        static std::atomic<unsigned> small{0}, large{0};
        const bool atlas = (tile == 6 && data == 2) || layered || w >= 4096 || z >= 4096;
        if ((atlas ? large : small).fetch_add(1, std::memory_order_relaxed) >= (atlas ? 96u : 32u)) continue;
        std::fprintf(stderr,
            "[armgt-depth-sampler] orb=%llx t=%u s=%u paired=%u dims=%ux%u tile=%u data=%u type=%u array=%u layers=%u+%u "
            "typed=%u dref=%u cmp=%u st=%u,%u r=%u border=%u mag=%u min=%u mip=%u unnorm=%u inline=%u lowered=%u\n",
            static_cast<unsigned long long>(stage.program.orb_hash.value_or(0)),
            im.descriptor_binding, source.descriptor_binding, unsigned(paired), w, z, tile, data, t,
            unsigned(layered), first, key.count, unsigned(typed), unsigned(key.dref), (mode >> 12) & 7u,
            mode & 7u, (mode >> 3) & 7u, (mode >> 6) & 7u, mode >> 16, filters & 3u, (filters >> 2) & 3u,
            filters >> 6, (mode >> 15) & 1u, unsigned(key.inline_sampler), unsigned(key.lowered));
    }
}

std::span<const std::uint32_t, 4> SampleAddressing(
    const MetalVerifiedShaderStage& stage, const MetalVerifiedShaderSampler& source,
    std::span<const std::uint32_t, 4> guest, std::array<std::uint32_t, 4>& scratch) {
    constexpr std::uint32_t disable_cube_wrap = 1u << 28;
    const auto& lookup = stage.binding_lookup_cache;
    if (!lookup || source.descriptor_set || source.descriptor_binding >= lookup->cube_samplers.size() ||
        !lookup->cube_samplers[source.descriptor_binding] || (guest[0] & disable_cube_wrap)) return guest;
    // Clamp taps to the face instead of filtering against the 2D sampler's
    // border or opposite edge. Keep the array layer and filter/LOD state.
    constexpr std::uint32_t edge = 2u;
    std::memcpy(scratch.data(), guest.data(), sizeof(scratch));
    scratch[0] = (scratch[0] & ~0x3fu) | edge | (edge << 3);
    return scratch;
}

}  // namespace

std::uint64_t MetalRasterBindingReuse::StableInactiveImages(
    const MetalVerifiedShaderStage& stage, const MetalShaderStageInputs& inputs,
    std::span<const std::uint32_t> current, bool allow_depth) const {
    using Inputs = MetalShaderStageInputs;
    if (!Enabled() || !can_refresh_ || !aux_ || !stage.bind_shadgt_aux_data || current.size() != words_) return 0;
    std::uint64_t inactive = 0;
    for (const auto& entry : images_) {
        if (entry.binding >= inputs.bindings.size() || entry.source >= stage.images.size()) return 0;
        const auto& binding = inputs.bindings[entry.binding];
        const auto& source = stage.images[entry.source];
        const bool depth = source.format == MetalGuestTextureFormat::Depth16 ||
                           source.format == MetalGuestTextureFormat::Depth32;
        if (source.writable) return 0;
        if (std::holds_alternative<Inputs::CachedTexture>(binding)) {
            if (depth) return 0;
            continue;
        }
        if (const auto* view = std::get_if<MetalGuestSampledDepth>(&binding)) {
            if (!allow_depth || !depth || view->crop || !view->slices.Valid() ||
                view->surface.format != source.format || view->type != source.type) return 0;
            continue;
        }
        const auto* placeholder = std::get_if<Inputs::InactiveSampledImage>(&binding);
        const auto index = source.shader_image_index.value_or(64);
        if (!placeholder || entry.binding >= 64 || index >= 64 || !source.allow_null ||
            placeholder->format != source.format || placeholder->type != source.type ||
            (inputs.aux.valid_images[index / 32] & (1u << (index % 32)))) return 0;
        // A valid but nonresident, oversized or guarded view can become live
        // without changing any T# words. Only structurally null views qualify.
        std::array<std::uint32_t, 8> image;
        if (!source.ReadWords(current, image)) return 0;
        if (source.convert_cube_to_2d_array) ConvertSampledCube(image);
        if (!NullShaderImage(image, depth, false, source.type)) return 0;
        inactive |= std::uint64_t{1} << entry.binding;
    }
    return inactive;
}

template <bool refresh>
bool MetalRasterBindingReuse::ResolveSampled(
    const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> previous,
    std::span<const std::uint32_t> current, const MetalStageFastResolver& resolver, DepthLookup depth,
    std::uint64_t stable_inactive) const {
    if (!Enabled() || !can_refresh_ || current.size() != words_) return false;
    if constexpr (refresh) {
        if (previous.size() != words_) return false;
    }
    for (const auto& entry : images_) {
        const auto& source = stage.images[entry.source];
        std::array<std::uint32_t, 8> image;
        if constexpr (!refresh) {
            if (!source.ReadWords(current, image)) return false;
        } else if (!source.multi_load) {
            const auto offset = source.descriptor_dword;
            if (!std::memcmp(previous.data() + offset, current.data() + offset, sizeof(image))) continue;
            if (!source.ReadWords(current, image)) return false;
        } else {
            std::array<std::uint32_t, 8> old;
            if (!source.ReadWords(previous, old) || !source.ReadWords(current, image)) return false;
            if (old == image) continue;
        }
        if constexpr (refresh) {
            // Unchanged slots returned above. A live-to-null transition
            // is independently rejected by NullShaderImage below.
            if (entry.binding < 64 && (stable_inactive & (std::uint64_t{1} << entry.binding))) return false;
        }
        if (source.convert_cube_to_2d_array) ConvertSampledCube(image);
        if (source.format == MetalGuestTextureFormat::Depth16 ||
            source.format == MetalGuestTextureFormat::Depth32) {
            if constexpr (refresh) return false;
            if (!depth || NullShaderImage(image, true, false, source.type)) return false;
            const auto view = DecodeMetalGuestSampledDepth(image, source.format, source.type);
            if (!view || !depth(resolver.ctx, entry.binding, *view)) return false;
            continue;
        }
        if (!resolver.try_texture || NullShaderImage(image, false, false, source.type)) return false;
        if (!resolver.try_texture(resolver.ctx, entry.binding, image, LiveImageFormat(source, image[1], false),
                                  source.type, source.sampled_layer_prefix.value_or(0))) return false;
    }
    for (const auto& entry : samplers_) {
        const auto& source = stage.samplers[entry.source];
        const auto* offset = std::get_if<std::uint32_t>(&source.source);
        if constexpr (refresh) {
            if (!offset || !std::memcmp(previous.data() + *offset, current.data() + *offset,
                                        4 * sizeof(std::uint32_t))) continue;
        }
        const auto* words = offset ? current.data() + *offset :
                                   std::get<std::array<std::uint32_t, 4>>(source.source).data();
        MetalGuestSampler decoded{};
        std::array<std::uint32_t, 4> scratch;
        const auto sampler = SampleAddressing(stage, source,
            std::span<const std::uint32_t, 4>{words, 4}, scratch);
        TraceDepthSampler(stage, source, sampler, current);
        if (!resolver.try_sampler ||
            !resolver.try_sampler(resolver.ctx, entry.binding, sampler,
                                  source.depth_comparison, source.lowered_2d_addressing, decoded)) return false;
    }
    return true;
}

bool MetalRasterBindingReuse::RefreshSampled(
    const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> previous,
    std::span<const std::uint32_t> current, const MetalStageFastResolver& resolver,
    std::uint64_t stable_inactive) const {
    return ResolveSampled<true>(stage, previous, current, resolver, nullptr, stable_inactive);
}

bool MetalRasterBindingReuse::BindSampled(
    const MetalVerifiedShaderStage& stage, std::span<const std::uint32_t> current,
    const MetalStageFastResolver& resolver, DepthLookup depth, bool allow_null_buffers) const {
    // The full first bind builds the sampler-to-cube pairing. A new stage
    // must not use a raw guest border sampler before that analysis runs.
    const auto& lookup = stage.binding_lookup_cache;
    if (!FastMasks(depth != nullptr, allow_null_buffers) || !lookup || lookup->buf_count != stage.buffers.size() ||
        lookup->img_count != stage.images.size() || lookup->smp_count != stage.samplers.size()) return false;
    return ResolveSampled<false>(stage, {}, current, resolver, depth);
}

bool PrepareMetalShaderStageInputsInto(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
    const MetalVerifiedShaderStage& verified, const MetalGuestViewport& viewport,
    std::span<const MetalTessellationBinding> bindings, MetalShaderStageInputs& inputs,
    std::string& error, const MetalStageFastResolver* fast_resolver,
    bool specialization_verified, std::uint32_t pixel_samplers, MetalComputeBufferCheck* compute_check) {
    inputs.bindings.clear();
    inputs.pending_bindings.clear();
    inputs.textures.clear();
    inputs.binding_raw_textures.clear();
    inputs.binding_raw_samplers.clear();
    inputs.guest_buffers.clear();
    inputs.guest_buffer_writable.clear();
    inputs.flat_words.clear();
    inputs.flat_words_view = {};
    const auto ud = program.UserData();
    std::span<const std::uint32_t> words = ud;
    if (verified.srt) {
        const auto& srt = *verified.srt;
        if (!srt.refresh || srt.dword_count < ud.size() ||
            srt.dword_count > std::numeric_limits<std::uint16_t>::max()) {
            error = "Invalid shader resource table layout";
            return false;
        }
        if (specialization_verified) inputs.flat_words_view = srt.PeekVerifiedWords(memory, ud);
        if (!inputs.flat_words_view.empty()) {
            words = inputs.flat_words_view;
        } else {
            inputs.flat_words.resize(srt.dword_count);
            if (!(specialization_verified && srt.refresh_verified &&
                  srt.refresh_verified(memory, ud, inputs.flat_words))) {
                std::string read_error;
                if (!srt.refresh(memory, ud, inputs.flat_words, read_error)) {
                    error = "Could not refresh shader resource table";
                    if (!read_error.empty()) error += ": " + read_error;
                    return false;
                }
                if (!std::ranges::equal(ud, std::span{inputs.flat_words}.first<16>())) {
                    error = "Guest shader resource table has different user registers";
                    return false;
                }
            }
            words = inputs.flat_words;
        }
    }
    const auto* flat_binding = verified.srt && verified.srt->flat_buffer ?
        &*verified.srt->flat_buffer : nullptr;
    if (verified.bind_shadgt_aux_data) {
        inputs.aux = MakeMetalShadGtAuxData(viewport);
    }
    const auto mark_valid = [&](std::optional<std::uint32_t> shader_index) {
        if (!verified.bind_shadgt_aux_data || (shader_index && inputs.aux.MarkBufferValid(*shader_index))) {
            return true;
        }
        error = "Guest buffer has no valid shadGT shader buffer index";
        return false;
    };

    using Inputs = MetalShaderStageInputs;
    using Kind = MetalTessellationResourceKind;
    using Lookup = MetalVerifiedShaderStage::BindingLookupCache;
    auto& lookup = verified.binding_lookup_cache;
    if (!lookup || lookup->buf_count != verified.buffers.size() ||
        lookup->img_count != verified.images.size() ||
        lookup->smp_count != verified.samplers.size()) {
        auto built = std::make_shared<Lookup>();
        built->buf_count = verified.buffers.size();
        built->img_count = verified.images.size();
        built->smp_count = verified.samplers.size();
        built->buf_idx.fill(Lookup::kMissing);
        built->img_idx.fill(Lookup::kMissing);
        built->smp_idx.fill(Lookup::kMissing);
        const auto populate = [](const auto& vec, auto& table) {
            for (std::size_t idx = 0; idx < vec.size(); ++idx) {
                if (vec[idx].descriptor_set == 0 && vec[idx].descriptor_binding < Lookup::kMaxFastBinding) {
                    auto& slot = table[vec[idx].descriptor_binding];
                    slot = (slot == Lookup::kMissing) ? static_cast<std::int16_t>(idx) : Lookup::kAmbiguous;
                }
            }
        };
        populate(verified.buffers, built->buf_idx);
        populate(verified.images, built->img_idx);
        populate(verified.samplers, built->smp_idx);
        FindCubeSamplers(verified, *built);
        lookup = std::move(built);
    }
    const auto find_unique = [&](const auto& vec, const auto& table,
                                 std::uint32_t set, std::uint32_t bnd, bool& ambiguous) -> std::size_t {
        ambiguous = false;
        if (set == 0 && bnd < Lookup::kMaxFastBinding) {
            const std::int16_t idx = table[bnd];
            if (idx >= 0) return static_cast<std::size_t>(idx);
            ambiguous = (idx == Lookup::kAmbiguous);
            return vec.size();
        }
        std::size_t found = vec.size();
        for (std::size_t idx = 0; idx < vec.size(); ++idx) {
            if (vec[idx].descriptor_set == set && vec[idx].descriptor_binding == bnd) {
                if (found != vec.size()) {
                    ambiguous = true;
                    return vec.size();
                }
                found = idx;
            }
        }
        return found;
    };
    std::array<std::int16_t, 128> fast_indices;
    std::vector<std::int16_t> slow_indices;
    std::int16_t* indices_ptr = fast_indices.data();
    if (verified.buffers.size() <= fast_indices.size()) {
        std::fill_n(indices_ptr, verified.buffers.size(), std::int16_t{-1});
    } else {
        slow_indices.assign(verified.buffers.size(), std::int16_t{-1});
        indices_ptr = slow_indices.data();
    }
    if (pixel_samplers && (!verified.bind_shadgt_aux_data ||
        std::ranges::count_if(bindings, [](const auto& b) {
            return b.kind == Kind::PushConstants && b.shadgt_aux_data && b.count == 1 && !b.metal_index;
        }) != 1)) pixel_samplers = 0;
    bool has_aux = false;
    bool has_null_image = false;
    bool has_null_buffer = false;
    inputs.bindings.reserve(bindings.size());
    const auto add_pending = [&](const auto& value) {
        if (fast_resolver) inputs.pending_bindings.push_back(inputs.bindings.size());
        inputs.bindings.emplace_back(value);
    };
    const auto add_texture = [&](const MetalGuestTexture& image) -> MetalGuestTexture& {
        add_pending(Inputs::TextureIndex{inputs.textures.size()});
        return inputs.textures.emplace_back(image);
    };
    for (const auto& binding : bindings) {
        if (binding.kind == Kind::PushConstants && binding.shadgt_aux_data &&
            verified.bind_shadgt_aux_data && !has_aux && binding.count == 1) {
            add_pending(Inputs::AuxData{});
            has_aux = true;
            continue;
        }
        if ((binding.kind == Kind::Texture || binding.kind == Kind::StorageTexture) &&
            binding.count == 1) {
            bool ambiguous = false;
            const std::size_t img_i = find_unique(verified.images, lookup->img_idx,
                                                  binding.descriptor_set, binding.descriptor_binding, ambiguous);
            if (img_i == verified.images.size() && !ambiguous && binding.kind == Kind::Texture &&
                !binding.writable && verified.bind_shadgt_aux_data && MissingBindingFallbackEnabled()) {
                constexpr auto kFormat = MetalGuestTextureFormat::Rgba8Unorm;
                constexpr auto kType = MetalGuestTextureType::Texture2D;
                if (fast_resolver) {
                    add_pending(Inputs::InactiveSampledImage{kFormat, kType});
                } else {
                    add_texture(MetalGuestTexture::Unbacked(kFormat, kType));
                }
                has_null_image = true;
                RecordMissingBinding(verified, binding, memory.queue == MetalShaderInputMemory::Queue::Graphics);
                continue;
            }
            std::array<std::uint32_t, 8> image_words;
            if (img_i == verified.images.size() || !verified.images[img_i].ReadWords(words, image_words)) {
                error = "Shader texture needs one verified guest image descriptor for set " +
                        std::to_string(binding.descriptor_set) + " binding " +
                        std::to_string(binding.descriptor_binding);
                return false;
            }
            const auto* source = &verified.images[img_i];
            if (source->convert_cube_to_2d_array) ConvertSampledCube(image_words);
            const std::span<const std::uint32_t, 8> image{image_words};
            const auto index = source->shader_image_index.value_or(64);
            if (verified.bind_shadgt_aux_data && index >= 64) {
                error = "Shader texture has no valid shadGT shader image index";
                return false;
            }
            const bool depth = source->format == MetalGuestTextureFormat::Depth16 ||
                               source->format == MetalGuestTextureFormat::Depth32;
            const bool null_image = NullShaderImage(image, depth, binding.writable, source->type);
            const auto bind_null_image = [&](MetalGuestTextureFormat format) {
                if (fast_resolver && binding.kind == Kind::Texture && !binding.writable) {
                    add_pending(Inputs::InactiveSampledImage{format, source->type});
                } else {
                    add_texture(MetalGuestTexture::Unbacked(format, source->type));
                }
                has_null_image = true;
            };
            if (null_image && source->allow_null && verified.bind_shadgt_aux_data) {
                bind_null_image(source->format);
                continue;
            }
            const auto decode_format = LiveImageFormat(*source, image[1], depth);
            const std::uint32_t layer_prefix =
                (!binding.writable && source->sampled_layer_prefix) ? *source->sampled_layer_prefix : 0u;
            if (!depth && !binding.writable && fast_resolver && fast_resolver->try_texture) {
                if (fast_resolver->try_texture(
                        fast_resolver->ctx, inputs.bindings.size(), image, decode_format, source->type, layer_prefix)) {
                    if (verified.bind_shadgt_aux_data) {
                        inputs.aux.valid_images[index / 32] |= 1u << (index % 32);
                    }
                    inputs.bindings.emplace_back(Inputs::CachedTexture{});
                    continue;
                }
            }
            auto decoded_depth = depth ? DecodeMetalGuestSampledDepth(image, source->format, source->type)
                                       : std::nullopt;
            bool exceeds_resource_limits = false;
            const MetalGuestTexture* texture = !depth ? DecodeMetalGuestTextureCached(
                image, decode_format, source->type, &exceeds_resource_limits) : nullptr;
            if (!decoded_depth && !texture) {
                if (!depth && !binding.writable && binding.kind == Kind::Texture && source->allow_null &&
                    verified.bind_shadgt_aux_data && (InvalidSampledViewBounds(image, memory.map) ||
                        (source->type == MetalGuestTextureType::Texture2D && UnbackedDepthPrt(image, memory.map)))) {
                    bind_null_image(decode_format);
                    continue;
                }
                char detail[320];
                std::snprintf(detail, sizeof(detail),
                              "Shader guest image format or layout does not match its specialization "
                              "(set=%u binding=%u dword=%u format=%u type=%u words=[%#x %#x %#x %#x %#x %#x %#x %#x])",
                              binding.descriptor_set, binding.descriptor_binding, source->descriptor_dword,
                              static_cast<unsigned>(source->format), static_cast<unsigned>(source->type),
                              image[0], image[1], image[2], image[3], image[4], image[5], image[6], image[7]);
                error = detail;
                return false;
            }
            // On a completely nonresident PRT image the guest reads zero and
            // discards stores. shadGT guards both operations with valid_images.
            // Keep the full view as soon as any page has a CPU or GPU producer.
            const bool sparse_storage = texture && binding.kind == Kind::StorageTexture &&
                                        texture->layout == MetalGuestTextureLayout::Depth2DThinPrt256;
            if (texture && ((binding.kind == Kind::Texture && !binding.writable) || sparse_storage) &&
                source->allow_null && verified.bind_shadgt_aux_data) {
                const auto offset = texture->mips.front().guest_offset;
                const auto address = texture->address + offset;
                const auto size = texture->GuestReadBytes() - offset;
                // shadGT clears the image-valid bit for an unmapped T#. Preserve partially
                // mapped views and GPU-owned data for the renderer's subresource resolver.
                if (exceeds_resource_limits || (!memory.map.IsValidMapping(address, 1) &&
                    memory.map.MappedRanges(address, size).empty() &&
                    !memory.map.IsSubresourceGpuWritten(address, size))) {
                    bind_null_image(decode_format);
                    continue;
                }
            }
            if (verified.bind_shadgt_aux_data) {
                inputs.aux.valid_images[index / 32] |= 1u << (index % 32);
            }
            if (decoded_depth) {
                add_pending(*decoded_depth);
            } else {
                const std::size_t slot_idx = inputs.bindings.size();
                auto& dst = add_texture(*texture);
                if (source->sampled_layer_prefix && dst.type == MetalGuestTextureType::Texture2DArray &&
                    !binding.writable) {
                    // Mip offsets still describe the original guest array.
                    dst.layers = std::min(dst.layers, *source->sampled_layer_prefix);
                }
                if (!binding.writable && fast_resolver && fast_resolver->try_texture) {
                    inputs.binding_raw_textures.push_back(Inputs::RawTextureKey{
                        slot_idx, image_words, decode_format, source->type, layer_prefix});
                }
            }
            continue;
        }
        if (binding.kind == Kind::Sampler && binding.count == 1) {
            bool ambiguous = false;
            const std::size_t smp_i = find_unique(verified.samplers, lookup->smp_idx,
                                                  binding.descriptor_set, binding.descriptor_binding, ambiguous);
            if (smp_i == verified.samplers.size()) {
                if (!ambiguous && MissingBindingFallbackEnabled()) {
                    add_pending(DefaultFallbackSampler());
                    RecordMissingBinding(verified, binding, memory.queue == MetalShaderInputMemory::Queue::Graphics);
                    continue;
                }
                error = "Shader sampler needs one verified guest sampler descriptor";
                return false;
            }
            const auto* source = &verified.samplers[smp_i];
            const auto* inline_words = std::get_if<std::array<std::uint32_t, 4>>(&source->source);
            const auto* dword = std::get_if<std::uint32_t>(&source->source);
            if (dword && *dword > words.size() - 4) {
                error = "Shader sampler descriptor exceeds its shader resource table";
                return false;
            }
            const std::span<const std::uint32_t, 4> guest{
                inline_words ? inline_words->data() : words.data() + *dword, 4};
            std::array<std::uint32_t, 4> scratch;
            const auto sampler = SampleAddressing(verified, *source, guest, scratch);
            TraceDepthSampler(verified, *source, sampler, words);
            // The descriptor lookup is cached by layout. Independently prove
            // this slot and its bindings are still unique before specializing.
            const auto mark_pixel_sampler = [&](const MetalGuestSampler* cached) {
                if (!pixel_samplers || binding.metal_index >= 16 ||
                    !(pixel_samplers & (1u << binding.metal_index)) ||
                    source->depth_comparison || source->lowered_2d_addressing ||
                    !metal::pixels::Eligible(guest) ||
                    !std::equal(guest.begin(), guest.end(), sampler.begin())) return;
                const auto matches = [&](const auto& descriptor) {
                    return descriptor.descriptor_set == binding.descriptor_set &&
                           descriptor.descriptor_binding == binding.descriptor_binding;
                };
                if (!matches(*source) || std::ranges::count_if(verified.samplers, matches) != 1) return;
                if (std::ranges::count_if(bindings, [&](const auto& b) {
                        return b.kind == Kind::Sampler && binding.metal_index >= b.metal_index &&
                               binding.metal_index - b.metal_index < b.count;
                    }) != 1) return;
                if (cached && DecodeMetalGuestSampler(sampler, false) != *cached) return;
                inputs.aux.pixel_samplers[0] |= 1u << binding.metal_index;
            };
            if (fast_resolver && fast_resolver->try_sampler) {
                MetalGuestSampler cached_decoded{};
                if (fast_resolver->try_sampler(
                        fast_resolver->ctx, inputs.bindings.size(), sampler, source->depth_comparison,
                        source->lowered_2d_addressing, cached_decoded)) {
                    mark_pixel_sampler(&cached_decoded);
                    inputs.bindings.emplace_back(Inputs::CachedSampler{cached_decoded});
                    continue;
                }
            }
            const auto decoded = DecodeMetalGuestSampler(sampler, source->depth_comparison, source->lowered_2d_addressing);
            if (!decoded) {
                error = "Unsupported guest sampler state";
                return false;
            }
            const std::size_t slot_idx = inputs.bindings.size();
            mark_pixel_sampler(nullptr);
            add_pending(*decoded);
            if (fast_resolver && fast_resolver->try_sampler) {
                std::array<std::uint32_t, 4> sw{};
                std::memcpy(sw.data(), sampler.data(), sizeof(sw));
                inputs.binding_raw_samplers.push_back(Inputs::RawSamplerKey{
                    slot_idx, sw, source->depth_comparison, source->lowered_2d_addressing});
            }
            continue;
        }
        if ((binding.kind != Kind::UniformBuffer && binding.kind != Kind::StorageBuffer) ||
            binding.count != 1) {
            error = "Guest shader binding is outside the supported guest buffer layout";
            return false;
        }
        bool buf_ambiguous = false;
        const std::size_t buf_i = find_unique(verified.buffers, lookup->buf_idx,
                                              binding.descriptor_set, binding.descriptor_binding, buf_ambiguous);
        if (flat_binding &&
            flat_binding->descriptor_set == binding.descriptor_set &&
            flat_binding->descriptor_binding == binding.descriptor_binding) {
            if (binding.kind != Kind::StorageBuffer || buf_i != verified.buffers.size() || buf_ambiguous) {
                error = "Ambiguous or incompatible shader flat buffer binding";
                return false;
            }
            if (!mark_valid(flat_binding->shader_buffer_index)) return false;
            add_pending(Inputs::FlatBuffer{});
            continue;
        }
        if (buf_i == verified.buffers.size()) {
            error = "Guest shader binding needs one verified guest buffer descriptor (set=" +
                    std::to_string(binding.descriptor_set) + " binding=" +
                    std::to_string(binding.descriptor_binding) + ")";
            return false;
        }
        const auto* source = &verified.buffers[buf_i];
        if (source->kind == MetalVerifiedShaderBuffer::Kind::SharedMemory) {
            if (!mark_valid(source->shader_buffer_index)) return false;
            add_pending(Inputs::SharedMemory{});
            continue;
        }
        if (source->kind == MetalVerifiedShaderBuffer::Kind::GdsBuffer) {
            if (!mark_valid(source->shader_buffer_index)) return false;
            add_pending(Inputs::GdsBuffer{binding.writable || source->writable});
            continue;
        }
        const bool skip_buf_map_check =
            specialization_verified && verified.srt && static_cast<bool>(verified.program.matches_specialization);
        std::int16_t& index = indices_ptr[buf_i];
        if (index < 0) {
            const auto descriptor = ResolveBoundMetalGuestShaderBuffer(*source, program, words, &memory.map,
                                                                  skip_buf_map_check);
            if (!descriptor) {
                if (!source->resolve && !HasBufferDescriptorWords(words, source->descriptor_dword)) {
                    error = "Guest buffer descriptor exceeds its shader resource table";
                } else {
                    error = "Guest buffer descriptor does not match its specialization";
                    if (compute_check) {
                        compute_check->descriptor_mismatch = true;
                        error += " (binding=" + std::to_string(source->descriptor_binding) +
                                 " stride=" + std::to_string(source->stride) +
                                 " writable=" + std::to_string(source->writable || binding.writable) +
                                 " specialized_null=" + std::to_string(source->null_descriptor) + ")";
                    }
                }
                return false;
            }
            // An overwritten descriptor can look like a strided UAV spanning most of
            // guest VA. Never scan that range for producers. Normal sparse buffers,
            // mapped bases and open-ended descriptors keep their existing semantics.
            const bool invalid_output = compute_check && (source->writable || binding.writable) &&
                descriptor->stride && !descriptor->open_ended && descriptor->byte_size > UINT32_MAX &&
                descriptor->byte_size > compute_check->max_length &&
                !memory.map.IsValidMapping(descriptor->address, 1);
            if (invalid_output) {
                compute_check->invalid_address = descriptor->address;
                compute_check->invalid_size = descriptor->byte_size;
                if (!compute_check->final_attempt) {
                    error = "Unpublished oversized compute output descriptor";
                    return false;
                }
            }
            if (source->null_descriptor || invalid_output) {
                if (!verified.bind_shadgt_aux_data || source->shader_buffer_index.value_or(64) >= 64) {
                    error = "Null buffer requires a shadGT buffer validity index";
                    return false;
                }
                add_pending(Inputs::NullBuffer{});
                has_null_buffer = true;
                continue;
            }
            if (!mark_valid(source->shader_buffer_index)) return false;
            const bool writable = binding.writable || source->writable;
            if (!writable && fast_resolver && fast_resolver->try_buffer &&
                fast_resolver->try_buffer(fast_resolver->ctx, inputs.bindings.size(),
                                          descriptor->address, descriptor->byte_size)) {
                inputs.bindings.emplace_back(Inputs::CachedBuffer{descriptor->address, descriptor->byte_size});
                continue;
            }
            index = static_cast<std::int16_t>(inputs.guest_buffers.size());
            inputs.guest_buffers.push_back(*descriptor);
            inputs.guest_buffer_writable.push_back(static_cast<std::uint8_t>(writable));
        } else if (binding.writable || source->writable) {
            inputs.guest_buffer_writable[static_cast<std::size_t>(index)] = 1;
        }
        add_pending(static_cast<std::size_t>(index));
    }
    if (has_null_buffer && !has_aux) {
        error = "Null buffer requires the shadGT buffer validity mask";
        return false;
    }
    if (has_null_image && !has_aux) {
        error = "Null image requires the shadGT image validity mask";
        return false;
    }
    error.clear();
    return true;
}

std::optional<MetalShaderStageInputs> PrepareMetalShaderStageInputs(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
    const MetalVerifiedShaderStage& verified, const MetalGuestViewport& viewport,
    std::span<const MetalTessellationBinding> bindings, std::string& error) {
    MetalShaderStageInputs inputs;
    if (!PrepareMetalShaderStageInputsInto(memory, program, verified, viewport, bindings, inputs, error)) {
        return std::nullopt;
    }
    return inputs;
}

std::optional<MetalGuestShader> ReadMetalGuestShader(const GuestMemoryMap& memory,
                                                    std::uint64_t shader_address,
                                                    std::size_t max_code_words) {
    if (shader_address == 0 || shader_address % kWordBytes != 0) {
        return std::nullopt;
    }

    const auto metadata = FindMetadata(memory, shader_address);
    if (!metadata || metadata->code_bytes / kWordBytes > max_code_words ||
        memory.IsSubresourceGpuWritten(shader_address + metadata->record_offset, kMetadataBytes)) {
        return std::nullopt;
    }

    MetalGuestShader shader{std::vector<std::uint32_t>(metadata->code_bytes / kWordBytes),
                            metadata->hash};
    bool gpu_written = false;
    if (!memory.ReadSubresource(shader_address, shader.code.data(), metadata->code_bytes, &gpu_written) ||
        gpu_written) {
        return std::nullopt;
    }
    return shader;
}

std::optional<MetalGuestShader> ReadMetalGuestShader(const MetalShaderInputMemory& memory,
                                                    std::uint64_t shader_address,
                                                    std::size_t max_code_words) {
    if (auto shader = ReadMetalGuestShader(memory.map, shader_address, max_code_words)) {
        return shader;
    }
    if (!memory.HasReader() || shader_address == 0 || shader_address % kWordBytes != 0) {
        return std::nullopt;
    }
    if (memory.map.IsSubresourceGpuWritten(shader_address, kWordBytes * 2)) {
        std::array<std::byte, kWordBytes * 2> probe{};
        if (!memory.Read(shader_address, probe)) return std::nullopt;
    }
    auto metadata = FindMetadata(memory.map, shader_address);
    if (!metadata && memory.map.IsSubresourceGpuWritten(shader_address, kChunkBytes)) {
        std::vector<std::byte> probe(kChunkBytes);
        if (memory.Read(shader_address, probe)) {
            metadata = FindMetadata(memory.map, shader_address);
        }
    }
    if (!metadata || metadata->code_bytes / kWordBytes > max_code_words) {
        return std::nullopt;
    }
    const std::size_t total_bytes = static_cast<std::size_t>(metadata->record_offset) + kMetadataBytes;
    if (memory.map.IsSubresourceGpuWritten(shader_address, total_bytes)) {
        std::vector<std::byte> materialized(total_bytes);
        if (!memory.Read(shader_address, materialized)) return std::nullopt;
    }
    return ReadMetalGuestShader(memory.map, shader_address, max_code_words);
}

} // namespace armgt
