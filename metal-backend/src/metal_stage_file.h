#pragma once

#include "armgt/metal_stage_payload.hpp"
#include "metal_raster_shader.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <unistd.h>

namespace armgt::stage_file {

inline constexpr std::uint32_t kMslMagic = 0x4D534C31u;
inline constexpr std::uint32_t kPackedMslMagic = 0x4D534C32u;
// Metal post-tessellation vertex functions cannot receive threads_per_simdgroup.
// The translator specializes the physical width and includes it in the disk key.
inline constexpr unsigned kDomainSimdWidth = 32;

enum : std::uint32_t {
    kStageKindVertex = 1u,
    kStageKindFragment = 2u,
    kStageKindCompute = 3u,
    kStageKindGeomCompute = 4u,
    // A tessellation program is five records keyed by its whole translation key: the four
    // stages, then one record whose source holds the program metadata.
    kStageKindTessVertex = 5u,
    kStageKindTessHull = 6u,
    kStageKindTessDomain = 7u,
    kStageKindTessFragment = 8u,
    kStageKindTessMeta = 9u,
};

// Both versions omit trailing alignment padding. MSL2 can store the source
// as a compressed block. Entry point and binding metadata stay directly readable.
struct StageRecordHeader {
    static constexpr std::uint8_t kPackedSource = 4;
    MetalRasterStageId key;
    std::uint32_t ep_len, src_len, res_count, fragment_outputs;
    std::uint8_t flags;
    bool Valid(bool allow_packed) const {
        return ep_len && ep_len <= 1024 && src_len && src_len <= stage_payload::kMaxSource &&
               res_count <= 512 && (!(flags & kPackedSource) || (allow_packed && src_len > stage_payload::kHeader));
    }
};
constexpr std::size_t kStageHeaderBytes = offsetof(StageRecordHeader, flags) + 1;
static_assert(kStageHeaderBytes == 41);

struct StageDiskBinding {
    std::uint32_t kind, set, binding, metal_index, sampler_index, count;
    std::uint8_t flags;
};
static_assert(sizeof(StageDiskBinding) == 28);

inline std::size_t StagePayloadBytes(const StageRecordHeader& h) {
    return h.ep_len + h.src_len + h.res_count * sizeof(StageDiskBinding);
}

inline bool ReadStageBytes(int fd, off_t& offset, void* data, std::size_t size) {
    auto* bytes = static_cast<char*>(data);
    while (size) {
        const auto n = ::pread(fd, bytes, size, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes += n;
        offset += n;
        size -= static_cast<std::size_t>(n);
    }
    return true;
}

} // namespace armgt::stage_file
