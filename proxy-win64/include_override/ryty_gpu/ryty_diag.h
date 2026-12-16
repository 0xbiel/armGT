#pragma once
#include <cstdint>
namespace RyDiag {
enum class Zone : std::uint32_t {
    GameSubmit = 0,
    GameFlip = 1,
    GpuEventSent = 2,
};
inline void Mark(Zone, std::uint64_t = 0) noexcept {}
} // namespace RyDiag
#define RYDIAG_SCOPE(x) ((void)0)
