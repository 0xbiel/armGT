#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string_view>

namespace armgt {

// Two independent append-only stores share a disk budget. Fixed halves let
// either compiler enforce its limit without synchronizing with the other one.
// The optional warm list, archives and index writers stay off in this mode.
inline std::optional<std::uint64_t> StageFileLimit() noexcept {
    const char* value = std::getenv("ARMGT_STAGE_CACHE_MIB");
    if (!value) return std::nullopt;
    std::string_view text{value};
    const auto* end = text.data() + text.size();
    std::uint64_t mib = 0;
    const auto result = std::from_chars(text.data(), end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib > 16384) return 0;
    return mib << 19;
}

constexpr bool FitsStageFile(std::uint64_t limit, std::uint64_t offset, std::uint64_t bytes) {
    return offset <= limit && bytes <= limit - offset;
}

// Compute dispatches can publish data needed by later commands. Leave room
// for late compute kernels when asynchronous graphics variants fill the file.
constexpr std::uint64_t GraphicsMslLimit(std::uint64_t limit) {
    return limit - std::min<std::uint64_t>(limit / 32, 1u << 20);
}

// Keep an existing store in its original format. Switching budgets must
// never silently allocate a second cache in the same directory.
inline std::optional<bool> UsePackedStageFile(const std::filesystem::path& legacy,
                                             const std::filesystem::path& packed, bool limited) {
    std::error_code ec;
    if (std::filesystem::exists(legacy, ec)) return false;
    if (ec) return std::nullopt;
    const bool use_packed = limited || std::filesystem::exists(packed, ec);
    if (ec) return std::nullopt;
    return use_packed;
}

} // namespace armgt
