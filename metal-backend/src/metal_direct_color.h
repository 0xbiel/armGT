#pragma once

#include <armgt/direct/air.hpp>
#include <cstdint>
#include <optional>

namespace armgt::metal {

[[nodiscard]] constexpr std::optional<direct::air::ColorOrder> DirectColorOrder(
    std::uint32_t info, std::uint32_t blend, bool dual, bool eqaa = false) {
    using Order = direct::air::ColorOrder;
    const auto swap = (info >> 11) & 3u;
    if (swap < 2) return Order::Rgba;
    const auto format = (info >> 2) & 31u;
    const auto number = (info >> 8) & 7u;
    // CB_11_11_10 reverses RGB relative to Metal's RG11B10Float. The
    // guest's StandardReverse cancels that difference, including for blends.
    if (format == 7 && number == 7 && swap == 2) return Order::Rgba;
    if (format != 10 || number || dual) return {};
    if (eqaa && info == 0xf028 && blend == 0x65000504) return Order::AbgrSourceAlpha;
    if (!eqaa && info == 0x9028 && blend == 0x65010504) return Order::AbgrOver;
    if (!eqaa && info == 0x9028 && blend == 0x64000401) return Order::AbgrAddSrcAlpha;
    // Logical alpha moves into red. Metal's fixed-function alpha blending
    // would read the wrong component, so require disabled or bypassed blend.
    if ((blend & (1u << 30)) && !(info & (1u << 16))) return {};
    return swap == 2 ? Order::Abgr : Order::Argb;
}

} // namespace armgt::metal
