#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace armgt::direct {

enum class Format : std::uint8_t {
    Sop1, Sop2, Sopk, Sopp, Sopc, Smrd, Vop1, Vop2, Vop3, Vopc, Vintrp,
    Ds, Mubuf, Mtbuf, Mimg, Exp
};

struct Instruction {
    Format format{};
    std::uint16_t opcode{}; // Raw opcode field. EXP has no opcode and uses zero.
    std::uint32_t pc{};     // Offset in dwords from code[0].
    std::uint32_t lo{};
    std::uint32_t hi{};     // Extension or literal, zero for single-word encodings.
    std::uint8_t words{};
};

// DS_SWIZZLE_B32 in quad mode. Every two-bit selector must name
// the same source lane. Bit-mask mode, GDS and reserved fields are excluded.
[[nodiscard]] constexpr bool IsQuadBroadcast(const Instruction& i) noexcept {
    return i.format==Format::Ds && i.opcode==53 && i.words==2 && !(i.hi&0xffff00u) &&
           (i.lo&0x3ffffu)==(0x8000u | 0x55u*(i.lo&3u));
}

// Decode one GCN 1.x instruction from a bounded stream of native uint32_t values.
// Returns nullopt on invalid encoding or truncation. Call only at instruction starts.
[[nodiscard]] std::optional<Instruction> Decode(
    std::span<const std::uint32_t> code, std::uint32_t pc) noexcept;

} // namespace armgt::direct
