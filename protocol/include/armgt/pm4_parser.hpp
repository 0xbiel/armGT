#pragma once

#include <cstddef>
#include <cstdint>

namespace armgt {

// AMD Sea Islands / Liverpool PM4 Type-3 packet header and common opcodes.
// Parsed directly from zero-copy shared guest memory on native arm64.
struct Pm4Type3Header {
    std::uint32_t raw = 0;

    constexpr std::uint32_t PacketType() const noexcept { return (raw >> 30) & 0x3u; }
    constexpr std::uint32_t Count() const noexcept { return (raw >> 16) & 0x3FFFu; } // N - 1 body dwords
    constexpr std::uint32_t Opcode() const noexcept { return (raw >> 8) & 0xFFu; }
    constexpr std::uint32_t Predicate() const noexcept { return raw & 0x1u; }
    constexpr std::uint32_t TotalDwords() const noexcept { return Count() + 2u; }
};

namespace pm4 {
inline constexpr std::uint32_t kType0 = 0u;
inline constexpr std::uint32_t kType2 = 2u;
inline constexpr std::uint32_t kType3 = 3u;

inline constexpr std::uint32_t kItNop = 0x10u;
inline constexpr std::uint32_t kItDispatchDirect = 0x15u;
inline constexpr std::uint32_t kItDispatchIndirect = 0x16u;
inline constexpr std::uint32_t kItDrawIndexIndirect = 0x25u;
inline constexpr std::uint32_t kItDrawIndex2 = 0x27u;
inline constexpr std::uint32_t kItDrawIndexAuto = 0x2Du;
inline constexpr std::uint32_t kItIndirectBuffer = 0x3Fu;
inline constexpr std::uint32_t kItEventWriteEop = 0x47u;
inline constexpr std::uint32_t kItReleaseMem = 0x49u;
inline constexpr std::uint32_t kItSetContextReg = 0x69u;
inline constexpr std::uint32_t kItSetShReg = 0x76u;
inline constexpr std::uint32_t kItSetUconfigReg = 0x79u;

struct ParseSummary {
    std::uint64_t packets = 0;
    std::uint64_t draws = 0;
    std::uint64_t dispatches = 0;
    std::uint64_t eops = 0;
    std::uint64_t reg_writes = 0;
    std::uint64_t truncated = 0;
};

// Zero-copy linear PM4 stream scanner (arm64 native).
inline ParseSummary ParseCommandBuffer(const std::uint32_t* dwords, std::size_t dword_count) noexcept {
    ParseSummary summary{};
    std::size_t idx = 0;
    while (idx < dword_count) {
        const std::uint32_t word = dwords[idx];
        const std::uint32_t type = (word >> 30) & 0x3u;
        if (type == kType2) {
            ++summary.packets;
            ++idx;
            continue;
        }
        if (type == kType0) {
            const std::uint32_t count = ((word >> 16) & 0x3FFFu) + 2u;
            if (idx + count > dword_count) {
                ++summary.truncated;
                break;
            }
            ++summary.packets;
            summary.reg_writes += (count - 1u);
            idx += count;
            continue;
        }
        if (type != kType3) {
            // Type-1 / unknown word: stop scanning safely.
            ++summary.truncated;
            break;
        }
        const Pm4Type3Header hdr{word};
        const std::uint32_t step = hdr.TotalDwords();
        if (idx + step > dword_count) {
            ++summary.truncated;
            break;
        }
        ++summary.packets;
        switch (hdr.Opcode()) {
        case kItDrawIndexIndirect:
        case kItDrawIndex2:
        case kItDrawIndexAuto:
            ++summary.draws;
            break;
        case kItDispatchDirect:
        case kItDispatchIndirect:
            ++summary.dispatches;
            break;
        case kItEventWriteEop:
        case kItReleaseMem:
            ++summary.eops;
            break;
        case kItSetContextReg:
        case kItSetShReg:
        case kItSetUconfigReg:
            ++summary.reg_writes;
            break;
        default:
            break;
        }
        idx += step;
    }
    return summary;
}

} // namespace pm4

} // namespace armgt
