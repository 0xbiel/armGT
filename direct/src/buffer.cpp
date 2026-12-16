#include <armgt/direct/buffer.hpp>

#include <limits>

namespace armgt::direct {
namespace {
using U = std::uint32_t;
using Wide = std::uint64_t;
constexpr U MaxU = std::numeric_limits<U>::max();

std::string Number(U value) {
    return std::to_string(value) + "u";
}

std::optional<BufferBinding> DecodeDescriptor(std::span<const U> d, bool checked_raw_only) noexcept {
    // AMD Sea Islands ISA section 8.1.7, table 8.5. Raw dword loads ignore
    // the format and channel selectors. Only linear GPU addresses are valid.
    if (d.size() != 4) return std::nullopt;
    if ((d[0] | d[1] | d[2] | d[3]) == 0) return BufferBinding{0, 0, 0, 0, true};
    constexpr U swizzles = (1u << 30) | (1u << 31);
    constexpr U unsupported = (1u << 23) | (1u << 24) | (1u << 25) |
                              (1u << 26) | (3u << 30); // TID, ATC, hash, heap, type
    if ((d[1] & swizzles) || (d[3] & unsupported)) return std::nullopt;
    const Wide address = d[0] | (Wide{d[1] & 0xffffu} << 32);
    const U stride = (d[1] >> 16) & 0x3fffu;
    const Wide bytes = Wide{d[2]} * (stride ? stride : 1u);
    if (checked_raw_only && !address && !d[2])
        return BufferBinding{0, 0, stride, 0, true};
    if (!address || (address & 3) || bytes > MaxU || address + bytes > (Wide{1} << 48))
        return std::nullopt;
    return BufferBinding{address, static_cast<U>(bytes), stride, d[2], false};
}

} // namespace

std::optional<BufferBinding> DecodeBuffer(std::span<const U> d) noexcept {
    return DecodeDescriptor(d, false);
}

std::optional<BufferBinding> DecodeCheckedRawBuffer(std::span<const U> d) noexcept {
    return DecodeDescriptor(d, true);
}

std::optional<BufferLoad> DecodeBufferLoad(const Instruction& i,
                                           const ResourceUse& u) noexcept {
    if (i.format != Format::Mubuf || i.words != 2 || (i.lo >> 26) != 0x38 ||
        i.opcode != ((i.lo >> 18) & 127) || i.opcode < 12 || i.opcode > 15)
        return std::nullopt;
    // No global/system coherence, ADDR64, LDS, TFE, or reserved bits.
    if ((i.lo & 0x0203c000u) || (i.hi & 0x00e00000u)) return std::nullopt;
    constexpr U lanes[] = {1, 2, 4, 3};
    const U n = lanes[i.opcode - 12];
    const U addr = i.hi & 255, data = (i.hi >> 8) & 255;
    const U descriptor = ((i.hi >> 16) & 31) * 4;
    const bool index = (i.lo & 0x2000) != 0, offset = (i.lo & 0x1000) != 0;
    if (descriptor > 100 || data > 256 - n || (index && offset && addr == 255))
        return std::nullopt;

    const U scalar = i.hi >> 24, immediate = i.lo & 4095;
    const bool dynamic_scalar = u.offset_sgpr != kNoSgpr;
    if (!u.reachable || u.resource == kNoResource || u.sampler != kNoResource ||
        u.formatted || u.width_bytes != n * 4 || u.vector_offset != offset ||
        u.vector_index != index || u.dynamic != (offset || index || dynamic_scalar) ||
        u.offset_bytes < immediate) return std::nullopt;
    if (scalar < 104) {
        if (dynamic_scalar && (u.offset_sgpr != scalar || u.offset_bytes != immediate))
            return std::nullopt;
    } else {
        // Only non-negative integer inline constants are supported here.
        if (scalar < 128 || scalar > 192 || dynamic_scalar ||
            u.offset_bytes - immediate != scalar - 128) return std::nullopt;
    }
    return BufferLoad{data, addr, n, index, offset};
}

std::string_view BufferLoadMSL() noexcept {
    // Section 8.1.5. SOFFSET displaces the base, not the within-record
    // offset. Bound each word by both the physical byte extent and the
    // remaining record when IDXEN and a nonzero stride are present.
    // The host guarantees bytes <= descriptor size. Consequently testing
    // row < bytes also proves index < num_records for nonzero stride.
    return R"MSL(
inline uint4 armgt_load_dw(const device uint* p, uint bytes, uint stride,
                          uint idx, uint voff, uint soff, uint imm,
                          uint lanes, bool indexed) {
    uint4 value = uint4(0u);
    if (metal::mulhi(idx, stride) != 0u || voff > ~imm) return value;
    uint row = idx * stride;
    uint offset = voff + imm;
    if (row >= bytes || soff >= bytes - row || offset >= bytes - row - soff)
        return value;
    uint first = (row + soff + offset) >> 2u;
    uint live = (bytes >> 2u) - first;
    if (indexed && stride != 0u) {
        if (offset >= stride) return value;
        live = metal::min(live, ((stride - offset - 1u) >> 2u) + 1u);
    }
    if (live > 0u) value.x = p[first];
    if (lanes > 1u && live > 1u) value.y = p[first + 1u];
    if (lanes > 2u && live > 2u) value.z = p[first + 2u];
    if (lanes > 3u && live > 3u) value.w = p[first + 3u];
    return value;
}
)MSL";
}

std::optional<std::string> BufferExpression(
    const Instruction& i, const ResourceUse& u, std::string_view pointer,
    std::string_view byte_length, std::string_view stride, std::string_view index,
    std::string_view vector_offset, std::string_view scalar_offset) {
    const auto load = DecodeBufferLoad(i, u);
    if (!load || pointer.empty() || byte_length.empty() || stride.empty() ||
        (load->indexed && index.empty()) || (load->offset && vector_offset.empty()) ||
        (u.offset_sgpr != kNoSgpr && scalar_offset.empty())) return std::nullopt;
    const U immediate = i.lo & 4095;
    std::string s{"armgt_load_dw("};
    s.reserve(112);
    auto arg = [&](std::string_view v) { s.append(v).push_back(','); };
    arg(pointer);
    arg(byte_length);
    arg(stride);
    arg(load->indexed ? index : "0u");
    arg(load->offset ? vector_offset : "0u");
    if (u.offset_sgpr != kNoSgpr) arg(scalar_offset);
    else arg(Number(u.offset_bytes - immediate));
    arg(Number(immediate));
    arg(Number(load->lanes));
    s += load->indexed ? "true)" : "false)";
    return s;
}

} // namespace armgt::direct
