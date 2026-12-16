#pragma once

#include <armgt/direct/image.hpp>
#include <armgt/direct/vertex_fetch.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>

namespace armgt::metal::vertex_mip {

using U = std::uint32_t;

// Recognize the data flow, never a shader hash. In straight-line code every
// explicit LOD must be the same PARAM0.Z, possibly copied by V_MOV_B32.
inline bool Taps(std::span<const U> code, unsigned samples) {
    using F = direct::Format;
    if (!samples || samples > 16 || code.empty() || code.size() > 160) return false;
    enum Value : unsigned char { Unknown, First, Lod };
    std::array<Value, 256> values{};
    for (U pc = 0; pc < code.size();) {
        const auto i = direct::Decode(code, pc);
        if (!i) return false;
        pc += i->words;
        const auto op = i->opcode;
        const auto dst = (i->lo >> 17) & 255;
        switch (i->format) {
        case F::Sopp:
            if (op == 1) return pc == code.size() && samples == 0;
            if (op != 12) return false;
            break;
        case F::Sop1: if (op != 3) return false; break;
        case F::Smrd: case F::Exp: break;
        case F::Vintrp: {
            auto& out = values[(i->lo >> 18) & 255];
            const bool z = ((i->lo >> 8) & 255) == 2;
            if (z && !op && !(i->lo & 255)) out = First;
            else if (z && op == 1 && (i->lo & 255) == 1 && out == First) out = Lod;
            else out = Unknown;
            break;
        }
        case F::Vop1: {
            if (op != 1) return false;
            const auto src = i->lo & 511;
            values[dst] = src >= 256 && values[src - 256] == Lod ? Lod : Unknown;
            break;
        }
        case F::Vop2:
            if (op != 3 && op != 5 && op != 8 && op != 47) return false;
            values[dst] = Unknown;
            break;
        case F::Vop3:
            if (op != 321) return false;
            values[i->lo & 255] = Unknown;
            break;
        case F::Mimg: {
            const auto image = direct::DecodeImage(*i);
            if (!samples || !image || image->opcode != 36 || image->da || image->dmask != 7 ||
                image->unorm || image->tfe || image->lwe || image->r128 || image->auxiliary_bit ||
                image->vaddr > 253 || image->vdata > 253 || values[image->vaddr + 2] != Lod)
                return false;
            --samples;
            for (unsigned j = 0; j < 3; ++j) values[image->vdata + j] = Unknown;
            break;
        }
        default: return false;
        }
    }
    return false;
}

// Prove that PARAM0.Z is an unmodified fetch result. Exclude branches,
// compressed exports, loads after fetch and all unknown vector writes.
inline std::optional<U> Vertex(std::span<const U> code) {
    using F = direct::Format;
    if (code.empty() || code.size() > 64) return {};
    std::array<bool, 256> changed{};
    std::optional<U> result;
    bool fetch = false;
    for (U pc = 0; pc < code.size();) {
        const auto i = direct::Decode(code, pc);
        if (!i) return {};
        pc += i->words;
        const auto op = i->opcode;
        if (!fetch) {
            if (i->format != F::Sop1) return {};
            if (op == 33) fetch = true;
            else if (op != 3) return {};
            continue;
        }
        switch (i->format) {
        case F::Sopp:
            if (op == 1 && pc == code.size()) return result;
            if (op != 12) return {};
            break;
        case F::Smrd: break;
        case F::Vop1: case F::Vop2:
            if (i->format == F::Vop1 ? op != 1 : op != 8 && op != 31) return {};
            changed[(i->lo >> 17) & 255] = true;
            break;
        case F::Exp: {
            const auto target = (i->lo >> 4) & 63;
            if (target == 12) break;
            const auto z = (i->hi >> 16) & 255;
            if (target != 32 || result || (i->lo & 0x404u) != 4u || changed[z]) return {};
            result = z;
            break;
        }
        default: return {};
        }
    }
    return {};
}

// Use the same typed layout and channel selection as the compiled vertex
// fetch. Four records or one zero-stride constant must agree exactly.
inline std::optional<U> Constant(const direct::air::vertex::VertexAttribute& a, U z,
                                 U stride, std::span<const std::byte> bytes) {
    if (z < a.destination || z - a.destination >= a.count || !a.count || a.count > 4 ||
        (a.control >> 12 & 7) != 7 || (stride & 3)) return {};
    const U fmt = a.control >> 15 & 15, selector = (a.control >> (3 * (z - a.destination))) & 7;
    const bool half = fmt == 12 || fmt == 5;
    const U channels = fmt == 14 || fmt == 12 ? 4 : fmt == 13 ? 3 :
                       fmt == 11 || fmt == 5 ? 2 : fmt == 4 ? 1 : 0;
    const U width = half ? 2 : 4;
    if (!channels || selector < 4 || selector - 4 >= channels || (stride && stride < channels * width) ||
        std::uint64_t{3} * stride + channels * width > bytes.size()) return {};
    std::optional<U> result;
    for (U v = 0; v != 4; ++v) {
        const auto* p = bytes.data() + std::size_t{v} * stride + (selector - 4) * width;
        U bits{};
        std::memcpy(&bits, p, width);
        const float value = half ? float(std::bit_cast<_Float16>(static_cast<std::uint16_t>(bits)))
                                 : std::bit_cast<float>(bits);
        if (!std::isfinite(value) || value < 0 || value > 11 || std::floor(value) != value ||
            (result && value != *result)) return {};
        result = static_cast<U>(value);
    }
    return result;
}

} // namespace armgt::metal::vertex_mip
