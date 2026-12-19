#pragma once

#include <armgt/direct/image.hpp>
#include <armgt/direct/vertex_fetch.hpp>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace armgt::metal::vertex_mip {

using U = std::uint32_t;

// Both draw layouts address plain 2D images. A two-triangle downsample
// exports the LOD in PARAM1.Z, after a DA coordinate ignored by the D2 view.
enum class Layout { Fan, TrianglePair };

// Prove every explicit LOD comes from the same parameter, possibly through
// V_MOV_B32. The ignored slice is not the LOD, even for a single layer.
inline bool Taps(std::span<const U> code, unsigned samples, Layout layout) {
    const bool pair = layout == Layout::TrianglePair;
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
            const bool z = ((i->lo >> 8) & 255) == (pair ? 6u : 2u);
            if (z && !op && !(i->lo & 255)) out = First;
            else if (z && op == 1 && (i->lo & 255) == 1 && out == First) out = Lod;
            else out = Unknown;
            break;
        }
        case F::Vop1: {
            if (pair && op == 35) { // V_RNDNE_F32 can write the slice, not the LOD.
                values[dst] = Unknown;
                break;
            }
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
            const unsigned last = pair ? 3 : 2;
            if (!samples || !image || image->opcode != 36 || image->da != pair ||
                image->dmask != (pair ? 15 : 7) || image->unorm || image->tfe || image->lwe ||
                image->r128 || image->auxiliary_bit || image->offset ||
                image->vaddr + last > 255 || image->vdata + last > 255 ||
                values[image->vaddr + last] != Lod)
                return false;
            --samples;
            for (unsigned j = 0; j <= last; ++j) values[image->vdata + j] = Unknown;
            break;
        }
        default: return false;
        }
    }
    return false;
}

// Prove that the exported Z is an unmodified fetch result. Exclude branches,
// compressed exports, loads after fetch and all unknown vector writes.
inline std::optional<U> Vertex(std::span<const U> code, Layout layout) {
    const bool pair = layout == Layout::TrianglePair;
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
            if (i->format == F::Vop1 ? op != 1 && !(pair && op == 7) : op != 8 && op != 31) return {};
            changed[(i->lo >> 17) & 255] = true;
            break;
        case F::Vop3:
            if (!pair || op != 321) return {};
            changed[i->lo & 255] = true;
            break;
        case F::Exp: {
            const auto target = (i->lo >> 4) & 63;
            if (target == 12 || (pair && (target == 13 || target == 32))) break;
            const auto z = (i->hi >> 16) & 255;
            if (target != (pair ? 33u : 32u) || result || (i->lo & 0x404u) != 4u || changed[z]) return {};
            result = z;
            break;
        }
        default: return {};
        }
    }
    return {};
}

// Use the same typed layout and channel selection as the compiled vertex
// fetch. All referenced records or one zero-stride constant must agree.
inline std::optional<U> Constant(const direct::air::vertex::VertexAttribute& a, U z,
                                 U stride, std::span<const std::byte> bytes, Layout layout) {
    const unsigned count = layout == Layout::TrianglePair ? 6 : 4;
    auto log_var = [&](const char* why, std::span<const float> vals = {}) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 12) {
            std::fprintf(stderr,
                "[vertex-mip-var] why=%s pair=%u ctrl=%08x dst=%u cnt=%u z=%u stride=%u bytes=%zu vals=%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                why, unsigned(layout == Layout::TrianglePair), a.control, a.destination, a.count, z, stride, bytes.size(),
                vals.size() > 0 ? vals[0] : -1.f, vals.size() > 1 ? vals[1] : -1.f,
                vals.size() > 2 ? vals[2] : -1.f, vals.size() > 3 ? vals[3] : -1.f,
                vals.size() > 4 ? vals[4] : -1.f, vals.size() > 5 ? vals[5] : -1.f);
        }
    };
    const U num_fmt = a.control >> 12 & 7;
    if (z < a.destination || z - a.destination >= a.count || !a.count || a.count > 4 ||
        (num_fmt != 7u && num_fmt != 2u && num_fmt != 3u)) {
        log_var("attr");
        return {};
    }
    const U fmt = a.control >> 15 & 15, selector = (a.control >> (3 * (z - a.destination))) & 7;
    if (selector == 0u) return 0u;
    if (selector == 1u) return 1u;
    const bool half = fmt == 12 || fmt == 5 || fmt == 2;
    const U channels = fmt == 14 || fmt == 12 ? 4 : fmt == 13 ? 3 :
                       fmt == 11 || fmt == 5 ? 2 : (fmt == 4 || fmt == 2) ? 1 : 0;
    const U width = half ? 2 : 4;
    if (!channels || (num_fmt != 7u && !half) || (stride & (width - 1u)) || selector < 4 ||
        selector - 4 >= channels || (stride && stride < channels * width) ||
        std::uint64_t{count - 1} * stride + channels * width > bytes.size()) {
        log_var("shape");
        return {};
    }
    std::array<float, 6> seen_vals{};
    std::optional<U> result;
    for (U v = 0; v != count; ++v) {
        const auto* p = bytes.data() + std::size_t{v} * stride + (selector - 4) * width;
        U bits{};
        std::memcpy(&bits, p, width);
        float value = 0.0f;
        if (num_fmt == 7u) {
            value = half ? float(std::bit_cast<_Float16>(static_cast<std::uint16_t>(bits)))
                         : std::bit_cast<float>(bits);
        } else if (num_fmt == 2u) {
            value = static_cast<float>(static_cast<std::uint16_t>(bits));
        } else {
            value = static_cast<float>(std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(bits)));
        }
        seen_vals[v] = value;
        if (!std::isfinite(value) || value < 0 || value > 11 || std::floor(value) != value ||
            (result && value != *result)) {
            log_var("val", std::span(seen_vals).first(v + 1));
            return {};
        }
        result = static_cast<U>(value);
    }
    return result;
}

} // namespace armgt::metal::vertex_mip
