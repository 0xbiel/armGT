#pragma once

#include "metal_direct_compute.h"
#include "metal_direct_packed_filter.h"

#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/guest_memory_map.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace armgt::metal::volume {

using U = std::uint32_t;
using Q = std::uint64_t;
using Text = std::string;
using Group = std::array<U, 3>;
using Op = direct::Instruction;
using F = direct::Format;
using Resource = MetalTessellationResourceKind;
using RegisterWords = std::span<const U, 16>;

inline bool Overlap(const GuestMemoryMap* map, GuestMemoryRange a, GuestMemoryRange b) {
    return (a.address < b.address + b.size && b.address < a.address + a.size) ||
           (map && map->RangeMayFileAlias(a.address, a.size) && map->MayAlias(a, b));
}

inline bool InputRange(GuestMemoryRange r) {
    return IsAddressableMetalGuestTexture(r.address) && !(r.address & 3u) &&
           r.size <= kLiverpoolGpuAddressLimit - r.address;
}

inline std::optional<GuestMemoryRange> Packed(std::span<const U, 8> t, U width, U height, U depth) {
    using Type = MetalGuestTextureType;
    using Format = MetalGuestTextureFormat;
    using Channel = MetalGuestSwizzle;
    constexpr std::array rgb1{Channel::Red, Channel::Green, Channel::Blue, Channel::One};
    const U data = (t[1] >> 20) & 63u, selectors = t[3] & 0xfffffu;
    // Storage for data 7 is X10:Y11:Z11. Its matching BGR1 selectors
    // become native RGB1 after the detiler's bit permutation.
    if ((t[3] >> 28) != 10 || ((t[3] >> 20) & 31u) != 19 || (t[1] & 0xfff00u) ||
        ((t[1] >> 26) & 15u) != 7 ||
        !((data == 6 && selectors == 0x3ac) || (data == 7 && selectors == 0x32e))) return {};
    bool oversized = false;
    const auto* image = DecodeMetalGuestTextureCached(t, Format::Rg11b10Float, Type::Texture3D, &oversized);
    if (!image || oversized || image->layers != 1 || image->mips.size() != 1 ||
        image->sample_count != 1 || image->guest_first_layer || image->swizzle != rgb1 ||
        image->repack_11_11_10 != (data == 7)) return {};
    const auto& m = image->mips.front();
    // The guest exits lanes with limit < coordinate. Some tables supply
    // the last valid XY, others supply the extent and rely on clipped stores.
    // Keep the original words for arithmetic in both cases.
    if (!m.width || m.width > 120 || !m.height || m.height > 67 || m.guest_offset ||
        !depth || depth > 128 || m.depth != depth) return {};
    const bool extent = width == m.width && height == m.height;
    const bool last = width == m.width - 1 && height == m.height - 1;
    if (!extent && !last) return {};
    const GuestMemoryRange range{image->address, image->GuestReadBytes()};
    if (!range.size || range.size > (8u << 20) || !InputRange(range)) return {};
    return range;
}

// Both checked kernels advance every valid XY column to the physical
// depth, including the tail after light integration. At use, Covers checks
// the current grid, the inclusive XY limits and the exclusive slice count.
// The backend still preserves padding and rejects overlapping ownership.
inline MetalDirectComputeOverwrite ColumnWrites(U first_limit, bool pair) {
    const U x = 16 + first_limit, y = x + 1, z = x + 2;
    MetalDirectComputeOverwrite proof{
        .lod = {0, 16, 0, false, true, {}},
        .coverage = {.descriptor_set = 0, .descriptor_binding = 16, .group_size = {8, 8, 1},
                     .dimensions = 3, .inclusive_bounds = Group{x, y, z}, .z_loop_exclusive_bound = z}
    };
    if (pair) {
        auto& [lod, coverage] = proof.additional.emplace_back(proof.lod, proof.coverage);
        lod.descriptor_binding = coverage.descriptor_binding = 17;
    }
    return proof;
}

// All three scalar loads from the secondary table and the active words
// from the first table are copied once per binding, never baked into code.
struct SeedInputs {
    static constexpr U count = 16 + 67 + 3;
    template<class Read>
    static bool Resolve(RegisterWords regs, std::span<U> flat, Read read, const GuestMemoryMap* map) {
        if (flat.size() != count) return false;
        const GuestMemoryRange table{regs[0] | (Q{regs[1]} << 32), 67 * 4};
        const GuestMemoryRange parameters{regs[2] | (Q{regs[3]} << 32), 3 * 4};
        if (!InputRange(table) || !InputRange(parameters) || Overlap(map, table, parameters)) return false;
        std::ranges::copy(regs, flat.begin());
        auto words = flat.subspan(16);
        std::ranges::fill(words, 0u);
        if (!read(table.address, std::as_writable_bytes(words.first<8>())) ||
            !read(table.address + 28 * 4, std::as_writable_bytes(words.subspan<28,39>())) ||
            !read(parameters.address, std::as_writable_bytes(words.last<3>()))) return false;
        const auto output = Packed(words.first<8>(), words[60], words[61], words[62]);
        return output && !Overlap(map, *output, table) && !Overlap(map, *output, parameters);
    }
    static bool Refresh(const MetalShaderInputMemory& mem, RegisterWords regs, std::span<U> flat) {
        return Resolve(regs, flat, [&](auto a, auto s) { return mem.Read(a, s); }, &mem.map);
    }
};

inline Text Literal(U src, U extra) {
    U n;
    if (src >= 128 && src <= 192) n = src - 128;
    else if (src >= 193 && src <= 208) n = 192u - src;
    else if (src >= 240 && src <= 247) {
        n = (126u + (src - 240u) / 2u) << 23;
        if (src & 1u) n |= 1u << 31;
    } else if (src == 255) n = extra;
    else return {};
    return std::to_string(n) + "u";
}

// The dispatch gives one thread per column. Match the exact EXEC guard
// for unsigned XY limits and the scalar z loop. Between them only
// straight-line vector math is permitted; lower it from the real stream.
class Seed {
    std::array<Op,107> ops{};
    std::array<Text,108> scalar{};
    std::array<Text,11> vector{};
    Text body;

    bool S1(U pc, U op, U dst, U src) const {
        const auto& i = ops[pc];
        return i.words && i.format == F::Sop1 && i.opcode == op &&
               ((i.lo >> 16) & 127u) == dst && (i.lo & 255u) == src;
    }
    bool S2(U pc, U op, U dst, U a, U b) const {
        const auto& i = ops[pc];
        return i.format == F::Sop2 && i.opcode == op && (i.lo & 0x7fffffu) == (dst << 16 | b << 8 | a);
    }
    bool Load(U pc, U op, U dst, U base, U offset) const {
        const auto& i = ops[pc];
        return i.format == F::Smrd && i.opcode == op &&
               (i.lo & 0x3fffffu) == (dst << 15 | base << 8 | 256u | offset);
    }
    bool Wait(U pc) const {
        const auto& i = ops[pc];
        return i.format == F::Sopp && i.opcode == 12 && !(i.lo & 0xff00u);
    }
    bool Branch(U pc, U op, U target) const {
        const auto& i = ops[pc];
        return i.format == F::Sopp && i.opcode == op &&
               int(pc) + 1 + static_cast<std::int16_t>(i.lo) == int(target);
    }
    bool V(U pc, F form, U op, U dst, U mask, std::array<std::uint16_t,3> src, U n) const {
        const auto& i = ops[pc];
        if (i.format != form || i.opcode != op ||
            (form == F::Vop3 && ((i.lo & 0x1ff00u) || (i.hi >> 27)))) return false;
        const auto v = direct::DecodeVector(i);
        return v && v->form == direct::VectorForm::Normal && v->dst == dst &&
               v->mask_dst == mask && !v->writes_exec && v->count == n &&
               std::equal(src.begin(), src.begin() + n, v->src.begin());
    }
    bool Frame() const {
        const auto& store = ops[102];
        return S1(0,3,107,255) && S2(2,30,106,4,131) && S2(3,30,6,5,131) && Load(4,1,4,0,60) &&
            V(5,F::Vop2,37,256,106,{106,256},2) && V(6,F::Vop3,349,257,65535,{6,128,257},3) &&
            Wait(8) && V(9,F::Vop3,193,65535,6,{5,257},2) && V(11,F::Vopc,193,65535,106,{4,256},2) &&
            S2(12,27,106,106,6) && Load(13,0,24,0,62) && S1(14,36,106,106) && Branch(15,8,106) &&
            Load(20,2,12,0,40) && Load(24,3,4,0,28) && Wait(30) &&
            S1(57,3,106,128) && ops[58].format == F::Sopc && ops[58].opcode == 10 &&
            (ops[58].lo & 65535u) == (24u << 8 | 106u) && Branch(59,4,106) &&
            Load(61,2,20,0,63) && Load(62,4,4,0,44) && Load(63,0,25,2,2) &&
            Load(64,1,26,2,0) && Load(65,3,28,0,0) && Wait(66) &&
            V(101,F::Vop1,1,258,65535,{106},1) &&
            store.format == F::Mimg && store.opcode == 8 && (store.lo & 0x203ffffu) == (7u << 8) &&
            store.hi == (7u << 16 | 3u << 8) && S2(104,2,106,106,129) &&
            Branch(105,2,58) && Branch(106,1,107);
    }
    void Uniform(U dst, U offset, U count) {
        for (U j = 0; j < count; ++j) scalar[dst+j] = "u[" + std::to_string(offset + j) + "]";
    }
    bool Math(const Op& ins, bool loop) {
        if (ins.format != F::Vop1 && ins.format != F::Vop2 && ins.format != F::Vop3) return false;
        switch (ins.opcode + (ins.format == F::Vop1 ? 384u : ins.format == F::Vop2 ? 256u : 0u)) {
        case 259: case 260: case 264: case 272: case 287: case 321: case 385:
        case 389: case 390: case 421: case 423: case 426: break;
        default: return false;
        }
        const auto d = direct::DecodeVector(ins);
        if (!d || d->form != direct::VectorForm::Normal || d->writes_exec ||
            d->mask_src != 65535 || d->mask_dst != 65535 ||
            d->dst < 258 || d->dst >= 256 + vector.size()) return false;
        const U dst = d->dst - 256;
        if (loop && dst >= 6 && dst <= 9) return false; // ray and reciprocal depth are invariant
        std::array<Text,3> args;
        for (U j = 0; j < d->count; ++j) {
            const U r = d->src[j];
            if (r >= 256 && r < 256 + vector.size()) args[j] = vector[r - 256];
            else if (r < scalar.size()) args[j] = scalar[r];
            else args[j] = Literal(r, ins.hi);
            if (args[j].empty()) return false;
        }
        const auto expr = direct::EmitVector(ins, args, {});
        if (expr.value.empty() || !expr.mask.empty()) return false;
        vector[dst] = "t" + std::to_string(ins.pc);
        body += (loop ? "        const uint " : "    const uint ") + vector[dst] + " = " + expr.value + ";\n";
        return true;
    }

public:
    bool Lower(std::span<const U> code) {
        if (code.size() != ops.size()) return false;
        const auto p = direct::AnalyzeFlow(code);
        if (!p || p.loops != 1) return false;
        for (const auto& i : p.instructions) ops[i.pc] = i;
        if (!Frame()) return false;
        vector[0] = "id.x";
        vector[1] = "id.y";
        Uniform(4,60,2);
        for (const auto& i : p.instructions) {
            if (i.pc < 16 || i.pc > 100) continue;
            switch (i.pc) {
            case 20: break; // SMRD pending until the wait
            case 24: scalar[4].clear(); scalar[5].clear(); break;
            case 30: Uniform(4,28,8); Uniform(12,40,4); Uniform(24,62,1); break;
            case 57:
                // No value produced inside a previous slice may be reused.
                for (U r : {2u,3u,4u,5u,10u}) vector[r].clear();
                scalar.fill({});
                scalar[106] = "z";
                body += "    for (uint z = 0; z < u[62]; ++z) {\n";
                break;
            case 58: case 59: case 61: case 62: case 63: case 64: case 65: break;
            case 66:
                Uniform(4,44,16); Uniform(20,63,4);
                Uniform(25,69,1); Uniform(26,67,2);
                break;
            default:
                if (!Math(i, i.pc >= 60)) return false;
            }
        }
        if (vector[3].empty() || vector[4].empty() || vector[5].empty()) return false;
        body += "        const float3 rgb = as_type<float3>(uint3(" + vector[3] + "," +
                vector[4] + "," + vector[5] + "));\n"
                "        dst.write(csFilteredPixel(float4(rgb,1.0f)),uint3(id.xy,z));\n    }\n";
        return true;
    }
    Text Source() const {
        return "#include <metal_stdlib>\nusing namespace metal;\n" + direct::VectorHelpers() +
            kPackedFilterWrite + R"MSL(
kernel void armgt_direct_compute(uint3 id [[thread_position_in_grid]],
                                const device uint* flat [[buffer(0)]],
                                texture3d<float, access::write> dst [[texture(0)]]) {
    const device uint* u = flat + 16;
    if (id.x > u[60] || id.y > u[61] || id.z != 0 ||
        id.x >= dst.get_width() || id.y >= dst.get_height()) return;
)MSL" + body + "}\n";
    }
};

inline std::optional<MetalVerifiedComputeProgram> CompileSeed(
        const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
        MetalTessellationMslStage& msl, Text& error, const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite = nullptr) {
    Seed kernel;
    if (!dispatch.shader_address || dispatch.pgm_rsrc1 != 0x2c0102u || dispatch.pgm_rsrc2 != 0x988u ||
        dispatch.workgroup_size != Group{8,8,1} || dispatch.group_start != Group{} ||
        dispatch.partial_workgroup_size != Group{} || dispatch.indirect_args_address ||
        dispatch.group_count[2] != 1 || !kernel.Lower(shader.code)) {
        error = "Direct compute unproven volume seed";
        return {};
    }
    std::array<U,SeedInputs::count> flat{};
    if (!read || !SeedInputs::Resolve(dispatch.user_data, flat, read, nullptr)) {
        error = "Direct compute invalid volume seed inputs";
        return {};
    }
    MetalVerifiedComputeProgram result{};
    result.workgroup_size = dispatch.workgroup_size;
    result.pgm_rsrc1 = dispatch.pgm_rsrc1;
    result.pgm_rsrc2 = dispatch.pgm_rsrc2;
    auto& stage = result.stage;
    stage.program.gcn = shader.code;
    stage.program.orb_hash = shader.hash;
    stage.program.resources1 = dispatch.pgm_rsrc1;
    stage.program.resources2 = dispatch.pgm_rsrc2;
    stage.program.matches_specialization = [](const auto& memory, const auto& program) {
        std::array<U,SeedInputs::count> words{};
        return SeedInputs::Refresh(memory, program.UserData(), words);
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count = SeedInputs::count;
    srt.refresh = [](const auto& memory, auto regs, auto words, auto& message) {
        if (SeedInputs::Refresh(memory, regs, words)) return true;
        message = "Direct compute volume seed descriptor or table changed";
        return false;
    };
    stage.srt = std::move(srt);
    stage.images.push_back({0,16,16,MetalGuestTextureFormat::Rg11b10Float,MetalGuestTextureType::Texture3D,
                            {},false,true});
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    msl.resources.push_back({Resource::StorageTexture,0,16,0,{},1,false,true});
    msl.shader.entry_point = "armgt_direct_compute";
    msl.shader.source = kernel.Source();
    if (overwrite) *overwrite = ColumnWrites(60, false);
    return result;
}

} // namespace armgt::metal::volume
