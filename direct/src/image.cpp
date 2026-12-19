#include <armgt/direct/image.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>

#include <bit>

namespace armgt::direct {
namespace {

using K = ImageKind;
using S = ImageScalar;
using U = std::uint32_t;
using Text = std::string;

// Sea Islands ISA tables 8.8 through 8.10 and 12.12. Only whole operations
// with supported return shapes belong here. Unexpected opcodes fall back.
enum Op : U {
    Load = 0, LoadMip = 1, ResInfo = 14, Sample = 32, SampleL = 36,
    SampleLZ = 39, SampleC = 40, SampleCLZ = 47, SampleO = 48, GetLod = 96
};

constexpr bool Supported(U op) {
    switch (op) {
    case Load: case LoadMip: case ResInfo: case Sample: case SampleL:
    case SampleLZ: case SampleC: case SampleCLZ: case SampleO: case GetLod: return true;
    default: return false;
    }
}

constexpr bool Array(K k) {
    return k == K::D1Array || k == K::D2Array || k == K::D2MSArray || k == K::CubeArray;
}
constexpr bool Cube(K k) { return k == K::Cube || k == K::CubeArray; }
constexpr bool OneD(K k) { return k == K::D1 || k == K::D1Array; }
constexpr bool MS(K k) { return k == K::D2MS || k == K::D2MSArray; }

bool Valid(const ImageInstruction& i) {
    if (!Supported(i.opcode) || !ValidTexelOffset(i, K::D2, S::Float) || !i.dmask || i.dmask > 15 ||
        i.needs_sampler != (i.opcode >= Sample) ||
        i.comparison != (i.opcode == SampleC || i.opcode == SampleCLZ)) return false;
    // The target's auxiliary bit is seen only on implicit-derivative samples.
    // Preserve it for callers who need to exclude that encoding.
    if (i.auxiliary_bit && i.opcode != Sample && i.opcode != SampleC) return false;
    if (i.srsrc % 4 || i.srsrc > (i.r128 ? 100 : 96) ||
        (i.needs_sampler && (i.ssamp % 4 || i.ssamp > 100))) return false;
    if ((i.lwe && !i.tfe) || (i.needs_sampler && i.unorm) ||
        ((i.opcode == ResInfo || i.opcode == GetLod) && i.tfe)) return false;
    if ((i.comparison && i.dmask != 1) || (i.opcode == GetLod && (i.dmask & 12))) return false;
    return i.vdata + std::popcount(i.dmask) + i.tfe <= 256;
}

Text PackResult(Text value, S scalar) {
    if (scalar == S::SInt) return "as_type<uint4>(" + value + ")";
    if (scalar == S::Depth) return "float4(" + value + ")";
    return value;
}

Text Info(const ImageBinding& b, const Text& mip, U mask) {
    const auto k = b.kind;
    const auto& t = b.texture;
    // In particular, a request for .w alone needs no dynamic dimension query.
    const Text lod = OneD(k) || MS(k) ? "" : mip;
    Text width = "0u", height = "0u", depth = "0u", levels = "0u";
    if (mask & 1) width = t + ".get_width(" + lod + ")";
    if (mask & 2) height = OneD(k) ? "1u" : t + ".get_height(" + lod + ")";
    if (mask & 4) {
        if (k == K::D3) depth = t + ".get_depth(" + mip + ")";
        else if (k == K::CubeArray) depth = "6u * " + t + ".get_array_size()";
        else if (k == K::Cube) depth = "6u";
        else if (Array(k)) depth = t + ".get_array_size()";
        else depth = "1u";
    }
    if (mask & 8) levels = MS(k) ? "1u" : t + ".get_num_mip_levels()";
    return "uint4(" + width + ", " + height + ", " + depth + ", " + levels + ")";
}

// Walk one straight-line scheduling window. A V_MOV_B32 reaches every lane
// executing this sample only if EXEC and control flow have not changed.
std::optional<TexelOffset> ConstantOffset(const Program& p, std::size_t index) {
    const U reg = p.instructions[index].hi & 255u;
    for (U distance = 1; distance <= 24 && distance <= index; ++distance) {
        const auto n = index - distance;
        const auto& next = p.control[n + 1];
        if (next.loop || next.close || p.control[n].action != FlowAction::Execute) return {};
        const auto& ins = p.instructions[n];
        if (ins.format == Format::Vop1 && ins.opcode == 1) {
            if (((ins.lo >> 17) & 255u) != reg) continue;
            const U src = ins.lo & 511u;
            U word;
            if (src == 255 && ins.words == 2) word = ins.hi;
            else if (src >= 128 && src <= 192 && ins.words == 1) word = src - 128;
            else return {};
            // X and Y are independent signed six-bit fields at byte boundaries.
            if (word & ~0x3f3fu) return {};
            const auto lane = [](U x) { return static_cast<std::int8_t>(int((x & 63) ^ 32) - 32); };
            return TexelOffset{lane(word),lane(word >> 8)};
        }
        if (ins.format == Format::Sopp && (ins.opcode == 0 || ins.opcode == 12)) continue;
        if (ins.format == Format::Smrd && ins.opcode <= 4 &&
            ((ins.lo >> 15) & 127) + (1u << ins.opcode) <= 104) continue;
        // V_CVT_I32_F32 writes a single VGPR. It can prepare coordinates
        // for an unrelated load between the packed move and its sample.
        if (ins.format == Format::Vop1 && ins.opcode == 8) {
            const auto op = DecodeVector(ins);
            if (op && op->form == VectorForm::Normal && !op->writes_exec && op->dst != 256u + reg) continue;
            return {};
        }
        // Both results are packed by dmask. A status word would add a
        // destination, so keep all TFE/LWE variants as barriers.
        if (ins.format == Format::Mimg && (ins.opcode == SampleO || ins.opcode == Load) &&
            !(ins.lo & (3u << 16))) {
            if (ins.opcode == Load && !DecodeImage(ins)) return {};
            const U dst = (ins.hi >> 8) & 255u;
            if (reg < dst || reg >= dst + std::popcount((ins.lo >> 8) & 15u)) continue;
        }
        return {};
    }
    return {};
}

std::optional<ImageInstruction> DecodeWithOffset(const Instruction& ins, std::optional<TexelOffset> offset) {
    const U x = ins.lo, y = ins.hi;
    if (ins.format != Format::Mimg || ins.words != 2 || (x >> 26) != 0x3c ||
        ((x >> 18) & 127) != ins.opcode || (x & 0xfe) || (y >> 26)) return std::nullopt;
    ImageInstruction i{};
    i.offset = offset;
    i.opcode = static_cast<std::uint8_t>(ins.opcode);
    i.vaddr = y & 255;
    i.vdata = (y >> 8) & 255;
    i.srsrc = ((y >> 16) & 31) * 4;
    i.ssamp = ((y >> 21) & 31) * 4;
    i.dmask = (x >> 8) & 15;
    i.unorm = (x & (1u << 12)) != 0;
    i.da = (x & (1u << 14)) != 0;
    i.r128 = (x & (1u << 15)) != 0;
    i.tfe = (x & (1u << 16)) != 0;
    i.lwe = (x & (1u << 17)) != 0;
    i.needs_sampler = i.opcode >= Sample;
    i.comparison = i.opcode == SampleC || i.opcode == SampleCLZ;
    i.auxiliary_bit = (x & 1) != 0;
    if (!Valid(i)) return std::nullopt;
    return i;
}

} // namespace

std::optional<ImageInstruction> DecodeImage(const Instruction& ins) noexcept {
    return DecodeWithOffset(ins, {});
}

std::optional<ImageInstruction> DecodeImage(const Program& program, std::size_t index) noexcept {
    if (!program || index >= program.instructions.size() || program.control.size() != program.instructions.size())
        return {};
    const auto& ins = program.instructions[index];
    if (ins.format != Format::Mimg || ins.opcode != SampleO) return DecodeImage(ins);
    return DecodeWithOffset(ins, ConstantOffset(program,index));
}

std::string TextureType(const ImageBinding& b) {
    const char* dim;
    switch (b.kind) {
    case K::D1: dim = "1d"; break;
    case K::D1Array: dim = "1d_array"; break;
    case K::D2: dim = "2d"; break;
    case K::D2Array: dim = "2d_array"; break;
    case K::D3: dim = "3d"; break;
    case K::Cube: dim = "cube"; break;
    case K::CubeArray: dim = "cube_array"; break;
    case K::D2MS: dim = "2d_ms"; break;
    case K::D2MSArray: dim = "2d_ms_array"; break;
    default: return {};
    }
    const char* scalar;
    switch (b.scalar) {
    case S::Depth:
        if (OneD(b.kind) || b.kind == K::D3) return {};
        [[fallthrough]];
    case S::Float: scalar = "float"; break;
    case S::UInt: scalar = "uint"; break;
    case S::SInt: scalar = "int"; break;
    default: return {};
    }
    const Text name = b.scalar == S::Depth ? "depth" : "texture";
    return name + dim + "<" + scalar + (MS(b.kind) ? ", access::read>" : ", access::sample>");
}

std::string ImageHelpers() {
    // SI CUBESC/CUBETC are divided by abs(CUBEMA), then biased by 1.5.
    // Invert this projection for native Metal cube sampling and seamless edges.
    return R"MSL(
inline float3 agd_cube_direction(float2 uv, uint face) {
    float2 p = uv * 2.0f - 3.0f;
    switch (face & 7u) {
    case 0u: return float3(1.0f, -p.y, -p.x);
    case 1u: return float3(-1.0f, -p.y, p.x);
    case 2u: return float3(p.x, 1.0f, p.y);
    case 3u: return float3(p.x, -1.0f, -p.y);
    case 4u: return float3(p.x, -p.y, 1.0f);
    default: return float3(-p.x, -p.y, -1.0f);
    }
}
inline uint agd_array_slice(float layer, uint size) {
    return uint(clamp(rint(layer), 0.0f, float(max(size, 1u) - 1u)));
}
)MSL";
}

std::optional<ImageExpression> EmitImage(const ImageInstruction& i, const ImageBinding& b,
                                         std::span<const std::string> address) {
    const K k = b.kind;
    const auto& t = b.texture;
    const bool depth = b.scalar == S::Depth;
    const bool load = i.opcode == Load || i.opcode == LoadMip;
    const bool info = i.opcode == ResInfo;
    const bool lod = i.opcode == GetLod;
    if (!Valid(i) || !ValidTexelOffset(i, k, b.scalar) || t.empty() || TextureType(b).empty() ||
        (i.needs_sampler && b.sampler.empty()) || (i.comparison && !depth) ||
        (i.tfe && (b.known_zero_status ? b.sparse_depth_status : !SparseDepthStatus(i,b))))
        return std::nullopt;
    if (depth && !(info || lod) && i.dmask != 1) return std::nullopt;
    if (i.r128 && k != K::D1 && k != K::D2) return std::nullopt;
    // Cube array accesses encode the slice in the face operand. A plain
    // cube view would silently select the wrong slice for nonzero indices.
    if (i.da && k == K::Cube) return std::nullopt;
    if ((k == K::D3 && i.da) || (MS(k) && !info && i.opcode != Load) ||
        (OneD(k) && (lod || i.opcode == LoadMip || i.opcode == SampleL))) return std::nullopt;

    // DA controls the presence of the address operand, even for a nonarray
    // descriptor. A cube always has one face operand containing 8*slice+face.
    const U components = OneD(k) ? 1 : k == K::D3 ? 3 : 2;
    const bool extra = Cube(k) || i.da;
    const U n = info ? 1 : i.comparison + i.offset.has_value() + components + extra + MS(k) +
                                     (i.opcode == SampleL || i.opcode == LoadMip);
    if (n > address.size() || i.vaddr + n > 256) return std::nullopt;
    for (U j = i.offset.has_value(); j < n; ++j) if (address[j].empty()) return std::nullopt;
    ImageExpression out;
    out.is_uint = info || (!lod && (b.scalar == S::UInt || b.scalar == S::SInt));
    out.address_count = static_cast<std::uint8_t>(n);
    out.zero_status = i.tfe && b.known_zero_status;
    out.sparse_status = SparseDepthStatus(i,b);
    for (std::uint8_t j = 0; j < 4; ++j)
        if (i.dmask & (1u << j)) out.lanes[out.result_count++] = j;

    if (info) {
        out.expression = Info(b, address.front(), i.dmask);
        return out;
    }
    const auto fp = [&](U j) { return "as_type<float>(" + address[j] + ")"; };
    const auto component = [&](U j) { return load ? address[j] : fp(j); };
    const U base = i.comparison + i.offset.has_value();
    const U end = base + components;
    Text coord = component(base);
    if (components > 1) {
        Text vector_type = load ? "uint" : "float";
        coord = vector_type + std::to_string(components) + "(" + coord + ", " + component(base + 1);
        if (components == 3) coord += ", " + component(base + 2);
        coord += ")";
    }
    Text array;
    if (Cube(k)) {
        const Text face = load ? "(" + address[end] + ")" : "uint(rint(" + fp(end) + "))";
        if (load) coord += ", " + face + " & 7u";
        else coord = "agd_cube_direction(" + coord + ", " + face + ")";
        if (Array(k)) array = i.da ? face + " >> 3u" : "0u";
    } else if (Array(k)) {
        if (!i.da) array = "0u";
        else if (load) array = address[end];
        else array = "agd_array_slice(" + fp(end) + ", " + t + ".get_array_size())";
    }

    if (lod) {
        const Text args = "(" + b.sampler + ", " + coord + ")";
        const Text x = i.dmask & 1 ? t + ".calculate_clamped_lod" + args : "0.0f";
        const Text y = i.dmask & 2 ? t + ".calculate_unclamped_lod" + args : "0.0f";
        out.expression = "float4(" + x + ", " + y + ", 0.0f, 0.0f)";
        return out;
    }
    if (!array.empty()) coord += ", " + array;
    if (load) {
        if (i.opcode == LoadMip || MS(k)) coord += ", " + address[n - 1];
        out.expression = PackResult(t + ".read(" + coord + ")", b.scalar);
        return out;
    }
    Text args = b.sampler + ", " + coord;
    if (i.offset) args += ", int2(" + std::to_string(i.offset->x) + ", " + std::to_string(i.offset->y) + ")";
    if (i.comparison) args += ", " + fp(0);
    if (i.opcode == SampleL) args += ", level(" + fp(n - 1) + ")";
    // The sparse D16 ABI is restricted to an isotropic, non-mipped PCF
    // sampler. Explicit L0 avoids consulting neighboring helper lanes;
    // the same sparse tap still supplies both data and residency.
    if ((i.opcode == SampleLZ || i.opcode == SampleCLZ || out.sparse_status) && !OneD(k))
        args += ", level(0.0f)";
    if (out.sparse_status) {
        out.expression = t + ".sparse_sample_compare(" + args + ")";
        return out;
    }
    const Text method = i.comparison ? ".sample_compare(" : ".sample(";
    out.expression = PackResult(t + method + args + ")", b.scalar);
    return out;
}

} // namespace armgt::direct
