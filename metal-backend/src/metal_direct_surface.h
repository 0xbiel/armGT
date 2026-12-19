#pragma once

#include <armgt/direct/decode.hpp>
#include <armgt/direct/patch.hpp>
#include <armgt/direct/vector.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// The indexed surface has a different ABI from a four-point passthrough
// quad. Lower the 18 indexed LS invocations to a bounded gather, then run
// the four HS lanes as one Metal threadgroup. The export remains a dense
// domain record plus Metal's native array of six half tessellation factors.
namespace armgt::metal::surface {

using U = std::uint32_t;
using Text = std::string;
using Words = std::span<const U>;
using F = direct::Format;
using Op = direct::Instruction;
using Layout = direct::IndexedQuad;

// Capture and lowering must agree on the same roots. Two 16-point hulls
// share a physical layout and differ in the offsets of their common data.
// These offsets are dwords relative to the common SGPR pair.
struct CommonTable {
    struct Span { U start, count; };
    U weights, matrices, pyramid;
    std::array<Span,6> uniforms;
    U auxiliary{};

    static constexpr std::optional<CommonTable> For(U config, Words hs) {
        if (config==0x1080f) {
            if (hs.size()!=1276 || hs[14]!=0xc08c01fc || hs[105]!=0xc0d800ff || hs[106]!=320 ||
                hs[127]!=0xc1080170 || hs[155]!=0xc0dc01cc || hs[156]!=0xc00300ff ||
                hs[157]!=354 || hs[513]!=0xc0a601b8 || hs[514]!=0xc0e00180 ||
                hs[559]!=0xc04100ff || hs[560]!=341 || hs[561]!=0xc0a40188 ||
                hs[572]!=0xc00300ff || hs[573]!=328 || hs[590]!=0xc3104d00 ||
                hs[961]!=0xc04000ff || hs[962]!=345) return {};
            return CommonTable{252,184,204, {{{112,28},{320,9},{341,2},{345,2},{354,1},{0,0}}}};
        }
        // Several programs share the same byte length while using distinct
        // control-point, scalar and optional auxiliary table roots.
        if (hs.size()>=1255 && hs.size()<=1275 &&
            (hs[4]==0xc0880314 || (config==0x11809 && hs.size()==1270))) {
            if (hs[4]!=0xc0880314) return {};
            const auto load=[&](U pc,U op,U off){return hs[pc]==op && hs[pc+1]==off;};
            const auto common=[&](U lane,U weights,U frame,U pyramid,U flags) {
                return hs[13]==(0xd2900000 | lane) && load(11,0xc08c00ff,weights) &&
                    load(129,0xc09000ff,frame) && load(223,0xc0dc00ff,pyramid) && load(225,0xc00300ff,flags);
            };
            if (config == 0x11609 && hs.size() == 1255 && common(21,344,372,284,453) &&
                load(227,0xc07100ff,420) && hs[600] == 0xc0a201d4 &&
                load(608,0xc00380ff,422) && load(940,0xc04000ff,443))
                return CommonTable{344,212,284, {{{156,28},{372,4},{420,3},{443,2},{453,1},{0,0}}}};
            if (config == 0x1100a && hs[13] == 0xd2900015) {
                if (hs.size() == 1257 && load(11,0xc08c00ff,332) && load(129,0xc09000ff,360) &&
                    load(223,0xc00300ff,440) && load(225,0xc0dc00ff,284) && load(227,0xc01980ff,410) &&
                    hs[612] == 0xc0a201d4 && load(619,0xc04100ff,408) && load(942,0xc04000ff,431))
                    return CommonTable{332,212,284, {{{156,28},{360,4},{408,3},{431,2},{440,1},{0,0}}}};
                if (hs.size() == 1275 && load(11,0xc08c00ff,336) && load(129,0xc09000ff,369) &&
                    load(223,0xc00300ff,448) && load(225,0xc0dc00ff,288) && load(229,0xc01980ff,344) &&
                    hs[612] == 0xc0a201dc && load(619,0xc04100ff,417) && load(656,0xc00300ff,419) &&
                    load(960,0xc04000ff,440))
                    return CommonTable{336,220,288, {{{156,28},{369,4},{417,3},{440,2},{448,1},{344,1}}}};
            }
            if(config==0x1140a && hs.size()==1264 && common(17,332,361,284,441) &&
               load(227,0xc00380ff,411) && load(231,0xc01980ff,336) && hs[615]==0xc0a201d4 &&
               load(652,0xc04100ff,409) && load(1003,0xc04000ff,432))
                return CommonTable{332,212,284, {{{156,28},{361,4},{409,3},{432,2},{441,1},{336,1}}}};
            if(config==0x11809 && hs.size()==1270 && common(21,336,369,288,448) &&
               load(227,0xc07100ff,417) && load(618,0xc00380ff,419) && hs[620]==0xc0a201dc &&
               load(654,0xc00100ff,344) && load(955,0xc04000ff,440))
                return CommonTable{336,220,288, {{{156,28},{369,4},{417,3},{440,2},{448,1},{344,1}}}};
            if(config==0x1120a && hs.size()==1256 && common(13,316,344,268,423) &&
               load(227,0xc01980ff,394) && hs[642]==0xc0a201d4 && load(644,0xc04100ff,392) &&
               hs[647]==0xc0a601f8 && load(941,0xc04000ff,415))
                return CommonTable{316,212,268, {{{156,28},{344,4},{392,3},{415,2},{423,1},{0,0}}},248};
            if(config==0x1120a && hs.size()==1257 && common(13,344,372,284,453) &&
               load(227,0xc01980ff,422) && hs[642]==0xc0a201d4 && load(644,0xc04100ff,420) &&
               load(647,0xc0a600ff,264) && load(942,0xc04000ff,443))
                return CommonTable{344,212,284, {{{156,28},{372,4},{420,3},{443,2},{453,1},{0,0}}},264};
            if((config==0x1120a || config==0x11609) && hs.size()==1257 && common(23,312,340,264,420) &&
               load(227,0xc01980ff,390) && hs[613]==0xc0a201d4 && load(648,0xc04100ff,388) &&
               load(942,0xc04000ff,411))
                return CommonTable{312,212,264, {{{156,28},{340,4},{388,3},{411,2},{420,1},{0,0}}}};
            if(config==0x1140a && hs.size()==1257 && common(23,340,368,284,449) &&
               load(227,0xc01980ff,418) && hs[613]==0xc0a201d4 && load(648,0xc04100ff,416) &&
               load(942,0xc04000ff,439))
                return CommonTable{340,212,284, {{{156,28},{368,4},{416,3},{439,2},{449,1},{0,0}}}};
            return {};
        }
        // The same local and domain shaders occur with several common
        // buffers. Match a complete set of offsets, never a mix of roots.
        if (direct::IndexedMesh::TailTangent(config,hs))
            return CommonTable{312,212,264, {{{156,28},{340,4},{388,3},{411,2},{420,1},{0,0}}}};
        if (hs.size()==1223 || hs.size()==1229) {
            struct Profile {
                U config, words, weights, matrices, pyramid, frame, surface, scale, flags;
            };
            constexpr Profile known[] = {
                {0x1100d,1223,340,212,284,364,412,435,445},
                {0x1100d,1223,344,212,288,376,424,447,457},
                {0x1120d,1223,332,212,284,360,408,431,440},
                {0x1140c,1223,344,212,288,376,424,447,457},
                {0x1140c,1229,332,212,284,360,408,431,440},
                {0x1140c,1229,336,212,288,368,416,439,448},
                {0x1160b,1229,332,212,284,360,408,431,440},
                {0x8021120d,1229,340,212,284,368,416,439,449},
                {0xbe81130d,1229,344,212,284,372,420,443,453},
                {0x8021140c,1229,332,212,284,360,408,431,440},
                {0x11a09,1229,336,212,288,368,416,439,448},
                {0x11c09,1223,332,212,284,360,408,431,440},
                {0x11e08,1229,332,212,284,360,408,431,440},
                {0x1100d,1223,312,212,264,340,388,411,420},
                {0x1100d,1223,332,212,280,360,408,428,438},
                {0x1100d,1223,340,220,292,372,420,443,452},
                {0x1120d,1229,332,212,284,356,404,427,436},
                {0x1120d,1229,332,212,284,360,408,431,440},
                {0x1120d,1229,332,212,284,360,408,431,441},
                {0x1120d,1229,332,212,284,364,412,435,446},
                {0x1120d,1223,340,212,284,368,416,439,449},
                {0x1120d,1229,340,212,284,368,416,439,449},
                {0x1130d,1229,344,212,284,372,420,443,453},
                {0x1140c,1223,340,212,284,368,416,439,449},
                {0x1140c,1229,340,212,284,368,416,439,449},
                {0x1140c,1229,344,212,284,372,420,443,453},
                {0x4001140c,1229,344,212,284,372,420,443,453},
                {0xbf31140c,1229,344,212,288,376,424,447,457},
                {0xc001140c,1229,340,212,284,368,416,439,451},
                {0x1160b,1223,332,212,284,360,408,431,440},
                {0x1160b,1229,332,212,284,356,404,427,436},
            };
            const auto late=hs.size()-315;
            if (hs[15]!=0xc00780ff || hs[17]!=0xc04400ff || hs[22]!=0xc0d800ff ||
                hs[24]!=0xc0a400ff || hs[27]!=0xc0a600ff || hs[37]!=0xc01d80ff ||
                hs[late]!=0xc04000ff) return {};
            for (const auto& p : known) {
                if (config!=p.config || hs.size()!=p.words || hs[16]!=p.surface+2 ||
                    hs[18]!=p.surface || hs[21]!=(0xc0a20100|p.matrices) || hs[23]!=p.pyramid ||
                    hs[25]!=p.frame || hs[28]!=p.weights || hs[38]!=p.flags || hs[late+1]!=p.scale)
                    continue;
                return CommonTable{p.weights,p.matrices,p.pyramid,
                    {{{156,28},{p.frame,4},{p.surface,3},{p.scale,2},{p.flags,1},{0,0}}}};
            }
            return {};
        }
        if (config == 0x1140a && hs.size()==1267) {
            if (hs[12]!=0xc00780ff || hs[13]!=410 || hs[14]!=0xc04400ff ||
                hs[15]!=408 || hs[17]!=0xc0a201d4 || hs[18]!=0xc0dc00ff ||
                hs[19]!=284 || hs[20]!=0xc0a400ff || hs[21]!=360 ||
                hs[23]!=0xc0a600ff || hs[24]!=332 || hs[36]!=0xc01980ff ||
                hs[37]!=440 || hs[952]!=0xc04000ff || hs[953]!=431) return {};
            return CommonTable{332,212,284, {{{156,28},{360,4},{408,3},{431,2},{440,1},{0,0}}}};
        }

        if (config == 0x1140c && hs.size()==1244) {
            if (hs[15]!=0xc00780ff || hs[16]!=419 || hs[17]!=0xc04400ff ||
                hs[18]!=417 || hs[21]!=0xc0a201dc || hs[22]!=0xc0d800ff ||
                hs[23]!=288 || hs[24]!=0xc0a400ff || hs[25]!=369 ||
                hs[27]!=0xc0a600ff || hs[28]!=336 || hs[37]!=0xc01d80ff ||
                hs[38]!=344 || hs[39]!=0xc01f80ff || hs[40]!=448 ||
                hs[929]!=0xc04000ff || hs[930]!=440) return {};
            return CommonTable{336,220,288, {{{156,28},{369,4},{417,3},{440,2},{448,1},{344,1}}}};
        }
        if (config == Layout::config || config == 0x1130d || config == 0x1140c || config == 0x4001140c)
            return CommonTable{344,212,284, {{{156,28},{372,4},{420,3},{443,2},{453,1},{0,0}}}};
        if (config == 0x1120d || config == 0x1100b || config == 0x1160a || config == 0x11809)
            return CommonTable{336,220,288, {{{156,28},{369,4},{417,3},{440,2},{448,1},{344,1}}}};
        return {};
    }
    constexpr bool Descriptor(U idx) const {
        return idx - weights < 4 || idx - matrices < 4 || idx - pyramid < 8 || idx - 36 < 4 ||
               (auxiliary && idx - auxiliary < 4);
    }
    constexpr bool Uniform(U idx) const {
        for (auto [start,count] : uniforms)
            if (idx - start < count) return true;
        return false;
    }
};

struct Input {
    enum Field : U { Positions, Attributes, Ranges, Weights, Matrices, Indices,
                     VertexCount, WeightCount, MatrixCount, PatchCount, AttributeCount, BasePatch };
    // The furthest observed surface flag is common[457]. Keep the
    // per-draw constants disjoint and their start aligned to 16 dwords.
    static constexpr U common = 16, draw = common + 464, header = draw + 56;
    static constexpr U aux=common+8;
    static constexpr U attribute_words = 10, mesh_attribute_words = 5;
    static constexpr U max_neighbors = 64;
    static constexpr U max_words = 1024 * 1024;
    using Allocate = std::function<std::span<U>(std::size_t)>;
    std::vector<U> owned;
    std::span<U> words;
    Input() = default;
    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;

    // Dword bases are generated here, not loaded from guest memory. Every
    // table is part of the same captured generation for this draw.
    bool Plan(U vertices, U weights, U matrices, U patches, U config = Layout::config, U attributes = 0, Words hs = {},
              const Allocate& allocate = {}) {
        const auto mesh = direct::IndexedMesh::ForHull(config,hs);
        if (mesh) {
            // Mesh attribute indices refer to corners, not position indices.
            if (!attributes || attributes > 65536 || (mesh->Eight() && matrices!=2)) return false;
        } else {
            if (config != Layout::config || attributes) return false;
            attributes = vertices;
        }
        if (!vertices || vertices > 65536 || !weights || weights > max_words / 6 ||
            !matrices || matrices > max_words / 8 || !patches || patches > Layout::limit) return false;
        U total = header;
        const std::array sizes{vertices * (mesh ? mesh->local_stride / 4 : 3u),
                               attributes * (mesh ? mesh->AttributeWords() : attribute_words), patches,
                               weights * 6, matrices * 8, patches * (mesh ? mesh->points : Layout::points)};
        for (auto size : sizes) total += size;
        if (total > max_words) return false;
        if (allocate) {
            auto dest = allocate(total);
            if (dest.size() != total) return false;
            words = dest;
            std::ranges::fill(words, 0u);
        } else {
            owned.assign(total,0);
            words = owned;
        }
        U base = header;
        for (U i = 0; i < sizes.size(); ++i) {
            words[i] = base;
            base += sizes[i];
        }
        words[VertexCount] = vertices;
        words[WeightCount] = weights;
        words[MatrixCount] = matrices;
        words[PatchCount] = patches;
        words[AttributeCount] = attributes;
        return true;
    }

    bool Valid(U config = Layout::config, Words hs = {}) const {
        const auto mesh = direct::IndexedMesh::ForHull(config,hs);
        if (!mesh && config != Layout::config) return false;
        const U points = mesh ? mesh->points : Layout::points;
        if (words.size() < header) return false;
        if (mesh && mesh->Eight() && words[MatrixCount]!=2) return false;
        const auto n = words[PatchCount];
        if (!n || n > Layout::limit || words[Indices] > words.size() ||
            words.size() - words[Indices] != n * points ||
            words[Ranges] > words.size() - n || words[Weights] > words.size() ||
            words[WeightCount] > (words.size() - words[Weights]) / 6) return false;
        // The two 18-point ABIs must not accept one another's uploads. Also
        // check every base before the kernel uses it for a device read.
        const U v = words[VertexCount], a = words[AttributeCount], m = words[MatrixCount];
        if (!v || v > 65536 || !a || a > 65536 || (!mesh && a != v) || !m || m > max_words / 8 ||
            words.size() > max_words || words[Positions] != header ||
            words[Attributes] != header + v * (mesh ? mesh->local_stride / 4 : 3u) ||
            words[Ranges] != words[Attributes] + a * (mesh ? mesh->AttributeWords() : attribute_words) ||
            words[Weights] != words[Ranges] + n ||
            words[Matrices] != words[Weights] + words[WeightCount] * 6 ||
            words[Indices] != words[Matrices] + m * 8) return false;
        for (U i = 0; i < n * points; ++i)
            if (words[words[Indices] + i] >= words[VertexCount]) return false;
        for (U i = 0; i < n; ++i) {
            const U packed = words[words[Ranges] + i], first = packed & 65535, count = packed >> 16;
            if (!count || count > max_neighbors || first + 4 * count > words[WeightCount]) return false;
            for (U j = first; j < first + 4 * count; ++j)
                if (words[words[Weights] + 6 * j] >= points) return false;
        }
        return true;
    }
};

// Verify the LS fetch, original-index move and full xyzi DS_WRITE2_B64.
// This also excludes base-vertex arithmetic and instance-dependent fetches.
inline bool IndexedLocal(Words ls, Words fetch, Words controls) {
    if (ls.size() != 9 || fetch.size() != 6 || controls.size() != 1 || controls[0] != 0x2006f3acu)
        return false;
    const auto at = [](Words code, U pc, F kind, U opcode, U fields, U mask, U high = 0) {
        const auto i = direct::Decode(code, pc);
        return i && i->format == kind && i->opcode == opcode &&
               (i->lo & mask) == fields && i->hi == high;
    };
    return at(ls, 0, F::Sop1, 3, 107 << 16 | 255, 0x7f00ff, 9) &&
           at(ls, 2, F::Sop1, 33, 0, 0x7f00ff) &&
           at(ls, 3, F::Vop2, 26, 1 << 17 | 1 << 9 | 132, 0x1ffffff) &&
           at(ls, 4, F::Vop1, 1, 7 << 17 | 256, 0x1fe01ff) &&
           at(ls, 5, F::Sop2, 36, 124 << 16 | 144 << 8 | 129, 0x7fffff) &&
           at(ls, 6, F::Ds, 78, 1 << 8, 0x3ffff, 6 << 16 | 4 << 8 | 1) &&
           at(ls, 8, F::Sopp, 1, 0, 65535) &&
           at(fetch, 0, F::Smrd, 2, 4 << 15 | 3 << 8, 0x3fffff) &&
           at(fetch, 1, F::Sopp, 12, 127, 65535) &&
           at(fetch, 2, F::Mubuf, 2, 1 << 13, 0x3ffff, 128u << 24 | 1 << 16 | 4 << 8) &&
           at(fetch, 4, F::Sopp, 12, 0, 65535) &&
           at(fetch, 5, F::Sop1, 32, 0, 0x7f00ff);
}

inline Text Number(U n) { return std::to_string(n) + "u"; }
inline Text Reg(char prefix, U n) { return prefix + ("[" + std::to_string(n) + "]"); }
inline Text V(U n) { return Reg('v', n); }
inline Text S(U n) { return Reg('s', n); }

inline Text Selector(U x, U literal) {
    if (x < 128) return S(x);
    if (x <= 192) return Number(x - 128);
    if (x <= 208) return Number(192u - x);
    if (x >= 240 && x <= 247) {
        constexpr U bits[] = {0x3f000000, 0x3f800000, 0x40000000, 0x40800000};
        return Number(bits[(x - 240)/2] | ((x & 1u) << 31));
    }
    if (x == 255) return Number(literal);
    if (x >= 256 && x < 308) return V(x - 256);
    return {};
}

// Lower an explicit-LOD sampler to a nearest pixel read only if its four
// component writes reach the sample unmodified. An OR of previously seen
// component bits is not a proof: any later SGPR write can replace one.
class DepthSampler {
    U ready{};
public:
    void Observe(const Op& i) {
        const U dst = i.lo >> 16 & 127, x = i.lo & 255, y = i.lo >> 8 & 255;
        if (i.format == F::Sop1 && i.opcode == 3 && dst == 32 && x == 255 && i.hi == 0x8036)
            ready = 1;
        else if (i.format == F::Sop1 && i.opcode == 3 && dst == 35 && x == 128)
            ready |= 2;
        else if (i.format == F::Sop2 && i.opcode == 36 && dst == 33 && x == 140 && y == 140)
            ready |= 4;
        else if (i.format == F::Sop2 && i.opcode == 30 && dst == 34 && x == 133 && y == 152)
            ready |= 8;
        else ready = 0;
    }

    bool Consume(const Op& i, U texture) {
        return std::exchange(ready, 0u) == 15 && (texture == 48 || texture == 56) &&
               i.format == F::Mimg && i.opcode == 36 && (i.lo & 0x203ffff) == (1 << 14 | 1 << 8) &&
               i.hi == (8u << 21 | (texture / 4) << 16 | 4u << 8 | 4u);
    }

    // DA supplies an array operand even for a nonarray texture. Hence
    // the explicit LOD is v7, not v6. The shader has already shifted the
    // coordinates to this mip before applying the half-pixel bias.
    static constexpr auto read = R"MSL({
            float2 xy=as_type<float2>(uint2(v[4],v[5]));
            float lod=as_type<float>(v[7]);
            uint mip=uint(clamp(floor(isfinite(lod)?lod+0.5f:0.0f),0.0f,float(z.get_num_mip_levels()-1u)));
            float2 extent=float2(z.get_width(mip),z.get_height(mip));
            v[4]=all(xy>=0.0f)&&all(xy<extent)?as_type<uint>(z.read(uint2(xy),mip).x):0u;
        }
)MSL";
};

class Hull {
    static constexpr auto params = *CommonTable::For(Layout::config, {});
    Text body;
    U stores{}, steps{};
    std::uint64_t row{};
    bool in_loop{}, synchronized{}, lane_zero{}, active{}, visible{};
    bool v0_is_patch = true;
    std::array<bool, 9> saved{};
    std::array<int, 128> table{};
    DepthSampler sampler;
    U loads{}, control{};
    static constexpr U none = 0xffff;

    // The pair of LDS stores and reads after the local gather reference a
    // common control block. Record the address proof independently of the
    // material arithmetic. Only these boundaries are reduced to dense rows.
    static bool Address(const Op& i, const direct::VectorOp& v) {
        const auto role = [&](U op,U dst,U a,U b,U c) {
            return i.format == F::Vop3 && i.opcode == op && v.dst == dst+256 &&
                   v.src[0] == a && v.src[1] == b && v.src[2] == c &&
                   !(i.lo & 0x7f00u) && !(i.hi & 0xf8000000u);
        };
        switch(i.pc) {
        case 2: return role(349,0,6,128,256);     // absolute patch index
        case 16: return role(328,18,257,136,133); // lane from the invocation ID
        case 18: return role(328,20,257,128,136); // local patch in the guest group
        case 611: return i.format == F::Vop1 && i.opcode == 1 && v.dst == 278 && v.src[0] == 106;
        case 613: return role(323,22,107,276,278);
        case 615: return role(323,41,274,106,278);
        }
        if (i.pc < 765 && (v.dst == 274 || v.dst == 276)) return false;
        if (i.pc >= 615 && ((v.dst == 297 && i.pc < 764) || (v.dst == 278 && i.pc < 1133))) return false;
        return true;
    }

    bool Vector(const Op& i) {
        const auto v = direct::DecodeVector(i);
        if (!v || !Address(i,*v)) return false;
        const auto& a = v->src;
        using Form = direct::VectorForm;
        if (v->form == Form::WriteLane || v->form == Form::ReadLane) {
            // v19 is exclusively a uniform save area for LDS stride and
            // spilled wave predicates, never a data operand in this family.
            if (a[1] < 128 || a[1] >= 128 + saved.size()) return false;
            const U idx = a[1] - 128;
            if (v->form == Form::WriteLane) {
                if (v->dst != 275 || a[0] != (idx ? 8 + !(idx & 1) : 14)) return false;
                body += Reg('b', idx) + "=" + S(a[0]) + ";\n";
                saved[idx] = true;
            } else {
                if (!saved[idx] || a[0] != 275 || v->dst >= 104) return false;
                body += S(v->dst) + "=" + Reg('b', idx) + ";\n";
            }
            return true;
        }
        if (v->form != Form::Normal || (v->dst != none &&
            (v->dst < 256 || v->dst >= 308 || v->dst == 275)) ||
            (v->mask_dst != none && v->mask_dst >= 126) ||
            (v->mask_src != none && v->mask_src >= 126)) return false;
        if (i.pc != 2) {
            for (U k = 0; k < v->count; ++k) {
                if (v0_is_patch && a[k] == 256) return false;
            }
            if (v->dst == 256) v0_is_patch = false;
        }
        std::array<Text, 3> input;
        for (U k = 0; k < v->count; ++k)
            if (a[k] == 275 || (input[k] = Selector(a[k], i.hi)).empty()) return false;
        const auto mask = v->mask_src == none ? Text{} : "(" + S(v->mask_src) + "!=0u)";
        const auto expr = direct::EmitVector(i, input, mask);
        if (expr.value.empty() != (v->dst == none) || expr.mask.empty() != (v->mask_dst == none))
            return false;
        // An ALU instruction may consume the previous value of either of
        // its destinations. Evaluate both expressions before either write.
        body += "{";
        if (!expr.value.empty()) body += "uint x=" + expr.value + ";";
        if (!expr.mask.empty()) body += "bool y=" + expr.mask + ";";
        if (v->dst != none) body += V(v->dst - 256) + "=x;";
        if (v->mask_dst != none) body += S(v->mask_dst) + "=uint(y);";
        body += "}\n";
        if (v->writes_exec) {
            if (v->mask_dst != 106) return false;
            if (i.pc == 81 && in_loop && i.opcode == 149 && a[0] == 129 && a[1] == 267)
                body += "if(!s[106])break;\n";
            else if (i.pc == 765 && synchronized && i.opcode == 212 && a[0] == 129 && a[1] == 274)
                lane_zero = true;
            else if (i.pc == 875 && active && i.opcode == 30 && a[0] == 242 && a[1] == 260)
                visible = true;
            else return false;
            ++control;
        }
        return true;
    }

    bool Scalar(const Op& i) {
        const U op = i.opcode, x = i.lo & 255, y = (i.lo >> 8) & 255, dst = (i.lo >> 16) & 127;
        const auto lhs = Selector(x, i.hi), rhs = Selector(y, i.hi);
        if (i.format == F::Sopk) {
            if (op) return false;
            body += S(dst) + "=" + Number(U(std::int16_t(i.lo))) + ";\n";
            return true;
        }
        if (lhs.empty()) return false;
        if (i.format == F::Sop1) {
            if (op == 3) {
                body += S(dst) + "=" + lhs + ";\n";
                return true;
            }
            // The saves/restores only bracket the neighborhood loop or
            // the two conditionals emitted below. They do not escape them.
            return (op == 4 && ((i.pc == 39 && dst == 8 && x == 126) ||
                                (i.pc == 84 && dst == 126 && x == 8) ||
                                (i.pc == 1178 && dst == 126 && x == 2))) ||
                   (op == 36 && i.pc == 784 && dst == 2 && x == 106);
        }
        if (rhs.empty()) return false;
        if (i.format == F::Sopc) {
            if (op != 7) return false;
            body += "cc=" + lhs + "!=" + rhs + ";\n";
            return true;
        }
        Text value;
        switch (op) {
        case 2: value = lhs + "-" + rhs; break;
        case 10: value = "cc?" + lhs + ":" + rhs; break;
        case 14: case 15: value = lhs + "&" + rhs; break; // masks are per invocation
        case 17: value = lhs + "|" + rhs; break;
        case 30:
            value = lhs + "<<(" + rhs + "&31u)";
            break;
        case 36:
            value = "((1u<<(" + lhs + "&31u))-1u)<<(" + rhs + "&31u)";
            break;
        case 38: value = lhs + "*" + rhs; break;
        case 39:
            if (y != 255 || (i.hi >> 16) > 31) return false;
            value = "(" + lhs + ">>" + Number(i.hi & 31) + ")&" + Number((1u << (i.hi >> 16)) - 1);
            break;
        default: return false;
        }
        body += S(dst) + "=" + value + ";\n";
        return true;
    }

    bool Uniform(const Op& i) {
        const U op = i.opcode, dst = i.lo >> 15 & 127, root = i.lo >> 8 & 126;
        const U offset = i.lo & 256 ? i.lo & 255 : (i.lo & 255) == 255 ? i.hi : ~0u;
        if (op == 8 && root == 16 && ((i.pc == 12 && dst == 14 && !offset) ||
                                     (i.pc == 13 && dst == 10 && offset == 2))) {
            body += S(dst) + "=" + Number(offset ? Layout::capacity : Layout::local_stride) + ";\n";
            return true;
        }
        if (op > 4 || dst + (1u << op) > 104 || offset == ~0u) return false;
        const U width = 1u << op;
        // Only sealed V#/T# fields used by the typed loads are exposed.
        // Track the source of each descriptor dword; no GPU pointers are
        // ever recovered from the numeric uniform registers.
        for (U j = 0; j < width; ++j) {
            table[dst + j] = -1;
            const auto idx = offset + j;
            if (idx < offset) return false;
            if (root == 2 && idx < 28) table[dst + j] = int(idx);
            else if (!root && params.Descriptor(idx)) {
                table[dst + j] = int(idx + 512);
                if (idx == params.pyramid + 2) body += S(dst + j) + "=d[" + Number(Input::common + idx) + "];\n";
            } else if ((!root && params.Uniform(idx)) ||
                       (root == 4 && (!idx || (idx >= 20 && idx < 52)))) {
                body += S(dst + j) + "=d[" + Number((root ? Input::draw : Input::common) + idx) + "];\n";
            } else return false;
        }
        return true;
    }

    bool Buffer(const Op& i) {
        const U op = i.opcode, reg = (i.hi >> 16 & 31) * 4, addr = i.hi & 255;
        const U dst = i.hi >> 8 & 255, off = i.lo & 4095;
        const int shape = table[reg];
        if (shape < 0 || addr >= 52 || dst + 4 > 52 || (i.hi & 0x00e00000u)) return false;
        for (int j = 1; j < 4; ++j) if (table[reg+j] != shape+j) return false;
        if (op == 30 || op == 29) {
            if (!lane_zero || shape != 512+36 || i.hi >> 24 != 13 || addr != 5 ||
                (i.lo & 0x3f000) != 0x5000 || off != (op == 30 ? 0u : 16u) ||
                dst != (op == 30 ? 0u : 8u)) return false;
            for (U j = 0; j < (op == 30 ? 4u : 2u); ++j)
                body += "factors[6*pid+" + Number(off/4+j) + "]=half(as_type<float>(" + V(dst+j) + "));\n";
            stores |= op == 30 ? 1u : 2u;
            return true;
        }
        if (i.hi >> 24 != 128 || (i.lo & 0x3f000) != 0x2000) return false;
        const auto index = V(addr);
        if (shape == 24 && op == 1 && !off && dst == 3 && !addr) {
            body += "{uint p=pid<d[9]?d[d[2]+pid]:0u;v[3]=p&65535u;v[4]=p>>16;}\n";
            loads |= 1;
            return true;
        }
        if (v0_is_patch && !addr) return false;
        if (dst == 0) v0_is_patch = false;
        if (shape == int(512+params.weights) || shape == int(512+params.matrices)) {
            if (!((op == 13 && off == 16) || (op == 14 && !off))) return false;
            const bool weight = shape == int(512+params.weights);
            if (weight != in_loop) return false;
            body += "{uint ix=" + index + ";";
            for (U j = 0; j < (op == 13 ? 2u : 4u); ++j)
                body += V(dst+j) + "=ix<d[" + Number(weight ? 7 : 8) + "]?d[d[" +
                    Number(weight ? 3 : 4) + "]+" + Number(weight ? 6 : 8) + "*ix+" + Number(off/4+j) + "]:0u;";
            body += "}\n";
            loads |= weight ? 2 : 4;
            return true;
        }
        if (shape > 20 || (shape & 3) || off || in_loop || synchronized) return false;
        constexpr U offsets[] = {0, 4, 5, 7, 8, 9}, components[] = {4,1,3,1,4,4};
        const U col = U(shape)/4;
        if (op+1 != components[col]) return false;
        body += "{uint ix=" + index + ",p=d[1]+10*ix+" + Number(offsets[col]) + ";";
        for (U j = 0; j <= op; ++j) {
            Text x;
            if (col == 1) x = "as_type<uint>(float(d[p]&255u)/255.0f)";
            else if (col == 2)
                x = "as_type<uint>(float(as_type<half2>(d[p+" + Number(j/2) + "])[" + Number(j&1) + "]))";
            else if (col >= 4)
                x = "as_type<uint>(max(-1.0f,float(as_type<char4>(d[p])[" + Number(j) + "])/127.0f))";
            else x = "d[p+" + Number(j) + "]";
            body += V(dst+j) + "=ix<d[6]?" + x + ":0u;";
        }
        body += "}\n";
        loads |= 8u << col;
        return true;
    }

    bool Shared(const Op& i) {
        const U op = i.opcode, base = i.hi & 255, x = i.hi >> 8 & 255, y = i.hi >> 16 & 255;
        const U dst = i.hi >> 24, a = i.lo & 255, b = i.lo >> 8 & 255;
        if (i.lo & 0x30000) return false;
        if (op == 14 && !synchronized) {
            if (base != 41 || a >= 40 || b >= 40 || a == b || x >= 52 || y >= 52 || dst) return false;
            if (v0_is_patch && (!x || !y)) return false;
            const auto writes = (1ull << a) | (1ull << b);
            if (row & writes) return false;
            row |= writes;
            body += "groupData[40*lane+" + Number(a) + "]=" + V(x) + ";";
            body += "groupData[40*lane+" + Number(b) + "]=" + V(y) + ";\n";
            return true;
        }
        if (op == 14 && lane_zero && base == 6 && !dst) {
            if (v0_is_patch && (!x || !y)) return false;
            // The six LDS mirrors are dead in the verified indexed domain
            // interface; it consumes only the final scalar below.
            return (!a && b == 4 && x == 8 && y == 9) ||
                   (a == 8 && b == 12 && !x && y == 1) ||
                   (a == 16 && b == 20 && x == 2 && y == 3);
        }
        if (op == 13 && lane_zero && base == 6 && x == 4 && !y && !dst && a == 96 && !b) {
            body += "rows[164*pid+160]=v[4];\n";
            stores |= 4;
            return true;
        }
        if (x || y || dst >= 51 || (op != 54 && op != 55)) return false;
        if (v0_is_patch && !base) return false;
        if (dst == 0) v0_is_patch = false;
        if (synchronized) {
            if (!lane_zero || op != 55 || base != 22 || a >= 160 || b >= 160) return false;
            body += V(dst) + "=groupData[" + Number(a) + "];" +
                    V(dst+1) + "=groupData[" + Number(b) + "];\n";
            return true;
        }
        if (base != (in_loop ? 0u : 7u) || (op == 54 && (a != 8 || b)) ||
            (op == 55 && (!(a == 0 || a == 2) || b != a+1))) return false;
        body += "{uint address=" + V(base) + "-localPatch*288u;";
        const auto read = [&](U d, U j) {
            body += V(d) + "=point(d,pid,address+" + Number(j) + ");";
        };
        read(dst, op == 54 ? a : a*4);
        if (op == 55) read(dst+1, b*4);
        body += "}\n";
        return true;
    }

    bool Image(const Op& i) {
        if (!active || !sampler.Consume(i, 56)) return false;
        for (U j = 0; j < 8; ++j) if (table[56+j] != int(512+params.pyramid+j)) return false;
        body += DepthSampler::read;
        loads |= 512;
        return true;
    }

    bool Branch(const Op& i) {
        const U op = i.opcode, pc = i.pc;
        const auto target = pc + 1 + std::int16_t(i.lo);
        if (op == 12) return true;
        if (pc == 82 && op == 9 && target == 45 && in_loop && control == 1) {
            body += "}\n";
            in_loop = false;
        } else if (pc == 129 && op == 6 && target == 175 && !in_loop) {
            body += "if(s[106]){\n";
        } else if (pc == 764 && op == 10 && row == ((1ull << 40) - 1)) {
            body += R"MSL(
    for(uint col=0;col<40;col++) rows[164*pid+40*lane+col]=groupData[40*lane+col];
    threadgroup_barrier(mem_flags::mem_threadgroup);
)MSL";
            synchronized = true;
        } else if (pc == 766 && op == 8 && target == 1203 && lane_zero && control == 2) {
            body += "if(lane!=0)return;\n";
        } else if (pc == 785 && op == 8 && target == 1175 && lane_zero) {
            active = true;
            body += "if(s[106]){\n";
        } else if (pc == 876 && op == 8 && target == 1175 && visible && control == 3) {
            body += "if(s[106]){\n";
        } else if (pc != 1203 || op != 1 || stores != 7 || loads != 1023) return false;
        ++steps;
        return true;
    }

    bool Lower(const Op& i) {
        if (i.format != F::Mimg) sampler.Observe(i);
        // The layout transfer feeds a fixed byte-address calculation:
        // controlBase = 4032 + 640*localPatch + 160*lane.
        if (i.pc == 607 && !(i.format == F::Sop2 && i.opcode == 38 &&
                (i.lo & 0x7fffff) == (106u << 16 | 10u << 8 | 7u))) return false;
        if (i.pc == 608 && !(i.format == F::Sop2 && i.opcode == 38 &&
                (i.lo & 0x7fffff) == (106u << 16 | 146u << 8 | 106u))) return false;
        if (i.pc == 609 && !(i.format == F::Sopk && !i.opcode &&
                (i.lo & 0x7fffff) == (107u << 16 | Layout::control_bytes))) return false;
        if (i.pc == 612 && !(i.format == F::Sopk && !i.opcode &&
                (i.lo & 0x7fffff) == (106u << 16 | Layout::row_bytes))) return false;
        switch (i.format) {
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i);
        case F::Sop1: case F::Sop2: case F::Sopk: case F::Sopc: return Scalar(i);
        case F::Smrd: return Uniform(i);
        case F::Sopp: return Branch(i);
        case F::Ds: return Shared(i);
        case F::Mubuf: return Buffer(i);
        case F::Mimg: return Image(i);
        default: return false;
        }
    }

public:
    Text Build(Words code, U& failure) {
        failure = 0;
        if (code.size() != 1204) return {};
        table.fill(-1);
        body.reserve(120000);
        for (U pc = 0; pc < code.size();) {
            failure = pc;
            const auto i = direct::Decode(code, pc);
            if (!i) return {};
            if (pc == 45) {
                in_loop = true;
                body += "for(uint iteration=0;iteration<" + Number(Input::max_neighbors) + ";++iteration){\n";
            }
            if (pc == 175) body += "}\n";
            if (pc == 1175) body += "}}\n";
            if (!Lower(*i)) return {};
            pc += i->words;
        }
        if (steps != 7 || stores != 7 || loads != 1023 || !visible) return {};
        return "#include <metal_stdlib>\nusing namespace metal;\n" + direct::VectorHelpers() + R"MSL(
inline uint point(device const uint* d,uint pid,uint address) {
    if(address>=288u || (address&3u)) return 0u;
    uint ix=d[d[5]+18*pid+(address>>4)], c=(address>>2)&3;
    return c==3?ix:ix<d[6]?d[d[0]+3*ix+c]:0u;
}
kernel void indexed_surface(device const uint* d [[buffer(0)]],
                            device uint* rows [[buffer(29)]],
                            device half* factors [[buffer(30)]],
                            texture2d<float,access::read> z [[texture(0)]],
                            uint lane [[thread_index_in_threadgroup]],
                            uint3 grid [[threadgroup_position_in_grid]]) {
    uint pid=grid.x;
    if(pid>=d[9])return;
    uint localPatch=pid%14;
    threadgroup uint groupData[160];
    uint s[128]={}, v[52]={}, b[9]={};
    s[6]=d[11];
    bool cc=false;
    v[0]=pid; v[1]=localPatch|(lane<<8);
)MSL" + body + "}\n";
    }
};

} // namespace armgt::metal::surface

