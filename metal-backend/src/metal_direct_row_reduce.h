#pragma once

#include "metal_direct_image_pattern.h"

#include <bit>
#include <cmath>

namespace armgt::metal::volume::rows {

// Transpose a tiled HDR strip, reducing adjacent pairs with a linear sample.
// The loop bound is a uniform float in a secondary SRT. Only even integral
// extents are admitted, so the scalar comparison is uniform and no partial
// lane or uninitialized accumulator can reach the store.
class Program : private ImagePattern {
    bool Image(U op,U mask,U dst,U coords) {
        if (pc+2>code.size()) return false;
        const auto ins=direct::Decode(code,pc);
        const U sampler=op==39 ? 2u<<21 : 0;
        if (!ins || ins->format!=F::Mimg || ins->words!=2 ||
            ins->lo!=(0xf0000000u|(op<<18)|(mask<<8)) ||
            ins->hi!=(sampler|(dst<<8)|coords)) return false;
        pc+=2;
        return true;
    }
public:
    explicit Program(std::span<const U> c): ImagePattern(c) {}
    bool Matches() {
        if (code.size()!=57 || code[0]!=0xbeeb03ffu) return false;
        pc=2; // VCC_HI is overwritten before any paired read.
        if (!Load(2,16,12,8) || !S2(30,vcc,14,131) || !S2(30,14,15,131) ||
            !Vector(349,4,vcc,zero,256) || !Vector(349,5,14,zero,257) ||
            !Wait() || !Load(8,14,16,0) || !Unary(5,1,260) || !Unary(5,0,261) ||
            !Wait() || !Vector(3,vcc,14,242) || !Binary(3,2,240,1) || !Binary(3,3,240,0) ||
            !Branch(6,22) || !Image(39,15,0,2) || !Branch(2,52)) return false;
        // N>1: X = Y_out*N + 1 + 2*k; Y = X_out + 0.5.
        if (!Unary(33,0,258) || !Vector(264,9,240,14) || !Vector(321,10,14,256,242) ||
            !Unary(8,11,265) || !S1(3,14,zero) || !Unary(1,8,zero) ||
            !Unary(1,7,zero) || !Unary(1,6,zero)) return false;
        const U loop=pc;
        if (!One(F::Vopc,129,(11u<<9)|14u,0x1ffffu) || !Branch(6,46) || !Unary(5,0,14) ||
            !Vector(321,0,244,256,266) || !Unary(1,1,259) || !Image(39,7,0,0) ||
            !S2(2,14,14,one) || !Wait(true) || !Binary(3,8,256,8) ||
            !Binary(3,7,263,1) || !Binary(3,6,262,2) ||
            !One(F::Sopp,2,(loop-pc-1)&65535u,65535u)) return false;
        return Unary(33,0,265) && Unary(42,2,256) && Binary(8,0,258,8) &&
               Binary(8,1,258,7) && Binary(8,2,258,6) && Unary(1,3,242) &&
               Load(3,0,12,0) && One(F::Sopp,12,0x70,65535u) && Image(8,15,0,4) &&
               One(F::Sopp,1,0,65535u) && pc==code.size();
    }
};

constexpr U output=16, bounds=28, pairs=31, count=32;
constexpr auto rgba=MetalGuestTextureFormat::Rgba16Float;
constexpr auto plane=MetalGuestTextureType::Texture2D;

inline std::optional<GuestMemoryRange> View(std::span<const U,8> t,U width,U height,bool dst) {
    if ((t[1]&~255u)!=0x1cc00000u || t[3]!=(dst?0x90800facu:0x94e00facu) ||
        t[5] || t[6] || t[7]) return {};
    bool oversized=false;
    const auto* tex=DecodeMetalGuestTextureCached(t,rgba,plane,&oversized);
    if (!tex || oversized || tex->sample_count!=1 || tex->guest_first_layer || tex->min_lod_fixed ||
        tex->mips.size()!=1 || tex->layers!=1 || IsSparsePrtLayout(tex->layout)) return {};
    const auto& m=tex->mips.front();
    if (m.width!=width || m.height!=height || m.depth!=1 || m.guest_offset) return {};
    const GuestMemoryRange range{tex->address,tex->GuestReadBytes()};
    if (!range.size || range.size>(16u<<20) || !InputRange(range)) return {};
    return range;
}

template<class Read>
bool Resolve(Group groups,RegisterWords regs,std::span<U> flat,Read read,const GuestMemoryMap* map) {
    constexpr std::array<U,4> pixel_linear{0x8012,0xfff000,0x2500000,0};
    if (flat.size()!=count || !groups[0] || !groups[1] || groups[0]>64 || groups[1]>64 ||
        groups[2]!=1 || !std::ranges::equal(regs.subspan<8,4>(),pixel_linear)) return false;
    const GuestMemoryRange root{Q{regs[12]}|(Q{regs[13]}<<32),48};
    if (!InputRange(root)) return false;
    std::ranges::copy(regs,flat.begin());
    auto table=flat.subspan<output,12>();
    if (!read(root.address,std::as_writable_bytes(table)) ||
        (table[9]&~255u)!=0x100000u || table[10]!=1 || table[11]!=0x20077facu) return false;
    const GuestMemoryRange scale{Q{table[8]}|(Q{table[9]&255u}<<32),4};
    if (!InputRange(scale) || !read(scale.address,std::as_writable_bytes(flat.subspan<pairs,1>()))) return false;
    const float n=std::bit_cast<float>(flat[pairs]);
    if (!(n>=2 && n<=64) || float(U(n))!=n || (U(n)&1)) return false;
    flat[pairs]=U(n)/2;
    const U w=groups[0]*8,h=groups[1]*8;
    flat[bounds]=w;
    flat[bounds+1]=h;
    flat[bounds+2]=1;
    const auto src=View(regs.first<8>(),h*U(n),w,false);
    const auto dst=View(table.first<8>(),w,h,true);
    return src && dst && !Overlap(map,*src,*dst) && !Overlap(map,*dst,root) && !Overlap(map,*dst,scale);
}

inline bool Refresh(Group groups, const MetalShaderInputMemory& mem,RegisterWords regs,std::span<U> out) {
    return Resolve(groups,regs,out,[&](auto a,auto b){return mem.Read(a,b);},&mem.map);
}

// The 16x16 destination is part of this kernel's contract. Recheck
// the exact dispatch on cache hits too: KnownWorkgroupIds alone cannot
// distinguish multiple groups from a different larger grid.
inline bool Grid(const MetalGuestComputeDispatch& d) {
    return d.shader_address && !d.indirect_args_address && d.group_start==Group{} &&
           d.partial_workgroup_size==Group{} && d.workgroup_size==Group{8,8,1} &&
           d.group_count==Group{2,2,1};
}

inline std::optional<MetalVerifiedComputeProgram> Compile(
        const MetalGuestComputeDispatch& dispatch,const MetalGuestShader& shader,
        MetalTessellationMslStage& msl,Text& error,const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite) {
    const Group groups=dispatch.group_count;
    std::array<U,count> flat{};
    if (!read || !Grid(dispatch) || !Program(shader.code).Matches() ||
        !Resolve(groups,dispatch.user_data,flat,read,nullptr)) {
        error="Direct compute unproven row reduction";
        return {};
    }
    MetalVerifiedComputeProgram result{};
    result.workgroup_size=dispatch.workgroup_size;
    result.pgm_rsrc1=dispatch.pgm_rsrc1;
    result.pgm_rsrc2=dispatch.pgm_rsrc2;
    auto& stage=result.stage;
    stage.program.gcn=shader.code;
    stage.program.orb_hash=shader.hash;
    stage.program.resources1=dispatch.pgm_rsrc1;
    stage.program.resources2=dispatch.pgm_rsrc2;
    stage.program.matches_specialization=[groups](const auto& mem,const auto& program) {
        std::array<U,count> words{};
        return Refresh(groups,mem,program.UserData(),words);
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer=MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count=count;
    srt.refresh=[groups](const auto& mem,auto r,auto out,auto& message) {
        if (Refresh(groups,mem,r,out)) return true;
        message="Direct compute stale row-reduction parameters";
        return false;
    };
    stage.srt=std::move(srt);
    stage.images.push_back({0,16,output,rgba,plane,{},false,true});
    stage.images.push_back({0,17,0,rgba,plane,{},false,false});
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    msl.resources.push_back({Resource::StorageTexture,0,16,0,{},1,false,true});
    msl.resources.push_back({Resource::Texture,0,17,1,{},1,false,false});
    msl.shader.entry_point="armgt_direct_compute";
    msl.shader.source=R"MSL(#include <metal_stdlib>
using namespace metal;
kernel void armgt_direct_compute(uint2 id [[thread_position_in_grid]],
        const device uint* flat [[buffer(0)]],
        texture2d<float,access::write> dst [[texture(0)]],
        texture2d<float,access::sample> src [[texture(1)]]) {
    constexpr sampler s(coord::pixel,address::clamp_to_edge,filter::linear);
    const uint count=flat[31];
    const float2 start=float2(2*id.y*count+1,float(id.x)+0.5f);
    float3 sum=0.0f;
    for (uint i=0;i<count;++i)
        sum+=src.sample(s,start+float2(2*i,0)).rgb;
    dst.write(float4(sum*(1.0f/float(count)),1.0f),id);
}
)MSL";
    if (overwrite) {
        auto& proof=overwrite->emplace();
        proof.matches_grid=Grid;
        proof.lod={0,16,0,false,true,{}};
        proof.coverage={.descriptor_set=0,.descriptor_binding=16,.group_size=dispatch.workgroup_size,
                        .dimensions=2,.exclusive_bounds=Group{bounds,bounds+1,bounds+2}};
    }
    return result;
}
} // namespace armgt::metal::volume::rows
