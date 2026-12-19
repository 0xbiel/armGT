#pragma once

#include "metal_direct_image_pattern.h"

#include <cmath>

namespace armgt::metal::volume::blend {

// Eight independent weighted contributions feed a single image. Each source
// is either an integer load or a filtered sample. Array slices are discrete:
// treating them as Z in a 3D sample interpolates across unrelated layers.
enum class Kind { Plane, Array, Volume };

inline std::optional<Kind> KindFor(const MetalGuestComputeDispatch& d, std::size_t words) {
    if (!d.shader_address || d.group_start != Group{} || d.partial_workgroup_size != Group{} ||
        d.indirect_args_address || (d.pgm_rsrc1 & ~0x3ffu) != 0x2c0000u) return {};
    if (words == 344 && d.pgm_rsrc2 == 0x998u && d.workgroup_size == Group{8,8,1}) return Kind::Plane;
    if (d.pgm_rsrc2 == 0x1398u && d.workgroup_size == Group{8,8,8}) {
        if (words == 406) return Kind::Array;
        if (words == 428) return Kind::Volume;
    }
    return {};
}

// Do not recognize by hash, grid or binding addresses. Prove the linear ID,
// extent checks, branch destinations, descriptor selection and all math in
// both arms of every conditional before lowering to a single Metal loop.
class Program : private ImagePattern {
    Kind kind;
    bool Image(U op, U desc, U dst, U coords) {
        if (pc+2>code.size()) return false;
        const auto ins=direct::Decode(code,pc);
        const U da = kind==Kind::Array?0x4000u:0u;
        if (!ins || ins->format!=F::Mimg || ins->words!=2 ||
            ins->lo!=(0xf0000f00u|(op<<18)|da) ||
            ins->hi!=((desc/4<<16)|(dst<<8)|coords)) return false;
        pc+=2;
        return true;
    }
    bool Bounds(U z, U x) {
        return Vector(193,z,266,268) && One(F::Vopc,193,(11<<9)|265,0x1ffffu) &&
               Vector(193,x,264,269) && S2(15,vcc,vcc,z) && S2(15,vcc,x,vcc);
    }
    bool Start() {
        // S_MOV_B32 vcc_hi, literal. The literal is dead: every path
        // overwrites both halves of VCC before the first mask read.
        if (code.size()<2 || code[0]!=0xbeeb03ffu) return false;
        pc=2;
        if (kind==Kind::Plane) {
            return Load(9,14,4,1) && S2(30,vcc,13,131) && S2(30,12,12,131) &&
                   Binary(37,9,vcc,1) && Binary(37,8,12,0) && Wait() &&
                   Unary(7,0,15) && Unary(7,1,14) && Vector(193,12,265,256) &&
                   One(F::Vopc,193,(1<<9)|264,0x1ffffu) && S2(15,36,vcc,12) &&
                   S1(36,vcc,36) && Branch(8,code.size()-1) &&
                   Unary(1,0,zero) && Load(10,32,4,12) && Load(10,28,4,20) &&
                   Load(11,12,4,4) && Unary(1,1,zero) && Wait();
        }
        return Load(10,16,4,0) && S2(30,12,12,131) && S2(30,vcc,13,131) && S2(30,13,14,131) &&
               Binary(37,9,vcc,1) && Binary(37,10,13,2) && Wait() && Unary(7,11,18) &&
               Unary(7,12,19) && Binary(37,8,12,0) && Unary(7,13,17) &&
               Bounds(12,14) && S1(36,vcc,vcc) && Branch(8,code.size()-1) &&
               Unary(1,0,zero) && Load(10,28,4,20) && Load(10,32,4,12) &&
               Load(11,12,4,4) && Unary(1,1,zero) && Wait();
    }

    // Pixel-center coordinates come from u[5..7] and u[9..11]. The
    // additional component for an array is an unnormalized integer layer.
    bool Coords(U slot,U d) {
        auto cast=[&](U dst,U axis) { return Unary(6,dst,264+axis); };
        auto offset=[&](U dst,U axis) { return Unary(1,dst,17+axis); };
        auto mad=[&](U dst,U axis,U bias) { return Vector(321,dst,13+axis,256+dst,256+bias); };
        auto texture=[&]{return Load(3,20,8,slot*8);};
        if (kind==Kind::Plane)
            return cast(d+2,0) && cast(d+1,1) && texture() && offset(d,0) &&
                   Binary(31,d,13,d+2) && offset(d+2,1) && mad(d+1,1,d+2);
        if (kind==Kind::Array)
            return cast(d,0) && cast(d+1,1) && texture() && offset(d+3,0) && offset(d+2,1) &&
                   mad(d,0,d+3) && mad(d+1,1,d+2) && cast(d+2,2);
        if (slot<2)
            return cast(d+3,0) && cast(d+1,1) && cast(d+2,2) && texture() &&
                   offset(d,0) && Binary(31,d,13,d+3) && offset(d+3,1) && mad(d+1,1,d+3) &&
                   offset(d+3,2) && mad(d+2,2,d+3);
        const U tmp=slot==7?12:15;
        return cast(d,0) && cast(d+1,1) && cast(d+2,2) && texture() &&
               offset(tmp,0) && offset(tmp-1,1) && offset(d+3,2) &&
               mad(d,0,tmp) && mad(d+1,1,tmp-1) && mad(d+2,2,d+3);
    }

    bool Accumulate(U slot, U d, U weight) {
        if (!Wait(true)) return false;
        U written=0;
        for (U i=0;i!=4;++i) {
            if (pc>=code.size()) return false;
            const U c=(code[pc]>>17)&255u;
            if (c>=4 || (written&(1u<<c)) || !Binary(slot?31:8,c,weight,d+c)) return false;
            written|=1u<<c;
        }
        return S1(4,exec,vcc);
    }

    bool Slot(U slot) {
        const U flag=(slot<4?32:4)+(slot%4);
        const U weight=28+(slot%4),d=slot?4:0;
        if (slot==4 && !(Load(10,28,4,24) && Load(10,4,4,16) && Wait())) return false;
        if (!Vector(13,vcc,zero,weight)) return false;
        if (!slot && !(Unary(1,2,zero) && Unary(1,3,zero))) return false;
        const bool plane=kind==Kind::Plane;
        const U valid=plane?36:vcc;
        const U sample_words=plane?16:kind==Kind::Array?18:(slot<2?20:21);
        const auto unfiltered=[&] {return One(F::Sopc,7,(flag<<8)|one,65535u);};
        if (plane) {
            const U raw=slot<5?20:4;
            if (!unfiltered() || !S2(11,raw,exec,zero)) return false;
            const U next=pc+19+sample_words;
            if (!Branch(6,next) || !S2(15,vcc,exec,raw) || !Branch(6,pc+14)) return false;
        } else {
            const U next=pc+26+sample_words;
            if (!Branch(6,next) || !Bounds(slot<6?20:4,slot<6?22:20) || !unfiltered() || !Branch(4,pc+14)) return false;
        }
        const U sg=slot==7?0:20;
        return S1(36,vcc,valid) && Branch(8,pc+10) && Load(3,sg,8,slot*8) && Wait() &&
               Image(0,sg,d,8) && Accumulate(slot,d,weight) && Branch(2,pc+4+sample_words) &&
               S1(36,vcc,valid) && Branch(8,pc+1+sample_words) && Coords(slot,d) && Wait() &&
               Image(39,20,d,d) && Accumulate(slot,d,weight);
    }
public:
    Program(std::span<const U> c, Kind k): ImagePattern(c), kind(k) {}
    bool Matches() {
        if (!Start()) return false;
        for (U i=0;i<8;++i) if (!Slot(i)) return false;
        return Load(3,0,10,0) && Wait() && Image(8,0,0,8) &&
               One(F::Sopp,1,0,65535u) && pc==code.size();
    }
};

enum class Access { Off, White, Black, Read, Sample };
using Plan = std::array<Access,8>;

inline constexpr U values=16, bounds=values+28, output=bounds+4, sources=output+8, count=sources+64;

inline Texture Type(Kind kind) {
    return kind==Kind::Plane ? Texture::Texture2D :
           kind==Kind::Array ? Texture::Texture2DArray : Texture::Texture3D;
}
inline Pixel Format(Kind kind) {
    return kind==Kind::Volume ? Pixel::R8Unorm : Pixel::Rg11b10Float;
}

inline std::optional<GuestMemoryRange> View(Kind kind, std::span<const U,8> t, Group size,
                                            bool dst, bool sampled) {
    const bool mask=kind==Kind::Volume;
    const U format=(mask?0x00100000u:0x1c600000u) | (dst?0xc0000000u:0u);
    const U view=(kind==Kind::Plane?0x90d003acu:kind==Kind::Array?0xd0d003acu:0xa1300924u) |
                 (dst?0u:0x04000000u);
    if ((t[1]&~255u)!=format || t[3]!=view || t[6] || t[7]) return {};
    bool oversized=false;
    const auto* tex=DecodeMetalGuestTextureCached(t,Format(kind),Type(kind),&oversized);
    if (!tex || oversized || tex->sample_count!=1 || tex->guest_first_layer || tex->min_lod_fixed ||
        tex->mips.size()!=1 || tex->repack_11_11_10 || IsSparsePrtLayout(tex->layout)) return {};
    const auto& m=tex->mips.front();
    if (m.guest_offset || !m.width || !m.height || !m.depth || m.width>512 || m.height>512 ||
        tex->layers!=(kind==Kind::Array ? size[2]:1) ||
        m.depth!=(kind==Kind::Volume ? size[2]:1)) return {};
    if (!sampled && (m.width!=size[0] || m.height!=size[1])) return {};
    const GuestMemoryRange range{tex->address,tex->GuestReadBytes()};
    if (!range.size || range.size>(16u<<20) || !InputRange(range)) return {};
    return range;
}

// Decode fresh descriptors at use, including when the program is cached.
// Weights and sampling transforms are uniforms, not baked into the pipeline.
template<class Read>
std::optional<Plan> Resolve(Kind kind, Group groups, RegisterWords r, std::span<U> flat, Read read,
                            const GuestMemoryMap* map) {
    constexpr std::array<U,4> clamp_linear{0x92,0xfff000,0xa500000,0};
    if (flat.size()!=count || !std::ranges::equal(r.first<4>(),clamp_linear) ||
        (r[5]&~255u)!=0x100000u || r[6]!=7 || r[7]!=0x20077facu) return {};
    const GuestMemoryRange params{Q{r[4]}|(Q{r[5]&255u}<<32),28*4};
    const GuestMemoryRange inputs{Q{r[8]}|(Q{r[9]}<<32),8*32};
    const GuestMemoryRange target{Q{r[10]}|(Q{r[11]}<<32),32};
    if (!InputRange(params) || !InputRange(inputs) || !InputRange(target)) return {};
    std::ranges::fill(flat,0);
    std::ranges::copy(r,flat.begin());
    if (!read(params.address,std::as_writable_bytes(flat.subspan<values,28>())) ||
        !read(target.address,std::as_writable_bytes(flat.subspan<output,8>()))) return {};
    auto u=flat.subspan<values,28>();
    Group size{};
    for (U i=0;i<3;++i) {
        const float n=std::bit_cast<float>(u[1+i]);
        if (!(n>=1 && n<=512) || n!=float(U(n)) || (i==2 && n>128)) return {};
        size[i]=flat[bounds+i]=U(n);
        const bool plane_z=i==2 && kind==Kind::Plane;
        if ((plane_z && n!=1) || groups[i]!=(size[i]+7)/8) return {};
        if (!std::isfinite(std::bit_cast<float>(u[5+i])) ||
            !std::isfinite(std::bit_cast<float>(u[9+i]))) return {};
    }
    const auto dst=View(kind,flat.subspan<output,8>(),size,true,false);
    if (!dst) return {};
    for (const auto& ref:{params,inputs,target}) if (Overlap(map,*dst,ref)) return {};
    Plan plan{};
    for (U i=0;i<8;++i) {
        const float weight=std::bit_cast<float>(u[20+i]);
        if (!weight) continue;
        if (!std::isnormal(weight) || u[12+i]>1) return {};
        auto t=flat.subspan(sources+i*8,8).first<8>();
        if (!read(inputs.address+i*32,std::as_writable_bytes(t))) return {};
        const bool sampled=u[12+i]==1;
        // A uniform swizzle, not a white/black image guessed from its address.
        if (kind==Kind::Volume && sampled && (t[1]&~255u)==0x100000u &&
            t[2]==0x70000000u && t[4]==0x1fe000u && !t[5] && !t[6] && !t[7] &&
            (t[3]==0x94800249u || t[3]==0x94800000u)) {
            plan[i]=t[3]==0x94800249u?Access::White:Access::Black;
            continue;
        }
        const auto src=View(kind,t,size,false,sampled);
        if (!src || Overlap(map,*dst,*src)) return {};
        plan[i]=sampled ? Access::Sample:Access::Read;
    }
    return plan;
}

inline std::optional<Plan> Refresh(Kind kind, Group groups, const MetalShaderInputMemory& memory,
                                   RegisterWords regs, std::span<U> flat) {
    return Resolve(kind,groups,regs,flat,[&](auto a,auto b) { return memory.Read(a,b); },&memory.map);
}

inline std::optional<MetalVerifiedComputeProgram> Compile(
        Kind kind, const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
        MetalTessellationMslStage& msl, Text& error, const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite) {
    if (!read || !Program(shader.code,kind).Matches()) {
        error="Direct compute unproven weighted-image program";
        return {};
    }
    std::array<U,count> flat{};
    const auto groups=dispatch.group_count;
    const auto plan=Resolve(kind,groups,dispatch.user_data,flat,read,nullptr);
    if (!plan) {
        error="Direct compute invalid weighted-image resources";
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
    stage.program.matches_specialization=[kind,groups,plan](const auto& mem,const auto& program) {
        std::array<U,count> words{};
        return Refresh(kind,groups,mem,program.UserData(),words)==plan;
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer=MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count=count;
    srt.refresh=[kind,groups,plan](const auto& mem,auto r,auto out,auto& message) {
        if (Refresh(kind,groups,mem,r,out)==plan) return true;
        message="Direct compute weighted-image plan changed";
        return false;
    };
    stage.srt=std::move(srt);
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    const Text type=kind==Kind::Plane?"texture2d":kind==Kind::Array?"texture2d_array":"texture3d";
    Text args;
    const auto image=[&](U offset,bool dst,Access access) {
        const U index=static_cast<U>(stage.images.size()), binding=16+index;
        stage.images.push_back({0,binding,offset,Format(kind),Type(kind),{},false,dst});
        msl.resources.push_back({dst?Resource::StorageTexture:Resource::Texture,0,binding,index,{},1,false,dst});
        const Text name=dst?"outImage":"in"+std::to_string(index);
        const auto mode=dst?"write":access==Access::Read?"read":"sample";
        args+=",\n    "+type+"<float,access::"+mode+"> "+name+" [[texture("+std::to_string(index)+")]]";
        return name;
    };
    image(output,true,Access::Off);
    const Text pixel=kind==Kind::Plane?"id.xy":kind==Kind::Array?"id.xy,id.z":"id";
    const Text uv=kind==Kind::Plane?"uv.xy":kind==Kind::Array?"uv.xy,id.z":"uv";
    Text terms;
    for (U i=0;i<8;++i) {
        const auto access=(*plan)[i];
        if (access==Access::Off || access==Access::Black) continue;
        Text value="float4(1.0f)";
        if (access==Access::Read || access==Access::Sample) {
            const Text name=image(sources+8*i,false,access);
            value=access==Access::Read?name+".read("+pixel+")":name+".sample(s,"+uv+",level(0.0f))";
        }
        const Text weight="as_type<float>(u["+std::to_string(20+i)+"])";
        terms+="    total = fma("+value+",float4("+weight+"),total);\n";
    }
    msl.shader.entry_point="armgt_direct_compute";
    msl.shader.source=Text("#include <metal_stdlib>\nusing namespace metal;\n")+kPackedFilterWrite+
        "kernel void armgt_direct_compute(uint3 id [[thread_position_in_grid]],\n"
        "    const device uint* flat [[buffer(0)]]"+args+R"MSL() {
    const device uint* u=flat+16;
    if (any(id >= uint3(u[28],u[29],u[30]))) return;
    constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::linear);
    const auto uv=fma(float3(id),as_type<float3>(uint3(u[5],u[6],u[7])),
                      as_type<float3>(uint3(u[9],u[10],u[11])));
    float4 total=0.0f;
)MSL"+terms+"    outImage.write("+(kind==Kind::Volume?"total":"csFilteredPixel(total)")+","+pixel+");\n}\n";
    if (overwrite) {
        auto& proof=overwrite->emplace();
        proof.lod={0,16,0,false,true,{}};
        proof.coverage={.descriptor_set=0,.descriptor_binding=16,.group_size=dispatch.workgroup_size,
                        .dimensions=kind==Kind::Plane?2u:3u,.exclusive_bounds=Group{bounds,bounds+1,bounds+2}};
    }
    return result;
}
} // namespace armgt::metal::volume::blend
