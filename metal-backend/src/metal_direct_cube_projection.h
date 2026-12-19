#pragma once
#include "metal_direct_cube_copy.h"
#include <armgt/direct/vector.hpp>

namespace armgt::metal::cube_projection {
using cube_copy::U;
using Q = std::uint64_t;
using F = direct::Format;
using I = direct::Instruction;
using Text = std::string;
using Registers = std::span<const U,16>;
using Shape = std::array<U,3>;
using Resource = MetalTessellationResourceKind;
constexpr U table=16, params=table+16, maxParams=92, output=params+maxParams, radiance=output+4, words=radiance+8;
constexpr auto depthFormat=MetalGuestTextureFormat::R32Float;
constexpr auto kind=MetalGuestTextureType::Texture2DArray;

struct BindInfo {
    bool depth2d{};
    bool depthNull{};
    U depthType{};
    U paramCount{};
    U step{};
    MetalGuestTextureFormat depthFmt{depthFormat};
};

inline bool Supports(const MetalGuestComputeDispatch& d) {
    return d.workgroup_size==Shape{8,8,16} && d.group_count==Shape{1,1,1} &&
           d.partial_workgroup_size==Shape{} && d.group_start==Shape{} && !d.indirect_args_address;
}

// All six faces share one depth and one radiance backing. Revalidate both
// table levels, the loop bound and the selected mip on every dispatch.
template<class Reader>
inline bool Bind(Registers r, std::span<U> flat, Reader read, bool liverpool,
                 const GuestMemoryMap* map=nullptr, bool ext=false, BindInfo* info=nullptr) {
    const auto fail=[&](U s){ if (info) info->step=s; return false; };
    const U wantParams = ext ? 92u : 84u;
    const U wantRecords = ext ? 23u : 21u;
    if (flat.size()!=words) return fail(1);
    const auto valid=[](GuestMemoryRange a){
        return a.address && !(a.address&3u) && a.size && a.address<=(1ull<<40)-a.size;
    };
    std::ranges::copy(r,flat.begin());
    auto t=flat.subspan<table,16>(); auto p=flat.subspan(params,wantParams);
    std::ranges::fill(flat.subspan(params+wantParams,maxParams-wantParams),0u);
    GuestMemoryRange tab{r[12]|(Q(r[13])<<32),t.size_bytes()};
    if (!valid(tab) || !read(tab.address,std::as_writable_bytes(t))) return fail(2);
    if (info) { info->depthType=t[3]>>28; info->paramCount=t[14]; }
    if (t[8] || t[9]!=0xfff000u || t[10]!=0x1000000u || t[11] ||
        t[13]>>(liverpool?16:8) != (liverpool?16u:16u<<8) || t[14]!=wantRecords || t[15]!=0x20077facu) return fail(3);
    GuestMemoryRange cb{t[12]|(Q(t[13]&255u)<<32),p.size_bytes()};
    if (!valid(cb) || !read(cb.address,std::as_writable_bytes(p)) ||
        !p[72] || p[72]>16 || p[73]>8 || p[74]>=flat[10]) return fail(4);
    // STORE_DWORDX4 uses IDXEN with v16, not a byte offset. Its four
    // immediate offsets cover one 64-byte record in the descriptor.
    if (flat[9]>>(liverpool?16:8)!=(liverpool?64u:64u<<8) ||
        flat[10]>(2u<<20)/64 || flat[11]!=0x18027204u) return fail(5);
    // The SRT prefix is compared against all original user SGPRs.
    // Normalize private descriptor copies, never that prefix itself.
    auto dst=flat.subspan<output,4>();
    auto sky=flat.subspan<radiance,8>();
    std::ranges::copy(r.subspan<8,4>(),dst.begin());
    std::ranges::copy(r.first<8>(),sky.begin());
    if (liverpool) dst[1]&=~0xff00u;
    GuestMemoryRange result{dst[0]|(Q(dst[1]&255u)<<32),64u*dst[2]};
    // Project the exact selected level into a single array view. The kernel
    // issues no implicit-derivative samples or cross-face filtering.
    const U side=(sky[2]&0x3fffu)+1;
    const U last=(sky[3]>>16)&15u;
    const bool padded=(sky[3]&(1u<<25))!=0;
    const auto layout=
        side==64 ? (ext && last==0 && !padded ? cube_copy::Layout{64,0,1,true,false}
                  : ext && last==1 && padded  ? cube_copy::Layout{64,1,1,true,true}
                                              : cube_copy::kSkyCopy)
      : side==128 ? cube_copy::kSky128
                  : cube_copy::kSource;
    const auto colour=cube_copy::Select(sky,0,p[73],layout);
    if (!colour) return fail(6);
    const U dtype = t[3]>>28;
    const bool isNull = ext && dtype==0 && (t[0]|t[1]|t[2]|t[3]|t[4]|t[5]|t[6]|t[7])==0;
    const bool is2d = ext && dtype==9;
    const bool isCube = dtype==11;
    if (!isNull && !is2d && !isCube) return fail(7);
    if (info) { info->depth2d = is2d; info->depthNull = isNull; }
    std::array<GuestMemoryRange,5> views{tab,cb,result,*colour,{}};
    U viewCount = 4;
    if (isCube) {
        if (((t[3]>>20)&31u) || (t[3]&0xfffffu)!=0x924u ||
            (t[4]&8191u) || (t[5]&0x3ffffffu)!=(5u<<13) || (t[1]&0xfff00u)) return fail(8);
        t[3]=(t[3]&0x0fffffffu)|0xd0000000u;
        t[4]=(t[4]&~8191u)|5u;
        bool excessive{};
        const auto* depth=DecodeMetalGuestTextureCached(t.first<8>(),depthFormat,kind,&excessive);
        if (!depth || excessive || depth->layers!=6 || depth->guest_first_layer || depth->mips.size()!=1 ||
            (depth->mips[0].width!=256 && depth->mips[0].width!=side) ||
            depth->mips[0].height!=depth->mips[0].width || depth->sample_count!=1 ||
            depth->layout!=MetalGuestTextureLayout::Depth2DThin64) return fail(8);
        views[viewCount++] = {depth->address,depth->GuestReadBytes()};
    } else if (is2d) {
        const auto fmt2d = DecodeMetalGuestFloatTextureFormat(t[1]);
        if (!fmt2d) return fail(9);
        if (info) info->depthFmt = *fmt2d;
        bool excessive{};
        const auto* depth=DecodeMetalGuestTextureCached(t.first<8>(),*fmt2d,MetalGuestTextureType::Texture2D,&excessive);
        if (!depth || excessive || depth->layers!=1 || depth->mips.empty() || depth->sample_count!=1) return fail(10);
        views[viewCount++] = {depth->address,depth->GuestReadBytes()};
    }
    for (U i=0; i<viewCount; ++i) {
        if (!valid(views[i]) || views[i].size>(2u<<20)) return fail(11);
        for (U j=0;j<i;++j) if(cube_copy::Overlap(map,views[i],views[j])) return fail(12);
    }
    return true;
}

// Keep the guest summation order. Each wave exports four float4's per
// pixel, which would require 64 KiB of LDS. Transpose across components
// instead: one plane of float4's at a time and 16 complete per-face sums.
inline bool Reduction(std::span<const U> w) {
    if(w.size()!=907 && w.size()!=954) return false;
    const U d = w.size()==954 ? 47u : 0u;
    const auto v3=[&](U pc,U op,U dst,U x,U y,U z) {
        return w[d+pc]==(0xd0000000u|(op<<17)|dst) && w[d+pc+1]==(x|(y<<9)|(z<<18));
    };
    const auto v2=[&](U pc,U op,U dst,U x,U y) { return w[d+pc]==((op<<25)|(dst<<17)|(y<<9)|x); };
    const auto ds=[&](U pc,U op,U off,U addr,U x,U y,U out) {
        return w[d+pc]==(0xd8000000u|(op<<18)|off) && w[d+pc+1]==(addr|(x<<8)|(y<<16)|(out<<24));
    };
    if (!v3(144,323,3,257,136,256) || !v3(146,323,35,258,192,259) ||
        !v2(148,26,3,134,35) || !v2(167,26,0,134,35) ||
        !v2(197,34,35,129,35) || !v2(201,26,0,140,2)) return false;
    // The 64 adjacent records of one XY slice are read by x=y=0,
    // accumulated in ascending order, and merged by z=0 after a barrier.
    for (U j=0;j<4;++j) {
        const U lo=j==3?21u:31-4*j, hi=j==3?19u:lo+2;
        if (!ds(150+2*j,78,0x100u+0x202u*j,3,lo,hi,0) ||
            !ds(202+2*j,78,0x100u+0x202u*j,0,lo,hi,0) ||
            !ds(168+2*j,119,0xf0eu-0x202u*j,0,0,0,3+4*j)) return false;
        const U first=178+5*j;
        for (U k=0; k<4; ++k) {
            const U dst=j?22+4*j-k:19+((3-k)^2);
            const U src=6+4*j-k;
            if (!v2(first+k,3,dst,256+src,dst)) return false;
        }
    }
    const auto branch=[&](U pc,U op,U target) {
        return w[d+pc]==(0xbf800000u|(op<<16)|std::uint16_t(target-pc-1));
    };
    return w[d+149]==0x927c9081u && w[d+158]==0xbf8c007fu && w[d+159]==0xbf8a0000u &&
           v3(160,197,0,128,257,0) && w[d+162]==0x7d8a0080u && w[d+163]==0x8dea006au &&
           w[d+164]==0xbeea246au && branch(165,8,906) && w[d+166]==0xbe800381u &&
           w[d+176]==0xbe810300u && w[d+177]==0xbf8c037fu && w[d+182]==0xbf8c027fu &&
           w[d+187]==0xbf8c017fu && w[d+192]==0xbf8c007fu && w[d+198]==0x81008100u &&
           w[d+199]==0xbf04bf01u && branch(200,5,167) && w[d+210]==0xbf8c007fu &&
           w[d+211]==0xbf8a0000u && w[d+212]==0x7da40480u && branch(213,8,906);
}

class Projection {
    static Text N(U i){return std::to_string(i)+"u";}
    static Text V(U i){return "v["+N(i)+"]";}
    static Text S(U i){return "s["+N(i)+"]";}
    Text body;
    void Emit(const Text& line) { body+="    "+line+"\n"; }
    unsigned samples{},stores{},slices{};
    bool hasMask{}, hasMask24{}, ext_{}, depth2d_{}, depthNull_{};
    U delta_{};
    static Text Source(U id, U literal) {
        if (id<108) return S(id);
        if (id>=256 && id<304) return V(id-256);
        if (id>=128 && id<=192) return N(id-128);
        if (id>=193 && id<=208) return N(192u-id);
        if (id>=240 && id<=247) {
            constexpr U q[]={0x3f000000,0x3f800000,0x40000000,0x40800000};
            return N(q[(id-240)/2]|((id&1)<<31));
        }
        if (id==255) return N(literal);
        return {};
    }
    bool Vector(I i) {
        if ((!ext_ && i.pc==7 && i.lo==0x7e061c82u) || (ext_ && (i.pc==25 || i.pc==26) && (i.lo&0xffu)==0x03u)) {
            if (!ext_) { Emit("v[3]=as_type<uint>(0.125f);"); return true; }
        }
        if (i.pc>=214+delta_ && i.format==F::Vop3 && (i.opcode==290 || i.opcode==293)) {
            // V_BCNT(0, a) and V_ADD_I32(0, a) materialise a byte address.
            const U index=(i.hi>>9)&511u, dst=i.lo&255u;
            if (dst>=48 || index>=108 || (i.hi&~0x3fe00u)!=128 ||
                (i.lo&0x1ff00u)!=(i.opcode==290?0u:0x6a00u)) return false;
            Emit(V(dst)+"="+S(index)+";");
            return true;
        }
        const auto v=direct::DecodeVector(i);
        if (!v || v->form!=direct::VectorForm::Normal) return false;
        std::array<Text,3> src{};
        for (U k=0;k<v->count;++k) {
            src[k]=Source(v->src[k],i.hi);
            if(src[k].empty())return false;
        }
        if (v->writes_exec && i.pc!=(ext_?170u:121u)) return false;
        if (v->mask_src!=0xffff && (v->mask_src!=106 || !hasMask))return false;
        const auto expr=direct::EmitVector(i,src,"mask");
        const bool value=v->dst!=0xffff, test=v->mask_dst!=0xffff;
        if ((value && (v->dst<256 || v->dst>=304)) ||
            (test && v->mask_dst!=106 && (!ext_ || i.pc!=87 || v->mask_dst!=24)) ||
            value==expr.value.empty() || test==expr.mask.empty() || (!value && !test))return false;
        if(test) {
            if (v->mask_dst==24) { Emit("mask24="+expr.mask+";"); hasMask24=true; }
            else { Emit("mask="+expr.mask+";"); hasMask=true; }
        }
        if(value)Emit(V(v->dst-256)+"="+expr.value+";");
        return true;
    }
    bool Scalar(I i) {
        const U dst=(i.lo>>16)&127u, x=i.lo&255u, y=(i.lo>>8)&255u;
        if (dst>=108) return false;
        if (i.format==F::Sopk && i.opcode==0) {
            Emit(S(dst)+"="+N(U(std::int16_t(i.lo)))+";");
            return true;
        }
        const auto a=Source(x,i.hi),b=Source(y,i.hi);
        if (a.empty())return false;
        if (i.format==F::Sop1 && i.opcode==3) {
            Emit(S(dst)+"="+a+";");
            return true;
        }
        if (ext_ && i.pc==93 && i.lo==0x88ea6a18u) {
            if (!hasMask || !hasMask24) return false;
            Emit("mask=mask24||mask;");
            return true;
        }
        if (i.format!=F::Sop2 || b.empty())return false;
        switch (i.opcode) {
            case 2:Emit(S(dst)+"="+a+"+"+b+";");break;
            case 30:Emit(S(dst)+"="+a+"<<("+b+"&31u);");break;
            case 36:
                if(x<129 || x>159 || y<128 || y>159)return false;
                Emit(S(dst)+"="+N(((1u<<(x-128))-1u)<<(y-128))+";");break;
            case 38:Emit(S(dst)+"="+a+"*"+b+";");break;
            default: return false;
        }
        return true;
    }
    bool Tables(I i) {
        const U dst=(i.lo>>15)&127u, off=i.lo&255u, base=(i.lo>>9&63u)*2u;
        if (i.opcode==2 || i.opcode==3) {
            if (base!=12 || !(i.lo&256))return false;
            if (ext_) {
                return (i.pc==3 && off==12 && dst==24) || (i.pc==38 && off==12 && dst==24) ||
                       (i.pc==108 && off==8 && dst==24) || (i.pc==124 && off==8 && dst==44) ||
                       (i.pc==125 && off==0 && dst==24 && i.opcode==3) ||
                       (i.pc==589 && off==12 && dst==0);
            }
            return (i.pc==3 && off==12 && dst==28) || (i.pc==5 && off==8 && dst==24) ||
                   (i.pc==6 && off==0 && dst==16 && i.opcode==3) ||
                   (i.pc==50 && off==12 && dst==40) || (i.pc==542 && off==12 && dst==0);
        }
        if (i.opcode<8 || i.opcode>(ext_?11:10)) return false;
        const U width=1u<<(i.opcode-8);
        if(dst+width>108)return false;
        if (i.lo&256u){
            const U limit = ext_ ? 92u : 84u;
            const U expectBase = i.pc<144+delta_ ? (ext_ ? 24u : 28u) : 0u;
            if (off+width>limit || base!=expectBase)return false;
            for (U j=0;j<width;++j) Emit(S(dst+j)+"=p["+N(off+j)+"];");
        } else {
            if (ext_) {
                if (i.pc<46 || i.pc>48 || width!=4 || base!=24 || off>=108)return false;
            } else {
                if (i.pc<58 || i.pc>60 || width!=4 || base!=40 || off>=108)return false;
            }
            Emit("{uint k="+S(off)+";");
            for(U j=0;j<width;++j) Emit(S(dst+j)+"=k<="+N(ext_?352u:320u)+" && !(k&3u)?p[(k>>2u)+"+N(j)+"]:0u;");
            Emit("}");
        }
        return true;
    }
    bool Image(I i) {
        if (ext_) {
            const bool colour=i.pc==122 && i.lo==0xf0900700u && i.hi==0x00c00303u;
            const bool depth=i.pc==142 && i.lo==0xf09c0100u && i.hi==0x01662407u;
            if (!colour && !depth) return false;
            if (colour) {
                Emit("{uint4 pixel=as_type<uint4>(sky.sample(point,float2(as_type<float>(v[3]),as_type<float>(v[4]))-1.0f,clamp(uint(rint(as_type<float>(v[5]))),0u,5u),level(0.0f)));");
                Emit("v[3]=pixel.x; v[4]=pixel.y; v[5]=pixel.z;}");
            } else if (depthNull_) {
                Emit("v[36]=0u;");
            } else if (depth2d_) {
                Emit("v[36]=as_type<uint>(depth.sample(point,float2(as_type<float>(v[7]),as_type<float>(v[8]))-1.0f,level(0.0f)).x);");
            } else {
                Emit("v[36]=as_type<uint>(depth.sample(point,float2(as_type<float>(v[7]),as_type<float>(v[8]))-1.0f,clamp(uint(rint(as_type<float>(v[9]))),0u,5u),level(0.0f)).x);");
            }
            ++samples;
            return true;
        }
        const bool depth=i.pc==85 && i.lo==0xf09c0100u && i.hi==0x00c42803u;
        const bool colour=i.pc==87 && i.lo==0xf0900700u && i.hi==0x00c00703u;
        if (!colour && !depth) return false;
        const auto sample=Text(depth?"depth":"sky")+
            ".sample(point,float2(as_type<float>(v[3]),as_type<float>(v[4]))-1.0f,face,level(0.0f))";
        if (depth) Emit("v[40]=as_type<uint>("+sample+".x);");
        else {
            Emit("{uint4 pixel=as_type<uint4>("+sample+");");
            Emit("v[7]=pixel.x; v[8]=pixel.y; v[9]=pixel.z;}");
        }
        ++samples;
        return true;
    }
    bool Tail(I i) {
        if(i.format==F::Ds) {
            const U src=i.hi&255u,dst=i.hi>>24;
            if(i.lo!=0xd9dc0100u || (i.hi&0xffff00u) || dst>44 || src>=48)return false;
            Emit("{uint a="+V(src)+";uint4 q=uint4(0);");
            Emit("if(a<65536u && (a&4095u)<64u && !(a&15u)) q=partial[(a>>12u)*4u+((a&63u)>>4u)];");
            for(U j=0;j<4;j++)Emit(V(dst+j)+"=q["+N(j)+"];");
            Emit("}");
            ++slices;
            return true;
        }
        if(i.format==F::Mubuf) {
            if (stores>=4 || i.lo!=0xe0782000u+16*stores || i.hi!=0x80020010u+1024*stores)
                return false;
            for(U j=0;j<4;j++)
                Emit("if(v[16]<flat["+N(output+2)+"]) result[16u*v[16]+"+
                     N(stores*4+j)+"]="+V(stores*4+j)+";");
            ++stores;
            return true;
        }
        return false;
    }
    bool Instruction(I i) {
        if (i.format==F::Sopp && i.opcode==12) return true;
        switch(i.format){
            case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i);
            case F::Smrd: return Tables(i);
            case F::Mimg: return Image(i);
            case F::Mubuf: case F::Ds: return i.pc>=214+delta_ && Tail(i);
            case F::Sop2: case F::Sop1: case F::Sopk: return Scalar(i);
            default: return false;
        }
    }
    void Reduce() {
        Emit("uint lane=lid.x+8u*lid.y+64u*lid.z;");
        Emit("threadgroup uint4 tile[1024], partial[64];");
        for(U block=0;block<4;++block) {
            const U base=block==3?19:31-4*block;
            const auto index=[&](U k){return base+(block==3 ? (k^2):k);};
            Emit("tile[lane]=uint4("+V(index(0))+","+V(index(1))+","+V(index(2))+","+V(index(3))+");");
            Emit("threadgroup_barrier(mem_flags::mem_threadgroup);");
            Emit("if(!(lane&63u)){float4 total=as_type<float4>(tile[lane]);");
            Emit("for(uint i=1u;i<64u;i++)total+=as_type<float4>(tile[lane+i]);");
            Emit("partial[4u*lid.z+"+N(block)+"]=as_type<uint4>(total);}");
            Emit("threadgroup_barrier(mem_flags::mem_threadgroup);");
        }
        Emit("if(lane!=0u)return;");
        for(U k=0;k<4;++k)Emit(V(31+k)+"=partial[0]["+N(k)+"];");
        for(U k=0;k<4;++k)Emit(V(27+k)+"=partial[1]["+N(k)+"];");
        for(U k=0;k<4;++k)Emit(V(23+k)+"=partial[2]["+N(k)+"];");
        for(U k=0;k<4;++k)Emit(V(19+(k^2))+"=partial[3]["+N(k)+"];");
    }
  public:
    bool Lower(std::span<const U> code, Text& error, bool depth2d=false, bool depthNull=false) {
        ext_ = code.size()==954;
        delta_ = ext_ ? 47u : 0u;
        depth2d_ = depth2d;
        depthNull_ = depthNull;
        if(!Reduction(code) || code[0]!=0xbeeb03ffu || code.back()!=0xbf810000u) return false;
        if (ext_) {
            if (code[5]!=0xbeb00380u || code[49]!=0xbe900380u ||
                code[63]!=0xbf0a0e10u || code[64]!=0xbf84007bu ||
                code[66]!=0xbea70380u || code[69]!=0xbf0a0e27u || code[70]!=0xbf840070u ||
                code[83]!=0xbe96246au || code[84]!=0xbf88000du || code[98]!=0xbefe0416u ||
                code[104]!=0xbeea246au || code[105]!=0xbf880012u || code[126]!=0xbefe046au ||
                code[165]!=0xbe96246au || code[166]!=0xbf88000au ||
                code[170]!=0x7c220680u || code[171]!=0xbf880005u || code[177]!=0xbefe0416u ||
                code[178]!=0x81278127u || code[182]!=0xbf82ff8eu ||
                code[184]!=0x81108110u || code[187]!=0xbf82ff83u ||
                code[188]!=0x81308130u || code[189]!=0xbf0a8630u || code[190]!=0xbf85ff67u) return false;
        } else {
            if (code[8]!=0xbeac0380u || code[49]!=0x7e0a0c2cu || code[61]!=0xbeaf0380u ||
                code[76]!=0xbf0a0e2fu || code[77]!=0xbf84003fu ||
                code[79]!=0xbe9c0380u || code[83]!=0xbf0a0e1cu || code[84]!=0xbf840032u ||
                code[116]!=0xbea8246au || code[117]!=0xbf88000au || code[121]!=0x7c220e80u ||
                code[122]!=0xbf880005u || code[128]!=0xbefe0428u || code[129]!=0x811c811cu ||
                code[134]!=0xbf82ffccu || code[136]!=0x812f812fu || code[140]!=0xbf82ffbfu ||
                code[141]!=0x812c812cu || code[142]!=0xbf0a862cu || code[143]!=0xbf85ffa1u) return false;
        }
        unsigned loop=0;
        const U end = U(code.size()) - 1u;
        for(U pc=2;pc<end;){
            if (ext_) {
                switch(pc){
                    case 38: Emit("for(uint face=0u;face<6u;face++){ s[48]=face;"); ++loop; break;
                    case 63: Emit("for(uint y=0u;y<p[72];y++){"); ++loop; pc=65; continue;
                    case 69: Emit("for(uint x=0u;x<p[72];x++){"); ++loop; pc=71; continue;
                    case 83: if(!hasMask)return false; Emit("if(mask){"); ++loop; pc=85; continue;
                    case 98: Emit("}"); pc=99; continue;
                    case 104: if(!hasMask)return false; Emit("if(mask){"); ++loop; pc=106; continue;
                    case 126: Emit("}"); pc=127; continue;
                    case 165: if(!hasMask)return false; Emit("if(mask){"); ++loop; pc=167; continue;
                    case 171: Emit("if(mask){"); ++loop; pc=172; continue;
                    case 177: Emit("}}"); pc=178; continue;
                    case 182: Emit("}"); pc=183; continue;
                    case 187: Emit("}"); pc=188; continue;
                    case 188: Emit("}"); pc=191; continue;
                    case 191: if(loop!=7 || samples!=2)return false; Reduce(); pc=261; continue;
                    default: break;
                }
            } else {
                switch(pc){
                    case 49: Emit("for(uint face=0u;face<6u;face++){ s[44]=face;"); ++loop; break;
                    case 76: Emit("for(uint y=0u;y<p[72];y++){"); ++loop;pc=78;continue;
                    case 83: Emit("for(uint x=0u;x<p[72];x++){"); ++loop;pc=85;continue;
                    case 116: if(!hasMask)return false;Emit("if(mask){"); ++loop;pc=118;continue;
                    case 122: Emit("if(mask){"); ++loop;pc=123;continue;
                    case 128: Emit("}}"); pc=129;continue;
                    case 134: Emit("}");pc=135;continue;
                    case 140: Emit("}");pc=141;continue;
                    case 141: Emit("}");pc=144;continue;
                    case 144: if(loop!=5 || samples!=2)return false;Reduce();pc=214;continue;
                    default:break;
                }
            }
            const auto i=direct::Decode(code,pc);
            if(!i || !Instruction(*i)){
                error="Direct cube projection rejected word "+std::to_string(pc);
                return false;
            }
            pc+=i->words;
        }
        return slices==60 && stores==4;
    }
    Text SourceText() const {
        Text src="#include <metal_stdlib>\nusing namespace metal;\n";
        src+=direct::VectorHelpers();
        src+=R"MSL(
kernel void armgt_direct_cube_projection(
  uint3 lid [[thread_position_in_threadgroup]],
  uint3 group [[threadgroup_position_in_grid]],
  const device uint* flat [[buffer(0)]], device uint* result [[buffer(1)]],
  texture2d_array<float, access::sample> sky [[texture(0)]])MSL";
        if (!depthNull_) {
            src += depth2d_ ? ",\n  texture2d<float, access::sample> depth [[texture(1)]]"
                            : ",\n  texture2d_array<float, access::sample> depth [[texture(1)]]";
        }
        src+=R"MSL() {
    if(any(group != uint3(0)))return;
    const device uint *p=flat+32;
    if(!p[72] || p[72]>16u)return;
    constexpr sampler point(coord::normalized,address::clamp_to_edge,filter::nearest,mip_filter::nearest);
    uint v[48]={},s[108]={};
    v[0]=lid.x; v[1]=lid.y; v[2]=lid.z;
    bool mask=false, mask24=false;
)MSL";
        return src+body+"}\n";
    }
};

inline std::optional<MetalVerifiedComputeProgram> Compile(
    const MetalGuestComputeDispatch& d, const MetalGuestShader& shader,
    MetalTessellationMslStage& msl, const MetalShaderInputReader& read, bool liverpool, Text& error) {
    const bool ext = shader.code.size()==954;
    std::array<U,words> snapshot{};
    BindInfo info{};
    if (!read || !Supports(d)) {
        error="Direct compute cannot prove cube projection";
        return {};
    }
    if(!Bind(d.user_data,snapshot,read,liverpool,nullptr,ext,&info)){
        error="cube_proj fail st="+std::to_string(info.step)+
              " sd="+std::to_string((snapshot[2]&0x3fffu)+1)+
              " l="+std::to_string((snapshot[3]>>16)&15u)+
              " p="+std::to_string((snapshot[3]>>25)&1u)+
              " d="+std::to_string((snapshot[table+2]&0x3fffu)+1)+
              " dt="+std::to_string(info.depthType)+
              " df="+std::to_string((snapshot[table+1]>>20)&63u)+"/"+std::to_string((snapshot[table+1]>>26)&15u)+
              " c="+std::to_string(snapshot[10])+
              " lv="+std::to_string(snapshot[params+73])+
              " tp="+std::to_string(snapshot[params+72]);
        return {};
    }
    Projection kernel;
    if (!kernel.Lower(shader.code,error,info.depth2d,info.depthNull)) {
        if(error.empty())error="Direct compute cannot prove cube projection";
        return {};
    }
    MetalVerifiedComputeProgram out{};
    out.workgroup_size=d.workgroup_size;
    out.pgm_rsrc1=d.pgm_rsrc1;
    out.pgm_rsrc2=d.pgm_rsrc2;
    auto& program=out.stage.program;
    program.gcn=shader.code;
    program.resources1=d.pgm_rsrc1;
    program.resources2=d.pgm_rsrc2;
    program.orb_hash=shader.hash;
    msl.shader.entry_point="armgt_direct_cube_projection";
    msl.shader.source=kernel.SourceText();
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    msl.resources.push_back({Resource::StorageBuffer,0,1,1,{},1,false,true,true});
    out.stage.buffers.push_back({0,1,output,64,0x18027204u,{},{},true});
    msl.resources.push_back({Resource::Texture,0,16,0,{},1});
    out.stage.images.push_back({0,16,radiance,cube_copy::kFormat,kind,{}});
    if (!info.depthNull) {
        msl.resources.push_back({Resource::Texture,0,17,1,{},1});
        out.stage.images.push_back({0,17,table,info.depthFmt,
            info.depth2d ? MetalGuestTextureType::Texture2D : kind,{}});
    }
    auto& srt=out.stage.srt.emplace();
    srt.flat_buffer=MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count=words;
    const bool expect2d = info.depth2d, expectNull = info.depthNull;
    const auto expectFmt = info.depthFmt;
    const auto refresh=[liverpool,ext,expect2d,expectNull,expectFmt](const MetalShaderInputMemory& mem,Registers regs,std::span<U> flat){
        BindInfo cur{};
        return Bind(regs,flat,[&](auto a,auto bytes){return mem.Read(a,bytes);},liverpool,&mem.map,ext,&cur) &&
               cur.depth2d==expect2d && cur.depthNull==expectNull && cur.depthFmt==expectFmt;
    };
    srt.refresh=[refresh](const auto& mem,auto regs,auto flat,auto& err) {
        if (refresh(mem,regs,flat)) return true;
        err="Direct cube projection input changed";
        return false;
    };
    program.matches_specialization=[refresh](const auto& mem,const auto& prog) {
        std::array<U,words> flat{};
        return refresh(mem,prog.UserData(),flat);
    };
    return out;
}
} // namespace armgt::metal::cube_projection

