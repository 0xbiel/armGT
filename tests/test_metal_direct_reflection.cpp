#include "metal_direct_reflection.h"
#include "metal_direct_atlas_fixture.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace {
using namespace armgt;
using U = std::uint32_t;
using K = direct::ReflectionKernel;

// Synthetic dispatch: padded surface lighting ABI, uniform face records,
// generated GCN arithmetic and paired stores. No captured shader payload.
struct Fixture {
    std::array<U,K::words> flat{};
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader shader{};
    std::size_t face_offset{}, row_offset{}, store_offset{}, channel_offset{};

    explicit Fixture(U side) {
        dispatch.shader_address = 0x10000;
        dispatch.pgm_rsrc1 = 0x2c024d;
        dispatch.pgm_rsrc2 = 0xb9c;
        dispatch.workgroup_size = {8,8,1};
        dispatch.group_count = {side/8,side/8,6};
        dispatch.user_data = {K::params*4,16<<16,78,0x20077fac,0x10,0xfff000,0xa500000,0,
                              K::images*4,0,K::samplers*4,0,K::targets*4,0};
        flat[K::params+300] = flat[K::params+301] = side;
        flat[K::params+302] = 6;
        auto desc = [&](U offset,U data,U shape,U extent,U pitch,U layers) {
            flat[offset] = (0x100u+offset)<<12;
            flat[offset+1] = data;
            flat[offset+2] = 0x70000000u|extent;
            flat[offset+3] = shape;
            flat[offset+4] = pitch;
            flat[offset+5] = layers;
        };
        for (U i=0; i<15; ++i) {
            U at = K::images + 8*i;
            if (i<2) desc(at,0x100000,0xb4800000,0,0x1fe000,0xa000);
            else if (i==2) desc(at,0x200000,0x94600924,0x1fc0ff,0x1fe000,0);
            else if (i==3) desc(at,0x100000,0x94800249,0,0x1fe000,0);
            else if (i<7) desc(at,0x1c700000,0xa530032e,0x3c027,0x4e027,0);
            else if (i<11) desc(at,0x1c600000,0xd4d003ac,0xfc03f,0x7e001,0x2000);
            else if (i==11) desc(at,0x10100000,0xd4d00004,0xfc03f,0x7e001,0x2000);
            else if (i<14) desc(at,0x10400000,0x94d00004,0xfc03f,0x7e000,0);
            else desc(at,0x1c600000,0x94d003ac,0xfc03f,0x7e000,0);
        }
        const U extent = (side-1) | ((side-1)<<14);
        desc(K::targets,0xdc700040,0xb2d0032e|((side==64 ? 6u:7u)<<16),extent,(side-1)<<13,0xa000);
        desc(K::targets+8,0xdc400040,0xb0000924,extent,0x1fe000,0xa000);
        const std::array<U,8> samplers{0,0xfff000,0x5000000,0,0x90,0xfff000,0x2500000,0};
        std::ranges::copy(samplers,flat.begin()+K::samplers);

        auto& c = shader.code;
        const auto add = [&](U word) { c.push_back(word); };
        const auto sop2 = [&](U op,U dst,U x,U y) {add(0x80000000u|(op<<23)|(dst<<16)|(y<<8)|x);};
        auto literal = [&](U dst,U value){add(0xbe8003ffu|(dst<<16));add(value);};
        auto image = [&](U op,U t,U sampler,bool array) {
            add(0xc0c80900u|(8*t));
            add(0xf0000100u|(op<<18)|(array?0x4000u:0u)|(op==47?0x30000u:0u));
            add((sampler/4<<21)|0x40c00u);
        };
        for (U j=0;j<2;++j) {
            sop2(30,24+j,14+j,131);
            add(0xd2ba0004+j);add((256+j)<<18|128<<9|(24+j));
        }
        add(0xc28e00ff);add(300);
        face_offset=c.size();sop2(2,56,31,16);
        add(0x7e000280);add(0x7e020280);add(0x7e040280);add(0x7e060280);
        add(0x7e220500);add(0x7e240500);
        for (U off:{496u,592u,688u,784u}) {
            sop2(38,20,56,off==784?192:144);
            sop2(2,20,20,255);row_offset=c.size();add(off);
            add((off==784 ? 0xc3100000u:0xc2900000u)|20u);
        }
        for(U j=0;j<4;++j)literal(48+j,K::shadow[j]);
        image(47,2,48,false);image(47,3,48,false);
        for (U j=0;j<4;++j)literal(52+j,K::inline_samplers[1][j]);
        for (U j=0;j<4;++j)literal(60+j,K::inline_samplers[2][j]);
        add(0xc0900b00);add(0xc0920b04);
        image(39,0,32,true);image(36,1,60,true);image(39,4,52,false);
        for (U i=5;i<7;++i) image(39,i,36,false);
        for (U i=7;i<14;++i) image(0,i,0,i<12);
        image(39,14,4,false);
        add(0x7e0c0238);
        for (U j:{0u,8u}) {
            add(0xc0c00d00u|(j<<15)|j);
            sop2(39,106,4+j,255);add(13<<16);
            sop2(38,106,106,134);sop2(2,106,106,133);
            sop2(14,107,255,106);add(8191);
            sop2(14,106,4+j,255);add(0xffffe000u);
            sop2(16,4+j,107,106);sop2(14,106,3+j,255);add(0x0fffffffu);
            sop2(16,3+j,255,106);channel_offset=c.size();add(0xd0000000u);
            store_offset=c.size();add(j ? 0xf0204100 : 0xf0204f00);add((j/4<<16)|4u);
        }
        c.resize(K::code_words-1,0xbf800000u);add(0xbf810000u);
    }

    bool Read(std::uint64_t address,std::span<std::byte> dst) const {
        if (address>=sizeof(flat) || dst.size()>sizeof(flat)-address) return false;
        std::memcpy(dst.data(),reinterpret_cast<const std::byte*>(flat.data())+address,dst.size());
        return true;
    }
};

void CheckPages() {
    using metal::reflection::ShadowPages;
    constexpr unsigned page = 65536;
    constexpr GuestMemoryRange image{0x1000000,1568*page};
    const GuestMemoryRange resident[] = {{image.address+31*page,page*2},{image.address+1567*page,page}};
    std::array<U,K::words> flat{};
    ARMGT_CHECK(ShadowPages(flat,7168,image,resident));
    ARMGT_CHECK(flat[K::mask]==28 && flat[K::mask+1]==0x80000000u && flat[K::mask+2]==1u);
    ARMGT_CHECK(flat[K::mask+49]==0x80000000u);
    constexpr U b=K::ShadowMask(3);
    ARMGT_CHECK(!ShadowPages(flat,5376,image,resident,1));
    ARMGT_CHECK(!ShadowPages(flat,5376,image,resident,4));
    ARMGT_CHECK(ShadowPages(flat,5376,image,{resident,1},3));
    ARMGT_CHECK(flat[b]==21 && flat[b+1]==0x80000000u && flat[b+2]==1u && flat[b+49]==0u);
    ARMGT_CHECK(ShadowPages(flat,5376,image,{},3));
    ARMGT_CHECK(flat[b+1]==0 && flat[b+2]==0 && flat[K::mask+49]==0x80000000u);
    ARMGT_CHECK(flat[K::mask]==28 && flat[K::mask+2]==1u);
    flat[b]=0;
    ARMGT_CHECK(ShadowPages(flat,7168,image,{}));
    ARMGT_CHECK(std::ranges::all_of(std::span(flat).subspan(K::mask+1),[](U n){return n==0;}));
    ARMGT_CHECK(!ShadowPages(flat,7167,image,{}));
    for (const auto side : {12288u,16384u}) {
        const unsigned count = (side/256)*(side/128);
        const GuestMemoryRange full{image.address,count*page};
        const GuestMemoryRange last{image.address+(count-1)*page,page};
        ARMGT_CHECK(ShadowPages(flat,side,full,{&last,1}));
        ARMGT_CHECK(flat[K::mask]==side/256 && flat[K::mask+count/32]==0x80000000u);
        ARMGT_CHECK(ShadowPages(flat,side,full,{}));
        ARMGT_CHECK(flat[K::mask+count/32]==0u);
    }
    ARMGT_CHECK(!ShadowPages(flat,16384,{image.address,8193*page},{}));
    for (const auto invalid : {GuestMemoryRange{image.address+1,page},
                               GuestMemoryRange{image.address,page-1},
                               GuestMemoryRange{image.address-page,page},
                               GuestMemoryRange{image.address+image.size,page}})
        ARMGT_CHECK(!ShadowPages(flat,7168,image,{&invalid,1}));
}

void Check(U side, U count) {
    Fixture f(side);
    MetalTessellationMslStage msl;
    std::string error;
    auto compile=[&](bool enabled=true) {
        return CompileMetalDirectCompute(f.dispatch,f.shader,msl,error,[&](auto a,auto b){return f.Read(a,b);},
                                         false,{.sky=enabled});
    };
    ARMGT_CHECK(!compile(false));
    auto ok=compile();
    if (!ok) std::fprintf(stderr,"%s\n",error.c_str());
    ARMGT_CHECK(ok && ok->stage.images.size()==17 && ok->stage.samplers.size()==5);
    ARMGT_CHECK(ok->stage.images.front().writable && ok->stage.images[1].writable);
    ARMGT_CHECK(ok->stage.images[1].format==MetalGuestTextureFormat::R32Float);
    auto reject=[&](U& word,U value) {
        const auto old=std::exchange(word,value);
        ARMGT_CHECK(!compile());
        word=old;
    };
    reject(f.flat[K::params+300],side+1);
    reject(f.flat[K::params+303],1);
    reject(f.flat[K::targets+8],f.flat[K::targets]);
    reject(f.flat[K::images+56],f.flat[K::targets]);
    reject(f.flat[K::images+8*11+1],0x100000);
    reject(f.flat[K::samplers],0x8000);
    reject(f.shader.code[f.face_offset],0x81380f1fu);
    reject(f.shader.code[f.row_offset],785);
    reject(f.shader.code[f.store_offset+1],0x20005);
    reject(f.shader.code[f.channel_offset],0x90000000);
    reject(f.dispatch.group_count[2],5);
    ARMGT_CHECK(compile());

    for (U n=0;n<2;++n) {
        U* const d=f.flat.data()+K::images+8*n;
        const U width=n ? 32 : side;
        d[0]=0x1000000u + n*0x100000u;
        d[1]=0xdc700040u;
        d[2]=0x70000000u|(width-1)|((width-1)<<14);
        d[3]=n ? 0xb0d0032eu : (side==64 ? 0xb2d6032eu : 0xb2d7032eu);
        d[4]=(count-1)|((width-1)<<13);
        d[5]=(count*6u-1u)<<13;
    }
    ok=compile();
    ARMGT_CHECK(ok && ok->stage.images[2].format==MetalGuestTextureFormat::Rg11b10Float);
    ARMGT_CHECK(ok->stage.images[3].format==MetalGuestTextureFormat::Rg11b10Float);
    reject(f.flat[K::images+5],(count*6u-2u)<<13);
    reject(f.flat[K::images+3],0xb2d603acu);
    reject(f.flat[K::images+8+4],0x3e006u);
    reject(f.flat[K::images+8+3],0xb2d0032eu);

    constexpr U plane=K::images+10*8;
    f.flat[plane+1]=0x1c600000u;
    f.flat[plane+2]=0x701fc07fu;
    f.flat[plane+3]=0x94d003acu;
    f.flat[plane+4]=0xfe000u;
    f.flat[plane+5]=0;
    ARMGT_CHECK(compile());
    reject(f.flat[plane+5],1);
    reject(f.flat[plane+4],0xfe001u);
    reject(f.flat[plane+3],0x94d0032eu);

    // Two simultaneously active depth maps, each with its own pitch.
    constexpr U first=K::images+2*8, second=first+8;
    for (U n=0; n<2; ++n) {
        const U at=first+8*n, width=n ? 5376u : 4864u;
        f.flat[at]=0x4100000u+n*0x80000u;
        f.flat[at+1]=0x200000;
        f.flat[at+2]=0x70000000u|(width-1)|((width-1)<<14);
        f.flat[at+3]=0x94600924;
        f.flat[at+4]=(width-1)<<13;
    }
    ok=compile();
    ARMGT_CHECK(ok && ok->stage.images[4].format==MetalGuestTextureFormat::R16Unorm);
    ARMGT_CHECK(ok->stage.images[5].format==MetalGuestTextureFormat::R16Unorm);
    reject(f.flat[second+1],0x100000);
}
} // namespace
int main() {
    CheckPages();
    using metal::FindDirectReflectionAtlas;
    for (const auto& a : reflection_test::atlases) {
        const auto found=FindDirectReflectionAtlas(a.side,a.levels,a.cubes);
        ARMGT_CHECK(found && found->max_snapshot_bytes==a.max_snapshot_bytes);
        Check(a.side,a.cubes);
    }
    ARMGT_CHECK(!FindDirectReflectionAtlas(64,7,85));
    ARMGT_CHECK(FindDirectReflectionAtlas(64,7,159));
    ARMGT_CHECK(FindDirectReflectionAtlas(64,7,170));
    ARMGT_CHECK(!FindDirectReflectionAtlas(64,7,342));
    ARMGT_CHECK(!FindDirectReflectionAtlas(128,8,85));
    ARMGT_CHECK(!FindDirectReflectionAtlas(128,8,171));
    ARMGT_CHECK(!FindDirectReflectionAtlas(128,7,137));
}
