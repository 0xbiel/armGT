#include "metal_direct_link.h"
#include "metal_direct_geometry_probe.h"
#include <fstream>
#include "metal_direct_state.h"
#include "metal_direct_eqaa.h"
#include "armgt/direct/air.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_msl_source.hpp"
#include "triangle_fixture.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {
using namespace armgt;
using namespace armgt::metal;
using namespace armgt::direct::tests;
using U=std::uint32_t;
constexpr auto kBase=std::uint64_t{0x7201000000ull};
constexpr auto kFetch=kBase+0x100;
constexpr U end=0xbf810000;
constexpr DirectLinkCaps caps{true,true,true,true};
using Stage=MetalGuestGraphicsStage;
int checks{};
#define CHECK(...) do { ++checks; if(!(__VA_ARGS__)){std::fprintf(stderr,"failed at line %d %s\n",__LINE__,#__VA_ARGS__);std::abort();} } while(0)
MetalGuestGraphicsProgram& Program(MetalGuestDraw& d,Stage s) {
    return d.state.programs[static_cast<unsigned>(s)];
}
MetalGuestDraw Basic() {
    MetalGuestDraw d{};
    auto& s=d.state;
    d.count=3;d.initiator=2;
    Program(d,Stage::Vs).words[0]=U(kBase>>8);
    Program(d,Stage::Ps).words[0]=U(kBase>>8)+4;
    s.primitive=4;
    s.color.info=s.shaders.color_info[0]=0x828;
    s.color_target_mask=s.shaders.color_shader_mask=15;
    s.shaders.color_control=0x00cc0010;
    s.color_export=9;
    return d;
}
constexpr U Export(U slot,U mask,U flags=0) {
    return (62u<<26)|(slot<<4)|mask|(flags<<10);
}
constexpr U Interp(U op,U attr,U channel,U src,U dst) {
    return (50u<<26)|(dst<<18)|(op<<16)|(attr<<10)|(channel<<8)|src;
}
void PatchLayout(GuestMemoryMap& map,const MetalShaderInputMemory& memory) {
    auto d=Basic();auto& s=d.state;s.primitive=9;s.stage_enable=0x45;
    auto& h=Program(d,Stage::Hs);auto& v=Program(d,Stage::Vs);
    constexpr auto addr=kBase+2048;
    for (U mode=0;mode<3;++mode) {
        const bool quad=!mode,grid=mode==1;
        s.ls_hs_config=quad?0x4440:grid?0x1100d:0xc814;
        h.words[3]=quad?0x14:0x1a;v.words[3]=16;
        Words hs(29),vs(6);hs[0]=vs[0]=0xbeeb03ff;
        if(quad){hs[2]=0xd2900006;hs[3]=0x02210101;hs[4]=0xc2058500;hs[28]=0xc2030502;
            vs[2]=0xc2040506;vs[3]=0xc2048503;vs[4]=0xc20d0501;}
        else {
            hs={0xbeeb03ff,0,0xd2ba0000,0x04010006,grid?0xc0880310u:0xc0880314u,
                0xbe940307,0xbe950308,0xbe960309,0xbe97030a,0xbf8c007f,0xe0042000,
                grid?0x80040300u:0x80040800u,grid?0xc2051500u:0xc2071500u,grid?0xc2031502u:0xc2051502u};
            hs.resize(29);vs={0xbeeb03ff,0,grid?0x087e02f2u:0x060c0300u,grid?0xc2040506u:0xc2280506u,
                grid?0xc2048503u:0xc2288503u,grid?0xc2030501u:0xc2290501u};
        }
        const std::array<U,4> desc{U(addr),U(addr>>32),28,0x2000c004};
        std::copy(desc.begin(),desc.end(),h.words.begin()+(quad?8:11));
        std::copy(desc.begin(),desc.end(),v.words.begin()+8);
        std::array<U,7> layout{quad?36u:24u,quad?36u:176u,quad?64u:grid?13u:20u,
            quad?0u:grid?4992u:3840u,~0u,~0u,quad?144u:grid?704u:528u};
        CHECK(map.WriteDirect(addr,layout.data(),28));
        const auto inspect=[&]{return InspectDirectPatchLayout(memory,s,hs,vs);};
        auto r=inspect();CHECK(r && r->local_stride==layout[0] && r->domain_stride==layout[1] &&
            r->patch_count==(s.ls_hs_config&255) && r->domain_base==layout[3] && r->patch_stride==layout[6]);
        auto name=std::string(std::getenv("TMPDIR")?std::getenv("TMPDIR"):"/tmp")+"/patch-layout.XXXXXX";
        CHECK(mkdtemp(name.data()));
        const std::filesystem::path dir{name};
        DirectPatchProbe probe(name.c_str());
        s.color_target_mask=0xff;
        Program(d,Stage::Ls).words[0]=U(kBase>>8)+1;
        h.words[0]=U(kBase>>8)+2;
        const auto stage = [&](std::uint64_t address) {
            return std::optional{MetalGuestShader{address==h.Address()?hs:vs,address-kBase}};
        };
        s.shaders.color_control=0xcc0010;
        s.color.info=s.shaders.color_info[0]=0x42718;
        s.ColorTarget(1).info=s.shaders.color_info[1]=0x40714;
        s.shaders.blend_control[0]=s.shaders.blend_control[1]=kDirectRgBlend;
        if (grid) map.MarkGpuWritten(addr+24,4);
        probe.Capture(d,stage,&memory);
        if (grid) {
            CHECK(!std::filesystem::exists(dir/"p1.layout"));
            map.ClearGpuWritten(addr+24,4);
        }
        s.shaders.blend_control[1]=0;
        probe.Capture(d,stage,&memory);
        CHECK(!std::filesystem::exists(dir/(grid?"p1.layout":"p1.retry.layout")));
        std::ifstream saved(dir/(grid?"p1.retry.layout":"p1.layout"));
        std::ifstream targets(dir/"p1.targets");
        std::string line;
        CHECK(std::getline(targets,line) && targets.peek()==EOF);
        CHECK(line=="control=cc0010 info0=42718 info1=40714 shader0=42718 shader1=40714 blend0=60010501 blend1=60010501");
        targets.close();
        CHECK(std::getline(saved,line) && saved.peek()==EOF);
        CHECK(line==(quad?"ls=36 ds=36 patch_count=64 ds_base=0 patch=144":
            grid?"ls=24 ds=176 patch_count=13 ds_base=4992 patch=704":
                 "ls=24 ds=176 patch_count=20 ds_base=3840 patch=528"));
        saved.close();CHECK(std::filesystem::remove_all(dir)==8);
        map.MarkGpuWritten(addr+24,4);CHECK(!inspect());map.ClearGpuWritten(addr+24,4);
        v.words[8]+=4;CHECK(!inspect());v.words[8]-=4;
        v.words[10]=27;CHECK(!inspect());v.words[10]=28;
        vs[3]^=1;CHECK(!inspect());vs[3]^=1;
        hs[quad?4:6]^=1;CHECK(!inspect());hs[quad?4:6]^=1;
        for(U i:{0,1,2,3,6}){layout[i]^=(i==2?512:1);CHECK(map.WriteDirect(addr,layout.data(),28));CHECK(!inspect());layout[i]^=(i==2?512:1);}
    }
}

// Two additional hull prologues use the same s[20:23] descriptor but
// load the layout fields into different SGPRs. The data below is synthetic.
void AlternatePatchLayouts(GuestMemoryMap& map,const MetalShaderInputMemory& memory) {
    auto d=Basic();auto& s=d.state;s.primitive=9;s.stage_enable=0x45;
    auto& h=Program(d,Stage::Hs);auto& v=Program(d,Stage::Vs);
    h.words[3]=0x1a;v.words[3]=0x10;
    constexpr auto addr=kBase+2048;
    const std::array<U,4> desc{U(addr),U(addr>>32),28,0x2000c004};
    std::copy(desc.begin(),desc.end(),h.words.begin()+11);
    std::copy(desc.begin(),desc.end(),v.words.begin()+8);
    for (bool wide : {false,true}) {
        s.ls_hs_config=wide?0x1120a:0x1080f;
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,wide?0xc0880314u:0xc0880310u,
                 0xbe940307,0xbe950308,0xbe960309,0xbe97030a};
        if (!wide) hs.insert(hs.end(),{0xbf8c007f,0xe0042000,0x80040300});
        hs.insert(hs.end(),{0xc2031500,0xc2051502});
        hs.resize(29);
        Words vs=wide?Words{0xbeeb03ff,0,0x08b402f2,0xc2040506,0xc2048503,0xc2020501}:
                      Words{0xbeeb03ff,0,0x088002f2,0xc22e0506,0xc22e8503,0xc22f0501};
        std::array<U,7> layout{wide?32u:24u,176,s.ls_hs_config&255,wide?5760u:2880u,0,0,704};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)));
        const auto inspect=[&]{return InspectDirectPatchLayout(memory,s,hs,vs);};
        auto result=inspect();
        CHECK(result && result->local_stride==layout[0] && result->domain_base==layout[3]);
        hs[wide?9:12]^=1;CHECK(!inspect());hs[wide?9:12]^=1;
        vs[5]^=1;CHECK(!inspect());vs[5]^=1;
        s.ls_hs_config^=1u<<14;CHECK(!inspect());s.ls_hs_config^=1u<<14;
        layout[0]=wide?24u:32u;
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !inspect());
    }
    // Monitoring may identify partial layouts. Dispatch requires every row and the factor mirrors.
    s.tess_config=0x4a;
    for (U config : {0x1100du,0x1120du,0x1130du,0x1140au,0x1140cu,0x4001140cu,0x1160au,0x1160bu,0x11809u}) {
        s.ls_hs_config=config;
        const bool narrow=config==0x1100d || config==0x1120d || config==0x1130d || config==0x1140c || config==0x4001140c || config==0x1160b;
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,0xc0880310};
        if (!narrow) hs.push_back(0xc0d801ac);
        hs.insert(hs.end(),{0xbe940307,0xbe950308,0xbe960309,0xbe97030a});
        if (narrow) hs.insert(hs.end(),{0xbf8c007f,0xe0042000,0x80040300});
        hs.insert(hs.end(),{0xc2051500,0xc2031502});
        hs.resize(29);
        Words vs=narrow?Words{0xbeeb03ff,0,0x087602f2,0xc2048506,0xc2040503,0xc2030501}:
            Words{0xbeeb03ff,0,0x06080300,0xc2040506,0xc2048503,0xc2030501};
        if (config==0x1100d) vs={0xbeeb03ff,0,0x087e02f2,0xc2040506,0xc2048503,0xc2030501};
        const U stride=narrow?24u:32u;
        std::array<U,7> layout{stride,176,config&255,((config>>8)&63)*(config&255)*stride,0,0,704};
        const auto inspect=[&]{return InspectDirectPatchLayout(memory,s,hs,vs);};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && inspect());
        CHECK(!ReadDirectQuadLayout(memory,s,hs,vs));
        const auto mesh=armgt::direct::IndexedMesh::Find(config).value();
        layout[1]=mesh.row_bytes;
        layout[6]=mesh.PatchBytes();
        layout[4]=96;
        layout[5]=mesh.InputBytes()+mesh.capacity*mesh.PatchBytes();
        const auto accepted=[&]{return ReadDirectQuadLayout(memory,s,hs,vs);};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && accepted());
        for (auto& field : layout) {
            field+=4;
            CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !accepted());
            field-=4;
        }
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && accepted());
        if (config == 0x1120d || config == 0x1140c || config == 0x1160b) {
            // Same patch dimensions, different HS register allocation and DS load order.
            auto short_hs=hs, short_vs=vs;
            short_hs.resize(1223);
            short_vs={0xbeeb03ff,0,0x087e02f2,0xc2040506,0xc2048503,0xc2030501};
            short_vs.resize(990);
            const auto short_ok=[&]{return ReadDirectQuadLayout(memory,s,short_hs,short_vs);};
            h.words[2]=0x2c030f;
            CHECK(short_ok() && !accepted());
            short_hs.resize(1244); CHECK(bool(short_ok())==(config==0x1140c));
            short_hs.resize(1223);
            short_vs[3]^=1; CHECK(!short_ok()); short_vs[3]^=1;
            short_hs[12]^=1; CHECK(!short_ok()); short_hs[12]^=1;
            h.words[2]=0x2c030e;
            CHECK(!short_ok() && accepted());
            h.words[2]=0;
        }
        if (config == 0x1140c || config == 0x4001140c) {
            hs[4] ^= 4; CHECK(inspect() && !accepted()); hs[4] ^= 4;
            hs[10] ^= 1; CHECK(!accepted()); hs[10] ^= 1;
            s.ls_hs_config ^= 1u<<29; CHECK(!accepted()); s.ls_hs_config ^= 1u<<29;
            CHECK(accepted());
        }
        hs[5]^=1;CHECK(!inspect());hs[5]^=1;
        vs[2]=0x089402f2;CHECK(!inspect());
        vs[5]=0xc2020501;
        CHECK(bool(inspect())==(config==0x11809));
        layout[0]=16;
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !inspect());
    }
    {
        s.ls_hs_config=0x1080f;
        h.words[2]=0x2c030d;
        v.words[2]=0x32c0318;
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,0xc0880310,0xbe940307,
                 0xbe950308,0xbe960309,0xbe97030a,0xbf8c007f,0xe0042000,0x80040300,0xc2031500,0xc2051502};
        Words vs{0xbeeb03ff,0,0x088002f2,0xc22e0506,0xc22e8503,0xc22f0501};
        hs.resize(1276); vs.resize(1039);
        std::array<U,7> layout{24,192,15,2880,96,14400,768};
        const auto ok=[&]{return bool(ReadDirectQuadLayout(memory,s,hs,vs));};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && ok());
        for (auto& word:layout) {
            word+=4; CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !ok()); word-=4;
        }
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && ok());
        for(auto* word:{&hs[12],&hs[13],&vs[2],&vs[5],&h.words[2],&v.words[2]}) {
            *word^=1; CHECK(!ok()); *word^=1;
        }
        hs.pop_back(); CHECK(!ok()); hs.push_back(0);
        vs.pop_back(); CHECK(!ok()); vs.push_back(0);
        CHECK(ok());
    }
    // The two flagged 20-point captures match six table relocations
    // each. A neighboring unobserved configuration must remain ineligible.
    for (U cfg : {0xbf31140cu,0xc001140cu}) {
        s.ls_hs_config=cfg;
        h.words[2]=0x2c030e;
        v.words[2]=0x32c0313;
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,0xc0880310,0xbe940307,0xbe950308,
                 0xbe960309,0xbe97030a,0xbf8c007f,0xe0042000,0x80040300,0xc2051500,0xc2031502};
        Words vs{0xbeeb03ff,0,0x087602f2,0xc2048506,0xc2040503,0xc2030501};
        hs.resize(1229); vs.resize(979);
        constexpr std::array<U,7> layout{24,176,12,5760,96,14208,704};
        const auto ok=[&]{ return bool(ReadDirectQuadLayout(memory,s,hs,vs)); };
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && ok());
        s.ls_hs_config^=1<<24; CHECK(!ok()); s.ls_hs_config=cfg;
        h.words[2]^=1; CHECK(!ok()); h.words[2]^=1;
        vs.pop_back(); CHECK(!ok()); vs.push_back(0);
        hs.pop_back(); CHECK(!ok()); hs.push_back(0);
        CHECK(ok());
    }
    // Both 20-point variants below occupy 896 bytes but use incompatible
    // domain programs. The ordinary 20- and 24-point rows occupy only 832.
    struct Surface { U config, count, lane, ds_count, first, second, third, fourth, vs; };
    constexpr Surface profiles[]{
        {0x1120a,1256,13,1240,0x08b402f2,0xc2040506,0xc2048503,0xc2020501,0x32c031b},
        {0x1120a,1257,13,1240,0x08b402f2,0xc2040506,0xc2048503,0xc2020501,0x32c031b},
        {0x1120a,1257,23,1263,0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501,0x32c031a},
        {0x1140a,1257,23,1263,0x089c02f2,0xc22a0506,0xc22a8503,0xc22b0501,0x32c031a},
        {0x1140a,1264,17,982,0x06060300,0xc2120506,0xc2128503,0xc2130501,0x32c031c},
        {0x11809,1270,21,1231,0x08b002f2,0xc2040506,0xc2048503,0xc2020501,0x32c031a},
    };
    for (auto p : profiles) {
        s.ls_hs_config=p.config;
        h.words[2]=0x2c0311;
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,0xc0880314,0xbe940307,
                 0xbe950308,0xbe960309,0xbe97030a,0xc2031500,0xc2051502};
        hs.resize(p.count);
        hs[13]=0xd2900000 | p.lane;
        const U count=p.config & 255, base=((p.config >> 8) & 63)*count*32;
        std::array<U,7> layout{32,224,count,base,96,base+count*896,896};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)));
        for (auto q : profiles) {
            v.words[2]=q.vs;
            Words vs{0xbeeb03ff,0,q.first,q.second,q.third,q.fourth};
            vs.resize(q.ds_count);
            const auto accepted=[&]{return bool(ReadDirectQuadLayout(memory,s,hs,vs));};
            CHECK(accepted()==(p.first==q.first));
            if (p.first!=q.first) continue;
            for (auto* word : {&hs[13], &hs[4], &vs[2], &vs[5], &v.words[2], &h.words[2]}) {
                *word^=1; CHECK(!accepted()); *word^=1;
            }
            vs.pop_back(); CHECK(!accepted()); vs.push_back(0);
            hs.pop_back();
            // The two adjacent lengths of the 18-point lane 13 pair share the DS.
            CHECK(accepted()==(p.count==1257 && p.lane==13));
            hs.push_back(0);
            layout[1]=208;
            layout[5]=base+count*832;
            layout[6]=832;
            CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !accepted());
            layout={32,224,count,base,96,base+count*896,896};
            CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && accepted());
        }
    }
}

void IndexedLayouts(GuestMemoryMap& map, const MetalShaderInputMemory& memory) {
    constexpr auto addr = kBase + 2048;
    const std::array<U,4> desc{U(addr),U(addr>>32),28,0x2000c004};
    for (bool compact : {false,true}) {
        auto d = Basic();
        auto& s = d.state;
        s.primitive=9; s.stage_enable=0x45; s.tess_config=0x4a;
        s.ls_hs_config=compact?0x1120e:0x1140c;
        auto& h=Program(d,Stage::Hs); auto& v=Program(d,Stage::Vs);
        h.words[3]=0x1a; v.words[3]=compact?0x14:0x10;
        std::copy(desc.begin(),desc.end(),h.words.begin()+11);
        std::copy(desc.begin(),desc.end(),v.words.begin()+(compact?10:8));
        Words hs{0xbeeb03ff,0,0xd2ba0000,0x04010006,compact?0xc08a0318u:0xc0880314u};
        for(unsigned i=0;i<4;i++) hs.push_back((compact?0xbe900307u:0xbe940307u)+0x10001u*i);
        hs.resize(12);
        hs.push_back(compact?0xc2071100:0xc2051500);
        hs.push_back(compact?0xc2051102:0xc2031502);
        hs.resize(29);
        Words vs=compact?Words{0xbeeb03ff,0,0x084602f2,0xbe8c0406,0xbe8e0408,0xc2a40d03,0xbe8a0408,0xbe880406,0xc2030901}:
                         Words{0xbeeb03ff,0,0x087602f2,0xc2048506,0xc2040503,0xc2030501};
        std::array<U,7> layout{compact?16u:24u,176,s.ls_hs_config&255,4032,0,0,704};
        const auto inspect=[&]{return InspectDirectPatchLayout(memory,s,hs,vs);};
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)));
        auto r=inspect(); CHECK(r && r->local_stride==layout[0]);
        CHECK(!ReadDirectQuadLayout(memory,s,hs,vs)); // wrong output and mirror stride
        if (compact) {
            layout={16,160,14,4032,112,12992,640};
            CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && ReadDirectQuadLayout(memory,s,hs,vs));
            for (auto k : {1,3,4,5,6}) {
                layout[k]+=4;
                CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !ReadDirectQuadLayout(memory,s,hs,vs));
                layout[k]-=4;
            }
            CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)));
        }
        if (!compact) {
            hs[4]=0xc0880310; CHECK(inspect());
            s.ls_hs_config=0x1130d; CHECK(inspect());
            hs[4]=0xc0880314; CHECK(!inspect());
            s.ls_hs_config=0x1140c;
        }
        vs.back()^=1;CHECK(!inspect());vs.back()^=1;
        hs[7]^=1;CHECK(!inspect());hs[7]^=1;
        hs[13]^=1;CHECK(!inspect());hs[13]^=1;
        v.words[3]-=2;CHECK(!inspect());v.words[3]+=2;
        layout[0]^=8;
        CHECK(map.WriteDirect(addr,layout.data(),sizeof(layout)) && !inspect());
    }
}

void LocalFetch(GuestMemoryMap& map, const MetalShaderInputMemory& memory) {
    auto d = Basic();
    d.state.primitive = 9;
    d.state.stage_enable = 0x45;
    d.state.color_target_mask = 0xff;
    auto& ls = Program(d,Stage::Ls);
    ls.words[0] = U(kBase>>8);
    Program(d,Stage::Hs).words[0] = U(kBase>>8)+2;
    ls.words[3] = 0xf08;
    ls.words[4] = U(kFetch);
    ls.words[5] = U(kFetch>>32);
    Words local{0xbeeb03ffu,12,0xbe802100u,end};
    auto fetch = FetchWords();
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    const auto read = [&]{ return DirectLocalFetchCode(memory,d.state,local); };
    CHECK(read()==fetch);
    map.MarkGpuWritten(kFetch+4,4);
    CHECK(read().empty());
    map.ClearGpuWritten(kFetch+4,4);
    local[2] ^= 1;
    CHECK(read().empty());
    local[2] ^= 1;
    ++ls.words[4];
    CHECK(read().empty());
    --ls.words[4];
    const MetalShaderInputMemory deny(map,[](std::uint64_t,std::span<std::byte>){return false;});
    CHECK(DirectLocalFetchCode(deny,d.state,local).empty());
    auto name = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp")+"/patch-fetch.XXXXXX";
    CHECK(mkdtemp(name.data()));
    const std::filesystem::path dir{name};
    DirectPatchProbe probe(name.c_str());
    U profile = 1;
    const auto stage = [&](std::uint64_t) { return std::optional{MetalGuestShader{local,profile}}; };
    probe.Capture(d,stage,&memory);
    std::ifstream saved(dir/"p1.fetch",std::ios::binary);
    Words captured(fetch.size());
    CHECK(saved.read(reinterpret_cast<char*>(captured.data()),captured.size()*4));
    CHECK(saved.peek()==EOF && captured==fetch);
    saved.close();
    fetch.back() ^= 1;
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    CHECK(read().empty());
    ++profile;
    probe.Capture(d,stage,&memory);
    CHECK(std::filesystem::exists(dir/"p2.ls") && !std::filesystem::exists(dir/"p2.fetch"));
    for (profile=3;profile<=4;++profile) probe.Capture(d,stage,&memory);
    profile=5;
    probe.Capture(d,stage,&memory);
    CHECK(!std::filesystem::exists(dir/"p5.ls"));
    profile=2;
    fetch.back() ^= 1;
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    probe.Capture(d,stage,&memory);
    CHECK(std::filesystem::file_size(dir/"p2.retry.fetch")==fetch.size()*4);
    CHECK(!std::filesystem::exists(dir/"p3.fetch"));
    CHECK(std::filesystem::remove_all(dir)==24);
    // Synthetic LS with a single SGPR quartet reused for three attributes.
    fetch={0xc0820300u,0xbf8c007fu,0xe00c2000u,0x80010400u,
           0xc0820304u,0xbf8c007fu,0xe0042000u,0x80010800u,
           0xc0820308u,0xbf8c007fu,0xe0082000u,0x80010c00u,0xbf8c0000u,0xbe802000u};
    const auto write=[&]{CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));};
    write();CHECK(read()==fetch);
    constexpr auto table = kBase + 0x300;
    ls.words[6] = U(table); ls.words[7] = U(table >> 32);
    Words descriptors;
    for (U i=0; i<3; ++i) descriptors.insert(descriptors.end(),
        {U(kBase), U(kBase>>32) | (16u<<16), 32u, 0x20077facu-i});
    CHECK(map.WriteDirect(table, descriptors.data(), descriptors.size()*4));
    Words controls;
    const auto inspect = [&]{return DirectLocalFetchCode(memory,d.state,local,&controls);};
    const auto three=fetch;
    fetch={0xc0820300u,0xbf8c007fu,0xe0082000u,0x80010400u,0xbf8c0000u,0xbe802000u};
    write();
    CHECK(inspect()==fetch && controls==Words{0x20077fac});
    map.MarkGpuWritten(table+12,4);
    CHECK(inspect()==fetch && controls.empty());
    map.ClearGpuWritten(table+12,4);
    fetch=three;
    write();
    CHECK(inspect()==fetch && controls==Words{0x20077fac,0x20077fab,0x20077faa});
    map.MarkGpuWritten(table+44,4);
    CHECK(inspect()==fetch && controls.empty());
    map.ClearGpuWritten(table+44,4);
    CHECK(inspect()==fetch && controls.size()==3);
    descriptors[11] |= 1u<<31;
    CHECK(map.WriteDirect(table, descriptors.data(), descriptors.size()*4));
    CHECK(inspect()==fetch && controls.empty());
    map.MarkGpuWritten(kFetch+48,4);CHECK(read().empty());map.ClearGpuWritten(kFetch+48,4);
    for(auto [i,bad]:std::array<std::pair<U,U>,6>{{{8,0xc0820304u},{9,0xbf8c0000u},
        {11,0x80010800u},{11,0x80020c00u},{12,0xbf8c007fu},{13,0xbe802002u}}}) {
        std::swap(fetch[i],bad);write();CHECK(read().empty());std::swap(fetch[i],bad);
    }
    write();CHECK(read()==fetch);
}
void Ordinary(const MetalShaderInputMemory& memory) {
    auto draw=Basic();std::string error;
    const Words vs{Export(12,15,2),0x03020100,end};
    const Words ps{Export(0,15,6),0x03020100,end};
    auto build=[&](const auto& d){return BuildDirectLink(memory,d,vs,ps,{},error);};
    const auto a=build(draw);
    CHECK(a && !a->io.triplet && !a->vertex_layer && !a->fetch_words);
    CHECK(MatchesDirectLink(*a,memory,draw));
    for(U mask : {0xffu,0xffffffffu}) {
        auto raw=draw;
        raw.state.color_target_mask=mask;
        const auto first=build(raw);
        CHECK(first && first->io.target_mask==15 && first->io.shader_mask==15);
        CHECK(MatchesDirectLink(*first,memory,raw));
        CHECK(!MatchesDirectLink(*first,memory,draw));
        CHECK(!MatchesDirectLink(*a,memory,raw));
        raw.state.color_export=0x49;
        CHECK(!build(raw));
        raw.state.color_export=9;
        raw.state.shaders.color_shader_mask=0x1f;
        CHECK(!build(raw));
        raw.state.shaders.color_shader_mask=15;
        raw.state.color_target_mask=mask&~1u;
        CHECK(!build(raw));
    }
    const MetalMslSource source{"struct main0_out {float4 p [[position]];};\nvertex main0_out main0(){}", "main0"};
    CHECK(VerifyDirectVertex(*a,source,error));
    for(U j=0;j<15;++j) {
        auto bad=draw;auto& s=bad.state;
        switch(j) {
        case 0:s.primitive=5;break;
        case 1:s.stage_enable=1;break;
        case 2:s.shaders.ps_input_addr=2;break;
        case 3:s.shaders.barycentric_control=3u<<16;break;
        case 4:s.color.info=0;break;
        case 5:s.color_target_mask=7;break;
        case 6:s.shaders.color_shader_mask=3;break;
        case 7:s.color_export=5;break;
        case 8:s.shaders.aa_config=1u<<20;break;
        case 9:Program(bad,Stage::Ps).words[3]=1;break;
        case 10:Program(bad,Stage::Ps).words[3]=0x8000;break;
        case 11:Program(bad,Stage::Ps).words[3]=17u<<1;break;
        case 12:s.shaders.z_export_format=1;break;
        case 13:s.color.attrib=1u<<12;break;
        case 14:s.shaders.num_interp=33;break;
        }
        CHECK(!build(bad));
        CHECK(!MatchesDirectLink(*a,memory,bad));
    }
    auto lds=draw;
    Program(lds,Stage::Ps).words[3]=3u<<8;
    const auto b=build(lds);CHECK(b && b->extra_lds_bytes==1536);
    CHECK(!MatchesDirectLink(*a,memory,lds));
    CHECK(!BuildDirectLink(memory,draw,Words{end},ps,caps,error));
    CHECK(!BuildDirectLink(memory,draw,vs,Words{end},caps,error));
    CHECK(!BuildDirectLink(memory,draw,Words{Export(12,15,2)},ps,caps,error));
    Words kill{0xbf840004u,0xbefe0480u,Export(0,0,6),0,end,Export(0,15,6),0x03020100,end};
    const auto discard=BuildDirectLink(memory,draw,vs,kill,caps,error);
    CHECK(discard && discard->io.null_exports_killed);
    kill[0]=0xbf840001u;
    CHECK(!BuildDirectLink(memory,draw,vs,kill,caps,error));
    kill[0]=0xbf840004u;kill[1]=0xbefe0481u;
    CHECK(!BuildDirectLink(memory,draw,vs,kill,caps,error));
    auto flat=draw;
    flat.state.shaders.num_interp=1;
    flat.state.shaders.ps_inputs[0]=0x400u;
    const auto provoking=build(flat);
    CHECK(provoking && MatchesDirectLink(*provoking,memory,flat));
    flat.state.polygon_control=1u<<19;
    CHECK(!build(flat) && !MatchesDirectLink(*provoking,memory,flat));
    auto pair=draw;
    pair.state.color_target_mask=pair.state.shaders.color_shader_mask=0x3f;
    pair.state.color_export=0x44;
    pair.state.additional_colors[0].info=0x714;
    pair.state.shaders.color_info[1]=0x714;
    const Words packed{Export(0,15,1),0x0100,Export(1,3,7),2,end};
    auto mr=BuildDirectLink(memory,pair,vs,packed,caps,error);
    CHECK(mr && mr->io.targets[1]==direct::IoTarget::Float);
    CHECK(mr->io.target_mask==0x3f && mr->io.spi_color_format==0x44);
    CHECK(!BuildDirectLink(memory,pair,vs,ps,caps,error));
    CHECK(!BuildDirectLink(memory,pair,vs,Words{Export(0,15,1),0x0100,Export(1,1,7),2,end},caps,error));
    auto wide=pair;
    wide.state.color_target_mask=0xff;
    const auto dual=BuildDirectLink(memory,wide,vs,packed,caps,error);
    CHECK(dual && dual->io.target_mask==0x3f && dual->io.shader_mask==0x3f);
    CHECK(dual->io.spi_color_format==0x44 && MatchesDirectLink(*dual,memory,wide));
    CHECK(!MatchesDirectLink(*dual,memory,pair));
    CHECK(!MatchesDirectLink(*mr,memory,wide));
    // The sky quad has no flat or triangle-gather inputs. Its four auto
    // indices still expand as a fan when the second attachment carries RG.
    auto sky=wide;
    sky.count=4;
    sky.state.primitive=5;
    sky.state.color.info=sky.state.shaders.color_info[0]=0x42718;
    sky.state.additional_colors[0].info=sky.state.shaders.color_info[1]=0x40714;
    sky.state.shaders.blend_control[0]=0x25040504;
    const auto fan=BuildDirectLink(memory,sky,vs,packed,caps,error);
    CHECK(fan && fan->io.target_mask==0x3f && fan->io.shader_mask==0x3f);
    CHECK(MatchesDirectLink(*fan,memory,sky));
    for (U k=0;k<8;++k) {
        auto wrong=sky;
        auto& state=wrong.state;
        switch (k) {
        case 0: wrong.count=3; break;
        case 1: state.primitive_restart=1; break;
        case 2: state.shaders.num_interp=1; state.shaders.ps_inputs[0]=0x400; break;
        case 3: state.instances=2; break;
        case 4: state.additional_colors[0].info=0x40718; break;
        case 5: state.shaders.color_shader_mask=0x7f; break;
        case 6: state.shaders.blend_control[1]=0x40000004; break;
        case 7: wrong.first_instance=1; break;
        }
        CHECK(!BuildDirectLink(memory,wrong,vs,packed,caps,error));
        CHECK(!MatchesDirectLink(*fan,memory,wrong));
    }
    // The fragment still exports both targets, but the draw disables MRT1.
    auto single=wide;
    single.state.color_target_mask=15;
    single.state.shaders.color_info[1]=single.state.additional_colors[0].info=0;
    const auto one=BuildDirectLink(memory,single,vs,packed,caps,error);
    CHECK(one && one->io.target_mask==15 && one->io.shader_mask==15);
    CHECK(one->io.spi_color_format==4 && one->io.targets[1]==direct::IoTarget::Absent);
    CHECK(MatchesDirectLink(*one,memory,single));
    CHECK(!MatchesDirectLink(*one,memory,wide));
    CHECK(!MatchesDirectLink(*dual,memory,single));
    auto narrow=single;
    narrow.state.color_export=4;
    narrow.state.shaders.color_shader_mask=15;
    CHECK(BuildDirectLink(memory,narrow,vs,packed,caps,error));
    CHECK(!MatchesDirectLink(*one,memory,narrow));
    single.state.shaders.blend_control[0]=(1u<<30)|15u;
    CHECK(!BuildDirectLink(memory,single,vs,packed,caps,error));
    CHECK(!MatchesDirectLink(*one,memory,single));
    for (U i=0;i<12;++i) {
        auto bad=wide;auto& s=bad.state;
        switch(i) {
        case 0:s.color_target_mask=0x1ff;break;
        case 1:s.shaders.color_shader_mask=0x1f;break;
        case 2:s.shaders.color_shader_mask=0xff;break;
        case 3:s.color_export=0x444;break;
        case 4:s.color_export=4;break;
        case 5:s.shaders.color_info[1]=s.ColorTarget(1).info=0x730;break;
        case 6:s.shaders.color_info[1]=s.ColorTarget(1).info=0xf14;break;
        case 7:s.shaders.color_info[1]=s.ColorTarget(1).info=0x14;break;
        case 8:s.shaders.blend_control[1]=(1u<<30)|4;break;
        case 9:s.shaders.blend_control[1]=(1u<<30)|(5<<8);break;
        case 10:s.shaders.color_info[1]^=1;break;
        case 11:s.shaders.color_control=0;break;
        }
        CHECK(!BuildDirectLink(memory,bad,vs,packed,caps,error));
        CHECK(!MatchesDirectLink(*dual,memory,bad));
    }
    pair.state.additional_colors[0].info=0;
    CHECK(!BuildDirectLink(memory,pair,vs,packed,caps,error));
}
void FragmentDepth(const MetalShaderInputMemory& memory) {
    auto d=Basic();
    auto& s=d.state;
    s.color_target_mask=0xff;
    s.shaders.color_shader_mask=0x3f;
    s.color_export=0x44;
    s.shaders.z_export_format=1;
    s.shaders.depth_shader_control=0x2061;
    s.shaders.color_info[0]=s.ColorTarget(0).info=0x42718;
    s.shaders.color_info[1]=s.ColorTarget(1).info=0x40714;
    const Words vs{Export(12,15,2),0x03020100,end};
    const Words ps{0x7e000280u,0x7e020281u,0x7e040282u,0x7e0602f0u,
                   Export(8,1,4),3,Export(1,3,1),2,Export(0,15,3),0x100,end};
    std::string error;
    auto opt=caps;
    opt.allow_depth_export=true;
    opt.allow_rg_zero_alpha=true;
    const auto build=[&](const auto& draw,const auto& code) {
        return BuildDirectLink(memory,draw,vs,code,opt,error);
    };
    CHECK(!BuildDirectLink(memory,d,vs,ps,caps,error));
    const auto link=build(d,ps);
    CHECK(link && link->io.z_export_format==1 && link->io.depth_shader_control==0x2061);
    auto early_draw=d;
    early_draw.state.shaders.depth_shader_control=0x2011;
    const auto early=build(early_draw,ps);
    CHECK(early && early->io.depth_shader_control==0x2011);
    CHECK(MatchesDirectLink(*early,memory,early_draw));
    CHECK(!MatchesDirectLink(*link,memory,early_draw) && !MatchesDirectLink(*early,memory,d));
    CHECK(MatchesDirectLink(*link,memory,d));
    auto stale=*link;
    stale.io.z_export_format=0;
    CHECK(!MatchesDirectLink(stale,memory,d));
    stale=*link;
    stale.io.depth_shader_control^=1;
    CHECK(!MatchesDirectLink(stale,memory,d));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && module.entries[0].outputs==3 && module.entries[0].writes_depth);
    for(U i=0;i<8;++i) {
        auto bad=d;
        auto& b=bad.state;
        switch(i) {
        case 0:b.shaders.z_export_format=0;break;
        case 1:b.shaders.z_export_format=2;break;
        case 2:b.shaders.depth_shader_control=0x4061;break;
        case 3:b.shaders.depth_shader_control=0x2060;break;
        case 4:b.color_target_mask=15;break;
        case 5:b.shaders.blend_control[0]=b.shaders.blend_control[1]=kDirectRgBlend;break;
        case 6:b.shaders.depth_shader_control|=1u<<8;break;
        case 7:b.color_export=0x49;break;
        }
        CHECK(!build(bad,ps) && !MatchesDirectLink(*link,memory,bad));
    }
    auto missing=ps;
    missing.erase(missing.begin()+4,missing.begin()+6);
    CHECK(!build(d,missing));
    auto gap=ps;
    gap.insert(gap.begin()+6,0x7e060280u);
    CHECK(!build(d,gap)); // changes depth VGPR after MRTZ
    auto kill=ps;
    kill.insert(kill.begin(),{0xbf068000u,0xbf84000bu});
    kill.insert(kill.end(),{0xbefe0480u,Export(8,0,6),0,end});
    CHECK(build(d,kill));
    kill[1]+=1;
    CHECK(!build(d,kill));
}
void DepthOnly(const MetalShaderInputMemory& memory) {
    auto d=Basic();
    auto& s=d.state;
    s.color_target_mask=0;
    s.color_export=4;
    s.color.info=s.shaders.color_info[0]=0;
    s.shaders.z_export_format=1;
    s.shaders.depth_shader_control=0x4051;
    const Words vs{Export(12,15,2),0x03020100,end};
    const Words ps{0x7e000280u,0x7e020281u,0x7e0402f0u,
                   Export(8,1,4),2,Export(0,15,3),0x100,end};
    std::string error;
    auto opt=caps;
    opt.allow_depth_only=true;
    const auto build=[&](const auto& draw,const auto& code) {
        return BuildDirectLink(memory,draw,vs,code,opt,error);
    };
    CHECK(!DirectColors(s));
    const auto colors=DirectColors(s,false,true);
    CHECK(colors && colors->DepthOnly() && !colors->Dual() && !colors->rg_zero_alpha);
    CHECK(colors->target==0 && colors->shader==15 && colors->exports==4);
    auto dual=caps;
    dual.allow_depth_export=true;
    CHECK(!BuildDirectLink(memory,d,vs,ps,dual,error));
    const auto link=build(d,ps);
    CHECK(link && !link->io.target_mask && link->io.targets[0]==direct::IoTarget::Absent);
    CHECK(MatchesDirectLink(*link,memory,d));
    auto stale=*link;
    stale.io.targets[0]=direct::IoTarget::Float;
    CHECK(!MatchesDirectLink(stale,memory,d));
    auto disabled=d;
    disabled.state.shaders.color_control=0;
    CHECK(build(disabled,ps));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && !module.entries[0].outputs && module.entries[0].writes_depth);
    CHECK(module.ir.find("air.render_target")==std::string::npos);
    for(U i=0;i<11;++i) {
        auto bad=d;
        auto& b=bad.state;
        switch(i) {
        case 0:b.shaders.z_export_format=0;break;
        case 1:b.shaders.depth_shader_control=0x2061;break;
        case 2:b.shaders.depth_shader_control|=1u<<12;break;
        case 3:b.color_target_mask=15;break;
        case 4:b.color_export=0;break;
        case 5:b.shaders.color_shader_mask=0;break;
        case 6:b.color.info=0x828;break;
        case 7:b.shaders.color_info[0]=0x828;break;
        case 8:b.shaders.color_control=2u<<4;break;
        case 9:Program(bad,Stage::Ps).words[0]=0;break;
        case 10:Program(bad,Stage::Vs).words[0]=0;break;
        }
        CHECK(!build(bad,ps) && !MatchesDirectLink(*link,memory,bad));
    }
    auto kill=ps;
    kill.insert(kill.begin(),{0xbf068000u,0xbf840008u});
    kill.insert(kill.end(),{0xbefe0480u,Export(8,0,6),0,end});
    CHECK(build(d,kill));
    kill[1]+=1;
    CHECK(!build(d,kill));
    CHECK(!build(d,Words{Export(0,15,7),0,end}));

    const Words fixed{0x7e000280u,Export(0,15,7),0,end};
    s.shaders.z_export_format=0;
    s.shaders.depth_shader_control=0x10;
    CHECK(!build(d,ps) && !MatchesDirectLink(*link,memory,d));
    CHECK(!BuildDirectLink(memory,d,vs,fixed,dual,error));
    const auto opaque=build(d,fixed);
    CHECK(opaque && !opaque->io.target_mask && !opaque->io.z_export_format);
    CHECK(MatchesDirectLink(*opaque,memory,d));
    auto masked=fixed;
    masked.insert(masked.begin(),{0xbf068000u,0xbf840004u});
    masked.insert(masked.end(),{0xbefe0480u,Export(0,0,7),0,end});
    CHECK(!build(d,masked));
    s.shaders.depth_shader_control=0x50;
    const auto cutout=build(d,masked);
    CHECK(cutout && MatchesDirectLink(*cutout,memory,d) && !MatchesDirectLink(*opaque,memory,d));
    masked[1]+=1;
    CHECK(!build(d,masked));
    for(U i=0;i<6;++i) {
        auto bad=d;
        auto& b=bad.state;
        switch(i) {
        case 0:b.shaders.depth_shader_control|=1;break;
        case 1:b.shaders.depth_shader_control|=1u<<7;break;
        case 2:b.color.info=0x828;break;
        case 3:b.shaders.color_info[0]=0x828;break;
        case 4:b.color_export=0;break;
        case 5:Program(bad,Stage::Ps).words[0]=0;break;
        }
        CHECK(!build(bad,fixed) && !MatchesDirectLink(*cutout,memory,bad));
    }
}
void SparseDepthTarget(const MetalShaderInputMemory& memory) {
    auto d=Basic();
    auto& s=d.state;
    auto& a=s.shaders;
    s.color_target_mask=0;
    s.color_export=4;
    s.color.info=a.color_info[0]=0x8824;
    s.color.attrib=0x14a;
    a.blend_control[0]=0x25010501;
    auto& z=s.depth;
    z.control_written=true;
    z.control=0x96;
    z.z_info=0x80604001;
    z.z_read_base=z.z_write_base=U(kBase>>8);
    z.size=31|(15u<<11);
    z.slice=511;
    auto opt=caps;
    opt.allow_depth_only=true;
    const Words vs{Export(12,15,2),0x03020100,end};
    const Words fixed{0x7e000280u,Export(0,15,7),0,end};
    const Words explicit_z{0x7e000280u,0x7e020281u,0x7e0402f0u,
                           Export(8,1,4),2,Export(0,15,3),0x100,end};
    std::string error;
    const auto* flag=std::getenv("ARMGT_DIRECT_SPARSE_DEPTH_TARGET");
    const bool enabled=flag && std::string_view(flag)=="1";
    for(U db:{0x10u,0x50u,0x4051u}) {
        a.depth_shader_control=db;
        a.z_export_format=db==0x4051;
        const auto& ps=a.z_export_format ? explicit_z : fixed;
        const auto build=[&](const auto& draw){return BuildDirectLink(memory,draw,vs,ps,opt,error);};
        CHECK(!DirectColors(s) && !BuildDirectLink(memory,d,vs,ps,caps,error));
        const auto colors=DirectColors(s,false,true);
        const auto link=build(d);
        if(!enabled) {
            CHECK(!colors && !link);
            continue;
        }
        CHECK(colors && colors->DepthOnly() && !colors->Outputs());
        CHECK(link && link->raster_samples==1 && !link->io.target_mask &&
              link->io.targets[0]==direct::IoTarget::Absent && MatchesDirectLink(*link,memory,d));
        direct::FragmentState state{};
        state.io=link->io;
        const auto module=direct::air::Build(ps,state);
        CHECK(module && !module.entries[0].outputs &&
              module.entries[0].writes_depth==bool(a.z_export_format) &&
              module.entries[0].raster_depth_only==!a.z_export_format);
        CHECK(module.ir.find("air.render_target")==std::string::npos);
        for(U i=0;i<16;++i) {
            auto bad=d;
            auto& b=bad.state;
            switch(i) {
            case 0:b.depth.control_written=false;break;
            case 1:b.depth.control&=~4u;break;
            case 2:b.depth.render_control|=1;break;
            case 3:b.depth.z_info=0xa0000003;break;
            case 4:b.depth.z_read_base=b.depth.z_write_base=0;break;
            case 5:++b.depth.z_write_base;break;
            case 6:++b.depth.z_read_base;++b.depth.z_write_base;break;
            case 7:b.depth.view=1u<<13;break;
            case 8:++b.depth.slice;break;
            case 9:b.color.info=b.shaders.color_info[0]=0x828;break;
            case 10:b.shaders.color_info[0]=0x828;break;
            case 11:b.color.view=1;break;
            case 12:b.shaders.blend_control[0]=0;break;
            case 13:b.shaders.aa_config=0x20c002;break;
            case 14:b.shaders.color_control=2u<<4;break;
            case 15:b.color.attrib=0;break;
            }
            CHECK(!DirectColors(b,false,true) && !build(bad) && !MatchesDirectLink(*link,memory,bad));
        }
        auto active=d;
        active.state.color_target_mask=15;
        CHECK(!MatchesDirectLink(*link,memory,active));
    }
}
void PackedRg(const MetalShaderInputMemory& memory) {
    auto d=Basic();
    auto& s=d.state;
    s.color_target_mask=0xff;
    s.shaders.color_shader_mask=0x3f;
    s.color_export=0x44;
    s.shaders.color_info[0]=s.ColorTarget(0).info=0x42718;
    s.shaders.color_info[1]=s.ColorTarget(1).info=0x40714;
    s.shaders.blend_control[0]=s.shaders.blend_control[1]=0x60010501;
    const Words vs{Export(12,15,2),0x03020100,end};
    const Words ps{0x7e000280,0x7e020281,0x7e040282,
                   Export(1,3,5),2,Export(0,15,3),0x100,end};
    std::string error;
    auto opt=caps;
    opt.allow_rg_zero_alpha=true;
    const auto build=[&](const auto& draw,const auto& code) {
        return BuildDirectLink(memory,draw,vs,code,opt,error);
    };
    CHECK(!DirectColors(s));
    CHECK(!BuildDirectLink(memory,d,vs,ps,caps,error));
    const auto link=build(d,ps);
    CHECK(link && link->rg_zero_alpha && link->io.target_mask==0x3f);
    CHECK(DirectPackedRgExports(ps) && MatchesDirectLink(*link,memory,d));
    auto stale=*link;
    stale.rg_zero_alpha=false;
    CHECK(!MatchesDirectLink(stale,memory,d));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && module.entries.size()==1 && module.entries[0].outputs==3);
    CHECK(module.ir.find("!\"air.render_target\", i32 1, i32 0, !\"air.arg_type_name\", !\"float4\"")!=std::string::npos);
    const auto start=module.ir.rfind("insertelement <4 x float> zeroinitializer");
    const auto stop=module.ir.find("insertvalue ",start);
    CHECK(start!=std::string::npos && stop!=std::string::npos);
    const auto rg=module.ir.substr(start,stop-start);
    CHECK(rg.find(", i32 0\n")!=std::string::npos && rg.find(", i32 1\n")!=std::string::npos);
    CHECK(rg.find(", i32 2\n")==std::string::npos && rg.find(", i32 3\n")==std::string::npos);
    for(U k=0;k<13;++k) {
        auto bad=d;
        auto& b=bad.state;
        switch(k) {
        case 0:b.shaders.blend_control[0]^=1;break;
        case 1:b.shaders.blend_control[1]^=1;break;
        case 2:b.shaders.blend_control[1]^=1u<<24;break;
        case 3:b.shaders.blend_control[1]^=1u<<29;break;
        case 4:b.shaders.blend_control[1]^=1u<<30;break;
        case 5:b.shaders.color_info[0]^=1;break;
        case 6:b.ColorTarget(0).info^=1;break;
        case 7:b.shaders.color_info[1]=b.ColorTarget(1).info^=1u<<11;break;
        case 8:b.shaders.color_control^=1u<<16;break;
        case 9:b.color_target_mask=0x3f;break;
        case 10:b.shaders.color_shader_mask=0xff;break;
        case 11:b.color_export=0x49;break;
        case 12:b.shaders.color_info[1]=b.ColorTarget(1).info^=1u<<16;break;
        }
        const auto fresh=build(bad,ps);
        CHECK(!fresh || !fresh->rg_zero_alpha);
        CHECK(!MatchesDirectLink(*link,memory,bad));
    }
    for(U k=0;k<8;++k) {
        auto bad=ps;
        switch(k) {
        case 0:bad[3]=Export(1,15,5);break; // explicit source alpha
        case 1:bad[3]=Export(1,3,4);break;
        case 2:bad[3]=Export(1,3,1);break;
        case 3:bad[5]=Export(0,3,3);break;
        case 4:bad[5]=Export(0,15,7);break;
        case 5:bad.insert(bad.begin()+5,{Export(1,3,5),2});break;
        case 6:bad.pop_back();break;
        case 7:bad.insert(bad.begin()+5,0xbf800000u);break;
        }
        CHECK(!DirectPackedRgExports(bad));
        CHECK(!build(d,bad));
    }
    auto invalid=ps;
    invalid.insert(invalid.end(),{Export(1,0,7),0,end});
    CHECK(!build(d,invalid));
}
void ReplayedEndpoints(const MetalShaderInputMemory& memory) {
    auto d=Basic();
    d.state.instances=1;
    auto& c=d.state.shaders;
    c.num_interp=1;
    c.ps_inputs[0]=3;
    c.ps_input_addr=c.ps_input_ena=2;
    auto native=caps;
    native.native_first_vertex=true;
    const Words vs{Export(35,15),0x03020100,Export(12,15,2),0x03020100,end};
    const Words ps{Interp(2,0,0,2,2),Interp(2,0,0,0,3),Interp(2,0,0,1,4),
                   Export(0,15,6),0x02040302,end};
    std::string error;
    CHECK(!BuildDirectLink(memory,d,vs,ps,caps,error));
    const auto link=BuildDirectLink(memory,d,vs,ps,native,error);
    CHECK(link && link->io.first_vertex_param==3 && link->io.replay_endpoints && !link->io.triplet);
    CHECK(MatchesDirectLink(*link,memory,d));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && module.entries.size()==1 && !module.entries[0].approximate);
    for(unsigned i=0;i<3;++i)
        CHECK(module.ir.find("extractelement <4 x float> %p31, i32 "+std::to_string(i))!=std::string::npos);
    auto mixed=ps;
    mixed[1]=Interp(2,0,1,0,3);
    CHECK(!BuildDirectLink(memory,d,vs,mixed,native,error));
    d.state.index_offset=6;
    CHECK(MatchesDirectLink(*link,memory,d));
    for(unsigned test=0;test<7;++test) {
        auto bad=d;
        switch(test) {
        case 0:bad.state.index_offset=1;break;
        case 1:bad.count=4;break;
        case 2:bad.indices.emplace();bad.initiator=0;break;
        case 3:bad.resolved_indirect=true;break;
        case 4:bad.state.instances=2;break;
        case 5:bad.state.polygon_control|=1u<<19;break;
        case 6:bad.state.primitive_restart=true;break;
        }
        CHECK(!BuildDirectLink(memory,bad,vs,ps,native,error));
        CHECK(!MatchesDirectLink(*link,memory,bad));
    }
}

void MixedP0(const MetalShaderInputMemory& memory) {
    auto draw=Basic();
    draw.state.instances=9;
    auto native=caps;
    native.native_first_vertex=true;
    auto& c=draw.state.shaders;
    c.num_interp=1;
    c.ps_inputs[0]=3;
    c.ps_input_addr=c.ps_input_ena=2;
    const Words vs{Export(35,15),0x03020100,Export(12,15,2),0x03020100,end};
    const Words ps{Interp(0,0,0,0,2),Interp(1,0,0,1,2),Interp(2,0,1,2,3),
                   Export(0,15,6),0x03020302,end};
    std::string error;
    CHECK(!BuildDirectLink(memory,draw,vs,ps,caps,error));
    const auto link=BuildDirectLink(memory,draw,vs,ps,native,error);
    CHECK(link && link->io.first_vertex_param==3 && !link->io.triplet && MatchesDirectLink(*link,memory,draw));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && module.entries.size()==1 && !module.entries[0].approximate);
    CHECK(module.ir.find(R"ir(!"user(locn3)", !"air.center", !"air.perspective")ir")!=std::string::npos);
    CHECK(module.ir.find(R"ir(!"user(locn31)", !"air.flat")ir")!=std::string::npos);
    CHECK(module.ir.find("extractelement <4 x float> %p31, i32 1")!=std::string::npos);
    CHECK(module.ir.find("extractelement <4 x float> %p3, i32 0")!=std::string::npos);
    for(U selector : {0u,1u}) {
        auto other=ps;
        other[2]=Interp(2,0,1,selector,3);
        CHECK(!BuildDirectLink(memory,draw,vs,other,native,error));
    }
    auto occupied=vs;
    occupied.insert(occupied.begin(),{Export(63,15),0x03020100});
    CHECK(!BuildDirectLink(memory,draw,occupied,ps,native,error));
    draw.state.polygon_control|=1u<<19;
    CHECK(!BuildDirectLink(memory,draw,vs,ps,native,error));
    CHECK(!MatchesDirectLink(*link,memory,draw));
}

void PassthroughP0(const MetalShaderInputMemory& memory) {
    auto draw=Basic();
    auto& c=draw.state.shaders;
    c.num_interp=2;
    c.ps_inputs[0]=3;
    c.ps_inputs[1]=0x425; // OFFSET[5] + FLAT_SHADE: PARAM5 holds all three vertices.
    c.ps_input_addr=c.ps_input_ena=2;
    const Words vs{Export(35,15),0x03020100,Export(37,15),0x03020100,Export(12,15,2),0x03020100,end};
    constexpr auto vin=Interp;
    const Words ps{vin(0,0,0,0,2),vin(1,0,0,1,2),
                   vin(2,1,3,2,3),vin(2,1,0,2,4),vin(2,1,2,2,5),
                   Export(0,15,6),0x05040302,end};
    std::string error;
    const auto build=[&](const auto& d,const Words& shader){
        return BuildDirectLink(memory,d,vs,shader,{true},error);
    };
    const auto link=build(draw,ps);
    CHECK(link && !link->io.triplet && !link->io.experimental_gradients);
    CHECK(MatchesDirectLink(*link,memory,draw));
    direct::FragmentState state{};
    state.io=link->io;
    const auto module=direct::air::Build(ps,state);
    CHECK(module && module.entries.size()==1 && !module.entries[0].approximate);
    CHECK(module.ir.find(R"ir(!"user(locn3)", !"air.center", !"air.perspective")ir")!=std::string::npos);
    CHECK(module.ir.find(R"ir(!"user(locn5)", !"air.flat")ir")!=std::string::npos);
    for(U channel : {3u,0u,2u})
        CHECK(module.ir.find("extractelement <4 x float> %p5, i32 "+std::to_string(channel))!=std::string::npos);
    CHECK(module.ir.find("air.dfd")==std::string::npos);
    const Words rgba{vin(2,1,0,2,2),vin(2,1,1,2,3),vin(2,1,2,2,4),vin(2,1,3,2,5),
                     Export(0,15,6),0x05040302,end};
    const auto full=build(draw,rgba);
    CHECK(full && MatchesDirectLink(*full,memory,draw));
    state.io=full->io;
    const auto four=direct::air::Build(rgba,state);
    CHECK(four && four.entries.size()==1 && !four.entries[0].approximate);
    CHECK(four.ir.find(R"ir(!"user(locn5)", !"air.flat")ir")!=std::string::npos);
    for(U channel=0;channel<4;++channel)
        CHECK(four.ir.find("extractelement <4 x float> %p5, i32 "+std::to_string(channel))!=std::string::npos);
    // Different PM4 controls must not reuse an equivalent lowered interface.
    auto flat=draw;
    flat.state.shaders.ps_inputs[1]=0x405;
    const auto ordinary=build(flat,ps);
    CHECK(ordinary && MatchesDirectLink(*ordinary,memory,flat));
    CHECK(!MatchesDirectLink(*link,memory,flat) && !MatchesDirectLink(*ordinary,memory,draw));
    auto stale=*link;
    stale.passthrough_p0=0;
    CHECK(!MatchesDirectLink(stale,memory,draw));
    stale=*link;
    stale.io.input_cntl[1]|=0x20;
    CHECK(!MatchesDirectLink(stale,memory,draw));
    auto unused=draw;
    unused.state.shaders.num_interp=3;
    unused.state.shaders.ps_inputs[2]=0x425;
    CHECK(!build(unused,ps));
    for(U i=0;i<5;++i) {
        auto bad=draw;
        switch(i) {
        case 0:bad.state.polygon_control|=1u<<19;break;
        case 1:bad.state.shaders.ps_inputs[1]=0x426;break; // no PARAM6
        case 2:bad.state.shaders.ps_inputs[1]=0x423;break; // conflicts with perspective
        case 3:bad.state.shaders.ps_inputs[1]|=1u<<13;break;
        case 4:bad.state.shaders.ps_inputs[1]|=1u<<17;break;
        }
        CHECK(!build(bad,ps) && !MatchesDirectLink(*link,memory,bad));
    }
    auto short_vs=vs;
    short_vs[2]=Export(37,7); // no PARAM5.w
    CHECK(!BuildDirectLink(memory,draw,short_vs,ps,caps,error));
    for(U sel : {0u,1u,3u,0x82u}) {
        auto bad=ps;
        bad[4]=vin(2,1,2,sel,5); // a later non-P0 selector invalidates the whole slot
        CHECK(!build(draw,bad));
    }
    auto pair=ps;
    pair[2]=vin(0,1,3,0,3);
    pair[3]=vin(1,1,3,1,3);
    CHECK(!build(draw,pair));
    // The top attribute bit and a second passthrough slot can coexist.
    auto two=draw;
    two.state.shaders.num_interp=32;
    two.state.shaders.ps_inputs[31]=0x40723;
    two.state.shaders.ps_input_addr=two.state.shaders.ps_input_ena=0;
    const Words both{vin(2,31,0,2,0),vin(2,1,2,2,1),Export(0,15,6),0x01000100,end};
    const auto top=build(two,both);
    CHECK(top && MatchesDirectLink(*top,memory,two));
    CHECK(top->passthrough_p0==((1u<<31)|(1u<<1)));
    two.state.shaders.ps_inputs[31]^=0x20;
    CHECK(!MatchesDirectLink(*top,memory,two));
}
void CenterOnlyUi(const MetalShaderInputMemory& memory) {
    const Words vs{Export(35,15),0x03020100,Export(12,15,2),0x03020100,end};
    const Words ps{Interp(0,0,0,0,4),Interp(1,0,0,1,4),
                   Export(0,15,7),0x0404,end};
    std::string error;
    const auto build=[&](const MetalGuestDraw& d){return BuildDirectLink(memory,d,vs,ps,caps,error);};
    const bool enabled=std::string_view(std::getenv("ARMGT_DIRECT_UI_CENTER"))=="1";
    for (U input : {2u,0x22u}) {
        auto d=Basic();
        auto& s=d.state;
        auto& a=s.shaders;
        s.color.info=a.color_info[0]=0x8824;
        s.color.attrib=0x14a;
        s.depth.control=0x7007e0;
        s.color_export=4;
        a.num_interp=1;a.ps_inputs[0]=3;
        a.blend_control[0]=0x61000504;
        a.depth_shader_control=0x50;
        a.ps_input_addr=a.ps_input_ena=input;
        const auto plain=build(d);
        CHECK(plain && plain->raster_samples==1);
        a.aa_config=0x20c002;
        const auto center=build(d);
        CHECK(bool(center)==enabled && MatchesDirectLink(*plain,memory,d)==enabled);
        if(!enabled)continue;
        CHECK(center->raster_samples==1 && MatchesDirectLink(*center,memory,d));
        auto offscreen=d;
        offscreen.state.color.info=offscreen.state.shaders.color_info[0]=0x9028;
        offscreen.state.color.attrib=0x1ce;
        offscreen.state.shaders.blend_control[0]=0x21000504;
        CHECK(bool(build(offscreen))==(input==2));
        for(U j=0;j<15;++j) {
            auto bad=d;auto& state=bad.state;auto& c=state.shaders;
            switch(j) {
            case 0:c.aa_config^=1;break;
            case 1:state.depth.z_info=4;break;
            case 2:state.depth.control|=2;break;
            case 3:state.depth.control|=1;break;
            case 4:state.color.attrib|=1u<<12;break;
            case 5:state.color.view=1;break;
            case 6:c.barycentric_control=1;break;
            case 7:c.ps_input_ena=c.ps_input_addr=1;break;
            case 8:c.ps_input_ena=c.ps_input_addr=0x2002;break;
            case 9:c.ps_input_ena=c.ps_input_addr=4;break;
            case 10:c.depth_shader_control^=1;break;
            case 11:c.z_export_format=1;break;
            case 12:c.blend_control[0]=0x65000504;break;
            case 13:state.color_target_mask=0xff;break;
            case 14:state.color.info=c.color_info[0]=0xf028;break;
            }
            CHECK(!build(bad) && !MatchesDirectLink(*center,memory,bad));
        }
    }
}
void SampleInputUi(const MetalShaderInputMemory& memory) {
    const bool enabled=std::string_view(std::getenv("ARMGT_DIRECT_UI_CENTER"))=="1";
    const Words vs{Export(32,15),0x03020100,Export(12,15,2),0x03020100,end};
    const Words ps{Interp(0,0,0,0,4),Interp(1,0,0,1,4),Export(0,15,7),0x0404,end};
    const Words raw{Export(0,15,7),0x0100,end};
    auto d=Basic();
    auto& s=d.state;auto& a=s.shaders;
    d.count=6;
    s.color.info=a.color_info[0]=0x9028;
    s.color.attrib=0x1ce;
    s.color_export=4;
    s.depth.control=0x7007e0;
    a.depth_shader_control=0x10;
    a.ps_input_addr=a.ps_input_ena=a.num_interp=1;
    a.blend_control[0]=0x21000504;
    std::string error;
    const auto build=[&](const MetalGuestDraw& draw){return BuildDirectLink(memory,draw,vs,ps,caps,error);};
    const auto plain=build(d);
    CHECK(plain && !plain->io.fused_interpolation_only);
    direct::FragmentState fragment{};
    fragment.io=plain->io;
    fragment.vgprs=8;
    fragment.sgprs=8;
    CHECK(direct::CompileFragment(raw,fragment) && direct::air::Build(raw,fragment));
    a.aa_config=0x20c002;
    const auto unwritten=DirectPassDemand(d);
    CHECK(!build(d) && !MatchesDirectLink(*plain,memory,d));
    s.scissor.mode_control_written=true;
    const auto ready=DirectPassDemand(d);
    CHECK(ready!=unwritten);
    for(U mode:{0u,2u}) {
        s.scissor.mode_control=mode;
        const auto link=build(d);
        CHECK(bool(link)==enabled && !MatchesDirectLink(*plain,memory,d));
        CHECK(DirectPassDemand(d)==ready);
        if(!enabled)continue;
        CHECK(link->raster_samples==1 && link->io.fused_interpolation_only &&
              MatchesDirectLink(*link,memory,d));
        fragment.io=link->io;
        CHECK(direct::CompileFragment(ps,fragment) && direct::air::Build(ps,fragment));
        CHECK(direct::CompileFragment(raw,fragment).failure==direct::Failure::Interface);
        CHECK(!direct::air::Build(raw,fragment));
        for(U j=0;j<20;++j) {
            auto bad=d;auto& state=bad.state;auto& c=state.shaders;
            switch(j) {
            case 0:state.scissor.mode_control|=1;break;
            case 1:state.scissor.mode_control_written=false;break;
            case 2:bad.count=3;break;
            case 3:bad.initiator=0;break;
            case 4:state.index_offset=1;break;
            case 5:state.scissor.mode_control|=4;break;
            case 6:state.color.attrib|=1u<<12;break;
            case 7:state.depth.z_info=4;break;
            case 8:state.depth.control|=2;break;
            case 9:c.ps_input_ena=c.ps_input_addr=0x2001;break;
            case 10:c.ps_inputs[0]=0x400;break;
            case 11:state.color.info=c.color_info[0]=0x40730;break;
            case 12:state.color_target_mask=0xff;break;
            case 13:state.instances=2;break;
            case 14:state.primitive=5;bad.count=4;break;
            case 15:bad.indices.emplace();break;
            case 16:bad.first_instance=1;break;
            case 17:c.blend_control[0]=0x61000504;break;
            case 18:c.aa_config^=1;break;
            case 19:bad.indirect_args_address=32;break;
            }
            if(j<6)CHECK(DirectPassDemand(bad)!=ready);
            CHECK(!build(bad) && !MatchesDirectLink(*link,memory,bad));
        }
    }
}
void AdditionalCenterUi(const MetalShaderInputMemory& memory) {
    const bool enabled=std::string_view(std::getenv("ARMGT_DIRECT_UI_CENTER"))=="1";
    const Words ps{Interp(0,0,0,0,4),Interp(1,0,0,1,4),Export(0,15,7),0x0404,end};
    struct Profile { U target,blend,db,inputs,attrs,vertices; };
    for(const auto& p:std::array{
            Profile{0x8824,0x61000401,0x50,0x22,4,4},
            Profile{0x8824,0x61000504,0x50,2,3,3},
            Profile{0x8824,0x61000504,0x50,2,3,6},
            Profile{0x8824,0x61000504,0x50,2,3,60},
            Profile{0x9028,0x21000504,0x10,2,1,4},
            Profile{0x40730,0x20010001,0x10,2,1,4},
            Profile{0x40730,0x21000504,0x10,2,1,4},
            Profile{0x40730,0x21000401,0x10,2,1,4},
            Profile{0x40730,0x25010504,0x10,2,1,4},
            Profile{0x40730,0x60010001,0x50,0x22,4,4},
            Profile{0x40730,0x65010504,0x50,2,3,3},
            Profile{0x40730,0x65010504,0x50,2,3,6},
            Profile{0x40730,0x65010504,0x50,2,4,60}}) {
        auto d=Basic();
        auto& s=d.state;auto& a=s.shaders;
        d.count=p.vertices;
        s.primitive=p.vertices==4?5:4;
        s.color.info=a.color_info[0]=p.target;
        s.color.attrib=p.target==0x8824?0x14a:0x1ce;
        s.depth.control=p.target==0x8824?0x2002e0:0x7007e0;
        const bool scanout_line=p.target==0x8824 && p.vertices!=4;
        if(scanout_line) {
            s.depth.control=0x7007c0;
            s.depth.control_written=s.scissor.mode_control_written=true;
            s.scissor.mode_control=3;
            Program(d,Stage::Vs).words[2]=0x32c0085;
            Program(d,Stage::Vs).words[3]=8;
            Program(d,Stage::Ps).words[2]=0x2c00c4;
            Program(d,Stage::Ps).words[3]=0x20;
        }
        s.color_export=4;
        a.depth_shader_control=p.db;
        a.num_interp=p.attrs;
        a.ps_input_addr=a.ps_input_ena=p.inputs;
        a.blend_control[0]=p.blend;
        Words vs;
        for(U i=0;i<p.attrs;++i) {
            a.ps_inputs[i]=i;
            vs.insert(vs.end(),{Export(32+i,15),0x03020100});
        }
        if(p.attrs>1) {
            a.vs_output_control=0x1240000;
            vs.insert(vs.end(),{Export(13,4),0x00020000});
        }
        vs.insert(vs.end(),{Export(12,15,2),0x03020100,end});
        std::string error;
        const auto build=[&](const MetalGuestDraw& draw){return BuildDirectLink(memory,draw,vs,ps,caps,error);};
        const auto plain=build(d);
        CHECK(plain && plain->raster_samples==1);
        a.aa_config=0x20c002;
        const auto center=build(d);
        CHECK(bool(center)==enabled && MatchesDirectLink(*plain,memory,d)==enabled);
        if(!enabled)continue;
        CHECK(center->raster_samples==1 && MatchesDirectLink(*center,memory,d));
        for(U j=0;j<(scanout_line?31u:24u);++j) {
            auto bad=d;auto& state=bad.state;auto& c=state.shaders;
            switch(j) {
            case 0:c.aa_config^=1;break;
            case 1:state.depth.z_info=4;break;
            case 2:state.depth.control|=2;break;
            case 3:state.depth.control|=1;break;
            case 4:state.color.attrib|=1u<<12;break;
            case 5:state.color.view=1;break;
            case 6:c.barycentric_control=1;break;
            case 7:c.ps_input_ena=c.ps_input_addr=1;break;
            case 8:c.ps_input_ena=c.ps_input_addr=0x2002;break;
            case 9:c.ps_input_ena=c.ps_input_addr=4;break;
            case 10:c.depth_shader_control|=1;break;
            case 11:c.z_export_format=1;break;
            case 12:c.blend_control[0]=0x65000504;break;
            case 13:state.color_target_mask=0xff;break;
            case 14:state.color.info=c.color_info[0]=0xf028;break;
            case 15:state.primitive=6;break;
            case 16:c.ps_inputs[0]=0x400;break;
            case 17:c.ps_input_addr^=0x20;break;
            case 18:bad.count=66;break;
            case 19:bad.indices.emplace();break;
            case 20:state.depth.render_control=1;break;
            case 21:c.blend_control[0]=scanout_line?0x61000401:0x61000504;break;
            case 22:state.depth.control=0x1001e0;break;
            case 23:bad.first_instance=1;break;
            case 24:state.depth.control_written=false;break;
            case 25:state.scissor.mode_control_written=false;break;
            case 26:state.scissor.mode_control=1;break;
            case 27:Program(bad,Stage::Ps).words[2]^=1;break;
            case 28:bad.count=9;break;
            case 29:c.ps_inputs[2]=1;break;
            case 30:state.index_offset=1;break;
            }
            CHECK(!build(bad) && !MatchesDirectLink(*center,memory,bad));
        }
    }
}
void SampleBetweenPairs(const MetalShaderInputMemory& memory) {
    auto draw=Basic();
    auto& c=draw.state.shaders;
    c.ps_input_ena=c.ps_input_addr=2;
    c.num_interp=1;c.ps_inputs[0]=3;
    auto& pixel=Program(draw,Stage::Ps);
    pixel.words[2]=0x2c0042u;
    pixel.words[3]=12u<<1;
    const Words vs{Export(35,15),0x03020100,Export(12,15,2),0x03020100,end};
    // The sample reads v5:v6 and writes v2:v4. The still-open partial
    // sums in v7:v8 are safe only when the texture consumes two coordinates.
    constexpr U sample=0xf0800701u;
    constexpr U address=(2u<<21)|(2u<<8)|5u;
    const Words ps{Interp(0,0,0,0,5),Interp(1,0,0,1,5),
                   Interp(0,0,1,0,6),Interp(1,0,1,1,6),
                   Interp(0,0,2,0,7),Interp(0,0,3,0,8),sample,address,
                   Interp(1,0,2,1,7),Interp(1,0,3,1,8),0xbf8c0000u,
                   Export(0,15,6),0x08070302,end};
    std::string error;
    const auto build=[&](const Words& code){
        return BuildDirectLink(memory,draw,vs,code,caps,error);
    };
    const auto link=build(ps);
    CHECK(link && MatchesDirectLink(*link,memory,draw));
    using Kind=direct::ImageKind;
    direct::FragmentState state{};
    state.io=link->io;
    state.vgprs=12;state.sgprs=16;state.user_sgprs=12;
    CHECK(!direct::air::Build(ps,state)); // no descriptor
    Kind kind=Kind::D2;
    auto inactive=direct::InactiveImage::None;
    state.resolve_image=[&](const direct::Resource&,bool cmp,bool array){
        CHECK(!cmp && !array);
        return direct::ImageView{kind,direct::ImageScalar::Float,false,false,false,inactive};
    };
    const auto ir=direct::air::Build(ps,state);
    CHECK(ir && ir.entries.size()==1 && !ir.entries[0].approximate);
    CHECK(ir.ir.find("@air.sample_texture_2d")!=std::string::npos);
    CHECK(ir.ir.find("extractelement <4 x float> %p3, i32 2")!=std::string::npos);
    CHECK(ir.ir.find("extractelement <4 x float> %p3, i32 3")!=std::string::npos);
    CHECK(direct::CompileFragment(ps,state));
    auto strict=state;
    strict.io.allow_deferred_sample_width=false;
    CHECK(direct::CompileFragment(ps,strict).failure==direct::Failure::Interface);
    CHECK(!direct::air::Build(ps,strict));
    inactive=direct::InactiveImage::EmptyDescriptor;
    CHECK(direct::CompileFragment(ps,state).failure==direct::Failure::Interface);
    CHECK(!direct::air::Build(ps,state));
    inactive=direct::InactiveImage::None;
    for(Kind other : {Kind::D3,Kind::Cube,Kind::CubeArray,Kind::D2Array}) {
        kind=other;
        const auto bad=direct::CompileFragment(ps,state);
        CHECK(!bad && bad.failure==direct::Failure::Interface && bad.error_pc==6);
        CHECK(!direct::air::Build(ps,state));
    }
    // A 3D sampler remains valid when all three coordinates are disjoint.
    kind=Kind::D3;
    auto volume=ps;
    volume[7]=address-1; // v4:v6
    volume.insert(volume.begin(),0x7e000200u|(4u<<17)|242u); // v4 = 1.0
    CHECK(build(volume) && direct::CompileFragment(volume,strict));
    CHECK(direct::air::Build(volume,strict));
    for(U i=0;i<6;++i) {
        auto bad=ps;
        switch(i) {
        case 0:bad[7]+=1;break; // v7 used as the second coordinate
        case 1:bad[7]+=2;break; // v7 used as the first coordinate
        case 2:bad[7]+=3u<<8;break; // sample result overlaps v7
        case 3:bad[6]|=1u<<14;break; // DA requires an array coordinate
        case 4:bad[6]|=1u<<16;break; // sparse feedback is outside this proof
        case 5:bad[6]|=1u<<15;break; // R128
        }
        CHECK(!build(bad));
    }
}
void Interleaved(GuestMemoryMap& map,const MetalShaderInputMemory& memory) {
    auto draw=Basic();
    auto& v=Program(draw,Stage::Vs);
    v.words[2]=0x2c0002;
    v.words[3]=4u<<1;
    v.words[4]=U(kFetch);v.words[5]=U(kFetch>>32);
    auto fetch=InterleavedFetchWords();
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    const Words vs{0xbeeb03ffu,0u,0xbe802100u,Export(12,15,2),0x07060504,end};
    const Words ps{Export(0,15,6),0x03020100,end};
    std::string error;
    const auto build=[&]{return BuildDirectLink(memory,draw,vs,ps,{},error);};
    const auto link=build();
    CHECK(link && link->fetch_words==fetch.size() && !link->io.triplet);
    CHECK(MatchesDirectLink(*link,memory,draw));
    map.MarkGpuWritten(kFetch+36,4);
    CHECK(!MatchesDirectLink(*link,memory,draw) && !build());
    map.ClearGpuWritten(kFetch+36,4);
    fetch[7]+=1u<<8;
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    CHECK(!MatchesDirectLink(*link,memory,draw) && build());
    fetch[5]^=1;
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    CHECK(!build());
}

void Linked(GuestMemoryMap& map,const MetalShaderInputMemory& memory,const char* path) {
    const auto fetch=FetchWords();
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    auto draw=Basic();
    auto& v=Program(draw,Stage::Vs);
    v.words[2]=0x32c003fu;
    v.words[3]=10u<<1;
    v.words[4]=U(kFetch);v.words[5]=U(kFetch>>32);
    auto& p=Program(draw,Stage::Ps);
    p.words[2]=0x2c003fu;
    p.words[3]=6u<<1;
    auto& c=draw.state.shaders;
    c.vs_output_control=0x1240000;
    c.ps_input_addr=c.ps_input_ena=0x2002;
    c.num_interp=2;c.ps_inputs[0]=3;c.ps_inputs[1]=5;
    auto vs=VertexWords();
    vs[11]|=2;
    vs.pop_back();
    vs.insert(vs.end(),{Export(12,15),0x03020100,Export(13,4,2),0,end});
    auto ps=TriangleFixture().pixel;
    ps.resize(ps.size()-7);
    ps.insert(ps.end(),{Export(0,15,6),0x21141b18,end});
    std::string error;
    const auto build=[&](const MetalGuestDraw& d, DirectLinkCaps options=caps) {
        return BuildDirectLink(memory,d,vs,ps,options,error);
    };
    const auto link=build(draw);
    if(!link)std::fprintf(stderr,"%s\n",error.c_str());
    CHECK(link && link->io.triplet && link->io.render_target_array_index);
    CHECK(link->io.varyings[3].mask==14 && link->io.varyings[5].mask==1);
    CHECK(link->fetch_words==fetch.size());
    {
        // Material IDs need all three endpoints while a second PARAM
        // supplies a passthrough P0 in the same shader.
        auto mixed=draw;
        mixed.state.shaders.num_interp=3;
        mixed.state.shaders.ps_inputs[2]=0x429;
        auto vertex=vs,pixel=ps;
        vertex.insert(vertex.end()-5,{Export(41,15),0x03020100});
        pixel.insert(pixel.end()-3,armgt::direct::tests::Move(33,2,0,2));
        auto both=BuildDirectLink(memory,mixed,vertex,pixel,caps,error);
        CHECK(both && both->io.triplet && both->passthrough_p0==4 && both->io.input_cntl[2]==0x409);
        CHECK(MatchesDirectLink(*both,memory,mixed));
        mixed.state.shaders.ps_inputs[2]=5; // duplicate an existing endpoint
        CHECK(!MatchesDirectLink(*both,memory,mixed));
        std::vector<U> captured;
        CHECK(!BuildDirectLink(memory,mixed,vertex,pixel,caps,error,&captured));
        CHECK(captured==fetch);
    }
    // The usual s8/s9 base additions preserve the gather index only when
    // both user bases are zero. Keep the prologue in the live identity.
    auto adjusted=fetch;
    adjusted[0]+=4u<<15; // load s[12:15], outside the ten live user SGPRs
    adjusted[3]+=1u<<16;
    adjusted.insert(adjusted.begin(),{0x4a000008u,0x4a060609u});
    CHECK(map.WriteDirect(kFetch,adjusted.data(),adjusted.size()*4));
    const auto zero=build(draw);
    CHECK(zero && zero->io.triplet && zero->fetch_words==adjusted.size());
    CHECK(MatchesDirectLink(*zero,memory,draw) && !MatchesDirectLink(*link,memory,draw));
    for(U reg:{8u,9u}) {
        auto nonzero=draw;
        Program(nonzero,Stage::Vs).words[4+reg]=1;
        CHECK(!build(nonzero) && !MatchesDirectLink(*zero,memory,nonzero));
    }
    adjusted[1]^=1;
    CHECK(map.WriteDirect(kFetch,adjusted.data(),adjusted.size()*4));
    CHECK(!build(draw) && !MatchesDirectLink(*zero,memory,draw));
    const auto grouped=InterleavedFetchWords();
    CHECK(map.WriteDirect(kFetch,grouped.data(),grouped.size()*4));
    CHECK(!build(draw)); // interleaved loads cannot supply a triangle gather
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    CHECK(link->io.ancillary==2);
    CHECK(link->io.triplet->table_dword==12 && link->io.triplet->table_sgpr==2);
    CHECK(MatchesDirectLink(*link,memory,draw));
    {
        // 2x MSAA HDR scene (Home shore foam): the gather is opt-in by cap.
        auto msaa=draw;
        auto& m=msaa.state;
        m.color.info=m.shaders.color_info[0]=0x42718;
        m.color.attrib=0x91ce;
        m.color_target_mask=15;
        m.shaders.color_shader_mask=15;
        m.shaders.color_control=0xcc0010;
        m.color_export=4;
        m.shaders.aa_config=1;
        CHECK(DirectMsaa2HdrDraw(msaa));
        auto eqaa=caps;
        eqaa.allow_eqaa=true;
        // The HDR target takes an FP16 export: compress the same sources.
        auto packed=ps;
        packed[packed.size()-3]=Export(0,15,7);
        packed[packed.size()-2]=0x1b18;
        const auto build_msaa=[&](DirectLinkCaps options) {
            return BuildDirectLink(memory,msaa,vs,packed,options,error);
        };
        CHECK(!build_msaa(eqaa) && error.find("triangle gather")!=std::string::npos);
        eqaa.allow_msaa_triplet=true;
        const auto gathered=build_msaa(eqaa);
        if(!gathered)std::fprintf(stderr,"msaa gather: %s\n",error.c_str());
        CHECK(gathered && gathered->io.triplet && gathered->raster_samples==2);
        CHECK(MatchesDirectLink(*gathered,memory,msaa));
        auto indirect_msaa=msaa;
        indirect_msaa.indirect_args_address=0x400000;
        CHECK(DirectMsaa2HdrDraw(indirect_msaa));
        CHECK(!MatchesDirectLink(*gathered,memory,indirect_msaa));
        auto other=msaa;
        other.state.color.attrib=0x1ce; // not the HDR scene target
        CHECK(!DirectMsaa2HdrDraw(other));
    }
    const std::string src=
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct main0_out {\n    float4 p [[position, invariant]];\n"
        "    float4 a [[user(locn3)]];\n    float4 b [[user(locn5)]];\n"
        "    uint layer [[render_target_array_index]];\n};\n"
        "vertex main0_out main0(uint vid [[vertex_id]]) { return {}; }\n";
    CHECK(VerifyDirectVertex(*link,{src,"main0"},error));
    for(auto [from,to]:std::array<std::pair<std::string,std::string>,9>{{
        {"locn3","locn8"},{"locn3","locn5"},{"locn3","locn03"},
        {"float4 b","half4 b"},{"uint layer","int layer"},{"invariant","flat"},
        {"main0(uint","wrong(uint"},{"struct main0_out","struct other"},
        {"float4 b [[user(locn5)]];","/*float4 b [[user(locn5)]];*/"}}}) {
        auto bad=src;
        bad.replace(bad.find(from),from.size(),to);
        CHECK(!VerifyDirectVertex(*link,{bad,"main0"},error));
    }
    CHECK(!build(draw,{false,true,true,true}));
    CHECK(!build(draw,{true,false,true,true}));
    CHECK(!build(draw,{true,true,false,true}));
    CHECK(!build(draw,{true,true,true,false}));
    for(U i=0;i<9;++i) {
        auto bad=draw;
        switch(i) {
        case 0:bad.state.instances=2;break;
        case 1:bad.first_instance=1;break;
        case 2:bad.count=5;break;
        case 3:bad.state.primitive_restart=1;break;
        case 4:bad.indirect_args_address=kBase;break;
        case 5:bad.state.shaders.ps_inputs[0]=0x2003;break;
        case 6:bad.state.shaders.ps_inputs[1]=0x425;break;
        case 7:bad.state.shaders.vs_output_control=0;break;
        case 8:Program(bad,Stage::Vs).words[4]|=1;break;
        }
        CHECK(!build(bad) && !MatchesDirectLink(*link,memory,bad));
    }
    U reads=0;
    bool block=false,stale=false;
    MetalShaderInputMemory live(map,[&](std::uint64_t addr,std::span<std::byte> out) {
        ++reads;
        if(block || !map.ReadNonFaulting(addr,out.data(),out.size()))return false;
        if(stale)out[0]^=std::byte{1};
        return true;
    });
    const auto capture=[&]{return BuildDirectLink(live,draw,vs,ps,caps,error);};
    CHECK(capture() && reads);
    reads=0;
    CHECK(MatchesDirectLink(*link,live,draw) && reads==1);
    stale=true;
    CHECK(!MatchesDirectLink(*link,live,draw) && !capture());
    stale=false;block=true;
    CHECK(!MatchesDirectLink(*link,live,draw) && !capture());
    block=false;reads=0;
    CHECK(map.MapRegion(1,kBase+2*kPs4PageSize,kPs4PageSize,0,3,path,false)==Status::Ok);
    CHECK(!MatchesDirectLink(*link,live,draw) && !capture() && !reads);
    CHECK(map.UnmapRegion(1)==Status::Ok);
    CHECK(MatchesDirectLink(*link,live,draw));
    const U changed=0;
    CHECK(map.WriteDirect(kFetch+4,&changed,4));
    CHECK(!MatchesDirectLink(*link,memory,draw) && !build(draw));
    CHECK(map.WriteDirect(kFetch,fetch.data(),fetch.size()*4));
    map.MarkGpuWritten(kFetch,fetch.size()*4);
    CHECK(!MatchesDirectLink(*link,memory,draw) && !build(draw));
    reads=0;
    CHECK(!MatchesDirectLink(*link,live,draw) && !capture() && !reads);
    map.ClearGpuWritten(kFetch,fetch.size()*4);
    CHECK(MatchesDirectLink(*link,memory,draw));
}
}
int main() {
    GuestMemoryMap map;
    auto name=std::string(std::getenv("TMPDIR")?std::getenv("TMPDIR"):"/tmp")+"/direct-link.XXXXXX";
    const int fd=mkstemp(name.data());
    CHECK(fd>=0 && !ftruncate(fd,kPs4PageSize));
    CHECK(map.MapRegion(0,kBase,kPs4PageSize,0,3,name.c_str(),false)==Status::Ok);
    close(fd);
    MetalShaderInputMemory memory(map);
    CHECK(!setenv("ARMGT_DIRECT_UI_CENTER","1",0));
    CHECK(!setenv("ARMGT_DIRECT_SPARSE_DEPTH_TARGET","1",0));
    PatchLayout(map,memory);
    AlternatePatchLayouts(map,memory);
    IndexedLayouts(map,memory);
    LocalFetch(map,memory);
    Ordinary(memory);
    CenterOnlyUi(memory);
    AdditionalCenterUi(memory);
    SampleInputUi(memory);
    FragmentDepth(memory);
    DepthOnly(memory);
    SparseDepthTarget(memory);
    PackedRg(memory);
    MixedP0(memory);
    ReplayedEndpoints(memory);
    PassthroughP0(memory);
    SampleBetweenPairs(memory);
    Interleaved(map,memory);
    Linked(map,memory,name.c_str());
    unlink(name.c_str());
    std::printf("armGT Direct frontend checks=%d\n",checks);
}
