#include <armgt/direct/air.hpp>
#include <armgt/direct/compiler.hpp>

#include "quad_fixture.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Code = std::vector<U>;
void Check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "lane spill check failed on line %d\n", line);
        std::abort();
    }
}
#define CHECK(c) Check(bool(c), __LINE__)

constexpr U addr = 14;
constexpr U move(U d, U s) {
    return 0x7e000000u | (d << 17) | (1u << 9) | s;
}
constexpr U pair(U d, U s) {
    return 0xbe800000u | (d << 16) | (4u << 8) | s;
}
constexpr U wait(U k) {
    return 0xbf8c007fu | (k << 8);
}
constexpr U branch(U op, U delta) {
    return 0xbf800000u | (op << 16) | (delta & 65535);
}
constexpr U nop = 0xbf800000u;
constexpr U size = (0x80000000u | (36u << 23) | (124u << 16) | (144u << 8) | 129u);
constexpr U high = 0xd0000000u | (292u << 17) | addr;
constexpr U high_src = 193u | (128u << 9);
constexpr U low = (35u << 25) | (addr << 17) | (addr << 9) | 193u;
constexpr U scale = (26u << 25) | (addr << 17) | (addr << 9) | 130u;
constexpr U store = 0xd8000000u | (13u << 18);
constexpr U load = 0xd8000000u | (54u << 18);
constexpr U done = 0xf800180fu, end = 0xbf810000u;
constexpr U result = 19u | (18u << 8) | (19u << 16) | (18u << 24);

FragmentState state() {
    FragmentState s;
    s.extra_lds_bytes = 512;
    s.vgprs = 20;
    s.sgprs = 32;
    s.user_sgprs = 2;
    s.io.targets[0] = IoTarget::Float;
    s.io.target_mask = 15;
    s.io.shader_mask = 15;
    s.io.spi_color_format = 9;
    return s;
}

// Two independent scalar inputs, two private dword rows and an export. The
// first wait only retires the older LDS read. The second retires both.
enum At : U {
    Entry,
    Size,
    A,
    B,
    Hi,
    HiSrc,
    Gap,
    Lo,
    Scale,
    BeforeStores,
    W0,
    W0args,
    W1,
    W1args,
    R1,
    R1args,
    R0,
    R0args,
    WaitOne,
    UseOne,
    WaitAll,
    UseZero,
    Export,
    Output,
    End
};
Code sample() {
    return Code{nop,          size,
                move(12, 0),  move(13, 1),
                high,         high_src,
                nop,          low,
                scale,        nop,
                store,        addr | (12u << 8),
                store | 256u, addr | (13u << 8),
                load | 256u,  addr | (16u << 24),
                load,         addr | (17u << 24),
                wait(1),      move(18, 256 + 16),
                wait(0),      move(19, 256 + 17),
                done,         result,
                end};
}

void Validate(const Code& c, const FragmentState& s, bool expected, int line, bool reuse = false) {
    auto m = CompileFragment(c, s);
    auto a = air::Build(c, s);
    if (bool(m) != expected || bool(a) != expected || a.entries.size() != 1 ||
        m.failure != a.entries[0].failure) {
        std::fprintf(stderr, "result at %d expected %d, MSL %u AIR %u, %s\n", line, expected,
                     U(m.failure), a.entries.empty() ? ~0u : U(a.entries[0].failure), m.reason.c_str());
        std::abort();
    }
    if (!expected) {
        CHECK(m.msl.empty() && a.ir.empty());
        CHECK(m.failure != Failure::None);
        return;
    }
    CHECK(!m.approximate && !a.entries[0].approximate);
    CHECK(m.outputs == 1 && a.entries[0].outputs == 1);
    CHECK(m.msl.find("lds0=v12;") != std::string::npos);
    CHECK(m.msl.find("lds1=v13;") != std::string::npos);
    CHECK(m.msl.find("v16=lds1;") != std::string::npos);
    CHECK(m.msl.find("=lds0;") != std::string::npos);
    if (!reuse && (c[R0args] >> 24) != addr)
        CHECK(m.msl.find("v14") == std::string::npos);
    CHECK(m.msl.find("threadgroup") == std::string::npos);
    CHECK(a.ir.find("threadgroup_barrier") == std::string::npos);
}

void repeated_alpha() {
    // First reject uncovered quads, store two private values, and then
    // refine the same alpha mask. Only surviving quads can read them.
    constexpr U update = 0x80000000u | (21u << 23) | (2u << 16) | 126u;
    constexpr U next = 0x80000000u | (21u << 23) | (2u << 16) | 2u;
    constexpr U whole = 0xbefe0a02u, clear = 0xbefe0480u, kill = 0xbf840000u;
    auto c = sample();
    c.insert(c.begin() + R1, {next, kill, whole, high, high_src, low, scale});
    c.insert(c.begin() + Hi, {update, kill, whole});
    const auto exit = c.size();
    for (U i = 0; i < exit; ++i)
        if (c[i] == kill) c[i] |= U(exit - i - 1);
    c.insert(c.end(), {clear, 0xf8001800u, 0u, end});
    for (bool deferred : {false, true}) {
        auto s = state();
        s.deferred_merges = deferred;
        Validate(c, s, true, __LINE__);
        auto bad = c;
        bad[W0 + 3] |= 256u;
        Validate(bad, s, false, __LINE__); // row zero was never initialized
        bad = c;
        bad[R1 + 3] = update;
        Validate(bad, s, false, __LINE__); // re-enable a rejected quad
    }
}

void masked_quad_broadcast() {
    const tests::MaskedQuadFixture base;
    for (bool deferred : {false,true}) {
        auto s=base.state;
        s.deferred_merges=deferred;
        const auto check=[&](const Code& code,bool valid) {
            const auto m=CompileFragment(code,s);
            const auto a=air::Build(code,s);
            if (bool(m)!=valid || bool(a)!=valid) {
                std::fprintf(stderr,"masked quad expected %d MSL %u AIR %u near %u %s\n",
                             valid,U(m.failure),a.entries.empty()?~0u:U(a.entries.front().failure),
                             m.error_pc,m.reason.c_str());
                std::abort();
            }
            if (!valid) { CHECK(m.msl.empty() && a.ir.empty()); return; }
            CHECK(!m.approximate && !a.entries.front().approximate);
            CHECK(m.msl.find("if(quad_any(")!=std::string::npos);
            CHECK(m.msl.find("const uint moved=quad_broadcast(")!=std::string::npos);
            CHECK(a.ir.find("call i1 @air.quad_any(")!=std::string::npos);
            CHECK(a.ir.find("call i32 @air.quad_broadcast.u.i32(")!=std::string::npos);
        };
        check(base.pixel,true);
        const auto corrupt=[&](U i,U word){
            Code bad=base.pixel;
            bad[i]=word;
            check(bad,false);
        };
        corrupt(0,0xbf800000u); // no WQM
        corrupt(base.gate-1,0xbe822400u); // unrelated predicate
        corrupt(base.gate,base.pixel[base.gate]-1); // partial join
        corrupt(base.first-1,262u); // wrong source
        corrupt(base.first,base.pixel[base.first+2]); // duplicate lane
        corrupt(base.first+1,(10u<<24)|10u); // source overwritten early
        corrupt(base.first+3,base.pixel[base.first+1]); // pending destination alias
        corrupt(base.first+5,(10u<<24)|7u); // mixed producer
        corrupt(base.partial,0xbf8c027fu); // second read still pending
        corrupt(base.drain,0xbf8c017fu); // last read still pending
        corrupt(base.compare,base.pixel[base.compare]^(16u<<17)); // CMP without X
        corrupt(base.compare+1,0xbf890001u); // EXECNZ reverses the skip
        corrupt(base.restore-1,0xbe820380u); // clobber saved EXEC
        corrupt(base.restore,0xbefe0404u); // wrong saved mask
    }
    // Depth/stencil cutout pass: the MaskedQuad color body writes VGPRs consumed
    // only by the masked-out color export, so LowerMaskedQuad elides the dead body
    // while keeping the alpha kill active.
    const tests::MaskedQuadFixture alpha(true);
    Code cutout_code = alpha.pixel;
    for (U& w : cutout_code) {
        if ((w >> 26) == 62u) w = (w & ~0x3f0u) | (1u << 10); // packed MRT0/null EXP for spi_color_format=4
    }
    for (bool deferred : {false, true}) {
        auto s = alpha.state;
        s.deferred_merges = deferred;
        s.io.spi_color_format = 4;
        s.io.target_mask = 0;
        s.io.targets[0] = IoTarget::Absent;
        s.io.depth_shader_control = 0x50;
        const auto m = CompileFragment(cutout_code, s);
        const auto a = air::Build(cutout_code, s);
        CHECK(m && a && m.raster_depth_only && a.entries.front().raster_depth_only);
        CHECK(m.may_discard && a.entries.front().may_discard);
        CHECK(m.msl.find("quad_broadcast(") == std::string::npos);
        CHECK(a.ir.find("air.quad_broadcast") == std::string::npos);
    }
}

void quad_broadcast() {
    constexpr U wqm = 0xbefe0a7eu, ds = 0xd8008000u | (53u << 18);
    constexpr U a = (5u << 24) | 4u, b = (6u << 24) | 4u;
    const auto check = [](const Code& code, bool valid, int line) {
        auto s = state();
        s.extra_lds_bytes = 0; // No per-lane LDS storage for a cross-lane shuffle.
        for (bool deferred : {false, true}) {
            s.deferred_merges = deferred;
            const auto m = CompileFragment(code, s);
            const auto ir = air::Build(code, s);
            if (bool(m) != valid || bool(ir) != valid) {
                std::fprintf(stderr, "quad case at %d: MSL %u AIR %u, %s\n", line,
                             U(m.failure), ir.entries.empty() ? ~0u : U(ir.entries.front().failure),
                             m.reason.c_str());
                std::abort();
            }
            if (valid) {
                CHECK(!m.approximate && !ir.entries[0].approximate);
                CHECK(m.msl.find("quad_broadcast(") != std::string::npos);
                CHECK(ir.ir.find("call i32 @air.quad_broadcast.u.i32(") != std::string::npos);
                CHECK(ir.ir.find("i16) convergent") != std::string::npos);
            } else {
                CHECK(m.msl.empty() && ir.ir.empty());
            }
        }
    };
    const Code code{wqm, move(4, 0), ds | 0xffu, a, ds, b, wait(1), move(7, 261),
                    wait(0), done, 0x06070607u, end};
    check(code, true, __LINE__);
    // The original arithmetic profile still ends at nine broadcasts.
    for (U count : {9u,10u}) {
        Code arithmetic{wqm,move(4,0)};
        for (U j=0; j<count; ++j)
            arithmetic.insert(arithmetic.end(),{ds,((5+j)<<24)|4u});
        arithmetic.insert(arithmetic.end(),{wait(0),done,0x05050505u,end});
        check(arithmetic,count==9,__LINE__);
    }
    auto mutate = [&](U at, U word) {
        Code bad = code;
        bad[at] = word;
        check(bad, false, __LINE__);
    };
    mutate(0, nop);                 // No whole-quad entry.
    mutate(1, move(8, 0));         // No dominating source definition.
    mutate(2, ds | 0x39u);         // Different lane selectors.
    mutate(2, ds ^ 0x8000u);       // Bit-mask mode.
    mutate(2, ds | 0x20000u);      // GDS.
    mutate(2, ds | 0x100u);        // Reserved offset.
    mutate(3, a | 0x100u);         // Unexpected data field.
    mutate(3, (20u << 24) | 4u);   // Destination outside allocation.
    mutate(3, (5u << 24) | 20u);   // Source outside allocation.
    mutate(5, a);                  // Second issue aliases the pending destination.
    mutate(6, wait(2));            // First read before the older result retires.
    mutate(7, move(7, 262));       // Younger result still pending.
    mutate(8, wait(1));
    Code skip = code;
    skip.insert(skip.begin() + 1, branch(6, 1));
    check(skip, false, __LINE__); // Skipped source.
    Code mask = code;
    mask.insert(mask.begin() + 2, 0xbe822400u); // S_AND_SAVEEXEC_B64
    check(mask, false, __LINE__);
    mask.insert(mask.begin() + 3, pair(126, 2));
    check(mask, true, __LINE__);
    mask.insert(mask.begin() + 3, 0xbe820380u); // Partial clobber of saved EXEC.
    check(mask, false, __LINE__);

    // A material flag loaded at a fixed offset guards all four lanes alike.
    constexpr U flag = (24u << 27) | (4u << 15) | (1u << 8);
    constexpr U cmp = 0xbf0d8004u;
    Code guard{wqm, move(4, 0), move(5, 1), flag, wait(0), cmp,
               branch(4, 2), ds | 0x55u, a, wait(0), done, 0x05050505u, end};
    check(guard, true, __LINE__);
    // MOVK, two scalar masks and the exact LGKM drain seen before WQM.
    constexpr U movk=(11u<<28)|(8u<<16)|17u;
    constexpr auto bfm=[](U d,U width,U shift) {
        return 0x80000000u|(36u<<23)|(d<<16)|(shift<<8)|width;
    };
    Code setup=guard;
    setup.insert(setup.begin(), {movk,bfm(9,140,140),wait(0),bfm(106,133,153)});
    check(setup,true,__LINE__);
    for (U bad : {bfm(126,133,153),bfm(127,133,153),bfm(9,0,153),bfm(9,159,153),
                  movk|(118u<<16),wait(1),move(4,0),branch(6,1)}) {
        auto wrong=setup;
        wrong[0]=bad;
        check(wrong,false,__LINE__);
    }
    setup[8]=wait(1);
    check(setup,false,__LINE__); // The earlier drain cannot retire a later flag load.
    guard[4] = wait(1);
    check(guard, false, __LINE__);
    guard[4] = wait(0);
    guard[5] = 0xbf0d806au; // Lane-local VCC does not establish a uniform branch.
    check(guard, false, __LINE__);
    guard[5] = cmp;
    guard[6] = branch(8, 2);
    check(guard, false, __LINE__);
    guard[6] = branch(4, 2);
    guard[5] = 0xbf070480u; // The interpolated flag test does not extend the VALU profile.
    check(guard, false, __LINE__);
    guard[5] = cmp;
    guard.insert(guard.begin() + 4, branch(6, 1));
    check(guard, false, __LINE__);
}

void interpolated_broadcast() {
    const tests::InterpolatedQuad f;
    const auto check=[](const tests::InterpolatedQuad& fixture, bool valid, int line) {
        auto s=fixture.state;
        for (bool deferred : {false,true}) {
            s.deferred_merges=deferred;
            const auto m=CompileFragment(fixture.pixel,s);
            const auto a=air::Build(fixture.pixel,s);
            if (bool(m)!=valid || bool(a)!=valid || a.entries.size()!=1 ||
                m.failure!=a.entries[0].failure) {
                std::fprintf(stderr,"interpolated quad case at %d: MSL %u AIR %u, %s\n",line,
                             U(m.failure),a.entries.empty() ? ~0u : U(a.entries[0].failure),m.reason.c_str());
                std::abort();
            }
            if (!valid) {
                CHECK(m.msl.empty() && a.ir.empty());
                continue;
            }
            const auto count=[](std::string_view text,std::string_view token) {
                U n=0;
                for (auto i=text.find(token); i!=text.npos; i=text.find(token,i+token.size())) ++n;
                return n;
            };
            CHECK(!m.approximate && !a.entries[0].approximate);
            CHECK(count(m.msl,"quad_broadcast(")==15);
            CHECK(count(a.ir,"call i32 @air.quad_broadcast.u.i32(")==15);
        }
    };
    check(f,true,__LINE__);
    {
        auto gap=f;
        gap.pixel[f.first-1]+=1;
        gap.pixel.insert(gap.pixel.begin()+f.first, nop);
        check(gap,true,__LINE__);                // Straight-line instruction between guard and first broadcast.
    }
    const auto reject=[&](U at, U word, int line) {
        auto bad=f;
        CHECK(bad.pixel[at]!=word);
        bad.pixel[at]=word;
        check(bad,false,line);
    };
    reject(2,nop,__LINE__);                      // Missing WQM.
    reject(3,nop,__LINE__);                      // Missing P1.
    reject(4,f.pixel[4]^1u,__LINE__);           // Wrong P2 coordinate.
    reject(f.drain,wait(1),__LINE__);           // Pending scalar flag.
    reject(f.drain+1,0xbf076a80u,__LINE__);      // VCC may differ by lane.
    reject(f.drain+1,0xbf070481u,__LINE__);      // Wrong comparison constant.
    reject(f.first-1,nop,__LINE__);             // Missing uniform guard.
    reject(f.first-1,branch(4,2),__LINE__);     // Branch into the group.
    reject(f.first-1,branch(8,30),__LINE__);    // EXEC branch.
    reject(f.first,f.pixel[f.first+2],__LINE__); // Duplicate lane.
    reject(f.first,f.pixel[f.first]|0xffu,__LINE__); // Unexpected lane 3.
    reject(f.first+1,(10u<<24)|5u,__LINE__);   // Incomplete source set.
    reject(f.first+3,f.pixel[f.first+1],__LINE__); // Pending destination alias.
    reject(f.first+29,(4u<<24)|8u,__LINE__);   // Overwrites an earlier source.
    reject(f.partial,wait(15),__LINE__);        // Early first use.
    reject(f.final_wait,wait(1),__LINE__);      // Final result still pending.
    // A native P1/P2 pair can straddle a wait. P1 must not overwrite
    // a pending result, even if P2 executes after its retirement.
    for (U reg : {3u,9u}) {
        auto split=f;
        const U vin=0xc8000000u|(reg<<18);
        split.pixel[f.first-1]+=2;
        split.pixel.insert(split.pixel.begin()+f.partial+1,vin|(1u<<16)|1u);
        split.pixel.insert(split.pixel.begin()+f.partial,vin);
        check(split,reg==3,__LINE__);            // v9 is pending, v3 is free.
    }
    auto late=f;
    constexpr U p1=0xc8000000u|(9u<<18);
    late.pixel[f.first-1]+=2;
    late.pixel.insert(late.pixel.begin()+f.partial+2,{p1,p1|(1u<<16)|1u});
    check(late,true,__LINE__);                   // v9 has retired and been consumed.
    auto bad=f;
    bad.pixel[0]=0xc0020000u;                    // Dynamic offset in s0.
    bad.pixel[1]=nop;
    check(bad,false,__LINE__);
    bad=f;
    bad.pixel.insert(bad.pixel.begin()+f.drain+1,0xbe840380u);
    check(bad,false,__LINE__);                  // Clobbered flag after LGKMCNT(0).
    bad=f;
    bad.pixel.insert(bad.pixel.begin()+f.drain,move(4,0));
    check(bad,false,__LINE__);                  // Mixed VALU and VINTRP writers.
    bad=f;
    bad.pixel.insert(bad.pixel.begin()+f.drain,{0xbe822400u,pair(126,2)});
    check(bad,false,__LINE__);                  // Interrupted initial EXEC.
    bad=f;
    bad.pixel[f.first+28]=bad.pixel[f.first+29]=nop;
    check(bad,false,__LINE__);                  // Fourteen broadcasts.
    bad=f;
    bad.state.io.input_cntl[1]|=0x400u;
    check(bad,false,__LINE__);                  // Flat source.
    bad=f;
    bad.state.io.input_cntl[1]=0x20u;
    check(bad,false,__LINE__);                  // Default value.
    bad=f;
    bad.state.io.input_ena=bad.state.io.input_addr=0x10;
    check(bad,false,__LINE__);                  // Linear barycentrics.
    // A prior MUBUF result cannot overwrite a source or destination.
    for (U reg : {4u,9u,3u}) {
        bad=f;
        bad.state.user_sgprs=4;
        bad.pixel.insert(bad.pixel.begin()+3,{0xe0000000u|(12u<<18),(128u<<24)|(reg<<8)});
        check(bad,reg==3,__LINE__);
    }

    // Retire a 4-component sample before reusing v9..12. The input pair,
    // scalar flag and texture descriptors occupy disjoint registers.
    auto sample=f;
    sample.state.user_sgprs=16;
    sample.state.vgprs=36;
    sample.state.resolve_image=[](const Resource&, bool, bool) {
        return ImageView{ImageKind::D2,ImageScalar::Float};
    };
    sample.pixel[0]=0xc00100ffu; // Root s0:1, flag s2, sampler s4:7, image s8:15.
    sample.pixel[f.drain+1]=0xbf070280u;
    constexpr U tap=0xf0800f01u;
    const auto args=[](U dst) { return (1u<<21)|(2u<<16)|(dst<<8)|4u; };
    const auto vm=[](U pending) { return 0xbf8c0f70u|pending; };
    const auto run=[&](const Code& prefix, bool valid, int line) {
        auto c=sample;
        c.pixel.insert(c.pixel.begin()+f.drain,prefix.begin(),prefix.end());
        check(c,valid,line);
        if (!valid) CHECK(CompileFragment(c.pixel,c.state).failure==Failure::Lane);
    };
    run({tap,args(9),vm(0),move(24,256+12)},true,__LINE__);
    run({tap,args(9),tap,args(28),vm(1)},true,__LINE__);
    run({tap,args(9),tap,args(28),tap,args(32),vm(2)},true,__LINE__);
    run({tap,args(9)},false,__LINE__);                      // LGKM alone never retires VM.
    run({tap,args(9),vm(1)},false,__LINE__);
    run({tap,args(9),tap,args(28),vm(2)},false,__LINE__); // Only one younger issue.
    run({tap,args(9),tap,args(13),vm(1)},false,__LINE__); // Second alias is still pending.
    run({tap,args(9),tap,args(13),vm(0)},true,__LINE__);
    run({tap,args(9),move(28,256+12),vm(0)},false,__LINE__); // Early dead read.
    run({tap,args(9),move(12,128),vm(0)},false,__LINE__);    // Early overwrite.
    run({tap,args(9),p1,vm(0),p1|(1u<<16)|1u},false,__LINE__); // Fused P1.
    run({tap,args(9),vm(0),p1,p1|(1u<<16)|1u},true,__LINE__);
    run({tap,args(9),tap&~1u,args(28),vm(1)},false,__LINE__); // Uncredited form.
    run({tap,args(23),move(30,256+26),vm(0)},false,__LINE__); // Guard the entire load.
    run({tap,args(9),tap,args(28)|8u,vm(0)},false,__LINE__);  // Early coordinate read.
    run({0xf0800101u,args(4),vm(0),f.pixel[3],f.pixel[4]},false,__LINE__); // Source.
    run({0xe0000000u|(12u<<18),(128u<<24)|(9u<<8),vm(0)},false,__LINE__); // MUBUF.
    // An unused sample still needs a real issue before it can age the queue.
    run({tap,args(9)|32u,vm(0)},false,__LINE__);            // Coordinate pair out of range.
    run({tap,args(9),tap,args(33),vm(1)},false,__LINE__);   // Result extends past v35.
    run({tap,args(9),tap,args(28)|32u,vm(1)},false,__LINE__);
    // VM_CNT uses four bits. The disabled value 15 never proves retirement.
    sample.state.vgprs=88;
    Code full{tap,args(9)};
    for (U reg=28; reg<88; reg+=4) full.insert(full.end(),{tap,args(reg)});
    full.push_back(vm(15));
    run(full,false,__LINE__);
    full.back()=vm(14);
    run(full,true,__LINE__);
    sample.state.vgprs=36;

    auto inside=sample;
    inside.pixel[f.first-1]+=3;
    inside.pixel.insert(inside.pixel.begin()+f.first+2,{tap,args(13),vm(0)});
    check(inside,false,__LINE__); // Issue inside the branch.
    sample.state.extra_lds_bytes=512;
    run({size,tap,args(12),vm(0),high,high_src,low,scale,store,addr|(24u<<8)},true,__LINE__);
    run({size,tap,args(12),high,high_src,low,scale,store,addr|(24u<<8),vm(0)},false,__LINE__);
    sample.state.extra_lds_bytes=0;

    // Status-bearing samples use a different form. Neither a status
    // result nor an inactive descriptor can justify a partial VM wait.
    sample.state.resolve_image=[](const Resource&, bool, bool) {
        return ImageView{ImageKind::D2,ImageScalar::Float,true};
    };
    constexpr U status=tap|(3u<<16); // TFE + LWE.
    run({status,args(9),vm(0)},false,__LINE__);
    run({tap,args(9),status,args(28),vm(1)},false,__LINE__);
    run({tap,args(9),status,args(28),vm(0)},true,__LINE__);

    constexpr U image2=0xc0c80108u; // S_LOAD_DWORDX8 s16:23, root[8].
    const U next=args(28)+(2u<<16);
    run({image2,wait(0),tap,args(9),tap,next,vm(1)},false,__LINE__); // s16:23 unavailable.
    sample.state.sgprs=24;
    for (bool inactive : {false,true}) {
        sample.state.resolve_image=[=](const Resource& r, bool, bool) {
            ImageView view{ImageKind::D2,ImageScalar::Float};
            if (inactive && r.words[0].source==WordSource::RootWord)
                view.inactive=InactiveImage::EmptyDescriptor;
            return view;
        };
        run({image2,wait(0),tap,args(9),tap,next,vm(1)},!inactive,__LINE__);
        run({image2,wait(0),tap,args(9),tap,next,vm(0)},true,__LINE__);
    }
    sample.state.resolve_image=[](const Resource&, bool, bool) {
        return ImageView{ImageKind::D3,ImageScalar::Float};
    };
    run({tap,args(9),vm(0)},false,__LINE__);                // Unproved shape.
    sample.state.resolve_image=[](const Resource&, bool, bool) {
        return ImageView{ImageKind::D2,ImageScalar::Float,false,false,false,
                         InactiveImage::EmptyDescriptor};
    };
    run({tap,args(9),vm(0)},false,__LINE__);                // Metadata only.
}

void mutations() {
    auto c = sample();
    auto s = state();
    Validate(c, s, true, __LINE__);
    for (U limit : {0u, 256u, 511u, 513u, 66048u}) {
        s.extra_lds_bytes = limit;
        Validate(c, s, false, __LINE__);
    }
    s = state();
    s.vgprs = 14;
    Validate(c, s, false, __LINE__);
    s = state();
    auto bad = [&](At index, U value, int line) {
        auto edited = c;
        edited[index] = value;
        Validate(edited, s, false, line);
    };
#define REJECT(index, value) bad(index, value, __LINE__)
    REJECT(Size, nop);
    REJECT(Size, size ^ (1u << 8));
    REJECT(Entry, branch(8, 1));
    REJECT(Entry, branch(8, Lo - 1));
    REJECT(Gap, move(addr, 128));
    REJECT(Gap, pair(126, 128));
    REJECT(Gap, branch(8, 1));
    REJECT(HiSrc, high_src - 1);
    REJECT(HiSrc, high_src + (1u << 9));
    REJECT(HiSrc, high_src | (1u << 18));
    REJECT(Hi, high | (1u << 8));
    REJECT(Hi, (high & ~255u) | 20);
    REJECT(Lo, low - 1);
    REJECT(Lo, low ^ (1u << 9));
    REJECT(Scale, scale - 1);
    REJECT(Scale, scale ^ (1u << 17));
    REJECT(BeforeStores, move(19, 256 + addr));
    REJECT(BeforeStores, move(addr, 256 + 13));
    REJECT(BeforeStores, 0xbe800000u | (124u << 16) | (3u << 8) | 128u);
    REJECT(W0, store | 0x20000u);
    REJECT(W1, store | 512u);
    REJECT(W0, store | 4u);
    REJECT(W0, store | 256u);
    REJECT(W0args, addr | (addr << 8));
    REJECT(W1args, addr | (20u << 8));
    REJECT(W1args, addr | (13u << 8) | (1u << 16));
    REJECT(R1args, (addr + 1) | (16u << 24));
    REJECT(R1args, addr | (16u << 24) | (1u << 8));
    REJECT(R0args, addr | (20u << 24));
    REJECT(R1args, addr | (addr << 24));
    REJECT(R0, load | 0x20000u);
    REJECT(R0, load | 4u);
    REJECT(R0, load | 512u);
    REJECT(WaitOne, wait(2));
    REJECT(WaitAll, wait(1));
    REJECT(UseOne, move(18, 256 + 17));
    REJECT(UseZero, move(19, 256 + addr));
    REJECT(Output, (result & ~255u) | addr);
    auto no_init = c;
    no_init[W0] = no_init[W0args] = nop;
    Validate(no_init, s, false, __LINE__);
    auto no_count = c;
    for (U i = Hi; i <= Scale; ++i)
        no_count[i] = nop;
    Validate(no_count, s, false, __LINE__);
    auto nonzero = c;
    nonzero[WaitOne] = wait(0);
    nonzero[WaitAll] = nop;
    Validate(nonzero, s, true, __LINE__);
    auto mixed = c;
    mixed[WaitOne] = wait(2);
    mixed.insert(mixed.begin() + WaitOne, {store, addr | (12u << 8)});
    Validate(mixed, s, true, __LINE__);
    mixed[WaitOne + 2] = wait(3);
    Validate(mixed, s, false, __LINE__);
    auto overwrite = c;
    overwrite[R0args] = addr | (addr << 24);
    overwrite[UseZero] = move(19, 256 + addr);
    Validate(overwrite, s, true, __LINE__);
    // A second unscaled lane counter may be entirely dead. Reject
    // either a leaking read before overwrite or read-modify-write.
    auto dead = c;
    constexpr U temp = 15;
    dead.insert(dead.begin() + BeforeStores, {
        high ^ addr ^ temp, high_src, low ^ ((addr ^ temp) * ((1u<<17) | (1u<<9))),
        nop, move(temp, 128)});
    Validate(dead, s, true, __LINE__);
    auto leak = dead;
    leak[BeforeStores + 3] = move(12, 256 + temp);
    Validate(leak, s, false, __LINE__);
    dead[BeforeStores + 4] = move(temp, 256 + temp);
    Validate(dead, s, false, __LINE__);
    auto cross = c;
    cross.insert(cross.begin() + R1, {pair(126, 193), high, high_src, low, scale});
    cross.insert(cross.begin() + Hi, pair(126, 128));
    Validate(cross, s, false, __LINE__);
}

void wait_under_restored_coverage() {
    // R1 issues only inside the restricted arm. The following R0 still
    // retires R1 at LGKM=1 because it issues under the parent mask.
    auto c=sample();
    c.insert(c.begin()+R0,{pair(126,2),high,high_src,low,scale});
    c.insert(c.begin()+R1,{0xbe822400u,branch(8,6),high,high_src,low,scale});
    Validate(c,state(),true,__LINE__);
    auto bad=c;
    bad[R0+6]=pair(126,4);
    Validate(bad,state(),false,__LINE__);
    bad=c;
    bad.insert(bad.begin()+R0+6,0xbe820380u);
    Validate(bad,state(),false,__LINE__);
    bad=c;
    bad[WaitOne+11]=wait(2);
    Validate(bad,state(),false,__LINE__);

    // This back edge is reached only after all previous LDS reads have
    // retired. Its presence cannot invalidate the earlier saved mask.
    auto loop=c;
    loop.insert(loop.begin()+Export+11,branch(5,Entry-(Export+12)));
    Validate(loop,state(),true,__LINE__);
}

void reused_address_in_one_arm() {
    // Outer inactive lanes retain the first address, inner true lanes
    // replace a live value with a second private address. Only the inner
    // false lanes may read the live value in the complementary arm.
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    constexpr U save = 0xbe822400u;
    constexpr U other = 0x80000000u | (21u << 23) | (126u << 16) | (126u << 8) | 2u;
    auto c=sample();
    c.insert(c.begin()+Export, {
        cmpx, move(addr,242), save, branch(8,6), high, high_src, low, scale,
        store, addr | (12u << 8), other, branch(8,1), move(19,256 + addr),
        pair(126,2), wait(0)});
    Validate(c,state(),true,__LINE__,true);
    for (auto k : {1u,10u}) {
        auto bad=c;
        bad[Export+k]=nop;
        Validate(bad,state(),false,__LINE__,true);
    }
}

void complementary_writes() {
    // The incoming coverage and the inner predicate can both be partial.
    // With EXEC restored, every active lane must have overwritten its
    // private address in exactly one of the complementary arms.
    auto c = sample();
    const auto s = state();
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    constexpr U save = 0xbe822400u; // s_and_saveexec_b64 s[2:3], s[0:1]
    constexpr U other = 0x80000000u | (21u << 23) | (126u << 16) | (126u << 8) | 2u;
    c.insert(c.begin() + Export,
             {cmpx, save, branch(8, 1), move(addr, 242), other, branch(8, 1), move(addr, 244),
              nop, pair(126, 2), move(19, 256 + addr)});
    Validate(c, s, true, __LINE__, true);
    const auto reject = [&](U offset, U word, int line) {
        auto edited = c;
        edited[Export + offset] = word;
        Validate(edited, s, false, line, true);
    };
    reject(3, nop, __LINE__);          // first arm leaves the address
    reject(6, nop, __LINE__);          // second arm leaves the address
    reject(4, other ^ 6u, __LINE__);   // different mask pair
    reject(7, 0xbe820381u, __LINE__);  // clobbered low half
    reject(7, 0xbe830381u, __LINE__);  // clobbered high half
    reject(8, pair(126, 0), __LINE__); // re-enable unrelated lanes
    auto clear = c;
    clear.insert(clear.begin() + Export + 5, pair(126, 128));
    Validate(clear, s, false, __LINE__, true);
    auto bypass = c;
    bypass.insert(bypass.begin() + Export + 4, branch(4, 1));
    Validate(bypass, s, false, __LINE__, true);
}

void coverage() {
    auto s = state();
    // Both private writes and both reads are predicated by one EXEC.
    // A read after restoring EXEC would expose an uninitialized lane.
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    auto under_mask = sample();
    under_mask[Entry] = pair(2, 126);
    under_mask.insert(under_mask.begin() + Hi, cmpx);
    Validate(under_mask, s, true, __LINE__, true);
    under_mask.insert(under_mask.begin() + R1 + 1, {pair(126, 2), high, high_src, low, scale});
    Validate(under_mask, s, false, __LINE__, true);

    // A live neighbor can still need the coordinate from an inactive lane.
    // With level(0) the same masked replacement is legal. If every lane
    // overwrites the address first, an implicit sample is also legal.
    s.user_sgprs = 12;
    s.resolve_image = [](const Resource&, bool cmp, bool array) -> std::optional<ImageView> {
        if (cmp || array)
            return std::nullopt;
        return ImageView{ImageKind::D2, ImageScalar::Float, false};
    };
    constexpr U image = 0xf0000000u | (1u << 8);
    constexpr U args = (2u << 21) | (8u << 8) | addr;
    auto m = sample();
    m[Output] = (result & 0xffffffu) | (8u << 24);
    m.insert(m.begin() + Export,
             {move(15, 242), cmpx, move(addr, 242), image | (32u << 18), args, 0xbf8c0000u});
    Validate(m, s, false, __LINE__, true);
    m[Export + 3] = image | (39u << 18);
    Validate(m, s, true, __LINE__, true);
    m[Export + 2] = nop;
    Validate(m, s, false, __LINE__, true);
    m[Export + 3] = image | (32u << 18);
    m.insert(m.begin() + Export, move(addr, 242));
    Validate(m, s, true, __LINE__, true);

    // A texture write into the address VGPR can race its construction,
    // or leave the old address visible until the result is ready.
    constexpr U sample_lz = image | (39u << 18);
    constexpr U into_addr = (2u << 21) | (addr << 8) | 12u;
    constexpr U vm_zero = 0xbf8c0f70u;
    auto before = sample();
    before.insert(before.begin() + Hi, {sample_lz, into_addr, wait(0)});
    Validate(before, s, false, __LINE__, true);
    before[Hi + 2] = vm_zero;
    Validate(before, s, true, __LINE__, true);
    auto after = sample();
    after[Output] = (result & 0xffffffu) | (addr << 24);
    after.insert(after.begin() + Export, {sample_lz, into_addr, vm_zero | 1u});
    Validate(after, s, false, __LINE__, true);
    after[Export + 2] = vm_zero;
    Validate(after, s, true, __LINE__, true);
    after[Export + 2] |= 1u;
    after.insert(after.begin() + Export + 2, {sample_lz, (2u << 21) | (8u << 8) | 12u});
    Validate(after, s, true, __LINE__, true);
}

void array_compare_layer() {
    auto s = state();
    s.user_sgprs = 12;
    s.resolve_image = [](const Resource&, bool cmp, bool array) -> std::optional<ImageView> {
        if (!cmp || !array) return std::nullopt;
        return ImageView{ImageKind::D2Array, ImageScalar::Depth};
    };
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    constexpr U args = (2u << 21) | (8u << 8);
    auto c = sample();
    c[Output] = (result & 0xffffffu) | (8u << 24);
    c.insert(c.begin() + Export, {move(11,242), move(15,242), move(16,242), cmpx, move(addr,128),
                                  0xf0a04101u, args | (addr-3), 0xbf8c0000u});
    // Inactive helper lanes retain an old address in the discrete layer.
    const auto m = CompileFragment(c,s);
    CHECK(m && air::Build(c,s) && !m.approximate);
    CHECK(m.msl.find(".sample_compare(") != std::string::npos);
    CHECK(m.msl.find("level(0.0f)") == std::string::npos);
    for (U coord : {1u,2u}) {
        auto bad = c;
        bad[Export+6] = args | (addr-coord); // continuous X or Y still matters
        Validate(bad,s,false,__LINE__,true);
    }
    c[Export+4] = nop; // the active lane must write its layer
    Validate(c,s,false,__LINE__,true);
}

void fixed_sparse_compare() {
    // The inactive lane retains a private LDS address in the x coordinate.
    // A normalized, non-mipped comparison must preserve TFE/LWE residency.
    auto s = state();
    s.user_sgprs = 12;
    s.resolve_image = [](const Resource&, bool cmp, bool array) -> std::optional<ImageView> {
        if (!cmp || array) return std::nullopt;
        return ImageView{ImageKind::D2, ImageScalar::Depth, false, true};
    };
    constexpr auto literal = [](U d) { return 0xbe8003ffu | (d << 16); };
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    auto c = sample();
    c[Output] = 8u | (9u << 8) | (18u << 16) | (19u << 24);
    c.insert(c.begin() + Export, {
        literal(8), 0x3036u, literal(9), 0xfff000u, literal(10), 0x02500000u, literal(11), 0x80000000u,
        move(15, 242), cmpx, move(addr,242), move(6,128),
        0xf0a30101u, (2u<<21) | (5u<<8) | 13u, 0xbf8c0000u,
        (27u<<25) | (7u<<17) | (6u<<9) | 129u,
        0x7c000000u | (197u<<17) | (7u<<9) | 128u,
        0xd0000000u | (256u<<17) | 8u, 261u | (240u<<9) | (106u<<18),
        0xd0000000u | (256u<<17) | 9u, 128u | (242u<<9) | (106u<<18)});
    Validate(c,s,true,__LINE__,true);
    for (U index : {1u,3u,5u,7u,10u}) {
        auto bad = c;
        if (index == 10) bad[Export+index] = nop;
        else bad[Export+index] ^= 1u;
        Validate(bad,s,false,__LINE__,true);
    }
}

void fixed_array_sample() {
    // A per-pixel CMPX overwrites X or Y only in participating lanes.
    // Inactive lanes retain the erased LDS address. They cannot contribute
    // to a sample with equal min/mag filters and no mip or anisotropy.
    auto s = state();
    s.user_sgprs = 12;
    s.resolve_image = [](const Resource&, bool cmp, bool array) -> std::optional<ImageView> {
        if (cmp || !array) return std::nullopt;
        return ImageView{ImageKind::D2Array, ImageScalar::Float};
    };
    constexpr auto literal = [](U d) { return 0xbe8003ffu | (d << 16); };
    constexpr U ctrl = 6u | (6u << 3), lod = 4095u << 12;
    constexpr U filters = (1u << 20) | (1u << 22) | (2u << 24);
    constexpr U cmpx = 0x7c000000u | (20u << 17) | (12u << 9) | 242u;
    constexpr U image = 0xf0000000u | (1u << 14) | (7u << 8);
    constexpr U args = (2u << 21) | (8u << 8);
    for (U y : {0u, 1u}) {
        auto c = sample();
        c[Output] = (result & 0xffffffu) | (8u << 24);
        c.insert(c.begin() + Export,
                 {literal(8), ctrl, literal(9), lod, literal(10), filters, literal(11), 0,
                  move(15, 242), cmpx, move(addr, 242), image | (32u << 18) | 1u,
                  args | (addr - y), 0xbf8c0000u});
        auto ref = c;
        ref[Export + 11] = image | (39u << 18);
        const auto m = CompileFragment(c, s);
        const auto a = air::Build(c, s);
        CHECK(m && a && a.entries.size() == 1 && !m.approximate && !a.entries.front().approximate);
        CHECK(m.images.size() == 1 && m.images[0].instruction.opcode == 32 &&
              m.images[0].instruction.auxiliary_bit);
        CHECK(m.msl.find("level(0.0f)") != std::string::npos);
        CHECK(m.msl == CompileFragment(ref, s).msl && a.ir == air::Build(ref, s).ir);

        // No erased value survives if the overwrite precedes the mask.
        // This valid shader must retain its ordinary implicit sample.
        auto covered = c;
        covered.insert(covered.begin() + Export + 9, move(addr, 242));
        const auto ordinary = CompileFragment(covered, s);
        CHECK(ordinary && ordinary.msl.find("level(0.0f)") == std::string::npos);
        CHECK(air::Build(covered, s));

        const auto reject = [&](const Code& bad, const FragmentState& state) {
            const auto msl = CompileFragment(bad, state);
            const auto module = air::Build(bad, state);
            CHECK(!msl && !module && msl.failure == Failure::Lane && msl.reason == "visible lane address");
            CHECK(msl.msl.empty() && module.ir.empty() && module.entries.size() == 1 &&
                  module.entries.front().failure == Failure::Lane);
        };
        const auto change = [&](U offset, U value) {
            auto bad = c;
            bad[Export + offset] = value;
            reject(bad, s);
        };
        change(10, nop);                       // visible to the active lane
        change(1, ctrl | (1u << 15));          // force unnormalized
        change(1, ctrl | (1u << 9));           // anisotropy
        change(1, ctrl | (1u << 29));          // reduction
        change(3, lod | 1);                    // minimum LOD
        change(5, filters | 1);                // LOD bias
        change(5, filters ^ (1u << 22));       // unequal min and mag
        change(5, filters | (1u << 26));       // nearest mip
        change(5, filters | (2u << 26));       // linear mip
        for (U word = 0; word < 4; ++word) {
            auto dynamic = c;
            const auto at = dynamic.begin() + Export + 2 * word;
            dynamic.erase(at, at + 2); // inherit this word from user SGPRs
            reject(dynamic, s);
        }
        auto other = s;
        other.resolve_image = [](const Resource&, bool, bool) {
            return ImageView{ImageKind::D2, ImageScalar::Float};
        };
        reject(c, other); // Border addressing is not proven for the D2 profile.
        auto plain = c, plain_ref = ref;
        constexpr U edge = 2u | (2u << 3);
        plain[Export + 1] = plain_ref[Export + 1] = edge;
        const auto pm = CompileFragment(plain, other);
        const auto pa = air::Build(plain, other);
        CHECK(pm && pa && !pm.approximate && !pa.entries.front().approximate);
        CHECK(pm.images[0].instruction.da && pm.images[0].instruction.opcode == 32);
        CHECK(pm.msl == CompileFragment(plain_ref, other).msl && pa.ir == air::Build(plain_ref, other).ir);
        for (auto [at, bit] : {std::pair{1u, 9u}, {3u, 0u}, {5u, 26u}, {5u, 20u}, {11u, 0u}}) {
            auto invalid = plain;
            invalid[Export + at] ^= 1u << bit;
            reject(invalid, other);
        }
        auto cube = s;
        cube.resolve_image = [](const Resource&, bool, bool) {
            return ImageView{ImageKind::CubeArray, ImageScalar::Float};
        };
        const auto cm = CompileFragment(plain, cube);
        const auto ca = air::Build(plain, cube);
        CHECK(cm && ca && !cm.approximate && !ca.entries.front().approximate);
        CHECK(cm.msl == CompileFragment(plain_ref, cube).msl && ca.ir == air::Build(plain_ref, cube).ir);
        CHECK(ca.ir.find("@armgt_image_direction") != std::string::npos);
        reject(c, cube); // border addressing
        for (auto [at, bit] : {std::pair{1u, 9u}, {3u, 0u}, {5u, 26u}, {5u, 20u}, {11u, 0u}}) {
            auto invalid = plain;
            invalid[Export + at] ^= 1u << bit;
            reject(invalid, cube);
        }
        plain[Export + 10] = nop;
        reject(plain, other);
        reject(plain, cube);
    }
}

// Reference a wave's shared byte addresses independently of the compiler's
// private rows. A partial, divergent rewrite must not touch other lanes.
void wave_equivalence() {
    using W = std::uint64_t;
    constexpr U rows = 7;
    std::array<U, 64 * rows> memory{};
    std::array<std::array<U, rows>, 64> local{};
    std::array<bool, 64> used{};
    std::array<U, 64> address{};
    for (U lane = 0; lane < 64; ++lane) {
        const W prior = (W{1} << lane) - 1;
        const U high_count = static_cast<U>(std::popcount(static_cast<U>(prior >> 32)));
        const U low_count = static_cast<U>(std::popcount(static_cast<U>(prior)));
        address[lane] = (high_count + low_count) * 4;
        CHECK(address[lane] == 4 * lane);
        CHECK(!used[address[lane] / 4]);
        used[address[lane] / 4] = true;
    }
    W bits = 0xeab31987654321ffull;
    for (U iter = 0; iter < 512; ++iter) {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        const W active = iter == 0 ? ~W{} : iter == 1 ? W{1} << 63 : iter == 2 ? 0 : bits;
        for (U row = 0; row < rows; ++row) {
            for (U lane = 0; lane < 64; ++lane) {
                if (!(active & (W{1} << lane)))
                    continue;
                const U value = (lane + 1) * 0x9e3779b9u ^ (iter + row + 1) * 0xa5443b27u;
                memory[(address[lane] + 256 * row) / 4] = value;
                local[lane][row] = value;
            }
        }
        for (U lane = 0; lane < 64; ++lane)
            for (U row = 0; row < rows; ++row)
                CHECK(memory[(address[lane] + 256 * row) / 4] == local[lane][row]);
    }
}

} // namespace

int main() {
    quad_broadcast();
    repeated_alpha();
    masked_quad_broadcast();
    interpolated_broadcast();
    mutations();
    complementary_writes();
    reused_address_in_one_arm();
    wait_under_restored_coverage();
    coverage();
    array_compare_layer();
    fixed_sparse_compare();
    fixed_array_sample();
    wave_equivalence();
    std::puts("Lane spill safety checks and 229376 synthetic row comparisons passed");
    return 0;
}
