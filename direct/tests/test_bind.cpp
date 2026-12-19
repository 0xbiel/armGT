// Self-contained synthetic descriptors and finite integer-address tables.
// No guest files, process pointers or graphics APIs.
#include <armgt/direct/bind.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>
using namespace armgt::direct;
using U = std::uint32_t;
using Wide = std::uint64_t;
using Kind = ResourceKind;
using Error = BindingError;
using Source = WordSource;
using Users = std::array<U,6>;
constexpr Wide limit = Wide{1} << 40;
static_assert(limit == kBindingAddressLimit);
constexpr Users initial{0x4000,0,0x8000,0,0x10000,0};

Resource root(U low=0, U bytes=64, bool dynamic=false) {
    Resource r{Kind::RootMemory,2};
    r.words[0]={Source::UserSGPR,low};
    r.words[1]={Source::UserSGPR,low+1};
    r.min_bytes=bytes;
    r.dynamic=dynamic;
    return r;
}
Resource table(Kind k,U low,U offset) {
    Resource r{k,k==Kind::Image?8u:4u};
    for(U i=0;i<r.word_count;++i)r.words[i]={Source::RootWord,offset+i,low};
    return r;
}
Resource constants(Kind k,std::array<U,4> values) {
    Resource r{k,4};
    for(U i=0;i<4;++i)r.words[i]={Source::Constant,values[i]};
    return r;
}
void fail(const BindingPlan& p,Error expected) {
    if(p || p.error!=expected)
        std::fprintf(stderr,"expected %u got %u at resource %u\n",U(expected),U(p.error),p.error_resource);
    assert(!p && p.error==expected && p.resources.empty() && p.flat_words.empty());
    for(auto u:p.parameters.user)assert(!u);
    for(auto n:p.parameters.bytes)assert(!n);
}
struct Synthetic {
    std::vector<std::pair<Wide,U>> reads;
    U checks{};
    Wide space=256;
    BindingReader reader() {
        return {
            [this](U,Kind k,U low,Wide a)->std::optional<Wide> {
                ++checks;
                if(k==Kind::RootMemory)assert(low<initial.size()&&a==initial[low]);
                else assert(k==Kind::Buffer&&low==kNoSgpr);
                return space;
            },
            [this](U,U low,Wide a,std::span<U> out) {
                assert(low<initial.size()&&out.size()<=8&&!out.empty());
                assert((a&3)==0&&a>=initial[low]&&a-initial[low]<=space);
                assert(out.size_bytes()<=space-(a-initial[low]));
                reads.emplace_back(a,out.size());
                for(U i=0;i<out.size();++i)out[i]=static_cast<U>(a/4+i);
                return out.size();
            }
        };
    }
};
void flat() {
    Synthetic t;
    auto buf=constants(Kind::Buffer,{0,0,240,0});
    buf.words[0]={Source::UserSGPR,0};buf.words[1]={Source::UserSGPR,1};
    buf.min_bytes=16;buf.dynamic=true;
    const std::array rs{root(0,64,true),table(Kind::Image,0,2),table(Kind::Sampler,0,6),buf,
                        constants(Kind::Sampler,{13,12,11,10})};
    auto p=ResolveBindings(rs,initial,t.reader(),{128,200});
    assert(p && p.resources.size()==rs.size() && p.flat_words.size()==56);
    assert(t.checks==2 && t.reads.size()==1 && t.reads[0].first==0x4008&&t.reads[0].second==8);
    assert(std::equal(initial.begin(),initial.end(),p.flat_words.begin()));
    for(unsigned i=6;i<16;++i)assert(p.flat_words[i]==0);
    for(U i=0;i<rs.size();++i) {
        auto& r=p.resources[i];
        assert(r.flat_dword==16+8*i&&r.provenance.words==rs[i].words);
        assert(std::equal(r.Words().begin(),r.Words().end(),p.flat_words.begin()+r.flat_dword));
        for(U j=r.word_count;j<8;++j)assert(p.flat_words[r.flat_dword+j]==0);
    }
    assert(p.resources[1].slot==0 && p.resources[2].slot==0 && p.resources[4].slot==1);
    assert(p.resources[1].words[4]==p.resources[2].words[0]);
    assert(p.resources[0].byte_length==128 && p.parameters.bytes[1]==128);
    assert(p.resources[3].buffer->byte_length==240 && p.parameters.bytes[2]==200);
    assert(!p.resources[3].dummy && p.resources[3].address==0x4000);
    // Mirror four checked 16-byte scalar operations per 64-byte record.
    U valid=0,invalid=0;
    for (U pass=0;pass<274;++pass) {
        for (U j=0;j<4;++j) {
            const U offset=(pass%4)*64+j*16;
            const auto idx=CheckedScalarIndex(p.resources[0],offset,16);
            if(idx){assert(*idx==offset/4 && offset<=112);++valid;}
            else {assert(offset>112);++invalid;}
        }
    }
    assert(valid+invalid==1096 && valid && invalid);
    assert(CheckedScalarIndex(p.resources[0],115,16)==28);
    for (U n : {0u,1u,12u,128u,~0u})assert(!CheckedScalarIndex(p.resources[0],0,n));
    assert(!CheckedScalarIndex(p.resources[0],116,16));
    assert(!CheckedScalarIndex(p.resources[0],~0u,4));
    assert(!CheckedScalarIndex(p.resources[1],0,4));
    auto single=ResolveBinding(rs[1],initial,t.reader());
    assert(single&&single.resources[0].words==p.resources[1].words);
    auto constant=ResolveBinding(rs[4],{},{});
    assert(constant&&constant.resources[0].Words().size()==4);
}
void sparse() {
    Synthetic t;
    auto x=table(Kind::Image,4,0);
    x.words[0]={Source::UserSGPR,3};
    x.words[1]={Source::Constant,99};
    x.words[3]=x.words[2];
    x.words[4]={Source::RootWord,5,0};
    x.words[5]={Source::RootWord,6,0};
    x.words[6]=x.words[7];
    auto p=ResolveBinding(x,initial,t.reader());
    assert(p&&p.resources[0].words[1]==99&&p.resources[0].words[2]==p.resources[0].words[3]);
    const std::vector<std::pair<Wide,U>> expected{{0x4014,2},{0x10008,1},{0x1001c,1}};
    assert(t.reads==expected);
    t.reads.clear();
    // A denied second root prevents any first-root reads.
    auto reader=t.reader();
    reader.extent=[](U,Kind,U root,Wide)->std::optional<Wide>{if(root==4)return {};return 64;};
    fail(ResolveBinding(x,initial,reader),Error::NoExtent);
    assert(t.reads.empty());
}
void bounds() {
    auto x=table(Kind::Image,0,0);
    Synthetic t;
    auto u=initial;
    u[0]=0;
    fail(ResolveBinding(x,u,t.reader()),Error::BadAddress);
    u[0]=0x4002;
    fail(ResolveBinding(x,u,t.reader()),Error::Misaligned);
    u[1]=256;u[0]=0;
    fail(ResolveBinding(x,u,t.reader()),Error::Overflow);
    u[1]=255;u[0]=0xfffffff0;
    fail(ResolveBinding(x,u,t.reader()),Error::Overflow);
    assert(!t.checks && t.reads.empty());
    for(Wide n=0;n<32;++n) {
        t.space=n;fail(ResolveBinding(x,initial,t.reader()),Error::ShortRange);
    }
    t.space=~Wide{0};
    fail(ResolveBinding(x,initial,t.reader()),Error::Overflow);
    t.space=32;
    fail(ResolveBinding(x,initial,t.reader(),{31,1024}),Error::Limit);
    auto reader=t.reader();reader.extent={};
    fail(ResolveBinding(x,initial,reader),Error::NoExtent);
    reader=t.reader();reader.read={};
    fail(ResolveBinding(x,initial,reader),Error::NoReader);
    assert(t.reads.empty());
    assert(ResolveBinding(x,initial,t.reader(),{32,32}));
    auto dyn=ResolveBinding(root(0,16,true),initial,t.reader(),{19,1024});
    assert(dyn&&dyn.resources[0].byte_length==16);
    assert(CheckedScalarIndex(dyn.resources[0],0,16)==0);
    assert(!CheckedScalarIndex(dyn.resources[0],4,16));
    // Only exactly four bytes remain in the 40-bit guest address space.
    u[0]=0xfffffffc;
    reader.extent=[](U,Kind,U,Wide base)->std::optional<Wide>{assert(base==limit-4);return 4;};
    assert(ResolveBinding(root(0,4),u,reader));
    reader.extent=[](U,Kind,U,Wide)->std::optional<Wide>{return 5;};
    fail(ResolveBinding(root(0,4),u,reader),Error::Overflow);
}
void liverpool_raw_buffers() {
    constexpr BindingLimits options{.liverpool_raw_buffers=true};
    Synthetic t;
    auto b=table(Kind::Buffer,4,0);
    b.min_bytes=16;
    std::array<U,4> v{0x2000, (16u<<16)|3, 5, 0x20027204u};
    auto read=t.reader();
    read.read=[&](U,U low,Wide base,std::span<U> out) {
        assert(low==4 && base==initial[4] && out.size()<=v.size());
        std::copy_n(v.begin(),out.size(),out.begin());
        return out.size();
    };
    auto direct=b;
    for (U j=0;j<4;++j) direct.words[j]={Source::UserSGPR,j};
    for(U padding=0;padding<256;++padding) {
        v[1]=(16u<<16)|(padding<<8)|3u;
        if (padding) fail(ResolveBinding(b,initial,read),Error::Overflow);
        for(const auto& plan : {ResolveBinding(b,initial,read,options),
                                ResolveBinding(direct,v,read,options)}) {
            assert(plan && plan.resources.size()==1);
            const auto& x=plan.resources.front();
            assert(x.address==0x300002000ull && x.byte_length==80 && x.buffer->stride==16);
            assert(x.words[1]==v[1] && plan.flat_words[x.flat_dword+1]==v[1]);
        }
    }
    // A real crossing of the guest boundary and a changed selector cannot
    // borrow a previously valid descriptor's range.
    v={0xfffffff0u,0x1ffu,32,0};
    fail(ResolveBinding(b,initial,read,options),Error::Overflow);
    v={0x2002,0x1ffu,16,0};
    fail(ResolveBinding(b,initial,read,options),Error::BadBuffer);
    v={0x2000,0x103,16,0};
    t.space=15;
    fail(ResolveBinding(b,initial,read,options),Error::ShortRange);
    t.space=256;
    b.formatted=true;
    fail(ResolveBinding(b,initial,read,options),Error::Overflow);
    b.formatted=false;
    direct.words[2]={Source::Constant,16};
    fail(ResolveBinding(direct,v,read,options),Error::Overflow);
    std::swap(direct.words[0],direct.words[3]);
    fail(ResolveBinding(direct,v,read,options),Error::Overflow);
    auto tagged=initial;
    tagged[5]=0x100;
    fail(ResolveBinding(b,tagged,read,options),Error::Overflow);
    fail(ResolveBinding(root(4,4),tagged,read,options),Error::Overflow);
}
void bounded_open_ended() {
    Synthetic t;
    constexpr BindingLimits enabled{.max_buffer_bytes=128,.bounded_open_ended=true};
    auto r=constants(Kind::Buffer,{0x2000,0,~0u,0x2000c004u});
    r.min_bytes=64;
    std::array rows{Binding{r,7,{}}};
    auto& row=rows.front();
    const auto resolve=[&] { return ResolveBindings(rows,{},t.reader(),enabled); };
    const auto generic=ResolveBinding(r,{},t.reader(),enabled);
    assert(generic && generic.resources[0].byte_length==128 && !generic.resources[0].bounded_open_ended);
    const auto off=ResolveBindings(rows,{},t.reader());
    assert(off && off.resources[0].byte_length==t.space && !off.resources[0].bounded_open_ended);
    for (const auto bytes:{63u,64u,65u,4096u}) {
        t.space=bytes;
        const auto plan=resolve();
        if (bytes<64) { fail(plan,Error::ShortRange); continue; }
        assert(plan && plan.resources[0].bounded_open_ended && plan.resources[0].byte_length==64);
        assert(plan.parameters.bytes[7]==64 && plan.parameters.stride[7]==0);
        assert(plan.resources[0].buffer->byte_length==~0u && plan.flat_words[BindingDword(0)+2]==~0u);
        assert(CheckedScalarIndex(plan.resources[0],60,4)==15);
        assert(!CheckedScalarIndex(plan.resources[0],64,4));
    }
    auto small=enabled;
    small.max_buffer_bytes=63;
    fail(ResolveBindings(rows,{},t.reader(),small),Error::Limit);
    row.resource.dynamic=true;
    row.checked_raw_only=true;
    assert(!resolve().resources.at(0).bounded_open_ended);
    row.index_only=true;
    assert(resolve().resources.at(0).bounded_open_ended);
    row.resource.words[1].value=1u<<16;
    assert(!resolve().resources.at(0).bounded_open_ended);
    row.resource.words[1].value=0;
    row.resource.words[2].value=256;
    auto finite=resolve();
    assert(finite && !finite.resources[0].bounded_open_ended && finite.resources[0].byte_length==128);
    row.resource.words[2].value=63;
    fail(resolve(),Error::ShortRange);
    row.resource=r;
    row.index_only=row.checked_raw_only=false;
    for (auto minimum : {0u,3u,63u}) {
        row.resource.min_bytes=minimum;
        assert(!resolve().resources.at(0).bounded_open_ended);
    }
    row.resource=r;
    row.resource.formatted=true;
    assert(!resolve().resources.at(0).bounded_open_ended);
    row.resource=r;
    row.resource.words[1].value=1u<<31;
    fail(resolve(),Error::BadBuffer);
    row.resource.words[1].value=255;
    fail(resolve(),Error::Overflow); // The declared range crosses the 40-bit boundary.
    row.resource=r;
    row.resource.words[0].value+=2;
    fail(resolve(),Error::BadBuffer);
}
// A nonempty raw buffer shorter than its proven read prefix is accepted
// only on request, marked short_padded, and authorized for its own range.
void pad_short() {
    Synthetic t;
    constexpr BindingLimits padded{.pad_short_buffers=true};
    auto r=constants(Kind::Buffer,{0x2000,0,48,0x2000c004u});
    r.min_bytes=64;
    fail(ResolveBinding(r,{},t.reader()),Error::ShortRange);
    auto p=ResolveBinding(r,{},t.reader(),padded);
    assert(p && p.resources[0].short_padded && p.resources[0].byte_length==48);
    assert(p.resources[0].address==0x2000 && p.parameters.bytes[1]==48 && !p.resources[0].dummy);
    t.space=40; // The mapping must still cover the real range.
    fail(ResolveBinding(r,{},t.reader(),padded),Error::ShortRange);
    t.space=256;
    r.words[2].value=64; // Long enough: never marked.
    p=ResolveBinding(r,{},t.reader(),padded);
    assert(p && !p.resources[0].short_padded && p.resources[0].byte_length==64);
    r.words[2].value=48;
    r.formatted=true; // Typed loads are not covered.
    fail(ResolveBinding(r,{},t.reader(),padded),Error::ShortRange);
    r.formatted=false;
    r.words[2].value=0; // An empty bound range reads all zeros (R494).
    fail(ResolveBinding(r,{},t.reader()),Error::ShortRange);
    p=ResolveBinding(r,{},t.reader(),padded);
    assert(p && p.resources[0].short_padded && p.resources[0].dummy && !p.resources[0].byte_length);
    assert(!p.resources[0].address && p.parameters.bytes[1]==0);
    r.formatted=true;
    fail(ResolveBinding(r,{},t.reader(),padded),Error::ShortRange);
    auto null=constants(Kind::Buffer,{}); // A null descriptor is never padded.
    null.min_bytes=4;
    fail(ResolveBinding(null,{},{},padded),Error::ShortRange);
}
void buffers() {
    Synthetic t;
    auto buf=constants(Kind::Buffer,{0x2000,8u<<16,16,0});
    buf.min_bytes=16;buf.dynamic=true;buf.formatted=true;t.space=97;
    auto p=ResolveBinding(buf,initial,t.reader(),{128,80});
    assert(p&&p.resources[0].buffer->byte_length==128&&p.resources[0].byte_length==80);
    assert(p.parameters.stride[1]==8&&p.parameters.bytes[1]==80&&p.resources[0].address==0x2000);
    t.space=15;
    fail(ResolveBinding(buf,{},t.reader()),Error::ShortRange);
    t.space=128;
    fail(ResolveBinding(buf,{},t.reader(),{32,15}),Error::Limit);
    t.space=256;
    p=ResolveBinding(buf,{},t.reader());
    assert(p&&p.resources[0].byte_length==128);
    auto null=constants(Kind::Buffer,{});
    p=ResolveBinding(null,{},{});
    assert(p&&p.resources[0].dummy&&p.resources[0].buffer->unbound&&p.parameters.bytes[1]==0);
    assert(!CheckedScalarIndex(p.resources[0],0,4));
    null.min_bytes=4;
    fail(ResolveBinding(null,{},{}),Error::ShortRange);
    buf.words[2].value=0;
    fail(ResolveBinding(buf,{},t.reader()),Error::ShortRange);
    buf.min_bytes=0;
    assert(ResolveBinding(buf,{},{}).resources.at(0).dummy);
    buf.words[1].value=0;
    for(U i=1;i<4;++i) {
        buf.words[2].value=i;
        auto small=ResolveBinding(buf,{},t.reader());
        assert(small&&small.resources[0].byte_length==i&&!CheckedScalarIndex(small.resources[0],0,4));
    }
    buf.min_bytes=4;
    fail(ResolveBinding(buf,{},t.reader()),Error::ShortRange);
    buf.words[2].value=16384;
    buf.words[1].value=1u<<31;
    fail(ResolveBinding(buf,{},t.reader()),Error::BadBuffer);
    buf.words[1].value=0;buf.words[0].value=0x4002;
    fail(ResolveBinding(buf,{},t.reader()),Error::BadBuffer);
    buf.words[0].value=0xfffffffc;buf.words[1].value=65535;
    fail(ResolveBinding(buf,{},t.reader()),Error::BadBuffer);
    buf.words[1].value=255;
    fail(ResolveBinding(buf,{},t.reader()),Error::Overflow);
    buf.words[0].value=0;buf.words[1].value=256;
    fail(ResolveBinding(buf,{},t.reader()),Error::Overflow);
    // Buffer obtained by reading one exact descriptor. No buffer payload read.
    auto reader=t.reader();
    reader.read=[](U,U,Wide address,std::span<U> out)->std::size_t {
        assert(address==0x8010&&out.size()==4);
        out[0]=0x6000;out[1]=0;out[2]=64;out[3]=0;
        return out.size();
    };
    buf=table(Kind::Buffer,2,4);
    p=ResolveBinding(buf,initial,reader);
    assert(p&&p.resources[0].address==0x6000&&p.parameters.bytes[1]==64);
    reader.extent=[](U,Kind k,U,Wide)->std::optional<Wide>{
        if(k==Kind::Buffer)return {};return 128;
    };
    fail(ResolveBinding(buf,initial,reader),Error::NoExtent);
}
void callback_failures() {
    Synthetic t;
    auto x=table(Kind::Image,0,0);
    auto r=t.reader();
    for(auto n:{0u,1u,7u,9u,~0u}) {
        r.read=[n](U,U,Wide,std::span<U> w){w[0]=123;return n;};
        fail(ResolveBinding(x,initial,r),Error::ShortRead);
    }
    r.read=[](U,U,Wide,std::span<U>)->std::size_t{throw std::runtime_error("copy denied");};
    fail(ResolveBinding(x,initial,r),Error::Callback);
    r.extent=[](U,Kind,U,Wide)->std::optional<Wide>{throw 1;};
    fail(ResolveBinding(x,initial,r),Error::Callback);
    // A callback can mutate its caller's source arrays but cannot redirect
    // the already snapshotted plan or the approved user base.
    auto user=initial;std::array rs{x,x};
    r=t.reader();
    r.extent=[&](U,Kind,U,Wide base)->std::optional<Wide> {
        assert(base==0x4000);
        user[0]=~0u;
        rs[1].words[0].value=~0u;
        return 32;
    };
    auto result=ResolveBindings(rs,user,r);
    assert(result && result.parameters.user[0]==0x4000 && result.resources[0].words==result.resources[1].words);
    assert(t.reads.size()==1&&t.reads[0].first==0x4000);
    // A second draw cannot borrow the old address or its first authorization.
    r=t.reader();user[0]=0;
    fail(ResolveBinding(x,user,r),Error::BadAddress);
}
void invalid() {
    Synthetic t;
    assert(BindingDword(0)==16&&BindingDwords(0)==16&&BindingDwords(10000)==0);
    auto none=ResolveBindings(std::span<const Resource>{},{},{});
    assert(none&&none.resources.empty()&&none.flat_words.size()==16);
    auto x=table(Kind::Image,4,0);
    fail(ResolveBinding(x,std::span(initial).first(5),t.reader()),Error::BadRegister);
    fail(ResolveBinding(x,std::array<U,17>{},t.reader()),Error::BadRegister);
    x.words[2].root_sgpr=3;fail(ResolveBinding(x,initial,t.reader()),Error::BadRegister);
    x.words[2].root_sgpr=~0u;fail(ResolveBinding(x,initial,t.reader()),Error::BadRegister);
    x.words[2]={Source::RootWord,~0u,4};fail(ResolveBinding(x,initial,t.reader()),Error::Overflow);
    x.words[2]={Source::UserSGPR,6};fail(ResolveBinding(x,initial,t.reader()),Error::BadRegister);
    x.words[2]={Source::Constant,0,0};fail(ResolveBinding(x,initial,t.reader()),Error::BadPlan);
    x.word_count=9;fail(ResolveBinding(x,initial,t.reader()),Error::BadPlan);
    x=table(Kind::Image,0,0);
    fail(ResolveBindings(std::array{root(0,16),x},initial,t.reader()),Error::BadPlan);
    fail(ResolveBindings(std::array{root(),root()},initial,t.reader()),Error::BadPlan);
    fail(ResolveBinding(root(1),initial,t.reader()),Error::BadPlan);
    fail(ResolveBinding(root(0,0),initial,t.reader()),Error::BadPlan);
    fail(ResolveBinding(root(0,5),initial,t.reader()),Error::BadPlan);
    auto raw=root();raw.min_bytes=Wide{1}<<32;
    fail(ResolveBinding(raw,initial,t.reader()),Error::Overflow);
    std::vector<Resource> many(kMaxBindingResources+1);
    fail(ResolveBindings(many,initial,t.reader()),Error::Limit);
    auto zero=constants(Kind::Sampler,{});
    std::array<Binding,2> bindings{Binding{zero,5,{}},Binding{zero,5,{}}};
    fail(ResolveBindings(bindings,initial,t.reader()),Error::BadSlot);
    bindings[1].slot=16;fail(ResolveBindings(bindings,initial,t.reader()),Error::BadSlot);
    bindings[1]={root(),0,{}};fail(ResolveBindings(bindings,initial,t.reader()),Error::BadSlot);
    bindings[1].slot=kBufferSlots;fail(ResolveBindings(bindings,initial,t.reader()),Error::BadSlot);
    assert(!t.checks&&t.reads.empty());
    bindings[1].slot=5;auto p=ResolveBindings(bindings,initial,t.reader());
    assert(p&&p.parameters.bytes[5]==64&&p.resources[0].flat_dword==16&&p.resources[1].flat_dword==24);
}
void boundaries() {
    Synthetic t;
    auto dyn=root(0,4,true);
    for (U n=4;n<=256;++n) {
        t.space=n;
        auto plan=ResolveBinding(dyn,initial,t.reader());
        assert(plan && plan.parameters.bytes[1]==(n&~3u));
        auto& b=plan.resources[0];
        for (U width : {4u,8u,16u,32u,64u}) {
            for (U offset=0;offset<=260;++offset) {
                auto i=CheckedScalarIndex(b,offset,width);
                bool ok=Wide{offset&~3u}+width<=n;
                assert(bool(i)==ok && (!ok || *i==offset/4));
            }
        }
    }
    // A plan whose last root has no indirect words must still blame the
    // correct consumer if there is no exact descriptor read callback.
    auto reader=t.reader();
    reader.read={};
    auto p=ResolveBindings(std::array{table(Kind::Image,0,0),root(4)},initial,reader);
    fail(p,Error::NoReader);
    assert(p.error_resource==0);

    auto malformed=table(Kind::Image,0,0);
    malformed.words[0].source=static_cast<Source>(255);
    fail(ResolveBinding(malformed,initial,t.reader()),Error::BadPlan);
    malformed.kind=static_cast<Kind>(255);
    fail(ResolveBinding(malformed,initial,t.reader()),Error::BadPlan);
    malformed=root(0);
    malformed.words[0].value=~1u;
    malformed.words[1].value=~0u;
    fail(ResolveBinding(malformed,initial,t.reader()),Error::BadRegister);
    malformed=root(0); malformed.formatted=true;
    fail(ResolveBinding(malformed,initial,t.reader()),Error::BadPlan);

    // Fill all three physical slot spaces simultaneously. Only approved
    // descriptors may be read and each contiguous range is read once.
    std::vector<Resource> rs;
    for (U i=0;i<kBufferSlots-1;++i) rs.push_back(constants(Kind::Buffer,{}));
    for (U i=0;i<128;++i) rs.push_back(table(Kind::Image,0,i*8));
    for (U i=0;i<16;++i) rs.push_back(table(Kind::Sampler,0,i*4));
    assert(rs.size()==kMaxBindingResources);
    t.space=4096;
    t.reads.clear();
    p=ResolveBindings(rs,initial,t.reader());
    assert(p && p.flat_words.size()==BindingDwords(kMaxBindingResources));
    assert(t.reads.size()==128);
    for (U i=0;i<128;++i) assert(t.reads[i].first==initial[0]+32*i && t.reads[i].second==8);
    assert(p.resources.at(kBufferSlots-2).slot==kBufferSlots-1);
    assert(p.resources.at(kBufferSlots-1+127).slot==127);
    assert(p.resources.back().slot==15);
    assert(p.resources.back().flat_dword+8==p.flat_words.size());
    t.reads.clear();
    rs.back()=table(Kind::Image,0,0);
    fail(ResolveBindings(rs,initial,t.reader()),Error::BadSlot);
    assert(t.reads.empty());

    // Last possible dword below 4 GiB. The callback receives a byte
    // address and no user-space pointer even when the root spans 4 GiB.
    t.space=~0u;
    auto edge=table(Kind::Sampler,0,0);
    for(U i=0;i<4;++i) edge.words[i]={Source::RootWord,(~0u/4)-1,0};
    p=ResolveBinding(edge,initial,t.reader(),{~0u,~0u});
    assert(p && t.reads.size()==1 && t.reads[0].second==1);
    assert(t.reads[0].first==Wide{initial[0]}+((Wide{1}<<32)-8));
    edge.words[0].value++;
    fail(ResolveBinding(edge,initial,t.reader(),{~0u,~0u}),Error::Overflow);
}
void adjacent() {
    Synthetic source;
    source.space=2048;
    std::vector<Resource> resources;
    for(U i=0;i<20;++i)resources.push_back(table(Kind::Image,0,8*i));
    resources.push_back(table(Kind::Sampler,0,8));
    resources.push_back(table(Kind::Sampler,0,161));
    resources.push_back(table(Kind::Sampler,2,165));
    const auto separate=ResolveBindings(resources,initial,source.reader());
    assert(separate && source.reads.size()==22);
    auto batch=source.reader();
    batch.batch_adjacent_words=true;
    std::vector<std::pair<Wide,U>> reads;
    batch.read=[&](U,U,Wide address,std::span<U> words) {
        reads.emplace_back(address,words.size());
        for(U i=0;i<words.size();++i)words[i]=U(address/4+i);
        return words.size();
    };
    const auto grouped=ResolveBindings(resources,initial,batch);
    assert(grouped && grouped.flat_words==separate.flat_words);
    const std::vector<std::pair<Wide,U>> expected{
        {initial[0],128},{initial[0]+512,32},{initial[0]+644,4},{initial[2]+660,4}};
    assert(reads==expected);
    batch.read=[](U,U,Wide,std::span<U> words){return words.size()-1;};
    fail(ResolveBindings(resources,initial,batch), Error::ShortRead);
    batch.read={};
    fail(ResolveBindings(resources,initial,batch), Error::NoReader);
}
void single_descriptor() {
    for (U case_id = 0; case_id < 4096; ++case_id) {
        const auto k = static_cast<Kind>(case_id % 4);
        auto r = k == Kind::RootMemory ? root(0, 64, bool(case_id & 16)) :
                 k == Kind::Buffer ? constants(k, {0x4000, 16u << 16, 16, 0x20027204}) :
                 table(k, 0, (case_id >> 2) & 31);
        auto users = initial;
        if (case_id & 256) users[0] = 0x4002;
        if (k != Kind::RootMemory && (case_id & 512))
            r.words[0] = {Source::RootWord, 3, 2};
        if (k != Kind::RootMemory && (case_id & 1024))
            r.words[1] = {Source::UserSGPR, 1};
        if ((case_id & 2048) && k == Kind::Image)
            r.words[7] = {Source::RootWord, ~0u, 4};
        const BindingLimits limits{case_id & 32 ? 512u : 192u, case_id & 64 ? 512u : 96u};
        for (int mode = 0; mode < 5; ++mode) {
            Synthetic slow_src, fast_src;
            slow_src.space = fast_src.space = case_id & 128 ? 256 : 96;
            auto slow_reader = slow_src.reader();
            auto fast_reader = fast_src.reader();
            slow_reader.batch_adjacent_words = fast_reader.batch_adjacent_words = case_id & 32;
            if (mode == 1) slow_reader.extent = fast_reader.extent = {};
            if (mode == 2) slow_reader.read = fast_reader.read = {};
            if (mode == 3) slow_reader.read = fast_reader.read = [](U, U, Wide, std::span<U>) {
                return std::size_t{};
            };
            if (mode == 4) slow_reader.read = fast_reader.read = [](U, U, Wide, std::span<U>) -> std::size_t {
                throw std::runtime_error("synthetic");
            };
            const auto slow = ResolveBinding(r, users, slow_reader, limits);
            Error error = Error::None;
            const auto fast = ResolveSingleBinding(r, users, fast_reader, limits, &error);
            assert(error == slow.error && bool(fast) == bool(slow));
            assert(slow_src.checks == fast_src.checks && slow_src.reads == fast_src.reads);
            if (!fast) continue;
            const auto& a = slow.resources.front();
            const auto& b = *fast;
            assert(a.words == b.words && a.word_count == b.word_count && a.flat_dword == b.flat_dword);
            assert(a.address == b.address && a.slot == b.slot && a.byte_length == b.byte_length &&
                   a.dummy == b.dummy && a.bounded_open_ended == b.bounded_open_ended);
            assert(a.provenance.words == b.provenance.words && a.provenance.kind == b.provenance.kind &&
                   a.provenance.min_bytes == b.provenance.min_bytes);
            assert(a.buffer.has_value() == b.buffer.has_value());
            if (a.buffer)
                assert(a.buffer->byte_length == b.buffer->byte_length && a.buffer->address == b.buffer->address &&
                       a.buffer->num_records == b.buffer->num_records && a.buffer->stride == b.buffer->stride &&
                       a.buffer->unbound == b.buffer->unbound);
        }
    }
}
int main() {
    single_descriptor();
    adjacent();
    boundaries();
    bounded_open_ended();
    pad_short();
    flat();sparse();bounds();buffers();liverpool_raw_buffers();callback_failures();invalid();
    std::puts("checked synthetic binding tests passed");
}
