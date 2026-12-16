#include <armgt/direct/air.hpp>

#include <cassert>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Code = std::vector<U>;
constexpr U Move(U v, U src) { return 0x7e000200u | (v<<17) | src; }
constexpr U Tap(U op, U flags) { return 0xf0000100u | (op<<18) | flags; }
constexpr U da = 1u<<14;
constexpr U sampler = 2u<<21;
constexpr U dest = 6u<<8;
constexpr U packed = 0x06060606u;
Code Fixture(U op, U flags, bool masked) {
    Code code{Move(6,242)};
    if (masked) {
        // A user-supplied mask leaves the prior one intact on inactive lanes.
        code.push_back(0xbefe040cu);
    }
    code.insert(code.end(),{Tap(op,flags),sampler|dest,0xbf8c0000u});
    if (masked) code.push_back(0xbefe04c1u); // restore all EXEC bits
    code.insert(code.end(),{0xf800180fu,packed,0xbf810000u});
    return code;
}
FragmentState State() {
    FragmentState s{};
    s.user_sgprs = 14;
    s.io.spi_color_format = 9;
    s.io.shader_mask = s.io.target_mask = 15;
    s.io.targets[0] = IoTarget::Float;
    s.resolve_image = [](const Resource&, bool, bool) {
        return ImageView{ImageKind::D2,ImageScalar::Depth,false,false,true};
    };
    return s;
}
void Check(Code code, bool masked) {
    const auto s=State();
    const auto msl=CompileFragment(code,s);
    const auto ir=air::Build(code,s);
    assert(msl && ir && msl.bindings.size()==2 && msl.images.size()==1);
    for (const auto& b:msl.bindings) assert(b.metadata_only);
    assert(msl.msl.find("[[texture(")==std::string::npos);
    assert(msl.msl.find("[[sampler(")==std::string::npos);
    assert(ir.ir.find("air.texture")==std::string::npos);
    assert(ir.ir.find("air.sampler")==std::string::npos);
    assert(ir.ir.find("sample_compare")==std::string::npos);
    assert(!masked || ir.ir.find("select i1")!=std::string::npos);
}
void TestEmpty() {
    auto s=State();
    s.resolve_image=[](const Resource&, bool cmp, bool) {
        return ImageView{ImageKind::D2,cmp ? ImageScalar::Depth : ImageScalar::Float,
                         false,false,false,InactiveImage::EmptyDescriptor};
    };
    for (auto op : {0u,14u,32u,36u,39u,40u,47u}) {
        const U dmask = op == 0 ? 3 : op == 14 ? 8 : op == 32 ? 15 : op == 36 || op == 39 ? 7 : 1;
        const U flags = da | unsigned(op == 32 || op == 40);
        const U low = (Tap(op,flags) & ~0xf00u) | (dmask << 8);
        const U high = dest | (op >= 32 ? sampler : 0u);
        Code code{low,high,0xbf8c0000u,0xf800180fu,packed,0xbf810000u};
        const auto msl=CompileFragment(code,s);
        const auto ir=air::Build(code,s);
        assert(msl && ir && !msl.images.empty());
        for (const auto& b:msl.bindings) assert(b.metadata_only);
        assert(msl.msl.find("[[texture(")==std::string::npos);
        assert(ir.ir.find("air.texture")==std::string::npos);
        assert(InactiveResultCount(msl.images[0].instruction,*msl.bindings[0].image) ==
               unsigned(std::popcount(dmask)));
        if (op != 14) {
            code[1] |= 255u; // address operand overflows the file
            assert(!CompileFragment(code,s) && !air::Build(code,s));
        }
    }
    auto masked=Fixture(32,1,true);
    masked[2] |= 0xe00u;
    masked[7] = 0x09080706u;
    masked.insert(masked.begin()+1,{Move(7,242),Move(8,242),Move(9,242)});
    const auto mod=air::Build(masked,s);
    assert(mod && mod.ir.find("select i1")!=std::string::npos);
    // An actual live descriptor is not an empty view even if the sampler
    // encoding and operation are both supported.
    const auto i=DecodeImage({Format::Mimg,32,0,Tap(32,1),dest|sampler,2});
    assert(i && !InactiveResultCount(*i,{ImageKind::D2,ImageScalar::Float}));
}

void Reject(Code code) {
    const auto s=State();
    assert(CompileFragment(code,s).failure==Failure::Image);
    assert(!air::Build(code,s));
}
} // namespace
int main() {
    TestEmpty();
    for (bool masked:{false,true}) {
        Check(Fixture(40,da|1u,masked),masked);
        Check(Fixture(47,da,masked),masked);
    }
    Reject(Fixture(40,1u,false));
    Reject(Fixture(40,da|1u|(3u<<16),false));
    Reject(Fixture(32,da,false));
    auto truncated=Fixture(40,da|1u,false);
    truncated[2] |= 253u; // R, S, T and array index must fit the VGPR file.
    Reject(truncated);
    auto mixed=Fixture(40,da|1u,false);
    mixed.insert(mixed.begin()+1,{Tap(14,0),dest});
    Reject(mixed);
}
