#include <armgt/direct/air.hpp>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Code = std::vector<U>;
constexpr U V(U n) { return 256+n; }
constexpr U Mov(U dst, U src) { return 0x7e000200 | (dst<<17) | src; }
constexpr U Pair(U opcode, U dst, U src) {
    return (0x17du<<23) | (dst<<16) | (opcode<<8) | src;
}
constexpr U Export(U a, U b, U c, U d) { return a | (b<<8) | (c<<16) | (d<<24); }
constexpr U Choose(U first, U fallback) { return first | (fallback<<9) | (106<<18); }

// A synthetic depth comparison with a defined 0.5 fallback. User SGPRs
// s12:14 provide reference, x and y. The second channel reports any fault.
Code Shader() {
    return {
        Mov(0,12), Mov(1,13), Mov(2,14),
        Mov(6,128),
        0xf0000000u | (40u<<18) | (3u<<16) | (1u<<8) | 1u, (2u<<21) | (5u<<8),
        0xbf8c0000u,
        (27u<<25) | (7u<<17) | (6u<<9) | 129u,
        0x7c000000u | (197u<<17) | (7u<<9) | 128u,
        0xd0000000u | (256u<<17) | 8u, Choose(V(5),240),
        0xd0000000u | (256u<<17) | 9u, Choose(128,242),
        0xf800180fu, Export(8,9,8,9), 0xbf810000u,
    };
}

FragmentState State(bool sparse = true, bool zero = false) {
    FragmentState s{};
    s.io.spi_color_format = 9;
    s.io.shader_mask = s.io.target_mask = 15;
    s.io.targets[0] = IoTarget::Float;
    s.user_sgprs = 15;
    s.resolve_image = [=](const Resource&, bool cmp, bool array) -> std::optional<ImageView> {
        if (!cmp || array) return std::nullopt;
        return ImageView{ImageKind::D2,ImageScalar::Depth,zero,sparse};
    };
    return s;
}

void Reject(const Code& code, FragmentState state = State()) {
    static U count = 0;
    ++count;
    const auto msl = CompileFragment(code,state);
    if (msl || msl.failure != Failure::Image)
        std::fprintf(stderr,"mutation %u got %u at %u %s\n",
                     count,U(msl.failure),msl.error_pc,msl.reason.c_str());
    assert(!msl && msl.failure == Failure::Image && msl.msl.empty() && msl.bindings.empty());
    const auto air = air::Build(code,state);
    assert(!air && air.entries.size()==1 && air.entries.front().failure == Failure::Image);
}

void RejectAt(U pos, U word) {
    auto code = Shader();
    code.at(pos) = word;
    Reject(code);
}

void InactiveFeedback() {
    auto code = Shader();
    code[10] = Choose(V(5),242); // exactly +1.0 on a fault
    for (const auto profile : {InactiveImage::EmptyDescriptor, InactiveImage::R8Feedback}) {
        auto state = State();
        state.resolve_image = [=](const Resource&, bool, bool) {
            return ImageView{ImageKind::D2,ImageScalar::Depth,false,false,false,profile};
        };
        const auto msl = CompileFragment(code,state);
        const auto ir = air::Build(code,state);
        assert(msl && ir && msl.bindings.size() == 2);
        assert(msl.bindings[0].metadata_only && msl.bindings[1].metadata_only);
        assert(msl.msl.find("sample_compare(") == std::string::npos);
        assert(ir.ir.find("sample_compare") == std::string::npos);
        Reject(Shader(),state); // observed profile does not cover a 0.5 fallback
        const auto reject = [&](U index, U word) {
            auto bad = code;
            bad.at(index) = word;
            Reject(bad,state);
        };
        reject(3,Mov(6,129));                  // stale high bit or fault
        reject(4,code[4] & ~(1u<<17));        // TFE alone
        reject(4,code[4] | (1u<<14));         // DA
        reject(6,code[6] | 1u);               // outstanding sample
        reject(7,(code[7] & ~511u) | 130u);   // observe another bit
        reject(14,Export(8,9,6,9));           // raw status escapes
        auto divergent = code;
        divergent.insert(divergent.begin()+3,Pair(4,126,12));
        divergent.insert(divergent.begin()+14,Pair(4,126,193));
        Reject(divergent,state); // nonuniform EXEC across the sample
        auto branch = code;
        branch.insert(branch.begin()+3,0xbf880001u);
        Reject(branch,state); // possible entry after the clear
    }
}

void MaskProof() {
    auto code = Shader();
    // Restrict EXEC and skip the sample on inactive lanes. A subsequent
    // restore guarantees overwrite of both potentially dirty registers.
    code.insert(code.begin()+3,{Pair(36,16,126),0xbf880008u});
    code.insert(code.begin()+13,{Pair(4,126,16),Mov(5,128),Mov(6,128)});
    code[19] = Export(8,9,5,6);
    auto good = CompileFragment(code,State());
    if (!good) std::fprintf(stderr,"restore failed %u at %u %s\n",
                            U(good.failure),good.error_pc,good.reason.c_str());
    assert(good && air::Build(code,State()));
    auto lost = code;
    lost[13] = Pair(4,126,18); // Unrelated mask may leave original lanes dirty.
    Reject(lost);
    lost = code;
    lost.insert(lost.begin()+13,Pair(4,16,128)); // Saved EXEC overwritten.
    Reject(lost);
    lost = code;
    lost.insert(lost.begin()+4,Pair(4,126,18)); // New EXEC could widen.
    Reject(lost);
    lost = code;
    lost[15] = Mov(6,V(6)); // Masked read-modify-write of raw status.
    Reject(lost);
}
} // namespace

int main(int argc, char** argv) {
    using namespace armgt::direct;
    const auto code = Shader();
    const auto state = State();
    const auto msl = CompileFragment(code,state);
    if (!msl) std::fprintf(stderr,"sample failed %u at %u %s\n",
                           U(msl.failure),msl.error_pc,msl.reason.c_str());
    assert(msl && msl.msl.find(".sparse_sample_compare(") != std::string::npos);
    assert(msl.msl.find("uint(!tap.resident())") != std::string::npos);
    const auto mod = air::Build(code,state);
    assert(mod && mod.ir.find("air.sample_compare_depth_2d.f32") != std::string::npos);
    assert(mod.ir.find("and i8 ") != std::string::npos && mod.ir.find("zext i8 ") != std::string::npos);
    const auto known = CompileFragment(code,State(false,true));
    assert(known && known.msl.find(".sample_compare(") != std::string::npos);
    assert(known.msl.find(".sparse_sample_compare(") == std::string::npos);
    Reject(code,State(false,false));
    Reject(code,State(true,true));
    RejectAt(3,Mov(6,129));                       // stale status on success
    RejectAt(3,Mov(4,128));                       // wrong status register
    RejectAt(4,code[4] & ~1u);                    // unsupported instruction variant
    RejectAt(4,code[4] & ~(1u<<17));              // LWE absent
    RejectAt(6,code[6] | 1u);                     // outstanding image result
    RejectAt(7,(code[7] & ~511u) | 130u);         // bit 1 observed
    RejectAt(8,code[8] ^ (7u<<17));               // comparison reversed
    RejectAt(10,Choose(V(5),V(6)));               // raw status leaks into fallback
    RejectAt(10,Choose(V(5),V(5)));               // failed data leaks into fallback
    RejectAt(10,Choose(V(5),240) ^ (90u<<18));    // wrong condition pair
    RejectAt(14,Export(8,9,5,9));                 // later use of failed data
    RejectAt(14,Export(8,9,6,9));                 // later use of upper status bits
    MaskProof();
    InactiveFeedback();
    if (argc == 2) {
        const std::string prefix = argv[1];
        std::ofstream(prefix+".metal") << msl.msl;
        std::ofstream(prefix+".ll") << mod.ir;
    }
    std::puts("sparse depth status checks passed");
}
