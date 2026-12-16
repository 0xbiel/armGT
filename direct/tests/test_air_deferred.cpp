// Standalone CPU checks. All shader programs are synthetic.
#include <armgt/direct/air.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Words = std::array<U,4>;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x); std::abort(); } } while (false)

struct Fixture {
    FragmentState state{};
    std::vector<U> code;
    Fixture() {
        state.deferred_merges=true;
        state.user_sgprs=4;
        state.io.spi_color_format=9;
        state.io.shader_mask=state.io.target_mask=15;
        state.io.targets[0]=IoTarget::Float;
        for (U k=0; k<4; ++k) {
            constexpr U src[]{242,240,244,242}; // 1, 0.5, 2, 1
            code.push_back(0x7e000200u | (k<<17) | src[k]);
        }
    }
    void Exec(U pair) { code.push_back(0xbefe0400u | pair); }
    void Add(U dst,U a,U b) { code.push_back((3u<<25) | (dst<<17) | (b<<9) | a); }
    std::string Finish(U first=0) {
        Exec(193); // restore all lanes for export
        code.insert(code.end(), {0xf800180fu,0x03020100u+first*0x01010101u,0xbf810000u});
        auto m=air::Build(code,state);
        CHECK(m && m.entries.size()==1 && !m.entries[0].approximate && m.entries[0].outputs==1);
        return m.ir;
    }
};

// Evaluate the straight-line scalar subset in Chain. Preserve raw bits at
// the select and bitcast boundaries. Reject unknown expressions.
Words Evaluate(const std::string& ir,const Words& masks) {
    const auto entry=ir.find("@armgt_direct_fragment(");
    CHECK(entry!=ir.npos);
    std::istringstream lines(ir.substr(ir.find('\n',entry)));
    std::vector<U> values;
    Words out{};
    U channels=0;
    auto read=[&](const std::string& s) {
        if (s.starts_with("%r")) return values.at(std::stoul(s.substr(2)));
        return U(std::stoll(s));
    };
    for (std::string line;std::getline(lines,line);) {
        if (line.starts_with("  ret ")) {
            CHECK(channels==4);
            return out;
        }
        if (line.empty() || line.back()==':' || line.starts_with("  br label ") ||
            line.starts_with("  br i1 true, ")) continue;
        CHECK(line.starts_with("  %r"));
        const auto eq=line.find(" = ");
        CHECK(eq!=line.npos && std::stoul(line.substr(4,eq-4))==values.size());
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream expr(line.substr(eq+3));
        std::vector<std::string> fields;
        for (std::string s;expr>>s;) fields.push_back(s);
        const auto& op=fields.at(0);
        auto v=[&](std::size_t k){return read(fields.at(k));};
        U value{};
        if (op=="getelementptr") value=read(fields.back());
        else if (op=="load") value=masks.at(v(4));
        else if (op=="bitcast") value=v(2);
        else if (op=="fadd") value=std::bit_cast<U>(std::bit_cast<float>(v(2))+std::bit_cast<float>(v(3)));
        else if (op=="or") value=v(2)|v(3);
        else if (op=="icmp" && fields[1]=="ne") value=v(3)!=v(4);
        else if (op=="select") value=v(2)?v(4):v(6);
        else if (op=="insertelement") {
            CHECK(read(fields.back())==channels);
            out.at(channels++)=v(fields.size()-3);
        } else CHECK(op=="insertvalue");
        values.push_back(value);
    }
    std::abort();
}

void Chain(U count) {
    Fixture p;
    p.Exec(0);
    for (U j=0;j<count;++j) p.Add(0,257,0); // v0 += v1
    p.code.push_back(0xbe8403f2u); // s4 = 1.0, independent of the masked VGPRs
    p.Add(2,4,0);                  // v2 = s4 + v0
    p.Exec(2);
    p.Add(0,244,0);                // v0 += 2
    p.Add(2,242,0);                // v2 = 1 + v0
    const auto ir=p.Finish();
    // At most one merge per destination for each mask.
    U selects=0;
    for (auto pos=ir.find(" = select ");pos!=ir.npos;pos=ir.find(" = select ",pos+1)) ++selects;
    CHECK(selects<=4);
    for (U bits=0;bits<16;++bits) {
        const Words masks{bits&1u,bits&2u,bits&4u,bits&8u};
        // Eager per-write model, including inactive old values.
        float x=1,z=2;
        if (masks[0] || masks[1]) {
            for (U k=0;k<count;++k) x+=0.5f;
            z=1+x;
        }
        if (masks[2] || masks[3]) { x+=2; z=1+x; }
        const Words expected{std::bit_cast<U>(x),std::bit_cast<U>(0.5f),
                             std::bit_cast<U>(z),std::bit_cast<U>(1.0f)};
        CHECK(Evaluate(ir,masks)==expected);
    }
}

void ImageOperands() {
    Fixture p;
    p.state.user_sgprs=16;
    p.state.resolve_image=[](const Resource&,bool,bool) {
        return ImageView{ImageKind::D2,ImageScalar::Float,false};
    };
    p.Exec(0);
    p.Add(0,257,0);
    p.Add(0,257,0);
    // Implicit sample observes coordinates in v0:v1 before export.
    p.code.insert(p.code.end(),{0xf0000000u|(32u<<18)|(15u<<8),
                              (3u<<21)|(1u<<16)|(8u<<8),0xbf8c0000u});
    const auto ir=p.Finish(8);
    const auto entry=ir.find("@armgt_direct_fragment(");
    const auto sample=ir.find("@air.sample_texture",entry);
    CHECK(sample!=ir.npos && ir.find(" = select ",entry)<sample);
}
} // namespace

int main() {
    for (U n : {1u,2u,7u,127u}) Chain(n);
    ImageOperands();
    std::puts("deferred EXEC masking CPU checks passed");
}
