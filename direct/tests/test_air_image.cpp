#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/air_image.hpp>
#include <armgt/direct/air.hpp>

#include <string_view>
#include <cstdio>
#include <cstdlib>
#include <iostream>

using namespace armgt::direct;
using namespace armgt::direct::air;

namespace {
using U = unsigned;
using K = ImageKind;
using S = ImageScalar;
const std::array<std::string, 4> values{"%i0", "%i1", "%i2", "%i3"};
constexpr U ops[]{0, 1, 14, 32, 36, 39, 40, 47, 96};

[[noreturn]] void Fail(const char* expr, int line) {
    std::fprintf(stderr, "air_image:%d failed %s\n", line, expr);
    std::abort();
}
#define CHECK(x) do { if (!(x)) Fail(#x, __LINE__); } while (false)

std::optional<ImageInstruction> Image(U op, U mask, bool array, U flags = 0) {
    return DecodeImage({Format::Mimg, static_cast<std::uint16_t>(op), 0,
        0xf0000000u | (op << 18) | (mask << 8) | (U(array) << 14) | flags, 0, 2});
}

void Extents() {
    const ImageBinding plain{"%tex", "%sm", K::D2, S::Float};
    auto i = Image(32, 10, false).value();
    Builder out;
    auto result = BuildImage(out, i, plain, values);
    CHECK(result && !result->at(0).empty() && !result->at(1).empty() && result->at(2).empty());
    CHECK(out.Body().find(", i32 1\n  " + result->at(1)) != std::string::npos);
    CHECK(out.Body().ends_with(", i32 3\n"));
    const auto declarations = out.Declarations();
    CHECK(BuildImage(out, i, plain, values));
    CHECK(declarations == out.Declarations());
    CHECK(ImageType(plain) == "%struct._texture_2d_t addrspace(1)*");
    CHECK(SamplerType() == "%struct._sampler_t addrspace(2)*");
    CHECK(ImageType({"", "", K::D1, S::Depth}).empty());
    CHECK(ImageType({"", "", static_cast<K>(255), S::UInt}).empty());
    CHECK(ImageType({"", "", K::D2, static_cast<S>(255)}).empty());
    Builder bad;
    CHECK(!BuildImage(bad, i, plain, std::span(values).first(1)));
    i.vaddr = 255;
    CHECK(!BuildImage(bad, i, plain, values));
    i.vaddr = 0;
    i.vdata = 255;
    CHECK(!BuildImage(bad, i, plain, values));
    i.vdata = 0;
    i.opcode = 48;
    CHECK(!BuildImage(bad, i, plain, values));
    i = Image(32, 1, true).value();
    CHECK(!BuildImage(bad, i, {"%t", "%s", K::Cube, S::Float}, values));
    i = Image(40, 1, false, (3u << 16) | 1).value();
    ImageBinding depth{"%dt", "%ds", K::D2, S::Depth};
    CHECK(!BuildImage(bad, i, depth, values));
    CHECK(bad.Body().empty() && bad.Declarations().empty());
    depth.known_zero_status = true;
    result = BuildImage(out, i, depth, values);
    CHECK(result && result->at(1) == "0" && result->at(2).empty());
    i = Image(0, 15, false, 1u << 16).value();
    auto resident = plain;
    resident.known_zero_status = true;
    result = BuildImage(out, i, resident, values);
    CHECK(result && result->at(4) == "0");

    Builder literal;
    i = Image(36, 7, true).value();
    const std::array<std::string, 4> raw{"1065353216", "1073741824", "1", "0"};
    CHECK(BuildImage(literal, i, {"%c", "%s", K::CubeArray, S::Float}, raw));
    CHECK(literal.Body().find("lshr i32") != std::string::npos);
    CHECK(literal.Body().find("bitcast i32 0 to float") != std::string::npos);
    CHECK(literal.Body().find("call <3 x float> @armgt_image_direction") != std::string::npos);
}

void RepeatPixels() {
    const ImageBinding view{"%tex", "%sm", K::D2, S::Float};
    const auto i = Image(32,15,false,1).value();
    Builder plain, wrapped, bad;
    CHECK(BuildImage(plain,i,view,values));
    CHECK(plain.Body().find("fmod") == std::string::npos);
    CHECK(BuildImage(wrapped,i,view,values,true));
    CHECK(wrapped.Body().find("@air.floor.v2f32") != std::string::npos);
    CHECK(wrapped.Body().find("@air.fmod.v2f32") != std::string::npos);
    CHECK(!BuildImage(bad,i,{"%t","%s",K::D2Array,S::Float},values,true));
    CHECK(!BuildImage(bad,i,{"%t","%s",K::D2,S::UInt},values,true));
    for (auto op : {Image(32,15,false),Image(32,15,true,1),Image(32,1,false,1),
                    Image(32,15,false,1|(1u<<16)),Image(39,15,false)})
        CHECK(op && !BuildImage(bad,*op,view,values,true));
    CHECK(bad.Body().empty() && bad.Declarations().empty());
}

void OffsetSamples() {
    FragmentState state{};
    state.user_sgprs = 12;
    state.io.spi_color_format = 9;
    state.io.shader_mask = state.io.target_mask = 15;
    state.io.targets[0] = IoTarget::Float;
    state.resolve_image = [](const Resource&, bool, bool) { return ImageView{K::D2,S::Float}; };
    constexpr auto move = [](U dst, U src) { return 0x7e000200u | (dst<<17) | src; };
    constexpr U op = 0xf0000f00u | (48u<<18);
    constexpr U sample = (2u<<21) | (6u<<8);
    std::array code{move(0,255), 0x013fu, move(1,128), move(2,242), op, sample,
                    0xbf8c0000u, 0xf800180fu, 0x09080706u, 0xbf810000u};
    const auto msl = CompileFragment(code,state);
    const auto ir = Build(code,state);
    CHECK(msl && ir && msl.images.size()==1 && ir.entries[0].images.size()==1);
    CHECK(msl.msl.find("int2(-1, 1)") != std::string::npos);
    CHECK(ir.ir.find("<2 x i32> <i32 -1, i32 1>") != std::string::npos);
    // The load reads integer coordinates and contributes alpha. The offset
    // stays constant across both coordinate conversions and the load.
    constexpr auto cvt = [](U dst, U src) { return (63u<<25) | (dst<<17) | (8u<<9) | (256u+src); };
    std::array scheduled{move(0,255), 0x013fu, move(1,128), move(2,242), cvt(3,1), cvt(4,2),
                         0xf0001700u, (10u<<8) | 3u, 0xbf8c0000u, op, sample, 0xbf8c0000u,
                         0xf800180fu, 0x0a080706u, 0xbf810000u};
    const auto taps = CompileFragment(scheduled,state);
    const auto module = Build(scheduled,state);
    CHECK(taps && module && taps.images.size()==2 && module.entries[0].images.size()==2);
    CHECK(taps.msl.find("int2(-1, 1)") != std::string::npos);
    CHECK(module.ir.find("<2 x i32> <i32 -1, i32 1>") != std::string::npos);
    scheduled[4] = cvt(0,1);
    CHECK(!CompileFragment(scheduled,state) && !Build(scheduled,state));
    scheduled[4] = cvt(3,1);
    scheduled[7] = 3u; // IMAGE_LOAD now overwrites v0.
    CHECK(!CompileFragment(scheduled,state) && !Build(scheduled,state));

    auto proven = msl.images.front().instruction;
    Builder out;
    const ImageBinding view{"%tex","%smp",K::D2,S::Float};
    const std::array<std::string,3> args{"","%x","%y"};
    CHECK(BuildImage(out,proven,view,args));
    CHECK(out.Body().find("i32 %x, i32 0") != std::string::npos);
    CHECK(out.Body().find("i32 %y, i32 1") != std::string::npos);
    Builder rejected;
    CHECK(!BuildImage(rejected,proven,view,std::span(args).first(2)));
    CHECK(!BuildImage(rejected,proven,{"%t","%s",K::D3,S::Float},args));
    proven.offset->x = 8;
    CHECK(!BuildImage(rejected,proven,view,args));
    CHECK(rejected.Body().empty() && rejected.Declarations().empty());
    code[1] = 0x0037u;
    CHECK(!CompileFragment(code,state) && !Build(code,state));
    code[1] = 0x013fu;
    state.resolve_image = [](const Resource&, bool, bool) { return ImageView{K::D2Array,S::Float}; };
    CHECK(!CompileFragment(code,state) && !Build(code,state));
}

void EmptyColorSamples() {
    FragmentState state{};
    state.user_sgprs = 12;
    state.io.spi_color_format = 9;
    state.io.shader_mask = state.io.target_mask = 15;
    state.io.targets[0] = IoTarget::Float;
    constexpr ImageView empty{K::D2,S::Float,false,false,false,InactiveImage::EmptyDescriptor};
    state.resolve_image = [empty](const Resource&, bool, bool) { return empty; };
    constexpr auto op = [](U n, U mask) { return 0xf0000000u | (n<<18) | (mask<<8); };
    constexpr U sample = (2u<<21) | (6u<<8);
    for (bool offset : {false,true}) {
        // A non-array mip-count query and explicit-LOD sample, or a center
        // tap and its proven neighboring tap on the same optional texture.
        std::array code{offset ? op(32,7) : op(14,8), offset ? sample : 6u<<8, 0x7e000281u,
                        op(offset ? 48 : 36,7), sample, 0xbf8c0000u, 0xf800180fu, 0x08080706u, 0xbf810000u};
        const auto msl = CompileFragment(code,state);
        const auto ir = Build(code,state);
        CHECK(msl && ir && msl.images.size()==2 && ir.entries[0].images.size()==2);
        CHECK(msl.msl.find("[[texture(")==std::string::npos);
        CHECK(ir.ir.find("air.texture")==std::string::npos && ir.ir.find("air.sampler")==std::string::npos);
        const auto& tap = msl.images[1].instruction;
        CHECK(InactiveResultCount(tap,empty)==3);
        auto bad = tap;
        bad.vaddr = 254;
        CHECK(!InactiveResultCount(bad,empty));
        bad = tap;
        bad.dmask = 15;
        CHECK(!InactiveResultCount(bad,empty));
        code[3] |= 8u<<8;
        CHECK(!CompileFragment(code,state) && !Build(code,state));
    }
    CHECK(!InactiveResultCount(*Image(32,7,true),empty));
    CHECK(!InactiveResultCount(*Image(32,15,false),empty));
    // One ordinary red-only tap on an exact empty non-array descriptor.
    const std::array red{op(32,1),sample,0xbf8c0000u,0xf800180fu,0x06060606u,0xbf810000u};
    const auto red_ir = Build(red,state);
    const auto red_msl = CompileFragment(red,state);
    CHECK(red_ir && red_msl && red_msl.images.size()==1 && red_ir.entries[0].images.size()==1);
    CHECK(InactiveResultCount(red_msl.images[0].instruction,empty)==1);
    CHECK(red_ir.ir.find("air.texture")==std::string::npos && red_ir.ir.find("air.sampler")==std::string::npos);
    CHECK(!InactiveResultCount(*Image(32,1,true),empty));
    CHECK(!InactiveResultCount(*Image(32,2,false),empty));
    CHECK(!InactiveResultCount(*Image(14,1,false),empty));
    // A single-channel load and a level-zero RGBA sample on an empty D2
    // descriptor write one and four zeros respectively.
    const std::array loads{op(0,1),6u<<8,op(39,15),(2u<<21)|(7u<<8),
                           0xbf8c0000u,0xf800180fu,0x0a080706u,0xbf810000u};
    const auto msl = CompileFragment(loads,state);
    const auto ir = Build(loads,state);
    CHECK(msl && ir && msl.images.size()==2 && ir.entries[0].images.size()==2);
    CHECK(InactiveResultCount(msl.images[0].instruction,empty)==1);
    CHECK(InactiveResultCount(msl.images[1].instruction,empty)==4);
    CHECK(ir.ir.find("air.texture")==std::string::npos && ir.ir.find("air.sampler")==std::string::npos);
    CHECK(!InactiveResultCount(*Image(0,3,false),empty));
    CHECK(!InactiveResultCount(*Image(0,1,true),empty));
    CHECK(!InactiveResultCount(*Image(39,15,true),empty));
    CHECK(!InactiveResultCount(*Image(39,3,false),empty));
}

void CompareSelection() {
    U checked = 0, emitted = 0;
    for (U k = 0; k < 9; ++k) for (U s = 0; s < 4; ++s)
    for (U op : ops) for (bool array : {false,true}) for (U mask = 1; mask < 16; ++mask) {
        auto i = Image(op, mask, array);
        if (!i) continue;
        ImageBinding b{"%tex", "%smp", K(k), S(s), true};
        Builder out;
        auto expected = EmitImage(*i, b, values);
        auto actual = BuildImage(out, *i, b, values);
        CHECK(bool(actual) == bool(expected));
        ++checked;
        if (!actual) {
            CHECK(out.Body().empty() && out.Declarations().empty());
            continue;
        }
        ++emitted;
        CHECK(!ImageType(b).empty());
        CHECK(out.Declarations().find(" = type opaque") != std::string::npos);
        const U n = expected->result_count + U(expected->zero_status);
        for (U j = 0; j < 5; ++j) CHECK(!actual->at(j).empty() == (j < n));
        Builder truncated;
        CHECK(!BuildImage(truncated, *i, b, std::span(values).first(expected->address_count - 1u)));
        CHECK(truncated.Declarations().empty() && truncated.Body().empty());
    }
    std::fprintf(stderr, "selection checks %u emitted %u\n", checked, emitted);
}

void TestModule(bool emit) {
    Builder out;
    std::string bodies;
    U count = 0;
    for (U k = 0; k < 9; ++k) for (U s = 0; s < 4; ++s) for (U op : ops) {
        ImageBinding b{"%tex", "%smp", K(k), S(s), true};
        const bool array = k == 1 || k == 3 || k == 6 || k == 8;
        const U mask = op == 14 ? 15 : op == 96 ? 3 : s == 3 ? 1 : 15;
        auto i = Image(op, mask, array);
        if (!i) continue;
        auto result = BuildImage(out, *i, b, values);
        if (!result) continue;
        ++count;
        std::string name = "ref_" + std::to_string(k) + "_" + std::to_string(s) +
                           "_" + std::to_string(op);
        bodies += "define <4 x float> @" + name + "(<4 x float> %p, " + ImageType(b) + " %tex";
        if (i->needs_sampler) bodies += ", " + SamplerType() + " %smp";
        bodies += ") {\n  %raw = bitcast <4 x float> %p to <4 x i32>\n";
        for (U j = 0; j < 4; ++j)
            bodies += "  " + values[j] + " = extractelement <4 x i32> %raw, i32 " +
                      std::to_string(j) + "\n";
        std::string packed = "zeroinitializer";
        for (U j = 0; j < 4 && !result->at(j).empty(); ++j) {
            packed = out.Assign("insertelement <4 x i32> " + packed + ", i32 " + result->at(j) +
                                ", i32 " + std::to_string(j));
        }
        auto ret = out.Assign("bitcast <4 x i32> " + packed + " to <4 x float>");
        out.Emit("ret <4 x float> " + ret);
        bodies += out.TakeBody() + "}\n";
    }
    CHECK(count == 181);
    if (emit) std::cout << out.Declarations() << '\n' << bodies;
    std::fprintf(stderr, "synthetic AIR functions %u\n", count);
}

} // namespace

int main(int argc, char** argv) {
    Extents();
    OffsetSamples();
    RepeatPixels();
    EmptyColorSamples();
    CompareSelection();
    TestModule(argc == 2 && std::string_view(argv[1]) == "--emit");
}
