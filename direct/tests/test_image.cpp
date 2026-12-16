#include <armgt/direct/image.hpp>
#include <armgt/direct/flow.hpp>

#include <bit>
#include <cstdio>
#include <cstdlib>

using namespace armgt::direct;

namespace {
using K = ImageKind;
using S = ImageScalar;
using U = std::uint32_t;

constexpr U da = 1u << 14, unorm = 1u << 12, r128 = 1u << 15;
constexpr U tfe = 1u << 16, lwe = 1u << 17;
const std::array<std::string, 6> address{"aa", "bb", "cc", "dd", "ee", "ff"};

[[noreturn]] void Fail(const char* name, int line) {
    std::fprintf(stderr, "test_image:%d failed %s\n", line, name);
    std::abort();
}
#define CHECK(condition) do { if (!(condition)) Fail(#condition, __LINE__); } while (false)

Instruction Make(U op, U mask = 1, U flags = 0, U va = 7, U vd = 9) {
    const U x = (60u << 26) | (op << 18) | (mask << 8) | flags;
    const U y = (9u << 21) | (5u << 16) | (vd << 8) | va;
    return {Format::Mimg, static_cast<std::uint16_t>(op), 0, x, y, 2};
}

ImageInstruction Read(U op, U mask = 1, U flags = 0, U va = 7, U vd = 9) {
    auto i = DecodeImage(Make(op, mask, flags, va, vd));
    CHECK(i);
    return *i;
}

ImageBinding Bind(K kind = K::D2, S scalar = S::Float) {
    return {"tex", "sm", kind, scalar};
}

ImageExpression Expect(const ImageInstruction& i, const ImageBinding& b, U count,
                       const char* expected) {
    auto e = EmitImage(i, b, address);
    CHECK(e);
    CHECK(e->address_count == count);
    if (e->expression != expected) {
        std::fprintf(stderr, "expected %s\nreceived %s\n", expected, e->expression.c_str());
        Fail("expression", __LINE__);
    }
    CHECK(!EmitImage(i, b, std::span(address).first(count - 1)));
    auto hole = address;
    hole[count - 1].clear();
    CHECK(!EmitImage(i, b, hole));
    return *e;
}

void TestDecode() {
    const auto i = Read(40, 1, da | tfe | lwe | 1u);
    CHECK(i.opcode == 40 && i.needs_sampler && i.comparison && i.tfe && i.lwe);
    CHECK(i.srsrc == 20 && i.ssamp == 36 && i.vaddr == 7 && i.vdata == 9);
    CHECK(i.dmask == 1 && i.da && !i.r128 && !i.unorm && i.auxiliary_bit);
    const auto read = Read(0, 9, unorm | r128);
    CHECK(read.unorm && read.r128 && !read.needs_sampler && !read.comparison);
    for (U op : {2u, 8u, 16u, 34u, 48u, 64u, 97u, 127u}) CHECK(!DecodeImage(Make(op)));
    for (U bad : {2u, 128u, unorm, lwe}) CHECK(!DecodeImage(Make(32, 1, bad)));
    CHECK(!DecodeImage(Make(0, 1, 1)));
    CHECK(!DecodeImage(Make(32, 0)));
    CHECK(!DecodeImage(Make(40, 2)));
    CHECK(!DecodeImage(Make(96, 4)));
    CHECK(!DecodeImage(Make(40, 1, tfe, 0, 255)));
    CHECK(!DecodeImage(Make(32, 15, 0, 0, 253)));
    CHECK(DecodeImage(Make(32, 15, 0, 0, 252)));
    auto raw = Make(32);
    raw.format = Format::Mubuf;
    CHECK(!DecodeImage(raw));
    raw = Make(32); raw.opcode = 39;
    CHECK(!DecodeImage(raw));
    raw = Make(32); raw.words = 1;
    CHECK(!DecodeImage(raw));
    raw = Make(32); raw.lo ^= 1u << 26;
    CHECK(!DecodeImage(raw));
    for (U invalid : {1u << 26, 31u << 16, 31u << 21}) {
        raw = Make(32); raw.hi |= invalid;
        CHECK(!DecodeImage(raw));
    }
}

void TestOffsets() {
    const auto sample = Make(48, 7);
    constexpr U move = 0x7e000200u | (7u << 17);
    const auto program = [&](U word) {
        return AnalyzeFlow(std::array{move | 255u, word, 0xbf8c0000u,
                                     sample.lo, sample.hi, 0xbf810000u});
    };
    // Test each six-bit sign extension and the complete signed 4-bit Metal
    // range. The high two bits of each byte are outside this profile.
    for (int x = -32; x < 32; ++x) for (int y = -32; y < 32; ++y) {
        const auto p = program((U(x) & 63u) | ((U(y) & 63u) << 8));
        CHECK(p);
        const auto i = DecodeImage(p, 2);
        CHECK(bool(i) == (x >= -8 && x <= 7 && y >= -8 && y <= 7));
        if (i) CHECK(i->offset && i->offset->x == x && i->offset->y == y);
    }
    for (const auto word : {64u, 1u << 14, 1u << 16, 1u << 31}) CHECK(!DecodeImage(program(word),2));
    auto p = program(0x3f01);
    const auto i = DecodeImage(p, 2);
    CHECK(i && i->offset && !DecodeImage(p.instructions[2]));
    const auto e = Expect(*i, Bind(), 3,
        "tex.sample(sm, float2(as_type<float>(bb), as_type<float>(cc)), int2(1, -1))");
    CHECK(e.result_count == 3 && !e.zero_status);
    CHECK(!EmitImage(*i, Bind(K::Cube), address));
    CHECK(!EmitImage(*i, Bind(K::D2Array), address));
    CHECK(!EmitImage(*i, Bind(K::D2, S::UInt), address));
    for (const auto flags : {da, unorm, r128, tfe, lwe, 1u}) {
        auto invalid = p;
        invalid.instructions[2].lo |= flags;
        CHECK(!DecodeImage(invalid,2));
    }
    auto invalid = p;
    invalid.control[1].close = 1;
    CHECK(!DecodeImage(invalid,2));
    invalid = p;
    invalid.control[2].loop = true;
    CHECK(!DecodeImage(invalid,2));
    invalid = p;
    invalid.control.clear();
    CHECK(!DecodeImage(invalid,2));
    CHECK(!DecodeImage(p, p.instructions.size()));
    const auto inline_source = [&](U src, U between) {
        const auto test = AnalyzeFlow(std::array{move | src, between, sample.lo, sample.hi, 0xbf810000u});
        CHECK(test);
        return DecodeImage(test,2);
    };
    const auto left = inline_source(191, 0xbf8c0000u);
    CHECK(left && left->offset && left->offset->x == -1 && left->offset->y == 0);
    CHECK(!inline_source(0, 0xbf8c0000u));
    CHECK(!inline_source(129, move | 0u));
    CHECK(!inline_source(129, 0xbefe0400u));
    const auto pair = [&](U dst) {
        const auto first = Make(48, 7, 0, 3, dst);
        const auto code = AnalyzeFlow(std::array{move | 129u, first.lo, first.hi,
                                                 sample.lo, sample.hi, 0xbf810000u});
        CHECK(code);
        return DecodeImage(code,2);
    };
    CHECK(pair(8) && pair(4));
    CHECK(!pair(5) && !pair(7));

    // The sample's offset lives in v7. Reject writes to it even when the
    // conversion or load also leaves the coordinate registers untouched.
    const auto convert = [](U dst) { return (63u << 25) | (dst << 17) | (8u << 9) | 256u; };
    CHECK(inline_source(129, convert(6)) && inline_source(129, convert(8)));
    CHECK(!inline_source(129, convert(7)));
    const auto load = [&](U dst, U mask, U flags = 0) {
        const auto first = Make(0, mask, flags, 1, dst);
        const auto code = AnalyzeFlow(std::array{move | 129u, first.lo, first.hi,
                                                 sample.lo, sample.hi, 0xbf810000u});
        CHECK(code);
        return DecodeImage(code,2);
    };
    CHECK(load(4, 11) && load(8, 11) && load(6, 8));
    CHECK(!load(5, 11) && !load(7, 8) && !load(255, 7));
    CHECK(!load(8, 7, tfe) && !load(8, 7, tfe | lwe));
}

void TestSampling() {
    for (U mask = 1; mask < 16; ++mask) {
        auto e = Expect(Read(32, mask, 1), Bind(), 2,
            "tex.sample(sm, float2(as_type<float>(aa), as_type<float>(bb)))");
        CHECK(!e.is_uint && !e.zero_status && e.result_count == std::popcount(mask));
        U p = 0;
        for (U j = 0; j < 4; ++j) if (mask & (1u << j)) CHECK(e.lanes[p++] == j);
    }
    Expect(Read(36, 7, da), Bind(K::D2Array), 4,
        "tex.sample(sm, float2(as_type<float>(aa), as_type<float>(bb)), "
        "agd_array_slice(as_type<float>(cc), tex.get_array_size()), level(as_type<float>(dd)))");
    Expect(Read(36, 7, da), Bind(K::D2), 4,
        "tex.sample(sm, float2(as_type<float>(aa), as_type<float>(bb)), level(as_type<float>(dd)))");
    Expect(Read(39), Bind(K::D2Array), 2,
        "tex.sample(sm, float2(as_type<float>(aa), as_type<float>(bb)), 0u, level(0.0f))");
    Expect(Read(39), Bind(K::D3), 3,
        "tex.sample(sm, float3(as_type<float>(aa), as_type<float>(bb), as_type<float>(cc)), level(0.0f))");
    Expect(Read(32), Bind(K::D1), 1, "tex.sample(sm, as_type<float>(aa))");
    Expect(Read(36, 7, da), Bind(K::CubeArray), 4,
        "tex.sample(sm, agd_cube_direction(float2(as_type<float>(aa), as_type<float>(bb)), "
        "uint(rint(as_type<float>(cc)))), uint(rint(as_type<float>(cc))) >> 3u, level(as_type<float>(dd)))");
    auto e = Expect(Read(32), Bind(K::D2, S::UInt), 2,
        "tex.sample(sm, float2(as_type<float>(aa), as_type<float>(bb)))");
    CHECK(e.is_uint);
    e = Expect(Read(96, 2), Bind(), 2,
        "float4(0.0f, tex.calculate_unclamped_lod(sm, float2(as_type<float>(aa), as_type<float>(bb))), 0.0f, 0.0f)");
    CHECK(!e.is_uint && e.result_count == 1 && e.lanes[0] == 1);
}

void TestDepth() {
    auto sampled = Read(40, 1, tfe | lwe | 1);
    auto b = Bind(K::D2, S::Depth);
    CHECK(!EmitImage(sampled, b, address));
    b.known_zero_status = true;
    auto e = Expect(sampled, b, 3,
        "float4(tex.sample_compare(sm, float2(as_type<float>(bb), as_type<float>(cc)), as_type<float>(aa)))");
    CHECK(!e.is_uint && e.result_count == 1 && e.zero_status);
    e = Expect(Read(40, 1, da | 1), b, 4,
        "float4(tex.sample_compare(sm, float2(as_type<float>(bb), as_type<float>(cc)), as_type<float>(aa)))");
    CHECK(!e.zero_status);
    Expect(Read(47, 1, da), Bind(K::D2Array, S::Depth), 4,
        "float4(tex.sample_compare(sm, float2(as_type<float>(bb), as_type<float>(cc)), "
        "agd_array_slice(as_type<float>(dd), tex.get_array_size()), as_type<float>(aa), level(0.0f)))");
    CHECK(!EmitImage(Read(40), Bind(), address));
    CHECK(!EmitImage(Read(32, 2), b, address));
    CHECK(!EmitImage(Read(40), Bind(K::D3, S::Depth), address));
}

void TestFetch() {
    auto e = Expect(Read(0, 3, da), Bind(K::D2Array, S::UInt), 3, "tex.read(uint2(aa, bb), cc)");
    CHECK(e.is_uint && e.result_count == 2 && e.lanes[0] == 0 && e.lanes[1] == 1);
    e = Expect(Read(1, 5), Bind(K::D3, S::SInt), 4,
        "as_type<uint4>(tex.read(uint3(aa, bb, cc), dd))");
    CHECK(e.is_uint && e.lanes[1] == 2);
    Expect(Read(1, 1, da), Bind(K::CubeArray), 4, "tex.read(uint2(aa, bb), (cc) & 7u, (cc) >> 3u, dd)");
    Expect(Read(0, 1, da), Bind(K::D2MSArray), 4, "tex.read(uint2(aa, bb), cc, dd)");
    Expect(Read(0), Bind(K::D2MS, S::Depth), 3, "float4(tex.read(uint2(aa, bb), cc))");
    e = Expect(Read(14, 8, da), Bind(K::CubeArray), 1, "uint4(0u, 0u, 0u, tex.get_num_mip_levels())");
    CHECK(e.is_uint && e.result_count == 1 && e.lanes[0] == 3);
    Expect(Read(14, 15, da), Bind(K::CubeArray), 1,
        "uint4(tex.get_width(aa), tex.get_height(aa), 6u * tex.get_array_size(), tex.get_num_mip_levels())");
    Expect(Read(14, 15), Bind(K::D3), 1,
        "uint4(tex.get_width(aa), tex.get_height(aa), tex.get_depth(aa), tex.get_num_mip_levels())");
}

void TestRejectsAndTypes() {
    CHECK(TextureType(Bind()) == "texture2d<float, access::sample>");
    CHECK(TextureType(Bind(K::D2Array, S::Depth)) == "depth2d_array<float, access::sample>");
    CHECK(TextureType(Bind(K::D2MSArray, S::UInt)) == "texture2d_ms_array<uint, access::read>");
    CHECK(TextureType(Bind(K::Cube, S::SInt)) == "texturecube<int, access::sample>");
    CHECK(TextureType(Bind(K::D1, S::Depth)).empty());
    CHECK(TextureType(Bind(static_cast<K>(255))).empty());
    CHECK(TextureType(Bind(K::D2, static_cast<S>(255))).empty());
    CHECK(ImageHelpers().find("agd_cube_direction") != std::string::npos);
    CHECK(ImageHelpers().find("agd_array_slice") != std::string::npos);
    CHECK(!EmitImage(Read(32), Bind(K::D2MS), address));
    CHECK(!EmitImage(Read(32, 1, da), Bind(K::D3), address));
    CHECK(!EmitImage(Read(1), Bind(K::D1), address));
    CHECK(!EmitImage(Read(32, 1, r128), Bind(K::Cube), address));
    CHECK(!EmitImage(Read(32, 1, da), Bind(K::Cube), address));
    CHECK(!EmitImage(Read(0, 1, da), Bind(K::Cube), address));
    CHECK(!EmitImage(Read(14, 4, da), Bind(K::Cube), address));
    CHECK(EmitImage(Read(32, 1, da), Bind(K::CubeArray), address));
    CHECK(!EmitImage(Read(32, 1, 0, 255), Bind(), address));
    CHECK(EmitImage(Read(32, 1, 0, 254), Bind(), address));
    auto b = Bind();
    b.sampler.clear();
    CHECK(!EmitImage(Read(32), b, address));
    CHECK(EmitImage(Read(0), b, address));
    b.texture.clear();
    CHECK(!EmitImage(Read(0), b, address));
}
} // namespace

int main() {
    TestDecode();
    TestOffsets();
    TestSampling();
    TestDepth();
    TestFetch();
    TestRejectsAndTypes();
    std::puts("image tests passed");
}
