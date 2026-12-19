#include "fragment_cases.hpp"
#include "quad_fixture.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace armgt::direct::validation {
namespace {

using U = Word;
constexpr U kZero = 128, kHalf = 240, kOne = 242, kTwo = 244, kLiteral = 255;
constexpr U V(U n) { return n + 256; }

struct PackBitsCase {
    Case id;
    const char* name;
    std::array<U, 4> words;
};
constexpr std::array pack_bits_cases{
    PackBitsCase{Case::PackSubnormal, "fp16-rtz-subnormal-and-normal-edges",
        {0x337ffff0u, 0xb37ffff0u, 0x387ffff0u, 0xb87ffff0u}},
    PackBitsCase{Case::PackFiniteLimit, "fp16-rtz-rounded-overflow-sign-and-normal",
        {0x477fdff0u, 0xc77ffff0u, 0x477feff0u, 0xc0003ff0u}},
    PackBitsCase{Case::PackSpecial, "fp16-rtz-infinity-quiet-nan-payload",
        {0x7f7ffff0u, 0xff7ffff0u, 0x7f800010u, 0xffc7b000u}},
    PackBitsCase{Case::PackNearZero, "fp16-rtz-negative-zero-and-rounding",
        {0u, 0x80000000u, 0x3f8017f0u, 0xbf8017f0u}},
};

U ReferenceHalfRtz(U bits) {
    const U sign = (bits >> 16) & 0x8000u;
    const U m = bits & 0x7fffffffu;
    if (m >= 0x7f800000u)
        return sign | 0x7c00u | (m == 0x7f800000u ? 0u : (0x200u | ((m >> 13) & 1023u)));
    if (m >= 0x47800000u) return sign | 0x7bffu;
    if (m >= 0x38800000u) return sign | ((m - 0x38000000u) >> 13);
    if (m < 0x33800000u) return sign;
    return sign | (((m & 0x7fffffu) | 0x800000u) >> (126 - (m >> 23)));
}

// Synthetic Sea Islands instruction fields. These programs never access
// guest addresses. Their resource descriptors are symbolic user SGPRs.
struct Program {
    Fixture f;
    explicit Program(Case id, const char* name) : f{id, name, {}, {}} {
        auto& io = f.state.io;
        io.spi_color_format = 9;
        io.shader_mask = io.target_mask = 15;
        io.targets[0] = IoTarget::Float;
    }

    void Put(U word) { f.program.push_back(word); }
    U Pc() const { return U(f.program.size()); }
    void Position() { f.state.io.input_addr = f.state.io.input_ena = 0x300u; }
    void Unary(U op, U dest, U source) {
        Put(0x7e000000u | dest << 17 | op << 9 | source);
    }
    void Mov(U dest, U src) { Unary(1, dest, src); }
    void Literal(U dest, U bits) { Mov(dest, kLiteral); Put(bits); }
    void Float(U dest, float x) { Literal(dest, std::bit_cast<U>(x)); }
    void Binary(U op, U dest, U source, U second_vgpr) {
        Put(op << 25 | dest << 17 | second_vgpr << 9 | source);
    }
    void Wide(U op, U dest, U a, U b, U c) {
        Put(0xd0000000u | op << 17 | dest);
        Put(c << 18 | b << 9 | a);
    }
    void CompareX(bool update_exec) {
        // Pixel position x is a half-integer. Select the left 16 columns.
        Put(0x7c000000u | ((update_exec ? 20u : 4u) << 17) | kLiteral);
        Put(std::bit_cast<U>(16.0f));
    }
    U Branch(U op) {
        const auto at = Pc();
        Put(0xbf800000u | op << 16);
        return at;
    }
    void Target(U at, U target) {
        const auto delta = int(target) - int(at) - 1;
        if (delta < -32768 || delta > 32767 || at >= Pc()) std::abort();
        f.program[at] |= U(delta) & 65535u;
    }
    void Image(bool sample) {
        f.image = true;
        f.sampler = sample;
        f.state.user_sgprs = sample ? 12 : 8;
        f.state.resolve_image = [](const Resource& r, bool comparison, bool array)
                -> std::optional<ImageView> {
            if (comparison || array || r.kind != ResourceKind::Image || r.word_count != 8)
                return std::nullopt;
            return ImageView{ImageKind::D2, ImageScalar::Float, false};
        };
        if (sample) {
            // Normalized center coordinates, mirrored in x.
            Float(4, 1.0f / kSide);
            Binary(8, 2, V(4), 0);
            Binary(8, 3, V(4), 1);
            Binary(4, 2, kOne, 2);
        } else {
            Unary(7, 2, V(0)); // float pixel coordinates -> uint
            Unary(7, 3, V(1));
        }
        // IMAGE_LOAD or IMAGE_SAMPLE into v8..11, descriptor s0:7,
        // optional sampler at s8:11. VADDR starts at v2.
        Put(0xf0000000u | (sample ? 32u << 18 : 0u) | (15u << 8));
        Put((sample ? 2u << 21 : 0u) | 8u << 8 | 2u);
        Put(0xbf8c0000u); // S_WAITCNT
    }
    void IndexedBuffer(U coordinate, U base) {
        f.buffer = true;
        f.state.user_sgprs = base + 4;
        Unary(7, 5, V(coordinate));
        // BUFFER_LOAD_DWORDX4, IDXEN, scalar offset 0, destination v12..15.
        Put(0xe0000000u | 14u << 18 | 1u << 13);
        Put(128u << 24 | (base / 4) << 16 | 12u << 8 | 5u);
        Put(0xbf8c0000u);
    }
    void Export(U a, U b, U c, U d, U target = 0, bool packed = false, bool done = true) {
        Put(0xf8000000u | target << 4 | 15u | (packed ? 1024u : 0u) | (done ? 0x1800u : 0u));
        Put(a | b << 8 | c << 16 | d << 24);
    }
    Fixture Finish() {
        Put(0xbf810000u);
        return std::move(f);
    }
};

Fixture Loop(bool early) {
    Program p(early ? Case::LoopBreak : Case::LoopBound,
              early ? "loop-dynamic-break" : "loop-four-iteration-cap");
    p.f.state.user_sgprs = 1;
    p.f.params.user[0] = early ? 3u : 97u;
    p.Mov(0, kZero);
    p.Float(1, 0.25f);
    p.Mov(2, kOne);
    p.Put(0xb0010000u);                        // S_MOVK_I32 s1, 0
    const U top = p.Pc();
    p.Binary(3, 0, V(1), 0);                   // v0 += 0.25
    p.Put(0x80000000u | 1u << 16 | 129u << 8 | 1u); // S_ADD_U32 s1, s1, 1
    p.Put(0xbf000000u | 6u << 16 | 1u);        // S_CMP_EQ_U32 s1, s0
    const U leave = p.Branch(5);              // S_CBRANCH_SCC1
    p.Put(0xbf000000u | 10u << 16 | 132u << 8 | 1u); // S_CMP_LT_U32 s1, 4
    const U repeat = p.Branch(5);
    p.Target(repeat, top);
    p.Target(leave, p.Pc());
    p.Unary(6, 3, 1);                         // v3 = float(s1)
    p.Export(0, 1, 3, 2);
    return p.Finish();
}

bool Descriptor(const Resource& r, U base, U count) {
    if (r.word_count != count) return false;
    for (U i = 0; i < count; ++i)
        if (r.words[i].source != WordSource::UserSGPR || r.words[i].value != base + i)
            return false;
    return true;
}

} // namespace

std::vector<Fixture> Cases() {
    std::vector<Fixture> tests;
    {
        Program p(Case::Fma, "fma-mad-and-inline-k");
        p.f.state.user_sgprs = 3;
        p.f.params.user[0] = 0x3f800001u;
        p.f.params.user[1] = 0x3f7ffffeu;
        p.f.params.user[2] = 0xbf800000u;
        p.Mov(0, 0); p.Mov(1, 1); p.Mov(2, 2);
        p.Wide(331, 3, V(0), V(1), V(2));
        p.Wide(321, 4, V(0), V(1), V(2));
        p.Binary(32, 5, kTwo, 2); p.Put(std::bit_cast<U>(0.75f));
        p.Mov(6, kOne);
        p.Export(3, 4, 5, 6);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Bitfield, "integer-bit-extract-and-insert");
        p.Literal(0, 0x0000f3abu);
        p.Wide(328, 1, V(0), 136, 136);
        p.Wide(329, 2, V(0), 136, 136);
        p.Binary(22, 3, 132, 0);
        p.Binary(27, 3, 159, 3);
        p.Wide(330, 4, 129, V(1), V(3));
        p.Unary(6, 1, V(1)); p.Unary(5, 2, V(2));
        p.Unary(6, 3, V(3)); p.Unary(6, 4, V(4));
        p.Export(1, 2, 3, 4);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Carry, "in-place-add-and-vcc-read-before-write");
        p.Mov(0, 129);                         // raw 1
        p.Mov(1, kOne);
        p.Binary(37, 0, 193, 0);               // 0xffffffff + 1 -> (0, carry)
        p.Binary(0, 2, kZero, 1);
        p.Binary(40, 0, kZero, 0);             // 0+0+carry -> (1, no carry)
        p.Binary(0, 3, kZero, 1);
        p.Unary(6, 0, V(0));
        p.Export(0, 2, 3, 1);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Pack, "packed-fp16-round-toward-zero");
        p.f.state.io.spi_color_format = 4;
        p.Float(0, 1.000732421875f); p.Float(1, -1.000732421875f);
        p.Float(2, 1.0f / 3.0f); p.Mov(3, kTwo);
        p.Binary(47, 4, V(0), 1); p.Binary(47, 5, V(2), 3);
        p.Export(4, 5, 0, 0, 0, true);
        tests.push_back(p.Finish());
    }
    for (const auto& edge : pack_bits_cases) {
        Program p(edge.id, edge.name);
        p.Position();
        p.Unary(7, 15, V(0));
        for (U i = 0; i < 4; ++i) {
            p.Literal(4 + i, edge.words[i]);
            p.Binary(37, 4 + i, V(15), 4 + i);
        }
        p.Binary(47, 8, V(4), 5);
        p.Binary(47, 9, V(6), 7);
        // Export integer representations as exactly representable floats,
        // not half color components that may flush or canonicalize on export.
        for (U i = 0; i < 2; ++i) {
            p.Binary(27, 4 + 2*i, kLiteral, 8 + i);
            p.Put(0xffffu);
            p.Binary(22, 5 + 2*i, 144, 8 + i);
            p.Unary(6, 4 + 2*i, V(4 + 2*i));
            p.Unary(6, 5 + 2*i, V(5 + 2*i));
        }
        p.Export(4, 5, 6, 7);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::MultipleTargets, "mixed-full-and-packed-mrt");
        p.f.attachments = 2;
        auto& io = p.f.state.io;
        io.targets[1] = IoTarget::Float;
        io.target_mask = io.shader_mask = 255;
        io.spi_color_format = 0x49;
        p.Position();
        p.Mov(2, kHalf); p.Mov(3, kOne);
        p.Binary(47, 4, V(1), 0); p.Binary(47, 5, V(3), 2);
        p.Export(0, 1, 2, 3, 0, false, false);
        p.Export(4, 5, 0, 0, 1, true);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Branch, "position-vcc-branch");
        p.Position();
        p.Float(2, 0.25f);
        p.CompareX(false);
        const auto right = p.Branch(6);        // S_CBRANCH_VCCZ
        p.Mov(2, kOne);
        p.Target(right, p.Pc());
        p.Mov(3, kOne);
        p.Export(0, 1, 2, 3);
        tests.push_back(p.Finish());
    }
    tests.push_back(Loop(true));
    tests.push_back(Loop(false));
    {
        Program p(Case::Interpolate, "perspective-vintrp");
        auto& io = p.f.state.io;
        io.input_addr = io.input_ena = 2;
        io.barycentrics = true;
        io.num_interp = 1;
        io.varyings[0] = {0, 15};
        for (U channel = 0; channel < 4; ++channel) {
            const U base = 0xc8000000u | (4u + channel) << 18 | channel << 8;
            p.Put(base);                      // VINTRP_P1, i
            p.Put(base | 1u << 16 | 1u);       // VINTRP_P2, j
        }
        p.Export(4, 5, 6, 7);
        tests.push_back(p.Finish());
    }
    for (bool sampled : {false, true}) {
        Program p(sampled ? Case::Sample : Case::Texel,
                  sampled ? "nearest-mirrored-sample" : "integer-texture-fetch");
        p.Position();
        p.Image(sampled);
        p.Export(8, 9, 10, 11);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::IndexedBuffer, "indexed-buffer-logical-end");
        p.Position();
        p.IndexedBuffer(0, 0);
        p.Export(12, 13, 14, 15);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Discard, "exec-discard-keeps-clear");
        p.Position();
        p.Mov(2, kHalf); p.Mov(3, kOne);
        p.CompareX(true);
        p.Export(0, 1, 2, 3);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Material, "textured-material-with-indexed-buffer");
        p.Position();
        p.Image(true);
        p.IndexedBuffer(1, 12);
        p.Wide(331, 16, V(8), V(12), V(11));
        p.Binary(3, 17, V(9), 13);
        p.Binary(8, 18, V(10), 14);
        p.Export(16, 17, 18, 11);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::Cube, "cube-face-and-coordinate-ties");
        p.Position();
        p.Float(2, 16.0f);
        p.Binary(5, 0, V(2), 0);
        p.Binary(5, 1, V(2), 1);
        p.Float(2, 8.5f);
        for (U i = 0; i < 4; ++i) p.Wide(324 + i, 4 + i, V(0), V(1), V(2));
        p.Export(4, 5, 6, 7);
        tests.push_back(p.Finish());
    }
    {
        Program p(Case::QuadBroadcast, "quad-broadcast-all-four-pixels");
        p.Position();
        p.Put(0xbefe0a7eu); // S_WQM_B64 EXEC, EXEC
        p.Float(2, float(kSide));
        p.Wide(321, 3, V(1), V(2), V(0)); // y * width + x
        for (U lane = 0; lane < 4; ++lane) {
            p.Put(0xd8008000u | (53u << 18) | (lane * 0x55u));
            p.Put(3u | ((4u + lane) << 24));
        }
        p.Put(0xbf8c007fu); // S_WAITCNT LGKMCNT(0)
        p.Export(4, 5, 6, 7);
        tests.push_back(p.Finish());
    }
    for (bool deferred : {false,true}) {
        for (bool run : {false,true}) {
            tests::InterpolatedQuad quad;
            quad.state.deferred_merges=deferred;
            const auto* name=run ? (deferred ? "interpolated-quad-deferred" : "interpolated-quad")
                                 : (deferred ? "skipped-quad-deferred" : "skipped-quad");
            tests.push_back({run ? Case::InterpolatedQuad : Case::SkippedQuad,
                             name,std::move(quad.pixel),std::move(quad.state)});
        }
    }
    {
        for (bool deferred : {false,true}) for (bool alpha : {false,true}) {
            tests::MaskedQuadFixture quad(alpha);
            quad.state.deferred_merges=deferred;
            const auto* name=alpha ? (deferred ? "masked-alpha-quad-deferred" : "masked-alpha-quad")
                                   : (deferred ? "masked-quad-deferred" : "masked-quad");
            tests.push_back({alpha ? Case::MaskedAlphaQuad : Case::MaskedQuad,
                             name,std::move(quad.pixel),std::move(quad.state)});
        }
    }
    {
        Program p(Case::SignedMedian, "signed-median-extrema-and-ties");
        p.Position();
        p.Literal(2, 0x80000000u);
        p.Literal(3, 0x7fffffffu);
        p.Unary(8, 4, V(0));        // Truncate pixel x.
        p.Binary(37, 4, 208, 4);    // Add -16.
        p.Wide(344, 5, V(2), V(3), V(4));
        p.Wide(344, 6, V(4), V(2), V(2));
        p.Wide(344, 7, V(3), V(4), V(3));
        p.Wide(344, 8, V(4), V(4), V(2));
        for (U i = 5; i <= 8; ++i) p.Unary(5, i, V(i));
        p.Export(5, 6, 7, 8);
        tests.push_back(p.Finish());
    }
    for (bool deferred : {false,true}) {
        Program p(Case::MaterialQuad, deferred ? "material-helpers-deferred" : "material-helpers");
        p.Position();
        p.f.state.deferred_merges=deferred;
        p.Put(0xbefe0a7eu);                    // Whole quad prologue.
        p.Float(2, -1.0f);
        p.Float(3, -2.0f);
        p.Put(0x7c0800ffu);                    // V_CMP_GT_F32 VCC, 15, v0
        p.Put(std::bit_cast<U>(15.0f));
        p.Put(0xbe82246au);                    // Save outer mask, select x < 15.
        const auto skip=p.Branch(8);
        p.Put(0xbeea047eu);                    // Preserve selected pixels in VCC.
        p.Put(0xbefe0a7eu);
        p.Binary(3, 2, V(0), 1);              // Helpers also compute v2.
        p.Put(0xbefe046au);                    // Restore before v3.
        p.Mov(3, V(2));
        p.Target(skip,p.Pc());
        p.Put(0xbefe0402u);
        p.Export(0, 1, 2, 3);
        tests.push_back(p.Finish());
    }
    return tests;
}

Pixel Texel(U x, U y) {
    return {(x + 1.0f) / kSide, (y + 1.0f) / kSide, float(x ^ y) / kSide, 1.0f};
}

Pixel Record(U i) {
    return {(i + 1.0f) / kSide, (kSide - float(i)) / kSide, float(i % 4) * 0.25f, 1.0f};
}

Pixel Expected(Case id, U attachment, U x, U y) {
    const float px = x + 0.5f, py = y + 0.5f;
    switch (id) {
    case Case::MaskedAlphaQuad:
    case Case::MaskedQuad: {
        const U mask=x>>1, lane=(x&1u)|((y&1u)<<1);
        if (id==Case::MaskedAlphaQuad && lane==1) return kClear;
        if (!(mask&(1u<<lane))) return {-1,-2,4,-0.5f};
        const auto src=[&](U from) {
            if (!(mask&(1u<<from))) return 0.0f;
            const float u=(float((x&~1u)+(from&1u))+0.5f)/kSide;
            const float v=(float((y&~1u)+(from>>1))+0.5f)/kSide;
            return std::abs(2*u-v);
        };
        return {src(0),src(1),src(2),(mask&4u)?src(0)+src(1):-0.5f};
    }
    case Case::SkippedQuad: return {};
    case Case::InterpolatedQuad: {
        const float u=(float(x&~1u)+0.5f)/kSide;
        const float v=(float(y&~1u)+0.5f)/kSide;
        const float sum=4*u+v+1;
        return {sum,sum+4.0f/kSide,sum+1.0f/kSide,2*u-v-1.0f/kSide};
    }
    case Case::QuadBroadcast: {
        const float base = (float(y & ~1u) + 0.5f) * kSide + float(x & ~1u) + 0.5f;
        return {base, base + 1, base + kSide, base + kSide + 1};
    }
    case Case::SignedMedian: {
        const float value = float(x) - 16.0f;
        return {value, -0x1p31f, 0x1p31f, value};
    }
    case Case::MaterialQuad:
        return {px, py, x<16 ? px+py : -1.0f, x<15 ? px+py : -2.0f};
    case Case::Fma: return {-0x1p-46f, 0, 0.5f, 1};
    case Case::Bitfield: return {243, -13, 26, 27};
    case Case::Carry: return {1, 1, 0, 1};
    case Case::Pack: return {1, -1, 0.333251953125f, 2};
    case Case::PackSubnormal: case Case::PackFiniteLimit: case Case::PackSpecial: case Case::PackNearZero:
        for (const auto& edge : pack_bits_cases) {
            if (edge.id != id) continue;
            const auto& w = edge.words;
            return {float(ReferenceHalfRtz(w[0] + x)), float(ReferenceHalfRtz(w[1] + x)),
                    float(ReferenceHalfRtz(w[2] + x)), float(ReferenceHalfRtz(w[3] + x))};
        }
        std::abort();
    case Case::MultipleTargets: return attachment ? Pixel{py, px, 1, 0.5f} : Pixel{px, py, 0.5f, 1};
    case Case::Branch: return {px, py, x < kSide / 2 ? 1.0f : 0.25f, 1};
    case Case::LoopBreak: return {0.75f, 0.25f, 3, 1};
    case Case::LoopBound: return {1, 0.25f, 4, 1};
    case Case::Interpolate: return {px / kSide, py / kSide, (px + py) / kSide, 1};
    case Case::Texel: return Texel(x, y);
    case Case::Sample: return Texel(kSide - 1 - x, y);
    case Case::IndexedBuffer: return x < kRecords ? Record(x) : Pixel{};
    case Case::Discard: return x < kSide / 2 ? Pixel{px, py, 0.5f, 1} : kClear;
    case Case::Material: {
        const auto t = Texel(kSide - 1 - x, y);
        const auto r = y < kRecords ? Record(y) : Pixel{};
        return {std::fma(t[0], r[0], 1.0f), t[1] + r[1], t[2] * r[2], t[3]};
    }
    case Case::Cube: {
        const float dx = px - 16.0f, dy = py - 16.0f;
        const float ax = std::fabs(dx), ay = std::fabs(dy);
        if (ax <= 8.5f && ay <= 8.5f) return {4, dx, -dy, 17};
        if (ay >= ax) return {dy < 0 ? 3.0f : 2.0f, dx, std::copysign(8.5f, dy), 2 * dy};
        return {dx < 0 ? 1.0f : 0.0f, -std::copysign(8.5f, dx), -dy, 2 * dx};
    }
    }
    std::abort();
}

bool ValidInterface(const Fixture& f, const FragmentInfo& info) {
    if (info.failure != Failure::None || info.approximate ||
        info.outputs != (1u << f.attachments) - 1u ||
        ((f.id == Case::Discard || f.id == Case::MaskedAlphaQuad) && !info.may_discard)) return false;
    const bool parameters = f.buffer || f.id == Case::Fma ||
                            f.id == Case::LoopBreak || f.id == Case::LoopBound;
    if (parameters && !info.uses_parameters) return false;
    bool image = false, sampler = false, buffer = false, root = false;
    for (const auto& b : info.bindings) {
        const auto& r = b.resource;
        switch (r.kind) {
        case ResourceKind::Image:
            if (image || b.slot >= 128 || !b.image || b.image->kind != ImageKind::D2 ||
                b.image->scalar != ImageScalar::Float || !Descriptor(r, 0, 8)) return false;
            image = true;
            break;
        case ResourceKind::Sampler:
            if (sampler || b.slot >= 16 || !Descriptor(r, 8, 4)) return false;
            sampler = true;
            break;
        case ResourceKind::Buffer:
            if (buffer || !b.slot || b.slot >= kBufferSlots || !r.dynamic || r.formatted ||
                r.min_bytes > sizeof(Pixel) * kRecords || !Descriptor(r, f.image ? 12 : 0, 4))
                return false;
            buffer = true;
            break;
        case ResourceKind::RootMemory:
            if (!UsesQuadInputs(f.id) || root || !b.slot || b.slot>=kBufferSlots ||
                r.dynamic || r.formatted || r.min_bytes!=4 || !Descriptor(r,0,2)) return false;
            root=true;
            break;
        }
    }
    return image == f.image && sampler == f.sampler && buffer == f.buffer && root == UsesQuadInputs(f.id);
}

bool SameInterface(const FragmentInfo& a, const FragmentInfo& b) {
    if (a.outputs != b.outputs || a.may_discard != b.may_discard ||
        a.uses_parameters != b.uses_parameters || a.bindings.size() != b.bindings.size()) return false;
    for (std::size_t i = 0; i < a.bindings.size(); ++i) {
        const auto& x = a.bindings[i];
        const auto& y = b.bindings[i];
        if (x.slot != y.slot || x.resource.kind != y.resource.kind ||
            x.resource.words != y.resource.words || x.resource.min_bytes != y.resource.min_bytes ||
            x.resource.dynamic != y.resource.dynamic || x.resource.formatted != y.resource.formatted ||
            x.image.has_value() != y.image.has_value()) return false;
        if (x.image && (x.image->kind != y.image->kind || x.image->scalar != y.image->scalar ||
                        x.image->known_zero_status != y.image->known_zero_status)) return false;
    }
    return true;
}

} // namespace armgt::direct::validation
