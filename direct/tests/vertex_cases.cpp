#include "vertex_cases.hpp"
#include "triangle_fixture.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace armgt::direct::vertex_test {
namespace {
constexpr U kFetchAddress = 0x800000, kTable = 0x801000, kData = 0x802000;
constexpr U kUs8 = 0x20052facu, kFloat4 = 0x00077facu;
constexpr U kSint8 = 0x2000d204u, kSint8x2 = 0x2001d22cu;
constexpr U kSnorm10 = 0x20049facu, kUf11 = 0x200373acu;
constexpr U Bits(float x) {
    return std::bit_cast<U>(x);
}

// Same authored geometry as tests/test_arm64_direct_raster.mm, kVertexGcn.
// The 32x32 PM4 surface has screen-space corners (4,4), (28,4), (4,20).
constexpr U pm4[] = {
    0xbeeb03ffu, 0u,          0x7e0602ffu, 0x3f400000u, 0x7e0802ffu, 0x3e800000u, 0x7e0a02ffu, 0xbf400000u,
    0x7d840081u, 0x00020705u, 0x7d840082u, 0x00040905u, 0x7e0a02f2u, 0xf80008cfu, 0x05040201u, 0xbf810000u,
};
constexpr Pixel kConstant{0.25f, 0.0f, 0.75f, 1.0f};
constexpr std::array<U, 3> kSelectors{0x00332211u, 0x00665544u, 0x00998877u};
constexpr U Mov(U d, U src) {
    return 0x7e000200u | (d << 17) | src;
}
constexpr U Cvt(U d, U v) {
    return 0x7e000000u | (d << 17) | (6u << 9) | (v + 256);
}

Fixture Sparse() {
    // The first descriptor in s[2:3] supplies three raw USCALED channels.
    // The fetch executes before the authored PM4 position code. The VS
    // writes the two endpoint tags to PARAM3.ZW and normalized Z to PARAM5.X.
    auto vertex = tests::VertexWords();
    auto fetch = tests::FetchWords();
    fetch[0] &= ~255u;
    vertex.insert(vertex.end() - 5, std::begin(pm4) + 2, std::end(pm4) - 1);
    return {Case::Sparse, "pm4-sparse-uscaled", std::move(vertex), std::move(fetch), 4, 2};
}

Fixture Guarded(Case kind) {
    // The body loads clip coordinates via an explicit float4 at byte 32
    // of each record. Two flags in the first record gate colour writes.
    constexpr U load = (0x3au << 26) | (7u << 23) | (14u << 19) | (3u << 16) | 0x3000u;
    constexpr U flags = 0xc0000000u | (8u << 22) | (2u << 15) | (2u << 9) | 256u;
    constexpr U test = 0xbf000000u | (13u << 16) | (128u << 8) | 2u;
    Words fetch{0xc0840300u, 0xbf8c007fu, 0xe00c2000u, 0x80020400u, 0xbf8c0000u, 0xbe802000u};
    Words code{0xbe802100u, flags, 0xbf8c0000u,
               test, 0xbf840001u, Mov(8, 260),
               test + 256u, 0xbf840001u, Mov(9, 261),
               Mov(1, 160), load, 0x80010c00u, 0xbf8c0000u,
               0xf80008cfu, 0x0f0e0d0cu, 0xf800020fu, 0x07060908u, 0xbf810000u};
    const char* name = kind == Case::GuardedTable ? "guarded-table" :
                       kind == Case::GuardedPair ? "guarded-pair" :
                       kind == Case::GuardedEmpty ? "guarded-empty" : "guarded-fetch";
    Fixture fixture{kind, name, std::move(code), std::move(fetch), 8};
    fixture.draws = fixture.Paired() ? 4u : 2u;
    return fixture;
}

Fixture Interleaved(Case kind, const char* name) {
    // Two table entries at dword offsets 0 and 4. Two V#s use the same
    // backing allocation with their bases offset by 16 bytes.
    constexpr U load = (24u << 27) | (2u << 22) | (3u << 8);
    constexpr U attr = (56u << 26) | (3u << 18) | (2u << 12);
    Words fetch{load | (8u << 15), load | (12u << 15) | 4u,
                0xbf8c007fu,       attr,
                0x80020400u,       attr,
                0x80030800u,       0xbf8c0000u,
                0xbe802000u};
    Words code{0xbeeb03ffu,
               0u,
               0xbe802100u, // s_swappc_b64 s[0:1], s[0:1]
               Mov(12, 255),
               Bits(0.25f),
               0xd0000000u | (331u << 17) | 10u, // B = G * B + 0.25
               265u | (266u << 9) | (268u << 18),
               0xf80008cfu,
               0x07060504u, // POS0 from v4..v7
               0xf800020fu,
               0x0b0a0908u, // PARAM0 from v8..v11
               0xbf810000u};
    Fixture f{kind, name, std::move(code), std::move(fetch), 4, 2};
    if (kind == Case::Inverted) {
        f.output.flip_y = false;      // Guest viewport has negative Y scale.
        f.output.clipper_control = 0; // GL depth range.
    }
    if (kind == Case::Reciprocal) f.output.viewport_control = 0x33fu;
    return f;
}

// Compare four distinct control-flow families. Include an outer ELSE and
// inner conditional merge so SGPR, VGPR and SCC must survive both joins.
Fixture Flow(Case kind, const char* name) {
    Words c{0xbeeb03ffu, 0u};
    if (kind == Case::Scc) {
        c.insert(c.end(), {0xbe840302u, Mov(6, 2),                      // s4 = s2, v6 = s2
                           0xbf068100u,                                 // s_cmp_eq_u32 s0, 1
                           0xbf840007u,                                 // SCC0 -> outer else
                           Mov(6, 242), 0xbe8403f0u,                    // v6=1, s4=0.5
                           0xbf068101u,                                 // s_cmp_eq_u32 s1, 1
                           0xbf850002u,                                 // SCC1 -> skip inner updates
                           Mov(6, 244), 0xbe8403f2u,                    // v6=2, s4=1
                           0xbf820002u,                                 // -> outer merge
                           Mov(6, 240), 0xbe840302u,                    // outer else v6=0.5, s4=s2
                           Mov(7, 4),                                   // use joined s4
                           0x7e000000u | (8u << 17) | (6u << 9) | 253u, // v8 = float(SCC)
                           Cvt(9, 0)});
    } else if (kind == Case::Vcc) {
        // VCCZ is wave-wide. The comparison is uniform across vertices.
        c.insert(c.end(), {Mov(6, 129), Cvt(7, 0), Mov(8, 240), Mov(9, 242),
                           0x7d840000u | (6u << 9), // v_cmp_eq_u32 s0,v6
                           0xbf860002u,             // VCCZ -> skip updates
                           Mov(8, 244), Mov(9, 128), Mov(6, 2)});
    } else {
        c.insert(c.end(), {Mov(6, 2), Cvt(7, 0), Mov(8, 240), Mov(9, 242)});
        if (kind == Case::Exec)
            c.insert(c.end(), {0x7d840000u,   // v_cmp_eq_u32 s0,v0
                               0xbe84246au}); // s_and_saveexec_b64 s[4:5],vcc
        else
            c.insert(c.end(), {0xbe84047eu,                         // s_mov_b64 s[4:5],exec
                               0x7da40000u});                       // v_cmpx_eq_u32 s0,v0
        c.insert(c.end(), {Mov(9, 2),                               // masked update before the branch
                           0xbf880002u,                             // EXECZ -> restore saved mask
                           Mov(6, 244), Mov(8, 128), 0xbefe0404u}); // s_mov_b64 exec,s[4:5]
    }
    c.insert(c.end(), std::begin(pm4) + 2, std::end(pm4) - 1);
    c.insert(c.end(), {0xf800020fu, 0x09080706u, 0xbf810000u});
    return {kind, name, std::move(c), {}, 3, 3};
}

// Read the same two packed attributes through the fetch subprogram and
// through MUBUF instructions in the VS body. Independent authored values
// below exercise both SNORM saturation and the unsigned float exponent.
Fixture Packed(Case kind) {
    Words c{0xbeeb03ffu, 0u};
    Words fetch;
    const bool body = kind == Case::PackedBody;
    if (body) {
        c.insert(c.end(), {0xe0082000u, 0x80000400u, // v4..6 from s[0:3]
                           0xe0082000u, 0x80010800u, // v8..10 from s[4:7]
                           0xbf8c0000u});
    } else {
        c.push_back(0xbe802100u);
        fetch = Interleaved(Case::Perspective, "").fetch;
        fetch[3] = fetch[5] = 0xe0082000u; // three channels each
    }
    // Mix rotated unsigned float components into the signed normals.
    c.insert(c.end(), {tests::Add(11, 4, 9), tests::Add(12, 5, 10), tests::Add(13, 6, 8), Mov(14, 242)});
    c.insert(c.end(), std::begin(pm4) + 2, std::end(pm4) - 1);
    c.insert(c.end(), {0xf800020fu, 0x0e0d0c0bu, 0xbf810000u});
    return {kind,           body ? "typed-body-snorm10-uf11" : "fetch-snorm10-uf11",
            std::move(c),   std::move(fetch),
            body ? 8u : 4u, 2};
}

// Read signed endpoints and the integer alpha from a padded XY01
// attribute. A float-one tail would convert to 1065353216 instead.
Fixture SignedBytes() {
    const auto signed_float = [](U d, U v) { return 0x7e000000u | (d << 17) | (5u << 9) | (v + 256); };
    Words c{0xbeeb03ffu, 0u, 0xbe802100u, signed_float(12, 4), signed_float(13, 8),
            signed_float(14, 9), signed_float(15, 11)};
    c.insert(c.end(), std::begin(pm4) + 2, std::end(pm4) - 1);
    c.insert(c.end(), {0xf800020fu, 0x0f0e0d0cu, 0xbf810000u});
    return {Case::SignedBytes, "fetch-sint8-sint8x2", std::move(c),
            Interleaved(Case::Perspective, "").fetch, 4, 2};
}

Fixture Spill() {
    // Park two known uniform scalar results in separate lanes of the same
    // dedicated VGPR. Read them in reverse order after clobbering s4:s5.
    constexpr auto write = [](U s, U lane) { return (2u << 25) | (15u << 17) | ((128u + lane) << 9) | s; };
    constexpr auto read = [](U s, U lane) { return (1u << 25) | (s << 17) | ((128u + lane) << 9) | 271u; };
    Words c{0xbeeb03ffu,  0u,           0xc0020101u, 0xc0028103u, 0xbf8c007fu, // s_load_dword s4,s[0:1],1
                                                                               // then s5,3
            write(4, 13), write(5, 63), 0xbe840380u, 0xbe8503f2u, read(6, 63), read(7, 13),
            Mov(6, 6),    Mov(7, 7),    Mov(8, 4),   Mov(9, 5)};
    c.insert(c.end(), std::begin(pm4) + 2, std::end(pm4) - 1);
    c.insert(c.end(), {0xf800020fu, 0x09080706u, 0xbf810000u});
    return {Case::Spill, "scalar-lane-spill", std::move(c), {}, 2, 2};
}

bool Interface(const Fixture& f, const air::VertexModule& module) {
    const auto& e = module.entry;
    if (!module || e.name != air::kVertexEntry || e.output.layer != (f.kind == Case::Layer) ||
        e.buffer_controls.size() != (f.kind == Case::PackedBody ? 2 : f.Guarded() ? 1 : 0))
        return false;
    std::array<std::uint8_t, 32> masks{};
    if (f.kind == Case::Sparse) {
        masks[3] = 12;
        masks[5] = 1;
    } else if (f.Interleaved() || f.kind == Case::Instance || f.Branch() || f.Packed() ||
               f.kind == Case::Spill || f.Guarded())
        masks[0] = 15;
    if (e.output.varying_masks != masks || e.uses_parameters != (f.users != 0)) return false;
    if (f.Guarded()) {
        const auto& c = e.buffer_controls[0];
        return e.fetch && e.bindings.size() == 2 && e.fetch_begin == 1 &&
               e.fetch->attributes.size() == 1 && e.fetch->attributes[0].slot == 2 &&
               e.fetch->attributes[0].control == (f.kind == Case::GuardedEmpty ? 0 : kFloat4) &&
               c.pixel_flags == (f.kind == Case::GuardedTable ? 12 : f.Paired() ? 0 : kNoSgpr) &&
               c.pixel_table_word == (f.kind == Case::GuardedTable ? 12 : kNoSgpr) &&
               c.resource == 0 && c.explicit_float4 && c.control == 0x20000facu && c.required_flags == 3;
    }
    if (f.kind == Case::Spill) {
        if (e.fetch || e.bindings.size() != 1 || e.fetch_begin != 1) return false;
        const auto& b = e.bindings[0];
        return b.slot == 1 && b.resource.kind == ResourceKind::RootMemory && !b.resource.dynamic &&
               !b.resource.formatted && b.resource.min_bytes == 16;
    }
    if (f.kind == Case::PackedBody) {
        if (e.fetch || e.bindings.size() != 2 || e.fetch_begin != 2) return false;
        for (U i = 0; i < 2; ++i) {
            const auto& b = e.bindings[i];
            if (e.buffer_controls[i].resource != i ||
                e.buffer_controls[i].control != (i ? kUf11 : kSnorm10) || b.slot != i + 1 ||
                b.resource.kind != ResourceKind::Buffer || !b.resource.formatted || !b.resource.dynamic ||
                b.resource.word_count != 4)
                return false;
            for (U j = 0; j < 4; ++j)
                if (b.resource.words[j].source != WordSource::UserSGPR ||
                    b.resource.words[j].value != i * 4 + j)
                    return false;
        }
        return true;
    }
    const U n = (f.Interleaved() || f.Packed()) ? 2 : f.kind == Case::Sparse ? 1 : 0;
    if (e.bindings.size() != n || bool(e.fetch) != (n != 0)) return false;
    if (!n) return true;
    if (e.fetch_begin != 0 || e.fetch->bindings.size() != n || e.fetch->attributes.size() != n)
        return false;
    for (U i = 0; i < n; ++i) {
        const auto& a = e.fetch->attributes[i];
        const auto& b = e.bindings[i];
        if (a.table_sgpr != 2 || a.table_dword != 4 * i ||
            a.control != (f.kind == Case::SignedBytes ? (i ? kSint8x2 : kSint8)
                          : f.Packed()        ? (i ? kUf11 : kSnorm10)
                          : f.Interleaved() ? kFloat4
                                            : kUs8) ||
            a.count != (f.Interleaved() || f.kind == Case::SignedBytes ? 4u : 3u) || a.destination != 4 + 4 * i || a.slot != b.slot ||
            b.slot != 1 + i || b.resource.kind != ResourceKind::Buffer || !b.resource.formatted ||
            !b.resource.dynamic || b.resource.word_count != 4)
            return false;
    }
    return true;
}

} // namespace

std::vector<Fixture> Cases() {
    std::vector<Fixture> out;
    out.push_back({Case::Pm4, "pm4-id-triangle", Words(std::begin(pm4), std::end(pm4)), {}});
    out.push_back(Sparse());
    // Capture the original instance ID before the geometry overwrites v3.
    Words instance{0xbeeb03ffu, 0, Cvt(6, 3), Mov(7, 0), Mov(8, 1), Cvt(9, 0)};
    instance.insert(instance.end(), std::begin(pm4) + 2, std::end(pm4) - 1);
    instance.insert(instance.end(), {0xf800020fu, 0x09080706u, 0xbf810000u});
    out.push_back({Case::Instance, "instance-user-data", std::move(instance), {}, 2, 2});
    out.push_back(Interleaved(Case::Perspective, "interleaved-perspective"));
    out.push_back(Interleaved(Case::Inverted, "negative-y-gl-depth"));
    out.push_back(Interleaved(Case::Reciprocal, "predivided-reciprocal-w"));
    Words layer(std::begin(pm4), std::end(pm4) - 3);
    layer.insert(layer.end(), {Mov(6, 0), 0xf80000cfu, 0x05040201u, 0xf80008d4u, 0x00060000u, 0xbf810000u});
    out.push_back({Case::Layer, "position-layer-mask", std::move(layer), {}, 1, 2});
    out.back().output.vs_output_control = 0x1240000u;
    out.push_back(Flow(Case::Scc, "nested-scc-phi"));
    out.push_back(Flow(Case::Exec, "saveexec-skip-restore"));
    out.push_back(Flow(Case::Cmpx, "cmpx-skip-restore"));
    out.push_back(Flow(Case::Vcc, "uniform-vccz"));
    out.push_back(SignedBytes());
    out.push_back(Packed(Case::PackedFetch));
    out.push_back(Packed(Case::PackedBody));
    out.push_back(Guarded(Case::GuardedFetch));
    out.push_back(Guarded(Case::GuardedEmpty));
    out.push_back(Guarded(Case::GuardedPair));
    out.push_back(Guarded(Case::GuardedTable));
    out.push_back(Spill());
    return out;
}

Frame MakeFrame(const Fixture& f, U revision) {
    Frame frame;
    if (revision) frame.indices = {65535, 2, 0, 1};
    if (f.kind == Case::Instance) {
        frame.first_instance = revision ? 3 : 0;
        frame.users = {Bits(revision ? 0.875f : 0.125f), Bits(revision ? 0.25f : 0.5f), 0, 0};
    }
    if (f.Branch()) {
        // SCC skip outer, skip inner, both taken. EXEC selects ID 0, ID 2, none.
        constexpr U selections[]{0, 2, 3};
        const auto key =
            f.kind == Case::Scc || f.kind == Case::Vcc ? U(revision != 0) : selections[revision];
        frame.users = {key, U(revision == 2), Bits(revision ? 0.875f : 0.125f), 0};
    }
    if (f.kind == Case::Spill) {
        frame.base = kData + revision * 0x1000u;
        frame.users = {frame.base, 0};
        frame.data = {0xdeadbeefu, Bits(revision ? 0.25f : 0.875f), 0xdeadbeefu,
                      Bits(revision ? 0.625f : 0.125f)};
    }
    if (f.kind == Case::Layer) {
        frame.layer = revision ? 0 : 1;
        frame.users[0] = 0x8800u | frame.layer; // POS1.Z high bits must not select a slice.
    }
    if (!f.fetch.empty() || f.Packed()) {
        const bool pair = f.Interleaved() || f.Packed() || f.Guarded();
        frame.base = kData + revision * 0x1000u;
        frame.stride = pair && revision ? 48 : 32;
        if (f.Guarded()) frame.stride += 16;
        frame.users = {kFetchAddress, 0, kTable, 0};
        const U size = 3 * frame.stride;
        frame.data.resize((size + (pair ? 16 : 0)) / 4, 0xdeadbeefu);
        frame.descriptors = {frame.base,      frame.stride << 16, 3, f.Interleaved() ? kFloat4 : kUs8,
                             frame.base + 16, frame.stride << 16, 3, kFloat4};
        if (f.Guarded()) {
            frame.users = {kFetchAddress, 0, kTable, 0, frame.base, frame.stride << 16, 3, 0x20000facu};
            frame.pixel_flags = f.Paired() ? revision : 3;
            frame.data[0] = frame.pixel_flags;
            frame.descriptors = {};
            if (f.kind != Case::GuardedEmpty)
                frame.descriptors = {frame.base + 16, frame.stride << 16, 3, kFloat4};
        }
        if (f.Packed()) {
            frame.descriptors[3] = f.kind == Case::SignedBytes ? kSint8 : kSnorm10;
            frame.descriptors[7] = f.kind == Case::SignedBytes ? kSint8x2 : kUf11;
            if (f.kind == Case::PackedBody) frame.users = frame.descriptors;
        }
    }
    constexpr std::array<float, 3> depth{0.125f, 0.375f, 0.75f};
    constexpr std::array<Pixel, 3> colours{
        {{0.125f, 0.75f, 0.25f, 1.0f}, {0.75f, 0.5f, 0.5f, 0.5f}, {1.0f, 0.25f, 1.0f, 0.25f}}};
    for (U i = 0; i < 3; ++i) {
        auto& v = frame.expected[i];
        const float x = i == 1 ? 0.75f : -0.75f;
        const float y = i == 2 ? 0.25f : -0.75f;
        const float w = f.Interleaved() ? float(1u << i) : 1.0f;
        const float z = f.Interleaved() ? depth[i] : 0.25f;
        v.clip = {x * w, (f.kind == Case::Inverted ? y : -y) * w, z * w, w};
        v.attr = kConstant;
        if (f.kind == Case::Instance) {
            v.attr = {float(frame.first_instance), revision ? 0.875f : 0.125f, revision ? 0.25f : 0.5f,
                      float(i)};
        } else if (f.kind == Case::Spill) {
            v.attr = revision ? Pixel{0.625f, 0.25f, 0, 1} : Pixel{0.125f, 0.875f, 0, 1};
        } else if (f.kind == Case::Scc) {
            constexpr std::array<Pixel, 3> states{{{0.5f, 0.125f, 0, 0}, {2, 1, 0, 0}, {1, 0.5f, 1, 0}}};
            v.attr = states[revision];
            v.attr[3] = float(i);
        } else if (f.kind == Case::Vcc) {
            v.attr = revision ? Pixel{0.875f, float(i), 2, 0} : Pixel{0.125f, float(i), 0.5f, 1};
        } else if (f.kind == Case::Exec || f.kind == Case::Cmpx) {
            const float t = revision ? 0.875f : 0.125f;
            const bool active = (revision == 0 && i == 0) || (revision == 1 && i == 2);
            v.attr = active ? Pixel{2, float(i), 0, t} : Pixel{t, float(i), 0.5f, 1};
        } else if (f.Guarded()) {
            auto* dst = frame.data.data() + i * frame.stride / 4;
            const Pixel position{x, y, z, w};
            const auto colour = colours[(i + revision) % 3];
            std::memcpy(dst + 4, colour.data(), sizeof(colour));
            std::memcpy(dst + 8, position.data(), sizeof(position));
            v.attr = f.kind == Case::GuardedEmpty ? Pixel{} : colour;
            // The readback probe inspects even the channels hidden by the
            // paired PS. Verify a deterministic zero on its skipped paths.
            if (!(frame.pixel_flags & 1)) v.attr[0] = 0;
            if (!(frame.pixel_flags & 2)) v.attr[1] = 0;
        } else if (f.kind == Case::SignedBytes) {
            constexpr std::array<Pixel, 3> samples{{{-128, 127, -1, 1}, {-1, -128, 0, 1}, {127, 0, -128, 1}}};
            v.attr = samples[(i + revision) % 3];
            const auto byte = [&](U lane) { return static_cast<U>(static_cast<int>(v.attr[lane])) & 255u; };
            frame.data[i * frame.stride / 4] = 0xaaaaaa00u | byte(0);
            frame.data[i * frame.stride / 4 + 4] = 0xbbbb0000u | byte(1) | (byte(2) << 8);
        } else if (f.Packed()) {
            struct Tags {
                U normal, floats;
                Pixel expected;
            };
            // SNORM XYZ vectors (-512,-511,511), (-257,256,1), (510,-1,0).
            // Unsigned float XYZ includes unequal mantissas, normal values
            // and largest subnormals in the 11-bit Y and 10-bit Z fields.
            constexpr Tags tags[]{
                {0xdff80600u, 0x7c1d03c0u, {-1 + 0.75f, -1 + 1.5f, 1 + 1.0f, 1}},
                {0xc01402ffu,
                 0x705e1b41u,
                 {-257 / 511.f + 1.046875f, 256 / 511.f + 0.515625f, 1 / 511.f + 0.25390625f, 1}},
                {0xc00ffdfeu,
                 0x07c1fb3fu,
                 {510 / 511.f + 63 * 0x1p-20f, -1 / 511.f + 31 * 0x1p-19f, 0.248046875f, 1}}};
            const auto& tag = tags[(i + revision) % 3];
            frame.data[i * frame.stride / 4] = tag.normal;
            frame.data[i * frame.stride / 4 + 4] = tag.floats;
            v.attr = tag.expected;
        } else if (f.kind == Case::Sparse) {
            const U packed = kSelectors[i] ^ (revision ? 0xffffffu : 0);
            frame.data[i * frame.stride / 4] = packed;
            for (U lane = 0; lane < 3; ++lane)
                v.attr[lane] = float((packed >> (lane * 8)) & 255u) / 255.0f;
        } else if (f.Interleaved()) {
            const float guest_z = f.kind == Case::Inverted ? 2 * z - 1 : z;
            const Pixel position =
                f.kind == Case::Reciprocal ? Pixel{x, y, z, 1 / w} : Pixel{x * w, y * w, guest_z * w, w};
            const auto colour = colours[(i + revision) % 3];
            auto* dst = frame.data.data() + i * frame.stride / 4;
            std::memcpy(dst, position.data(), sizeof(position));
            std::memcpy(dst + 4, colour.data(), sizeof(colour));
            v.attr = colour;
            v.attr[2] = std::fma(colour[1], colour[2], 0.25f);
        }
    }
    return frame;
}

PixelPair Expected(const Frame& f, U x, U y, U layer) {
    if (layer != f.layer) return {};
    // Independent analytical rasterization. No pixel center falls on an edge.
    const double px = x + 0.5, py = y + 0.5;
    const double b = (px - 4) / 24;
    const double c = (f.expected[0].clip[1] > 0 ? py - 4 : 28 - py) / 16;
    const std::array<double, 3> lambda{1 - b - c, b, c};
    if (std::ranges::any_of(lambda, [](double t) { return t <= 0; })) return {};
    double reciprocal = 0, depth = 0;
    std::array<double, 4> channels{};
    for (U i = 0; i < 3; ++i) {
        const auto& v = f.expected[i];
        const double q = lambda[i] / v.clip[3];
        reciprocal += q;
        depth += q * v.clip[2];
        for (U j = 0; j < 4; ++j)
            channels[j] += q * v.attr[j];
    }
    PixelPair out;
    for (U j = 0; j < 4; ++j)
        out.colour[j] = float(channels[j] / reciprocal);
    out.position = {float(px / kSide), float(py / kSide), float(depth), float(reciprocal)};
    return out;
}

air::VertexState State(const Fixture& f, const Frame& frame) {
    air::VertexState state{};
    state.user_sgprs = f.users;
    state.vgprs = 16;
    state.vgpr_comp_count = f.kind == Case::Instance ? 3 : 0;
    state.sgprs = 16;
    state.output = f.output;
    state.fetch.words = f.fetch;
    state.guarded_parameters = f.Guarded();
    state.fetch.empty_fetch = f.kind == Case::GuardedEmpty;
    if (f.Paired()) {
        constexpr U flags = 0xc0000000u | (8u << 22) | (6u << 15) | 256u;
        constexpr U test = 0xbf000000u | (13u << 16) | (128u << 8) | 6u;
        constexpr U p1 = 0xc8000000u, p2 = 0xc8010000u;
        static constexpr U pixel[]{flags, 0xbf8c0000u,
                                   test, 0xbf840002u, p1, p2,
                                   test + 256u, 0xbf840002u, p1 + 256u, p2 + 256u, 0xbf810000u};
        // The indirect form fetches s[4:7] from s[12:13] + 12 dwords,
        // waits for the table, then reads flags through that descriptor.
        static constexpr auto indirect = [] {
            constexpr U table = 0xc0000000u | (2u << 22) | (4u << 15) | (6u << 9) | 256u | 12u;
            std::array<U, std::size(pixel) + 2> words{table, 0xbf8c0000u};
            std::copy(std::begin(pixel), std::end(pixel), words.begin() + 2);
            words[2] |= 2u << 9;
            return words;
        }();
        static constexpr auto io = [] {
            IoState s{};
            s.num_interp = 1;
            s.varyings[0] = {0, 15};
            return s;
        }();
        state.pixel_io = &io;
        if (f.kind == Case::GuardedTable) {
            state.pixel_users = 14;
            state.pixel_code = indirect;
        } else {
            state.pixel_users = 4;
            state.pixel_code = pixel;
        }
    }
    if (f.kind == Case::PackedBody || f.Guarded()) {
        state.buffer_control = [users = frame.users](const Resource& r) -> std::optional<U> {
            if (r.kind != ResourceKind::Buffer || r.word_count != 4 || !r.formatted) return {};
            const U base = r.words[0].value;
            if (base != 0 && base != 4) return {};
            for (U i = 0; i < 4; ++i) {
                if (r.words[i].source != WordSource::UserSGPR || r.words[i].value != base + i) return {};
            }
            return users[base + 3];
        };
    }
    if (!f.fetch.empty()) {
        state.fetch.control = [table = frame.descriptors, n = (f.Interleaved() || f.Packed()) ? 8u : 4u](
                                  U root, U offset) -> std::optional<U> {
            if (root != 2 || offset >= n || (offset & 3u)) return {};
            return table[offset + 3];
        };
    }
    return state;
}

std::optional<BindingPlan> Bind(const Fixture& f, const Frame& frame, const air::VertexEntry& entry) {
    if (f.users > frame.users.size()) return {};
    const auto table = std::span(frame.descriptors).first((f.Interleaved() || f.Packed()) ? 8 : 4);
    const auto bytes = frame.data.size() * sizeof(U);
    BindingReader reader;
    reader.extent = [&](U, ResourceKind kind, U root,
                        std::uint64_t address) -> std::optional<std::uint64_t> {
        if (f.kind == Case::Spill && kind == ResourceKind::RootMemory && root == 0 && address == frame.base)
            return bytes;
        if (kind == ResourceKind::RootMemory && root == 2 && address == kTable) return table.size_bytes();
        if (kind != ResourceKind::Buffer || root != kNoSgpr || address < frame.base ||
            address - frame.base >= bytes)
            return {};
        return bytes - (address - frame.base);
    };
    reader.read = [&](U, U root, std::uint64_t address, std::span<U> dst) -> std::size_t {
        if (root != 2 || (address & 3u) || address < kTable || address - kTable > table.size_bytes())
            return 0;
        const auto offset = (address - kTable) / sizeof(U);
        if (dst.size() > table.size() - offset) return 0;
        std::copy_n(table.data() + offset, dst.size(), dst.data());
        return dst.size();
    };
    auto plan = ResolveBindings(entry.bindings, std::span(frame.users).first(f.users), reader);
    if (!plan || plan.resources.size() != entry.bindings.size()) return {};
    for (const auto& control : entry.buffer_controls) {
        if (control.resource >= plan.resources.size()) return {};
        const auto& r = plan.resources[control.resource];
        if (r.word_count != 4 || r.words[3] != control.control || !r.provenance.formatted) return {};
        const auto live = control.pixel_flags == kNoSgpr ? control.required_flags :
                          control.required_flags & frame.pixel_flags;
        if (control.explicit_float4 &&
            (!air::vertex::MatchesExplicitFloat4(control.control, r) || r.address != frame.base ||
             frame.data.empty() || (frame.data[0] & live) != live))
            return {};
    }
    if (entry.fetch) {
        const auto resources = std::span(plan.resources);
        const auto n = entry.fetch->bindings.size();
        if (entry.fetch_begin > resources.size() || n > resources.size() - entry.fetch_begin ||
            !air::vertex::MatchesFetch(*entry.fetch, resources.subspan(entry.fetch_begin, n)))
            return {};
    }
    for (U i = 0; i < plan.resources.size(); ++i) {
        const auto& r = plan.resources[i];
        if (f.kind == Case::GuardedEmpty && i == 1) {
            if (r.slot != 2 || !air::vertex::EmptyFetch(r) || plan.parameters.bytes[r.slot] ||
                plan.parameters.stride[r.slot])
                return {};
            continue;
        }
        if (f.kind == Case::Spill) {
            if (r.slot != 1 || r.buffer || r.dummy || r.address != frame.base || r.byte_length != 16 ||
                plan.parameters.bytes[r.slot] != 16)
                return {};
            continue;
        }
        if (!r.buffer || r.dummy || r.slot != i + 1 || r.slot >= kBufferSlots ||
            r.address != std::uint64_t(frame.base) + i * 16 || r.byte_length != 3 * frame.stride ||
            plan.parameters.bytes[r.slot] != r.byte_length ||
            plan.parameters.stride[r.slot] != frame.stride)
            return {};
    }
    return plan;
}

bool CheckReference() {
    const auto cases = Cases();
    for (const auto& f : cases) {
        for (U k = 0; k < f.draws; ++k) {
            auto frame = MakeFrame(f, k);
            U covered = 0;
            for (U layer = 0; layer < f.Layers(); ++layer)
                for (U y = 0; y < kSide; ++y)
                    for (U x = 0; x < kSide; ++x)
                        covered += Expected(frame, x, y, layer).colour != kClear;
            if (covered != 192) return false;
            const auto sample = Expected(frame, 8, f.kind == Case::Inverted ? 23 : 8, frame.layer);
            if (sample.colour == kClear || Expected(frame, 31, 31, frame.layer).colour != kClear)
                return false;
            if (f.Interleaved()) {
                if (sample.position[3] != 0.6953125f || sample.position[2] != 0.34765625f) return false;
            } else if (sample.position[3] != 1.0f || sample.position[2] != 0.25f)
                return false;
            if (f.kind == Case::Instance && sample.colour[0] != frame.first_instance) return false;
        }
    }
    return true;
}

bool Preflight(const std::vector<Fixture>& fixtures, std::vector<air::VertexModule>& modules) {
    if (!CheckReference() || fixtures.empty() || !modules.empty()) {
        std::fprintf(stderr, "FAIL analytical reference or fixture set\n");
        return false;
    }
    bool ok = true;
    for (const auto& f : fixtures) {
        const auto initial = MakeFrame(f, 0);
        const auto state = State(f, initial);
        modules.push_back(air::BuildVertex(f.code, state));
        const auto& module = modules.back();
        const auto& e = module.entry;
        if (!Interface(f, module)) {
            std::fprintf(stderr,
                         "FAIL %s interface error=%u pc=%u resources=%zu "
                         "parameters=%u attributes=%zu %s\n",
                         f.name, unsigned(e.failure), e.error_pc, e.bindings.size(),
                         unsigned(e.uses_parameters), e.fetch ? e.fetch->attributes.size() : 0,
                         e.reason.c_str());
            ok = false;
            continue;
        }
        for (U k = 0; k < f.draws; ++k) {
            auto frame = MakeFrame(f, k);
            if (!Bind(f, frame, e)) {
                std::fprintf(stderr, "FAIL %s binding revision %u\n", f.name, k);
                ok = false;
            }
            if (f.Guarded() && (frame.pixel_flags & 2u)) {
                frame.data[0] ^= 2u;
                if (Bind(f, frame, e)) {
                    std::fprintf(stderr, "FAIL %s accepted disabled colour flag\n", f.name);
                    ok = false;
                }
                frame.data[0] ^= 2u;
            }
            if (!f.fetch.empty() || f.Packed()) {
                const U location = (f.Interleaved() || f.Packed()) ? 7 : 3;
                if (f.kind == Case::PackedBody) frame.users[location] ^= 1u;
                frame.descriptors[location] ^= 1u;
                if (Bind(f, frame, e)) {
                    std::fprintf(stderr, "FAIL %s accepted stale descriptor\n", f.name);
                    ok = false;
                }
                frame = MakeFrame(f, k);
                frame.data.clear();
                if (Bind(f, frame, e)) {
                    std::fprintf(stderr, "FAIL %s accepted missing storage\n", f.name);
                    ok = false;
                }
            }
        }
        if (f.kind == Case::Vcc) {
            auto varying = f.code;
            varying[6] = 0x7d840000u; // VCC is now (s0 == vertex_id).
            if (air::BuildVertex(varying, state)) {
                std::fprintf(stderr, "FAIL %s treated wave-wide VCCZ as per-lane\n", f.name);
                ok = false;
            }
        }
        if (f.kind == Case::Exec) {
            auto leak = f.code;
            leak[10] = 0xbe8203f2u;                    // s2=1 inside the EXECZ-skippable block
            leak.insert(leak.begin() + 13, Mov(9, 2)); // consume after rejoin
            if (air::BuildVertex(leak, state)) {
                std::fprintf(stderr, "FAIL %s used a divergent SALU scalar after rejoin\n", f.name);
                ok = false;
            }
        }
        if (f.kind == Case::Spill) {
            auto uninitialized = f.code;
            uninitialized[9] ^= (1u << 9); // read lane 62 after writing 63 and 13
            auto overwritten = f.code;
            overwritten.insert(overwritten.begin() + 9, Mov(15, 128));
            auto short_root = initial;
            short_root.data.pop_back();
            if (air::BuildVertex(uninitialized, state) || air::BuildVertex(overwritten, state) ||
                Bind(f, short_root, e)) {
                std::fprintf(stderr, "FAIL %s accepted stale lane or short root\n", f.name);
                ok = false;
            }
        }
        if (f.kind == Case::Instance) {
            auto missing = state;
            missing.vgpr_comp_count = 0;
            if (air::BuildVertex(f.code, missing)) {
                std::fprintf(stderr, "FAIL %s accepted missing instance ID\n", f.name);
                ok = false;
            }
        }
        if (!f.fetch.empty() || f.Packed()) {
            auto missing = state;
            missing.fetch.control = {};
            missing.buffer_control = {};
            if (air::BuildVertex(f.code, missing)) {
                std::fprintf(stderr, "FAIL %s accepted unresolved format\n", f.name);
                ok = false;
            }
        }
    }
    // No valid position export, no usable native stage.
    constexpr std::array<U, 3> missing_position{0xbeeb03ffu, 0u, 0xbf810000u};
    if (air::BuildVertex(missing_position, air::VertexState{})) {
        std::fprintf(stderr, "FAIL accepted missing position\n");
        ok = false;
    }
    if (ok)
        std::printf("PASS vertex CPU reference and draw-time binding checks cases=%zu\n", fixtures.size());
    return ok;
}

} // namespace armgt::direct::vertex_test
