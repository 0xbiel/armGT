#include <armgt/direct/sky.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;

void Require(bool condition, int line) {
    if (!condition) {
        std::fprintf(stderr, "sky test failure on line %d\n", line);
        std::abort();
    }
}
#define REQUIRE(expr) Require(static_cast<bool>(expr), __LINE__)

// Minimal GCN Sea Islands encoders for synthetic sky kernels.
U Sop1(U op, U dst, U src) { return 0xbe800000u | (dst << 16) | (op << 8) | src; }
U Sop2(U op, U dst, U a, U b) { return 0x80000000u | (op << 23) | (dst << 16) | (b << 8) | a; }
U Sopk(U op, U dst, std::int16_t imm) {
    return 0xb0000000u | (op << 23) | (dst << 16) | static_cast<U>(static_cast<std::uint16_t>(imm));
}
U Sopc(U op, U a, U b) { return 0xbf000000u | (op << 16) | (b << 8) | a; }
U Sopp(U op, std::int16_t imm = 0) {
    return 0xbf800000u | (op << 16) | static_cast<U>(static_cast<std::uint16_t>(imm));
}
U Smrd(U op, U dst, U base_pair, U off, bool imm = true) {
    return 0xc0000000u | (op << 22) | (dst << 15) | ((base_pair / 2) << 9) | (U(imm) << 8) | off;
}
U Vop1(U op, U vdst, U src) { return 0x7e000000u | (vdst << 17) | (op << 9) | src; }
U Vop2(U op, U vdst, U src0, U vsrc1) { return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0; }
U Vopc(U op, U src0, U vsrc1) { return 0x7c000000u | (op << 17) | (vsrc1 << 9) | src0; }
void PushVop3(std::vector<U>& w, U op, U dst, U sdst, U src0, U src1, U src2 = 0) {
    w.push_back(0xd0000000u | (op << 17) | (sdst << 8) | dst);
    w.push_back((src2 << 18) | (src1 << 9) | src0);
}
void PushMimg(std::vector<U>& w, U op, U dmask, bool da, U vaddr, U vdata, U srsrc, U ssamp) {
    w.push_back(0xf0000000u | (op << 18) | (U(da) << 14) | (dmask << 8));
    w.push_back(((ssamp / 4) << 21) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr);
}

struct Options {
    bool bounds_guard = true;
    bool balanced_inner_exec = true;
    bool restore_inner_exec = true;
    bool skip_store_with_scc = false;
    bool duplicate_getpc = false;
    bool omit_getpc = false;
    bool use_dead_fourth_word = false;
    bool table_inside_code = false;
    bool bad_table_control = false;
    bool bad_da_on_img0 = false;
    bool cube_face = false;
    bool array_img4 = false;
    bool shared_sampler2 = false;
    bool omit_last_sample = false;
    bool omit_store = false;
    U readfirst_dst = 106; // vcc
    U bfe_dst = 106;       // vcc
};

std::vector<U> BuildSky(const Options& opt = {}) {
    std::vector<U> w;
    // Compute base X/Y = group.xy << 3, coords v4/v5 = base + lane.xy
    w.push_back(Sop2(30, 106, 16, 131));          // s_lshl_b32 s106, s16, 3
    w.push_back(Sop2(30, 19, 17, 131));           // s_lshl_b32 s19, s17, 3
    w.push_back(Smrd(9, 16, 0, 0));               // s_buffer_load_dwordx2 s[16:17], s[0:3], 0 (params[0..1])
    w.push_back(Vop2(37, 4, 106, 0));             // v_add_i32 v4, vcc, s106, v0 (Coord 0)
    PushVop3(w, 349, 5, 0, 19, 128, 257);         // v_sad_u32 v5, s19, 0, v1 (Coord 1)
    w.push_back(Sopp(12, 0x007f));                // s_waitcnt lgkmcnt(0)

    std::size_t guard_branch_pc = 0;
    if (opt.bounds_guard) {
        PushVop3(w, 193, 20, 0, 16, 260);         // v_cmp_lt_u32_e64 s[20:21], s16, v4 (params[0] < x)
        w.push_back(Vopc(193, 17, 5));            // v_cmp_lt_u32_e32 vcc, s17, v5 (params[1] < y)
        w.push_back(Sop2(27, 106, 106, 20));      // s_nor_b64 vcc, vcc, s[20:21]
        w.push_back(Sop1(36, 106, 106));          // s_and_saveexec_b64 vcc, vcc
        guard_branch_pc = w.size();
        w.push_back(Sopp(8, 0));                  // s_cbranch_execz end (patched below)
    }

    // Load params[13] into s22 and compute Layer = cvt_i32_f32(params[13] + cvt_f32_u32(group.z))
    w.push_back(Smrd(8, 22, 0, 13));              // s_buffer_load_dword s22, s[0:3], 13
    w.push_back(Vop1(5, 6, 18));                  // v_cvt_f32_u32 v6, s18 (GroupFloat)
    w.push_back(Sopp(12, 0x007f));
    w.push_back(Vop2(3, 6, 22, 6));               // v_add_f32 v6, s22, v6 (FaceFloat)
    w.push_back(Vop1(8, 6, 262));                 // v_cvt_i32_f32 v6, v6 (Layer)

    // First broadcast (to s20) and second broadcast (to opt.readfirst_dst, default vcc)
    w.push_back(Vop1(2, 20, 262));                // v_readfirstlane_b32 s20, v6
    w.push_back(Vop1(2, opt.readfirst_dst, 262)); // v_readfirstlane_b32 dst, v6
    // Row offset = Layer * 12 -> s23
    w.push_back(Sop2(38, 23, opt.readfirst_dst, 140)); // s_mul_i32 s23, readfirst_dst, 12

    // Optional balanced or unbalanced inner EXEC branch
    if (opt.balanced_inner_exec) {
        w.push_back(Vopc(193, 128, 4));           // v_cmp_lt_u32 vcc, 0, v4
        w.push_back(Sop1(36, 24, 106));           // s_and_saveexec_b64 s[24:25], vcc
        w.push_back(Sopp(8, 1));                  // s_cbranch_execz +1
        w.push_back(Vop1(1, 0, 260));             // v_mov_b32 v0, v4
        w.push_back(Sop2(21, 126, 24, 126));      // s_andn2_b64 exec, s[24:25], exec
        w.push_back(Sopp(8, 1));                  // s_cbranch_execz +1
        w.push_back(Vop1(1, 0, 261));             // v_mov_b32 v0, v5
        if (opt.restore_inner_exec) {
            w.push_back(Sop1(4, 126, 24));        // s_mov_b64 exec, s[24:25]
        }
    }

    // No-op self move (like s_mov_b64 vcc, vcc in cs-23.bin)
    w.push_back(Sop1(4, 106, 106));

    // Embedded face table via S_GETPC_B64
    if (!opt.omit_getpc) {
        w.push_back(Sop1(31, 28, 0));             // s_getpc_b64 s[28:29]
    }
    if (opt.duplicate_getpc) {
        w.push_back(Sop1(31, 30, 0));
    }
    w.push_back(Sop2(0, 28, 255, 28));            // s_add_u32 s28, lit, s28
    w.push_back(opt.table_inside_code ? 4u : 4096u);
    w.push_back(Sop2(4, 29, 128, 29));            // s_addc_u32 s29, 0, s29
    w.push_back(Sopk(0, 30, 72));                 // s_movk_i32 s30, 72
    w.push_back(Sop1(3, 31, 255));                // s_mov_b32 s31, control
    w.push_back(opt.bad_table_control ? 0x8000c000u : 0x0000c000u); // data=1(bits15..18=1->0x8000), num=4(bits12..14=4->0x4000)
    w.push_back(Smrd(10, 32, 28, 23, false));     // s_buffer_load_dwordx4 s[32:35], s[28:31], s23
    w.push_back(Sopp(12, 0x007f));
    w.push_back(Vop1(1, 0, 32));                  // v_mov_b32 v0, s32
    w.push_back(Vop1(1, 1, 33));                  // v_mov_b32 v1, s33
    w.push_back(Vop1(1, 2, 34));                  // v_mov_b32 v2, s34
    if (opt.use_dead_fourth_word) {
        w.push_back(Vop1(1, 3, 35));              // illegal read of 4th word!
    } else {
        w.push_back(Vop1(1, 3, 242));             // v_mov_b32 v3, 1.0f
    }

    // Load 3 samplers into s[36:47]
    w.push_back(Smrd(2, 36, 14, 0));              // smp0 -> s[36:39]
    w.push_back(Smrd(2, 40, 14, 4));              // smp1 -> s[40:43]
    w.push_back(Smrd(2, 44, 14, 8));              // smp2 -> s[44:47]

    // Sample all 5 images across 8 IMAGE_SAMPLE_LZ instructions (39) using all 3 samplers.
    // img0 (DA=1 unless bad_da_on_img0) with smp1 (4 samples), img1..2 with smp0, img3 with smp1, img4 with smp2
    w.push_back(Smrd(3, 24, 12, 0));              // img0 -> s[24:31]
    w.push_back(Sopp(12, 0x007f));
    for (int k = 0; k < 4; ++k)
        PushMimg(w, 39, 7, !opt.bad_da_on_img0, 0, 0, 24, 40); // img0, smp1

    w.push_back(Smrd(3, 24, 12, 8));              // img1 -> s[24:31]
    w.push_back(Sopp(12, 0x007f));
    PushMimg(w, 39, 3, false, 0, 0, 24, 36);      // img1, smp0

    w.push_back(Smrd(3, 24, 12, 16));             // img2 -> s[24:31]
    w.push_back(Sopp(12, 0x007f));
    PushMimg(w, 39, 3, false, 0, 0, 24, 36);      // img2, smp0

    w.push_back(Smrd(3, 24, 12, 24));             // img3 -> s[24:31]
    w.push_back(Sopp(12, 0x007f));
    PushMimg(w, 39, 7, false, 0, 0, 24, opt.shared_sampler2 ? 44 : 40); // img3

    w.push_back(Smrd(3, 24, 12, 32));             // img4 -> s[24:31]
    w.push_back(Sopp(12, 0x007f));
    if (!opt.omit_last_sample) {
        if (opt.cube_face) PushVop3(w, 324, 2, 0, 256, 257, 259); // v_cubeid_f32 v2
        PushMimg(w, 39, 7, opt.array_img4, 0, 0, 24, 44);  // img4, smp2
    }

    std::size_t scc_branch_pc = 0;
    if (opt.skip_store_with_scc) {
        w.push_back(Sopc(0, 16, 128));            // s_cmp_eq_i32 s16, 0
        scc_branch_pc = w.size();
        w.push_back(Sopp(4, 0));                  // s_cbranch_scc0 end (patched below)
    }

    // Target descriptor cube -> 2D array rewrite using S_BFE_U32 into opt.bfe_dst
    w.push_back(Sop2(39, opt.bfe_dst, 8, 255));   // s_bfe_u32 bfe_dst, s8, (13<<16)
    w.push_back(13u << 16);
    w.push_back(Sop2(38, opt.bfe_dst, opt.bfe_dst, 134)); // s_mul_i32 bfe_dst, bfe_dst, 6
    w.push_back(Sop2(2, opt.bfe_dst, opt.bfe_dst, 133));  // s_add_i32 bfe_dst, bfe_dst, 5
    const U other_tmp = opt.bfe_dst == 106 ? 107u : 106u;
    w.push_back(Sop2(14, other_tmp, 255, opt.bfe_dst));   // s_and_b32 other_tmp, 0x1fff, bfe_dst
    w.push_back(0x00001fffu);
    w.push_back(Sop2(14, opt.bfe_dst, 8, 255));   // s_and_b32 bfe_dst, s8, 0xffffe000
    w.push_back(0xffffe000u);
    w.push_back(Sop2(16, 8, other_tmp, opt.bfe_dst)); // s_or_b32 s8, other_tmp, bfe_dst
    w.push_back(Sop2(14, opt.bfe_dst, 7, 255));   // s_and_b32 bfe_dst, s7, 0x0fffffff
    w.push_back(0x0fffffffu);
    w.push_back(Sop2(16, 7, 255, opt.bfe_dst));   // s_or_b32 s7, 0xd0000000, bfe_dst
    w.push_back(0xd0000000u);

    if (!opt.omit_store) {
        // IMAGE_STORE v[0:3], v[4:6], s[4:11] (dmask=0xf, da=1)
        PushMimg(w, 8, 15, true, 4, 0, 4, 0);
    }

    const std::size_t end_pc = w.size();
    w.push_back(Sopp(1, 0));                      // s_endpgm

    if (opt.bounds_guard) {
        const auto rel = static_cast<std::int16_t>(end_pc - guard_branch_pc - 1);
        w[guard_branch_pc] = Sopp(8, rel);
    }
    if (opt.skip_store_with_scc) {
        const auto rel = static_cast<std::int16_t>(end_pc - scc_branch_pc - 1);
        w[scc_branch_pc] = Sopp(4, rel);
    }
    return w;
}

void ValidAndVcc() {
    const SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::D2};
    const auto code = BuildSky();
    const auto k = CompileSky(code, imgs);
    REQUIRE(k.has_value());
    REQUIRE(k->full_coverage);
    REQUIRE(k->table_offset >= code.size() * 4);
    REQUIRE(k->source.find("kernel void armgt_direct_sky") != std::string::npos);
    REQUIRE(k->source.find("texture2d_array<float, access::sample> img0") != std::string::npos);
    REQUIRE(k->source.find("texture2d<float, access::sample> img1") != std::string::npos);
    REQUIRE(k->source.find("dst.write(") != std::string::npos);
    REQUIRE(k->source.find("[[maybe_unused]] const uint pred=") != std::string::npos);
    REQUIRE(k->source.find("s106=s106;") == std::string::npos);
    REQUIRE(k->source.find("clamp(as_type<float>(") == std::string::npos);

    // Also allow vcc + 1 (107) on both V_READFIRSTLANE and S_BFE_U32
    Options hi{};
    hi.readfirst_dst = 107;
    hi.bfe_dst = 107;
    const auto k_hi = CompileSky(BuildSky(hi), imgs);
    REQUIRE(k_hi.has_value());
    REQUIRE(k_hi->full_coverage);
}

void SaturateAxes() {
    const SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::D2};
    const auto code = BuildSky();

    // Bit 0 on sampler 0 -> clamps U on img1/img2 samples only
    const auto k0 = CompileSky(code, imgs, SkySamplerSaturate{1, 0, 0});
    REQUIRE(k0.has_value());
    REQUIRE(k0->source.find("img1.sample(smp0, float2(as_type<float>(as_type<uint>(clamp(as_type<float>(v0),0.0f,1.0f))), as_type<float>(v1))") != std::string::npos);
    REQUIRE(k0->source.find("img3.sample(smp1, float2(as_type<float>(v0), as_type<float>(v1))") != std::string::npos);

    // Bit 1 on sampler 1 -> clamps V on img0 (D2Array) and img3 (D2), never clamping the array slice index
    const auto k1 = CompileSky(code, imgs, SkySamplerSaturate{0, 2, 0});
    REQUIRE(k1.has_value());
    REQUIRE(k1->source.find("img0.sample(smp1, float2(as_type<float>(v0), as_type<float>(as_type<uint>(clamp(as_type<float>(v1),0.0f,1.0f)))), agd_array_slice(as_type<float>(v2), img0.get_array_size())") != std::string::npos);

    // Bits 0|1 on sampler 2 -> clamps both U and V on img4
    const auto k2 = CompileSky(code, imgs, SkySamplerSaturate{0, 0, 3});
    REQUIRE(k2.has_value());
    REQUIRE(k2->source.find("img4.sample(smp2, float2(as_type<float>(as_type<uint>(clamp(as_type<float>(v0),0.0f,1.0f))), as_type<float>(as_type<uint>(clamp(as_type<float>(v1),0.0f,1.0f))))") != std::string::npos);

    // Reject unsupported saturate bits
    REQUIRE(!CompileSky(code, imgs, SkySamplerSaturate{4, 0, 0}));
    REQUIRE(!CompileSky(code, imgs, SkySamplerSaturate{0, 0, 8}));
}

void ProjectedCube() {
    const SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::Cube};
    const auto code = BuildSky({.cube_face = true});
    const auto k = CompileSky(code, imgs, {1, 0, 3});
    REQUIRE(k && k->full_coverage);
    REQUIRE(k->source.find("texture2d_array<float, access::sample> img4 [[texture(5)]]") != std::string::npos);
    REQUIRE(k->source.find("img4.sample(smp2, float2(as_type<float>(as_type<uint>(as_type<float>(v0)-1.0f)), "
                           "as_type<float>(as_type<uint>(as_type<float>(v1)-1.0f))), "
                           "agd_array_slice(as_type<float>(v2), img4.get_array_size()), level(0.0f))") != std::string::npos);
    REQUIRE(k->source.find("img1.sample(smp0, float2(as_type<float>(as_type<uint>(clamp(") != std::string::npos);
    REQUIRE(!CompileSky(BuildSky(), imgs)); // no proven face
    REQUIRE(!CompileSky(BuildSky({.cube_face = true, .array_img4 = true}), imgs));
    REQUIRE(!CompileSky(BuildSky({.cube_face = true, .shared_sampler2 = true}), imgs));
}

void InactiveCube() {
    SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::Cube};
    auto code = BuildSky({.bounds_guard = false, .cube_face = true});
    REQUIRE(!CompileSky(code, imgs, {}, true)); // no guarding switch
    const auto at = std::ranges::find(code, Smrd(3, 24, 12, 32));
    REQUIRE(at != code.end());
    const auto first = at - code.begin();
    std::vector<U> guard{Smrd(8, 18, 0, SkyKernel::cube_mode), Sopp(12, 127)};
    PushVop3(guard, 13, 106, 0, 128, 18);
    PushVop3(guard, 13, 16, 0, 242, 18);
    PushVop3(guard, 13, 18, 0, 244, 18);
    // All three branches skip the six-word descriptor, wait, face and sample.
    guard.insert(guard.end(), {Sopp(6, 10), Sop2(15, 106, 126, 16), Sopp(6, 8),
                               Sop2(15, 106, 126, 18), Sopp(7, 6)});
    code.insert(at, guard.begin(), guard.end());
    const auto ordinary = CompileSky(code, imgs);
    REQUIRE(ordinary && ordinary->source.find("img4.sample(smp2") != std::string::npos);
    const auto guarded = CompileSky(code, imgs, {}, true);
    REQUIRE(guarded && guarded->source.find("img4") == std::string::npos &&
            guarded->source.find("smp2") == std::string::npos &&
            guarded->source.find("img3.sample(smp1") != std::string::npos);
    for (const auto& [index, word] : std::array<std::pair<U, U>, 6>{{
            {0, Smrd(8, 18, 0, 47)}, {1, Sopp(12, 0x17f)}, {7, guard[7] ^ 1},
            {11, Sop2(15, 106, 126, 16)}, {12, Sopp(6, 6)}, {14, Sop1(4, 126, 193)}}}) {
        auto bad = code;
        bad[first + index] = word;
        REQUIRE(!CompileSky(bad, imgs, {}, true));
    }
    auto bypass = code;
    bypass.insert(bypass.begin() + first, Sopp(6, 1)); // enter after the parameter load
    REQUIRE(!CompileSky(bypass, imgs, {}, true));
    imgs[4] = ImageKind::D2;
    REQUIRE(!CompileSky(code, imgs, {}, true));
}

void WeatherSky() {
    using Kernel = WeatherSkyKernel;
    Kernel::Images images{};
    images.fill(ImageKind::D2);
    images[0] = ImageKind::D3;
    images[1] = images[2] = images[16] = ImageKind::Cube;
    images[12] = ImageKind::D2Array;

    // Reuse the guarded target, layer and table setup, replacing the sample body.
    auto code = BuildSky({.balanced_inner_exec = false});
    const auto word = [&](U target) -> U& {
        const auto it = std::ranges::find(code, target);
        REQUIRE(it != code.end());
        return *it;
    };
    word(Smrd(9, 16, 0, 0)) = Smrd(9, 16, 0, 184);
    word(Smrd(8, 22, 0, 13)) = Smrd(8, 22, 0, 197);
    word(4096u) = 13500u;
    const auto first = std::ranges::find(code, Smrd(2, 36, 14, 0));
    const auto store = std::ranges::find(code, Sop2(39, 106, 8, 255));
    REQUIRE(first < store && store != code.end());
    const std::vector<U> tail(store, code.end());
    code.erase(first, code.end());
    constexpr std::array<U, 17> samplers{9, 0, 0, 10, 1, 2, 2, 3, 3, 7, 8, 8, 5, 4, 4, 5, 6};
    for (U j = 0; j < images.size(); ++j) {
        code.push_back(Smrd(3, 24, 12, 8 * j));
        if (images[j] == ImageKind::Cube) PushVop3(code, 324, 2, 0, 256, 257, 259);
        for (U k = 0; k < (j < 11 ? 3u : 2u); ++k) {
            const U sampler = j == 0 && k == 2 ? 11 : samplers[j];
            if (sampler < Kernel::sampler_count) {
                code.push_back(Smrd(2, 36, 14, 4 * sampler));
            } else {
                const auto& desc = kWeatherSamplers[sampler - Kernel::sampler_count];
                for (U m = 0; m < 4; ++m) code.insert(code.end(), {Sop1(3, 36 + m, 255), desc[m]});
            }
            code.push_back(Sopp(12, 127));
            const bool mip = (j == 1 || j == 2) && k < 2;
            PushMimg(code, mip ? 36 : 39, 3, j == 12, 0, 0, 24, 36);
        }
    }
    // Last constant-buffer dword and a ray/sphere test with radius 8.
    const auto param = code.size() + 1;
    code.insert(code.end(), {Smrd(8, 38, 0, 255, false), 416, Sopp(12, 127), Vop1(1, 23, 38),
                            Vop2(8, 11, 255, 23), 0xc1000000, Vop1(1, 12, 32), Vop2(8, 3, 267, 11),
                            Vop2(3, 12, 255, 12), 0x41000000, Vop2(31, 3, 268, 12), Vopc(3, 255, 3), 0x42800000});
    const auto threshold = code.size() - 1;
    code.insert(code.end(), {Vop1(32, 1, 257), Vop1(53, 1, 257)});
    REQUIRE(code.size() + tail.size() <= 3295);
    code.resize(3295 - tail.size(), Sopp(0));
    code.insert(code.end(), tail.begin(), tail.end());
    const auto branch = std::ranges::find_if(code, [](U word) { return (word >> 16) == 0xbf88; });
    REQUIRE(branch != code.end());
    *branch = Sopp(8, static_cast<std::int16_t>(code.end() - branch - 2));
    const auto kernel = CompileSky<true>(code, images);
    REQUIRE(kernel && kernel->full_coverage);
    REQUIRE(kernel->source.find("texture3d<float, access::sample> img0") != std::string::npos);
    REQUIRE(kernel->source.find("img1.sample(smp0") != std::string::npos);
    REQUIRE(kernel->source.find("img0.sample(smp11") != std::string::npos);
    REQUIRE(kernel->source.find("dvF(v23)*dvF(v23)") != std::string::npos);
    REQUIRE(kernel->source.find("sin(dvF(v1)*") != std::string::npos);
    images[10] = ImageKind::D3;
    const auto volume = CompileSky<true>(code, images);
    REQUIRE(volume && volume->source.find("img10.sample(smp8, float3(") != std::string::npos);
    images[10] = ImageKind::D2Array;
    REQUIRE(!CompileSky<true>(code, images));
    images[10] = ImageKind::D2;
    code[threshold]++;
    const auto changed = CompileSky<true>(code, images);
    REQUIRE(changed && changed->source.find("dvF(v23)*dvF(v23)") == std::string::npos);
    code[param]++;
    REQUIRE(!CompileSky<true>(code, images));
    code[param]--;
    REQUIRE(!CompileSky<true>(code, images, {}, true)); // no mode guard
    images[0] = ImageKind::D2;
    REQUIRE(!CompileSky<true>(code, images));
    images[0] = ImageKind::D3;
    word(0x01000000u) ^= 1;
    REQUIRE(!CompileSky<true>(code, images)); // an unproved inline sampler
}

void CoverageProof() {
    const SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::D2};

    // Without prologue bounds guard, full_coverage must be false
    Options no_guard{};
    no_guard.bounds_guard = false;
    const auto k_no_guard = CompileSky(BuildSky(no_guard), imgs);
    REQUIRE(k_no_guard.has_value());
    REQUIRE(!k_no_guard->full_coverage);

    // Unbalanced inner EXEC without restore before store -> full_coverage must be false
    Options unbalanced{};
    unbalanced.restore_inner_exec = false;
    const auto k_unbalanced = CompileSky(BuildSky(unbalanced), imgs);
    REQUIRE(k_unbalanced.has_value());
    REQUIRE(!k_unbalanced->full_coverage);

    // Scalar branch skipping store to S_ENDPGM -> full_coverage must be false
    Options skip_store{};
    skip_store.skip_store_with_scc = true;
    const auto k_skip = CompileSky(BuildSky(skip_store), imgs);
    REQUIRE(k_skip.has_value());
    REQUIRE(!k_skip->full_coverage);
}

void Rejections() {
    const SkyImages imgs{ImageKind::D2Array, ImageKind::D2, ImageKind::D2, ImageKind::D2, ImageKind::D2};
    REQUIRE(!CompileSky({}, imgs));
    REQUIRE(!CompileSky(std::vector<U>(1199, 0xbf800000u), imgs));

    {
        Options o{};
        o.omit_getpc = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.duplicate_getpc = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.table_inside_code = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.bad_table_control = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.use_dead_fourth_word = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.readfirst_dst = 60;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.bfe_dst = 60;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.bad_da_on_img0 = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs)); // D2Array sampled with DA=0
    }
    {
        Options o{};
        o.omit_last_sample = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        Options o{};
        o.omit_store = true;
        REQUIRE(!CompileSky(BuildSky(o), imgs));
    }
    {
        SkyImages bad_kind = imgs;
        bad_kind[1] = ImageKind::Cube;
        REQUIRE(!CompileSky(BuildSky(), bad_kind));
    }
}

} // namespace

int main() {
    ValidAndVcc();
    SaturateAxes();
    ProjectedCube();
    InactiveCube();
    WeatherSky();
    CoverageProof();
    Rejections();
    return 0;
}
