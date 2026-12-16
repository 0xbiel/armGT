#include "metal_direct_compute.h"
#include "metal_direct_depth_fixture.h"
#include "test_check.hpp"
#include "metal_direct_wave_fixture.h"
#include "metal_direct_tail_fixture.h"
#include "metal_direct_cube_fixture.h"
#include "metal_direct_cube_filter_fixture.h"
#include "metal_direct_cube_convolve_fixture.h"
#include "metal_direct_volume_fixture.h"
#include "metal_direct_volume_light_fixture.h"
#include "metal_direct_volume_filter_fixture.h"

#include <armgt/guest_memory_map.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <vector>

namespace {
using namespace armgt;
using U = std::uint32_t;

constexpr U End = 0xbf810000u;
constexpr U Wait = 0xbf8c0000u;
constexpr U Format32Uint = (4u << 15) | (4u << 12) | 4u;

constexpr U Move(U vgpr, U src) { return 0x7e000200u | (vgpr << 17) | src; }
constexpr U Sop1(U op, U dst, U src) { return 0xbe800000u | (dst << 16) | (op << 8) | src; }
constexpr U Sop2(U op, U dst, U a, U b) { return 0x80000000u | (op << 23) | (dst << 16) | (b << 8) | a; }
constexpr U Compare(U op, U scalar, U vector) { return 0x7c000000u | (op << 17) | (vector << 9) | scalar; }
constexpr U Load(U op, U dst, U base, U off) {
    return 0xc0000100u | (op << 22) | (dst << 15) | ((base / 2) << 9) | off;
}
constexpr U Buffer(U op, U mode = 2) { return 0xe0000000u | (op << 18) | (mode << 12); }
constexpr U Args(U descriptor, U data, U addr) {
    return 0x80000000u | ((descriptor / 4) << 16) | (data << 8) | addr;
}

MetalGuestComputeDispatch Dispatch(U users = 6) {
    MetalGuestComputeDispatch d{};
    d.shader_address = 0x32000;
    d.pgm_rsrc1 = 0xc1;
    d.pgm_rsrc2 = (users << 1) | 0x80u;
    d.workgroup_size = {32, 1, 1};
    d.group_count = {4, 1, 1};
    d.user_data = {0x20000, 4u << 16, 99, Format32Uint, 17, 87};
    return d;
}

MetalGuestGraphicsProgram Program(const MetalGuestComputeDispatch& d) {
    MetalGuestGraphicsProgram p;
    std::ranges::copy(d.user_data, p.words.begin() + 4);
    return p;
}

struct Compile {
    std::string error;
    MetalTessellationMslStage msl{};
    std::optional<MetalDirectComputeOverwrite> overwrite;
    std::optional<MetalVerifiedComputeProgram> result;
    Compile(const MetalGuestComputeDispatch& d, const MetalGuestShader& s,
            const MetalShaderInputReader& read = {}, bool liverpool = false, MetalDirectComputeOptions options = {})
        : result(CompileMetalDirectCompute(d, s, msl, error, read, liverpool, options, &overwrite)) {
        ARMGT_CHECK(bool(result) == error.empty());
        if (!result) {
            ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
            return;
        }
        ARMGT_CHECK(result->workgroup_size == d.workgroup_size);
        ARMGT_CHECK(result->pgm_rsrc1 == d.pgm_rsrc1 && result->pgm_rsrc2 == d.pgm_rsrc2);
        ARMGT_CHECK(result->stage.program.gcn == s.code && result->stage.program.spirv.empty());
        ARMGT_CHECK(result->stage.program.orb_hash == s.hash);
        ARMGT_CHECK(!result->stage.bind_shadgt_aux_data && (options.store_coverage || !result->store_coverage));
        ARMGT_CHECK(msl.uses_buffer_sizes && msl.shader.source.find("buffer(25)") != std::string::npos);
        ARMGT_CHECK(msl.shader.source.find("kernel void " + msl.shader.entry_point + "(") != std::string::npos);
    }
};

void CheckCubeGrid(MetalGuestComputeDispatch d, MetalDirectComputeGridCheck accepts, bool copy) {
    ARMGT_CHECK(accepts && accepts(d));
    const auto original = d;
    for (U x = 0; x <= 33; ++x) {
        const bool valid = copy ? (x == 1 || x == 2 || x == 4 || x == 8 || x == 16) : x > 0 && x <= 32;
        for (U y = 0; y <= 33; ++y) {
            for (U z : {0u, 1u, 5u, 6u, 7u, 12u}) {
                d.group_count = {x, y, z};
                ARMGT_CHECK(accepts(d) == (valid && x == y && z == 6));
            }
        }
    }
    for (U j = 0; j < 3; ++j) {
        d = original;
        d.workgroup_size[j] *= 2;
        ARMGT_CHECK(!accepts(d));
        d = original;
        d.group_start[j] = 1;
        ARMGT_CHECK(!accepts(d));
        d = original;
        d.partial_workgroup_size[j] = 1;
        ARMGT_CHECK(!accepts(d));
    }
    d = original;
    d.indirect_args_address = 4;
    ARMGT_CHECK(!accepts(d));
}

void CubeConvolve() {
    cube_convolve_test::Fixture f;
    const auto original = f;
    auto& d = f.dispatch;
    auto& code = f.guest.code;
    const MetalShaderInputReader read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string err;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        auto result = CompileMetalDirectCompute(d, f.guest, msl, err, read, true, {.cube_convolve = enabled}, &proof);
        ARMGT_CHECK(bool(result) == bool(proof));
        ARMGT_CHECK(bool(result) == err.empty());
        if (!result) ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
        return result;
    };
    ARMGT_CHECK(!compile(false));
    auto cs = compile();
    ARMGT_CHECK(cs && cs->stage.images.size() == 2 && cs->stage.program.gcn == code);
    ARMGT_CHECK(cs->stage.program.spirv.empty() && !cs->stage.bind_shadgt_aux_data && !cs->store_coverage);
    auto resources = msl.resources;
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    auto bind = [&] { return PrepareMetalShaderStageInputs(memory, Program(d), cs->stage, {}, resources, err); };
    ARMGT_CHECK(proof && proof->matches_grid && proof->matches_grid(d));
    const auto accepts = proof->matches_grid;
    const auto coverage = proof->coverage;
    const auto source = msl.shader.source;
    for (U taps : {1u, 2u, 7u, 16u}) {
        f.params[43] = f.fp(float(taps));
        f.params[5] = f.fp(taps & 1 ? 1.0f : 0.0f);
        const auto in = bind();
        ARMGT_CHECK(in && in->textures.size() == 2 && in->flat_words.size() == 72);
        ARMGT_CHECK(in->textures[0].layers == 6 && in->textures[0].mips.size() == 1);
        ARMGT_CHECK(in->textures[1].layers == 6 && in->textures[1].mips.size() == 2);
        ARMGT_CHECK(in->textures[0].repack_11_11_10 && in->textures[1].repack_11_11_10);
        ARMGT_CHECK(coverage.Covers(d, {64, 64, 6}, in->flat_words, {}));
        ARMGT_CHECK(!coverage.Covers(d, {64, 64, 7}, in->flat_words, {}));
        ARMGT_CHECK(cs->stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(compile() && msl.shader.source == source);
    }
    for (U j = 0; j < 2; ++j) {
        f.params[j] = 63;
        auto clipped = bind();
        ARMGT_CHECK(clipped && !coverage.Covers(d, {64, 64, 6}, clipped->flat_words, {}));
        f = original;
    }
    const auto invalid = [&] {
        ARMGT_CHECK(!compile() && !bind() && !cs->stage.program.matches_specialization(memory, Program(d)));
        f = original;
    };
    for (U j = 8; j < 14; ++j) {
        d.user_data[j] ^= 1;
        invalid();
    }
    for (U x : {0u, f.fp(0.5f), f.fp(2.5f), f.fp(17), 0x7f800000u, 0x7fc00000u, f.fp(-1)}) {
        f.params[43] = x;
        invalid();
    }
    f.params[0] = 0;
    invalid();
    f.params[1] = 65;
    invalid();
    f.params[4] = f.fp(1);
    invalid();
    f.params[5] = 0x7fc00000u;
    invalid();
    f.table[0] = d.user_data[0];
    invalid();
    f.table[3] ^= 1;
    invalid();
    d.user_data[3] ^= 1u << 16;
    invalid();
    f.table[8] = d.user_data[12];
    invalid();
    f.table[9] |= 1u << 31;
    invalid();
    f.table[10] = 10;
    invalid();
    f.table[11] |= 1u << 31;
    invalid();
    for (U j = 0; j < 3; ++j) {
        ++d.group_count[j];
        ARMGT_CHECK(!accepts(d) && !compile());
        f = original;
        d.group_start[j] = 1;
        ARMGT_CHECK(!accepts(d) && !compile());
        f = original;
        d.partial_workgroup_size[j] = 1;
        ARMGT_CHECK(!accepts(d) && !compile());
        f = original;
    }
    d.indirect_args_address = 1;
    ARMGT_CHECK(!accepts(d) && !compile());
    f = original;
    const auto reject = [&](U at, U bits) {
        code.at(at) ^= bits;
        ARMGT_CHECK(!compile());
        f = original;
    };
    reject(f.bounds, 1u << 17);
    reject(f.arm, 1u << 8);
    reject(f.layer, 1);
    reject(f.broadcast, 1);
    reject(f.count, 1);
    reject(f.guard, 1u << 17);
    reject(f.branch, 1);
    reject(f.index, 1u << 8);
    reject(f.tap, 1);
    reject(f.mad + 1, 1u << 27);
    reject(f.mad + 3, 1u << 29);
    reject(f.sample, 1u << 14);
    reject(f.wait, 1);
    reject(f.step, 1u << 8);
    reject(f.back, 1);
    reject(f.write + 1, 1);
    ARMGT_CHECK(compile());
}

// The D2 array view starts at the selected cube, not at a mip computed
// from six layers. Compare offsets against the unprojected parent.
void CheckAtlasView(std::span<const U,8> parent, const MetalGuestTexture& view, U cube, U level) {
    auto full = DecodeMetalGuestTexture(parent, MetalGuestTextureFormat::Rg11b10Float,
                                        MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(full && full->layers == 1230 && full->mips.size() == 7);
    ARMGT_CHECK(MetalGuestArrayBackingLayers(parent) == 2048);
    const auto& mip = full->mips[level];
    ARMGT_CHECK(view.layers == 6 && view.guest_first_layer == 6*cube && view.mips.size() == 1);
    ARMGT_CHECK(view.mips[0].guest_offset == mip.guest_offset + 6*cube*full->GuestLayerBytes(mip));
    ARMGT_CHECK(view.GuestLayerBytes(view.mips[0]) == full->GuestLayerBytes(mip));
}

void CubeFilter() {
    cube_filter_test::Fixture f;
    auto& d = f.dispatch;
    auto& code = f.guest.code;
    const MetalShaderInputReader read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string err;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        auto result = CompileMetalDirectCompute(d, f.guest, msl, err, read, true, {.cube_filter = enabled}, &proof);
        ARMGT_CHECK(bool(result) == bool(proof));
        ARMGT_CHECK(bool(result) == err.empty());
        if (!result) ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
        return result;
    };
    ARMGT_CHECK(!compile(false));
    auto cs = compile();
    ARMGT_CHECK(cs && cs->stage.images.size() == 2 && cs->stage.program.gcn == code);
    ARMGT_CHECK(cs->stage.program.spirv.empty() && !cs->stage.bind_shadgt_aux_data && !cs->store_coverage);
    auto resources = msl.resources;
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    auto bind = [&] { return PrepareMetalShaderStageInputs(memory, Program(d), cs->stage, {}, resources, err); };
    ARMGT_CHECK(proof && proof->matches_grid);
    const auto accepts = proof->matches_grid;
    const auto source = msl.shader.source;
    CheckCubeGrid(d, accepts, false);
    const auto cov = proof->coverage;
    const auto initial = d;
    const auto primary = f.primary;
    const auto output = f.output;
    for (U cube = 0; cube < 3; ++cube) {
        for (U level = 1; level <= 8; ++level) {
            const U dim = 256u >> level;
            f.output[8] = cube;
            f.primary[195] = level;
            f.primary[196] = dim;
            const U count = (dim + 7) / 8;
            d.group_count = {count, count, 6};
            ARMGT_CHECK(accepts(d) && compile() && proof->matches_grid == accepts && msl.shader.source == source);
            auto in = bind();
            ARMGT_CHECK(in && in->textures.size() == 2);
            ARMGT_CHECK(cs->stage.program.matches_specialization(memory, Program(d)));
            const auto& dst = in->textures[0];
            const auto& src = in->textures[1];
            ARMGT_CHECK(dst.layers == 6 && dst.guest_first_layer == 6 * cube && dst.mips.size() == 1);
            ARMGT_CHECK(dst.mips[0].width == dim && dst.mips[0].height == dim);
            ARMGT_CHECK(src.layers == 6 && !src.guest_first_layer && src.mips.size() == 9);
            ARMGT_CHECK(src.mips.front().width == 256 && src.mips.back().width == 1);
            ARMGT_CHECK(cov.Covers(d, {dim, dim, 6}, in->flat_words, {}));
            ARMGT_CHECK(!cov.Covers(d, {dim, dim, 7}, in->flat_words, {}));
            if (dim > 1) {
                f.primary[196] = dim - 1;
                auto clipped = bind();
                ARMGT_CHECK(clipped && !cov.Covers(d, {dim, dim, 6}, clipped->flat_words, {}));
            }
        }
    }
    const auto restore = [&] {
        d = initial;
        f.primary = primary;
        f.output = output;
    };
    const auto invalid = [&] {
        ARMGT_CHECK(!compile() && !bind() && !cs->stage.program.matches_specialization(memory, Program(d)));
        restore();
    };
    restore();
    for (U j = 190; j < 194; ++j) {
        f.primary[j] ^= 1;
        invalid();
    }
    f.primary[195] = 9;
    invalid();
    f.primary[196] = 129;
    invalid();
    f.primary[196] = 0;
    invalid();
    f.output[8] = 3;
    invalid();
    f.output[5] ^= 1;
    invalid();
    f.primary[185] ^= 1u << 16;
    invalid();
    f.primary[185] ^= 1;
    invalid();
    f.primary[195] = 0;
    f.output[8] = 0;
    f.output[0] = f.primary[182];
    invalid();
    f.primary[182] = d.user_data[0] >> 8;
    invalid();
    d.user_data[2] = d.user_data[0];
    invalid();
    for (U cube = 0; cube < 3; ++cube) {
        f.SmallTarget();
        f.output[8] = cube;
        ARMGT_CHECK(accepts(d) && compile() && msl.shader.source == source);
        auto in = bind();
        ARMGT_CHECK(in && in->textures[0].mips.size() == 1 && in->textures[0].guest_first_layer == 6 * cube);
        ARMGT_CHECK(in->textures[0].mips[0].width == 32 && in->textures[1].mips.size() == 9);
        ARMGT_CHECK(cov.Covers(d, {32, 32, 6}, in->flat_words, {}));
        f.primary[196] = 31;
        in = bind();
        ARMGT_CHECK(in && !cov.Covers(d, {32, 32, 6}, in->flat_words, {}));
        f.primary[196] = 33;
        invalid();
    }
    f.SmallTarget();
    f.primary[195] = 1;
    invalid();
    f.SmallTarget();
    f.output[3] ^= 1u << 25;
    invalid();
    f.SmallTarget();
    f.output[5] = 5u << 13;
    invalid();
    f.SkyTarget();
    ARMGT_CHECK(!bind() && !cs->stage.program.matches_specialization(memory, Program(d)));
    auto sky = compile();
    ARMGT_CHECK(sky && sky->stage.images.size() == 2);
    ARMGT_CHECK(msl.shader.source.find("address::clamp_to_edge") != std::string::npos);
    auto sky_resources = msl.resources;
    const auto sky_bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), sky->stage, {}, sky_resources, err);
    };
    for (U level = 0; level <= 6; ++level) {
        const U dim = 64u >> level, groups = (dim + 7) / 8;
        d.group_count = {groups, groups, 6};
        f.primary[195] = level;
        f.primary[196] = dim;
        auto in = sky_bind();
        ARMGT_CHECK(in && in->textures.size() == 2 && sky->stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(in->textures[0].repack_11_11_10 && in->textures[0].mips.size() == 1);
        ARMGT_CHECK(in->textures[0].mips.front().width == dim && in->textures[0].layers == 6);
        ARMGT_CHECK(in->textures[1].repack_11_11_10 && in->textures[1].mips.size() == 7);
        ARMGT_CHECK(in->textures[1].mips.front().width == 64 && in->textures[1].mips.back().width == 1);
        ARMGT_CHECK(accepts(d) && cov.Covers(d, {dim, dim, 6}, in->flat_words, {}));
    }
    f.SkyTarget();
    f.output[4] |= 204;
    f.output[5] = 1229u << 13;
    for (U cube : {0u, 102u, 204u}) {
        f.output[8] = cube;
        for (U level = 0; level <= 6; ++level) {
            f.primary[195] = level;
            f.primary[196] = 64u >> level;
            auto in = sky_bind();
            ARMGT_CHECK(in && compile());
            CheckAtlasView(std::span(f.output).first<8>(), in->textures[0], cube, level);
        }
    }
    f.output[8] = 205;
    ARMGT_CHECK(!sky_bind() && !compile());
    f.SkyTarget();
    const auto bad_sky = [&] {
        ARMGT_CHECK(!compile() && !sky_bind() && !sky->stage.program.matches_specialization(memory, Program(d)));
        restore();
        f.SkyTarget();
    };
    f.primary[195] = 7;
    bad_sky();
    f.primary[185] ^= 1u << 16;
    bad_sky();
    f.output[8] = 1;
    bad_sky();
    f.output[0] = f.primary[182];
    bad_sky();
    f.primary[196] = 33;
    bad_sky();
    f.output[3] ^= 1u << 25;
    bad_sky();
    f.SkySmallTarget();
    {
        auto in = sky_bind();
        ARMGT_CHECK(in && in->textures.size() == 2 && sky->stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(in->textures[0].repack_11_11_10 && in->textures[0].mips.size() == 1);
        ARMGT_CHECK(in->textures[0].mips.front().width == 32 && in->textures[0].mips.front().height == 32 &&
                    in->textures[0].layers == 6);
        ARMGT_CHECK(in->textures[1].repack_11_11_10 && in->textures[1].mips.size() == 7);
        ARMGT_CHECK(accepts(d) && cov.Covers(d, {32, 32, 6}, in->flat_words, {}));
        f.primary[195] = 1;
        ARMGT_CHECK(!compile() && !sky_bind());
        f.SkySmallTarget();
        f.primary[196] = 33;
        ARMGT_CHECK(!compile() && !sky_bind());
        f.SkySmallTarget();
        f.output[4] = (31u << 13) | 2u;
        ARMGT_CHECK(!compile() && !sky_bind());
    }
    restore();
    ARMGT_CHECK(!sky_bind() && !sky->stage.program.matches_specialization(memory, Program(d)));
    ARMGT_CHECK(bind() && cs->stage.program.matches_specialization(memory, Program(d)));
    d.group_count[2] = 12;
    ARMGT_CHECK(!compile());
    restore();
    d.partial_workgroup_size[1] = 1;
    ARMGT_CHECK(!compile());
    restore();
    d.group_start[0] = 1;
    ARMGT_CHECK(!compile());
    restore();
    d.indirect_args_address = 4;
    ARMGT_CHECK(!compile());
    restore();
    const auto mutate = [&](U pos, U mask) {
        code[pos] ^= mask;
        ARMGT_CHECK(!compile());
        code[pos] ^= mask;
    };
    mutate(f.guard, 1u << 17);      // different extent predicate
    mutate(f.skip, 1);              // skip target no longer the exit
    mutate(f.basis, 1u << 8);       // wrong face stride
    mutate(f.shift, 1u << 8);       // wrong tap stride
    mutate(f.tap, 4);               // out-of-range final coefficient
    mutate(f.count, 1u << 8);       // changed trip count
    mutate(f.sample, 1u << 14);     // cube array instead of a cube
    mutate(f.sample + 1, 1u << 21); // unrelated sampler
    mutate(f.wait, 1);              // unresolved color read
    mutate(f.edge, 1u << 16);       // wrong SCC condition
    mutate(f.write, 1u << 8);       // incomplete color write
    mutate(f.write + 1, 1);         // different coordinate
    ARMGT_CHECK(compile() && bind());
}

void CubeCopy() {
    cube_test::Fixture f;
    auto& d = f.dispatch;
    auto& code = f.guest.code;
    const MetalShaderInputReader read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string err;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        auto result = CompileMetalDirectCompute(d, f.guest, msl, err, read, true, {.cube_copy = enabled}, &proof);
        ARMGT_CHECK(bool(result) == bool(proof));
        ARMGT_CHECK(bool(result) == err.empty());
        if (!result) ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
        return result;
    };
    ARMGT_CHECK(!compile(false));
    auto cs = compile();
    ARMGT_CHECK(cs && cs->stage.images.size() == 2 && cs->stage.program.gcn == code);
    ARMGT_CHECK(cs->stage.program.spirv.empty() && !cs->stage.bind_shadgt_aux_data && !cs->store_coverage);
    auto resources = msl.resources;
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    auto bind = [&] { return PrepareMetalShaderStageInputs(memory, Program(d), cs->stage, {}, resources, err); };
    ARMGT_CHECK(proof && proof->matches_grid && proof->additional.empty());
    const auto accepts = proof->matches_grid;
    const auto source = msl.shader.source;
    CheckCubeGrid(d, accepts, true);
    const auto& cov = proof->coverage;
    ARMGT_CHECK(cov.descriptor_binding == cs->stage.images[0].descriptor_binding);
    ARMGT_CHECK(cov.Covers(d, {256, 256, 6}, {}, {}));
    ARMGT_CHECK(!cov.Covers(d, {257, 256, 6}, {}, {}));
    ARMGT_CHECK(!cov.Covers(d, {256, 256, 7}, {}, {}));
    auto saved = f.table;
    const auto full = d;
    for (U level = 1; level <= 8; ++level) {
        const U dim = 256u >> level;
        const U groups = std::max(1u, dim / 16);
        f.table[17] = f.table[19] = level;
        d.group_count = {groups, groups, 6};
        ARMGT_CHECK(accepts(d) && compile() && proof->matches_grid == accepts && msl.shader.source == source);
        ARMGT_CHECK(proof->coverage.Covers(d, {dim, dim, 6}, {}, {}));
        ARMGT_CHECK(!proof->coverage.Covers(d, {256, 256, 6}, {}, {}));
    }
    d.group_count = {3, 3, 6};
    ARMGT_CHECK(!compile());
    d.group_count = {8, 4, 6};
    ARMGT_CHECK(!compile());
    d = full;
    f.table = saved;
    for (U cube = 0; cube < 3; ++cube) {
        for (U level = 0; level <= 8; ++level) {
            f.table[16] = cube;
            f.table[17] = level;
            f.table[19] = level;
            auto in = bind();
            ARMGT_CHECK(in && in->textures.size() == 2);
            ARMGT_CHECK(cs->stage.program.matches_specialization(memory, Program(d)));
            for (U j = 0; j < 2; ++j) {
                const auto& t = in->textures[j];
                ARMGT_CHECK(t.type == MetalGuestTextureType::Texture2DArray && t.layers == 6);
                ARMGT_CHECK(t.guest_first_layer == (j == 0 ? 6 * cube : 0));
                ARMGT_CHECK(t.mips.size() == 1 && t.mips[0].width == (256u >> level) &&
                            t.mips[0].height == (256u >> level));
                auto full = DecodeMetalGuestTexture(std::span(f.table).subspan(j * 8).first<8>(),
                                                    MetalGuestTextureFormat::Rg11b10Float,
                                                    MetalGuestTextureType::Texture2DArray);
                ARMGT_CHECK(full && full->mips.size() == 9);
                const auto& m = full->mips[level];
                ARMGT_CHECK(t.mips[0].guest_offset == m.guest_offset + t.guest_first_layer * full->GuestLayerBytes(m));
                ARMGT_CHECK(cs->stage.images[j].writable == (j == 0));
            }
        }
    }
    const auto invalid = [&] {
        ARMGT_CHECK(!compile());
        ARMGT_CHECK(!bind());
        ARMGT_CHECK(!cs->stage.program.matches_specialization(memory, Program(d)));
        f.table = saved;
    };
    f.table = saved;
    for (U j : {0u, 8u}) {
        f.table[j + 1] ^= 1u << 20;
        invalid();
        f.table[j + 2] ^= 1;
        invalid();
        f.table[j + 3] ^= 1;
        invalid();
        f.table[j + 3] ^= 1u << 25;
        invalid();
        f.table[j + 3] ^= 1u << 28;
        invalid();
        f.table[j + 3] ^= 1u << 16;
        invalid();
        f.table[j + 4] ^= 1;
        invalid();
        f.table[j + 5] ^= 1u << 13;
        invalid();
    }
    f.table[16] = 0;
    f.table[8] = f.table[0];
    invalid();
    f.table[8] = d.user_data[0] >> 8;
    invalid();
    for (U i = 16; i < 22; ++i) {
        f.table[i] = ~0u;
        invalid();
    }
    f.table[19] = 1;
    invalid();
    for (U side : {64u, 128u}) {
        const U last = std::countr_zero(side);
        f.SkyCopy(side);
        for (U level = 0; level <= last; ++level) {
            const U dim = side >> level, groups = std::max(1u, dim / 16);
            d.group_count = {groups, groups, 6};
            f.table[17] = f.table[19] = level;
            ARMGT_CHECK(accepts(d) && compile() && msl.shader.source == source);
            auto in = bind();
            ARMGT_CHECK(in && in->textures.size() == 2);
            for (const auto& t : in->textures)
                ARMGT_CHECK(t.repack_11_11_10 && t.layers == 6 && t.mips.size() == 1 && t.mips[0].width == dim);
            ARMGT_CHECK(proof->coverage.Covers(d, {dim, dim, 6}, {}, {}));
        }
        for (U j : {0u, 8u}) {
            f.SkyCopy(side);
            f.table[j + 3] ^= 2;
            invalid();
            f.SkyCopy(side);
            f.table[j + 1] ^= 1u << 20;
            invalid();
        }
        f.SkyCopy(side);
        f.table[17] = 1;
        invalid();
        f.SkyCopy(side);
        f.table[17] = f.table[19] = last + 1;
        invalid();
    }
    f.SkyCopy();
    f.table[4] |= 204;
    f.table[5] = 1229u << 13;
    for (U cube : {0u, 102u, 204u}) {
        f.table[16] = cube;
        for (U level = 0; level <= 6; ++level) {
            f.table[17] = f.table[19] = level;
            auto in = bind();
            ARMGT_CHECK(in && compile());
            CheckAtlasView(std::span(f.table).first<8>(), in->textures[0], cube, level);
        }
    }
    f.table[5] = 2047u << 13; // Padding is not part of the guest view.
    invalid();
    d = full;
    const auto initial = d;
    d.group_count[2] = 12;
    ARMGT_CHECK(!compile());
    d = initial;
    d.partial_workgroup_size[1] = 1;
    ARMGT_CHECK(!compile());
    d = initial;
    d.group_start[1] = 1;
    ARMGT_CHECK(!compile());
    d = initial;
    d.indirect_args_address = 4;
    ARMGT_CHECK(!compile());
    d = initial;
    d.user_data[0] = 1;
    ARMGT_CHECK(!compile());
    d = initial;
    const auto mutate = [&](U pos, U mask) {
        code[pos] ^= mask;
        ARMGT_CHECK(!compile());
        code[pos] ^= mask;
    };
    mutate(0, 1);                  // descriptor table offset
    mutate(3, 256);                // pending scalar memory
    mutate(f.compare, 1u << 17);   // different edge predicate
    mutate(f.branch, 1);           // branch no longer targets the paired exit
    mutate(f.restore, 2);          // unrelated EXEC restore
    mutate(f.load, 1u << 14);      // 2D instead of array
    mutate(f.load + 1, 1u << 16);  // wrong image descriptor
    mutate(f.wait, 1);             // pending vector memory
    mutate(f.clamp + 1, 1u << 9);  // crossed colour component
    mutate(f.clamp + 1, 1u << 30); // modified operand
    mutate(f.store, 1u << 8);      // incomplete pixel
    mutate(f.store + 1, 1);        // different coordinate
    ARMGT_CHECK(compile() && bind());
}

void MipTail() {
    tail_test::Fixture f;
    auto& d = f.dispatch;
    auto& code = f.guest.code;
    const MetalShaderInputReader read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string err;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        auto result = CompileMetalDirectCompute(d, f.guest, msl, err, read, true, {.mip_tail = enabled}, &proof);
        ARMGT_CHECK(bool(result) == bool(proof));
        ARMGT_CHECK(bool(result) == err.empty());
        if (!result) ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
        return result;
    };
    ARMGT_CHECK(!compile(false));
    auto cs = compile();
    ARMGT_CHECK(cs && cs->stage.images.size() == 7 && cs->stage.program.gcn == code);
    ARMGT_CHECK(cs->stage.program.spirv.empty() && !cs->stage.bind_shadgt_aux_data && !cs->store_coverage);
    auto resources = msl.resources;
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    auto bind = [&] { return PrepareMetalShaderStageInputs(memory, Program(d), cs->stage, {}, resources, err); };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 7);
    ARMGT_CHECK(proof && proof->additional.size() == 5);
    for (U j = 0; j < 7; ++j) {
        const auto& t = inputs->textures[j];
        const U dim = j == 6 ? 64u : 32u >> j;
        ARMGT_CHECK(t.mips.size() == 1 && t.mips.front().width == dim && t.mips.front().height == dim);
        ARMGT_CHECK(cs->stage.images[j].writable == (j != 6));
        if (j == 6) continue;
        const auto& cov = j == 0 ? proof->coverage : proof->additional[j-1].second;
        const auto& lod = j == 0 ? proof->lod : proof->additional[j-1].first;
        ARMGT_CHECK(cov.descriptor_binding == cs->stage.images[j].descriptor_binding);
        const auto masks = ResolveComputeImageMipMasks(std::span{&lod,1},cov.descriptor_set,
            cov.descriptor_binding,false,true,1,{});
        ARMGT_CHECK(masks && masks->initialize == 1 && masks->writeback == 1);
        ARMGT_CHECK(cov.Covers(d,{dim,dim,1},{},{}));
        ARMGT_CHECK(!cov.Covers(d,{dim+1,dim,1},{},{}));
        auto other = d;
        ++other.group_count[0];
        ARMGT_CHECK(!cov.Covers(other,{dim,dim,1},{},{}));
    }
    const auto invalid = [&] {
        ARMGT_CHECK(!cs->stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(!bind() && !compile());
    };
    for (U j = 0; j < 7; ++j) {
        for (auto mask : {1u, 1u << 12, 1u << 20, 1u << 28}) {
            f.table[j * 8 + 3] ^= mask;
            invalid();
            f.table[j * 8 + 3] ^= mask;
        }
    }
    auto table = f.table;
    f.ReversePackedLayout();
    auto reverse = bind();
    ARMGT_CHECK(reverse && reverse->textures.size() == 7 && compile());
    using Channel = MetalGuestSwizzle;
    constexpr std::array rgb1{Channel::Red, Channel::Green, Channel::Blue, Channel::One};
    for (U j = 0; j < 7; ++j) {
        const auto& t = reverse->textures[j];
        ARMGT_CHECK(t.swizzle == rgb1 && t.repack_11_11_10);
        auto raw = t;
        raw.repack_11_11_10 = false;
        const auto& mip = t.mips.front();
        std::vector<U> canonical(mip.width * mip.height), guest(canonical.size()), out(canonical.size());
        for (U i = 0; i < canonical.size(); ++i) {
            const U r = 960u + i % 64, g = 1023u - i % 64, b = 480u + i % 32;
            canonical[i] = r | (g << 11) | (b << 22);
            guest[i] = (r << 21) | (g << 10) | b;
        }
        std::vector<std::byte> want(t.GuestReadBytes(), std::byte{0x2a}), actual = want;
        ARMGT_CHECK(raw.Retile(mip, std::as_bytes(std::span(guest)), want));
        ARMGT_CHECK(t.Retile(mip, std::as_bytes(std::span(canonical)), actual));
        ARMGT_CHECK(want == actual);
        ARMGT_CHECK(t.Detile(mip, want, std::as_writable_bytes(std::span(out))));
        ARMGT_CHECK(out == canonical);
        f.table[8 * j + 3] = table[8 * j + 3]; // Wrong selectors for the packing.
        invalid();
        f.table[8 * j + 1] = table[8 * j + 1]; // Mixed layouts in the same dispatch.
        invalid();
        f.ReversePackedLayout();
    }
    f.table = table;
    ARMGT_CHECK(bind());
    f.table[8] = f.table[0]; // Write/write alias.
    invalid();
    f.table = table;
    f.table[0] = f.table[48]; // Read/write alias.
    invalid();
    f.table = table;
    f.table[0] = d.user_data[0] >> 8; // A store would overlap the live SRT.
    invalid();
    f.table = table;
    f.table[50] ^= 1u; // Wrong source extent.
    invalid();
    f.table = table;
    d.user_data[0] += 4;
    invalid();
    d.user_data[0] -= 4;
    ARMGT_CHECK(bind());
    const auto changed = [&](U at, U mask) {
        code[at] ^= mask;
        ARMGT_CHECK(!compile());
        code[at] ^= mask;
    };
    changed(f.barrier, 6u << 16);
    changed(f.load, 1u);
    changed(f.barrier - 1, 1u << 8); // LDS publish still pending at the barrier.
    changed(f.load + 2, 1u << 8);    // Last load not available for the reduction.
    changed(f.load, 1u << 17);
    changed(f.sampler, 1u);
    changed(f.scale, 1u);
    changed(f.store, 1u << 8);
    changed(f.size, 1u);
    changed(f.component, 1u << 8);
    changed(f.blend, 1u);
    changed(f.jump, 1u);
    changed(U(code.size() - 1), 1u);
    auto abi = d;
    d.workgroup_size[2] = 2;
    ARMGT_CHECK(!compile());
    d = abi;
    d.group_count[1] = 2;
    ARMGT_CHECK(!compile());
    d = abi;
    d.indirect_args_address = 0x10000;
    ARMGT_CHECK(!compile());
    d = abi;
    d.group_start[0] = 1;
    ARMGT_CHECK(!compile());
    d = abi;
    d.partial_workgroup_size[0] = 1;
    ARMGT_CHECK(!compile());
    d = abi;
    d.pgm_rsrc1 ^= 1u << 16;
    ARMGT_CHECK(!compile());
    d = abi;
    d.pgm_rsrc2 ^= 1u;
    ARMGT_CHECK(!compile());
    d = abi;
    ARMGT_CHECK(compile());
    code.pop_back();
    ARMGT_CHECK(!compile());
}

void MipTailRg16() {
    tail_test::Fixture f;
    const auto& d = f.dispatch;
    const MetalShaderInputReader read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string err;
    std::optional<MetalDirectComputeOverwrite> proof;
    const auto compile = [&] {
        auto cs = CompileMetalDirectCompute(d, f.guest, msl, err, read, true, {.mip_tail = true}, &proof);
        ARMGT_CHECK(bool(cs) == bool(proof) && bool(cs) == err.empty());
        if (!cs) ARMGT_CHECK(msl.shader.source.empty() && msl.resources.empty());
        return cs;
    };
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto packed = compile();
    ARMGT_CHECK(packed);
    const auto packed_layout = f.table;
    const auto packed_resources = msl.resources;
    f.SharedRg16Layout();
    const auto table = f.table;
    ARMGT_CHECK(!packed->stage.program.matches_specialization(memory, Program(d)));
    ARMGT_CHECK(!PrepareMetalShaderStageInputs(memory, Program(d), packed->stage, {}, packed_resources, err));
    const auto cs = compile();
    ARMGT_CHECK(cs && cs->stage.images.size() == 7 && cs->stage.program.spirv.empty());
    ARMGT_CHECK(cs->stage.program.matches_specialization(memory, Program(d)));
    const auto resources = msl.resources;
    const auto bind = [&] { return PrepareMetalShaderStageInputs(memory, Program(d), cs->stage, {}, resources, err); };
    const auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 7 && f.table == table);
    ARMGT_CHECK(proof && proof->additional.size() == 5);
    using Channel = MetalGuestSwizzle;
    constexpr std::array rg00{Channel::Red, Channel::Green, Channel::Zero, Channel::Zero};
    const auto shared = DecodeMetalGuestTexture(std::span(f.table).subspan(48).first<8>(),
        MetalGuestTextureFormat::Rg16Float, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(shared && shared->mips.size() == 7);
    for (U j = 0; j < 7; ++j) {
        const auto& t = inputs->textures[j];
        const U dim = j == 6 ? 64 : 32u >> j;
        ARMGT_CHECK(t.address == shared->address && t.swizzle == rg00 && !t.repack_11_11_10);
        ARMGT_CHECK(t.format == MetalGuestTextureFormat::Rg16Float && t.mips.size() == 1);
        const auto& mip = t.mips.front();
        ARMGT_CHECK(mip == shared->mips[j == 6 ? 0 : j + 1] && mip.guest_offset);
        ARMGT_CHECK(mip.width == dim && mip.height == dim && t.MipLayout(mip) == MetalGuestTextureLayout::Thin1D);
        ARMGT_CHECK(cs->stage.images[j].writable == (j != 6));
        if (j == 6) continue;
        const auto& cov = j == 0 ? proof->coverage : proof->additional[j-1].second;
        ARMGT_CHECK(cov.descriptor_binding == cs->stage.images[j].descriptor_binding);
        ARMGT_CHECK(cov.Covers(d, {dim, dim, 1}, {}, {}) && !cov.Covers(d, {dim+1, dim, 1}, {}, {}));
    }
    const auto invalid = [&] {
        ARMGT_CHECK(!cs->stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(!bind() && !compile());
        f.table = table;
    };
    for (U j = 0; j < 7; ++j) {
        for (auto mask : {1u, 1u << 12, 1u << 16, 1u << 20, 1u << 25, 1u << 28}) {
            f.table[j * 8 + 3] ^= mask;
            invalid();
        }
        for (U k : {0, 1, 2, 4, 5, 6, 7}) {
            f.table[j * 8 + k] ^= 1;
            invalid();
        }
        // Move every descriptor so that this particular plane aliases the table.
        const U alias = d.user_data[0] - U(inputs->textures[j].mips.front().guest_offset);
        for (U k = 0; k < 7; ++k) f.table[k * 8] = alias >> 8;
        invalid();
    }
    for (U j = 0; j < 7; ++j) f.table[j * 8 + 4] = 511 << 13;
    invalid();
    for (U j = 0; j < 7; ++j) f.table[j * 8 + 1] ^= 1u << 8; // Minimum LOD.
    invalid();
    for (U j = 0; j < 7; ++j) f.table[j * 8 + 6] |= 1u << 21; // Compression.
    invalid();
    for (U j = 0; j < 7; ++j) f.table[j * 8 + 3] |= 1u << 25; // Power-of-two padding.
    ARMGT_CHECK(bind() && compile());
    f.table = packed_layout;
    ARMGT_CHECK(!cs->stage.program.matches_specialization(memory, Program(d)) && !bind());
    ARMGT_CHECK(compile());
}

void InlineClear() {
    // Synthetic 32-lane groups. Group index is s6, fill value s4, count s5.
    auto d = Dispatch();
    MetalGuestShader s{{Sop2(30, 7, 6, 133), (37u << 25) | 7u,
                        Compare(212, 5, 0), Move(3, 4), Buffer(4), Args(0, 3, 0), End}, 41};
    Compile c(d, s);
    ARMGT_CHECK(c.result && c.result->stage.buffers.size() == 1);
    const auto& stage = c.result->stage;
    ARMGT_CHECK(c.msl.resources.size() == 2 && !c.msl.resources[0].writable && c.msl.resources[1].writable);
    ARMGT_CHECK(stage.srt && stage.srt->dword_count == 16 && stage.buffers.front().writable);
    GuestMemoryMap map;
    auto bind = [&] {
        return PrepareMetalShaderStageInputs(map, Program(d), stage, {}, c.msl.resources, c.error);
    };
    auto in = bind();
    ARMGT_CHECK(in && in->guest_buffers.size() == 1 && in->guest_buffers[0].address == 0x20000);
    ARMGT_CHECK(in->guest_buffers[0].byte_size == 396 && in->guest_buffer_writable[0]);
    d.user_data[0] += 1024;
    d.user_data[2] = 11;
    d.user_data[4] = 0x80000001u;
    in = bind();
    ARMGT_CHECK(in && in->guest_buffers[0].address == 0x20400 && in->guest_buffers[0].byte_size == 44);
    ARMGT_CHECK(in->flat_words[4] == d.user_data[4]);
    ARMGT_CHECK(Compile(d, s).msl.shader.source == c.msl.shader.source);
    for (auto [index, bits] : std::array<std::pair<U, U>, 6>{
             {{0, 1}, {1, 1u << 31}, {1, 12u << 16}, {3, 1u << 23}, {3, 1}, {3, 4u << 15}}}) {
        d.user_data[index] ^= bits;
        ARMGT_CHECK(!bind() && !Compile(d, s).result);
        d.user_data[index] ^= bits;
    }
    d.user_data[2] = ~0u;
    ARMGT_CHECK(!bind() && !Compile(d, s).result);
}

void ScalarConstants() {
    auto d = Dispatch(8);
    d.user_data[4] = 0x40000;
    d.user_data[5] = 0;
    d.user_data[6] = ~0u;
    // Mask the load and move, then select a different value in the inverse arm.
    const MetalGuestShader s{{Move(1, 128), Compare(196, 2, 0), Sop1(36, 8, 106),
        0xbf880003u, Load(8, 10, 4, 2), Wait, Move(1, 10), Sop2(21, 126, 8, 126),
        Move(1, 129), Sop1(4, 126, 8), Buffer(28), Args(0, 1, 0), End}, 52};
    Compile c(d, s);
    ARMGT_CHECK(c.result && c.result->stage.buffers.size() == 2);
    GuestMemoryMap memory;
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), c.result->stage, {}, c.msl.resources, c.error);
    };
    const auto in = bind();
    ARMGT_CHECK(in && in->guest_buffers.size() == 2);
    ARMGT_CHECK(!in->guest_buffer_writable[0] && in->guest_buffer_writable[1]);
    ARMGT_CHECK(in->guest_buffers.front().byte_size == 12 && !in->guest_buffers.front().open_ended);
    d.user_data[6] = 8;
    ARMGT_CHECK(!bind() && !Compile(d, s).result);
    d.user_data[6] = 12;
    d.user_data[4] = d.user_data[0] + 4;
    ARMGT_CHECK(!bind() && !Compile(d, s).result);
}

void LiverpoolBuffers() {
    // Independent scalar and formatted dword operations, both using V#.
    auto d = Dispatch(8);
    d.user_data = {0x20000, (4u << 16) | 3u, 0x1fe000, 0x18024004,
                   0x40000, (16u << 16) | 5u, 1, 0x20077fac};
    const MetalGuestShader s{{Load(8, 10, 4, 2), Wait, Move(1, 10),
                              Buffer(4), Args(0, 1, 0), End}, 80};
    GuestMemoryMap map;
    Compile c(d, s, {}, true);
    ARMGT_CHECK(c.result);
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(map, Program(d), c.result->stage, {}, c.msl.resources, c.error);
    };
    for (U padding = 0; padding <= 255; ++padding) {
        d.user_data[1] = (4u << 16) | (padding << 8) | 3u;
        d.user_data[5] = (16u << 16) | ((255u - padding) << 8) | 5u;
        ARMGT_CHECK(!Compile(d, s).result);
        ARMGT_CHECK(Compile(d, s, {}, true).result);
        auto in = bind();
        ARMGT_CHECK(in && in->guest_buffers.size() == 2);
        ARMGT_CHECK(in->flat_words[1] == d.user_data[1] && in->flat_words[5] == d.user_data[5]);
        ARMGT_CHECK(in->guest_buffers[0].address == 0x500040000ull && in->guest_buffers[0].byte_size == 12);
        ARMGT_CHECK(in->guest_buffers[1].address == 0x300020000ull && in->guest_buffers[1].byte_size == 0x7f8000);
        ARMGT_CHECK(MatchMetalGuestShaderBuffers(c.result->stage.buffers, Program(d), in->flat_words, map));
    }
    for (auto [index, bits] : std::array<std::pair<U, U>, 8>{
             {{0, 1}, {1, 1u << 30}, {1, 1u << 31}, {3, 1u << 23},
              {4, 1}, {5, 1u << 30}, {5, 1u << 31}, {7, 1u << 23}}}) {
        d.user_data[index] ^= bits;
        ARMGT_CHECK(!bind() && !Compile(d, s, {}, true).result);
        d.user_data[index] ^= bits;
    }
    d.user_data[1] = (4u << 16) | 0xff05u; // overlaps the scalar buffer after normalization
    ARMGT_CHECK(!bind() && !Compile(d, s, {}, true).result);
    d.user_data[0] = 0xfffffffcu;
    d.user_data[1] = (4u << 16) | 0xffffu; // crosses the 40-bit address limit
    ARMGT_CHECK(!bind() && !Compile(d, s, {}, true).result);
}

void Coverage() {
    auto d = Dispatch(8);
    d.workgroup_size = {256, 1, 1};
    d.user_data = {0x20000, 0x4df00, 340, Format32Uint, 0x40000, 0x10ab00, 1, 0x20077fac};
    MetalGuestShader s{{Load(9, 10, 4, 0), Wait, Move(1, 10), Compare(212, 2, 0),
                        Buffer(4), Args(0, 1, 0), End}, 61};
    Compile baseline(d, s, {}, true);
    ARMGT_CHECK(baseline.result && !baseline.result->store_coverage);
    const auto compile = [&] { return Compile(d, s, {}, true, {.store_coverage = true}); };
    Compile tracked = compile();
    ARMGT_CHECK(tracked.result && tracked.result->store_coverage);
    const auto& cs = *tracked.result;
    ARMGT_CHECK((*cs.store_coverage)[0] == 2 && (*cs.store_coverage)[1] == 3);
    ARMGT_CHECK(cs.store_coverage_inputs.pure && !cs.store_coverage_inputs.value_pure);
    ARMGT_CHECK(cs.store_coverage_inputs.user_data_mask == (1u << 2));
    const std::vector<std::pair<U, U>> expected{{1, 0}, {1, 1}};
    ARMGT_CHECK(cs.store_coverage_inputs.const_buf_dwords == expected);
    GuestMemoryMap map;
    auto bind = [&] {
        return PrepareMetalShaderStageInputs(map, Program(d), cs.stage, {}, tracked.msl.resources, tracked.error);
    };
    auto in = bind();
    ARMGT_CHECK(in && in->guest_buffers.size() == 3);
    ARMGT_CHECK(in->guest_buffer_writable[1] && in->guest_buffer_writable[2]);
    ARMGT_CHECK(in->guest_buffers[1].address == in->guest_buffers[2].address);
    ARMGT_CHECK(in->guest_buffers[1].byte_size == in->guest_buffers[2].byte_size);
    d.user_data[2] = (64u << 18) + 1;
    d.user_data[4] = 0x10000000;
    ARMGT_CHECK(!bind() && !MatchMetalGuestShaderBuffers(cs.stage.buffers, Program(d), d.user_data, map));
    const auto no_mask = [&] {
        auto c = compile();
        ARMGT_CHECK(c.result && !c.result->store_coverage && c.result->stage.buffers.size() == 2);
    };
    no_mask();
    d.user_data[2] = 340;
    d.workgroup_size[0] = 128;
    no_mask();
    d.workgroup_size[0] = 256;
    s.code[4] = Buffer(28); // unformatted store
    no_mask();
    s.code[4] = Buffer(4);
    s.code.insert(s.code.begin(), {Buffer(0), Args(0, 3, 0), Wait});
    no_mask(); // reads the output
}

void RootCopy() {
    auto d = Dispatch(2);
    d.user_data[0] = 0x80000;
    d.user_data[1] = 0;
    std::array<U, 8> table{0x40000, 0, 256, 0, 0x60000, 0, 128, 0};
    const MetalGuestShader shader{{Load(3, 4, 0, 0), Wait, Buffer(12, 1), Args(4, 2, 0),
                                   Wait, Buffer(28, 1), Args(8, 2, 0), End}, 73};
    bool readable = true;
    unsigned reads = 0;
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> out) {
        ++reads;
        ARMGT_CHECK(address == 0x80000 && out.size() == sizeof(table));
        std::memcpy(out.data(), table.data(), out.size());
        return readable;
    };
    ARMGT_CHECK(!Compile(d, shader).result);
    Compile c(d, shader, read);
    ARMGT_CHECK(c.result && reads == 1);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto& stage = c.result->stage;
    ARMGT_CHECK(stage.srt && stage.srt->dword_count == 24 && stage.program.matches_specialization);
    ARMGT_CHECK(stage.program.matches_specialization(memory, Program(d)));
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, c.msl.resources, c.error);
    };
    table[0] += 256;
    const auto in = bind();
    ARMGT_CHECK(in && in->guest_buffers.size() == 2 && in->guest_buffers[0].address == table[0]);
    ARMGT_CHECK(in->guest_buffers[1].byte_size == 128 && in->guest_buffer_writable[1]);
    table[1] = 0x6a00;
    table[5] = 0xbb00;
    ARMGT_CHECK(!bind());
    Compile padded(d, shader, read, true);
    ARMGT_CHECK(padded.result && padded.result->stage.program.matches_specialization(memory, Program(d)));
    d.user_data[1] = 0x100; // S# pointers do not have the padding exception
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    ARMGT_CHECK(!padded.result->stage.program.matches_specialization(memory, Program(d)));
    d.user_data[1] = table[1] = table[5] = 0;
    table[4] = table[0];
    ARMGT_CHECK(!stage.program.matches_specialization(memory, Program(d)) && !bind());
    table[4] = d.user_data[0];
    ARMGT_CHECK(!bind());
    table[4] = 0x60000;
    readable = false;
    ARMGT_CHECK(!Compile(d, shader, read).result && !bind());
}

void ClearTexture() {
    auto d = Dispatch(12);
    d.pgm_rsrc2 |= (1u << 8) | (1u << 11);
    d.workgroup_size = {8, 8, 1};
    d.user_data = {0x200, 10u << 20, 31u | (7u << 14), 0x90800fac, 0, 0, 0, 0,
                   0x40000, 0, 8, 0};
    MetalGuestShader s{{Load(9, 16, 8, 0), Wait, Compare(193, 16, 0),
        Sop2(27, 106, 106, 106), Sop1(36, 14, 106),
        Move(2, 128), Move(3, 128), Move(4, 128), Move(5, 128), 0xf0200f00u, 2u << 8, End}, 87};
    Compile c(d, s);
    ARMGT_CHECK(c.result && c.result->stage.images.size() == 1 && c.msl.resources.size() == 2);
    const auto& stage = c.result->stage;
    ARMGT_CHECK(stage.images.front().writable && stage.images.front().format == MetalGuestTextureFormat::Rgba8Unorm);
    ARMGT_CHECK(c.msl.resources[1].kind == MetalTessellationResourceKind::StorageTexture);
    GuestMemoryMap memory;
    auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, c.msl.resources, c.error);
    };
    auto in = bind();
    ARMGT_CHECK(in && in->textures.size() == 1 && in->textures.front().mips.front().width == 32);
    d.user_data[0] = 0x300;
    d.user_data[2] = 15u | (7u << 14);
    in = bind();
    ARMGT_CHECK(in && in->textures.front().address == 0x30000 && in->textures.front().mips.front().width == 16);
    d.user_data[1] |= 4u << 26;
    ARMGT_CHECK(!bind() && Compile(d, s).result);
    d.user_data[3] ^= 1;
    ARMGT_CHECK(!Compile(d, s).result);
    d.user_data[3] ^= 1;
    d.user_data[1] = (12u << 20) | (7u << 26);
    d.user_data[2] = 767u | (767u << 14);
    d.user_data[3] = 0x90e00977; // thin-tiled, all four selectors reversed
    d.user_data[8] = 0x1000000;
    Compile reversed(d, s);
    ARMGT_CHECK(reversed.result && reversed.result->stage.images.front().format == MetalGuestTextureFormat::Rgba16Float);
    d.user_data[3] |= 1u << 16;
    ARMGT_CHECK(!Compile(d, s).result);
    d.user_data[3] &= ~(1u << 16);
    d.user_data[1] = (1u << 20) | (4u << 26);
    d.user_data[3] = 0x90e00004; // thin-tiled R8_UINT
    Compile red(d, s);
    ARMGT_CHECK(red.result && red.result->stage.images.front().format == MetalGuestTextureFormat::R8Uint);
    ARMGT_CHECK(red.msl.shader.source.find("texture2d<uint, access::write>") != std::string::npos);
    ARMGT_CHECK(!reversed.result->stage.program.matches_specialization({memory}, Program(d)));
    d.user_data[3] ^= 1;
    ARMGT_CHECK(!Compile(d, s).result);
    d.user_data[3] ^= 1;
    s.code[5] = Move(2, 129);
    ARMGT_CHECK(!Compile(d, s).result);
}

void DepthMips() {
    // An SRT holds two R32F views and the uniform branch inputs.
    auto d = Dispatch(2);
    d.user_data = {0x80000, 0};
    d.pgm_rsrc2 |= (1u << 8) | (1u << 11);
    d.workgroup_size = {8, 8, 1};
    std::array<U, 18> table{};
    for (auto i : {0u, 8u}) {
        table[i] = i == 0 ? 0x2000 : 0x3000;
        table[i + 1] = (4u << 20) | (7u << 26);
        table[i + 2] = 31u | (31u << 14);
        table[i + 3] = 0x90810004;
    }
    table[17] = 2;
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == d.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    constexpr auto compare = [](U op, U x, U y) { return 0xbf000000u | (op << 16) | (y << 8) | x; };
    constexpr auto data = [](U base) { return ((base / 4) << 16) | (3u << 8); };
    const MetalGuestShader s{{Load(3, 4, 0, 0), Load(3, 12, 0, 8), Load(1, 20, 0, 16), Wait,
        compare(1, 128, 20), 0xbf840004u, Move(2, 128), 0xf0040100u, data(4), 0xbf820006u,
        compare(13, 21, 129), 0xbf840003u, 0xf0000100u, data(4), 0xbf820001u,
        0x7e065500u, // unsupported reciprocal in the other branch
        Move(2, 20), Wait, 0xf0240100u, data(12), End}, 96};
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    auto bind = [&](Compile& c) {
        return PrepareMetalShaderStageInputs(memory, Program(d), c.result->stage, {}, c.msl.resources, c.error);
    };
    Compile first(d, s, read);
    ARMGT_CHECK(first.result && first.result->stage.images.size() == 2);
    auto in = bind(first);
    ARMGT_CHECK(in && in->textures.size() == 2 && in->textures[0].mips.size() == 2);
    ARMGT_CHECK(first.result->stage.images[0].writable && !first.result->stage.images[1].writable);
    table[17] = 3;
    ARMGT_CHECK(bind(first)); // same bit test
    table[17] = 0;
    ARMGT_CHECK(!first.result->stage.program.matches_specialization(memory, Program(d)));
    ARMGT_CHECK(!bind(first) && !Compile(d, s, read).result);
    table[16] = 1;
    Compile downsample(d, s, read);
    ARMGT_CHECK(downsample.result && bind(downsample));
    ARMGT_CHECK(!bind(first));
    table[8] = table[0];
    ARMGT_CHECK(!bind(downsample) && !Compile(d, s, read).result);
    table[8] = 0x3000;
    table[3] ^= 1;
    ARMGT_CHECK(!bind(downsample) && !Compile(d, s, read).result);
    table[3] ^= 1;
    table[11] |= 1u << 12; // destination base mip is no longer zero
    ARMGT_CHECK(!bind(downsample) && !Compile(d, s, read).result);
}

void PyramidViews() {
    auto d = Dispatch(2);
    d.user_data = {0x80000, 0};
    d.pgm_rsrc1 = 0x2c0042;
    d.pgm_rsrc2 = 0x984;
    d.workgroup_size = {8, 8, 1};
    // Both descriptors name the same tiled, ten-level R16F allocation.
    std::array<U, 17> table{};
    for (auto i : {0u, 8u}) {
        table[i] = 0x10000;
        table[i + 1] = 0x1c200000;
        table[i + 2] = 959u | (543u << 14);
        table[i + 3] = 0x90e90004;
    }
    table[16] = 1;
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == d.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    MetalGuestShader shader{{Load(3, 4, 0, 0), Load(3, 12, 0, 8), Load(0, 20, 0, 16), Wait,
        0xd2ba0004u, 193u | (128u << 9) | (20u << 18), // v4 = level - 1 via v_sad_u32
        Move(2, 260), 0xf0040100u, 0x10300u, Wait, Move(2, 20),
        0xf0240100u, 0x30300u, End}, 109};
    const auto compile = [&] { return Compile(d, shader, read, false, {.linear_depth = true}); };
    ARMGT_CHECK(!Compile(d, shader, read).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.srt && stage.srt->dword_count == 49);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    const auto* full = DecodeMetalGuestTextureCached(std::span{table}.first<8>(),
        MetalGuestTextureFormat::R16Float, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(full && full->mips.size() == 10);
    const auto levels = full->mips;
    for (auto level = 1u; level < levels.size(); ++level) {
        table[16] = level;
        ARMGT_CHECK(stage.program.matches_specialization(memory, Program(d)));
        const auto in = bind();
        ARMGT_CHECK(in && in->textures.size() == 2);
        ARMGT_CHECK(std::equal(table.begin(), table.end(), in->flat_words.begin() + 16));
        for (auto i : {0u, 1u}) {
            const auto& image = in->textures[i];
            ARMGT_CHECK(image.format == MetalGuestTextureFormat::R16Float);
            ARMGT_CHECK(image.address == 0x1000000 && image.mips.size() == 1);
            ARMGT_CHECK(image.mips[0] == levels[level - i]);
        }
    }
    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(!bind() && !compile().result);
    };
    for (auto level : {0u, 10u, ~0u}) {
        table[16] = level;
        reject();
    }
    table[16] = 1;
    table[0] += static_cast<U>(levels[1].guest_offset >> 8); // distinct bases with overlapping selected byte ranges
    reject();
    table[0] = table[8];
    table[3] |= 1u << 12; // input base level is no longer zero
    reject();
    table[3] ^= 1u << 12;
    table[11] ^= 6u << 20; // unsupported linear R16F destination
    reject();
    table[11] ^= 6u << 20;
    ARMGT_CHECK(bind());
    shader.code[6] = Move(2, 20); // same mip for source and destination
    ARMGT_CHECK(!compile().result);
    shader.code[6] = Move(2, 256); // data-dependent lane value
    ARMGT_CHECK(!compile().result);
}

void FilterViews() {
    auto d = Dispatch(2);
    d.user_data = {0x80000, 0};
    d.pgm_rsrc1 = 0x2c00c5;
    d.pgm_rsrc2 = 0x984;
    d.workgroup_size = {8, 8, 1};
    std::array<U, 24> table{};
    for (auto i : {0u, 8u, 16u}) {
        table[i] = 0x10000;
        table[i + 1] = 0x1cc00000;
        table[i + 2] = 255u | (255u << 14);
        const U level = i == 16 ? 0 : i == 0 ? 1 : 2;
        table[i + 3] = 0x90e30fac | (level << 12);
    }
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == d.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    constexpr auto cvt = [](U dst, U src) { return 0x7e000d00u | (dst << 17) | src; };
    // Synthetic two-output shader. Both stores select the descriptor's base level.
    MetalGuestShader s{{Load(3, 16, 0, 16), Load(4, 0, 0, 0),
        Sop1(3, 24, 255), 0x8036u, Sop2(36, 25, 140, 140), Sop2(30, 26, 165, 148), Sop1(3, 27, 128),
        cvt(2, 0), cvt(3, 1), Wait, 0xf09c0f00u, 0xc40402u, Wait,
        0xf0200f00u, 0x400u, 0xf0200f00u, 0x20400u, End}, 110};
    const auto compile = [&] { return Compile(d, s, read, false, {.filtered_mips = true}); };
    ARMGT_CHECK(!Compile(d, s, read).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.srt && stage.srt->dword_count == 64 && stage.images.size() == 3);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 3);
    ARMGT_CHECK(std::equal(table.begin(), table.end(), inputs->flat_words.begin() + 16));
    const std::array<U, 3> widths{128, 256, 64};
    for (U i = 0; i < 3; ++i) {
        const auto& image = inputs->textures[i];
        ARMGT_CHECK(image.mips.size() == 1 && image.mips[0].width == widths[i]);
        ARMGT_CHECK(stage.images[i].writable == (i != 1));
    }
    table[11] = 0x90e33fac;
    inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures[2].mips[0].width == 32);
    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(!bind() && !compile().result);
    };
    table[11] = table[3]; // overlapping destination levels
    reject();
    table[11] = table[19]; // second output aliases the sampled level
    reject();
    table[11] = 0x90e32fac;
    table[3] ^= 1; // channel swizzle
    reject();
    table[3] ^= 1;
    table[17] |= 1u << 8; // positive minimum LOD
    reject();
    table[17] ^= 1u << 8;
    table[9] ^= 1u << 26; // unsupported output format
    reject();
    table[9] ^= 1u << 26;
    ARMGT_CHECK(bind());
    for (U i : {3u, 4u, 5u, 6u}) { // address modes, LOD, filtering, border color
        s.code[i] ^= 1;
        ARMGT_CHECK(!compile().result);
        s.code[i] ^= 1;
    }
    s.code[7] = Move(2, 256); // no proof of integral pixel-space coordinates
    ARMGT_CHECK(!compile().result);
    s.code[7] = cvt(2, 0);
    s.code[10] ^= 1u << 8; // incomplete channel mask
    ARMGT_CHECK(!compile().result);
    s.code[10] ^= 1u << 8;
    d.pgm_rsrc1 ^= 1u << 16; // incompatible floating-point mode
    ARMGT_CHECK(!compile().result);
    d.pgm_rsrc1 ^= 1u << 16;

    // R269: two RG16F outputs share a tiled allocation with their source.
    for (U j : {0u, 8u, 16u}) {
        table[j + 1] = 0x1c500000;
        table[j + 3] = 0x90e8002c | ((j == 16 ? 0u : j == 0 ? 1u : 2u) << 12);
    }
    auto rg = compile();
    ARMGT_CHECK(rg.result && !bind());
    const auto rg_inputs = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), rg.result->stage, {}, rg.msl.resources, rg.error);
    };
    auto planes = rg_inputs();
    ARMGT_CHECK(planes && planes->textures.size() == 3);
    for (U i = 0; i < 3; ++i) {
        const auto& t = planes->textures[i];
        ARMGT_CHECK(t.format == MetalGuestTextureFormat::Rg16Float && t.mips.size() == 1);
        ARMGT_CHECK(t.mips.front().width == widths[i]);
    }
    table[11] = table[3];
    ARMGT_CHECK(!rg_inputs() && !compile().result);
    table[11] = 0x90e8202c;
    table[19] ^= 1u << 9; // RG01 is not the proven swizzle.
    ARMGT_CHECK(!rg_inputs() && !compile().result);
    table[19] ^= 1u << 9;
    ARMGT_CHECK(rg_inputs());

    // The packed forms bind three disjoint single-level Thin1D images.
    const auto set_packed = [&](bool reversed) {
        for (auto j : {0u, 8u, 16u}) {
            table[j] = 0x10000 + j * 0x1000;
            table[j + 1] = reversed ? 0x1c700000 : 0x1c600000;
            table[j + 3] = reversed ? 0x90d0032e : 0x90d003ac;
        }
    };
    set_packed(false);
    ARMGT_CHECK(!bind());
    auto packed = compile();
    ARMGT_CHECK(packed.result && packed.result->stage.srt->dword_count == 40);
    const auto packed_inputs = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), packed.result->stage, {},
                                             packed.msl.resources, packed.error);
    };
    using Swizzle = MetalGuestSwizzle;
    const std::array rgb1{Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::One};
    for (bool reversed : {false, true}) {
        set_packed(reversed);
        ARMGT_CHECK(packed.result->stage.program.matches_specialization(memory, Program(d)));
        const auto in = packed_inputs();
        ARMGT_CHECK(in && in->textures.size() == 3);
        for (const auto& image : in->textures) {
            ARMGT_CHECK(image.format == MetalGuestTextureFormat::Rg11b10Float && image.swizzle == rgb1);
            ARMGT_CHECK(image.layout == MetalGuestTextureLayout::Thin1D && image.repack_11_11_10 == reversed);
        }
        table[1] ^= 1u << 20; // changed component order without matching selectors
        ARMGT_CHECK(!packed_inputs() && !compile().result);
        table[1] ^= 1u << 20;
        table[19] |= 1u << 16; // packed views must be single-level
        ARMGT_CHECK(!packed_inputs() && !compile().result);
        table[19] ^= 1u << 16;
        table[8] = table[16];
        ARMGT_CHECK(!packed_inputs() && !compile().result);
    }
}

void LinearDepth() {
    auto d = Dispatch(2);
    d.user_data = {0x80000, 0};
    d.pgm_rsrc1 = 0x2c0042;
    d.pgm_rsrc2 = 0x984;
    d.workgroup_size = {8, 8, 1};
    std::array<U, 18> table{0x10000, 0x1c400000, 7u | (7u << 14), 0x90000004, 0, 0, 0, 0,
                            0x20000, 0x1c400000, 7u | (7u << 14), 0x90800004, 0, 0, 0, 0,
                            0x3f800000, 0x3f800000};
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == d.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    MetalGuestShader s{{Load(3, 4, 0, 0), Load(3, 12, 0, 8), Load(1, 20, 0, 16), Wait,
                        0xf0000100u, 0x10300u, Move(4, 21), Wait,
                        0xd2820003u, 20u | (259u << 9) | (260u << 18), // MAD(v3, s20, s21)
                        0x7e065503u, Move(2, 128), 0xf0240100u, 0x30300u, End}, 108};
    const auto compile = [&] { return Compile(d, s, read, false, {.linear_depth = true}); };
    ARMGT_CHECK(!Compile(d, s, read).result);
    auto accepted = compile();
    ARMGT_CHECK(accepted.result);
    ARMGT_CHECK(accepted.msl.resources.size() == 3);
    ARMGT_CHECK(accepted.msl.resources[2].kind == MetalTessellationResourceKind::Texture);
    ARMGT_CHECK(!accepted.msl.resources[2].writable);
    GuestMemoryMap map;
    const auto matches = [&] {
        return accepted.result->stage.program.matches_specialization({map, read}, Program(d));
    };
    ARMGT_CHECK(matches());
    table[16] = 0x40000000u;
    ARMGT_CHECK(matches());
    table[3] |= (8u << 20);
    ARMGT_CHECK(!matches() && !compile().result);
    table[3] &= ~(8u << 20);
    d.pgm_rsrc1 ^= 1u << 16;
    ARMGT_CHECK(!compile().result);
    d.pgm_rsrc1 ^= 1u << 16;
    s.code[8] |= 1u << 11; // clamp
    ARMGT_CHECK(!compile().result);
}

void VolumeFilter(bool reversed) {
    volume_filter_test::Fixture f(reversed);
    bool readable = true;
    const MetalShaderInputReader read = [&](auto a, auto b) { return readable && f.Read(a, b); };
    const auto compile = [&] { return Compile(f.dispatch, f.guest, read, true, {.volume_filter = true}); };
    ARMGT_CHECK(!Compile(f.dispatch, f.guest, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.images.size() == 2 && stage.srt && stage.srt->dword_count == 16 + f.table.size());
    GuestMemoryMap map;
    auto program = Program(f.dispatch);
    std::string error;
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs({map, read}, program, stage, {}, kernel.msl.resources, error);
    };
    const auto inputs = bind();
    ARMGT_CHECK(inputs);
    const auto& coverage = kernel.overwrite->coverage;
    const auto covers = [&](const auto& d, const auto& words) {
        return coverage.Covers(d, {13, 11, 9}, words, inputs->aux);
    };
    ARMGT_CHECK(covers(f.dispatch, inputs->flat_words));
    for (U axis = 0; axis < 3; ++axis) {
        auto short_dispatch = f.dispatch;
        --short_dispatch.group_count[axis];
        ARMGT_CHECK(!covers(short_dispatch, inputs->flat_words));
        auto words = inputs->flat_words;
        --words[32 + axis];
        ARMGT_CHECK(!covers(f.dispatch, words));
    }
    readable = false;
    ARMGT_CHECK(!bind() && !compile().result);
    readable = true;
    for (U offset : {0, 8}) {
        const auto invalid = [&](U index, U value) {
            const auto prior = f.table[offset + index];
            f.table[offset + index] = value;
            ARMGT_CHECK(!bind() && !compile().result);
            f.table[offset + index] = prior;
        };
        invalid(0, f.dispatch.user_data[0] >> 8);
        invalid(0, f.table[8 - offset]);
        invalid(1, f.table[offset + 1] ^ (1u << 20));
        invalid(3, f.table[offset + 3] ^ (1u << 28));
        invalid(3, f.table[offset + 3] | (1u << 16));
        invalid(3, f.table[offset + 3] ^ 1u);
    }
    const auto malformed = [&](U at, U word) {
        const U prior = f.guest.code[at];
        f.guest.code[at] = word;
        ARMGT_CHECK(!compile().result);
        f.guest.code[at] = prior;
    };
    malformed(f.branch, f.guest.code[f.branch] - 1);
    malformed(f.reload, Load(4, 0, 0, 1));
    malformed(f.first - 1, Wait | 0x100u);
    malformed(f.first, 0xf0000f00u);
    malformed(f.first + 1, (2u << 16) | (1u << 8));
    malformed(f.first + 3, (2u << 16) | (6u << 8) | 3u);
    malformed(f.first + 3, f.guest.code[f.first + 1]);
    malformed(f.wait, Wait | 1u);
    malformed(f.wait + 1, Move(0, 256 + 3));
    malformed(f.store + 1, (3u << 8) | 1u);
    ARMGT_CHECK(bind() && compile().result);
}

void CheckVolumeCoverage(const MetalGuestComputeDispatch& dispatch, const MetalShaderStageInputs& inputs,
                         const MetalDirectComputeOverwrite& proof, U limit, U outputs) {
    ARMGT_CHECK(proof.additional.size() + 1 == outputs);
    const auto check = [&](const MetalComputeImageLod& lod, const MetalComputeImageCoverage& c, U binding) {
        ARMGT_CHECK(!lod.descriptor_set && lod.descriptor_binding == binding && lod.write &&
                    !lod.sampled && !lod.from_flat_buffer && lod.level_or_dword == 0);
        ARMGT_CHECK(!c.descriptor_set && c.descriptor_binding == binding && c.dimensions == 3);
        constexpr std::array<U, 3> shape{13, 11, 9};
        const auto covers = [&](const auto& d, const auto& flat) {
            return c.Covers(d, shape, flat, inputs.aux);
        };
        auto flat = inputs.flat_words;
        ARMGT_CHECK(covers(dispatch, flat));
        for (U axis = 0; axis < 3; ++axis) {
            auto d = dispatch;
            --d.group_count[axis];
            ARMGT_CHECK(!covers(d, flat));
            d = dispatch;
            d.group_start[axis] = 1;
            ARMGT_CHECK(!covers(d, flat));
            auto short_limit = flat;
            short_limit[16 + limit + axis] = shape[axis] - (axis < 2 ? 2 : 1);
            ARMGT_CHECK(!covers(dispatch, short_limit));
        }
        flat[16 + limit] = shape[0] - 1;
        flat[17 + limit] = shape[1] - 1;
        ARMGT_CHECK(covers(dispatch, flat));
        auto d = dispatch;
        d.group_count[2] = 2;
        ARMGT_CHECK(!covers(d, flat));
        d = dispatch;
        d.partial_workgroup_size[1] = 1;
        ARMGT_CHECK(!covers(d, flat));
        ARMGT_CHECK(!covers(dispatch, std::span(flat).first(16 + limit + 2)));
    };
    check(proof.lod, proof.coverage, 16);
    if (outputs == 2) check(proof.additional[0].first, proof.additional[0].second, 17);
}

void ColorTransform() {
    // Authored program using six different output paths. The selector comes
    // from table word 9. Padding writes only an unused VGPR.
    MetalGuestComputeDispatch d{};
    d.shader_address = 0x30000;
    d.workgroup_size = {4,4,4};
    d.group_count = {16,16,16};
    d.pgm_rsrc1 = 0x2c00c4;
    d.pgm_rsrc2 = 0x1398;
    d.user_data = {0x4000, 0x1cc00000, 0x700fc03f, 0xa1300977, 63 | 63 << 13, 0, 0, 0,
                   0x20000, 16u << 16, 11, 0x24fac};
    MetalGuestShader shader{};
    auto& code = shader.code;
    code = {Sop1(3,107,255), 1234, Sop1(3,124,255), 0x1234, 0xbf960000u,
            Load(8,16,8,9), 0xbf8c007f};
    for (U j = 0; j < 3; ++j) {
        code.push_back(Sop2(30,106,12+j,130));
        code.push_back((37u << 25) | ((4+j) << 17) | (j << 9) | 106u);
    }
    for (U j = 0; j < 4; ++j) code.push_back(Move(j,242));
    // A masked update, followed by restoration of all lanes.
    code.insert(code.end(),{Compare(4,128,0), Sop1(36,18,106), 0xbf880001,
                            Move(0,128), Sop1(4,126,18)});
    const auto first = code.size();
    for (U j = 1; j <= 5; ++j) {
        code.insert(code.end(),{Sop1(3,18,255), std::bit_cast<U>(float(j)), Move(7,18),
                                Compare(1,16,7), 0xbf860004, Move(1,128+j), 0xf0200f00, 4});
        code.push_back(0xbf820000u | (2467u-U(code.size())));
    }
    code.resize(2466,Move(15,128));
    code.insert(code.end(),{0xf0200f00,4,End});
    std::array<U,44> values{};
    bool readable = true;
    const auto read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (!readable || address != 0x20000 || bytes.size() != sizeof(values)) return false;
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return true;
    };
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true, bool padding = false) {
        return CompileMetalDirectCompute(d,shader,msl,error,read,padding,{.color_lut=enabled},&proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    const auto result = compile();
    ARMGT_CHECK(result && error.empty() && proof && proof->matches_grid && proof->matches_grid(d));
    const auto matches = proof->matches_grid;
    ARMGT_CHECK(result->stage.program.spirv.empty() && result->stage.images.size() == 1 &&
                result->stage.images[0].writable && result->stage.images[0].descriptor_dword == 0);
    const auto resources = msl.resources;
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map,read};
    auto bind = [&] {
        return PrepareMetalShaderStageInputs(mem,Program(d),result->stage,{},resources,error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->flat_words.size() == 60 &&
                inputs->textures.size() == 1 && inputs->textures[0].GuestReadBytes() == 2097152);
    for (U axis = 0; axis < 3; ++axis) {
        auto wrong=d;
        ++wrong.group_start[axis];
        ARMGT_CHECK(!matches(wrong));
        wrong=d;
        --wrong.group_count[axis];
        ARMGT_CHECK(!matches(wrong));
        wrong=d;
        wrong.partial_workgroup_size[axis]=1;
        ARMGT_CHECK(!matches(wrong));
    }
    for (const float mode : {0.0f,9.0f,14.999f,-1.0f}) {
        values[9] = std::bit_cast<U>(mode);
        ARMGT_CHECK(result->stage.program.matches_specialization(mem,Program(d)));
        inputs = bind();
        ARMGT_CHECK(inputs && inputs->flat_words[25] == values[9]);
    }
    for (const U invalid : {0x41700000u,0x7f800000u,0x7fc00000u}) {
        values[9] = invalid;
        ARMGT_CHECK(!result->stage.program.matches_specialization(mem,Program(d)) && !bind());
        ARMGT_CHECK(!compile() && !proof);
    }
    values[9] = 0;
    for (auto [reg,value] : std::array<std::pair<U,U>,7>{{
            {1,0x1c600000},{2,62},{3,0xa1300fac},{4,62},{8,0x400000},{10,10},{11,0x80000000}}}) {
        const auto old = d.user_data[reg];
        d.user_data[reg] = value;
        ARMGT_CHECK(!compile() && !proof && !bind());
        d.user_data[reg] = old;
    }
    d.user_data[9] |= 0xcc00;
    ARMGT_CHECK(!compile() && compile(true,true));
    d.user_data[9] &= ~0xff00u;
    readable=false;
    ARMGT_CHECK(!compile() && !proof);
    readable=true;
    // Reject a wrong wait, a per-lane wave branch, a missing EXEC restore,
    // a branch into a store, corrupted XYZ, the wrong texture, and an
    // unreachable end. Each failure must leave no stale overwrite proof.
    for (auto [pc,word] : std::array<std::pair<std::size_t,U>,8>{{
            {6,Move(15,128)},{first+3,Compare(1,128,0)},{21,Sop1(4,126,20)},
            {first+4,0xbf860002},{8,Move(4,128)},{2466,0xf0200100},
            {2467,0x10004},{2468,0xbf820001}}}) {
        const auto old = code[pc];
        code[pc] = word;
        ARMGT_CHECK(!compile() && !proof && msl.shader.source.empty());
        code[pc] = old;
    }
    ARMGT_CHECK(compile() && proof);
}

void VolumeLight() {
    light_test::Fixture f;
    const auto read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        return CompileMetalDirectCompute(f.dispatch, f.guest, msl, error, read, false, {.volume_light = enabled}, &proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    const auto result = compile();
    ARMGT_CHECK(result && error.empty() && !result->store_coverage);
    const auto& stage = result->stage;
    ARMGT_CHECK(stage.program.spirv.empty() && !stage.bind_shadgt_aux_data && stage.images.size() == 4);
    ARMGT_CHECK(stage.images[0].writable && stage.images[1].writable &&
                !stage.images[2].writable && !stage.images[3].writable);
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map, read};
    const auto program = Program(f.dispatch);
    const auto resources = msl.resources;
    auto bind = [&] { return PrepareMetalShaderStageInputs(mem, program, stage, {}, resources, error); };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 4 && stage.program.matches_specialization(mem, program));
    ARMGT_CHECK(proof);
    CheckVolumeCoverage(f.dispatch, *inputs, *proof, 100, 2);
    for (U j = 0; j < 3; ++j) {
        const auto& t = inputs->textures[j];
        ARMGT_CHECK(t.type == MetalGuestTextureType::Texture3D && t.repack_11_11_10 &&
                    t.address == (std::uint64_t(f.table[j == 2 ? 24 : j * 8]) << 8));
    }
    const auto full_depth = DecodeMetalGuestTexture(std::span(f.table).subspan<32, 8>(),
        MetalGuestTextureFormat::R16Float, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(full_depth && full_depth->mips.size() == 2);
    const auto& depth = inputs->textures.back();
    ARMGT_CHECK(depth.mips.size() == 1 && depth.mips.front() == full_depth->mips[1] &&
                depth.address == full_depth->address && inputs->flat_words[16 + 35] == f.table[35]);
    f.table[125] = 0;
    inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.back().mips.front() == full_depth->mips[0]);
    f.table[125] = 1;

    // Control, memory, coordinates, loop increments, stores and end.
    for (U pc : {2, 4, 9, 13, 16, 17, 18, 19, 21, 27, 42, 60, 64, 66, 68, 69, 71, 74, 77,
                 86, 90, 96, 97, 137, 138, 139, 140, 141, 143, 149, 153, 154, 189, 207, 208,
                 210, 262, 286, 287, 288, 290, 291, 292, 299, 300, 301, 303, 305, 306, 307,
                 308, 578, 585, 586, 592, 602, 634, 661, 662, 687, 711, 713, 715, 724, 726,
                 727, 728, 729, 730, 731, 737, 739, 741, 742, 743}) {
        f.guest.code[pc] ^= 1;
        ARMGT_CHECK(!compile() && msl.resources.empty() && msl.shader.source.empty());
        f.guest.code[pc] ^= 1;
    }
    const auto replace = [&](U pc, U word) {
        const U old = f.guest.code[pc];
        f.guest.code[pc] = word;
        ARMGT_CHECK(!compile());
        f.guest.code[pc] = old;
    };
    replace(78, Move(2, 256)); // A divergent value cannot feed READFIRSTLANE.
    replace(169, Move(5, 268)); // Missing wait on the density load.
    replace(247, Move(6, 265)); // Missing wait on the sampled image.
    replace(603, Move(2, 128)); // Clobbered loop coordinate.
    replace(699, Move(3, 128)); // Clobbered sample coordinate.
    ARMGT_CHECK(compile());

    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(mem, program) && !bind() && !compile() && !proof);
    };
    for (U addr : {0x20000u, 0x30000u, 0x30000u + 32 * 4, 0x30000u + 44 * 4,
                   0x30000u + 68 * 4, 0x30000u + 100 * 4, 0x40000u + 93 * 4, 0x50000u + 48 * 4}) {
        f.blocked = addr;
        reject();
        f.blocked = 0;
    }
    const auto stale = [&](U offset, U value) {
        const U old = f.table[offset];
        f.table[offset] = value;
        reject();
        f.table[offset] = old;
    };
    for (U i : {8, 16, 24}) stale(0, f.table[i]);
    for (U i : {0, 2, 4}) stale(0, f.root[i] >> 8);
    for (U i : {1, 9, 25}) stale(i, f.table[i] ^ (1u << 20));
    for (U i : {3, 11, 18, 19, 20, 27, 44, 45, 46, 47, 100, 101, 102}) stale(i, f.table[i] ^ 1);
    const auto selected_offset = full_depth->mips[1].guest_offset;
    ARMGT_CHECK(selected_offset && !(selected_offset & 255u));
    stale(32, f.table[0] - U(selected_offset >> 8)); // Only the selected mip aliases the first output.
    stale(33, (4u << 20) | (7u << 26));
    stale(35, f.table[35] | (1u << 12));
    stale(125, 2);
    f.shadow[48] = 1; // The PC-relative shadow path is deliberately unsupported.
    reject();
    f.shadow[48] = 0;
    f.table[126] = 0;
    ARMGT_CHECK(!stage.program.matches_specialization(mem, program) && !bind() && compile());
    f.table[126] = 1;
    f.table[115] = std::bit_cast<U>(0.875f);
    f.camera[93] = std::bit_cast<U>(2.0f);
    inputs = bind();
    ARMGT_CHECK(inputs && inputs->flat_words[16 + 115] == f.table[115] &&
                inputs->flat_words[16 + 128] == f.camera[93]);
    f.dispatch.group_start[0] = 1;
    ARMGT_CHECK(!compile());
    f.dispatch.group_start[0] = 0;
    f.dispatch.indirect_args_address = 1;
    ARMGT_CHECK(!compile());
}

void VolumeSeed() {
    volume_test::Fixture f;
    const auto read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile = [&](bool enabled = true) {
        return CompileMetalDirectCompute(f.dispatch, f.guest, msl, error, read, false, {.volume_seed = enabled}, &proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    const auto result = compile();
    ARMGT_CHECK(result && error.empty());
    const auto& stage = result->stage;
    ARMGT_CHECK(stage.images.size() == 1 && stage.images.front().writable && stage.program.spirv.empty());
    ARMGT_CHECK(!result->store_coverage && !stage.bind_shadgt_aux_data);
    const auto program = Program(f.dispatch);
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map, read};
    const auto resources = msl.resources;
    auto bind = [&] { return PrepareMetalShaderStageInputs(mem, program, stage, {}, resources, error); };
    ARMGT_CHECK(stage.program.matches_specialization(mem, program));
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 1 && inputs->textures.front().mips.front().depth == 9);
    ARMGT_CHECK(proof);
    CheckVolumeCoverage(f.dispatch, *inputs, *proof, 60, 1);
    for (U i : {0u, 2u, 3u, 4u, 5u, 6u, 8u, 9u, 11u, 12u, 13u, 14u, 15u, 20u, 24u, 30u,
                57u, 58u, 59u, 61u, 62u, 63u, 64u, 65u, 66u, 101u, 102u, 103u, 104u, 105u, 106u}) {
        U mask = (i == 8 || i == 30 || i == 66) ? 1u << 8 : 1u;
        f.guest.code[i] ^= mask;
        ARMGT_CHECK(!compile());
        f.guest.code[i] ^= mask;
    }
    ARMGT_CHECK(compile());
    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(mem, program) && !bind() && !compile() && !proof);
    };
    for (U i : {0u, 1u, 2u, 3u, 4u, 60u, 61u, 62u}) {
        const U was = f.matrix[i];
        f.matrix[i] = i == 1 ? was ^ (1u << 20) : i == 0 ? 0u : was ^ 1u;
        reject();
        f.matrix[i] = was;
        ARMGT_CHECK(compile());
    }
    for (U a : {f.dispatch.user_data[0], f.dispatch.user_data[0] + 112u, f.dispatch.user_data[2]}) {
        f.blocked = a;
        reject();
        f.blocked = 0;
        ARMGT_CHECK(compile());
    }
    f.matrix[3] = (10u << 28) | (19u << 20) | 0x32e;
    reject(); // BGR1 with data 6 would swap red and blue.
    f.matrix[1] ^= 1u << 20;
    inputs = bind();
    ARMGT_CHECK(compile() && stage.program.matches_specialization(mem, program) && inputs);
    const auto& tex = inputs->textures.front();
    using Channel = MetalGuestSwizzle;
    constexpr std::array rgb1{Channel::Red, Channel::Green, Channel::Blue, Channel::One};
    ARMGT_CHECK(tex.repack_11_11_10 && tex.swizzle == rgb1 && tex.layout == MetalGuestTextureLayout::Thick1D);
    // Check bit placement independently before round-tripping an odd volume.
    const auto& mip = tex.mips.front();
    std::array<U, 13 * 11 * 9> native{}, roundtrip{};
    for (U j = 0; j < native.size(); ++j) native[j] = 0x123u | (0x234u << 11) | ((j & 0x3ffu) << 22);
    std::vector<U> tiled(tex.GuestReadBytes() / sizeof(U));
    ARMGT_CHECK(tex.Retile(mip, std::as_bytes(std::span(native)), std::as_writable_bytes(std::span(tiled))));
    ARMGT_CHECK(tiled[0] == ((0x123u << 21) | (0x234u << 10)) && tiled[1] == (tiled[0] | 1));
    ARMGT_CHECK(tex.Detile(mip, std::as_bytes(std::span(tiled)), std::as_writable_bytes(std::span(roundtrip))));
    ARMGT_CHECK(native == roundtrip);
    f.matrix[3] = (10u << 28) | (19u << 20) | 0x3ac;
    reject(); // Component order must change together with the format.
    f.matrix[1] ^= 1u << 20;
    f.matrix[60] = 12;
    f.matrix[61] = 10;
    ARMGT_CHECK(compile() && stage.program.matches_specialization(mem, program) && bind());
    f.matrix[60] = 11;
    f.matrix[61] = 9;
    reject();
    f.matrix[60] = 14;
    f.matrix[61] = 12;
    reject();
    f.matrix[60] = 13;
    f.matrix[61] = 11;
    f.matrix[63] = std::bit_cast<U>(0.875f);
    f.parameters[1] = std::bit_cast<U>(3.0f);
    inputs = bind();
    ARMGT_CHECK(inputs && inputs->flat_words[16 + 63] == f.matrix[63] &&
                inputs->flat_words[16 + 68] == f.parameters[1]);
    f.matrix[0] = f.dispatch.user_data[0] >> 8;
    reject();
    f.matrix[0] = f.dispatch.user_data[2] >> 8;
    reject();
}

void WaveReduction() {
    wave_test::Fixture f;
    auto& d = f.dispatch;
    auto& s = f.guest;
    bool available = true;
    const MetalShaderInputReader read = [&](auto a, auto b) { return available && f.Read(a, b); };
    const auto compile = [&] { return Compile(d, s, read, true, {.wave_reduction = true}); };
    ARMGT_CHECK(!Compile(d, s, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.images.size() == 2 && stage.buffers.size() == 1 && stage.srt && stage.srt->dword_count == 28);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 2);
    ARMGT_CHECK(inputs->textures[0].format == MetalGuestTextureFormat::Rg11b10Float && stage.images[0].writable);
    ARMGT_CHECK(inputs->textures[1].format == MetalGuestTextureFormat::Rg11b10Float && !stage.images[1].writable);
    ARMGT_CHECK(inputs->guest_buffers.size() == 1 && inputs->guest_buffers[0].byte_size == 16);
    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(memory, Program(d)));
        ARMGT_CHECK(!bind() && !compile().result);
    };
    const auto change = [&](U& field, U value) {
        const auto old = field;
        field = value;
        reject();
        field = old;
    };
    available = false;
    reject();
    available = true;
    for (U i = 8; i < 12; ++i) change(d.user_data[i], d.user_data[i] ^ 1u);
    change(d.user_data[3], d.user_data[3] ^ 1u);     // source selector
    change(d.user_data[1], d.user_data[1] ^ (1u << 20));
    change(f.table[3], f.table[3] | (1u << 16));     // unexpected level
    change(f.table[3], f.table[3] ^ (1u << 20));     // wrong layout
    change(f.table[1], f.table[1] ^ (1u << 26));
    change(f.table[0], d.user_data[0]);              // source and target overlap
    change(f.table[0], d.user_data[12] >> 8);        // target overlaps descriptor table
    change(f.table[8], f.table[0] << 8);             // uniform overlaps target
    change(f.table[8], d.user_data[0] << 8);
    change(f.table[10], 3);                          // truncated scalar reads
    d.user_data[0] += 256;
    f.table[0] += 256;
    f.table[8] += 256;
    inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures[0].address == std::uint64_t(f.table[0]) << 8 &&
                inputs->textures[1].address == std::uint64_t(d.user_data[0]) << 8 &&
                inputs->guest_buffers[0].address == f.table[8]);
    d.workgroup_size = {16, 4, 1};
    ARMGT_CHECK(!compile().result);
    d.workgroup_size = {8, 8, 1};
    d.pgm_rsrc1 = 0x2c0142;
    ARMGT_CHECK(compile().result);
    d.partial_workgroup_size[0] = 4;
    ARMGT_CHECK(!compile().result);
    d.partial_workgroup_size[0] = 0;
    const auto it = std::ranges::find(s.code, 0xd8000000u | (53u << 18) | (1u << 10) | 31u);
    ARMGT_CHECK(it != s.code.end());
    const auto alter = [&](U n, U value) {
        const auto old = it[n];
        it[n] = value;
        ARMGT_CHECK(!compile().result);
        it[n] = old;
    };
    alter(0, *it ^ (3u << 10));                 // different lane pairing
    alter(0, *it | (1u << 17));                 // global data share
    alter(3, (it[3] & ~255u) | (it[1] >> 24)); // dependent lane reads
    alter(3, it[1]);                            // duplicate write
    alter(6, wave_test::Fixture::Wait);         // incomplete exchange
    ARMGT_CHECK(compile().result);
}

void WaveOverwrite() {
    wave_test::HalfSize f;
    auto& d = f.dispatch;
    const auto compile = [&] {
        return Compile(d, f.guest, [&](auto a, auto b) { return f.Read(a, b); }, true, {.wave_reduction = true});
    };
    const auto kernel = compile();
    ARMGT_CHECK(kernel.result && kernel.overwrite);
    const auto& proof = *kernel.overwrite;
    const auto& cov = proof.coverage;
    const auto& image = kernel.result->stage.images.front();
    ARMGT_CHECK(image.descriptor_set == cov.descriptor_set && image.descriptor_binding == cov.descriptor_binding);
    const auto masks = ResolveComputeImageMipMasks(std::span{&proof.lod, 1}, cov.descriptor_set,
                                                   cov.descriptor_binding, false, true, 1, {});
    ARMGT_CHECK(masks && masks->initialize == 1 && masks->writeback == 1);
    const auto covers = [&](U w, U h) { return cov.Covers(d, {w, h, 1}, {}, {}); };
    ARMGT_CHECK(covers(8, 8) && !covers(9, 8) && !covers(8, 9));
    d.group_count = {120, 68, 1};
    ARMGT_CHECK(covers(480, 270));
    d.group_count = {120, 67, 1};
    ARMGT_CHECK(!covers(480, 270));
    d.group_count = {119, 68, 1};
    ARMGT_CHECK(!covers(480, 270));
    d.group_count = {2, 2, 1};
    d.group_start[0] = 1;
    ARMGT_CHECK(!covers(8, 8));
    d.group_start = {};
    d.indirect_args_address = 0x10000;
    ARMGT_CHECK(!covers(8, 8));
    d.indirect_args_address = 0;
    const auto change = [&](U at, U mask) {
        f.guest.code[at] ^= mask;
        auto mutated = compile();
        ARMGT_CHECK(!mutated.overwrite);
        f.guest.code[at] ^= mask;
    };
    change(f.base, 1u << 8);            // Incorrect workgroup stride.
    change(f.sign, (159u ^ 129u) << 9); // Bit 1 can be nonzero.
    change(f.clear_xy, 2u);             // First arm stores to different coordinates.
    change(f.parity, 3u);               // Select every fourth lane instead of every second.
    change(f.retain, 36u ^ 106u);       // No proof of the final EXEC predicate.
    change(f.final_xy, 2u);
    ARMGT_CHECK(compile().overwrite);
}

void DepthOverwrite() {
    depth_test::Fixture f;
    auto& d = f.dispatch;
    auto& table = f.table;
    auto& s = f.guest;
    const auto read = [&](auto a, auto b) { return f.Read(a, b); };
    const auto compile = [&](bool enabled = true) {
        return Compile(d, s, read, false, {.linear_depth = true, .depth_coverage = enabled});
    };
    auto baseline = compile(false);
    auto kernel = compile();
    ARMGT_CHECK(baseline.result && !baseline.overwrite && kernel.result && kernel.overwrite);
    ARMGT_CHECK(kernel.msl.shader.source == baseline.msl.shader.source);
    GuestMemoryMap map;
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs({map, read}, Program(d), kernel.result->stage, {},
                                             kernel.msl.resources, kernel.error);
    };
    const auto& proof = *kernel.overwrite;
    const auto& cov = proof.coverage;
    const auto& binding = kernel.result->stage.images.front();
    ARMGT_CHECK(cov.descriptor_set == binding.descriptor_set && cov.descriptor_binding == binding.descriptor_binding);
    const auto covers = [&] {
        const auto inputs = bind();
        ARMGT_CHECK(inputs && inputs->textures[0].mips.size() == 1);
        const auto& mip = inputs->textures[0].mips.front();
        const auto masks = ResolveComputeImageMipMasks(std::span{&proof.lod, 1}, cov.descriptor_set,
            cov.descriptor_binding, false, true, 1, inputs->flat_words);
        ARMGT_CHECK(masks && masks->initialize == 1 && masks->writeback == 1);
        return cov.Covers(d, {mip.width, mip.height, 1}, inputs->flat_words, inputs->aux);
    };
    ARMGT_CHECK(covers());
    for (unsigned axis : {0u, 1u}) {
        auto& bound = table[16 + axis];
        const auto original = bound;
        --bound;
        ARMGT_CHECK(!covers());
        bound = ~0u;
        ARMGT_CHECK(!covers());
        bound = original;
        --d.group_count[axis];
        ARMGT_CHECK(!covers());
        ++d.group_count[axis];
    }
    d.indirect_args_address = 0x5000;
    ARMGT_CHECK(!covers());
    d.indirect_args_address = 0;
    d.partial_workgroup_size[0] = 3;
    ARMGT_CHECK(!covers());
    d.partial_workgroup_size[0] = 0;
    d.group_start[1] = 1;
    ARMGT_CHECK(!covers());
    d.group_start[1] = 0;
    d.group_count[2] = 2;
    ARMGT_CHECK(!covers());
    d.group_count[2] = 1;
    ARMGT_CHECK(covers());

    const auto changed = [&](U pc, U value) {
        const auto saved = s.code[pc];
        s.code[pc] = value;
        const auto other = compile();
        ARMGT_CHECK(other.result && !other.overwrite);
        s.code[pc] = saved;
    };
    changed(0, Sop2(30, 6, 2, 130)); // groups overlap
    changed(1, Sop2(30, 7, 2, 131)); // Y derives from group X
    changed(5, 7u | (129u << 9) | (257u << 18)); // SAD subtracts 1
    changed(9, Compare(131, 20, 0)); // skips x == maximum
    changed(10, Sop2(27, 10, 106, 106)); // missing Y constraint
    s.code[17] = Move(2, 128); // no uniform SRT mip view for the R16F output
    ARMGT_CHECK(!compile().result);
    s.code[17] = Move(2, 22);
    table[9] = 0x1c400000;
    auto wide = compile();
    ARMGT_CHECK(wide.result && !wide.overwrite);
    table[9] = 0x1c200000;
    changed(18, Move(0, 128)); // clobber X between comparison and store
    changed(18, Move(1, 128));
    s.code.insert(s.code.end() - 3, {Compare(129, 20, 0), Sop1(36, 24, 106)});
    auto nested = compile();
    ARMGT_CHECK(nested.result && !nested.overwrite);
}

void Declines() {
    auto d = Dispatch();
    const auto reject = [&](std::initializer_list<U> code) {
        ARMGT_CHECK(!Compile(d, MetalGuestShader{code, 41}).result);
    };
    reject({});
    reject({Buffer(28), Args(0, 1, 0), End}); // undefined VGPR
    reject({Move(1, 4), Buffer(28), Args(0, 1, 0)}); // no ENDPGM
    reject({Move(1, 4), Buffer(28), Args(0, 1, 0), 0xbf820000u, End});
    reject({Move(1, 4), Buffer(28) | 0x4000u, Args(0, 1, 0), End}); // GLC
    reject({Move(1, 4), Buffer(28), Args(0, 1, 0) | 0x800000u, End}); // TFE
    reject({Move(1, 4), Buffer(28), Args(4, 1, 0), End}); // incomplete descriptor
    reject({Move(1, 4), Buffer(50), Args(0, 1, 0), End}); // atomic
    reject({Move(1, 4), 0xbf8a0000u, Buffer(28), Args(0, 1, 0), End}); // barrier
    reject({Compare(196, 2, 0), Sop1(36, 8, 106), Move(1, 4), Sop1(4, 126, 8),
            Buffer(28), Args(0, 1, 0), End}); // value undefined outside the mask
    reject({Compare(196, 2, 0), Sop1(36, 8, 106), 0xbf880001u, Sop1(4, 126, 8),
            Buffer(28), Args(0, 0, 0), End}); // escapes EXECZ region
    d.group_start[0] = 1;
    reject({Move(1, 4), Buffer(28), Args(0, 1, 0), End});
    d.group_start = {};
    d.partial_workgroup_size[1] = 1;
    reject({Move(1, 4), Buffer(28), Args(0, 1, 0), End});
}
} // namespace

int main() {
    InlineClear();
    ScalarConstants();
    LiverpoolBuffers();
    Coverage();
    RootCopy();
    ClearTexture();
    DepthMips();
    PyramidViews();
    LinearDepth();
    DepthOverwrite();
    FilterViews();
    VolumeFilter(false);
    VolumeFilter(true);
    VolumeLight();
    ColorTransform();
    VolumeSeed();
    WaveReduction();
    CubeConvolve();
    CubeFilter();
    CubeCopy();
    MipTail();
    MipTailRg16();
    WaveOverwrite();
    Declines();
}
