#include "metal_direct_compute.h"
#include "metal_direct_atlas_fixture.h"
#include "metal_direct_mesh.h"
#include "metal_direct_depth_fixture.h"
#include "metal_direct_records_fixture.h"
#include "test_check.hpp"
#include "metal_direct_wave_fixture.h"
#include "metal_direct_tail_fixture.h"
#include "metal_direct_cube_fixture.h"
#include "metal_direct_cube_filter_fixture.h"
#include "metal_direct_cube_convolve_fixture.h"
#include "metal_direct_volume_fixture.h"
#include "metal_direct_volume_light_fixture.h"
#include "metal_direct_volume_scatter_fixture.h"
#include "metal_direct_weighted_images_fixture.h"
#include "metal_direct_row_reduce_fixture.h"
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
void CheckAtlasView(std::span<const U,8> parent, const MetalGuestTexture& view, U side, U count, U cube, U level) {
    auto full = DecodeMetalGuestTexture(parent, MetalGuestTextureFormat::Rg11b10Float,
                                        MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(full && full->layers == 6 * count);
    ARMGT_CHECK(full->mips.size() == std::bit_width(side) && full->mips.front().width == side);
    ARMGT_CHECK(MetalGuestArrayBackingLayers(parent) == (side == 128 ? 1024 : 2048));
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
    for (const auto& atlas : reflection_test::atlases) {
        const U side = atlas.side, count = atlas.cubes;
        f.SkyTarget(side);
        // Keep the read-only source outside even the largest padded mip chain.
        f.primary[182] = 0x100000;
        f.output[4] |= count - 1;
        f.output[5] = (6 * count - 1) << 13;
        for (U cube : {0u, count / 2, count - 1}) {
            f.output[8] = cube;
            for (U level = 0; level < std::bit_width(side); ++level) {
                f.primary[195] = level;
                f.primary[196] = side >> level;
                const U groups = (f.primary[196] + 7) / 8;
                d.group_count = {groups, groups, 6};
                auto in = sky_bind();
                ARMGT_CHECK(in && compile());
                CheckAtlasView(std::span(f.output).first<8>(), in->textures[0], side, count, cube, level);
            }
        }
        f.output[8] = count;
        ARMGT_CHECK(!sky_bind() && !compile());
        f.output[8] = 0;
        f.output[5] -= 1u << 13;
        ARMGT_CHECK(!sky_bind() && !compile());
    }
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
    for (const auto& atlas : reflection_test::atlases) {
        const U side = atlas.side, count = atlas.cubes;
        f.SkyCopy(side);
        f.table[8] = 0x100000;
        f.table[4] |= count - 1;
        f.table[5] = (6 * count - 1) << 13;
        for (U cube : {0u, count / 2, count - 1}) {
            f.table[16] = cube;
            for (U level = 0; level < std::bit_width(side); ++level) {
                f.table[17] = f.table[19] = level;
                const U groups = std::max(1u, (side >> level) / 16);
                d.group_count = {groups, groups, 6};
                auto in = bind();
                ARMGT_CHECK(in && compile());
                CheckAtlasView(std::span(f.table).first<8>(), in->textures[0], side, count, cube, level);
            }
        }
        f.table[16] = count;
        ARMGT_CHECK(!bind() && !compile());
        f.table[16] = 0;
        f.table[5] = (side == 128 ? 1023u : 2047u) << 13; // Padding is not part of the guest view.
        invalid();
    }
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
    ARMGT_CHECK(cs.store_coverage_inputs.pure && cs.store_coverage_inputs.value_pure);
    ARMGT_CHECK(cs.store_coverage_inputs.user_data_mask == (1u << 2));
    ARMGT_CHECK(cs.store_coverage_inputs.value_user_data_mask == (1u << 2));
    const std::vector<std::pair<U, U>> expected{{1, 0}, {1, 1}};
    ARMGT_CHECK(cs.store_coverage_inputs.const_buf_dwords == expected);
    ARMGT_CHECK(cs.store_coverage_inputs.value_const_buf_dwords == expected);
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

void IndexedHullRoots() {
    using namespace armgt::metal::surface;
    using Code = std::array<U,1223>;
    // The two known 16-point surfaces have the same physical layout, but
    // the nominally equivalent camera data and V# roots do not overlap.
    const auto fixture = [](bool late) {
        Code hs{};
        hs[15]=0xc00780ff; hs[16]=late ? 422 : 410;
        hs[17]=0xc04400ff; hs[18]=late ? 420 : 408;
        hs[21]=late ? 0xc0a201dc : 0xc0a201d4;
        hs[22]=0xc0d800ff; hs[23]=late ? 292 : 280;
        hs[24]=0xc0a400ff; hs[25]=late ? 372 : 360;
        hs[27]=0xc0a600ff; hs[28]=late ? 340 : 332;
        hs[37]=0xc01d80ff; hs[38]=late ? 452 : 438;
        hs[908]=0xc04000ff; hs[909]=late ? 443 : 428;
        return hs;
    };
    for (bool late : {false,true}) {
        auto hs=fixture(late);
        const auto other=fixture(!late);
        const auto p=CommonTable::For(0x1100d,hs);
        ARMGT_CHECK(p && p->matrices==(late ? 220u : 212u) && p->pyramid==hs[23] && p->weights==hs[28]);
        ARMGT_CHECK(!CommonTable::For(0x1100d,Words(hs).first(1222)));
        ARMGT_CHECK(!CommonTable::For(0x1100c,hs));
        for (U pc : {16,18,21,23,25,28,38,909}) {
            const auto word=hs[pc];
            hs[pc]=other[pc];
            ARMGT_CHECK(!CommonTable::For(0x1100d,hs));
            hs[pc]=word;
        }
        for (U pc : {15,17,22,24,27,37,908}) {
            hs[pc]^=1;
            ARMGT_CHECK(!CommonTable::For(0x1100d,hs));
            hs[pc]^=1;
        }
        ARMGT_CHECK(p->Uniform(hs[16]) && p->Uniform(hs[18]) && p->Uniform(hs[25]+3) &&
                    p->Uniform(hs[38]) && p->Uniform(hs[909]+1));
        ARMGT_CHECK(!p->Descriptor(other[23]) && !p->Uniform(other[38]));
    }
    // Verify the two further packed layouts. A single changed V#, scalar
    // load or table offset must never be silently combined with another ABI.
    for (bool narrow22 : {true,false}) {
        const U config=narrow22 ? 0x1160b : 0x1140c;
        std::vector<U> hs(narrow22 ? 1229 : 1244);
        hs[15]=0xc00780ff; hs[16]=narrow22 ? 406 : 419;
        hs[17]=0xc04400ff; hs[18]=narrow22 ? 404 : 417;
        hs[21]=narrow22 ? 0xc0a201d4 : 0xc0a201dc;
        hs[22]=0xc0d800ff; hs[23]=narrow22 ? 284 : 288;
        hs[24]=0xc0a400ff; hs[25]=narrow22 ? 356 : 369;
        hs[27]=0xc0a600ff; hs[28]=narrow22 ? 332 : 336;
        hs[37]=0xc01d80ff; hs[38]=narrow22 ? 436 : 344;
        if (!narrow22) {hs[39]=0xc01f80ff;hs[40]=448;}
        const U late=narrow22 ? 914 : 929;
        hs[late]=0xc04000ff; hs[late+1]=narrow22 ? 427 : 440;
        const auto table=CommonTable::For(config,hs);
        ARMGT_CHECK(table && table->weights==hs[28] && table->pyramid==hs[23] &&
                    table->matrices==(narrow22 ? 212u : 220u));
        for (U i=0;i<Input::draw-Input::common;++i)
            ARMGT_CHECK(!(table->Uniform(i) && table->Descriptor(i)));
        for (auto& word : hs) if (word) {
            word^=1;
            ARMGT_CHECK(!CommonTable::For(config,hs));
            word^=1;
        }
    }
    {
        std::array<U,1267> hs{};
        hs[12]=0xc00780ff;hs[13]=410;hs[14]=0xc04400ff;hs[15]=408;
        hs[17]=0xc0a201d4;hs[18]=0xc0dc00ff;hs[19]=284;
        hs[20]=0xc0a400ff;hs[21]=360;hs[23]=0xc0a600ff;hs[24]=332;
        hs[36]=0xc01980ff;hs[37]=440;hs[952]=0xc04000ff;hs[953]=431;
        auto profile=CommonTable::For(0x1140a,hs);
        ARMGT_CHECK(profile && profile->weights==332 && profile->matrices==212 && profile->pyramid==284);
        for (auto& word:hs) if (word) {
            word^=1;
            ARMGT_CHECK(!CommonTable::For(0x1140a,hs));
            word^=1;
        }
    }
    // The eight-point form reads one complete transform with a scalar
    // x16 buffer load. No different table may be substituted.
    {
        constexpr U cfg=0x1080f;
        std::array<U,1276> hs{};
        hs[14]=0xc08c01fc; hs[105]=0xc0d800ff; hs[106]=320; hs[127]=0xc1080170;
        hs[155]=0xc0dc01cc; hs[156]=0xc00300ff; hs[157]=354; hs[513]=0xc0a601b8;
        hs[514]=0xc0e00180; hs[559]=0xc04100ff; hs[560]=341; hs[561]=0xc0a40188;
        hs[572]=0xc00300ff; hs[573]=328; hs[590]=0xc3104d00; hs[961]=0xc04000ff; hs[962]=345;
        const auto p=CommonTable::For(cfg,hs);
        ARMGT_CHECK(p && p->weights==252 && p->matrices==184 && p->pyramid==204);
        ARMGT_CHECK(!p->Uniform(184) && p->Uniform(328) && p->Uniform(354) && !p->Uniform(355));
        for(auto& word:hs) if (word) {
            word^=1; ARMGT_CHECK(!CommonTable::For(cfg,hs)); word^=1;
        }
        Input input;
        ARMGT_CHECK(!input.Plan(37,8,1,16,cfg,29,hs) && input.Plan(37,8,2,16,cfg,29,hs));
        auto& d=input.words;
        std::fill_n(d.begin()+d[Input::Ranges],16,2<<16);
        d.back()=36;
        ARMGT_CHECK(input.Valid(cfg,hs));
        d[Input::MatrixCount]=1;
        ARMGT_CHECK(!input.Valid(cfg,hs));
    }
    // These two hulls load the fifth column instead of the fourth.
    // They must not be mistaken for the wide-output or ordinary compact ABI.
    for (U cfg : {0x1120du,0x1160bu}) {
        using M=armgt::direct::IndexedMesh;
        std::array<U,1229> hs{};
        hs[4]=0xc0880314; hs[15]=0xc00780ff; hs[16]=390;
        hs[17]=0xc04400ff; hs[18]=388; hs[21]=0xc0a201d4;
        hs[22]=0xc0d800ff; hs[23]=264; hs[24]=0xc0a400ff; hs[25]=340;
        hs[27]=0xc0a600ff; hs[28]=312; hs[33]=0xb00e02c0;
        hs[37]=0xc01d80ff; hs[38]=420; hs[567]=0xc0900310;
        hs[914]=0xc04000ff; hs[915]=411;
        std::array<U,979> ds{0,0,0x087602f2,0xc2048506,0xc2040503,0xc2030501};
        auto m=M::ForHull(cfg,hs);
        auto table=CommonTable::For(cfg,hs);
        ARMGT_CHECK(m && m->row_bytes==176 && m->Paired(hs,ds,0x32c0313));
        ARMGT_CHECK(table && table->weights==312 && table->matrices==212 && table->pyramid==264);
        ARMGT_CHECK(!M::TailTangent(0x1140c,hs) && !m->Paired(hs,ds,0x32c031a));
        for (auto& word:hs) if (word) {
            word^=1;
            ARMGT_CHECK(!M::TailTangent(cfg,hs) && !CommonTable::For(cfg,hs));
            word^=1;
        }
        for (auto& word:ds) if (word) {
            word^=1;
            ARMGT_CHECK(!m->Paired(hs,ds,0x32c0313));
            word^=1;
        }
    }
    // Distinguish 1,257-word fifth-column hulls by their lane and
    // descriptor reads, not their size.
    struct Wide { U cfg,n,lane,weights,matrices,pyramid,frame,surface,scale,flags,aux; };
    constexpr Wide wide[]={
        {0x1140a,1264,17,332,212,284,361,409,432,441,0},
        {0x11809,1270,21,336,220,288,369,417,440,448,0},
        {0x1120a,1256,13,316,212,268,344,392,415,423,248},
        {0x1120a,1257,13,344,212,284,372,420,443,453,264},
        {0x1120a,1257,23,312,212,264,340,388,411,420,0},
        {0x1140a,1257,23,340,212,284,368,416,439,449,0},
        {0x11609,1257,23,312,212,264,340,388,411,420,0}
    };
    for (auto x:wide) {
        std::vector<U> hs(x.n);
        const auto load=[&](U pc,U op,U off){hs[pc]=op;hs[pc+1]=off;};
        hs[4]=0xc0880314;
        hs[13]=0xd2900000|x.lane;
        load(11,0xc08c00ff,x.weights);
        load(129,0xc09000ff,x.frame);
        load(223,0xc0dc00ff,x.pyramid);
        load(225,0xc00300ff,x.flags);
        if (x.lane==17) {
            load(227,0xc00380ff,411); load(231,0xc01980ff,336); hs[615]=0xc0a201d4;
            load(652,0xc04100ff,409); load(1003,0xc04000ff,432);
        } else if (x.lane==21) {
            load(227,0xc07100ff,417); load(618,0xc00380ff,419); hs[620]=0xc0a201dc;
            load(654,0xc00100ff,344); load(955,0xc04000ff,440);
        } else {
            const bool aux=x.aux!=0;
            load(227,0xc01980ff,x.surface+2);
            hs[aux ? 642 : 613]=0xc0a201d4;
            load(aux ? 644 : 648,0xc04100ff,x.surface);
            if(x.aux==248) hs[647]=0xc0a601f8;
            if(x.aux==264) load(647,0xc0a600ff,264);
            load(x.n-315,0xc04000ff,x.scale);
        }
        auto p=CommonTable::For(x.cfg,hs);
        ARMGT_CHECK(p && p->weights==x.weights && p->matrices==x.matrices &&
                    p->pyramid==x.pyramid && p->auxiliary==x.aux);
        ARMGT_CHECK(p->Uniform(x.surface+2) && p->Uniform(x.frame) && p->Uniform(x.flags));
        ARMGT_CHECK(p->Descriptor(x.weights) && p->Descriptor(x.matrices) && p->Descriptor(x.pyramid));
        for (U i=0; i<4; ++i) ARMGT_CHECK(p->Descriptor(x.aux+i)==bool(x.aux));
        for (auto [start, count]:p->uniforms) {
            ARMGT_CHECK(start+count<=Input::draw-Input::common);
            for (U i=0;i<count;++i) ARMGT_CHECK(!p->Descriptor(start+i));
        }
        for (auto& word:hs) if (word) {
            word^=1;
            ARMGT_CHECK(!CommonTable::For(x.cfg,hs));
            word^=1;
        }
    }
    {
        std::array<U,1229> hs{};
        hs[4] = 0xc0880310;
        using Mesh = armgt::direct::IndexedMesh;
        ARMGT_CHECK(Mesh::LocalZW(0x11a09,hs) && !Mesh::TailTangent(0x11a09,hs));
        ARMGT_CHECK(!Mesh::LocalZW(0x11e08,hs) && !Mesh::LocalZW(0x11a09,{}));
        hs[4] = 0xc0880314;
        ARMGT_CHECK(!Mesh::LocalZW(0x11a09,hs));
    }
    // Same slot count, but different V# and scalar roots. Accept only
    // complete observed tables, not arbitrary in-bounds permutations.
    struct Case { U cfg,n,weights,pyramid,frame,surface,scale,flags; };
    constexpr Case cases[]={
        {0x1100d,1223,340,284,364,412,435,445},
        {0x1100d,1223,344,288,376,424,447,457},
        {0x1120d,1223,332,284,360,408,431,440},
        {0x1140c,1223,344,288,376,424,447,457},
        {0x1140c,1229,332,284,360,408,431,440},
        {0x1140c,1229,336,288,368,416,439,448},
        {0x1160b,1229,332,284,360,408,431,440},
        {0x8021120d,1229,340,284,368,416,439,449},
        {0xbe81130d,1229,344,284,372,420,443,453},
        {0x8021140c,1229,332,284,360,408,431,440},
        {0x11a09,1229,336,288,368,416,439,448},
        {0x11c09,1223,332,284,360,408,431,440},
        {0x11e08,1229,332,284,360,408,431,440},
        {0x1100d,1223,312,264,340,388,411,420},
        {0x1120d,1223,340,284,368,416,439,449},
        {0x1120d,1229,332,284,356,404,427,436},
        {0x1120d,1229,332,284,360,408,431,440},
        {0x1120d,1229,332,284,360,408,431,441},
        {0x1120d,1229,332,284,364,412,435,446},
        {0x1120d,1229,340,284,368,416,439,449},
        {0x1130d,1229,344,284,372,420,443,453},
        {0x1140c,1223,340,284,368,416,439,449},
        {0x1140c,1229,340,284,368,416,439,449},
        {0xbf31140c,1229,344,288,376,424,447,457},
        {0xc001140c,1229,340,284,368,416,439,451},
        {0x1160b,1223,332,284,360,408,431,440}
    };
    for (auto c:cases) {
        const auto src=fixture(false);
        std::vector<U> hs(src.begin(),src.end()); hs.resize(c.n);
        hs[16]=c.surface+2; hs[18]=c.surface;
        hs[23]=c.pyramid; hs[25]=c.frame; hs[28]=c.weights; hs[38]=c.flags;
        hs[908]=hs[909]=0;
        hs[c.n-315]=0xc04000ff; hs[c.n-314]=c.scale;
        auto p=CommonTable::For(c.cfg,hs);
        ARMGT_CHECK(p && p->weights==c.weights && p->matrices==212 && p->pyramid==c.pyramid);
        ARMGT_CHECK(p->Uniform(c.scale+1) && p->Uniform(c.surface+2) && p->Uniform(c.flags));
        for (auto [start,count]:p->uniforms)
            ARMGT_CHECK(start+count<=Input::draw-Input::common);
        if (c.cfg==0xbf31140c || c.cfg==0xc001140c)
            ARMGT_CHECK(!CommonTable::For(c.cfg,{}) && !CommonTable::For(0x1140c,hs));
        for(auto& word:hs) if(word) {
            // These two observed flag slots differ by exactly the low bit.
            const bool adjacent=&word==&hs[38] && c.cfg==0x1120d && c.n==1229 && (c.flags&~1u)==440;
            word^=1;
            auto other=CommonTable::For(c.cfg,hs);
            ARMGT_CHECK(bool(other)==adjacent);
            if (other) ARMGT_CHECK(other->Uniform(word) && !other->Uniform(c.flags));
            word^=1;
            word^=2;
            ARMGT_CHECK(!CommonTable::For(c.cfg,hs));
            word^=2;
        }
    }
    for (auto cfg : {Layout::config,0x1100du,0x1120du,0x1130du,0x1140cu,0x4001140cu,0x1160au,0x11809u}) {
        auto p=cfg==0x1100d ? CommonTable::For(cfg,fixture(false)) : CommonTable::For(cfg,{});
        ARMGT_CHECK(p);
        U descriptors=0;
        for (U i=0; i<Input::draw-Input::common; ++i) {
            if (!p->Descriptor(i)) continue;
            ARMGT_CHECK(!p->Uniform(i));
            ++descriptors;
        }
        ARMGT_CHECK(descriptors==20);
        for (auto [start,n] : p->uniforms)
            ARMGT_CHECK(start+n<=Input::draw-Input::common);
    }
}

void IndexedMeshInputs() {
    using namespace armgt::metal::surface;
    Input data;
    for (U config : {0x1100du,0x1120du,0x1130du,0x1140au,0x1140cu,0x4001140cu,0x1160au,0x1160bu,0x11809u}) {
        const auto mesh = Mesh::Find(config).value();
        ARMGT_CHECK(!data.Plan(32,4,1,2,config));
        ARMGT_CHECK(!data.Plan(32,4,1,2,config,65537));
        ARMGT_CHECK(data.Plan(32,4,1,2,config,3));
        auto& d=data.words;
        ARMGT_CHECK(d[Input::Attributes] - d[Input::Positions] == 32 * (mesh.local_stride / 4));
        ARMGT_CHECK(d[Input::Ranges] - d[Input::Attributes] == 3 * Input::mesh_attribute_words);
        d[d[Input::Ranges]] = d[d[Input::Ranges]+1] = 1u << 16;
        d[d[Input::Weights]+18] = mesh.points - 1;
        d.back() = 31;
        ARMGT_CHECK(data.Valid(config) && !data.Valid() && !data.Valid(config ^ 1));
        for (U field : {U(Input::Positions), U(Input::Attributes), U(Input::Ranges),
                        U(Input::Weights), U(Input::Matrices), U(Input::Indices),
                        U(Input::AttributeCount), U(Input::VertexCount), U(Input::PatchCount),
                        d[Input::Weights]+18, d[Input::Ranges]+1, U(d.size()-1)}) {
            ++d[field];
            ARMGT_CHECK(!data.Valid(config));
            --d[field];
        }
        ARMGT_CHECK(data.Valid(config));
        ARMGT_CHECK(!MeshLocal(mesh, {}, {}, {}));
        U pc=0;
        ARMGT_CHECK(MeshHull(mesh).Build({}, {}, pc).empty());
    }
    // A fifth column is present only on the matching hull. Do not reuse a
    // packed attribute buffer when alternating variants on the same draw.
    for (U cfg : {0x1120au,0x1140au,0x11809u}) {
        std::vector<U> hs(cfg==0x11809 ? 1270 : 1257);
        hs[4]=0xc0880314;
        hs[13]=cfg==0x11809 ? 0xd2900015 : 0xd2900017;
        ARMGT_CHECK(data.Plan(32,4,1,2,cfg,3,hs));
        auto& d=data.words;
        ARMGT_CHECK(d[Input::Ranges]-d[Input::Attributes]==18);
        d[d[Input::Ranges]]=d[d[Input::Ranges]+1]=1u<<16;
        d.back()=31;
        ARMGT_CHECK(data.Valid(cfg,hs) && !data.Valid(cfg));
        hs[13]^=1;
        ARMGT_CHECK(!data.Valid(cfg,hs) && !data.Plan(32,4,1,2,cfg,3,hs));
        hs[13]^=1;
        ARMGT_CHECK(data.Valid(cfg,hs));
        --d[Input::Ranges];
        ARMGT_CHECK(!data.Valid(cfg,hs));
        if (cfg!=0x1120a) {
            ARMGT_CHECK(data.Plan(32,4,1,2,cfg,3));
            d[d[Input::Ranges]]=d[d[Input::Ranges]+1]=1u<<16;
            ARMGT_CHECK(d[Input::Ranges]-d[Input::Attributes]==15 && data.Valid(cfg) && !data.Valid(cfg,hs));
        }
    }
}

void IndexedDepthSampler() {
    using armgt::metal::surface::DepthSampler;
    const std::array setters{Sop1(3,32,255), 0x8036u, Sop1(3,35,128), Sop2(36,33,140,140), Sop2(30,34,133,152)};
    const auto prove = [](const auto& code, DepthSampler& sampler) {
        for (U pc=0; pc<code.size();) {
            auto op=direct::Decode(code,pc);
            ARMGT_CHECK(op);
            sampler.Observe(*op);
            pc+=op->words;
        }
    };
    for (U tex : {48u,56u}) {
        const std::array image{0xf0904100u, 8u<<21 | (tex/4)<<16 | 4u<<8 | 4u};
        auto tap = direct::Decode(image, 0);
        ARMGT_CHECK(tap);
        DepthSampler state;
        prove(setters, state);
        ARMGT_CHECK(state.Consume(*tap, tex));
        ARMGT_CHECK(!state.Consume(*tap, tex));
        prove(setters, state);
        ARMGT_CHECK(!state.Consume(*tap, tex == 48 ? 56 : 48));
        for (U reg=32; reg<=35; ++reg) {
            prove(setters, state);
            prove(std::array{Sop1(3,reg,129)}, state);
            ARMGT_CHECK(!state.Consume(*tap, tex));
        }
        for (U idx=1; idx<setters.size(); ++idx) {
            auto other=setters;
            other[idx]^=1;
            prove(other, state);
            ARMGT_CHECK(!state.Consume(*tap, tex));
        }
        for (U flag : {1u,1u<<14,1u<<25}) {
            auto other=image;
            other[0]^=flag;
            auto op=direct::Decode(other,0);
            prove(setters, state);
            ARMGT_CHECK(!op || !state.Consume(*op, tex));
        }
    }
}

void IndexedSurface() {
    using namespace armgt::metal::surface;
    Input data;
    ARMGT_CHECK(!data.Plan(1,1,1,0) && !data.Plan(65537,1,1,1) && !data.Plan(26,~0u,2,2));
    ARMGT_CHECK(data.Plan(26,12,2,2));
    auto& d = data.words;
    ARMGT_CHECK(!data.Valid()); // zero-length neighborhood would underflow the guest loop
    const auto ranges = d[Input::Ranges], weights = d[Input::Weights], indices = d[Input::Indices];
    d[ranges] = 1u << 16;
    d[ranges+1] = (2u << 16) | 4u;
    d[weights+11*6] = 17;
    d[indices+35] = 25;
    ARMGT_CHECK(data.Valid());
    ++d[weights+11*6];
    ARMGT_CHECK(!data.Valid()); // an adjacent patch is not part of this LS gather
    --d[weights+11*6];
    ++d[indices+35];
    ARMGT_CHECK(!data.Valid());
    --d[indices+35];
    ++d[ranges+1];
    ARMGT_CHECK(!data.Valid());
    --d[ranges+1];
    ARMGT_CHECK(data.Valid());
    Input shared;
    std::vector<U> slab(d.size()+8,~0u);
    ARMGT_CHECK(!shared.Plan(26,12,2,2,Layout::config,0,{},[&](auto n) { return std::span(slab).first(n-1); }));
    ARMGT_CHECK(shared.Plan(26,12,2,2,Layout::config,0,{},[&](auto n) { return std::span(slab).subspan(4,n); }));
    ARMGT_CHECK(shared.owned.empty() && shared.words.data()==slab.data()+4 && shared.words.back()==0);
    ARMGT_CHECK(slab[3]==~0u && slab[4+d.size()]==~0u);
    std::ranges::copy(d,shared.words.begin());
    ARMGT_CHECK(shared.Valid());
    d = d.first(d.size()-1);
    ARMGT_CHECK(!data.Valid());

    std::array ls{Sop1(3,107,255),9u,Sop1(33,0,0),0x34020284u,Move(7,256),
                  Sop2(36,124,129,144),0xd9380100u,0x00060401u,End};
    std::array fetch{0xc0820300u, Wait | 127u, 0xe0082000u, 0x80010400u, Wait, Sop1(32,0,0)};
    const std::array controls{0x2006f3acu};
    ARMGT_CHECK(IndexedLocal(ls,fetch,controls));
    fetch[3] ^= 1;
    ARMGT_CHECK(!IndexedLocal(ls,fetch,controls));
    fetch[3] ^= 1;
    ls[4] = Move(7,257);
    ARMGT_CHECK(!IndexedLocal(ls,fetch,controls));
    U pc{};
    ARMGT_CHECK(Hull{}.Build(ls,pc).empty());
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

void StructuredRecords() {
    record_test::Fixture f;
    auto& d=f.dispatch;
    auto& table=f.table;
    auto& aux=f.aux;
    auto& readable=f.readable;
    const auto& shader=f.guest;
    const MetalShaderInputReader read = [&](auto a,auto b) { return f.Read(a,b); };
    Compile c(d, shader, read, true);
    ARMGT_CHECK(c.result && !c.overwrite && !c.result->store_coverage);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto& stage = c.result->stage;
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, c.msl.resources, c.error);
    };
    const auto matches = [&] { return stage.program.matches_specialization(memory, Program(d)); };
    ARMGT_CHECK(matches());
    aux[21] += 128;
    table[4] += 256;
    const auto in = bind();
    ARMGT_CHECK(in && in->guest_buffers.size() == 3 && matches());
    ARMGT_CHECK(in->guest_buffers[0].address == table[0] && in->guest_buffers[0].byte_size == 768);
    ARMGT_CHECK(in->guest_buffers[1].address == aux[21] && in->guest_buffers[1].byte_size == 512);
    ARMGT_CHECK(in->guest_buffers[2].address == table[4] && in->guest_buffers[2].byte_size == 1280);
    ARMGT_CHECK(!in->guest_buffer_writable[0] && !in->guest_buffer_writable[1] && in->guest_buffer_writable[2]);
    const auto invalid = [&](U& word, U value) {
        const auto old = word;
        word = value;
        ARMGT_CHECK(!matches() && !bind() && !Compile(d, shader, read, true).result);
        word = old;
    };
    invalid(table[1], 8u << 16);    // load crosses the end of one record
    invalid(table[5], 16u << 16);   // final store would cross a record
    invalid(aux[22], 0);
    // The aligned SGPR tuple can originate at an odd word of the SMRD
    // table. Its V# padding still isn't part of the address.
    aux[22] |= 0xa500u;
    ARMGT_CHECK(matches() && Compile(d, shader, read, true).result && !Compile(d, shader, read, false).result);
    const auto padded = bind();
    ARMGT_CHECK(padded && padded->guest_buffers[1].address == aux[21] && padded->guest_buffers[1].byte_size == 512);
    invalid(table[4], aux[21]); // padding cannot hide an alias
    aux[22] = 8u << 16;
    invalid(aux[22], (8u << 16) | (1u << 31));
    invalid(table[4], aux[21]);
    invalid(table[4], d.user_data[0] + 84);
    invalid(table[4], d.user_data[2] + 16);
    invalid(d.user_data[1], 0x100);
    invalid(d.user_data[3], 0x100);
    aux[22] = 12u << 16; // valid new layout, not the cached specialization
    ARMGT_CHECK(!matches() && !bind() && Compile(d, shader, read, true).result);
    aux[22] = 8u << 16;
    readable = false;
    ARMGT_CHECK(!matches() && !bind() && !Compile(d, shader, read, true).result);
    readable = true;
    for (auto [pc, value] : std::array<std::pair<U, U>, 6>{{
        {1, Load(2, 12, 0, 29)}, {3, Buffer(13) | 2u}, {3, Buffer(13, 1)},
        {4, Args(4, 255, 0)}, {10, Buffer(30) | 8u}, {11, Args(8, 253, 0)}}}) {
        auto bad = shader;
        bad.code[pc] = value;
        ARMGT_CHECK(!Compile(d, bad, read, true).result);
    }
    ARMGT_CHECK(matches() && bind());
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
    ARMGT_CHECK(!kernel.overwrite); // repeated local IDs do not cover the grid
    {
        // Four stores at 2*globalID + {0,1}², then one at globalID.
        auto grid = d;
        grid.group_count = {8, 8, 1};
        auto tiled = s;
        tiled.code.resize(7);
        tiled.code.insert(tiled.code.begin(), {
            Sop2(30, 106, 2, 132), 0xd2860010, 0x01a90500,
            Sop2(30, 106, 3, 132), 0xd2860011, 0x01a90501});
        tiled.code.insert(tiled.code.end(), {
            cvt(2, 0), cvt(3, 1), Wait, 0xf09c0f00u, 0xc40402u, Wait,
            0xf0200f00u, 0x410u,
            0x44242081u, Move(19, 273), 0xf0200f00u, 0x412u,
            Move(20, 272), 0x442a2281u, 0xf0200f00u, 0x414u,
            Move(19, 277), 0xf0200f00u, 0x412u,
            0x2c2c2081u, 0x2c2e2281u, 0xf0200f00u, 0x20416u, End});
        const auto proof = [&] { return Compile(grid, tiled, read, false, {.filtered_mips = true}).overwrite; };
        auto result = proof();
        ARMGT_CHECK(result && result->coverage.descriptor_binding == 16 && result->additional.size() == 1);
        const auto& small = result->additional.front().second;
        ARMGT_CHECK(small.descriptor_binding == 18 && small.Covers(grid, {64, 64, 1}, {}, {}));
        ARMGT_CHECK(result->coverage.Covers(grid, {128, 128, 1}, {}, {}));
        ARMGT_CHECK(!result->coverage.Covers(grid, {128, 129, 1}, {}, {}));
        ARMGT_CHECK(!small.Covers(grid, {65, 64, 1}, {}, {}));
        tiled.code[tiled.code.size() - 4] ^= 3; // shift Y by two, not one
        result = proof();
        ARMGT_CHECK(result && result->additional.empty());
        tiled.code[0] = Sop2(30, 106, 3, 132); // duplicate Y for X
        ARMGT_CHECK(!proof());
        tiled.code[0] = Sop2(30, 106, 2, 132);
        tiled.code[tiled.code.size() - 8] = Move(19, 273); // omit the odd/odd quadrant
        ARMGT_CHECK(!proof());
    }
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

void RowReduce() {
    rows_test::Fixture f;
    const auto read=[&](auto a,auto b){return f.Read(a,b);};
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile=[&](bool enable=true) {
        return CompileMetalDirectCompute(f.dispatch,f.guest,msl,error,read,false,{.wave_reduction=enable},&proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    auto program=compile();
    ARMGT_CHECK(program && proof && program->stage.images.size()==2);
    const auto& stage=program->stage;
    const auto resources=msl.resources;
    auto graphics=Program(f.dispatch);
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map,read};
    const auto bind=[&]{return PrepareMetalShaderStageInputs(mem,graphics,stage,{},resources,error);};
    auto in=bind();
    ARMGT_CHECK(in && in->textures.size()==2 && stage.program.matches_specialization(mem,graphics));
    ARMGT_CHECK(in->textures[0].mips[0].width==16 && in->textures[1].mips[0].width==480);
    ARMGT_CHECK(in->flat_words[31]==15 && proof->coverage.Covers(f.dispatch,{16,16,1},in->flat_words,in->aux));
    ARMGT_CHECK(proof->matches_grid && proof->matches_grid(f.dispatch));
    auto changed=f.dispatch;
    ++changed.group_count[0];
    ARMGT_CHECK(!proof->matches_grid(changed));
    changed=f.dispatch;
    ++changed.group_start[1];
    ARMGT_CHECK(!proof->matches_grid(changed));
    changed=f.dispatch;
    changed.indirect_args_address=0xb000;
    ARMGT_CHECK(!proof->matches_grid(changed));
    auto small=f.dispatch;
    --small.group_count[1];
    ARMGT_CHECK(!proof->coverage.Covers(small,{16,16,1},in->flat_words,in->aux));
    f.blocked=true;
    ARMGT_CHECK(!bind() && !stage.program.matches_specialization(mem,graphics));
    f.blocked=false;
    for (float value : {0.f,1.f,2.f,29.f,29.5f,31.f,64.f,65536.f,-1.f}) {
        f.scale[0]=std::bit_cast<U>(value);
        ARMGT_CHECK(!compile() && !proof && !bind() && !stage.program.matches_specialization(mem,graphics));
    }
    f.scale[0]=std::bit_cast<U>(30.f);
    auto dst=f.root[0];
    f.root[0]=f.dispatch.user_data[0];
    ARMGT_CHECK(!compile() && !bind());
    f.root[0]=dst;
    for (U i : {1u,2u,3u,5u,6u,7u,8u,9u,10u,11u,12u}) {
        f.dispatch.user_data[i]^=(i==1 ? 0x100000u : 1u);
        ARMGT_CHECK(!compile() && !proof);
        f.dispatch.user_data[i]^=(i==1 ? 0x100000u : 1u);
    }
    for (U i=2;i<f.guest.code.size();++i) {
        f.guest.code[i]^=1;
        ARMGT_CHECK(!compile() && !proof);
        f.guest.code[i]^=1;
    }
    ARMGT_CHECK(compile() && proof);
}

void WeightedImages(weighted_test::Shape shape, bool resized) {
    weighted_test::Fixture f(shape,resized);
    const auto read=[&](auto a,auto b){return f.Read(a,b);};
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto compile=[&](bool enable=true) {
        return CompileMetalDirectCompute(f.dispatch,f.guest,msl,error,read,false,{.sky=enable},&proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    auto program=compile();
    ARMGT_CHECK(program && proof && program->stage.images.size()==3);
    const auto& stage=program->stage;
    const auto resources=msl.resources;
    auto graphics=Program(f.dispatch);
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map,read};
    const auto bind=[&]{return PrepareMetalShaderStageInputs(mem,graphics,stage,{},resources,error);};
    auto in=bind();
    ARMGT_CHECK(in && in->textures.size()==3 && stage.program.matches_specialization(mem,graphics));
    ARMGT_CHECK(in->textures[0].mips[0].width==f.w && in->textures[1].mips[0].width==f.iw);
    ARMGT_CHECK(proof->coverage.Covers(f.dispatch,{f.w,f.h,f.d},in->flat_words,in->aux));
    auto small=f.dispatch;
    --small.group_count[0];
    ARMGT_CHECK(!proof->coverage.Covers(small,{f.w,f.h,f.d},in->flat_words,in->aux));
    f.words[20]=std::bit_cast<U>(.5f);
    ARMGT_CHECK(bind() && stage.program.matches_specialization(mem,graphics));
    f.words[21]=0;
    ARMGT_CHECK(!bind() && !stage.program.matches_specialization(mem,graphics));
    program=compile();
    ARMGT_CHECK(program && program->stage.images.size()==2);
    f.words[21]=std::bit_cast<U>(.75f);
    f.blocked=0x30020;
    ARMGT_CHECK(!compile());
    f.blocked=0;
    const auto dst=f.out;
    f.out[0]=f.in[0];
    ARMGT_CHECK(!compile());
    f.out=dst;
    f.words[1]=std::bit_cast<U>(float(f.w+1));
    ARMGT_CHECK(!compile());
    f.words[1]=std::bit_cast<U>(float(f.w));
    for (U i=2;i<f.guest.code.size();++i) {
        f.guest.code[i]^=1;
        ARMGT_CHECK(!compile() && !proof);
        f.guest.code[i]^=1;
    }
    ARMGT_CHECK(compile());
}

void VolumeScatter(bool half) {
    scatter_test::Fixture f(half);
    const auto read = [&](auto a, auto b) { return f.Read(a, b); };
    MetalTessellationMslStage msl{};
    std::string error;
    std::optional<MetalDirectComputeOverwrite> proof;
    const auto compile = [&](bool enable = true) {
        return CompileMetalDirectCompute(f.dispatch, f.guest, msl, error, read, false, {.volume_light = enable}, &proof);
    };
    ARMGT_CHECK(!compile(false) && !proof);
    const auto result = compile();
    ARMGT_CHECK(result && error.empty() && !result->store_coverage);
    const auto& stage = result->stage;
    ARMGT_CHECK(stage.program.spirv.empty() && !stage.bind_shadgt_aux_data && stage.images.size() == 6);
    GuestMemoryMap map;
    MetalShaderInputMemory mem{map, read};
    const auto program = Program(f.dispatch);
    const auto resources = msl.resources;
    const auto bind = [&] { return PrepareMetalShaderStageInputs(mem, program, stage, {}, resources, error); };
    const auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->textures.size() == 6 && stage.program.matches_specialization(mem, program));
    ARMGT_CHECK(proof && proof->additional.size() == 1);
    const std::array<U,3> extent{f.words[100], f.words[101], f.words[102]};
    for (U j=0; j<6; ++j) {
        const auto& t = inputs->textures[j];
        ARMGT_CHECK(stage.images[j].writable == (j < 2));
        ARMGT_CHECK(t.address == std::uint64_t(j<2 ? f.out[8*j] : f.in[8*(j-1)]) << 8);
        if (j<2) {
            ARMGT_CHECK(t.type == MetalGuestTextureType::Texture3D && t.repack_11_11_10);
            const auto& check = j ? proof->additional.front().second : proof->coverage;
            ARMGT_CHECK(check.descriptor_binding == 16+j && check.dimensions == 3);
            ARMGT_CHECK(check.Covers(f.dispatch, extent, inputs->flat_words, inputs->aux));
            for (U axis=0; axis<3; ++axis) {
                auto d=f.dispatch;
                --d.group_count[axis];
                ARMGT_CHECK(!check.Covers(d, extent, inputs->flat_words, inputs->aux));
                auto flat=inputs->flat_words;
                --flat[116+axis];
                ARMGT_CHECK(!check.Covers(f.dispatch,extent,flat,inputs->aux));
            }
        } else if (j<4) {
            ARMGT_CHECK(t.type == MetalGuestTextureType::Texture2DArray && t.layers == 6 && t.mips.size() == 2);
        } else ARMGT_CHECK(t.type == MetalGuestTextureType::Texture2D && t.mips.size() == 1);
    }
    for (U pc : {0,2,3,4,5,6,7,8,10,11,13,14,15,16,18,19,20,21,22,25,32,34,37,42,43,131,225,
                 233,234,238,249,260,265,302,304,305,306,315,316,324,326,328,329,338,339,348,350,
                 352,354,382,383,392,393,401,403,413,423,424,431,432,440,441,442,443,444,445,
                 446,447,449,450,455,468,471,474,548,554,560,591,592,593,594,606,610,622,623,
                 624,625,626,627,628,629}) {
        f.guest.code[pc] ^= 1;
        ARMGT_CHECK(!compile() && !proof && msl.resources.empty() && msl.shader.source.empty());
        f.guest.code[pc] ^= 1;
    }
    // An omitted predicate is not the previous VCC value. A divergent
    // condition must not guard the 64-lane vote in the ramp sample.
    for (U pc : {122,124,217,301,421,452,467,545}) {
        const auto original = f.guest.code;
        f.guest.code[pc]=Move(23,128);
        if (pc==122 || pc==124 || pc==421 || pc==452) f.guest.code[pc+1]=Move(23,128);
        ARMGT_CHECK(!compile() && !proof);
        f.guest.code=original;
    }
    for (U i : {26,453}) {
        f.guest.code[i] ^= 0x100u;
        ARMGT_CHECK(!compile() && !proof);
        f.guest.code[i] ^= 0x100u;
    }
    for (U word : {Move(8,128),Move(9,256),Move(10,257),Move(1,285),Move(1,22)}) {
        std::swap(word,f.guest.code[58]);
        ARMGT_CHECK(!compile());
        std::swap(word,f.guest.code[58]);
    }
    for (U axis=0; axis<3; ++axis) {
        f.dispatch.group_start[axis] = 1;
        ARMGT_CHECK(!compile());
        f.dispatch.group_start[axis] = 0;
        --f.dispatch.group_count[axis];
        ARMGT_CHECK(!compile());
        ++f.dispatch.group_count[axis];
    }
    for (U i : {1,2,3,4,5,6,7,8,9,10,11}) {
        f.dispatch.user_data[i] ^= 0x1000;
        ARMGT_CHECK(!compile() && !stage.program.matches_specialization(mem, Program(f.dispatch)));
        f.dispatch.user_data[i] ^= 0x1000;
    }
    const auto reject = [&] {
        ARMGT_CHECK(!stage.program.matches_specialization(mem, program) && !bind() && !compile() && !proof);
    };
    for (U addr : {0x20000u, 0x30000u, 0x40000u}) {
        f.blocked=addr;
        reject();
        f.blocked=0;
    }
    const auto stale = [&](U& word,U value) {
        std::swap(word,value);
        reject();
        std::swap(word,value);
    };
    for (U i : {100,101,102}) stale(f.words[i], f.words[i]-1);
    for (U i : {0,8,16,24,32}) stale(f.out[8], f.in[i]);
    for (U i : {2,3,10,11}) stale(f.out[i], f.out[i]^1);
    stale(f.out[0],f.out[8]);
    for (U i : {3,11,19,27,35}) stale(f.in[i],f.in[i]^1);
    f.in[3]=0x94800000u;
    f.words[76]=0;
    ARMGT_CHECK(bind() && compile() && proof);

    f.ShadowVolume(true);
    ARMGT_CHECK(!stage.program.matches_specialization(mem,program) && !bind());
    const auto active = compile();
    ARMGT_CHECK(active && active->stage.images.size()==7);
    ARMGT_CHECK(active->stage.images[5].format==MetalGuestTextureFormat::R8Unorm);
    ARMGT_CHECK(active->stage.images[6].type==MetalGuestTextureType::Texture3D);
    ARMGT_CHECK(active->stage.program.matches_specialization(mem,program));
    stale(f.in[4],f.in[4]-1u);
    stale(f.in[2],f.in[2]-1u);
    stale(f.in[35],0x94800249u);
    stale(f.out[0],f.in[0]);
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

void TriangleBins() {
    auto d = Dispatch(5);
    d.pgm_rsrc1 = 0x2c00c6;
    d.pgm_rsrc2 = 0x8a;
    d.user_data = {0x40000, 0, 0x80000, 0, 0x4000000};
    d.group_count = {48, 1, 1};
    d.workgroup_size = {64, 1, 1};
    MetalGuestShader shader{};
    auto& w = shader.code;
    // Assemble both SRTs and all the buffer roles, not a saved shader.
    w = {Sop1(3,107,255),0,Load(4,8,0,0),Load(3,24,0,16),Load(2,32,0,24),
         Load(4,36,2,16),Wait};
    for (U reg : {8,12,16,20,44}) w.insert(w.end(),{Buffer(30),Args(reg,1,0)});
    for (U reg : {24,28,32,48}) w.insert(w.end(),{Buffer(50,0),Args(reg,1,0)});
    for (U reg : {36,40}) w.insert(w.end(),{Buffer(12),Args(reg,1,0)});
    for (U k=0; k<10; ++k) w.insert(w.end(),{0xd8020000u+4*k,0x00000100u});
    w.resize(862,0xbf800000u);
    w.push_back(End);
    const auto skip=[&](U pc,U target){w[pc]=0xbf880000u | (target-pc-1);};
    skip(725,805);
    for (U pc : {732,742,801}) skip(pc,805);
    for (U pc : {746,752,784}) skip(pc,799);
    w[727] = Sop1(3,26,128);
    w[735] = 0x7d000000u | (19u<<9) | 26u | (1u<<17);
    w[743] = Sop1(3,27,128);
    w[747] = 0x7d000000u | (18u<<9) | 27u | (1u<<17);
    w[796] = Sop2(2,27,27,192);
    w[798] = 0xbf820000u | U(std::uint16_t(744-799));
    w[803] = Sop2(2,26,26,192);
    w[804] = 0xbf820000u | U(std::uint16_t(730-805));
    std::array<U,32> screen{0x1000000,48<<16,10000,0x18027204, 0x2000000,16<<16,1000,0x18027204,
                            0x3000000,16<<16,10000,0x18027204, 0x4000000,16<<16,40000,0x18027204,
                            0x5000000,0,16,0x1800c004, 0x6000000,0,16,0x1800c004,
                            0x7000000,0,16,0x1800c004, 512,256,1,60};
    std::array<U,35> mesh{};
    constexpr U bins[] = {0x8000000,4<<16,4565,0x20027204, 0x9000000,12<<16,2544,0x20027204,
                           0xa000000,16<<16,900,0x18027204, 0xb000000,0,16,0x1800c004, 3043,0,1};
    std::copy_n(bins,std::size(bins),mesh.begin()+16);
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address==0x40000 && bytes.size()==sizeof(screen)) std::memcpy(bytes.data(),screen.data(),bytes.size());
        else if (address==0x80000 && bytes.size()==sizeof(mesh)) std::memcpy(bytes.data(),mesh.data(),bytes.size());
        else return false;
        return true;
    };
    const auto compile = [&]{return Compile(d,shader,read,true,{.visibility_batches=true});};
    auto k=compile();
    ARMGT_CHECK(k.result && !k.overwrite);
    const auto& stage=k.result->stage;
    ARMGT_CHECK(stage.buffers.size()==12 && !stage.buffers[7].writable && !stage.buffers[8].writable &&
                stage.buffers[9].writable && stage.buffers[10].writable &&
                stage.buffers[11].kind==MetalVerifiedShaderBuffer::Kind::GdsBuffer);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map,read};
    const auto bind = [&]{
        return PrepareMetalShaderStageInputs(memory,Program(d),stage,{},k.msl.resources,k.error);
    };
    auto b=bind();
    ARMGT_CHECK(b && b->guest_buffers.size()==11 && b->guest_buffers[7].byte_size==4*4565);
    for (U pc : {727,735,743,747,796,798,803,804}) {
        ++w[pc];
        ARMGT_CHECK(!compile().result);
        --w[pc];
    }
    const auto reject = [&](U& word,U bad){
        U old=word; word=bad;
        ARMGT_CHECK(!compile().result && !bind());
        word=old;
    };
    reject(screen[31],16380);
    reject(mesh[18],4564);
    reject(mesh[16],screen[0]);
    reject(screen[24],d.user_data[2]);
    reject(mesh[25],8<<16);
    ARMGT_CHECK(compile().result && bind());
    d.indirect_args_address=0x4000;
    ARMGT_CHECK(!compile().result);

    // Build a separate indirect kernel which consumes that clipped list.
    // The loop tail is physically after the bin stores and branches back
    // to the plane comparison, before the first bin recurrence.
    d.pgm_rsrc1=0x2c00c5;
    d.pgm_rsrc2=0x808a;
    d.group_count={};
    d.workgroup_size={32,1,1};
    d.indirect_args_address=0xb000000;
    std::array<U,4> clipped{mesh[24],4<<16,3600,0x20027204};
    const MetalShaderInputReader readClip=[&](std::uint64_t address, std::span<std::byte> bytes){
        if (address==0x80000 && bytes.size()==sizeof(clipped)) {
            std::memcpy(bytes.data(),clipped.data(),bytes.size());
            return true;
        }
        return read(address,bytes);
    };
    w={Sop1(3,107,255),0,0xb605012c,0xbf8502aa,Load(2,36,2,0),Wait,Buffer(12),Args(36,1,0),
       0xd8340000,0x00000102};
    w.resize(26,0xbf800000u);
    w.insert(w.end(),{Sop1(3,19,128),Sop1(3,5,160),Sop1(3,18,128),Sop1(3,20,131),0xbf0a8513u,
                       0xbf8501d7u,Load(4,8,0,0),Load(3,24,0,16),Load(2,32,0,24),Wait});
    for (U reg : {8,12,16,20}) w.insert(w.end(),{Buffer(30),Args(reg,1,0)});
    for (U reg : {24,28,32}) w.insert(w.end(),{Buffer(50,0),Args(reg,1,0)});
    for (U i=0; i<6; ++i) w.insert(w.end(),{0xd8020000u+4*i,0x00000100u});
    w.resize(686,0xbf800000u);
    w.push_back(End);
    skip(383,463);
    for (U pc : {390,400,459}) skip(pc,463);
    for (U pc : {404,410,416}) skip(pc,457);
    w[385]=Sop1(3,5,128);
    w[393]=Compare(129,5,17);
    w[401]=Sop1(3,23,128);
    w[405]=Compare(129,23,16);
    w[454]=Sop2(2,23,23,192);
    w[456]=0xbf820000u | U(std::uint16_t(402-457));
    w[461]=Sop2(2,5,5,192);
    w[462]=0xbf820000u | U(std::uint16_t(388-463));
    w[502]=0xbf8200b7u;
    for (U j=0;j<18;j++) {
        w[504+2*j]=0xd8d80000u;
        w[505+2*j]=0x01000002u;
    }
    for (U j=0;j<3;j++) {
        w[546+2*j]=0xd8340000u;
        w[547+2*j]=0x00000102u;
    }
    w[590]=0xbf010e80u;
    w[591]=0xbf84005eu;
    w[683]=Sop2(2,19,19,129);
    w[685]=0xbf82fd70u;
    const auto compileClip=[&]{return Compile(d,shader,readClip,true,{.visibility_batches=true});};
    auto clip=compileClip();
    ARMGT_CHECK(clip.result && !clip.overwrite && clip.result->stage.buffers.size()==9 &&
                !clip.result->stage.buffers[7].writable);
    const auto bindClip=[&] {
        return PrepareMetalShaderStageInputs({map,readClip},Program(d),clip.result->stage,{},
                                             clip.msl.resources,clip.error);
    };
    ARMGT_CHECK(bindClip());
    for (U pc : {2,26,30,31,385,393,401,405,454,456,461,462,502,591,683,685}) {
        ++w[pc];
        ARMGT_CHECK(!compileClip().result);
        --w[pc];
    }
    clipped[2]--;
    ARMGT_CHECK(!bindClip() && !compileClip().result);
    clipped[2]++;
    clipped[0]=screen[0];
    ARMGT_CHECK(!bindClip() && !compileClip().result);
}

void RasterBins() {
    // Three independent fixtures, no captured game shader or addresses.
    // The 8x8 wave reads a queue record and the coefficients it references.
    for (unsigned level=0; level<3; ++level) {
        const bool mid = level==1, fine = level==2;
        const U capacity[] = {1000, 10000, 40000};
        const U lengths[] = {351, 434, 126};
        const U rsrc[] = {0x2c0105, 0x2c0106, 0x2c0082};
        auto d = Dispatch(3);
        d.pgm_rsrc1=rsrc[level];
        d.pgm_rsrc2=0x886;
        d.user_data={0x40000, 0, 0};
        d.group_count={};
        d.workgroup_size={8,8,1};
        d.indirect_args_address=0x6000000;
        std::vector<U> words;
        const auto add = [&](U stride, U count, U type) {
            const U base = (U(words.size()/4)+1)*0x1000000;
            words.insert(words.end(), {base, stride << 16, count, type});
        };
        add(16, capacity[level], 0x20027204);
        if (mid || fine) add(4, fine ? 218880 : 2048, 0x18027204);
        if (fine) add(4, 2048, 0x20027204);
        add(48, 10000, 0x20027204);
        if (!fine) {
            add(0, 16, 0x1800c004);
            add(16, capacity[level+1], 0x18027204);
        }
        words.insert(words.end(), {fine ? 512u:64u, fine ? 60u:32u, fine ? 0u:60u});
        MetalGuestShader shader{};
        auto& w=shader.code;
        w={Sop1(3,107,255), 0, 0xb6030000u | capacity[level], 0xbf850000u | (lengths[level]-5),
           Load(2,4,0,0), Sop2(30,3,3,132), Wait,
           Load(10,28,4,3) & ~0x100u, Wait,
           Sop2(39,30,30,255), 0x80008u, Sop2(27,106,28,30),
           Load(2,8,0,4), Load(2,12,0,8), Load(2,16,0,12), Wait,
           0xd8020020u, 0x00000100u};
        if (mid) {
            w.insert(w.end(),{Load(2,20,0,16), Wait,
                0xd8da000cu, 0x02000002u, 0xd802001cu, 0x00000100u,
                0xd8820010u, 0x04000304u,
                Buffer(12), Args(8,1,1), Buffer(64)|0x4000u, Args(8,3,1)});
        }
        if (fine) {
            w.insert(w.end(), {Load(8,24,12,3)&~0x100u, Buffer(64), Args(8,1,0)});
        }
        w.push_back(Load(11,40,8+4*level,3)&~0x100u);
        if (!fine) w.insert(w.end(), {Buffer(50,0),Args(12+4*level,1,0),Buffer(30),Args(16+4*level,0,4)});
        w.resize(lengths[level]-1, 0xbf800000u);
        w.push_back(End);
        const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
            if (address!=0x40000 || bytes.size()!=words.size()*4) return false;
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return true;
        };
        const auto compile = [&] { return Compile(d,shader,read,true,{.visibility_batches=true}); };
        auto result=compile();
        ARMGT_CHECK(result.result && !result.overwrite);
        const auto& stage=result.result->stage;
        ARMGT_CHECK(stage.buffers.size()==words.size()/4+1 &&
                    stage.buffers.back().kind==MetalVerifiedShaderBuffer::Kind::GdsBuffer &&
                    !stage.buffers.front().writable && stage.buffers[1].writable==(mid || fine));
        GuestMemoryMap map;
        const MetalShaderInputMemory memory{map,read};
        const auto bind = [&] {
            return PrepareMetalShaderStageInputs(memory,Program(d),stage,{},result.msl.resources,result.error);
        };
        ARMGT_CHECK(bind());
        for (U index: {2u,6u, U(words.size()-1)}) {
            const U save=words[index];
            words[index]=0xffff'ffffu;
            ARMGT_CHECK(!bind() && !compile().result);
            words[index]=save;
        }
        std::swap(words[0],words[4]);
        ARMGT_CHECK(bind());
        const U out = level == 0 ? 12 : 4;
        const U old = std::exchange(words[out],words[0]);
        ARMGT_CHECK(!bind() && !compile().result);
        words[out]=old;
        w[2]^=1;
        ARMGT_CHECK(!compile().result);
        w[2]^=1;
        w[7]=Load(10,28,8,3)&~0x100u;
        ARMGT_CHECK(!compile().result);
        w[7]=Load(10,28,4,3)&~0x100u;
        d.indirect_args_address=0;
        ARMGT_CHECK(!compile().result);
        d.indirect_args_address=0x6000000;
        d.workgroup_size={64,1,1};
        ARMGT_CHECK(!compile().result);
    }
}

void RefineBounds() {
    // Synthetic indirect wave with one uniform queue load and an
    // integer mip-selection loop, followed by the other three roles.
    auto d = Dispatch(3);
    d.pgm_rsrc1 = 0x2c0081;
    d.pgm_rsrc2 = 0x86;
    d.user_data = {0x40000, 0, 0};
    d.indirect_args_address = 0x6000000;
    d.group_count = {};
    d.workgroup_size = {64, 1, 1};
    MetalGuestShader shader{};
    auto& w = shader.code;
    w = {Sop1(3, 107, 255), 0, Load(2, 4, 0, 4), Sop2(30, 3, 3, 132), Wait,
         Load(10, 4, 4, 3) & ~0x100u, Sop1(3, 16, 128), Wait,
         Sop2(14, 3, 4, 255), 0xffff, Sop2(32, 10, 4, 144),
         Sop2(14, 11, 5, 255), 0xffff, Sop2(32, 12, 5, 144),
         Sop2(32, 106, 11, 16), Sop2(32, 13, 3, 16), Sop2(3, 14, 106, 13),
         Sop2(32, 106, 12, 16), Sop2(32, 15, 10, 16), Sop2(3, 8, 106, 15),
         Sop2(2, 9, 16, 129), Sop2(2, 107, 8, 129), Sop2(38, 106, 14, 107),
         Sop2(2, 106, 106, 107), 0xbf08c06a, 0xbf840002, Sop1(3, 16, 9), 0xbf82fff2,
         Load(2, 8, 0, 0), Load(2, 12, 0, 8), Load(2, 16, 0, 12), Wait,
         0xd8da0000u, 0x05000000u, 0xd8820018u, 0x06000100u,
         Buffer(12), Args(8, 0, 0), Buffer(30), Args(12, 1, 0), Buffer(28), Args(16, 3, 0)};
    w.resize(342, 0xbf800000u);
    w.push_back(End);
    std::array<U, 20> words{0x1000000, 4 << 16, 437760, 0x20027204,
                            0x2000000, 16 << 16, 10000, 0x20027204,
                            0x3000000, 16 << 16, 10000, 0x18027204,
                            0x4000000, 4 << 16, 10000, 0x18027204, 512, 60, 10, 0};
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address != 0x40000 || bytes.size() != sizeof(words)) return false;
        std::memcpy(bytes.data(), words.data(), bytes.size());
        return true;
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
    auto result = compile();
    ARMGT_CHECK(result.result && !result.overwrite);
    const auto& stage = result.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 5 && !stage.buffers[1].writable &&
                stage.buffers[2].writable && stage.buffers[3].writable &&
                stage.buffers[4].kind == MetalVerifiedShaderBuffer::Kind::GdsBuffer);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, result.msl.resources, result.error);
    };
    ARMGT_CHECK(bind());
    for (U offset : {3, 5, 9, 13, 14, 16, 20, 21, 22, 23, 24, 25, 26, 27}) {
        ++w[offset];
        ARMGT_CHECK(!compile().result);
        --w[offset];
    }
    words[8] = words[4];
    ARMGT_CHECK(!compile().result && !bind());
    words[8] = 0x3000000;
    words[10] = 9999;
    ARMGT_CHECK(!compile().result && !bind());
    words[10] = 10000;
    ARMGT_CHECK(compile().result && bind());
    d.indirect_args_address = 0;
    ARMGT_CHECK(!compile().result);
}

void DepthPyramid() {
    for (bool base : {true, false}) {
        auto d = Dispatch(2);
        d.pgm_rsrc1 = base ? 0x2c0084 : 0x2c0042;
        d.pgm_rsrc2 = base ? 0x8184 : 0x984;
        d.user_data = {0x40000, 0};
        MetalGuestShader shader{};
        auto& w = shader.code;
        w = {Sop1(3, 107, 255), 0, Load(base ? 3 : 2, 4, 0, 0), Wait};
        std::vector<U> words;
        if (base) {
            d.group_count = {32, 16, 1};
            d.workgroup_size = {64, 1, 1};
            words = {0x1000000, 8 << 16, 65536, 0x20027204,
                     0x1000000, 4 << 16, 218880, 0x18027204,
                     131072, 163840, 172032, 174080, 174976, 207744, 215936, 217984,
                     512, 256, 128, 64, 32};
            w.insert(w.end(), {Buffer(13), Args(4, 1, 0), Buffer(13), Args(4, 3, 0),
                               0xd8384000, 0x00010306, 0xd8dc0100, 0x05000002,
                               0xd8dc4140, 0x07000002, 0xd8dc0100, 0x03000001,
                               0xd8dc4140, 0x01000001});
        } else {
            d.group_count = {2, 1, 1};
            d.workgroup_size = {8, 8, 1};
            words = {0x1000000, 4 << 16, 218880, 0x18027204,
                     174080, 174592, 174720, 174784, 174848, 32, 16, 16, 32, 64};
            for (U i = 0; i < 4; ++i) w.insert(w.end(), {Buffer(12), Args(4, i, 0)});
        }
        for (U i = 0; i < (base ? 8 : 4); ++i)
            w.insert(w.end(), {Buffer(28), Args(base ? 8 : 4, i, 0)});
        w.resize(base ? 229 : 165, 0xbf800000u);
        w.push_back(End);
        const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
            if (address != 0x40000 || bytes.size() != words.size() * sizeof(U)) return false;
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return true;
        };
        const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
        auto kernel = compile();
        ARMGT_CHECK(kernel.result && !kernel.overwrite);
        const auto& stage = kernel.result->stage;
        ARMGT_CHECK(stage.buffers.size() == 1 && stage.buffers.front().writable);
        GuestMemoryMap map;
        const MetalShaderInputMemory memory{map, read};
        const auto bind = [&] {
            return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
        };
        auto inputs = bind();
        ARMGT_CHECK(inputs && inputs->guest_buffers.size() == 1 &&
                    inputs->guest_buffers.front().byte_size == 218880 * 4);
        const auto reject = [&](U index) {
            ++words[index];
            ARMGT_CHECK(!compile().result && !bind());
            --words[index];
        };
        if (base) {
            words[0] += 4;
            ARMGT_CHECK(!compile().result && !bind());
            words[0] -= 4;
            reject(2);
            reject(8);
            reject(12);
            reject(20);
        } else {
            reject(2);
            reject(5);
            reject(13);
            words[11] = 8; // tightly packed instead of padded
            ARMGT_CHECK(!compile().result && !bind());
            words[11] = 16;
            for (U i = 4; i < 9; ++i) words[i] += 43904;
        }
        ARMGT_CHECK(compile().result && bind());
        d.group_count[0] += 1;
        ARMGT_CHECK(!compile().result);
    }
}

void ObjectBounds() {
    // Assemble a small kernel with the seven buffer roles, one global
    // counter read and one increment. No guest code or assets are fixtures.
    auto d = Dispatch(3);
    d.pgm_rsrc1 = 0x2c0105;
    d.pgm_rsrc2 = 0x86;
    d.user_data = {0x40000, 0, 0};
    d.group_count = {211, 1, 1};
    d.workgroup_size = {64, 1, 1};
    MetalGuestShader shader{};
    auto& w = shader.code;
    w = {Sop1(3, 107, 255), 0, Load(4, 4, 0, 16), Load(3, 20, 0, 32), Load(2, 28, 0, 40), Wait,
         Buffer(12), Args(4, 1, 0), Buffer(12), Args(8, 2, 0), Buffer(12), Args(12, 3, 0),
         Buffer(12), Args(16, 4, 0), 0xd8da0000u, 0x05000000u, 0xd8820014u, 0x06000100u,
         Buffer(28), Args(20, 1, 0), Buffer(50, 0), Args(24, 3, 0), Buffer(28), Args(28, 5, 0)};
    w.resize(354, 0xbf800000u);
    w.push_back(End);
    std::array<U, 54> root{};
    const auto put = [&](U offset, U address, U stride, U count, U control) {
        root[offset] = address;
        root[offset + 1] = stride << 16;
        root[offset + 2] = count;
        root[offset + 3] = control;
    };
    put(16, 0x1000000, 64, 10000, 0x20027204);
    put(20, 0x2000000, 4, 10000, 0x20027204);
    put(24, 0x3000000, 12, 80000, 0x20027204);
    put(28, 0x4000000, 4, 437760, 0x20027204);
    put(32, 0x5000000, 16, 10000, 0x18027204);
    put(36, 0x6000000, 0, 16, 0x1800c004);
    put(40, 0x7000000, 4, 10000, 0x18027204);
    root[45] = 512;
    root[46] = 256;
    root[47] = 1685;
    root[48] = 60;
    const auto original = root;
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address != 0x40000 || bytes.size() != sizeof(root)) return false;
        std::memcpy(bytes.data(), root.data(), bytes.size());
        return true;
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && !kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 8 && !stage.buffers[3].writable &&
                stage.buffers[4].writable && stage.buffers[5].writable && stage.buffers[6].writable &&
                stage.buffers[7].kind == MetalVerifiedShaderBuffer::Kind::GdsBuffer);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto bound = bind();
    ARMGT_CHECK(bound && bound->guest_buffers.size() == 7 &&
                bound->guest_buffers[2].byte_size == 12 * 80000 &&
                bound->guest_buffers[5].byte_size == 16);
    const auto reject = [&](U offset, U value) {
        root[offset] = value;
        ARMGT_CHECK(!compile().result && !bind());
        root = original;
    };
    reject(40, root[28]);
    reject(40, 0x40000);
    reject(25, 16 << 16);
    reject(26, root[47] * 8 - 1);
    reject(38, 8);
    reject(42, root[47] - 1);
    reject(45, 0);
    reject(48, 16384);
    w[5] = Sop1(3, 5, 128);
    ARMGT_CHECK(!compile().result);
    w[5] = Wait;
    w[16] ^= 0x20000u;
    ARMGT_CHECK(!compile().result);
    w[16] ^= 0x20000u;
    ARMGT_CHECK(compile().result && bind());
    d.workgroup_size[0] = 32;
    ARMGT_CHECK(!compile().result);
}

void InstanceExpansion() {
    // This small store is assembled from scratch. Fill the unused slots
    // with padding rather than checking in a guest shader.
    auto d = Dispatch(4);
    d.pgm_rsrc1 = 0x2c0188;
    d.pgm_rsrc2 = 0x188;
    d.user_data = {0, 0, 0x40000, 0};
    MetalGuestShader shader{};
    auto& w = shader.code;
    w = {Sop1(3, 107, 255), 0, Load(2, 8, 2, 12), Wait, Load(10, 12, 8, 4), Wait,
         Buffer(12), Args(12, 1, 0), Load(2, 16, 2, 16), Wait,
         Load(10, 20, 16, 0), Wait, Compare(212, 160, 0), 0xbf880000u | (459u - 14u),
         Buffer(28, 1), Args(20, 1, 0)};
    w.resize(459, 0xbf800000u);
    w.push_back(End);

    std::array<U, 20> root{};
    std::array<U, 24> descriptors{};
    std::array<U, 4> output{0x3000000, 0, 0x10000, 0x1800c004};
    const auto put = [](U* p, U address, U stride, U count) {
        p[0] = address;
        p[1] = stride << 16;
        p[2] = count;
        p[3] = 0x20077fac;
    };
    put(root.data() + 12, 0x50000, 16, 6);
    put(root.data() + 16, 0x60000, 16, 1);
    put(descriptors.data(), 0x70000, 608, 1);
    put(descriptors.data() + 4, 0x1000000, 80, 98304);
    put(descriptors.data() + 8, 0x80000, 4, 97);
    put(descriptors.data() + 12, 0x90000, 4, 96);
    put(descriptors.data() + 16, 0xa0000, 4, 60);
    put(descriptors.data() + 20, 0xb0000, 4, 7168);
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        const auto copy = [&](const auto& words) {
            if (bytes.size() != sizeof(words)) return false;
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return true;
        };
        return (address == 0x40000 && copy(root)) || (address == 0x50000 && copy(descriptors)) ||
               (address == 0x60000 && copy(output));
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && !kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 7 && !stage.buffers[1].writable && stage.buffers[6].writable);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto bound = bind();
    ARMGT_CHECK(bound && bound->guest_buffers.size() == 7 &&
                bound->guest_buffers[1].byte_size == 80 * 98304 &&
                bound->guest_buffers[6].byte_size == 0x10000);
    // An ordinary scalar write breaks descriptor provenance, even if the
    // other three register words and shader header still match.
    w[11] = Sop1(3, 21, 128);
    ARMGT_CHECK(!compile().result);
    w[11] = Wait;
    w[15] = Args(12, 1, 0);
    ARMGT_CHECK(!compile().result);
    w[15] = Args(20, 1, 0);
    w[13] = 0xbf880001u;
    ARMGT_CHECK(!compile().result);
    w[13] = 0xbf880000u | (459u - 14u);
    ARMGT_CHECK(compile().result);
    output[0] = 0x50000;
    ARMGT_CHECK(!compile().result && !bind());
    output[0] = 0x1000100;
    ARMGT_CHECK(!compile().result && !bind());
    output[0] = 0x3000000;
    root[14] = 5;
    ARMGT_CHECK(!compile().result && !bind());
    root[14] = 6;
    d.workgroup_size[0] = 64;
    ARMGT_CHECK(!compile().result);
}

void BatchReset() {
    MetalGuestShader shader{};
    auto& w = shader.code;
    constexpr U cc = 106, zero = 128, v = 256;
    const auto branch = [&](U from) { return 0xbf880000u | (29u - from - 1); };
    const auto wide = [](U op, U dst) { return 0xd0000000u | op << 17 | dst; };
    w = {Sop1(3, cc + 1, 255), 0, Load(2, 8, 2, 12), Sop2(30, cc, 4, 134),
         Wait, Load(10, 4, 8, 0), wide(349, 0), cc | zero << 9 | v << 18,
         Wait, Load(8, 0, 4, 0), Wait, Compare(148, 0, 0), branch(12),
         Load(10, 4, 8, 4), Wait, Buffer(12), Args(4, 1, 0), Wait, Compare(149, zero, 1),
         branch(19), Move(1, zero), Load(2, 0, 2, 16), Wait, Load(10, 0, 0, 0), Wait,
         wide(212, 4), 2u | v << 9, Buffer(28), Args(0, 1, 0), End};

    auto d = Dispatch(4);
    d.workgroup_size = {64, 1, 1};
    d.group_count = {2, 1, 1};
    d.pgm_rsrc1 = 0x2c0040;
    d.user_data = {0, 0, 0x40000, 0};
    std::array<U, 20> table{0};
    std::array<U, 8> sources{0};
    std::array<U, 4> outputs{0};
    const auto put = [](U* slot, U base, U stride, U count, bool write = false) {
        slot[0] = base;
        slot[1] = (stride << 16) | (write ? 0x4400u : 0u);
        slot[2] = count;
        slot[3] = write ? 0x18027204 : 0x20077fac;
    };
    put(table.data() + 12, 0x50000, 16, 2);
    put(table.data() + 16, 0x60000, 16, 1);
    put(sources.data(), 0x70000, 16, 1);
    put(sources.data() + 4, 0x80000, 4, 96);
    put(outputs.data(), 0xa0000, 4, 96, true);
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        const auto copy = [&](const auto& words) {
            if (bytes.size() != sizeof(words)) return false;
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return true;
        };
        return (address == 0x40000 && copy(table)) || (address == 0x50000 && copy(sources)) ||
               (address == 0x60000 && copy(outputs));
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && !kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 3 && !stage.buffers[1].writable && stage.buffers[2].writable);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->guest_buffers.size() == 3 &&
                inputs->guest_buffers.back().byte_size == 384);
    for (U pc : {2u, 3u, 7u, 11u, 12u, 13u, 16u, 18u, 20u, 25u, 28u}) {
        w[pc] ^= 1u;
        ARMGT_CHECK(!compile().result);
        w[pc] ^= 1u;
    }
    for (U address : {0x40010, 0x50010, 0x60000, 0x70000, 0x80004}) {
        outputs[0] = address;
        ARMGT_CHECK(!compile().result && !bind());
    }
    outputs[0] = 0xa0000;
    ARMGT_CHECK(bind());
    table[14] = 3;
    ARMGT_CHECK(!compile().result && !bind());
    table[14] = 2;
    outputs[2] = 95;
    ARMGT_CHECK(!compile().result && !bind());
    outputs[2] = 96;
    d.group_count[0] = 1;
    ARMGT_CHECK(!compile().result);
}


// The generated work list is bounded by the sum of an entire block.
// This scan has two nested descriptor tables and an overflow re-scan;
// validating the first contiguous table alone cannot prove its stores.
void BatchScan() {
    MetalGuestShader shader{};
    auto& w = shader.code;
    const auto emit = [&](std::initializer_list<U> words) { w.insert(w.end(), words); };
    const auto branch = [&](U op, U to) {
        w.push_back(0xbf800000u | op << 16 | ((to - U(w.size()) - 1) & 65535));
    };
    const auto v2 = [](U op, U dst, U x, U y) { return op << 25 | dst << 17 | y << 9 | x; };
    const auto sc = [](U op, U x, U y) { return 0xbf000000u | op << 16 | y << 8 | x; };
    const auto wide = [&](U op, U dst, U x, U y, U z = 0) {
        emit({0xd0000000u | op << 17 | dst, x | y << 9 | z << 18});
    };
    constexpr U cc = 106, exec = 126, zero = 128, one = 129, v = 256;
    const auto scan = [&] {
        U shift = 0;
        for (U bit : {5u, 6u, 1u, 2u, 3u}) {
            U src = shift ? 9 : 8;
            emit({0xd8000000u | (53u << 18) | (30u << shift), ((src + 1u) << 24) | src});
            wide(197, 30, zero, v + bit);
            emit({Wait, v2(37, src + 1, v + src + 1, src)});
            wide(256, 9, v + src, v + src + 1, 30);
            ++shift;
        }
        emit({v2(1, cc, v + 9, 159), v2(37, 10, cc, 9), Compare(197, zero, 4), v2(0, 9, v + 9, 10)});
    };
    emit({Sop1(3, cc + 1, 255), 0, Load(3, 8, 2, 12), Sop2(30, cc, 4, 134)});
    wide(349, 0, cc, zero, v);
    emit({Wait, Load(11, 0, 8, 0)});
    wide(197, 24, zero, v);
    emit({Sop1(8, cc, 24), Wait, Load(9, 26, 0, 0), Load(10, 8, 8, 8),
          Load(11, 16, 12, 0), Sop1(36, cc, cc)});
    branch(8, 23);
    emit({Move(1, zero), Wait});
    wide(212, 28, 18, v + 1);
    emit({Buffer(28), Args(16, 1, 1), Sop1(4, exec, cc)});
    for (U j = 1; j <= 4; ++j) wide(328, j, v, one + j, one);
    emit({v2(27, 5, one, 0)});
    wide(328, 6, v, one, one);
    emit({Sop1(3, 35, zero), Sop1(3, 36, zero), Sop1(3, 34, zero), Wait,
          sc(4, 35, 26), Sop2(11, 28, exec, zero), sc(6, zero, 36),
          Sop2(11, cc, exec, zero), Sop2(15, 28, cc, 28)});
    wide(349, 7, 35, zero, v);
    emit({Sop1(4, cc, 28)});
    wide(132, 28, 26, v + 7);
    branch(6, 179);
    emit({Move(8, zero), Sop1(36, cc, 28)});
    branch(8, 58);
    emit({Buffer(12), Args(4, 8, 7), Wait, Buffer(12), Args(8, 8, 8), Sop1(4, exec, cc), Wait});
    scan();
    wide(349, 10, 34, zero, v + 9);
    emit({v2(1, 37, v + 9, 191), Compare(129, 27, 10)});
    wide(256, 8, v + 8, zero, cc);
    emit({Sop2(2, cc, 34, 37), sc(2, cc, 27), Sop2(10, 36, one, zero), sc(2, cc, 27)});
    branch(4, 160);
    scan();
    emit({v2(1, 37, v + 9, 191), Sop1(36, 28, 28)});
    branch(8, 175);
    wide(349, 9, 34, zero, v + 9);
    emit({v2(34, 10, one, 7), Sop1(4, 32, exec)});
    wide(212, 30, 22, v + 7);
    emit({Buffer(28), Args(20, 8, 7), Sop1(4, exec, 32)});
    wide(212, 30, 18, v + 10);
    emit({Buffer(28), Args(16, 9, 10), Sop1(4, exec, 28), Sop2(2, 35, 35, 192), Sop2(2, 34, 34, 37)});
    branch(2, 38);
    emit({Sop1(4, 4, exec), v2(37, 1, 35, 0), Compare(212, 26, 1)});
    branch(8, 200);
    emit({Move(2, zero), v2(34, 3, one, 1), Move(4, 34), Sop1(4, 8, exec)});
    wide(212, 6, 22, v + 1);
    emit({Buffer(28), Args(20, 2, 1), Sop1(4, exec, 8), Sop2(2, 35, 35, 192), Sop1(4, 8, exec)});
    wide(212, 6, 18, v + 3);
    emit({Buffer(28), Args(16, 4, 3), Sop1(4, exec, 8)});
    branch(2, 180);
    emit({Sop1(4, exec, 4), Sop1(8, cc, 24), Sop1(36, cc, cc)});
    branch(8, 228);
    emit({Move(0, 34), Load(8, 8, 0, 2), Load(11, 0, 12, 8), Sop2(38, cc, 34, 134), Wait,
          Move(8, 8), Move(1, zero), Move(2, zero), Move(3, zero), Move(9, 8), Move(4, cc),
          Move(5, one), Move(6, zero), Move(7, zero), Buffer(30), Args(0, 0, 8), Buffer(30),
          Args(4, 4, 9), Move(0, 8), Move(1, zero)});
    wide(212, 0, 6, v);
    emit({Buffer(28) | 16u, Args(4, 1, 0), End});

    auto d = Dispatch(4);
    d.workgroup_size = {64, 1, 1};
    d.group_count = {1, 1, 1};
    d.pgm_rsrc1 = 0x2c0102;
    d.user_data = {0, 0, 0x40000, 0};
    std::array<U, 20> table{0};
    std::array<U, 12> sources{0};
    std::array<U, 16> outputs{0};
    const auto put = [](U* slot, U base, U stride, U count, bool write = false) {
        slot[0] = base;
        slot[1] = (stride << 16) | (write ? 0x4400u : 0u);
        slot[2] = count;
        slot[3] = write ? 0x18027204 : 0x20077fac;
    };
    put(table.data() + 12, 0x50000, 16, 3);
    put(table.data() + 16, 0x60000, 16, 4);
    put(sources.data(), 0x70000, 16, 1);
    put(sources.data() + 4, 0x80000, 4, 80);
    put(sources.data() + 8, 0x90000, 4, 96);
    put(outputs.data(), 0xa0000, 4, 97, true);
    put(outputs.data() + 4, 0xb0000, 4, 96, true);
    put(outputs.data() + 8, 0xc0000, 16, 8, true);
    put(outputs.data() + 12, 0xd0000, 20, 8, true);
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        const auto copy = [&](const auto& words) {
            if (bytes.size() != sizeof(words)) return false;
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return true;
        };
        return (address == 0x40000 && copy(table)) || (address == 0x50000 && copy(sources)) ||
               (address == 0x60000 && copy(outputs));
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility_batches = true}); };
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && !kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 7 && !stage.buffers[2].writable && stage.buffers[3].writable);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->guest_buffers.size() == 7 &&
                inputs->guest_buffers.back().byte_size == 160);
    for (U pc : {19u, 53u, 60u, 107u, 111u, 125u, 166u, 196u, 218u, 226u}) {
        w[pc] ^= 1u;
        ARMGT_CHECK(!compile().result);
        w[pc] ^= 1u;
    }
    for (U address : {0x40010, 0x50010, 0x60010, 0x70000, 0xb0004}) {
        outputs[0] = address;
        ARMGT_CHECK(!compile().result && !bind());
    }
    outputs[0] = 0xa0000;
    ARMGT_CHECK(bind());
    table[14] = 2;
    ARMGT_CHECK(!compile().result && !bind());
    table[14] = 3;
    d.group_count[0] = 2;
    ARMGT_CHECK(!compile().result);
}

void VisibilityScan() {
    // Synthesise a two-half, 64-lane prefix pass. Use all-wait rather than
    // cycle-specific waits; proving the data dependencies must still work.
    MetalGuestShader shader{};
    auto& w = shader.code;
    const auto emit = [&](std::initializer_list<U> words) { w.insert(w.end(), words); };
    const auto branch = [&](U op, U to) {
        w.push_back(0xbf800000u | op << 16 | ((to - U(w.size()) - 1) & 65535));
    };
    const auto binary = [](U op, U dst, U x, U y) { return op << 25 | dst << 17 | y << 9 | x; };
    const auto wide = [&](U op, U dst, U x, U y, U z = 0) {
        emit({0xd0000000u | op << 17 | dst, x | y << 9 | z << 18});
    };
    constexpr U cc = 106, exec = 126, z = 128, one = 129, v = 256;
    emit({Sop1(3, cc + 1, 255), 0, Sop2(30, cc, 2, 134), binary(37, 0, cc, 0), Compare(212, 192, 0)});
    branch(8, 102);
    wide(328, 1, v, 130, one);
    emit({Load(0, 10, 0, 8)});
    wide(328, 2, v, 131, one);
    emit({Wait, Sop2(2, cc, 10, 191), Sop2(32, 11, cc, 134)});
    wide(328, 3, v, 132, one);
    wide(328, 4, v, 133, one);
    emit({binary(27, 5, one, 0)});
    wide(328, 6, v, one, one);
    emit({Sop1(3, 12, z), Move(7, z), Sop2(30, cc, 12, 134)});
    wide(349, 8, cc, z, v);
    emit({0xbf040000u | (11u << 8) | 12u, Compare(196, 10, 8)});
    branch(4, 102);
    emit({Move(9, z), Sop1(36, 2, cc)});
    branch(8, 38);
    emit({Load(2, 4, 0, 21), Wait, Buffer(12), Args(4, 9, 8), Wait,
          binary(37, 9, v + 9, 7), Sop1(4, exec, 2)});
    U shift = 0;
    for (U bit : {5u, 6u, 1u, 2u, 3u}) {
        emit({0xd8000000u | (53u << 18) | (30u << shift), (10u << 24) | 9u});
        wide(197, 2, z, v + bit);
        emit({Wait, binary(37, 10, v + (shift ? 10 : 9), shift ? 9 : 10)});
        wide(256, 9, v + 9, v + 10, 2);
        ++shift;
    }
    emit({binary(1, cc, v + 9, 159), binary(37, 10, cc, 9), binary(34, 8, one, 8), Compare(197, z, 4)});
    wide(196, 2, 10, v + 8);
    emit({binary(0, 9, v + 9, 10), Sop1(36, cc, 2)});
    branch(8, 94);
    emit({Load(2, 4, 0, 21), Wait});
    wide(212, 2, 6, v + 8);
    emit({Buffer(28) | 4u, Args(4, 9, 8), Sop1(4, exec, cc), Compare(194, z, 0),
          Sop1(36, 2, cc), binary(1, cc, v + 9, 191), Move(7, cc), Sop1(4, exec, 2), Sop2(2, 12, 12, one)});
    branch(2, 23);
    emit({End});

    auto d = Dispatch(2);
    d.workgroup_size = {64, 1, 1};
    d.group_count = {1, 1, 1};
    d.pgm_rsrc1 = 0x2c0042;
    d.user_data = {0x40000, 0};
    std::array<U, 25> table{};
    table[8] = 170;
    table[21] = 0x80000;
    table[22] = 8u << 16 | 0x7000;
    table[23] = 170;
    table[24] = Format32Uint;
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address != d.user_data[0] || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    const auto compile = [&] { return Compile(d, shader, read, true, {.visibility = true}); };
    ARMGT_CHECK(!Compile(d, shader, read, true).result);
    auto kernel = compile();
    ARMGT_CHECK(kernel.result && !kernel.overwrite);
    const auto& stage = kernel.result->stage;
    ARMGT_CHECK(stage.buffers.size() == 1 && stage.buffers.front().writable);
    GuestMemoryMap map;
    const MetalShaderInputMemory memory{map, read};
    const auto bind = [&] {
        return PrepareMetalShaderStageInputs(memory, Program(d), stage, {}, kernel.msl.resources, kernel.error);
    };
    auto inputs = bind();
    ARMGT_CHECK(inputs && inputs->guest_buffers.size() == 1 && inputs->guest_buffers[0].byte_size == 170 * 8);
    for (U pos : {39u, 79u, 92u, 97u, 101u}) {
        w[pos] ^= 1;
        ARMGT_CHECK(!compile().result);
        w[pos] ^= 1;
    }
    for (U field : {8u, 21u, 22u, 23u}) {
        const U saved = table[field];
        table[field] = field == 8 ? 171u : field == 21 ? d.user_data[0] : 0u;
        ARMGT_CHECK(!compile().result && !bind() && !stage.program.matches_specialization(memory, Program(d)));
        table[field] = saved;
    }
    d.group_count[0] = 2;
    ARMGT_CHECK(!compile().result);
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
    {
        auto adjacent = f;
        auto& words = adjacent.table;
        words[0] = words[8];
        words[1] = words[9];
        words[2] = words[10] = 29u | (25u << 14);
        words[3] = words[11] = 0x90e10004;
        words[18] = 1;
        auto& code = adjacent.guest.code;
        code.erase(code.begin() + 15, code.begin() + 20);
        code.insert(code.begin() + 15, {
            0xd2ba0002u, 193u | (128u << 9) | (22u << 18), // previous level
            0xf0040100u, 0x10300u, Wait, Move(2, 22)});
        const auto fetch = [&](auto a, auto b) { return adjacent.Read(a, b); };
        auto next = Compile(d, adjacent.guest, fetch, false, {.linear_depth = true, .depth_coverage = true});
        ARMGT_CHECK(next.result && next.overwrite);
        const auto covered = [&] {
            const auto in = PrepareMetalShaderStageInputs({map, fetch}, Program(d), next.result->stage,
                                                          {}, next.msl.resources, next.error);
            ARMGT_CHECK(in && in->textures.size() == 2 && in->textures[1].mips.size() == 1);
            const auto& mip = in->textures[0].mips.front();
            return next.overwrite->coverage.Covers(d, {mip.width, mip.height, 1}, in->flat_words, in->aux);
        };
        ARMGT_CHECK(covered());
        --words[16];
        ARMGT_CHECK(!covered());
    }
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

void GenericOverwrite() {
    auto d = Dispatch(2);
    d.pgm_rsrc2 = 0x984;
    d.workgroup_size = {8, 8, 1};
    d.group_count = {4, 2, 1};
    d.user_data = {0x80000, 0};
    const std::array<U, 11> table{0x800a1180, 0xc0100040, 0x7003c01d, 0x90e00204, 0x1fe000,
                                  0, 0, 0, 30, 16, 16};
    const auto read = [&](auto addr, auto bytes) {
        if (addr != d.user_data[0] || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    // Mask out padded lanes, count up to a dynamic loop limit, then store R8.
    const MetalGuestShader shader{{
        0xbeeb03ff, 84, 0x8f6a8302, 0x8f048303, 0xc0410108, 0x4a00006a,
        0xd2ba0001, 0x04050004, 0xbf8c007f, 0xd1860004, 0x00020203, 0x7d860002,
        0x8dea046a, 0xbeea246a, 0xbf88000b,
        Load(0, 24, 0, 10), Sop1(3, 106, 128), Move(2, 128),
        0xbf04186a, 0xbf840002, Sop2(2, 106, 106, 129), 0xbf82fffc,
        Load(3, 0, 0, 0), Wait, 0xf0200100, 0x00000200, End}, 1};
    Compile c(d, shader, read);
    if (!c.result) std::fprintf(stderr, "%s\n", c.error.c_str());
    ARMGT_CHECK(c.result && c.overwrite);
    GuestMemoryMap memory;
    auto inputs = PrepareMetalShaderStageInputs({memory, read}, Program(d), c.result->stage, {}, c.msl.resources, c.error);
    ARMGT_CHECK(inputs && inputs->textures.size() == 1 && inputs->flat_words.size() == 27);
    auto& flat = inputs->flat_words;
    const auto covers = [&] { return c.overwrite->coverage.Covers(d, {30, 16, 1}, flat, inputs->aux); };
    ARMGT_CHECK(covers());
    --d.group_count[0];
    ARMGT_CHECK(!covers());
    ++d.group_count[0];
    for (unsigned j : {24u, 25u}) {
        --flat[j];
        ARMGT_CHECK(!covers());
        ++flat[j];
    }
    flat[26] = 65536;
    ARMGT_CHECK(!covers());
    flat[26] = 0;
    ARMGT_CHECK(covers());
    const auto reject = [&](U pc, U word) {
        auto bad = shader;
        bad.code[pc] = word;
        ARMGT_CHECK(!Compile(d, bad, read).overwrite);
    };
    reject(20, Sop2(2, 106, 106, 128)); // no progress
    reject(17, Move(1, 128));           // overwrites global Y
    reject(12, 0x8dea046b);             // wrong ballot source
    reject(19, 0xbf850002);             // reversed loop test
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--generic-overwrite")) {
        GenericOverwrite();
        return 0;
    }
    InlineClear();
    ScalarConstants();
    LiverpoolBuffers();
    Coverage();
    RootCopy();
    IndexedMeshInputs();
    IndexedHullRoots();
    IndexedDepthSampler();
    IndexedSurface();
    StructuredRecords();
    ClearTexture();
    DepthMips();
    PyramidViews();
    LinearDepth();
    DepthOverwrite();
    FilterViews();
    VolumeFilter(false);
    VolumeFilter(true);
    RowReduce();
    for (auto shape : {weighted_test::Shape::Plane,weighted_test::Shape::Array,weighted_test::Shape::Volume})
        for (bool resized : {false,true}) WeightedImages(shape,resized);
    VolumeScatter(false);
    VolumeScatter(true);
    VolumeLight();
    ColorTransform();
    VolumeSeed();
    VisibilityScan();
    TriangleBins();
    RasterBins();
    RefineBounds();
    DepthPyramid();
    ObjectBounds();
    InstanceExpansion();
    BatchReset();
    BatchScan();
    WaveReduction();
    CubeConvolve();
    CubeFilter();
    CubeCopy();
    MipTail();
    MipTailRg16();
    WaveOverwrite();
    Declines();
}
