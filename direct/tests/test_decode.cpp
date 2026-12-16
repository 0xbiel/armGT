#include "armgt/direct/decode.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using F = Format;
void Check(bool valid, int line) {
    if (!valid) {
        std::fprintf(stderr, "decoder assertion at line %d\n", line);
        std::abort();
    }
}
#define REQUIRE(expr) Check((expr), __LINE__)

// Synthetic cases assembled with LLVM llvm-mc -triple=amdgcn -mcpu=bonaire.
// Each line gives the actual stored opcode and words for its own assembly.
struct Case { F format; U opcode; U words; U lo; U hi; const char* text; };
constexpr Case examples[] = {
    {F::Sop1, 3, 2, 0xbe8903ff, 0x1234, "s_mov_b32 s9, 0x1234"},
    {F::Sop2, 0, 2, 0x8006ff11, 0x89553, "s_add_u32 s6, s17, 0x89553"},
    {F::Sop2, 1, 2, 0x8089ffff, 0x8181, "s_sub_u32 s9, 0x8181, 0x8181"},
    {F::Sopc, 7, 2, 0xbf07ff06, 0x1010, "s_cmp_lg_u32 s6, 0x1010"},
    {F::Sopk, 0, 1, 0xb014ffff, 0, "s_movk_i32 s20, 0xffff"},
    {F::Sopk, 21, 2, 0xba80f801, 0x9000, "s_setreg_imm32_b32 hwreg(1), 0x9000"},
    {F::Sopp, 5, 1, 0xbf85fff0, 0, "s_cbranch_scc1 0xfff0"},
    {F::Sopp, 1, 1, 0xbf810000, 0, "s_endpgm"},
    {F::Smrd, 10, 1, 0xc2820800, 0, "s_buffer_load_dwordx4 s[4:7], s[8:11], s0"},
    {F::Smrd, 0, 1, 0xc00c8806, 0, "s_load_dword s25, s[8:9], s6"},
    {F::Smrd, 0, 2, 0xc00c88ff, 0xffff, "s_load_dword s25, s[8:9], 0xffff"},
    {F::Smrd, 0, 1, 0xc00183ff, 0, "s_load_dword s3, s[2:3], 255"},
    {F::Vop1, 1, 1, 0x7e080302, 0, "v_mov_b32 v4, v2"},
    {F::Vop1, 1, 2, 0x7e0602ff, 0xab00, "v_mov_b32_e32 v3, 0xab00"},
    {F::Vop2, 3, 2, 0x06b00eff, 0x40001234, "v_add_f32_e32 v88, 0x40001234, v7"},
    {F::Vop2, 32, 2, 0x40020502, 0x9090, "v_madmk_f32 v1, v2, 0x9090, v2"},
    {F::Vop2, 32, 2, 0x400204ff, 0x9090, "v_madmk_f32 v1, 0x9090, 0x9090, v2"},
    {F::Vop2, 33, 2, 0x42020702, 0x8080, "v_madak_f32 v1, v2, v3, 0x8080"},
    {F::Vopc, 3, 2, 0x7c0604ff, 0xaf00, "v_cmp_le_f32_e32 vcc, 0xaf00, v2"},
    {F::Vop3, 4, 2, 0xd0080002, 0x00020702, "v_cmp_gt_f32_e64 s[2:3], v2, v3"},
    {F::Vop3, 321, 2, 0xd2820a03, 0x3c260902, "v_mad_f32 v3, -v2, |v4|, v9 clamp div:2"},
    {F::Vop3, 293, 2, 0xd24a0204, 0x00000701, "v_add_i32_e64 v4, s[2:3], v1, s3"},
    {F::Vop3, 374, 2, 0xd2ec6a04, 0x041a0500, "v_mad_u64_u32 v[4:5], vcc, v0, v2, v[6:7]"},
    {F::Vop3, 453, 2, 0xd38a0002, 0x00000104, "v_log_legacy_f32_e64 v2, v4"},
    {F::Vintrp, 1, 1, 0xc8310e02, 0, "v_interp_p2_f32 v12, v2, attr3.z"},
    {F::Ds, 13, 2, 0xd8340010, 0x00000702, "ds_write_b32 v2, v7 offset:16"},
    {F::Mubuf, 14, 2, 0xe038502c, 0x06010803, "buffer_load_dwordx4 v[8:11], v3, s[4:7], s6 offen offset:44 glc"},
    {F::Mtbuf, 1, 2, 0xebd91008, 0x06010803, "tbuffer_load_format_xy v[8:9], v3, s[4:7], s6 format:[BUF_DATA_FORMAT_32_32,BUF_NUM_FORMAT_FLOAT] offen offset:8"},
    {F::Mimg, 32, 2, 0xf0800f00, 0x00400001, "image_sample v[0:3], v[1:2], s[0:7], s[8:11] dmask:0xf"},
    {F::Exp, 0, 2, 0xf800182f, 0x09070503, "exp mrt2 v3,v5,v7,v9 done vm"},
};

void ValidateCases() {
    U formats = 0;
    for (const auto& test : examples) {
        std::array<U,4> stream{0xffffffffu, test.lo, test.hi, 0xffffffffu};
        const auto d = Decode(stream, 1);
        if (!d) std::fprintf(stderr, "failed to decode %s\n",test.text);
        REQUIRE(d && d->pc == 1 && d->lo == test.lo && d->hi == test.hi);
        REQUIRE(d->format == test.format && d->opcode == test.opcode && d->words == test.words);
        formats |= 1u << static_cast<unsigned>(test.format);
        auto exact = std::span(stream).subspan(1,test.words);
        REQUIRE(Decode(exact,0).has_value());
        REQUIRE(!Decode(exact.first(test.words-1),0));
        REQUIRE(!Decode(exact,test.words));
        REQUIRE(!Decode(exact,std::numeric_limits<U>::max()));
    }
    REQUIRE(formats == 0xffff);
}
void Invalid() {
    REQUIRE(!Decode({},0));
    const auto rejects=[](U lo,U hi=0){return !Decode(std::array{lo,hi},0);};
    REQUIRE(rejects(0xffffffff));   // Unassigned encoding
    REQUIRE(rejects(0xd4000000));
    REQUIRE(rejects(0xe4000000));
    REQUIRE(rejects(0xdc000000));   // FLAT is outside this decoder
    REQUIRE(rejects(0x86000000));   // SOP2 opcode 12
    REQUIRE(rejects(0xbe800100));   // SOP1 opcode 1
    REQUIRE(rejects(0xbf830000));   // SOPP opcode 3
    REQUIRE(rejects(0xbf110000));   // SOPC opcode 17
    REQUIRE(rejects(0xb0800000));   // SOPK opcode 1
    REQUIRE(rejects(0xc1400000));   // SMRD opcode 5
    REQUIRE(rejects(0xc00000a0));   // SMRD inline constant as byte-offset register
    REQUIRE(rejects(0x64000000));   // VOP2 opcode 50
    REQUIRE(rejects(0x7e001200));   // VOP1 opcode 9
    REQUIRE(rejects(0x7d120000));   // VOPC compare gap
    REQUIRE(rejects(0xc8030000));   // VINTRP opcode 3
    REQUIRE(rejects(0xd2400000));   // VOP3 has no MADMK literal form
    REQUIRE(rejects(0xd2820000,0xff));
    REQUIRE(rejects(0xd2820000,0xff << 9));
    REQUIRE(rejects(0xd2820000,0xff << 18));
    REQUIRE(rejects(0xd2820000,0xfe << 9));
    REQUIRE(rejects(0x7e0002f9));   // Later generation SDWA selector
    REQUIRE(rejects(0x7e0002fa));   // Later generation DPP selector
    REQUIRE(rejects(0x40020403));   // MADMK cannot also read an SGPR
    REQUIRE(rejects(0xe038502c,0xff010803)); // No third literal in a buffer op
    REQUIRE(rejects(0xf0800f02));
    REQUIRE(rejects(0xf0800f00,0x04000000));
    REQUIRE(rejects(0xf80000a0));   // Reserved export target
    REQUIRE(rejects(0xf8002000));   // Reserved export payload
    REQUIRE(rejects(0xd8340010 | (1 << 16)));
    const auto aux=Decode(std::array{0xf0800f01u,0x00400001u},0);
    REQUIRE(aux && aux->format==F::Mimg && aux->words==2 && (aux->lo&1));
}
void ExhaustSelectors() {
    for (U src=0;src<512;src++) {
        const auto d=Decode(std::array{0x7e020200u|src,0xbf810000u},0);
        const bool valid=!(src==104 || src==105 || src==125 ||
                           (src>=209 && src<=239) || (src>=248 && src<=250));
        REQUIRE(valid==d.has_value());
        if (d) REQUIRE(d->words==(src==255 ? 2 : 1));
    }
    for (U imm=0;imm<65536;imm++) {
        const auto d=Decode(std::array{0xbf840000u|imm},0);
        REQUIRE(d && d->words==1 && d->hi==0 && d->opcode==4);
    }
}
} // namespace

int main() {
    ValidateCases();
    Invalid();
    ExhaustSelectors();
    std::printf("PASS %zu synthetic instructions across 16 formats, truncation and invalid encodings, 66048 selector/immediate cases\n", std::size(examples));
}
