#include <armgt/direct/air_buffer.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using U = std::uint32_t;

void Check(bool valid, int line) {
    if (!valid) {
        std::fprintf(stderr, "AIR buffer assertion at line %d\n", line);
        std::abort();
    }
}
#define REQUIRE(expr) Check(static_cast<bool>(expr), __LINE__)

struct Access {
    Instruction ins{};
    ResourceUse use{};
};

Access Make(U opcode, U mode, bool dynamic) {
    std::array<U, 2> words{0xe0000000u | (opcode << 18) | (mode << 12) | 28u,
                           ((dynamic ? 7u : 144u) << 24) | (4u << 8) | 2u};
    auto d = Decode(words, 0);
    REQUIRE(d);
    constexpr U widths[] = {4, 8, 16, 12};
    ResourceUse u;
    u.resource = 0;
    u.reachable = true;
    u.width_bytes = widths[opcode - 12];
    u.offset_bytes = dynamic ? 28 : 44;
    u.offset_sgpr = dynamic ? 7 : kNoSgpr;
    u.vector_index = (mode & 2) != 0;
    u.vector_offset = (mode & 1) != 0;
    u.dynamic = dynamic || mode != 0;
    return {*d, u};
}

std::size_t Occurrences(std::string_view text, std::string_view needle) {
    std::size_t n = 0;
    for (auto p = text.find(needle); p != text.npos; p = text.find(needle, p + needle.size()))
        ++n;
    return n;
}

void Forms() {
    Builder builder;
    for (U opcode = 12; opcode < 16; ++opcode) {
        for (U mode = 0; mode < 4; ++mode) {
            for (bool dynamic : {false, true}) {
                auto [d, u] = Make(opcode, mode, dynamic);
                auto v = BuildBuffer(builder, d, u, "%mem1", "%bytes", "%stride",
                                     "%index", "%offset", "%soff");
                REQUIRE(v);
                for (U i = 0; i < 4; ++i) {
                    if (i < u.width_bytes / 4) REQUIRE((*v)[i].starts_with("%r"));
                    else REQUIRE((*v)[i].empty());
                }
            }
        }
    }
    REQUIRE(Occurrences(builder.Declarations(), "define internal <4 x i32> @armgt_load_dw(") == 1);
    REQUIRE(Occurrences(builder.Declarations(), "declare i32 @air.mul_hi.u.i32(") == 1);
    REQUIRE(Occurrences(builder.Body(), "call <4 x i32> @armgt_load_dw(") == 32);
    REQUIRE(Occurrences(builder.Body(), "extractelement <4 x i32> ") == 80);
    REQUIRE(Occurrences(builder.Body(), "i32 %index") == 16);
    REQUIRE(Occurrences(builder.Body(), "i32 %offset") == 16);
    REQUIRE(Occurrences(builder.Body(), "i32 %soff") == 16);
    REQUIRE(Occurrences(builder.Body(), "i32 16, i32 28,") == 16);
    REQUIRE(Occurrences(builder.Body(), "i1 true)") == 16);
    REQUIRE(Occurrences(builder.Body(), "i1 false)") == 16);
    REQUIRE(builder.Declarations().find('#') == std::string::npos);
}

void Rejects() {
    Builder out;
    auto [d, u] = Make(14, 3, true);
    auto invoke = [&](std::string_view p = "%p", std::string_view bytes = "%bytes",
                      std::string_view stride = "%stride", std::string_view idx = "%idx",
                      std::string_view voff = "%voff", std::string_view soff = "%soff") {
        return BuildBuffer(out, d, u, p, bytes, stride, idx, voff, soff);
    };
    for (auto invalid : {"", "%", "%x,", "%x\n", "%1z", "%a b", "undef", "poison",
                         "4294967296", "-2147483649", "0u", "null", "+15"}) {
        REQUIRE(!invoke(invalid));
        REQUIRE(!invoke("%p", invalid));
        REQUIRE(!invoke("%p", "64", invalid));
        REQUIRE(!invoke("%p", "64", "4", invalid));
        REQUIRE(!invoke("%p", "64", "4", "0", invalid));
        REQUIRE(!invoke("%p", "64", "4", "0", "0", invalid));
    }
    REQUIRE(!invoke("0"));
    REQUIRE(!invoke("%p", "5, i32 1"));
    REQUIRE(!BuildBuffer(out, d, u, "%p", "64", "4"));
    u.formatted = true;
    REQUIRE(!invoke());
    u.formatted = false;
    d.lo |= 1u << 15;
    REQUIRE(!invoke());
    REQUIRE(out.Declarations().empty() && out.Body().empty());
    d.lo &= ~(1u << 15);
    const auto v = invoke("%mem1", "4294967295", "0", "-1", "%s.2", "-2147483648");
    REQUIRE(v && (*v)[0] == "%r1" && (*v)[3] == "%r4");
}

} // namespace

int main() {
    Forms();
    Rejects();
    std::puts("PASS AIR buffer addressing, lane selection, declaration reuse and rejection");
}
