#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/vector.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using U = std::uint32_t;
using Text = std::string;

void Require(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "Air vector check failed at line %d\n", line);
        std::abort();
    }
}
#define CHECK(test) Require(bool(test), __LINE__)

Instruction Raw(U lo, U hi = 0) {
    const auto parsed = Decode(std::array<U, 2>{lo, hi}, 0);
    CHECK(parsed);
    return *parsed;
}

Instruction Wide(U op, U abs = 0, U neg = 0, U out = 0) {
    const U c = op == 256 ? 106u : op < 320 || op >= 384 ? 0u : 259u;
    const U b = op >= 384 ? 0u : 258u;
    return Raw(0xd0000000u | op << 17 | (out & 4) << 9 | abs << 8 | 6u,
               neg << 29 | (out & 3) << 27 | c << 18 | b << 9 | 257u);
}

struct Suite {
    bool emit;
    U programs{};
    U modified{};
    Text functions;
    Text declarations;

    void Check(const Instruction& ins, U n, bool check_only = false) {
        const auto metadata = DecodeVector(ins);
        Builder gen;
        auto result = BuildVector(gen, ins, {"%a", "%b", "%c"}, "%m");
        if (!metadata || metadata->form != VectorForm::Normal) {
            CHECK(!result && gen.Body().empty() && gen.Declarations().empty());
            return;
        }
        CHECK(result);
        CHECK(result->value.empty() == (metadata->dst == 0xffff));
        CHECK(result->mask.empty() == (metadata->mask_dst == 0xffff));
        CHECK(gen.Body().find(" br ") == Text::npos);
        CHECK(gen.Body().find(" phi ") == Text::npos);
        CHECK(gen.Body().find('#') == Text::npos);
        if (check_only) {
            ++modified;
            return;
        }
        ++programs;
        if (!emit) return;
        Text returned;
        if (!result->value.empty()) returned = result->value;
        if (!result->mask.empty()) {
            auto m = gen.Assign("zext i1 " + result->mask + " to i32");
            if (!returned.empty()) returned = gen.Assign("xor i32 " + returned + ", " + m);
            else returned = std::move(m);
        }
        functions += "define i32 @test_vector_" + std::to_string(n) +
                     "(i32 %a, i32 %b, i32 %c, i1 %m) {\n" + gen.Body() +
                     "  ret i32 " + returned + "\n}\n";
        const auto& decl = gen.Declarations();
        for (std::size_t i = 0, end; i < decl.size(); i = end + 1) {
            end = decl.find('\n', i);
            CHECK(end != Text::npos);
            const auto item = decl.substr(i, end - i + 1);
            if (declarations.find(item) == Text::npos) declarations += item;
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    Suite suite{argc == 2 && std::string_view(argv[1]) == "--module", 0, 0, {}, {}};
    for (U op = 0; op < 256; ++op)
        if (op < 128 || (op & 15u) < 8 || op == 136 || op == 152)
            suite.Check(Raw(0x7c000000u | op << 17 | 2u << 9 | 257u), op);
    for (U op = 0; op <= 49; ++op)
        suite.Check(Raw(op << 25 | 6u << 17 | 2u << 9 | 257u), 256 + op);
    for (U op = 320; op <= 375; ++op) suite.Check(Wide(op), op);
    for (U op = 0; op <= 70; ++op)
        if (op != 9 && (op < 27 || op >= 32))
            suite.Check(Raw(0x7e000000u | 6u << 17 | op << 9 | 257u), 384 + op);
    CHECK(suite.programs > 100);
    for (U op : {1u, 256u, 264u, 287u, 299u, 303u, 321u, 324u, 331u, 343u, 385u, 426u}) {
        for (U abs = 0; abs < 8; ++abs)
            for (U neg = 0; neg < 8; ++neg)
                for (U out = 0; out < 8; ++out)
                    suite.Check(Wide(op, abs, neg, out), 0, true);
    }
    CHECK(suite.modified > 1500);
    for (U i = 1; i < 8; ++i) suite.Check(Wide(321, i, 7 - i, i), 500 + i);
    suite.Check(Wide(256, 1, 2), 508);
    suite.Check(Wide(385, 1, 1), 509);
    // General and +0-tail MED3 must retain guest NaN ordering even with
    // fast ALU enabled. Include the channel clamp used before half packing.
    const auto hdr = Raw(0xd2ae0001u, 0x0202026au);
    suite.Check(hdr, 510);
    for (const auto& med : {Wide(343), hdr}) {
        Builder selector;
        CHECK(BuildVector(selector, med, {"%a", "%b", "0"}, ""));
        CHECK(selector.Declarations().find("@air.fmin") == Text::npos);
        CHECK(selector.Declarations().find("@air.fmax") == Text::npos);
    }
    Builder gen;
    for (U op : {208u, 215u}) {
        const auto constant = BuildVector(gen, Raw(0x7c000000u | op << 17 | 2u << 9 | 257u), {}, "");
        CHECK(constant && constant->value.empty() && constant->mask == (op == 208 ? "false" : "true"));
    }
    CHECK(!BuildVector(gen, Raw(0x7c000000u | 209u << 17 | 2u << 9 | 257u), {}, ""));
    CHECK(!BuildVector(gen, Wide(321), {"0", "1", ""}, ""));
    CHECK(!BuildVector(gen, Wide(256), {"1", "2", ""}, ""));
    CHECK(gen.Body().empty() && gen.Declarations().empty());
    const auto literal = BuildVector(gen, Wide(321), {"-1", "1", "4294967295"}, "");
    CHECK(literal && !literal->value.empty());
    const auto before = gen.Declarations();
    CHECK(BuildVector(gen, Wide(331), {"%a", "%b", "%c"}, ""));
    const auto once = gen.Declarations();
    CHECK(before != once);
    CHECK(BuildVector(gen, Wide(331), {"%a", "%b", "%c"}, ""));
    CHECK(gen.Declarations() == once);
    if (suite.emit) {
        std::fputs(suite.declarations.c_str(), stdout);
        std::fputs(suite.functions.c_str(), stdout);
    }
    std::fprintf(stderr, "vector modules=%u modified=%u\n", suite.programs, suite.modified);
}
